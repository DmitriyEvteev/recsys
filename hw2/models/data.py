"""Чтение архива и два независимых входа в эксперимент — train и test."""
import csv
import gzip
import json
import shutil
import tarfile
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import sparse


def unpack(archive, directory=Path('data')):
    """Извлекаем только два именованных файла и не доверяем путям из tar."""
    directory = Path(directory)
    directory.mkdir(exist_ok=True, parents=True)
    names = ('user_ratings.gz', 'item_meta.gz')
    if not all((directory / f).exists() for f in names):
        with tarfile.open(archive, 'r:gz') as tar:
            for name in names:
                member = tar.getmember('zen_dataset/' + name)
                if not member.isfile():
                    raise ValueError(name)
                path = directory / name
                tmp = path.with_suffix('.part')
                with tar.extractfile(member) as src, tmp.open('wb') as dst:
                    shutil.copyfileobj(src, dst)
                tmp.replace(path)
    return directory


def rows(file):
    csv.field_size_limit(32_000_000)
    with gzip.open(file, 'rt', encoding='utf-8', newline='') as stream:
        reader = csv.reader(stream)
        next(reader)
        yield from reader


def ratings(field):
    # В словарях ключи — строковые записи целых ID, значения — числа.
    result = json.loads(field.replace("'", '"'))
    if not set(result.values()) <= {0, 1}:
        raise ValueError('Неожиданный формат оценки')
    return result


def pack(parts, mapping):
    """CSR с 1 для положительных, -1 для явных нулей и 0 для пропусков."""
    lens = np.fromiter((len(x) for x in parts), dtype=np.int32)
    ptr = np.r_[np.int32(0), lens.cumsum(dtype=np.int32)]
    cols = np.concatenate(parts)
    indices = mapping[np.abs(cols) - 1]
    matrix = sparse.csr_matrix((np.sign(cols).astype('b'), indices, ptr),
                               shape=(len(parts), len(mapping)))
    return matrix


def summary(length, positive, counts):
    return dict(users=int(np.count_nonzero(length)), items=int(np.count_nonzero(counts)),
                events=int(np.sum(length)), ones=int(np.sum(positive)))


def prepare(directory, cfg):
    """За один проход по train строим статистику и равномерную подвыборку.

    Резервуар хранит не более cfg.users строк. Воспроизводимость требует
    фиксированного порядка строк в исходном архиве.
    """
    rng = np.random.default_rng(cfg.seed)
    ids, users, lengths, positives, selected = {}, [], [], [], []
    for row, (_, uid, train, _) in enumerate(rows(directory / 'user_ratings.gz')):
        d = ratings(train)
        users.append(int(uid))
        lengths.append(len(d))
        positives.append(sum(d.values()))
        j = row if row < cfg.users else rng.integers(row + 1)
        # Код 0 зарезервирован, знак компактно задаёт оценку.
        if j < cfg.users:
            encoded = np.fromiter((ids.setdefault(i, len(ids) + 1) * (2*y - 1)
                                   for i, y in d.items()), dtype=np.int32, count=len(d))
            if row < cfg.users:
                selected.append((row, encoded))
            else:
                selected[j] = (row, encoded)
        else:
            for i in d:
                ids.setdefault(i, len(ids) + 1)

    assert len(set(users)) == len(users) and len(selected) == cfg.users
    selected.sort(key=lambda t: t[0])
    idx = np.array([r for r, _ in selected])
    user_ids = np.asarray(users, dtype=np.int64)[idx]
    item_ids = np.fromiter(ids.keys(), dtype=np.int64)
    stats = {'train': summary(lengths, positives, np.ones(len(ids)))}
    lengths, positives = np.array(lengths)[idx], np.array(positives)[idx]

    split = [[], [], []]
    for uid, (_, values) in zip(user_ids, selected):
        # Свой генератор на пользователя, не зависим от его соседей в выборке.
        generator = np.random.default_rng([cfg.seed, int(uid) % (2**64)])
        generator.shuffle(values)
        a = int(cfg.history * len(values))
        b = int((cfg.history + cfg.attraction) * len(values))
        for dest, part in zip(split, (values[:a], values[a:b], values[b:])):
            dest.append(part)
    codes = np.arange(len(ids), dtype=np.int32)
    matrices = [pack(part, codes) for part in split]
    del selected, split
    counts = [np.bincount(m.indices, minlength=len(ids)) for m in matrices]
    stats['sample'] = summary(lengths, positives, sum(counts))
    # Каталог определяется только H. Равенства разрешаем по исходному itemId.
    keep = np.lexsort((item_ids, -counts[0]))[:cfg.items]
    assert counts[0][keep].min() > 0
    kept = []
    for name, x in zip(('H', 'A', 'V'), matrices):
        y = x[:, keep].tocsr()
        y.sort_indices()
        kept.append(y)
        for tag, mat in [(name, x), (name + '_cat', y)]:
            stats[tag] = summary(np.diff(mat.indptr), mat.data > 0,
                                 np.bincount(mat.indices, minlength=mat.shape[1]))
    assert sum(m.nnz for m in matrices) == lengths.sum()
    h, a, v = kept
    assert h.multiply(a).nnz == h.multiply(v).nnz == a.multiply(v).nnz == 0
    split_users = np.random.default_rng(cfg.seed + 1).permutation(cfg.users)
    fit = np.zeros(cfg.users, bool)
    fit[split_users[:cfg.users // 2]] = True
    return dict(H=h, A=a, V=v, ids=item_ids[keep], users=user_ids, fit=fit, stats=stats,
                lengths=lengths, positives=positives, popularity=sum(counts),
                valid_total=np.diff((matrices[2] > 0).tocsr().indptr))


def read_articles(directory, ids):
    index = {int(i): j for j, i in enumerate(ids)}
    titles = [''] * len(ids)
    content = [''] * len(ids)
    found = set()
    for _, item, title, body in rows(directory / 'item_meta.gz'):
        j = index.get(int(item))
        if j is not None:
            assert j not in found
            found.add(j)
            titles[j] = ' '.join(title.split())
            content[j] = ' '.join(body[:5000].split())
    return titles, content, len(found)


def load_test(directory, users, ids):
    """Вызывается только после замораживания всех выдач."""
    row_id = {int(u): j for j, u in enumerate(users)}
    catalog = {str(i): j for j, i in enumerate(ids)}
    items, sample_items = set(), set()
    counts = Counter()
    nr = np.zeros(len(users), np.int32)
    targets = [[] for _ in users]
    for _, uid, _, test in rows(directory / 'user_ratings.gz'):
        d = ratings(test)
        items.update(d)
        counts['users'] += 1
        counts['events'] += len(d)
        counts['ones'] += sum(d.values())
        u = row_id.get(int(uid))
        if u is not None:
            counts['sample_users'] += 1
            counts['sample_events'] += len(d)
            nr[u] = sum(d.values())
            sample_items.update(d)
            targets[u] = [catalog[i] for i, y in d.items() if y and i in catalog]
    assert counts['sample_users'] == len(users)
    counts.update(items=len(items), sample_items=len(sample_items), sample_ones=int(nr.sum()))
    ptr = np.r_[0, np.cumsum([len(x) for x in targets])]
    cols = np.array([i for t in targets for i in t], dtype='i')
    mat = sparse.csr_matrix((np.ones(len(cols), 'b'), cols, ptr), shape=(len(users), len(ids)))
    mat.sort_indices()
    return mat, nr, dict(counts)
