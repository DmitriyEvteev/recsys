"""Сборка выдачи без доступа к целям и оценка по всем допустимым целям."""
import numpy as np
import pandas as pd
from scipy import sparse

from .retrieval import blocks


def links(edges, col, threshold, cfg):
    """Матрица весов RRF. Абсолютные PairLogit scores между списками не сравниваем."""
    keep = edges.rel.to_numpy() >= threshold
    a = edges.a.to_numpy()[keep]
    i = edges.i.to_numpy()[keep]
    s = edges[col].to_numpy()[keep]
    order = np.lexsort((i, -s, a))
    degree = np.bincount(a, minlength=cfg.items)
    start = degree.cumsum() - degree
    ranks = 1 + np.arange(len(a)) - start[a[order]]
    weights = (1 / (cfg.rrf + ranks)).astype('f')
    return sparse.csr_matrix((weights, (a[order], i[order])), shape=(cfg.items,) * 2)


def top_items(scores, k):
    """Положительные веса, равенства разрешаем по индексу статьи, -1 — пусто."""
    ids = np.argsort(-scores, axis=1, kind='stable')[:, :k].astype('i')
    ids[np.take_along_axis(scores, ids, axis=1) <= 0] = -1
    return ids


def recommend(known, weights, k):
    result, sizes = [], []
    for sl in blocks(known.shape[0]):
        x = known[sl]
        scores = ((x > 0) @ weights).toarray()
        scores[x.nonzero()] = 0
        result.append(top_items(scores, k))
        sizes.append(np.count_nonzero(scores, axis=1))
    return np.vstack(result), np.concatenate(sizes)


def popular(h, known, k):
    likes = np.asarray((h > 0).sum(axis=0)).ravel()
    order = np.argsort(-likes, kind='stable')
    result = []
    for sl in blocks(known.shape[0]):
        unseen = known[sl].toarray()[:, order] == 0
        assert unseen.sum(axis=1).min() >= k
        # Первые k невиденных объектов каждого пользователя.
        result.append(order[np.nonzero(unseen & (unseen.cumsum(axis=1, dtype='i') <= k))[1]]
                      .reshape(-1, k))
    return np.vstack(result).astype('i')


def check_recommendations(ids, known):
    u, r = np.nonzero(ids >= 0)
    assert (ids >= -1).all() and (ids < known.shape[1]).all()
    assert not np.asarray(known[u, ids[u, r]]).any()
    ordered = np.sort(ids, axis=1)
    assert not ((np.diff(ordered, axis=1) == 0) & (ordered[:, 1:] >= 0)).any()


def eligible(positives, known, total):
    """Отсекаем только ранее оценённые статьи и цели вне каталога."""
    assert positives.shape == known.shape
    valid = positives - positives.multiply(abs(known))
    valid.eliminate_zeros()
    num = np.diff(valid.indptr)
    assert np.all(total >= num)
    report = dict(users=len(total), targets=total.sum(), outside=total.sum() - positives.nnz,
                  seen=positives.nnz - valid.nnz, eligible=valid.nnz, no_positives=(total == 0).sum(),
                  lost_all=((total > 0) & (num == 0)).sum(), users_kept=(num > 0).sum(),
                  no_anchor=((num > 0) & (np.diff((known > 0).indptr) == 0)).sum())
    return valid, report


def evaluate(ids, truth, k=10):
    """В знаменателях в том числе цели, которых нет в объединении списков."""
    n = np.diff(truth.indptr)
    mask = n > 0
    chosen = ids[mask, :k]
    users = np.flatnonzero(mask)
    row_index = np.repeat(users, chosen.shape[1])
    found = truth[row_index, np.maximum(chosen.ravel(), 0)]
    hits = np.asarray(found).reshape(chosen.shape) * (chosen >= 0)
    weights = 1 / np.log2(np.arange(2, 2 + k))
    idcg = np.r_[0., weights.cumsum()][np.minimum(k, n[mask])]
    return pd.DataFrame({f'NDCG@{k}': (hits @ weights) / idcg,
                         f'Recall@{k}': hits.sum(axis=1) / n[mask],
                         f'HitRate@{k}': (hits.sum(axis=1) > 0).astype(float)}, index=users)


def pool_quality(known, weights, truth):
    """Проверяем достижимость целей во всём пуле независимо от top-M."""
    total = np.diff(truth.indptr)
    hits = []
    active = weights.astype(bool)
    for sl in blocks(known.shape[0]):
        pool = (known[sl] > 0) @ active
        match = pool.multiply(truth[sl])
        hits.append(np.asarray(match.sum(axis=1)).ravel())
    found = np.concatenate(hits)
    mask = total > 0
    return {'Recall(pool)': (found[mask] / total[mask]).mean(),
            'missed': int(total.sum() - found.sum())}


def compare(predictions, truth, k=10):
    values = {name: evaluate(ids, truth, k) for name, ids in predictions.items()}
    table = pd.DataFrame({name: frame.mean() for name, frame in values.items()}).T
    table['users'] = [len(f) for f in values.values()]
    table['short'] = [(p[np.diff(truth.indptr) > 0, :k] < 0).any(axis=1).sum()
                      for p in predictions.values()]
    return table, values


def delta_ci(old, new, seed, draws=1000):
    """Парный bootstrap, единица повторной выборки — пользователь."""
    assert new.index.equals(old.index)
    rng = np.random.default_rng(seed)
    diff = (new - old).to_numpy()
    res = [rng.choice(diff, (min(50, draws - j), len(diff))).mean(axis=1)
           for j in range(0, draws, 50)]
    lo, hi = np.quantile(np.concatenate(res), [.025, .975])
    return {'delta': diff.mean(), 'low': lo, 'high': hi}
