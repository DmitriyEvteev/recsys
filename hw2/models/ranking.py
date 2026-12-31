"""Фильтрация пар и обучение ранжировщика внутри i2i-списка."""
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRanker, Pool
from sklearn.metrics import average_precision_score, roc_auc_score

from .retrieval import blocks


REL = ['header', 'intro', 'topics', 'shared', 'cos', 'cos_shrunk', 'min_likes', 'max_likes']
ATTR = REL + ['anchor_likes', 'item_likes', 'item_views', 'ctr', 'anchor_ctr',
              'cond_views', 'cond_ctr', 'lift', 'ppr', 'rel']


def label_pairs(edges, labels, cfg):
    labels = labels.copy()
    # Сильное лексическое сходство либо согласие двух представлений текста.
    lex, lsa = labels.lex, labels.lsa
    labels['target'] = ((lex >= .15) | ((lex >= .08) & (lsa >= .40)) |
                        ((lex >= .03) & (lsa >= .72))).astype('b')
    part = np.random.default_rng(cfg.seed + 2).permutation(cfg.items) / cfg.items
    a, i = part[edges.a], part[edges.i]
    labels['split'] = np.select([(a < .6) & (i < .6), (a >= .6) & (a < .8) & (i < .8),
                                 a >= .8], ['fit', 'valid', 'audit'], default='unused')
    labels.loc[~labels.usable, 'split'] = 'unused'
    return labels


def cat_params(cfg):
    return dict(depth=6, learning_rate=.10, random_seed=cfg.seed, verbose=False,
                thread_count=cfg.threads, allow_writing_files=False)


def fit_relevance(edges, labels, cfg):
    train = labels.split.eq('fit')
    valid = labels.split.eq('valid')
    model = CatBoostClassifier(loss_function='Logloss', iterations=140, **cat_params(cfg))
    model.fit(edges.loc[train, REL], labels.target[train],
              eval_set=(edges.loc[valid, REL], labels.target[valid]), use_best_model=True)
    edges['rel'] = model.predict_proba(edges[REL], thread_count=cfg.threads)[:, 1].astype('f')
    return model


def diagnostics(edges, labels, split):
    mask = labels.split.eq(split)
    y, p = labels.target[mask], edges.rel[mask]
    return dict(pairs=len(y), positives=y.sum(), prevalence=y.mean(),
                AP=average_precision_score(y, p), ROC_AUC=roc_auc_score(y, p))


def purity(edges, labels, split, threshold):
    sel = labels.split.eq(split) & edges.rel.ge(threshold)
    positives = labels.target[sel].sum()
    return dict(pairs=int(sel.sum()), related=positives, purity=positives / max(sel.sum(), 1),
                retention=positives / labels.target[labels.split.eq(split)].sum())


def groups(edges, history, observed, threshold, users=None):
    """Пересечение каждого отфильтрованного списка с оценёнными статьями.

    Номера рёбер ссылаются на единую таблицу признаков. Отбираем группы
    с обеими оценками, чтобы в каждой было хотя бы одно сравнение.
    """
    if users is not None:
        history, observed = history[users], observed[users]
    anchors = (history > 0).tocsr()
    kept = np.flatnonzero(edges.rel.to_numpy() >= threshold).astype('i')
    item = edges.i.to_numpy()
    degree = np.bincount(edges.a.to_numpy()[kept], minlength=history.shape[1])
    start = np.r_[0, degree.cumsum()]
    chunks = []
    counts = dict(anchors=anchors.nnz, observed=0, nonempty=0, positive_only=0, zero_only=0)
    for sl in blocks(anchors.shape[0], 128):
        u, a = anchors[sl].nonzero()
        size = degree[a]
        # Раскрываем переменные по длине списки без цикла по пользователям.
        offsets = np.repeat(start[a] - (size.cumsum() - size), size)
        edge = kept[offsets + np.arange(size.sum())]
        group = np.repeat(np.arange(len(a), dtype='i'), size)
        y = observed[sl].toarray()[u[group], item[edge]]
        hit = y != 0
        pos = np.bincount(group[y > 0], minlength=len(a))
        neg = np.bincount(group[y < 0], minlength=len(a))
        counts['observed'] += hit.sum()
        counts['nonempty'] += ((pos + neg) > 0).sum()
        counts['positive_only'] += ((pos > 0) & (neg == 0)).sum()
        counts['zero_only'] += ((neg > 0) & (pos == 0)).sum()
        take = hit & ((pos > 0) & (neg > 0))[group]
        chunks.append(pd.DataFrame({'edge': edge[take], 'y': (y[take] == 1).astype('b'),
                                    'group': anchors.indptr[sl.start] + group[take]}))
    rows = pd.concat(chunks, ignore_index=True)
    counts.update(mixed=rows.group.nunique(), rows=len(rows), positives=int(rows.y.sum()))
    assert counts['mixed'] + counts['positive_only'] + counts['zero_only'] == counts['nonempty']
    return rows, counts


def fit_attraction(edges, train, cfg):
    pool = Pool(edges.loc[train.edge, ATTR], label=train.y.to_numpy(),
                group_id=train.group.to_numpy(), thread_count=cfg.threads)
    model = CatBoostRanker(loss_function='PairLogit:max_pairs=25', iterations=95, **cat_params(cfg))
    model.fit(pool)
    edges['attr'] = model.predict(edges[ATTR], thread_count=cfg.threads).astype('f')
    return model


def group_scores(edges, rows, col, k=10):
    """NDCG@k и первая позиция на фиксированных группах (u, a)."""
    g = rows.group.to_numpy()
    e = rows.edge.to_numpy()
    order = np.lexsort((edges.i.to_numpy()[e], -edges[col].to_numpy()[e], g))
    y = rows.y.to_numpy()[order]
    start = np.r_[0, np.flatnonzero(np.diff(g)) + 1]
    rank = np.arange(len(g)) - np.repeat(start, np.diff(np.r_[start, len(g)]))
    dcg = np.add.reduceat(y * (rank < k) / np.log2(2 + rank), start)
    n_pos = np.add.reduceat(y, start)
    ideal = np.r_[0., (1 / np.log2(2 + np.arange(k))).cumsum()][np.minimum(k, n_pos)]
    return {'NDCG@10': np.mean(dcg / ideal), 'P@1': y[start].mean()}
