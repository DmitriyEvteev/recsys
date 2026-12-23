"""Два источника i2i и отдельная текстовая разметка."""
import re

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize


def blocks(n, size=192):
    for start in range(0, n, size):
        yield slice(start, min(start + size, n))


def top(scores, start, k):
    scores[np.arange(len(scores)), start + np.arange(len(scores))] = -np.inf
    ids = np.argsort(-scores, axis=1, kind='stable')[:, :k].copy()
    vals = np.take_along_axis(scores, ids, axis=1)
    return ids, np.maximum(vals, 0)


def make_graph(h, cfg):
    """Косинус по положительным оценкам со сглаживанием малых пересечений."""
    x = (h > 0).astype(np.float32).T.tocsr()
    norm = np.sqrt(np.maximum(1, np.diff(x.indptr)).astype('f'))
    ii, vv = [], []
    for sl in blocks(x.shape[0]):
        common = (x[sl] @ x.T).toarray()
        sim = common / (norm[sl, None] * norm)
        sim *= common / (common + cfg.shrinkage)
        items, weight = top(sim, sl.start, cfg.graph_degree)
        ii.append(items)
        vv.append(weight)
    src = np.repeat(np.arange(x.shape[0]), cfg.graph_degree)
    p = sparse.csr_matrix((np.concatenate(vv).ravel(), (src, np.concatenate(ii).ravel())),
                          shape=(x.shape[0],) * 2)
    p.eliminate_zeros()
    p.setdiag((np.diff(p.indptr) == 0).astype('f'))
    p.eliminate_zeros()
    return normalize(p, norm='l1', copy=False)


def graph_neighbors(p, cfg):
    """Степенные итерации Personalized PageRank пакетами опорных статей."""
    n = p.shape[0]
    idx, values = [], []
    for sl in blocks(n):
        eye = sparse.eye(n, format='csr', dtype='f')[sl]
        state = eye
        for _ in range(cfg.hops):
            state = (1 - cfg.restart) * (state @ p) + cfg.restart * eye
        j, s = top(state.toarray(), sl.start, cfg.graph_k)
        idx.append(j)
        values.append(s)
    return np.vstack(idx), np.vstack(values)


def tokens(text):
    # Усечение частично объединяет словоформы в русском тексте.
    return re.findall(r'[а-яa-z]{4,}', text.lower().replace('ё', 'е'))


def tfidf(docs, width=6):
    vec = TfidfVectorizer(min_df=3, max_df=.15, sublinear_tf=True, dtype=np.float32,
                          max_features=45_000)
    return vec.fit_transform(' '.join(t[:width] for t in doc) for doc in docs)


def latent(x, cfg):
    svd = TruncatedSVD(cfg.topics, n_iter=5, random_state=cfg.seed)
    return normalize(svd.fit_transform(x))


def text_views(titles, body):
    """Текст после 35-го слова используется исключительно разметчиком."""
    headers = [tokens(t) for t in titles]
    words = [tokens(b) for b in body]
    intro = tfidf([t * 3 + b[:35] for t, b in zip(headers, words)])
    header = tfidf(headers)
    tail = tfidf([b[35:235] for b in words], width=5)
    return header, intro, tail


def text_neighbors(x, k):
    ii, vv = [], []
    for sl in blocks(x.shape[0]):
        j, s = top((x[sl] @ x.T).toarray(), sl.start, k)
        ii.append(j)
        vv.append(s)
    return np.vstack(ii), np.vstack(vv)


def union(graph, text):
    """Одна строка на направленное ребро. Нулевые веса не создают пар."""
    def frame(pair, name):
        idx, values = pair
        a, r = np.nonzero(values > 0)
        return pd.DataFrame({'a': a.astype('int64'), 'i': idx[a, r].astype('int64'),
                             name: values[a, r]})

    pairs = frame(graph, 'ppr').merge(frame(text, 'text_knn'), how='outer',
                                       on=['a', 'i'], validate='one_to_one').fillna(0)
    pairs.sort_values(['a', 'i'], inplace=True, ignore_index=True)
    assert (pairs.a != pairs.i).all()
    return pairs.astype({'a': 'int32', 'i': 'int32'})


def on_edges(edges, left, right):
    """Скалярные произведения на заданных парах без полной матрицы n × n."""
    a, i = edges.a.to_numpy(), edges.i.to_numpy()
    values = np.empty(len(a), 'f')
    if sparse.issparse(left):
        right_t = right.T.tocsr()
        for sl in blocks(left.shape[0]):
            lo, hi = a.searchsorted([sl.start, sl.stop])
            batch = (left[sl] @ right_t).toarray()
            values[lo:hi] = batch[a[lo:hi] - sl.start, i[lo:hi]]
    else:
        for sl in blocks(len(a), 16_384):
            values[sl] = np.einsum('ij,ij->i', left[a[sl]], right[i[sl]])
    return values


def build_pairs(h, titles, body, cfg):
    p = make_graph(h, cfg)
    header, intro, tail = text_views(titles, body)
    edges = union(graph_neighbors(p, cfg), text_neighbors(intro, cfg.text_k))
    for name, vec in [('header', header), ('intro', intro), ('topics', latent(intro, cfg))]:
        edges[name] = on_edges(edges, vec, vec)

    # Вспомогательные столбцы храним отдельно от входов обеих моделей.
    tail_vec = latent(tail, cfg)
    usable = np.diff(tail.indptr) >= 12
    labels = pd.DataFrame({
        'lex': on_edges(edges, tail, tail),
        'lsa': on_edges(edges, tail_vec, tail_vec),
        'usable': usable[edges.a] & usable[edges.i],
    })
    return edges, labels


def add_behavior(edges, h, cfg):
    x = (h > 0).astype('f').T.tocsr()
    seen = abs(h).astype('f').T.tocsr()
    n, m = np.diff(x.indptr).astype('f'), np.diff(seen.indptr).astype('f')
    ctr = (n + cfg.prior * n.sum() / m.sum()) / (m + cfg.prior)
    a, i = edges.a.to_numpy(), edges.i.to_numpy()
    common = on_edges(edges, x, x)
    shown = on_edges(edges, x, seen)
    edges['shared'] = np.log1p(common)
    edges['cos'] = common / np.sqrt(np.maximum(n[a] * n[i], 1))
    edges['cos_shrunk'] = edges['cos'] * common / (common + cfg.shrinkage)
    edges['min_likes'] = np.log1p(np.minimum(n[a], n[i]))
    edges['max_likes'] = np.log1p(np.maximum(n[a], n[i]))
    edges['anchor_likes'] = np.log1p(n[a])
    edges['item_likes'] = np.log1p(n[i])
    edges['item_views'] = np.log1p(m[i])
    edges['ctr'] = ctr[i]
    edges['anchor_ctr'] = ctr[a]
    edges['cond_views'] = np.log1p(shown)
    edges['cond_ctr'] = (common + cfg.prior * ctr[i]) / (shown + cfg.prior)
    edges['lift'] = edges['cond_ctr'] / ctr[i]
    return edges
