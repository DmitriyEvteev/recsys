"""Персональная пересортировка top-M из готовых i2i-списков."""
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize

from .evaluation import top_items
from .ranking import cat_params
from .retrieval import blocks


def representations(h, cfg):
    """Два пространства статей, рассчитанные только по истории H."""
    x = abs(h).astype('f')
    y = (h > 0).astype('f')
    n = np.asarray(x.sum(axis=0)).ravel()
    pos = np.asarray(y.sum(axis=0)).ravel()
    prior = pos.sum() / n.sum()
    info = {'log_views': np.log1p(n), 'log_ones': np.log1p(pos),
            'rate': (pos + cfg.prior * prior) / (n + cfg.prior)}
    vectors = []
    for z in (x, y):
        svd = TruncatedSVD(n_components=cfg.topics, random_state=cfg.seed, n_iter=5)
        vectors.append(normalize(svd.fit(normalize(z)).components_.T.copy()))
    return info, vectors


def features(known, candidates, rep, weights):
    """Одна строка на (u, i). Вход не содержит отложенных оценок."""
    info, (view, like) = rep
    u, r = np.nonzero(candidates >= 0)
    i = candidates[u, r]
    pos, seen = (known > 0).astype('f'), abs(known).astype('f')
    num = np.diff(seen.indptr).astype('f')
    positives = np.diff(pos.indptr).astype('f')
    data = {col: v[i] for col, v in info.items()}
    data.update(rank=(r + 1).astype('f'), activity=np.log1p(num)[u],
                fraction=(positives / np.maximum(num, 1))[u])

    # Насколько кандидат близок к профилю пользователя в каждом пространстве.
    for name, hist, vec in [('view_sim', seen, view), ('positive_sim', pos, like),
                            ('negative_sim', seen - pos, like)]:
        profile = normalize(hist @ vec)
        values = np.empty(len(i), 'f')
        for sl in blocks(len(i), 16_384):
            values[sl] = np.einsum('ij,ij->i', profile[u[sl]], vec[i[sl]])
        data[name] = values
    for name, matrix in weights.items():
        values = np.empty(len(i), 'f')
        for sl in blocks(known.shape[0]):
            lo, hi = u.searchsorted([sl.start, sl.stop])
            scores = (pos[sl] @ matrix).toarray()
            values[lo:hi] = scores[u[lo:hi] - sl.start, i[lo:hi]]
        data[name] = values
    return pd.DataFrame(data), u, r


def fit_personal(h, observations, candidates, rep, weights, cfg):
    """Оценка шанса получить запись и условной вероятности единицы."""
    frame, u, r = features(h, candidates, rep, weights)
    y = np.asarray(observations[u, candidates[u, r]]).ravel()
    logged = y != 0
    models = []
    for x, target in [(frame, logged), (frame[logged], y[logged] == 1)]:
        model = CatBoostClassifier(iterations=100, loss_function='Logloss', **cat_params(cfg))
        model.fit(x, target.astype('b'))
        models.append(model)
    return models, dict(candidates=len(y), observed=logged.sum(),
                        ones=(y == 1).sum(), zeros=(y == -1).sum())


def rerank(known, candidates, rep, weights, models, cfg):
    """Состав пула заморожен. При одинаковом прогнозе сохраняется порядок RRF."""
    result = []
    for sl in blocks(known.shape[0], 1500):
        batch = candidates[sl]
        x, u, r = features(known[sl], batch, rep, weights)
        scores = np.zeros(batch.shape, 'f')
        if len(x):
            logged, positive = [m.predict_proba(x, thread_count=cfg.threads)[:, 1]
                                for m in models]
            scores[u, r] = logged * positive
        order = top_items(scores, cfg.k)
        result.append(np.where(order >= 0, np.take_along_axis(batch, order, axis=1), -1))
    return np.vstack(result)
