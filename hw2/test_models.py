"""Небольшие примеры с заранее вычисленными ответами. python -m unittest"""
import csv
import gzip
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from models.config import Config
from models.data import prepare
from models.evaluation import (check_recommendations, eligible, evaluate, links,
                               pool_quality, recommend)
from models.ranking import group_scores, groups
from models.retrieval import make_graph


class PipelineTest(unittest.TestCase):
    def setUp(self):
        self.edges = pd.DataFrame({'a': [0, 0, 0, 1, 1], 'i': [1, 2, 3, 2, 4],
                                   'rel': [.8, .7, .4, .5, .2], 'attr': [0, 2, 1, 1, 0]})
        self.cfg = Config(items=5, graph_degree=2)
        self.known = csr_matrix([[1, 1, 0, -1, 0], [0, 0, 0, -1, 0]], dtype='b')

    def test_duplicates_seen_and_empty(self):
        w = links(self.edges, 'rel', .3, self.cfg)
        result, sizes = recommend(self.known, w, 3)
        check_recommendations(result, self.known)
        np.testing.assert_array_equal(sizes, [1, 0])
        np.testing.assert_array_equal(result, [[2, -1, -1], [-1, -1, -1]])

    def test_all_targets_and_no_hit(self):
        truth = csr_matrix([[0, 0, 1, 1, 1], [1, 0, 0, 0, 0]], dtype='b')
        y, report = eligible(truth, self.known, np.array([4, 1]))
        self.assertEqual((report['outside'], report['seen'], report['eligible']), (1, 1, 3))
        scores = evaluate(np.array([[2, -1], [-1, -1]]), y, 2)
        self.assertAlmostEqual(scores['Recall@2'].mean(), .25)
        self.assertAlmostEqual(scores['NDCG@2'].mean(), .5 / (1 + 1/np.log2(3)))
        pool = pool_quality(self.known, links(self.edges, 'rel', .3, self.cfg), y)
        self.assertEqual(pool['missed'], 2)

    def test_group_order(self):
        known = csr_matrix([[1, 0, 0, 0, 0]], dtype='b')
        observed = csr_matrix([[0, -1, 1, 0, 0]], dtype='b')
        rows, stats = groups(self.edges, known, observed, .3)
        self.assertEqual((stats['mixed'], stats['rows']), (1, 2))
        self.assertAlmostEqual(group_scores(self.edges, rows, 'rel')['NDCG@10'], 1/np.log2(3))
        self.assertEqual(group_scores(self.edges, rows, 'attr')['NDCG@10'], 1.)

    def test_dangling(self):
        p = make_graph(self.known, self.cfg)
        np.testing.assert_allclose(p.sum(axis=1), np.ones((5, 1)))
        self.assertEqual(p[4, 4], 1.)

    def test_test_ratings_do_not_affect_train(self):
        cfg = Config(items=5, users=8)
        with TemporaryDirectory() as tmp:
            path = Path(tmp)

            def sample(test):
                with gzip.open(path / 'user_ratings.gz', 'wt', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow(['', 'userId', 'trainRatings', 'testRatings'])
                    for u in range(12):
                        train = {str(i): (i + u) % 2 for i in range(10)}
                        writer.writerow([u, u - 5, str(train), test])
                return prepare(path, cfg)

            before = sample("{'8': 1}")
            after = sample('test is deliberately unreadable')
            for key in ['users', 'ids', 'fit', 'valid_total']:
                np.testing.assert_array_equal(before[key], after[key])
            for key in 'HAV':
                self.assertEqual((before[key] != after[key]).nnz, 0)

    def test_rrf_sum_and_tie_break(self):
        w = links(self.edges, 'attr', .3, self.cfg)
        scores = ((self.known > 0) @ w).toarray()
        self.assertAlmostEqual(scores[0, 2], 2 / (self.cfg.rrf + 1))
        tied = csr_matrix([[0., 0., 1., 0., 1.]] + [[0.] * 5] * 4)
        ids, _ = recommend(self.known, tied, 2)
        np.testing.assert_array_equal(ids[0], [2, 4])
