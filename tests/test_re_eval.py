"""Unit tests for re_eval. Run: python -m unittest discover -s tests -v"""
import math
import unittest

from re_eval import heuristics as H
from re_eval.collapse import collapse_stats
from re_eval.data import Query, parse_history, parse_targets
from re_eval.metrics import jaccard, ndcg_at_k, ndcg_author, query_metrics
from re_eval.stats import holm, mean_ci, paired_summary, sign_test

LINE = ("<|endoftext|> <|history|> 7 <|time0|> 1 2 <|time1|> <|time2|> 2 3 3 "
        "<|endofhistory|> <|pre|> <|time3|> 3 9 7 <|endofpre|> <|endoftext|>").split()


class TestParse(unittest.TestCase):
    def test_history_and_targets(self):
        ego, slots = parse_history(LINE)
        self.assertEqual(ego, "7")
        self.assertEqual(slots, [["1", "2"], [], ["2", "3", "3"]])
        self.assertEqual(parse_targets(LINE), ["3", "9", "7"])

    def test_query_repeat_explore(self):
        q = Query(ego="7", slots=[["1", "2"], [], ["2", "3", "3"]], truth=["3", "9"])
        self.assertEqual(q.repeat_truth, ["3"])
        self.assertEqual(q.explore_truth, ["9"])
        self.assertEqual(q.last_active_slot, ["2", "3"])


class TestMetrics(unittest.TestCase):
    def test_ndcg_perfect_and_dedup(self):
        self.assertAlmostEqual(ndcg_at_k(["a", "b"], ["a", "b"]), 1.0)
        # duplicates are ignored by the standard metric ...
        self.assertAlmostEqual(ndcg_at_k(["a", "a", "b"], ["a", "b"]), 1.0)
        # ... but rewarded by the author metric, which can exceed 1
        self.assertGreater(ndcg_author(["a", "a", "a"], ["a"]), 1.0)

    def test_author_ndcg_duplicate_truth(self):
        # author code keeps duplicate targets -> ideal DCG over 3 slots, not 2
        import math
        v = ndcg_author(["a", "b"], ["a", "a", "b"])
        ideal = sum(1 / math.log2(i + 2) for i in range(3))
        self.assertAlmostEqual(v, (1 + 1 / math.log2(3)) / ideal)

    def test_ndcg_empty(self):
        self.assertEqual(ndcg_at_k([], ["a"]), 0.0)

    def test_jaccard(self):
        self.assertAlmostEqual(jaccard(["a", "b"], ["b", "c"]), 1 / 3)
        self.assertEqual(jaccard([], ["a"]), 0.0)

    def test_decomposition_sums(self):
        q = Query(ego="e", slots=[["a", "b"]], truth=["a", "x"])
        m = query_metrics(q, ["x", "a", "z"], ["x", "a"])
        self.assertAlmostEqual(m["ndcg5_rep_part"] + m["ndcg5_exp_part"], m["ndcg5"])
        self.assertAlmostEqual(m["ndcg5"], 1.0)
        self.assertAlmostEqual(m["rep_recall5"], 1.0)
        self.assertAlmostEqual(m["exp_recall5"], 1.0)
        self.assertAlmostEqual(m["pred_repeat_ratio5"], 1 / 3)

    def test_explore_undefined_when_all_repeat(self):
        q = Query(ego="e", slots=[["a"]], truth=["a"])
        m = query_metrics(q, ["a"], ["a"])
        self.assertTrue(math.isnan(m["exp_recall5"]))
        self.assertEqual(m["has_explore"], 0.0)

    def test_ego_removed_from_prediction(self):
        q = Query(ego="e", slots=[["a"]], truth=["a"])
        m = query_metrics(q, ["e", "a"], ["e", "a"])
        self.assertAlmostEqual(m["ndcg5"], 1.0)
        self.assertEqual(m["pred_size"], 1)


class TestCollapse(unittest.TestCase):
    def test_constant(self):
        s = collapse_stats([["1"], ["1"], ["1"], ["2"]])
        self.assertAlmostEqual(s["mode_share"], 0.75)
        self.assertEqual(s["status"], "collapsed:constant")

    def test_empty(self):
        self.assertEqual(collapse_stats([[], [], ["a"]], threshold=0.6)["status"], "collapsed:empty")

    def test_personalised(self):
        s = collapse_stats([["1"], ["2"], ["3"]])
        self.assertEqual(s["status"], "personalised")
        self.assertAlmostEqual(s["gini_at_k"], 0.0)


class TestHeuristics(unittest.TestCase):
    def setUp(self):
        import collections
        self.train = [Query(ego="u", slots=[["a", "b"], ["b", "c"]], truth=["c", "d"]),
                      Query(ego="v", slots=[["c", "d"]], truth=["d", "e"])]
        self.ctx = H.HeuristicContext(self.train, collections.Counter({"d": 5, "c": 3, "e": 1}))
        self.q = Query(ego="w", slots=[["a"], ["a", "c"], []], truth=["c", "d"])

    def test_last_slot(self):
        self.assertEqual(H.last_slot(self.q, self.ctx), ["a", "c"])

    def test_recency_frequency(self):
        self.assertEqual(H.recency_frequency(self.q, self.ctx), ["a", "c"])  # same slot, a more frequent

    def test_ego_pop(self):
        self.assertEqual(H.ego_pop(self.q, self.ctx)[0], "a")

    def test_global_pop_excludes_ego(self):
        q = Query(ego="d", slots=[["a"]], truth=["c"])
        self.assertNotIn("d", H.global_pop(q, self.ctx))

    def test_cooccur_only_unseen(self):
        r = H.co_occur(self.q, self.ctx)
        self.assertTrue(set(r).isdisjoint(self.q.seen))
        self.assertIn("d", r)
        # b co-occurs with a and with c; d with c twice -> both score 2, e never co-occurs
        self.assertEqual(set(r[:2]), {"b", "d"})
        self.assertNotIn("e", r)

    def test_repeat_then_pop(self):
        r = H.repeat_then_pop(self.q, self.ctx)
        self.assertEqual(r[:2], ["a", "c"])
        self.assertEqual(r[2], "d")

    def test_policy_selected_on_val_only(self):
        pol, scores = H.select_size_policy("recency_frequency", [self.q], self.ctx)
        self.assertIn(pol, H.POLICIES["recency_frequency"])
        self.assertEqual(set(scores), set(H.POLICIES["recency_frequency"]))


class TestStats(unittest.TestCase):
    def test_mean_ci(self):
        m, lo, hi = mean_ci([1, 2, 3])
        self.assertAlmostEqual(m, 2)
        self.assertLess(lo, 2)
        self.assertGreater(hi, 2)

    def test_sign_and_paired(self):
        self.assertAlmostEqual(sign_test([1, 1, 1, 1, 1]), 0.0625)
        ps = paired_summary([2, 3, 4], [1, 1, 1])
        self.assertEqual(ps["wins"], 3)
        self.assertAlmostEqual(ps["delta"], 2)

    def test_holm(self):
        self.assertEqual(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])


if __name__ == "__main__":
    unittest.main()
