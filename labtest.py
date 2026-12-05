#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Testes automatizados do lab_exact_coverage.py — execute: python -m unittest -v."""

import unittest
import lab_exact_coverage as lab


class TestExactCoverageLab(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pool = lab.generate_random_candidates(80, seed=20261205)
        cls.history = [cls.pool[0], cls.pool[1]]

    def test_universe_size(self):
        self.assertEqual(lab.TOTAL_OUTCOMES, 3_268_760)

    def test_mask_roundtrip(self):
        game = tuple(range(1, 16))
        self.assertEqual(lab.mask_to_game(lab.game_to_mask(game)), game)

    def test_unranking_edges(self):
        self.assertEqual(lab.unrank_combination(0), tuple(range(1, 16)))
        self.assertEqual(lab.unrank_combination(lab.TOTAL_OUTCOMES - 1), tuple(range(11, 26)))

    def test_historical_filter_only_exact_duplicates(self):
        accepted, audit = lab.historical_filter(self.pool, self.history)
        self.assertNotIn(self.pool[0], accepted)
        self.assertNotIn(self.pool[1], accepted)
        self.assertEqual(audit["historical_exact_exclusions"], 2)
        self.assertLessEqual(audit["max_intersection_accepted_vs_history"], 14)

    def test_all_generators_return_distinct_valid_games(self):
        for method in ("random", "pair", "pair_adaptive", "joint", "exact_coverage"):
            with self.subTest(method=method):
                result = lab.generate_portfolio(method, self.pool, 5, 42)
                self.assertEqual(len(result.portfolio), 5)
                self.assertEqual(len(set(result.portfolio)), 5)
                for game in result.portfolio:
                    self.assertEqual(len(game), 15)
                    self.assertEqual(len(set(game)), 15)
                    self.assertTrue(all(1 <= n <= 25 for n in game))

    def test_exact_coverage_uses_full_universe_on_small_pool(self):
        portfolio, meta = lab.coverage_greedy_generator(self.pool[:10], 2, 7, exact_limit=10)
        self.assertEqual(len(portfolio), 2)
        self.assertEqual(meta["selection_evaluation"], "exact")
        self.assertEqual(meta["selection_outcomes"], lab.TOTAL_OUTCOMES)

    def test_sampled_coverage_is_labelled_sampled(self):
        _, meta = lab.coverage_greedy_generator(self.pool, 2, 7, exact_limit=10, sample_size=5000)
        self.assertEqual(meta["selection_evaluation"], "sampled")
        self.assertEqual(meta["selection_outcomes"], 5000)

    def test_exhaustive_one_game_matches_hypergeometric(self):
        game = tuple(range(1, 16))
        result = lab.evaluate_exhaustive([game], block_size=100_000)
        theoretical = sum(
            __import__("math").comb(15, k) * __import__("math").comb(10, 15-k)
            for k in range(11, 16)
        ) / lab.TOTAL_OUTCOMES
        self.assertEqual(result["outcomes_evaluated"], lab.TOTAL_OUTCOMES)
        self.assertAlmostEqual(result["probability_at_least_one_game"]["11"], theoretical, places=12)

    def test_threshold_probabilities_are_monotone(self):
        result = lab.evaluate_exhaustive([self.pool[5], self.pool[6]], block_size=100_000)
        p = [result["probability_at_least_one_game"][str(k)] for k in range(11, 16)]
        self.assertEqual(p, sorted(p, reverse=True))


if __name__ == "__main__":
    unittest.main(verbosity=2)
