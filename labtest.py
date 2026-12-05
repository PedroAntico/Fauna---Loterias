#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Testes do Lab Exact Coverage v3. Execute: python -m unittest -v test_lab_exact_coverage.py"""
import math
import tempfile
import unittest
from pathlib import Path
import labconverge as lab


class TestLabExactCoverage(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pool = lab.generate_random_candidates(120, 20261205)
        cls.draw_masks = lab.sample_draw_masks(2500, 991)

    def test_universe_and_unranking(self):
        self.assertEqual(lab.TOTAL, 3_268_760)
        self.assertEqual(lab.unrank_combination(0), tuple(range(1, 16)))
        self.assertEqual(lab.unrank_combination(lab.TOTAL - 1), tuple(range(11, 26)))

    def test_masks_and_popcount(self):
        game = tuple(range(1, 16))
        self.assertEqual(int(lab.game_mask(game)).bit_count(), 15)
        self.assertEqual(int(lab.popcount32(lab.np.array([lab.game_mask(game)]))[0]), 15)

    def test_history_parser_header_and_malformed_row(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "history.csv"
            header = ["Concurso", "Data"] + [f"bola {i}" for i in range(1, 16)]
            valid = ["1", "01/01/2000"] + [str(i) for i in range(1, 16)]
            malformed = ["2", "02/01/2000", "1", "2", "3"]
            path.write_text(
                ";".join(header) + "\n" + ";".join(valid) + "\n" +
                ";".join(malformed) + "\n",
                encoding="utf-8",
            )
            history, audit = lab.load_history(path)
            self.assertEqual(history, [tuple(range(1, 16))])
            self.assertEqual(audit["history_rows_loaded"], 1)
            self.assertEqual(audit["history_rows_rejected"], 1)

    def test_history_parser_strict_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "history.csv"
            header = ["Concurso", "Data"] + [f"bola {i}" for i in range(1, 16)]
            malformed = ["2", "02/01/2000", "1", "2"]
            path.write_text(";".join(header) + "\n" + ";".join(malformed) + "\n")
            with self.assertRaises(ValueError):
                lab.load_history(path, strict=True)

    def test_historical_filter_only_exact_duplicates(self):
        first = tuple(range(1, 16))
        second = tuple(range(2, 17))
        candidate = tuple(range(1, 15)) + (16,)
        accepted, audit = lab.historical_filter(
            [first, candidate], [first, second]
        )
        self.assertEqual(accepted, [candidate])
        self.assertEqual(audit["historical_exact_exclusions"], 1)
        self.assertLessEqual(audit["max_intersection_accepted_vs_history"], 14)

    def test_all_generators_produce_valid_distinct_games(self):
        portfolios = [
            lab.random_generator(self.pool, 5, 3),
            lab.pair_adaptive_generator(self.pool, 5),
            lab.joint_generator(self.pool, 5),
            lab.coverage_greedy(self.pool, 5, self.draw_masks)[0],
        ]
        for portfolio in portfolios:
            self.assertEqual(len(portfolio), 5)
            self.assertEqual(len(set(portfolio)), 5)
            self.assertTrue(all(len(game) == 15 and len(set(game)) == 15 for game in portfolio))

    def test_local_search_preserves_portfolio_size_and_uniqueness(self):
        initial, _ = lab.coverage_greedy(self.pool, 5, self.draw_masks)
        improved, meta = lab.local_swap_search(
            self.pool, initial, 5, self.draw_masks, shortlist_size=25, max_passes=1
        )
        self.assertEqual(len(improved), 5)
        self.assertEqual(len(set(improved)), 5)
        self.assertGreaterEqual(meta["sampled_coverage_count"], 0)

    def test_hypergeometric_reference(self):
        p = sum(
            math.comb(15, hits) * math.comb(10, 15 - hits)
            for hits in range(11, 16)
        ) / lab.TOTAL
        self.assertAlmostEqual(p, 0.10588908332211604, places=14)


if __name__ == "__main__":
    unittest.main(verbosity=2)
