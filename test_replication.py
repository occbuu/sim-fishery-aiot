"""Regression checks for the saved replication and its paired summaries."""
from pathlib import Path
import json
import unittest
import numpy as np
import pandas as pd
from sim_09_replication import summarize, BANKS, GAINS, N, SEED

ROOT=Path(__file__).resolve().parent

class ReplicationTests(unittest.TestCase):
    def test_new_seed_banks_are_disjoint_from_original_banks(self):
        new={SEED+bank+i for bank in BANKS for i in range(N)}
        old=json.loads((ROOT/'results/block_comparison_summary.json').read_text())['scenario_seeds']
        self.assertEqual(len(new),len(BANKS)*N)
        self.assertFalse(new.intersection(s for bank in old.values() for s in bank))

    def test_saved_pairing_and_reported_mean_survive_row_shuffle(self):
        frame=pd.read_csv(ROOT/'results/replication_trials.csv')
        self.assertEqual(len(frame),len(BANKS)*len(GAINS)*N*2)
        self.assertFalse(frame.duplicated(['bank','gain','trial','policy']).any())
        self.assertTrue(frame.groupby(['bank','gain','trial']).seed.nunique().eq(1).all())
        self.assertTrue(frame.groupby(['bank','trial']).seed.nunique().eq(1).all())
        _,pooled=summarize(frame.sample(frac=1,random_state=41))
        saved=json.loads((ROOT/'results/replication_summary.json').read_text())['pooled']
        for actual,expected in zip(pooled,saved):
            self.assertEqual(actual['n'],300)
            for field in ('mean','monte_carlo_se','energy_difference','fraction_more_hypoxia'):
                self.assertAlmostEqual(actual[field],expected[field],places=11)
            np.testing.assert_allclose(actual['ci95'],expected['ci95'],atol=1e-11)

    def test_missing_partner_is_rejected(self):
        frame=pd.read_csv(ROOT/'results/replication_trials.csv').iloc[1:]
        with self.assertRaises(AssertionError):summarize(frame)

if __name__=='__main__':unittest.main()
