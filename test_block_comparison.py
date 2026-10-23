"""Check cross-block attribution against the original independent artifacts."""
from pathlib import Path
import json
import unittest
import pandas as pd
import numpy as np
from sim_08_block_comparison import BANKS, FORECASTS, paired_summary

ROOT=Path(__file__).resolve().parent


class BlockComparisonTests(unittest.TestCase):
    def test_seed_banks_and_forecasts_are_crossed_without_repairing(self):
        f=pd.read_csv(ROOT/'results/block_comparison_trials.csv')
        self.assertEqual(len(f),110*3)
        self.assertFalse(f.duplicated(['bank','trial','forecast']).any())
        for bank,seeds in BANKS.items():
            g=f[f.bank==bank]
            self.assertEqual(set(g.forecast),set(FORECASTS))
            for trial,rows in g.groupby('trial'):
                self.assertEqual(rows.scenario_seed.tolist(),[seeds[trial]]*3)
                self.assertEqual(rows.hysteresis_hypoxia.nunique(),1)

    def test_map_diagonal_reproduces_original_saved_trials(self):
        f=pd.read_csv(ROOT/'results/block_comparison_trials.csv')
        new=f[(f.bank=='map30')&(f.forecast=='map30')].set_index('trial')
        old=pd.read_csv(ROOT/'results/transfer_boundary_trials.csv')
        old=old[old.gain==.7].pivot(index='trial',columns='policy',values='hypoxia')
        np.testing.assert_allclose(new.sort_index().difference,(old.proposed-old.local_threshold).sort_index(),atol=1e-12)
        r=paired_summary([2,2,2],5)
        self.assertEqual(r['mean'],2)
        self.assertEqual(r['ci95'],[2,2])


if __name__=='__main__':unittest.main()
