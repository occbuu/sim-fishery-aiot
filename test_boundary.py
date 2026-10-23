"""Check pairing integrity of the independently seeded response map."""
import unittest
from pathlib import Path
import pandas as pd
from sim_07_transfer_boundary import summarize


class BoundaryTests(unittest.TestCase):
    def test_saved_grid_is_complete_and_paired(self):
        f=pd.read_csv(Path(__file__).parent/'results/transfer_boundary_trials.csv')
        self.assertEqual(len(f),17*30*3)
        self.assertEqual(f.groupby(['gain','trial']).policy.nunique().tolist(),[3]*(17*30))
        self.assertFalse(f.duplicated(['gain','trial','policy']).any())

    def test_summary_pairs_by_trial_not_row_order(self):
        f=pd.DataFrame([dict(gain=1,trial=i,policy=p,hypoxia=i+d,energy=i+2*d)
                        for i in range(4) for p,d in [('local_threshold',0),('proposed',2),('veto',-1)]])
        rows=summarize(f.sample(frac=1,random_state=1))
        self.assertEqual(rows[0]['hypoxia_difference_mean'],2)
        self.assertEqual(rows[1]['hypoxia_difference_mean'],-1)


if __name__=='__main__':unittest.main()
