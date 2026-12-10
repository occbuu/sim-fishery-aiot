"""Regression and causal-interface checks for opt-in revision scenarios."""
import unittest
import numpy as np
import pandas as pd
import sim_02_do_drift_control as p
from schedule import predawn_active

class RevisionTests(unittest.TestCase):
    def test_predawn_clock_keeps_all_67_slots_on_each_day(self):
        # Regression for dropping a boundary sample through floating hour modulo.
        for day in range(30):
            active=[k for k in range(day*288,(day+1)*288) if predawn_active(k,67)]
            self.assertEqual(len(active),67)
            self.assertEqual(active[0]%288,5)
            self.assertEqual(active[-1]%288,71)
    @classmethod
    def setUpClass(cls):cls.coef=p.train_clean_ar(p.SEED)[0]
    def test_submitted_replication_draw_is_unchanged(self):
        old=pd.read_csv(p.ROOT/'results/replication_trials.csv')
        old=old[(old.gain==.7)&(old.bank==12000)&(old.trial==0)]
        for _,row in old.iterrows():
            sc=p.draw_scenario(np.random.default_rng(int(row.seed)),'positive',k_aer_scale=.7,perturb_gain=False)
            result=p.rollout(sc,row.policy,14,self.coef)
            self.assertAlmostEqual(result['hypoxia_hours'],row.hypoxia,places=10)
            self.assertAlmostEqual(result['energy_kwh'],row.energy,places=10)
    def test_estimator_oracle_does_not_change_hysteresis_plant(self):
        sc=p.draw_scenario(np.random.default_rng(20262210),'positive',k_aer_scale=.7,perturb_gain=False)
        a=p.rollout(sc,'local_threshold',14,self.coef)
        b=p.rollout(dict(sc,estimator_k_aer=sc['k_aer_true']),'local_threshold',14,self.coef)
        np.testing.assert_array_equal(a['x'],b['x'])
        np.testing.assert_array_equal(a['u'],b['u'])
    def test_bottom_probe_preserves_same_exogenous_inputs(self):
        sc=p.draw_scenario(np.random.default_rng(20264021),'positive',perturb_gain=False);sc['two_layer_exchange']=.2
        before=sc['proc_noise'].copy();a=p.rollout(sc,'local_threshold',14,self.coef)
        b=p.rollout(dict(sc,probe_depth='bottom'),'local_threshold',14,self.coef)
        np.testing.assert_array_equal(before,sc['proc_noise'])
        self.assertLess(b['bottom_hypoxia_hours'],a['bottom_hypoxia_hours'])
        self.assertGreater(b['aer_hours'],a['aer_hours'])

if __name__=='__main__':unittest.main()
