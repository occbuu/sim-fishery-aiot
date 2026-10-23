import math
import unittest
import numpy as np
from anomaly import DiagnosticMonitor, ResidualDetector, ManagedAlarm, persistence
from sim_05_anomaly_cost import trajectory, costs
from sim_06_control_robustness import tou_rates, Supervisor, pond, bank_state_for_capacity


class DiagnosticsTests(unittest.TestCase):
    def test_fixed_speed_bank_staging_matches_ideal_excitation(self):
        self.assertEqual(bank_state_for_capacity(.5),(True,False))
        self.assertEqual(bank_state_for_capacity(1.),(True,True))
        with self.assertRaises(ValueError):bank_state_for_capacity(.7)

    def test_persistence_drops_an_isolated_spike(self):
        self.assertFalse(persistence([0,0,1,0,0,0]).any())

    def test_impulse_and_echo_reset(self):
        m=ManagedAlarm(10.)
        self.assertTrue(m.update(20.)[0])
        self.assertFalse(m.update(-20.)[0])
        self.assertFalse(m.update(0.)[0])
        self.assertEqual(m.pos+m.neg,0.)

    def test_critical_bypasses_debounce_and_cooldown(self):
        m=ManagedAlarm(10.)
        m.update(20.)
        alarm,notice=m.update(0.,hard=True)
        self.assertTrue(alarm and notice)
        self.assertFalse(m.update(0.,hard=True)[1])

    def test_advisory_recovers_after_quiet(self):
        m=ManagedAlarm(10.)
        for _ in range(5): state=m.update(0.,True)
        self.assertTrue(state[0])
        for _ in range(5): state=m.update(0.,False)
        self.assertFalse(state[0])

    def test_tou_boundaries_and_sunday(self):
        np.testing.assert_equal(tou_rates([0,5.999,6,17.499,17.5,22.499,22.5]),
                                [1300,1300,1987,1987,3640,3640,1987])
        self.assertEqual(tou_rates([18],start_weekday=6)[0],1987)
        self.assertEqual(tou_rates([23],schedule='2025')[0],1300)

    def test_veto_and_invalid_protection(self):
        m=Supervisor(np.full(10,28.))
        self.assertEqual(m(1,3.5,0,-1.,0,0),1)
        self.assertEqual(m(2,float('nan'),0,0.,0,1),1)

    def test_rollout_identity_hook(self):
        sc=pond.draw_scenario(np.random.default_rng(42),'positive')
        a=pond.rollout(sc,'local_threshold',14,None)
        b=pond.rollout(sc,'local_threshold',14,None,lambda k,y,u,bias,diag,prev:u)
        for key in ('x','y','u','b_hat'):
            np.testing.assert_array_equal(a[key],b[key])

    def test_unmixed_bottom_is_not_surface_safety(self):
        sc=pond.draw_scenario(np.random.default_rng(42),'none',drift_rate0=0.)
        sc['two_layer_exchange']=0.
        out=pond.rollout(sc,'local_threshold',14,None)
        self.assertGreater(out['bottom_hypoxia_hours'],out['hypoxia_hours'])

    def test_invalid_never_healthy(self):
        self.assertIn('invalid_measurement', DiagnosticMonitor().update(math.nan,1,5))

    def test_load_grace_and_hypoxia_independent(self):
        m=DiagnosticMonitor()
        self.assertNotIn('actuator_no_load_suspected',m.update(2.,1,0))
        self.assertIn('hypoxia_protection_request',m.update(2.,1,0))
        self.assertIn('actuator_no_load_suspected',m.update(2.,1,0))

    def test_stuck_and_off_current(self):
        m=DiagnosticMonitor()
        for _ in range(12): r=m.update(5.,0,5.)
        self.assertIn('sensor_stuck_suspected',r)
        self.assertIn('contactor_stuck_on_suspected',r)

    def test_stale_battery_and_overcurrent(self):
        m=DiagnosticMonitor()
        for _ in range(3): r=m.update(5.,1,10.,10.,601.)
        self.assertTrue({'stale_telemetry','battery_low','overcurrent_suspected'} <= set(r))

    def test_residual_causality(self):
        train=trajectory(1); test=trajectory(2)
        model=ResidualDetector().fit(*train[:3])
        y=test[0].copy()
        a=model.scores(y,*test[1:3])
        y[1000:]+=20
        b=model.scores(y,*test[1:3])
        for x,z in zip(a,b): np.testing.assert_array_equal(x[:1000],z[:1000])

    def test_shared_cost_and_discount(self):
        rows=costs()
        for profile in ('Starter','Serviceable'):
            a,b,c=[r for r in rows if r['profile']==profile]
            self.assertGreater(a['installed_vnd'],b['installed_vnd'])
            self.assertGreater(b['installed_vnd'],c['installed_vnd'])
            self.assertLess(a['tco5_vnd'],a['installed_vnd']+5*a['annual_vnd'])


if __name__=='__main__': unittest.main()
