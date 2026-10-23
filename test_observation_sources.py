"""Keep visualized public pairs consistent with the original source audit."""
from pathlib import Path
import json,sys,unittest
import numpy as np

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'DataOpen'))
from analyze_open_boundaries import flyover


class PublicObservationTests(unittest.TestCase):
    def test_optional_pair_export_preserves_the_existing_audit(self):
        saved=json.loads((ROOT.parent/'DataOpen/results/open_boundary_summary.json').read_text())['fwi_flyover']
        self.assertEqual(flyover(),saved)
        exported=flyover(include_pairs=True)
        pairs=exported.pop('pairs')
        self.assertEqual(exported,saved)
        self.assertEqual(len(pairs),48)
        self.assertEqual(len({p['pond'] for p in pairs}),17)

    def test_signed_difference_is_monitor_minus_reference_not_absolute(self):
        pairs=flyover(include_pairs=True)['pairs']
        values=np.array([p['monitor_do']-p['reference_do'] for p in pairs])
        np.testing.assert_allclose(values,[p['signed_do'] for p in pairs])
        self.assertAlmostEqual(float(np.median(values)),-.24)
        self.assertAlmostEqual(float(np.median(abs(values))),.66)


if __name__=='__main__':unittest.main()
