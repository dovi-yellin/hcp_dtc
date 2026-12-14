"""Verify the selected Figure 7 target, plotting values and standalone replay."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from scripts import make_figure_7 as f7


class Figure7Tests(unittest.TestCase):
    def test_calibration_support_and_archived_scores(self):
        d = f7.load_data()
        p = d['provenance']
        self.assertEqual(p['selected_cohort'], 'original20')
        self.assertEqual(p['model']['tau_ms'], 120)
        self.assertEqual(p['model']['connection_probability'], .04)
        self.assertEqual(p['model']['kappa'], 66.69125736849384)
        self.assertAlmostEqual(p['model']['simulation_fit_R2'], .9946127974836101)
        for cohort, count in [('original20', 6618), ('additional40', 12989)]:
            self.assertEqual(d['bins'][cohort]['cells'].sum(), count)
        self.assertAlmostEqual(p['cohorts']['original20']['models']['rational']['mean_MAE'], .05052207974551533)
        self.assertAlmostEqual(p['cohorts']['additional40']['models']['rational']['mean_MAE'], .04809955131320602)
        c = d['calibration']
        expected = 1 / (1 + p['model']['kappa'] * c[:,0])
        np.testing.assert_allclose(f7.rational_from_falff(c[:,1], c, p['model']['kappa']), expected, atol=1e-15)
        outside = [c[0,1]-.001, c[-1,1]+.001, np.nan]
        self.assertTrue(np.isnan(f7.rational_from_falff(outside, c, p['model']['kappa'])).all())
        midpoint = (c[0,1] + c[1,1])/2
        geometric_margin = np.sqrt(c[0,0]*c[1,0])
        self.assertAlmostEqual(float(f7.rational_from_falff(midpoint, c, p['model']['kappa'])),
                               1/(1+p['model']['kappa']*geometric_margin))

    def test_plotted_values_and_removed_note(self):
        d = f7.load_data()
        f7.configure_plotting()
        fig, ax = f7.plt.subplots()
        try:
            b = d['bins']['original20']
            f7.heldout_axis(ax, dict(bins=b), d['provenance']['model']['fALFF_support'], False)
            for label, key in [('Linear regression','linear_regression'), ('Model','rational')]:
                line = next(line for line in ax.lines if line.get_label() == label)
                np.testing.assert_array_equal(line.get_xdata(), b['mean_fALFF'])
                np.testing.assert_array_equal(line.get_ydata(), b[key])
            observed = ax.containers[0]
            np.testing.assert_array_equal(observed.lines[0].get_ydata(), b['observed'])
            segments = observed.lines[2][0].get_segments()
            np.testing.assert_allclose([s[1,1]-s[0,1] for s in segments], 2*b['observed_sem'], atol=1e-15)
            self.assertEqual(ax.get_ylabel(), 'rFCD peak deviation\nfrom ROI mean')
            self.assertFalse(any('Full-range' in text.get_text() for text in ax.texts))
            self.assertEqual(sum(line.get_linestyle() == ':' for line in ax.lines), 2)
        finally:
            f7.plt.close(fig)

    def test_changed_source_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp) / 'data'
            shutil.copytree(f7.DATA, folder)
            with (folder / 'original20_bins.csv').open('ab') as f:
                f.write(b'\n')
            with self.assertRaisesRegex(ValueError, 'checksum'):
                f7.load_data(folder)

    def test_standalone_replay_without_private_dependencies(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            (folder / 'scripts').mkdir()
            shutil.copyfile(f7.__file__, folder / 'scripts/make_figure_7.py')
            shutil.copytree(f7.DATA, folder / 'data/figure_7')
            result = subprocess.run([sys.executable, str(folder / 'scripts/make_figure_7.py'),
                '--cohort', 'both', '--formats', 'png,svg,pdf'], cwd=temp, text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
            out = folder / 'figures/figure_7'
            record = json.loads((out / 'verification.json').read_text())
            self.assertEqual([r['cells'] for r in record['cohorts']], [6618,12989])
            self.assertFalse(record['range_note_shown'])
            self.assertTrue(record['no_fit_prediction_or_rescoring'])
            self.assertEqual(len(record['files_sha256']), 12)
            for name, digest in record['files_sha256'].items():
                self.assertEqual(hashlib.sha256((out / name).read_bytes()).hexdigest(), digest)
            svg = (out / 'figure_7.svg').read_text()
            self.assertNotIn('Full-range fit', svg)
            self.assertIn('Mean rFCD peak', svg)
            self.assertIn('Linear regression', svg)


if __name__ == '__main__':
    unittest.main()
