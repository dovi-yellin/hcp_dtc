"""Check the Figure 4 inputs, plotted values and standalone command."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from scripts import make_figure_4 as f4


class Figure4Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = f4.load_data()
        cls.stats = f4.summarize(cls.data)
        with f4.plt.rc_context(f4.STYLE):
            cls.fig = f4.draw(cls.data, cls.stats)
        cls.addClassCleanup(f4.plt.close, cls.fig)

    def test_ranks_and_pooled_fit(self):
        a = self.fig.axes[0]
        ranks = np.arange(1, 181)
        for line, values in zip(a.lines[:2], self.data["empirical"].reshape(2, 180)):
            np.testing.assert_array_equal(line.get_xdata(), ranks)
            np.testing.assert_array_equal(line.get_ydata(), -np.sort(-values))
        np.testing.assert_allclose(a.lines[2].get_ydata(),
                                   .5927855149562031 - .001310683667555395 * ranks,
                                   atol=1e-10, rtol=0)

    def test_individual_draws_and_full_grid_guides(self):
        b, c = self.fig.axes[1:3]
        self.assertEqual(len(b.collections), 1)
        self.assertEqual(len(c.collections), 4)
        self.assertEqual((c.get_xscale(), c.get_yscale()), ("log", "log"))
        np.testing.assert_array_equal(b.collections[0].get_offsets(), c.collections[0].get_offsets())
        np.testing.assert_array_equal(b.lines[0].get_ydata(), self.data["means"][20])
        # Each row gives tau, power-law amplitude, exponent and finite-range R².
        reference = [
            (20, .19180626884008228, .22733509925492285, .86369748984),
            (60, .19886431786916156, .24428497035982358, .96879909202),
            (120, .22799804244213046, .1931557454279399, .95485726096),
            (200, .2635008782802407, .12811190030526373, .86176172741),
        ]
        self.assertEqual(self.stats["C"]["finite_range_gain_count"], 40)
        for i, (tau, amplitude, alpha, r2) in enumerate(reference):
            offsets = c.collections[i].get_offsets()
            self.assertEqual(offsets.shape, (180, 2))
            np.testing.assert_array_equal(offsets[:, 0], np.tile(self.data["dot_margins"], 3))
            np.testing.assert_array_equal(offsets[:, 1], self.data["dots"][tau].ravel())
            guide, power = c.lines[2*i:2*i+2]
            x = power.get_xdata()
            np.testing.assert_allclose(x[[0, -1]], [.003, .3])
            np.testing.assert_allclose(power.get_ydata(), amplitude * x**-alpha, rtol=1e-12)
            coeff = self.stats["C"]["full_grid_fits"][tau]["log_quadratic_coefficients"]
            np.testing.assert_allclose(guide.get_ydata(), 10**np.polyval(coeff, np.log10(x)))
            self.assertAlmostEqual(self.stats["C"]["finite_range_fits"][tau]["log_R2"], r2, places=8)

    def test_lh_calibration(self):
        metrics = self.stats["D"]
        self.assertEqual(metrics["excluded_ROI_indices"], [92, 109, 117, 119, 121, 134])
        self.assertEqual(metrics["ROIs"], 174)
        self.assertAlmostEqual(metrics["Pearson_r"], .9808512016287172, places=12)
        self.assertAlmostEqual(metrics["MAE"], .03259441940020239, places=12)
        self.assertAlmostEqual(metrics["RMSE"], .03839777613917646, places=12)
        d = self.fig.axes[3]
        points = d.collections[0]
        keep = self.data["lh"] >= .35
        expected = np.column_stack([self.data["simulated"][keep], self.data["lh"][keep]])
        np.testing.assert_array_equal(points.get_offsets(), expected)
        np.testing.assert_array_equal(points.get_array(), self.data["gain"][keep])
        self.assertEqual(points.get_cmap().name, "viridis")
        self.assertIn("174 LH ROIs\nMean of 5 realizations\nr = 0.981\nMAE = 0.033",
                      [label.get_text() for label in d.texts])

    def test_standalone_and_checksum(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "checkout"
            script = root / "scripts" / "make_figure_4.py"
            script.parent.mkdir(parents=True)
            shutil.copyfile(f4.__file__, script)
            for name in ["figure_4/provenance.json", *self.data["sha256"]]:
                dest = root / "data" / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(f4.DATA / name, dest)
            subprocess.run([sys.executable, str(script), "--output-dir", "plots", "--formats", "png"],
                           cwd=temp, check=True, capture_output=True)
            out = Path(temp) / "plots"
            self.assertEqual({p.name for p in out.iterdir()}, {"figure_4_AD.png", "verification.json"})
            report = json.loads((out / "verification.json").read_text(encoding="utf-8"))
            self.assertEqual(report["D"], self.stats["D"])
            self.assertEqual(report["C"]["dots_per_tau"], dict.fromkeys(["20", "60", "120", "200"], 180))
            with (root / "data/figure_S3/tau120_network_means.csv").open("ab") as handle:
                handle.write(b"\n")
            with self.assertRaisesRegex(ValueError, "checksum"):
                f4.load_data(root / "data")
