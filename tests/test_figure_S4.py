"""Check S4 averaging, plotted coordinates and standalone generation."""
import csv
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from scripts import make_figure_S4 as s4


def copy_inputs(folder):
    for name in ("figure_4/provenance.json", s4.EMPIRICAL, s4.SIMULATIONS):
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(s4.DATA / name, path)


class FigureS4Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = s4.load_data()

    def test_nested_means_and_statistics(self):
        with (s4.DATA / s4.SIMULATIONS).open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 180)
        self.assertEqual(np.count_nonzero(self.data["empirical"] < .35), 6)
        expected = [
            (1, .9357454295374585, .04090239382388824, .04720063987455557),
            (3, .9667024598225022, .03456679280791855, .03979582781760593),
            (5, .9776363855743332, .032335761095043235, .038048092829105325),
        ]
        for k, (n, r, mae, rmse) in enumerate(expected):
            means = [math.fsum(float(row[f"realization_{i}"]) for i in range(1, n+1)) / n
                     for row in rows]
            np.testing.assert_allclose(self.data["means"][k], means, atol=1e-15, rtol=0)
            stats = self.data["metrics"][k]
            self.assertEqual((stats["realizations"], stats["ROIs"]), (n, 180))
            np.testing.assert_allclose([stats["Pearson_r"], stats["MAE"], stats["RMSE"]],
                                       [r, mae, rmse], atol=1e-12, rtol=0)

    def test_all_points_colors_and_labels(self):
        with s4.plt.rc_context(s4.STYLE):
            fig = s4.draw(self.data)
        self.addCleanup(s4.plt.close, fig)
        with (s4.DATA / s4.SIMULATIONS).open(encoding="utf-8", newline="") as handle:
            gains = [float(row["actual_gain"]) for row in csv.DictReader(handle)]
        labels = ["r = 0.936\nMAE = 0.041", "r = 0.967\nMAE = 0.035", "r = 0.978\nMAE = 0.032"]
        self.assertEqual(len(fig.axes), 4)
        for k, ax in enumerate(fig.axes[:3]):
            points = ax.collections[0]
            self.assertEqual(points.get_offsets().shape, (180, 2))
            np.testing.assert_array_equal(points.get_offsets()[:, 0], self.data["means"][k])
            np.testing.assert_array_equal(points.get_offsets()[:, 1], self.data["empirical"])
            np.testing.assert_array_equal(points.get_array(), gains)
            self.assertEqual(points.get_clim(), (min(gains), max(gains)))
            self.assertEqual(points.get_cmap().name, "viridis")
            self.assertEqual(ax.get_xlim(), (.25, .70))
            self.assertEqual(ax.get_ylim(), (.25, .70))
            self.assertEqual(len(ax.lines), 1)
            np.testing.assert_array_equal(ax.lines[0].get_xdata(), ax.lines[0].get_ydata())
            self.assertIn(labels[k], [text.get_text() for text in ax.texts])

    def test_modified_table_and_duplicate_roi_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            copy_inputs(folder)
            path = folder / s4.SIMULATIONS
            lines = path.read_text(encoding="utf-8").splitlines()
            lines[-1] = lines[1]
            path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "checksum"):
                s4.load_data(folder)
            meta_path = folder / "figure_4/provenance.json"
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            meta["sha256"][s4.SIMULATIONS] = hashlib.sha256(path.read_bytes()).hexdigest()
            meta_path.write_text(json.dumps(meta), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "unique ROI"):
                s4.load_data(folder)

    def test_standalone_replay(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "checkout"
            script = root / "scripts/make_figure_S4.py"
            script.parent.mkdir(parents=True)
            shutil.copyfile(s4.__file__, script)
            copy_inputs(root / "data")
            subprocess.run([sys.executable, str(script), "--output-dir", "plots",
                            "--formats", "png,svg"], cwd=temp, check=True, capture_output=True)
            out = Path(temp) / "plots"
            self.assertEqual({p.name for p in out.iterdir()},
                             {"figure_S4.png", "figure_S4.svg", "source_data.csv", "verification.json"})
            report = json.loads((out / "verification.json").read_text(encoding="utf-8"))
            self.assertEqual(report["statistics"], self.data["metrics"])
            self.assertEqual(report["realization_sets"], [[1], [1, 2, 3], [1, 2, 3, 4, 5]])
            with (out / "source_data.csv").open(encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual([int(row["ROI_zero_based"]) for row in rows], list(range(180)))
            for k, n in enumerate((1, 3, 5)):
                values = [float(row[f"simulated_mean_{n}"]) for row in rows]
                np.testing.assert_array_equal(values, self.data["means"][k])
