"""python -m unittest discover -s tests -p test_m3_baselines.py -v"""
import json
import shutil
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts import run_m3_baselines as b


class Protocol(unittest.TestCase):
    def test_horizons_and_periods(self):
        self.assertEqual([b.GROUPS[g][:2] for g in ("monthly", "quarterly", "yearly", "other")],
                         [(18, 12), (8, 4), (6, 1), (8, 1)])
        self.assertEqual(sum(v[2] for v in b.GROUPS.values()), 3003)

    def test_inputs_blind_to_holdout(self):
        a = b.options([])
        data = {"N1402": ("MICRO", np.arange(50.), np.zeros(18), "a")}
        job = b.request(data, a, {})
        data["N1402"] = ("MICRO", np.arange(50.), np.full(18, 999999.), "b")
        self.assertEqual(job, b.request(data, a, {}))
        self.assertEqual(set(job["tasks"][0]), {"series_id", "history", "models"})
        self.assertEqual(len(job["tasks"][0]["history"]), 50)

    def test_metrics(self):
        s = b.score(np.array([1.,3.,5.,7.]), np.array([2., 0.]), np.array([4., 0.]), 2)
        expected = dict(MSE=2/5, MAE=1/np.sqrt(5), sMAPE_pct=100/3,
                        MSE_original=2., MAE_original=1., MASE=0.25)
        for col, val in expected.items():
            self.assertAlmostEqual(s[col], val)

    def test_constant_and_invalid(self):
        z = np.zeros(18)
        s = b.score(np.ones(48), z, z, 12)
        self.assertIsNone(s["MASE"])
        self.assertEqual(s["sMAPE_pct"], 0.)
        for val in [[], [0.]*19, [1.]*17, [np.inf]*18, [np.nan]*18]:
            with self.assertRaises(ValueError):
                b.score(np.ones(48), z, val, 12)

    def test_failure_is_not_replaced(self):
        a = b.options([])
        data = {s: ("MICRO", np.arange(50.), np.zeros(18), s) for s in ("A", "B")}
        rows = {(s, k): dict(status="OK", elapsed_s=1, prediction=[0.]*18)
                for s in data for k in a.models}
        rows["A", "auto.arima"] = dict(status="ERROR", error="convergência", elapsed_s=1)
        frame, preds = b.evaluate(data, a, rows)
        self.assertEqual(len(preds), 7 * 18)
        self.assertTrue(frame.loc[frame.status == "INCOMPLETO", "MSE"].isna().all())
        common = b.paired(frame, a.models)
        self.assertEqual(set(common.series_id), {"B"})
        self.assertEqual(len(common), 4)
        self.assertEqual(b.request(data, a, rows)["tasks"][0]["models"], ["auto.arima"])
        with self.assertRaises(ValueError):
            b.paired(pd.concat([frame,frame]), a.models)

    def test_resume_truncated_record_and_changed_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = b.options(["--output", tmp, "--resume"])
            b.previous_runs(a, {"h": 18})
            record = dict(series_id="N1402", model="Theta", status="OK")
            (Path(tmp)/"runs.jsonl").write_text(json.dumps(record)+"\n"+'{"unfinished"')
            self.assertEqual(b.previous_runs(a, {"h": 18})[("N1402","Theta")], record)
            with self.assertRaises(ValueError):
                b.previous_runs(a, {"h": 6})

    def test_broken_data(self):
        sample = ("X", "MICRO", np.arange(48.), np.arange(18.))
        a = b.options(["--source","prepared"])
        for bad in [[sample, sample], [sample[:3]+(np.ones(17),)],
                    [sample[:3]+(np.full(18, np.nan),)]]:
            with self.assertRaises(ValueError), patch.object(b, "source_rows", return_value=bad):
                b.load_data(a)

    @unittest.skipUnless(shutil.which("Rscript"), "Rscript ausente")
    def test_r_monthly_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            argv = ["--output", tmp, "--limit","1","--workers","1"]
            b.main(argv)
            files = Path(tmp)
            df = pd.read_csv(files/"predictions.csv")
            self.assertEqual(len(df), 72)
            history = next(iter(b.load_data(b.options(argv)).values()))[1]
            np.testing.assert_allclose(df[df.model == "SeasonalNaive"].forecast,
                                       np.resize(history[-12:],18))
            with patch.object(b.subprocess, "Popen", side_effect=AssertionError("Reajuste")):
                b.main(argv + ["--resume"])


if __name__ == "__main__":
    unittest.main()
