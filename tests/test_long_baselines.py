"""python -m unittest discover -s tests -p test_long_baselines.py -v"""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts import run_long_baselines as b


class Protocol(unittest.TestCase):
    def setUp(self):
        self.y = 3 + np.arange(7588, dtype=float) / 10000
        self.dates = pd.Series(pd.date_range("2001-01-01", periods=len(self.y)))
        self.ctx = b.context("Exchange", 720, self.dates, self.y)

    def test_grade(self):
        expected = [(30,15,8,4), (30,15,8,4), (120,60,34,16),
                    (120,60,34,16), (109,54,31,14), (15,7,4,2)]
        actual = [tuple(len(b.origins(n, h)) for h in b.HORIZONS) for n in b.SIZES.values()]
        self.assertEqual(expected, actual)
        self.assertEqual(sum(map(sum, actual)), 810)
        self.assertEqual(self.ctx.ids, [6069, 6789])
        self.assertEqual([b.engine.seasonal_period_for_group(d) for d in b.SIZES],
                         [24, 24, 96, 96, 144, 7])

    def test_futuro_fora_do_ajuste(self):
        for i in self.ctx.ids:
            x = self.y.copy()
            x[i:] = -1234.
            c = b.context("Exchange", 720, self.dates, x)
            a = b.job(c, "Theta", [i], 1)
            self.assertEqual(a, b.job(self.ctx, "Theta", [i], 1))
            self.assertEqual(len(a["tasks"][0]["history"]), i)

    def test_escalas(self):
        c = self.ctx
        i = c.ids[0]
        truth = c.y[i:i+c.h]
        pred = truth + .1
        r = b.score(c, i, pred)
        scale = np.std(c.y[:4552])
        self.assertAlmostEqual(r["MAE"], .1/scale)
        self.assertAlmostEqual(r["MSE"], (.1/scale)**2)
        self.assertAlmostEqual(r["sMAPE_pct"], np.mean(20/(truth + pred)))

    def test_previsao_invalida(self):
        for pred in [[], np.zeros(719), np.zeros(721), np.full(720, np.inf), np.full(720, np.nan)]:
            with self.assertRaises(ValueError):
                b.score(self.ctx, 6069, pred)

    def test_assinatura(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "Exchange.csv"
            pd.DataFrame({"date":self.dates,"OT":self.y}).to_csv(file, index=False)
            with self.assertRaises(ValueError):
                b.read_series(file, "Exchange")

    def test_falha_retomada_e_resumo(self):
        c = self.ctx
        calls = []
        def simulate(run, job, rows):
            b.m3.atomic(run.output / "r_versions.json", json.dumps({"forecast": "simulado"}))
            with (run.output / "runs.jsonl").open("a") as log:
                for task in job["tasks"]:
                    k = (task["series_id"], task["models"][0])
                    calls.append(k)
                    row = dict(series_id=k[0], model=k[1], status="OK", prediction=[2.]*720)
                    if len(calls) == 2:
                        row = dict(series_id=k[0], model=k[1], status="ERROR", error="falha")
                    rows[k] = row
                    log.write(json.dumps(row) + "\n")

        with tempfile.TemporaryDirectory() as tmp, patch.object(b.m3, "run_r", simulate), \
                patch.object(b, "read_series", return_value=(self.dates, self.y)):
            a = b.options(["--output", tmp])
            b.fit(a, c, "Theta")
            detail, cov = b.reports(a)
            bad = cov[cov.Status == "INCOMPLETO"]
            self.assertEqual(len(bad), 1)
            self.assertTrue(bad.MSE.isna().all())
            self.assertEqual((detail.status == "ERROR").sum(), 1)
            b.fit(a, c, "Theta")
            b.fit(a, c, "Theta")
            self.assertEqual([k[0] for k in calls], ["6069","6789","6789"])
            detail, cov = b.main(["--output", tmp, "--summary_only"])
            self.assertEqual(len(calls), 3)
            self.assertEqual((cov.Status == "OK").sum(), 1)
            self.assertEqual(len(pd.read_csv(Path(tmp)/"resumo.csv")), 1)
            self.assertEqual(len(pd.read_csv(Path(tmp)/"perdas_por_origem.csv")), 2)


if __name__ == "__main__":
    unittest.main()
