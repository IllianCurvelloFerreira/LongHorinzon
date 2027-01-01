"""Confere a identidade das séries e compara os métodos com os resultados do run_m3_linear."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.run_m3_baselines import METRICS, atomic, paired, summaries

FIELDS = ["series_id", "category", "group", "horizon", "model", "status", "fingerprint", *METRICS]


def read_linear(folder):
    scores = pd.read_csv(folder / "results.csv")
    by_seed = {}
    with (folder / "runs.jsonl").open(encoding="utf-8") as f:
        for line in f:
            run = json.loads(line)
            by_seed[run["series_id"], run["model"], run["seed"]] = run
    groups = {}
    for (sid, model, seed), run in by_seed.items():
        groups.setdefault((sid, model), []).append(run)
    fingerprints = []
    for row in scores.itertuples():
        runs = groups[row.series_id, row.model]
        ids = {r["fingerprint"] for r in runs}
        if len(ids) != 1 or row.group != runs[0]["group"]:
            raise ValueError(f"Históricos ou testes diferentes entre sementes em {row.series_id}.")
        if row.status == "OK":
            if (len(runs) != row.itr or
                    not all(r["status"] == "OK" and r["origins_valid"] == 1 and
                            r["refit_full_history"] and r["horizon"] == row.horizon for r in runs)):
                raise ValueError(f"Rodadas incompletas ou incompatíveis em {row.series_id}.")
            for col in METRICS:
                vals = [r[col] for r in runs]
                avg = np.mean(vals) if None not in vals else np.nan
                if not np.isclose(avg, getattr(row, col), equal_nan=True):
                    raise ValueError(f"Média por semente inconsistente em {row.series_id}, {col}.")
        fingerprints.append(ids.pop())
    scores["fingerprint"] = fingerprints
    return scores[FIELDS]


def compare(frames, output):
    full = pd.concat(frames, ignore_index=True)
    if full.group.nunique() != 1 or full.horizon.nunique() != 1:
        raise ValueError("Compare uma frequência e um horizonte de cada vez.")
    if full[["fingerprint", "category", "series_id"]].isna().any().any():
        raise ValueError("Metadados ausentes.")
    if full.groupby("series_id")[["category", "fingerprint"]].nunique().gt(1).any().any():
        raise ValueError("Pelo menos uma série tem categorias ou dados divergentes.")
    models = list(full.model.unique())
    joint = paired(full, models)
    if joint.empty:
        raise ValueError("Sem séries comuns.")
    if not np.isfinite(joint[METRICS[:-1]].to_numpy(dtype=float)).all():
        raise ValueError("Métrica ausente ou inválida.")
    table = summaries(joint, ["model"]).sort_values("sMAPE_pct")
    categories = summaries(joint, ["category", "model"]).sort_values(["category", "sMAPE_pct"])
    coverage = (full.pivot(index="series_id", columns="model", values="status")
                .fillna("AUSENTE").reset_index())
    coverage["paired"] = coverage.series_id.isin(joint.series_id)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Para preservar a comparação anterior escolha uma pasta vazia. {output}")
    output.mkdir(parents=True, exist_ok=True)
    for name, df in [("coverage", coverage), ("paired_series", joint),
                     ("summary_global", table), ("summary_by_category", categories)]:
        atomic(output/(name + ".csv"), df.to_csv(index=False))
    print(f"Séries comuns {joint.series_id.nunique()}/{full.series_id.nunique()}")
    print(table[["model", "n_series", "MSE", "MAE", "sMAPE_pct", "MASE"]].round(5).to_string(index=False))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baselines", type=Path, required=True, help="Diretório produzido por run_m3_baselines")
    p.add_argument("--linear", type=Path, nargs="+", required=True, help="Pastas de run_m3_linear")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    base = pd.read_csv(a.baselines/"results.csv")[FIELDS]
    compare([base] + [read_linear(f) for f in a.linear], a.output)


if __name__ == "__main__":
    main()
