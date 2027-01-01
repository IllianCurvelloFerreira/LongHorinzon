"""Baselines do M3 em séries longas. Execute na raiz do LongHorinzon."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from scripts import run_m3_baselines as m3
from training import engine_statistical as engine


SIZES = dict(ETTh1=14400, ETTh2=14400, ETTm1=57600, ETTm2=57600,
             Weather=52695, Exchange=7588)
HORIZONS = (96, 192, 336, 720)
MODELS = ("SeasonalNaive", "ETS", "Theta", "auto.arima")
# Datas + OT, no mesmo formato usado pela campanha LSTM.
ASSINATURAS = {
    "ETTh1": "6096715f0f8f01945930d5cb6d67cb309df377df550f78e2a149d13df6ef53a2",
    "ETTh2": "14036fe2472d0dfc2b39ae879896d34cbd1d9a181c3aee06b2092b4bb130d9de",
    "ETTm1": "52bb9a7c02a4d418414ca0e4470e716dae49f0f00db5f82ef68c6ace07606785",
    "ETTm2": "fed98efc63ae748e84fd56ebac9ef70f621240927a09bf42bfbd94da34156d20",
    "Exchange": "7ed1e57b3f9675159b77b0cd16d9b37176cc120f1b71a877c2bcbe1527c31af1",
    "Weather": "9315b7a132e1ba43cf64971264c77b3210e0cb5d2d1aa7cf1be27df4e80d62b0"
}


def options(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", choices=SIZES, default="Exchange")
    p.add_argument("--horizon", type=int, choices=HORIZONS, default=96)
    p.add_argument("--models", nargs="+", choices=MODELS, default=["SeasonalNaive"])
    p.add_argument("--run_all", action="store_true")
    p.add_argument("--run_all_horizons", action="store_true")
    p.add_argument("--max_origins", type=int, help="Limita o piloto às primeiras N origens.")
    p.add_argument("--output", type=Path, default=Path("results/baselines_longas"))
    p.add_argument("--data_dir", type=Path, default=Path("nixtla_cache"))
    p.add_argument("--root_path", type=Path, help="Pasta opcional de CSVs existentes (somente leitura).")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--rscript", default="Rscript")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--summary_only", action="store_true")
    mode.add_argument("--audit_only", action="store_true")
    a = p.parse_args(argv)
    if a.workers < 1 or (a.max_origins is not None and a.max_origins < 1):
        p.error("workers e max_origins devem ser positivos.")
    if len(set(a.models)) != len(a.models):
        p.error("Modelos duplicados.")
    return a


def origins(n, h):
    b = int(n * .6) + int(n * .2)
    return list(range(b, n - h + 1, h))


def signature(y, dates):
    return hashlib.sha256(y.astype(np.float32).tobytes() +
                          dates.to_numpy("datetime64[ns]").tobytes()).hexdigest()


def read_series(path, d):
    df = pd.read_csv(path, usecols=["date", "OT"], float_precision="round_trip")
    dates = pd.to_datetime(df.date, errors="raise")
    y = df.OT.to_numpy(np.float64)
    sig = signature(y, dates)
    if (len(y) != SIZES[d] or dates.isna().any() or not dates.is_monotonic_increasing
            or not dates.is_unique or not np.isfinite(y).all()
            or (y == -9999).any() or sig != ASSINATURAS[d]):
        raise ValueError(f"{path} diverge de OT ou das datas da campanha LSTM. "
                         f"SHA256 obtido {sig}. Arquivo preservado. "
                         "Use a fonte padrão sem --root_path em uma pasta de saída nova.")
    return dates, y


def load_data(a, d):
    snapshot = a.output / "series" / f"{d}.csv"
    if a.root_path is not None:
        dates, y = read_series(a.root_path / f"{d}.csv", d)
    elif snapshot.exists():
        return read_series(snapshot, d)
    elif d == "Exchange":
        # O LongHorizon antigo fornece OT transformado. Ler o arquivo bruto.
        from datasetsforecast.long_horizon2 import LongHorizon2
        path = a.data_dir / "longhorizon2/all_six_datasets/Exchange/Y_df.csv"
        if not path.exists():
            LongHorizon2.download(directory=str(a.data_dir))
        dates, y = read_series(path, d)
    else:
        source = engine.ensure_univariate_csv(a.data_dir / "csv_baselines", d, "OT", a.data_dir)
        dates, y = read_series(source, d)
    if not snapshot.exists():
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        m3.atomic(snapshot, pd.DataFrame({"date": dates, "OT": y}).to_csv(index=False))
    saved_dates, saved_y = read_series(snapshot, d)
    if not np.array_equal(y, saved_y) or not dates.equals(saved_dates):
        raise ValueError("A fonte mudou. Use outra pasta de saída.")
    return saved_dates, saved_y


def context(d, h, dates, y):
    train, val, test = engine.train_val_test_split_time_1d(y, .6, .2)
    _, _, _, scaler = engine.standardize_splits(train, val, test)
    ids = origins(len(y), h)
    if ids != list(range(len(train) + len(val), len(y) - h + 1, h)):
        raise ValueError("Origens incompatíveis com o protocolo.")
    return SimpleNamespace(d=d, h=h, dates=dates, y=y, ids=ids, scaler=scaler,
                           start=len(train) + len(val), m=engine.seasonal_period_for_group(d))


def score(ctx, i, pred):
    h = ctx.h
    pred = np.asarray(pred, dtype=float)
    if i not in ctx.ids or pred.shape != (h,) or not np.isfinite(pred).all():
        raise ValueError("Origem ou previsão inválida.")
    truth = ctx.y[i:i+h]
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        z = ctx.scaler.transform(np.column_stack([truth, pred]).reshape(-1, 1)).reshape(h, 2)
        mse, mae = engine.mse_mae(z[:, 0], z[:, 1])
        smape = engine.smape_percent(truth, pred)
    if not np.isfinite([mse, mae, smape]).all():
        raise ValueError("Métricas não finitas.")
    return dict(MSE=mse, MAE=mae, sMAPE_pct=smape)


def config(ctx, model):
    files = [Path(__file__), Path(engine.__file__), Path(m3.__file__), m3.R_FILE]
    return dict(dataset=ctx.d, horizon=ctx.h, model=model, target="OT", period=ctx.m,
                data_sha256=ASSINATURAS[ctx.d], raw_float64_sha256=hashlib.sha256(ctx.y.tobytes()).hexdigest(),
                origins=ctx.ids, split=[.6, .2, .2], fit="original_expanding",
                scaler="training_only", smape="original", stride=ctx.h,
                source={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files})


def restore(a, ctx, model):
    path = a.output / "historico" / ctx.d / f"H{ctx.h}" / model
    run = SimpleNamespace(output=path, resume=True, rscript=a.rscript)
    rows = m3.previous_runs(run, config(ctx, model))
    expected = {(str(i), model) for i in ctx.ids}
    if rows and not (path / "r_versions.json").is_file():
        raise ValueError(f"Versões do R ausentes em {path}.")
    for key, row in rows.items():
        if key not in expected or row.get("status") not in ("OK", "ERROR"):
            raise ValueError(f"Histórico incompatível em {path}.")
        if row["status"] == "OK":
            score(ctx, int(key[0]), row["prediction"])
    return run, rows


def job(ctx, model, ids, workers):
    # A fatia termina antes da origem. O R nunca recebe o alvo futuro desta tarefa.
    tasks = [dict(series_id=str(i), history=ctx.y[:i].tolist(), models=[model]) for i in ids]
    return dict(horizon=ctx.h, period=ctx.m, workers=workers, tasks=tasks)


def fit(a, ctx, model):
    run, rows = restore(a, ctx, model)
    pending = [i for i in ctx.ids[:a.max_origins]
               if rows.get((str(i), model), {}).get("status") != "OK"]
    print(f"{ctx.d} H={ctx.h} {model} | {len(pending)} pendentes no recorte", flush=True)
    # Lotes pequenos mantêm o JSON em memória sob controle. O R registra cada retorno.
    batch = min(a.workers, 4) if model == "auto.arima" else 12
    for j in range(0, len(pending), batch):
        block = pending[j:j+batch]
        print(f"Origens {block[0]} a {block[-1]} | {j+len(block)}/{len(pending)}", flush=True)
        m3.run_r(run, job(ctx, model, block, a.workers), rows)
    return rows


def reports(a):
    records, coverage = [], []
    for d, n in SIZES.items():
        folder = a.output / "historico" / d
        data = read_series(a.output / "series" / f"{d}.csv", d) if folder.exists() else None
        for h in HORIZONS:
            ids = origins(n, h)
            ctx = context(d, h, *data) if data else None
            for model in MODELS:
                rows, versions = {}, {}
                p = folder / f"H{h}" / model
                if p.is_dir():
                    _, rows = restore(a, ctx, model)
                    if (p / "r_versions.json").exists():
                        versions = json.loads((p / "r_versions.json").read_text(encoding="utf-8"))
                valid = []
                for i in ids:
                    r = rows.get((str(i), model), {})
                    status = r.get("status", "PENDENTE")
                    line = dict(dataset=d, input_mode="univariate", model=model, horizon=h,
                                origin=i, origin_test=i-ids[0], origins_expected=len(ids),
                                status=status, target="OT", test_stride=h, history_length=i,
                                data_sha256=ASSINATURAS[d], period=engine.seasonal_period_for_group(d),
                                date_start=str(ctx.dates.iloc[i]) if ctx else "",
                                date_end=str(ctx.dates.iloc[i+h-1]) if ctx else "",
                                method=r.get("method", ""), elapsed_s=r.get("elapsed_s"),
                                warnings=r.get("warnings", ""), error=r.get("error", ""),
                                forecast_version=versions.get("forecast", ""),
                                MSE=None, MAE=None, sMAPE_pct=None)
                    if status == "OK":
                        loss = score(ctx, i, r["prediction"])
                        valid.append(loss)
                        line.update(loss)
                    records.append(line)
                ok = len(valid) == len(ids)
                agg = dict(Dataset=d, Horizon=h, Model=model,
                           Status="OK" if ok else ("INCOMPLETO" if rows else "PENDENTE"),
                           origens_esperadas=len(ids), origens_validas=len(valid),
                           origens_falhas=len(rows)-len(valid), origens_pendentes=len(ids)-len(rows),
                           metric_scale="standardized", smape_scale="original",
                           seasonal_m=engine.seasonal_period_for_group(d), stride=h,
                           MSE=None, MAE=None, sMAPE=None)
                if ok:
                    avg = pd.DataFrame(valid).mean()
                    agg.update(MSE=avg.MSE, MAE=avg.MAE, sMAPE=avg.sMAPE_pct)
                coverage.append(agg)
    detail, table = pd.DataFrame(records), pd.DataFrame(coverage)
    if (len(detail), len(table)) != (3240, 96) or detail.duplicated(
            ["dataset", "horizon", "model", "origin"]).any():
        raise ValueError("Grade divergente.")
    for name, df in (("perdas_por_origem", detail[detail.status == "OK"]),
                     ("pendencias", detail[detail.status != "OK"]),
                     ("cobertura", table), ("resumo", table[table.Status == "OK"])):
        m3.atomic(a.output / f"{name}.csv", df.to_csv(index=False))
    print(table.groupby(["Model", "Status"]).size().unstack(fill_value=0).to_string())
    print(f"{len(detail[detail.status == 'OK'])}/3240 previsões por origem válidas. "
          f"{(table.Status == 'OK').sum()}/96 grupos completos. Saída em {a.output}")
    return detail, table


def main(argv=None):
    a = options(argv)
    if a.summary_only:
        if not (a.output / "historico").exists():
            raise FileNotFoundError("Nenhum histórico de ajustes nesta pasta.")
        return reports(a)
    names = list(SIZES) if a.run_all else [a.data]
    horizons = HORIZONS if a.run_all_horizons else [a.horizon]
    series = {}
    for d in names:
        series[d] = load_data(a, d)
        print(d, "| OT e datas conferidos |", {h: len(origins(SIZES[d], h)) for h in horizons})
    if a.audit_only:
        return
    for model in a.models:
        for d in names:
            for h in horizons:
                fit(a, context(d, h, *series[d]), model)
        reports(a)


if __name__ == "__main__":
    main()
