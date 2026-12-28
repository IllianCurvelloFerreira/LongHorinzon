"""Executa DLinear e NLinear. Exemplo: python -m scripts.run_linear --data ETTh1 --horizon 96"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

from data_loader.linear_data import SIZES, HORIZONS, M3_GROUPS, long_data, m3_data
from training.engine_linear import MODELS, run_long, run_m3


def options(m3=False):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", "--model", nargs="+", choices=MODELS, default=list(MODELS))
    p.add_argument("--kernel-size", "--kernel_size", type=int, default=25)
    p.add_argument("--train-epochs", "--train_epochs", type=int, default=10)
    p.add_argument("--batch-size", "--batch_size", type=int, default=32)
    p.add_argument("--learning-rate", "--learning_rate", type=float, default=1e-3)
    p.add_argument("--patience", type=int, default=4 if m3 else 0, help="0 desativa parada antecipada")
    p.add_argument("--itr", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", choices=["cpu", "cuda", "auto"], default="cpu" if m3 else "auto")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--output", type=Path, default=Path("results/m3_linear" if m3 else "results/linear"),
                   help="Diretório de resultados e retomada")
    p.add_argument("--resume", action="store_true", help="Reutiliza apenas execuções válidas desta configuração")
    p.add_argument("--save-predictions", action="store_true")
    if m3:
        p.add_argument("--data-root", default="data/M3")
        p.add_argument("--group", choices=M3_GROUPS, default="monthly")
        p.add_argument("--source", choices=["auto","prepared","fcompdata"], default="auto")
        p.add_argument("--categories-file")
        p.add_argument("--lookback", type=int, default=12)
        p.add_argument("--limit", type=int, default=0, help="0 usa todas as séries da fonte")
    else:
        p.add_argument("--root_path", "--root-path", default="data/ETT")
        p.add_argument("--data_dir", "--data-dir", default="nixtla_cache")
        p.add_argument("--exchange-raw", help="CSV bruto de referência com date e OT")
        p.add_argument("--data", nargs="+", choices=SIZES, default=list(SIZES))
        p.add_argument("--horizon", "--horizons", nargs="+", type=int, choices=HORIZONS, default=list(HORIZONS))
        p.add_argument("--input_mode", "--input-mode", nargs="+",
                       choices=["univariate","multivariate"], default=["univariate"])
    a = p.parse_args()
    if (min(a.itr, a.threads, a.batch_size, a.train_epochs, a.kernel_size) < 1
            or a.kernel_size % 2 == 0 or not 0 < a.learning_rate < float("inf")
            or a.patience < 0 or a.seed < 0 or (m3 and (a.limit < 0 or a.lookback < 1))):
        p.error("Parâmetros inválidos. Use tamanhos positivos e kernel ímpar.")
    for x in vars(a).values():
        if isinstance(x, list) and len(set(x)) != len(x):
            p.error("Lista com valores repetidos.")
    if a.device == "auto":
        a.device = "cuda" if torch.cuda.is_available() else "cpu"
    if a.device == "cuda" and not torch.cuda.is_available():
        p.error("CUDA indisponível.")
    torch.set_num_threads(a.threads)
    return a


def digest(*arrays):
    checksum = hashlib.sha256()
    for array in arrays:
        a = np.asarray(array)
        checksum.update(str((a.dtype.str,a.shape)).encode())
        checksum.update(a.tobytes())
    return checksum.hexdigest()


def tasks(a, m3):
    if m3:
        h, period = M3_GROUPS[a.group]
        seen = set()
        for sid, cat, hist, truth in m3_data(a):
            if sid in seen:
                raise ValueError(f"Série duplicada {sid}.")
            seen.add(sid)
            meta = dict(dataset="M3", group=a.group, series_id=sid, category=cat, input_mode="univariate",
                        horizon=h, lookback=a.lookback, target="OT", channels=1, fingerprint=digest(hist,truth))
            yield meta, (hist, truth, period)
    else:
        for ds in a.data:
            reference = None
            for mode in a.input_mode:
                vals, target, dates = long_data(a, ds, mode)
                fp = digest(vals, dates)
                if reference is not None:
                    if not np.array_equal(reference[0],dates) or not np.allclose(reference[1],vals[:,target]):
                        raise ValueError(f"Datas ou OT divergem entre modos para {ds}.")
                reference = (dates, vals[:, target])
                for h in a.horizon:
                    meta = dict(dataset=ds, series_id=ds, input_mode=mode, horizon=h, lookback=h,
                                target="OT", channels=vals.shape[1], fingerprint=fp)
                    yield meta, (vals, target)


def identifier(meta):
    return (meta["series_id"],meta["input_mode"],meta["horizon"],meta["model"],meta["seed"])


def atomic_csv(frame, path):
    tmp = path.with_suffix(".tmp")
    frame.to_csv(tmp, index=False)
    os.replace(tmp, path)


def read_previous(journal):
    if not journal.exists():
        return {}
    previous = {}
    with journal.open("rb+") as f:
        while True:
            pos = f.tell()
            line = f.readline()
            if not line:
                break
            if not line.endswith(b"\n"):
                f.truncate(pos)
                break
            record = json.loads(line)
            previous[identifier(record)] = record
    return previous


def summarize(rows, a, m3):
    frame = pd.DataFrame(rows)
    atomic_csv(frame.drop(columns=["curve","truth","forecast"],errors="ignore"), a.output/"runs.csv")
    metrics = ["MSE","MAE","sMAPE_pct","MSE_original","MAE_original"]
    if m3:
        metrics.append("MASE")
    valid = []
    keys = ["dataset","series_id","model","input_mode","horizon","lookback"]
    if m3:
        keys += ["group","category"]
    for k, part in frame.groupby(keys, sort=False, dropna=False):
        ok = part[part.status == "OK"]
        status = "OK" if len(ok) == a.itr else (
            "INSUFICIENTE" if (part.status == "INSUFICIENTE").all() else "INCOMPLETO")
        row = dict(zip(keys,k))
        row.update(status=status, itr=a.itr, valid_runs=len(ok))
        if status == "OK":
            row["origins_per_seed"] = int(ok.origins_valid.iloc[0])
            row["selected_epochs_mean"] = ok.selected_epoch.mean()
            for col in metrics:
                vals = pd.to_numeric(ok[col],errors="coerce")
                if vals.notna().all():
                    row[col] = vals.mean()
                    row[col+"_std"] = vals.std(ddof=1) if a.itr>1 else np.nan
        valid.append(row)
    summary = pd.DataFrame(valid)
    atomic_csv(summary,a.output/"results.csv")
    if m3:
        paired = summary.groupby("series_id").status.agg(
            lambda s: len(s)==len(a.models) and (s=="OK").all())
        common = summary[summary.series_id.isin(paired[paired].index)]
        atomic_csv(common,a.output/"paired_series.csv")
        for keys,output in [(["model"],"summary_global.csv"),(["category","model"],"summary_by_category.csv")]:
            rows_out = []
            for k, part in common.groupby(keys,sort=True):
                row = dict(zip(keys,k if isinstance(k,tuple) else (k,)))
                row.update(n_series=part.series_id.nunique(), sMAPE_median=part.sMAPE_pct.median())
                for col in metrics:
                    if col in part:
                        row[col] = part[col].mean()
                        row["n_"+col] = part[col].count()
                rows_out.append(row)
            atomic_csv(pd.DataFrame(rows_out),a.output/output)
    print("Resultados em",a.output.resolve(),"|",dict(Counter(summary.status)),flush=True)


def main(m3=False):
    a = options(m3)
    a.output.mkdir(exist_ok=True,parents=True)
    cfg = a.output/"config.json"
    journal = a.output/"runs.jsonl"
    src = Path(__file__).resolve().parents[1]
    config = {k:v for k,v in vars(a).items() if k not in ("output","resume")}
    config.update(protocol="M3_official_refit" if m3 else "60_20_20",
                  torch=str(torch.__version__), numpy=np.__version__, code={
                      f:hashlib.sha256((src/f).read_bytes()).hexdigest()
                      for f in ("models/linear/model.py","training/engine_linear.py",
                                "data_loader/linear_data.py","scripts/run_linear.py")})
    if cfg.exists() or journal.exists():
        if not a.resume or not cfg.exists() or json.loads(cfg.read_text(encoding="utf-8")) != config:
            raise SystemExit("Pasta com resultados. Use outra pasta ou --resume com a mesma configuração.")
    else:
        cfg.write_text(json.dumps(config,indent=2),encoding="utf-8")
    previous = read_previous(journal)
    rows = []
    print(f"Protocolo {config['protocol']} | {a.device} | modelos {a.models} | itr={a.itr}",flush=True)
    with journal.open("a",encoding="utf-8") as file:
        for meta, data in tasks(a,m3):
            for name in a.models:
                for seed in range(a.seed,a.seed+a.itr):
                    entry = dict(meta,model=name,seed=seed)
                    old = previous.get(identifier(entry))
                    if old:
                        if any(old[k]!=v for k,v in entry.items()):
                            raise RuntimeError(f"Dados alterados em {meta['series_id']}. Escolha outra saída.")
                        if old["status"] in ("OK","INSUFICIENTE"):
                            rows.append(old)
                            continue
                    try:
                        h = meta["horizon"]
                        if m3:
                            hist,truth,period = data
                            if len(truth)!=h or not np.isfinite(truth).all() or not np.isfinite(hist).all():
                                raise ValueError("Série inválida ou teste oficial incompleto.")
                            if len(hist)<a.lookback+2*h:
                                entry.update(status="INSUFICIENTE", history_length=len(hist),
                                             error=f"Mínimo de {a.lookback+2*h} pontos no histórico")
                            else:
                                result = run_m3(hist, truth, name, h, period, a, seed)
                        else:
                            vals, target = data
                            result = run_long(vals, name, h, target, a, seed)
                        if "status" not in entry:
                            metrics, curve, y, pred = result
                            entry.update(status="OK", **metrics, curve=curve)
                            if a.save_predictions:
                                entry.update(truth=y.tolist(),forecast=pred.tolist())
                    except (RuntimeError, ValueError, FloatingPointError, OverflowError) as exc:
                        entry.update(status="ERRO",error=f"{type(exc).__name__}: {exc}")
                    file.write(json.dumps(entry,allow_nan=False)+"\n")
                    file.flush()
                    rows.append(entry)
                    if not m3 or len(rows)%100==0 or entry["status"]=="ERRO" or len(rows)<=4:
                        print(len(rows),identifier(entry),entry["status"],entry.get("error",""),
                              "MSE",entry.get("MSE"),"sMAPE",entry.get("sMAPE_pct"),flush=True)
    if not rows:
        raise RuntimeError("Nenhuma série encontrada.")
    if set(previous)-{identifier(r) for r in rows}:
        raise RuntimeError("Há séries ausentes na retomada. Confira a fonte.")
    summarize(rows,a,m3)
    if any(r["status"]=="ERRO" for r in rows):
        raise SystemExit("Há erros em runs.csv. A opção --resume repete as falhas.")


if __name__ == "__main__":
    main()
