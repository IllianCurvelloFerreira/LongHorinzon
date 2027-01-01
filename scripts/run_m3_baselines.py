"""M3 oficial com Seasonal Naïve, ETS, Theta e auto.arima do pacote forecast do R."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from importlib import metadata, resources
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

MODELS = ("SeasonalNaive", "ETS", "Theta", "auto.arima")
GROUPS = {"monthly": (18, 12, 1428), "quarterly": (8, 4, 756),
          "yearly": (6, 1, 645), "other": (8, 1, 174)}
METRICS = ["MSE", "MAE", "sMAPE_pct", "MSE_original", "MAE_original", "MASE"]
CATEGORIES = {"MICRO", "MACRO", "INDUSTRY", "FINANCE", "DEMOGRAPHIC", "OTHER"}
R_FILE = Path(__file__).with_name("m3_baselines.R")


def options(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--group", choices=GROUPS, default="monthly")
    p.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    p.add_argument("--limit", type=int, default=0, help="0 usa todas as séries da fonte")
    p.add_argument("--workers", type=int, default=2, help="Processos R em Linux. Windows usa um.")
    p.add_argument("--source", choices=["fcompdata", "prepared"], default="fcompdata")
    p.add_argument("--data-root", default="data/M3")
    p.add_argument("--categories-file")
    p.add_argument("--output", type=Path, help="Pasta exclusiva desta execução")
    p.add_argument("--resume", action="store_true", help="Retoma os ajustes pendentes e com erro")
    p.add_argument("--rscript", default="Rscript")
    a = p.parse_args(argv)
    if a.limit < 0 or a.workers < 1 or len(set(a.models)) != len(a.models):
        p.error("Use limite não negativo, workers positivo e métodos sem duplicatas.")
    if not a.output:
        a.output = Path("results/m3_baselines") / a.group / (f"pilot_{a.limit}" if a.limit else "full")
    return a


def fingerprint(*arrays):
    # Segue scripts.run_linear.digest, incluindo tipo e formato de cada vetor.
    digest = hashlib.sha256()
    for a in arrays:
        digest.update(str((a.dtype.str, a.shape)).encode())
        digest.update(a.tobytes())
    return digest.hexdigest()


def source_rows(a):
    # No repositório, usa a mesma leitura dos modelos lineares.
    try:
        from data_loader.linear_data import m3_data
    except ModuleNotFoundError as exc:
        if exc.name not in ("data_loader", "data_loader.linear_data"):
            raise
    else:
        yield from m3_data(a)
        return

    # Caminho autônomo do Colab sem checkout do projeto.
    if a.source != "fcompdata" or a.categories_file:
        raise RuntimeError("Para CSVs preparados use a raiz do LongHorinzon com data_loader/linear_data.py.")
    from fcompdata import M3
    path = resources.files("fcompdata").joinpath("data/m3_data.json")
    table = json.loads(path.read_text(encoding="utf-8"))
    for i, s in enumerate(M3.subset(a.group)):
        if a.limit and i >= a.limit:
            break
        sid = str(s.sn).upper()
        if int(s.h) != GROUPS[a.group][0] or table[sid]["period"][0].lower() != a.group:
            raise ValueError(f"Metadados incompatíveis em {sid}")
        yield sid, table[sid]["type"][0].upper(), np.ravel(s.x), np.ravel(s.xx)


def load_data(a):
    h, m, n = GROUPS[a.group]
    data = {}
    for sid, cat, history, truth in source_rows(a):
        hist = np.asarray(history, dtype=float)
        test = np.asarray(truth, dtype=float)
        if sid in data or cat not in CATEGORIES:
            raise ValueError(f"Série duplicada ou categoria inválida em {sid}, {cat}.")
        if hist.ndim != 1 or len(hist) < m or test.shape != (h,):
            raise ValueError(f"Histórico ou horizonte inválido em {sid}.")
        if not (np.isfinite(hist).all() and np.isfinite(test).all()):
            raise ValueError(f"Valores não finitos em {sid}.")
        data[sid] = (cat, hist, test, fingerprint(hist, test))
    if not data or (a.source == "fcompdata" and len(data) != min(n, a.limit or n)):
        raise ValueError(f"Quantidade de séries inesperada para {a.group}: {len(data)}.")
    return data


def score(hist, y, pred, m):
    pred = np.asarray(pred, dtype=float)
    if y.shape != pred.shape or not y.size or not np.isfinite(pred).all():
        raise ValueError("Previsão não finita ou incompleta.")
    scale = float(np.std(hist, ddof=0)) or 1.0
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        err = np.abs(y - pred)
        denom = np.maximum(np.abs(y) + np.abs(pred), 1e-8)
        base = np.mean(np.abs(hist[m:] - hist[:-m])) if len(hist) > m else 0
        scores = dict(MSE=np.mean((err / scale)**2), MAE=np.mean(err / scale),
                      sMAPE_pct=np.mean(200 * err / denom),
                      MSE_original=np.mean(err**2), MAE_original=np.mean(err),
                      MASE=err.mean() / base if base > 1e-12 else None)
    if any(v is not None and not np.isfinite(v) for v in scores.values()):
        raise ValueError("Métrica não finita.")
    return scores


def request(data, a, previous):
    # Nenhum alvo do teste oficial é transmitido ao R.
    h, m, _ = GROUPS[a.group]
    tasks = []
    for sid, (_, hist, _, _) in data.items():
        models = [model for model in a.models if previous.get((sid, model), {}).get("status") != "OK"]
        if models:
            tasks.append(dict(series_id=sid, history=hist.tolist(), models=models))
    return dict(horizon=h, period=m, workers=a.workers, tasks=tasks)


def key(row):
    return row["series_id"], row["model"]


def configuration(a, data):
    h, m, n = GROUPS[a.group]
    ids = [(sid, d[0], d[3]) for sid, d in data.items()]
    return dict(dataset="M3", group=a.group, horizon=h, period=m, n_series=len(ids),
                n_official=n, limit=a.limit, models=list(a.models), source=a.source,
                protocol="official_single_origin", stepwise=True, approximation=False,
                auto_arima_retry_maxit=1000,
                input_digest=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                fcompdata=metadata.version("fcompdata") if a.source == "fcompdata" else None,
                numpy=np.__version__, pandas=pd.__version__,
                backend_sha256=hashlib.sha256(R_FILE.read_bytes()).hexdigest(),
                runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())


def atomic(path, contents):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(contents, encoding="utf-8")
    tmp.replace(path)


def previous_runs(a, config):
    out = a.output
    out.mkdir(parents=True, exist_ok=True)
    cfg_path = out / "config.json"
    log = out / "runs.jsonl"
    if any(out.iterdir()):
        if not (a.resume and cfg_path.is_file()):
            raise FileExistsError("Pasta ocupada. Escolha outra ou retome com --resume.")
        if json.loads(cfg_path.read_text(encoding="utf-8")) != config:
            raise ValueError("Mudaram dados, modelos, versões ou código. Use nova pasta de saída.")
    else:
        atomic(cfg_path, json.dumps(config, indent=2))
    rows = {}
    if log.exists():
        with log.open("rb+") as f:
            while True:
                pos = f.tell()
                line = f.readline()
                if not line:
                    break
                if not line.endswith(b"\n"):
                    f.truncate(pos)
                    break
                row = json.loads(line)
                rows[key(row)] = row
    return rows


def run_r(a, job, rows):
    pending = {(t["series_id"], model) for t in job["tasks"] for model in t["models"]}
    total = len(pending)
    if not total:
        print("Todos os ajustes já foram concluídos.")
        return
    print(f"{total} ajustes pendentes. Resultados em {a.output}", flush=True)
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
    with TemporaryDirectory() as tmp:
        filename = Path(tmp) / "history.json"
        filename.write_text(json.dumps(job, allow_nan=False), encoding="utf-8")
        cmd = [a.rscript, "--vanilla", str(R_FILE), str(filename)]
        with subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True, encoding="utf-8", env=env) as proc:
            try:
                header = proc.stdout.readline()
                if not header:
                    raise RuntimeError("R indisponível. Confira os pacotes forecast e jsonlite.")
                version = json.loads(header)
                version_file = a.output / "r_versions.json"
                if version_file.exists() and json.loads(version_file.read_text()) != version:
                    raise RuntimeError("Versões do R incompatíveis com a retomada.")
                atomic(version_file, json.dumps(version, indent=2))
                print(version, flush=True)
                with (a.output / "runs.jsonl").open("a", encoding="utf-8") as log:
                    for line in proc.stdout:
                        row = json.loads(line)
                        k = key(row)
                        if k not in pending or row["status"] not in ("OK", "ERROR"):
                            raise ValueError(f"Resposta inesperada do R em {k}.")
                        if row["status"] == "OK":
                            pred = np.asarray(row.get("prediction"), dtype=float)
                            if pred.shape != (job["horizon"],) or not np.isfinite(pred).all():
                                row.update(status="ERROR", error="Previsão incompleta ou inválida.")
                        log.write(json.dumps(row, allow_nan=False, ensure_ascii=False) + "\n")
                        log.flush()
                        rows[k] = row
                        pending.remove(k)
                        if (total - len(pending)) % 100 == 0 or not pending:
                            print(f"{total-len(pending)}/{total} ajustes processados", flush=True)
                if proc.wait() or pending:
                    raise RuntimeError("Execução R interrompida. Retome com --resume.")
            except BaseException:
                if proc.poll() is None:
                    proc.terminate()
                raise


def evaluate(data, a, rows):
    h, m, _ = GROUPS[a.group]
    records, predictions = [], []
    for sid, (cat, hist, y, fp) in data.items():
        for model in a.models:
            raw = rows[sid, model]
            ok = raw["status"] == "OK"
            entry = dict(dataset="M3", series_id=sid, model=model, input_mode="univariate",
                         group=a.group, category=cat, horizon=h, period=m, history_length=len(hist),
                         status="OK" if ok else "INCOMPLETO", origins_expected=1,
                         origins_valid=int(ok), method=raw.get("method", ""),
                         elapsed_s=raw["elapsed_s"], warnings=raw.get("warnings", ""),
                         auto_retry="AUTO_RETRY." in raw.get("warnings", ""),
                         error=raw.get("error", ""), fingerprint=fp)
            entry.update(dict.fromkeys(METRICS))
            if ok:
                pred = np.asarray(raw["prediction"], dtype=float)
                entry.update(score(hist, y, pred, m))
                for t, (observed, fc) in enumerate(zip(y, pred), 1):
                    predictions.append((sid, model, t, observed, fc))
            records.append(entry)
    frame = pd.DataFrame(records)
    forecasts = pd.DataFrame(predictions, columns=["series_id", "model", "step", "truth", "forecast"])
    return frame, forecasts


def paired(frame, models):
    if frame.duplicated(["series_id", "model"]).any():
        raise ValueError("Resultados duplicados para a mesma série e modelo.")
    ok = frame[frame.status.eq("OK") & frame.model.isin(models)].copy()
    complete = ok.groupby("series_id").model.transform("nunique").eq(len(models))
    return ok[complete].copy()


def summaries(common, keys):
    stats = dict(n_series=("series_id", "nunique"), sMAPE_median=("sMAPE_pct", "median"))
    for col in METRICS:
        stats[col] = (col, "mean")
        stats["n_" + col] = (col, "count")
    return common.groupby(keys, as_index=False).agg(**stats)


def export(a, data, rows):
    frame, forecasts = evaluate(data, a, rows)
    common = paired(frame, a.models)
    glob = summaries(common, ["model"])
    by_cat = summaries(common, ["category", "model"])
    counts = frame.assign(ok=frame.status.eq("OK"), warning=frame.warnings.ne("")).groupby(
        "model", as_index=False).agg(n_series=("series_id", "size"), n_ok=("ok", "sum"),
                                    n_warnings=("warning", "sum"))
    counts["n_errors"] = counts.n_series - counts.n_ok
    counts["n_paired"] = common.series_id.nunique()
    for name, df in (("results", frame), ("predictions", forecasts), ("paired_series", common),
                     ("failures", frame[frame.status.ne("OK")]), ("coverage", counts),
                     ("summary_global", glob), ("summary_by_category", by_cat)):
        atomic(a.output / (name + ".csv"), df.to_csv(index=False))
    print(counts.to_string(index=False))
    if common.empty:
        raise RuntimeError("Sem séries comuns. Confira failures.csv.")
    print(glob[["model", "n_series", "MSE", "MAE", "sMAPE_pct", "sMAPE_median", "MASE"]]
          .sort_values("sMAPE_pct").round(5).to_string(index=False))
    if counts.n_errors.sum():
        print("Há falhas em failures.csv. As médias usam apenas as séries comuns.")
    print(f"Saída em {a.output.resolve()}")


def main(argv=None):
    a = options(argv)
    data = load_data(a)
    config = configuration(a, data)
    print(f"M3 {a.group} | {len(data)}/{config['n_official']} séries | H={config['horizon']} | "
          f"período={config['period']} | uma origem por série")
    rows = previous_runs(a, config)
    run_r(a, request(data, a, rows), rows)
    export(a, data, rows)


if __name__ == "__main__":
    main()
