"""Leitura das bases do LongHorinzon e do teste oficial da M3."""
from __future__ import annotations

import json
from importlib import resources
from pathlib import Path

import numpy as np
import pandas as pd

SIZES = dict(ETTh1=14400, ETTh2=14400, ETTm1=57600, ETTm2=57600, Weather=52695, Exchange=7588)
HORIZONS = (96, 192, 336, 720)
# Frequência -> H e período usados em scripts.prepare_m3
M3_GROUPS = dict(monthly=(18, 12), yearly=(6, 1), quarterly=(8, 4), other=(8, 1))


def _read(path, n):
    df = pd.read_csv(path)
    if not {"date", "OT"}.issubset(df) or len(df) != n:
        raise ValueError(f"Esperados date, OT e {n} linhas em {path}.")
    dates = pd.to_datetime(df.pop("date"), errors="raise")
    if dates.isna().any() or not dates.is_monotonic_increasing or not dates.is_unique:
        raise ValueError(f"Datas inválidas, repetidas ou fora de ordem em {path}.")
    return df, dates


def _exchange_raw(args):
    if args.exchange_raw:
        path = Path(args.exchange_raw)
    else:
        path = Path(args.data_dir)/"longhorizon2/all_six_datasets/Exchange/Y_df.csv"
        if not path.exists():
            from datasetsforecast.long_horizon2 import LongHorizon2
            LongHorizon2.download(directory=str(args.data_dir))
    if not path.exists():
        raise FileNotFoundError("Forneça --exchange-raw com date e OT em unidades originais.")
    raw, times = _read(path, SIZES["Exchange"])
    if not np.isfinite(raw.OT).all() or (raw.OT <= 0).any():
        raise ValueError("Confira se o arquivo bruto de Exchange contém taxas positivas.")
    return raw, times


def long_data(args, dataset, mode):
    n = SIZES[dataset]
    multi = mode == "multivariate"
    suffix = "_multivariate" if multi else ""
    path = Path(args.root_path)/f"{dataset}{suffix}.csv"
    if dataset == "Exchange":
        # O LongHorizon antigo fornece Exchange em unidades já normalizadas.
        # Confere o alinhamento com o CSV legado, sem estimar parâmetros no teste.
        raw, dates = _exchange_raw(args)
        if path.exists():
            df, local_dates = _read(path, n)
            if not dates.equals(local_dates):
                raise ValueError("Datas de Exchange divergentes do arquivo bruto.")
            k = int(.6*n)
            a, b = np.polyfit(df.OT.to_numpy()[:k], raw.OT.to_numpy()[:k], 1)
            if a <= 0 or not np.allclose(df.OT*a+b, raw.OT, rtol=1e-6, atol=1e-7):
                raise ValueError("OT de Exchange diverge da referência bruta.")
            df["OT"] = raw.OT.to_numpy()
        else:
            df = raw
    else:
        if not path.exists():
            from data_loader.preprocess_ett import preprocess_ett_dataset
            preprocess_ett_dataset(group=dataset, data_dir=args.data_dir,
                                   out_dir=args.root_path, multivariate=multi,
                                   target_col="OT", normalize=False)
        df, dates = _read(path, n)
    if not multi:
        df = df[["OT"]]
    elif len(df.columns) < 2:
        raise ValueError("O modo multivariado exige mais de um canal.")
    vals = df.to_numpy(dtype=np.float64)
    if not np.isfinite(vals).all() or (vals == -9999).any():
        raise ValueError("Forneça o CSV previamente tratado do projeto.")
    return vals, int(df.columns.get_loc("OT")), dates.to_numpy()


def _categories(root, group, override):
    cat_path = Path(override) if override else root / f"m3_{group}_categories.csv"
    if cat_path.exists():
        cats = pd.read_csv(cat_path)
        if not {"series_id", "category"}.issubset(cats) or cats.series_id.duplicated().any():
            raise ValueError("Metadados M3 sem colunas exigidas ou com duplicação.")
        if "frequency" in cats and not cats.frequency.str.lower().eq(group).all():
            raise ValueError("Frequência incorreta na tabela de categorias.")
        return dict(zip(cats.series_id.str.upper(), cats.category.str.upper()))
    if override:
        raise FileNotFoundError(cat_path)
    try:
        raw = resources.files("fcompdata").joinpath("data/m3_data.json")
        table = json.loads(raw.read_text(encoding="utf-8"))
        return {sid.upper(): info["type"][0].upper() for sid, info in table.items()
                if info["period"][0].lower() == group}
    except (ModuleNotFoundError, FileNotFoundError, KeyError):
        return {}


def m3_data(args):
    """Lê o formato de scripts.prepare_m3 ou todas as séries de fcompdata."""
    root, group = Path(args.data_root), args.group
    cats = _categories(root, group, args.categories_file)
    h, period = M3_GROUPS[group]
    folders = root / group
    dirs = sorted(p for p in folders.glob("*") if p.is_dir() and not p.name.startswith("."))
    if args.source == "prepared" and not dirs:
        raise FileNotFoundError(f"Nenhuma série preparada em {folders}")
    if args.source == "prepared" or (args.source == "auto" and dirs):
        for folder in dirs[:args.limit or None]:
            sid = folder.name.upper()
            meta = json.loads((folder/"metadata.json").read_text(encoding="utf-8"))
            hist = pd.read_csv(folder/"Exchange.csv")["OT"].to_numpy(dtype=float)
            truth = pd.read_csv(folder/"official_test.csv")["OT"].to_numpy(dtype=float)
            if (meta["horizon"] != h or meta["seasonality"] != period
                    or meta.get("group", group) != group or meta.get("series_id", sid).upper() != sid
                    or meta.get("train_length", len(hist)) != len(hist)):
                raise ValueError(f"Metadados divergentes em {sid}.")
            yield sid, cats.get(sid, "SEM_CATEGORIA"), hist, truth
    else:
        from fcompdata import M3
        for i, series in enumerate(M3.subset(group)):
            if args.limit and i >= args.limit:
                break
            sid = str(series.sn).upper()
            if int(series.h) != h:
                raise ValueError(f"Horizonte diferente dos metadados em {sid}.")
            yield (sid, cats.get(sid, "SEM_CATEGORIA"),
                   np.asarray(series.x, dtype=np.float64).reshape(-1),
                   np.asarray(series.xx, dtype=np.float64).reshape(-1))
