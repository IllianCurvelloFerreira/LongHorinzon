from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

try:
    from datasetsforecast.long_horizon2 import LongHorizon2
except ImportError:
    LongHorizon2 = None

try:
    from datasetsforecast.long_horizon import LongHorizon
except ImportError:
    LongHorizon = None

from data_loader.preprocess_ett import preprocess_ett_dataset


ALLOWED_GROUPS = {"ETTh1", "ETTh2", "ETTm1", "ETTm2", "Weather", "Exchange"}


# =========================================================
# INTERNAL LONG LOADER
# =========================================================
def _load_ett_long(
    data_dir: str | Path,
    group: str,
) -> pd.DataFrame:
    if group not in ALLOWED_GROUPS:
        raise ValueError(f"group deve ser um destes: {sorted(ALLOWED_GROUPS)}")

    loaded = None
    last_error = None

    # Primeiro tenta LongHorizon2, que já funcionou para ETT e Weather.
    if LongHorizon2 is not None:
        try:
            try:
                loaded = LongHorizon2.load(
                    directory=str(data_dir),
                    group=group,
                    normalize=False,
                )
            except TypeError:
                loaded = LongHorizon2.load(
                    directory=str(data_dir),
                    group=group,
                )
        except Exception as e:
            last_error = e

    # Fallback para LongHorizon antigo.
    # Isso é útil principalmente para Exchange, que pode não existir no LongHorizon2.
    if loaded is None and LongHorizon is not None:
        try:
            loaded = LongHorizon.load(
                directory=str(data_dir),
                group=group,
            )
        except Exception as e:
            last_error = e

    if loaded is None:
        raise RuntimeError(
            f"Não foi possível carregar o grupo '{group}'. "
            f"Último erro: {last_error}"
        )

    df = loaded[0] if isinstance(loaded, tuple) else loaded
    df = df.copy()
    df["ds"] = pd.to_datetime(df["ds"])

    return df


def _pivot_long_to_wide_clean(df_long: pd.DataFrame) -> pd.DataFrame:
    """
    Converte long -> wide e corrige valores sentinela como -9999.

    Isso é importante principalmente para Weather, onde a coluna OT pode
    conter -9999 representando dado ausente/erro de medição.
    """
    wide = (
        df_long.pivot(index="ds", columns="unique_id", values="y")
        .sort_index()
    )

    # Corrige valores sentinela.
    wide = wide.replace(-9999, np.nan)

    # Interpola respeitando a ordem temporal.
    wide = wide.interpolate(method="linear", limit_direction="both")

    # Remove qualquer linha ainda incompleta.
    wide = wide.dropna()

    return wide


# =========================================================
# UNIVARIATE CSV
# =========================================================
def ensure_ett_csv(
    root_path: str | Path,
    data_name: str,
    target_col: str = "OT",
    data_dir: str | Path = "./nixtla_cache",
) -> Path:
    """
    Garante que o CSV univariado exista.
    """
    root_path = Path(root_path)
    csv_path = root_path / f"{data_name}.csv"

    if not csv_path.exists():
        print(f"[INFO] {csv_path} não encontrado. Gerando automaticamente...")
        root_path.mkdir(parents=True, exist_ok=True)

        preprocess_ett_dataset(
            group=data_name,
            data_dir=data_dir,
            out_dir=root_path,
            target_col=target_col,
            multivariate=False,
        )

    if not csv_path.exists():
        raise FileNotFoundError(
            f"Arquivo não encontrado mesmo após preprocessamento: {csv_path}"
        )

    return csv_path


def load_univariate_series(
    root_path: str | Path,
    data_name: str,
    target_col: str = "OT",
    data_dir: str | Path = "./nixtla_cache",
) -> np.ndarray:
    """
    Carrega série univariada [T, 1].
    """
    path = ensure_ett_csv(
        root_path=root_path,
        data_name=data_name,
        target_col=target_col,
        data_dir=data_dir,
    )

    df = pd.read_csv(path)

    if "date" not in df.columns:
        raise ValueError(f"{data_name}.csv precisa ter a coluna 'date'.")

    if target_col not in df.columns:
        raise ValueError(
            f"{data_name}.csv precisa ter a coluna alvo '{target_col}'."
        )

    series = df[[target_col]].to_numpy(dtype=np.float32)
    return series


# =========================================================
# MULTIVARIATE CSV
# =========================================================
def ensure_ett_multivariate_csv(
    root_path: str | Path,
    data_name: str,
    target_col: str = "OT",
    data_dir: str | Path = "./nixtla_cache",
) -> Path:
    """
    Garante que o CSV multivariado exista.
    Salva todas as variáveis: date + features.

    Também corrige valores sentinela como -9999 antes de salvar.
    """
    root_path = Path(root_path)
    csv_path = root_path / f"{data_name}_multivariate.csv"

    if not csv_path.exists():
        print(f"[INFO] {csv_path} não encontrado. Gerando automaticamente...")
        root_path.mkdir(parents=True, exist_ok=True)

        df_long = _load_ett_long(
            data_dir=data_dir,
            group=data_name,
        )

        wide = _pivot_long_to_wide_clean(df_long)

        if target_col not in wide.columns:
            fallback_col = wide.columns[-1]
            print(f"[WARN] {target_col} não encontrado → usando {fallback_col} como OT")
            wide = wide.rename(columns={fallback_col: "OT"})
            target_col = "OT"

        elif target_col != "OT":
            wide = wide.rename(columns={target_col: "OT"})
            target_col = "OT"

        wide = wide.reset_index().rename(columns={"ds": "date"})

        # Garante que OT fique como última coluna.
        if "OT" in wide.columns:
            cols = [c for c in wide.columns if c not in ["date", "OT"]]
            wide = wide[["date"] + cols + ["OT"]]

        wide.to_csv(csv_path, index=False)
        print(f"[OK] {data_name} salvo em {csv_path}")

    if not csv_path.exists():
        raise FileNotFoundError(
            f"Arquivo não encontrado mesmo após geração multivariada: {csv_path}"
        )

    return csv_path


def load_multivariate_series(
    root_path: str | Path,
    data_name: str,
    target_col: str = "OT",
    data_dir: str | Path = "./nixtla_cache",
):
    """
    Carrega série multivariada [T, C] e retorna:
    - series: np.ndarray [T, C]
    - target_idx: índice da coluna alvo
    - feature_cols: nomes das features
    """
    path = ensure_ett_multivariate_csv(
        root_path=root_path,
        data_name=data_name,
        target_col=target_col,
        data_dir=data_dir,
    )

    df = pd.read_csv(path)

    if "date" not in df.columns:
        raise ValueError(f"{path.name} precisa ter a coluna 'date'.")

    feature_cols = [c for c in df.columns if c != "date"]

    if target_col not in feature_cols:
        raise ValueError(f"{path.name} precisa ter a coluna alvo '{target_col}'.")

    series = df[feature_cols].to_numpy(dtype=np.float32)
    target_idx = feature_cols.index(target_col)

    return series, target_idx, feature_cols


def train_val_test_split_time(
    series: np.ndarray,
    train_ratio: float = 0.6,
    val_ratio: float = 0.2,
):
    """
    Chronological split into training, validation
    and test partitions.
    """

    if series.ndim != 2:
        raise ValueError("series must be [T, C]")

    if not 0.0 < train_ratio < 1.0:
        raise ValueError(
            "train_ratio must be between 0 and 1."
        )

    if not 0.0 < val_ratio < 1.0:
        raise ValueError(
            "val_ratio must be between 0 and 1."
        )

    if train_ratio + val_ratio >= 1.0:
        raise ValueError(
            "train_ratio + val_ratio must be less than 1."
        )

    total = series.shape[0]

    num_train = int(total * train_ratio)
    num_val = int(total * val_ratio)

    train_end = num_train
    val_end = num_train + num_val

    train = series[:train_end]
    val = series[train_end:val_end]
    test = series[val_end:]

    return train, val, test


# =========================================================
# DATASET UNIVARIADO OU MULTIVARIADO COM SAÍDA MULTIVARIADA
# x: [lookback, C]
# y: [horizon, C]
# =========================================================
class SlidingWindowDataset(Dataset):
    def __init__(
        self,
        series: np.ndarray,
        lookback: int,
        horizon: int,
        stride: int = 1,
    ):
        assert series.ndim == 2, "series must be [T, C]"

        self.series = series.astype(np.float32)
        self.lookback = lookback
        self.horizon = horizon
        self.stride = stride

        total = self.series.shape[0]
        end = total - (lookback + horizon) + 1

        self.idxs = list(range(0, max(0, end), stride))

        if len(self.idxs) == 0:
            raise ValueError(
                f"Série muito curta para lookback={lookback} e horizon={horizon}"
            )

    def __len__(self):
        return len(self.idxs)

    def __getitem__(self, idx: int):
        i = self.idxs[idx]

        x = self.series[i:i + self.lookback]
        y = self.series[i + self.lookback:i + self.lookback + self.horizon]

        return torch.from_numpy(x), torch.from_numpy(y)


# =========================================================
# DATASET MULTIVARIADO COM SAÍDA UNIVARIADA
# x: [lookback, C]
# y: [horizon, 1]
# =========================================================
class SlidingWindowTargetDataset(Dataset):
    def __init__(
        self,
        series: np.ndarray,
        lookback: int,
        horizon: int,
        target_idx: int,
        stride: int = 1,
    ):
        assert series.ndim == 2, "series must be [T, C]"

        self.series = series.astype(np.float32)
        self.lookback = lookback
        self.horizon = horizon
        self.target_idx = target_idx
        self.stride = stride

        total = self.series.shape[0]
        end = total - (lookback + horizon) + 1

        self.idxs = list(range(0, max(0, end), stride))

        if len(self.idxs) == 0:
            raise ValueError(
                f"Série muito curta para lookback={lookback} e horizon={horizon}"
            )

    def __len__(self):
        return len(self.idxs)

    def __getitem__(self, idx: int):
        i = self.idxs[idx]

        x = self.series[i:i + self.lookback]
        y_full = self.series[i + self.lookback:i + self.lookback + self.horizon]
        y = y_full[:, self.target_idx:self.target_idx + 1]

        return torch.from_numpy(x), torch.from_numpy(y)