from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
from statsmodels.tsa.statespace.sarimax import SARIMAX

try:
    import pmdarima as pm
    HAS_PMDARIMA = True
except Exception:
    pm = None
    HAS_PMDARIMA = False


@dataclass
class ARIMAConfig:
    name: str = "ARIMA"
    order: Tuple[int, int, int] = (1, 1, 1)
    seasonal_order: Optional[Tuple[int, int, int, int]] = None
    enforce_stationarity: bool = False
    enforce_invertibility: bool = False
    use_auto_arima: bool = False


class ARIMAFailure(RuntimeError):
    """A origem não produziu uma previsão ARIMA válida."""


def _converged(result) -> bool:
    info = getattr(result, "mle_retvals", None) or {}
    flag = info.get("converged")
    return isinstance(flag, (bool, np.bool_)) and bool(flag)


def _fit_info(result) -> str:
    info = getattr(result, "mle_retvals", None) or {}
    return (
        f"converged={info.get('converged')}, warnflag={info.get('warnflag')}, "
        f"iterations={info.get('iterations')}"
    )


def _check_forecast(forecast, horizon: int) -> np.ndarray:
    values = np.asarray(forecast, dtype=np.float64).reshape(-1)
    if values.size != horizon:
        raise ARIMAFailure(f"Previsão com {values.size} valores para H={horizon}")
    if not np.isfinite(values).all():
        raise ARIMAFailure("Previsão com NaN ou infinito")
    return values


def fit_forecast_arima_statsmodels(
    y_hist: np.ndarray,
    horizon: int,
    cfg: ARIMAConfig,
) -> np.ndarray:
    model = SARIMAX(
        y_hist,
        order=cfg.order,
        seasonal_order=cfg.seasonal_order,
        trend="n",
        enforce_stationarity=cfg.enforce_stationarity,
        enforce_invertibility=cfg.enforce_invertibility,
    )
    res = model.fit(disp=False)

    if not _converged(res):
        first = _fit_info(res)
        print(f"[WARN] ARIMA sem convergência confirmada ({first}). "
              "Nova tentativa com L-BFGS e gradiente aproximado.")
        res = model.fit(
            method="lbfgs",
            optim_score="approx",
            optim_complex_step=True,
            maxiter=50,
            disp=False,
        )
        if not _converged(res):
            raise ARIMAFailure(
                f"Convergência não confirmada após duas tentativas. "
                f"Primeira ({first}). Segunda ({_fit_info(res)})."
            )

    return _check_forecast(res.forecast(steps=horizon), horizon)


def fit_forecast_arima_auto(
    y_hist: np.ndarray,
    horizon: int,
) -> np.ndarray:
    if not HAS_PMDARIMA:
        raise ImportError("pmdarima não está instalado, mas use_auto_arima=True foi solicitado.")

    model = pm.auto_arima(
        y_hist,
        seasonal=False,
        m=1,
        start_p=0,
        start_q=0,
        max_p=3,
        max_q=3,
        d=None,
        stepwise=True,
        suppress_warnings=True,
        error_action="ignore",
        trace=False,
        information_criterion="aic",
    )
    result = getattr(model, "arima_res_", None)
    if not _converged(result):
        raise ARIMAFailure(f"Auto-ARIMA sem convergência confirmada ({_fit_info(result)})")
    return _check_forecast(model.predict(n_periods=horizon), horizon)
