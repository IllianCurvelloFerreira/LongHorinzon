from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.feature_selection import f_regression, mutual_info_regression
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from datasets.ett_sliding_window import (
    SlidingWindowDataset,
    SlidingWindowTargetDataset,
    load_multivariate_series,
    load_univariate_series,
    train_val_test_split_time,
)
from models.toeformer.blocks import MovingAvgDecomp
from models.toeformer.losses import toeformer_total_loss
from models.toeformer.model import TOEformer


@dataclass
class Metrics:
    mse: float
    mae: float
    smape: float


class TabularAutoencoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, latent_dim: int):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, input_dim),
        )

    def forward(self, x: torch.Tensor):
        z = self.encoder(x)
        x_hat = self.decoder(z)
        return x_hat, z


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: str,
    output_mean: np.ndarray,
    output_scale: np.ndarray,
):
    model.eval()

    mse_sum = 0.0
    mae_sum = 0.0
    smape_sum = 0.0
    n = 0

    mean_t = torch.as_tensor(
        output_mean,
        dtype=torch.float32,
        device=device,
    ).view(1, 1, -1)

    scale_t = torch.as_tensor(
        output_scale,
        dtype=torch.float32,
        device=device,
    ).view(1, 1, -1)

    eps = 1e-8

    for x, y in loader:
        x = x.to(device)
        y = y.to(device)

        y_hat, _, _ = model(x)

        # Mantém MSE e MAE no espaço normalizado, preservando o benchmark atual.
        mse_sum += torch.nn.functional.mse_loss(
            y_hat,
            y,
            reduction="sum",
        ).item()

        mae_sum += torch.nn.functional.l1_loss(
            y_hat,
            y,
            reduction="sum",
        ).item()

        # O sMAPE é calculado na escala original da série.
        y_original = y * scale_t + mean_t
        y_hat_original = y_hat * scale_t + mean_t

        denominator = torch.abs(y_original) + torch.abs(y_hat_original)

        smape_values = (
            2.0
            * torch.abs(y_hat_original - y_original)
            / torch.clamp(denominator, min=eps)
        )

        smape_sum += smape_values.sum().item()
        n += y.numel()

    mse = mse_sum / n
    mae = mae_sum / n
    smape = 100.0 * smape_sum / n

    return mse, mae, smape



@torch.no_grad()
def print_smape_diagnostics(
    model: nn.Module,
    loader: DataLoader,
    device: str,
    output_mean: np.ndarray,
    output_scale: np.ndarray,
):
    """
    Diagnóstico complementar do sMAPE por faixa de magnitude do valor real.

    Não altera treinamento, seleção do melhor checkpoint ou métricas finais.
    Apenas reavalia o conjunto de teste com o melhor modelo já carregado.

    As faixas são definidas pelo valor absoluto de y na escala original:
        |y| < 1
        1 <= |y| < 2
        2 <= |y| < 5
        5 <= |y| < 10
        |y| >= 10
    """
    model.eval()

    mean_t = torch.as_tensor(
        output_mean,
        dtype=torch.float32,
        device=device,
    ).view(1, 1, -1)

    scale_t = torch.as_tensor(
        output_scale,
        dtype=torch.float32,
        device=device,
    ).view(1, 1, -1)

    eps = 1e-8

    y_true_all = []
    y_pred_all = []

    for x, y in loader:
        x = x.to(device)
        y = y.to(device)

        y_hat, _, _ = model(x)

        y_original = y * scale_t + mean_t
        y_hat_original = y_hat * scale_t + mean_t

        y_true_all.append(
            y_original.detach().cpu().numpy().reshape(-1)
        )
        y_pred_all.append(
            y_hat_original.detach().cpu().numpy().reshape(-1)
        )

    y_true = np.concatenate(y_true_all)
    y_pred = np.concatenate(y_pred_all)

    abs_y = np.abs(y_true)

    denominator = np.abs(y_true) + np.abs(y_pred)
    smape_point = (
        200.0
        * np.abs(y_pred - y_true)
        / np.maximum(denominator, eps)
    )

    abs_error = np.abs(y_pred - y_true)

    buckets = [
        ("|y| < 1", abs_y < 1.0),
        ("1 <= |y| < 2", (abs_y >= 1.0) & (abs_y < 2.0)),
        ("2 <= |y| < 5", (abs_y >= 2.0) & (abs_y < 5.0)),
        ("5 <= |y| < 10", (abs_y >= 5.0) & (abs_y < 10.0)),
        ("|y| >= 10", abs_y >= 10.0),
    ]

    total = len(y_true)

    print("\n===== DIAGNÓSTICO sMAPE NO TESTE =====")
    print(
        "Faixa baseada em |y_true| na escala original. "
        "Os elementos correspondem às previsões das janelas do teste."
    )
    print(
        f"{'Faixa':<18} "
        f"{'N':>10} "
        f"{'% amostra':>11} "
        f"{'sMAPE':>10} "
        f"{'MAE orig.':>12}"
    )
    print("-" * 66)

    for label, mask in buckets:
        count = int(mask.sum())

        if count == 0:
            print(
                f"{label:<18} "
                f"{0:>10d} "
                f"{0.0:>10.2f}% "
                f"{'-':>10} "
                f"{'-':>12}"
            )
            continue

        share = 100.0 * count / total
        bucket_smape = float(np.mean(smape_point[mask]))
        bucket_mae = float(np.mean(abs_error[mask]))

        print(
            f"{label:<18} "
            f"{count:>10d} "
            f"{share:>10.2f}% "
            f"{bucket_smape:>9.2f}% "
            f"{bucket_mae:>12.4f}"
        )

    print("-" * 66)
    print(
        f"{'TOTAL':<18} "
        f"{total:>10d} "
        f"{100.0:>10.2f}% "
        f"{float(np.mean(smape_point)):>9.2f}% "
        f"{float(np.mean(abs_error)):>12.4f}"
    )

    negative_share = 100.0 * np.mean(y_true <= 0.0)
    near_zero_share = 100.0 * np.mean(abs_y < 2.0)

    print(
        f"\nValores com y_true <= 0: {negative_share:.2f}%"
    )
    print(
        f"Valores com |y_true| < 2: {near_zero_share:.2f}%"
    )

def apply_multivariate_pca(
    train_series: np.ndarray,
    val_series: np.ndarray,
    test_series: np.ndarray,
    target_idx: int,
    pca_components: int,
):
    if pca_components <= 0:
        raise ValueError("Quando use_pca=True, pca_components deve ser > 0.")

    train_target = train_series[:, target_idx:target_idx + 1]
    val_target = val_series[:, target_idx:target_idx + 1]
    test_target = test_series[:, target_idx:target_idx + 1]

    other_idx = [i for i in range(train_series.shape[1]) if i != target_idx]

    if len(other_idx) == 0:
        return train_target, val_target, test_target, 0, 1

    train_other = train_series[:, other_idx]
    val_other = val_series[:, other_idx]
    test_other = test_series[:, other_idx]

    n_components = min(pca_components, train_other.shape[1])

    pca = PCA(n_components=n_components)
    train_pca = pca.fit_transform(train_other).astype(np.float32)
    val_pca = pca.transform(val_other).astype(np.float32)
    test_pca = pca.transform(test_other).astype(np.float32)

    train_new = np.concatenate([train_target, train_pca], axis=1).astype(np.float32)
    val_new = np.concatenate([val_target, val_pca], axis=1).astype(np.float32)
    test_new = np.concatenate([test_target, test_pca], axis=1).astype(np.float32)

    return train_new, val_new, test_new, 0, train_new.shape[1]


def apply_multivariate_pls(
    train_series: np.ndarray,
    val_series: np.ndarray,
    test_series: np.ndarray,
    target_idx: int,
    pls_components: int,
):
    if pls_components <= 0:
        raise ValueError("Quando use_pls=True, pls_components deve ser > 0.")

    train_target = train_series[:, target_idx:target_idx + 1]
    val_target = val_series[:, target_idx:target_idx + 1]
    test_target = test_series[:, target_idx:target_idx + 1]

    other_idx = [i for i in range(train_series.shape[1]) if i != target_idx]

    if len(other_idx) == 0:
        return train_target, val_target, test_target, 0, 1

    train_other = train_series[:, other_idx]
    val_other = val_series[:, other_idx]
    test_other = test_series[:, other_idx]

    n_components = min(pls_components, train_other.shape[1])

    pls = PLSRegression(n_components=n_components)
    pls.fit(train_other, train_target)

    train_pls = pls.transform(train_other).astype(np.float32)
    val_pls = pls.transform(val_other).astype(np.float32)
    test_pls = pls.transform(test_other).astype(np.float32)

    train_new = np.concatenate([train_target, train_pls], axis=1).astype(np.float32)
    val_new = np.concatenate([val_target, val_pls], axis=1).astype(np.float32)
    test_new = np.concatenate([test_target, test_pls], axis=1).astype(np.float32)

    return train_new, val_new, test_new, 0, train_new.shape[1]


def apply_multivariate_feature_selection(
    train_series: np.ndarray,
    val_series: np.ndarray,
    test_series: np.ndarray,
    target_idx: int,
    feat_select_k: int,
    method: str = "mutual_info",
):
    if feat_select_k <= 0:
        raise ValueError("Quando use_feat_select=True, feat_select_k deve ser > 0.")

    train_target = train_series[:, target_idx:target_idx + 1]
    val_target = val_series[:, target_idx:target_idx + 1]
    test_target = test_series[:, target_idx:target_idx + 1]

    other_idx = [i for i in range(train_series.shape[1]) if i != target_idx]

    if len(other_idx) == 0:
        return train_target, val_target, test_target, 0, 1

    train_other = train_series[:, other_idx]
    val_other = val_series[:, other_idx]
    test_other = test_series[:, other_idx]

    y_train = train_target.ravel()

    if method == "mutual_info":
        scores = mutual_info_regression(train_other, y_train, random_state=42)
    elif method == "f_regression":
        scores, _ = f_regression(train_other, y_train)
        scores = np.nan_to_num(scores, nan=0.0, posinf=0.0, neginf=0.0)
    else:
        raise ValueError("feat_select_method deve ser 'mutual_info' ou 'f_regression'.")

    k = min(feat_select_k, train_other.shape[1])
    selected_local_idx = np.argsort(scores)[::-1][:k]

    train_sel = train_other[:, selected_local_idx].astype(np.float32)
    val_sel = val_other[:, selected_local_idx].astype(np.float32)
    test_sel = test_other[:, selected_local_idx].astype(np.float32)

    train_new = np.concatenate([train_target, train_sel], axis=1).astype(np.float32)
    val_new = np.concatenate([val_target, val_sel], axis=1).astype(np.float32)
    test_new = np.concatenate([test_target, test_sel], axis=1).astype(np.float32)

    return train_new, val_new, test_new, 0, train_new.shape[1]


def apply_multivariate_autoencoder(
    train_series: np.ndarray,
    val_series: np.ndarray,
    test_series: np.ndarray,
    target_idx: int,
    ae_components: int,
    ae_hidden_dim: int,
    ae_epochs: int,
    ae_learning_rate: float,
    ae_batch_size: int,
    device: str,
):
    if ae_components <= 0:
        raise ValueError("Quando use_autoencoder=True, ae_components deve ser > 0.")

    train_target = train_series[:, target_idx:target_idx + 1]
    val_target = val_series[:, target_idx:target_idx + 1]
    test_target = test_series[:, target_idx:target_idx + 1]

    other_idx = [i for i in range(train_series.shape[1]) if i != target_idx]

    if len(other_idx) == 0:
        return train_target, val_target, test_target, 0, 1

    train_other = train_series[:, other_idx].astype(np.float32)
    val_other = val_series[:, other_idx].astype(np.float32)
    test_other = test_series[:, other_idx].astype(np.float32)

    latent_dim = min(ae_components, train_other.shape[1])
    hidden_dim = max(ae_hidden_dim, latent_dim)

    ae = TabularAutoencoder(
        input_dim=train_other.shape[1],
        hidden_dim=hidden_dim,
        latent_dim=latent_dim,
    ).to(device)

    optimizer = torch.optim.Adam(ae.parameters(), lr=ae_learning_rate)
    criterion = nn.MSELoss()

    train_tensor = torch.tensor(train_other, dtype=torch.float32)
    train_loader = DataLoader(
        TensorDataset(train_tensor),
        batch_size=ae_batch_size,
        shuffle=True,
        drop_last=False,
    )

    ae.train()
    for _ in range(ae_epochs):
        for (xb,) in train_loader:
            xb = xb.to(device)
            x_hat, _ = ae(xb)
            loss = criterion(x_hat, xb)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    ae.eval()
    with torch.no_grad():
        train_z = ae.encoder(
            torch.tensor(train_other, dtype=torch.float32, device=device)
        ).cpu().numpy().astype(np.float32)

        val_z = ae.encoder(
            torch.tensor(val_other, dtype=torch.float32, device=device)
        ).cpu().numpy().astype(np.float32)

        test_z = ae.encoder(
            torch.tensor(test_other, dtype=torch.float32, device=device)
        ).cpu().numpy().astype(np.float32)

    train_new = np.concatenate([train_target, train_z], axis=1).astype(np.float32)
    val_new = np.concatenate([val_target, val_z], axis=1).astype(np.float32)
    test_new = np.concatenate([test_target, test_z], axis=1).astype(np.float32)

    return train_new, val_new, test_new, 0, train_new.shape[1]


def build_loaders(args, device: str):
    if args.input_mode == "univariate":
        series = load_univariate_series(
            root_path=args.root_path,
            data_name=args.data,
            target_col=args.target,
            data_dir=args.data_dir,
        )

        target_idx = 0
        feature_dim = 1

        train_series, val_series, test_series = train_val_test_split_time(
            series,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
        )

        scaler = StandardScaler()
        train_series = scaler.fit_transform(train_series).astype(np.float32)
        val_series = scaler.transform(val_series).astype(np.float32)
        test_series = scaler.transform(test_series).astype(np.float32)

        output_mean = scaler.mean_.astype(np.float32)
        output_scale = scaler.scale_.astype(np.float32)

        train_ds = SlidingWindowDataset(
            train_series,
            lookback=args.lookback,
            horizon=args.horizon,
            stride=args.stride,
        )
        val_ds = SlidingWindowDataset(
            np.concatenate(
                [train_series[-args.lookback:], val_series],
                axis=0
            ),
            lookback=args.lookback,
            horizon=args.horizon,
            stride=args.stride,
        )
        test_ds = SlidingWindowDataset(
            np.concatenate(
                [val_series[-args.lookback:], test_series],
                axis=0
            ),
            lookback=args.lookback,
            horizon=args.horizon,
            stride=args.horizon,
        )

    elif args.input_mode == "multivariate":
        series, target_idx, feature_cols = load_multivariate_series(
            root_path=args.root_path,
            data_name=args.data,
            target_col=args.target,
            data_dir=args.data_dir,
        )

        original_target_idx = target_idx
        feature_dim = len(feature_cols)

        train_series, val_series, test_series = train_val_test_split_time(
            series,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
        )

        scaler = StandardScaler()
        train_series = scaler.fit_transform(train_series).astype(np.float32)
        val_series = scaler.transform(val_series).astype(np.float32)
        test_series = scaler.transform(test_series).astype(np.float32)

        if args.output_mode == "multivariate":
            output_mean = scaler.mean_.astype(np.float32)
            output_scale = scaler.scale_.astype(np.float32)
        else:
            output_mean = np.array(
                [scaler.mean_[original_target_idx]],
                dtype=np.float32,
            )
            output_scale = np.array(
                [scaler.scale_[original_target_idx]],
                dtype=np.float32,
            )

        if args.use_pca:
            train_series, val_series, test_series, target_idx, feature_dim = apply_multivariate_pca(
                train_series=train_series,
                val_series=val_series,
                test_series=test_series,
                target_idx=target_idx,
                pca_components=args.pca_components,
            )

        if args.use_pls:
            train_series, val_series, test_series, target_idx, feature_dim = apply_multivariate_pls(
                train_series=train_series,
                val_series=val_series,
                test_series=test_series,
                target_idx=target_idx,
                pls_components=args.pls_components,
            )

        if args.use_feat_select:
            train_series, val_series, test_series, target_idx, feature_dim = apply_multivariate_feature_selection(
                train_series=train_series,
                val_series=val_series,
                test_series=test_series,
                target_idx=target_idx,
                feat_select_k=args.feat_select_k,
                method=args.feat_select_method,
            )

        if args.use_autoencoder:
            train_series, val_series, test_series, target_idx, feature_dim = apply_multivariate_autoencoder(
                train_series=train_series,
                val_series=val_series,
                test_series=test_series,
                target_idx=target_idx,
                ae_components=args.ae_components,
                ae_hidden_dim=args.ae_hidden_dim,
                ae_epochs=args.ae_epochs,
                ae_learning_rate=args.ae_learning_rate,
                ae_batch_size=args.ae_batch_size,
                device=device,
            )

        if args.output_mode == "multivariate":
            train_ds = SlidingWindowDataset(
                train_series,
                lookback=args.lookback,
                horizon=args.horizon,
                stride=args.stride,
            )
            val_ds = SlidingWindowDataset(
                np.concatenate(
                    [train_series[-args.lookback:], val_series],
                    axis=0
                ),
                lookback=args.lookback,
                horizon=args.horizon,
                stride=args.stride,
            )
            test_ds = SlidingWindowDataset(
                np.concatenate(
                    [val_series[-args.lookback:], test_series],
                    axis=0
                ),
                lookback=args.lookback,
                horizon=args.horizon,
                stride=args.horizon,
            )
        else:
            train_ds = SlidingWindowTargetDataset(
                train_series,
                lookback=args.lookback,
                horizon=args.horizon,
                target_idx=target_idx,
                stride=args.stride,
            )
            val_ds = SlidingWindowTargetDataset(
                np.concatenate(
                    [train_series[-args.lookback:], val_series],
                    axis=0
                ),
                lookback=args.lookback,
                horizon=args.horizon,
                target_idx=target_idx,
                stride=args.stride,
            )
            test_ds = SlidingWindowTargetDataset(
                np.concatenate(
                    [val_series[-args.lookback:], test_series],
                    axis=0
                ),
                lookback=args.lookback,
                horizon=args.horizon,
                target_idx=target_idx,
                stride=args.horizon,
            )

    else:
        raise ValueError("input_mode deve ser 'univariate' ou 'multivariate'.")

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=args.num_workers,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=args.num_workers,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=args.num_workers,
    )

    return (
        train_loader,
        val_loader,
        test_loader,
        target_idx,
        feature_dim,
        output_mean,
        output_scale,
    )


def build_decomposition_target(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    args,
    target_idx: int,
):
    """
    Monta a sequência usada para calcular a decomposição verdadeira
    de season/trend.

    - univariate: usa x e y diretamente.
    - multivariate + output_mode=target: usa apenas o canal alvo.
    - multivariate + output_mode=multivariate: usa todos os canais.
    """
    if args.input_mode == "univariate":
        xy_target = torch.cat([x, y], dim=1)

    elif args.output_mode == "multivariate":
        xy_target = torch.cat([x, y], dim=1)

    else:
        x_target = x[:, :, target_idx:target_idx + 1]
        xy_target = torch.cat([x_target, y], dim=1)

    season_xy, trend_xy = model.decomp(xy_target)

    y_season_true = season_xy[:, -args.horizon:, :]
    y_trend_true = trend_xy[:, -args.horizon:, :]

    return y_season_true, y_trend_true


def run_experiment(args, run_seed: int, device: str, set_seed_fn):
    set_seed_fn(run_seed)

    (
        train_loader,
        val_loader,
        test_loader,
        target_idx,
        feature_dim,
        output_mean,
        output_scale,
    ) = build_loaders(
        args,
        device=device,
    )

    if args.output_mode == "multivariate":
        c_out = feature_dim
        model_target_idx = None
    else:
        c_out = 1
        model_target_idx = target_idx

    model = TOEformer(
        c_in=feature_dim,
        c_out=c_out,
        target_idx=model_target_idx,
        lookback=args.lookback,
        horizon=args.horizon,
        d_model=args.d_model,
        n_heads=args.n_heads,
        decomp_kernel=args.decomp_kernel,
        k_global=args.k_global,
        k_local=args.k_local,
        dropout=args.dropout,
    ).to(device)

    model.decomp = MovingAvgDecomp(kernel_size=model.decomp.kernel_size).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)

    best_val = float("inf")
    best_state = None

    print(
        f"\n===== Run seed={run_seed} | data={args.data} | horizon={args.horizon} | "
        f"input_mode={args.input_mode} | output_mode={args.output_mode} | "
        f"use_pca={args.use_pca} | use_pls={args.use_pls} | "
        f"use_feat_select={args.use_feat_select} | "
        f"use_autoencoder={args.use_autoencoder} | device={device} ====="
    )

    for epoch in range(1, args.train_epochs + 1):
        model.train()

        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)

            y_hat, y_season_pred, y_trend_pred = model(x)

            y_season_true, y_trend_true = build_decomposition_target(
                model=model,
                x=x,
                y=y,
                args=args,
                target_idx=target_idx,
            )

            loss, mse, lrve = toeformer_total_loss(
                y_true=y,
                y_hat=y_hat,
                y_season_true=y_season_true,
                y_season_pred=y_season_pred,
                y_trend_true=y_trend_true,
                y_trend_pred=y_trend_pred,
                lam1=args.lam1,
                lam2=args.lam2,
                alpha=args.alpha,
            )

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        val_mse, val_mae, val_smape = evaluate(
            model,
            val_loader,
            device,
            output_mean,
            output_scale,
        )

        if val_mse < best_val:
            best_val = val_mse
            best_state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
            }

        print(
            f"Epoch {epoch:02d} | "
            f"Val MSE={val_mse:.6f} | "
            f"Val MAE={val_mae:.6f} | "
            f"Val sMAPE={val_smape:.2f}% | "
            f"Best={best_val:.6f}"
        )

    if best_state is not None:
        model.load_state_dict(best_state)

    test_mse, test_mae, test_smape = evaluate(
        model,
        test_loader,
        device,
        output_mean,
        output_scale,
    )

    print(
        f"TEST | "
        f"MSE={test_mse:.6f} | "
        f"MAE={test_mae:.6f} | "
        f"sMAPE={test_smape:.2f}%"
    )

    if getattr(args, "smape_diagnostics", False):
        print_smape_diagnostics(
            model=model,
            loader=test_loader,
            device=device,
            output_mean=output_mean,
            output_scale=output_scale,
        )

    return Metrics(
        mse=test_mse,
        mae=test_mae,
        smape=test_smape,
    )
