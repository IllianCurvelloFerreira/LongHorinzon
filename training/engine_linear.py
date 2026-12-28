"""Treino, seleção temporal e avaliação de DLinear e NLinear."""
from __future__ import annotations

import copy
import random
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from models.linear import DLinear, NLinear

MODELS = {"DLinear": DLinear, "NLinear": NLinear}


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_model(name, length, h, args, seed):
    seed_all(seed)
    if name == "DLinear":
        model = DLinear(length, h, args.kernel_size)
    else:
        model = MODELS[name](length, h)
    return model.to(args.device)


def as_matrix(values):
    x = np.asarray(values, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    if x.ndim != 2 or not x.size or not np.isfinite(x).all():
        raise ValueError("Dados vazios, não finitos ou com dimensões incorretas.")
    return x


def windows(z, start, end, length, h, stride):
    """start e end delimitam os alvos. O contexto sempre termina antes do alvo."""
    if min(length, h, stride) < 1 or start < length or end > len(z) or end-start < h:
        raise ValueError(f"Janela inviável para [{start},{end}), L={length}, H={h}")
    # unfold é uma visão. Não materializa todas as janelas em memória.
    blocks = z[start-length:end].unfold(0, length+h, stride).transpose(1, 2)
    return blocks[:, :length], blocks[:, length:]


def normalized(values, scaler, device):
    return torch.as_tensor(scaler.transform(values), dtype=torch.float32, device=device)


def fit_epoch(model, optimizer, batches, batch_size):
    model.train()
    x, y = batches
    order = torch.randperm(len(x), device=x.device)
    for indices in order.split(batch_size):
        optimizer.zero_grad(set_to_none=True)
        error = model(x[indices]) - y[indices]
        loss = error.square().mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()


@torch.no_grad()
def predict(model, x, target, batch_size):
    model.eval()
    output = torch.cat([model(b)[:, :, target] for b in x.split(batch_size)])
    pred = output.cpu().numpy().astype(np.float64)
    if not np.isfinite(pred).all():
        raise FloatingPointError("Previsão inválida.")
    return pred


def select_epoch(model, train, validation, target, args):
    opt = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    curve = []
    state, best, epoch, stale = None, float("inf"), 0, 0
    truth = validation[1][:, :, target].cpu().numpy().astype(np.float64)
    for i in range(1, args.train_epochs + 1):
        fit_epoch(model, opt, train, args.batch_size)
        pred = predict(model, validation[0], target, args.batch_size)
        if pred.shape != truth.shape:
            raise ValueError("Dimensão da previsão de validação incorreta.")
        val = float(np.mean((pred-truth)**2))
        if not np.isfinite(val):
            raise FloatingPointError("MSE de validação inválido.")
        curve.append(val)
        if val < best:
            best, epoch, state, stale = val, i, copy.deepcopy(model.state_dict()), 0
        else:
            stale += 1
            if args.patience and stale >= args.patience:
                break
    if state is None:
        raise RuntimeError("Nenhuma época selecionada.")
    model.load_state_dict(state)
    return epoch, curve


def scores(true, pred_z, mean, scale, mase_history=None, period=1):
    true, pred_z = np.asarray(true, dtype=float), np.asarray(pred_z, dtype=float)
    if true.size == 0 or true.shape != pred_z.shape or scale <= 0:
        raise ValueError("Previsões incompletas ou escala inválida.")
    pred = pred_z * scale + mean
    delta = pred - true
    with np.errstate(over="raise", invalid="raise"):
        denom = np.maximum(np.abs(true) + np.abs(pred), 1e-8)
        metrics = dict(MSE=float(np.mean((delta / scale)**2)),
                       MAE=float(np.mean(np.abs(delta / scale))),
                       sMAPE_pct=float(np.mean(200 * np.abs(delta) / denom)),
                       MSE_original=float(np.mean(delta**2)),
                       MAE_original=float(np.mean(np.abs(delta))))
    if not np.isfinite(list(metrics.values())).all():
        raise FloatingPointError("Métrica não finita.")
    if mase_history is not None:
        hist = np.asarray(mase_history).reshape(-1)
        diff = np.mean(np.abs(hist[period:] - hist[:-period])) if len(hist)>period else 0.0
        metrics["MASE"] = metrics["MAE_original"]/float(diff) if diff > 1e-12 else None
    return metrics, pred


def run_long(values, name, h, target, args, seed):
    values = as_matrix(values)
    n, length = len(values), h
    a = int(0.6*n)
    b = a + int(0.2*n)
    scaler = StandardScaler().fit(values[:a])
    z = normalized(values[:b], scaler, args.device)
    train = windows(z, length, a, length, h, 1)
    val = windows(z, a, b, length, h, 1)
    model = make_model(name, length, h, args, seed)
    epoch, curve = select_epoch(model, train, val, target, args)
    # Só aqui começa a avaliação de teste. O passo entre origens é H.
    z_test = normalized(values[b-length:], scaler, args.device)
    x, _ = windows(z_test, length, len(z_test), length, h, h)
    count = (n-b)//h
    pred_z = predict(model, x, target, args.batch_size)
    if pred_z.shape != (count, h):
        raise RuntimeError("Cobertura do teste incompleta.")
    truth = values[b:b+count*h, target].reshape(count, h)
    met, pred = scores(truth, pred_z, scaler.mean_[target], scaler.scale_[target])
    return dict(**met, train_length=a, val_length=b-a, test_length=n-b,
                lookback=length, horizon=h, train_windows=len(train[0]),
                val_windows=len(val[0]), test_stride=h, origins_expected=count,
                origins_valid=len(pred), test_remainder=n-b-count*h,
                selected_epoch=epoch, validation_MSE=curve[epoch-1], epochs_run=len(curve),
                scale_mean=float(scaler.mean_[target]), scale_std=float(scaler.scale_[target]),
                refit_full_history=False), curve, truth, pred


def run_m3(history, truth, name, h, period, args, seed):
    history = as_matrix(history)
    length = args.lookback
    if history.shape[1] != 1 or len(history) < length + 2*h:
        raise ValueError(f"Histórico insuficiente para L={length} e H={h}.")
    a = len(history)-h
    scaler = StandardScaler().fit(history[:a])
    z = normalized(history, scaler, args.device)
    train = windows(z, length, a, length, h, 1)
    val = windows(z, a, len(history), length, h, 1)
    model = make_model(name, length, h, args, seed)
    epoch, curve = select_epoch(model, train, val, 0, args)

    # Novo ajuste, mesma inicialização. A época foi decidida sem o teste oficial.
    final_scaler = StandardScaler().fit(history)
    full = normalized(history, final_scaler, args.device)
    batches = windows(full, length, len(history), length, h, 1)
    final_model = make_model(name, length, h, args, seed)
    opt = torch.optim.Adam(final_model.parameters(), lr=args.learning_rate)
    for _ in range(epoch):
        fit_epoch(final_model, opt, batches, args.batch_size)
    pred_z = predict(final_model, full[-length:].unsqueeze(0), 0, args.batch_size)
    y = np.asarray(truth, dtype=np.float64).reshape(1, -1)
    if y.shape != (1, h) or pred_z.shape != y.shape:
        raise ValueError("Teste oficial incompatível com o horizonte.")
    met, pred = scores(y, pred_z, final_scaler.mean_[0], final_scaler.scale_[0], history, period)
    return dict(**met, train_length=a, val_length=h, test_length=h, history_length=len(history),
                lookback=length, horizon=h, train_windows=len(train[0]),
                val_windows=1, test_stride=h, origins_expected=1, origins_valid=1,
                test_remainder=0, train_windows_refit=len(batches[0]),
                selected_epoch=epoch, validation_MSE=curve[epoch-1], epochs_run=len(curve),
                scale_mean=float(final_scaler.mean_[0]), scale_std=float(final_scaler.scale_[0]),
                refit_full_history=True), curve, y, pred
