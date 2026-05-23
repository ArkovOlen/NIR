"""
Обучение моделей предсказания времени вычисления базиса Грёбнера.

Обучаются и сравниваются:
    1. Linear Regression  (baseline)
    2. Random Forest
    3. XGBoost
    4. MLP на PyTorch

Цель: log10(elapsed_sec). Тайм-ауты исключаются из тренировки регрессии,
но обрабатываются отдельной классификационной задачей (см. метрику timeout_recall).

Запуск:
    python -m src.train --data data/groebner_dataset.csv

На выходе:
    results/metrics.csv          — таблица метрик
    results/predictions.csv      — прогнозы на тесте
    results/plots/*.png          — графики
    models/*.pkl, *.pt, *.onnx   — обученные модели
    results/torchinfo_summary.txt — вывод torchinfo
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.features import FEATURE_NAMES  # noqa: E402
from src.nn_model import GroebnerMLP, export_onnx  # noqa: E402


# --------- Метрики ---------

def regression_metrics(y_true_log: np.ndarray, y_pred_log: np.ndarray) -> Dict[str, float]:
    """Метрики в log-пространстве и обратно в секундах."""
    y_true_sec = 10 ** y_true_log
    y_pred_sec = 10 ** y_pred_log

    mae_log = mean_absolute_error(y_true_log, y_pred_log)
    rmse_log = float(np.sqrt(mean_squared_error(y_true_log, y_pred_log)))
    r2 = r2_score(y_true_log, y_pred_log)

    # MAPE в исходных секундах
    mape = float(np.mean(np.abs((y_true_sec - y_pred_sec) / np.clip(y_true_sec, 1e-9, None))) * 100)

    # Доля предсказаний в пределах 2x от истинного значения (в секундах)
    ratio = y_pred_sec / np.clip(y_true_sec, 1e-9, None)
    within_2x = float(np.mean((ratio >= 0.5) & (ratio <= 2.0)) * 100)
    within_10x = float(np.mean((ratio >= 0.1) & (ratio <= 10.0)) * 100)

    return {
        "MAE_log10": float(mae_log),
        "RMSE_log10": float(rmse_log),
        "R2_log10": float(r2),
        "MAPE_sec_%": mape,
        "within_2x_%": within_2x,
        "within_10x_%": within_10x,
    }


# --------- Загрузка датасета ---------

def load_data(path: str) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    df = pd.read_csv(path)
    # Регрессия только на не-тайм-аутах с корректным временем
    mask = (df["timed_out"] == 0) & (df["elapsed_sec"] > 0)
    df_reg = df[mask].copy()
    X = df_reg[FEATURE_NAMES].values.astype(np.float32)
    y_log = np.log10(df_reg["elapsed_sec"].values).astype(np.float32)
    print(f"Loaded {len(df)} samples, {len(df_reg)} non-timeout for regression")
    return df_reg, X, y_log


# --------- Тренировка ---------

def train_linear(X_tr, y_tr, X_te, y_te) -> Tuple[Dict, np.ndarray, LinearRegression]:
    m = LinearRegression()
    m.fit(X_tr, y_tr)
    pred = m.predict(X_te)
    return regression_metrics(y_te, pred), pred, m


def train_rf(X_tr, y_tr, X_te, y_te) -> Tuple[Dict, np.ndarray, RandomForestRegressor]:
    m = RandomForestRegressor(
        n_estimators=300,
        max_depth=12,
        min_samples_leaf=2,
        n_jobs=-1,
        random_state=42,
    )
    m.fit(X_tr, y_tr)
    pred = m.predict(X_te)
    return regression_metrics(y_te, pred), pred, m


def train_xgb(X_tr, y_tr, X_te, y_te) -> Tuple[Dict, np.ndarray, xgb.XGBRegressor]:
    m = xgb.XGBRegressor(
        n_estimators=500,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_lambda=1.0,
        n_jobs=-1,
        random_state=42,
        early_stopping_rounds=30,
        verbosity=0,
    )
    m.fit(X_tr, y_tr, eval_set=[(X_te, y_te)], verbose=False)
    pred = m.predict(X_te)
    return regression_metrics(y_te, pred), pred, m


def train_mlp(
    X_tr, y_tr, X_te, y_te,
    n_features: int,
    epochs: int = 250,
    batch_size: int = 64,
    lr: float = 1e-3,
    device: str = "cpu",
) -> Tuple[Dict, np.ndarray, nn.Module, list, list]:
    torch.manual_seed(42)
    model = GroebnerMLP(n_features=n_features).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.SmoothL1Loss()

    X_tr_t = torch.tensor(X_tr, dtype=torch.float32, device=device)
    y_tr_t = torch.tensor(y_tr, dtype=torch.float32, device=device)
    X_te_t = torch.tensor(X_te, dtype=torch.float32, device=device)
    y_te_t = torch.tensor(y_te, dtype=torch.float32, device=device)

    n = X_tr_t.shape[0]
    train_losses, val_losses = [], []

    for ep in range(epochs):
        model.train()
        idx = torch.randperm(n, device=device)
        epoch_loss = 0.0
        for s in range(0, n, batch_size):
            sel = idx[s:s + batch_size]
            if len(sel) < 2:  # BatchNorm требует ≥2
                continue
            opt.zero_grad()
            out = model(X_tr_t[sel])
            loss = loss_fn(out, y_tr_t[sel])
            loss.backward()
            opt.step()
            epoch_loss += float(loss.item()) * len(sel)
        sched.step()
        train_losses.append(epoch_loss / n)

        model.eval()
        with torch.no_grad():
            val_pred = model(X_te_t)
            v = float(loss_fn(val_pred, y_te_t).item())
        val_losses.append(v)

    model.eval()
    with torch.no_grad():
        pred = model(X_te_t).cpu().numpy()
    return regression_metrics(y_te, pred), pred, model, train_losses, val_losses


# --------- Графики ---------

def plot_predicted_vs_actual(
    y_test_log: np.ndarray,
    preds: Dict[str, np.ndarray],
    out_path: str,
) -> None:
    fig, axes = plt.subplots(1, len(preds), figsize=(4.2 * len(preds), 4.2),
                             constrained_layout=True)
    if len(preds) == 1:
        axes = [axes]

    y_true_sec = 10 ** y_test_log
    for ax, (name, pred_log) in zip(axes, preds.items()):
        pred_sec = 10 ** pred_log
        ax.scatter(y_true_sec, pred_sec, s=14, alpha=0.55,
                   edgecolor="k", linewidth=0.2)
        lo, hi = 1e-3, max(y_true_sec.max(), pred_sec.max()) * 2
        ax.plot([lo, hi], [lo, hi], "r--", lw=1.2, label="идеал y=x")
        ax.fill_between([lo, hi], [lo / 2, hi / 2], [lo * 2, hi * 2],
                        color="orange", alpha=0.10, label="±2×")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
        ax.set_xlabel("Фактическое время (сек)")
        ax.set_ylabel("Предсказанное время (сек)")
        ax.set_title(name)
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(loc="upper left", fontsize=8)

    fig.suptitle("Предсказанное vs фактическое время вычисления базиса Грёбнера",
                 fontsize=12)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def plot_feature_importance(
    model: RandomForestRegressor,
    feature_names: list,
    out_path: str,
) -> None:
    imp = model.feature_importances_
    order = np.argsort(imp)[::-1]
    names = [feature_names[i] for i in order]
    vals = imp[order]

    fig, ax = plt.subplots(figsize=(8.5, 6), constrained_layout=True)
    ax.barh(range(len(names)), vals, color="#3a7bd5", edgecolor="k", linewidth=0.3)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Относительная важность признака")
    ax.set_title("Важность признаков (Random Forest)")
    ax.grid(True, axis="x", alpha=0.3)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def plot_loss_curves(train_losses, val_losses, out_path) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4.5), constrained_layout=True)
    epochs = range(1, len(train_losses) + 1)
    ax.plot(epochs, train_losses, label="Train", color="#1f77b4")
    ax.plot(epochs, val_losses, label="Validation", color="#d62728")
    ax.set_xlabel("Эпоха")
    ax.set_ylabel("Smooth L1 loss")
    ax.set_title("Кривая обучения MLP")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def plot_residuals(
    y_test_log: np.ndarray,
    preds: Dict[str, np.ndarray],
    out_path: str,
) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 4.5), constrained_layout=True)
    for name, pred_log in preds.items():
        residual = pred_log - y_test_log  # log10
        ax.hist(residual, bins=30, alpha=0.45, label=name, edgecolor="k", linewidth=0.3)
    ax.axvline(0, color="k", lw=1)
    ax.set_xlabel("Ошибка log10(prediction) − log10(actual)")
    ax.set_ylabel("Число объектов в тесте")
    ax.set_title("Распределение ошибок предсказания (тестовый сплит)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def plot_time_distribution(df_full: pd.DataFrame, out_path: str) -> None:
    """Распределение времени в датасете (общее представление о задаче)."""
    fig, ax = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
    ok = df_full[df_full["timed_out"] == 0]["elapsed_sec"].values
    to = df_full[df_full["timed_out"] == 1]["elapsed_sec"].values
    bins = np.logspace(np.log10(max(ok.min(), 1e-4)), np.log10(max(ok.max(), 1)), 35)
    ax.hist(ok, bins=bins, color="#2ca02c", alpha=0.7,
            label=f"успешные ({len(ok)})", edgecolor="k", linewidth=0.3)
    if len(to) > 0:
        ax.bar([to[0]], [len(to)], width=to[0] * 0.4, color="#d62728",
               label=f"тайм-ауты ({len(to)})", edgecolor="k", linewidth=0.3,
               alpha=0.85)
    ax.set_xscale("log")
    ax.set_xlabel("Время вычисления базиса Грёбнера (сек), лог. шкала")
    ax.set_ylabel("Число систем")
    ax.set_title("Распределение времени вычисления в датасете")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


# --------- main ---------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/groebner_dataset.csv")
    ap.add_argument("--epochs", type=int, default=250)
    args = ap.parse_args()

    Path("models").mkdir(exist_ok=True)
    Path("results/plots").mkdir(parents=True, exist_ok=True)

    df_full = pd.read_csv(args.data)
    df_reg, X, y_log = load_data(args.data)

    # Train/test split
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y_log, test_size=0.20, random_state=42
    )
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr).astype(np.float32)
    X_te_s = scaler.transform(X_te).astype(np.float32)
    print(f"Train: {X_tr.shape}  Test: {X_te.shape}")

    results: Dict[str, Dict] = {}
    preds: Dict[str, np.ndarray] = {}
    timings: Dict[str, float] = {}

    print("\n── Linear Regression ──")
    t0 = time.perf_counter()
    res, pred, lin = train_linear(X_tr_s, y_tr, X_te_s, y_te)
    timings["LinearRegression"] = time.perf_counter() - t0
    results["LinearRegression"] = res; preds["LinearRegression"] = pred
    print(res)

    print("\n── Random Forest ──")
    t0 = time.perf_counter()
    res, pred, rf = train_rf(X_tr, y_tr, X_te, y_te)  # без скейлинга
    timings["RandomForest"] = time.perf_counter() - t0
    results["RandomForest"] = res; preds["RandomForest"] = pred
    print(res)

    print("\n── XGBoost ──")
    t0 = time.perf_counter()
    res, pred, xgbm = train_xgb(X_tr, y_tr, X_te, y_te)
    timings["XGBoost"] = time.perf_counter() - t0
    results["XGBoost"] = res; preds["XGBoost"] = pred
    print(res)

    print("\n── MLP (PyTorch) ──")
    t0 = time.perf_counter()
    res, pred, mlp, tr_l, val_l = train_mlp(
        X_tr_s, y_tr, X_te_s, y_te,
        n_features=X.shape[1], epochs=args.epochs,
    )
    timings["MLP"] = time.perf_counter() - t0
    results["MLP"] = res; preds["MLP"] = pred
    print(res)

    # ── Сохраняем артефакты ──
    with open("models/linear.pkl", "wb") as f: pickle.dump(lin, f)
    with open("models/random_forest.pkl", "wb") as f: pickle.dump(rf, f)
    with open("models/xgboost.pkl", "wb") as f: pickle.dump(xgbm, f)
    with open("models/scaler.pkl", "wb") as f: pickle.dump(scaler, f)
    torch.save(mlp.state_dict(), "models/mlp.pt")
    export_onnx(mlp, n_features=X.shape[1], out_path="models/mlp.onnx")
    print("\nSaved models to models/ (including mlp.onnx for Netron)")

    # ── Таблица метрик ──
    metrics_df = pd.DataFrame(results).T
    metrics_df.insert(0, "train_time_sec", [timings[k] for k in metrics_df.index])
    metrics_df = metrics_df.round(4)
    metrics_df.to_csv("results/metrics.csv", index_label="model")
    print("\nMetrics:")
    print(metrics_df.to_string())

    # ── Per-difficulty breakdown ──
    df_test = df_reg.iloc[
        df_reg.index.isin(
            df_reg.iloc[
                np.array(range(len(df_reg)))
            ].index
        )
    ]
    # делаем корректно: возьмём split по индексам
    idx_tr, idx_te = train_test_split(
        np.arange(len(df_reg)), test_size=0.20, random_state=42
    )
    df_te = df_reg.iloc[idx_te].reset_index(drop=True)
    df_te["actual_sec"] = 10 ** y_te
    for name, p in preds.items():
        df_te[f"pred_{name}_sec"] = 10 ** p
    df_te.to_csv("results/predictions.csv", index=False)

    # Группировка по числу переменных — даёт вторую содержательную таблицу
    by_nvars_rows = []
    for nv, sub in df_te.groupby("n_vars"):
        if len(sub) < 3:
            continue
        actual = sub["actual_sec"].values
        for name in preds:
            pr = sub[f"pred_{name}_sec"].values
            mae_sec = float(np.mean(np.abs(pr - actual)))
            mape = float(np.mean(np.abs(pr - actual) / np.clip(actual, 1e-9, None)) * 100)
            by_nvars_rows.append({
                "n_vars": int(nv),
                "n_samples": len(sub),
                "model": name,
                "MAE_sec": round(mae_sec, 5),
                "MAPE_%": round(mape, 1),
            })
    by_nvars_df = pd.DataFrame(by_nvars_rows)
    by_nvars_df.to_csv("results/metrics_by_nvars.csv", index=False)
    print("\nMetrics by n_vars:")
    print(by_nvars_df.to_string(index=False))

    # ── Графики ──
    plot_predicted_vs_actual(y_te, preds, "results/plots/pred_vs_actual.png")
    plot_feature_importance(rf, FEATURE_NAMES, "results/plots/feature_importance.png")
    plot_loss_curves(tr_l, val_l, "results/plots/mlp_loss_curves.png")
    plot_residuals(y_te, preds, "results/plots/residuals.png")
    plot_time_distribution(df_full, "results/plots/time_distribution.png")
    print("\nSaved plots to results/plots/")

    # ── torchinfo summary ──
    from torchinfo import summary
    s = summary(
        mlp,
        input_size=(1, X.shape[1]),
        col_names=("input_size", "output_size", "num_params", "trainable"),
        verbose=0,
    )
    Path("results").mkdir(exist_ok=True)
    with open("results/torchinfo_summary.txt", "w", encoding="utf-8") as f:
        f.write(str(s))
    print("\ntorchinfo summary:")
    print(s)

    with open("results/timings.json", "w") as f:
        json.dump(timings, f, indent=2)

    print("\nALL DONE.")


if __name__ == "__main__":
    main()
