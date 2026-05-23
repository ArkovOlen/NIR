"""
Пример инференса: предсказать время вычисления базиса Грёбнера для системы,
заданной строками многочленов.

Запуск:
    python -m src.predict --model mlp \\
        --polys "x**2 + y - 1" "x*y - 1" --vars x y

или через все модели:
    python -m src.predict --model all --polys "x**2 + y**3 - z" "x - z**2" \\
        "y*z - 1" --vars x y z
"""
from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import sympy as sp
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.features import extract_features, features_to_vector, FEATURE_NAMES  # noqa: E402
from src.nn_model import GroebnerMLP  # noqa: E402


def build_polys(poly_strs, var_names):
    if isinstance(var_names, str):
        var_names = var_names.split()
    variables = [sp.Symbol(n) for n in var_names]
    polys = [sp.Poly(sp.sympify(s), *variables, domain="QQ") for s in poly_strs]
    return polys, variables


def predict_with_mlp(X_row: np.ndarray) -> float:
    """X_row уже отскейлен."""
    model = GroebnerMLP(n_features=len(FEATURE_NAMES))
    model.load_state_dict(torch.load("models/mlp.pt", map_location="cpu"))
    model.eval()
    with torch.no_grad():
        # BatchNorm нужно дать батч ≥1 в eval-режиме — ок
        x = torch.tensor(X_row[None, :], dtype=torch.float32)
        y_log = float(model(x).item())
    return 10 ** y_log


def predict_with_sklearn(model_path: str, X_row: np.ndarray, use_scaler: bool) -> float:
    with open(model_path, "rb") as f:
        m = pickle.load(f)
    x = X_row[None, :]
    y_log = float(m.predict(x)[0])
    return 10 ** y_log


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--polys", nargs="+", required=True,
                    help="Список выражений многочленов, например: 'x**2-1' 'x*y-2'")
    ap.add_argument("--vars", nargs="+", required=True,
                    help="Имена переменных, например: x y z")
    ap.add_argument("--model", choices=["linear", "rf", "xgb", "mlp", "all"],
                    default="all")
    ap.add_argument("--order", default="grevlex")
    args = ap.parse_args()

    polys, variables = build_polys(args.polys, args.vars)
    print(f"Система ({len(polys)} многочленов, {len(variables)} переменных, порядок {args.order}):")
    for p in polys:
        print(f"  {p.as_expr()} = 0")

    feats = extract_features(polys, variables, order=args.order)
    X_raw = features_to_vector(feats)
    print(f"\nИзвлечено признаков: {len(FEATURE_NAMES)}")

    with open("models/scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    X_scaled = scaler.transform(X_raw[None, :]).astype(np.float32)[0]

    results = {}
    if args.model in ("linear", "all"):
        results["LinearRegression"] = predict_with_sklearn("models/linear.pkl", X_scaled, True)
    if args.model in ("rf", "all"):
        results["RandomForest"] = predict_with_sklearn("models/random_forest.pkl", X_raw, False)
    if args.model in ("xgb", "all"):
        results["XGBoost"] = predict_with_sklearn("models/xgboost.pkl", X_raw, False)
    if args.model in ("mlp", "all"):
        results["MLP"] = predict_with_mlp(X_scaled)

    print("\nПредсказанное время вычисления базиса Грёбнера:")
    for name, t in results.items():
        if t < 1e-3:
            print(f"  {name:18s} : {t*1000:8.3f} мс")
        else:
            print(f"  {name:18s} : {t:8.4f} сек")


if __name__ == "__main__":
    main()
