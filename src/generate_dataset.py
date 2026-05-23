"""
Генерация датасета: случайные системы многочленов + замеры реального времени
вычисления базиса Грёбнера в sympy.

Запуск:
    python -m src.generate_dataset --n_samples 600 --timeout 8 --out data/groebner_dataset.csv

Каждая запись содержит:
    * признаки системы (из src.features.FEATURE_NAMES)
    * сериализованную систему (для воспроизводимости)
    * elapsed_sec — время вычисления базиса (если уложились в timeout)
    * timed_out — флаг превышения тайм-аута
    * n_basis_polys — длина итогового базиса (для дополнительной диагностики)

ВАЖНО: вычисление выполняется в отдельном процессе, чтобы тайм-аут гарантированно
сработал — sympy.groebner не реагирует на signal.SIGALRM в чистом Python-цикле.
"""
from __future__ import annotations

import argparse
import csv
import multiprocessing as mp
import os
import random
import sys
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np
import sympy as sp

# чтобы пакет src был импортируемым при прямом запуске
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.features import extract_features, features_to_vector, FEATURE_NAMES  # noqa: E402


# -------- Генератор случайной системы ----------

def _random_poly(
    variables: List[sp.Symbol],
    max_degree: int,
    n_terms: int,
    coeff_range: int,
    rng: random.Random,
) -> sp.Poly:
    """Сгенерировать случайный многочлен."""
    n_vars = len(variables)
    terms = []
    seen_monoms = set()
    attempts = 0
    while len(terms) < n_terms and attempts < n_terms * 5:
        attempts += 1
        # случайный моном — список степеней по каждой переменной с total degree ≤ max_degree
        remaining = max_degree
        degs = [0] * n_vars
        # распределяем степень случайным образом
        for _ in range(rng.randint(0, max_degree)):
            i = rng.randrange(n_vars)
            if remaining <= 0:
                break
            degs[i] += 1
            remaining -= 1
        monom_key = tuple(degs)
        if monom_key in seen_monoms:
            continue
        seen_monoms.add(monom_key)

        # коэффициент: ненулевой целый из [-coeff_range, coeff_range]
        coeff = 0
        while coeff == 0:
            coeff = rng.randint(-coeff_range, coeff_range)

        # построить монотонное выражение
        monom_expr = sp.Integer(coeff)
        for v, d in zip(variables, degs):
            if d > 0:
                monom_expr *= v**d
        terms.append(monom_expr)

    if not terms:
        terms.append(sp.Integer(1))

    expr = sp.Add(*terms)
    poly = sp.Poly(expr, *variables, domain="QQ")
    return poly


def random_system(
    rng: random.Random,
    difficulty_class: str = "mixed",
) -> Tuple[List[sp.Poly], List[sp.Symbol], str]:
    """
    Сгенерировать случайную систему.

    difficulty_class:
        "easy"   — мало переменных, низкие степени
        "medium" — средние параметры
        "hard"   — больше переменных и степеней (часто будет timeout)
        "mixed"  — случайный выбор из трёх классов
    """
    if difficulty_class == "mixed":
        difficulty_class = rng.choices(
            ["easy", "medium", "hard"],
            weights=[0.4, 0.4, 0.2],
        )[0]

    if difficulty_class == "easy":
        n_vars = rng.randint(2, 3)
        n_polys = rng.randint(2, 3)
        max_degree = rng.randint(1, 2)
        n_terms = rng.randint(2, 4)
        coeff_range = rng.choice([3, 5])
    elif difficulty_class == "medium":
        n_vars = rng.randint(2, 4)
        n_polys = rng.randint(2, 4)
        max_degree = rng.randint(2, 3)
        n_terms = rng.randint(3, 6)
        coeff_range = rng.choice([5, 10])
    else:  # hard
        n_vars = rng.randint(3, 5)
        n_polys = rng.randint(3, 5)
        max_degree = rng.randint(2, 4)
        n_terms = rng.randint(4, 8)
        coeff_range = rng.choice([5, 10, 20])

    variables = sp.symbols(f"x0:{n_vars}")
    polys = [
        _random_poly(list(variables), max_degree, n_terms, coeff_range, rng)
        for _ in range(n_polys)
    ]

    # мономиальный порядок выбираем случайно — это влияет на время вычисления
    order = rng.choices(["grevlex", "lex"], weights=[0.7, 0.3])[0]
    return polys, list(variables), order


# -------- Замер времени с тайм-аутом через отдельный процесс ----------

def _compute_basis_worker(poly_strs, var_names, order, return_dict):
    """Воркер: пересоздаёт sympy-объекты и вычисляет базис Грёбнера."""
    try:
        import sympy as sp_inner
        variables = sp_inner.symbols(var_names)
        if not isinstance(variables, tuple):
            variables = (variables,)
        polys = [sp_inner.Poly(sp_inner.sympify(s), *variables, domain="QQ")
                 for s in poly_strs]
        t0 = time.perf_counter()
        g = sp_inner.groebner(polys, *variables, order=order)
        elapsed = time.perf_counter() - t0
        return_dict["elapsed"] = elapsed
        return_dict["n_basis_polys"] = len(g)
        return_dict["ok"] = True
    except Exception as e:
        return_dict["ok"] = False
        return_dict["error"] = repr(e)


def time_groebner(polys, variables, order, timeout: float) -> dict:
    """Замерить время в отдельном процессе, с жёстким тайм-аутом."""
    poly_strs = [str(p.as_expr()) for p in polys]
    var_names = " ".join(str(v) for v in variables)

    manager = mp.Manager()
    return_dict = manager.dict()
    proc = mp.Process(
        target=_compute_basis_worker,
        args=(poly_strs, var_names, order, return_dict),
    )
    t0 = time.perf_counter()
    proc.start()
    proc.join(timeout=timeout)
    if proc.is_alive():
        proc.terminate()
        proc.join(2)
        if proc.is_alive():
            proc.kill()
            proc.join()
        return {"timed_out": True, "elapsed": timeout, "n_basis_polys": -1}

    if return_dict.get("ok"):
        return {
            "timed_out": False,
            "elapsed": float(return_dict["elapsed"]),
            "n_basis_polys": int(return_dict["n_basis_polys"]),
        }
    else:
        # вычислительная ошибка — пропускаем семпл
        return {"timed_out": False, "elapsed": -1.0,
                "n_basis_polys": -1, "error": return_dict.get("error")}


# -------- Основной цикл ----------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_samples", type=int, default=600)
    ap.add_argument("--timeout", type=float, default=8.0,
                    help="макс. время одного замера, сек")
    ap.add_argument("--out", type=str, default="data/groebner_dataset.csv")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    np.random.seed(args.seed)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = (
        FEATURE_NAMES
        + ["elapsed_sec", "timed_out", "n_basis_polys", "system_str", "order"]
    )

    n_ok = 0
    n_timeout = 0
    n_error = 0
    total_time = 0.0
    t_start = time.perf_counter()

    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for i in range(args.n_samples):
            polys, variables, order = random_system(rng, "mixed")
            feats = extract_features(polys, variables, order=order)
            result = time_groebner(polys, variables, order, args.timeout)

            if result.get("elapsed", -1) < 0 and not result.get("timed_out"):
                n_error += 1
                continue

            row = dict(feats)
            row["elapsed_sec"] = result["elapsed"]
            row["timed_out"] = int(result["timed_out"])
            row["n_basis_polys"] = result["n_basis_polys"]
            row["system_str"] = " ; ".join(str(p.as_expr()) for p in polys)
            row["order"] = order
            writer.writerow(row)

            if result["timed_out"]:
                n_timeout += 1
            else:
                n_ok += 1
            total_time += result["elapsed"]

            if (i + 1) % 25 == 0 or i == args.n_samples - 1:
                wall = time.perf_counter() - t_start
                print(
                    f"[{i+1:>4}/{args.n_samples}] ok={n_ok} timeout={n_timeout} "
                    f"err={n_error} compute_time={total_time:.1f}s wall={wall:.1f}s",
                    flush=True,
                )

    print(f"\nDONE. Saved to {out_path}")
    print(f"  ok        : {n_ok}")
    print(f"  timeouts  : {n_timeout}")
    print(f"  errors    : {n_error}")
    print(f"  total compute time : {total_time:.1f}s")


if __name__ == "__main__":
    main()
