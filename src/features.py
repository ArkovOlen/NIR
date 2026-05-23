"""
Извлечение признаков из полиномиальной системы.

На вход: список многочленов (sympy Poly) и список переменных.
На выход: вектор числовых признаков, который будет подаваться в ML-модель.

Признаки выбраны так, чтобы отражать величины, от которых теоретически
зависит сложность алгоритма Бухбергера: число переменных, число полиномов,
степени, плотность мономов, граница Безу и т. д.
"""
from __future__ import annotations

from typing import List, Dict
import numpy as np
import sympy as sp


FEATURE_NAMES: List[str] = [
    "n_vars",                    # число переменных
    "n_polys",                   # число многочленов в идеале
    "max_total_degree",          # максимальная полная степень
    "min_total_degree",          # минимальная полная степень
    "mean_total_degree",         # средняя полная степень
    "std_total_degree",          # стандартное отклонение степеней
    "max_n_terms",               # макс. число мономов в одном многочлене
    "mean_n_terms",              # среднее число мономов
    "total_n_terms",             # суммарное число мономов
    "max_abs_coeff",             # макс. модуль коэффициента
    "mean_abs_coeff",            # среднее модулей коэффициентов
    "log_bezout_bound",          # log(произведение полных степеней) — оценка снизу
    "density",                   # отношение фактических мономов к макс. возможным
    "is_homogeneous",            # 1 если система однородная, иначе 0
    "monomial_order_grevlex",    # one-hot для grevlex
    "monomial_order_lex",        # one-hot для lex
    "max_partial_degree",        # максимальная степень по одной переменной
    "n_unique_monomials",        # число уникальных мономов в системе
    "linear_count",              # сколько многочленов линейные (deg ≤ 1)
    "ratio_polys_to_vars",       # n_polys / n_vars
]


def _max_partial_degree(poly: sp.Poly) -> int:
    """Максимальная степень по любой одной переменной."""
    monoms = poly.monoms()
    if not monoms:
        return 0
    return max(max(m) for m in monoms)


def _n_terms(poly: sp.Poly) -> int:
    return len(poly.terms())


def _is_homogeneous(poly: sp.Poly) -> bool:
    """Многочлен однородный, если все мономы одной полной степени."""
    monoms = poly.monoms()
    if not monoms:
        return True
    degs = {sum(m) for m in monoms}
    return len(degs) == 1


def extract_features(
    polys: List[sp.Poly],
    variables: List[sp.Symbol],
    order: str = "grevlex",
) -> Dict[str, float]:
    """
    Извлечь числовые признаки из системы многочленов.

    Параметры
    ---------
    polys      : список объектов sympy.Poly
    variables  : переменные кольца
    order      : мономиальный порядок ("grevlex", "lex", "grlex")

    Возвращает
    ----------
    dict с признаками по именам из FEATURE_NAMES
    """
    n_vars = len(variables)
    n_polys = len(polys)

    total_degrees = [p.total_degree() for p in polys]
    n_terms_per_poly = [_n_terms(p) for p in polys]

    # Все коэффициенты по абсолютной величине
    all_coeffs = []
    for p in polys:
        for c in p.coeffs():
            try:
                all_coeffs.append(abs(float(c)))
            except (TypeError, ValueError):
                all_coeffs.append(1.0)
    if not all_coeffs:
        all_coeffs = [1.0]

    # log(граница Безу) — log( произведение полных степеней )
    log_bezout = float(sum(np.log(max(d, 1)) for d in total_degrees))

    # Плотность: фактическое число мономов / макс. возможное
    # Макс. число мономов степени ≤ d от n переменных = C(n+d, d)
    max_d = max(total_degrees) if total_degrees else 1
    from math import comb
    max_possible_monoms = comb(n_vars + max_d, max_d)
    actual_monoms = sum(n_terms_per_poly)
    density = actual_monoms / max(max_possible_monoms * n_polys, 1)

    # Однородность всей системы
    homogeneous = all(_is_homogeneous(p) for p in polys)

    # Макс. степень по одной переменной
    max_partial = max((_max_partial_degree(p) for p in polys), default=0)

    # Уникальные мономы
    unique_monoms = set()
    for p in polys:
        for m in p.monoms():
            unique_monoms.add(m)

    # Линейные полиномы
    linear_count = sum(1 for d in total_degrees if d <= 1)

    feats: Dict[str, float] = {
        "n_vars": float(n_vars),
        "n_polys": float(n_polys),
        "max_total_degree": float(max(total_degrees) if total_degrees else 0),
        "min_total_degree": float(min(total_degrees) if total_degrees else 0),
        "mean_total_degree": float(np.mean(total_degrees) if total_degrees else 0),
        "std_total_degree": float(np.std(total_degrees) if total_degrees else 0),
        "max_n_terms": float(max(n_terms_per_poly) if n_terms_per_poly else 0),
        "mean_n_terms": float(np.mean(n_terms_per_poly) if n_terms_per_poly else 0),
        "total_n_terms": float(sum(n_terms_per_poly)),
        "max_abs_coeff": float(max(all_coeffs)),
        "mean_abs_coeff": float(np.mean(all_coeffs)),
        "log_bezout_bound": log_bezout,
        "density": float(density),
        "is_homogeneous": float(homogeneous),
        "monomial_order_grevlex": float(order == "grevlex"),
        "monomial_order_lex": float(order == "lex"),
        "max_partial_degree": float(max_partial),
        "n_unique_monomials": float(len(unique_monoms)),
        "linear_count": float(linear_count),
        "ratio_polys_to_vars": float(n_polys / max(n_vars, 1)),
    }
    return feats


def features_to_vector(feats: Dict[str, float]) -> np.ndarray:
    """Превратить словарь признаков в массив в фиксированном порядке."""
    return np.array([feats[name] for name in FEATURE_NAMES], dtype=np.float32)
