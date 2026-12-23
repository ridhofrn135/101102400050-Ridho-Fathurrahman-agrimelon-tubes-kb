"""Logika fuzzy Mamdani untuk prioritas panen (ditulis sendiri dengan NumPy).

Masukan : kematangan (0-100) dan jarak (biaya jalur dari gudang, 0-40)
Keluaran: prioritas panen (0-100), defuzzifikasi centroid.
"""
import numpy as np


def trapmf(x, a, b, c, d):
    """Fungsi keanggotaan trapesium (a<=b<=c<=d); a==b atau c==d = bahu."""
    x = np.asarray(x, dtype=float)
    rise = (x - a) / (b - a) if b > a else (x >= a).astype(float)
    fall = (d - x) / (d - c) if d > c else (x <= d).astype(float)
    return np.clip(np.minimum(rise, fall), 0.0, 1.0)


def trimf(x, a, b, c):
    return trapmf(x, a, b, b, c)


def _mf(spec, x):
    kind, *p = spec
    return trapmf(x, *p) if kind == "trap" else trimf(x, *p)


class FuzzyPrioritizer:
    def __init__(self, fcfg: dict, resolution: int = 1001):
        self.cfg = fcfg
        lo, hi = fcfg["priority"]["range"]
        self.universe = np.linspace(lo, hi, resolution)
        self.rules = fcfg["rules"]  # rules[kematangan][jarak] = prioritas

    def memberships(self, var: str, x: float) -> dict:
        v = self.cfg[var]
        lo, hi = v["range"]
        x = min(max(x, lo), hi)  # nilai di luar rentang dipotong
        return {name: float(_mf(spec, x)) for name, spec in v["sets"].items()}

    def infer(self, ripeness: float, distance: float) -> float:
        mu_r = self.memberships("ripeness", ripeness)
        mu_d = self.memberships("distance", distance)
        out_sets = self.cfg["priority"]["sets"]
        agg = np.zeros_like(self.universe)
        for r_name, row in self.rules.items():
            for d_name, o_name in row.items():
                strength = min(mu_r[r_name], mu_d[d_name])  # AND = min
                if strength <= 0:
                    continue
                clipped = np.minimum(strength, _mf(out_sets[o_name], self.universe))
                agg = np.maximum(agg, clipped)  # agregasi = max
        area = agg.sum()
        if area == 0:
            return 0.0
        return float((self.universe * agg).sum() / area)  # centroid
