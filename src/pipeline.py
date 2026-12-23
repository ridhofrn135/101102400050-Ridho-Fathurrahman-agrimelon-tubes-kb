"""Pipeline terpadu: Fuzzy -> matriks jarak (pencarian) -> GA -> rute panen."""
from typing import Dict, List, Optional

from .environment import Environment
from .fuzzy import FuzzyPrioritizer
from .ga import GeneticAlgorithm, route_metrics
from .search import ALGORITHMS, astar


def compute_matrix(env: Environment, search_name: str):
    """Hitung biaya jalur semua pasangan titik (arah dihitung terpisah karena
    biaya dihitung saat masuk sel, sehingga bisa asimetris)."""
    fn = ALGORITHMS[search_name]
    pts = env.points()
    n = len(pts)
    D = [[0.0] * n for _ in range(n)]
    paths: Dict = {}
    stats = {"searches": 0, "expanded": 0, "time_ms": 0.0}
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            r = fn(env, pts[i], pts[j])
            if not r.found:
                raise RuntimeError(f"Titik {i} -> {j} tidak terjangkau; periksa peta")
            D[i][j] = r.cost
            paths[(i, j)] = r.path
            stats["searches"] += 1
            stats["expanded"] += r.expanded
            stats["time_ms"] += r.time_ms
    return D, paths, stats


def compute_priorities(env: Environment, cfg: dict, ripeness: List[float]) -> dict:
    """Prioritas fuzzy tiap melon. Jarak = biaya jalur A* dari gudang."""
    fz = FuzzyPrioritizer(cfg["fuzzy"])
    dist = [astar(env, env.start, m["pos"]).cost for m in env.melons]
    prio = [fz.infer(r, d) for r, d in zip(ripeness, dist)]
    return {"distance": dist, "priority": prio}


def run_pipeline(env: Environment, cfg: dict, search: str = "astar",
                 ripeness: Optional[List[float]] = None, seed: Optional[int] = None,
                 ga_overrides: Optional[dict] = None) -> dict:
    ripeness = list(ripeness) if ripeness is not None else [m["ripeness"] for m in env.melons]
    fz = compute_priorities(env, cfg, ripeness)
    prio = [0.0] + fz["priority"]                       # indeks 0 = gudang
    D, paths, stats = compute_matrix(env, search)
    params = dict(cfg["ga"])
    if ga_overrides:
        params.update(ga_overrides)
    if seed is not None:
        params["seed"] = seed
    ga = GeneticAlgorithm(D, prio, **params)
    res = ga.run()
    order = [0] + res.best_order + [0]
    full = [env.start]
    for a, b in zip(order, order[1:]):
        full.extend(paths[(a, b)][1:])
    # biaya dihitung ulang langsung dari peta sebagai pemeriksaan konsistensi
    real_cost = env.path_cost(full)
    return {"ripeness": ripeness, "distance": fz["distance"], "priority": fz["priority"],
            "D": D, "paths": paths, "prio_full": prio, "search_stats": stats,
            "ga": res, "route": res.best_order, "full_path": full,
            "real_cost": real_cost, "search": search}


def baseline_order(D, prio, lam, mode="priority"):
    """Aturan sederhana (pembanding GA): 'priority' = prioritas tertinggi dulu,
    'nearest' = tujuan terdekat dulu."""
    n = len(D) - 1
    if mode == "priority":
        order = sorted(range(1, n + 1), key=lambda i: -prio[i])
    else:
        order, cur, left = [], 0, set(range(1, n + 1))
        while left:
            nxt = min(left, key=lambda j: D[cur][j])
            order.append(nxt)
            left.remove(nxt)
            cur = nxt
    return order, route_metrics(order, D, prio, lam)[0]
