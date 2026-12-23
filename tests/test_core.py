"""Pemeriksaan sederhana: python -m pytest tests/  (atau python tests/test_core.py)."""
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import networkx as nx  # hanya untuk verifikasi

from src.environment import Environment
from src.fuzzy import FuzzyPrioritizer
from src.ga import GeneticAlgorithm, brute_force, route_metrics
from src.pipeline import run_pipeline
from src.search import astar, bfs

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFG = json.load(open(os.path.join(ROOT, "config.json"), encoding="utf-8"))
ENV = Environment.from_config(CFG)


def _graph():
    G = nx.DiGraph()
    for r in range(ENV.rows):
        for c in range(ENV.cols):
            if ENV.passable((r, c)):
                for nb in ENV.neighbors((r, c)):
                    G.add_edge((r, c), nb, weight=ENV.cost(nb))
    return G


def test_astar_matches_dijkstra():
    G = _graph()
    pts = ENV.points()
    for a in pts:
        for b in pts:
            if a != b:
                assert astar(ENV, a, b).cost == nx.dijkstra_path_length(G, a, b)


def test_bfs_fewest_steps_and_astar_not_costlier():
    G = _graph()
    pts = ENV.points()
    worse = 0
    for a in pts:
        for b in pts:
            if a == b:
                continue
            ra, rb = astar(ENV, a, b), bfs(ENV, a, b)
            assert rb.steps == nx.shortest_path_length(G, a, b)
            assert ra.cost <= rb.cost
            worse += rb.cost > ra.cost
    assert worse > 0, "harus ada kasus BFS berbiaya lebih besar"


def test_fuzzy_monotonic_and_bounds():
    fz = FuzzyPrioritizer(CFG["fuzzy"])
    assert fz.infer(100, 0) > fz.infer(50, 0) > fz.infer(0, 0)
    assert fz.infer(90, 5) > fz.infer(90, 40)
    for r in (0, 30, 50, 100):
        for d in (0, 16, 40, 99):
            assert 0 <= fz.infer(r, d) <= 100


def test_ox_gives_valid_permutation():
    ga = GeneticAlgorithm([[0] * 11 for _ in range(11)], [0] * 11, seed=1)
    rng = random.Random(3)
    for _ in range(200):
        p1, p2 = list(range(1, 11)), list(range(1, 11))
        rng.shuffle(p1); rng.shuffle(p2)
        assert sorted(ga.order_crossover(p1, p2)) == list(range(1, 11))


def test_ga_close_to_bruteforce_small():
    out = run_pipeline(ENV, CFG, "astar", seed=1)
    from src.ga import sub_problem
    D, p = sub_problem(out["D"], out["prio_full"], list(range(7)))
    _, bf_J, _, _ = brute_force(D, p, 1.0)
    res = GeneticAlgorithm(D, p, population=100, generations=150, seed=1).run()
    assert res.best_J <= bf_J * 1.05


def test_pipeline_cost_consistent():
    out = run_pipeline(ENV, CFG, "astar", seed=1)
    assert out["real_cost"] == out["ga"].best_C
    assert sorted(out["route"]) == list(range(1, 11))


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("OK", name)
