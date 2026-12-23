"""Algoritma pencarian jalur: A* dan BFS (ditulis sendiri, tanpa pustaka graf)."""
import heapq
import itertools
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from .environment import Environment, Pos


@dataclass
class SearchResult:
    path: List[Pos] = field(default_factory=list)
    steps: int = 0
    cost: float = float("inf")
    expanded: int = 0
    time_ms: float = 0.0
    found: bool = False


def _build_path(parent: Dict[Pos, Optional[Pos]], goal: Pos) -> List[Pos]:
    path, cur = [], goal
    while cur is not None:
        path.append(cur)
        cur = parent[cur]
    return path[::-1]


def manhattan_heuristic(env: Environment, a: Pos, b: Pos) -> float:
    """h(n) = c_min x jarak Manhattan. Admissible pada grid 4 arah: setiap
    langkah berbiaya >= c_min dan minimal ada sejumlah jarak Manhattan langkah."""
    return env.min_cost * (abs(a[0] - b[0]) + abs(a[1] - b[1]))


def astar(env: Environment, start: Pos, goal: Pos) -> SearchResult:
    t0 = time.perf_counter()
    counter = itertools.count()
    g = {start: 0}
    parent: Dict[Pos, Optional[Pos]] = {start: None}
    h0 = manhattan_heuristic(env, start, goal)
    heap = [(h0, h0, next(counter), start)]  # (f, h, tie, node)
    closed = set()
    expanded = 0
    found = False
    while heap:
        _, _, _, cur = heapq.heappop(heap)
        if cur in closed:
            continue
        closed.add(cur)
        expanded += 1
        if cur == goal:
            found = True
            break
        for nb in env.neighbors(cur):
            ng = g[cur] + env.cost(nb)
            if ng < g.get(nb, float("inf")):
                g[nb] = ng
                parent[nb] = cur
                h = manhattan_heuristic(env, nb, goal)
                heapq.heappush(heap, (ng + h, h, next(counter), nb))
    elapsed = (time.perf_counter() - t0) * 1000
    if not found:
        return SearchResult(expanded=expanded, time_ms=elapsed)
    path = _build_path(parent, goal)
    return SearchResult(path, len(path) - 1, env.path_cost(path), expanded, elapsed, True)


def bfs(env: Environment, start: Pos, goal: Pos) -> SearchResult:
    """BFS meminimalkan jumlah langkah, bukan biaya."""
    t0 = time.perf_counter()
    parent: Dict[Pos, Optional[Pos]] = {start: None}
    queue = deque([start])
    expanded = 0
    found = False
    while queue:
        cur = queue.popleft()
        expanded += 1
        if cur == goal:
            found = True
            break
        for nb in env.neighbors(cur):
            if nb not in parent:
                parent[nb] = cur
                queue.append(nb)
    elapsed = (time.perf_counter() - t0) * 1000
    if not found:
        return SearchResult(expanded=expanded, time_ms=elapsed)
    path = _build_path(parent, goal)
    return SearchResult(path, len(path) - 1, env.path_cost(path), expanded, elapsed, True)


ALGORITHMS = {"astar": astar, "bfs": bfs}
