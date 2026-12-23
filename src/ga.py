"""Genetic Algorithm untuk urutan panen (kromosom = permutasi melon).

Biaya rute  J = C + lambda * sum_i (p_i / 100) * t_i
  C   : total biaya perjalanan gudang -> melon (urut) -> gudang
  t_i : biaya kumulatif sampai tiba di melon ke-i
  p_i : prioritas fuzzy melon ke-i
Fitness = 1 / (1 + J). Semua operator ditulis sendiri.
"""
import itertools
import random
import time
from dataclasses import dataclass
from typing import List, Sequence


def route_metrics(order: Sequence[int], D, prio, lam: float):
    """order berisi indeks titik 1..n. D[0] = gudang. Mengembalikan (J, C, delay)."""
    t, prev, delay = 0.0, 0, 0.0
    for i in order:
        t += D[prev][i]
        delay += prio[i] / 100.0 * t
        prev = i
    total = t + D[prev][0]
    return total + lam * delay, total, delay


@dataclass
class GAResult:
    best_order: List[int]
    best_J: float
    best_C: float
    best_delay: float
    history: List[float]   # J terbaik tiap generasi (kurva konvergensi)
    evaluations: int
    time_s: float


class GeneticAlgorithm:
    def __init__(self, D, prio, population=100, generations=200, crossover_rate=0.9,
                 mutation_rate=0.1, tournament_size=3, elitism=2, lam=1.0, seed=None, **_):
        self.D, self.prio, self.lam = D, prio, lam
        self.n = len(D) - 1
        self.pop_size = population
        self.generations = generations
        self.pc, self.pm = crossover_rate, mutation_rate
        self.k, self.elitism = tournament_size, elitism
        self.rng = random.Random(seed)
        self.evaluations = 0

    # ------------------------------------------------------------ fitness
    def cost(self, chrom):
        self.evaluations += 1
        return route_metrics(chrom, self.D, self.prio, self.lam)[0]

    @staticmethod
    def fitness_from_cost(j):
        return 1.0 / (1.0 + j)

    # ----------------------------------------------------------- operators
    def _init_population(self):
        genes = list(range(1, self.n + 1))
        pop = []
        for _ in range(self.pop_size):
            ch = genes[:]
            self.rng.shuffle(ch)
            pop.append(ch)
        return pop

    def _tournament(self, pop, costs):
        """Seleksi turnamen: ambil k peserta acak, menang yang fitness tertinggi."""
        idx = self.rng.sample(range(len(pop)), min(self.k, len(pop)))
        best = max(idx, key=lambda i: self.fitness_from_cost(costs[i]))
        return pop[best]

    def order_crossover(self, p1, p2):
        """Order Crossover (OX): selalu menghasilkan permutasi valid."""
        n = len(p1)
        a, b = sorted(self.rng.sample(range(n), 2))
        child = [None] * n
        child[a:b + 1] = p1[a:b + 1]
        used = set(child[a:b + 1])
        pos = (b + 1) % n
        for g in (p2[(b + 1 + i) % n] for i in range(n)):
            if g not in used:
                child[pos] = g
                pos = (pos + 1) % n
        return child

    def swap_mutation(self, ch):
        i, j = self.rng.sample(range(len(ch)), 2)
        ch[i], ch[j] = ch[j], ch[i]

    # ----------------------------------------------------------------- run
    def run(self) -> GAResult:
        t0 = time.perf_counter()
        pop = self._init_population()
        costs = [self.cost(c) for c in pop]
        history = []
        for _ in range(self.generations):
            ranked = sorted(range(len(pop)), key=lambda i: costs[i])
            history.append(costs[ranked[0]])
            new_pop = [pop[i][:] for i in ranked[:self.elitism]]       # elitism
            new_costs = [costs[i] for i in ranked[:self.elitism]]
            while len(new_pop) < self.pop_size:
                p1, p2 = self._tournament(pop, costs), self._tournament(pop, costs)
                child = self.order_crossover(p1, p2) if self.rng.random() < self.pc else p1[:]
                if self.rng.random() < self.pm:
                    self.swap_mutation(child)
                new_pop.append(child)
                new_costs.append(self.cost(child))
            pop, costs = new_pop, new_costs
        b = min(range(len(pop)), key=lambda i: costs[i])
        history.append(costs[b])
        J, C, delay = route_metrics(pop[b], self.D, self.prio, self.lam)
        return GAResult(pop[b], J, C, delay, history, self.evaluations,
                        time.perf_counter() - t0)


def brute_force(D, prio, lam: float):
    """Periksa semua permutasi (n! kemungkinan) sebagai pembanding GA."""
    t0 = time.perf_counter()
    n = len(D) - 1
    best, best_J, count = None, float("inf"), 0
    for perm in itertools.permutations(range(1, n + 1)):
        count += 1
        j = route_metrics(perm, D, prio, lam)[0]
        if j < best_J:
            best, best_J = list(perm), j
    return best, best_J, count, time.perf_counter() - t0


def sub_problem(D, prio, melon_ids: Sequence[int]):
    """Ambil sub-masalah untuk sebagian melon (id melon 0-based)."""
    idx = [0] + [m + 1 for m in melon_ids]
    D2 = [[D[i][j] for j in idx] for i in idx]
    p2 = [prio[i] for i in idx]
    return D2, p2
