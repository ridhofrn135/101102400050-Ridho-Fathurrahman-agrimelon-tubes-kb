"""Model lingkungan kebun: grid berbobot dengan rintangan dan titik melon.

Peta dan parameter dibaca dari config.json sehingga dapat diubah tanpa
mengubah kode.
"""
import json
from typing import Dict, List, Tuple

Pos = Tuple[int, int]
BLOCKED = "#"
START = "S"


class Environment:
    def __init__(self, grid: List[str], terrain_cost: Dict[str, int], melons: List[dict]):
        self.grid = grid
        self.rows = len(grid)
        self.cols = len(grid[0])
        if any(len(r) != self.cols for r in grid):
            raise ValueError("Semua baris peta harus sama panjang")
        self.terrain_cost = terrain_cost
        self.melons = melons  # [{"id", "pos": (r, c), "ripeness"}]
        self.start = self._find_start()
        self.min_cost = min(terrain_cost.values())
        self._validate()

    # ------------------------------------------------------------------ io
    @classmethod
    def from_config(cls, cfg) -> "Environment":
        if isinstance(cfg, str):
            with open(cfg, encoding="utf-8") as f:
                cfg = json.load(f)
        melons = [{"id": m["id"], "pos": tuple(m["pos"]), "ripeness": m["ripeness"]}
                  for m in cfg["melons"]]
        return cls(cfg["grid"], cfg["terrain_cost"], melons)

    # ------------------------------------------------------------- helpers
    def _find_start(self) -> Pos:
        for r, row in enumerate(self.grid):
            c = row.find(START)
            if c != -1:
                return (r, c)
        raise ValueError("Peta harus memiliki satu titik awal 'S'")

    def _validate(self):
        levels = set(self.terrain_cost[k] for k in self.terrain_cost if k != START)
        if len(levels) < 3:
            raise ValueError("Minimal tiga tingkat biaya diperlukan")
        for m in self.melons:
            if not self.passable(m["pos"]):
                raise ValueError(f"Melon {m['id']} berada pada sel yang tidak dapat dilalui")

    def in_bounds(self, p: Pos) -> bool:
        return 0 <= p[0] < self.rows and 0 <= p[1] < self.cols

    def passable(self, p: Pos) -> bool:
        return self.in_bounds(p) and self.grid[p[0]][p[1]] != BLOCKED

    def cost(self, p: Pos) -> int:
        """Biaya masuk ke sel p."""
        return self.terrain_cost[self.grid[p[0]][p[1]]]

    def neighbors(self, p: Pos):
        """Empat arah: atas, bawah, kiri, kanan (urutan tetap agar deterministik)."""
        r, c = p
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            q = (r + dr, c + dc)
            if self.passable(q):
                yield q

    def path_cost(self, path: List[Pos]) -> int:
        """Jumlah biaya masuk setiap sel (sel awal tidak dihitung)."""
        return sum(self.cost(p) for p in path[1:])

    def points(self) -> List[Pos]:
        """Indeks 0 = gudang, indeks 1..n = melon (urut id)."""
        return [self.start] + [m["pos"] for m in self.melons]
