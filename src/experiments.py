"""Eksperimen untuk Bab III laporan. Semua hasil disimpan ke folder results/."""
import csv
import os
import statistics as st
import time

from .fuzzy import FuzzyPrioritizer
from .ga import GeneticAlgorithm, brute_force, sub_problem
from .pipeline import baseline_order, compute_matrix, run_pipeline
from .search import ALGORITHMS


def _print_table(title, headers, rows):
    print(f"\n=== {title} ===")
    widths = [max(len(str(h)), *(len(str(r[i])) for r in rows)) for i, h in enumerate(headers)]
    line = " | ".join(str(h).ljust(w) for h, w in zip(headers, widths))
    print(line); print("-" * len(line))
    for r in rows:
        print(" | ".join(str(c).ljust(w) for c, w in zip(r, widths)))


def _save_csv(path, headers, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(headers); w.writerows(rows)


# ---------------------------------------------------------------- 1. pencarian
def exp_search(env, cfg, outdir):
    pts = env.points()
    repeats = cfg["experiments"]["timing_repeats"]
    rows = []
    for a, b in cfg["experiments"]["search_pairs"]:
        ia = 0 if a == "S" else a + 1
        ib = 0 if b == "S" else b + 1
        label = f"{'S' if a == 'S' else 'M' + str(a)} -> {'S' if b == 'S' else 'M' + str(b)}"
        for name, fn in ALGORITHMS.items():
            res = fn(env, pts[ia], pts[ib])
            times = [fn(env, pts[ia], pts[ib]).time_ms for _ in range(repeats)]
            rows.append([label, name.upper() if name == "bfs" else "A*", res.steps, res.cost,
                         res.expanded, f"{sum(times) / len(times):.3f}"])
    headers = ["Pasangan", "Algoritma", "Langkah", "Biaya", "Simpul diperiksa", f"Waktu ms (rata2 {repeats}x)"]
    _print_table("Eksperimen 1: A* vs BFS", headers, rows)
    _save_csv(os.path.join(outdir, "exp1_search.csv"), headers, rows)
    worse = [(rows[i][0], rows[i][3], rows[i + 1][3]) for i in range(0, len(rows), 2)
             if rows[i + 1][3] > rows[i][3]]
    print("\nKasus BFS berbiaya lebih besar dari A*:",
          worse if worse else "tidak ada pada pasangan ini (coba pasangan lain)")
    return rows


# ------------------------------------------------------------------- 2. fuzzy
def exp_fuzzy(env, cfg, outdir):
    from .visualizer import plot_membership
    plot_membership(cfg["fuzzy"], save=os.path.join(outdir, "exp2_membership.png"))
    fz = FuzzyPrioritizer(cfg["fuzzy"])
    rows = [[r, d, f"{fz.infer(r, d):.2f}"] for r, d in cfg["experiments"]["fuzzy_cases"]]
    headers = ["Kematangan", "Jarak", "Prioritas"]
    _print_table("Eksperimen 2a: uji masukan fuzzy", headers, rows)
    _save_csv(os.path.join(outdir, "exp2_fuzzy_cases.csv"), headers, rows)

    # Bukti fuzzy mengubah perilaku: dua kondisi kematangan -> urutan berbeda
    base = [m["ripeness"] for m in env.melons]
    cond_a, cond_b = base, [100 - r for r in base]
    oa = run_pipeline(env, cfg, "astar", cond_a, seed=cfg["ga"]["seed"])
    ob = run_pipeline(env, cfg, "astar", cond_b, seed=cfg["ga"]["seed"])
    proof = [["A", cond_a, [round(p) for p in oa["priority"]], oa["route"], f"{oa['ga'].best_J:.1f}"],
             ["B", cond_b, [round(p) for p in ob["priority"]], ob["route"], f"{ob['ga'].best_J:.1f}"]]
    headers2 = ["Kondisi", "Kematangan", "Prioritas fuzzy", "Urutan panen (nomor titik = id melon + 1)", "J"]
    _print_table("Eksperimen 2b: fuzzy mengubah urutan", headers2, proof)
    print("Urutan berbeda:", oa["route"] != ob["route"])
    _save_csv(os.path.join(outdir, "exp2_fuzzy_proof.csv"), headers2, proof)
    return oa, ob


# ----------------------------------------------------------------------- 3. GA
def exp_ga(env, cfg, outdir):
    from .visualizer import plot_convergence
    out = run_pipeline(env, cfg, "astar", seed=cfg["ga"]["seed"])
    D, prio, lam = out["D"], out["prio_full"], cfg["ga"]["lambda"]
    seeds = cfg["experiments"]["ga_seeds"]
    rows, curves = [], {}
    for combo in cfg["experiments"]["ga_combos"]:
        params = {**cfg["ga"], **{k: v for k, v in combo.items() if k != "name"}}
        results = [GeneticAlgorithm(D, prio, **{**params, "seed": s}).run() for s in seeds]
        js = [r.best_J for r in results]
        rows.append([combo["name"], params["population"], params["generations"], params["mutation_rate"],
                     f"{min(js):.2f}", f"{st.mean(js):.2f}", f"{st.pstdev(js):.2f}",
                     f"{st.mean(r.time_s for r in results):.2f}"])
        L = len(results[0].history)
        curves[combo["name"]] = [st.mean(r.history[g] for r in results) for g in range(L)]
    headers = ["Kombinasi", "Populasi", "Generasi", "Mutasi", "Terbaik", "Rata-rata", "Simpangan baku", "Waktu s"]
    _print_table(f"Eksperimen 3: GA ({len(seeds)} seed per kombinasi)", headers, rows)
    _save_csv(os.path.join(outdir, "exp3_ga.csv"), headers, rows)
    plot_convergence(curves, save=os.path.join(outdir, "exp3_convergence.png"))
    best = min(rows, key=lambda r: float(r[5]))[0]
    return out, best


# ------------------------------------------------------- 4. GA vs brute force
def exp_bruteforce(env, cfg, outdir, combo_name=None):
    out = run_pipeline(env, cfg, "astar", seed=cfg["ga"]["seed"])
    k = cfg["experiments"]["bruteforce_melons"]
    D2, p2 = sub_problem(out["D"], out["prio_full"], list(range(k)))
    lam = cfg["ga"]["lambda"]
    bf_order, bf_J, count, bf_t = brute_force(D2, p2, lam)
    combo = next((c for c in cfg["experiments"]["ga_combos"] if c["name"] == combo_name),
                 cfg["experiments"]["ga_combos"][-1])
    params = {**cfg["ga"], **{k_: v for k_, v in combo.items() if k_ != "name"}}
    ga_runs = [GeneticAlgorithm(D2, p2, **{**params, "seed": s}).run() for s in cfg["experiments"]["ga_seeds"]]
    best = min(ga_runs, key=lambda r: r.best_J)
    mean_J = st.mean(r.best_J for r in ga_runs)
    rows = [["Brute force", f"{bf_J:.2f}", f"{bf_t:.2f}", count],
            [f"GA {combo['name']} (terbaik 5 seed)", f"{best.best_J:.2f}",
             f"{st.mean(r.time_s for r in ga_runs):.2f}", best.evaluations],
            [f"GA {combo['name']} (rata-rata 5 seed)", f"{mean_J:.2f}", "-", "-"]]
    headers = ["Metode", "J terbaik", "Waktu (detik)", "Evaluasi"]
    _print_table(f"Eksperimen 4: GA vs brute force ({k} melon)", headers, rows)
    gap = (best.best_J - bf_J) / bf_J * 100 if bf_J else 0.0
    print(f"Selisih GA terbaik terhadap optimum brute force: {gap:.3f}%")
    _save_csv(os.path.join(outdir, "exp4_bruteforce.csv"), headers, rows)
    return gap


# ------------------------------------------------------ tambahan: GA vs aturan
def exp_baseline(env, cfg, outdir):
    out = run_pipeline(env, cfg, "astar", seed=cfg["ga"]["seed"])
    lam = cfg["ga"]["lambda"]
    rows = [["GA", f"{out['ga'].best_J:.2f}", out["route"]]]
    for mode, name in (("priority", "Prioritas tertinggi"), ("nearest", "Tujuan terdekat")):
        order, J = baseline_order(out["D"], out["prio_full"], lam, mode)
        rows.append([name, f"{J:.2f}", order])
    headers = ["Metode", "J", "Urutan"]
    _print_table("Tambahan: GA vs aturan sederhana", headers, rows)
    _save_csv(os.path.join(outdir, "exp5_baseline.csv"), headers, rows)


def run_all(env, cfg, outdir="results"):
    os.makedirs(outdir, exist_ok=True)
    t0 = time.perf_counter()
    exp_search(env, cfg, outdir)
    exp_fuzzy(env, cfg, outdir)
    _, best = exp_ga(env, cfg, outdir)
    exp_bruteforce(env, cfg, outdir, best)
    exp_baseline(env, cfg, outdir)
    print(f"\nSelesai dalam {time.perf_counter() - t0:.1f} detik. File tersimpan di '{outdir}/'.")
