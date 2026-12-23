"""AgriMelon - program utama.

Contoh:
  python main.py                       # menu interaktif
  python main.py --search bfs          # langsung jalankan dengan BFS
  python main.py --experiments         # semua eksperimen untuk laporan
  python main.py --no-gui --save results/rute.png
"""
import argparse
import json
import sys

import matplotlib


def parse_args():
    p = argparse.ArgumentParser(description="AgriMelon: robot pemanen kebun melon cerdas")
    p.add_argument("--config", default="config.json", help="berkas konfigurasi peta dan parameter")
    p.add_argument("--search", choices=["astar", "bfs"], default=None,
                   help="algoritma pencarian; tanpa opsi ini program membuka menu interaktif")
    p.add_argument("--experiments", action="store_true", help="jalankan semua eksperimen laporan")
    p.add_argument("--seed", type=int, default=None, help="seed GA (default dari config)")
    p.add_argument("--no-gui", action="store_true", help="tanpa jendela (simpan gambar saja)")
    p.add_argument("--animate", action="store_true", help="tampilkan animasi robot")
    p.add_argument("--save", default=None, help="simpan gambar rute (.png) atau animasi (.gif)")
    p.add_argument("--outdir", default="results", help="folder hasil eksperimen")
    return p.parse_args()


def print_summary(env, out):
    res = out["ga"]
    print("\n--- Hasil ---")
    print(f"Pencarian      : {out['search'].upper()} ({out['search_stats']['searches']} pencarian, "
          f"{out['search_stats']['expanded']} simpul diperiksa, {out['search_stats']['time_ms']:.1f} ms)")
    print("Melon (id | kematangan | jarak dari gudang | prioritas fuzzy):")
    for k, m in enumerate(env.melons):
        print(f"  M{m['id']:<2} | {out['ripeness'][k]:>5.0f} | {out['distance'][k]:>5.0f} | {out['priority'][k]:>6.1f}")
    print("Urutan panen   :", " -> ".join(["S"] + [f"M{i - 1}" for i in out["route"]] + ["S"]))
    print(f"Biaya perjalanan C = {res.best_C:.0f} (diperiksa dari peta: {out['real_cost']})")
    print(f"Keterlambatan terbobot = {res.best_delay:.1f} | J = {res.best_J:.2f}")
    print(f"GA: {res.evaluations} evaluasi, {res.time_s:.2f} detik")


def execute(env, cfg, search, ripeness, args, show=True):
    from src.pipeline import run_pipeline
    from src import visualizer as viz
    out = run_pipeline(env, cfg, search, ripeness, seed=args.seed)
    print_summary(env, out)
    save = args.save
    gui = show and not args.no_gui
    if args.animate:
        viz.animate_route(env, out, save=save if save and save.endswith(".gif") else None, show=gui)
    else:
        viz.show_result(env, out, save=save if save and not save.endswith(".gif") else None, show=gui)
    return out


def menu(env, cfg, args):
    search = "astar"
    ripeness = [m["ripeness"] for m in env.melons]
    while True:
        print("\n=========== AgriMelon ===========")
        print(f"Algoritma pencarian : {search.upper()}")
        print("Kematangan melon    :", {f"M{m['id']}": r for m, r in zip(env.melons, ripeness)})
        print("1. Pilih algoritma pencarian (A* / BFS)")
        print("2. Ubah kematangan satu melon")
        print("3. Reset kematangan dari config")
        print("4. Jalankan simulasi (rute statis)")
        print("5. Jalankan simulasi (animasi robot)")
        print("6. Jalankan semua eksperimen")
        print("0. Keluar")
        ch = input("Pilih: ").strip()
        try:
            if ch == "1":
                v = input("Ketik astar atau bfs: ").strip().lower()
                if v in ("astar", "bfs"):
                    search = v
                else:
                    print("Pilihan tidak dikenal.")
            elif ch == "2":
                i = int(input(f"Id melon (0-{len(env.melons) - 1}): "))
                v = float(input("Kematangan baru (0-100): "))
                if not 0 <= v <= 100:
                    print("Nilai harus 0-100."); continue
                ripeness[i] = v
            elif ch == "3":
                ripeness = [m["ripeness"] for m in env.melons]
            elif ch in ("4", "5"):
                args.animate = (ch == "5")
                execute(env, cfg, search, ripeness, args)
            elif ch == "6":
                from src.experiments import run_all
                run_all(env, cfg, args.outdir)
            elif ch == "0":
                break
            else:
                print("Pilihan tidak dikenal.")
        except (ValueError, IndexError) as e:
            print("Masukan tidak valid:", e)


def main():
    args = parse_args()
    if args.no_gui or args.experiments:
        matplotlib.use("Agg")
    from src.environment import Environment
    with open(args.config, encoding="utf-8") as f:
        cfg = json.load(f)
    env = Environment.from_config(cfg)
    if args.experiments:
        from src.experiments import run_all
        run_all(env, cfg, args.outdir)
    elif args.search:
        execute(env, cfg, args.search, None, args)
    else:
        menu(env, cfg, args)


if __name__ == "__main__":
    sys.exit(main())
