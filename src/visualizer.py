"""Visualisasi Matplotlib: peta, rute, animasi robot, fungsi keanggotaan, konvergensi."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from matplotlib.colors import to_rgb
from matplotlib.patches import Patch

from .fuzzy import _mf

TERRAIN_COLORS = {".": "#ead9a8", "S": "#ead9a8", "m": "#a47148", "w": "#4ea8de", "#": "#3d405b"}


def _terrain_image(env):
    img = np.zeros((env.rows, env.cols, 3))
    for r in range(env.rows):
        for c in range(env.cols):
            img[r, c] = to_rgb(TERRAIN_COLORS[env.grid[r][c]])
    return img


def draw_map(ax, env, ripeness=None, priority=None, route=None, full_path=None, title=""):
    ax.imshow(_terrain_image(env), interpolation="nearest")
    ax.set_xticks(np.arange(-.5, env.cols, 1), minor=True)
    ax.set_yticks(np.arange(-.5, env.rows, 1), minor=True)
    ax.grid(which="minor", color="black", linewidth=0.3, alpha=0.4)
    ax.set_xticks(range(0, env.cols, 2)); ax.set_yticks(range(0, env.rows, 2))
    ax.tick_params(which="minor", length=0, labelsize=7); ax.tick_params(labelsize=7)
    if full_path:
        ax.plot([p[1] for p in full_path], [p[0] for p in full_path],
                color="#d00000", linewidth=1.8, alpha=0.85, zorder=3)
    ripeness = ripeness or [m["ripeness"] for m in env.melons]
    cmap = plt.get_cmap("RdYlGn")
    for k, m in enumerate(env.melons):
        r, c = m["pos"]
        ax.scatter(c, r, s=190, color=cmap(ripeness[k] / 100), edgecolor="black", zorder=4)
        label = f"M{m['id']}"
        if priority is not None:
            label += f"\np={priority[k]:.0f}"
        ax.text(c, r - 0.75, label, ha="center", va="bottom", fontsize=6.5, zorder=6,
                bbox=dict(boxstyle="round,pad=0.1", fc="white", alpha=0.75, lw=0))
    if route:
        for n, i in enumerate(route, 1):
            r, c = env.melons[i - 1]["pos"]
            ax.text(c, r, str(n), ha="center", va="center", fontsize=7, fontweight="bold", zorder=5)
    ax.scatter(env.start[1], env.start[0], marker="*", s=330, color="#ffd60a",
               edgecolor="black", zorder=5)
    ax.set_title(title, fontsize=10)
    ax.legend(handles=[Patch(color="#ead9a8", label="tanah (1)"), Patch(color="#a47148", label="lumpur (3)"),
                       Patch(color="#4ea8de", label="parit/genangan (5)"), Patch(color="#3d405b", label="rintangan")],
              loc="upper center", bbox_to_anchor=(0.5, -0.04), ncol=4, fontsize=7, frameon=False)


def show_result(env, out, save=None, show=True):
    res = out["ga"]
    title = (f"Rute panen ({out['search'].upper()}) | biaya jalur={out['real_cost']} | "
             f"J={res.best_J:.1f}\nurutan: S -> " + " -> ".join(f"M{i - 1}" for i in out["route"]) + " -> S")
    fig, ax = plt.subplots(figsize=(8.5, 8.5))
    draw_map(ax, env, out["ripeness"], out["priority"], out["route"], out["full_path"], title)
    fig.tight_layout()
    if save:
        fig.savefig(save, dpi=150)
    if show:
        plt.show()
    plt.close(fig)


def animate_route(env, out, save=None, show=True, interval=60):
    path = out["full_path"]
    pts = env.points()
    order = [0] + out["route"] + [0]
    reach = {}  # indeks frame saat melon dicapai
    k = 0
    for f, p in enumerate(path):
        if k + 1 < len(order) and p == pts[order[k + 1]]:
            k += 1
            reach[order[k]] = f
    fig, ax = plt.subplots(figsize=(8.5, 8.5))
    draw_map(ax, env, out["ripeness"], out["priority"], None, None, "Simulasi robot pemanen")
    robot, = ax.plot([], [], "o", color="#d00000", markersize=11, markeredgecolor="black", zorder=7)
    trail, = ax.plot([], [], color="#d00000", linewidth=1.5, alpha=0.7, zorder=3)
    info = ax.text(0.02, 0.98, "", transform=ax.transAxes, va="top", fontsize=8,
                   bbox=dict(fc="white", alpha=0.8))
    harvested = ax.scatter([], [], s=190, color="#888888", edgecolor="black", zorder=6, marker="X")

    def update(f):
        robot.set_data([path[f][1]], [path[f][0]])
        trail.set_data([p[1] for p in path[:f + 1]], [p[0] for p in path[:f + 1]])
        done = [i for i, fr in reach.items() if fr <= f and i != 0]
        if done:
            harvested.set_offsets([[pts[i][1], pts[i][0]] for i in done])
        info.set_text(f"langkah {f}/{len(path) - 1} | dipanen {len(done)}/{len(env.melons)}")
        return robot, trail, info, harvested

    anim = FuncAnimation(fig, update, frames=len(path), interval=interval, blit=False, repeat=False)
    if save:
        anim.save(save, writer="pillow", fps=max(1, 1000 // interval))
    if show:
        plt.show()
    plt.close(fig)


def plot_membership(fcfg, save=None, show=False):
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.4))
    titles = {"ripeness": "Kematangan (%)", "distance": "Jarak (biaya jalur)", "priority": "Prioritas panen"}
    for ax, var in zip(axes, ["ripeness", "distance", "priority"]):
        lo, hi = fcfg[var]["range"]
        x = np.linspace(lo, hi, 500)
        for name, spec in fcfg[var]["sets"].items():
            ax.plot(x, _mf(spec, x), label=name.replace("_", " "), linewidth=1.8)
        ax.set_title(titles[var]); ax.set_ylim(-0.02, 1.05); ax.set_ylabel("derajat keanggotaan")
        ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.tight_layout()
    if save:
        fig.savefig(save, dpi=150)
    if show:
        plt.show()
    plt.close(fig)


def plot_convergence(curves: dict, save=None, show=False):
    """curves: {nama: [rata-rata J terbaik tiap generasi]}"""
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for name, y in curves.items():
        ax.plot(range(len(y)), y, label=name, linewidth=1.6)
    ax.set_xlabel("Generasi"); ax.set_ylabel("J terbaik (rata-rata 5 seed)")
    ax.set_title("Kurva konvergensi GA"); ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout()
    if save:
        fig.savefig(save, dpi=150)
    if show:
        plt.show()
    plt.close(fig)
