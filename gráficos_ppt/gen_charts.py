"""Generate 5 publication-quality charts from repo/ results for OPTI-PF."""
import csv
import json
import struct
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

plt.rcParams["mathtext.fontset"] = "cm"
plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.edgecolor"] = "#2b326b"
plt.rcParams["axes.linewidth"] = 1.0

REPO = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "imagenes"
OUT.mkdir(parents=True, exist_ok=True)

NAVY = "#2b326b"
DARK = "#191c59"
ORANGE = "#d95f02"
TEAL = "#1b9e77"
RED = "#c0392b"
GRAY_BG = "#f7f8fc"

with open(REPO / "resultados/crudos/resultados.csv", encoding="utf-8") as f:
    RES = list(csv.DictReader(f))

with open(REPO / "resultados/calibracion/calibracion_a.csv", encoding="utf-8") as f:
    CAL_A = list(csv.DictReader(f))

with open(REPO / "resultados/calibracion/calibracion_b.csv", encoding="utf-8") as f:
    CAL_B = list(csv.DictReader(f))

with open(REPO / "modelos/imagenes_seleccionadas.json", encoding="utf-8") as f:
    SEL = json.load(f)


# =============================================================================
# FIG 1: Escalabilidad y Desempeño (Slide 16 left card: 830x790 ratio ~1.05)
# =============================================================================
def make_fig1():
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.3, 7.9), dpi=220, gridspec_kw={"height_ratios": [1.15, 1.0]})
    fig.patch.set_facecolor("#ffffff")

    configs = [
        ("arq=c16_eps=0.1", "c16\n$\\varepsilon=0.10$"),
        ("arq=c32x2_eps=0.1", "c32x2\n$\\varepsilon=0.10$"),
        ("arq=c64x2_eps=0.05", "c64x2\n$\\varepsilon=0.05$"),
        ("arq=c64x2_eps=0.1", "c64x2\n$\\varepsilon=0.10$"),
        ("arq=c64x2_eps=0.2", "c64x2\n$\\varepsilon=0.20$"),
    ]

    x = np.arange(len(configs))
    w = 0.34

    g_meds, c_meds = [], []
    for cid, _ in configs:
        g_ts = [float(r["tiempo_s"]) for r in RES if r["config_id"] == cid and r["solver"] == "gurobi"]
        c_ts = [float(r["tiempo_s"]) for r in RES if r["config_id"] == cid and r["solver"] == "cplex"]
        g_meds.append(np.median(g_ts))
        c_meds.append(np.median(c_ts))

    ax1.set_facecolor(GRAY_BG)
    bars_g = ax1.bar(x - w / 2, g_meds, w, color=NAVY, alpha=0.88, label="Gurobi (mediana)", zorder=3)
    bars_c = ax1.bar(x + w / 2, c_meds, w, color=ORANGE, alpha=0.88, label="CPLEX (mediana)", zorder=3)

    # Individual points
    rng = np.random.default_rng(7)
    for i, (cid, _) in enumerate(configs):
        for solver, off, col in [("gurobi", -w / 2, "#0e1338"), ("cplex", w / 2, "#8f3b00")]:
            rows_s = [r for r in RES if r["config_id"] == cid and r["solver"] == solver]
            for r in rows_s:
                t = float(r["tiempo_s"])
                jx = x[i] + off + rng.uniform(-0.07, 0.07)
                mk = "X" if r["estado"].startswith("LIMITE") else ("s" if r["estado"] == "INFACTIBLE" else "o")
                ax1.scatter(jx, t, color=col, marker=mk, s=34, zorder=5, edgecolors="white", linewidths=0.5)

    ax1.axhline(3600, color=RED, linestyle="--", linewidth=1.4, zorder=2, label="TimeLimit (3600 s)")
    ax1.set_yscale("log")
    ax1.set_ylim(0.15, 9500)
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in configs], fontsize=10, color=DARK, fontweight="bold")
    ax1.set_ylabel("Tiempo de cómputo (s, escala log)", fontsize=10.5, color=DARK, fontweight="bold")
    ax1.set_title("A. Tiempo de Resolución por Configuración (5 imágenes MNIST)", fontsize=12, color=DARK, fontweight="bold", pad=8)
    ax1.grid(True, which="both", axis="y", alpha=0.3, linestyle=":")

    # Legend with markers
    h_opt = plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#444", markersize=6, label="Óptimo")
    h_inf = plt.Line2D([0], [0], marker="s", color="w", markerfacecolor="#444", markersize=6, label="Infactible (robusta)")
    h_tl = plt.Line2D([0], [0], marker="X", color="w", markerfacecolor="#444", markersize=7, label="TimeLimit (con inc.)")
    handles, labels = ax1.get_legend_handles_labels()
    ax1.legend(handles + [h_opt, h_inf, h_tl], labels + ["Óptimo", "Infactible (robusta)", "TimeLimit (con inc.)"],
               loc="upper left", fontsize=8.2, ncol=2, frameon=True, facecolor="white", framealpha=0.92)

    # Panel B: Time vs binary variables
    ax2.set_facecolor(GRAY_BG)
    for solver, col, lbl in [("gurobi", NAVY, "Gurobi"), ("cplex", ORANGE, "CPLEX")]:
        rows_s = [r for r in RES if r["solver"] == solver]
        nbins = np.array([int(r["n_binarias"]) for r in rows_s])
        ts = np.array([float(r["tiempo_s"]) for r in rows_s])
        ests = [r["estado"] for r in rows_s]
        for est, mk, sz in [("OPTIMO", "o", 42), ("INFACTIBLE", "s", 46), ("LIMITE_TIEMPO_CON_SOLUCION", "X", 65)]:
            mask = np.array([e == est for e in ests])
            if mask.any():
                ax2.scatter(nbins[mask], ts[mask], color=col, marker=mk, s=sz, alpha=0.85,
                            edgecolors="white", linewidths=0.5, zorder=4)
        # Median curve by architecture-eps bin mean
        pts = []
        for cid, _ in configs:
            sub = [r for r in rows_s if r["config_id"] == cid]
            pts.append((np.mean([int(r["n_binarias"]) for r in sub]), np.median([float(r["tiempo_s"]) for r in sub])))
        pts.sort()
        ax2.plot([p[0] for p in pts], [p[1] for p in pts], color=col, linewidth=2.0, alpha=0.9, label=f"{lbl} (tendencia mediana)", zorder=3)

    ax2.axhline(3600, color=RED, linestyle="--", linewidth=1.4, zorder=2)
    ax2.axvspan(100, 142, color="#e8eaf6", alpha=0.65, zorder=1)
    ax2.text(121, 0.25, "Régimen c64x2\n(101–137 binarias)", fontsize=8.8, color=DARK, ha="center", fontweight="bold")
    ax2.set_yscale("log")
    ax2.set_ylim(0.15, 7000)
    ax2.set_xlim(12, 144)
    ax2.set_xlabel("Número total de variables binarias ($N_{\\mathrm{bin}} = |\\mathcal{I}| + 9$)", fontsize=10.5, color=DARK, fontweight="bold")
    ax2.set_ylabel("Tiempo de cómputo (s, escala log)", fontsize=10.5, color=DARK, fontweight="bold")
    ax2.set_title("B. Explosión Combinatoria: Tiempo vs. Variables Binarias", fontsize=12, color=DARK, fontweight="bold", pad=8)
    ax2.grid(True, which="both", alpha=0.3, linestyle=":")
    ax2.legend(loc="upper left", fontsize=8.8, frameon=True, facecolor="white", framealpha=0.92)

    plt.tight_layout(pad=1.3)
    out = OUT / "fig1_escalabilidad.png"
    fig.savefig(out, dpi=220, facecolor="#ffffff")
    plt.close(fig)
    print(f"Saved {out}")


# =============================================================================
# FIG 2: Calibración Previa Etapa 8A & 8B (Slide 17 left)
# =============================================================================
def make_fig2():
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.0, 7.2), dpi=220)
    fig.patch.set_facecolor("#ffffff")

    # Panel A: architectures
    arqs = ["c16", "c32", "c64", "c32x2", "c64x2"]
    t_meds = [np.median([float(r["tiempo_s"]) for r in CAL_A if r["arquitectura"] == a]) for a in arqs]
    n_bins = [np.mean([int(r["n_binarias"]) for r in CAL_A if r["arquitectura"] == a]) for a in arqs]
    colors_a = [NAVY if a in ("c16", "c32x2", "c64x2") else "#9aa2c4" for a in arqs]

    ax1.set_facecolor(GRAY_BG)
    x = np.arange(len(arqs))
    bars = ax1.bar(x, t_meds, width=0.52, color=colors_a, edgecolor=DARK, linewidth=0.8, zorder=3)
    ax1.axhline(300, color=RED, linestyle="--", linewidth=1.3, label="Límite calibración (300 s)")
    ax1.set_yscale("log")
    ax1.set_ylim(0.2, 850)
    for i, (t, nb) in enumerate(zip(t_meds, n_bins)):
        ax1.text(i, t * 1.18, f"{t:.2f} s\n({nb:.0f} bin.)", ha="center", va="bottom", fontsize=8.5, color=DARK, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{a}\n(sel.)" if a in ("c16", "c32x2", "c64x2") else a for a in arqs], fontsize=9.5, color=DARK, fontweight="bold")
    ax1.set_ylabel("Tiempo mediano (s, log)", fontsize=10, color=DARK, fontweight="bold")
    ax1.set_title("Etapa 8A: Barrido de Arquitecturas (Gurobi, $\\varepsilon=0.10$, 3 imgs)", fontsize=11.5, color=DARK, fontweight="bold")
    ax1.grid(True, which="both", axis="y", alpha=0.3, linestyle=":")
    p_sel = mpatches.Patch(color=NAVY, label="Seleccionadas (c16, c32x2, c64x2)")
    p_nosel = mpatches.Patch(color="#9aa2c4", label="Descartadas (c32, c64)")
    ax1.legend(handles=[p_sel, p_nosel, plt.Line2D([0], [0], color=RED, ls="--", label="Límite 300 s")],
               loc="upper left", fontsize=8.2, frameon=True, facecolor="white")

    # Panel B: epsilons on c64x2
    eps_vals = ["0.02", "0.05", "0.1", "0.15", "0.2"]
    eps_lbls = ["0.02", "0.05*", "0.10*", "0.15", "0.20*"]
    ax2.set_facecolor(GRAY_BG)
    x2 = np.arange(len(eps_vals))
    c_inf = [sum(1 for r in CAL_B if r["eps"] == e and r["estado"] == "INFACTIBLE") for e in eps_vals]
    c_lim_adv = [sum(1 for r in CAL_B if r["eps"] == e and r["estado"] == "LIMITE_TIEMPO_CON_SOLUCION") for e in eps_vals]
    c_lim_no = [sum(1 for r in CAL_B if r["eps"] == e and r["estado"] == "LIMITE_TIEMPO_SIN_SOLUCION") for e in eps_vals]
    inest_mean = [np.mean([int(r["n_inestables_total"]) for r in CAL_B if r["eps"] == e]) for e in eps_vals]

    ax2.bar(x2, c_inf, width=0.52, color=TEAL, label="Infactible (robusta en ≤10 s)", zorder=3)
    ax2.bar(x2, c_lim_adv, width=0.52, bottom=c_inf, color=ORANGE, label="TimeLimit 300s con adversarial", zorder=3)
    ax2.bar(x2, c_lim_no, width=0.52, bottom=np.array(c_inf) + np.array(c_lim_adv), color="#7f8c8d", label="TimeLimit 300s sin solución", zorder=3)
    ax2.set_ylim(0, 4.45)
    ax2.set_yticks([0, 1, 2, 3])
    ax2.set_xticks(x2)
    ax2.set_xticklabels(eps_lbls, fontsize=9.8, color=DARK, fontweight="bold")
    ax2.set_ylabel("N° de imágenes (de 3)", fontsize=10, color=DARK, fontweight="bold")
    ax2.set_xlabel("Radio de perturbación $\\varepsilon$  (* = elegidos para experimento final)", fontsize=10, color=DARK, fontweight="bold")
    ax2.set_title("Etapa 8B: Barrido de $\\varepsilon$ en c64x2 (Gurobi, 300 s, 3 imgs)", fontsize=11.5, color=DARK, fontweight="bold")
    ax2.grid(True, axis="y", alpha=0.3, linestyle=":")

    ax2_r = ax2.twinx()
    ax2_r.plot(x2, inest_mean, color=NAVY, marker="D", markersize=7, linewidth=2.2, label="ReLUs inestables (de 128)")
    ax2_r.set_ylim(0, 172)
    ax2_r.set_ylabel("ReLUs inestables promedio", fontsize=9.8, color=NAVY, fontweight="bold")
    for i, val in enumerate(inest_mean):
        ax2_r.text(i, val + 6, f"{val:.0f}/128", ha="center", fontsize=8.3, color=NAVY, fontweight="bold")

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.8, ncol=2, frameon=True, facecolor="white")

    plt.tight_layout(pad=1.2)
    out = OUT / "fig2_calibracion.png"
    fig.savefig(out, dpi=220, facecolor="#ffffff")
    plt.close(fig)
    print(f"Saved {out}")


# =============================================================================
# FIG 3: Ejemplos Adversariales Reales en MNIST (Slide 17 right)
# =============================================================================
def make_fig3():
    with open(REPO / "datos/MNIST/raw/t10k-images-idx3-ubyte", "rb") as f:
        _, num, _, _ = struct.unpack(">IIII", f.read(16))
        X_test = np.frombuffer(f.read(), dtype=np.uint8).reshape(num, 784).astype(np.float64) / 255.0

    # Pred classes verified earlier for c64x2:
    # pos 0: 5->3 (delta=0.0631, robusto a eps=0.05)
    # pos 1: 6->5 (delta=0.0348)
    # pos 2: 0->5 (delta=0.0612, robusto a eps=0.05)
    # pos 3: 7->2 (delta=0.0180)
    # pos 4: 3->8 (delta=0.0284)
    meta = [
        (0, 5, 3, 0.063105, True),
        (1, 6, 5, 0.034787, False),
        (2, 0, 5, 0.061226, True),
        (3, 7, 2, 0.017978, False),
        (4, 3, 8, 0.028407, False),
    ]

    fig, axes = plt.subplots(5, 3, figsize=(7.8, 7.2), dpi=220, gridspec_kw={"width_ratios": [1, 1, 1.35]})
    fig.patch.set_facecolor("#ffffff")
    col_titles = ["Original $x$", "Perturbación $(x'-x)$\n(amplificada)", "Adversario $x'$\n(red c64x2)"]

    for r_idx, (pos, cls_true, cls_adv, delta, rob05) in enumerate(meta):
        idx = SEL[pos]["indice_test"]
        x = X_test[idx].reshape(28, 28)
        xp = np.load(REPO / f"resultados/soluciones/arq=c64x2_eps=0.1_img{pos}_gurobi.npy").reshape(28, 28)
        diff = xp - x

        ax_o, ax_d, ax_a = axes[r_idx]
        ax_o.imshow(x, cmap="gray", vmin=0, vmax=1)
        ax_d.imshow(diff, cmap="RdBu_r", vmin=-0.065, vmax=0.065)
        ax_a.imshow(xp, cmap="gray", vmin=0, vmax=1)

        for ax in (ax_o, ax_d, ax_a):
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#2b326b")
                sp.set_linewidth(0.8)

        ax_o.set_ylabel(f"img{pos}\n(#{idx})", fontsize=8.8, color=DARK, fontweight="bold", rotation=0, labelpad=30, va="center")
        rob_txt = "\nRobusta en ε=0.05" if rob05 else "\nVulnerable en ε=0.05"
        badge_col = TEAL if rob05 else RED
        ax_a.text(1.06, 0.5, f"{cls_true} → {cls_adv}\nδ* = {delta:.4f}{rob_txt}",
                  transform=ax_a.transAxes, va="center", ha="left", fontsize=8.6,
                  color=DARK, fontweight="bold",
                  bbox=dict(boxstyle="round,pad=0.3", facecolor="#f0f2fa", edgecolor=badge_col, linewidth=1.2))

        if r_idx == 0:
            ax_o.set_title(col_titles[0], fontsize=9.8, color=DARK, fontweight="bold", pad=6)
            ax_d.set_title(col_titles[1], fontsize=9.8, color=DARK, fontweight="bold", pad=6)
            ax_a.set_title(col_titles[2], fontsize=9.8, color=DARK, fontweight="bold", pad=6)

    fig.suptitle("Ejemplos Adversariales Mínimos Validados (c64x2, $\\varepsilon=0.10$)", fontsize=12, color=DARK, fontweight="bold", y=0.985)
    plt.subplots_adjust(left=0.11, right=0.77, top=0.90, bottom=0.03, wspace=0.12, hspace=0.16)
    out = OUT / "fig3_adversariales_mnist.png"
    fig.savefig(out, dpi=220, facecolor="#ffffff")
    plt.close(fig)
    print(f"Saved {out}")


# =============================================================================
# FIG 4: Trazas Primal-Dual (Slide 18 left)
# =============================================================================
def make_fig4():
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.0, 7.2), dpi=220)
    fig.patch.set_facecolor("#ffffff")

    cases = [
        (ax1, "arq=c64x2_eps=0.1_img0", "A. c64x2, $\\varepsilon=0.10$, img0 (dígito 5): CPLEX cierra en 2652 s; Gurobi gap 54.3%", "center left"),
        (ax2, "arq=c64x2_eps=0.2_img3", "B. c64x2, $\\varepsilon=0.20$, img3 (dígito 7): Gurobi cierra en 65 s; CPLEX gap 32.1%", "upper right"),
    ]

    for ax, base, title, leg_loc in cases:
        ax.set_facecolor(GRAY_BG)
        for solver, col, lbl in [("gurobi", NAVY, "Gurobi"), ("cplex", ORANGE, "CPLEX")]:
            tr = json.loads((REPO / f"resultados/soluciones/{base}_{solver}_traza.json").read_text())
            ts_inc = [p[0] for p in tr if p[1] is not None]
            inc = [p[1] for p in tr if p[1] is not None]
            ts_bnd = [p[0] for p in tr if p[2] is not None]
            bnd = [p[2] for p in tr if p[2] is not None]
            ax.step(ts_inc, inc, where="post", color=col, linewidth=2.1, label=f"{lbl} Incumbente (primal)")
            ax.step(ts_bnd, bnd, where="post", color=col, linewidth=1.8, linestyle="--", alpha=0.85, label=f"{lbl} Mejor cota (dual)")

        ax.set_xscale("log")
        ax.set_xlim(0.02, 4500)
        ax.axvline(3600, color=RED, linestyle=":", linewidth=1.3, label="TimeLimit (3600 s)")
        ax.set_ylabel("Distorsión $\\delta$", fontsize=10.5, color=DARK, fontweight="bold")
        ax.set_title(title, fontsize=10.5, color=DARK, fontweight="bold", pad=6)
        ax.grid(True, which="both", alpha=0.3, linestyle=":")
        ax.legend(loc=leg_loc, fontsize=8.0, ncol=1 if leg_loc == "center left" else 2, frameon=True, facecolor="white", framealpha=0.94)

    ax2.set_xlabel("Tiempo transcurrido (s, escala log)", fontsize=10.5, color=DARK, fontweight="bold")
    plt.tight_layout(pad=1.2)
    out = OUT / "fig4_trazas_primal_dual.png"
    fig.savefig(out, dpi=220, facecolor="#ffffff")
    plt.close(fig)
    print(f"Saved {out}")


# =============================================================================
# FIG 5: Comparación Instancia a Instancia Gurobi vs CPLEX (Slide 18 right)
# =============================================================================
def make_fig5():
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.0, 7.2), dpi=220, gridspec_kw={"height_ratios": [1.45, 0.85]})
    fig.patch.set_facecolor("#ffffff")

    pairs = {}
    for r in RES:
        k = (r["config_id"], int(r["pos_imagen"]))
        pairs.setdefault(k, {})[r["solver"]] = r

    ax1.set_facecolor(GRAY_BG)
    lims = [0.15, 5500]
    ax1.plot(lims, lims, color="#555555", linestyle="--", linewidth=1.3, zorder=2, label="Igualdad ($t_G = t_C$)")
    ax1.fill_between(lims, lims, [lims[1], lims[1]], color="#e8eefc", alpha=0.50, zorder=1)
    ax1.fill_between(lims, [lims[0], lims[0]], lims, color="#fff0e5", alpha=0.50, zorder=1)

    style_map = {
        "arq=c16_eps=0.1": ("#4daf4a", "o", "c16, $\\varepsilon=0.10$"),
        "arq=c32x2_eps=0.1": ("#377eb8", "^", "c32x2, $\\varepsilon=0.10$"),
        "arq=c64x2_eps=0.05": (TEAL, "s", "c64x2, $\\varepsilon=0.05$"),
        "arq=c64x2_eps=0.1": (NAVY, "D", "c64x2, $\\varepsilon=0.10$"),
        "arq=c64x2_eps=0.2": (RED, "P", "c64x2, $\\varepsilon=0.20$"),
    }

    plotted = set()
    for (cid, pos), d in pairs.items():
        tg = float(d["gurobi"]["tiempo_s"])
        tc = float(d["cplex"]["tiempo_s"])
        col, mk, lbl = style_map[cid]
        ax1.scatter(tg, tc, color=col, marker=mk, s=70, edgecolors="white", linewidths=0.7,
                    label=lbl if cid not in plotted else None, zorder=4)
        plotted.add(cid)

    ax1.axvline(3600, color=NAVY, ls=":", lw=1.1, alpha=0.8)
    ax1.axhline(3600, color=ORANGE, ls=":", lw=1.1, alpha=0.8)
    ax1.text(0.25, 1100, "Gurobi más rápido\n(17 / 25 instancias)", fontsize=9.5, color=NAVY, fontweight="bold")
    ax1.text(12, 0.35, "CPLEX más rápido\n(8 / 25, incl. 2 infactibles)", fontsize=9.5, color="#a84300", fontweight="bold")
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlim(lims)
    ax1.set_ylim(lims)
    ax1.set_xlabel("Tiempo Gurobi (s, escala log)", fontsize=10.5, color=DARK, fontweight="bold")
    ax1.set_ylabel("Tiempo CPLEX (s, escala log)", fontsize=10.5, color=DARK, fontweight="bold")
    ax1.set_title("Comparación Emparejada: Tiempo por Instancia (25 instancias)", fontsize=11.5, color=DARK, fontweight="bold")
    ax1.grid(True, which="both", alpha=0.3, linestyle=":")
    ax1.legend(loc="lower right", fontsize=8.2, frameon=True, facecolor="white", framealpha=0.92)

    # Bottom panel: status breakdown
    ax2.set_facecolor(GRAY_BG)
    cats = ["Óptimo\n(gap ≤ 0.01%)", "Infactible\n(robusta cert.)", "TimeLimit\n(con incumbente)"]
    g_cnt = [22, 2, 1]
    c_cnt = [19, 2, 4]
    y = np.arange(len(cats))
    h = 0.34
    ax2.barh(y - h / 2, g_cnt, h, color=NAVY, label="Gurobi (Total: 3.80 h | Med: 64.6 s)")
    ax2.barh(y + h / 2, c_cnt, h, color=ORANGE, label="CPLEX (Total: 6.37 h | Med: 217.7 s)")
    for i, (gv, cv) in enumerate(zip(g_cnt, c_cnt)):
        ax2.text(gv + 0.4, i - h / 2, f"{gv}/25", va="center", fontsize=9, color=NAVY, fontweight="bold")
        ax2.text(cv + 0.4, i + h / 2, f"{cv}/25", va="center", fontsize=9, color="#a84300", fontweight="bold")
    ax2.set_yticks(y)
    ax2.set_yticklabels(cats, fontsize=9.5, color=DARK, fontweight="bold")
    ax2.invert_yaxis()
    ax2.set_xlim(0, 26)
    ax2.set_xlabel("Número de instancias (de 25)", fontsize=10, color=DARK, fontweight="bold")
    ax2.set_title("Resumen Global de Desenlace (25 instancias por solver)", fontsize=11, color=DARK, fontweight="bold")
    ax2.grid(True, axis="x", alpha=0.3, linestyle=":")
    ax2.legend(loc="lower right", fontsize=8.3, frameon=True, facecolor="white")

    plt.tight_layout(pad=1.2)
    out = OUT / "fig5_scatter_solvers.png"
    fig.savefig(out, dpi=220, facecolor="#ffffff")
    plt.close(fig)
    print(f"Saved {out}")


make_fig1()
make_fig2()
make_fig3()
make_fig4()
make_fig5()
