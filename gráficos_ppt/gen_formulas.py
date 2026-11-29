"""Generate high-DPI LaTeX-style formula PNGs for Slides 10 and 11."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["mathtext.fontset"] = "cm"
plt.rcParams["font.family"] = "DejaVu Sans"

OUT = Path(__file__).resolve().parent / "imagenes"
OUT.mkdir(parents=True, exist_ok=True)

NAVY_TEXT = "#191c59"
NAVY_BG = "#2b326b"
WHITE = "#ffffff"


def save_panel(name, width_px, height_px, bg, draw_fn, dpi=200):
    fig = plt.figure(figsize=(width_px / dpi, height_px / dpi), dpi=dpi)
    fig.patch.set_facecolor(bg)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_facecolor(bg)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    draw_fn(ax)
    out_path = OUT / name
    fig.savefig(out_path, dpi=dpi, facecolor=bg)
    plt.close(fig)
    print(f"Saved {out_path} ({width_px}x{height_px})")


# Slide 10 - Conjuntos (740x270 -> 1480x540)
def draw_s10_conjuntos(ax):
    lines = [
        (0.84, r"$\bullet\;\; \mathcal{L} = \{1, \dots, L\}$: capas lineales del MLP ($L$: capa de salida)"),
        (0.60, r"$\bullet\;\; \mathcal{N}_l$: neuronas de la capa $l \in \{0, \dots, L\}$ ($\mathcal{N}_0=\{1,\dots,784\},\; \mathcal{N}_L=\mathcal{C}$)"),
        (0.36, r"$\bullet\;\; \mathcal{C} = \{0, \dots, 9\}$: clases MNIST;  $\lambda(x) \in \mathcal{C}$: clase real"),
        (0.12, r"$\bullet\;\; \mathcal{I}_l = \{j \in \mathcal{N}_l : l_j^{(l)} < -\tau \;\wedge\; u_j^{(l)} > \tau\}$: ReLUs inestables ($l < L$)"),
    ]
    for y, txt in lines:
        ax.text(0.02, y, txt, color=NAVY_TEXT, fontsize=15.0, va="center", ha="left")


# Slide 10 - Parámetros (740x300 -> 1480x600)
def draw_s10_parametros(ax):
    lines = [
        (0.87, r"$\bullet\;\; x \in [0,1]^{784}$: imagen original bien clasificada (margen estricto)"),
        (0.68, r"$\bullet\;\; \varepsilon > 0$: radio máximo de perturbación en norma $\ell_\infty$"),
        (0.49, r"$\bullet\;\; W_{jk}^{(l)},\; b_j^{(l)}$: pesos y sesgos fijos de la capa $l \in \mathcal{L}$ (float64)"),
        (0.30, r"$\bullet\;\; l_j^{(l)},\; u_j^{(l)}$: cotas pre-activación por Aritmética de Intervalos (IA)"),
        (0.11, r"$\bullet\;\; \tau = 10^{-9}$: tolerancia para estabilidad ReLU (TOL_ESTABLE)"),
    ]
    for y, txt in lines:
        ax.text(0.02, y, txt, color=NAVY_TEXT, fontsize=14.8, va="center", ha="left")


# Slide 10 - Variables (770x690 -> 1540x1380)
def draw_s10_variables(ax):
    ax.text(0.02, 0.94, "Variables Continuas:", color=NAVY_TEXT, fontsize=19, fontweight="bold", va="center")
    cont = [
        (0.85, r"$\bullet\;\; x'_i \in [\max(0, x_i - \varepsilon),\; \min(1, x_i + \varepsilon)]$: píxel perturbado ($y^{(0)} = x'$)"),
        (0.75, r"$\bullet\;\; \delta \in [0, \varepsilon]$: distorsión adversarial ($\|x' - x\|_\infty$, variable $t$ en código)"),
        (0.65, r"$\bullet\;\; s_j^{(l)} \in [l_j^{(l)}, u_j^{(l)}]$: pre-activación de neurona $j$ en capa $l < L$"),
        (0.55, r"$\bullet\;\; y_j^{(l)} \in [\max(l_j^{(l)},0),\; \max(u_j^{(l)},0)]$: salida post-ReLU ($0$ si $u_j^{(l)} \leq \tau$)"),
        (0.45, r"$\bullet\;\; z_k \in [l_k^{(L)}, u_k^{(L)}]$: logit de salida de la clase $k \in \mathcal{C}$"),
    ]
    for y, txt in cont:
        ax.text(0.02, y, txt, color=NAVY_TEXT, fontsize=14.8, va="center")

    ax.text(0.02, 0.33, "Variables Binarias:", color=NAVY_TEXT, fontsize=19, fontweight="bold", va="center")
    binv = [
        (0.24, r"$\bullet\;\; a_j^{(l)} \in \{0,1\}$: activación ReLU, solo para $j \in \mathcal{I}_l$ (inestables)"),
        (0.15, r"$\bullet\;\; c_k \in \{0,1\}$: selector de clase adversarial, $\forall\, k \in \mathcal{C} \setminus \{\lambda(x)\}$"),
    ]
    for y, txt in binv:
        ax.text(0.02, y, txt, color=NAVY_TEXT, fontsize=14.8, va="center")

    ax.text(0.02, 0.065,
            r"Nota: si $u_j^{(l)} \leq \tau$ o $l_j^{(l)} \geq -\tau$, la neurona ReLU es estable y no requiere",
            color=NAVY_TEXT, fontsize=13.2, fontweight="bold", va="center")
    ax.text(0.02, 0.02,
            r"variable binaria $a_j^{(l)}$ (simplificación exacta basada en Tjeng et al., 2019).",
            color=NAVY_TEXT, fontsize=13.2, fontweight="bold", va="center")


# Slide 11 - Función Objetivo (1490x120 -> 2980x240)
def draw_s11_fo(ax):
    ax.text(0.015, 0.76, "FUNCIÓN OBJETIVO (Distorsión Adversarial Mínima — Empate cuenta como adversarial):",
            color=WHITE, fontsize=17.5, fontweight="bold", va="center")
    ax.text(0.015, 0.28,
            r"$\min_{x',\,\delta}\;\; \delta \qquad \mathrm{sujeto\ a:}\quad \|x' - x\|_\infty \leq \delta \leq \varepsilon,\qquad \max_{k \in \mathcal{C}\setminus\{\lambda(x)\}} z_k \geq z_{\lambda(x)},\qquad x' \in [0,1]^{784}$",
            color=WHITE, fontsize=19.0, va="center")


# Slide 11 - Entrada y Propagación Afín (750x530 -> 1500x1060)
def draw_s11_izq(ax):
    ax.text(0.02, 0.93, r"1. Dominio válido y bola $\ell_\infty$ ($\forall\, i \in \mathcal{N}_0$):",
            color=NAVY_TEXT, fontsize=17.0, fontweight="bold", va="center")
    ax.text(0.05, 0.83, r"$\max(0,\, x_i - \varepsilon) \leq x'_i \leq \min(1,\, x_i + \varepsilon)$",
            color=NAVY_TEXT, fontsize=16.5, va="center")
    ax.text(0.05, 0.73, r"$x'_i - x_i \leq \delta, \qquad x_i - x'_i \leq \delta, \qquad 0 \leq \delta \leq \varepsilon$",
            color=NAVY_TEXT, fontsize=16.5, va="center")

    ax.text(0.02, 0.58, r"2. Propagación afín ($y^{(0)} = x'$):",
            color=NAVY_TEXT, fontsize=17.0, fontweight="bold", va="center")
    ax.text(0.05, 0.47, r"$s_j^{(l)} = \sum_{m \in \mathcal{N}_{l-1}} W_{jm}^{(l)}\, y_m^{(l-1)} + b_j^{(l)}, \quad l \in \{1,\dots,L-1\}$",
            color=NAVY_TEXT, fontsize=16.5, va="center")
    ax.text(0.05, 0.36, r"$z_k = \sum_{m \in \mathcal{N}_{L-1}} W_{km}^{(L)}\, y_m^{(L-1)} + b_k^{(L)}, \quad \forall\, k \in \mathcal{C}$",
            color=NAVY_TEXT, fontsize=16.5, va="center")

    ax.text(0.02, 0.22, r"3. Cotas por Aritmética de Intervalos (IA pura):",
            color=NAVY_TEXT, fontsize=17.0, fontweight="bold", va="center")
    ax.text(0.05, 0.11,
            r"$l^{(l)} = W^{(l)+} h_{\min}^{(l-1)} + W^{(l)-} h_{\max}^{(l-1)} + b^{(l)}$",
            color=NAVY_TEXT, fontsize=15.0, va="center")
    ax.text(0.05, 0.03,
            r"$u^{(l)} = W^{(l)+} h_{\max}^{(l-1)} + W^{(l)-} h_{\min}^{(l-1)} + b^{(l)}$",
            color=NAVY_TEXT, fontsize=15.0, va="center")


# Slide 11 - Linealización ReLU y Clase Adversa (760x530 -> 1520x1060)
def draw_s11_der(ax):
    ax.text(0.02, 0.93, r"4. Activación ReLU exacta ($l \in \{1,\dots,L-1\},\ j \in \mathcal{N}_l$):",
            color=NAVY_TEXT, fontsize=17.0, fontweight="bold", va="center")
    ax.text(0.05, 0.83, r"$\bullet$ Estable inactiva ($u_j^{(l)} \leq \tau$):$\quad y_j^{(l)} = 0$",
            color=NAVY_TEXT, fontsize=15.5, va="center")
    ax.text(0.05, 0.74, r"$\bullet$ Estable activa ($l_j^{(l)} \geq -\tau$):$\quad y_j^{(l)} = s_j^{(l)}$",
            color=NAVY_TEXT, fontsize=15.5, va="center")
    ax.text(0.05, 0.65, r"$\bullet$ Inestable ($j \in \mathcal{I}_l$):$\quad a_j^{(l)} \in \{0,1\}$",
            color=NAVY_TEXT, fontsize=15.5, va="center")
    ax.text(0.09, 0.56, r"$y_j^{(l)} \geq s_j^{(l)}, \qquad y_j^{(l)} \geq 0$",
            color=NAVY_TEXT, fontsize=16.5, va="center")
    ax.text(0.09, 0.47, r"$y_j^{(l)} \leq s_j^{(l)} - l_j^{(l)}(1 - a_j^{(l)}), \qquad y_j^{(l)} \leq u_j^{(l)} a_j^{(l)}$",
            color=NAVY_TEXT, fontsize=16.5, va="center")

    ax.text(0.02, 0.33, r"5. Cambio de clase (capa $L$, Big-M explícito, $\eta = 0$):",
            color=NAVY_TEXT, fontsize=17.0, fontweight="bold", va="center")
    ax.text(0.05, 0.21, r"$\sum_{k \in \mathcal{C}\setminus\{\lambda(x)\}} c_k = 1, \qquad c_k \in \{0,1\}$",
            color=NAVY_TEXT, fontsize=16.5, va="center")
    ax.text(0.05, 0.09, r"$z_k - z_{\lambda(x)} \geq \left(l_k^{(L)} - u_{\lambda(x)}^{(L)}\right)(1 - c_k), \qquad \forall\, k \neq \lambda(x)$",
            color=NAVY_TEXT, fontsize=16.5, va="center")


save_panel("s10_conjuntos.png", 1480, 540, WHITE, draw_s10_conjuntos)
save_panel("s10_parametros.png", 1480, 600, WHITE, draw_s10_parametros)
save_panel("s10_variables.png", 1540, 1380, WHITE, draw_s10_variables)
save_panel("s11_fo.png", 2980, 240, NAVY_BG, draw_s11_fo)
save_panel("s11_izq.png", 1500, 1060, WHITE, draw_s11_izq)
save_panel("s11_der.png", 1520, 1060, WHITE, draw_s11_der)
