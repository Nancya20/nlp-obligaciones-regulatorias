"""Figuras 1 y 2 del articulo como PNG (para la version Word; en LaTeX son TikZ). Solo diagramas de diseno: no contienen datos ni resultados.
Uso: python -X utf8 generar_figuras.py   (escribe figuras/fig_arq.png y figuras/fig_flujo.png)"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

AQUI = Path(__file__).resolve().parent
(AQUI / "figuras").mkdir(exist_ok=True)
plt.rcParams["font.family"] = "DejaVu Sans"


def caja(ax, x, y, w, h, texto, fc="#eef3f9"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.15", fc=fc, ec="#1f3b5c", lw=0.8))
    ax.text(x + w / 2, y + h / 2, texto, ha="center", va="center", fontsize=6.3, linespacing=1.15)


def flecha(ax, p, q, rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=7, lw=0.8, color="#1f3b5c", connectionstyle=f"arc3,rad={rad}"))


# ---------------- Figura 1: arquitectura general
fig, ax = plt.subplots(figsize=(3.4, 3.9), dpi=300)
ax.set_xlim(0, 10)
ax.set_ylim(0, 11.6)
ax.axis("off")
caja(ax, 0.2, 9.9, 3.5, 1.4, "Corpus\nnormativo")
caja(ax, 4.3, 9.9, 3.2, 1.4, "Fragmentos\n(dispositivo)")
caja(ax, 8.2, 9.9, 1.7, 1.4, "Gold\nhumano", fc="#fff3d6")
flecha(ax, (3.7, 10.6), (4.3, 10.6))
ax.add_patch(FancyBboxPatch((0.0, 4.45), 8.85, 4.8, boxstyle="round,pad=0.0,rounding_size=0.15", fc="none", ec="#7a8a99", lw=0.7, ls="--"))
ax.text(0.2, 9.1, "Brazos comparados", fontsize=5.2, color="#4a5a69", va="top")
caja(ax, 0.2, 6.9, 3.8, 1.6, "B1\nreglas")
caja(ax, 4.9, 6.9, 3.8, 1.6, "B2\nTF-IDF + SVM")
caja(ax, 0.2, 4.7, 3.8, 1.6, "Codificadores\nBETO / RoBERTalex")
caja(ax, 4.9, 4.7, 3.8, 1.6, "LLM: zero/few-shot\ny RAG")
flecha(ax, (5.9, 9.9), (5.9, 9.28))
caja(ax, 0.7, 2.5, 7.5, 1.5, "Predicción: es_obligacion,\ntipo, destinatario")
flecha(ax, (4.45, 4.45), (4.45, 4.05))
caja(ax, 0.7, 0.2, 7.5, 1.5, "Evaluación: P, R, F1;\nMcNemar + Holm", fc="#e6f4e6")
flecha(ax, (4.45, 2.45), (4.45, 1.75))
ax.plot([9.05, 9.05], [9.85, 0.95], lw=0.8, color="#1f3b5c")
flecha(ax, (9.05, 0.95), (8.2, 0.95))
fig.savefig(AQUI / "figuras" / "fig_arq.png", bbox_inches="tight", pad_inches=0.04)
plt.close(fig)

# ---------------- Figura 2: flujo de procesamiento del corpus
fig, ax = plt.subplots(figsize=(3.4, 2.5), dpi=300)
ax.set_xlim(0, 10)
ax.set_ylim(0, 7.4)
ax.axis("off")
w, h = 2.9, 2.0
xs = [0.1, 3.55, 7.0]
for x, t in zip(xs, ["PDF oficiales", "Extracción\n(nativo / OCR)", "Limpieza y\nnormalización"]):
    caja(ax, x, 5.0, w, h, t)
for a, b in ((0, 1), (1, 2)):
    flecha(ax, (xs[a] + w, 6.0), (xs[b], 6.0))
for x, t in zip(xs, ["Segmentación\njurídica", "Deduplicación\nMinHash ≥ 0,85", "Particiones por\nfecha (T1, T2)"]):
    caja(ax, x, 0.6, w, h, t)
flecha(ax, (xs[2] + w / 2, 5.0), (xs[0] + w / 2, 2.65))
for a, b in ((0, 1), (1, 2)):
    flecha(ax, (xs[a] + w, 1.6), (xs[b], 1.6))
fig.savefig(AQUI / "figuras" / "fig_flujo.png", bbox_inches="tight", pad_inches=0.04)
plt.close(fig)
print("figuras:", sorted(p.name for p in (AQUI / "figuras").glob("*.png")))
