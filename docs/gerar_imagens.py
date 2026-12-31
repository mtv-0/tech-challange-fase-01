"""Gera os gráficos do README com a base e os resultados do treino.

Uso:  python docs/gerar_imagens.py
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.config import METADATA_PATH, PROJECT_ROOT, RETURN_CURVE_PATH
from src.data import clean_data, load_raw_data

IMAGES_DIR = PROJECT_ROOT / "docs" / "imagens"
BLUE, INK, MUTED, GRID, AXIS = "#257de0", "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def new_figure(title):
    """Figura com o estilo comum às imagens do README."""
    fig, ax = plt.subplots(figsize=(6.4, 3.8), dpi=200, facecolor="white")
    ax.set_title(title, loc="left", fontsize=13, fontweight="bold", color=INK, pad=14)
    ax.spines[:].set_visible(False)
    ax.tick_params(colors=MUTED, length=0, labelsize=11)
    ax.set_axisbelow(True)
    return fig, ax


def save(fig, name):
    """Grava a figura na pasta de imagens."""
    fig.tight_layout()
    fig.savefig(IMAGES_DIR / name)
    plt.close(fig)


def churn_by_contract():
    """Taxa de churn por tipo de contrato."""
    data = clean_data(load_raw_data())
    names = {"Month-to-month": "Mensal", "One year": "Um ano", "Two year": "Dois anos"}
    rates = data.groupby("Contract")["Churn"].mean().mul(100).rename(names)

    fig, ax = new_figure("Quantos cancelam em cada tipo de contrato")
    bars = ax.barh(rates.index, rates, height=0.45, color=BLUE)
    ax.bar_label(bars, labels=[f"{rate:.1f}%".replace(".", ",") for rate in rates],
                 padding=6, color=INK, fontsize=12)
    ax.invert_yaxis()
    ax.set_xlim(0, rates.max() * 1.18)
    ax.set_xticks([])
    save(fig, "churn_por_contrato.png")


def return_by_threshold():
    """Retorno simulado da campanha para cada corte."""
    curve = pd.read_csv(RETURN_CURVE_PATH)
    threshold = json.loads(METADATA_PATH.read_text(encoding="utf-8"))["corte"]
    best = curve.loc[curve["corte"] == threshold, "retorno"].iloc[0] / 1000

    fig, ax = new_figure("Retorno simulado para cada corte de risco")
    ax.axhline(0, color=AXIS, linewidth=1)
    ax.plot(curve["corte"] * 100, curve["retorno"] / 1000, color=BLUE, linewidth=2)
    ax.plot(threshold * 100, best, "o", color=BLUE, markersize=10,
            markeredgecolor="white", markeredgewidth=2)
    ax.annotate(f"Corte de {threshold:.0%}: R$ {best:.0f} mil", (threshold * 100, best),
                xytext=(0, 11), textcoords="offset points", ha="center",
                color=INK, fontsize=12)
    ax.set_ylim(top=best * 1.22)
    # Sem linha de grade acima de 100, para não cruzar o rótulo do melhor corte.
    ax.set_yticks(range(0, 101, 25))
    ax.xaxis.set_major_formatter("{x:.0f}%")
    ax.set_xlabel("Contatar clientes com risco a partir de", color=MUTED, fontsize=11)
    ax.set_ylabel("R$ mil", color=MUTED, fontsize=11)
    ax.grid(axis="y", color=GRID)
    save(fig, "retorno_por_corte.png")


if __name__ == "__main__":
    IMAGES_DIR.mkdir(exist_ok=True)
    churn_by_contract()
    return_by_threshold()
