#!/usr/bin/env python3
"""Genera dibujos de los circuitos cuánticos usados en el proyecto."""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pennylane as qml

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
FIGURAS = RAIZ / "figuras"

from grover.pennylane_sim import (
    circuito_difusor_puertas,
    circuito_oraculo_puertas,
    circuito_probabilidades,
    circuito_probabilidades_puertas,
)


def dibujar_qnode(
    circuito,
    nombre: str,
    titulo: str,
    tamano: tuple[float, float],
) -> Path:
    """Dibuja un QNode de PennyLane y lo guarda como PNG."""
    figura, _ = qml.draw_mpl(
        circuito,
        decimals=None,
        style="pennylane",
        level="top",
    )()
    figura.set_size_inches(*tamano)
    figura.suptitle(titulo, fontsize=15, weight="bold", y=1.02)
    ruta = FIGURAS / nombre
    figura.savefig(ruta, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(figura)
    return ruta


def circuito_completo() -> Path:
    """Dibuja las dos iteraciones del caso principal mediante puertas."""
    circuito = circuito_probabilidades_puertas(3, [5], 2)
    return dibujar_qnode(
        circuito,
        "circuito_grover_completo.png",
        "Grover completo: n=3, solución |101⟩, dos iteraciones",
        (20, 4),
    )


def oraculo_descompuesto() -> Path:
    """Dibuja el oráculo que marca |101>."""
    circuito = circuito_oraculo_puertas(3, [5])
    return dibujar_qnode(
        circuito,
        "circuito_oraculo_101.png",
        "Oráculo de fase para marcar |101⟩",
        (9, 3.5),
    )


def difusor_descompuesto() -> Path:
    """Dibuja el difusor de tres cúbits mediante puertas."""
    circuito = circuito_difusor_puertas(3)
    return dibujar_qnode(
        circuito,
        "circuito_difusor.png",
        "Difusor de Grover para tres cúbits",
        (13, 3.5),
    )


def construcciones_comparables() -> tuple[Path, Path]:
    """Dibuja una iteración con unitarias y con puertas explícitas."""
    matricial = dibujar_qnode(
        circuito_probabilidades(3, [5], 1),
        "circuito_matricial.png",
        "Construcción matricial: una iteración",
        (10, 3.5),
    )
    puertas = dibujar_qnode(
        circuito_probabilidades_puertas(3, [5], 1),
        "circuito_puertas.png",
        "Construcción mediante puertas: una iteración",
        (13, 3.5),
    )
    return matricial, puertas


def comparacion_visual(matricial: Path, puertas: Path) -> Path:
    """Combina las dos construcciones en una figura para compararlas."""
    figura, ejes = plt.subplots(2, 1, figsize=(15, 8), constrained_layout=True)
    for eje, ruta, etiqueta in (
        (ejes[0], matricial, "A. Unitarias matriciales: representación compacta"),
        (ejes[1], puertas, "B. Puertas explícitas: estructura lógica visible"),
    ):
        eje.imshow(plt.imread(ruta))
        eje.set_title(etiqueta, fontsize=13, loc="left")
        eje.axis("off")
    figura.suptitle(
        "Dos representaciones equivalentes de una iteración de Grover",
        fontsize=16,
        weight="bold",
    )
    ruta = FIGURAS / "comparacion_circuitos.png"
    figura.savefig(ruta, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(figura)
    return ruta


def main() -> None:
    FIGURAS.mkdir(exist_ok=True)
    rutas = [circuito_completo(), oraculo_descompuesto(), difusor_descompuesto()]
    matricial, puertas = construcciones_comparables()
    rutas.extend((matricial, puertas, comparacion_visual(matricial, puertas)))

    print("GENERACIÓN DE CIRCUITOS CUÁNTICOS")
    for ruta in rutas:
        print(f"- {ruta.relative_to(RAIZ)}")


if __name__ == "__main__":
    main()
