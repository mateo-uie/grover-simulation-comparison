#!/usr/bin/env python3
"""Compara teoría, NumPy y PennyLane en dos casos de referencia."""

import sys
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

from grover.modelo import iteraciones_optimas, probabilidad_teorica
from grover.numpy_sim import probabilidad_marcados, simular_grover
from grover.pennylane_sim import (
    dibujar_circuito,
    probabilidad_empirica,
    probabilidades_exactas,
)


def ejecutar_caso(num_cubits: int, marcados: list[int], shots: int) -> None:
    iteraciones = iteraciones_optimas(num_cubits, len(marcados))
    estado_numpy, _ = simular_grover(num_cubits, marcados, iteraciones)
    probs_pennylane = probabilidades_exactas(num_cubits, marcados, iteraciones)

    teorica = probabilidad_teorica(num_cubits, len(marcados), iteraciones)
    numpy_exacta = probabilidad_marcados(estado_numpy, marcados)
    pennylane_exacta = float(np.sum(probs_pennylane[marcados]))
    pennylane_shots = probabilidad_empirica(
        num_cubits, marcados, iteraciones, shots, semilla=42
    )

    etiquetas = ", ".join(format(x, f"0{num_cubits}b") for x in marcados)
    print(f"\nCaso: n={num_cubits}, marcados={{{etiquetas}}}, k={iteraciones}")
    print(f"Teoría:                 {teorica:.6f}")
    print(f"NumPy exacto:           {numpy_exacta:.6f}")
    print(f"PennyLane exacto:       {pennylane_exacta:.6f}")
    print(f"PennyLane ({shots} shots): {pennylane_shots:.6f}")
    print(f"Error de muestreo:      {abs(pennylane_shots - teorica):.6f}")


def main() -> None:
    print("COMPARACIÓN DE GROVER")
    ejecutar_caso(3, [5], 1000)
    ejecutar_caso(4, [1, 7, 12], 1000)

    print("\nCIRCUITO DEL PRIMER CASO")
    print(dibujar_circuito(3, [5], 2))


if __name__ == "__main__":
    main()
