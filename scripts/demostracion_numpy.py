#!/usr/bin/env python3
"""Demuestra paso a paso una búsqueda de Grover con tres cúbits."""

import sys
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

from grover.modelo import iteraciones_optimas, probabilidad_teorica
from grover.numpy_sim import probabilidad_marcados, simular_grover


def mostrar_estado(titulo: str, estado: np.ndarray, num_cubits: int) -> None:
    print(f"\n{titulo}")
    print("Estado  Amplitud    Probabilidad")
    for indice, amplitud in enumerate(estado):
        etiqueta = format(indice, f"0{num_cubits}b")
        print(f"|{etiqueta}>  {amplitud.real:+.6f}    {abs(amplitud) ** 2:.6f}")


def main() -> None:
    num_cubits = 3
    marcados = [5]  # 5 en binario es 101.
    iteraciones = iteraciones_optimas(num_cubits, len(marcados))
    estado_final, pasos = simular_grover(
        num_cubits, marcados, iteraciones, guardar_pasos=True
    )

    print("DEMOSTRACIÓN DE GROVER CON NUMPY")
    print(f"Cúbits: {num_cubits}")
    print(f"Estado marcado: |{marcados[0]:0{num_cubits}b}>")
    print(f"Iteraciones óptimas: {iteraciones}")

    mostrar_estado("Superposición uniforme", pasos[0].antes_oraculo, num_cubits)
    for paso in pasos:
        mostrar_estado(
            f"Iteración {paso.iteracion}: después del oráculo",
            paso.despues_oraculo,
            num_cubits,
        )
        mostrar_estado(
            f"Iteración {paso.iteracion}: después del difusor",
            paso.despues_difusor,
            num_cubits,
        )

    teorica = probabilidad_teorica(num_cubits, len(marcados), iteraciones)
    simulada = probabilidad_marcados(estado_final, marcados)
    print("\nRESULTADO")
    print(f"Probabilidad teórica: {teorica:.6f}")
    print(f"Probabilidad NumPy:   {simulada:.6f}")
    print(f"Diferencia:           {abs(teorica - simulada):.3e}")


if __name__ == "__main__":
    main()
