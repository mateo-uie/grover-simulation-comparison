#!/usr/bin/env python3
"""Ejemplo de referencia de Grover ejecutado en Rigetti QVM con PyQuil."""

import sys
from pathlib import Path

import numpy as np
from pyquil import Program, get_qc
from pyquil.gates import H, MEASURE
from pyquil.quil import DefGate

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

from grover.modelo import iteraciones_optimas, probabilidad_teorica
from grover.numpy_sim import matriz_difusor, matriz_oraculo


def construir_programa(
    num_cubits: int,
    marcados: list[int],
    iteraciones: int,
    shots: int,
) -> Program:
    """Construye un programa de Grover con puertas matriciales personalizadas."""
    definicion_oraculo = DefGate("ORACULO", matriz_oraculo(num_cubits, marcados))
    definicion_difusor = DefGate("DIFUSOR", matriz_difusor(num_cubits))
    oraculo = definicion_oraculo.get_constructor()
    difusor = definicion_difusor.get_constructor()
    cubits = list(range(num_cubits))

    programa = Program(definicion_oraculo, definicion_difusor)
    ro = programa.declare("ro", "BIT", num_cubits)

    for cubit in cubits:
        programa += H(cubit)
    for _ in range(iteraciones):
        programa += oraculo(*cubits)
        programa += difusor(*cubits)
    for cubit in cubits:
        programa += MEASURE(cubit, ro[cubit])

    return programa.wrap_in_numshots_loop(shots)


def bits_a_enteros(mediciones: np.ndarray) -> np.ndarray:
    """Convierte las columnas ro[0..n-1] a índices con ro[0] como bit principal."""
    num_cubits = mediciones.shape[1]
    pesos = 2 ** np.arange(num_cubits - 1, -1, -1)
    return np.asarray(mediciones, dtype=int) @ pesos


def ejecutar(
    num_cubits: int = 3,
    marcados: list[int] | None = None,
    shots: int = 1000,
) -> tuple[float, dict[int, int]]:
    """Ejecuta el caso en QVM y devuelve frecuencia de éxito y conteos."""
    if marcados is None:
        marcados = [5]
    iteraciones = iteraciones_optimas(num_cubits, len(marcados))
    programa = construir_programa(num_cubits, marcados, iteraciones, shots)

    qc = get_qc(f"{num_cubits}q-qvm")
    resultado = qc.run(programa).get_register_map().get("ro")
    if resultado is None:
        raise RuntimeError("QVM no devolvió el registro de medidas 'ro'.")

    indices = bits_a_enteros(resultado)
    valores, frecuencias = np.unique(indices, return_counts=True)
    conteos = {int(valor): int(frecuencia) for valor, frecuencia in zip(valores, frecuencias)}
    exitos = sum(conteos.get(estado, 0) for estado in marcados)
    return exitos / shots, conteos


def main() -> None:
    num_cubits = 3
    marcados = [5]
    shots = 1000
    iteraciones = iteraciones_optimas(num_cubits, len(marcados))

    print("REFERENCIA DE GROVER CON PYQUIL/QVM")
    print(f"Cúbits: {num_cubits}")
    print(f"Estado marcado: |{marcados[0]:0{num_cubits}b}>")
    print(f"Iteraciones: {iteraciones}")
    print(f"Shots: {shots}")

    empirica, conteos = ejecutar(num_cubits, marcados, shots)
    teorica = probabilidad_teorica(num_cubits, len(marcados), iteraciones)

    print("\nConteos:")
    for estado in range(2**num_cubits):
        print(f"|{estado:0{num_cubits}b}>: {conteos.get(estado, 0)}")
    print("\nRESULTADO")
    print(f"Probabilidad teórica: {teorica:.6f}")
    print(f"Frecuencia PyQuil:    {empirica:.6f}")
    print(f"Error absoluto:       {abs(empirica - teorica):.6f}")


if __name__ == "__main__":
    main()
