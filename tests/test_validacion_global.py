"""Validación cruzada amplia de propiedades e implementaciones de Grover."""

import sys
import unittest
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

from grover.modelo import iteraciones_optimas, probabilidad_teorica
from grover.numpy_sim import (
    matriz_difusor,
    matriz_oraculo,
    simular_grover,
    simular_grover_matricial,
)
from grover.pennylane_sim import (
    probabilidades_exactas,
    probabilidades_exactas_puertas,
)


class TestValidacionGlobal(unittest.TestCase):
    def test_oraculos_y_difusores_son_unitarios(self) -> None:
        for num_cubits in range(1, 7):
            dimension = 2**num_cubits
            marcados = [0, dimension - 1] if dimension > 2 else [1]
            identidad = np.eye(dimension)
            oraculo = matriz_oraculo(num_cubits, marcados)
            difusor = matriz_difusor(num_cubits)
            np.testing.assert_allclose(
                oraculo.conj().T @ oraculo, identidad, atol=1e-12
            )
            np.testing.assert_allclose(
                difusor.conj().T @ difusor, identidad, atol=1e-12
            )

    def test_bateria_de_distribuciones_exactas(self) -> None:
        casos = [
            (2, [0]),
            (3, [0, 7]),
            (4, [1, 6, 11]),
            (5, [0, 7, 18, 31]),
            (6, [3, 19, 35, 51]),
        ]
        for num_cubits, marcados in casos:
            iteraciones = iteraciones_optimas(num_cubits, len(marcados))
            with self.subTest(num_cubits=num_cubits, marcados=marcados):
                vectorial, _ = simular_grover(
                    num_cubits, marcados, iteraciones
                )
                matricial = simular_grover_matricial(
                    num_cubits, marcados, iteraciones
                )
                probs_referencia = np.abs(vectorial) ** 2
                probs_matricial = np.abs(matricial) ** 2
                probs_pl_matriz = probabilidades_exactas(
                    num_cubits, marcados, iteraciones
                )
                probs_pl_puertas = probabilidades_exactas_puertas(
                    num_cubits, marcados, iteraciones
                )

                for distribucion in (
                    probs_matricial,
                    probs_pl_matriz,
                    probs_pl_puertas,
                ):
                    np.testing.assert_allclose(
                        distribucion, probs_referencia, atol=1e-12
                    )
                self.assertAlmostEqual(float(np.sum(probs_referencia)), 1.0)
                self.assertAlmostEqual(
                    float(np.sum(probs_referencia[marcados])),
                    probabilidad_teorica(
                        num_cubits, len(marcados), iteraciones
                    ),
                )

    def test_posicion_de_soluciones_no_cambia_probabilidad_total(self) -> None:
        configuraciones = ([0, 1, 2, 3], [0, 1, 62, 63], [3, 19, 35, 51])
        iteraciones = iteraciones_optimas(6, 4)
        probabilidades = []
        for marcados in configuraciones:
            estado, _ = simular_grover(6, marcados, iteraciones)
            probabilidades.append(float(np.sum(np.abs(estado[list(marcados)]) ** 2)))
        np.testing.assert_allclose(probabilidades, probabilidades[0], atol=1e-12)


if __name__ == "__main__":
    unittest.main()
