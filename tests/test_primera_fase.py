"""Pruebas del modelo teórico y la simulación NumPy."""

import sys
import unittest
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

from grover.modelo import iteraciones_optimas, probabilidad_teorica, validar_problema
from grover.numpy_sim import (
    aplicar_difusor,
    aplicar_oraculo,
    estado_uniforme,
    matriz_difusor,
    matriz_oraculo,
    probabilidad_marcados,
    simular_grover,
    simular_grover_matricial,
)


class TestModelo(unittest.TestCase):
    def test_caso_referencia_tres_cubits(self) -> None:
        self.assertEqual(iteraciones_optimas(3, 1), 2)
        self.assertAlmostEqual(probabilidad_teorica(3, 1, 2), 0.9453125)

    def test_caso_referencia_cuatro_cubits_tres_soluciones(self) -> None:
        self.assertEqual(iteraciones_optimas(4, 3), 1)
        self.assertAlmostEqual(probabilidad_teorica(4, 3, 1), 0.94921875)

    def test_rechaza_estados_invalidos(self) -> None:
        with self.assertRaises(ValueError):
            validar_problema(3, [8])
        with self.assertRaises(ValueError):
            validar_problema(3, [2, 2])


class TestSimulacionNumPy(unittest.TestCase):
    def test_oraculo_cambia_solo_la_fase_marcada(self) -> None:
        inicial = estado_uniforme(3)
        resultado = aplicar_oraculo(inicial, [5])
        esperado = inicial.copy()
        esperado[5] *= -1
        np.testing.assert_allclose(resultado, esperado)
        np.testing.assert_allclose(np.abs(resultado) ** 2, np.abs(inicial) ** 2)

    def test_formas_vectorial_y_matricial_coinciden(self) -> None:
        inicial = estado_uniforme(3)
        marcados = [5]
        vectorial = aplicar_difusor(aplicar_oraculo(inicial, marcados))
        matricial = matriz_difusor(3) @ matriz_oraculo(3, marcados) @ inicial
        np.testing.assert_allclose(vectorial, matricial, atol=1e-12)

    def test_simulaciones_vectorial_y_matricial_coinciden(self) -> None:
        casos = [(3, [5], 2), (4, [1, 7, 12], 1)]
        for num_cubits, marcados, iteraciones in casos:
            with self.subTest(num_cubits=num_cubits, marcados=marcados):
                vectorial, _ = simular_grover(num_cubits, marcados, iteraciones)
                matricial = simular_grover_matricial(
                    num_cubits, marcados, iteraciones
                )
                np.testing.assert_allclose(vectorial, matricial, atol=1e-12)

    def test_simulacion_coincide_con_teoria(self) -> None:
        casos = [(3, [5], 2), (4, [1, 7, 12], 1)]
        for num_cubits, marcados, iteraciones in casos:
            with self.subTest(num_cubits=num_cubits, marcados=marcados):
                estado, _ = simular_grover(num_cubits, marcados, iteraciones)
                obtenida = probabilidad_marcados(estado, marcados)
                esperada = probabilidad_teorica(num_cubits, len(marcados), iteraciones)
                self.assertAlmostEqual(obtenida, esperada)
                self.assertAlmostEqual(float(np.sum(np.abs(estado) ** 2)), 1.0)


if __name__ == "__main__":
    unittest.main()
