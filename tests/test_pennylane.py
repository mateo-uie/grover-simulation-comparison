"""Pruebas de la implementación de Grover con PennyLane."""

import sys
import unittest
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

from grover.modelo import probabilidad_teorica
from grover.numpy_sim import simular_grover
from grover.pennylane_sim import (
    circuito_difusor_puertas,
    circuito_oraculo_puertas,
    muestras,
    probabilidad_empirica,
    probabilidades_exactas,
    probabilidades_exactas_puertas,
    recursos_circuito,
)


class TestPennyLane(unittest.TestCase):
    def test_probabilidades_coinciden_con_numpy_y_teoria(self) -> None:
        casos = [(3, [5], 2), (4, [1, 7, 12], 1)]
        for num_cubits, marcados, iteraciones in casos:
            with self.subTest(num_cubits=num_cubits, marcados=marcados):
                estado_numpy, _ = simular_grover(num_cubits, marcados, iteraciones)
                probs_pennylane = probabilidades_exactas(
                    num_cubits, marcados, iteraciones
                )
                np.testing.assert_allclose(
                    probs_pennylane, np.abs(estado_numpy) ** 2, atol=1e-12
                )
                self.assertAlmostEqual(
                    float(np.sum(probs_pennylane[marcados])),
                    probabilidad_teorica(num_cubits, len(marcados), iteraciones),
                )

    def test_construccion_por_puertas_coincide_con_matricial(self) -> None:
        casos = [(1, [1], 0), (3, [5], 2), (4, [1, 7, 12], 1)]
        for num_cubits, marcados, iteraciones in casos:
            with self.subTest(num_cubits=num_cubits, marcados=marcados):
                matricial = probabilidades_exactas(
                    num_cubits, marcados, iteraciones
                )
                puertas = probabilidades_exactas_puertas(
                    num_cubits, marcados, iteraciones
                )
                np.testing.assert_allclose(puertas, matricial, atol=1e-12)

    def test_componentes_aislados_se_pueden_ejecutar(self) -> None:
        estado_oraculo = circuito_oraculo_puertas(3, [5])()
        estado_difusor = circuito_difusor_puertas(3)()
        self.assertEqual(estado_oraculo.shape, (8,))
        self.assertEqual(estado_difusor.shape, (8,))
        self.assertAlmostEqual(float(np.sum(np.abs(estado_oraculo) ** 2)), 1.0)
        self.assertAlmostEqual(float(np.sum(np.abs(estado_difusor) ** 2)), 1.0)

    def test_recursos_distinguen_las_construcciones(self) -> None:
        matricial = recursos_circuito(3, [5], 2, "matricial")
        puertas = recursos_circuito(3, [5], 2, "puertas")
        self.assertGreater(puertas["num_puertas"], matricial["num_puertas"])
        self.assertGreater(puertas["profundidad"], matricial["profundidad"])

    def test_orden_de_bits_wire_cero_es_mas_significativo(self) -> None:
        probs = probabilidades_exactas(3, [5], 2)
        self.assertEqual(int(np.argmax(probs)), 5)

    def test_muestras_son_reproducibles_y_validas(self) -> None:
        primera = muestras(3, [5], 2, shots=100, semilla=123)
        segunda = muestras(3, [5], 2, shots=100, semilla=123)
        np.testing.assert_array_equal(primera, segunda)
        self.assertEqual(primera.shape, (100,))
        self.assertTrue(np.all((primera >= 0) & (primera < 8)))

    def test_muestreo_se_aproxima_a_la_teoria(self) -> None:
        empirica = probabilidad_empirica(3, [5], 2, shots=5000, semilla=42)
        teorica = probabilidad_teorica(3, 1, 2)
        self.assertLess(abs(empirica - teorica), 0.02)


if __name__ == "__main__":
    unittest.main()
