"""Pruebas locales de la referencia PyQuil que no requieren QVM."""

import importlib.util
import unittest
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
RUTA_SCRIPT = RAIZ / "scripts" / "referencia_pyquil.py"
ESPECIFICACION = importlib.util.spec_from_file_location("referencia_pyquil", RUTA_SCRIPT)
assert ESPECIFICACION is not None and ESPECIFICACION.loader is not None
referencia_pyquil = importlib.util.module_from_spec(ESPECIFICACION)
ESPECIFICACION.loader.exec_module(referencia_pyquil)


class TestReferenciaPyQuil(unittest.TestCase):
    def test_conversion_respeta_orden_de_bits(self) -> None:
        mediciones = np.array([[0, 0, 0], [1, 0, 1], [1, 1, 1]])
        np.testing.assert_array_equal(
            referencia_pyquil.bits_a_enteros(mediciones), np.array([0, 5, 7])
        )

    def test_programa_incluye_shots_y_medidas_finales(self) -> None:
        programa = referencia_pyquil.construir_programa(3, [5], 2, 100)
        texto = programa.out()
        self.assertIn("DEFGATE ORACULO", texto)
        self.assertIn("DEFGATE DIFUSOR", texto)
        self.assertEqual(texto.count("MEASURE"), 3)
        self.assertEqual(programa.num_shots, 100)


if __name__ == "__main__":
    unittest.main()
