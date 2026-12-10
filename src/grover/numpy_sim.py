"""Simulación exacta de Grover mediante vectores y matrices de NumPy."""

from dataclasses import dataclass

import numpy as np

from .modelo import validar_problema


@dataclass(frozen=True)
class PasoGrover:
    """Estado del sistema antes y después de una iteración de Grover."""

    iteracion: int
    antes_oraculo: np.ndarray
    despues_oraculo: np.ndarray
    despues_difusor: np.ndarray


def estado_uniforme(num_cubits: int) -> np.ndarray:
    """Crea la superposición uniforme de n cúbits."""
    if num_cubits < 1:
        raise ValueError("El número de cúbits debe ser al menos 1.")
    dimension = 2**num_cubits
    return np.full(dimension, 1 / np.sqrt(dimension), dtype=np.complex128)


def aplicar_oraculo(estado: np.ndarray, marcados: tuple[int, ...] | list[int]) -> np.ndarray:
    """Invierte la fase de los estados marcados sin modificar la entrada."""
    resultado = np.array(estado, dtype=np.complex128, copy=True)
    resultado[list(marcados)] *= -1
    return resultado


def aplicar_difusor(estado: np.ndarray) -> np.ndarray:
    """Aplica la inversión de amplitudes respecto de su media."""
    amplitud_media = np.mean(estado)
    return 2 * amplitud_media - estado


def matriz_oraculo(num_cubits: int, marcados: list[int] | tuple[int, ...]) -> np.ndarray:
    """Construye la matriz diagonal del oráculo para ejemplos pequeños."""
    estados = validar_problema(num_cubits, marcados)
    diagonal = np.ones(2**num_cubits, dtype=np.complex128)
    diagonal[list(estados)] = -1
    return np.diag(diagonal)


def matriz_difusor(num_cubits: int) -> np.ndarray:
    """Construye la matriz 2|s><s|-I del difusor."""
    uniforme = estado_uniforme(num_cubits)
    dimension = uniforme.size
    return 2 * np.outer(uniforme, uniforme.conj()) - np.eye(dimension, dtype=np.complex128)


def probabilidad_marcados(estado: np.ndarray, marcados: list[int] | tuple[int, ...]) -> float:
    """Suma las probabilidades de todos los estados marcados."""
    return float(np.sum(np.abs(estado[list(marcados)]) ** 2))


def simular_grover_matricial(
    num_cubits: int,
    marcados: list[int] | tuple[int, ...],
    iteraciones: int,
) -> np.ndarray:
    """Ejecuta Grover construyendo explícitamente las matrices densas."""
    estados_marcados = validar_problema(num_cubits, marcados)
    if iteraciones < 0:
        raise ValueError("El número de iteraciones no puede ser negativo.")

    estado = estado_uniforme(num_cubits)
    iteracion_grover = matriz_difusor(num_cubits) @ matriz_oraculo(
        num_cubits, estados_marcados
    )
    for _ in range(iteraciones):
        estado = iteracion_grover @ estado
    return estado


def simular_grover(
    num_cubits: int,
    marcados: list[int] | tuple[int, ...],
    iteraciones: int,
    guardar_pasos: bool = False,
) -> tuple[np.ndarray, list[PasoGrover]]:
    """Ejecuta Grover de forma vectorial y devuelve el estado final."""
    estados_marcados = validar_problema(num_cubits, marcados)
    if iteraciones < 0:
        raise ValueError("El número de iteraciones no puede ser negativo.")

    estado = estado_uniforme(num_cubits)
    pasos: list[PasoGrover] = []

    for numero in range(1, iteraciones + 1):
        antes = estado.copy()
        despues_oraculo = aplicar_oraculo(antes, estados_marcados)
        estado = aplicar_difusor(despues_oraculo)
        if guardar_pasos:
            pasos.append(PasoGrover(numero, antes, despues_oraculo, estado.copy()))

    return estado, pasos
