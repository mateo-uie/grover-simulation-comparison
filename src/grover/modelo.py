"""Modelo matemático del algoritmo de Grover."""

from math import asin, pi, sin, sqrt


def validar_problema(num_cubits: int, marcados: list[int] | tuple[int, ...]) -> tuple[int, ...]:
    """Valida el espacio de búsqueda y devuelve los estados marcados ordenados."""
    if num_cubits < 1:
        raise ValueError("El número de cúbits debe ser al menos 1.")

    estados = tuple(sorted(marcados))
    if not estados:
        raise ValueError("Debe existir al menos un estado marcado.")
    if len(set(estados)) != len(estados):
        raise ValueError("Los estados marcados no pueden estar repetidos.")

    dimension = 2**num_cubits
    if len(estados) >= dimension:
        raise ValueError("Grover requiere menos soluciones que estados posibles.")
    if any(estado < 0 or estado >= dimension for estado in estados):
        raise ValueError(f"Los estados marcados deben estar entre 0 y {dimension - 1}.")

    return estados


def angulo_grover(num_cubits: int, num_soluciones: int) -> float:
    """Calcula el ángulo theta asociado a N=2^n y M soluciones."""
    dimension = 2**num_cubits
    if num_cubits < 1:
        raise ValueError("El número de cúbits debe ser al menos 1.")
    if not 1 <= num_soluciones < dimension:
        raise ValueError("El número de soluciones debe estar entre 1 y N-1.")
    return asin(sqrt(num_soluciones / dimension))


def iteraciones_optimas(num_cubits: int, num_soluciones: int) -> int:
    """Calcula el número entero de iteraciones recomendado por el modelo."""
    theta = angulo_grover(num_cubits, num_soluciones)
    return max(0, round(pi / (4 * theta) - 0.5))


def probabilidad_teorica(num_cubits: int, num_soluciones: int, iteraciones: int) -> float:
    """Calcula la probabilidad total teórica de medir una solución."""
    if iteraciones < 0:
        raise ValueError("El número de iteraciones no puede ser negativo.")
    theta = angulo_grover(num_cubits, num_soluciones)
    return sin((2 * iteraciones + 1) * theta) ** 2
