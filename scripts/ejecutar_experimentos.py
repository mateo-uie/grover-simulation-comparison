#!/usr/bin/env python3
"""Ejecuta los experimentos de Grover y guarda sus datos en CSV."""

import csv
import gc
import statistics
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
RESULTADOS = RAIZ / "resultados"

from grover.modelo import iteraciones_optimas, probabilidad_teorica
from grover.numpy_sim import (
    probabilidad_marcados,
    simular_grover,
    simular_grover_matricial,
)
from grover.pennylane_sim import (
    probabilidad_empirica,
    probabilidades_exactas,
    probabilidades_exactas_puertas,
    recursos_circuito,
)


def guardar_csv(nombre: str, campos: list[str], filas: list[dict[str, object]]) -> Path:
    """Guarda una tabla con cabecera y devuelve su ruta."""
    RESULTADOS.mkdir(exist_ok=True)
    ruta = RESULTADOS / nombre
    with ruta.open("w", encoding="utf-8", newline="") as archivo:
        escritor = csv.DictWriter(archivo, fieldnames=campos)
        escritor.writeheader()
        escritor.writerows(filas)
    return ruta


def experimento_iteraciones() -> Path:
    """Compara la probabilidad al aumentar el número de iteraciones."""
    num_cubits = 3
    marcados = [5]
    filas = []
    for iteraciones in range(7):
        estado, _ = simular_grover(num_cubits, marcados, iteraciones)
        probs_pl = probabilidades_exactas(num_cubits, marcados, iteraciones)
        filas.append(
            {
                "num_cubits": num_cubits,
                "num_soluciones": len(marcados),
                "iteraciones": iteraciones,
                "probabilidad_teorica": probabilidad_teorica(
                    num_cubits, len(marcados), iteraciones
                ),
                "probabilidad_numpy": probabilidad_marcados(estado, marcados),
                "probabilidad_pennylane": float(np.sum(probs_pl[marcados])),
            }
        )
    return guardar_csv(
        "iteraciones.csv",
        [
            "num_cubits",
            "num_soluciones",
            "iteraciones",
            "probabilidad_teorica",
            "probabilidad_numpy",
            "probabilidad_pennylane",
        ],
        filas,
    )


def experimento_shots() -> Path:
    """Repite el muestreo para medir su variabilidad estadística."""
    num_cubits = 3
    marcados = [5]
    iteraciones = iteraciones_optimas(num_cubits, len(marcados))
    teorica = probabilidad_teorica(num_cubits, len(marcados), iteraciones)
    filas = []

    for shots in (100, 500, 1000, 5000):
        for repeticion in range(30):
            empirica = probabilidad_empirica(
                num_cubits,
                marcados,
                iteraciones,
                shots,
                semilla=10_000 + repeticion,
            )
            filas.append(
                {
                    "num_cubits": num_cubits,
                    "iteraciones": iteraciones,
                    "shots": shots,
                    "repeticion": repeticion + 1,
                    "probabilidad_teorica": teorica,
                    "probabilidad_empirica": empirica,
                    "error_absoluto": abs(empirica - teorica),
                    "desviacion_teorica": np.sqrt(teorica * (1 - teorica) / shots),
                }
            )

    return guardar_csv(
        "shots.csv",
        [
            "num_cubits",
            "iteraciones",
            "shots",
            "repeticion",
            "probabilidad_teorica",
            "probabilidad_empirica",
            "error_absoluto",
            "desviacion_teorica",
        ],
        filas,
    )


def medir_tiempo(
    funcion, muestras: int = 7, duracion_minima: float = 0.05
) -> tuple[float, int]:
    """Mide una llamada con lotes suficientemente largos y devuelve su mediana."""
    ejecuciones = 1
    while True:
        inicio = perf_counter()
        for _ in range(ejecuciones):
            funcion()
        if perf_counter() - inicio >= duracion_minima:
            break
        ejecuciones *= 2

    tiempos = []
    for _ in range(muestras):
        gc.collect()
        inicio = perf_counter()
        for _ in range(ejecuciones):
            funcion()
        tiempos.append((perf_counter() - inicio) / ejecuciones)
    return statistics.median(tiempos), ejecuciones


def experimento_escalabilidad() -> Path:
    """Mide tiempos locales y calcula la memoria de vector y matriz."""
    filas = []
    for num_cubits in range(2, 9):
        marcados = [2**num_cubits - 1]
        iteraciones = iteraciones_optimas(num_cubits, 1)

        simular_grover(num_cubits, marcados, iteraciones)
        simular_grover_matricial(num_cubits, marcados, iteraciones)
        probabilidades_exactas(num_cubits, marcados, iteraciones)

        tiempo_numpy, lote_numpy = medir_tiempo(
            lambda: simular_grover(num_cubits, marcados, iteraciones)
        )
        tiempo_numpy_matricial, lote_numpy_matricial = medir_tiempo(
            lambda: simular_grover_matricial(
                num_cubits, marcados, iteraciones
            )
        )
        tiempo_pennylane, lote_pennylane = medir_tiempo(
            lambda: probabilidades_exactas(num_cubits, marcados, iteraciones)
        )
        filas.append(
            {
                "num_cubits": num_cubits,
                "dimension": 2**num_cubits,
                "iteraciones": iteraciones,
                "tiempo_numpy_s": tiempo_numpy,
                "tiempo_numpy_matricial_s": tiempo_numpy_matricial,
                "tiempo_pennylane_s": tiempo_pennylane,
                "lote_numpy": lote_numpy,
                "lote_numpy_matricial": lote_numpy_matricial,
                "lote_pennylane": lote_pennylane,
                "muestras_tiempo": 7,
                "memoria_vector_bytes": 16 * 2**num_cubits,
                "memoria_matriz_bytes": 16 * 4**num_cubits,
            }
        )

    return guardar_csv(
        "escalabilidad.csv",
        [
            "num_cubits",
            "dimension",
            "iteraciones",
            "tiempo_numpy_s",
            "tiempo_numpy_matricial_s",
            "tiempo_pennylane_s",
            "lote_numpy",
            "lote_numpy_matricial",
            "lote_pennylane",
            "muestras_tiempo",
            "memoria_vector_bytes",
            "memoria_matriz_bytes",
        ],
        filas,
    )


def evaluar_caso(
    num_cubits: int,
    marcados: list[int],
    iteraciones: int,
    familia: str,
    configuracion: str,
) -> dict[str, object]:
    """Evalúa un caso con las cuatro implementaciones exactas."""
    estado_vectorial, _ = simular_grover(num_cubits, marcados, iteraciones)
    estado_matricial = simular_grover_matricial(
        num_cubits, marcados, iteraciones
    )
    probs_pl_matriz = probabilidades_exactas(
        num_cubits, marcados, iteraciones
    )
    probs_pl_puertas = probabilidades_exactas_puertas(
        num_cubits, marcados, iteraciones
    )
    probs_vectorial = np.abs(estado_vectorial) ** 2
    probs_matricial = np.abs(estado_matricial) ** 2
    teorica = probabilidad_teorica(num_cubits, len(marcados), iteraciones)

    return {
        "familia": familia,
        "configuracion": configuracion,
        "num_cubits": num_cubits,
        "dimension": 2**num_cubits,
        "num_soluciones": len(marcados),
        "marcados": " ".join(str(valor) for valor in marcados),
        "iteraciones": iteraciones,
        "iteraciones_optimas": iteraciones_optimas(num_cubits, len(marcados)),
        "probabilidad_teorica": teorica,
        "probabilidad_numpy_vectorial": float(np.sum(probs_vectorial[marcados])),
        "probabilidad_numpy_matricial": float(np.sum(probs_matricial[marcados])),
        "probabilidad_pennylane_matricial": float(
            np.sum(probs_pl_matriz[marcados])
        ),
        "probabilidad_pennylane_puertas": float(
            np.sum(probs_pl_puertas[marcados])
        ),
        "error_max_distribucion": float(
            max(
                np.max(np.abs(probs_vectorial - probs_matricial)),
                np.max(np.abs(probs_vectorial - probs_pl_matriz)),
                np.max(np.abs(probs_vectorial - probs_pl_puertas)),
            )
        ),
    }


def experimento_multiples_soluciones() -> Path:
    """Estudia el efecto de M y de la posición de las soluciones."""
    num_cubits = 6
    dimension = 2**num_cubits
    filas = []

    for num_soluciones in (1, 2, 4, 8, 16, 32):
        paso = dimension // num_soluciones
        marcados = list(range(0, dimension, paso))[:num_soluciones]
        optima = iteraciones_optimas(num_cubits, num_soluciones)
        limite = max(4, 2 * optima + 2)
        for iteraciones in range(limite + 1):
            filas.append(
                evaluar_caso(
                    num_cubits,
                    marcados,
                    iteraciones,
                    "variacion_m",
                    f"M={num_soluciones}",
                )
            )

    configuraciones = {
        "consecutivas": [0, 1, 2, 3],
        "extremos": [0, 1, 62, 63],
        "distribuidas": [3, 19, 35, 51],
    }
    optima = iteraciones_optimas(num_cubits, 4)
    for nombre, marcados in configuraciones.items():
        filas.append(
            evaluar_caso(
                num_cubits, marcados, optima, "posicion", nombre
            )
        )

    campos = list(filas[0])
    return guardar_csv("multiples_soluciones.csv", campos, filas)


def experimento_recursos() -> Path:
    """Compara puertas lógicas y profundidad de las dos construcciones."""
    filas = []
    for num_cubits in range(2, 9):
        marcados = [2**num_cubits - 1]
        iteraciones = iteraciones_optimas(num_cubits, 1)
        for construccion in ("matricial", "puertas"):
            recursos = recursos_circuito(
                num_cubits, marcados, iteraciones, construccion
            )
            filas.append(
                {
                    "num_cubits": num_cubits,
                    "iteraciones": iteraciones,
                    "construccion": construccion,
                    **recursos,
                }
            )

    return guardar_csv(
        "recursos_circuito.csv",
        [
            "num_cubits",
            "iteraciones",
            "construccion",
            "num_puertas",
            "profundidad",
            "puertas_un_cubit",
            "puertas_multicubit",
        ],
        filas,
    )


def main() -> None:
    print("EJECUCIÓN DE EXPERIMENTOS")
    for descripcion, experimento in (
        ("iteraciones y sobre-rotación", experimento_iteraciones),
        ("variación por shots", experimento_shots),
        ("múltiples soluciones y posiciones", experimento_multiples_soluciones),
        ("tiempo y memoria", experimento_escalabilidad),
        ("puertas y profundidad", experimento_recursos),
    ):
        print(f"- Ejecutando {descripcion}...")
        ruta = experimento()
        print(f"  Datos guardados en {ruta.relative_to(RAIZ)}")


if __name__ == "__main__":
    main()
