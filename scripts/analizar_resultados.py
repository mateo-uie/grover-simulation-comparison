#!/usr/bin/env python3
"""Resume estadísticamente los CSV sin volver a ejecutar simulaciones."""

import csv
import json
import math
import os
import platform
import statistics
import sys
from collections import defaultdict
from importlib.metadata import version
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
RESULTADOS = RAIZ / "resultados"


def leer_csv(nombre: str) -> list[dict[str, str]]:
    with (RESULTADOS / nombre).open(encoding="utf-8", newline="") as archivo:
        return list(csv.DictReader(archivo))


def escribir_csv(
    nombre: str, campos: list[str], filas: list[dict[str, object]]
) -> Path:
    ruta = RESULTADOS / nombre
    with ruta.open("w", encoding="utf-8", newline="") as archivo:
        escritor = csv.DictWriter(archivo, fieldnames=campos)
        escritor.writeheader()
        escritor.writerows(filas)
    return ruta


def resumir_shots() -> tuple[Path, float]:
    """Calcula dispersión, IC del 95 % y cobertura por número de shots."""
    grupos: dict[int, list[dict[str, str]]] = defaultdict(list)
    for fila in leer_csv("shots.csv"):
        grupos[int(fila["shots"])].append(fila)

    resumen = []
    for shots, filas in sorted(grupos.items()):
        valores = [float(fila["probabilidad_empirica"]) for fila in filas]
        errores = [float(fila["error_absoluto"]) for fila in filas]
        teorica = float(filas[0]["probabilidad_teorica"])
        sigma_teorica = float(filas[0]["desviacion_teorica"])
        media = statistics.mean(valores)
        desviacion = statistics.stdev(valores)
        error_estandar_media = desviacion / math.sqrt(len(valores))
        margen_ic = 1.96 * error_estandar_media
        cobertura = statistics.mean(
            abs(valor - teorica) <= 1.96 * sigma_teorica for valor in valores
        )
        resumen.append(
            {
                "shots": shots,
                "repeticiones": len(valores),
                "probabilidad_teorica": teorica,
                "media_empirica": media,
                "desviacion_empirica": desviacion,
                "desviacion_teorica": sigma_teorica,
                "error_absoluto_medio": statistics.mean(errores),
                "ic95_media_inferior": media - margen_ic,
                "ic95_media_superior": media + margen_ic,
                "cobertura_95": cobertura,
            }
        )

    x = np.log([fila["shots"] for fila in resumen])
    y = np.log([fila["desviacion_empirica"] for fila in resumen])
    pendiente = float(np.polyfit(x, y, 1)[0])
    ruta = escribir_csv("resumen_shots.csv", list(resumen[0]), resumen)
    return ruta, pendiente


def resumir_multiples_soluciones() -> Path:
    """Resume el óptimo teórico y el máximo observado para cada M."""
    grupos: dict[int, list[dict[str, str]]] = defaultdict(list)
    for fila in leer_csv("multiples_soluciones.csv"):
        if fila["familia"] == "variacion_m":
            grupos[int(fila["num_soluciones"])].append(fila)

    resumen = []
    for soluciones, filas in sorted(grupos.items()):
        mejor = max(filas, key=lambda fila: float(fila["probabilidad_teorica"]))
        optima = int(filas[0]["iteraciones_optimas"])
        fila_optima = next(
            fila for fila in filas if int(fila["iteraciones"]) == optima
        )
        resumen.append(
            {
                "num_cubits": int(filas[0]["num_cubits"]),
                "num_soluciones": soluciones,
                "iteraciones_optimas_formula": optima,
                "probabilidad_en_optimo": float(
                    fila_optima["probabilidad_teorica"]
                ),
                "mejor_iteracion_en_barrido": int(mejor["iteraciones"]),
                "probabilidad_maxima_en_barrido": float(
                    mejor["probabilidad_teorica"]
                ),
            }
        )
    return escribir_csv(
        "resumen_multiples_soluciones.csv", list(resumen[0]), resumen
    )


def resumir_validacion() -> tuple[Path, dict[str, float | int]]:
    """Extrae el peor error observado entre implementaciones exactas."""
    filas = leer_csv("multiples_soluciones.csv")
    errores_distribucion = [float(fila["error_max_distribucion"]) for fila in filas]
    columnas = [
        "probabilidad_numpy_vectorial",
        "probabilidad_numpy_matricial",
        "probabilidad_pennylane_matricial",
        "probabilidad_pennylane_puertas",
    ]
    error_teoria = max(
        abs(float(fila[columna]) - float(fila["probabilidad_teorica"]))
        for fila in filas
        for columna in columnas
    )
    posiciones = [fila for fila in filas if fila["familia"] == "posicion"]
    dispersion_posiciones = max(
        float(fila["probabilidad_numpy_vectorial"]) for fila in posiciones
    ) - min(float(fila["probabilidad_numpy_vectorial"]) for fila in posiciones)
    resumen = {
        "casos_exactos_evaluados": len(filas),
        "error_maximo_distribucion": max(errores_distribucion),
        "error_maximo_frente_teoria": error_teoria,
        "dispersion_por_posicion": dispersion_posiciones,
    }
    ruta = RESULTADOS / "resumen_validacion.json"
    ruta.write_text(json.dumps(resumen, indent=2), encoding="utf-8")
    return ruta, resumen


def modelo_procesador() -> str:
    """Obtiene el modelo de CPU disponible en Linux sin depender de comandos."""
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for linea in cpuinfo.read_text(encoding="utf-8").splitlines():
            if linea.lower().startswith("model name"):
                return linea.split(":", 1)[1].strip()
    return platform.processor() or "no informado"


def registrar_entorno(pendiente_shots: float) -> Path:
    """Registra el entorno que produjo la campaña definitiva."""
    memoria_total = None
    try:
        memoria_total = int(
            os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        )
    except (ValueError, OSError):
        pass

    datos = {
        "python": platform.python_version(),
        "sistema": platform.system(),
        "version_sistema": platform.release(),
        "arquitectura": platform.machine(),
        "procesador": modelo_procesador(),
        "memoria_fisica_bytes": memoria_total,
        "librerias": {
            nombre: version(nombre)
            for nombre in ("numpy", "pennylane", "pyquil", "matplotlib")
        },
        "protocolo": {
            "semillas_shots": "10000..10029",
            "repeticiones_por_shots": 30,
            "shots": [100, 500, 1000, 5000],
            "muestras_por_medicion_temporal": 7,
            "duracion_minima_lote_s": 0.05,
            "estadistico_temporal": "mediana por llamada",
            "simulacion": "ideal, CPU local, sin ruido físico",
        },
        "pendiente_log_desviacion_frente_shots": pendiente_shots,
        "pendiente_teorica_esperada": -0.5,
        "comando_reproduccion": [
            "python3 scripts/ejecutar_experimentos.py",
            "python3 scripts/analizar_resultados.py",
            "python3 scripts/generar_graficas.py",
            "python3 scripts/generar_circuitos.py",
        ],
    }
    ruta = RESULTADOS / "entorno_ejecucion.json"
    ruta.write_text(json.dumps(datos, indent=2, ensure_ascii=False), encoding="utf-8")
    return ruta


def main() -> None:
    ruta_shots, pendiente = resumir_shots()
    ruta_soluciones = resumir_multiples_soluciones()
    ruta_validacion, resumen = resumir_validacion()
    ruta_entorno = registrar_entorno(pendiente)
    print("ANÁLISIS DE RESULTADOS")
    print(f"- {ruta_shots.relative_to(RAIZ)}")
    print(f"- Pendiente shots observada: {pendiente:.4f} (teórica: -0.5)")
    print(f"- {ruta_soluciones.relative_to(RAIZ)}")
    print(f"- {ruta_validacion.relative_to(RAIZ)}")
    print(f"- Casos exactos: {resumen['casos_exactos_evaluados']}")
    print(f"- Error máximo entre distribuciones: {resumen['error_maximo_distribucion']:.3e}")
    print(f"- {ruta_entorno.relative_to(RAIZ)}")


if __name__ == "__main__":
    sys.exit(main())
