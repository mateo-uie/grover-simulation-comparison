#!/usr/bin/env python3
"""Genera las gráficas del proyecto a partir de los CSV experimentales."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RAIZ = Path(__file__).resolve().parents[1]
RESULTADOS = RAIZ / "resultados"
FIGURAS = RAIZ / "figuras"


def leer_csv(nombre: str) -> list[dict[str, str]]:
    ruta = RESULTADOS / nombre
    if not ruta.exists():
        raise FileNotFoundError(
            f"No existe {ruta}. Ejecuta primero scripts/ejecutar_experimentos.py."
        )
    with ruta.open(encoding="utf-8", newline="") as archivo:
        return list(csv.DictReader(archivo))


def preparar_figura() -> tuple[plt.Figure, plt.Axes]:
    FIGURAS.mkdir(exist_ok=True)
    return plt.subplots(figsize=(8, 5), constrained_layout=True)


def grafica_iteraciones() -> Path:
    filas = leer_csv("iteraciones.csv")
    x = [int(fila["iteraciones"]) for fila in filas]
    teorica = [float(fila["probabilidad_teorica"]) for fila in filas]
    numpy = [float(fila["probabilidad_numpy"]) for fila in filas]
    pennylane = [float(fila["probabilidad_pennylane"]) for fila in filas]

    figura, eje = preparar_figura()
    eje.plot(x, teorica, color="black", label="Modelo teórico")
    eje.scatter(x, numpy, marker="o", s=55, label="NumPy exacto")
    eje.scatter(x, pennylane, marker="x", s=65, label="PennyLane exacto")
    eje.set(title="Amplificación y sobre-rotación", xlabel="Iteraciones", ylabel="Probabilidad de éxito")
    eje.set_ylim(-0.02, 1.02)
    eje.grid(alpha=0.25)
    eje.legend()
    ruta = FIGURAS / "probabilidad_iteraciones.png"
    figura.savefig(ruta, dpi=180)
    plt.close(figura)
    return ruta


def grafica_shots() -> Path:
    filas = leer_csv("resumen_shots.csv")
    x = [int(fila["shots"]) for fila in filas]
    empiricas = [float(fila["desviacion_empirica"]) for fila in filas]
    teoricas = [float(fila["desviacion_teorica"]) for fila in filas]

    figura, eje = preparar_figura()
    eje.plot(x, empiricas, marker="o", label="Desviación observada (30 repeticiones)")
    eje.plot(x, teoricas, marker="s", linestyle="--", label="Desviación teórica")
    eje.set_xscale("log")
    eje.set_yscale("log")
    eje.set(title="Efecto del número de shots", xlabel="Shots", ylabel="Error / desviación")
    eje.grid(alpha=0.25, which="both")
    eje.legend()
    ruta = FIGURAS / "error_shots.png"
    figura.savefig(ruta, dpi=180)
    plt.close(figura)
    return ruta


def grafica_memoria() -> Path:
    filas = leer_csv("escalabilidad.csv")
    x = [int(fila["num_cubits"]) for fila in filas]
    vector = [float(fila["memoria_vector_bytes"]) / 1024**2 for fila in filas]
    matriz = [float(fila["memoria_matriz_bytes"]) / 1024**2 for fila in filas]

    figura, eje = preparar_figura()
    eje.plot(x, vector, marker="o", label="Vector de estado")
    eje.plot(x, matriz, marker="s", label="Matriz densa")
    eje.set_yscale("log")
    eje.set(title="Crecimiento teórico de memoria", xlabel="Número de cúbits", ylabel="Memoria (MiB)")
    eje.grid(alpha=0.25, which="both")
    eje.legend()
    ruta = FIGURAS / "memoria_cubits.png"
    figura.savefig(ruta, dpi=180)
    plt.close(figura)
    return ruta


def grafica_tiempos() -> Path:
    filas = leer_csv("escalabilidad.csv")
    x = [int(fila["num_cubits"]) for fila in filas]
    numpy = [float(fila["tiempo_numpy_s"]) for fila in filas]
    numpy_matricial = [
        float(fila["tiempo_numpy_matricial_s"]) for fila in filas
    ]
    pennylane = [float(fila["tiempo_pennylane_s"]) for fila in filas]

    figura, eje = preparar_figura()
    eje.plot(x, numpy, marker="o", label="NumPy vectorial")
    eje.plot(x, numpy_matricial, marker="^", label="NumPy matricial")
    eje.plot(x, pennylane, marker="s", label="PennyLane matricial")
    eje.set_yscale("log")
    eje.set(title="Tiempo local de simulación", xlabel="Número de cúbits", ylabel="Tiempo mediano (s)")
    eje.grid(alpha=0.25, which="both")
    eje.legend()
    ruta = FIGURAS / "tiempo_cubits.png"
    figura.savefig(ruta, dpi=180)
    plt.close(figura)
    return ruta


def grafica_multiples_soluciones() -> Path:
    filas = [
        fila
        for fila in leer_csv("multiples_soluciones.csv")
        if fila["familia"] == "variacion_m"
    ]
    grupos: dict[int, list[dict[str, str]]] = {}
    for fila in filas:
        grupos.setdefault(int(fila["num_soluciones"]), []).append(fila)

    figura, ejes = plt.subplots(
        1, 2, figsize=(12, 4.8), constrained_layout=True
    )
    for soluciones, datos in sorted(grupos.items()):
        datos.sort(key=lambda fila: int(fila["iteraciones"]))
        ejes[0].plot(
            [int(fila["iteraciones"]) for fila in datos],
            [float(fila["probabilidad_teorica"]) for fila in datos],
            marker="o",
            label=f"M={soluciones}",
        )
    soluciones = sorted(grupos)
    optimas = [int(grupos[m][0]["iteraciones_optimas"]) for m in soluciones]
    ejes[1].plot(soluciones, optimas, marker="s")
    ejes[1].set_xscale("log", base=2)

    ejes[0].set(
        title="Probabilidad según M e iteraciones",
        xlabel="Iteraciones",
        ylabel="Probabilidad de éxito",
        ylim=(-0.02, 1.02),
    )
    ejes[1].set(
        title="Iteraciones óptimas según M",
        xlabel="Número de soluciones M",
        ylabel="Iteraciones óptimas",
    )
    for eje in ejes:
        eje.grid(alpha=0.25)
    ejes[0].legend(ncol=2)
    ruta = FIGURAS / "multiples_soluciones.png"
    figura.savefig(ruta, dpi=180)
    plt.close(figura)
    return ruta


def grafica_recursos() -> Path:
    filas = leer_csv("recursos_circuito.csv")
    por_tipo: dict[str, list[dict[str, str]]] = {"matricial": [], "puertas": []}
    for fila in filas:
        por_tipo[fila["construccion"]].append(fila)

    figura, ejes = plt.subplots(
        1, 2, figsize=(11, 4.8), constrained_layout=True
    )
    estilos = {"matricial": "o", "puertas": "s"}
    nombres = {"matricial": "Unitarias matriciales", "puertas": "Puertas explícitas"}
    for construccion, datos in por_tipo.items():
        x = [int(fila["num_cubits"]) for fila in datos]
        ejes[0].plot(
            x,
            [int(fila["num_puertas"]) for fila in datos],
            marker=estilos[construccion],
            label=nombres[construccion],
        )
        ejes[1].plot(
            x,
            [int(fila["profundidad"]) for fila in datos],
            marker=estilos[construccion],
            label=nombres[construccion],
        )

    ejes[0].set(title="Puertas lógicas", xlabel="Número de cúbits", ylabel="Número de operaciones")
    ejes[1].set(title="Profundidad lógica", xlabel="Número de cúbits", ylabel="Capas del circuito")
    for eje in ejes:
        eje.grid(alpha=0.25)
        eje.legend()
    ruta = FIGURAS / "recursos_circuito.png"
    figura.savefig(ruta, dpi=180)
    plt.close(figura)
    return ruta


def main() -> None:
    print("GENERACIÓN DE GRÁFICAS")
    for generar in (
        grafica_iteraciones,
        grafica_shots,
        grafica_memoria,
        grafica_tiempos,
        grafica_multiples_soluciones,
        grafica_recursos,
    ):
        ruta = generar()
        print(f"- {ruta.relative_to(RAIZ)}")


if __name__ == "__main__":
    main()
