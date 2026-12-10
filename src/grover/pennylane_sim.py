"""Implementación de Grover como circuito cuántico de PennyLane."""

from collections.abc import Callable

import numpy as np
import pennylane as qml

from .modelo import validar_problema
from .numpy_sim import matriz_oraculo


def _aplicar_circuito(
    num_cubits: int,
    marcados: tuple[int, ...],
    iteraciones: int,
) -> None:
    wires = list(range(num_cubits))
    for wire in wires:
        qml.Hadamard(wires=wire)

    oraculo = matriz_oraculo(num_cubits, marcados)
    fase_cero = np.eye(2**num_cubits, dtype=np.complex128)
    fase_cero[0, 0] = -1

    for _ in range(iteraciones):
        qml.QubitUnitary(oraculo, wires=wires)
        for wire in wires:
            qml.Hadamard(wires=wire)
        qml.QubitUnitary(fase_cero, wires=wires)
        for wire in wires:
            qml.Hadamard(wires=wire)


def _invertir_fase_unos(wires: list[int]) -> None:
    """Invierte la fase de |11...1> usando puertas controladas."""
    if len(wires) == 1:
        qml.PauliZ(wires=wires[0])
        return

    objetivo = wires[-1]
    qml.Hadamard(wires=objetivo)
    qml.MultiControlledX(wires=wires)
    qml.Hadamard(wires=objetivo)


def _oraculo_con_puertas(num_cubits: int, marcados: tuple[int, ...]) -> None:
    """Marca cada solución mediante X y una inversión de fase multicontrolada."""
    wires = list(range(num_cubits))
    for marcado in marcados:
        bits = format(marcado, f"0{num_cubits}b")
        wires_cero = [wire for wire, bit in zip(wires, bits) if bit == "0"]
        for wire in wires_cero:
            qml.PauliX(wires=wire)
        _invertir_fase_unos(wires)
        for wire in wires_cero:
            qml.PauliX(wires=wire)


def _difusor_con_puertas(num_cubits: int) -> None:
    """Construye el difusor con H, X y una inversión multicontrolada."""
    wires = list(range(num_cubits))
    for wire in wires:
        qml.Hadamard(wires=wire)
        qml.PauliX(wires=wire)
    _invertir_fase_unos(wires)
    for wire in wires:
        qml.PauliX(wires=wire)
        qml.Hadamard(wires=wire)


def _aplicar_circuito_con_puertas(
    num_cubits: int,
    marcados: tuple[int, ...],
    iteraciones: int,
) -> None:
    for wire in range(num_cubits):
        qml.Hadamard(wires=wire)
    for _ in range(iteraciones):
        _oraculo_con_puertas(num_cubits, marcados)
        _difusor_con_puertas(num_cubits)


def _validar_entrada(
    num_cubits: int,
    marcados: list[int] | tuple[int, ...],
    iteraciones: int,
) -> tuple[int, ...]:
    estados = validar_problema(num_cubits, marcados)
    if iteraciones < 0:
        raise ValueError("El número de iteraciones no puede ser negativo.")
    return estados


def circuito_probabilidades(
    num_cubits: int,
    marcados: list[int] | tuple[int, ...],
    iteraciones: int,
) -> Callable[[], np.ndarray]:
    """Construye un QNode sin shots que devuelve probabilidades exactas."""
    estados = _validar_entrada(num_cubits, marcados, iteraciones)
    dispositivo = qml.device("default.qubit", wires=num_cubits)

    @qml.qnode(dispositivo)
    def circuito() -> np.ndarray:
        _aplicar_circuito(num_cubits, estados, iteraciones)
        return qml.probs(wires=range(num_cubits))

    return circuito


def probabilidades_exactas(
    num_cubits: int,
    marcados: list[int] | tuple[int, ...],
    iteraciones: int,
) -> np.ndarray:
    """Ejecuta el circuito ideal y devuelve la distribución completa."""
    return np.asarray(
        circuito_probabilidades(num_cubits, marcados, iteraciones)(), dtype=float
    )


def circuito_probabilidades_puertas(
    num_cubits: int,
    marcados: list[int] | tuple[int, ...],
    iteraciones: int,
) -> Callable[[], np.ndarray]:
    """Construye un QNode de Grover formado por puertas explícitas."""
    estados = _validar_entrada(num_cubits, marcados, iteraciones)
    dispositivo = qml.device("default.qubit", wires=num_cubits)

    @qml.qnode(dispositivo)
    def circuito() -> np.ndarray:
        _aplicar_circuito_con_puertas(num_cubits, estados, iteraciones)
        return qml.probs(wires=range(num_cubits))

    return circuito


def circuito_oraculo_puertas(
    num_cubits: int,
    marcados: list[int] | tuple[int, ...],
) -> Callable[[], np.ndarray]:
    """Construye un QNode aislado para visualizar el oráculo por puertas."""
    estados = validar_problema(num_cubits, marcados)
    dispositivo = qml.device("default.qubit", wires=num_cubits)

    @qml.qnode(dispositivo)
    def circuito() -> np.ndarray:
        _oraculo_con_puertas(num_cubits, estados)
        return qml.state()

    return circuito


def circuito_difusor_puertas(num_cubits: int) -> Callable[[], np.ndarray]:
    """Construye un QNode aislado para visualizar el difusor por puertas."""
    if num_cubits < 1:
        raise ValueError("El número de cúbits debe ser al menos 1.")
    dispositivo = qml.device("default.qubit", wires=num_cubits)

    @qml.qnode(dispositivo)
    def circuito() -> np.ndarray:
        _difusor_con_puertas(num_cubits)
        return qml.state()

    return circuito


def probabilidades_exactas_puertas(
    num_cubits: int,
    marcados: list[int] | tuple[int, ...],
    iteraciones: int,
) -> np.ndarray:
    """Ejecuta la construcción por puertas y devuelve sus probabilidades."""
    return np.asarray(
        circuito_probabilidades_puertas(num_cubits, marcados, iteraciones)(),
        dtype=float,
    )


def recursos_circuito(
    num_cubits: int,
    marcados: list[int] | tuple[int, ...],
    iteraciones: int,
    construccion: str,
) -> dict[str, int]:
    """Obtiene puertas lógicas y profundidad de una construcción del circuito."""
    if construccion == "matricial":
        circuito = circuito_probabilidades(num_cubits, marcados, iteraciones)
    elif construccion == "puertas":
        circuito = circuito_probabilidades_puertas(num_cubits, marcados, iteraciones)
    else:
        raise ValueError("La construcción debe ser 'matricial' o 'puertas'.")

    recursos = qml.specs(circuito)()["resources"]
    return {
        "num_puertas": recursos.num_gates,
        "profundidad": recursos.depth,
        "puertas_un_cubit": recursos.gate_sizes.get(1, 0),
        "puertas_multicubit": sum(
            cantidad
            for tamano, cantidad in recursos.gate_sizes.items()
            if tamano > 1
        ),
    }


def muestras(
    num_cubits: int,
    marcados: list[int] | tuple[int, ...],
    iteraciones: int,
    shots: int,
    semilla: int = 42,
) -> np.ndarray:
    """Ejecuta el circuito con shots y devuelve los estados como enteros."""
    estados = _validar_entrada(num_cubits, marcados, iteraciones)
    if shots < 1:
        raise ValueError("El número de shots debe ser al menos 1.")

    dispositivo = qml.device("default.qubit", wires=num_cubits, seed=semilla)

    @qml.set_shots(shots)
    @qml.qnode(dispositivo)
    def circuito() -> np.ndarray:
        _aplicar_circuito(num_cubits, estados, iteraciones)
        return qml.sample(wires=range(num_cubits))

    bits = np.asarray(circuito(), dtype=int).reshape(shots, num_cubits)
    pesos = 2 ** np.arange(num_cubits - 1, -1, -1)
    return bits @ pesos


def probabilidad_empirica(
    num_cubits: int,
    marcados: list[int] | tuple[int, ...],
    iteraciones: int,
    shots: int,
    semilla: int = 42,
) -> float:
    """Calcula la frecuencia de soluciones observada con shots finitos."""
    estados = _validar_entrada(num_cubits, marcados, iteraciones)
    resultados = muestras(num_cubits, estados, iteraciones, shots, semilla)
    return float(np.mean(np.isin(resultados, estados)))


def dibujar_circuito(
    num_cubits: int,
    marcados: list[int] | tuple[int, ...],
    iteraciones: int,
) -> str:
    """Devuelve el diagrama textual del circuito exacto."""
    circuito = circuito_probabilidades(num_cubits, marcados, iteraciones)
    return qml.draw(circuito, show_matrices=False)()
