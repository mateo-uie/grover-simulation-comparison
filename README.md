# Análisis comparativo del algoritmo de Grover

Implementación y análisis de Grover mediante un modelo teórico, simulación exacta con NumPy, circuitos PennyLane y una referencia en PyQuil/QVM.

Incluye versiones vectoriales, matriciales y basadas en puertas, junto con experimentos sobre iteraciones, múltiples soluciones, *shots*, tiempo, memoria y recursos del circuito.

## Estructura

```text
src/grover/       Modelo matemático y simuladores
tests/            Pruebas automáticas
scripts/          Experimentos y generación de figuras
resultados/       Datos, resúmenes y metadatos
figuras/          Gráficas, circuitos y fuentes Mermaid
```

## Ejecución

Requiere Python 3.12 y las dependencias de `requirements.txt`.

```bash
source .venv/bin/activate
python3 -m unittest discover -s tests -v
python3 scripts/ejecutar_experimentos.py
python3 scripts/analizar_resultados.py
python3 scripts/generar_graficas.py
python3 scripts/generar_circuitos.py
```

Demostraciones:

```bash
python3 scripts/demostracion_numpy.py
python3 scripts/comparar_simuladores.py
```

La referencia PyQuil necesita QVM y quilc:

Inicia `quilc` y `qvm`:

```bash
docker run --rm -it -p 5555:5555 rigetti/quilc -P -S
docker run --rm -it -p 5000:5000 rigetti/qvm -S
```

Después, ejecuta la referencia:

```bash
python3 scripts/referencia_pyquil.py
```

Las simulaciones exactas deben coincidir salvo errores de coma flotante. Los resultados con *shots* presentan variación estadística, mientras que los tiempos corresponden a simulación clásica local.
