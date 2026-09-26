"""
requisitos.py — TalleCNN
Comprobación de arranque (D189). Antes de importar Dear PyGui y el resto de la
aplicación, mira que el intérprete es la versión de Python que el proyecto
espera (config.VERSION_PYTHON) y que se encuentran los módulos sin los que no
hay ventana (config.PAQUETES_VENTANA). Si falta algo, lo dice en la consola,
con el comando que lo instala, y termina.

SOLO BIBLIOTECA ESTÁNDAR, más config.py, que tampoco importa nada de fuera: su
import de torch está diferido dentro de detectar_dispositivo. Es lo que deja
ejecutarlo justo cuando lo comprobado puede faltar: si este archivo importara
torch, un torch ausente cerraría el programa con la traza de siempre antes de
llegar a decir nada.

Los módulos se BUSCAN con importlib.util.find_spec, sin importarlos: importar
torch cuesta más de un segundo, y aquí solo se quiere saber si está.

Aquí vive también detalle_en_una_linea, la línea "Detalle:" de los mensajes de
consola de D189, porque la usan main.py y app.py, y main.py la necesita antes
de importar app.
"""

import importlib.util
import sys

import config


def comprobar_ventana():
    """D189 — Comprueba la versión de Python y los módulos de la ventana. Si
    está todo, vuelve sin imprimir nada. Si falta algo, escribe una línea por
    cada falta y el comando que instala lo que falta, y termina con
    sys.exit(1).

    La llama main.main() lo primero, antes de importar nada de la aplicación.
    Nunca al importar main.py: los procesos de carga lo reimportan (D171,
    D186), y ahí no se comprueba nada."""
    faltas = []
    version = sys.version_info[:2]
    if version != config.VERSION_PYTHON:
        faltas.append(config.TEXTO_CONSOLA_VERSION_PYTHON.format(
            necesaria=".".join(str(v) for v in config.VERSION_PYTHON),
            actual=".".join(str(v) for v in version)))
    for modulo in config.PAQUETES_VENTANA:
        if importlib.util.find_spec(modulo) is None:
            faltas.append(config.TEXTO_CONSOLA_FALTA_PAQUETE_VENTANA.format(
                paquete=modulo, comando=config.COMANDO_ACTUALIZAR_ENTORNO))
    if not faltas:
        return
    print("\n\n".join(faltas))
    sys.exit(1)


def detalle_en_una_linea(excepcion) -> str:
    """D189 — El mensaje de una excepción en una sola línea, para la línea
    "Detalle:" de los mensajes de consola: los saltos de línea y los espacios
    repetidos se juntan en uno. Si la excepción no trae mensaje, su tipo, para
    que la línea nunca quede vacía."""
    return " ".join(str(excepcion).split()) or type(excepcion).__name__
