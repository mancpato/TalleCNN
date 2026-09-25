"""
provocar_m5.py — TalleCNN
Lanzador de la aplicación real que provoca, sin cambiar su código, dos fallos
que la interfaz no permite, para verificar el Milestone 5 en pantalla:

- un modelo divergente, dándole Adam con lr=10 a un solo modelo del módulo
  Kernel;
- una falta de memoria real en la GPU en un solo modelo y en una época dada.

Uso, desde la raíz del proyecto:
    python experimentos/provocar_m5.py --divergente 5x7 --sin-memoria 1x1
Las etiquetas se escriben con x y el script las convierte a ×. Son las de
config.ETIQUETAS_KERNEL, y cada modelo se busca por su campo "variante" (D160),
que es el índice de su etiqueta en esa tabla, y solo cuando el módulo activo es
Kernel. Si la casilla del modelo está desmarcada en Panel 3 no se construye, y
el script lo dice con una línea: no es un error.

Mecanismo: antes de llamar a main.main(), reasigna enjambre.generar_enjambre y
enjambre.paso_modelo a funciones propias que llaman a las originales. Funciona
porque app.py llama a la primera a través del módulo (enjambre.generar_enjambre)
y avanzar_enjambre llama a la segunda como global del módulo, sin calificar, y
porque ningún módulo que cargue la aplicación hace "from enjambre import"
(benchmark.py lo hace, pero la aplicación no lo carga). El hilo visual no se ve
afectado: no importa enjambre y trabaja en CPU (D41(a)).

- La sustituta de generar_enjambre cambia el optimizador del modelo divergente
  y, en cada llamada, vuelve a buscar el modelo de la falta de memoria y guarda
  una referencia a su diccionario, o None si el módulo no es Kernel o el modelo
  no se construyó. Así ningún diccionario de un enjambre anterior puede
  coincidir, y la referencia vieja no retiene ese enjambre en memoria.
- La sustituta de paso_modelo, cuando le llega ese diccionario (por identidad)
  en la época pedida, pide en la GPU un tensor del doble de su memoria total.
  El error de falta de memoria es el del asignador de CUDA, no uno escrito a
  mano: la guarda de avanzar_enjambre busca el texto del mensaje real, y
  comprobar ese texto es parte de la prueba.

Lo que no cubre: una falta de memoria a media pasada, con el grafo del lote
construido. Eso lo cubrió el cierre del Milestone 3 con una arquitectura de
200 000 canales (PROGRESO.md, "Cierre de Milestone 3").

Todo lo que no es definición de funciones va bajo if __name__ == "__main__":
los cargadores usan forkserver (D171), que vuelve a importar el módulo principal
en su proceso servidor, y ahí no debe parchearse nada ni arrancar la ventana.
"""

import argparse
import sys
from pathlib import Path


# Valores por defecto de la prueba, no de la aplicación: por eso no van en
# config.py.
EPOCA_SIN_MEMORIA_DEFECTO = 3
LR_DIVERGENTE_DEFECTO = 10.0


def _leer_argumentos():
    """Lee la línea de órdenes y convierte las etiquetas de x a ×."""
    analizador = argparse.ArgumentParser(
        description="Lanza TalleCNN provocando un modelo divergente y una "
                    "falta de memoria en la GPU (Milestone 5).")
    analizador.add_argument(
        "--divergente", metavar="ETIQUETA",
        help="modelo del módulo Kernel que entrena con Adam a lr alta "
             "(p. ej. 5x7)")
    analizador.add_argument(
        "--sin-memoria", metavar="ETIQUETA",
        help="modelo del módulo Kernel que se queda sin memoria de GPU "
             "(p. ej. 1x1)")
    analizador.add_argument(
        "--epoca-sin-memoria", type=int, default=EPOCA_SIN_MEMORIA_DEFECTO,
        metavar="N",
        help=f"época en la que falta la memoria "
             f"(por defecto {EPOCA_SIN_MEMORIA_DEFECTO})")
    analizador.add_argument(
        "--lr-divergente", type=float, default=LR_DIVERGENTE_DEFECTO,
        metavar="LR",
        help=f"tasa de aprendizaje del divergente "
             f"(por defecto {LR_DIVERGENTE_DEFECTO})")
    args = analizador.parse_args()
    for campo in ("divergente", "sin_memoria"):
        valor = getattr(args, campo)
        if valor is not None:
            setattr(args, campo, valor.replace("x", "×"))
    return args


def _validar_argumentos(args):
    """Guardas de arranque que no necesitan torch."""
    if args.divergente is None and args.sin_memoria is None:
        raise RuntimeError(
            "provocar_m5: no se pidió nada. Hace falta --divergente, "
            "--sin-memoria o las dos.")
    for opcion, etiqueta in (("--divergente", args.divergente),
                             ("--sin-memoria", args.sin_memoria)):
        if etiqueta is not None and etiqueta not in config.ETIQUETAS_KERNEL:
            raise RuntimeError(
                f"provocar_m5: {opcion} {etiqueta!r} no es una etiqueta del "
                f"módulo Kernel. Opciones: {config.ETIQUETAS_KERNEL} "
                f"(escritas con x).")
    if args.divergente is not None and args.divergente == args.sin_memoria:
        raise RuntimeError(
            f"provocar_m5: --divergente y --sin-memoria piden el mismo modelo "
            f"({args.divergente!r}). Tienen que ser dos modelos distintos.")
    if args.sin_memoria is not None and args.epoca_sin_memoria < 1:
        raise RuntimeError(
            f"provocar_m5: --epoca-sin-memoria {args.epoca_sin_memoria} no "
            f"existe; las épocas empiezan en 1.")


def _buscar_por_variante(modelos, etiqueta):
    """El diccionario del modelo cuya variante es el índice de etiqueta en
    config.ETIQUETAS_KERNEL, o None si su casilla estaba desmarcada."""
    variante = config.ETIQUETAS_KERNEL.index(etiqueta)
    for modelo_dict in modelos:
        if modelo_dict["variante"] == variante:
            return modelo_dict
    return None


def generar_enjambre_provocado(modulo_activo, *args_pos, **args_nom):
    """Sustituta de enjambre.generar_enjambre. Llama a la original con los
    mismos argumentos y, solo en el módulo Kernel, cambia el optimizador del
    divergente y localiza el modelo de la falta de memoria."""
    global _objetivo_sin_memoria
    _objetivo_sin_memoria = None
    modelos = _generar_enjambre_original(modulo_activo, *args_pos, **args_nom)
    if modulo_activo != "kernel":
        return modelos

    if _args.divergente is not None:
        modelo_dict = _buscar_por_variante(modelos, _args.divergente)
        if modelo_dict is None:
            print(f"[provocar_m5] el modelo {_args.divergente} no se construyó "
                  f"(casilla desmarcada): no hay divergente.")
        else:
            red = modelo_dict["red"]
            modelo_dict["optimizador"] = optim.Adam(
                red.parameters(), lr=_args.lr_divergente,
                betas=enjambre.BETAS, eps=enjambre.EPS,
                weight_decay=enjambre.WEIGHT_DECAY)
            print(f"[provocar_m5] {modelo_dict['etiqueta']}: Adam con "
                  f"lr={_args.lr_divergente}")

    if _args.sin_memoria is not None:
        _objetivo_sin_memoria = _buscar_por_variante(modelos, _args.sin_memoria)
        if _objetivo_sin_memoria is None:
            print(f"[provocar_m5] el modelo {_args.sin_memoria} no se "
                  f"construyó (casilla desmarcada): no habrá falta de memoria.")

    return modelos


def paso_modelo_provocado(modelo_dict, *args_pos, **args_nom):
    """Sustituta de enjambre.paso_modelo. Al modelo de la falta de memoria, en
    la época pedida, le pide a CUDA el doble de la memoria de la tarjeta; el
    error del asignador sube sin tocar hasta avanzar_enjambre. En cualquier
    otro caso llama a la original con los mismos argumentos."""
    epoca = len(modelo_dict["historial"]) + 1
    if (modelo_dict is _objetivo_sin_memoria
            and epoca == _args.epoca_sin_memoria):
        dispositivo = next(modelo_dict["red"].parameters()).device
        total = torch.cuda.get_device_properties(dispositivo).total_memory
        print(f"[provocar_m5] {modelo_dict['etiqueta']}: época {epoca}, pido "
              f"{2 * total / 2**30:.1f} GiB en {dispositivo}")
        torch.empty(2 * total, dtype=torch.uint8, device=dispositivo)
    return _paso_modelo_original(modelo_dict, *args_pos, **args_nom)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

    _args = _leer_argumentos()

    import config
    _validar_argumentos(_args)

    if (_args.sin_memoria is not None
            and config.detectar_dispositivo() != "cuda"):
        raise RuntimeError(
            "provocar_m5: --sin-memoria necesita CUDA y el dispositivo "
            f"detectado es {config.detectar_dispositivo()!r}.")

    import torch
    import torch.optim as optim
    import enjambre

    for nombre in ("generar_enjambre", "paso_modelo"):
        if not hasattr(enjambre, nombre):
            raise RuntimeError(
                f"provocar_m5: enjambre no tiene {nombre}; el lanzador no "
                f"tiene qué sustituir.")

    _objetivo_sin_memoria = None
    _generar_enjambre_original = enjambre.generar_enjambre
    _paso_modelo_original = enjambre.paso_modelo
    enjambre.generar_enjambre = generar_enjambre_provocado
    enjambre.paso_modelo = paso_modelo_provocado

    import main
    main.main()
