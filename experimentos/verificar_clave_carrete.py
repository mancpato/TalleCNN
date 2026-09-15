"""
experimentos/verificar_clave_carrete.py — TalleCNN
Arnés desechable de D108: que cambiar la imagen activa del carrete mueva la
ClaveVisual, se publique una petición y el mapa de la celda cambie. Recorre el
canal real —motor arrancado, hilo visual vivo— sin ventana: no importa ui ni
dearpygui.

Invocación, desde la raíz y con el entorno tallecnn activado:
    PYTHONPATH=. python -u experimentos/verificar_clave_carrete.py [--mutante]

--mutante sustituye ClaveVisual por una que ignora imagen_idx, la clave de
tres campos de antes de D108. Con él, la comprobación del mapa TIENE que
fallar. Código de salida 0 si todo sale OK, 1 si algo falla.
"""

import sys
import time
from typing import NamedTuple

import numpy as np

import app
import visualizador
from app import motor

TOPE_S = 30.0
CELDA = 0
fallos = 0


def comprobar(nombre, ok, detalle=""):
    global fallos
    if not ok:
        fallos += 1
    print(f"{'OK   ' if ok else 'FALLO'} {nombre}"
          f"{'  — ' + detalle if detalle else ''}")


def esperar(condicion):
    """Llama a procesar_paquetes hasta que la condición se cumpla o se agote
    el tope. Devuelve (se cumplió, segundos esperados)."""
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < TOPE_S:
        app.procesar_paquetes()
        if condicion():
            return True, time.perf_counter() - t0
        time.sleep(0.02)
    return False, time.perf_counter() - t0


def ejercer():
    # 1–2. Primera petición y primer paquete, visto en motor.modelos.
    app.arrancar()
    app.sincronizar_peticion_visual()
    ok, dt = esperar(lambda: all(m["grad_cam_recibido"]
                                 for m in motor.modelos))
    comprobar("primer paquete aplicado en todos los modelos", ok,
              f"{dt:.2f} s")

    # 3. Copia del mapa de una celda.
    cam_antes = motor.modelos[CELDA]["grad_cam_actual"]
    comprobar(f"la celda {CELDA} trae mapa", cam_antes is not None)
    if cam_antes is None:
        return
    mapa_antes = cam_antes.cam.copy()

    # 4. Otro índice del carrete con imagen, buscado.
    idx_antes = motor.imagen_activa_idx
    candidatos = [i for i, im in enumerate(motor.imagenes_carrete)
                  if i != idx_antes and im is not None]
    if not candidatos:
        raise RuntimeError("el carrete no tiene otra imagen que no sea None")
    idx_nuevo = candidatos[0]

    superados_antes = app._paquetes_superados
    motor.imagen_activa_idx = idx_nuevo
    app.sincronizar_peticion_visual()

    # 5. Un paquete nuevo en la celda se reconoce por identidad: _aplicar_paquete
    #    escribe siempre el ResultadoGradCAM recién llegado.
    llego, dt = esperar(
        lambda: motor.modelos[CELDA]["grad_cam_actual"] is not cam_antes)
    cam_despues = motor.modelos[CELDA]["grad_cam_actual"]
    cambio = (llego and cam_despues is not None
              and not np.array_equal(cam_despues.cam, mapa_antes))
    comprobar(f"el mapa de la celda {CELDA} cambió al pasar del índice "
              f"{idx_antes} al {idx_nuevo}", cambio,
              f"paquete nuevo={llego} tras {dt:.2f} s")
    comprobar("el contador de paquetes superados no creció",
              app._paquetes_superados == superados_antes,
              f"{superados_antes} → {app._paquetes_superados}")


if "--mutante" in sys.argv[1:]:
    class _ClaveTresCampos(NamedTuple):
        token: int
        epoca: int
        modelo_seleccionado: int

    def _clave_mutante(token, epoca, modelo_seleccionado, imagen_idx):
        return _ClaveTresCampos(token, epoca, modelo_seleccionado)

    visualizador.ClaveVisual = _clave_mutante
    print("MUTANTE puesto: ClaveVisual ignora imagen_idx")

try:
    ejercer()
finally:
    app.cerrar()

sys.exit(1 if fallos else 0)
