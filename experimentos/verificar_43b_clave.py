"""
experimentos/verificar_43b_clave.py — TalleCNN
Arnés de la CLAVE DEL CANAL VISUAL (D76): que la que se publica sea la misma
que la que se compara, y que sus tres campos discriminen. Re-ejecutable, por
consola, SIN Dear PyGui y SIN ventana.

Invocación, desde la RAÍZ del proyecto:
    PYTHONPATH=. python experimentos/verificar_43b_clave.py
o, con el entorno sin activar:
    PYTHONPATH=. conda run -n tallecnn python experimentos/verificar_43b_clave.py

Salida: código 0 si TODAS las verificaciones pasan, 1 en cualquier otro caso.

ESTE ES EL ARNÉS QUE FALTABA, y su ausencia dejó vivir un fallo dos corridas.
D75 amplió la clave de petición de dos campos a tres. Pero la clave se
construía en DOS SITIOS: uno la publicaba en `sincronizar_peticion_visual` y
otro la RECONSTRUÍA al comparar, en `procesar_paquetes`, formando
`(token, paquete.epoca)`. Solo se cambió el primero. Una tupla de dos nunca es
igual a una de tres, así que NINGÚN paquete pudo volver a aplicarse: las celdas
se quedaron negras para siempre porque `grad_cam_recibido` jamás pasó a True.
No lanzó, no avisó, y el único rastro era `_paquetes_superados`, que solo se
imprime al cerrar la aplicación.

D76 lo arregla por construcción —la clave viaja como dato y ya no hay dos
sitios que sincronizar—, y esto lo verifica.

ENTRADAS SINTÉTICAS: el motor se monta a mano. No se carga ningún dataset, no
se genera enjambre real y no se entrena.

⚠️ LO QUE ESTE ARNÉS NO CUBRE: la travesía por el HILO VISUAL. La clave sale
por `cola_peticiones` y vuelve por `cola_paquetes`, y aquí los paquetes se
inyectan a mano en la cola de vuelta en vez de hacerlos pasar por el hilo real.
Se dejó fuera a propósito: levantar y parar un hilo dentro del arnés es la
parte más cara de escribir y la que menos aporta, porque el reenvío del hilo es
UNA línea que no interpreta nada —`cola_paquetes.put((clave, paquete))`— y un
grep sobre visualizador.py confirma que el token nunca se compara, ordena ni
opera. NO DAR POR PROBADO ese tramo: si algún día el hilo empieza a tocar la
clave, este arnés no se enterará.

Ningún veredicto está cableado a True. Los valores esperados son ABSOLUTOS.
"""

import queue

import numpy as np
import torch

import config
import estados
import gradcam
import visualizador
import app
from app import motor


LADO = 8
VEREDICTOS = {}


def anotar(clave, ok, detalle=""):
    """Registra el veredicto de una verificación para el resumen final."""
    VEREDICTOS[clave] = (bool(ok), detalle)
    print(f"  → {clave}: {'PASA' if ok else 'FALLA'}"
          f"{'  ' + detalle if detalle else ''}")


def modelo_falso(i):
    return {
        "id": i, "etiqueta": f"m{i}", "color": (0, 0, 0, 255),
        "arquitectura": {}, "snapshots": {0: {}},
        "grad_cam_actual": None, "grad_cam_epoca": 0,
        "grad_cam_recibido": False,
        "feature_maps": None, "feature_maps_epoca": 0,
    }


def montar_motor(n=3, epoca=0, token=1, seleccionado=0):
    """Estado sintético conocido. No toca disco ni hilos."""
    estados.app.dataset = "Fashion-MNIST"
    estados.app.epoca = epoca
    # D114 — la clave lee la época INSPECCIONADA, no la global; en IDLE nadie
    # las iguala, así que el arnés fija las dos.
    motor.epoca_inspeccionada = epoca
    estados.app.token_visual = token
    motor.modulo_activo = "kernel"
    motor.modelos = [modelo_falso(i) for i in range(n)]
    motor.imagenes_carrete = [torch.zeros(1, LADO, LADO) for _ in range(4)]
    motor.etiquetas_carrete = list(range(4))
    motor.imagen_activa_idx = 0
    motor.modelo_seleccionado = seleccionado
    motor.mu, motor.sigma = (0.5,), (0.25,)
    app._ultima_clave_visual = None
    app._ultima_epoca_efectiva = {i: epoca for i in range(n)}
    app._paquetes_superados = 0
    _vaciar(visualizador.cola_peticiones)
    _vaciar(visualizador.cola_paquetes)


def _vaciar(cola):
    while True:
        try:
            cola.get_nowait()
        except queue.Empty:
            return


def paquete_falso(epoca, n=3):
    """PaqueteVisual con mapa real en todas las celdas."""
    cam = gradcam.ResultadoGradCAM(
        cam=np.full((LADO, LADO), 0.5, dtype=np.float32),
        clase_predicha=0, prob=0.9, cam_max_bruto=1.0e-2, degenerada=False)
    return visualizador.PaqueteVisual(
        epoca=epoca, imagen_idx=0, clase_objetivo=0, modelo_seleccionado=0,
        resultados=tuple(
            visualizador.ResultadoModelo(id=i, cam=cam, feature_maps=None,
                                         error=None)
            for i in range(n)))


print("=" * 78)
print("verificar_43b_clave — la ClaveVisual del canal (D76)")
print("entradas SINTÉTICAS: sin dataset, sin enjambre real y sin hilo visual")
print("=" * 78)


# ── V1 IDA Y VUELTA ─────────────────────────────────────────────────────────
print()
print("V1 IDA Y VUELTA — la clave publicada es la que se guarda para comparar")
print("  Es LA propiedad que el fallo violaba: se publicaba una cosa y se")
print("  comparaba contra otra, y nada lo delataba.")

montar_motor(epoca=4, token=7, seleccionado=2)
app.sincronizar_peticion_visual()

publicada, _peticion = visualizador.cola_peticiones.get_nowait()
guardada = app._ultima_clave_visual

ok_tipo = isinstance(publicada, visualizador.ClaveVisual)
ok_igual = (publicada == guardada)
esperada = visualizador.ClaveVisual(token=7, epoca=4, modelo_seleccionado=2,
                                    imagen_idx=0)
ok_valores = (publicada == esperada)
print(f"  publicada en cola_peticiones = {publicada}")
print(f"  guardada  en _ultima_clave  = {guardada}")
print(f"  esperada (a mano)           = {esperada}")
print(f"  tipo ClaveVisual: {ok_tipo}   ¿publicada == guardada? {ok_igual}")
anotar("V1 ida y vuelta: se publica exactamente la clave que se compara",
       ok_tipo and ok_igual and ok_valores)


# ── V2 SE APLICA LO VIGENTE ─────────────────────────────────────────────────
print()
print("V2 VIGENTE — un paquete con la clave vigente SE APLICA")

montar_motor(epoca=4, token=7, seleccionado=2)
app.sincronizar_peticion_visual()
vigente = app._ultima_clave_visual
antes = [m["grad_cam_recibido"] for m in motor.modelos]
sup_antes = app._paquetes_superados

visualizador.cola_paquetes.put((vigente, paquete_falso(4)))
app.procesar_paquetes()

despues = [m["grad_cam_recibido"] for m in motor.modelos]
sup_despues = app._paquetes_superados
ok_v2 = (antes == [False] * 3 and despues == [True] * 3
         and sup_despues == sup_antes)
print(f"  clave vigente = {vigente}")
print(f"  grad_cam_recibido: {antes} → {despues}   (esperado todo False → "
      f"todo True)")
print(f"  paquetes superados: {sup_antes} → {sup_despues}   (esperado que NO "
      f"suba)")
anotar("V2 vigente: se aplica y el contador de superados no sube", ok_v2)


# ── V3 SE DESCARTA LO CADUCADO, CAMPO A CAMPO ───────────────────────────────
print()
print("V3 CADUCADO — un campo distinto basta para descartar, LOS TRES")
print("  Se prueba cada campo POR SEPARADO a propósito: un campo que no")
print("  discriminara pasaría desapercibido si solo se cambiara el token.")

montar_motor(epoca=4, token=7, seleccionado=2)
app.sincronizar_peticion_visual()
vigente = app._ultima_clave_visual
sup_antes = app._paquetes_superados

caducadas = {
    "token":               vigente._replace(token=vigente.token + 1),
    "epoca":               vigente._replace(epoca=vigente.epoca + 1),
    "modelo_seleccionado": vigente._replace(modelo_seleccionado=0),
}
for nombre, clave in caducadas.items():
    visualizador.cola_paquetes.put((clave, paquete_falso(clave.epoca)))
    print(f"  encolado con {nombre:20} distinto → {clave}")

app.procesar_paquetes()
despues = [m["grad_cam_recibido"] for m in motor.modelos]
sup_despues = app._paquetes_superados
subida = sup_despues - sup_antes
ok_v3 = (subida == 3 and despues == [False] * 3)
print(f"  paquetes superados: {sup_antes} → {sup_despues}   subida={subida}  "
      f"(esperado 3)")
print(f"  grad_cam_recibido: {despues}   (esperado todo False: ninguno se "
      f"aplicó)")
anotar("V3 caducado: los tres campos discriminan, tres descartes", ok_v3,
       f"subida={subida}")


# ── V4 EL CAMPO DE D75 DISCRIMINA ───────────────────────────────────────────
print()
print("V4 D75 — dos claves que difieren SOLO en el modelo seleccionado")
print("  Sin esta, quitar ese campo pasaría V1, V2 y V3: el token y la época")
print("  seguirían separando lo vigente de lo caducado.")

montar_motor(epoca=4, token=7, seleccionado=2)
app.sincronizar_peticion_visual()
vigente = app._ultima_clave_visual
otra = vigente._replace(modelo_seleccionado=0)

ok_distintas = (vigente != otra)
mismo_token = (vigente.token == otra.token)
misma_epoca = (vigente.epoca == otra.epoca)
print(f"  vigente = {vigente}")
print(f"  otra    = {otra}")
print(f"  ¿distintas? {ok_distintas}   (con el MISMO token: {mismo_token}, "
      f"la MISMA época: {misma_epoca})")

# LAS DOS CARAS, y hace falta que sean dos. Comprobar SOLO que la clave vieja
# se descarta no demuestra nada: una comparación rota que descarte TODO también
# lo descartaría, y V4 pasaría por la razón equivocada — es el aprendizaje A2,
# "una prueba no vale si cae por un camino distinto del que dice ejercitar".
# Verificado: con el mutante de D76 puesto, esta segunda cara es la que cae.
sup_antes = app._paquetes_superados
visualizador.cola_paquetes.put((otra, paquete_falso(4)))
app.procesar_paquetes()
tras_vieja = [m["grad_cam_recibido"] for m in motor.modelos]
descartado = (app._paquetes_superados == sup_antes + 1
              and tras_vieja == [False] * 3)
print(f"  (1) paquete con la clave VIEJA: descartado={descartado}   "
      f"grad_cam_recibido={tras_vieja}")

sup_antes = app._paquetes_superados
visualizador.cola_paquetes.put((vigente, paquete_falso(4)))
app.procesar_paquetes()
tras_vigente = [m["grad_cam_recibido"] for m in motor.modelos]
aplicado = (app._paquetes_superados == sup_antes
            and tras_vigente == [True] * 3)
print(f"  (2) paquete con la clave VIGENTE, que solo difiere en ese campo: "
      f"aplicado={aplicado}   grad_cam_recibido={tras_vigente}")

anotar("V4 D75: el modelo seleccionado separa dos claves — la vieja se "
       "descarta Y la vigente se aplica",
       ok_distintas and mismo_token and misma_epoca and descartado
       and aplicado)


# ── Resumen ─────────────────────────────────────────────────────────────────
print()
print("=" * 78)
print("RESUMEN")
print("=" * 78)
for clave, (ok, detalle) in VEREDICTOS.items():
    print(f"  [{'PASA' if ok else 'FALLA':5}] {clave}"
          f"{'  — ' + detalle if detalle else ''}")

n_ok = sum(1 for ok, _ in VEREDICTOS.values() if ok)
total_ok = (n_ok == len(VEREDICTOS))
print()
print(f"  VEREDICTO GLOBAL: {'TODAS PASAN' if total_ok else 'HAY FALLOS'}"
      f"  ({n_ok}/{len(VEREDICTOS)} verificaciones)")
print("=" * 78)

raise SystemExit(0 if total_ok else 1)
