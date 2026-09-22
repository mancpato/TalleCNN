"""
experimentos/verificar_43b_motor.py — TalleCNN
Arnés de verificación de lo que el motor expone a la rejilla (§4.3.b(4b)):
`app.fondo_carrete`, `app.firma_enjambre` y la marca `grad_cam_recibido` de
D74. Re-ejecutable, todo por consola, SIN Dear PyGui y SIN ventana.

Invocación, desde la RAÍZ del proyecto:
    PYTHONPATH=. python experimentos/verificar_43b_motor.py
o, con el entorno sin activar:
    PYTHONPATH=. conda run -n tallecnn python experimentos/verificar_43b_motor.py

Salida: código 0 si TODAS las verificaciones pasan, 1 en cualquier otro caso.

ENTRADAS SINTÉTICAS. Se monta `motor.modelos`, `motor.imagenes_carrete`,
`motor.mu` y `motor.sigma` A MANO: no se carga ningún dataset, no se genera
ningún enjambre real y no se entrena. Lo que se verifica es la lógica de tres
lecturas y una marca, y para eso un dataset real no aporta nada que un tensor
fabricado no aporte, mientras que sí añadiría minutos y una fuente de
variación ajena.

Los modelos sintéticos son diccionarios con SOLO las claves que estas tres
piezas tocan. No se llama a `enjambre._crear_modelo` porque instanciaría redes
de PyTorch que aquí no hacen falta — salvo en V6, que sí necesita comprobar
que la clave NACE en False, y ahí se lee el valor inicial del propio
`_crear_modelo` sin construir la red.

EL CONTROL NEGATIVO
===================
Mutar `app._aplicar_paquete` para que ponga `grad_cam_recibido` a True SOLO en
las celdas con mapa, dejando la fallida en False. Debe caer **V6**, y caer
**por la celda fallida**: la celda sana sigue marcándose bien, así que el
veredicto tiene que distinguir cuál de las dos falló. Es el error más fácil de
cometer al escribir esa línea —meterla dentro del `if` del mapa— y no se ve en
pantalla: una celda que falla se quedaría en negro para siempre, y el negro
significa "aún no ha llegado nada", que es la lectura CONTRARIA a la verdadera.

Ningún veredicto está cableado a True. Los valores esperados son ABSOLUTOS.
"""

import numpy as np
import torch

import config
import datos
import enjambre
import estados
import app
from app import motor


TOL = 1e-6
LADO = 8            # lado nativo de las imágenes sintéticas del carrete
N_CLASES = 4        # entradas del carrete sintético

VEREDICTOS = {}


def anotar(clave, ok, detalle=""):
    """Registra el veredicto de una verificación para el resumen final."""
    VEREDICTOS[clave] = (bool(ok), detalle)
    print(f"  → {clave}: {'PASA' if ok else 'FALLA'}"
          f"{'  ' + detalle if detalle else ''}")


def modelo_falso(id_modelo, variante=None):
    """Diccionario de modelo con SOLO las claves que estas piezas tocan. La
    variante (D160) vale lo mismo que el id salvo que se pase otra: solo V1 lo
    hace, para mover uno de los dos campos de la firma sin mover el otro."""
    return {
        "id": id_modelo,
        "variante": id_modelo if variante is None else variante,
        "etiqueta": f"falso {id_modelo}",
        "grad_cam_actual": None,
        "grad_cam_epoca": 0,
        "grad_cam_recibido": False,
        "feature_maps": None,
        "feature_maps_epoca": 0,
    }


def carrete_falso(lado=LADO, canales=1, semilla=0.0):
    """Carrete sintético de N_CLASES entradas, todas distintas entre sí.

    El valor de cada píxel depende de la clase, de la fila y de la columna de
    forma distinta, para que dos entradas del carrete no puedan confundirse y
    para que un intercambio de ejes se note.
    """
    carrete = []
    for c in range(N_CLASES):
        t = torch.zeros(canales, lado, lado, dtype=torch.float32)
        for ch in range(canales):
            for i in range(lado):
                for j in range(lado):
                    t[ch, i, j] = semilla + (c * 0.10 + ch * 0.03
                                             + i * 0.005 + j * 0.001)
        carrete.append(t)
    return carrete


def montar_motor(canales=1, lado=LADO, n_modelos=3, modulo="kernel",
                 dataset="Fashion-MNIST", semilla=0.0):
    """Deja el motor en un estado sintético conocido. No toca disco."""
    estados.app.dataset = dataset
    motor.modulo_activo = modulo
    motor.modelos = [modelo_falso(i) for i in range(n_modelos)]
    motor.imagenes_carrete = carrete_falso(lado, canales, semilla)
    motor.etiquetas_carrete = list(range(N_CLASES))
    motor.imagen_activa_idx = 0
    motor.mu = tuple([0.5] * canales)
    motor.sigma = tuple([0.25] * canales)
    # La caché de fondo es estado de módulo: se invalida a mano entre montajes
    # para que un caso no herede el fondo del anterior.
    app._fondo_cache_clave = None
    app._fondo_cache_valor = None


print("=" * 78)
print("verificar_43b_motor — app.fondo_carrete / firma_enjambre / D74")
print("entradas SINTÉTICAS: sin dataset, sin enjambre real y sin entrenar")
print("=" * 78)


# ── V1 FIRMA, SENSIBILIDAD ──────────────────────────────────────────────────
print()
print("V1 FIRMA — sensibilidad: estable sin cambios, distinta con cada campo")

montar_motor()
base = app.firma_enjambre()
otra_vez = app.firma_enjambre()
ok_estable = (base == otra_vez)
print(f"  base            = {base}")
print(f"  llamada repetida= {otra_vez}   ¿igual? {ok_estable}")

# D160 — CINCO campos, con la tupla de variantes AL FINAL. La posición importa:
# ui.py lee el lado nativo por posición (firma[3]).
esperada = ("kernel", 3, (0, 1, 2), LADO, (0, 1, 2))
ok_forma = (base == esperada)
print(f"  esperada        = {esperada}   ¿igual? {ok_forma}")

variantes = {}

montar_motor(modulo="pooling")
variantes["módulo"] = app.firma_enjambre()

montar_motor(n_modelos=6)
variantes["nº de modelos"] = app.firma_enjambre()

# Ids distintos con el MISMO recuento y las MISMAS variantes: aísla el campo de
# los ids del campo del número de modelos y del de las variantes, que si no
# cambiarían juntos y no se sabría cuál manda.
montar_motor()
motor.modelos = [modelo_falso(i, v) for i, v in zip((10, 11, 12), (0, 1, 2))]
variantes["ids"] = app.firma_enjambre()

montar_motor(canales=3, lado=12)
variantes["lado nativo"] = app.firma_enjambre()

# Mismos ids, mismo recuento y otras variantes: el caso que el quinto campo
# existe para separar (D160). En producción es Variantes en CPU al pasar de
# AE+BN a las tres palancas, con ids 0..3 antes y después; aquí los valores
# son sintéticos.
montar_motor()
motor.modelos = [modelo_falso(i, v) for i, v in zip(range(3), (0, 1, 3))]
variantes["variantes"] = app.firma_enjambre()

ok_v1 = ok_estable and ok_forma
vistas = [base]
for nombre, f in variantes.items():
    distinta_base = (f != base)
    distinta_resto = all(f != v for v in vistas)
    vistas.append(f)
    ok_v1 &= distinta_base and distinta_resto
    print(f"  cambia {nombre:14} → {f}"
          f"{'' if distinta_base and distinta_resto else '   ← NO se separa'}")
anotar("V1 firma: cinco campos con las variantes al final, estable sin "
       "cambios, y los cinco la mueven",
       ok_v1, f"{len(vistas)} tuplas, todas distintas: "
              f"{len(set(vistas)) == len(vistas)}")


# ── V2 FIRMA, REINICIO ──────────────────────────────────────────────────────
print()
print("V2 FIRMA — Reiniciar NO cambia la firma")
print("  regenerar_enjambre crea modelos NUEVOS con los mismos ids, el mismo")
print("  recuento y el mismo lado. La rejilla no debe rehacerse por eso: lo")
print("  que cambia es el CONTENIDO, y de eso se ocupa la clave triple de D73.")

montar_motor()
antes = app.firma_enjambre()
ids_antes = [id(m) for m in motor.modelos]
motor.modelos = [modelo_falso(i) for i in range(3)]     # objetos NUEVOS
ids_despues = [id(m) for m in motor.modelos]
despues = app.firma_enjambre()

objetos_distintos = (set(ids_antes) & set(ids_despues) == set())
ok_v2 = (antes == despues) and objetos_distintos
print(f"  antes   = {antes}")
print(f"  después = {despues}   ¿igual? {antes == despues}")
print(f"  ¿son objetos distintos en memoria? {objetos_distintos}  "
      f"(si no, la prueba no probaría nada)")
anotar("V2 firma: sobrevive a un reinicio con modelos nuevos", ok_v2)


# ── V3 FONDO, FORMA Y RANGO ─────────────────────────────────────────────────
print()
print("V3 FONDO — forma, dtype y rango; y coincide con tensor_a_fondo a mano")

ok_v3 = True
for canales, forma_esp in ((1, (LADO, LADO)), (3, (LADO, LADO, 3))):
    montar_motor(canales=canales)
    f = app.fondo_carrete()
    a_mano = datos.tensor_a_fondo(motor.imagenes_carrete[0],
                                  motor.mu, motor.sigma)
    ok_forma = (f.shape == forma_esp)
    ok_dtype = (f.dtype == np.float32)
    ok_rango = (f.min() >= 0.0 and f.max() <= 1.0)
    peor = float(np.abs(f - a_mano).max())
    ok_igual = (peor == 0.0)
    ok_v3 &= ok_forma and ok_dtype and ok_rango and ok_igual
    print(f"  {canales} canal(es): forma {f.shape} (esperada {forma_esp})   "
          f"dtype {f.dtype}   rango [{f.min():.6f}, {f.max():.6f}]")
    print(f"      max|fondo_carrete − tensor_a_fondo a mano| = {peor:.1e}   "
          f"(se exige 0.0 EXACTO)")
anotar("V3 fondo: formas, dtype, rango, y píxel a píxel igual a la conversión "
       "directa", ok_v3)


# ── V4 FONDO, CACHÉ ─────────────────────────────────────────────────────────
print()
print("V4 CACHÉ — identidad de objeto, no igualdad de contenido")
print("  El tercer caso es el que atrapa una caché indexada SOLO por el")
print("  índice: al cambiar de dataset con el mismo índice, esa caché")
print("  devolvería el fondo del dataset anterior — plausible y equivocado.")

montar_motor()
a = app.fondo_carrete()
b = app.fondo_carrete()
ok_mismo = (a is b)
print(f"  dos llamadas seguidas: ¿MISMO objeto? {ok_mismo}   "
      f"(id {id(a)} vs {id(b)})")

# (2) cambia el índice activo
motor.imagen_activa_idx = 2
c = app.fondo_carrete()
esperado_idx2 = datos.tensor_a_fondo(motor.imagenes_carrete[2],
                                     motor.mu, motor.sigma)
ok_otro = (c is not a)
peor_idx = float(np.abs(c - esperado_idx2).max())
ok_contenido_idx = (peor_idx == 0.0)
print(f"  tras imagen_activa_idx = 2: ¿objeto distinto? {ok_otro}   "
      f"max|dif con la imagen 2| = {peor_idx:.1e}")

# (3) MISMO índice, dataset distinto. El carrete se rehace con otra semilla
# para que el contenido del "dataset nuevo" sea verificablemente otro.
estados.app.dataset = "MNIST"
motor.imagenes_carrete = carrete_falso(LADO, 1, semilla=0.30)
d = app.fondo_carrete()
esperado_nuevo = datos.tensor_a_fondo(motor.imagenes_carrete[2],
                                      motor.mu, motor.sigma)
peor_ds = float(np.abs(d - esperado_nuevo).max())
ok_contenido_ds = (peor_ds == 0.0)
dif_con_viejo = float(np.abs(d - c).max())
print(f"  tras cambiar dataset con el MISMO índice 2: "
      f"max|dif con la imagen NUEVA| = {peor_ds:.1e}   "
      f"(y difiere del anterior en {dif_con_viejo:.4f})")
ok_v4 = (ok_mismo and ok_otro and ok_contenido_idx
         and ok_contenido_ds and dif_con_viejo > TOL)
anotar("V4 caché: reutiliza el objeto, y se invalida por índice Y por dataset",
       ok_v4)


# ── V5 FONDO, CARRETE VACÍO ─────────────────────────────────────────────────
print()
print("V5 CARRETE VACÍO — None en el índice activo devuelve None, sin lanzar")

montar_motor()
motor.imagenes_carrete[1] = None      # D52: clase sin candidatos
motor.imagen_activa_idx = 1
ok_v5 = False
detalle_v5 = ""
try:
    r = app.fondo_carrete()
    ok_v5 = (r is None)
    detalle_v5 = f"devolvió {r!r}  (esperado None)"
except Exception as e:
    detalle_v5 = f"LANZÓ {type(e).__name__}: {e}  — no debía lanzar"
print(f"  {detalle_v5}")
anotar("V5 carrete vacío: devuelve None y no lanza", ok_v5)


# ── V6 LA MARCA DE D74 ──────────────────────────────────────────────────────
print()
print("V6 D74 — grad_cam_recibido nace en False y queda en True tras aplicar,")
print("  TANTO en la celda con mapa COMO en la que trae cam=None.")
print("  La segunda mitad es la que se rompe sola si alguien mete la marca")
print("  dentro del `if` del mapa, y es el error más fácil de cometer aquí.")

# El valor INICIAL se lee del propio _crear_modelo, no del modelo falso: si
# alguien cambiara el valor por defecto allí, esta comprobación tiene que
# enterarse.
import inspect
fuente_crear = inspect.getsource(enjambre._crear_modelo)
ok_nace_false = '"grad_cam_recibido": False' in fuente_crear
print(f"  _crear_modelo declara la clave en False: {ok_nace_false}")

montar_motor(n_modelos=2)
app._ultima_epoca_efectiva = {0: 5, 1: 5}

cam_ok = __import__("gradcam").ResultadoGradCAM(
    cam=np.zeros((LADO, LADO), dtype=np.float32),
    clase_predicha=0, prob=0.5, cam_max_bruto=1.0e-2, degenerada=False)

visualizador = __import__("visualizador")
paquete = visualizador.PaqueteVisual(
    epoca=5, imagen_idx=0, clase_objetivo=0, modelo_seleccionado=0,
    resultados=(
        visualizador.ResultadoModelo(id=0, cam=cam_ok, feature_maps=None,
                                     error=None),
        visualizador.ResultadoModelo(id=1, cam=None, feature_maps=None,
                                     error="celda rota a propósito"),
    ))

antes_sana = motor.modelos[0]["grad_cam_recibido"]
antes_rota = motor.modelos[1]["grad_cam_recibido"]
print(f"  ANTES  → celda sana: {antes_sana}   celda fallida: {antes_rota}   "
      f"(esperado False y False)")

app._aplicar_paquete(paquete)

despues_sana = motor.modelos[0]["grad_cam_recibido"]
despues_rota = motor.modelos[1]["grad_cam_recibido"]
print(f"  DESPUÉS→ celda sana: {despues_sana}   celda fallida: {despues_rota}"
      f"   (esperado True y True)")

ok_sana = (antes_sana is False and despues_sana is True)
ok_rota = (antes_rota is False and despues_rota is True)
if not ok_rota:
    print("      ← LA CELDA FALLIDA no quedó marcada: la marca está dentro "
          "del `if` del mapa")
if not ok_sana:
    print("      ← LA CELDA SANA no quedó marcada")
anotar("V6 D74: la marca queda en True en la celda sana Y en la fallida",
       ok_nace_false and ok_sana and ok_rota,
       f"sana {antes_sana}→{despues_sana}, fallida {antes_rota}→{despues_rota}")


# ── V7 EL TIPO QUE QUEDA EN grad_cam_actual ─────────────────────────────────
print()
print("V7 TIPO — qué queda REALMENTE en grad_cam_actual tras aplicar")
print("  El paquete de V6 sigue aplicado; se le pregunta por el TIPO.")
print()
print("  ⚠️ EL NOMBRE DEL CAMPO MIENTE, Y POR ESO ESTO SE VERIFICA. En")
print("  app._aplicar_paquete la línea es `modelo_dict['grad_cam_actual'] =")
print("  r.cam`, y leída sola parece guardar el array. No lo hace: `r` es un")
print("  visualizador.ResultadoModelo, cuyo campo `cam` está declarado")
print("  Optional[gradcam.ResultadoGradCAM] y contiene el OBJETO ENTERO. El")
print("  array vive un nivel más abajo, en r.cam.cam.")
print()
print("  Ninguna verificación afirmaba esto hasta ahora. Si alguien")
print("  'arreglara' esa línea a r.cam.cam, V1–V6 seguirían pasando y el")
print("  único que se quejaría sería ui.sincronizar_celdas EN TIEMPO DE")
print("  RENDER, con la ventana abierta — el peor sitio del programa para")
print("  enterarse.")

sana = motor.modelos[0]["grad_cam_actual"]
rota = motor.modelos[1]["grad_cam_actual"]

# Se comprueba por ATRIBUTOS y no con isinstance a propósito: es exactamente
# el contrato que ui.py exige (hasattr(resultado, "cam")) y el que
# visual.texto_rotulo usa (clase_predicha, prob). Un isinstance pasaría con un
# objeto que tuviera el tipo correcto y los campos vacíos, y fallaría con un
# doble legítimo — dos veces la respuesta equivocada.
tiene_cam = hasattr(sana, "cam")
tiene_pred = hasattr(sana, "clase_predicha")
tiene_prob = hasattr(sana, "prob")
es_array = isinstance(sana, np.ndarray)
rota_es_none = (rota is None)

print()
print(f"  celda SANA    → {type(sana).__name__}")
print(f"      hasattr .cam={tiene_cam}  .clase_predicha={tiene_pred}  "
      f".prob={tiene_prob}   ¿es ndarray? {es_array}")
if tiene_cam:
    print(f"      .cam es {type(sana.cam).__name__} de forma "
          f"{getattr(sana.cam, 'shape', '?')}")
print(f"  celda FALLIDA → {type(rota).__name__}   (esperado NoneType: cuando")
print(f"      la celda falla NO hay objeto con cam=None, no hay objeto)")

ok_v7 = (tiene_cam and tiene_pred and tiene_prob and not es_array
         and rota_es_none)
if not ok_v7:
    print("      ← EL CAMPO NO GUARDA EL OBJETO. Si es un ndarray, alguien")
    print("        cambió _aplicar_paquete a r.cam.cam y el rótulo de §4.3.c")
    print("        se queda sin clase_predicha ni prob.")

anotar("V7 tipo: la celda sana guarda el OBJETO (con .cam, .clase_predicha y "
       ".prob) y no el array; la fallida guarda None", ok_v7,
       f"sana={type(sana).__name__}, fallida={type(rota).__name__}")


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
