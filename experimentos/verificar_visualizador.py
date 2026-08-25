"""
experimentos/verificar_visualizador.py — TalleCNN
Arnés de verificación de visualizador.py (§4.2.b), re-ejecutable, todo por
consola, SIN hilos ni UI — la concurrencia es §4.2.c y aquí estorbaría: lo
que se verifica es que la función pura sea correcta antes de meterle un hilo
de por medio.

Invocación:
    PYTHONPATH=. python experimentos/verificar_visualizador.py

NO entrena. Todos los modelos tienen snapshots[0] por construcción (D22:
_crear_modelo toma el snapshot de época 0), y con eso bastan las cinco
verificaciones y la medición. Corre en segundos.

V1–V4 y V6 son VERIFICACIONES: pasan o fallan. V5 es una MEDICIÓN: reporta el
coste por época y no emite veredicto — comparaba contra una banda elegida aquí
mismo, lo bastante ancha para que pasara casi cualquier cosa, y encima su
resultado nunca llegaba al veredicto. Una prueba que no puede fallar no es una
prueba.

Imprime números concretos — donde hay un caso correcto y uno roto, imprime
LOS DOS, para que la comparación sea evidencia y no afirmación.
"""

import copy
import time

import torch

import config
import datos
import enjambre
import estados
import app
import gradcam
import visualizador


torch.manual_seed(config.SEMILLA_DEFECTO)

VEREDICTOS = {}

# Mediciones sin veredicto: informan una cifra, no pasan ni fallan. Separadas
# de VEREDICTOS a propósito, para que el recuento global cuente solo lo que de
# verdad puede fallar.
MEDICIONES = {}


def anotar(clave, ok, detalle=""):
    """Registra el veredicto de una verificación para el resumen final."""
    VEREDICTOS[clave] = (ok, detalle)
    print(f"  → {clave}: {'PASA' if ok else 'FALLA'}"
          f"{'  ' + detalle if detalle else ''}")


print("=" * 78)
print("Preparando datos: carrete de clases (Fashion-MNIST, CPU)")
estados.app.dataset = "Fashion-MNIST"
estados.app.dispositivo = "cpu"
app.motor.modulo_activo = "profundidad"
app.cargar_dataset()

# motor.etiquetas_carrete = list(range(n_clases)), así que la etiqueta
# verdadera de la imagen en imagen_activa_idx es ese mismo índice (D35).
imagen_idx = app.motor.imagen_activa_idx
imagen = app.motor.imagenes_carrete[imagen_idx]
etiqueta_verdadera = imagen_idx
print(f"Imagen activa: idx={imagen_idx}  forma={tuple(imagen.shape)}  "
      f"etiqueta_verdadera={etiqueta_verdadera}")

# Se llama a _enjambre_profundidad DIRECTAMENTE en vez de a generar_enjambre
# porque el cap de CPU (MAX_MODELOS_CPU=4) limitaría el enjambre a A0–A3 y
# nunca se vería el caso de TRES bloques Conv, que es justo el que hacía
# falsos los dos campos fijos conv1/conv2 (D43). Los ids resultantes son
# 0, 3 y 5, no consecutivos: eso NO viola D25, que rige sobre la lista que
# produce generar_enjambre en producción, no sobre una llamada directa a la
# función interna con una selección explícita.
base = config.ARQUITECTURA_BASE_POR_DATASET["Fashion-MNIST"]
trio = enjambre._enjambre_profundidad(base, "cpu", seleccionados=[0, 3, 5])
print("Trío de profundidad:", [
    f"{m['etiqueta']}(id={m['id']}, "
    f"bloques={len(m['arquitectura']['filtros'])})"
    for m in trio])


def entrada_de(modelo_dict, epoca=0):
    """EntradaModelo a partir de un modelo_dict del enjambre, época dada."""
    return visualizador.EntradaModelo(
        id=modelo_dict["id"],
        arquitectura=modelo_dict["arquitectura"],
        state_dict=modelo_dict["snapshots"][epoca],
    )


def peticion_de(modelos_dict, seleccionado_id, epoca=0):
    """PeticionVisual sobre la imagen activa del carrete."""
    return visualizador.PeticionVisual(
        epoca=epoca,
        imagen=imagen,
        imagen_idx=imagen_idx,
        clase_objetivo=etiqueta_verdadera,
        modelo_seleccionado=seleccionado_id,
        modelos=tuple(entrada_de(m, epoca) for m in modelos_dict),
    )


# ── V1 — Forma del paquete y asimetría de feature maps ──────────────────────

print()
print("=" * 78)
print("V1 — forma del paquete; feature maps SOLO del seleccionado (§13.2)")
print("=" * 78)

alto_ancho = tuple(imagen.shape[-2:])
ok_v1 = True

for sel in (trio[1], trio[2]):        # primero A3 (2 bloques), luego A5 (3)
    sel_id = sel["id"]
    paquete = visualizador.calcular_paquete(peticion_de(trio, sel_id))
    print(f"\n  seleccionado = {sel['etiqueta']} (id={sel_id})")
    print(f"  resultados={len(paquete.resultados)}  "
          f"orden_ids={[r.id for r in paquete.resultados]}  "
          f"esperado={[m['id'] for m in trio]}")

    ok_v1 &= len(paquete.resultados) == len(trio)
    ok_v1 &= [r.id for r in paquete.resultados] == [m["id"] for m in trio]
    ok_v1 &= paquete.epoca == 0 and paquete.imagen_idx == imagen_idx
    ok_v1 &= paquete.clase_objetivo == etiqueta_verdadera

    for r, m in zip(paquete.resultados, trio):
        n_bloques = len(m["arquitectura"]["filtros"])
        forma_cam = None if r.cam is None else tuple(r.cam.cam.shape)
        n_fmaps = None if r.feature_maps is None else len(r.feature_maps)
        es_sel = (r.id == sel_id)
        print(f"    {m['etiqueta']} id={r.id} bloques={n_bloques}  "
              f"cam.shape={forma_cam} (imagen={alto_ancho})  "
              f"feature_maps={'None' if n_fmaps is None else n_fmaps}  "
              f"seleccionado={es_sel}  error={r.error}")

        ok_v1 &= forma_cam == alto_ancho
        ok_v1 &= r.error is None
        if es_sel:
            # El seleccionado trae un mapa por bloque Conv (D26: de 1 a 3).
            ok_v1 &= n_fmaps == n_bloques
        else:
            ok_v1 &= r.feature_maps is None

anotar("V1 forma del paquete + asimetría sigue al seleccionado", ok_v1)


# ── V2 — La guarda de D42 discrimina ────────────────────────────────────────

print()
print("=" * 78)
print("V2 — guarda D42: caso sano no lanza, caso incoherente SÍ lanza")
print("=" * 78)

# (a) Caso sano. Cubre también la guarda de DISPOSITIVO_VISUAL (D41a): si el
# clon no quedara en CPU, esta llamada lanzaría y V2(a) fallaría.
m_a5 = trio[2]
try:
    red = visualizador.reconstruir_desde_snapshot(m_a5["arquitectura"],
                                                  m_a5["snapshots"][0])
    disp = next(red.parameters()).device.type
    n_convs = len(gradcam.localizar_convs(red))
    n_decl = len(m_a5['arquitectura']['filtros'])
    print(f"  (a) sano: no lanzó — training={red.training}  "
          f"dispositivo={disp!r}  convs={n_convs}  declarados={n_decl}")
    ok_a = (not red.training) and disp == "cpu" and n_convs == 3
except Exception as e:
    print(f"  (a) sano: LANZÓ inesperadamente — {e!r}")
    ok_a = False

# (b) Caso roto. La incoherencia NO se puede provocar por datos: la
# arquitectura declarada y la red construida salen del MISMO dict, así que
# TalleCNN siempre construye tantas Conv como filtros declara. Se parchea
# localizar_convs para simular el modo de fallo que D26 teme (un cambio en
# modelo.py o en el escaneo que descuadre ambos números).
original = gradcam.localizar_convs
try:
    gradcam.localizar_convs = lambda red: original(red)[:-1]
    try:
        visualizador.reconstruir_desde_snapshot(m_a5["arquitectura"],
                                                m_a5["snapshots"][0])
        print("  (b) roto: NO lanzó — la guarda de D42 no discrimina")
        ok_b = False
    except RuntimeError as e:
        msg = str(e)
        cita = ("D26" in msg) or ("D42" in msg)
        numeros = ("2" in msg) and ("3" in msg)
        print(f"  (b) roto: lanzó RuntimeError — cita_D26/D42={cita}  "
              f"trae_los_dos_números={numeros}")
        print(f"      mensaje: {msg}")
        ok_b = cita and numeros
finally:
    # El restaurado va en finally, no al final del bloque feliz: si una
    # excepción dejara gradcam parcheado, V3–V6 correrían contra un módulo
    # corrupto y sus resultados no significarían nada.
    gradcam.localizar_convs = original

restaurado = gradcam.localizar_convs is original
print(f"  localizar_convs restaurado: {restaurado}")
anotar("V2 guarda D42 discrimina (sano no lanza / roto lanza)",
       ok_a and ok_b and restaurado)


# ── V3 — Captura por modelo: una celda rota no tumba el paquete ─────────────

print()
print("=" * 78)
print("V3 — captura por modelo (D42): celda saboteada vs. resto del enjambre")
print("=" * 78)

# Se sabotea A3 emparejando la arquitectura de A3 con el snapshot de A0:
# load_state_dict con strict=True lo rechaza (formas y claves distintas).
sano_0, sabotear, sano_2 = trio[0], trio[1], trio[2]
entradas = (
    entrada_de(sano_0),
    visualizador.EntradaModelo(id=sabotear["id"],
                               arquitectura=sabotear["arquitectura"],
                               state_dict=sano_0["snapshots"][0]),
    entrada_de(sano_2),
)
pet_rota = visualizador.PeticionVisual(
    epoca=0, imagen=imagen, imagen_idx=imagen_idx,
    clase_objetivo=etiqueta_verdadera,
    modelo_seleccionado=sano_2["id"], modelos=entradas)

paquete = visualizador.calcular_paquete(pet_rota)
print(f"  resultados en el paquete: {len(paquete.resultados)} (esperado 3)")
ok_v3 = len(paquete.resultados) == 3
for r in paquete.resultados:
    roto = (r.id == sabotear["id"])
    print(f"    id={r.id}  saboteado={roto}  "
          f"cam={'None' if r.cam is None else 'ok'}"
          f"  error={'None' if r.error is None else r.error[:70] + '…'}")
    if roto:
        ok_v3 &= (r.cam is None) and (r.error is not None)
    else:
        ok_v3 &= (r.cam is not None) and (r.error is None)

anotar("V3 celda rota aislada, resto del enjambre intacto", ok_v3)


# ── V4 — D20: la red viva no se toca ────────────────────────────────────────

print()
print("=" * 78)
print("V4 — D20: calcular_paquete no muta la red VIVA (modelo con BN)")
print("=" * 78)

# Se busca el modelo con usar_bn=True leyendo su arquitectura, no por su
# posición en la lista: el orden de _enjambre_variantes es una convención de
# ese módulo y anclarse a él haría la verificación frágil.
todos_variantes = enjambre.generar_enjambre("variantes", "Fashion-MNIST",
                                            config.SEMILLA_DEFECTO, "cpu")
con_bn = [m for m in todos_variantes if m["arquitectura"].get("usar_bn")]
print(f"  modelos con usar_bn=True: "
      f"{[m['etiqueta'] for m in con_bn]} de {len(todos_variantes)}")
m_bn = con_bn[0]
print(f"  elegido: {m_bn['etiqueta']} (id={m_bn['id']}, "
      f"usar_bn={m_bn['arquitectura']['usar_bn']})")

def diff_por_grupo(antes_sd, despues_sd):
    """
    max|diff| separando ESTADÍSTICAS de CONTADOR, y no en bloque.

    num_batches_tracked es un contador entero que pasa de 0 a 1 con un solo
    forward en modo entrenamiento, así que domina cualquier max|diff| global
    con un 1 exacto. Sin la separación, un contraejemplo que SOLO moviera ese
    contador pasaría la prueba sin demostrar nada sobre running_mean y
    running_var — y son las estadísticas de normalización, no el contador, lo
    que D20 afirma que no debe contaminarse (la V3 de §4.1.a midió esa
    contaminación real en ~0.085, no en 1).
    """
    grupos = {"estadisticas": [0.0, 0], "contador": [0.0, 0]}
    for k in antes_sd:
        g = "contador" if "num_batches_tracked" in k else "estadisticas"
        d = (antes_sd[k].float() - despues_sd[k].float()).abs().max().item()
        grupos[g][0] = max(grupos[g][0], d)
        grupos[g][1] += 1
    return grupos


antes = copy.deepcopy(m_bn["red"].state_dict())
visualizador.calcular_paquete(peticion_de([m_bn], m_bn["id"]))
g_paq = diff_por_grupo(antes, m_bn["red"].state_dict())

n_bn_buffers = sum(1 for k in antes
                   if "running_mean" in k or "running_var" in k)
print(f"  claves comparadas={len(antes)}  buffers BN "
      f"(running_mean/var)={n_bn_buffers}")
print(f"  tras calcular_paquete — estadísticas: max|diff|="
      f"{g_paq['estadisticas'][0]:.6g} ({g_paq['estadisticas'][1]} claves)  "
      f"contador: max|diff|={g_paq['contador'][0]:.6g} "
      f"({g_paq['contador'][1]} claves)")

# Contraejemplo: un forward en .train() sobre la MISMA red viva SÍ la muta.
# Sin esto, un 0.0 no prueba nada — podría ser que nada mute nunca. Va bajo
# torch.no_grad() a propósito: BatchNorm actualiza running_mean/running_var
# en el forward por estar el módulo en .train(), haya grafo o no, porque son
# buffers y no parámetros.
antes_ce = copy.deepcopy(m_bn["red"].state_dict())
m_bn["red"].train()
with torch.no_grad():
    m_bn["red"](imagen.unsqueeze(0))
g_ce = diff_por_grupo(antes_ce, m_bn["red"].state_dict())
print(f"  CONTRAEJEMPLO (.train()) — estadísticas: max|diff|="
      f"{g_ce['estadisticas'][0]:.6g}  "
      f"contador: max|diff|={g_ce['contador'][0]:.6g}")

# (c) es la que sostiene D20: sin estadísticas > 0 en el contraejemplo, el
# 0.0 del lado del paquete sería compatible con "aquí nada muta nunca".
cond_a = g_paq["estadisticas"][0] == 0.0
cond_b = g_paq["contador"][0] == 0.0
cond_c = g_ce["estadisticas"][0] > 0.0
cond_d = g_ce["contador"][0] > 0.0
print(f"  (a) paquete/estadísticas==0: {cond_a}   "
      f"(b) paquete/contador==0: {cond_b}")
print(f"  (c) train/estadísticas>0:   {cond_c}   "
      f"(d) train/contador>0:   {cond_d}")

ok_v4 = cond_a and cond_b and cond_c and cond_d and n_bn_buffers > 0
anotar("V4 red viva intacta; contraejemplo mueve las ESTADÍSTICAS, no solo "
       "el contador", ok_v4,
       f"paquete_est={g_paq['estadisticas'][0]:.6g} vs "
       f"train_est={g_ce['estadisticas'][0]:.6g}")


# ── V5 — COSTO REAL POR ÉPOCA (cierra la deuda de §4.1.a) ───────────────────

print()
print("=" * 78)
print("V5 — costo real por época: calcular_paquete ENTERO, reconstrucción")
print("     incluida (la deuda que V6 de §4.1.a dejó abierta)")
print("=" * 78)

# Dispositivo REAL de la máquina, no forzado a cpu: interesa el tamaño de
# enjambre que la máquina usaría de verdad (el cap es 4 en CPU, 8 en GPU).
disp_real = "cuda" if torch.cuda.is_available() else "cpu"
enjambre_real = enjambre.generar_enjambre("variantes", "Fashion-MNIST",
                                          config.SEMILLA_DEFECTO, disp_real)
disp_modelos = next(enjambre_real[0]["red"].parameters()).device.type
print(f"  dispositivo del enjambre: {disp_modelos!r}  "
      f"modelos: {len(enjambre_real)}  "
      f"cap={config.max_modelos_enjambre(disp_real)}")
print("  NOTA: los clones del hilo visual se reconstruyen SIEMPRE en CPU "
      "(D41a),")
print("        aunque el enjambre entrene en CUDA.")

pet_real = peticion_de(enjambre_real, enjambre_real[0]["id"])

# Calentamiento PROPORCIONAL al número de modelos, no 3 fijas: cada modelo del
# enjambre es una arquitectura distinta y paga su propio arranque en frío
# (asignador, cachés). Con 3 pasadas para 8 arquitecturas, parte del arranque
# se colaba dentro de la ventana de medición y engordaba la cola derecha.
n_calent = max(3, len(enjambre_real))
for _ in range(n_calent):
    visualizador.calcular_paquete(pet_real)

tiempos = []
for _ in range(20):                      # medición
    t0 = time.perf_counter()
    visualizador.calcular_paquete(pet_real)
    tiempos.append((time.perf_counter() - t0) * 1000.0)

# MEDIANA y p90, no media. Esta distribución tiene cola derecha larga y su
# media varía entre corridas SIN QUE CAMBIE EL CÓDIGO: dos corridas del mismo
# commit dieron 24.213 ms y 33.053 ms. La mediana es estable y es la que
# describe el coste típico por época; la cola se reporta aparte con p90 y max,
# que es donde vive el peor caso real.
orden = sorted(tiempos)
mediana = ((orden[len(orden) // 2 - 1] + orden[len(orden) // 2]) / 2
           if len(orden) % 2 == 0 else orden[len(orden) // 2])
p90 = orden[min(len(orden) - 1, int(round(0.90 * (len(orden) - 1))))]
print(f"  n={len(tiempos)} tras {n_calent} de calentamiento "
      f"(max(3, n_modelos)) —")
print(f"    mediana={mediana:.3f} ms   p90={p90:.3f} ms   "
      f"min={orden[0]:.3f} ms   max={orden[-1]:.3f} ms")
print(f"    media={sum(tiempos) / len(tiempos):.3f} ms "
      f"(informativa; NO describe esta distribución)")
print(f"  por modelo (mediana): "
      f"{mediana / len(enjambre_real):.3f} ms")

# V5 es una MEDICIÓN, no una verificación: reporta cifras y no emite veredicto.
# Antes comparaba contra una banda 0.5×–2× en torno a la proyección de V8, pero
# (i) la banda era lo bastante ancha para que pasara casi cualquier cosa y
# (ii) su resultado NUNCA llegaba al veredicto — anotar() recibía True cableado
# y la comparación solo se imprimía. Una prueba que no puede fallar no es una
# prueba, así que se retira entera en vez de estrecharla.
print(f"  [MEDICIÓN — sin veredicto: V5 informa, no verifica]")
MEDICIONES["V5 costo por época"] = (
    f"mediana={mediana:.3f} ms, p90={p90:.3f} ms, max={orden[-1]:.3f} ms; "
    f"{len(enjambre_real)} modelos, enjambre en {disp_modelos!r}, "
    f"clones en CPU")


# ── V6 — Los snapshots no se mutan (sostiene el PUSH de D41) ────────────────

print()
print("=" * 78)
print("V6 — calcular_paquete no muta los state_dict de snapshot")
print("=" * 78)

pet_v6 = peticion_de(trio, trio[1]["id"])
copias = [copy.deepcopy(e.state_dict) for e in pet_v6.modelos]

visualizador.calcular_paquete(pet_v6)

ok_v6 = True
n_claves = 0
peor_v6 = 0.0
for entrada, copia in zip(pet_v6.modelos, copias):
    vivo = entrada.state_dict
    if set(vivo) != set(copia):
        ok_v6 = False
    for k in copia:
        n_claves += 1
        d = (copia[k].float() - vivo[k].float()).abs().max().item()
        peor_v6 = max(peor_v6, d)
print(f"  entradas={len(pet_v6.modelos)}  claves comparadas={n_claves}  "
      f"max|diff| = {peor_v6:.6g}")
ok_v6 &= (peor_v6 == 0.0)
anotar("V6 snapshots intactos — el PUSH por referencia (D41) es seguro",
       ok_v6, f"max|diff|={peor_v6:.6g}")


# ── Resumen ─────────────────────────────────────────────────────────────────

print()
print("=" * 78)
print("RESUMEN")
print("=" * 78)
for clave, (ok, detalle) in VEREDICTOS.items():
    print(f"  [{'PASA' if ok else 'FALLA':5}] {clave}"
          f"{'  — ' + detalle if detalle else ''}")
for clave, detalle in MEDICIONES.items():
    print(f"  [MIDE ] {clave}  — {detalle}")
total_ok = all(ok for ok, _ in VEREDICTOS.values())
print()
print(f"  VEREDICTO GLOBAL: {'TODAS PASAN' if total_ok else 'HAY FALLOS'}"
      f"  ({sum(1 for ok, _ in VEREDICTOS.values() if ok)}/"
      f"{len(VEREDICTOS)} verificaciones)"
      f" + {len(MEDICIONES)} medición sin veredicto")
print("=" * 78)
