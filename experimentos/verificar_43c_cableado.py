"""
experimentos/verificar_43c_cableado.py — TalleCNN
Arnés del CABLEADO del rótulo por celda (§4.3.c): que ui.sincronizar_celdas
llame a las funciones puras de visual.py con los datos correctos y ponga el
resultado en el drawlist. Re-ejecutable, todo por consola, SIN VENTANA y sin
torch.

Invocación, desde la RAÍZ del proyecto:
    PYTHONPATH=. python experimentos/verificar_43c_cableado.py
o, con el entorno sin activar:
    PYTHONPATH=. conda run -n tallecnn python experimentos/verificar_43c_cableado.py

Salida: código 0 si TODAS las verificaciones pasan, 1 en cualquier otro caso.

POR QUÉ ESTE ARNÉS EXISTE, Y POR QUÉ NO ES OTRO DE ARITMÉTICA
=============================================================
La lección de §4.3.b: los dos fallos que costaron tiempo no los atrapó ningún
arnés, porque los arneses cubrían aritmética y el problema no era aritmético.
La aritmética del rótulo ya está cubierta —verificar_43c_rotulo, 6/6, sobre las
dos funciones puras de visual.py—. Lo que faltaba es el CABLEADO: que ui.py
extraiga los datos del sitio correcto, llame a esas funciones y dibuje lo que
devuelven, en el momento en que hay que dibujarlo.

Hasta ahora NINGÚN arnés del proyecto ejercitaba ui.sincronizar_celdas.

SÍ SE PUEDE, SIN VENTANA — comprobado y no supuesto
===================================================
Dear PyGui 2.3.1 permite crear un contexto, un drawlist y primitivas sin llamar
a create_viewport ni show_viewport, y `dpg.get_item_configuration` de un
draw_text devuelve su texto, su tamaño y su color. Eso basta para verificar lo
que se dibujó sin que nada llegue a una pantalla.

LOS DOS DOBLES, DICHOS EN VOZ ALTA
==================================
(a) ui._medir_franja se sustituye por uno que devuelve (750, 172). Es lo ÚNICO
    que necesita ventana de verdad: mide con dpg.get_item_rect_size, que sin
    viewport devuelve [0, 0] y haría volver a sincronizar_celdas antes de
    dibujar nada. Los 750×172 no son inventados: son el rectángulo REAL medido
    en la PCU en §4.3.b(4c).
(b) app.fondo_carrete y app.firma_enjambre se sustituyen por dobles, para no
    cargar un dataset ni construir un enjambre de torch. El fondo es un array
    de numpy de la forma que rgba_celda espera.

Todo lo demás —la rejilla, las claves, el orden de los bloques, las llamadas a
visual.texto_rotulo y visual.posicion_lineas_rotulo, y los draw_text— es el
código de producción tal cual.

LO QUE ESTE ARNÉS NO PUEDE VER
==============================
Está en el informe final, impreso al terminar, para que no se confunda "6/6"
con "el rótulo se ve bien".

LOS DOS CONTROLES NEGATIVOS
===========================
(1) MUTANTE DE `_clave_rotulo`: devolver la clave triple de D73 en vez de la
    propia, que es exactamente el atajo que la función existe para no tomar.
    Debe caer V3 —el rótulo se queda en "esperando" tras el primer paquete de
    época 0— y ninguna otra.

(2) MUTANTE DE `sincronizar_celdas`: quitar el `_claves_rotulo.clear()` que va
    tras vaciar el drawlist. Debe caer V4: los rótulos desaparecen al
    redimensionar y no vuelven, porque la clave dice que ya están pintados
    cuando sus draw_text acaban de ser borrados.
"""

import numpy as np
import dearpygui.dearpygui as dpg

import config
import estados
import ui
import visual
import app as orq
from app import motor


VEREDICTOS = {}


def anotar(clave, ok, detalle=""):
    """Registra el veredicto de una verificación para el resumen final."""
    VEREDICTOS[clave] = (bool(ok), detalle)
    print(f"  → {clave}: {'PASA' if ok else 'FALLA'}"
          f"{'  ' + detalle if detalle else ''}")


ANCHO_PCU = 750
ALTO_PCU = 172
LADO_NATIVO = 28

NOMBRES_FM = ["Camiseta", "Pantalón", "Jersey", "Vestido", "Abrigo",
              "Sandalia", "Camisa", "Zapatilla", "Bolso", "Botín"]


class ResultadoFalso:
    """Doble del ResultadoGradCAM: los campos que el cableado lee. `cam` es un
    array real porque visual.rgba_celda lo compone de verdad.

    ⚠️ EL MAPA VA AL TAMAÑO DE LA IMAGEN, no al de la última capa Conv. La
    primera versión de este doble lo puso en 7×7 —el plano espacial real del
    encoder— y visual.componer_celda lanzó: exige que imagen y mapa cubran los
    mismos píxeles. Tenía razón, y el doble estaba mal: gradcam.calcular_grad_cam
    interpola con F.interpolate(size=x.shape[-2:]) antes de devolverlo
    (gradcam.py:230), así que lo que llega a la interfaz ya viene del tamaño de
    la imagen. Un doble más pequeño no habría reproducido el contrato real.
    """

    def __init__(self, clase_predicha, prob):
        self.clase_predicha = clase_predicha
        self.prob = prob
        self.cam = np.full((LADO_NATIVO, LADO_NATIVO), 0.5, dtype=np.float32)


def modelo_falso(i):
    """Diccionario de modelo con los campos que sincronizar_celdas toca."""
    return {"id": i, "etiqueta": f"m{i}", "color": (55, 138, 221, 255),
            "arquitectura": {}, "snapshots": {0: {}},
            "grad_cam_actual": None, "grad_cam_epoca": 0,
            "grad_cam_recibido": False,
            "feature_maps": None, "feature_maps_epoca": 0}


def montar(n=3, token=1):
    """Deja el motor y la interfaz listos para un ciclo de sincronización."""
    motor.modelos = [modelo_falso(i) for i in range(n)]
    motor.modelo_seleccionado = 0
    motor.imagen_activa_idx = 0
    motor.nombres_clase = list(NOMBRES_FM)
    estados.app.token_visual = token
    estados.app.epoca = 0

    # Estado privado de ui.py a cero, para que cada verificación empiece del
    # mismo sitio: sin esto la segunda arrastraría los cachés de la primera.
    ui._destruir_rejilla()
    ui._firma_montada = None
    ui._claves_pintadas.clear()
    ui._claves_rotulo.clear()
    ui._seleccion_pintada = None
    ui._geometria_sucia = True


def aplicar_paquete(epoca, clase=7, prob=0.94, fallidas=()):
    """Simula lo que app._aplicar_paquete deja en los diccionarios: el
    ResultadoGradCAM ENTERO en grad_cam_actual (None si la celda falló), la
    época efectiva, y la marca de D74 SIEMPRE — fallida incluida."""
    for m in motor.modelos:
        m["grad_cam_actual"] = (None if m["id"] in fallidas
                                else ResultadoFalso(clase, prob))
        m["grad_cam_epoca"] = epoca
        m["grad_cam_recibido"] = True


def textos_dibujados():
    """Lee del DRAWLIST lo que hay pintado: {id: (linea1, linea2)}, con None
    donde no hay draw_text. Lee de dpg, no de una variable de ui.py — si el
    cableado no dibujó, aquí no aparece."""
    salida = {}
    for m in motor.modelos:
        par = []
        for n_linea in (1, 2):
            tag = f"rotulo_l{n_linea}_{m['id']}"
            if dpg.does_item_exist(tag):
                par.append(dpg.get_item_configuration(tag)["text"])
            else:
                par.append(None)
        salida[m["id"]] = tuple(par)
    return salida


def datos_dibujados(modelo_id, n_linea):
    """Configuración completa de UN draw_text: texto, tamaño, color y posición.
    El color vuelve normalizado a floats 0–1, así que se reescala a 0–255 para
    poder compararlo con las tuplas de config."""
    tag = f"rotulo_l{n_linea}_{modelo_id}"
    if not dpg.does_item_exist(tag):
        return None
    cfg = dpg.get_item_configuration(tag)
    color = tuple(int(round(c * 255)) for c in cfg["color"])
    return {"texto": cfg["text"], "size": cfg["size"], "color": color,
            "pos": tuple(int(v) for v in cfg["pos"])}


# ── Contexto y dobles ───────────────────────────────────────────────────────
dpg.create_context()
with dpg.window(tag="ventana_arnes"):
    dpg.add_child_window(tag=config.TAG_PANEL1, width=768, height=479)

_medir_original = ui._medir_franja
ui._medir_franja = lambda: (ANCHO_PCU, ALTO_PCU)
orq.firma_enjambre = lambda: ("kernel", "Fashion-MNIST",
                              len(motor.modelos), LADO_NATIVO)
orq.fondo_carrete = lambda: np.zeros((LADO_NATIVO, LADO_NATIVO),
                                     dtype=np.float32)

print("=" * 78)
print("verificar_43c_cableado — ui.sincronizar_celdas dibuja los rótulos")
print("SIN VENTANA. Dobles: _medir_franja, firma_enjambre y fondo_carrete.")
print("=" * 78)


# ── V1 LOS TRES CASOS LLEGAN AL DRAWLIST ────────────────────────────────────
print()
print("V1 TRES CASOS — lo que hay en el drawlist tras cada estado")
print("  Se lee de dpg.get_item_configuration, no de una variable de ui.py:")
print("  si el cableado no llegó a dibujar, aquí no aparece nada.")

montar(n=3)
ui.sincronizar_celdas()
esperando = textos_dibujados()
print(f"  recién montado          → {esperando}")
ok_esperando = all(v == ("esperando", None) for v in esperando.values())

aplicar_paquete(epoca=3, clase=7, prob=0.94, fallidas=(1,))
ui.sincronizar_celdas()
tras_paquete = textos_dibujados()
print(f"  tras paquete (id 1 rota)→ {tras_paquete}")
ok_sana = (tras_paquete[0] == ("Zapatilla", "94% ép.3")
           and tras_paquete[2] == ("Zapatilla", "94% ép.3"))
ok_rota = (tras_paquete[1] == ("sin mapa", "ép.3"))

print(f"  celda sana      esperada ('Zapatilla', '94% ép.3')   → {ok_sana}")
print(f"  celda fallida   esperada ('sin mapa', 'ép.3')        → {ok_rota}")
print(f"  la 2ª línea de 'esperando' NO se dibuja (es \"\")      → "
      f"{ok_esperando}")

anotar("V1 los tres casos llegan al drawlist con el texto exacto",
       ok_esperando and ok_sana and ok_rota)


# ── V2 COLOR, TAMAÑO Y POSICIÓN ─────────────────────────────────────────────
print()
print("V2 ATRIBUTOS — color, tamaño y posición de lo dibujado")
print("  La posición se compara contra visual.posicion_lineas_rotulo, que es")
print("  la única fuente: si ui.py hiciera su propia suma, aquí se vería.")

celda0 = ui._rejilla_actual.celdas[0]
d_sana = datos_dibujados(0, 1)
d_rota = datos_dibujados(1, 1)
esperada_sana = visual.posicion_lineas_rotulo(celda0, "Zapatilla",
                                              "94% ép.3")[0]

print(f"  celda 0 (sana)    {d_sana}")
print(f"      posición esperada por visual: {esperada_sana}")
print(f"  celda 1 (fallida) {d_rota}")

ok_color_sana = (d_sana["color"] == config.COLOR_TEXTO)
ok_color_rota = (d_rota["color"] == config.COLOR_ATENUADO)
ok_size = (d_sana["size"] == config.TAM_TEXTO_ROTULO
           and d_rota["size"] == config.TAM_TEXTO_ROTULO)
ok_pos = (d_sana["pos"] == esperada_sana)

print(f"  color sana  {d_sana['color']} == COLOR_TEXTO "
      f"{config.COLOR_TEXTO}  → {ok_color_sana}")
print(f"  color rota  {d_rota['color']} == COLOR_ATENUADO "
      f"{config.COLOR_ATENUADO}  → {ok_color_rota}")
print(f"  tamaño {config.TAM_TEXTO_ROTULO} en las dos → {ok_size}")
print(f"  posición == la que devuelve visual → {ok_pos}")

anotar("V2 atributos: COLOR_TEXTO en la sana, COLOR_ATENUADO en la ausencia, "
       "tamaño de config y posición de visual",
       ok_color_sana and ok_color_rota and ok_size and ok_pos)


# ── V3 EL PRIMER PAQUETE DE LA ÉPOCA 0 ──────────────────────────────────────
print()
print("V3 ÉPOCA 0 — el caso que la clave triple de D73 NO distingue")
print("  Al arrancar, grad_cam_epoca ya vale 0 y el primer paquete es de la")
print("  época 0: la clave (token, epoca, imagen) NO cambia aunque")
print("  grad_cam_recibido pase de False a True. Con la clave de D73 el")
print("  rótulo se quedaría clavado en 'esperando' con el mapa debajo.")

montar(n=3, token=1)
ui.sincronizar_celdas()
antes = textos_dibujados()
clave_d73_antes = dict(ui._claves_pintadas)

aplicar_paquete(epoca=0, clase=8, prob=0.61)     # ÉPOCA 0, la misma
ui.sincronizar_celdas()
despues = textos_dibujados()
clave_d73_despues = dict(ui._claves_pintadas)

print(f"  antes  → {antes[0]}")
print(f"  después→ {despues[0]}   (esperado ('Bolso', '61% ép.0'))")
print(f"  clave de D73:  {clave_d73_antes[0]} → {clave_d73_despues[0]}"
      f"   ¿cambió? {clave_d73_antes[0] != clave_d73_despues[0]}")
print("      ↑ NO cambia, y por eso el rótulo necesita clave propia")

ok_v3 = all(despues[i] == ("Bolso", "61% ép.0") for i in range(3))
anotar("V3 época 0: el rótulo se actualiza aunque la clave de D73 no cambie",
       ok_v3)


# ── V4 EL REDIMENSIONADO ────────────────────────────────────────────────────
print()
print("V4 REDIMENSIONADO — los rótulos sobreviven al vaciado del drawlist")
print("  marcar_geometria_sucia() hace que se vacíe el drawlist entero, y los")
print("  draw_text son HIJOS suyos: desaparecen. La textura no, que vive en el")
print("  registro. Sin limpiar _claves_rotulo, los rótulos no volverían.")

ui.marcar_geometria_sucia()
ui.sincronizar_celdas()
tras_resize = textos_dibujados()
print(f"  tras marcar geometría sucia → {tras_resize[0]}")
ok_v4 = all(tras_resize[i] == ("Bolso", "61% ép.0") for i in range(3))
if not ok_v4:
    print("      ← LOS RÓTULOS NO VOLVIERON. Falta el _claves_rotulo.clear()")
    print("        tras el delete_item del drawlist.")

anotar("V4 redimensionado: los tres rótulos vuelven a estar tras redibujar la "
       "geometría", ok_v4)


# ── V5 LOS OCHO MODELOS ─────────────────────────────────────────────────────
print()
print("V5 ENJAMBRE DE OCHO — la celda más pequeña, lado 86")
print("  Es donde el rótulo tiene 2 px de holgura en el peor caso, así que es")
print("  el tamaño en que un fallo de emparejamiento o de posición se ve.")

montar(n=8, token=2)
ui.sincronizar_celdas()
aplicar_paquete(epoca=30, clase=7, prob=0.94)
ui.sincronizar_celdas()
ocho = textos_dibujados()
print(f"  lado de celda = {ui._rejilla_actual.lado}   celdas = "
      f"{len(ui._rejilla_actual.celdas)}")
ok_ocho_txt = all(ocho[i] == ("Zapatilla", "94% ép.30") for i in range(8))
print(f"  los ocho rótulos dicen ('Zapatilla', '94% ép.30') → {ok_ocho_txt}")

# Cada rótulo dentro de la banda de SU celda, no de otra: es lo que atrapa un
# emparejamiento cruzado entre celdas y modelos.
ok_ocho_pos = True
for c, m in zip(ui._rejilla_actual.celdas, motor.modelos):
    d1 = datos_dibujados(m["id"], 1)
    d2 = datos_dibujados(m["id"], 2)
    dentro = (c.rot_x0 <= d1["pos"][0] and c.rot_y0 <= d1["pos"][1]
              and d1["pos"][0] < c.rot_x1
              and d2["pos"][1] + config.ALTO_LINEA_ROTULO <= c.rot_y1)
    ok_ocho_pos &= dentro
    if not dentro:
        print(f"      celda {c.indice}: banda ({c.rot_x0},{c.rot_y0})-"
              f"({c.rot_x1},{c.rot_y1})  1ª en {d1['pos']}  2ª en {d2['pos']}"
              f"   ← FUERA")
print(f"  cada rótulo dentro de la banda de SU celda → {ok_ocho_pos}")

anotar("V5 ocho modelos: los ocho rótulos, cada uno en su banda",
       ok_ocho_txt and ok_ocho_pos)


# ── V6 LA GUARDA DE nombres_clase ───────────────────────────────────────────
print()
print("V6 GUARDA — nombres_clase a None lanza RuntimeError con mensaje")
print("  Hoy no es alcanzable por el orden de app.arrancar(), pero el control")
print("  de cambio de dataset de §7.4 lo hará alcanzable. Se comprueba que la")
print("  guarda existe y que dice de qué va, no que el caso ocurra.")

montar(n=3, token=3)
motor.nombres_clase = None
tipo, mensaje = None, ""
try:
    ui.sincronizar_celdas()
    tipo = "NO LANZÓ NADA"
except RuntimeError as e:
    tipo, mensaje = "RuntimeError", str(e)
except Exception as e:                                       # noqa: BLE001
    tipo, mensaje = type(e).__name__, str(e)

print(f"  excepción: {tipo}")
if mensaje:
    print(f"      {mensaje[:160]}...")
ok_v6 = (tipo == "RuntimeError" and "nombres_clase" in mensaje
         and "cargar_dataset" in mensaje)
print(f"  ¿nombra el campo y la función que lo llena? {ok_v6}")
motor.nombres_clase = list(NOMBRES_FM)

anotar("V6 guarda: RuntimeError nombrando nombres_clase y cargar_dataset",
       ok_v6)


# ── Resumen ─────────────────────────────────────────────────────────────────
ui._medir_franja = _medir_original
dpg.destroy_context()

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
print()
print("LO QUE ESTE ARNÉS NO PUEDE VER, Y NADIE DEBERÍA DAR POR VERIFICADO")
print("=" * 78)
print("  · Que el texto se DIBUJE en pantalla. Sin viewport no hay GPU")
print("    detrás: aquí consta que el draw_text existe con el texto, el color")
print("    y la posición correctos, no que un píxel llegue al monitor.")
print("  · Que 7 px por carácter sigan siendo ciertos. Eso se midió con un")
print("    andamio en la PCU y aquí se da por bueno; si la fuente cambiara,")
print("    las seis verificaciones seguirían en verde y el texto se saldría.")
print("  · Que el rótulo sea LEGIBLE sobre el fondo del panel, que las dos")
print("    líneas no se toquen y que el conjunto no quede apretado.")
print("  · Que la franja real de Panel 1 mida 750×172 en OTRO tamaño de")
print("    ventana. Aquí es un doble; el reparto real lo decide Dear PyGui.")
print("  · Los tiempos: si el rótulo parpadea, se repinta de más o se queda")
print("    atrás respecto al mapa durante el entrenamiento.")
print("=" * 78)

raise SystemExit(0 if total_ok else 1)
