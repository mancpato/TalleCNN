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

LA CLAVE ES QUÍNTUPLE, Y UNA SOLA
=================================
Desde §4.3.c, `ui._clave_celda` devuelve (token, grad_cam_epoca,
imagen_activa_idx, grad_cam_recibido, grad_cam_actual is None), y la MISMA
gobierna la textura y el rótulo. La clave propia que el rótulo tuvo durante un
commit se retiró: dos claves obligaban a vigilar que no se separasen, una sola
hace que no puedan.

Ese invariante —textura y rótulo SIEMPRE en el mismo fotograma— es
estructural, no una promesa: viven dentro del mismo `if` y bajo el mismo
registro de clave. V7 lo mide de todas formas, porque un invariante que solo
está garantizado "por como está escrito el código" deja de estarlo en cuanto
alguien reescribe el código.

LOS TRES CONTROLES NEGATIVOS
============================
(1) CUARTO CAMPO — quitar grad_cam_recibido de la clave. Cae V3, y cae por su
    caso (b) y SOLO por él.

    ⚠️ ESTE CONTROL DESCUBRIÓ UN HUECO EN V3, y por eso V3 tiene dos casos. La
    primera versión de V3 solo probaba "no ha llegado nada" → "llegó CON mapa",
    y con el cuarto campo fuera SEGUÍA PASANDO: en esa transición
    grad_cam_actual va de None a objeto, así que el QUINTO campo también se
    mueve y tapa la ausencia del cuarto. El control negativo no encontraba el
    fallo porque la verificación no aislaba el campo.

    El caso (b) lo aísla: "no ha llegado nada" → "llegó y FALLÓ". Ahí recibido
    pasa de False a True mientras grad_cam_actual sigue siendo None, y los
    otros cuatro campos no se mueven ni un valor. Es exactamente el caso de
    D74, y es el único que demuestra que el cuarto campo hace falta.

(2) LA UNIFICACIÓN — sacar `_dibujar_rotulo` fuera del `if` de la clave, que
    es la forma natural de "asegurarse de que el rótulo siempre está al día".
    Caen V7, V8 y V9.

    V7 y V8 son suyas: V7 porque el rótulo se repinta sin que la textura lo
    haga —0 texturas y 4 rótulos en reposo—, y V8 porque en reposo se
    repintaría 60 veces por segundo (480 rótulos en 60 fotogramas de 8 celdas).

    V9 cae también, y no es acoplamiento indebido: V9 comprueba DOS cosas —que
    la transición se ve, y que solo la celda afectada se repinta—, y la segunda
    mitad es de la misma familia que V8. Con el mutante el texto sigue siendo
    correcto y lo que falla es el recuento, 3 rótulos donde debía haber 1.
    Podría partirse en dos verificaciones; no se hace porque "solo esa celda"
    es parte de lo que el quinto campo compra: sin ese recuento, un quinto
    campo que repintase el enjambre entero pasaría igual.

(3) QUINTO CAMPO — quitar `grad_cam_actual is None`. Cae V9 y SOLO V9: dos
    paquetes de la misma época, uno con la celda rota y otro con la celda sana,
    dan la misma clave, no se repinta nada —0 texturas y 0 rótulos— y la celda
    se queda en "sin mapa" con el mapa ya disponible.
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
            "feature_maps": None, "feature_maps_epoca": 0,
            "estado": "activo"}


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


# ── Contadores de repintado ─────────────────────────────────────────────────
# Cuentan lo que REALMENTE se repinta, envolviendo las dos llamadas que lo
# hacen: dpg.set_value sobre una textura de celda, y ui._dibujar_rotulo. No se
# leen las claves de ui.py — leerlas diría lo que ui.py CREE que ha pintado, y
# lo que se quiere saber es lo que ha pintado.
CONTADORES = {"textura": 0, "rotulo": 0}


def instrumentar():
    """Envuelve las dos llamadas de repintado. Devuelve el par original para
    poder restaurarlo: dpg.set_value es un atributo del módulo dearpygui, así
    que dejarlo envuelto contaminaría cualquier cosa que corriese después."""
    sv_orig = dpg.set_value
    dr_orig = ui._dibujar_rotulo

    def sv_contando(tag, valor):
        if str(tag).startswith("tex_celda_"):
            CONTADORES["textura"] += 1
        return sv_orig(tag, valor)

    def dr_contando(celda, modelo_dict):
        CONTADORES["rotulo"] += 1
        return dr_orig(celda, modelo_dict)

    dpg.set_value = sv_contando
    ui.dpg.set_value = sv_contando
    ui._dibujar_rotulo = dr_contando
    return sv_orig, dr_orig


def fotograma():
    """Un ciclo de sincronización, y devuelve cuántos repintados hubo EN ESE
    ciclo: (texturas, rótulos)."""
    CONTADORES["textura"] = 0
    CONTADORES["rotulo"] = 0
    ui.sincronizar_celdas()
    return CONTADORES["textura"], CONTADORES["rotulo"]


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
_sv_orig, _dr_orig = instrumentar()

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
print("V3 ÉPOCA 0 — el caso que la clave TRIPLE no distinguía")
print("  Al arrancar, grad_cam_epoca ya vale 0 y el primer paquete es de la")
print("  época 0: los tres primeros campos —token, época, imagen— valen lo")
print("  mismo antes y después. Lo que mueve la clave es el CUARTO,")
print("  grad_cam_recibido. Sin él la celda se quedaba negra con 'esperando'")
print("  hasta la época siguiente, y en reposo para siempre.")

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
print(f"  clave completa: {clave_d73_antes[0]} → {clave_d73_despues[0]}")
print(f"      los TRES primeros campos: {clave_d73_antes[0][:3]} → "
      f"{clave_d73_despues[0][:3]}   ¿cambian? "
      f"{clave_d73_antes[0][:3] != clave_d73_despues[0][:3]}")
print(f"      el CUARTO (recibido):     {clave_d73_antes[0][3]} → "
      f"{clave_d73_despues[0][3]}   ¿cambia? "
      f"{clave_d73_antes[0][3] != clave_d73_despues[0][3]}")
print("      ↑ los tres primeros NO se mueven; el cuarto es el que repinta")

ok_v3a = all(despues[i] == ("Bolso", "61% ép.0") for i in range(3))

# (b) EL CASO QUE AÍSLA EL CUARTO CAMPO. El de arriba NO lo aísla, y eso se
# descubrió intentando tumbarlo: al quitar grad_cam_recibido de la clave, V3
# seguía pasando, porque en esa transición el QUINTO campo también se mueve
# —grad_cam_actual va de None a objeto— y tapa la ausencia del cuarto.
#
# Donde el cuarto manda solo es en "no ha llegado nada" → "llegó y FALLÓ":
# recibido pasa de False a True mientras grad_cam_actual sigue siendo None, así
# que los otros cuatro campos valen exactamente lo mismo. Es literalmente el
# caso de D74 —negro mientras no ha llegado nada, imagen limpia en cuanto llega
# algo aunque venga roto— y sin este segundo caso ningún control negativo podía
# demostrar que el cuarto campo hace falta.
print()
print("  (b) el caso que AÍSLA el cuarto campo: primer paquete FALLIDO")
print("      recibido pasa a True y grad_cam_actual sigue None, así que los")
print("      otros cuatro campos no se mueven ni un valor.")

montar(n=3, token=2)
ui.sincronizar_celdas()
clave_b_antes = dict(ui._claves_pintadas)

aplicar_paquete(epoca=0, fallidas=(0, 1, 2))     # ÉPOCA 0 y TODAS rotas
ui.sincronizar_celdas()
despues_b = textos_dibujados()
clave_b_despues = dict(ui._claves_pintadas)

print(f"      clave: {clave_b_antes[0]} → {clave_b_despues[0]}")
print(f"      todo menos el 4º: {clave_b_antes[0][:3] + clave_b_antes[0][4:]}"
      f" → {clave_b_despues[0][:3] + clave_b_despues[0][4:]}"
      f"   ¿cambia algo? "
      f"{clave_b_antes[0][:3] + clave_b_antes[0][4:] != clave_b_despues[0][:3] + clave_b_despues[0][4:]}")
print(f"      rótulo → {despues_b[0]}   (esperado ('sin mapa', 'ép.0'))")

ok_v3b = all(despues_b[i] == ("sin mapa", "ép.0") for i in range(3))

anotar("V3 época 0: la celda se repinta con mapa Y sin mapa, y el caso (b) "
       "aísla el cuarto campo", ok_v3a and ok_v3b)


# ── V4 EL REDIMENSIONADO ────────────────────────────────────────────────────
print()
print("V4 REDIMENSIONADO — los rótulos sobreviven al vaciado del drawlist")
print("  marcar_geometria_sucia() hace que se vacíe el drawlist entero, y los")
print("  draw_text son HIJOS suyos: desaparecen. La textura no, que vive en el")
print("  registro. Sin limpiar _claves_pintadas, los rótulos no volverían.")

# Escenario PROPIO y no heredado de V3: una verificación que depende del estado
# que dejó la anterior se rompe en cuanto alguien toca la anterior, y el fallo
# se lee como si el sujeto de la prueba estuviera mal.
montar(n=3, token=4)
ui.sincronizar_celdas()
aplicar_paquete(epoca=0, clase=8, prob=0.61)
ui.sincronizar_celdas()

ui.marcar_geometria_sucia()
ui.sincronizar_celdas()
tras_resize = textos_dibujados()
print(f"  tras marcar geometría sucia → {tras_resize[0]}")
ok_v4 = all(tras_resize[i] == ("Bolso", "61% ép.0") for i in range(3))
if not ok_v4:
    print("      ← LOS RÓTULOS NO VOLVIERON. Falta el _claves_pintadas.clear()")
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


# ── V7 EL INVARIANTE: MISMO FOTOGRAMA ───────────────────────────────────────
print()
print("V7 INVARIANTE — textura y rótulo se repintan SIEMPRE en el mismo")
print("  fotograma, y en la misma cantidad. Se cuentan las dos llamadas que")
print("  repintan de verdad —dpg.set_value sobre la textura y _dibujar_rotulo—")
print("  y se comparan fotograma a fotograma. Si una se dispara sin la otra,")
print("  cae aquí. Es lo que compra tener UNA clave en vez de dos.")

ESCENARIOS_V7 = []

montar(n=4, token=5)
ESCENARIOS_V7.append(("montaje + primer pintado", fotograma()))

ESCENARIOS_V7.append(("fotograma en reposo", fotograma()))

aplicar_paquete(epoca=0, clase=2, prob=0.31)
ESCENARIOS_V7.append(("primer paquete, época 0", fotograma()))

aplicar_paquete(epoca=1, clase=3, prob=0.55)
ESCENARIOS_V7.append(("segunda época", fotograma()))

motor.imagen_activa_idx = 4
ESCENARIOS_V7.append(("cambio de imagen del carrete", fotograma()))

aplicar_paquete(epoca=2, clase=3, prob=0.55, fallidas=(1, 2))
ESCENARIOS_V7.append(("época 3 con dos celdas rotas", fotograma()))

ui.marcar_geometria_sucia()
ESCENARIOS_V7.append(("redimensionado", fotograma()))

ESCENARIOS_V7.append(("reposo tras redimensionar", fotograma()))

ok_v7 = True
for etiqueta, (n_tex, n_rot) in ESCENARIOS_V7:
    cuadra = (n_tex == n_rot)
    ok_v7 &= cuadra
    print(f"  {etiqueta:<32} texturas={n_tex:<3} rótulos={n_rot:<3} "
          f"{'ok' if cuadra else '← DESCUADRE'}")

anotar("V7 invariante: los repintados de textura y de rótulo coinciden en los "
       "ocho escenarios", ok_v7)


# ── V8 NO SE REPINTA DE MÁS ─────────────────────────────────────────────────
print()
print("V8 AHORRO — en escenario estable, CERO repintados")
print("  Una clave que cambiara siempre arreglaría el fallo de la época 0")
print("  tirando el ahorro entero de D73: sesenta repintados por segundo de")
print("  algo que no ha cambiado. El arreglo tiene que costar cero en reposo.")

montar(n=8, token=6)
primero = fotograma()
aplicar_paquete(epoca=12, clase=7, prob=0.94, fallidas=(3,))
segundo = fotograma()

acumulado = [fotograma() for _ in range(60)]
total_tex = sum(t for t, _ in acumulado)
total_rot = sum(r for _, r in acumulado)

print(f"  fotograma de montaje        → texturas={primero[0]} "
      f"rótulos={primero[1]}   (se pinta todo: 8 celdas)")
print(f"  fotograma del paquete       → texturas={segundo[0]} "
      f"rótulos={segundo[1]}   (se repinta todo: cambió la clave)")
print(f"  60 fotogramas estables      → texturas={total_tex} "
      f"rótulos={total_rot}   (esperado 0 y 0)")

ok_v8 = (primero == (8, 8) and segundo == (8, 8)
         and total_tex == 0 and total_rot == 0)
anotar("V8 ahorro: 8 y 8 cuando toca, y CERO en sesenta fotogramas estables",
       ok_v8, f"estables {total_tex}/{total_rot}")


# ── V9 MAPA ↔ SIN MAPA EN LA MISMA ÉPOCA ────────────────────────────────────
print()
print("V9 QUINTO CAMPO — la transición mapa↔sin mapa DENTRO de una época")
print("  Existe por D75: un clic en otra celda mueve la clave de petición y el")
print("  hilo visual recalcula con el MISMO token, la MISMA época y la MISMA")
print("  imagen. Si la celda falló en el primer paquete y no en el segundo,")
print("  los cuatro primeros campos son idénticos y solo el quinto se mueve.")

montar(n=3, token=7)
fotograma()

# Paquete 1 de la época 9: la celda 1 falla.
aplicar_paquete(epoca=9, clase=7, prob=0.94, fallidas=(1,))
n_tex_1, n_rot_1 = fotograma()
texto_roto = textos_dibujados()[1]

# Paquete 2 de LA MISMA época 9: la celda 1 ya no falla. Cambian el quinto
# campo y nada más — token, época e imagen son los mismos, y recibido ya era
# True.
aplicar_paquete(epoca=9, clase=7, prob=0.94, fallidas=())
n_tex_2, n_rot_2 = fotograma()
texto_sano = textos_dibujados()[1]

print(f"  paquete 1 (celda 1 rota) → repintados {n_tex_1}/{n_rot_1}   "
      f"celda 1 dice {texto_roto}")
print(f"  paquete 2 (celda 1 sana) → repintados {n_tex_2}/{n_rot_2}   "
      f"celda 1 dice {texto_sano}")
print(f"  solo la celda 1 debía repintarse en el paquete 2: "
      f"{n_tex_2 == 1 and n_rot_2 == 1}")

ok_v9 = (texto_roto == ("sin mapa", "ép.9")
         and texto_sano == ("Zapatilla", "94% ép.9")
         and n_tex_2 == 1 and n_rot_2 == 1)
if not ok_v9 and texto_sano == texto_roto:
    print("      ← LA CELDA SE QUEDÓ EN 'sin mapa' con el mapa disponible.")
    print("        Falta el quinto campo de la clave.")

anotar("V9 quinto campo: la celda pasa de 'sin mapa' a su predicción dentro "
       "de la misma época, y solo ella se repinta", ok_v9)


# ── Resumen ─────────────────────────────────────────────────────────────────
dpg.set_value = _sv_orig
ui.dpg.set_value = _sv_orig
ui._dibujar_rotulo = _dr_orig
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
print("    las nueve verificaciones seguirían en verde y el texto se saldría.")
print("  · Que el rótulo sea LEGIBLE sobre el fondo del panel, que las dos")
print("    líneas no se toquen y que el conjunto no quede apretado.")
print("  · Que la franja real de Panel 1 mida 750×172 en OTRO tamaño de")
print("    ventana. Aquí es un doble; el reparto real lo decide Dear PyGui.")
print("  · Los tiempos: si el rótulo parpadea, se repinta de más o se queda")
print("    atrás respecto al mapa durante el entrenamiento.")
print("=" * 78)

raise SystemExit(0 if total_ok else 1)
