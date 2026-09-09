"""
experimentos/verificar_43c_i25_remedida.py — TalleCNN
Arnés de I25: que `ui.sincronizar_celdas` RECALCULE LA REJILLA SOLA cuando la
medida de la franja cambie, sin depender de que nadie marque la geometría
sucia. Re-ejecutable, todo por consola, SIN VENTANA, SIN viewport y sin torch.

Invocación, desde la RAÍZ del proyecto:
    PYTHONPATH=. python experimentos/verificar_43c_i25_remedida.py
o, con el entorno sin activar:
    PYTHONPATH=. conda run --no-capture-output -n tallecnn \
        python experimentos/verificar_43c_i25_remedida.py

Salida: código 0 si TODAS las verificaciones pasan, 1 en cualquier otro caso.

EL FALLO QUE ESTO CUBRE
=======================
`al_redimensionar` llama a `recalcular_paneles`, que PIDE los tamaños nuevos
con `configure_item`, y después marca la geometría sucia. En ese mismo
fotograma `sincronizar_celdas` llama a `_medir_franja`, que pregunta por el
tamaño CONCEDIDO — y el concedido va exactamente un fotograma por detrás del
pedido. La rejilla se recalculaba con las medidas viejas, el bloque ponía
`_geometria_sucia = False`, y nadie volvía a marcar: la rejilla se quedaba con
el tamaño anterior de forma PERMANENTE. Solo la corregía un clic SOBRE una
celda —`_cb_clic_enjambre` marca—; un clic en el HUECO salía por la guarda de
`celda_en_punto` sin marcar, y no la corregía.

El arreglo es el bloque (2-ter): guardar la medida con la que se construyó la
rejilla y compararla en cada pasada.

⚠️ LO QUE ESTE ARNÉS SIMULA, Y NO PRUEBA
========================================
SIMULA que `get_item_rect_size` va un fotograma por detrás. El arnés mueve su
doble A MANO entre pasadas; el desfase real está MEDIDO aparte —un fotograma
exacto, con viewport— pero AQUÍ NO SE PRUEBA. Si mañana Dear PyGui pasara a
actualizar el rect_size en el acto, este arnés seguiría entero en verde y el
arreglo sobraría sin que nada avisara.

Tampoco cubre el ciclo de render, ni que el gestor de ventanas conceda lo que
`configure_item` pidió, ni el redimensionado por gesto humano. Eso lo cubre el
PROCEDIMIENTO EN PANTALLA de más abajo, que es parte del entregable y no un
extra.

Lo que sí prueba: que la comparación existe, que reacciona al ancho y al alto
por separado, que no dispara en reposo, y que el aviso de la rejilla que no
cabe no se convierte en un chorro por fotograma.

⚠️ EL ORDEN DE LA PASADA ES OBLIGATORIO
=======================================
`ui.sincronizar_celdas()` y DESPUÉS `render_dearpygui_frame()`, que es el orden
de main.py. Aquí no se renderiza nada, pero la regla importa para cualquier
arnés de I25 que sí lo haga: la primera sonda que se escribió para diagnosticar
esto tenía el orden invertido —render y luego sincronizar— y EL FALLO NO
APARECÍA. El render aplicaba el `configure_item` pendiente antes de que
`sincronizar_celdas` midiera, así que la medida ya llegaba buena y la rejilla
se corregía sola.

Un arnés con el orden invertido daría un "no hay bug" limpio sobre un fallo que
existe y está reproducido. Que quede escrito para que nadie lo reordene por
parecer más natural.

⚠️ TERCER HUECO: EL GUARDADO NO TIENE CONTROL NEGATIVO
======================================================
En el camino normal, `sincronizar_celdas` guarda `_medida_pintada = medida` —la
medida con la que se acaba de construir la rejilla— y no `= _medir_franja()`.
Esa elección NO ESTÁ CUBIERTA por ningún control negativo de este arnés, y no
por descuido.

Hubo un mutante que la ejercía, M2, y era EQUIVALENTE: no cambiaba el
comportamiento. Dentro de una misma pasada `_medir_franja` es idempotente
—entre la llamada del bloque (3) y el guardado no ha pasado ningún fotograma—,
así que las dos formas dan el mismo valor. Se midió comparando la traza de
`_medida_pintada` con y sin el mutante a lo largo de un redimensionado
completo: idénticas paso por paso. El mutante se retiró en vez de dejarlo en
rojo, porque un control negativo que no discrimina y se queda fallando enseña a
ignorar los fallos.

Hacerlo caer exigiría que la medida cambiara ENTRE dos llamadas de la misma
pasada, cosa que en producción no ocurre: sería fabricar un escenario irreal
para justificar el control. Así que la línea se escribe como se escribe por no
descansar en esa idempotencia el día que deje de valer, y eso es un argumento
de diseño, no una propiedad medible.

QUE ESTO ESTÉ AQUÍ ESCRITO NO ES DEUDA: es lo que impide creer que el arnés
cubre más de lo que cubre. Si algún día `_medir_franja` deja de ser idempotente
dentro de una pasada, esta elección pasa a ser observable y entonces sí admite
control negativo — y habrá que escribirlo.

PROCEDIMIENTO EN PANTALLA — lo que este arnés no puede ver
=========================================================
Se corre a mano en la PCU, y sin él la verificación está incompleta:

  1. Arrancar con `conda activate tallecnn && python -u main.py`.
  2. Llevar la ventana al tamaño mínimo DE UN SALTO, no arrastrando el borde:
     el arrastre dispara una ráfaga de eventos de resize y el último deja la
     marca puesta cuando la medida nueva ya ha llegado, lo que DISIMULA el
     fallo. De un salto hay un solo evento y el desfase queda a la vista.
  3. Las celdas deben tomar su tamaño nuevo SIN hacer clic en ninguna parte.
  4. CONTROL NEGATIVO MANUAL, y es el paso que hace que lo anterior signifique
     algo: revertir la comparación del bloque (2-ter), repetir 1–3, y
     confirmar que el síntoma VUELVE — las celdas se quedan del tamaño viejo,
     un clic en el HUECO entre dos celdas no las corrige, y un clic SOBRE una
     celda sí. Sin este paso, la corrida en pantalla demuestra que el programa
     funciona, no que el arreglo sea lo que lo arregla.
  5. Con la ventana muy pequeña, comprobar que la consola NO se llena de
     líneas `[rejilla] no se puede montar:` repetidas. Debe salir una por cada
     tamaño distinto que no quepa, no una por fotograma.

LOS DOBLES, DICHOS EN VOZ ALTA
==============================
(a) `dpg.get_item_rect_size` se sustituye por uno que responde SOLO por
    TAG_PANEL1, con lo que el arnés le diga, y DELEGA todo lo demás en el
    original. Se sustituye ese y no `ui._medir_franja` —que es lo que hace
    verificar_43c_cableado— a propósito: así `_medir_franja` corre de verdad,
    con su descuento de MARGEN_INTERIOR_PANEL, su fracción de D68 y sus dos
    guardas. Esa función es la mitad del fallo y no puede quedar fuera.
(b) `app.firma_enjambre` y `app.fondo_carrete` se sustituyen por dobles, para
    no cargar un dataset ni construir un enjambre de torch. Igual que en
    verificar_43c_cableado.

EL OBSERVABLE ES `visual.calcular_rejilla`, NO EL LADO
======================================================
Se instrumenta esa función y se registra CON QUÉ MEDIDA se la llamó en cada
pasada. El veredicto es "se la llamó con (402, 172) sin que nadie marcara", que
es directo. Mirar `_rejilla_actual.lado` diría lo mismo de segunda mano y peor:
el lado es la consecuencia, y dos medidas distintas pueden dar el mismo lado.
Es el criterio que ya usa `instrumentar()` en verificar_43c_cableado.

QUÉ DEBE HACER CAER CADA MUTANTE
================================
  M1  Quitar la comparación entera             → V2 y V3
  M3  No guardar la medida en el except        → V6
  M4  Comparar solo el ancho                   → V3   (sobrevive a V2)
  M5  Comparar solo el alto                    → V2   (sobrevive a V3)

Los números saltan de M1 a M3 porque hubo un M2 y se RETIRÓ. No se renumeran
los demás: los identificadores de un control negativo se citan en informes y
en la documentación, y reciclarlos haría que "M3" significase dos cosas según
la fecha. El hueco es la manera de que M2 no vuelva por descuido.

M4 y M5 son los mutantes de A8: en una comparación compuesta, mover UN campo
tiene que bastar. Si un mismo caso hiciera caer los dos, la comparación no se
estaría verificando campo a campo y el arnés no valdría para lo que dice.

Los mutantes toman el CÓDIGO FUENTE de `ui.sincronizar_celdas` con
`inspect.getsource`, aplican una sustitución textual exigiendo exactamente una
aparición, y recompilan sobre el namespace REAL de ui.py —no una copia— para
que la función mutada lea y escriba el mismo estado de módulo. Un mutante que
no encuentra su objetivo se declara ROTO en voz alta en vez de pasar por
mutante inocuo.
"""

import contextlib
import inspect
import io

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


LADO_NATIVO = 28
N_MODELOS = 3

# Los tamaños de PANEL 1, en píxeles CONCEDIDOS, y la medida que produce cada
# uno. El 768×479 es el real de la PCU (§4.3.b(4c)); los demás salen de él
# moviendo UN eje cada vez, que es lo que A8 exige.
PANEL_BASE = (768, 479)      # → (750, 172)
PANEL_ANCHO = (420, 479)     # → (402, 172)   solo cambia el ancho
PANEL_ALTO = (768, 400)      # → (750, 144)   solo cambia el alto
PANEL_MINI_A = (768, 90)     # → (750,  32)   no cabe
PANEL_MINI_B = (768, 80)     # → (750,  28)   no cabe, y de otro tamaño


def medida_de(panel):
    """La medida que `_medir_franja` produciría para ese panel. Reproduce la
    aritmética a propósito y SOLO para V5, que necesita saber si dos tamaños
    colisionan ANTES de usarlos como caso de prueba. Las verificaciones no la
    usan: leen lo que `visual.calcular_rejilla` recibió de verdad."""
    ancho, alto = panel
    return (ancho - config.MARGEN_INTERIOR_PANEL,
            int(alto * config.FRACCION_FRANJA_ENJAMBRE))


def modelo_falso(i):
    """Diccionario de modelo con los campos que sincronizar_celdas toca."""
    return {"id": i, "etiqueta": f"m{i}", "color": (55, 138, 221, 255),
            "arquitectura": {}, "snapshots": {0: {}},
            "grad_cam_actual": None, "grad_cam_epoca": 0,
            "grad_cam_recibido": False,
            "feature_maps": None, "feature_maps_epoca": 0,
            "estado": "activo"}


# ── Contexto y dobles ───────────────────────────────────────────────────────
dpg.create_context()          # SIN create_viewport y SIN show_viewport
with dpg.window(tag="ventana_arnes"):
    dpg.add_child_window(tag=config.TAG_PANEL1, width=768, height=479)

CONCEDIDO = {"valor": list(PANEL_BASE)}
_rect_original = dpg.get_item_rect_size


def rect_doble(tag):
    """Doble de get_item_rect_size: responde por PANEL 1 con lo que el arnés
    diga y DELEGA lo demás. Sin viewport el original devuelve [0, 0] para
    todo, así que delegar no es cosmético: mantiene el doble acotado a la
    única medida que este arnés controla."""
    if tag == config.TAG_PANEL1:
        return list(CONCEDIDO["valor"])
    return _rect_original(tag)


dpg.get_item_rect_size = rect_doble
ui.dpg.get_item_rect_size = rect_doble
orq.firma_enjambre = lambda: ("kernel", "Fashion-MNIST", N_MODELOS, LADO_NATIVO)
orq.fondo_carrete = lambda: np.zeros((LADO_NATIVO, LADO_NATIVO),
                                     dtype=np.float32)

# ── El observable: con qué medida se llamó a calcular_rejilla ───────────────
LLAMADAS = []
_calcular_original = visual.calcular_rejilla


def calcular_espia(ancho_util, alto_franja, *resto, **kw):
    """Registra la medida ANTES de delegar, para que las llamadas que LANZAN
    —la rejilla que no cabe, V6— queden contadas igual que las que devuelven."""
    LLAMADAS.append((ancho_util, alto_franja))
    return _calcular_original(ancho_util, alto_franja, *resto, **kw)


visual.calcular_rejilla = calcular_espia
_SYNC_ORIGINAL = ui.sincronizar_celdas


def montar(panel=PANEL_BASE):
    """Deja el motor y el estado privado de ui.py listos para empezar de cero.
    Sin esto, cada verificación arrastraría los cachés de la anterior."""
    motor.modelos = [modelo_falso(i) for i in range(N_MODELOS)]
    motor.modelo_seleccionado = 0
    motor.imagen_activa_idx = 0
    motor.nombres_clase = [f"clase{i}" for i in range(10)]
    estados.app.token_visual = 1
    estados.app.epoca = 0

    CONCEDIDO["valor"] = list(panel)
    ui._destruir_rejilla()
    ui._firma_montada = None
    ui._claves_pintadas.clear()
    ui._seleccion_pintada = None
    ui._medida_pintada = None
    ui._geometria_sucia = True


def pasada():
    """UN fotograma: `ui.sincronizar_celdas()` y nada más — el orden de main.py
    pone el render DESPUÉS, y aquí no hay render. Devuelve las medidas con las
    que se llamó a calcular_rejilla EN ESTA pasada."""
    LLAMADAS.clear()
    ui.sincronizar_celdas()
    return list(LLAMADAS)


def pasada_capturando():
    """Como `pasada`, pero devuelve además lo que se imprimió por consola.
    Para V6: el aviso de la rejilla que no cabe sale con print, y contarlo es
    la única forma de ver si se repite por fotograma."""
    LLAMADAS.clear()
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        ui.sincronizar_celdas()
    return list(LLAMADAS), buffer.getvalue()


def estabilizar(n=4):
    """Deja la rejilla montada y quieta. Devuelve las pasadas que hicieron
    falta, por si alguna vez deja de bastar con estas."""
    for _ in range(n):
        pasada()


# ── Las verificaciones, en una sola función reutilizable ────────────────────
# La sana y los cinco mutantes pasan por AQUÍ, por el mismo código. Es lo que
# hace que un control negativo signifique algo: con comprobaciones separadas,
# un mutante podría "caer" por una diferencia entre ellas y no por la mutación.

def evaluar():
    """Corre V1–V6 contra la `ui.sincronizar_celdas` que esté instalada."""
    res = {}

    # ── V1 — en reposo no se recalcula nada ────────────────────────────────
    # Si el arreglo recalculase en cada fotograma, el redimensionado se vería
    # bien y esto lo cazaría igual: la comparación tiene que ser un igualador,
    # no un disparador.
    montar()
    estabilizar()
    ociosas = [pasada() for _ in range(5)]
    ok = all(p == [] for p in ociosas)
    res["V1"] = (ok, "" if ok else f"llamadas en reposo: {ociosas}")

    # ── V2 — cambia SOLO el ancho ──────────────────────────────────────────
    montar()
    estabilizar()
    esperada = medida_de(PANEL_ANCHO)
    CONCEDIDO["valor"] = list(PANEL_ANCHO)      # nadie marca la geometría
    marcada = ui._geometria_sucia
    llamadas = pasada()
    ok = (not marcada) and (esperada in llamadas)
    res["V2"] = (ok, "" if ok else
                 f"sucia_antes={marcada}, se esperaba {esperada} entre "
                 f"{llamadas}")

    # ── V3 — cambia SOLO el alto ───────────────────────────────────────────
    montar()
    estabilizar()
    esperada = medida_de(PANEL_ALTO)
    CONCEDIDO["valor"] = list(PANEL_ALTO)
    marcada = ui._geometria_sucia
    llamadas = pasada()
    ok = (not marcada) and (esperada in llamadas)
    res["V3"] = (ok, "" if ok else
                 f"sucia_antes={marcada}, se esperaba {esperada} entre "
                 f"{llamadas}")

    # ── V4 — tras corregirse, se queda quieta ──────────────────────────────
    # Sin esto, una comparación que nunca guardara la medida pasaría V2 y V3 y
    # recalcularía para siempre.
    montar()
    estabilizar()
    CONCEDIDO["valor"] = list(PANEL_ANCHO)
    pasada()
    despues = [pasada() for _ in range(5)]
    ok = all(p == [] for p in despues)
    res["V4"] = (ok, "" if ok else f"sigue recalculando: {despues}")

    # ── V5 — la trampa del truncamiento ────────────────────────────────────
    # `alto_franja = int(alto_panel * 0.36)`, así que DOS alturas de panel
    # distintas pueden dar el MISMO alto_franja: 479 y 480 dan 172 las dos. Un
    # caso de V3 elegido ahí comprobaría que la comparación NO reacciona
    # creyendo que comprueba que sí, y pasaría igual con la comparación
    # quitada. V5 comprueba que los casos de V2 y V3 mueven de verdad su campo
    # y solo el suyo.
    base, solo_ancho, solo_alto = (medida_de(PANEL_BASE),
                                   medida_de(PANEL_ANCHO),
                                   medida_de(PANEL_ALTO))
    ancho_se_mueve = (solo_ancho[0] != base[0] and solo_ancho[1] == base[1])
    alto_se_mueve = (solo_alto[1] != base[1] and solo_alto[0] == base[0])
    ok = ancho_se_mueve and alto_se_mueve
    res["V5"] = (ok, f"base={base} soloAncho={solo_ancho} soloAlto={solo_alto}")

    # ── V6 — el aviso, una vez por TAMAÑO y no una por fotograma ───────────
    # ⚠️ CADA TAMAÑO SE MARCA A MANO, con marcar_geometria_sucia, y NO se deja
    # que lo dispare la comparación. Es A8 otra vez: la primera versión de V6
    # dejaba disparar a la comparación, y entonces V6 CAÍA con M1 y M4 —los
    # mutantes que quitan o estrechan la comparación— porque sin ella el bloque
    # nunca llegaba a intentar montar la rejilla y no salía ningún aviso. V6
    # estaba midiendo dos cosas: que la comparación dispara (eso es V2 y V3) y
    # que el aviso no se repite (esto). Marcando a mano llega a su estado por
    # un camino que los mutantes de la comparación no tocan, y cae solo con M3.
    montar()
    estabilizar()
    CONCEDIDO["valor"] = list(PANEL_MINI_A)
    ui.marcar_geometria_sucia()
    avisos_a = 0
    for _ in range(6):
        _, salida = pasada_capturando()
        avisos_a += salida.count("[rejilla] no se puede montar:")
    CONCEDIDO["valor"] = list(PANEL_MINI_B)
    ui.marcar_geometria_sucia()
    avisos_b = 0
    for _ in range(6):
        _, salida = pasada_capturando()
        avisos_b += salida.count("[rejilla] no se puede montar:")
    ok = (avisos_a == 1 and avisos_b == 1)
    res["V6"] = (ok, "" if ok else
                 f"avisos con {PANEL_MINI_A}: {avisos_a} (se esperaba 1); "
                 f"con {PANEL_MINI_B}: {avisos_b} (se esperaba 1)")

    return res


TITULOS = {
    "V1": "en reposo la comparación no marca y no se recalcula nada",
    "V2": "cambia SOLO el ancho: se recalcula sin que nadie marque",
    "V3": "cambia SOLO el alto: se recalcula sin que nadie marque",
    "V4": "tras corregirse, la rejilla se queda quieta",
    "V5": "los casos de V2 y V3 mueven su campo y solo el suyo (A8)",
    "V6": "el aviso sale una vez por TAMAÑO, no una por fotograma",
}

MOTIVOS = {
    "V1": "una comparación que dispara siempre arregla el síntoma y deja la "
          "rejilla recalculándose sesenta veces por segundo",
    "V2": "es el fallo tal cual se reprodujo: la medida llega un fotograma "
          "tarde y la marca ya se consumió",
    "V3": "el alto llega por el mismo camino que el ancho y nada garantiza "
          "que la comparación mire los dos",
    "V4": "sin guardar la medida, V2 y V3 pasarían y el trabajo se repetiría "
          "en cada fotograma para siempre",
    "V5": "un caso de prueba que no mueve lo que dice mover verifica que el "
          "código NO reacciona, creyendo que verifica que sí",
    "V6": "con la comparación por fotograma, no guardar la medida fallida "
          "convierte un aviso útil en decenas de líneas por segundo",
}

MUTANTES = {
    "M1": ("quitar la comparación entera — sincronizar_celdas como estaba",
           [("if medida_actual is not None and medida_actual != _medida_pintada:",
             "if False:")],
           {"V2", "V3"}),
    # ⚠️ EL PATRÓN DE M3 VA ANCLADO AL SALTO DE LÍNEA ANTERIOR, y no es adorno:
    # "        _medida_pintada = medida" (8 espacios, el camino normal) es
    # SUBCADENA de la misma línea con 12 (el except), así que sin el \n de
    # delante `count` encontraría dos apariciones y el mutante se declararía
    # roto. Con el ancla, tras el salto vienen 8 espacios exactos o 12.
    #
    # NO HAY M2: existió, ejercía la elección entre `medida` y `_medir_franja()`
    # en el guardado, resultó EQUIVALENTE y se retiró. Ver el tercer hueco de la
    # cabecera. El número no se recicla.
    "M3": ("no guardar la medida en el camino del except RuntimeError",
           [("\n            _medida_pintada = medida\n", "\n")],
           {"V6"}),
    "M4": ("comparar SOLO el ancho",
           [("medida_actual != _medida_pintada",
             "(_medida_pintada is None "
             "or medida_actual[0] != _medida_pintada[0])")],
           {"V3"}),
    "M5": ("comparar SOLO el alto",
           [("medida_actual != _medida_pintada",
             "(_medida_pintada is None "
             "or medida_actual[1] != _medida_pintada[1])")],
           {"V2"}),
}


def mutar(sustituciones, etiqueta):
    """Instala en ui.py una `sincronizar_celdas` con `sustituciones` aplicadas
    al CÓDIGO FUENTE. Ver la cabecera sobre por qué se hace así.

    Recompila sobre `ui.__dict__` y NO sobre una copia, a propósito: la función
    mutada tiene que leer y escribir el MISMO estado de módulo —_medida_pintada,
    _geometria_sucia, _rejilla_actual— que la original. Con una copia escribiría
    en un diccionario aparte y el arnés estaría midiendo otra cosa.

    Exige exactamente UNA aparición de cada texto. Un mutante que no encuentra
    su objetivo no hace caer nada, y sin esta guarda el arnés lo leería como
    que el control negativo no discrimina — la conclusión contraria."""
    fuente = inspect.getsource(_SYNC_ORIGINAL)
    for viejo, nuevo in sustituciones:
        n = fuente.count(viejo)
        if n != 1:
            raise RuntimeError(
                f"mutante {etiqueta} ROTO: el texto a sustituir aparece {n} "
                f"veces en el código de sincronizar_celdas, se esperaba 1. "
                f"Texto: {viejo!r}. Alguien reescribió esas líneas y este "
                f"control negativo dejó de apuntar a donde creía.")
        fuente = fuente.replace(viejo, nuevo)
    exec(compile(fuente, f"<mutante {etiqueta}>", "exec"), ui.__dict__)


def restaurar():
    """Devuelve la función de producción a su sitio."""
    ui.sincronizar_celdas = _SYNC_ORIGINAL


# ── Corrida sana ────────────────────────────────────────────────────────────

print("=" * 78)
print("verificar_43c_i25_remedida — la rejilla se remide sola (I25)")
print(f"margen interior = {config.MARGEN_INTERIOR_PANEL} px   "
      f"fracción de franja = {config.FRACCION_FRANJA_ENJAMBRE}   "
      f"modelos = {N_MODELOS}")
print("=" * 78)
print()
print("LOS TAMAÑOS DE PANEL Y LA MEDIDA QUE PRODUCE CADA UNO:")
for nombre, panel in (("base", PANEL_BASE), ("solo ancho", PANEL_ANCHO),
                      ("solo alto", PANEL_ALTO), ("mini A", PANEL_MINI_A),
                      ("mini B", PANEL_MINI_B)):
    print(f"  {nombre:<11} panel={str(panel):<12} → medida={medida_de(panel)}")

# V5 se comprueba ANTES de correr nada y LANZA si falla: si los casos de V2 y
# V3 no mueven lo que dicen mover, el resto del arnés no significa nada y dar
# un veredicto sería peor que no darlo.
_base, _sa, _sl = (medida_de(PANEL_BASE), medida_de(PANEL_ANCHO),
                   medida_de(PANEL_ALTO))
if not (_sa[0] != _base[0] and _sa[1] == _base[1]):
    raise RuntimeError(
        f"ARNÉS ROTO: el caso 'solo ancho' no mueve solo el ancho. "
        f"base={_base}, solo_ancho={_sa}. V2 no estaría probando lo que dice.")
if not (_sl[1] != _base[1] and _sl[0] == _base[0]):
    raise RuntimeError(
        f"ARNÉS ROTO: el caso 'solo alto' no mueve solo el alto. base={_base}, "
        f"solo_alto={_sl}. Con alto_franja = int(alto_panel * "
        f"{config.FRACCION_FRANJA_ENJAMBRE}) dos alturas distintas pueden dar "
        f"el mismo valor —479 y 480 dan 172 las dos—, y V3 estaría "
        f"comprobando que la comparación NO reacciona.")

print()
for clave, (ok, detalle) in evaluar().items():
    print()
    print(f"{clave} — {TITULOS[clave]}")
    print(f"  motivo: {MOTIVOS[clave]}")
    anotar(f"{clave} {TITULOS[clave]}", ok, detalle)


# ── Controles negativos ─────────────────────────────────────────────────────

print()
print("=" * 78)
print("CONTROLES NEGATIVOS — cinco mutantes sobre la función REAL recompilada")
print("=" * 78)

for etiqueta in ("M1", "M3", "M4", "M5"):
    descripcion, sustituciones, esperadas = MUTANTES[etiqueta]
    print()
    print(f"{etiqueta} — {descripcion}")
    print(f"  debe caer: {', '.join(sorted(esperadas))}")
    try:
        mutar(sustituciones, etiqueta)
    except RuntimeError as e:
        restaurar()
        anotar(f"CN{etiqueta[1]} {etiqueta} cae exactamente por "
               f"{','.join(sorted(esperadas))}", False, f"MUTANTE ROTO: {e}")
        continue

    try:
        resultados = evaluar()
    finally:
        restaurar()

    caidas = {c for c, (ok, _) in resultados.items() if not ok}
    for c in sorted(caidas):
        print(f"    cayó {c}: {resultados[c][1] or '(sin detalle)'}")
    if not caidas:
        print("    no cayó NINGUNA")

    exacto = (caidas == esperadas)
    detalle = "" if exacto else (
        f"cayeron {sorted(caidas)}; "
        f"de más: {sorted(caidas - esperadas) or 'ninguna'}; "
        f"de menos: {sorted(esperadas - caidas) or 'ninguna'}")
    anotar(f"CN{etiqueta[1]} {etiqueta} cae exactamente por "
           f"{','.join(sorted(esperadas))}", exacto, detalle)

# Que la restauración haya funcionado no es una obviedad: si un mutante se
# quedara instalado, todo lo que corriera después estaría midiendo el mutante.
# Se llama CN0 y no CN6 porque no acompaña a ningún mutante: comprueba el
# andamio, no el código bajo prueba.
anotar("CN0 la función de producción queda restaurada al terminar",
       ui.sincronizar_celdas is _SYNC_ORIGINAL)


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
print()
print("  RECORDATORIO: esto NO cubre el desfase real de get_item_rect_size ni")
print("  el ciclo de render. Ver el PROCEDIMIENTO EN PANTALLA de la cabecera.")
print("=" * 78)

raise SystemExit(0 if total_ok else 1)
