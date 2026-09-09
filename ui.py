"""
ui.py — TalleCNN
Construcción de la interfaz: ventana raíz, barra global, cuatro paneles,
tema visual, logo, zona de notificación. Funciones de renderizado que NO
modifican el estado de la app — solo construyen y devuelven referencias.
La lógica de negocio vive en estados.py, app.py, enjambre.py.
"""

import dearpygui.dearpygui as dpg

import config
import visual
import estados
import app as orq


def calcular_geometria(ancho: int, alto: int) -> dict:
    """Calcula las dimensiones de los cuatro paneles para un tamaño de
    viewport dado. Pura — no toca dpg."""
    alto_disp = alto - config.BARRA_H - 2
    ancho_izq = int(ancho * config.PROP_HORIZONTAL)
    ancho_der = ancho - ancho_izq
    alto_sup  = int(alto_disp * config.PROP_VERTICAL)
    alto_inf  = alto_disp - alto_sup
    return {
        "ancho_izq": ancho_izq, "ancho_der": ancho_der,
        "alto_sup": alto_sup, "alto_inf": alto_inf,
    }


def cb_boton_principal(sender, app_data):
    """El botón principal despacha a la transición correcta según el
    estado actual — la etiqueta ya refleja qué transición corresponde."""
    if estados.app.en_estado(estados.IDLE):
        orq.iniciar()
    elif estados.app.en_estado(estados.RUNNING):
        orq.detener()
    elif estados.app.en_estado(estados.PAUSED):
        orq.continuar()
    elif estados.app.en_estado(estados.CONVERGED):
        orq.reiniciar_enjambre()


def cb_boton_reiniciar(sender, app_data):
    """Reinicia el enjambre desde época 0. D17: disponible solo en
    PAUSED (detenido a medio entrenamiento)."""
    orq.reiniciar_enjambre()


def cb_epocas_max_soltar(sender, app_data):
    """on_deactivated_after_edit — confirma el valor solo al soltar."""
    if estados.app.en_estado(estados.RUNNING, estados.PAUSED):
        # Cambiar épocas máx. a medio entrenamiento no tiene efecto
        # inmediato; se respeta hasta el próximo reinicio del enjambre.
        estados.notificar(estados.MSG_CAMBIO_IGNORADO)
        dpg.set_value("slider_epocas_max", estados.app.epocas_max)
        return
    estados.app.epocas_max = dpg.get_value("slider_epocas_max")


# Último valor aplicado a cada widget de control (D44). sincronizar_controles
# se invoca ~60 veces por segundo: sin este caché haría cuatro llamadas a dpg
# por frame para reescribir lo que ya estaba puesto.
_ultima_etiqueta_btn = None
_ultimo_show_reiniciar = None


def sincronizar_controles():
    """Refleja estados.app.estado en los dos botones de Panel 3 (D44): la
    etiqueta del botón principal y la visibilidad del secundario 'Reiniciar'
    (D17: visible solo en PAUSED — en CONVERGED el principal ya se llama
    'Reiniciar' y hace lo mismo).

    La llama main.py una vez por frame, después de app.procesar_eventos(), así
    que una transición nacida de un evento del hilo se ve en el mismo frame.
    Idempotente: no llama a dpg si nada cambió. Conserva las guardas
    does_item_exist porque puede correr antes de que los tags existan."""
    global _ultima_etiqueta_btn, _ultimo_show_reiniciar

    etiqueta = estados.ETIQUETA_BOTON[estados.app.estado]
    if etiqueta != _ultima_etiqueta_btn:
        if dpg.does_item_exist("btn_principal"):
            dpg.configure_item("btn_principal", label=etiqueta)
            _ultima_etiqueta_btn = etiqueta

    mostrar = estados.app.en_estado(estados.PAUSED)
    if mostrar != _ultimo_show_reiniciar:
        if dpg.does_item_exist("btn_reiniciar"):
            dpg.configure_item("btn_reiniciar", show=mostrar)
            _ultimo_show_reiniciar = mostrar


def construir_panel3_controles():
    """Contenido real de Panel 3 §1.2/§1.3: botón principal y épocas máx.
    Se llama después de construir_panel_vacio() para TAG_PANEL3, agregando
    contenido dentro del child_window ya existente."""
    with dpg.group(parent=config.TAG_PANEL3):
        dpg.add_spacer(height=4)
        with dpg.group(horizontal=True):
            dpg.add_spacer(width=16)
            dpg.add_button(tag="btn_principal",
                           label=estados.ETIQUETA_BOTON[estados.app.estado],
                           callback=cb_boton_principal, width=200)
            dpg.add_spacer(width=8)
            dpg.add_button(tag="btn_reiniciar", label="Reiniciar",
                           callback=cb_boton_reiniciar, width=110,
                           show=estados.app.en_estado(estados.PAUSED))
        dpg.add_spacer(height=10)
        with dpg.group(horizontal=True):
            dpg.add_spacer(width=16)
            dpg.add_slider_int(tag="slider_epocas_max",
                               label="Épocas máx.",
                               default_value=estados.app.epocas_max,
                               min_value=10, max_value=1000, width=220)
        with dpg.item_handler_registry() as hr:
            dpg.add_item_deactivated_after_edit_handler(
                callback=cb_epocas_max_soltar)
        dpg.bind_item_handler_registry("slider_epocas_max", hr)
        dpg.add_spacer(height=16)


_ancho_logo_actual = {"valor": 0}


def recalcular_paneles(ancho: int, alto: int):
    """Callback de resize: reaplica las proporciones 60/40, 65/35 y
    reajusta el spacer de la barra para mantener el logo a la derecha."""
    g = calcular_geometria(ancho, alto)
    dpg.configure_item(config.TAG_BARRA,  width=ancho, height=config.BARRA_H)
    dpg.configure_item(config.TAG_PANEL1, width=g["ancho_izq"], height=g["alto_sup"])
    dpg.configure_item(config.TAG_PANEL2, width=g["ancho_der"], height=g["alto_sup"])
    dpg.configure_item(config.TAG_PANEL3, width=g["ancho_izq"], height=g["alto_inf"])
    dpg.configure_item(config.TAG_PANEL4, width=g["ancho_der"], height=g["alto_inf"])
    if _ancho_logo_actual["valor"]:
        _ajustar_spacer_barra(ancho, _ancho_logo_actual["valor"])


def construir_tema_global() -> int:
    """Tema claro de la suite. Devuelve el tag del tema para bind_theme."""
    with dpg.theme() as tema:
        with dpg.theme_component(dpg.mvAll):
            dpg.add_theme_color(dpg.mvThemeCol_WindowBg,
                                config.COLOR_FONDO, category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_ChildBg,
                                config.COLOR_FONDO, category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_Border,
                                config.COLOR_BORDE, category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_Text,
                                config.COLOR_TEXTO, category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_FrameBg,
                                (220, 226, 232, 255), category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_FrameBgHovered,
                                (200, 210, 220, 255), category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_FrameBgActive,
                                (180, 194, 208, 255), category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_Button,
                                (55, 138, 221, 200), category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_ButtonHovered,
                                (55, 138, 221, 255), category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_ButtonActive,
                                (24,  95, 165, 255), category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_SliderGrab,
                                config.COLOR_KERNEL_3X3, category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_SliderGrabActive,
                                (24, 95, 165, 255), category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_CheckMark,
                                config.COLOR_KERNEL_3X3, category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_Header,
                                (210, 220, 230, 255), category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_HeaderHovered,
                                (190, 205, 220, 255), category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_ScrollbarBg,
                                config.COLOR_FONDO, category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_ScrollbarGrab,
                                (180, 190, 200, 255), category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_TitleBg,
                                config.COLOR_FONDO, category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_TitleBgActive,
                                (220, 226, 232, 255), category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_PopupBg,
                                (230, 236, 242, 255), category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_Tab,
                                (220, 226, 232, 255), category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_TabHovered,
                                (55, 138, 221, 180), category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_TabActive,
                                (55, 138, 221, 255), category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_Separator,
                                config.COLOR_BORDE, category=dpg.mvThemeCat_Core)
    return tema


def construir_tema_raiz() -> int:
    """Sin padding ni espaciado en la ventana raíz — elimina scroll."""
    with dpg.theme() as tema:
        with dpg.theme_component(dpg.mvWindowAppItem):
            dpg.add_theme_style(dpg.mvStyleVar_WindowPadding, 0, 0,
                                category=dpg.mvThemeCat_Core)
            dpg.add_theme_style(dpg.mvStyleVar_ItemSpacing,   0, 0,
                                category=dpg.mvThemeCat_Core)
    return tema


def construir_tema_notificacion() -> int:
    """Tema de la zona de notificación §9.4. Debe aplicarse al child_window
    contenedor, NUNCA a un group interior (ChildBg no afecta a group)."""
    with dpg.theme() as tema:
        with dpg.theme_component(dpg.mvAll):
            dpg.add_theme_color(dpg.mvThemeCol_ChildBg,
                                config.COLOR_NOTIF_FONDO, category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_Border,
                                config.COLOR_NOTIF_BORDE, category=dpg.mvThemeCat_Core)
    return tema


def construir_logo(tex_logo: int, ancho_logo: int, alto_logo: int):
    """Inserta el add_image del logo. Se asume que ya está dentro de un
    group horizontal con el spacer expansivo aplicado por el caller."""
    dpg.add_image(tex_logo, width=ancho_logo, height=alto_logo)


def construir_barra_global(ancho_viewport: int, tex_logo: int,
                            ancho_logo: int, alto_logo: int):
    """Construye la barra global con texto/controles a la izquierda y
    el logo al extremo derecho. El spacer se recalcula en cada resize
    via recalcular_paneles(), igual que los paneles."""
    with dpg.child_window(tag=config.TAG_BARRA, width=ancho_viewport,
                          height=config.BARRA_H, border=True,
                          no_scrollbar=True):
        with dpg.group(horizontal=True):
            dpg.add_spacer(width=16)
            with dpg.group(horizontal=True, tag="grp_barra_izquierda"):
                dpg.add_text("", tag="txt_barra_info",
                             color=(100, 100, 140, 255))
            dpg.add_spacer(width=1, tag="spacer_barra_derecha")
            with dpg.group():
                dpg.add_spacer(height=(config.BARRA_H - alto_logo) // 2)
                construir_logo(tex_logo, ancho_logo, alto_logo)
        _ajustar_spacer_barra(ancho_viewport, ancho_logo)


def _ajustar_spacer_barra(ancho_viewport: int, ancho_logo: int):
    """Recalcula el ancho del spacer que empuja el logo a la derecha,
    a partir del ancho real ya ocupado por el contenido izquierdo."""
    margen_derecho = 16
    ancho_izquierda = dpg.get_item_rect_size("grp_barra_izquierda")[0]
    restante = ancho_viewport - 16 - ancho_izquierda - ancho_logo - margen_derecho
    dpg.configure_item("spacer_barra_derecha", width=max(1, restante))


def construir_panel_vacio(tag: str, ancho: int, alto: int, titulo: str):
    """Panel placeholder con solo título — usado mientras no hay contenido
    real para ese panel en la etapa actual."""
    with dpg.child_window(tag=tag, width=ancho, height=alto, border=True,
                          no_scrollbar=True, no_scroll_with_mouse=True):
        dpg.add_spacer(height=8)
        dpg.add_text(f" {titulo}", color=config.COLOR_TEXTO)
        dpg.add_separator()


# ── Rejilla del enjambre — Panel 1, nivel superior (§4.3.b(4b)) ────────────
# Estado privado del módulo, en el mismo estilo que los cachés de idempotencia
# de D44: la interfaz recuerda qué pintó para no repintarlo, y todo lo que
# recuerda es reconstruible desde el motor.

_rejilla_actual = None          # RejillaCeldas vigente, o None si no hay
_firma_montada = None           # firma_enjambre() con la que se montó
_texturas_celda = {}            # {id_modelo: tag de su textura dinámica}
_claves_pintadas = {}           # {id_modelo: clave QUÍNTUPLE ya pintada}
_geometria_sucia = True         # ¿hay que recalcular rectángulos y redibujar?

_seleccion_pintada = None       # modelo_seleccionado con el que se dibujaron
                                # los bordes; None = todavía ninguno
_medida_pintada = None          # (ancho_util, alto_franja) con la que se
                                # construyó la rejilla vigente (I25);
                                # None = todavía ninguna

TAG_DRAWLIST_ENJAMBRE = "drawlist_enjambre"
TAG_REGISTRO_CELDAS = "registro_texturas_celdas"
TAG_HANDLERS_ENJAMBRE = "handlers_enjambre"


def marcar_geometria_sucia():
    """Marca que los rectángulos de la rejilla hay que recalcularlos.

    DOS LLAMADORES, y conviene tenerlos contados: `al_redimensionar`, que es el
    callback de resize, y `_cb_clic_enjambre`, que la reusa para que el borde
    grueso de la selección se mueva sin esperar a la época siguiente. Durante
    un tiempo este docstring dijo que la llamaba el redimensionado y NADIE más,
    y era falso desde que el clic existe.

    No es una errata sin consecuencias: es el modo de fallo de I24 —el
    razonamiento en un sitio y la decisión en otro— y llegó a costar tiempo. Al
    investigar I25 el síntoma era que un clic SOBRE una celda corregía la
    rejilla y un clic en el HUECO no, que es exactamente lo que produce el
    segundo llamador junto con la guarda de `celda_en_punto`; este docstring
    invitaba a descartarlo justo cuando había que mirarlo.

    No recalcula ni redibuja aquí a propósito: el callback de resize se dispara
    muchas veces por segundo mientras se arrastra el borde, y redibujar en cada
    disparo haría el trabajo veinte veces para el mismo resultado. Marcando y
    dejando que el bucle lo recoja, veinte eventos se coalescen en UN
    redibujado.

    ⚠️ DESDE I25 EL REDIMENSIONADO YA NO DEPENDE DE ESTA MARCA para corregirse.
    El bloque (2-ter) de `sincronizar_celdas` compara la medida actual contra
    la que se pintó y marca por su cuenta, porque esta marca llegaba un
    fotograma ANTES que la medida nueva y se consumía en vano. La marca sigue
    haciendo falta —coalesce la ráfaga de eventos y cubre el clic—, pero ya no
    es lo único que puede corregir la rejilla.

    Es la filosofía de D44 aplicada a la rejilla: primero se mueve el estado,
    después se pinta.
    """
    global _geometria_sucia
    _geometria_sucia = True


def _cb_clic_enjambre(sender, app_data, user_data):
    """Clic sobre la lista de dibujo del enjambre: traduce el punto a índice de
    celda y selecciona ese modelo.

    ESTE ES EL CONSUMIDOR de `visual.celda_en_punto`, escrita y verificada en
    el primer commit de §4.3.b y sin usar hasta ahora. Y es lo que hace
    VERDADERA la afirmación de D71: el dibujo y el clic leen LOS MISMOS
    rectángulos, los que devolvió `calcular_rejilla` y que viven en
    `_rejilla_actual`. Aquí NO se recalcula geometría — recalcularla sería
    crear una segunda fuente que puede discrepar de la primera sin que nadie
    lo note, que es justo el modo de fallo que D71 elimina.

    Un clic que no cae en ninguna celda —el hueco entre dos, la banda del
    rótulo, o fuera de la fila— devuelve None y NO HACE NADA: ni selecciona ni
    imprime. Avisar de un clic en el vacío convertiría el uso normal del panel
    en ruido de consola.
    """
    if _rejilla_actual is None:
        return

    x, y = dpg.get_drawing_mouse_pos()
    indice = visual.celda_en_punto(_rejilla_actual, int(x), int(y))
    if indice is None:
        return

    orq.seleccionar_modelo(orq.motor.modelos[indice]["id"])
    # El borde grueso tiene que moverse YA, sin esperar a la época siguiente.
    # Se reusa la marca de geometría sucia en vez de inventar un camino nuevo:
    # el que existe ya redibuja los rectángulos, y redibujar tres u ocho es
    # gratis frente a la alternativa de una segunda ruta que mantener.
    marcar_geometria_sucia()


def _destruir_rejilla():
    """Borra la lista de dibujo y las texturas de la rejilla anterior."""
    global _rejilla_actual
    if dpg.does_item_exist(TAG_DRAWLIST_ENJAMBRE):
        dpg.delete_item(TAG_DRAWLIST_ENJAMBRE)
    if dpg.does_item_exist(TAG_REGISTRO_CELDAS):
        dpg.delete_item(TAG_REGISTRO_CELDAS)
    if dpg.does_item_exist(TAG_HANDLERS_ENJAMBRE):
        dpg.delete_item(TAG_HANDLERS_ENJAMBRE)
    _texturas_celda.clear()
    _claves_pintadas.clear()
    _rejilla_actual = None


def _medir_franja():
    """Mide Panel 1 y devuelve (ancho_util, alto_franja), o None si todavía no
    se puede medir.

    El ancho útil NO es el ancho del panel: se le descuenta
    config.MARGEN_INTERIOR_PANEL por el relleno y el borde del child_window,
    que es un valor SUPUESTO y no medido — ver su comentario en config.py. El
    alto de la franja es la fracción de D68 sobre el alto del panel.

    Mismo recurso que ya usa _ajustar_spacer_barra con el grupo de la barra:
    preguntarle a dpg por el tamaño real en vez de recalcularlo a partir del
    viewport, que daría el tamaño PEDIDO y no el concedido.
    """
    if not dpg.does_item_exist(config.TAG_PANEL1):
        return None
    ancho_panel, alto_panel = dpg.get_item_rect_size(config.TAG_PANEL1)
    if ancho_panel <= 0 or alto_panel <= 0:
        return None
    ancho_util = int(ancho_panel) - config.MARGEN_INTERIOR_PANEL
    alto_franja = int(alto_panel * config.FRACCION_FRANJA_ENJAMBRE)
    return ancho_util, alto_franja


def _clave_celda(modelo_dict):
    """Clave de repintado de UNA celda — textura, rótulo Y BARRA, la misma
    para las tres. SÉXTUPLE desde D84; era quíntuple, y antes triple.

    Devolver una sola clave para las dos cosas ES el mecanismo del invariante:
    con un único `if` y un único registro, textura y rótulo no pueden pintarse
    en fotogramas distintos ni contradecirse. No es una propiedad que haya que
    vigilar, es una que no se puede violar sin volver a partir la clave.

    QUÉ APORTA CADA CAMPO, Y POR QUÉ NINGUNO SE DEDUCE DE LOS OTROS. Esto está
    escrito con detalle a propósito: el comentario de `grad_cam_recibido` en
    enjambre.py ya explicaba el caso del cuarto campo con estas mismas palabras
    —y llevaba razón—, pero la clave no lo usaba. El fallo duró porque el
    razonamiento vivía en un sitio y la decisión en otro. Que los dos digan lo
    mismo es la mitad del arreglo.

    (1) token_visual — INVALIDACIÓN GLOBAL (D50). Reiniciar no cambia la época
        (vuelve a 0, que puede ser el valor que ya había) pero sí sube el
        token. Sin este campo, un reinicio no repintaría nada.
    (2) grad_cam_epoca — EL AVANCE. Es la época EFECTIVA de ESE modelo (D51),
        no la del enjambre: un modelo terminado se queda congelado en su última
        época sana mientras los demás avanzan.
    (3) imagen_activa_idx — LA IMAGEN DEL CARRETE. Un clic en el carrete no
        mueve ni el token ni la época, y el mapa entero cambia.
    (4) grad_cam_recibido — ¿HA LLEGADO ALGO? NO se deduce de la época: esa
        época vale 0 al nacer el modelo, y una celda que FALLA en la época 0 la
        deja también en 0. Los dos casos darían el mismo número y son cosas
        distintas — es literalmente lo que dice enjambre.py. Sin este campo,
        el primer paquete del arranque no repinta: medido, con la celda
        pintada en (1, 0, 0), aplicar un paquete de época 0 la deja en
        (1, 0, 0), y la celda se queda en negro con "esperando" hasta la época
        siguiente. En reposo, para siempre.
    (5) grad_cam_actual is None — ¿TRAJO MAPA? NO se deduce de (4): con la
        celda fallida `recibido` también es True. Cierra el caso de DOS
        PAQUETES EN LA MISMA ÉPOCA, que existe por D75 — un clic en otra celda
        mueve la clave de petición y el hilo visual recalcula con el mismo
        token, la misma época y la misma imagen. Si la celda falló en el
        primero y no en el segundo, sin este campo la clave no se movería y la
        celda se quedaría en "sin mapa" con el mapa ya disponible.

    HACEN FALTA LOS DOS BOOLEANOS, no uno. Los estados de una celda son TRES
    —no ha llegado nada, llegó y falló, llegó bien— y el mapa es nulo en los
    dos primeros, así que un solo booleano no los separa.

    ALTERNATIVA RECHAZADA, y conviene que quede dicha porque es de las que se
    proponen solas: sustituir los dos booleanos por UN campo de tres valores
    calculado por una función compartida con visual.texto_rotulo, que ya
    distingue esos mismos tres estados. Es más elegante y ataría el rótulo y la
    clave a una sola definición. Se rechaza porque una clave de caché tiene que
    ser TONTA Y LOCAL: si dependiera de una función de presentación, cualquier
    refactor del texto cambiaría EN SILENCIO cuándo se repinta la celda, y ese
    acoplamiento no se ve al leer ninguno de los dos lados.

    (6) estado — CÓMO LE FUE AL MODELO (D84). Es el que pinta la mitad
        IZQUIERDA de la barra de estado. La mitad DERECHA ya la cubrían (4) y
        (5), que miran si llegó el paquete y si el mapa es nulo, pero el estado
        del modelo no lo cubría ninguno de los cinco: converger no mueve la
        época efectiva, ni la imagen del carrete, ni el token. Sin este campo,
        un modelo que converge no repintaría su barra hasta que cambiara otra
        cosa, y en reposo podría no cambiar nunca.

        Lo escribe el HILO DE ENTRENAMIENTO y se lee aquí, en el principal. No
        es un acceso nuevo ni hace falta sincronización: app.py ya lo lee desde
        el hilo principal en `_imprimir_cabecera` y en `_motivo_terminacion`.

    ⚠️ SUPOSICIÓN EXPLÍCITA, NO PROPIEDAD ESTRUCTURAL. La quíntuple cierra la
    transición mapa↔sin mapa dentro de una época, pero NO vería un segundo
    paquete que trajera mapa bueno con una probabilidad DISTINTA: los cinco
    campos serían idénticos. Hoy no puede ocurrir porque el cálculo es
    determinista — mismo snapshot, misma imagen y misma clase objetivo dan el
    mismo Grad-CAM—, y eso es una propiedad DEL CÁLCULO, no de la clave. El día
    que entre aleatoriedad en el camino visual (dropout en evaluación, una
    muestra al azar, cualquier no-determinismo de GPU que llegue al argmax)
    esta suposición deja de valer y nada avisará.
    """
    return (estados.app.token_visual,
            modelo_dict["grad_cam_epoca"],
            orq.motor.imagen_activa_idx,
            modelo_dict["grad_cam_recibido"],
            modelo_dict["grad_cam_actual"] is None,
            modelo_dict["estado"])


def _dibujar_rotulo(celda, modelo_dict):
    """Dibuja las dos líneas del rótulo de UNA celda, borrando antes las de la
    pasada anterior. Todo lo que decide QUÉ dice y DÓNDE va está en visual.py:
    aquí se extraen los datos, se llama y se dibuja.

    NO RECALCULA GEOMETRÍA. El rectángulo de la banda son los campos rot_* de
    la celda, y las coordenadas de cada línea salen de
    visual.posicion_lineas_rotulo. Ni una suma paralela — es D71 aplicado a lo
    que se pinta.

    LOS TAGS SON NECESARIOS, y no un adorno. Un draw_text es hijo del drawlist
    y no se puede "actualizar": o se reemplaza o se acumula encima del
    anterior, y el texto viejo asomando bajo el nuevo es ilegible sin ser un
    error. Con tag por modelo y línea, cada repintado borra exactamente lo
    suyo.

    ⚠️ EL COLOR REPITE LA PARTICIÓN QUE texto_rotulo YA HACE, y es una deuda
    consciente: "esperando" y "sin mapa" son AUSENCIAS y van atenuadas, pero
    texto_rotulo devuelve dos cadenas y no dice cuál de los tres casos produjo.
    Comparar linea1 con las constantes de config funcionaría hoy y sería frágil
    —bastaría una clase que se llamase igual—, así que se repite la condición.
    La forma de cerrarlo sería que texto_rotulo devolviera también el caso, y
    eso toca visual.py, que está fuera del alcance de este commit.
    """
    modelo_id = modelo_dict["id"]
    nombres = orq.motor.nombres_clase

    # Guarda de arranque. Ver el comentario de sincronizar_celdas sobre por qué
    # hoy no es alcanzable y por qué se pone igualmente.
    if nombres is None:
        raise RuntimeError(
            f"_dibujar_rotulo: motor.nombres_clase es None con el enjambre ya "
            f"montado (modelo id={modelo_id}). app.cargar_dataset() lo llena "
            f"ANTES de que regenerar_enjambre() cree motor.modelos, y sin "
            f"modelos no hay rejilla que dibujar, así que llegar aquí con None "
            f"significa que ese orden se rompió — un cambio de dataset que "
            f"falle a medias es el camino previsto (§7.4). Sin esta guarda el "
            f"fallo sería un TypeError dentro de visual.texto_rotulo, en el "
            f"bucle de render y sin decir de dónde viene.")

    recibido = modelo_dict["grad_cam_recibido"]
    resultado = modelo_dict["grad_cam_actual"]
    linea1, linea2 = visual.texto_rotulo(
        recibido, resultado, modelo_dict["grad_cam_epoca"], nombres)
    (p1, p2) = visual.posicion_lineas_rotulo(celda, linea1, linea2)

    atenuado = (not recibido) or (resultado is None)
    color = config.COLOR_ATENUADO if atenuado else config.COLOR_TEXTO

    for tag, texto, pos in ((f"rotulo_l1_{modelo_id}", linea1, p1),
                            (f"rotulo_l2_{modelo_id}", linea2, p2)):
        if dpg.does_item_exist(tag):
            dpg.delete_item(tag)
        # La cadena vacía NO se dibuja: un draw_text de "" es un item más que
        # mantener, borrar y contar, sin un solo píxel a cambio.
        if not texto:
            continue
        dpg.draw_text(pos, texto, size=config.TAM_TEXTO_ROTULO, color=color,
                      tag=tag, parent=TAG_DRAWLIST_ENJAMBRE)


def _dibujar_barra_estado(celda, modelo_dict):
    """Dibuja las dos mitades de la barra de estado de UNA celda, borrando
    antes las de la pasada anterior.

    QUÉ DICE CADA MITAD. La izquierda, cómo le fue al MODELO; la derecha, cómo
    le fue al CANAL VISUAL de esa celda. Los colores los deciden
    `visual.color_barra_modelo` y `visual.color_barra_celda`, y la regla que
    comparten está escrita allí: callar por defecto.

    NO RECALCULA GEOMETRÍA. Los tres rectángulos salen de los campos barra_*
    de la celda, que `visual.calcular_rejilla` ya resolvió. Es D71 aplicado a
    lo que se pinta, igual que en el rótulo.

    RECTÁNGULOS MACIZOS. `fill` y `color` con el mismo valor: `fill` pinta el
    interior y `color` el contorno, y con `fill` solo quedaría un borde blanco
    de un píxel alrededor —el defecto de `color` es blanco opaco—. El defecto
    de `fill` es (0, 0, 0, -255), un centinela de "sin relleno" y no un negro.

    LA MITAD DERECHA PUEDE NO EXISTIR. Cuando `color_barra_celda` devuelve
    None, su tag se borra y no se crea nada: misma regla que el rótulo con la
    cadena vacía. Un rectángulo transparente sería un item más que mantener,
    borrar y contar, sin un solo píxel a cambio.
    """
    modelo_id = modelo_dict["id"]
    color_izq = visual.color_barra_modelo(modelo_dict["estado"])
    color_der = visual.color_barra_celda(
        modelo_dict["grad_cam_recibido"],
        modelo_dict["grad_cam_actual"] is None)

    for tag, x_ini, x_fin, color in (
            (f"barra_izq_{modelo_id}", celda.barra_x0,
             celda.barra_x_izq_fin, color_izq),
            (f"barra_der_{modelo_id}", celda.barra_x_der_ini,
             celda.barra_x1, color_der)):
        if dpg.does_item_exist(tag):
            dpg.delete_item(tag)
        if color is None:
            continue
        dpg.draw_rectangle((x_ini, celda.barra_y0), (x_fin, celda.barra_y1),
                           color=color, fill=color,
                           tag=tag, parent=TAG_DRAWLIST_ENJAMBRE)


def sincronizar_celdas():
    """Monta, redimensiona y refresca la rejilla del enjambre. La llama
    main.py UNA VEZ POR FRAME, en el segundo tiempo — el de pintar.

    Idempotente: si nada ha cambiado, no toca dpg. Los tres motivos por los que
    sí hace algo están separados a propósito, porque cuestan cosas distintas:

    - cambia la FIRMA del enjambre → reconstrucción completa, texturas
      incluidas. Es lo caro, y solo pasa al cambiar de módulo o de dataset.
    - la GEOMETRÍA está sucia → se recalculan rectángulos y se redibuja, pero
      las texturas NO se tocan: son de resolución nativa y el escalado lo hace
      el widget, así que redimensionar la ventana no obliga a recrear ninguna.
    - cambia la CLAVE QUÍNTUPLE de un modelo (D73 revisada en §4.3.c) → se
      recompone solo esa celda, textura y rótulo a la vez.

    Conserva las guardas does_item_exist, como sincronizar_controles y
    sincronizar_notificacion: esto puede correr antes de que los tags existan.

    motor.nombres_clase A None NO ES ALCANZABLE DESDE AQUÍ HOY, y aun así
    _dibujar_rotulo lo comprueba. Lo que sostiene el "no es alcanzable" son
    cuatro hechos del disco, no la costumbre: (1) cargar_dataset() es el único
    que escribe nombres_clase; (2) arrancar() lo llama ANTES de
    regenerar_enjambre(), que es el único que crea motor.modelos; (3) esta
    función vuelve temprano si firma_enjambre() es None, y lo es sin modelos;
    y (4) las dos llamadas de arrancar() corren seguidas en el hilo principal,
    sin que el render loop pueda meter un frame entre medias.

    El cuarto hecho es el que caduca. Hoy NO EXISTE ningún control de cambio de
    dataset —estados.app.dataset se fija en el constructor y nadie lo mueve—,
    pero §7.4 de la spec ya lo describe, y ese día cargar_dataset() correrá con
    un enjambre montado. Si fallara a medias dejaría el carrete del dataset
    nuevo con los nombres del viejo, o con None. Por eso la guarda se pone
    ahora, mientras es barata.
    """
    global _rejilla_actual, _firma_montada, _geometria_sucia
    global _seleccion_pintada, _medida_pintada

    if not dpg.does_item_exist(config.TAG_PANEL1):
        return

    # (1) ¿Hay enjambre? En los primeros frames NO lo hay, y eso es normal:
    # app.arrancar() se llama con la ventana ya visible.
    firma = orq.firma_enjambre()
    if firma is None:
        return

    lado_nativo = firma[3]
    if not lado_nativo:
        return

    # (2) La firma cambió: reconstrucción completa.
    if firma != _firma_montada:
        _destruir_rejilla()

        negro = visual.textura_negra(lado_nativo)
        with dpg.texture_registry(tag=TAG_REGISTRO_CELDAS):
            for modelo_dict in orq.motor.modelos:
                tag = f"tex_celda_{modelo_dict['id']}"
                dpg.add_dynamic_texture(lado_nativo, lado_nativo, negro,
                                        tag=tag)
                _texturas_celda[modelo_dict["id"]] = tag

        dpg.add_drawlist(width=1, height=1, tag=TAG_DRAWLIST_ENJAMBRE,
                         parent=config.TAG_PANEL1)

        # El clic va sobre la LISTA DE DIBUJO entera, no sobre cada celda: las
        # celdas son primitivas de dibujo, no widgets, y no tienen manejadores
        # propios. Es lo que D71 pedía de todas formas — una sola lista, y la
        # geometría resuelta por celda_en_punto.
        with dpg.item_handler_registry(tag=TAG_HANDLERS_ENJAMBRE):
            dpg.add_item_clicked_handler(callback=_cb_clic_enjambre)
        dpg.bind_item_handler_registry(TAG_DRAWLIST_ENJAMBRE,
                                       TAG_HANDLERS_ENJAMBRE)

        _firma_montada = firma
        _geometria_sucia = True
        _claves_pintadas.clear()
        _seleccion_pintada = None
        # Una rejilla destruida no tiene medida pintada. Sin esto, la
        # comparación de (2-ter) creería que la rejilla nueva ya se construyó
        # con la medida vigente.
        _medida_pintada = None

    # (2-bis) La selección cambió sin pasar por el clic. Ocurre al Reiniciar,
    # que devuelve modelo_seleccionado a 0 (regenerar_enjambre): sin esto, el
    # borde grueso se quedaría en la celda vieja hasta que otra cosa marcase la
    # geometría sucia, y podría no ocurrir nunca en reposo. El clic ya marca
    # por su cuenta; esto cubre a todos los demás escritores, presentes y
    # futuros, sin que tengan que acordarse.
    if orq.motor.modelo_seleccionado != _seleccion_pintada:
        _geometria_sucia = True

    # (2-ter) LA MEDIDA CAMBIÓ SIN QUE NADIE MARCARA — I25. El redimensionado
    # marca la geometría sucia en el MISMO fotograma en que pide los tamaños
    # nuevos con configure_item, pero `_medir_franja` pregunta por el tamaño
    # CONCEDIDO —a propósito, ver su docstring— y el concedido va exactamente
    # UN FOTOGRAMA por detrás del pedido. Está MEDIDO, no supuesto. Así que el
    # bloque (3) recalculaba con las medidas VIEJAS, ponía la marca a False, y
    # la medida buena llegaba al fotograma siguiente sin nadie que marcase: la
    # rejilla se quedaba del tamaño anterior PARA SIEMPRE. Solo la corregía un
    # clic SOBRE una celda, porque ese marca; uno en el hueco no.
    #
    # SE COMPARA EN VEZ DE ESPERAR UN FOTOGRAMA. Esperar ataría el arreglo a
    # que el desfase sea de uno, que es lo que hoy se mide pero no algo que
    # Dear PyGui prometa. Comparar funciona con cualquier desfase, y también
    # cuando el gestor de ventanas concede algo distinto de lo que se pidió —
    # que es un caso que `configure_item` no puede descartar.
    #
    # ES EL PATRÓN DEL BLOQUE (2-bis), y por su misma razón. Aquel cubre a los
    # escritores de la selección que no se acuerdan de marcar; aquí el que no
    # se acuerda es el gestor de ventanas, que ni siquiera podría.
    #
    # SI NO SE PUEDE MEDIR NO SE HACE NADA. El bloque (3) ya tiene su propio
    # camino para eso —vuelve con la marca PUESTA, para reintentar al fotograma
    # siguiente— y decidir lo mismo en dos sitios es la forma en que los dos
    # acaban discrepando.
    medida_actual = _medir_franja()
    if medida_actual is not None and medida_actual != _medida_pintada:
        _geometria_sucia = True

    # (3) Geometría sucia: recalcular rectángulos y redibujar. Las texturas se
    # conservan; solo cambian los pmin/pmax de cada draw_image.
    if _geometria_sucia:
        medida = _medir_franja()
        if medida is None:
            return
        ancho_util, alto_franja = medida
        n = len(orq.motor.modelos)
        try:
            _rejilla_actual = visual.calcular_rejilla(
                ancho_util, alto_franja, n,
                config.SEPARACION_CELDA, config.LADO_CELDA_MAX,
                config.ALTO_ROTULO_CELDA, config.ALTO_BARRA_ESTADO,
                config.HUECO_MITADES_BARRA)
        except RuntimeError as e:
            # La rejilla no cabe. No se dibuja nada, pero se avisa: Panel 1 va
            # sin barra de desplazamiento (no_scrollbar), así que sin este
            # aviso el fallo sería MUDO — las celdas simplemente no estarían.
            print(f"[rejilla] no se puede montar: {e}")
            _rejilla_actual = None
            # SE GUARDA LA MEDIDA QUE FALLÓ, y NO es simetría con el camino de
            # éxito. Sin esta línea la comparación de (2-ter) seguiría siendo
            # cierta en la pasada siguiente —la medida cambió y no consta que
            # se haya atendido—, el bloque volvería a entrar, volvería a fallar
            # y este aviso saldría UNA VEZ POR FOTOGRAMA, decenas por segundo,
            # mientras la ventana siguiera demasiado pequeña. Guardándola sale
            # una vez por cada TAMAÑO distinto que no quepa, que es la
            # frecuencia con la que el aviso informa en vez de estorbar.
            _medida_pintada = medida
            _geometria_sucia = False
            return

        dpg.configure_item(TAG_DRAWLIST_ENJAMBRE,
                           width=ancho_util, height=alto_franja)
        dpg.delete_item(TAG_DRAWLIST_ENJAMBRE, children_only=True)
        # ⚠️ LAS CLAVES SE INVALIDAN AQUÍ porque los RÓTULOS acaban de
        # desaparecer. La textura de una celda sobrevive a este delete_item
        # —vive en el registro de texturas y el draw_image solo la referencia—,
        # pero los draw_text son primitivas HIJAS del drawlist y se han
        # borrado con él. Sin este clear, la clave diría que la celda ya está
        # pintada y el rótulo no se volvería a dibujar: se esfumarían al
        # redimensionar la ventana, en silencio y solo entonces.
        #
        # El precio es un set_value de textura por celda que antes no se hacía,
        # y es despreciable donde está: este bloque solo corre al redimensionar
        # o al cambiar la firma, ya viene coalescido por marcar_geometria_sucia
        # y acaba de recrear el drawlist entero. Pagarlo aquí es lo que permite
        # que textura y rótulo compartan UNA clave, que es lo que garantiza que
        # no se separen.
        _claves_pintadas.clear()
        seleccionado = orq.motor.modelo_seleccionado
        for celda in _rejilla_actual.celdas:
            modelo_dict = orq.motor.modelos[celda.indice]
            modelo_id = modelo_dict["id"]
            dpg.draw_image(_texturas_celda[modelo_id],
                           (celda.x0, celda.y0), (celda.x1, celda.y1),
                           parent=TAG_DRAWLIST_ENJAMBRE)
            # El color sale del DICCIONARIO DEL MODELO, no de una tabla local:
            # _crear_modelo ya lo asigna desde la paleta de §11 del módulo, y
            # duplicarlo aquí crearía dos fuentes que se desincronizan en
            # cuanto una de las dos cambie. Va tal cual, sin conversión: las
            # paletas de config.py ya son tuplas RGBA de enteros 0–255, que es
            # exactamente lo que draw_rectangle espera.
            #
            # Grosores de §7.2: 3 px, y 5 si es el seleccionado. El borde rojo
            # del divergente NO entra aquí — depende del estado del modelo, no
            # de la selección, y va con el anillo de estado en §4.3.c.
            grosor = 5 if modelo_id == seleccionado else 3
            dpg.draw_rectangle((celda.x0, celda.y0), (celda.x1, celda.y1),
                               color=modelo_dict["color"], thickness=grosor,
                               parent=TAG_DRAWLIST_ENJAMBRE)
        _seleccion_pintada = seleccionado
        # La medida CON LA QUE SE CONSTRUYÓ esta rejilla: la que devolvió
        # `_medir_franja` arriba en esta misma pasada, y no una nueva pedida
        # aquí. Es lo que hace que la comparación de (2-ter) signifique "la
        # rejilla está construida con esta medida" y no otra cosa parecida.
        #
        # ⚠️ HOY LA DIFERENCIA NO ES OBSERVABLE, y conviene decirlo en vez de
        # insinuar un peligro que no existe. Volver a medir aquí daría
        # EXACTAMENTE lo mismo, porque `_medir_franja` es idempotente dentro de
        # una pasada: entre aquella llamada y esta línea no ha pasado ningún
        # fotograma. Se comprobó comparando la traza de `_medida_pintada` con y
        # sin ese cambio a lo largo de un redimensionado completo, y salieron
        # idénticas paso por paso. Por eso NINGÚN control negativo cubre esta
        # elección: el mutante que la ejercía era equivalente y se retiró.
        #
        # Se escribe así de todos modos por no descansar en esa idempotencia,
        # que es una propiedad de hoy y no un contrato de nadie.
        _medida_pintada = medida

        _geometria_sucia = False

    if _rejilla_actual is None:
        return

    # (4) El fondo. None es D52 —carrete sin imagen en el índice activo— y no
    # un error: no hay nada que pintar y se vuelve.
    fondo = orq.fondo_carrete()
    if fondo is None:
        return

    lut = visual.LUTS_DISPONIBLES[config.LUT_CAM]

    # (5) Refresco por celda. UNA clave, UN `if`, y textura y rótulo dentro:
    # así es imposible que uno se repinte sin el otro. Con dos claves separadas
    # el invariante había que vigilarlo; con una sola no hay nada que vigilar.
    if len(_rejilla_actual.celdas) != len(orq.motor.modelos):
        raise RuntimeError(
            f"sincronizar_celdas: la rejilla tiene "
            f"{len(_rejilla_actual.celdas)} celdas y el enjambre "
            f"{len(orq.motor.modelos)} modelos. Se emparejan POR POSICIÓN, así "
            f"que un desajuste rotularía cada celda con los datos de otro "
            f"modelo — legible y falso. La firma del enjambre debería haber "
            f"forzado la reconstrucción antes de llegar aquí.")

    for celda, modelo_dict in zip(_rejilla_actual.celdas, orq.motor.modelos):
        modelo_id = modelo_dict["id"]
        clave = _clave_celda(modelo_dict)
        if _claves_pintadas.get(modelo_id) == clave:
            continue

        # ⚠️ TRAMPA: `grad_cam_actual` NO es el array del mapa, es el
        # ResultadoGradCAM ENTERO; el array vive en su atributo `.cam`. El
        # nombre del campo invita al error y casi lo provoca.
        resultado = modelo_dict["grad_cam_actual"]
        if resultado is not None and not hasattr(resultado, "cam"):
            raise RuntimeError(
                f"sincronizar_celdas: grad_cam_actual del modelo "
                f"id={modelo_id} es {type(resultado).__name__} y no un "
                f"ResultadoGradCAM — se esperaba el objeto entero, cuyo array "
                f"2D vive en su atributo .cam. Pasarle a rgba_celda el objeto "
                f"equivocado fallaría DENTRO del bucle de render, que es el "
                f"peor sitio del programa para depurar.")
        mapa = resultado.cam if resultado is not None else None

        rgba = visual.rgba_celda(fondo, mapa, lut, config.ALFA_CAM_MAX,
                                 modelo_dict["grad_cam_recibido"])
        # ⚠️ RESERVA ABIERTA: numpy no lanza aquí en modo sin ventana —
        # comprobado en §4.3.b(4b)—, pero eso NO demuestra que el píxel llegue
        # a la pantalla: sin viewport no hay GPU detrás. Si en la corrida real
        # las celdas salieran NEGRAS, la conversión a lista (`rgba.tolist()`)
        # es el primer sospechoso, antes que la composición.
        dpg.set_value(_texturas_celda[modelo_id], rgba)

        # El rótulo y la barra, en el MISMO paso y bajo la MISMA clave. Que
        # estas tres líneas estén pegadas no es estilo: es el invariante.
        #
        # LA BARRA VA AQUÍ Y NO EN EL BLOQUE DE GEOMETRÍA, y el motivo es que
        # allí solo se repinta al redimensionar la ventana: un modelo que
        # converge no redimensiona nada, y su barra se quedaría del color
        # anterior hasta que alguien tocase el borde. Aquí la mueve el sexto
        # campo de la clave (D84).
        #
        # Y VA DESPUÉS DEL set_value DE LA TEXTURA por el orden de creación en
        # la lista de dibujo: Dear PyGui pinta los hijos en el orden en que se
        # añadieron, así que un rectángulo creado antes que la imagen quedaría
        # DEBAJO y no se vería. La imagen se crea en el bloque de geometría,
        # que ya corrió; estos tags se crean ahora y quedan encima.
        _dibujar_rotulo(celda, modelo_dict)
        _dibujar_barra_estado(celda, modelo_dict)
        _claves_pintadas[modelo_id] = clave


def al_redimensionar(ancho: int, alto: int):
    """Callback de resize con nombre, en vez de la lambda que había: reaplica
    las proporciones de los paneles y MARCA la geometría de la rejilla.

    Las dos cosas, y en este orden. Recalcular la rejilla aquí sería un error:
    esto se dispara muchas veces por segundo al arrastrar el borde, y el bucle
    de render coalesce todos esos eventos en un solo redibujado."""
    recalcular_paneles(ancho, alto)
    marcar_geometria_sucia()


# Último texto pintado en la zona de notificación (D44). None = todavía sin
# sincronizar; "" = notificación oculta.
_ultimo_texto_notif = None


def sincronizar_notificacion():
    """Pinta en Panel 4 la notificación que estados.app tenga registrada y
    muestra u oculta su child_window (D44). estados.notificar() solo escribe
    el texto; el reloj lo lleva estados.actualizar_notificacion().

    La llama main.py una vez por frame. Idempotente: no llama a dpg si el
    texto no cambió. Conserva las guardas does_item_exist."""
    global _ultimo_texto_notif

    texto = estados.app.notificacion_texto
    if texto == _ultimo_texto_notif:
        return
    if not dpg.does_item_exist("txt_notif"):
        return

    dpg.set_value("txt_notif", texto)
    if dpg.does_item_exist("grp_notif_cw"):
        dpg.configure_item("grp_notif_cw", show=bool(texto))
    _ultimo_texto_notif = texto


def construir_zona_notificacion(parent_tag: str, ancho: int):
    """Zona de notificación §9.4 dentro de un panel dado. Oculta por
    defecto (show=False); la muestra sincronizar_notificacion() en el frame
    siguiente a un estados.notificar() (D44)."""
    tema_notif = construir_tema_notificacion()
    with dpg.group(tag="grp_notif_outer", parent=parent_tag):
        with dpg.child_window(tag="grp_notif_cw", width=ancho - 20, height=32,
                              border=True, no_scrollbar=True,
                              show=False) as cw_notif:
            dpg.add_spacer(height=4)
            dpg.add_text("", tag="txt_notif", color=config.COLOR_NOTIF_TEXTO)
    dpg.bind_item_theme(cw_notif, tema_notif)


def construir_ventana_raiz() -> dict:
    """Construye toda la interfaz inicial: tema, logo, barra, cuatro
    paneles vacíos. Devuelve un diccionario con tags y texturas relevantes
    para que main.py pueda seguir poblando los paneles."""

    tema_global = construir_tema_global()
    dpg.bind_theme(tema_global)
    tema_raiz = construir_tema_raiz()

    alto_logo = config.BARRA_H - 28
    datos_logo, ancho_logo, alto_logo = visual.cargar_logo_rgba(alto_logo)
    with dpg.texture_registry():
        tex_logo = dpg.add_static_texture(ancho_logo, alto_logo, datos_logo)

    g = calcular_geometria(config.ANCHO_DEF, config.ALTO_DEF)

    with dpg.window(tag="ventana_raiz", no_title_bar=True, no_move=True,
                    no_resize=True, no_scrollbar=True, no_scroll_with_mouse=True,
                    pos=(0, 0), width=config.ANCHO_DEF,
                    height=config.ALTO_DEF) as ventana_raiz:
        dpg.bind_item_theme(ventana_raiz, tema_raiz)

        construir_barra_global(config.ANCHO_DEF, tex_logo, ancho_logo, alto_logo)
        _ancho_logo_actual["valor"] = ancho_logo

        with dpg.group(horizontal=True):
            construir_panel_vacio(config.TAG_PANEL1, g["ancho_izq"],
                                  g["alto_sup"], "Panel 1 · Enjambre Grad-CAM")
            construir_panel_vacio(config.TAG_PANEL2, g["ancho_der"],
                                  g["alto_sup"], "Panel 2 · Curvas de pérdida")

        with dpg.group(horizontal=True):
            construir_panel_vacio(config.TAG_PANEL3, g["ancho_izq"],
                                  g["alto_inf"], "Panel 3 · Controles")
            construir_panel_vacio(config.TAG_PANEL4, g["ancho_der"],
                                  g["alto_inf"], "Panel 4 · Estadísticas")

    construir_panel3_controles()
    construir_zona_notificacion(config.TAG_PANEL4, g["ancho_der"])

    dpg.set_primary_window("ventana_raiz", True)

    return {
        "ventana_raiz": ventana_raiz,
        "tex_logo": tex_logo,
        "ancho_logo": ancho_logo,
        "alto_logo": alto_logo,
    }
