"""
ui.py — TalleCNN
Construcción de la interfaz: ventana raíz, barra global, cuatro paneles,
tema visual, logo, zona de notificación. Funciones de renderizado que NO
modifican el estado de la app — solo construyen y devuelven referencias.
La lógica de negocio vive en estados.py, motor.py, enjambre.py.
"""

import dearpygui.dearpygui as dpg

import config
import visual
import estados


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
        estados.iniciar_entrenamiento()
    elif estados.app.en_estado(estados.RUNNING):
        estados.detener()
    elif estados.app.en_estado(estados.PAUSED):
        estados.continuar()
    elif estados.app.en_estado(estados.CONVERGED):
        estados.reiniciar()
    _sincronizar_boton_reiniciar()


def cb_boton_reiniciar(sender, app_data):
    """Reinicia el enjambre desde época 0. Disponible en PAUSED (detenido
    a medio entrenamiento) y CONVERGED — inspirado en TalleRNAmulti."""
    estados.reiniciar()
    _sincronizar_boton_reiniciar()


def _sincronizar_boton_reiniciar():
    """El botón Reiniciar solo es visible en PAUSED y CONVERGED."""
    if dpg.does_item_exist("btn_reiniciar"):
        visible = estados.app.en_estado(estados.PAUSED, estados.CONVERGED)
        dpg.configure_item("btn_reiniciar", show=visible)


def cb_epocas_max_soltar(sender, app_data):
    """on_deactivated_after_edit — confirma el valor solo al soltar."""
    if estados.app.en_estado(estados.RUNNING, estados.PAUSED):
        # Cambiar épocas máx. a medio entrenamiento no tiene efecto
        # inmediato; se respeta hasta el próximo reinicio del enjambre.
        estados.notificar(estados.MSG_CAMBIO_IGNORADO)
        dpg.set_value("slider_epocas_max", estados.app.epocas_max)
        return
    estados.app.epocas_max = dpg.get_value("slider_epocas_max")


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
                           show=estados.app.en_estado(estados.PAUSED,
                                                       estados.CONVERGED))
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


def construir_zona_notificacion(parent_tag: str, ancho: int):
    """Zona de notificación §9.4 dentro de un panel dado. Oculta por
    defecto (show=False); estados.notificar() la muestra."""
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
                                  g["alto_sup"], "Panel 1 — Enjambre Grad-CAM")
            construir_panel_vacio(config.TAG_PANEL2, g["ancho_der"],
                                  g["alto_sup"], "Panel 2 — Curvas de pérdida")

        with dpg.group(horizontal=True):
            construir_panel_vacio(config.TAG_PANEL3, g["ancho_izq"],
                                  g["alto_inf"], "Panel 3 — Controles")
            construir_panel_vacio(config.TAG_PANEL4, g["ancho_der"],
                                  g["alto_inf"], "Panel 4 — Estadísticas")

    construir_panel3_controles()
    construir_zona_notificacion(config.TAG_PANEL4, g["ancho_der"])

    dpg.set_primary_window("ventana_raiz", True)

    return {
        "ventana_raiz": ventana_raiz,
        "tex_logo": tex_logo,
        "ancho_logo": ancho_logo,
        "alto_logo": alto_logo,
    }
