# Estos archivos del directorio experimentos sirven como tutoriales de 
# DearPyGui, para aprender a usarlo y ver ejemplos de código.

# Cada experimento resolvió una pregunta concreta:

# 01_layout.py → cómo hacer resize proporcional
# 02_tema.py → cómo aplicar temas y por qué ChildBg no funciona en group
# 03_texturas.py → cómo actualizar texturas sin recrearlas, y que la LUT cuesta 0.075 ms
# 04_hilo.py → el patrón productor/consumidor con queue.Queue y ciclo de vida limpio
# 05_controles.py → qué controles van en el grupo deshabilitable y cuáles no

import dearpygui.dearpygui as dpg

BARRA_H = 60

TAG_BARRA    = "barra_global"
TAG_PANEL1   = "panel1"
TAG_PANEL2   = "panel2"
TAG_PANEL3   = "panel3"
TAG_PANEL4   = "panel4"

COLOR_FONDO_VIEWPORT = (240, 244, 248, 255) # #f0f4f8
COLOR_BORDE          = (200, 208, 216, 255) # #c8d0d8
COLOR_GRIS           = (85, 85, 85, 255)    # #555555
COLOR_NARANJA        = (232, 131, 42, 255)  # #E8832A


def recalcular_paneles(ancho, alto):
    alto_disponible = alto - BARRA_H - 2

    ancho_izq = int(ancho * 0.60)
    ancho_der = ancho - ancho_izq

    alto_sup = int(alto_disponible * 0.65)
    alto_inf = alto_disponible - alto_sup

    dpg.configure_item(TAG_BARRA,  width=ancho,     height=BARRA_H)
    dpg.configure_item(TAG_PANEL1, width=ancho_izq, height=alto_sup)
    dpg.configure_item(TAG_PANEL2, width=ancho_der, height=alto_sup)
    dpg.configure_item(TAG_PANEL3, width=ancho_izq, height=alto_inf)
    dpg.configure_item(TAG_PANEL4, width=ancho_der, height=alto_inf)


def _label_centrado(tag_parent, texto, ancho, alto):
    char_w, char_h = 7, 13
    pad_x = max(0, (ancho - len(texto) * char_w) // 2)
    pad_y = max(0, (alto  - char_h) // 2)
    with dpg.group(parent=tag_parent):
        dpg.add_spacer(height=pad_y)
        with dpg.group(horizontal=True):
            dpg.add_spacer(width=pad_x)
            dpg.add_text(texto)


def main():
    dpg.create_context()

    # Tema global: fondo viewport y bordes de child_window
    with dpg.theme() as tema_global:
        with dpg.theme_component(dpg.mvAll):
            dpg.add_theme_color(dpg.mvThemeCol_WindowBg,
                                COLOR_FONDO_VIEWPORT, category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_ChildBg,
                                COLOR_FONDO_VIEWPORT, category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_Border,
                                COLOR_BORDE,          category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_Text,
                                (51, 51, 51, 255),    category=dpg.mvThemeCat_Core)
    dpg.bind_theme(tema_global)

    ancho_def, alto_def = 1280, 800
    area_h0    = alto_def - BARRA_H
    ancho_izq0 = int(ancho_def * 0.60)
    ancho_der0 = ancho_def - ancho_izq0
    alto_sup0  = int(area_h0 * 0.65)
    alto_inf0  = area_h0 - alto_sup0

    with dpg.theme() as tema_raiz:
        with dpg.theme_component(dpg.mvWindowAppItem):
            dpg.add_theme_style(dpg.mvStyleVar_WindowPadding, 0, 0,
                                category=dpg.mvThemeCat_Core)
            dpg.add_theme_style(dpg.mvStyleVar_ItemSpacing,   0, 0,
                                category=dpg.mvThemeCat_Core)

    with dpg.window(tag="ventana_raiz", no_title_bar=True, no_move=True,
                    no_resize=True, no_scrollbar=True, no_scroll_with_mouse=True,
                    pos=(0, 0), width=ancho_def, height=alto_def) as ventana_raiz:
        dpg.bind_item_theme(ventana_raiz, tema_raiz)

        # ── Barra global ────────────────────────────────────────────
        with dpg.child_window(tag=TAG_BARRA, width=ancho_def, height=BARRA_H,
                              border=True, no_scrollbar=True):
            dpg.add_spacer(height=18)
            with dpg.theme() as tema_logo:
                with dpg.theme_component(dpg.mvAll):
                    dpg.add_theme_style(dpg.mvStyleVar_ItemSpacing, 0, 0,
                                        category=dpg.mvThemeCat_Core)
            with dpg.group(horizontal=True):
                dpg.add_spacer(width=16)
                with dpg.group(horizontal=True) as grp_logo:
                    dpg.add_text("Talle", color=COLOR_GRIS)
                    dpg.add_text("CNN",   color=COLOR_NARANJA)
                dpg.bind_item_theme(grp_logo, tema_logo)

        # ── Fila superior: Panel 1 (izq) + Panel 2 (der) ───────────
        with dpg.group(horizontal=True):
            with dpg.child_window(tag=TAG_PANEL1, width=ancho_izq0,
                                  height=alto_sup0, border=True,
                                  no_scrollbar=True, no_scroll_with_mouse=True):
                _label_centrado(TAG_PANEL1, "Panel 1", ancho_izq0, alto_sup0)

            with dpg.child_window(tag=TAG_PANEL2, width=ancho_der0,
                                  height=alto_sup0, border=True,
                                  no_scrollbar=True, no_scroll_with_mouse=True):
                _label_centrado(TAG_PANEL2, "Panel 2", ancho_der0, alto_sup0)

        # ── Fila inferior: Panel 3 (izq) + Panel 4 (der) ───────────
        with dpg.group(horizontal=True):
            with dpg.child_window(tag=TAG_PANEL3, width=ancho_izq0,
                                  height=alto_inf0, border=True,
                                  no_scrollbar=True, no_scroll_with_mouse=True):
                _label_centrado(TAG_PANEL3, "Panel 3", ancho_izq0, alto_inf0)

            with dpg.child_window(tag=TAG_PANEL4, width=ancho_der0,
                                  height=alto_inf0, border=True,
                                  no_scrollbar=True, no_scroll_with_mouse=True):
                _label_centrado(TAG_PANEL4, "Panel 4", ancho_der0, alto_inf0)

    dpg.set_primary_window("ventana_raiz", True)

    dpg.create_viewport(
        title="TalleCNN — experimento 01: layout",
        width=ancho_def,  height=alto_def,
        min_width=1100,   min_height=720,
    )

    dpg.set_viewport_resize_callback(
        lambda s, a, u: recalcular_paneles(a[0], a[1])
    )

    dpg.setup_dearpygui()
    dpg.set_viewport_clear_color((240, 244, 248, 255))  # #f0f4f8
    dpg.show_viewport()
    dpg.start_dearpygui()
    dpg.destroy_context()


if __name__ == "__main__":
    main()
