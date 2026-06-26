# Experimento §0.2: tema visual oscuro de TalleCNN
# Objetivo: definir dpg.add_theme() con todas las paletas de §11 como constantes
# y verificar que el tema se aplica correctamente sobre el layout de cuatro paneles.

import numpy as np
from pathlib import Path
from PIL import Image
import dearpygui.dearpygui as dpg

# ── Constantes de layout ────────────────────────────────────────────────────
BARRA_H = 60

TAG_BARRA  = "barra_global"
TAG_PANEL1 = "panel1"
TAG_PANEL2 = "panel2"
TAG_PANEL3 = "panel3"
TAG_PANEL4 = "panel4"

# ── Paleta base de la app (tema claro, coherente con 01_layout.py) ──────────
COLOR_FONDO          = (240, 244, 248, 255)  # #f0f4f8 — fondo general
COLOR_BORDE          = (200, 208, 216, 255)  # #c8d0d8 — bordes entre paneles
COLOR_TEXTO          = (51,  51,  51,  255)  # #333333 — texto general
COLOR_GRIS_LOGO      = (136, 135, 128, 255)  # #888780 — "Talle" en el logo
COLOR_NARANJA_LOGO   = (232, 131, 42,  255)  # #E8832A — "CNN" en el logo
COLOR_NOTIF_FONDO    = (255, 248, 225, 230)  # rgba(255,248,225,0.9) — amarillo suave
COLOR_NOTIF_TEXTO    = (85,  85,  85,  255)  # #555555 — texto atenuado tema claro
COLOR_BORDE_ACTIVO   = (255, 255, 255, 255)  # #ffffff — borde imagen activa carrete
COLOR_DIVERGENTE     = (226, 75,  74,  255)  # #E24B4A — borde modelo divergente
COLOR_J_ESTRELLA     = (204, 0,   0,   255)  # #cc0000 — línea J* en Panel 2

# ── §11.1 Kernel — color por tamaño ────────────────────────────────────────
COLOR_KERNEL_3X3     = (55,  138, 221, 255)  # #378ADD — azul
COLOR_KERNEL_5X5     = (232, 131, 42,  255)  # #E8832A — naranja
COLOR_KERNEL_5X7     = (123, 94,  167, 255)  # #7B5EA7 — violeta

# ── §11.2 Filtros — gradiente azul_claro → verde_oscuro ────────────────────
# Los cuatro puntos del gradiente; el valor intermedio se interpola en runtime.
COLOR_FILTROS_X05    = (181, 212, 244, 255)  # #B5D4F4 — azul muy claro (×0.5)
COLOR_FILTROS_X1     = (133, 183, 235, 255)  # #85B7EB — azul claro      (×1)
COLOR_FILTROS_X2     = (55,  138, 221, 255)  # #378ADD — azul            (×2)
COLOR_FILTROS_X4     = (59,  109, 17,  255)  # #3B6D11 — verde oscuro    (×4)

# ── §11.3 Profundidad — color por complejidad creciente ────────────────────
COLOR_PROF_A0        = (136, 135, 128, 255)  # #888780 — gris
COLOR_PROF_A1        = (181, 212, 244, 255)  # #B5D4F4 — azul muy claro
COLOR_PROF_A2        = (133, 183, 235, 255)  # #85B7EB — azul claro
COLOR_PROF_A3        = (55,  138, 221, 255)  # #378ADD — azul (= base)
COLOR_PROF_A4        = (151, 196, 89,  255)  # #97C459 — verde claro
COLOR_PROF_A5        = (59,  109, 17,  255)  # #3B6D11 — verde oscuro

# ── §11.4 Pooling — color por tipo ─────────────────────────────────────────
COLOR_POOL_MAX       = (24,  95,  165, 255)  # #185FA5 — azul
COLOR_POOL_AVG       = (216, 90,  48,  255)  # #D85A30 — coral
COLOR_POOL_NONE      = (29,  158, 117, 255)  # #1D9E75 — verde

# ── §11.5 Variantes — color por combinación ────────────────────────────────
COLOR_VAR_V0         = (136, 135, 128, 255)  # #888780 — gris      (base)
COLOR_VAR_V1         = (55,  138, 221, 255)  # #378ADD — azul      (AE)
COLOR_VAR_V2         = (232, 131, 42,  255)  # #E8832A — naranja   (BN)
COLOR_VAR_V3         = (29,  158, 117, 255)  # #1D9E75 — verde     (Aug)
COLOR_VAR_V4         = (83,  74,  183, 255)  # #534AB7 — violeta   (AE+BN)
COLOR_VAR_V5         = (13,  126, 138, 255)  # #0D7E8A — teal      (AE+Aug)
COLOR_VAR_V6         = (184, 134, 11,  255)  # #B8860B — dorado    (BN+Aug)
COLOR_VAR_V7         = (216, 90,  48,  255)  # #D85A30 — coral     (AE+BN+Aug)

# Paletas agrupadas para iterar en la verificación visual
PALETA_KERNEL    = [COLOR_KERNEL_3X3, COLOR_KERNEL_5X5, COLOR_KERNEL_5X7]
PALETA_FILTROS   = [COLOR_FILTROS_X05, COLOR_FILTROS_X1, COLOR_FILTROS_X2, COLOR_FILTROS_X4]
PALETA_PROF      = [COLOR_PROF_A0, COLOR_PROF_A1, COLOR_PROF_A2,
                    COLOR_PROF_A3, COLOR_PROF_A4, COLOR_PROF_A5]
PALETA_POOL      = [COLOR_POOL_MAX, COLOR_POOL_AVG, COLOR_POOL_NONE]
PALETA_VARIANTES = [COLOR_VAR_V0, COLOR_VAR_V1, COLOR_VAR_V2, COLOR_VAR_V3,
                    COLOR_VAR_V4, COLOR_VAR_V5, COLOR_VAR_V6, COLOR_VAR_V7]

ETIQUETAS_KERNEL    = ["3×3", "5×5", "5×7"]
ETIQUETAS_FILTROS   = ["×0.5\n(4/8)", "×1\n(8/16)", "×2\n(16/32)", "×4\n(32/64)"]
ETIQUETAS_PROF      = ["A0", "A1", "A2", "A3", "A4", "A5"]
ETIQUETAS_POOL      = ["Max 2×2", "Avg 2×2", "Sin pool"]
ETIQUETAS_VARIANTES = ["V0 base", "V1 AE", "V2 BN", "V3 Aug",
                       "V4 AE+BN", "V5 AE+Aug", "V6 BN+Aug", "V7 AE+BN+Aug"]


def recalcular_paneles(ancho, alto):
    alto_disp  = alto - BARRA_H - 2
    ancho_izq  = int(ancho * 0.60)
    ancho_der  = ancho - ancho_izq
    alto_sup   = int(alto_disp * 0.65)
    alto_inf   = alto_disp - alto_sup

    dpg.configure_item(TAG_BARRA,  width=ancho,     height=BARRA_H)
    dpg.configure_item(TAG_PANEL1, width=ancho_izq, height=alto_sup)
    dpg.configure_item(TAG_PANEL2, width=ancho_der, height=alto_sup)
    dpg.configure_item(TAG_PANEL3, width=ancho_izq, height=alto_inf)
    dpg.configure_item(TAG_PANEL4, width=ancho_der, height=alto_inf)


def _franja_paleta(parent, etiquetas, colores, titulo):
    """Renderiza una fila de muestras de color con etiqueta para verificación visual."""
    dpg.add_text(titulo, parent=parent, color=COLOR_TEXTO)
    with dpg.group(parent=parent, horizontal=True):
        for etiq, col in zip(etiquetas, colores):
            with dpg.group(horizontal=False):
                # Rectángulo de color usando draw_list
                with dpg.drawlist(width=44, height=18):
                    dpg.draw_rectangle((1, 1), (43, 17), color=(0,0,0,0), fill=col)
                dpg.add_text(etiq, color=col)
    dpg.add_spacer(height=4, parent=parent)


def main():
    dpg.create_context()

    # ── Tema global claro (coherente con 01_layout.py, §0.2) ────────────────
    with dpg.theme() as tema_global:
        with dpg.theme_component(dpg.mvAll):
            dpg.add_theme_color(dpg.mvThemeCol_WindowBg,
                                COLOR_FONDO, category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_ChildBg,
                                COLOR_FONDO, category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_Border,
                                COLOR_BORDE, category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_Text,
                                COLOR_TEXTO, category=dpg.mvThemeCat_Core)
            # Controles — fondo y hover en gris claro coherente con #f0f4f8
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
                                COLOR_KERNEL_3X3, category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_SliderGrabActive,
                                (24, 95, 165, 255), category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_CheckMark,
                                COLOR_KERNEL_3X3, category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_Header,
                                (210, 220, 230, 255), category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_HeaderHovered,
                                (190, 205, 220, 255), category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_ScrollbarBg,
                                COLOR_FONDO, category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_ScrollbarGrab,
                                (180, 190, 200, 255), category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_TitleBg,
                                COLOR_FONDO, category=dpg.mvThemeCat_Core)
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
                                COLOR_BORDE, category=dpg.mvThemeCat_Core)
    dpg.bind_theme(tema_global)

    # ── Textura del logo (PNG RGBA escalado a la altura de la barra) ─────────
    _ruta_logo = Path(__file__).parent.parent / "Recursos" / "logo_tallecnn.png"
    _img = Image.open(_ruta_logo).convert("RGBA")
    _logo_w_orig, _logo_h_orig = _img.size
    logo_h = BARRA_H - 16
    logo_w = int(logo_h * _logo_w_orig / _logo_h_orig)
    _img   = _img.resize((logo_w, logo_h), Image.LANCZOS)
    _data  = np.array(_img).flatten().astype(np.float32) / 255.0
    with dpg.texture_registry():
        tex_logo = dpg.add_static_texture(logo_w, logo_h, _data)

    ancho_def, alto_def = 1280, 800
    area_h0    = alto_def - BARRA_H
    ancho_izq0 = int(ancho_def * 0.60)
    ancho_der0 = ancho_def - ancho_izq0
    alto_sup0  = int(area_h0 * 0.65)
    alto_inf0  = area_h0 - alto_sup0

    # Tema solo para la ventana raíz: sin padding ni espaciado para scroll cero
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

        # ── Barra global ─────────────────────────────────────────────────────
        with dpg.child_window(tag=TAG_BARRA, width=ancho_def, height=BARRA_H,
                              border=True, no_scrollbar=True):
            dpg.add_spacer(height=(BARRA_H - logo_h) // 2)
            with dpg.group(horizontal=True):
                dpg.add_spacer(width=16)
                dpg.add_text("— verificación de tema visual §0.2",
                             color=(100, 100, 140, 255))
                # Spacer expansivo empuja el logo al extremo derecho
                dpg.add_spacer(width=ancho_def - logo_w - 300 - 24)
                dpg.add_image(tex_logo, width=logo_w, height=logo_h)

        # ── Fila superior ─────────────────────────────────────────────────────
        with dpg.group(horizontal=True):
            # Panel 1: paletas Kernel y Filtros
            with dpg.child_window(tag=TAG_PANEL1, width=ancho_izq0,
                                  height=alto_sup0, border=True,
                                  no_scrollbar=True, no_scroll_with_mouse=True):
                dpg.add_spacer(height=8)
                dpg.add_text(" Panel 1 — Enjambre Grad-CAM", color=COLOR_TEXTO)
                dpg.add_separator()
                dpg.add_spacer(height=6)
                _franja_paleta(TAG_PANEL1,
                               ETIQUETAS_KERNEL, PALETA_KERNEL, "§11.1 Kernel:")
                _franja_paleta(TAG_PANEL1,
                               ETIQUETAS_FILTROS, PALETA_FILTROS, "§11.2 Filtros:")
                dpg.add_spacer(height=8, parent=TAG_PANEL1)
                # Muestras de colores de estado
                dpg.add_text("Colores de estado:", parent=TAG_PANEL1,
                             color=COLOR_TEXTO)
                with dpg.group(parent=TAG_PANEL1, horizontal=True):
                    with dpg.drawlist(width=44, height=18):
                        dpg.draw_rectangle((1,1),(43,17), color=(0,0,0,0),
                                           fill=COLOR_DIVERGENTE)
                    dpg.add_text(" divergente", color=COLOR_DIVERGENTE)
                    dpg.add_spacer(width=12)
                    with dpg.drawlist(width=44, height=18):
                        dpg.draw_rectangle((1,1),(43,17), color=(0,0,0,0),
                                           fill=COLOR_J_ESTRELLA)
                    dpg.add_text(" J*", color=COLOR_J_ESTRELLA)

            # Panel 2: paletas Profundidad y Pooling
            with dpg.child_window(tag=TAG_PANEL2, width=ancho_der0,
                                  height=alto_sup0, border=True,
                                  no_scrollbar=True, no_scroll_with_mouse=True):
                dpg.add_spacer(height=8)
                dpg.add_text(" Panel 2 — Curvas de pérdida", color=COLOR_TEXTO)
                dpg.add_separator()
                dpg.add_spacer(height=6)
                _franja_paleta(TAG_PANEL2,
                               ETIQUETAS_PROF, PALETA_PROF, "§11.3 Profundidad:")
                _franja_paleta(TAG_PANEL2,
                               ETIQUETAS_POOL, PALETA_POOL, "§11.4 Pooling:")

        # ── Fila inferior ─────────────────────────────────────────────────────
        with dpg.group(horizontal=True):
            # Panel 3: variantes + controles de muestra
            with dpg.child_window(tag=TAG_PANEL3, width=ancho_izq0,
                                  height=alto_inf0, border=True,
                                  no_scrollbar=True, no_scroll_with_mouse=True):
                dpg.add_spacer(height=8)
                dpg.add_text(" Panel 3 — Controles", color=COLOR_TEXTO)
                dpg.add_separator()
                dpg.add_spacer(height=6)
                _franja_paleta(TAG_PANEL3,
                               ETIQUETAS_VARIANTES[:4], PALETA_VARIANTES[:4],
                               "§11.5 Variantes (V0–V3):")
                _franja_paleta(TAG_PANEL3,
                               ETIQUETAS_VARIANTES[4:], PALETA_VARIANTES[4:],
                               "§11.5 Variantes (V4–V7):")
                dpg.add_spacer(height=6, parent=TAG_PANEL3)
                # Controles de muestra para verificar el tema
                dpg.add_text(" Controles de muestra:", parent=TAG_PANEL3,
                             color=COLOR_TEXTO)
                with dpg.group(parent=TAG_PANEL3, horizontal=True):
                    dpg.add_spacer(width=8)
                    with dpg.group(horizontal=False):
                        dpg.add_button(label="Entrenar enjambre")
                        dpg.add_spacer(height=4)
                        dpg.add_slider_int(label="épocas máx", default_value=30,
                                           min_value=10, max_value=100, width=160)
                        dpg.add_spacer(height=4)
                        dpg.add_checkbox(label="Mostrar test")

            # Panel 4: estadísticas placeholder con el tema
            with dpg.child_window(tag=TAG_PANEL4, width=ancho_der0,
                                  height=alto_inf0, border=True,
                                  no_scrollbar=True, no_scroll_with_mouse=True):
                dpg.add_spacer(height=8)
                dpg.add_text(" Panel 4 — Estadísticas", color=COLOR_TEXTO)
                dpg.add_separator()
                dpg.add_spacer(height=6)
                dpg.add_text("  Tema claro #f0f4f8 aplicado a los cuatro paneles.",
                             parent=TAG_PANEL4, color=(100, 110, 120, 255))
                dpg.add_text("  Bordes #c8d0d8.", parent=TAG_PANEL4,
                             color=(120, 140, 160, 255))
                dpg.add_spacer(height=8, parent=TAG_PANEL4)
                # Zona de notificación de muestra
                dpg.add_text("  Zona de notificación (§9.4):",
                             parent=TAG_PANEL4, color=COLOR_TEXTO)
                with dpg.theme() as tema_notif:
                    with dpg.theme_component(dpg.mvAll):
                        dpg.add_theme_color(dpg.mvThemeCol_ChildBg,
                                            COLOR_NOTIF_FONDO,
                                            category=dpg.mvThemeCat_Core)
                        dpg.add_theme_color(dpg.mvThemeCol_Border,
                                            (200, 180, 120, 255),
                                            category=dpg.mvThemeCat_Core)
                with dpg.child_window(tag="notif_sample", parent=TAG_PANEL4,
                                      width=ancho_der0 - 20, height=32,
                                      border=True, no_scrollbar=True) as cw_notif:
                    dpg.add_spacer(height=4)
                    dpg.add_text("  Dataset cargado: Fashion-MNIST — 60000 train, 10000 test",
                                 color=COLOR_NOTIF_TEXTO)
                dpg.bind_item_theme(cw_notif, tema_notif)

    dpg.set_primary_window("ventana_raiz", True)

    dpg.create_viewport(
        title="TalleCNN — experimento 02: tema visual",
        width=ancho_def, height=alto_def,
        min_width=1100,  min_height=720,
    )
    dpg.set_viewport_resize_callback(
        lambda s, a, u: recalcular_paneles(a[0], a[1])
    )

    dpg.setup_dearpygui()
    dpg.set_viewport_clear_color(COLOR_FONDO)
    dpg.show_viewport()
    dpg.start_dearpygui()
    dpg.destroy_context()


if __name__ == "__main__":
    main()
