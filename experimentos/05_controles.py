# Experimento §0.5: patrones de control interactivo de Dear PyGui
# Verifica los cinco patrones usados en Panel 3 de TalleCNN:
# habilitación/deshabilitación, sliders al soltar, checkboxes inmediatos,
# combos, y slider con doble callback (display + acción). Código de sandbox.

import time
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

COLOR_FONDO  = (240, 244, 248, 255)
COLOR_BORDE  = (200, 208, 216, 255)
COLOR_TEXTO  = (51,  51,  51,  255)
COLOR_ATENU  = (120, 130, 140, 255)
COLOR_VERDE  = (29,  158, 117, 255)
COLOR_NARANJ = (232, 131,  42, 255)

# Tags de controles que se habilitan/deshabilitan con el botón Entrenar
TAGS_CONFIG = [
    "slider_epocas",
    "combo_dataset",
    "combo_dispositivo",
    "slider_filtros",
]

# Log de eventos: lista de strings, máx 20 líneas
_log: list[str] = []
MAX_LOG = 20


def _log_evento(descripcion: str):
    ts = time.strftime("%H:%M:%S")
    _log.append(f"[{ts}] {descripcion}")
    if len(_log) > MAX_LOG:
        _log.pop(0)
    # Reconstruir el texto completo del log
    dpg.set_value("txt_log", "\n".join(_log))


# ── PATRÓN 1 — Botón Entrenar / Detener ─────────────────────────────────────

def cb_entrenar(sender, app_data):
    dpg.configure_item("btn_entrenar", enabled=False)
    dpg.configure_item("btn_detener",  enabled=True)
    dpg.configure_item("btn_pausar",   enabled=True)
    for tag in TAGS_CONFIG:
        dpg.configure_item(tag, enabled=False)
    dpg.set_value("txt_estado_p1", "Estado: RUNNING")
    _log_evento("btn_entrenar → RUNNING; controles deshabilitados")


def cb_detener(sender, app_data):
    dpg.configure_item("btn_entrenar", enabled=True)
    dpg.configure_item("btn_detener",  enabled=False)
    dpg.configure_item("btn_pausar",   enabled=False)
    for tag in TAGS_CONFIG:
        dpg.configure_item(tag, enabled=True)
    dpg.set_value("txt_estado_p1", "Estado: IDLE")
    _log_evento("btn_detener → IDLE; controles habilitados")


def cb_pausar(sender, app_data):
    dpg.set_value("txt_estado_p1", "Estado: PAUSED")
    _log_evento("btn_pausar → PAUSED")


# ── PATRÓN 2 — Slider int al soltar ─────────────────────────────────────────

def cb_epocas_soltar(sender, app_data):
    val = dpg.get_value("slider_epocas")
    dpg.set_value("txt_epocas_conf", f"Valor confirmado: {val}")
    _log_evento(f"slider_epocas soltado → {val}  (on_deactivated_after_edit)")


# ── PATRÓN 3 — Checkboxes con callback inmediato ────────────────────────────

def cb_mostrar_test(sender, app_data):
    dpg.set_value("txt_cb_estado",
                  f"Mostrar test={app_data}  |  "
                  f"Log={dpg.get_value('cb_escala_log')}  |  "
                  f"Grad-CAM={dpg.get_value('cb_gradcam')}")
    _log_evento(f"cb_mostrar_test → {app_data}  (inmediato)")


def cb_escala_log(sender, app_data):
    dpg.set_value("txt_cb_estado",
                  f"Mostrar test={dpg.get_value('cb_mostrar_test')}  |  "
                  f"Log={app_data}  |  "
                  f"Grad-CAM={dpg.get_value('cb_gradcam')}")
    _log_evento(f"cb_escala_log → {app_data}  (inmediato)")


def cb_gradcam(sender, app_data):
    dpg.set_value("txt_cb_estado",
                  f"Mostrar test={dpg.get_value('cb_mostrar_test')}  |  "
                  f"Log={dpg.get_value('cb_escala_log')}  |  "
                  f"Grad-CAM={app_data}")
    _log_evento(f"cb_gradcam_activo → {app_data}  (inmediato)")


# ── PATRÓN 4 — Combos ───────────────────────────────────────────────────────

def cb_dataset(sender, app_data):
    dpg.set_value("txt_combo_estado",
                  f"Dataset: {app_data}  |  "
                  f"Disp: {dpg.get_value('combo_dispositivo')}")
    _log_evento(f"combo_dataset → '{app_data}'")


def cb_dispositivo(sender, app_data):
    dpg.set_value("txt_combo_estado",
                  f"Dataset: {dpg.get_value('combo_dataset')}  |  "
                  f"Disp: {app_data}")
    _log_evento(f"combo_dispositivo → '{app_data}'")


# ── PATRÓN 5 — Slider float: display en tiempo real + acción al soltar ───────

def cb_filtros_display(sender, app_data):
    # callback= directo: se llama mientras se arrastra, solo actualiza display
    dpg.set_value("txt_filtros_live", f"{app_data:.2f}×")


def cb_filtros_soltar(sender, app_data):
    # on_deactivated_after_edit: solo al soltar
    val = dpg.get_value("slider_filtros")
    dpg.set_value("txt_filtros_conf", f"Confirmado: {val:.2f}×")
    _log_evento(f"slider_filtros soltado → {val:.2f}  (on_deactivated_after_edit)")


def recalcular_paneles(ancho, alto):
    alto_disp = alto - BARRA_H - 2
    ancho_izq = int(ancho * 0.60)
    ancho_der = ancho - ancho_izq
    alto_sup  = int(alto_disp * 0.65)
    alto_inf  = alto_disp - alto_sup

    dpg.configure_item(TAG_BARRA,  width=ancho,     height=BARRA_H)
    dpg.configure_item(TAG_PANEL1, width=ancho_izq, height=alto_sup)
    dpg.configure_item(TAG_PANEL2, width=ancho_der, height=alto_sup)
    dpg.configure_item(TAG_PANEL3, width=ancho_izq, height=alto_inf)
    dpg.configure_item(TAG_PANEL4, width=ancho_der, height=alto_inf)


def main():
    dpg.create_context()

    # ── Logo ──────────────────────────────────────────────────────────────────
    _ruta = Path(__file__).parent.parent / "Recursos" / "logo_tallecnn.png"
    _img  = Image.open(_ruta).convert("RGBA")
    logo_h = BARRA_H - 16
    logo_w = int(logo_h * _img.width / _img.height)
    _img   = _img.resize((logo_w, logo_h), Image.LANCZOS)
    _data  = np.array(_img).flatten().astype(np.float32) / 255.0
    with dpg.texture_registry():
        tex_logo = dpg.add_static_texture(logo_w, logo_h, _data)

    # ── Tema global ───────────────────────────────────────────────────────────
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
            dpg.add_theme_color(dpg.mvThemeCol_FrameBg,
                                (220, 226, 232, 255), category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_FrameBgHovered,
                                (200, 210, 220, 255), category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_Button,
                                (55, 138, 221, 200),  category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_ButtonHovered,
                                (55, 138, 221, 255),  category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_ButtonActive,
                                (24,  95, 165, 255),  category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_SliderGrab,
                                (55, 138, 221, 255),  category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_CheckMark,
                                (55, 138, 221, 255),  category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_Header,
                                (210, 220, 230, 255), category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_HeaderHovered,
                                (190, 205, 220, 255), category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_PopupBg,
                                (230, 236, 242, 255), category=dpg.mvThemeCat_Core)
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

        # ── Barra global ──────────────────────────────────────────────────────
        with dpg.child_window(tag=TAG_BARRA, width=ancho_def, height=BARRA_H,
                              border=True, no_scrollbar=True):
            dpg.add_spacer(height=(BARRA_H - logo_h) // 2)
            with dpg.group(horizontal=True):
                dpg.add_spacer(width=16)
                dpg.add_text("— experimento §0.5: controles interactivos",
                             color=(100, 100, 140, 255))
                dpg.add_spacer(width=ancho_def - logo_w - 370 - 24)
                dpg.add_image(tex_logo, width=logo_w, height=logo_h)

        # ── Fila superior ─────────────────────────────────────────────────────
        with dpg.group(horizontal=True):

            # Panel 1 (izq, sup): patrones 1, 2, 3
            with dpg.child_window(tag=TAG_PANEL1, width=ancho_izq0,
                                  height=alto_sup0, border=True,
                                  no_scrollbar=True, no_scroll_with_mouse=True):
                dpg.add_spacer(height=8)
                dpg.add_text(" Controles (patrones 1–3)", color=COLOR_TEXTO)
                dpg.add_separator()

                # ── Patrón 1 ─────────────────────────────────────────────────
                dpg.add_spacer(height=10)
                dpg.add_text("  Patrón 1 — Habilitación/deshabilitación",
                             color=COLOR_ATENU)
                dpg.add_spacer(height=6)
                with dpg.group(horizontal=True):
                    dpg.add_spacer(width=12)
                    dpg.add_button(tag="btn_entrenar", label="Entrenar",
                                   callback=cb_entrenar, width=100)
                    dpg.add_spacer(width=6)
                    dpg.add_button(tag="btn_pausar", label="Pausar",
                                   callback=cb_pausar,
                                   width=100, enabled=False)
                    dpg.add_spacer(width=6)
                    dpg.add_button(tag="btn_detener", label="Detener",
                                   callback=cb_detener,
                                   width=100, enabled=False)
                dpg.add_spacer(height=4)
                with dpg.group(horizontal=True):
                    dpg.add_spacer(width=12)
                    dpg.add_text("Estado: IDLE", tag="txt_estado_p1",
                                 color=COLOR_VERDE)

                dpg.add_spacer(height=14)
                dpg.add_separator()

                # ── Patrón 2 ─────────────────────────────────────────────────
                dpg.add_spacer(height=10)
                dpg.add_text("  Patrón 2 — Slider int: callback al soltar",
                             color=COLOR_ATENU)
                dpg.add_spacer(height=6)
                with dpg.group(horizontal=True):
                    dpg.add_spacer(width=12)
                    dpg.add_slider_int(
                        tag="slider_epocas",
                        label="Épocas máx.",
                        default_value=100,
                        min_value=10, max_value=500,
                        width=260,
                    )
                with dpg.item_handler_registry() as hr_epocas:
                    dpg.add_item_deactivated_after_edit_handler(
                        callback=cb_epocas_soltar)
                dpg.bind_item_handler_registry("slider_epocas", hr_epocas)
                dpg.add_spacer(height=4)
                with dpg.group(horizontal=True):
                    dpg.add_spacer(width=12)
                    dpg.add_text("Valor confirmado: 100",
                                 tag="txt_epocas_conf", color=COLOR_ATENU)

                dpg.add_spacer(height=14)
                dpg.add_separator()

                # ── Patrón 3 ─────────────────────────────────────────────────
                dpg.add_spacer(height=10)
                dpg.add_text("  Patrón 3 — Checkboxes con callback inmediato",
                             color=COLOR_ATENU)
                dpg.add_spacer(height=6)
                with dpg.group(horizontal=True):
                    dpg.add_spacer(width=12)
                    dpg.add_checkbox(tag="cb_mostrar_test",
                                     label="Mostrar test",
                                     default_value=False,
                                     callback=cb_mostrar_test)
                    dpg.add_spacer(width=16)
                    dpg.add_checkbox(tag="cb_escala_log",
                                     label="Escala log",
                                     default_value=False,
                                     callback=cb_escala_log)
                    dpg.add_spacer(width=16)
                    dpg.add_checkbox(tag="cb_gradcam",
                                     label="Grad-CAM activo",
                                     default_value=True,
                                     callback=cb_gradcam)
                dpg.add_spacer(height=4)
                with dpg.group(horizontal=True):
                    dpg.add_spacer(width=12)
                    dpg.add_text(
                        "Mostrar test=False  |  Log=False  |  Grad-CAM=True",
                        tag="txt_cb_estado", color=COLOR_ATENU)

            # Panel 2 (der, sup): patrones 4 y 5
            with dpg.child_window(tag=TAG_PANEL2, width=ancho_der0,
                                  height=alto_sup0, border=True,
                                  no_scrollbar=True, no_scroll_with_mouse=True):
                dpg.add_spacer(height=8)
                dpg.add_text(" Controles (patrones 4–5)", color=COLOR_TEXTO)
                dpg.add_separator()

                # ── Patrón 4 ─────────────────────────────────────────────────
                dpg.add_spacer(height=10)
                dpg.add_text("  Patrón 4 — Combos/selectores",
                             color=COLOR_ATENU)
                dpg.add_spacer(height=6)
                with dpg.group(horizontal=True):
                    dpg.add_spacer(width=12)
                    dpg.add_combo(
                        tag="combo_dataset",
                        items=["Fashion-MNIST", "MNIST",
                               "EMNIST-Letters", "SVHN"],
                        default_value="Fashion-MNIST",
                        label="Dataset",
                        width=180,
                        callback=cb_dataset,
                    )
                dpg.add_spacer(height=6)
                with dpg.group(horizontal=True):
                    dpg.add_spacer(width=12)
                    dpg.add_combo(
                        tag="combo_dispositivo",
                        items=["CPU", "CUDA (auto)"],
                        default_value="CUDA (auto)",
                        label="Dispositivo",
                        width=180,
                        callback=cb_dispositivo,
                    )
                dpg.add_spacer(height=4)
                with dpg.group(horizontal=True):
                    dpg.add_spacer(width=12)
                    dpg.add_text(
                        "Dataset: Fashion-MNIST  |  Disp: CUDA (auto)",
                        tag="txt_combo_estado", color=COLOR_ATENU)

                dpg.add_spacer(height=14)
                dpg.add_separator()

                # ── Patrón 5 ─────────────────────────────────────────────────
                dpg.add_spacer(height=10)
                dpg.add_text("  Patrón 5 — Slider float: display live + acción al soltar",
                             color=COLOR_ATENU)
                dpg.add_spacer(height=6)
                with dpg.group(horizontal=True):
                    dpg.add_spacer(width=12)
                    dpg.add_slider_float(
                        tag="slider_filtros",
                        label="Factor filtros",
                        default_value=1.0,
                        min_value=0.5, max_value=2.0,
                        format="%.2f",
                        width=200,
                        callback=cb_filtros_display,   # display en tiempo real
                    )
                # Handler al soltar para la acción (no interfiere con callback=)
                with dpg.item_handler_registry() as hr_filtros:
                    dpg.add_item_deactivated_after_edit_handler(
                        callback=cb_filtros_soltar)
                dpg.bind_item_handler_registry("slider_filtros", hr_filtros)
                dpg.add_spacer(height=4)
                with dpg.group(horizontal=True):
                    dpg.add_spacer(width=12)
                    dpg.add_text("Live: ", color=COLOR_ATENU)
                    dpg.add_text("1.00×", tag="txt_filtros_live",
                                 color=COLOR_NARANJ)
                    dpg.add_spacer(width=12)
                    dpg.add_text("Confirmado: 1.00×",
                                 tag="txt_filtros_conf", color=COLOR_ATENU)

        # ── Fila inferior ─────────────────────────────────────────────────────
        with dpg.group(horizontal=True):

            # Panel 3 (izq, inf): resumen de estado de todos los controles
            with dpg.child_window(tag=TAG_PANEL3, width=ancho_izq0,
                                  height=alto_inf0, border=True,
                                  no_scrollbar=True, no_scroll_with_mouse=True):
                dpg.add_spacer(height=8)
                dpg.add_text(" Panel 3 — Estado actual de controles",
                             color=COLOR_TEXTO)
                dpg.add_separator()
                dpg.add_spacer(height=8)
                dpg.add_text(
                    "  • Entrenar deshabilita todos los controles de configuración\n"
                    "  • Detener los vuelve a habilitar\n"
                    "  • slider_epocas solo confirma al soltar\n"
                    "  • slider_filtros muestra live Y confirma al soltar\n"
                    "  • Checkboxes y combos disparan inmediatamente\n"
                    "  • Controles deshabilitados NO disparan callbacks",
                    color=COLOR_ATENU)

            # Panel 4 (der, inf): log de eventos
            with dpg.child_window(tag=TAG_PANEL4, width=ancho_der0,
                                  height=alto_inf0, border=True,
                                  no_scrollbar=True, no_scroll_with_mouse=True):
                dpg.add_spacer(height=8)
                dpg.add_text(f" Panel 4 — Log de eventos (máx {MAX_LOG} líneas)",
                             color=COLOR_TEXTO)
                dpg.add_separator()
                dpg.add_spacer(height=6)
                with dpg.group(horizontal=True):
                    dpg.add_spacer(width=8)
                    dpg.add_text("(interactúa con los controles para ver eventos)",
                                 tag="txt_log", color=COLOR_ATENU)

    dpg.set_primary_window("ventana_raiz", True)

    dpg.create_viewport(
        title="TalleCNN — experimento 05: controles interactivos",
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
