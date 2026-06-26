# Experimento §0.3: texturas actualizables y LUTs en Dear PyGui
# Verifica: add_raw_texture + set_value, LUTs viridis/inferno, aplicación
# vectorizada de LUT a feature map simulado. Código desechable de sandbox.

import time
import numpy as np
from pathlib import Path
from PIL import Image
import dearpygui.dearpygui as dpg

# ── Constantes de layout (igual que 01_layout.py) ──────────────────────────
BARRA_H = 60

TAG_BARRA  = "barra_global"
TAG_PANEL1 = "panel1"
TAG_PANEL2 = "panel2"
TAG_PANEL3 = "panel3"
TAG_PANEL4 = "panel4"

COLOR_FONDO  = (240, 244, 248, 255)
COLOR_BORDE  = (200, 208, 216, 255)
COLOR_TEXTO  = (51,  51,  51,  255)

# ── LUTs viridis e inferno ──────────────────────────────────────────────────
# Puntos de control tomados del código fuente de matplotlib (_cm_listed.py).
# Se interpolan linealmente para producir una tabla (256, 4) RGBA float32 [0,1].
# La interpolación lineal entre estos puntos replica visualmente el colormap
# con suficiente fidelidad para feature maps y Grad-CAMs.

_VIRIDIS_CP = np.array([
    [0.000, 0.267004, 0.004874, 0.329415],
    [0.125, 0.278826, 0.117123, 0.430670],
    [0.250, 0.281412, 0.155834, 0.469201],
    [0.375, 0.221989, 0.339161, 0.550595],
    [0.500, 0.127568, 0.566949, 0.550556],
    [0.625, 0.153364, 0.697275, 0.496005],
    [0.750, 0.369214, 0.788888, 0.382914],
    [0.875, 0.678489, 0.863742, 0.189503],
    [1.000, 0.993248, 0.906157, 0.143936],
], dtype=np.float32)

_INFERNO_CP = np.array([
    [0.000, 0.001462, 0.000466, 0.013866],
    [0.125, 0.116329, 0.047350, 0.272321],
    [0.250, 0.341500, 0.070860, 0.383053],
    [0.375, 0.522128, 0.085015, 0.331800],
    [0.500, 0.718623, 0.214982, 0.330729],
    [0.625, 0.869800, 0.393589, 0.199561],
    [0.750, 0.978422, 0.557937, 0.034931],
    [0.875, 0.986700, 0.726500, 0.215300],
    [1.000, 0.988362, 0.998364, 0.644924],
], dtype=np.float32)


def _construir_lut(puntos_control: np.ndarray) -> np.ndarray:
    """Interpola linealmente los puntos de control a 256 entradas RGBA."""
    t_src = puntos_control[:, 0]
    t_dst = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    lut = np.empty((256, 4), dtype=np.float32)
    for canal in range(3):  # R, G, B
        lut[:, canal] = np.interp(t_dst, t_src, puntos_control[:, canal + 1])
    lut[:, 3] = 1.0  # alpha siempre 1
    return lut


LUT_VIRIDIS = _construir_lut(_VIRIDIS_CP)
LUT_INFERNO = _construir_lut(_INFERNO_CP)


def _aplicar_lut(mapa: np.ndarray, lut: np.ndarray) -> np.ndarray:
    """Aplica una LUT (256,4) a un array 2D [0,1] → RGBA float32 aplanado."""
    indices = (np.clip(mapa, 0.0, 1.0) * 255).astype(np.uint8)
    return lut[indices].flatten()


def _gradiente_radial(n: int = 28) -> np.ndarray:
    """Feature map simulado: gradiente radial [0,1], centro=1, bordes=0."""
    y, x = np.ogrid[:n, :n]
    cy, cx = (n - 1) / 2, (n - 1) / 2
    dist = np.sqrt((x - cx)**2 + (y - cy)**2)
    return np.clip(1.0 - dist / (dist.max() + 1e-8), 0.0, 1.0).astype(np.float32)


def _mapa_aleatorio(n: int = 28) -> np.ndarray:
    """Array 28×28 aleatorio [0,1]."""
    return np.random.rand(n, n).astype(np.float32)


def _mapa_a_rgba_gris(mapa: np.ndarray) -> np.ndarray:
    """Convierte mapa [0,1] a RGBA float32 aplanado en escala de grises."""
    rgba = np.stack([mapa, mapa, mapa, np.ones_like(mapa)], axis=-1)
    return rgba.flatten().astype(np.float32)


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


def main():
    dpg.create_context()

    # ── Carga logo PNG ────────────────────────────────────────────────────────
    _ruta_logo = Path(__file__).parent.parent / "Recursos" / "logo_tallecnn.png"
    _img_logo  = Image.open(_ruta_logo).convert("RGBA")
    _lw_orig, _lh_orig = _img_logo.size
    logo_h = BARRA_H - 16
    logo_w = int(logo_h * _lw_orig / _lh_orig)
    _img_logo = _img_logo.resize((logo_w, logo_h), Image.LANCZOS)
    _data_logo = np.array(_img_logo).flatten().astype(np.float32) / 255.0

    # ── Texturas iniciales ────────────────────────────────────────────────────
    N = 28
    ESCALA = 10   # se muestra a 280×280 px

    mapa_rand   = _mapa_aleatorio(N)
    mapa_radial = _gradiente_radial(N)
    lut_actual  = [LUT_VIRIDIS]  # lista mutable para callback

    datos_rand   = _mapa_a_rgba_gris(mapa_rand)
    datos_radial = _aplicar_lut(mapa_radial, LUT_VIRIDIS)

    # Franjas de verificación: 256 px de ancho × 30 px de alto
    _franja = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    _franja_2d = np.tile(_franja, (30, 1))  # (30, 256)
    datos_viridis = _aplicar_lut(_franja_2d, LUT_VIRIDIS)
    datos_inferno = _aplicar_lut(_franja_2d, LUT_INFERNO)

    with dpg.texture_registry():
        tex_logo    = dpg.add_static_texture(logo_w, logo_h, _data_logo)
        tex_rand    = dpg.add_raw_texture(N, N, datos_rand,
                                          format=dpg.mvFormat_Float_rgba)
        tex_radial  = dpg.add_raw_texture(N, N, datos_radial,
                                          format=dpg.mvFormat_Float_rgba)
        tex_viridis = dpg.add_raw_texture(256, 30, datos_viridis,
                                          format=dpg.mvFormat_Float_rgba)
        tex_inferno = dpg.add_raw_texture(256, 30, datos_inferno,
                                          format=dpg.mvFormat_Float_rgba)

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
            dpg.add_theme_color(dpg.mvThemeCol_Button,
                                (55, 138, 221, 200),  category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_ButtonHovered,
                                (55, 138, 221, 255),  category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_ButtonActive,
                                (24,  95, 165, 255),  category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_CheckMark,
                                (55, 138, 221, 255),  category=dpg.mvThemeCat_Core)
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

    # ── Callbacks ─────────────────────────────────────────────────────────────
    tag_tiempo = "txt_tiempo"
    tag_dims   = "txt_dims"

    def cb_actualizar(sender, app_data):
        nonlocal mapa_rand
        t0 = time.perf_counter()

        mapa_rand = _mapa_aleatorio(N)
        datos = _mapa_a_rgba_gris(mapa_rand)
        dpg.set_value(tex_rand, datos)

        t_lut0 = time.perf_counter()
        datos_r = _aplicar_lut(mapa_radial, lut_actual[0])
        dpg.set_value(tex_radial, datos_r)
        t_lut1 = time.perf_counter()

        t1 = time.perf_counter()
        dpg.set_value(tag_tiempo,
                      f"  LUT + set_value:  {(t_lut1-t_lut0)*1000:.3f} ms\n"
                      f"  Total actualizar: {(t1-t0)*1000:.3f} ms")

    def cb_lut(sender, app_data):
        lut_actual[0] = LUT_VIRIDIS if app_data == "viridis" else LUT_INFERNO
        datos_r = _aplicar_lut(mapa_radial, lut_actual[0])
        dpg.set_value(tex_radial, datos_r)

    # ── Ventana principal ─────────────────────────────────────────────────────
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
                dpg.add_text("— experimento §0.3: texturas y LUTs",
                             color=(100, 100, 140, 255))
                dpg.add_spacer(width=ancho_def - logo_w - 340 - 24)
                dpg.add_image(tex_logo, width=logo_w, height=logo_h)

        # ── Fila superior ─────────────────────────────────────────────────────
        with dpg.group(horizontal=True):

            # Panel 1: textura aleatoria + feature map con LUT
            with dpg.child_window(tag=TAG_PANEL1, width=ancho_izq0,
                                  height=alto_sup0, border=True,
                                  no_scrollbar=True, no_scroll_with_mouse=True):
                dpg.add_spacer(height=8)
                dpg.add_text(" Panel 1 — Texturas", color=COLOR_TEXTO)
                dpg.add_separator()
                dpg.add_spacer(height=8)
                with dpg.group(horizontal=True):
                    dpg.add_spacer(width=16)
                    with dpg.group(horizontal=False):
                        dpg.add_text("Textura aleatoria (gris)", color=COLOR_TEXTO)
                        dpg.add_text("28×28 → mostrada 280×280",
                                     color=(120, 130, 140, 255))
                        dpg.add_spacer(height=4)
                        dpg.add_image(tex_rand,
                                      width=N * ESCALA, height=N * ESCALA)
                    dpg.add_spacer(width=20)
                    with dpg.group(horizontal=False):
                        dpg.add_text("Grad. radial + LUT viridis",
                                     color=COLOR_TEXTO)
                        dpg.add_text("28×28 → mostrada 280×280",
                                     color=(120, 130, 140, 255))
                        dpg.add_spacer(height=4)
                        dpg.add_image(tex_radial,
                                      width=N * ESCALA, height=N * ESCALA)

            # Panel 2: franjas de verificación de LUT
            with dpg.child_window(tag=TAG_PANEL2, width=ancho_der0,
                                  height=alto_sup0, border=True,
                                  no_scrollbar=True, no_scroll_with_mouse=True):
                dpg.add_spacer(height=8)
                dpg.add_text(" Panel 2 — Verificación LUTs", color=COLOR_TEXTO)
                dpg.add_separator()
                dpg.add_spacer(height=16)
                with dpg.group(horizontal=False):
                    dpg.add_spacer(width=8)
                    dpg.add_text("  viridis  (gradiente 0→1, 256 entradas)",
                                 color=COLOR_TEXTO)
                    dpg.add_spacer(height=4)
                    with dpg.group(horizontal=True):
                        dpg.add_spacer(width=8)
                        dpg.add_image(tex_viridis, width=256, height=30)
                    dpg.add_spacer(height=20)
                    dpg.add_text("  inferno  (gradiente 0→1, 256 entradas)",
                                 color=COLOR_TEXTO)
                    dpg.add_spacer(height=4)
                    with dpg.group(horizontal=True):
                        dpg.add_spacer(width=8)
                        dpg.add_image(tex_inferno, width=256, height=30)
                    dpg.add_spacer(height=16)
                    dpg.add_text("  viridis[0]:   ({:.3f}, {:.3f}, {:.3f})".format(
                                     *LUT_VIRIDIS[0, :3]),
                                 color=(120, 130, 140, 255))
                    dpg.add_text("  viridis[255]: ({:.3f}, {:.3f}, {:.3f})".format(
                                     *LUT_VIRIDIS[255, :3]),
                                 color=(120, 130, 140, 255))
                    dpg.add_text("  inferno[0]:   ({:.3f}, {:.3f}, {:.3f})".format(
                                     *LUT_INFERNO[0, :3]),
                                 color=(120, 130, 140, 255))
                    dpg.add_text("  inferno[255]: ({:.3f}, {:.3f}, {:.3f})".format(
                                     *LUT_INFERNO[255, :3]),
                                 color=(120, 130, 140, 255))

        # ── Fila inferior ─────────────────────────────────────────────────────
        with dpg.group(horizontal=True):

            # Panel 3: controles
            with dpg.child_window(tag=TAG_PANEL3, width=ancho_izq0,
                                  height=alto_inf0, border=True,
                                  no_scrollbar=True, no_scroll_with_mouse=True):
                dpg.add_spacer(height=8)
                dpg.add_text(" Panel 3 — Controles", color=COLOR_TEXTO)
                dpg.add_separator()
                dpg.add_spacer(height=12)
                with dpg.group(horizontal=True):
                    dpg.add_spacer(width=16)
                    with dpg.group(horizontal=False):
                        dpg.add_button(label="Actualizar textura aleatoria",
                                       callback=cb_actualizar, width=220)
                        dpg.add_spacer(height=12)
                        dpg.add_text("LUT para gradiente radial:",
                                     color=COLOR_TEXTO)
                        dpg.add_spacer(height=4)
                        dpg.add_combo(["viridis", "inferno"],
                                      default_value="viridis",
                                      callback=cb_lut, width=140)

            # Panel 4: información y tiempos
            with dpg.child_window(tag=TAG_PANEL4, width=ancho_der0,
                                  height=alto_inf0, border=True,
                                  no_scrollbar=True, no_scroll_with_mouse=True):
                dpg.add_spacer(height=8)
                dpg.add_text(" Panel 4 — Diagnóstico", color=COLOR_TEXTO)
                dpg.add_separator()
                dpg.add_spacer(height=8)
                dpg.add_text(
                    f"  Textura aleatoria:  {N}×{N} px, RGBA float32\n"
                    f"  Textura radial:      {N}×{N} px, RGBA float32\n"
                    f"  Franja viridis:     256×30 px\n"
                    f"  Franja inferno:     256×30 px\n"
                    f"  Mostradas a:        {N*ESCALA}×{N*ESCALA} px (×{ESCALA})",
                    tag=tag_dims, color=(120, 130, 140, 255))
                dpg.add_spacer(height=12)
                dpg.add_text("  (presiona Actualizar para ver tiempos)",
                             tag=tag_tiempo, color=(120, 130, 140, 255))

    dpg.set_primary_window("ventana_raiz", True)

    dpg.create_viewport(
        title="TalleCNN — experimento 03: texturas y LUTs",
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
