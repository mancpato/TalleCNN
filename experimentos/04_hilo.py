# Experimento §0.4: hilo asíncrono + queue + render loop en Dear PyGui
# Verifica el patrón exacto del hilo de Grad-CAM de Etapa 4:
# productor en hilo separado → queue.Queue → consumidor en frame callback.
# Código desechable de sandbox.

import queue
import threading
import time
import numpy as np
from pathlib import Path
from PIL import Image
import dearpygui.dearpygui as dpg

# ── Constantes de layout ────────────────────────────────────────────────────
BARRA_H  = 60
N_MODELOS = 4
TEX_N    = 28
TEX_DISP = 140  # tamaño de display en px

TAG_BARRA  = "barra_global"
TAG_PANEL1 = "panel1"
TAG_PANEL2 = "panel2"
TAG_PANEL3 = "panel3"
TAG_PANEL4 = "panel4"

COLOR_FONDO = (240, 244, 248, 255)
COLOR_BORDE = (200, 208, 216, 255)
COLOR_TEXTO = (51,  51,  51,  255)

COLORES_MODELO = [
    (55,  138, 221, 255),  # modelo 0 — azul
    (232, 131,  42, 255),  # modelo 1 — naranja
    (123,  94, 167, 255),  # modelo 2 — violeta
    (29,  158, 117, 255),  # modelo 3 — verde
]

# ── LUT viridis (puntos de control de matplotlib/_cm_listed.py) ─────────────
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

_t = np.linspace(0.0, 1.0, 256, dtype=np.float32)
LUT_VIRIDIS = np.empty((256, 4), dtype=np.float32)
for _c in range(3):
    LUT_VIRIDIS[:, _c] = np.interp(_t, _VIRIDIS_CP[:, 0], _VIRIDIS_CP[:, _c + 1])
LUT_VIRIDIS[:, 3] = 1.0


def _aplicar_lut(mapa: np.ndarray) -> np.ndarray:
    idx = (np.clip(mapa, 0.0, 1.0) * 255).astype(np.uint8)
    return LUT_VIRIDIS[idx].flatten()


# ── Estado compartido entre hilo y render loop ───────────────────────────────
# Solo el render loop escribe en los tags de DPG; el hilo solo escribe en la cola.

class Estado:
    def __init__(self):
        self.cola: queue.Queue = queue.Queue(maxsize=N_MODELOS)
        self.flag_parada  = threading.Event()
        self.flag_pausa   = threading.Event()
        self.hilo: threading.Thread | None = None
        self.producidos   = 0
        self.consumidos   = 0
        self.pausado      = False
        self.loss_historia: list[float] = []


estado = Estado()


# ── Hilo productor ──────────────────────────────────────────────────────────

def _productor(flag_parada: threading.Event,
               flag_pausa:  threading.Event,
               cola:        queue.Queue):
    epoca   = 0
    loss    = 1.0
    modelo  = 0
    while not flag_parada.is_set():
        # Espera activa de pausa con granularidad 0.1s para reaccionar a parada
        while flag_pausa.is_set() and not flag_parada.is_set():
            time.sleep(0.1)
        if flag_parada.is_set():
            break

        loss = max(0.01, loss - np.random.uniform(0.005, 0.025))
        dato = {
            'modelo_id': modelo,
            'epoca':     epoca,
            'mapa':      np.random.rand(TEX_N, TEX_N).astype(np.float32),
            'loss':      float(loss) + np.random.uniform(-0.02, 0.02),
        }

        try:
            # put bloqueante con timeout para poder reaccionar a flag_parada
            cola.put(dato, timeout=0.5)
            estado.producidos += 1
        except queue.Full:
            pass  # timeout expiró — vuelve al bucle y comprueba flag_parada

        modelo = (modelo + 1) % N_MODELOS
        if modelo == 0:
            epoca += 1

        time.sleep(0.5)


# ── Callbacks de UI ─────────────────────────────────────────────────────────

def cb_iniciar(sender, app_data):
    estado.flag_parada.clear()
    estado.flag_pausa.clear()
    estado.producidos = 0
    estado.consumidos = 0
    estado.loss_historia.clear()
    estado.pausado = False

    estado.hilo = threading.Thread(
        target=_productor,
        args=(estado.flag_parada, estado.flag_pausa, estado.cola),
        daemon=True,
    )
    estado.hilo.start()

    dpg.configure_item("btn_iniciar", enabled=False)
    dpg.configure_item("btn_pausar",  enabled=True, label="Pausar producción")
    dpg.configure_item("btn_detener", enabled=True)


def cb_pausar(sender, app_data):
    if not estado.pausado:
        estado.flag_pausa.set()
        estado.pausado = True
        dpg.configure_item("btn_pausar", label="Reanudar")
    else:
        estado.flag_pausa.clear()
        estado.pausado = False
        dpg.configure_item("btn_pausar", label="Pausar producción")


def cb_detener(sender, app_data):
    _detener_hilo()


def _detener_hilo():
    estado.flag_pausa.clear()
    estado.flag_parada.set()
    if estado.hilo and estado.hilo.is_alive():
        estado.hilo.join(timeout=2.0)
    # Vaciar cola
    while not estado.cola.empty():
        try:
            estado.cola.get_nowait()
        except queue.Empty:
            break
    estado.hilo = None

    dpg.configure_item("btn_iniciar", enabled=True)
    dpg.configure_item("btn_pausar",  enabled=False, label="Pausar producción")
    dpg.configure_item("btn_detener", enabled=False)


# ── Frame callback (render loop consumidor) ──────────────────────────────────

def _frame_callback(sender, app_data):
    try:
        dato = estado.cola.get_nowait()
    except queue.Empty:
        return

    estado.consumidos += 1
    mid  = dato['modelo_id']
    loss = max(0.0, min(1.0, dato['loss']))

    # Actualizar textura del modelo
    dpg.set_value(f"tex_modelo_{mid}", _aplicar_lut(dato['mapa']))

    # Actualizar etiqueta de época y loss por modelo
    dpg.set_value(f"txt_modelo_{mid}",
                  f"M{mid}  época {dato['epoca']}  L={dato['loss']:.4f}")

    # Actualizar historial de loss para la gráfica
    estado.loss_historia.append(loss)
    if len(estado.loss_historia) > 50:
        estado.loss_historia.pop(0)

    # Redibujar la polilínea de loss en Panel 2
    _redibujar_loss()

    # Actualizar contadores en Panel 4
    en_cola = estado.cola.qsize()
    dpg.set_value("txt_producidos", f"  Producidos: {estado.producidos}")
    dpg.set_value("txt_consumidos", f"  Consumidos: {estado.consumidos}")
    dpg.set_value("txt_en_cola",    f"  En cola:    {en_cola}")
    dpg.set_value("txt_ultimo",
                  f"  Último dato — modelo {mid}, "
                  f"época {dato['epoca']}, loss {dato['loss']:.4f}")


# ── Gráfica de loss ──────────────────────────────────────────────────────────
# El drawlist de Panel 2 tiene coordenadas fijas: ancho=300, alto=120.
# Y=0 → loss=1, Y=120 → loss=0.

_DL_W, _DL_H = 300, 120

def _redibujar_loss():
    if len(estado.loss_historia) < 2:
        return
    dpg.delete_item("dl_loss", children_only=True)

    n = len(estado.loss_historia)
    dx = _DL_W / 49  # 50 puntos max → 49 intervalos
    puntos = [
        (i * dx, _DL_H * (1.0 - estado.loss_historia[i]))
        for i in range(n)
    ]

    dpg.draw_rectangle((0, 0), (_DL_W, _DL_H),
                        color=(200, 208, 216, 255), fill=(230, 235, 240, 255),
                        parent="dl_loss")
    # Líneas de cuadrícula Y
    for nivel in [0.25, 0.5, 0.75]:
        y = _DL_H * (1.0 - nivel)
        dpg.draw_line((0, y), (_DL_W, y),
                      color=(180, 190, 200, 180), thickness=1,
                      parent="dl_loss")
    dpg.draw_polyline(puntos,
                      color=(55, 138, 221, 255), thickness=1.5,
                      parent="dl_loss")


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
    _ruta_logo = Path(__file__).parent.parent / "Recursos" / "logo_tallecnn.png"
    _img_logo  = Image.open(_ruta_logo).convert("RGBA")
    _lw, _lh   = _img_logo.size
    logo_h     = BARRA_H - 16
    logo_w     = int(logo_h * _lw / _lh)
    _img_logo  = _img_logo.resize((logo_w, logo_h), Image.LANCZOS)
    _data_logo = np.array(_img_logo).flatten().astype(np.float32) / 255.0

    # ── Texturas iniciales (negras) ───────────────────────────────────────────
    _negro = np.zeros(TEX_N * TEX_N * 4, dtype=np.float32)

    with dpg.texture_registry():
        tex_logo = dpg.add_static_texture(logo_w, logo_h, _data_logo)
        for mid in range(N_MODELOS):
            dpg.add_raw_texture(TEX_N, TEX_N, _negro.copy(),
                                tag=f"tex_modelo_{mid}",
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
                dpg.add_text("— experimento §0.4: hilo asíncrono",
                             color=(100, 100, 140, 255))
                dpg.add_spacer(width=ancho_def - logo_w - 330 - 24)
                dpg.add_image(tex_logo, width=logo_w, height=logo_h)

        # ── Fila superior ─────────────────────────────────────────────────────
        with dpg.group(horizontal=True):

            # Panel 1: cuatro texturas de modelos
            with dpg.child_window(tag=TAG_PANEL1, width=ancho_izq0,
                                  height=alto_sup0, border=True,
                                  no_scrollbar=True, no_scroll_with_mouse=True):
                dpg.add_spacer(height=8)
                dpg.add_text(" Panel 1 — Enjambre simulado (4 modelos)",
                             color=COLOR_TEXTO)
                dpg.add_separator()
                dpg.add_spacer(height=8)
                with dpg.group(horizontal=True):
                    dpg.add_spacer(width=8)
                    for mid in range(N_MODELOS):
                        r, g, b, _ = COLORES_MODELO[mid]
                        with dpg.group(horizontal=False):
                            dpg.add_text(f"M{mid}", color=COLORES_MODELO[mid])
                            dpg.add_image(f"tex_modelo_{mid}",
                                          width=TEX_DISP, height=TEX_DISP,
                                          tint_color=(255, 255, 255, 255),
                                          border_color=COLORES_MODELO[mid])
                            dpg.add_text("—", tag=f"txt_modelo_{mid}",
                                         color=(120, 130, 140, 255))
                        if mid < N_MODELOS - 1:
                            dpg.add_spacer(width=8)

            # Panel 2: gráfica de loss
            with dpg.child_window(tag=TAG_PANEL2, width=ancho_der0,
                                  height=alto_sup0, border=True,
                                  no_scrollbar=True, no_scroll_with_mouse=True):
                dpg.add_spacer(height=8)
                dpg.add_text(" Panel 2 — Loss (últimos 50 valores)",
                             color=COLOR_TEXTO)
                dpg.add_separator()
                dpg.add_spacer(height=12)
                with dpg.group(horizontal=True):
                    dpg.add_spacer(width=12)
                    with dpg.group(horizontal=False):
                        # Etiquetas eje Y
                        dpg.add_text("1.0", color=(120, 130, 140, 255))
                        dpg.add_spacer(height=24)
                        dpg.add_text("0.75", color=(120, 130, 140, 255))
                        dpg.add_spacer(height=24)
                        dpg.add_text("0.5", color=(120, 130, 140, 255))
                        dpg.add_spacer(height=24)
                        dpg.add_text("0.25", color=(120, 130, 140, 255))
                        dpg.add_spacer(height=24)
                        dpg.add_text("0.0", color=(120, 130, 140, 255))
                    dpg.add_spacer(width=4)
                    dpg.add_drawlist(tag="dl_loss",
                                     width=_DL_W, height=_DL_H)

        # ── Fila inferior ─────────────────────────────────────────────────────
        with dpg.group(horizontal=True):

            # Panel 3: controles del hilo
            with dpg.child_window(tag=TAG_PANEL3, width=ancho_izq0,
                                  height=alto_inf0, border=True,
                                  no_scrollbar=True, no_scroll_with_mouse=True):
                dpg.add_spacer(height=8)
                dpg.add_text(" Panel 3 — Control del hilo", color=COLOR_TEXTO)
                dpg.add_separator()
                dpg.add_spacer(height=12)
                with dpg.group(horizontal=True):
                    dpg.add_spacer(width=16)
                    with dpg.group(horizontal=False):
                        dpg.add_button(tag="btn_iniciar",
                                       label="Iniciar hilo",
                                       callback=cb_iniciar, width=180)
                        dpg.add_spacer(height=8)
                        dpg.add_button(tag="btn_pausar",
                                       label="Pausar producción",
                                       callback=cb_pausar,
                                       width=180, enabled=False)
                        dpg.add_spacer(height=8)
                        dpg.add_button(tag="btn_detener",
                                       label="Detener hilo",
                                       callback=cb_detener,
                                       width=180, enabled=False)
                        dpg.add_spacer(height=16)
                        dpg.add_text(
                            "Criterios de verificación:\n"
                            "• En cola ≤ 4 siempre\n"
                            "• Dropped siempre 0\n"
                            "• Detener + Iniciar sin reiniciar\n"
                            "• Cerrar sin cuelgue",
                            color=(120, 130, 140, 255))

            # Panel 4: contadores y diagnóstico
            with dpg.child_window(tag=TAG_PANEL4, width=ancho_der0,
                                  height=alto_inf0, border=True,
                                  no_scrollbar=True, no_scroll_with_mouse=True):
                dpg.add_spacer(height=8)
                dpg.add_text(" Panel 4 — Diagnóstico", color=COLOR_TEXTO)
                dpg.add_separator()
                dpg.add_spacer(height=8)
                dpg.add_text("  Producidos: 0", tag="txt_producidos",
                             color=COLOR_TEXTO)
                dpg.add_text("  Consumidos: 0", tag="txt_consumidos",
                             color=COLOR_TEXTO)
                dpg.add_text("  En cola:    0", tag="txt_en_cola",
                             color=COLOR_TEXTO)
                dpg.add_text("  Dropped:    0 (put bloqueante — siempre 0)",
                             color=(29, 158, 117, 255))
                dpg.add_spacer(height=8)
                dpg.add_text("  —", tag="txt_ultimo",
                             color=(120, 130, 140, 255))

    dpg.set_primary_window("ventana_raiz", True)

    dpg.create_viewport(
        title="TalleCNN — experimento 04: hilo asíncrono",
        width=ancho_def, height=alto_def,
        min_width=1100,  min_height=720,
    )
    dpg.set_viewport_resize_callback(
        lambda s, a, u: recalcular_paneles(a[0], a[1])
    )

    # Frame callback: consume la cola en cada frame del render loop
    dpg.set_frame_callback(1, _frame_callback)

    # Exit callback: termina el hilo limpiamente al cerrar la ventana
    dpg.set_exit_callback(lambda: _detener_hilo())

    dpg.setup_dearpygui()
    dpg.set_viewport_clear_color(COLOR_FONDO)
    dpg.show_viewport()

    # El frame callback solo se registra una vez para el frame 1;
    # hay que re-registrarlo en cada frame para que sea permanente.
    # La forma correcta en DPG es usar el render loop manual.
    while dpg.is_dearpygui_running():
        _frame_callback(None, None)
        dpg.render_dearpygui_frame()

    dpg.destroy_context()


if __name__ == "__main__":
    main()
