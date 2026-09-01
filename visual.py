"""
visual.py — TalleCNN
Todo lo relacionado con texturas, LUTs y assets visuales que NO son widgets
de Dear PyGui. Funciones de cálculo puro (sin efectos secundarios sobre dpg)
separadas de las funciones que sí registran texturas.
"""

import numpy as np
from PIL import Image

import config


# ── LUTs viridis e inferno ───────────────────────────────────────────────────
# Puntos de control tomados del código fuente de matplotlib (_cm_listed.py).
# Interpolados linealmente a una tabla (256, 4) RGBA float32 en [0,1].
# No se depende de matplotlib en runtime — los puntos se copian una sola vez.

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
    for canal in range(3):
        lut[:, canal] = np.interp(t_dst, t_src, puntos_control[:, canal + 1])
    lut[:, 3] = 1.0
    return lut


LUT_VIRIDIS = _construir_lut(_VIRIDIS_CP)
LUT_INFERNO = _construir_lut(_INFERNO_CP)

LUTS_DISPONIBLES = {
    "viridis": LUT_VIRIDIS,
    "inferno": LUT_INFERNO,
}


def aplicar_lut(mapa: np.ndarray, lut: np.ndarray) -> np.ndarray:
    """Aplica una LUT (256,4) a un array 2D en [0,1] → RGBA float32 aplanado.
    Tiempo medido (28×28, RTX 3060): ~0.075 ms.
    """
    indices = (np.clip(mapa, 0.0, 1.0) * 255).astype(np.uint8)
    return lut[indices].flatten()


def mapa_a_rgba_gris(mapa: np.ndarray) -> np.ndarray:
    """Convierte un mapa [0,1] a RGBA float32 aplanado en escala de grises."""
    rgba = np.stack([mapa, mapa, mapa, np.ones_like(mapa)], axis=-1)
    return rgba.flatten().astype(np.float32)


def textura_negra(n: int) -> np.ndarray:
    """RGBA float32 aplanado, todo en negro opaco — placeholder inicial."""
    datos = np.zeros((n, n, 4), dtype=np.float32)
    datos[:, :, 3] = 1.0
    return datos.flatten()


def componer_celda(imagen: np.ndarray, cam: np.ndarray, lut: np.ndarray,
                   alfa_max: float) -> np.ndarray:
    """Compone una celda del enjambre: la imagen del carrete con el mapa de
    activación encima, en RGBA float32 aplanado listo para una textura.

    Entradas. `imagen` es float32 YA desnormalizada y YA recortada a [0,1], de
    forma (H,W) para un canal o (H,W,3) para tres — un (H,W) se replica a los
    tres canales aquí. El recorte NO se hace en esta función ni en
    datos.desnormalizar (que deliberadamente no recorta, para que un mu/sigma
    equivocado se note): es responsabilidad de quien escribe a la textura, y
    ya viene hecho. `cam` es float32 (H,W) en [0,1], tal cual lo entrega
    gradcam.ResultadoGradCAM. `lut` es una tabla (256,4), y se recibe COMO
    PARÁMETRO en vez de fijar "inferno" por dentro: la decisión de marcar
    visualmente la época cero usará otra tabla, y esta función no debe tener
    que cambiar para eso.

    Fórmula, por píxel:
        alfa   = alfa_max * cam
        salida = imagen * (1 - alfa) + color_cam * alfa

    D39 — el alfa es MODULADO por el propio mapa, no constante, y el argumento
    que cerró la decisión es el caso degenerado: con un alfa constante, un mapa
    idénticamente cero produciría un velo uniforme sobre toda la celda y el
    alumno vería algo donde no hay NADA que ver. Con alfa = alfa_max * 0 = 0 la
    celda muestra la imagen limpia, que es la lectura verdadera. Ese caso no es
    hipotético: es lo observado en SVHN época 0 (cam_max_bruto = 0.0).

    Devuelve RGBA float32 APLANADO, de longitud H*W*4, con el canal alfa a 1.0
    en todos los píxeles: la celda es opaca, la modulación ya está aplicada
    dentro del RGB.
    """
    # Guarda explícita, y RuntimeError en vez de assert porque los assert
    # desaparecen con `python -O` (misma razón que D36 y que la guarda de
    # datos.desnormalizar). Un cam de tamaño distinto no dejaría rastro: o
    # broadcastearía en silencio, o compondría una imagen perfectamente
    # plausible con el mapa mal alineado sobre los píxeles.
    if imagen.shape[:2] != cam.shape:
        raise RuntimeError(
            f"componer_celda: la imagen y el mapa deben cubrir los mismos "
            f"píxeles — imagen.shape={imagen.shape} (plano espacial "
            f"{imagen.shape[:2]}) frente a cam.shape={cam.shape}.")

    alto, ancho = cam.shape

    base = imagen.astype(np.float32, copy=False)
    if base.ndim == 2:
        base = np.stack([base, base, base], axis=-1)

    # aplicar_lut devuelve el RGBA ya APLANADO, de ahí el reshape de vuelta.
    #
    # El cuarto canal se DESCARTA a propósito. La LUT trae su alfa fijo a 1.0
    # (_construir_lut, `lut[:, 3] = 1.0`) y ese NO es el alfa de composición:
    # son dos cosas distintas con el mismo nombre. El de la LUT dice "este
    # color es opaco"; el de aquí dice "cuánto pesa el mapa frente a la imagen
    # en este píxel". Usar el de la LUT daría un mapa opaco tapando la imagen
    # entera — exactamente el fallo que D39 existe para evitar.
    color_cam = aplicar_lut(cam, lut).reshape(alto, ancho, 4)[:, :, :3]

    alfa = (alfa_max * cam).astype(np.float32)[:, :, np.newaxis]

    salida = np.empty((alto, ancho, 4), dtype=np.float32)
    salida[:, :, :3] = base * (1.0 - alfa) + color_cam * alfa
    salida[:, :, 3] = 1.0
    return salida.flatten()


# ── Logo ──────────────────────────────────────────────────────────────────────

def cargar_logo_rgba(altura_objetivo: int):
    """Carga recursos/logo_tallecnn.png, lo escala a altura_objetivo px de
    alto manteniendo proporción, y devuelve (datos_rgba_float32, ancho, alto).
    """
    img = Image.open(config.RUTA_LOGO).convert("RGBA")
    w_orig, h_orig = img.size
    ancho = int(altura_objetivo * w_orig / h_orig)
    img = img.resize((ancho, altura_objetivo), Image.LANCZOS)
    datos = np.array(img).flatten().astype(np.float32) / 255.0
    return datos, ancho, altura_objetivo
