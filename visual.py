"""
visual.py — TalleCNN
Todo lo relacionado con texturas, LUTs y assets visuales que NO son widgets
de Dear PyGui. Funciones de cálculo puro (sin efectos secundarios sobre dpg)
separadas de las funciones que sí registran texturas.
"""

import math
from typing import NamedTuple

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


def rgba_celda(fondo: np.ndarray, cam, lut: np.ndarray, alfa_max: float,
               calculado: bool) -> np.ndarray:
    """Devuelve el RGBA aplanado que va a la textura de UNA celda del
    enjambre, eligiendo entre los TRES ESTADOS en que una celda puede estar.
    Es D74 hecho código, y el reparto es éste:

    (1) `calculado` es False — todavía NO ha llegado ningún paquete visual
        para esta celda en esta vida del enjambre. Se pinta NEGRO OPACO. Dura
        décimas de segundo, porque la cadencia de D54 publica ya en el primer
        frame; es el hueco entre que la rejilla existe y que el hilo visual
        contesta, no un estado en el que nadie se vaya a quedar mirando.

    (2) `calculado` es True y `cam` es None — la celda FALLÓ (D42). Se pinta
        la imagen LIMPIA, componiéndola con un mapa de ceros. Componer en vez
        de saltarse la composición es deliberado: deja UN SOLO camino de
        código, y V3 de `experimentos/verificar_43a.py` ya demuestra que con
        un mapa de ceros la salida es la imagen exacta BIT A BIT, así que no
        se paga nada por esa uniformidad. Un hueco negro aquí se leería como
        avería permanente, que es una cosa distinta de "aún no" — y el estado
        (1) ya usa el negro para decir precisamente "aún no".

    (3) `calculado` es True y hay `cam` — la composición normal de
        `componer_celda`, con su alfa modulado de D39.

    `fondo` es lo que devuelve `datos.tensor_a_fondo`: float32 ya
    desnormalizado y ya recortado a [0,1], de forma (H,W) o (H,W,3). `cam` es
    el array 2D que trae `gradcam.ResultadoGradCAM`, o None.

    NO SE ACEPTA `fondo` None. Sin él no se sabe ni el lado de la textura, así
    que no hay nada que devolver — ni siquiera un negro del tamaño correcto.
    Ese caso, el del carrete sin imagen (D52), lo resuelve quien llama
    decidiendo si dibuja la celda o no; esta función no puede inventárselo.

    ⚠️ GUARDA DE FONDO CUADRADO, y es guarda y no generalización. El estado
    (1) se pinta con `textura_negra`, que construye un array **n×n**, mientras
    que `componer_celda` y `datos.tensor_a_fondo` son generales en (H,W). Con
    un fondo NO cuadrado saldría una textura de longitud H·H·4 en vez de
    H·W·4, y Dear PyGui la aceptaría sin quejarse para pintarla como basura —
    fallo mudo, no excepción. Hoy los cuatro datasets dan imágenes cuadradas
    (28×28 los tres de un canal, 32×32 SVHN), así que la guarda no se dispara:
    existe para que el día que eso deje de ser cierto se sepa por qué, en vez
    de descubrirlo mirando una celda rota.
    """
    if fondo is None:
        raise RuntimeError(
            "rgba_celda: fondo es None. Sin él no se sabe ni el lado de la "
            "textura, así que no hay nada que devolver. El caso del carrete "
            "sin imagen (D52) lo decide quien llama —dibujando la celda o "
            "no—, no esta función.")

    alto, ancho = fondo.shape[:2]
    if alto != ancho:
        raise RuntimeError(
            f"rgba_celda: el fondo debe ser cuadrado y llegó {fondo.shape} "
            f"(H={alto}, W={ancho}). No es una limitación de la composición "
            f"—componer_celda y datos.tensor_a_fondo son generales en (H,W)— "
            f"sino de textura_negra, que construye n×n: con este fondo "
            f"devolvería {alto * alto * 4} valores en vez de "
            f"{alto * ancho * 4}, y Dear PyGui pintaría esa textura sin "
            f"protestar. Los cuatro datasets de hoy dan imágenes cuadradas.")

    # (1) Aún no ha llegado paquete: negro opaco.
    if not calculado:
        return textura_negra(alto)

    # (2) Celda fallida (D42): imagen limpia, por el mismo camino de código.
    if cam is None:
        cam = np.zeros((alto, ancho), dtype=np.float32)

    # (3) Composición normal — y (2) cae aquí también, a propósito.
    return componer_celda(fondo, cam, lut, alfa_max)


# ── Geometría de la rejilla del enjambre (§4.3.b) ────────────────────────────

class CeldaRejilla(NamedTuple):
    """Rectángulo de UNA celda del enjambre, en píxeles y relativo al origen
    de la franja. `indice` es la posición del modelo en el enjambre y coincide
    con la posición de esta tupla dentro de RejillaCeldas.celdas.

    TRES rectángulos, no uno: el de la IMAGEN (x0, y0, x1, y1), el de la BANDA
    DEL RÓTULO (rot_x0, rot_y0, rot_x1, rot_y1), justo debajo, y el de la BARRA
    DE ESTADO (barra_x0, barra_y0, barra_x1, barra_y1), DENTRO de la imagen.
    Los tres en las mismas coordenadas y resueltos por la misma función, que es
    lo que importa — ver calcular_rejilla.

    La banda comparte los dos bordes verticales con la imagen (rot_x0 es x0 y
    rot_x1 es x1) y empieza donde la imagen acaba (rot_y0 es y1). Se guardan
    igualmente, en vez de dejar que quien dibuje los deduzca: un campo que hay
    que deducir es un campo que alguien deducirá mal.

    El ALTO de la banda no es un campo de nadie: es rot_y1 - rot_y0, y
    guardarlo sería una tercera copia del mismo dato — la primera está en
    config.ALTO_ROTULO_CELDA y la segunda en este par de coordenadas.

    ⚠️ LA BARRA VA DENTRO DE LA IMAGEN, NO DEBAJO, y ahí está toda la
    diferencia con la banda del rótulo. Comparte con la imagen los dos bordes
    verticales Y TAMBIÉN el inferior —barra_x0 es x0, barra_x1 es x1 y barra_y1
    es y1— y se SUPERPONE a sus últimas filas de píxeles: barra_y0 vale
    y1 - alto_barra, que cae dentro del rectángulo de la imagen
    (y0 <= barra_y0 < y1). La banda del rótulo va debajo y no se superpone a
    nada; la barra tapa parte del mapa. Confundir las dos lleva a reservarle
    sitio a la barra, y no lo necesita — ver el párrafo de calcular_rejilla
    sobre el reparto vertical.

    barra_x0 y barra_x1 se guardan aunque valgan x0 y x1, por la MISMA razón
    que ya se guardan rot_x0 y rot_x1, y esa razón está escrita dos párrafos
    más arriba: un campo que hay que deducir es un campo que alguien deducirá
    mal.

    LAS DOS MITADES SE DAN POR SU FRONTERA, no por su ancho. barra_x_izq_fin es
    el primer píxel que la mitad izquierda ya NO pinta, y barra_x_der_ini el
    primero que sí pinta la derecha; entre los dos queda el hueco sin pintar.
    Dos fronteras y no dos anchos porque quien dibuja necesita coordenadas, y
    convertir un ancho en coordenada es una suma más — la misma suma en la que
    se pierde el píxel del reparto impar.
    """
    indice: int
    x0: int
    y0: int
    x1: int
    y1: int
    rot_x0: int
    rot_y0: int
    rot_x1: int
    rot_y1: int
    barra_x0: int
    barra_y0: int
    barra_x1: int
    barra_y1: int
    barra_x_izq_fin: int
    barra_x_der_ini: int


class RejillaCeldas(NamedTuple):
    """Geometría completa de la fila de celdas: el lado común, la separación
    que las llevó a esas posiciones, y los rectángulos ya resueltos."""
    lado: int
    separacion: int
    celdas: tuple            # tuple[CeldaRejilla, ...], en orden de índice


def calcular_rejilla(ancho_util: int, alto_franja: int, n_celdas: int,
                     separacion: int, lado_max: int,
                     alto_rotulo: int, alto_barra: int,
                     hueco_barra: int) -> RejillaCeldas:
    """Reparte `n_celdas` celdas cuadradas en una FILA ÚNICA dentro de una
    franja de `ancho_util` × `alto_franja` píxeles, y devuelve el rectángulo
    de cada una.

    Aritmética de enteros de principio a fin — ni numpy ni floats. Un píxel
    fraccionario no existe en una textura, y arrastrar float hasta el final
    solo cambia dónde se pierde el resto.

    FILA ÚNICA SIEMPRE, sin excepción por módulo (D69). La alternativa era
    partir el enjambre en dos filas cuando hay muchos modelos, y no compensa:
    partir en dos NO libera ancho —las celdas de una fila de cuatro caben
    igual de anchas que las de una fila de ocho solo si el ancho sobraba, y
    entonces no había problema que resolver—, mientras que sí paga DOS VECES
    el alto de celda y DOS VECES la banda de rótulo. El umbral en que dos
    filas ganarían está por encima de los ~240 px de franja, y Panel 1 no los
    tiene. Además una fila única mantiene el orden de lectura del enjambre
    alineado con el eje del hiperparámetro que el módulo hace variar, que es
    lo que §5.2 pide comparar.

    QUIÉN MANDA SOBRE EL LADO (D70). El lado es el MENOR de tres cosas: lo que
    permite el ancho una vez descontadas las separaciones, lo que permite el
    alto una vez descontado el rótulo, y el techo `lado_max`. Los tres términos
    son necesarios y ninguno es decorativo: con pocos modelos el ancho sobra a
    espuertas y sin techo la celda crecería hasta ocupar la franja entera, y
    sin el término del alto una fila de tres celdas se saldría por abajo. Las
    celdas quedan CENTRADAS en los dos ejes, con el resto de la división
    entera cayendo, como mucho, en un píxel de diferencia entre el margen
    izquierdo y el derecho.

    `alto_rotulo` SE DESCUENTA AUNQUE §4.3.b NO DIBUJE NINGÚN RÓTULO. Es
    deliberado y no un descuido: los rótulos llegan en §4.3.c, y si la franja
    se repartiera ahora sin reservar su banda, las celdas encogerían al
    añadirlos. Todo juicio visual hecho entre medias —¿se distingue el mapa?,
    ¿cabe el enjambre de ocho?— habría quedado hecho al tamaño equivocado, y
    esa clase de conclusión no se revisa: se hereda.

    LA BARRA DE ESTADO NO SE DESCUENTA, y es justo lo contrario del párrafo
    anterior. `alto_barra` no entra en `alto_disponible`, ni en el min() del
    lado, ni en `alto_ocupado`: la barra se pinta SUPERPUESTA a las últimas
    filas de la imagen, no debajo de ella, así que no consume alto de franja y
    `rot_y0` sigue siendo `y1`.

    Se eligió superponerla para no pagar un encogimiento REPARTIDO DE MANERA
    DESIGUAL. Si la barra reservara su banda, el lado encogería solo en los
    módulos donde manda el término del alto —Kernel, Pooling y Filtros, los de
    tres y cuatro modelos, que hoy dan lado 138 y pasarían a 130— y no en los
    de seis y ocho, donde manda el término del ancho y el lado se quedaría
    igual, en 118 y 86. Encoger unos módulos y otros no altera la comparación
    visual ENTRE módulos, que es exactamente lo que el enjambre existe para
    permitir. Superpuesta, la barra le cuesta lo mismo a todos: nada de tamaño
    y dos filas de mapa tapadas.

    ⚠️ EL TECHO NO SE DISPARA EN PRODUCCIÓN, y por eso hay que ejercitarlo a
    mano. Con los valores provisionales de Panel 1 el término del alto de
    franja corta SIEMPRE antes que `lado_max`, de modo que una implementación
    que se hubiera olvidado del techo daría exactamente los mismos números en
    toda corrida real. El arnés
    (`experimentos/verificar_43b_geometria.py`) fabrica a propósito una franja
    más alta que ninguna que Panel 1 vaya a tener, porque es el único modo de
    que ese término llegue a mandar y la verificación signifique algo.

    LA BANDA DEL RÓTULO SE RESUELVE AQUÍ, y no donde se dibuje. Es la misma
    razón que D71 dio para el clic, aplicada a lo que se pinta: derivar el
    rectángulo del rótulo en el punto de dibujo crearía una SEGUNDA fuente de
    geometría, y dos fuentes que calculan lo mismo por su cuenta discrepan sin
    que nadie lo note, porque cada una es consistente consigo misma. Una sola
    función resuelve rectángulos; los demás los leen.

    Que la banda quepa no es una comprobación aparte, es aritmética: el alto
    ocupado ya la incluye (`lado + alto_rotulo`) y el origen vertical centra
    ESE bloque, así que rot_y1 vale y_origen + alto_ocupado y no puede pasarse
    de alto_franja mientras y_origen no sea negativo — y no lo es, porque si
    el bloque no cupiera el lado habría salido < 1 y la guarda habría lanzado
    antes de llegar aquí.

    Las celdas se devuelven en orden de índice creciente, de izquierda a
    derecha, y el índice ES la posición en la tupla — de eso depende
    `celda_en_punto` y depende D71.
    """
    # Guardas explícitas, con RuntimeError y NUNCA con assert: los assert
    # desaparecen con `python -O`, y estas existen justo contra un fallo mudo
    # (misma razón que D36 y que la guarda de datos.desnormalizar).
    if n_celdas < 1:
        raise RuntimeError(
            f"calcular_rejilla: n_celdas={n_celdas} — no hay rejilla que "
            f"calcular. Un enjambre vacío es un bug de quien lo generó, no un "
            f"estado que esta función deba representar con una tupla vacía.")

    alto_disponible = alto_franja - alto_rotulo
    lado = min((ancho_util - (n_celdas - 1) * separacion) // n_celdas,
               alto_disponible,
               lado_max)

    # Por qué esto lanza en vez de recortar en silencio a un lado mínimo:
    # Panel 1 se construye con no_scrollbar=True y no_scroll_with_mouse=True,
    # así que una rejilla que no cabe NO produce error ni barra de
    # desplazamiento — las celdas sobrantes se recortan y desaparecen sin más.
    # Ese es el fallo mudo, y esta guarda existe para que no lo sea. El mensaje
    # lleva TODOS los argumentos y el lado calculado porque sin ellos no se
    # puede saber si lo que falta es alto o es ancho.
    if lado < 1:
        raise RuntimeError(
            f"calcular_rejilla: no cabe ni un píxel por celda — lado={lado}. "
            f"Entradas: ancho_util={ancho_util}, alto_franja={alto_franja}, "
            f"n_celdas={n_celdas}, separacion={separacion}, "
            f"lado_max={lado_max}, alto_rotulo={alto_rotulo} "
            f"(alto_disponible={alto_disponible}, término de ancho="
            f"{(ancho_util - (n_celdas - 1) * separacion) // n_celdas}).")

    # LAS DOS GUARDAS DE LA BARRA VAN AQUÍ, después del lado, porque las dos
    # se miden CONTRA EL LADO y no contra los argumentos de entrada: la barra
    # se pinta dentro de la imagen, así que hasta que no hay lado no se sabe si
    # cabe. Mismo estilo y misma razón que la guarda de arriba — RuntimeError y
    # NUNCA assert, porque los assert desaparecen con `python -O` y estas
    # existen justo contra un fallo mudo.
    #
    # Mudo de verdad, y conviene decir en qué consiste: Dear PyGui pinta sin
    # quejarse un rectángulo de alto cero, de ancho cero o con los bordes
    # invertidos. No hay excepción, no hay aviso y no se ve nada; la barra
    # simplemente informaría de menos cosas de las que dice informar.
    if alto_barra < 1 or alto_barra >= lado:
        raise RuntimeError(
            f"calcular_rejilla: alto_barra={alto_barra} no cabe dentro de la "
            f"imagen de la celda — con lado={lado} tiene que estar entre 1 y "
            f"{lado - 1}. Por debajo no se dibujaría nada y por encima la "
            f"barra taparía la celda entera. Entradas: ancho_util="
            f"{ancho_util}, alto_franja={alto_franja}, n_celdas={n_celdas}, "
            f"separacion={separacion}, lado_max={lado_max}, "
            f"alto_rotulo={alto_rotulo}, hueco_barra={hueco_barra}.")

    if lado - hueco_barra < 2:
        raise RuntimeError(
            f"calcular_rejilla: hueco_barra={hueco_barra} no deja ancho para "
            f"las dos mitades — con lado={lado} el ancho pintable es "
            f"{lado - hueco_barra} y hacen falta 2 como mínimo, uno por mitad. "
            f"Por debajo de eso una de las dos sale de ancho cero o negativo y "
            f"la barra deja de tener dos campos. Entradas: ancho_util="
            f"{ancho_util}, alto_franja={alto_franja}, n_celdas={n_celdas}, "
            f"separacion={separacion}, lado_max={lado_max}, "
            f"alto_rotulo={alto_rotulo}, alto_barra={alto_barra}.")

    ancho_ocupado = n_celdas * lado + (n_celdas - 1) * separacion
    alto_ocupado = lado + alto_rotulo
    # El ancho que las dos mitades de la barra se reparten. Fuera del bucle
    # porque no depende de i: todas las celdas tienen el mismo lado.
    ancho_pintable = lado - hueco_barra
    x_origen = (ancho_util - ancho_ocupado) // 2
    y_origen = (alto_franja - alto_ocupado) // 2

    celdas = []
    for i in range(n_celdas):
        x0 = x_origen + i * (lado + separacion)
        y0 = y_origen
        # y1 con nombre y no repetido en dos expresiones: rot_y0 ES y1, y
        # escribirlo así lo deja dicho en el código. Con `y0 + lado` copiado
        # dos veces serían dos fórmulas que HOY dan lo mismo, que es
        # exactamente la forma en que una se queda atrás cuando la otra cambia.
        y1 = y0 + lado
        # REGLA FIJA DEL PÍXEL SOBRANTE: cuando ancho_pintable es impar, el que
        # sobra va a la mitad DERECHA. Sale así de la división entera —la
        # izquierda se lleva el suelo y la derecha el resto por diferencia—,
        # pero se deja escrito como REGLA y no como consecuencia: un reparto
        # que depende de cómo caiga la aritmética es un reparto que cambia sin
        # que nadie lo decida.
        #
        # ⚠️ NO ES CÓDIGO MUERTO, aunque en una corrida normal no se vea nunca.
        # Con la ventana en su tamaño POR DEFECTO los cuatro lados son PARES
        # —138, 138, 118 y 86— y con hueco 2 el ancho pintable también, así que
        # no sobra ningún píxel y la regla no llega a decidir nada. Pero el
        # lado NO es una constante: sale de `ancho_util` y de `alto_franja`,
        # que son fracciones del tamaño de Panel 1, y al REDIMENSIONAR LA
        # VENTANA aparecen lados impares —basta un píxel menos de franja para
        # que los de tres y cuatro modelos pasen de 138 a 137—. Entonces la
        # regla decide, y decide en las ocho celdas a la vez.
        #
        # Quien mire la tabla de un solo tamaño de ventana concluirá que esto
        # se puede simplificar. No se puede: lo que estaría mirando es el caso
        # en que la regla no actúa, no la ausencia de la regla.
        barra_x_izq_fin = x0 + ancho_pintable // 2
        barra_x_der_ini = barra_x_izq_fin + hueco_barra
        celdas.append(CeldaRejilla(indice=i, x0=x0, y0=y0,
                                   x1=x0 + lado, y1=y1,
                                   rot_x0=x0, rot_y0=y1,
                                   rot_x1=x0 + lado,
                                   rot_y1=y1 + alto_rotulo,
                                   barra_x0=x0,
                                   barra_y0=y1 - alto_barra,
                                   barra_x1=x0 + lado,
                                   barra_y1=y1,
                                   barra_x_izq_fin=barra_x_izq_fin,
                                   barra_x_der_ini=barra_x_der_ini))

    return RejillaCeldas(lado=lado, separacion=separacion,
                         celdas=tuple(celdas))


def celda_en_punto(rejilla: RejillaCeldas, x: int, y: int) -> int | None:
    """Devuelve el índice de la celda que contiene el punto (x, y), o None si
    no lo contiene ninguna — el hueco entre celdas, la banda del rótulo y todo
    lo de fuera de la franja dan None.

    D71 — NO RECALCULA LA GEOMETRÍA. Recorre los MISMOS rectángulos que se
    dibujaron, y ahí está el contenido entero de la decisión: si el clic
    resolviera su propia versión de la fórmula, un error de colocación podría
    esconderse detrás de un dibujo correcto (o al revés) y las dos mitades
    discreparían sin que nadie lo notase, porque cada una funcionaría de
    manera consistente consigo misma. Con una sola fuente de rectángulos ese
    modo de fallo no existe: si el dibujo está mal, el clic está mal en el
    mismo sitio y se ve.

    Intervalos SEMIABIERTOS, x0 <= x < x1 y y0 <= y < y1. Con intervalos
    cerrados la columna x1 pertenecería a la vez a una celda y —cuando la
    separación fuese 0— a la siguiente, y la primera que ganase dependería del
    orden del recorrido.

    ⚠️ LOS CAMPOS rot_* NO ENTRAN AQUÍ, Y ES DELIBERADO. Existen para DIBUJAR
    el rótulo, no para acertar clics: esta función compara contra el
    rectángulo de la IMAGEN y solo contra él, así que la banda sigue dando
    None igual que antes de que esos campos existieran. Ampliar la aceptación
    hasta rot_y1 haría que un clic bajo la celda la seleccionase — un cambio
    de conducta de la selección, que ya funciona, disfrazado de consecuencia
    técnica de añadir cuatro enteros.
    """
    for celda in rejilla.celdas:
        if celda.x0 <= x < celda.x1 and celda.y0 <= y < celda.y1:
            return celda.indice
    return None


# ── Rótulo por celda (§4.3.c) ────────────────────────────────────────────────

def texto_rotulo(recibido: bool, resultado, epoca: int,
                 nombres_clase: list) -> tuple:
    """Decide QUÉ dice el rótulo de una celda. Devuelve (linea1, linea2), las
    dos siempre cadenas — la segunda es "" cuando no hay nada que poner.

    Función PURA y sin efectos: no dibuja, no mide y no sabe dónde va el texto.
    Eso es `posicion_lineas_rotulo`, y están separadas porque responden a
    preguntas distintas — qué dice y dónde cae — que cambian por motivos
    distintos.

    TRES CASOS, y solo tres. Los dos primeros no son adornos: son los estados
    en que la celda está viva y todavía no tiene predicción que enseñar, y sin
    ellos el rótulo estaría vacío justo cuando el alumno se pregunta qué pasa.

      recibido=False              → ("esperando", "")
          Todavía no ha llegado ningún paquete visual para esta celda. Es la
          marca de D74: negro solo mientras no haya llegado nada.
      recibido=True, resultado None → ("sin mapa", "ép.{epoca}")
          Llegó el paquete pero la celda falló y el mapa vino a None (D42).
          La época SÍ se rotula: que el paquete llegó es un hecho, y saber de
          qué época es el fallo importa tanto como el fallo.
      recibido=True, resultado     → (nombre de clase, "{pct}% ép.{epoca}")

    ⚠️ NO IMPORTA gradcam, Y NO PUEDE. gradcam.py importa torch, y visual.py
    no importa torch ni dearpygui — eso es lo que permite ejercitar estas dos
    funciones en un arnés de consola sin cargar nada. `resultado` se lee por
    ATRIBUTO (clase_predicha y prob) sin comprobar de qué tipo es: el contrato
    es "algo que tenga esos dos campos", no "un ResultadoGradCAM".

    EL PORCENTAJE VA REDONDEADO A ENTERO, sin decimal, en todos los módulos y
    no solo cuando el ancho aprieta. Un formato que cambia según cuántos
    modelos haya es un formato que nadie recuerda al leer una captura vieja.

    ⚠️ REDONDEO HALF-UP EXPLÍCITO, `int(prob * 100 + 0.5)`, y NO `round()`.
    Es una decisión, no una casualidad de la implementación: `round()` de
    Python hace redondeo bancario —al par más cercano— y ahí 86.5 daría 86
    mientras 87.5 daría 88, dos empates iguales resueltos al revés. En un
    porcentaje que un alumno compara entre celdas, esa asimetría no se puede
    explicar. Half-up siempre sube el empate.

    LA GUARDA DEL ÍNDICE ata dos fuentes que no se hablan: `clase_predicha`
    sale del argmax del modelo y `nombres_clase` de la tabla del dataset. Nada
    más en el programa comprueba que casen, y si no casan el fallo es MUDO —
    un rótulo con el nombre de otra clase se lee perfectamente.
    """
    if not recibido:
        return (config.TEXTO_ROTULO_ESPERANDO, "")

    if resultado is None:
        return (config.TEXTO_ROTULO_SIN_MAPA, f"ép.{epoca}")

    indice = resultado.clase_predicha
    if not 0 <= indice < len(nombres_clase):
        raise RuntimeError(
            f"texto_rotulo: clase_predicha={indice} fuera del rango de la "
            f"tabla de nombres, que tiene {len(nombres_clase)} entradas "
            f"(las dos primeras: {nombres_clase[:2]}). El índice viene de la "
            f"salida del modelo y la tabla del dataset activo: si no casan, o "
            f"el enjambre se generó para otro dataset o la tabla está "
            f"desalineada. Sin esta guarda el rótulo enseñaría el nombre de "
            f"otra clase, que se lee igual de bien y es igual de falso.")

    pct = int(resultado.prob * 100 + 0.5)
    return (nombres_clase[indice], f"{pct}% ép.{epoca}")


def posicion_lineas_rotulo(celda: CeldaRejilla, linea1: str,
                           linea2: str) -> tuple:
    """Decide DÓNDE va cada línea del rótulo. Devuelve las dos esquinas
    superiores izquierdas, ((x1, y1), (x2, y2)), en las mismas coordenadas que
    el resto de la rejilla — relativas al origen de la franja.

    Aritmética de enteros de principio a fin, como todo lo demás de este
    archivo: un píxel fraccionario no existe, y arrastrar float hasta el final
    solo cambia dónde se pierde el resto.

    HORIZONTAL: cada línea centrada POR SEPARADO en el ancho de la banda, a
    ANCHO_CHAR_ROTULO píxeles por carácter. Por separado y no como bloque
    porque las dos líneas casi nunca miden lo mismo, y alinearlas por la
    izquierda dejaría el rótulo descolgado hacia un lado de su celda.

    VERTICAL: el BLOQUE de las dos líneas centrado en la banda. El margen
    superior SE DERIVA de la resta —(alto_banda - alto_bloque) // 2— y no se
    escribe como el 3 que hoy da: si mañana cambia config.ALTO_ROTULO_CELDA,
    el rótulo tiene que seguir centrado sin que nadie se acuerde de tocar
    esto. Un 3 cableado es correcto hoy y silenciosamente falso después.

    UNA SOLA REGLA PARA LOS TRES CASOS. Cuando linea2 es "" su ancho sale 0 y
    su posición se devuelve igualmente, y la PRIMERA línea va donde le tocaría
    de todas formas — no se recentra el bloque por tener una línea menos.
    Recentrarlo haría que el texto SALTARA verticalmente en cuanto llegase el
    primer paquete, que es justo el momento en que el alumno está mirando.
    """
    ancho_banda = celda.rot_x1 - celda.rot_x0
    alto_banda = celda.rot_y1 - celda.rot_y0
    alto_bloque = (2 * config.ALTO_LINEA_ROTULO
                   + config.SEPARACION_LINEAS_ROTULO)

    y_primera = celda.rot_y0 + (alto_banda - alto_bloque) // 2
    y_segunda = (y_primera + config.ALTO_LINEA_ROTULO
                 + config.SEPARACION_LINEAS_ROTULO)

    def _x(texto):
        ancho = len(texto) * config.ANCHO_CHAR_ROTULO
        return celda.rot_x0 + (ancho_banda - ancho) // 2

    return ((_x(linea1), y_primera), (_x(linea2), y_segunda))


# ── Barra de estado por celda (§4.3.c) ──────────────────────────────────────
# LAS DOS MITADES CALLAN POR DEFECTO, y esa es la regla que gobierna las dos
# funciones de abajo: lo normal no pinta color, así que CUALQUIER color en la
# barra significa que pasó algo. Si la barra fuera un semáforo permanente, el
# alumno tendría que leer cuatro colores en ocho celdas para enterarse de que
# no hay nada que mirar.

def color_barra_modelo(estado: str) -> tuple:
    """Color de la mitad IZQUIERDA de la barra: cómo le fue al modelo.

    Verde convergido, ámbar agotó las épocas sin converger, rojo divergente, y
    gris neutro mientras sigue entrenando — que es el caso silencioso.

    UN ESTADO DESCONOCIDO LANZA, y nunca se pinta de un color por defecto. Un
    color por defecto convertiría un estado nuevo que nadie cableó en una celda
    gris indistinguible de un modelo que entrena con normalidad: el fallo se
    vería bien y enseñaría algo falso, que es el peor de los dos.
    """
    colores = {
        "activo":        config.COLOR_ESTADO_NEUTRO,
        "convergido":    config.COLOR_CONVERGIDO,
        "no_convergido": config.COLOR_NO_CONVERGIDO,
        "divergente":    config.COLOR_DIVERGENTE,
    }
    if estado not in colores:
        raise RuntimeError(
            f"color_barra_modelo: estado {estado!r} desconocido. Los válidos "
            f"son 'activo', 'convergido', 'no_convergido' y 'divergente', que "
            f"son los cuatro que escribe enjambre.py. Si el enjambre aprendió "
            f"un estado nuevo, esta tabla se quedó atrás y hay que ampliarla; "
            f"pintarlo de un color por defecto lo escondería.")
    return colores[estado]


def color_barra_celda(recibido: bool, mapa_es_nulo: bool):
    """Color de la mitad DERECHA de la barra: cómo le fue al canal visual.
    Devuelve None cuando NO HAY QUE PINTAR NADA.

    Tres casos y solo tres: si no ha llegado ningún paquete no se pinta —la
    celda todavía no tiene nada que contar—, si llegó y el mapa es nulo se
    pinta magenta, y si llegó con mapa se pinta el gris neutro.

    EL MAGENTA ESTÁ FUERA DEL SEMÁFORO A PROPÓSITO. Verde, ámbar y rojo hablan
    del ENTRENAMIENTO y dicen cómo le fue al modelo; el magenta habla del
    PROGRAMA y dice que el Grad-CAM de esa celda no se pudo calcular. No es un
    resultado peor: es otra clase de cosa, y por eso no comparte familia de
    color con los otros tres.
    """
    if not recibido:
        return None
    return config.COLOR_FALLO_MAPA if mapa_es_nulo else config.COLOR_ESTADO_NEUTRO


# ── §4.4 Galería de mapas de características ─────────────────────────────────

class MosaicoGaleria(NamedTuple):
    """Cómo se reparte UNA capa de mapas dentro del rectángulo disponible: el
    lado de cada miniatura, la forma de la rejilla y el tamaño en píxeles que
    ocupa el mosaico ya compuesto. No lleva coordenadas —a diferencia de
    RejillaCeldas, que sí— porque el mosaico se compone en una sola textura y
    quien la dibuja solo necesita saber dónde va ESA.

    ancho_px y alto_px son derivables de los tres primeros campos, y se guardan
    de todos modos por la misma razón que RejillaCeldas guarda rot_x0: quien
    crea la textura necesita el tamaño ANTES de componerla —add_dynamic_texture
    lo fija al crearla y no se puede cambiar después— y componer_mosaico lo
    recalcula por su cuenta. Sin estos dos campos la misma aritmética viviría
    en dos archivos, y un día discreparían."""
    lado: int
    columnas: int
    filas: int
    ancho_px: int
    alto_px: int


def lienzo_hueco(ancho: int, alto: int, color) -> np.ndarray:
    """RGBA float32 aplanado, todo del color del hueco. Hermano rectangular de
    textura_negra y con el mismo papel: el buffer inicial que
    add_dynamic_texture exige al crear una textura cuyo contenido real todavía
    no existe — porque el modelo seleccionado aún no tiene mapas."""
    lienzo = np.empty((alto, ancho, 4), dtype=np.float32)
    lienzo[:, :] = np.array(color, dtype=np.float32) / 255.0
    return lienzo.flatten()


def elegir_lado_miniatura(n_mapas: int, ancho: int, alto: int,
                          separacion: int, lados_candidatos) -> MosaicoGaleria | None:
    """Elige el lado de miniatura más grande con el que los `n_mapas` de una
    capa caben en un rectángulo de `ancho` × `alto`, y devuelve también en
    cuántas columnas y filas quedan. None si no caben a ningún lado candidato.

    Aritmética de enteros de principio a fin, igual que calcular_rejilla y por
    la misma razón: un píxel fraccionario no existe en una textura.

    LA REGLA ES "EL PRIMERO QUE QUEPA", probando de mayor a menor. No se busca
    el que mejor aproveche el hueco ni el que deje la rejilla más cuadrada: se
    coge el más grande que entre. Con 8 filtros y sitio de sobra eso da
    miniaturas de 48 px en una sola fila, y con 128 filtros en ventana mínima
    baja hasta donde haga falta. La política vive en el ORDEN de
    config.LADOS_MINIATURA, no aquí dentro.

    DEVOLVER None NO ES UN FALLO DE ESTA FUNCIÓN, es información: significa que
    ni el candidato más pequeño cabe. Quién decide qué hacer entonces —no
    dibujar, avisar, o pedir más sitio— es de quien llama, y por eso no hay
    excepción ni valor de emergencia. Una excepción aquí obligaría a un
    try/except en el bucle de dibujo, que es el peor sitio del programa para
    poner uno.

    LAS COLUMNAS SE TOPAN EN `n_mapas`, y conviene decir por qué, porque la
    fórmula de la que sale este cálculo no lo hace. Con 8 mapas y sitio para 20
    columnas, no toparlas daría un mosaico de 20 columnas de ancho con 12
    casillas vacías arrastradas a la derecha: la misma imagen, tres veces más
    ancha y con un desierto al lado. El tope NO cambia si la capa cabe o no
    —con columnas >= n_mapas las filas son 1 por las dos vías—, solo evita
    componer vacío.
    """
    for lado in lados_candidatos:
        columnas = min((ancho + separacion) // (lado + separacion), n_mapas)
        if columnas <= 0:
            continue
        # ceil(n / columnas) con enteros, sin pasar por float.
        filas = -(-n_mapas // columnas)
        alto_px = filas * lado + (filas - 1) * separacion
        if alto_px <= alto:
            return MosaicoGaleria(
                lado=lado, columnas=columnas, filas=filas,
                ancho_px=columnas * lado + (columnas - 1) * separacion,
                alto_px=alto_px)
    return None


def componer_mosaico(mapas_capa: np.ndarray, lut: np.ndarray, lado: int,
                     columnas: int, filas: int, separacion: int,
                     color_hueco):
    """Compone los mapas de UNA capa en un solo bloque RGBA float32 aplanado,
    listo para una textura. Devuelve (bloque, ancho_px, alto_px).

    `mapas_capa` es el array (N_filtros, H, W) float32 que gradcam.extraer_
    feature_maps entrega para esa capa, con los valores CRUDOS post-ReLU.

    LA NORMALIZACIÓN ES POR CAPA (D90). UN solo máximo sobre TODOS los mapas de
    la capa, y todo se divide por él. Ni por mapa ni por modelo, y la
    diferencia es pedagógica, no estética: normalizando por mapa individual, un
    filtro muerto se estiraría a todo el rango y se vería igual de vivo que uno
    que responde de verdad — exactamente la lectura falsa que la galería existe
    para no dar. Con un máximo común, el filtro apagado sale oscuro y se ve que
    lo está, y las miniaturas de una misma capa se pueden comparar entre sí.
    Por modelo no, porque capas distintas tienen escalas distintas y la capa
    profunda apagaría entera a la superficial.

    NO SE RESTA EL MÍNIMO. Los valores vienen de después de un ReLU, así que
    son no negativos por construcción y el mínimo es 0 o mayor: restarlo
    levantaría el suelo y volvería a estirar el rango, que es justo lo que la
    normalización por capa evita.

    MÁXIMO NULO: NO SE DIVIDE, y el mosaico sale todo oscuro. Es una capa
    entera apagada, que en la época cero ocurre de verdad — un estado real del
    modelo, no un error, y por eso no lleva excepción ni aviso. Dividir por
    cero daría NaN, y aplicar_lut convertiría los NaN en índice 0 sin quejarse.

    ⚠️ TRAMPA, Y ES LA RAZÓN DE QUE LA DIVISIÓN VAYA EXPLÍCITA: aplicar_lut
    recorta a [0,1] EN SILENCIO. Una normalización mal hecha no lanza nada —
    satura los mapas fuertes a amarillo y deja los flojos donde estaban, y el
    resultado es perfectamente plausible. Es un fallo mudo, del que la pantalla
    no avisa.

    EL MOSAICO SE COMPONE A LA RESOLUCIÓN DE DESTINO, no a la nativa: cada mapa
    se lleva de sus H×W a lado×lado por VECINO MÁS PRÓXIMO, con índices enteros
    de numpy y sin interpolar. Es deliberado que se vea a bloques. La
    corrección D40 de la especificación dice que la diferencia de granularidad
    entre modelos —en el módulo Pooling, "sin pool" captura a 7×7 y los otros
    dos a 14×14— SE DECLARA AL ALUMNO Y NO SE CORRIGE. Una interpolación suave
    la escondería, que es lo contrario de lo que se pide.

    Los índices salen de ((2i+1)·H) // (2·lado), que es el vecino más próximo
    de verdad —el centro de cada píxel de destino— y no el truncamiento
    (i·H)//lado, que sesga medio píxel hacia el origen. Con enteros, sin float.

    LA ÚLTIMA FILA PUEDE QUEDAR INCOMPLETA cuando el número de filtros no es
    múltiplo del de columnas, y las casillas que sobran se quedan del color del
    hueco, igual que las separaciones. NO se recolocan las miniaturas para
    cuadrar la rejilla: el orden de los filtros es el orden del tensor, y
    moverlos para que la figura quede bonita rompería la única correspondencia
    que el alumno puede seguir entre la miniatura y el canal que la produjo.
    """
    n = int(mapas_capa.shape[0])
    ancho = columnas * lado + (columnas - 1) * separacion
    alto = filas * lado + (filas - 1) * separacion

    # El lienzo nace ENTERO del color del hueco: así las separaciones y las
    # casillas sobrantes quedan pintadas sin ningún caso especial, y lo que se
    # dibuja encima son solo las miniaturas que existen.
    lienzo = np.empty((alto, ancho, 4), dtype=np.float32)
    lienzo[:, :] = np.array(color_hueco, dtype=np.float32) / 255.0

    maximo = float(mapas_capa.max())

    for i in range(n):
        mapa = mapas_capa[i]
        if maximo > 0.0:
            mapa = mapa / maximo
        h, w = mapa.shape
        fi = ((2 * np.arange(lado) + 1) * h) // (2 * lado)
        ci = ((2 * np.arange(lado) + 1) * w) // (2 * lado)
        ampliado = mapa[fi[:, None], ci[None, :]]
        rgba = aplicar_lut(ampliado, lut).reshape(lado, lado, 4)

        fila, columna = divmod(i, columnas)
        y = fila * (lado + separacion)
        x = columna * (lado + separacion)
        lienzo[y:y + lado, x:x + lado] = rgba

    return lienzo.flatten(), ancho, alto


# ── §8 Panel 2 — curvas de pérdida (§5.1 del plan, subtarea a) ──────────────

class AreaGrafica(NamedTuple):
    """Rectángulo del área de dibujo DENTRO de la lista de dibujo de Panel 2,
    en píxeles y ya resuelto: los márgenes están descontados. Quien dibuje no
    vuelve a sumarlos (D71), igual que con CeldaRejilla."""
    x0: float
    y0: float
    x1: float
    y1: float


def geometria_panel2(ancho_lista: int, alto_lista: int, margen_izq: int,
                     margen_der: int, margen_sup: int,
                     margen_inf: int) -> AreaGrafica:
    """El área de dibujo de Panel 2 dentro de una lista de ancho_lista ×
    alto_lista. Lanza RuntimeError si no queda área con ancho y alto
    positivos, como calcular_rejilla cuando la rejilla no cabe."""
    x0, y0 = margen_izq, margen_sup
    x1, y1 = ancho_lista - margen_der, alto_lista - margen_inf
    if x1 <= x0 or y1 <= y0:
        raise RuntimeError(
            f"el área de dibujo de Panel 2 no cabe: lista de "
            f"{ancho_lista}×{alto_lista} px con márgenes "
            f"{margen_izq}/{margen_der}/{margen_sup}/{margen_inf}")
    return AreaGrafica(x0, y0, x1, y1)


def rango_epocas(max_epoca_observada: int) -> int:
    """D126 — Techo del eje horizontal: el mayor entre el máximo observado por
    FACTOR_AIRE_EJE_X_PANEL2, redondeado hacia arriba, y el suelo
    MIN_RANGO_EPOCAS_PANEL2. Con cero épocas devuelve el suelo, que es lo que
    permite dibujar el marco desde IDLE.

    El ceil lleva una tolerancia de 1e-9 porque la multiplicación en coma
    flotante se pasa por arriba en casos redondos: 25 × 1.08 da
    27.000000000000004 y el ceil sin tolerancia devolvería 28 en vez de 27.

    Siempre devuelve AL MENOS max_epoca_observada, porque el factor es mayor
    que uno: es lo que sostiene la primera suposición de recortar_por_banda.
    """
    con_aire = math.ceil(
        max_epoca_observada * config.FACTOR_AIRE_EJE_X_PANEL2 - 1e-9)
    return max(con_aire, config.MIN_RANGO_EPOCAS_PANEL2)


def techo_perdida(n_clases: int) -> float:
    """Techo de RESPALDO del eje vertical: log(n_clases) ×
    FACTOR_TECHO_EJE_Y_PANEL2.

    log(K) es la pérdida de entropía cruzada de una red que reparte la
    probabilidad por igual entre las K clases —la ignorancia total—, y el 5 %
    es aire. Es el MISMO número que enjambre.py ya usa como referencia de
    arranque sano en verificar_divergencia y como guardia de "ha aprendido" en
    verificar_convergencia. No se importa de allí: es una línea, y visual.py no
    importa torch.

    CAMBIÓ DE PAPEL CON D131, Y NO DESAPARECE. D125 la hacía la regla del eje:
    un eje fijo de 0 a este techo. D131 hace que el eje siga a las curvas, y a
    esta función le queda ser el recurso de cuando no hay nada que mirar
    —ningún valor finito de un modelo que fije el rango—: rango_perdida la
    devuelve entonces como techo, con el suelo en cero. Es exactamente el papel
    que tiene en TalleRNA (panel2.js), y es lo que permite que el marco se siga
    dibujando desde IDLE, antes de que exista ninguna época.
    """
    if n_clases < 2:
        raise RuntimeError(
            f"techo_perdida necesita al menos 2 clases, recibió {n_clases}: "
            f"con una, log(1) = 0 y el eje no tendría alto")
    return math.log(n_clases) * config.FACTOR_TECHO_EJE_Y_PANEL2


def rango_perdida(series, techo_respaldo: float, suelo_minimo=0.0,
                  techo_maximo=None) -> tuple:
    """D131 — El eje vertical SIGUE A LAS CURVAS. Devuelve (suelo, techo).

    Portada de _calcularRangoY de TalleRNA (panel2.js). `series` son las mismas
    secuencias de (epoca, valor) que se dibujan, cada una acompañada de si su
    modelo es divergente: una secuencia de pares (puntos, es_divergente). Toma
    el mínimo y el máximo de todos los valores FINITOS de los modelos NO
    divergentes y les añade un margen de MARGEN_RANGO_Y_PANEL2 de la
    diferencia; el suelo no baja de cero. Si mínimo y máximo coinciden —una sola
    época, o curvas idénticas— el margen es MARGEN_MINIMO_Y_PANEL2, para que la
    banda no tenga alto cero. Si no queda NINGÚN valor finito, devuelve
    (0, techo_respaldo): ver techo_perdida.

    POR QUÉ D125 SE ABANDONA, y no es cuestión de gusto. D125 fijaba el eje de 0
    a log(K)·1.05 y se probó en pantalla. Con el módulo Kernel sobre
    Fashion-MNIST, en la época 9 los tres J_train valían 0.3020, 0.2866 y 0.2840
    —leídos de la consola de esa corrida, observación de Miguel—: 0.018 de
    diferencia sobre un eje que llegaba a 2.418, el 0.74 % del alto. Las tres
    curvas se superponían y el resaltado del seleccionado no se leía aunque
    estuviera bien dibujado. Y es el caso CORRIENTE: las diferencias entre
    modelos de un módulo son de uno a tres puntos porcentuales, y el panel
    existe para enseñarlas. Un eje calibrado para el recorrido que la pérdida
    PODRÍA tener no resuelve el que de verdad tiene.

    LAS DOS OBJECIONES QUE LLEVARON A D125 SIGUEN SIENDO CIERTAS y se aceptan
    como coste: dos capturas de momentos distintos ya no son comparables entre
    sí, y el panel se mueve solo cada época. Se prefieren a un panel que no
    distingue lo que existe para distinguir.

    D132 — LOS DIVERGENTES SE DIBUJAN PERO NO ENTRAN EN EL RANGO. Un modelo cuya
    pérdida explota arrastraría el techo y aplastaría a los demás contra el
    suelo, que es la objeción que llevó a D125 y la única de las dos que sí se
    puede quitar. Se quita excluyéndolos del CÁLCULO y no del dibujo: su curva
    se sigue viendo, recortada en el borde, que es lo que §8.2 pide. El que
    llama decide quién es divergente con modelo_dict["estado"] ==
    "divergente"; los otros tres estados —"activo", "convergido" y
    "no_convergido"— sí entran.

    ⚠️ NO ES LA MISMA REGLA QUE LA DE LAS TARJETAS DE PANEL 4, y aquí decía que
    sí. La cita estaba mal: §10.1 de la especificación excluye del promedio los
    divergentes Y los no convergidos, no solo los divergentes, y D165 la
    estrecha todavía más —allí solo entran los convergidos—. La regla de esta
    función es la de D132 y no la de §10.1, y son distintas porque los dos
    paneles enseñan cosas distintas: aquí se dibuja la TRAYECTORIA completa, y
    un modelo que sigue vivo o que agotó las épocas tiene trayectoria; allí se
    resume CÓMO ACABÓ, y un valor que no se estabilizó no es un final
    comparable.

    D143 y D144 — LOS DOS LÍMITES SON PARÁMETROS, y con sus valores por defecto
    esto hace exactamente lo mismo que antes de ellos:
    - `suelo_minimo`, 0.0 por defecto: el suelo no baja de ahí. En modo
      logarítmico se pasa None, porque allí los valores son log10 de la
      pérdida y el suelo puede ser negativo. Sin valores, el suelo de respaldo
      es `suelo_minimo`, o una década por debajo del techo si es None.
    - `techo_maximo`, None por defecto: sin límite. En modo accuracy se pasa
      1.0, porque por encima del 100 % no hay nada que enseñar.
    """
    valores = [valor
               for puntos, es_divergente in series if not es_divergente
               for _, valor in puntos if math.isfinite(valor)]
    if not valores:
        suelo = techo_respaldo - 1 if suelo_minimo is None else suelo_minimo
        return suelo, techo_respaldo
    minimo, maximo = min(valores), max(valores)
    diferencia = maximo - minimo
    margen = (diferencia * config.MARGEN_RANGO_Y_PANEL2 if diferencia > 0
              else config.MARGEN_MINIMO_Y_PANEL2)
    suelo, techo = minimo - margen, maximo + margen
    if suelo_minimo is not None:
        suelo = max(suelo_minimo, suelo)
    if techo_maximo is not None:
        techo = min(techo_maximo, techo)
    return suelo, techo


def a_escala_log(valor: float) -> float:
    """D144 — log10(max(valor, PISO_ESCALA_LOG_PANEL2)). En modo logarítmico
    TODO lo que se dibuja pasa por aquí ANTES de calcular el rango, recortar y
    pasar a píxeles, y a partir de ahí todo es lineal en ese espacio: así el
    rango, el recorte y la conversión a píxeles no necesitan saber que existe
    otra escala. Solo las etiquetas vuelven a la escala original
    (etiqueta_eje_y_log).

    Un valor no finito se devuelve tal cual, para que recortar_por_banda siga
    partiendo la curva ante él."""
    if not math.isfinite(valor):
        return valor
    return math.log10(max(valor, config.PISO_ESCALA_LOG_PANEL2))


def j_estrella(series):
    """D141 — J*, el menor J_test observado: el menor valor FINITO de las series
    de los modelos NO divergentes, sobre todas sus épocas. `series` es una
    secuencia de pares (puntos, es_divergente), con los puntos como pares
    (epoca, valor), igual que en rango_perdida. Devuelve None si no queda
    ningún valor, y entonces la línea no se dibuja.

    Los divergentes quedan fuera por la misma razón que en rango_perdida
    (D132): la época en que un modelo diverge puede dejar en el historial un
    valor que no describe a ningún modelo sano."""
    valores = [valor
               for puntos, es_divergente in series if not es_divergente
               for _, valor in puntos if math.isfinite(valor)]
    return min(valores) if valores else None


def marcas_eje_x(rango: int) -> tuple:
    """Marcas enteras del eje de épocas, desde 0 hasta el rango inclusive.

    Paso redondeado portado de tickNice de TalleRNA (panel2.js): divide el
    rango entre MARCAS_OBJETIVO_EJE_X, toma la potencia de diez inmediatamente
    inferior y redondea el cociente a 1, 2, 5 o 10 según caiga por debajo de
    1.5, 3.5 o 7.5. El paso es entero y nunca menor que 1, porque las épocas lo
    son."""
    if rango <= 0:
        raise RuntimeError(f"marcas_eje_x necesita un rango positivo: {rango}")
    bruto = rango / config.MARCAS_OBJETIVO_EJE_X
    potencia = 10 ** math.floor(math.log10(bruto))
    fraccion = bruto / potencia
    if fraccion < 1.5:
        redondo = 1
    elif fraccion < 3.5:
        redondo = 2
    elif fraccion < 7.5:
        redondo = 5
    else:
        redondo = 10
    paso = max(1, int(round(redondo * potencia)))
    return tuple(range(0, rango + 1, paso))


def marcas_eje_y(suelo: float, techo: float, divisiones: int) -> tuple:
    """divisiones + 1 valores repartidos por igual entre el suelo y el techo.
    Desde D131 el suelo ya no es siempre cero."""
    paso = (techo - suelo) / divisiones
    return tuple(suelo + paso * i for i in range(divisiones + 1))


def etiqueta_eje_y(valor: float, paso: float) -> str:
    """"0" para el cero y, para el resto, tantos decimales como pida `paso`, la
    separación entre dos marcas —la amplitud de la banda entre
    DIVISIONES_REJILLA_PANEL2—:

        decimales = min(DECIMALES_MAX_ETIQUETA_Y,
                        max(DECIMALES_ETIQUETA_Y, ceil(-log10(paso)) + 1))

    El mínimo de 3 conserva el aspecto de TalleRNA en el caso corriente: con una
    banda que cubra toda la trayectoria del entrenamiento el paso ronda las
    décimas y la cuenta da 3. El máximo de 5 acota el ancho de la etiqueta, y
    con él MARGEN_IZQ_PANEL2.

    LA NOTACIÓN EXPONENCIAL DE TalleRNA SIGUE FUERA, pero por otro motivo. El que
    daba D125 —con el eje fijo ninguna marca caía por debajo de 0.01— dejó de
    valer con D131, que hace el eje tan estrecho como las curvas. El fallo que se
    quiere evitar es que las seis marcas salgan con LA MISMA etiqueta, y eso pasa
    cuando la banda es ESTRECHA, no cuando los valores son PEQUEÑOS: con las
    curvas rondando 0.2866 y una banda de milésimas, la exponencial con un
    decimal da seis veces "2.9e-01", la misma colisión y menos legible. Lo que
    hace falta es resolución, es decir más decimales, no otra notación.

    ⚠️ EL LÍMITE SE DECLARA, NO SE PERSIGUE. Con el máximo en 5 decimales, una
    banda de amplitud menor que unas cinco diezmilésimas vuelve a dar etiquetas
    repetidas. Se acepta a sabiendas: para llegar ahí todos los modelos no
    divergentes tendrían que coincidir en todas sus épocas hasta la cuarta
    cifra, y si ocurriera el panel seguiría siendo legible, solo que con las
    marcas rotuladas igual. Es un límite elegido, no un descuido.
    """
    if valor == 0:
        return "0"
    if paso <= 0:
        raise RuntimeError(f"etiqueta_eje_y necesita un paso positivo: {paso}")
    decimales = min(config.DECIMALES_MAX_ETIQUETA_Y,
                    max(config.DECIMALES_ETIQUETA_Y,
                        math.ceil(-math.log10(paso)) + 1))
    return f"{valor:.{decimales}f}"


def etiqueta_eje_y_log(m: float) -> str:
    """D144 — La etiqueta de una marca del eje en modo logarítmico: la marca
    está en espacio log10, y la etiqueta dice 10**m en la escala original, con
    tres cifras significativas, como TalleRNA (toPrecision(3)). Por debajo de
    0.01 pasa a notación exponencial, "1.23e-3", sin ceros de relleno en el
    exponente, como la de JavaScript: el relleno de Python ("e-03") sumaría un
    carácter que MARGEN_IZQ_PANEL2 no tiene.

    Aquí la exponencial sí vuelve, y por el motivo bueno que etiqueta_eje_y
    dejaba anunciado: en log los valores SÍ son pequeños en magnitud."""
    valor = 10 ** m
    if valor < 0.01:
        mantisa, exponente = f"{valor:.2e}".split("e")
        return f"{mantisa}e{int(exponente)}"
    return f"{valor:#.3g}".rstrip(".")


def etiqueta_eje_y_porcentaje(valor: float, paso: float) -> str:
    """D143 — La etiqueta de una marca del eje en modo accuracy: el valor, en
    fracción de uno, como porcentaje sin espacio, "84.0%". Los decimales son
    los que pida el paso entre marcas, también en porcentaje, entre
    DECIMALES_MIN_PORCENTAJE y DECIMALES_MAX_PORCENTAJE:

        decimales = ceil(-log10(paso_en_porcentaje))

    Sin el +1 de etiqueta_eje_y: con esa resolución dos marcas separadas un
    paso ya salen distintas. Lanza RuntimeError con un paso no positivo, como
    etiqueta_eje_y."""
    if paso <= 0:
        raise RuntimeError(
            f"etiqueta_eje_y_porcentaje necesita un paso positivo: {paso}")
    paso_pct = paso * 100
    decimales = min(config.DECIMALES_MAX_PORCENTAJE,
                    max(config.DECIMALES_MIN_PORCENTAJE,
                        math.ceil(-math.log10(paso_pct))))
    return f"{valor * 100:.{decimales}f}%"


def _recortar_segmento(p0, p1, suelo: float, techo: float):
    """El trozo del segmento p0–p1 que cae dentro de la banda [suelo, techo],
    como (a, b, empieza_en_p0, acaba_en_p1), o None si no toca la banda. Se
    recorta solo en el eje de los valores, interpolando la época en los
    cruces. Los extremos que caen dentro se devuelven TAL CUAL, sin pasar por la
    interpolación, para que un punto del historial no se mueva por redondeo."""
    (e0, v0), (e1, v1) = p0, p1
    if v0 == v1:
        return (p0, p1, True, True) if suelo <= v0 <= techo else None
    t_suelo = (suelo - v0) / (v1 - v0)
    t_techo = (techo - v0) / (v1 - v0)
    t_entra = max(0.0, min(t_suelo, t_techo))
    t_sale = min(1.0, max(t_suelo, t_techo))
    if t_entra > t_sale:
        return None

    def en(t_):
        v = min(max(v0 + t_ * (v1 - v0), suelo), techo)
        return (e0 + t_ * (e1 - e0), v)

    empieza = t_entra == 0.0
    acaba = t_sale == 1.0
    return (p0 if empieza else en(t_entra), p1 if acaba else en(t_sale),
            empieza, acaba)


def recortar_por_banda(puntos, suelo: float, techo: float) -> tuple:
    """D128, CORREGIDA POR D133 — Parte una curva en tramos que no se salen de
    la banda [suelo, techo]. Hasta D133 se llamaba recortar_por_techo y solo
    recortaba por arriba.

    `puntos` es una secuencia de pares (epoca, valor) en espacio de DATOS, no
    de píxeles. Devuelve una tupla de tramos, cada uno una tupla de pares, con
    todos los valores dentro de la banda. Un segmento que cruza el suelo o el
    techo se corta en el cruce, interpolando linealmente la época; uno que cruza
    los dos en el mismo paso deja un tramo de dos puntos, entre los dos cruces;
    uno que queda entero fuera no aporta nada y parte el tramo.

    UN VALOR NO FINITO —NaN o infinito— TAMBIÉN PARTE EL TRAMO, sin punto de
    cruce. No es un caso teórico: enjambre.paso_modelo anexa la época ANTES de
    que verificar_divergencia la mire, así que la época en que un modelo
    diverge llega al historial con J_train a NaN o infinito. Interpolar contra
    un NaN daría un cruce en (NaN, techo), y esa coordenada llegaría a la lista
    de dibujo.

    LAS DOS SUPOSICIONES QUE D128 ESCRIBIÓ, Y CUÁL SOBREVIVIÓ. D128 recortaba
    solo contra el techo y lo justificaba con dos suposiciones, avisando de que
    si alguna se rompía esto NO avisaría: las curvas se saldrían del marco
    dibujando encima de los ejes.
    (1) SIGUE EN PIE: el rango horizontal se construye para contener todas las
        épocas dibujadas —rango_epocas nunca devuelve menos que su argumento—,
        así que ningún punto se sale por los lados. Por eso el recorte sigue
        siendo solo en el eje de los valores.
    (2) ⚠️ SE ROMPIÓ CON D131: "la pérdida y la accuracy son no negativas, así
        que ninguno se sale por abajo". Valía mientras el suelo del eje fuera
        cero. Ahora el suelo flota por encima del mínimo de los modelos que
        fijan el rango, y un modelo excluido de ese cálculo (D132) puede caer
        por debajo. Por eso el recorte es contra una BANDA y no solo contra el
        techo.
    """
    tramos = []
    actual = []
    previo = None
    for punto in puntos:
        if not math.isfinite(punto[1]):
            if actual:
                tramos.append(tuple(actual))
            actual = []
            previo = None
            continue
        if previo is None:
            if suelo <= punto[1] <= techo:
                actual = [punto]
        else:
            trozo = _recortar_segmento(previo, punto, suelo, techo)
            if trozo is None:
                if actual:
                    tramos.append(tuple(actual))
                actual = []
            else:
                a, b, empieza, acaba = trozo
                if not empieza or not actual:     # entra en la banda: abre
                    if actual:
                        tramos.append(tuple(actual))
                    actual = [a]
                actual.append(b)
                if not acaba:                     # sale de la banda: cierra
                    tramos.append(tuple(actual))
                    actual = []
        previo = punto
    if actual:
        tramos.append(tuple(actual))
    return tuple(tramos)


def punto_a_pixel(epoca: float, valor: float, area: AreaGrafica,
                  rango_x: int, suelo_y: float, techo_y: float) -> tuple:
    """De espacio de datos a píxeles dentro de la lista de dibujo. x crece a la
    derecha; y crece hacia ABAJO, así que el suelo de la banda cae en area.y1 y
    el techo en area.y0. Desde D131 el suelo ya no es siempre cero."""
    x = area.x0 + (epoca / rango_x) * (area.x1 - area.x0)
    y = area.y1 - ((valor - suelo_y) / (techo_y - suelo_y)) * (area.y1 - area.y0)
    return x, y


def alfa_curva(es_seleccionado: bool, es_hover: bool) -> int:
    """Opacidad de una curva según §8.1, por este orden de prioridad:
    seleccionada, bajo el ratón, resto.

    La rama del ratón la alimenta desde §5.2 ui.sincronizar_hover (D146), que
    es quien escribe motor.modelo_hover."""
    if es_seleccionado:
        return config.ALFA_CURVA_SELECCIONADA
    if es_hover:
        return config.ALFA_CURVA_HOVER
    return config.ALFA_CURVA_RESTO


def grosor_curva(es_seleccionado: bool) -> float:
    """Grosor de una curva según §8.1."""
    if es_seleccionado:
        return config.GROSOR_CURVA_SELECCIONADA
    return config.GROSOR_CURVA_PANEL2


def alfa_curva_test(es_seleccionado: bool, es_hover: bool) -> int:
    """D138 — Opacidad de una curva de TEST según §8.1, con la misma prioridad
    que alfa_curva: seleccionada, bajo el ratón, resto."""
    if es_seleccionado:
        return config.ALFA_TEST_SELECCIONADA
    if es_hover:
        return config.ALFA_TEST_HOVER
    return config.ALFA_TEST_RESTO


def grosor_curva_test(es_seleccionado: bool) -> float:
    """D138 — Grosor de una curva de test según §8.1."""
    if es_seleccionado:
        return config.GROSOR_TEST_SELECCIONADA
    return config.GROSOR_TEST


def trocear_en_guiones(puntos_px, largo: float, hueco: float) -> list:
    """D138 — Parte una polilínea en los guiones de una línea punteada, porque
    Dear PyGui 2.3.1 no dibuja líneas punteadas. `puntos_px` son los vértices
    en PÍXELES, ya convertidos; devuelve una lista de segmentos ((x0, y0),
    (x1, y1)), uno por cada trozo de guion, para dibujar cada uno con un
    draw_line. El patrón es `largo` px de trazo y `hueco` px sin trazo,
    empezando por el trazo.

    LA FASE DEL PATRÓN ES CONTINUA ENTRE VÉRTICES: la distancia recorrida se
    acumula a lo largo de toda la polilínea y no se reinicia en cada vértice.
    Reiniciarla haría que cada segmento empezara con un guion, y con muchas
    épocas los segmentos miden pocos píxeles: la curva de test se vería
    continua, igual que la de train. Por eso un guion puede doblar una esquina,
    y entonces sale como DOS segmentos. Un segmento de longitud cero —dos
    vértices en el mismo píxel— se salta sin mover la fase.

    RuntimeError si `largo` o `hueco` no son positivos: con un largo nulo no
    habría guiones, y con un hueco nulo la línea saldría continua sin que nada
    lo dijera.
    """
    if not (largo > 0 and hueco > 0):
        raise RuntimeError(
            f"trocear_en_guiones necesita largo y hueco positivos: "
            f"largo={largo!r}, hueco={hueco!r}")
    periodo = largo + hueco
    guiones = []
    fase = 0.0          # distancia recorrida dentro del periodo en curso
    for (x0, y0), (x1, y1) in zip(puntos_px, puntos_px[1:]):
        dx, dy = x1 - x0, y1 - y0
        longitud = math.hypot(dx, dy)
        if longitud == 0:
            continue
        t = 0.0         # distancia recorrida dentro de este segmento
        while t < longitud:
            if fase < largo:
                paso = min(largo - fase, longitud - t)
                a, b = t / longitud, (t + paso) / longitud
                guiones.append(((x0 + dx * a, y0 + dy * a),
                                (x0 + dx * b, y0 + dy * b)))
            else:
                paso = min(periodo - fase, longitud - t)
            t += paso
            fase = (fase + paso) % periodo
    return guiones


def _distancia_a_segmento(x: float, y: float, a, b) -> float:
    """Distancia del punto (x, y) al segmento a–b, no a la recta que lo
    contiene: la proyección se recorta a los extremos. Un segmento de longitud
    cero es un punto."""
    (ax, ay), (bx, by) = a, b
    dx, dy = bx - ax, by - ay
    largo2 = dx * dx + dy * dy
    if largo2 == 0:
        return math.hypot(x - ax, y - ay)
    t = max(0.0, min(1.0, ((x - ax) * dx + (y - ay) * dy) / largo2))
    return math.hypot(x - (ax + t * dx), y - (ay + t * dy))


def curva_en_punto(polilineas, x: float, y: float, tolerancia: float):
    """D147 — El id del modelo cuya curva pasa más cerca de (x, y), o None si
    ninguna queda a `tolerancia` píxeles o menos. `polilineas` es una secuencia
    de pares (id_modelo, puntos), con los puntos EN PÍXELES de la lista de
    dibujo de Panel 2: exactamente las que _dibujar_panel2 acaba de dibujar.
    Una polilínea de un solo punto —el tramo de una sola época— cuenta como
    ese punto.

    ES EL PRINCIPIO DE D71 aplicado a las curvas, como celda_en_punto lo es a
    las celdas: la búsqueda recorre la MISMA geometría que se dibujó, y no una
    versión recalculada que pudiera discrepar en silencio.

    DISTANCIA AL SEGMENTO Y NO AL VÉRTICE: entre dos épocas hay decenas de
    píxeles de curva sin ningún vértice, y medir solo a los vértices dejaría
    esa curva sin responder al ratón. Con dos curvas a la misma distancia gana
    la que aparece antes en la secuencia.

    RuntimeError con una tolerancia negativa, que no dejaría acertar nunca y
    lo haría sin avisar."""
    if tolerancia < 0:
        raise RuntimeError(
            f"curva_en_punto necesita una tolerancia no negativa: "
            f"{tolerancia}")
    mejor_id, mejor_d = None, None
    for id_modelo, puntos in polilineas:
        if not puntos:
            continue
        if len(puntos) == 1:
            d = math.hypot(x - puntos[0][0], y - puntos[0][1])
        else:
            d = min(_distancia_a_segmento(x, y, a, b)
                    for a, b in zip(puntos, puntos[1:]))
        if d <= tolerancia and (mejor_d is None or d < mejor_d):
            mejor_id, mejor_d = id_modelo, d
    return mejor_id


# ── §9.1 Panel 3 — tiempo restante (§5.3 del plan, subtarea 2) ─────────────

def estimar_tiempo_restante(series, epocas_restantes: int,
                            ventana: int) -> float | None:
    """D152 — Segundos que faltan para llegar a las épocas máximas, o None si
    no hay con qué estimarlo.

    `series` tiene una entrada por modelo ACTIVO: la lista de sus
    tiempo_epoca_s. De cada serie no vacía se toma la media de sus últimos
    `ventana` elementos, o de los que haya; se suman esas medias —los modelos
    entrenan uno detrás de otro dentro de cada época— y se multiplica por
    `epocas_restantes`. None si ninguna serie tiene datos; 0.0 si no quedan
    épocas. RuntimeError con una ventana menor que 1.

    ES UNA COTA SUPERIOR, y el texto de la interfaz lo dice ("<="): supone que
    todos los modelos activos llegan a las épocas máximas, y uno que converge
    antes se para y deja de costar tiempo.

    SE HACE POR MODELO Y NO POR ENJAMBRE para que un modelo que termina deje de
    contar EN SEGUIDA: quien llama solo pasa los activos, así que su tiempo
    sale de la suma en la época siguiente. Una media del tiempo total del
    enjambre en las últimas épocas seguiría incluyéndolo durante toda la
    ventana."""
    if ventana < 1:
        raise RuntimeError(
            f"estimar_tiempo_restante necesita una ventana de al menos 1 "
            f"época: {ventana}")
    medias = [sum(s[-ventana:]) / len(s[-ventana:]) for s in series if s]
    if not medias:
        return None
    if epocas_restantes <= 0:
        return 0.0
    return sum(medias) * epocas_restantes


def formatear_duracion(segundos: float) -> str:
    """D152 — Una duración en segundos como texto corto, en enteros y sin
    decimales: "45 s" por debajo del minuto, "4 min 20 s" por debajo de la
    hora y "1 h 12 min" a partir de ahí."""
    total = int(round(segundos))
    if total < 60:
        return f"{total} s"
    if total < 3600:
        return f"{total // 60} min {total % 60} s"
    return f"{total // 3600} h {total % 3600 // 60} min"


def formatear_accuracy(valor) -> str:
    """D156 — La accuracy de una miniatura de Panel 3, en porcentaje con un
    decimal y sin espacio: "84.3%". None —todavía no hay época que enseñar—
    da TEXTO_ACCURACY_SIN_DATOS."""
    if valor is None:
        return config.TEXTO_ACCURACY_SIN_DATOS
    return f"{valor * 100:.1f}%"


# ── Panel 4 — estadísticas del enjambre (§10.1) ─────────────────────────────
# Las dos funciones de abajo son PURAS y no saben nada de Dear PyGui: quién
# entra en el promedio y cuánto vale, separado de quién lo pinta. Es lo que
# permite ejercitarlas desde consola con modelos de mentira, que es como se
# verificaron (experimentos/verificar_55_panel4.py): el error que se teme aquí
# no se ve —un promedio sobre la población equivocada corre limpio y enseña un
# número plausible—, y por eso se comprueba en vez de mirarse.

def modelos_convergidos(modelos):
    """D165 — LA POBLACIÓN DE LAS TARJETAS DE PANEL 4: solo los modelos con
    estado == "convergido". Quedan fuera los otros tres estados de
    enjambre.py, "activo", "no_convergido" y "divergente".

    NO ES LA REGLA DE PANEL 2. Allí (D132, rango_perdida) solo se excluyen los
    divergentes, y los no convergidos sí entran. La diferencia no es un
    descuido: Panel 2 dibuja la TRAYECTORIA de cada modelo, y un modelo que
    agotó las épocas tiene trayectoria que enseñar; estas tarjetas resumen CÓMO
    ACABÓ, y un valor que nunca se estabilizó no es un final comparable con el
    de uno que sí. §10.1 de la especificación ya excluía divergentes y no
    convergidos; D165 añade que el todavía activo tampoco cuenta, porque su
    última época no es su época final — lo será dentro de un rato, con otro
    número.

    La devuelve como lista y no como generador porque quien llama la recorre
    dos veces (la cuenta y las estadísticas)."""
    return [m for m in modelos if m["estado"] == "convergido"]


class EstadisticasPanel4(NamedTuple):
    """Lo que enseñan las cuatro tarjetas de §10.1, ya calculado y sin formato:
    el formato lo pone ui.sincronizar_panel4, que es quien sabe cuántos
    decimales pide cada tarjeta.

    Los siete campos que dependen de un promedio van a None cuando todavía no
    ha convergido nadie, y entonces las tres tarjetas de promedio escriben
    "esperando" en vez de un número. n_convergidos y n_total siempre valen: la
    tarjeta de recuento tiene algo que decir desde la primera época."""
    n_convergidos: int
    n_total: int
    acc_media: float
    acc_sigma: float
    j_media: float
    j_sigma: float
    epocas_mediana: float
    epocas_min: int
    epocas_max: int


def estadisticas_panel4(convergidos, n_total: int) -> EstadisticasPanel4:
    """Las estadísticas de las cuatro tarjetas de §10.1 sobre una lista YA
    FILTRADA por modelos_convergidos. Filtrar aquí dentro escondería la
    decisión de D165 dentro de una función que se llama "estadísticas", y con
    ella el motivo por el que la población es distinta de la de Panel 2.

    n_total lo pasa quien llama, y es el tamaño del ENJAMBRE entero: esta
    función ya no lo puede saber, porque lo que recibe son los supervivientes.
    De ahí salen los "3 / 4" y el "(1 excluido)" de la tarjeta de recuento.

    De dónde sale cada número:
    - acc y J son los de la ÚLTIMA época del historial, historial[-1]. Un
      modelo convergido tiene epoca_final == len(historial), así que su última
      época es su época final; no hace falta indexar por epoca_final.
    - las épocas son modelo_dict["epoca_final"] (D166), la época en la que el
      modelo convergió. Un no convergido no tiene tal cosa —solo el tope al que
      llegó— y por eso la mediana usa la misma población que los promedios; no
      hay una alternativa razonable.

    SIGMA POBLACIONAL, ddof=0, el valor por defecto de np.std. No hay
    convención previa en el proyecto que obligue a la muestral, y con enjambres
    de 3 a 8 modelos la diferencia no cambia lo que se lee en pantalla.

    Con la lista vacía devuelve None en los siete campos que dependen de un
    promedio, y n_convergidos = 0."""
    if not convergidos:
        return EstadisticasPanel4(0, n_total, None, None, None, None,
                                  None, None, None)
    accs = np.array([m["historial"][-1]["accuracy_test"] for m in convergidos])
    jotas = np.array([m["historial"][-1]["J_test"] for m in convergidos])
    epocas = [m["epoca_final"] for m in convergidos]
    return EstadisticasPanel4(
        n_convergidos=len(convergidos),
        n_total=n_total,
        acc_media=float(accs.mean()),
        acc_sigma=float(accs.std()),
        j_media=float(jotas.mean()),
        j_sigma=float(jotas.std()),
        epocas_mediana=float(np.median(epocas)),
        epocas_min=min(epocas),
        epocas_max=max(epocas),
    )


# ── Panel 4 — costo computacional (§10.1, pestaña "Costo") ──────────────────
# Las tres primeras leen UN modelo y devuelven un número o None; las tres
# últimas convierten ese número en la cadena que se lee. Separadas por la misma
# razón que estadisticas_panel4 y ui._textos_panel4: el cálculo se puede
# comprobar contra una cuenta a mano y el formato se mira en pantalla.
#
# D169 — NINGUNA FILTRA POR ESTADO, al revés que modelos_convergidos. Un modelo
# sigue costando parámetros, tiempo y gap aunque haya divergido o aún no haya
# convergido, así que estas tarjetas enseñan el enjambre entero y se mueven
# según avanza el entrenamiento en vez de esperar a que nadie termine.
#
# D170 — SIN NINGUNA ÉPOCA DEVUELVEN None, y quien formatea escribe
# TEXTO_ACCURACY_SIN_DATOS. None y no 0.0: un cero diría "entrenó y no tardó
# nada", que es una afirmación, y lo que pasa es que todavía no hay dato.

def tiempo_epoca_medio(modelo_dict, ventana: int):
    """D169 — Media de tiempo_epoca_s de las últimas `ventana` épocas de UN
    modelo, o de las que haya si tiene menos. None con el historial vacío.

    ES POR MODELO, y ahí está la diferencia con estimar_tiempo_restante (D152),
    que hace lo mismo por ENJAMBRE y además SUMA las medias porque los modelos
    entrenan uno detrás de otro. Aquí no se suma nada: la tarjeta enseña una
    línea por modelo, y lo que compara es cuánto cuesta una época de este
    modelo frente a una del de al lado — que es justo lo que el módulo Kernel
    existe para enseñar.

    Guarda con RuntimeError y no assert, igual que estimar_tiempo_restante: una
    ventana de cero daría una división entre cero dentro de una tarjeta."""
    if ventana < 1:
        raise RuntimeError(
            f"tiempo_epoca_medio necesita una ventana de al menos 1 época: "
            f"{ventana}")
    historial = modelo_dict["historial"]
    if not historial:
        return None
    ultimas = historial[-ventana:]
    return sum(h["tiempo_epoca_s"] for h in ultimas) / len(ultimas)


def tiempo_total_s(modelo_dict):
    """D169 — Suma de tiempo_epoca_s del historial COMPLETO de un modelo: lo
    que lleva costado hasta ahora. None con el historial vacío.

    ⚠️ NUNCA 0.0 POR FALTA DE DATOS, y por eso la guarda va antes del sum() y
    no se deja caer en el cero natural de sum([]). Un cero aquí se leería como
    "entrenó y no tardó nada", que es lo contrario de lo que pasa: no ha
    entrenado. Y no se notaría, porque un 0 en una tarjeta de tiempo es un
    número perfectamente dibujable."""
    historial = modelo_dict["historial"]
    if not historial:
        return None
    return sum(h["tiempo_epoca_s"] for h in historial)


def gap_accuracy(modelo_dict):
    """D169 — accuracy_train menos accuracy_test de la ÚLTIMA época. Positivo
    es sobreajuste —acierta más en lo que ya vio—, negativo es subajuste, que es
    inusual. None con el historial vacío.

    LOS DOS TÉRMINOS SALEN DE historial[-1] Y SON COMPARABLES desde D167:
    accuracy_train es la medición sobre el subconjunto fijo del train, tomada en
    modo evaluación dentro del mismo red.eval() que accuracy_test. Antes de
    D167 era la accuracy del último lote de 16 imágenes en modo entrenamiento, y
    restar aquello de la accuracy de test daba un número que se movía por la
    muestra y por el régimen de la red más que por el modelo.

    TAMBIÉN DEVUELVE None SI accuracy_train ES None, que es lo que
    enjambre.paso_modelo escribe cuando nadie le pasó lotes_medicion
    —benchmark.py y tres arneses de experimentos/—. Restar con un None
    reventaría dentro del bucle de dibujo, lejos de la causa."""
    historial = modelo_dict["historial"]
    if not historial:
        return None
    ultima = historial[-1]
    if ultima["accuracy_train"] is None:
        return None
    return ultima["accuracy_train"] - ultima["accuracy_test"]


def formatear_parametros(n_params) -> str:
    """D169 — Los parámetros entrenables en millares: "63 K". Redondeado, como
    escribe §10.1, no truncado.

    No tiene caso sin dato: n_params existe desde que el modelo se crea (D170),
    antes de entrenar nada. Se acepta None de todos modos por simetría con las
    otras dos, para que quien pinte no tenga que recordar cuál de las cuatro
    tarjetas es la excepción."""
    if n_params is None:
        return config.TEXTO_ACCURACY_SIN_DATOS
    return config.TEXTO_PARAMETROS_PANEL4.format(n=round(n_params / 1000))


def formatear_tiempo_epoca(segundos) -> str:
    """D169 — El tiempo de una época con UN decimal: "4.2 s".

    NO USA formatear_duracion, y es deliberado: aquella redondea a enteros
    (D152), así que "4.2 s" y "4.4 s" saldrían los dos como "4 s" y la tarjeta
    dejaría de distinguir lo que existe para distinguir. El tiempo TOTAL sí la
    usa, porque ahí los números llegan a minutos y horas en CPU y un decimal de
    segundo no aporta nada."""
    if segundos is None:
        return config.TEXTO_ACCURACY_SIN_DATOS
    return config.FORMATO_TIEMPO_EPOCA_PANEL4.format(segundos)


def formatear_tiempo_total(segundos) -> str:
    """D169 — El tiempo acumulado de un modelo, con formatear_duracion: "101 s",
    "4 min 20 s", "1 h 12 min". Se pasa por aquí y no se llama a
    formatear_duracion directamente para que el caso sin dato viva en el mismo
    sitio que el de las otras tres (D170)."""
    if segundos is None:
        return config.TEXTO_ACCURACY_SIN_DATOS
    return formatear_duracion(segundos)


def formatear_gap(valor) -> str:
    """D169 — El gap de accuracy en puntos porcentuales y CON SIGNO SIEMPRE:
    "+2.1%" para el sobreajuste y "-8.4%" para el subajuste, como escribe §10.1.

    El signo explícito no es adorno: sin él, un "2.1%" y un "8.4%" en dos líneas
    de la misma tarjeta no dirían de qué lado está cada modelo, que es lo único
    que esta tarjeta enseña."""
    if valor is None:
        return config.TEXTO_ACCURACY_SIN_DATOS
    return config.FORMATO_GAP_PANEL4.format(valor * 100)


# ── Panel 4 — mejores modelos, orden y finales (§10.2, §10.3, §10.4) ────────
# Las cuatro funciones de abajo son PURAS y no saben nada de Dear PyGui, como
# modelos_convergidos y estadisticas_panel4: quién gana, quién entra y en qué
# orden, separado de quién lo pinta. Es lo que permite ejercitarlas desde
# consola con modelos de mentira, que es como se verifica la sigma de D173.

def sigma_estabilidad(modelo_dict, ventana: int):
    """D173 — La desviación típica POBLACIONAL (ddof=0) de J_train en las
    últimas `ventana` épocas de UN modelo, que es lo que §10.2 llama "más
    estable": el modelo cuya pérdida de entrenamiento se movió menos al final.

    ddof=0 y no ddof=1 por lo mismo que estadisticas_panel4: no hay convención
    previa en el proyecto, y sobre cinco épocas la diferencia no cambia cuál es
    el menor de tres o de ocho modelos.

    CON MENOS ÉPOCAS QUE LA VENTANA USA LAS QUE HAYA, igual que
    tiempo_epoca_medio. ⚠️ CON LA POBLACIÓN DE D173 ESA RAMA NO SE EJECUTA
    NUNCA: los únicos modelos que llegan aquí son los convergidos, y la primera
    convergencia posible es la ÉPOCA 10 —comparar dos ventanas de CONV_VENTANA
    épocas exige CONV_VENTANA + 1 de historial, así que la primera época
    evaluable es la 6 y hacen falta CONV_EPOCAS_CONSEC seguidas; lo dice el
    docstring de enjambre.verificar_convergencia—, de modo que todo convergido
    trae al menos diez épocas y la ventana son cinco. La rama existe solo para
    que la función NO LANCE si alguien la llama con un historial corto; no está
    resolviendo ningún caso real de Panel 4.

    None con el historial VACÍO, como tiempo_total_s y por la misma razón
    (D170): un cero diría "no se movió nada", que es una afirmación, y lo que
    pasa es que no hay ninguna época que mirar.

    Guarda con RuntimeError y nunca assert, como tiempo_epoca_medio: los assert
    desaparecen con `python -O`."""
    if ventana < 1:
        raise RuntimeError(
            f"sigma_estabilidad necesita una ventana de al menos 1 época: "
            f"{ventana}")
    historial = modelo_dict["historial"]
    if not historial:
        return None
    return float(np.std([h["J_train"] for h in historial[-ventana:]]))


class MejoresPanel4(NamedTuple):
    """Quién gana cada una de las tres etiquetas de §10.2, sin formato: el
    formato lo pone ui._textos_mejores_panel4, que es quien sabe cuántos
    decimales y qué palabras lleva cada línea.

    CADA CAMPO DE MODELOS ES UNA LISTA, no un modelo suelto, y ahí está D173:
    con empate se listan TODOS los empatados y no se desempata por id. Un
    desempate inventado diría que uno es mejor que otro cuando la cifra que se
    compara dice que son iguales.

    Las listas vienen vacías y los valores a None cuando no ha convergido
    nadie; quien pinta escribe entonces "esperando", o "ninguno convergió" si
    el entrenamiento ya terminó."""
    acc_modelos: list
    acc_valor: float
    epoca_modelos: list
    epoca_valor: int
    estable_modelos: list
    estable_valor: float


def mejores_panel4(convergidos, ventana: int) -> MejoresPanel4:
    """D173 — Las tres etiquetas de §10.2 sobre una lista YA FILTRADA por
    modelos_convergidos. Filtrar aquí dentro escondería la decisión de D165
    —la misma población que las tarjetas de Resumen— dentro de una función que
    se llama "mejores".

    De dónde sale cada una:
    - MAYOR accuracy_test: el máximo de historial[-1]["accuracy_test"]. Un
      convergido tiene epoca_final == len(historial), así que su último
      registro es el de su época final y no hay que indexar por epoca_final;
      la época que se ENSEÑA sí es epoca_final, que es el dato que responde a
      "¿cuándo lo consiguió?".
    - CONVERGIÓ ANTES: el mínimo de epoca_final. Aquí el sentido de la
      comparación se invierte y por eso no hay una sola función genérica: menos
      épocas es mejor y más accuracy también, y una función que recibiera el
      sentido por parámetro escondería justo lo que hay que leer.
    - MÁS ESTABLE: la MENOR sigma_estabilidad. Los que den None —historial
      vacío— quedan fuera de esta tercera y siguen entrando en las otras dos;
      no se les asigna un cero, que sería el mejor valor posible y los pondría
      a ganar por no tener datos.

    Los empates se comparan por igualdad exacta de float, que es lo correcto
    aquí y no una tolerancia olvidada: los tres valores salen de leer el MISMO
    registro del historial, así que dos modelos empatan cuando sus números son
    el mismo número, no cuando se parecen."""
    if not convergidos:
        return MejoresPanel4([], None, [], None, [], None)

    accs = [m["historial"][-1]["accuracy_test"] for m in convergidos]
    acc_valor = max(accs)
    acc_modelos = [m for m, v in zip(convergidos, accs) if v == acc_valor]

    epocas = [m["epoca_final"] for m in convergidos]
    epoca_valor = min(epocas)
    epoca_modelos = [m for m, v in zip(convergidos, epocas) if v == epoca_valor]

    con_sigma = [(m, sigma_estabilidad(m, ventana)) for m in convergidos]
    con_sigma = [(m, s) for m, s in con_sigma if s is not None]
    if con_sigma:
        estable_valor = min(s for _, s in con_sigma)
        estable_modelos = [m for m, s in con_sigma if s == estable_valor]
    else:
        estable_valor, estable_modelos = None, []

    return MejoresPanel4(acc_modelos, acc_valor, epoca_modelos, epoca_valor,
                         estable_modelos, estable_valor)


def orden_panel4(modelos):
    """D174 — El orden en que el histograma de §10.3 y la tabla de §10.4
    enseñan los modelos. UNA SOLA FUNCIÓN PARA LAS DOS PIEZAS, y es la mitad de
    la decisión: dos ordenaciones escritas por separado son dos que se pueden
    separar, y un histograma y una tabla que discrepan en el orden enseñarían
    que el ranking depende de dónde se mire.

    SOLO LOS TERMINADOS. Un modelo "activo" queda fuera por dos razones y basta
    cualquiera de las dos: su último registro no es su final, así que su barra
    diría un número que va a cambiar; y su historial sigue CRECIENDO mientras
    se lee, que es la lectura que D153 evita en las miniaturas de Panel 3.

    El orden, en tres tramos:
    1. los convergidos, de MAYOR a menor accuracy_test;
    2. los no convergidos, también de mayor a menor accuracy_test — tienen
       accuracy real y comparable, solo que no se estabilizó;
    3. los divergentes al final, POR ID. No se ordenan por accuracy porque no
       tienen ninguna que mirar (D175): su último registro puede ser la época
       que falló, con pesos NaN.

    La accuracy de un modelo sin historial se toma como -inf y no como 0.0, y
    solo decide su sitio DENTRO de su tramo: un cero lo empataría con un modelo
    que de verdad acertó cero, y eso es otra cosa.

    Devuelve una lista nueva y NO toca la que recibe: es el enjambre vivo del
    motor, y ordenarlo en el sitio cambiaría el orden en el que lo ven la
    rejilla de Panel 1 y las tarjetas de costo."""
    tramo = {"convergido": 0, "no_convergido": 1, "divergente": 2}

    def acc(modelo_dict):
        h = modelo_dict["historial"]
        return h[-1]["accuracy_test"] if h else float("-inf")

    terminados = [m for m in modelos if m["estado"] in tramo]
    return sorted(
        terminados,
        key=lambda m: (tramo[m["estado"]],
                       # Los divergentes NO se ordenan por accuracy: su clave
                       # de accuracy es constante y el id decide.
                       0 if m["estado"] == "divergente" else -acc(m),
                       m["id"]))


class FinalesPanel4(NamedTuple):
    """Las tres cifras finales de UN modelo para el histograma y la tabla, o
    None en cada una que no exista. Sin formato, como EstadisticasPanel4."""
    j_train: float
    j_test: float
    accuracy_test: float


def finales_panel4(modelo_dict) -> FinalesPanel4:
    """D175 — Qué números tiene derecho a enseñar un modelo terminado.

    UN DIVERGENTE NO ENSEÑA NINGUNO, y devuelve las tres a None aunque tenga
    historial. Su último registro puede ser la época en la que falló, con los
    pesos ya en NaN: escribir ese J_train en la tabla sería enseñar como
    resultado el número que precisamente dice que no hay resultado. En la tabla
    le salen guiones y en el histograma una marca corta sobre el eje.

    UN NO CONVERGIDO SÍ LOS ENSEÑA, los tres y reales. No convergió, que quiere
    decir que su pérdida no se estabilizó, no que sus números sean falsos: su
    barra se dibuja a su altura de verdad y lo que dice su estado lo dice el
    color ámbar COLOR_NO_CONVERGIDO y el texto "no conv." encima (D85).

    UN MODELO SIN NINGUNA ÉPOCA devuelve las tres a None y no lanza. Es el caso
    del divergente que se quedó sin memoria en la época 1 (enjambre.py deja
    epoca_final = 0 y el historial vacío), y tiene que atravesar el histograma
    y la tabla sin que nada reviente: un fallo de memoria no puede además
    tumbar el panel que lo tiene que contar."""
    if modelo_dict["estado"] == "divergente" or not modelo_dict["historial"]:
        return FinalesPanel4(None, None, None)
    ultimo = modelo_dict["historial"][-1]
    return FinalesPanel4(ultimo["J_train"], ultimo["J_test"],
                         ultimo["accuracy_test"])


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
