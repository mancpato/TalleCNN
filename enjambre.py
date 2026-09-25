"""
enjambre.py — TalleCNN
Generación del enjambre de modelos por módulo (§3.2 plan, §5–§6 spec). Cada
módulo (Kernel, Filtros, Profundidad, Pooling, Variantes) produce una lista de
modelos que difieren en exactamente un aspecto de su arquitectura, partiendo de
la Base del dataset activo. Aquí solo se construyen los modelos, sus
optimizadores y sus metadatos en estado 'activo' con historial vacío; el bucle
de entrenamiento (§3.3) y los criterios de terminación (§3.4) cierran el núcleo
del motor: convergencia por media móvil, divergencia numérica y límite de épocas.
"""

import math
import time

import torch.nn as nn
import torch.optim as optim
import torch

from modelo import TalleCNN, contar_parametros
import config


# Hiperparámetros del optimizador, fijos en los cinco módulos (§2.2 spec).
LR = 1e-3
BETAS = (0.9, 0.999)
EPS = 1e-8
WEIGHT_DECAY = 0.0


def _crear_modelo(id_modelo: int, etiqueta: str, color, arquitectura: dict,
                  dispositivo: str, usar_aug: bool = False, *,
                  variante: int) -> dict:
    """
    Construye el dict de un modelo del enjambre a partir de su arquitectura:
    instancia la red, la mueve al dispositivo, crea su optimizador Adam con los
    hiperparámetros fijos y deja todos los campos de estado/visualización en sus
    valores iniciales (historial vacío, estado 'activo', snapshots y mapas en
    None). usar_aug es un flag del modelo (solo relevante en Variantes), sin
    efecto sobre la arquitectura.

    D160 — id Y variante SON DOS COSAS. id es la posición en la lista que
    devuelve el módulo, 0..n-1 (D25, intacta). variante es el índice del modelo
    en la tabla COMPLETA de su módulo, y de él salen la etiqueta y el color.
    Coinciden solo mientras se construye la tabla entera; con una selección
    salteada (Kernel sin 5×5: ids 0 y 1, variantes 0 y 2) dejan de coincidir.
    Es obligatorio y por nombre: un valor por defecto rotularía en silencio
    con la variante equivocada.
    """
    red = TalleCNN(arquitectura).to(dispositivo)
    optimizador = optim.Adam(red.parameters(), lr=LR, betas=BETAS, eps=EPS,
                             weight_decay=WEIGHT_DECAY)
    # D16/D22: snapshot de época 0 aquí (no en app.py) para que sea cierto por
    # todos los caminos, incluido benchmark.py — tras "Reiniciar" los Grad-CAM
    # de época 0 deben poder mostrarse sin haber entrenado nada.
    snapshot_epoca_0 = {k: v.cpu().clone() for k, v in red.state_dict().items()}
    return {
        "id": id_modelo,
        "variante": variante,        # D160 — índice en la tabla del módulo
        "etiqueta": etiqueta,
        "color": color,
        "arquitectura": arquitectura,
        "red": red,
        "optimizador": optimizador,
        "usar_aug": usar_aug,
        "historial": [],
        "estado": "activo",
        "epoca_final": None,
        "motivo": None,
        "contador_conv": 0,
        "n_params": contar_parametros(red),
        "snapshots": {0: snapshot_epoca_0},
        "grad_cam_actual": None,
        "grad_cam_epoca": 0,
        # D74 — ¿ha llegado YA algún paquete visual para esta celda en esta
        # vida del enjambre? Nace en False y lo pone a True app._aplicar_paquete
        # en CUANTO llega un paquete, tenga mapa o no.
        #
        # NO SE DEDUCE de grad_cam_epoca, y por eso existe: esa época vale 0 al
        # nacer el modelo, y una celda que FALLA en la época 0 la deja también
        # en 0. Los dos casos darían el mismo número, y son cosas distintas que
        # el panel tiene que pintar distinto — negro el "aún no ha llegado
        # nada", imagen limpia el "llegó y falló". Tampoco sirve
        # grad_cam_actual is None, que es None en los dos.
        #
        # Es cambio de ESQUEMA del diccionario de modelo: la §14 de
        # TalleCNNspec.md lo registra en el commit de documentación de §4.3.b.
        "grad_cam_recibido": False,
        # I34, D183 — índice del carrete con el que se calculó lo último que el
        # canal visual aplicó a este modelo: el mapa, y los feature maps si los
        # hay. None = no ha llegado ningún paquete. Lo escribe
        # app._aplicar_paquete, junto a grad_cam_recibido.
        #
        # NO BASTA LA IMAGEN ACTIVA (motor.imagen_activa_idx), y por eso existe.
        # La activa cambia en el acto con el clic en el carrete; el mapa, un
        # paquete después. Con la activa en la clave de repintado, la celda se
        # repintaba con el fondo nuevo y el mapa viejo, y al llegar el mapa
        # nuevo la clave ya no cambiaba y nadie repintaba (I34). Las claves de
        # ui.py y el fondo de cada celda leen este campo: un mapa se pinta
        # siempre sobre la imagen para la que se calculó.
        "imagen_visual_idx": None,
        # D43: lista de longitud variable — el número de bloques Conv va de 1 a
        # 3 según la arquitectura (D26), no siempre 2. feature_maps_epoca es el
        # hermano de grad_cam_epoca: sin él, al rebobinar con el slider temporal
        # (§4.5) no habría forma de saber de qué época son los mapas dibujados.
        "feature_maps": None,        # list[np.ndarray]|None, uno por bloque Conv
        "feature_maps_epoca": 0,
        "imagen_rec": None,
    }


def _arquitectura_comun(base: dict, filtros, kernel, pool_despues, stride_conv,
                        fc_oculta, tipo_pool="max", usar_bn=False, usar_ae=False):
    """Ensambla el dict de arquitectura completo que espera modelo.py, tomando
    canales y clases de la Base del dataset y el resto de los argumentos del
    módulo. Centraliza los campos comunes para que las cinco funciones internas
    no repitan la estructura."""
    return {
        "canales_entrada": base["canales_entrada"],
        "n_clases": base["n_clases"],
        "filtros": filtros,
        "kernel": kernel,
        "pool_despues": pool_despues,
        "stride_conv": stride_conv,
        "tipo_pool": tipo_pool,
        "stride_pool": 2,
        "fc_oculta": fc_oculta,
        "usar_bn": usar_bn,
        "usar_ae": usar_ae,
    }


# ── Tablas de los módulos ────────────────────────────────────────────────────
# A nivel de módulo, y no dentro de cada función, porque de su longitud sale
# cuántas casillas tiene cada módulo en Panel 3 (_N_CASILLAS, D159). Cada tabla
# va en el orden en que el módulo numera sus variantes, y ese índice es el
# campo "variante" de cada modelo (D160).

# Kernel (§5.1): 1×1, 3×3, 5×5 y 5×7 (D136, implantada en D164).
_KERNELS = [(1, 1), (3, 3), (5, 5), (5, 7)]

# Filtros: multiplicadores sobre filtros_base. ×1 coincide con la Base.
_MULTIPLICADORES_FILTROS = [0.5, 1, 2, 4]

# Profundidad, A0→A5: (índices de filtro sobre (f1, f2, f3), pooling tras cada
# bloque, ¿lleva capa oculta?). f1 y f2 son filtros_base y f3 = 2·f2.
_VARIANTES_PROFUNDIDAD = [
    ((0,),      (False,),            False),  # A0
    ((0,),      (True,),             False),  # A1
    ((0, 1),    (True, True),        False),  # A2
    ((0, 1),    (True, True),        True),   # A3 (= Base)
    ((0, 1, 2), (True, True, False), False),  # A4
    ((0, 1, 2), (True, True, False), True),   # A5
]

# Pooling: (tipo_pool, pool_despues, stride_conv).
_OPCIONES_POOLING = [
    ("max",  (True, True),   (1, 1)),
    ("avg",  (True, True),   (1, 1)),
    ("none", (False, False), (2, 2)),
]

# Variantes: (AE, BN, Aug), en orden V0..V7 (tabla §6.5).
_COMBINACIONES_VARIANTES = [
    (False, False, False),  # V0 base
    (True,  False, False),  # V1 AE
    (False, True,  False),  # V2 BN
    (False, False, True),   # V3 Aug
    (True,  True,  False),  # V4 AE+BN
    (True,  False, True),   # V5 AE+Aug
    (False, True,  True),   # V6 BN+Aug
    (True,  True,  True),   # V7 AE+BN+Aug
]
# Las tres palancas de Variantes, en el orden de los factores de arriba.
_PALANCAS_VARIANTES = ("AE", "BN", "Aug")

# D159 — cuántas casillas tiene cada módulo en Panel 3: una por modelo en los
# cuatro primeros, una por palanca en Variantes.
_N_CASILLAS = {
    "kernel": len(_KERNELS),
    "filtros": len(_MULTIPLICADORES_FILTROS),
    "profundidad": len(_VARIANTES_PROFUNDIDAD),
    "pooling": len(_OPCIONES_POOLING),
    "variantes": len(_PALANCAS_VARIANTES),
}


# ── Selección por módulo (D159) ──────────────────────────────────────────────

def _validar_seleccion(modulo: str, seleccion) -> None:
    """D159 — Lanza RuntimeError si la selección está mal formada: módulo
    desconocido, algo que no es una tupla, longitud distinta del número de
    casillas del módulo, alguna entrada que no es bool, o Pooling sin las tres
    marcadas. Es un fallo de programa, no un gesto del alumno: los gestos
    inválidos los describe problema_seleccion devolviendo un motivo."""
    if modulo not in _N_CASILLAS:
        raise RuntimeError(f"Selección para un módulo desconocido: {modulo!r}. "
                           f"Opciones: {sorted(_N_CASILLAS)}")
    n = _N_CASILLAS[modulo]
    if not isinstance(seleccion, tuple) or len(seleccion) != n:
        raise RuntimeError(
            f"Selección mal formada para {modulo!r}: se esperaba una tupla de "
            f"{n} bool y llegó {seleccion!r}.")
    if not all(isinstance(s, bool) for s in seleccion):
        raise RuntimeError(
            f"Selección mal formada para {modulo!r}: todas las entradas tienen "
            f"que ser bool y llegó {seleccion!r}.")
    if modulo == "pooling" and not all(seleccion):
        raise RuntimeError(
            f"Selección de Pooling sin las tres opciones: {seleccion!r}. §9.2 "
            f"fija los tres modelos, y sus casillas no son editables.")


def seleccion_defecto(modulo: str, dispositivo: str) -> tuple:
    """D159 — La selección con la que nace cada módulo: una tupla de bool con
    una entrada por casilla de Panel 3, en el orden de sus filas. Todo marcado,
    salvo Profundidad, que marca las min(recorte, 6) primeras en orden A0→A5,
    que es lo que se construía antes de haber selección (D104). En Variantes
    las entradas son las tres palancas AE, BN y Aug, y el recorte no las toca:
    limita combinaciones, no palancas."""
    if modulo not in _N_CASILLAS:
        raise RuntimeError(f"Módulo desconocido: {modulo!r}. "
                           f"Opciones: {sorted(_N_CASILLAS)}")
    n = _N_CASILLAS[modulo]
    if modulo == "profundidad":
        k = min(config.max_modelos_enjambre(dispositivo), n)
        return tuple(i < k for i in range(n))
    return (True,) * n


def problema_seleccion(modulo: str, seleccion: tuple,
                       dispositivo: str) -> str | None:
    """D159 — Qué impide entrenar con esta selección: None si nada, "minimo" o
    "maximo". Las reglas viven aquí, junto a las tablas que describen, y no en
    la interfaz:

    - Kernel, Filtros y Profundidad piden al menos dos modelos (§9.2): con uno
      no hay nada que comparar.
    - Profundidad no puede pasar del recorte del dispositivo. Es el único
      módulo donde el alumno puede pedir más modelos de los que caben: Kernel,
      Filtros y Pooling no llegan al recorte, y Variantes lo aplica truncando
      las combinaciones, como antes.
    - Variantes pide al menos una palanca. Con ninguna solo quedaría V0.
    - Pooling va siempre con las tres, y lo demás es selección mal formada.

    Una selección mal formada lanza RuntimeError (_validar_seleccion)."""
    _validar_seleccion(modulo, seleccion)
    marcadas = sum(seleccion)
    if modulo in ("kernel", "filtros", "profundidad") and marcadas < 2:
        return "minimo"
    if (modulo == "profundidad"
            and marcadas > config.max_modelos_enjambre(dispositivo)):
        return "maximo"
    if modulo == "variantes" and marcadas == 0:
        return "minimo"
    return None


def _indices_seleccionados(seleccion: tuple) -> list:
    """Los índices de tabla marcados, en orden. De cada uno sale la variante
    (D160); su posición en esta lista es el id (D25)."""
    return [i for i, marcada in enumerate(seleccion) if marcada]


# ── Módulos ──────────────────────────────────────────────────────────────────
# D160 — cada función construye SOLO lo seleccionado. El id es la posición en
# la lista devuelta, 0..n-1 (D25); la variante, la etiqueta y el color salen
# del índice en la tabla del módulo.

def _enjambre_kernel(base, dispositivo, seleccion):
    """Hasta cuatro modelos que varían solo el tamaño de kernel (§5.1 Kernel):
    1×1, 3×3, 5×5 y 5×7. El resto de la arquitectura es la Base del dataset.

    D136 — EL 1×1 ENTRA Y NO ENTRAN 7×7 NI 9×9, y lo decide una medición, no el
    gusto: experimentos/medir_kernels.py, tres semillas y quince épocas sobre
    Fashion-MNIST. De 1×1 a 3×3 se ganan 2.5 puntos de accuracy y la peor
    semilla del 3×3 supera a la mejor del 1×1; de 3×3 a 9×9 la accuracy no se
    mueve más que el ruido de semilla, 0.36 puntos. Con los cuatro, el módulo
    enseña el equilibrio entre sesgo y varianza en una sola pantalla: el 1×1
    subajusta —no mira píxeles vecinos, así que la información espacial solo
    entra por el pooling y la cabeza FC— y los grandes memorizan, con la brecha
    J_test − J_train creciendo en escalones sin solape hasta el 5×7.

    Cuatro modelos son exactamente el tope de CPU (config.MAX_MODELOS_CPU), así
    que ahí el módulo va lleno y desmarcar una casilla es la única forma de
    dejar sitio."""
    modelos = []
    for pos, i in enumerate(_indices_seleccionados(seleccion)):
        k = _KERNELS[i]
        arq = _arquitectura_comun(
            base, filtros=base["filtros_base"], kernel=k,
            pool_despues=(True, True), stride_conv=(1, 1),
            fc_oculta=base["fc_oculta"],
        )
        etiqueta = f"Kernel {k[0]}×{k[1]}"
        modelos.append(_crear_modelo(pos, etiqueta, config.PALETA_KERNEL[i],
                                     arq, dispositivo, variante=i))
    return modelos


def _enjambre_filtros(base, dispositivo, seleccion):
    """Hasta cuatro modelos que escalan el número de filtros proporcionalmente
    sobre filtros_base (×0.5, ×1, ×2, ×4). ×1 coincide exactamente con la
    Base."""
    f1_base, f2_base = base["filtros_base"]
    modelos = []
    for pos, i in enumerate(_indices_seleccionados(seleccion)):
        m = _MULTIPLICADORES_FILTROS[i]
        f1, f2 = round(f1_base * m), round(f2_base * m)
        arq = _arquitectura_comun(
            base, filtros=(f1, f2), kernel=base["kernel_base"],
            pool_despues=(True, True), stride_conv=(1, 1),
            fc_oculta=base["fc_oculta"],
        )
        etiqueta = f"×{m} ({f1}/{f2})"
        modelos.append(_crear_modelo(pos, etiqueta, config.PALETA_FILTROS[i],
                                     arq, dispositivo, variante=i))
    return modelos


def _enjambre_profundidad(base, dispositivo, seleccion):
    """Hasta seis variantes de profundidad A0–A5, escalando filtros_base (no los
    literales de la spec) para preservar comparabilidad entre datasets. A3
    coincide exactamente con la Base. Construye las marcadas en la selección;
    el recorte del dispositivo ya no se aplica aquí, lo impone
    problema_seleccion (D159)."""
    f1, f2 = base["filtros_base"]
    fs = (f1, f2, f2 * 2)
    modelos = []
    for pos, i in enumerate(_indices_seleccionados(seleccion)):
        idx_filtros, pool_despues, usa_fc = _VARIANTES_PROFUNDIDAD[i]
        filtros = tuple(fs[j] for j in idx_filtros)
        stride_conv = tuple(1 for _ in filtros)
        arq = _arquitectura_comun(
            base, filtros=filtros, kernel=base["kernel_base"],
            pool_despues=pool_despues, stride_conv=stride_conv,
            fc_oculta=base["fc_oculta"] if usa_fc else None,
        )
        modelos.append(_crear_modelo(pos, f"A{i}", config.PALETA_PROF[i],
                                     arq, dispositivo, variante=i))
    return modelos


def _enjambre_pooling(base, dispositivo, seleccion):
    """Tres modelos que varían la estrategia de reducción espacial: MaxPool,
    AvgPool y 'sin pool' simulado con stride=2 en las Conv (§ módulo Pooling).
    Las tres producen el mismo tamaño tras flatten. La selección es siempre la
    de las tres (_validar_seleccion); se recorre igual que en los demás
    módulos para que id y variante salgan por el mismo camino."""
    modelos = []
    for pos, i in enumerate(_indices_seleccionados(seleccion)):
        tipo_pool, pool_despues, stride_conv = _OPCIONES_POOLING[i]
        arq = _arquitectura_comun(
            base, filtros=base["filtros_base"], kernel=base["kernel_base"],
            pool_despues=pool_despues, stride_conv=stride_conv,
            fc_oculta=base["fc_oculta"], tipo_pool=tipo_pool,
        )
        modelos.append(_crear_modelo(pos, config.ETIQUETAS_POOL[i],
                                     config.PALETA_POOL[i], arq, dispositivo,
                                     variante=i))
    return modelos


def _enjambre_variantes(base, dispositivo, seleccion):
    """Las combinaciones de las palancas (AE, BN, Aug) que la selección permite,
    en orden V0..V7 (tabla §6.5), y truncadas después al recorte del
    dispositivo, 4 en CPU u 8 en GPU. usar_aug es un flag del modelo, no de la
    arquitectura, y SÍ TIENE EFECTO: avanzar_enjambre lo consume para elegir
    entre loader_train y loader_train_aug.

    D159 — DISEÑO FACTORIAL SOBRE LAS PALANCAS ENCENDIDAS: una combinación
    entra si todo factor cuya palanca está apagada vale False en ella. Con AE y
    BN salen V0, V1, V2 y V4; con las tres en CPU, V0..V3, como antes de haber
    selección.

    I32 ESTÁ RESUELTA, por D121: app.cambiar_modulo construye el cargador
    aumentado al entrar en Variantes si todavía no existe, y avanzar_enjambre
    lanza RuntimeError si un modelo con usar_aug llega sin él, en vez de caer
    al cargador normal sin avisar."""
    modelos = []
    candidatas = [i for i, combo in enumerate(_COMBINACIONES_VARIANTES)
                  if all(palanca or not factor
                         for factor, palanca in zip(combo, seleccion))]
    n = config.max_modelos_enjambre(dispositivo)
    for pos, i in enumerate(candidatas[:n]):
        usar_ae, usar_bn, usar_aug = _COMBINACIONES_VARIANTES[i]
        arq = _arquitectura_comun(
            base, filtros=base["filtros_base"], kernel=base["kernel_base"],
            pool_despues=(True, True), stride_conv=(1, 1),
            fc_oculta=base["fc_oculta"], usar_bn=usar_bn, usar_ae=usar_ae,
        )
        modelos.append(_crear_modelo(pos, config.ETIQUETAS_VARIANTES[i],
                                     config.PALETA_VARIANTES[i], arq,
                                     dispositivo, usar_aug=usar_aug,
                                     variante=i))
    return modelos


# ── Despacho ─────────────────────────────────────────────────────────────────

_DESPACHO = {
    "kernel": _enjambre_kernel,
    "filtros": _enjambre_filtros,
    "profundidad": _enjambre_profundidad,
    "pooling": _enjambre_pooling,
    "variantes": _enjambre_variantes,
}


def generar_enjambre(modulo_activo: str, dataset_nombre: str, semilla: int,
                     dispositivo: str, seleccion: tuple | None = None) -> list:
    """
    Genera el enjambre de modelos para el módulo y dataset activos. Fija la
    semilla global una sola vez antes de instanciar cualquier modelo (§4.5: no
    hay semillas por modelo en TalleCNN) y despacha a la función interna del
    módulo, partiendo de la arquitectura Base del dataset.

    D159 — seleccion es la tupla de casillas de Panel 3 del módulo; con None se
    usa seleccion_defecto. Una selección que problema_seleccion no acepta
    lanza RuntimeError: la interfaz la filtra antes, así que llegar aquí con
    ella es un fallo de programa.
    """
    torch.manual_seed(semilla)
    if dispositivo == "cuda":
        torch.cuda.manual_seed_all(semilla)

    if modulo_activo not in _DESPACHO:
        raise ValueError(f"Módulo desconocido: {modulo_activo!r}. "
                         f"Opciones: {sorted(_DESPACHO)}")

    if seleccion is None:
        seleccion = seleccion_defecto(modulo_activo, dispositivo)
    problema = problema_seleccion(modulo_activo, seleccion, dispositivo)
    if problema is not None:
        raise RuntimeError(
            f"generar_enjambre: la selección {seleccion!r} de {modulo_activo!r} "
            f"no se puede entrenar ({problema}).")

    base = config.ARQUITECTURA_BASE_POR_DATASET[dataset_nombre]
    return _DESPACHO[modulo_activo](base, dispositivo, seleccion)


# ── Entrenamiento (§3.3) ─────────────────────────────────────────────────────

def paso_modelo(modelo_dict: dict, loader_train, loader_test,
                dispositivo: str, evento_parada=None,
                lotes_medicion=None) -> dict | None:
    """
    Avanza UN modelo exactamente una época: recorre todo loader_train con Adam,
    luego evalúa accuracy_train sobre lotes_medicion y J_test y accuracy_test
    sobre loader_test completo (sin gradientes ni aug). Si el modelo tiene AE,
    la pérdida es compuesta
    L_total = L_clf + λ·L_rec. Guarda las métricas en el historial y un snapshot
    del state_dict (en CPU) cada SNAPSHOT_CADA_N épocas. Devuelve el dict de
    métricas (el mismo objeto que se anexó al historial). No aplica criterios de
    terminación: eso es §3.4.

    Si se pasa `evento_parada` (threading.Event) y está activo al inicio de un
    batch de TRAIN o de TEST, la época se ABORTA y se devuelve None (D19,
    ampliado en §4.0.c.1: el check original solo cubría train). El aborto
    ocurre antes del append al historial y antes del snapshot en ambos casos:
    una época abortada no deja rastro en el modelo. Los pesos quedan a medio
    camino y al continuar esa época se reinicia — coste documentado y
    aceptado.

    D167 — accuracy_train SE MIDE SOBRE lotes_medicion, un subconjunto fijo de
    unas TAMANO_MEDICION_ACC_TRAIN imágenes del propio train, el mismo para
    todos los modelos del enjambre durante toda su vida
    (datos.crear_lotes_medicion). Antes se medía sobre el ÚLTIMO LOTE de la
    época, que con los valores por defecto son 16 imágenes y no 64 —10000
    ejemplos en lotes de 64 dejan un resto de 16—, así que solo podía tomar 17
    valores, a saltos de 6.25 puntos porcentuales. Eso es más grueso que las
    diferencias de uno a tres puntos que los módulos existen para enseñar, que
    es la misma razón por la que D143 decidió no dibujar aquella curva. Y
    además cambiaba de imágenes en cada época, así que su ruido no se promediaba
    con el tiempo.

    SIN lotes_medicion, accuracy_train QUEDA EN None Y NO SE VUELVE AL ÚLTIMO
    LOTE. El parámetro es opcional porque hay llamadas fuera de la aplicación
    —benchmark.py y tres arneses de experimentos/— que no lo pasan, y ninguna
    lee accuracy_train. Devolver None dice "nadie lo midió"; caer al último
    lote dejaría dos fórmulas vivas para el mismo campo, que es como una se
    queda atrás cuando la otra cambia.

    ES UNA SECUENCIA DE TENSORES, NO UN DataLoader, y da igual aquí: el bucle
    de abajo solo la recorre y mueve cada lote al dispositivo, que es lo mismo
    que hacía con un cargador. El porqué del cambio está en
    datos.crear_lotes_medicion y tiene que ver con lo que costaba, no con lo
    que mide.

    SE MIDE EN MODO EVALUACIÓN, dentro del mismo red.eval() que el test, y eso
    importa en Variantes: un modelo con normalización por lotes usa ahí sus
    estadísticas acumuladas, las mismas con las que se mide accuracy_test. Con
    red.train() los dos términos del gap saldrían de dos regímenes distintos y
    su resta no diría nada.

    LA MEDICIÓN CUENTA DENTRO DE tiempo_epoca_s, igual que ya contaba la pasada
    de test: el cronómetro se para después. Es una pasada más por época y por
    modelo, y "tiempo/época" tiene que decir lo que la época cuesta de verdad.
    """
    red = modelo_dict["red"]               # ya en dispositivo
    optimizador = modelo_dict["optimizador"]
    usar_ae = modelo_dict["arquitectura"]["usar_ae"]
    epoca = len(modelo_dict["historial"]) + 1  # 1-indexed: la que completamos

    criterio_clf = nn.CrossEntropyLoss()
    criterio_rec = nn.MSELoss()            # solo se usa si usar_ae

    t0 = time.perf_counter()

    # ── Fase train ───────────────────────────────────────────────────────────
    red.train()
    suma_loss_train = 0.0
    n_batches = 0

    for imgs, etiquetas in loader_train:
        # D19: parada cooperativa entre batches. El return queda antes del
        # append al historial y antes del snapshot, así que una época
        # abortada no deja rastro en el modelo.
        if evento_parada is not None and evento_parada.is_set():
            return None

        imgs = imgs.to(dispositivo)
        etiquetas = etiquetas.to(dispositivo)

        optimizador.zero_grad()
        logits, reconstruccion = red(imgs)

        L_clf = criterio_clf(logits, etiquetas)
        if usar_ae:
            L_rec = criterio_rec(reconstruccion, imgs)
            L_total = L_clf + config.LAMBDA_AE * L_rec
        else:
            L_total = L_clf

        L_total.backward()
        optimizador.step()

        suma_loss_train += L_total.item()
        n_batches += 1

    J_train = suma_loss_train / n_batches

    red.eval()

    # ── Fase de medición de accuracy_train (D167) ────────────────────────────
    # El subconjunto FIJO del train, el mismo para todo el enjambre y ya
    # convertido a tensores. Sin lotes, accuracy_train se queda en None: ver
    # el docstring.
    accuracy_train = None
    if lotes_medicion is not None:
        correctos_medicion = 0
        total_medicion = 0
        with torch.no_grad():
            for imgs_m, etiquetas_m in lotes_medicion:
                # Mismo check de D19 que las otras dos fases, y por la misma
                # razón: el append al historial y el snapshot van después, así
                # que abortar aquí tampoco deja rastro en el modelo.
                if evento_parada is not None and evento_parada.is_set():
                    return None

                imgs_m = imgs_m.to(dispositivo)
                etiquetas_m = etiquetas_m.to(dispositivo)
                logits_m, _ = red(imgs_m)   # _ descarta reconstruccion
                preds_m = logits_m.argmax(dim=1)
                correctos_medicion += (preds_m == etiquetas_m).sum().item()
                total_medicion += etiquetas_m.size(0)
        accuracy_train = correctos_medicion / total_medicion

    # ── Fase test ──────────────────────────────────────────────────────────--
    suma_loss_test = 0.0
    n_batches_test = 0
    correctos_test = 0
    total_test = 0

    with torch.no_grad():
        for imgs_t, etiquetas_t in loader_test:
            # D19/§4.0.c.1: mismo check que en train. El append al historial
            # (336) y el snapshot (338) van después, así que abortar a media
            # evaluación tampoco deja rastro.
            if evento_parada is not None and evento_parada.is_set():
                return None

            imgs_t = imgs_t.to(dispositivo)
            etiquetas_t = etiquetas_t.to(dispositivo)
            logits_t, _ = red(imgs_t)      # _ descarta reconstruccion en test
            suma_loss_test += criterio_clf(logits_t, etiquetas_t).item()
            n_batches_test += 1
            preds_t = logits_t.argmax(dim=1)
            correctos_test += (preds_t == etiquetas_t).sum().item()
            total_test += etiquetas_t.size(0)

    J_test = suma_loss_test / n_batches_test
    accuracy_test = correctos_test / total_test
    tiempo_epoca_s = time.perf_counter() - t0

    # ── Historial y snapshot ─────────────────────────────────────────────────
    metricas = {
        "epoca": epoca,
        "J_train": J_train,
        "J_test": J_test,
        "accuracy_train": accuracy_train,
        "accuracy_test": accuracy_test,
        "tiempo_epoca_s": tiempo_epoca_s,
    }
    modelo_dict["historial"].append(metricas)

    if epoca % config.SNAPSHOT_CADA_N == 0:
        # Snapshot siempre en CPU para no acumular VRAM con estados históricos.
        modelo_dict["snapshots"][epoca] = {
            k: v.cpu().clone()
            for k, v in modelo_dict["red"].state_dict().items()
        }

    return metricas


# ── Criterios de terminación (§3.4) ──────────────────────────────────────────

def verificar_convergencia(modelo_dict: dict) -> bool:
    """
    Decide si un modelo ha convergido comparando dos medias móviles consecutivas
    de ventana CONV_VENTANA sobre J_train y sobre accuracy_test, más una guardia
    de calidad. Las tres condiciones deben cumplirse durante CONV_EPOCAS_CONSEC
    épocas seguidas:

      cond1  estabilidad: |mm_J[t] − mm_J[t−1]| < CONV_J_UMBRAL
      cond2  la accuracy no empeora: mm_acc[t] >= mm_acc[t−1] − CONV_TOL_ACC
      cond3  el modelo aprendió algo: J_test[t] < log(n_clases)/2

    cond3 extrapola la spec (D8): cond1+cond2 detectan solo estabilidad, y un
    modelo muerto (J_train plano en log K, accuracy plana en 1/K) las cumple
    trivialmente — el bug B15/B19 de TalleRNA. cond3 se evalúa sobre el valor
    PUNTUAL de la última época, no sobre media móvil: es una guardia de "ha
    aprendido", no una detección de estabilidad.

    Comparar dos ventanas de 5 épocas exige 6 épocas de historial, así que la
    primera época evaluable es la 6 y la primera convergencia posible la 10
    (corrige la spec §12.4, que decía "a partir de la época 5").

    EFECTO SECUNDARIO: actualiza modelo_dict["contador_conv"] — lo incrementa si
    se cumplen las tres condiciones y lo pone a 0 (reset, no decremento) si no.
    """
    historial = modelo_dict["historial"]
    t = len(historial)                       # historial[i]["epoca"] == i + 1

    # Se necesitan CONV_VENTANA + 1 épocas para tener dos ventanas completas.
    if t < config.CONV_VENTANA + 1:
        modelo_dict["contador_conv"] = 0
        return False

    # Ventana actual   → épocas t−4..t     Ventana anterior → épocas t−5..t−1
    actual = historial[t - config.CONV_VENTANA:t]
    anterior = historial[t - config.CONV_VENTANA - 1:t - 1]

    def _media(ventana, clave):
        return sum(e[clave] for e in ventana) / len(ventana)

    mm_J_actual = _media(actual, "J_train")
    mm_J_anterior = _media(anterior, "J_train")
    mm_acc_actual = _media(actual, "accuracy_test")
    mm_acc_anterior = _media(anterior, "accuracy_test")

    n_clases = modelo_dict["arquitectura"]["n_clases"]

    cond1 = abs(mm_J_actual - mm_J_anterior) < config.CONV_J_UMBRAL
    cond2 = mm_acc_actual >= mm_acc_anterior - config.CONV_TOL_ACC
    cond3 = historial[-1]["J_test"] < math.log(n_clases) / 2

    if cond1 and cond2 and cond3:
        modelo_dict["contador_conv"] += 1
    else:
        modelo_dict["contador_conv"] = 0

    return modelo_dict["contador_conv"] >= config.CONV_EPOCAS_CONSEC


def verificar_divergencia(modelo_dict: dict) -> str | None:
    """
    Detecta colapso numérico o explosión de la pérdida y devuelve el motivo
    ('nan' | 'explosion') o None si el modelo sigue sano. El motivo 'sin_memoria'
    no se detecta aquí: nace de la excepción de OOM en avanzar_enjambre.

    Hay dos detectores de explosión y hacen falta los dos (D14). El de ratio
    (J[t] > J[t−1]·10) no puede ver una explosión que ocurre DENTRO de la época
    1: no existe J[t−1], y a partir de la época 2 Adam re-normaliza y J baja, con
    lo que la ventana de detección se cierra de forma permanente. El absoluto
    (J > DIV_J_ABS_FACTOR·log K) sí dispara en la época 1.

    El orden importa: primero NaN/Inf (barato, sobre J_train), luego NaN en los
    parámetros de la red, y solo al final las explosiones. Con J_train = NaN toda
    comparación devuelve False, así que comprobar la explosión antes dejaría
    pasar un modelo ya muerto reportándolo con el motivo equivocado.
    """
    historial = modelo_dict["historial"]
    if len(historial) == 0:
        return None

    J_train = historial[-1]["J_train"]

    if math.isnan(J_train) or math.isinf(J_train):
        return "nan"

    if any(not torch.isfinite(p).all()
           for p in modelo_dict["red"].parameters()):
        return "nan"

    # Explosión absoluta: no depende de la época anterior, así que puede
    # disparar ya en la época 1 (D14). Un modelo sano arranca en J ≈ log K.
    n_clases = modelo_dict["arquitectura"]["n_clases"]
    if J_train > config.DIV_J_ABS_FACTOR * math.log(n_clases):
        return "explosion"

    # Explosión por ratio: crecimiento brusco entre dos épocas consecutivas.
    if len(historial) >= 2:
        J_prev = historial[-2]["J_train"]
        if (J_train > J_prev * config.DIV_FACTOR
                and J_train > config.DIV_J_MIN):
            return "explosion"

    return None


def verificar_limite(modelo_dict: dict, max_epocas: int) -> bool:
    """Indica si el modelo agotó su presupuesto de épocas. El estado resultante
    ('no_convergido') es terminal e irreversible: TalleCNN no ofrece reanudar."""
    return len(modelo_dict["historial"]) >= max_epocas


def enjambre_terminado(modelos: list) -> bool:
    """True cuando ningún modelo sigue activo. main.py la consulta tras cada
    época para saber cuándo llamar a estados.converger()."""
    return all(m["estado"] != "activo" for m in modelos)


def _purgar_snapshots_posteriores(modelo_dict):
    """D22 + D32: al terminar un modelo, purga los snapshots que el slider
    temporal no debe ofrecer. Para convergencia y límite, epoca_final es una
    época sana y se conserva (corte = epoca_final + 1). Para divergencia por
    NaN/explosión, paso_modelo ya guardó snapshots[epoca_final] con pesos NaN
    ANTES de que se evaluara la divergencia de esa misma época (corte =
    epoca_final, lo purga también a él). sin_memoria queda fuera de este
    último caso: el OOM aborta paso_modelo antes del append y del snapshot,
    así que epoca_final apunta a la última época sana ya snapshotada en una
    pasada anterior — purgarla borraría el único snapshot navegable restante.
    """
    corte = modelo_dict["epoca_final"]
    if modelo_dict["motivo"] not in ("nan", "explosion"):
        corte += 1
    for k in [k for k in modelo_dict["snapshots"] if k >= corte]:
        del modelo_dict["snapshots"][k]


def avanzar_enjambre(modelos: list, loader_train, loader_test,
                     loader_train_aug, dispositivo: str,
                     max_epocas: int, evento_parada=None,
                     lotes_medicion=None) -> list:
    """
    Avanza todos los modelos ACTIVOS del enjambre exactamente una época
    (entrenamiento secuencial; la estrategia de paralelismo se decide en §3.5) y
    les aplica los criterios de terminación de §3.4 en orden divergencia →
    convergencia → límite. Los modelos con usar_aug usan loader_train_aug, que
    TIENE que estar construido: si falta se lanza RuntimeError en vez de caer al
    cargador sin aumento (D121, cierra I32). El resto usan loader_train. Un
    modelo en estado terminal queda congelado: en llamadas posteriores se salta
    sin error.

    Un OOM durante la época no aborta el enjambre: ese modelo muere con
    motivo 'sin_memoria' sin anexar la época al historial, se libera la caché de
    CUDA y el resto del enjambre continúa. Los historiales quedan, por tanto, de
    longitudes desiguales. Cualquier otro RuntimeError se propaga.

    Devuelve la lista de dicts de métricas, uno por cada modelo que completó su
    época — incluidos los que mueren en ese mismo paso, porque la época sí se
    completó.

    D167 — lotes_medicion SE PASA TAL CUAL A TODOS LOS MODELOS, incluidos los
    de usar_aug. Es deliberado y es la mitad de la decisión: el cargador de
    entrenamiento cambia por modelo y los lotes de medición NO, porque si
    cambiaran, "gap acc" compararía cada modelo contra una muestra distinta y
    dejaría de medir lo que dice medir. Ver datos.crear_lotes_medicion para por
    qué el subconjunto sale del train sin aumento también en Variantes, y por
    qué son tensores hechos y no un DataLoader.
    """
    metricas_epoca = []
    for modelo_dict in modelos:
        # No arrancar un modelo nuevo si ya hay parada pedida (D19).
        if evento_parada is not None and evento_parada.is_set():
            break

        if modelo_dict["estado"] != "activo":
            continue

        # D121 — antes, un modelo con usar_aug y sin cargador aumentado caía
        # al cargador normal SIN avisar: entrenaba sin aumento con su etiqueta
        # diciendo lo contrario, y la comparación que el módulo Variantes existe
        # para enseñar salía falsa (I32). Es el fallo silencioso que justifica
        # una guarda: falla limpio y temprano en vez de enseñar algo que no es.
        if modelo_dict["usar_aug"]:
            if loader_train_aug is None:
                raise RuntimeError(
                    f"El modelo {modelo_dict['id']} "
                    f"({modelo_dict['etiqueta']!r}) pide entrenamiento con "
                    f"aumento (usar_aug=True) y el cargador aumentado no está "
                    f"construido (loader_train_aug is None). Sin él entrenaría "
                    f"sin aumento con la etiqueta diciendo lo contrario.")
            loader = loader_train_aug
        else:
            loader = loader_train

        try:
            metricas = paso_modelo(modelo_dict, loader, loader_test,
                                   dispositivo,
                                   evento_parada=evento_parada,
                                   lotes_medicion=lotes_medicion)
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                modelo_dict["estado"] = "divergente"
                modelo_dict["motivo"] = "sin_memoria"
                # La época no llegó a anexarse: epoca_final es la anterior.
                modelo_dict["epoca_final"] = len(modelo_dict["historial"])
                _purgar_snapshots_posteriores(modelo_dict)
                if dispositivo == "cuda":
                    torch.cuda.empty_cache()
                continue
            raise

        # Época abortada (D19): ni se anexa ni pasa por los criterios de
        # §3.4. break y no continue: con parada pedida no tiene sentido
        # arrancar los modelos restantes, y verificar_convergencia tiene
        # efecto secundario sobre contador_conv, que evaluaría contra la
        # época ANTERIOR.
        if metricas is None:
            break

        metricas_epoca.append(metricas)

        # Divergencia primero: con J_train = NaN la media móvil no significa
        # nada y el modelo quedaría 'activo' para siempre (D5).
        motivo_div = verificar_divergencia(modelo_dict)
        if motivo_div is not None:
            modelo_dict["estado"] = "divergente"
            modelo_dict["motivo"] = motivo_div
            modelo_dict["epoca_final"] = len(modelo_dict["historial"])
            _purgar_snapshots_posteriores(modelo_dict)
            continue

        if verificar_convergencia(modelo_dict):
            modelo_dict["estado"] = "convergido"
            modelo_dict["epoca_final"] = len(modelo_dict["historial"])
            _purgar_snapshots_posteriores(modelo_dict)
            continue

        if verificar_limite(modelo_dict, max_epocas):
            modelo_dict["estado"] = "no_convergido"
            modelo_dict["epoca_final"] = len(modelo_dict["historial"])
            _purgar_snapshots_posteriores(modelo_dict)
            continue

    return metricas_epoca


if __name__ == "__main__":
    def reportar(modulo, dataset, dispositivo):
        enj = generar_enjambre(modulo, dataset, 42, dispositivo)
        print(f"\n=== {modulo} · {dataset} · {dispositivo} → {len(enj)} modelos ===")
        for m in enj:
            extra = ""
            if modulo == "variantes":
                a = m["arquitectura"]
                extra = (f" | ae={a['usar_ae']} bn={a['usar_bn']} "
                         f"aug={m['usar_aug']}")
            print(f"  [{m['id']}] {m['etiqueta']:18s} "
                  f"n_params={m['n_params']:>8,} color={m['color']}{extra}")
        return enj

    # 1. Kernel · Fashion-MNIST
    reportar("kernel", "Fashion-MNIST", "cpu")

    # 1b. Kernel con selección (False, True, False, True) — el 3×3 y el 5×7.
    # D160: NINGUNO de los dos tiene la variante igual al id —3×3 es id 0 y
    # variante 1, 5×7 es id 1 y variante 3—, así que la etiqueta y el kernel
    # delatan de inmediato a quien vuelva a leer el id como índice de tabla.
    print("\n=== kernel · Fashion-MNIST · cpu · selección "
          "(False, True, False, True) ===")
    for m in generar_enjambre("kernel", "Fashion-MNIST", 42, "cpu",
                              seleccion=(False, True, False, True)):
        print(f"  id={m['id']} variante={m['variante']} "
              f"etiqueta={m['etiqueta']!r} kernel={m['arquitectura']['kernel']}")

    # 2. Filtros · SVHN — ×1 debe ser (16,32), idéntico a la Base de SVHN.
    enj_f = reportar("filtros", "SVHN", "cpu")
    x1 = enj_f[1]
    print(f"  → ×1 filtros={x1['arquitectura']['filtros']} "
          f"(esperado (16, 32)): {x1['arquitectura']['filtros'] == (16, 32)}")

    # 3. Profundidad · Fashion-MNIST — A3 debe igualar a la Base (8,16)/fc=64.
    enj_p = reportar("profundidad", "Fashion-MNIST", "cpu")
    base_fmnist = TalleCNN({
        "canales_entrada": 1, "n_clases": 10, "filtros": (8, 16),
        "kernel": (3, 3), "pool_despues": (True, True), "stride_conv": (1, 1),
        "tipo_pool": "max", "stride_pool": 2, "fc_oculta": 64,
        "usar_bn": False, "usar_ae": False,
    })
    n_base = contar_parametros(base_fmnist)
    a3 = next(m for m in enj_p if m["etiqueta"] == "A3")
    print(f"  → A3 n_params={a3['n_params']} vs Base={n_base}: "
          f"{a3['n_params'] == n_base}")

    # 4. Pooling · Fashion-MNIST — 'none' (stride) y 'max' mismo N tras flatten.
    enj_pool = reportar("pooling", "Fashion-MNIST", "cpu")
    def n_flatten(modelo_dict):
        red = modelo_dict["red"]
        c = modelo_dict["arquitectura"]["canales_entrada"]
        res = 28 if c == 1 else 32
        with torch.no_grad():
            return red.encoder(torch.zeros(1, c, res, res)).numel()
    n_max = n_flatten(enj_pool[0])
    n_none = n_flatten(enj_pool[2])
    print(f"  → N(max)={n_max}  N(none)={n_none}  iguales={n_max == n_none}")

    # 5. Variantes · CPU (4) y GPU (8 si disponible).
    enj_v = reportar("variantes", "Fashion-MNIST", "cpu")
    if torch.cuda.is_available():
        enj_v8 = reportar("variantes", "Fashion-MNIST", "cuda")
        v7 = enj_v8[7]
        print(f"  → V7 ae={v7['arquitectura']['usar_ae']} "
              f"bn={v7['arquitectura']['usar_bn']} aug={v7['usar_aug']} "
              f"(esperado todos True): "
              f"{v7['arquitectura']['usar_ae'] and v7['arquitectura']['usar_bn'] and v7['usar_aug']}")
    else:
        print("  → GPU no disponible: se omite el caso de 8 variantes (V0–V7).")
