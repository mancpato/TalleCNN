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
                  dispositivo: str, usar_aug: bool = False) -> dict:
    """
    Construye el dict de un modelo del enjambre a partir de su arquitectura:
    instancia la red, la mueve al dispositivo, crea su optimizador Adam con los
    hiperparámetros fijos y deja todos los campos de estado/visualización en sus
    valores iniciales (historial vacío, estado 'activo', snapshots y mapas en
    None). usar_aug es un flag del modelo (solo relevante en Variantes), sin
    efecto sobre la arquitectura.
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


# ── Módulos ──────────────────────────────────────────────────────────────────

def _enjambre_kernel(base, dispositivo):
    """Tres modelos que varían solo el tamaño de kernel (§5.1 Kernel): 3×3, 5×5
    y 5×7. El resto de la arquitectura es la Base del dataset."""
    kernels = [(3, 3), (5, 5), (5, 7)]
    modelos = []
    for i, k in enumerate(kernels):
        arq = _arquitectura_comun(
            base, filtros=base["filtros_base"], kernel=k,
            pool_despues=(True, True), stride_conv=(1, 1),
            fc_oculta=base["fc_oculta"],
        )
        etiqueta = f"Kernel {k[0]}×{k[1]}"
        modelos.append(_crear_modelo(i, etiqueta, config.PALETA_KERNEL[i],
                                     arq, dispositivo))
    return modelos


def _enjambre_filtros(base, dispositivo):
    """Cuatro modelos que escalan el número de filtros proporcionalmente sobre
    filtros_base (×0.5, ×1, ×2, ×4). ×1 coincide exactamente con la Base."""
    multiplicadores = [0.5, 1, 2, 4]
    f1_base, f2_base = base["filtros_base"]
    modelos = []
    for i, m in enumerate(multiplicadores):
        f1, f2 = round(f1_base * m), round(f2_base * m)
        arq = _arquitectura_comun(
            base, filtros=(f1, f2), kernel=base["kernel_base"],
            pool_despues=(True, True), stride_conv=(1, 1),
            fc_oculta=base["fc_oculta"],
        )
        etiqueta = f"×{m} ({f1}/{f2})"
        modelos.append(_crear_modelo(i, etiqueta, config.PALETA_FILTROS[i],
                                     arq, dispositivo))
    return modelos


def _enjambre_profundidad(base, dispositivo, seleccionados=None):
    """Hasta seis variantes de profundidad A0–A5, escalando filtros_base (no los
    literales de la spec) para preservar comparabilidad entre datasets. A3
    coincide exactamente con la Base. Si seleccionados es None, se toman las
    primeras N en orden A0→A5 según el cap del dispositivo (4 CPU / 6 GPU)."""
    f1, f2 = base["filtros_base"]
    f3 = f2 * 2
    fc = base["fc_oculta"]
    # (filtros, pool_despues, fc_oculta) por variante, en orden A0→A5.
    variantes = [
        ((f1,),        (False,),            None),  # A0
        ((f1,),        (True,),             None),  # A1
        ((f1, f2),     (True, True),        None),  # A2
        ((f1, f2),     (True, True),        fc),    # A3 (= Base)
        ((f1, f2, f3), (True, True, False), None),  # A4
        ((f1, f2, f3), (True, True, False), fc),    # A5
    ]
    if seleccionados is None:
        # Cap por hardware, pero nunca más de 6 (GPU permite 8; solo hay 6 A's).
        n = min(config.max_modelos_enjambre(dispositivo), len(variantes))
        indices = range(n)
    else:
        indices = seleccionados
    modelos = []
    for i in indices:
        filtros, pool_despues, fc_oculta = variantes[i]
        stride_conv = tuple(1 for _ in filtros)
        arq = _arquitectura_comun(
            base, filtros=filtros, kernel=base["kernel_base"],
            pool_despues=pool_despues, stride_conv=stride_conv,
            fc_oculta=fc_oculta,
        )
        modelos.append(_crear_modelo(i, f"A{i}", config.PALETA_PROF[i],
                                     arq, dispositivo))
    return modelos


def _enjambre_pooling(base, dispositivo):
    """Tres modelos que varían la estrategia de reducción espacial: MaxPool,
    AvgPool y 'sin pool' simulado con stride=2 en las Conv (§ módulo Pooling).
    Las tres producen el mismo tamaño tras flatten."""
    # (tipo_pool, pool_despues, stride_conv)
    opciones = [
        ("max",  (True, True),   (1, 1)),
        ("avg",  (True, True),   (1, 1)),
        ("none", (False, False), (2, 2)),
    ]
    modelos = []
    for i, (tipo_pool, pool_despues, stride_conv) in enumerate(opciones):
        arq = _arquitectura_comun(
            base, filtros=base["filtros_base"], kernel=base["kernel_base"],
            pool_despues=pool_despues, stride_conv=stride_conv,
            fc_oculta=base["fc_oculta"], tipo_pool=tipo_pool,
        )
        modelos.append(_crear_modelo(i, config.ETIQUETAS_POOL[i],
                                     config.PALETA_POOL[i], arq, dispositivo))
    return modelos


def _enjambre_variantes(base, dispositivo):
    """Hasta ocho combinaciones de los toggles (AE, BN, Aug) en orden V0..V7
    (tabla §6.5). El cap del dispositivo limita a 4 (CPU) u 8 (GPU). usar_aug es
    un flag del modelo, no de la arquitectura, y SÍ TIENE EFECTO: avanzar_enjambre
    lo consume para elegir entre loader_train y loader_train_aug.

    ⚠️ I32 — EL CARGADOR AUMENTADO SOLO EXISTE SI EL ARRANQUE FUE EN VARIANTES,
    y quien lea esta función es quien necesita saberlo. app.cargar_dataset lo
    construye UNA SOLA VEZ, dentro de app.arrancar(), y solo si el módulo activo
    en ese momento es Variantes. Si algún día se entra a Variantes DESPUÉS del
    arranque sin recargar el conjunto de datos, loader_train_aug vale None y
    avanzar_enjambre cae al cargador normal SIN AVISO: los modelos de aumento
    entrenarían igual que los demás, con sus etiquetas y sus colores diciendo
    que llevan aumento. No es un hueco visible, es una comparación falsa y
    plausible. Se cobra el día que se conecten los botones de módulo."""
    # (AE, BN, Aug) — orden V0..V7.
    combinaciones = [
        (False, False, False),  # V0 base
        (True,  False, False),  # V1 AE
        (False, True,  False),  # V2 BN
        (False, False, True),   # V3 Aug
        (True,  True,  False),  # V4 AE+BN
        (True,  False, True),   # V5 AE+Aug
        (False, True,  True),   # V6 BN+Aug
        (True,  True,  True),   # V7 AE+BN+Aug
    ]
    n = config.max_modelos_enjambre(dispositivo)
    modelos = []
    for i, (usar_ae, usar_bn, usar_aug) in enumerate(combinaciones[:n]):
        arq = _arquitectura_comun(
            base, filtros=base["filtros_base"], kernel=base["kernel_base"],
            pool_despues=(True, True), stride_conv=(1, 1),
            fc_oculta=base["fc_oculta"], usar_bn=usar_bn, usar_ae=usar_ae,
        )
        modelos.append(_crear_modelo(i, config.ETIQUETAS_VARIANTES[i],
                                     config.PALETA_VARIANTES[i], arq,
                                     dispositivo, usar_aug=usar_aug))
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
                     dispositivo: str, config_modulo: dict | None = None) -> list:
    """
    Genera el enjambre de modelos para el módulo y dataset activos. Fija la
    semilla global una sola vez antes de instanciar cualquier modelo (§4.5: no
    hay semillas por modelo en TalleCNN) y despacha a la función interna del
    módulo, partiendo de la arquitectura Base del dataset. config_modulo es
    opcional en esta etapa (la UI de Panel 3 no existe aún): si es None, cada
    módulo usa su selección por defecto respetando el cap del dispositivo.
    """
    torch.manual_seed(semilla)
    if dispositivo == "cuda":
        torch.cuda.manual_seed_all(semilla)

    if modulo_activo not in _DESPACHO:
        raise ValueError(f"Módulo desconocido: {modulo_activo!r}. "
                         f"Opciones: {sorted(_DESPACHO)}")

    base = config.ARQUITECTURA_BASE_POR_DATASET[dataset_nombre]
    return _DESPACHO[modulo_activo](base, dispositivo)


# ── Entrenamiento (§3.3) ─────────────────────────────────────────────────────

def paso_modelo(modelo_dict: dict, loader_train, loader_test,
                dispositivo: str, evento_parada=None) -> dict | None:
    """
    Avanza UN modelo exactamente una época: recorre todo loader_train con Adam,
    luego evalúa J_test y accuracy_test sobre loader_test completo (sin
    gradientes ni aug). Si el modelo tiene AE, la pérdida es compuesta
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
    ultimos_logits = None                  # para accuracy_train del último batch
    ultimas_etiquetas = None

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
        ultimos_logits = logits.detach()
        ultimas_etiquetas = etiquetas.detach()

    J_train = suma_loss_train / n_batches

    # accuracy_train: solo sobre el último batch (aproximación eficiente).
    with torch.no_grad():
        preds_train = ultimos_logits.argmax(dim=1)
        accuracy_train = (preds_train == ultimas_etiquetas).float().mean().item()

    # ── Fase test ──────────────────────────────────────────────────────────--
    red.eval()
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
                     max_epocas: int, evento_parada=None) -> list:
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
                                   evento_parada=evento_parada)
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
