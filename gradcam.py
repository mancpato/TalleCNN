"""
gradcam.py — TalleCNN
Grad-CAM (D21) y extracción de feature maps para el hilo visual de Panel 1
(§7.2, §7.3). No sabe nada de snapshots, hilos ni UI: recibe una red ya
construida y en .eval() y trabaja sobre ella. La reconstrucción del clon
desde snapshot (D20) y el hilo que llama a este módulo son responsabilidad
de §4.2. Autocontenido: solo depende de numpy, torch y typing — nunca de
config, app, estados, ui, dearpygui, enjambre ni modelo, para no romper la
frontera de capas.
"""

from typing import NamedTuple, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# Candidatas a config.py cuando §4.3 (o quien primero necesite tocar el
# colormap/degenerado desde la UI) lo justifique. No se ponen ahí ahora
# porque config.py está fuera del alcance de esta subtarea.
EPS_NORM = 1e-8
TOL_DEGENERADA = 1e-12


def localizar_convs(red: nn.Module) -> list:
    """
    Escanea red.encoder buscando nn.Conv2d y devuelve las capas en orden.
    D26: localización por escaneo de tipo, NUNCA por índice fijo — el
    encoder tiene de 2 a 11 módulos según usar_bn y pool_despues, y un
    índice fijo rompe en cuanto usar_bn=True desplaza la posición de cada
    Conv dentro del Sequential. nn.ConvTranspose2d no hereda de nn.Conv2d,
    así que el decoder de los modelos con AE queda excluido por tipo,
    además de estar en un atributo aparte (self.decoder) y no dentro de
    self.encoder.
    """
    if not hasattr(red, "encoder"):
        raise RuntimeError(
            "localizar_convs: red no tiene atributo 'encoder' — no parece "
            "una instancia de TalleCNN."
        )
    convs = [m for m in red.encoder if isinstance(m, nn.Conv2d)]
    if not convs:
        raise RuntimeError(
            "localizar_convs: no se encontró ninguna nn.Conv2d en "
            "red.encoder."
        )
    # D26: si la instancia guardara el dict de arquitectura como atributo
    # (self.arquitectura), aquí iría un assert len(convs) ==
    # len(arquitectura["filtros"]). TalleCNN (modelo.py) NO lo guarda —
    # solo self.canales_entrada y self.usar_ae — así que ese assert de
    # coherencia vive en el arnés de verificación, donde arquitectura sí
    # está disponible por separado (modelo_dict["arquitectura"]).
    return convs


def _localizar_puntos_captura(red: nn.Module) -> list:
    """
    Punto de captura de las activaciones de cada bloque Conv: la salida del
    ReLU inmediatamente posterior (decisión de diseño cerrada, opción b).
    Recorre red.encoder en orden y, por cada nn.Conv2d, avanza hasta el
    primer nn.ReLU posterior (saltando de largo un nn.BatchNorm2d
    intermedio si usar_bn=True) — ese ReLU es el punto de captura de ese
    bloque.

    Divergencia conocida con la prosa de §7.3: el punto de captura es
    PRE-pool. Las activaciones capturadas son, por tanto, un nivel de
    pooling más grandes que las dimensiones que cita esa sección (para
    Fashion-MNIST/MNIST/EMNIST base: 28×28 y 14×14, no 14×14 y 7×7). Es
    deliberado — el pooling ocurre DESPUÉS del ReLU en modelo.py — no un
    bug de este archivo.
    """
    convs = localizar_convs(red)
    puntos = []
    esperando_relu = False
    for m in red.encoder:
        if isinstance(m, nn.Conv2d):
            if esperando_relu:
                raise RuntimeError(
                    "_localizar_puntos_captura: un bloque Conv no tuvo "
                    "ningún ReLU antes del siguiente Conv."
                )
            esperando_relu = True
            continue
        if esperando_relu and isinstance(m, nn.ReLU):
            puntos.append(m)
            esperando_relu = False

    if esperando_relu:
        raise RuntimeError(
            "_localizar_puntos_captura: el último bloque Conv no tiene "
            "ningún ReLU posterior."
        )
    if len(puntos) != len(convs):
        raise RuntimeError(
            f"_localizar_puntos_captura: {len(puntos)} puntos de captura "
            f"encontrados, se esperaban {len(convs)} (uno por Conv)."
        )
    return puntos


class ResultadoGradCAM(NamedTuple):
    """
    cam_max_bruto existe porque la normalización min-max estira a [0,1]
    incluso un mapa casi plano: sin la amplitud bruta no se puede
    distinguir estructura real de ruido reescalado, que es justo lo que
    hay que juzgar en época 0.
    """
    cam: np.ndarray            # float32 (H, W), valores en [0,1]
    clase_predicha: int
    prob: float                 # softmax de la clase predicha
    cam_max_bruto: float        # máximo del mapa ANTES de normalizar
    degenerada: bool


def calcular_grad_cam(red: nn.Module, imagen: torch.Tensor,
                      clase_objetivo: Optional[int] = None,
                      capa_target: Optional[nn.Module] = None
                      ) -> ResultadoGradCAM:
    """
    Grad-CAM (Selvaraju et al., 2017) sobre una imagen y una red ya en
    .eval(). D21: gradientes con torch.autograd.grad dirigido sobre las
    activaciones capturadas por un forward hook — NUNCA .backward() ni
    register_full_backward_hook. No escribe en .grad de ningún parámetro,
    lo que elimina por construcción (no por disciplina) el modo de fallo
    de D20 cuando el hilo visual se solapa con la ventana
    zero_grad → step del hilo de entrenamiento. Sin retain_graph: el
    contrato de esta función es una sola clase por llamada.

    Guarda de D20 — PARCIAL: detecta la red en modo entrenamiento
    (red.training=True) y lanza. NO detecta el caso en que paso_modelo ya
    dejó la red en .eval() para su fase de test pero sigue siendo la
    instancia viva que se está entrenando — contra eso no hay defensa
    posible desde este archivo sin romper la frontera de capas (gradcam.py
    no puede saber qué instancia es "la que se entrena"); la protección
    real es que quien llama (§4.2) siempre reconstruye un clon desde
    snapshot (D20), nunca pasa la red viva. Esta función tampoco llama
    red.eval() por su cuenta: si alguien pasara la red viva, eso la
    sacaría de modo entrenamiento a media época — la misma corrupción
    silenciosa, en la dirección contraria.

    El dispositivo se deriva de next(red.parameters()).device y se mueve
    la IMAGEN ahí; nunca se llama red.to(...), que es in-place sobre los
    módulos y mutaría la red del llamador como efecto secundario. La
    política de dispositivo (CPU por defecto, CUDA si está disponible) es
    de §4.2.

    Acepta imagen de forma (C,H,W) o (1,C,H,W). Con batch > 1 lanza
    RuntimeError: el contrato es una imagen.

    capa_target por defecto (None) es el último punto de captura de
    _localizar_puntos_captura(red) — el ReLU del último bloque Conv del
    encoder. En modelos con AE sigue siendo el encoder, nunca el decoder:
    el gradiente de CrossEntropyLoss solo fluye por la rama de
    clasificación.

    ATENCIÓN — la pseudocódigo de spec §7.2 tiene cuatro errores; esta
    implementación los corrige (pendiente de anotar como D33 en la spec):
      1. `pesos_canal * activaciones` revienta por broadcasting ([B,K]
         contra [B,K,H,W]) — aquí se hace pesos_canal[:,:,None,None].
      2. F.interpolate sin `mode` usa "nearest" por defecto, no bilinear.
      3. La normalización de la spec, (cam-min)/(max+eps), no resta el
         mínimo en el denominador.
      4. El tamaño de destino sale de imagen.shape[-2:], nunca de una
         constante (28 o 32) — depende del dataset activo.
      Además logits[0, c] (escalar) es lo correcto para
      torch.autograd.grad; logits[:, c] (tensor [B]) lo rechaza.
    """
    if red.training:
        raise RuntimeError(
            "calcular_grad_cam: red.training es True — D20: el hilo "
            "visual nunca debe hacer forward sobre la red que se está "
            "entrenando. Reconstruye TalleCNN(arquitectura), carga el "
            "snapshot con load_state_dict(...) y llama .eval() antes de "
            "pasarla aquí."
        )

    dispositivo = next(red.parameters()).device

    x = imagen
    if x.dim() == 3:
        x = x.unsqueeze(0)
    elif x.dim() != 4:
        raise RuntimeError(
            f"calcular_grad_cam: imagen debe ser (C,H,W) o (1,C,H,W), "
            f"forma recibida {tuple(imagen.shape)}."
        )
    if x.shape[0] != 1:
        raise RuntimeError(
            f"calcular_grad_cam: se esperaba batch=1, recibido "
            f"{x.shape[0]} — el contrato de esta función es una imagen."
        )
    x = x.to(dispositivo)

    if capa_target is None:
        capa_target = _localizar_puntos_captura(red)[-1]

    activaciones = {}

    def _hook(modulo, entrada, salida):
        # Sin .detach(): se necesita el grafo para autograd.grad.
        activaciones["valor"] = salida

    handle = capa_target.register_forward_hook(_hook)
    try:
        with torch.enable_grad():
            logits, _ = red(x)
            probs = F.softmax(logits, dim=1)
            clase_predicha = int(logits[0].argmax())
            prob = float(probs[0, clase_predicha])
            c = clase_objetivo if clase_objetivo is not None else clase_predicha

            act = activaciones.get("valor")
            if act is None or not act.requires_grad:
                raise RuntimeError(
                    "calcular_grad_cam: las activaciones capturadas no "
                    "tienen grafo (requires_grad=False). Típicamente "
                    "significa que el llamador envolvió esta llamada en "
                    "torch.no_grad()."
                )

            gradientes = torch.autograd.grad(logits[0, c], act)[0]
    finally:
        handle.remove()

    pesos_canal = gradientes.mean(dim=(2, 3))                       # [B,K]
    cam = (pesos_canal[:, :, None, None] * act).sum(dim=1, keepdim=True)
    cam = F.relu(cam)
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear",
                        align_corners=False)

    # Rango ANTES de normalizar: es lo que distingue estructura real de
    # ruido reescalado por el estiramiento min-max.
    cam_max_bruto = float(cam.max().item())
    cam_min_bruto = float(cam.min().item())
    rango = cam_max_bruto - cam_min_bruto
    degenerada = bool(rango <= TOL_DEGENERADA)

    cam_norm = (cam - cam.min()) / (cam.max() - cam.min() + EPS_NORM)
    cam_np = cam_norm[0, 0].detach().cpu().numpy().astype(np.float32)

    return ResultadoGradCAM(
        cam=cam_np,
        clase_predicha=clase_predicha,
        prob=prob,
        cam_max_bruto=cam_max_bruto,
        degenerada=degenerada,
    )


def extraer_feature_maps(red: nn.Module, imagen: torch.Tensor) -> list:
    """
    Feature maps post-ReLU de todos los bloques Conv del encoder, para la
    galería de §7.3. Misma guarda de red.training que calcular_grad_cam:
    aunque el forward va bajo torch.no_grad(), un forward en modo train
    sobre un modelo con usar_bn=True contaminaría running_mean/
    running_var con las estadísticas de una sola imagen (D20, razón 1).

    Registra hooks en TODOS los puntos de captura de una vez y hace UN
    SOLO forward bajo torch.no_grad() (§16), en vez de N forwards — uno
    por capa sería N veces más caro sin necesidad, porque todos los
    bloques se calculan en la misma pasada.

    Devuelve una lista de N arrays (N = número de bloques Conv, de 1 a 3
    según D26), cada uno (N_filtros, H, W) float32, con los valores CRUDOS
    post-ReLU — SIN normalizar. La política de normalización para el
    colormap viridis (por mapa, por capa, o global sobre el modelo) es una
    decisión abierta de §4.4: normalizar por mapa individual haría que un
    filtro muerto se vea idéntico a uno activo, así que no se decide aquí.

    Descarta la firma extraer_feature_maps(red, imagen, nombre_capa) del
    Plan §4.1: nombre_capa no existe como concepto — el encoder es un
    nn.Sequential anónimo (D26) — corrección a anotar en el Plan.
    """
    if red.training:
        raise RuntimeError(
            "extraer_feature_maps: red.training es True — D20: un "
            "forward en modo train sobre un modelo con usar_bn=True "
            "contaminaría running_mean/running_var con una sola imagen. "
            "Reconstruye TalleCNN(arquitectura), carga el snapshot y "
            "llama .eval() antes de pasarla aquí."
        )

    dispositivo = next(red.parameters()).device

    x = imagen
    if x.dim() == 3:
        x = x.unsqueeze(0)
    elif x.dim() != 4:
        raise RuntimeError(
            f"extraer_feature_maps: imagen debe ser (C,H,W) o (1,C,H,W), "
            f"forma recibida {tuple(imagen.shape)}."
        )
    if x.shape[0] != 1:
        raise RuntimeError(
            f"extraer_feature_maps: se esperaba batch=1, recibido "
            f"{x.shape[0]} — el contrato de esta función es una imagen."
        )
    x = x.to(dispositivo)

    puntos = _localizar_puntos_captura(red)
    capturas = [None] * len(puntos)
    handles = []

    def _fabricar_hook(i):
        def _hook(modulo, entrada, salida):
            capturas[i] = salida
        return _hook

    try:
        for i, p in enumerate(puntos):
            handles.append(p.register_forward_hook(_fabricar_hook(i)))
        with torch.no_grad():
            red(x)
    finally:
        for h in handles:
            h.remove()

    return [c[0].detach().cpu().numpy().astype(np.float32) for c in capturas]
