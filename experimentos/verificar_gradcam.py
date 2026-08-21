"""
experimentos/verificar_gradcam.py — TalleCNN
Arnés de verificación de gradcam.py (§4.1.a), re-ejecutable, todo por
consola, sin UI. Desechable: vive en experimentos/, no en producción.
Imprime números concretos — donde hay un caso correcto y uno roto, imprime
LOS DOS, para que la comparación sea evidencia y no afirmación.
"""

import time

import torch
import torch.nn.functional as F

import config
import datos
import enjambre
import estados
import app
import gradcam


torch.manual_seed(config.SEMILLA_DEFECTO)

print("=" * 80)
print("Preparando datos: carrete de clases (Fashion-MNIST, CPU)")
estados.app.dataset = "Fashion-MNIST"
estados.app.dispositivo = "cpu"
app.motor.modulo_activo = "kernel"
app.cargar_dataset()

# Etiqueta objetivo fija para todos los modelos (decisión cerrada): usar el
# argmax de cada modelo haría que en época 0 las celdas respondieran
# preguntas distintas. motor.etiquetas_carrete = list(range(n_clases))
# (app.py:91), así que la etiqueta verdadera de la imagen en la posición
# imagen_activa_idx es exactamente ese índice.
imagen_activa_idx = app.motor.imagen_activa_idx
imagen = app.motor.imagenes_carrete[imagen_activa_idx]
etiqueta_verdadera = imagen_activa_idx
print(f"Imagen activa: idx={imagen_activa_idx}  forma={tuple(imagen.shape)}  "
      f"etiqueta_verdadera={etiqueta_verdadera}")

base = config.ARQUITECTURA_BASE_POR_DATASET["Fashion-MNIST"]


# ── V1 — Formas en A0..A5 ────────────────────────────────────────────────
print("\n" + "=" * 80)
print("V1 — Formas en A0..A5 (los SEIS modelos, no el cap de 4 de CPU)")

modelos_prof = enjambre._enjambre_profundidad(base, "cpu", seleccionados=range(6))
if len(modelos_prof) != 6:
    raise RuntimeError(
        f"V1: se esperaban 6 modelos A0..A5, se obtuvieron "
        f"{len(modelos_prof)} — DETENIENDO, no se ajusta el número "
        f"esperado para que cuadre con lo que salió."
    )

for m in modelos_prof:
    m["red"].eval()
    convs = gradcam.localizar_convs(m["red"])
    n_filtros_arq = len(m["arquitectura"]["filtros"])
    coincide = len(convs) == n_filtros_arq

    puntos = gradcam._localizar_puntos_captura(m["red"])
    activaciones = {}

    def _hook(mod, ent, sal, _act=activaciones):
        _act["v"] = sal

    h = puntos[-1].register_forward_hook(_hook)
    with torch.no_grad():
        m["red"](imagen.unsqueeze(0))
    h.remove()
    forma_nativa = tuple(activaciones["v"].shape[-2:])

    resultado = gradcam.calcular_grad_cam(m["red"], imagen,
                                          clase_objetivo=etiqueta_verdadera)

    print(f"  {m['etiqueta']:<4} convs={len(convs)}  filtros_arq={n_filtros_arq}  "
          f"coincide={coincide}  captura_nativa={forma_nativa}  "
          f"cam.shape={resultado.cam.shape}  "
          f"min={resultado.cam.min():.4f}  max={resultado.cam.max():.4f}")

    assert coincide, f"V1 FALLA: {m['etiqueta']} conteo de convs no coincide con arquitectura['filtros']"
    assert resultado.cam.shape == (28, 28), f"V1 FALLA: {m['etiqueta']} cam.shape={resultado.cam.shape} != (28,28)"
    assert 0.0 <= float(resultado.cam.min()) and float(resultado.cam.max()) <= 1.0, \
        f"V1 FALLA: rango fuera de [0,1] en {m['etiqueta']}"

print("V1: OK — cam.shape==(28,28) en los seis, rango en [0,1], conteos de Conv coinciden")

print("\n  extraer_feature_maps — A0 y A3, contraste con §7.3:")
for m in modelos_prof:
    if m["etiqueta"] in ("A0", "A3"):
        fmaps = gradcam.extraer_feature_maps(m["red"], imagen)
        formas = [fm.shape for fm in fmaps]
        print(f"    {m['etiqueta']}: {formas}")
print("  Nota: §7.3 (prosa) cita 14x14 -> 7x7 para Fashion-MNIST con dos "
      "niveles de pooling. El punto de captura de gradcam.py es PRE-pool "
      "(salida del ReLU, antes del Max/AvgPool), así que las formas reales "
      "son un nivel más grandes: A0 (sin pooling) queda en 28x28 en su "
      "único bloque; A3 (dos bloques con pool) queda en [28x28, 14x14], no "
      "en [14x14, 7x7]. Divergencia deliberada, no un bug.")


# ── V2 — F.interpolate al mismo tamaño es identidad; a otro tamaño no ──────
print("\n" + "=" * 80)
print("V2 — identidad de F.interpolate al MISMO tamaño (A0); contraejemplo (A3)")


def _cam_nativo(red, imagen, clase, capa_target):
    """Replica el núcleo de calcular_grad_cam SIN el paso de interpolate,
    para comparar el cam nativo contra sus propias versiones interpoladas."""
    activaciones = {}

    def _hook(mod, ent, sal):
        activaciones["v"] = sal

    h = capa_target.register_forward_hook(_hook)
    try:
        with torch.enable_grad():
            logits, _ = red(imagen.unsqueeze(0))
            grad = torch.autograd.grad(logits[0, clase], activaciones["v"])[0]
    finally:
        h.remove()
    pesos = grad.mean(dim=(2, 3))
    cam = F.relu((pesos[:, :, None, None] * activaciones["v"]).sum(dim=1, keepdim=True))
    return cam


m_a0 = next(m for m in modelos_prof if m["etiqueta"] == "A0")
m_a3 = next(m for m in modelos_prof if m["etiqueta"] == "A3")

cap_a0 = gradcam._localizar_puntos_captura(m_a0["red"])[-1]
cam_nativo_a0 = _cam_nativo(m_a0["red"], imagen, etiqueta_verdadera, cap_a0)
print(f"  A0: forma nativa del cam = {tuple(cam_nativo_a0.shape[-2:])}")

cam_a0_bilinear = F.interpolate(cam_nativo_a0, size=(28, 28), mode="bilinear",
                                align_corners=False)
cam_a0_nearest = F.interpolate(cam_nativo_a0, size=(28, 28), mode="nearest")
diff_a0_bilinear = float((cam_a0_bilinear - cam_nativo_a0).abs().max())
diff_a0_nearest = float((cam_a0_nearest - cam_nativo_a0).abs().max())
print(f"  A0: max|diff| bilinear a MISMO tamaño (28x28) = {diff_a0_bilinear}")
print(f"  A0: max|diff| nearest  a MISMO tamaño (28x28) = {diff_a0_nearest}")
assert diff_a0_bilinear == 0.0, "V2 FALLA: bilinear al mismo tamaño no es identidad en A0"
assert diff_a0_nearest == 0.0, "V2 FALLA: nearest al mismo tamaño no es identidad en A0"

cap_a3 = gradcam._localizar_puntos_captura(m_a3["red"])[-1]
cam_nativo_a3 = _cam_nativo(m_a3["red"], imagen, etiqueta_verdadera, cap_a3)
print(f"  A3: forma nativa del cam = {tuple(cam_nativo_a3.shape[-2:])}")

cam_a3_bilinear = F.interpolate(cam_nativo_a3, size=(28, 28), mode="bilinear",
                                align_corners=False)
cam_a3_nearest = F.interpolate(cam_nativo_a3, size=(28, 28), mode="nearest")
diff_a3_modos = float((cam_a3_bilinear - cam_a3_nearest).abs().max())
print(f"  A3: max|diff| bilinear vs. nearest AL SUBIR de 14x14 a 28x28 = {diff_a3_modos}")
assert diff_a3_modos > 0.0, \
    "V2 FALLA: bilinear y nearest coinciden en A3 — la interpolación bilineal no está discriminando"

print("V2: OK — identidad exacta a tamaño igual (A0, dos modos), diferencia real al cambiar tamaño (A3)")


# ── V3 — D20 y BatchNorm ────────────────────────────────────────────────
print("\n" + "=" * 80)
print("V3 — D20 y BatchNorm")

modelos_var = enjambre._enjambre_variantes(base, "cpu")
m_bn = None
for m in modelos_var:
    if m["arquitectura"]["usar_bn"] and not m["arquitectura"]["usar_ae"]:
        m_bn = m
        break
if m_bn is None:
    raise RuntimeError("V3: no se encontró en el módulo Variantes ningún modelo con usar_bn=True, usar_ae=False")
print(f"  Modelo elegido: {m_bn['etiqueta']}  "
      f"usar_bn={m_bn['arquitectura']['usar_bn']}  usar_ae={m_bn['arquitectura']['usar_ae']}  "
      f"(confirmado por arquitectura, no por posición)")

arq_bn = m_bn["arquitectura"]
state_bn = m_bn["red"].state_dict()


def _bn_stats(red):
    return [(bn.running_mean.clone(), bn.running_var.clone())
            for bn in red.modules() if isinstance(bn, torch.nn.BatchNorm2d)]


def _max_diff_stats(antes, despues):
    diff_mean = max(float((a[0] - d[0]).abs().max()) for a, d in zip(antes, despues))
    diff_var = max(float((a[1] - d[1]).abs().max()) for a, d in zip(antes, despues))
    return diff_mean, diff_var


# (a) clon en eval — 5 llamadas, running_mean/var no deben moverse
red_eval = enjambre.TalleCNN(arq_bn)
red_eval.load_state_dict(state_bn)
red_eval.eval()
antes_a = _bn_stats(red_eval)
for _ in range(5):
    gradcam.calcular_grad_cam(red_eval, imagen, clase_objetivo=etiqueta_verdadera)
despues_a = _bn_stats(red_eval)
diff_mean_a, diff_var_a = _max_diff_stats(antes_a, despues_a)
print(f"  (a) clon en .eval(), 5 llamadas: max|diff running_mean|={diff_mean_a}  max|diff running_var|={diff_var_a}")
assert diff_mean_a == 0.0 and diff_var_a == 0.0, "V3(a) FALLA: running_mean/var se movieron en eval()"

# (b) roto — clon en train, forward directo (contraejemplo discriminante)
red_train = enjambre.TalleCNN(arq_bn)
red_train.load_state_dict(state_bn)
red_train.train()
antes_b = _bn_stats(red_train)
_ = red_train(imagen.unsqueeze(0))
despues_b = _bn_stats(red_train)
diff_mean_b, diff_var_b = _max_diff_stats(antes_b, despues_b)
print(f"  (b) clon en .train(), forward directo: max|diff running_mean|={diff_mean_b}  max|diff running_var|={diff_var_b}")
assert diff_mean_b > 0.0 or diff_var_b > 0.0, \
    "V3(b) FALLA: la prueba no discrimina — (a) no estaría probando nada"

# (c) la guarda dispara
red_train2 = enjambre.TalleCNN(arq_bn)
red_train2.load_state_dict(state_bn)
red_train2.train()
try:
    gradcam.calcular_grad_cam(red_train2, imagen, clase_objetivo=etiqueta_verdadera)
    raise AssertionError("V3(c) FALLA: no se lanzó RuntimeError sobre la red en .train()")
except RuntimeError as e:
    print(f"  (c) RuntimeError capturado: {e}")

print("V3: OK")


# ── V4 — D21, sin contaminación de .grad ────────────────────────────────
print("\n" + "=" * 80)
print("V4 — D21, sin contaminación de .grad")

red_fresca1 = enjambre.TalleCNN(arq_bn)
red_fresca1.load_state_dict(state_bn)
red_fresca1.eval()
antes_grad_none = sum(1 for p in red_fresca1.parameters() if p.grad is not None)
total_params = sum(1 for _ in red_fresca1.parameters())
gradcam.calcular_grad_cam(red_fresca1, imagen, clase_objetivo=etiqueta_verdadera)
despues_grad_none = sum(1 for p in red_fresca1.parameters() if p.grad is not None)
print(f"  calcular_grad_cam: params con .grad != None antes={antes_grad_none}  "
      f"después={despues_grad_none}  (total={total_params})")
assert antes_grad_none == 0 and despues_grad_none == 0, "V4 FALLA: calcular_grad_cam contaminó .grad"

red_fresca2 = enjambre.TalleCNN(arq_bn)
red_fresca2.load_state_dict(state_bn)
red_fresca2.eval()
logits, _ = red_fresca2(imagen.unsqueeze(0))
logits[0, etiqueta_verdadera].backward()
despues_backward = sum(1 for p in red_fresca2.parameters() if p.grad is not None)
total_params2 = sum(1 for _ in red_fresca2.parameters())
print(f"  .backward() directo (contraejemplo): params con .grad != None="
      f"{despues_backward}  (total={total_params2})")
assert despues_backward == total_params2, \
    "V4 FALLA: el contraejemplo no contamina .grad como se esperaba — no discrimina"

print("V4: OK")


# ── V5 — caso degenerado (forzado, módulo kernel, usar_bn=False) ────────
print("\n" + "=" * 80)
print("V5 — caso degenerado")

modelos_kernel = enjambre._enjambre_kernel(base, "cpu")
m_k = modelos_kernel[0]
print(f"  Modelo elegido: {m_k['etiqueta']}  usar_bn={m_k['arquitectura']['usar_bn']}")
assert m_k["arquitectura"]["usar_bn"] is False, \
    "V5: el modelo elegido tiene usar_bn=True — con BN entre Conv y ReLU, poner " \
    "los pesos a cero no garantiza activaciones post-ReLU en cero"

red_deg = enjambre.TalleCNN(m_k["arquitectura"])
red_deg.load_state_dict(m_k["red"].state_dict())
red_deg.eval()
ultima_conv = gradcam.localizar_convs(red_deg)[-1]
with torch.no_grad():
    ultima_conv.weight.zero_()
    ultima_conv.bias.fill_(-1e6)
resultado_deg = gradcam.calcular_grad_cam(red_deg, imagen, clase_objetivo=etiqueta_verdadera)
print(f"  Forzado (pesos=0, bias=-1e6 en la última Conv): "
      f"degenerada={resultado_deg.degenerada}  cam_max_bruto={resultado_deg.cam_max_bruto}")
assert resultado_deg.degenerada is True and resultado_deg.cam_max_bruto == 0.0, \
    "V5 FALLA: el caso forzado no dio degenerada=True / cam_max_bruto==0.0"

red_sano = enjambre.TalleCNN(m_k["arquitectura"])
red_sano.load_state_dict(m_k["red"].state_dict())
red_sano.eval()
resultado_sano = gradcam.calcular_grad_cam(red_sano, imagen, clase_objetivo=etiqueta_verdadera)
print(f"  Sin tocar (contraejemplo): degenerada={resultado_sano.degenerada}  "
      f"cam_max_bruto={resultado_sano.cam_max_bruto}")
assert resultado_sano.degenerada is False and resultado_sano.cam_max_bruto > 0.0, \
    "V5 FALLA: el contraejemplo no discrimina — dio degenerada también"

print("V5: OK")


# ── V6 — costo ────────────────────────────────────────────────────────────
print("\n" + "=" * 80)
print("V6 — costo (A5 y un modelo del módulo Kernel; CPU siempre, CUDA si hay)")


def _medir(fn, dispositivo, n=20, calentamiento=3):
    sync = torch.cuda.synchronize if dispositivo == "cuda" else (lambda: None)
    for _ in range(calentamiento):
        fn()
        sync()
    tiempos_ms = []
    for _ in range(n):
        sync()
        t0 = time.perf_counter()
        fn()
        sync()
        t1 = time.perf_counter()
        tiempos_ms.append((t1 - t0) * 1000)
    return sum(tiempos_ms) / len(tiempos_ms), min(tiempos_ms), max(tiempos_ms)


m_a5 = next(m for m in modelos_prof if m["etiqueta"] == "A5")
casos_costo_cpu = [("A5", m_a5["red"]), ("kernel[0]", modelos_kernel[0]["red"])]

costo_cpu = {}
print("  -- CPU --")
for etiqueta, red in casos_costo_cpu:
    red.eval()
    media_gc, min_gc, max_gc = _medir(
        lambda red=red: gradcam.calcular_grad_cam(red, imagen, clase_objetivo=etiqueta_verdadera),
        "cpu")
    media_fm, min_fm, max_fm = _medir(
        lambda red=red: gradcam.extraer_feature_maps(red, imagen), "cpu")
    costo_cpu[etiqueta] = {"gc": media_gc, "fm": media_fm}
    print(f"    {etiqueta:<10} calcular_grad_cam:    media={media_gc:7.3f} ms  min={min_gc:7.3f}  max={max_gc:7.3f}")
    print(f"    {etiqueta:<10} extraer_feature_maps: media={media_fm:7.3f} ms  min={min_fm:7.3f}  max={max_fm:7.3f}")

n_modelos_cpu = config.max_modelos_enjambre("cpu")
proyeccion_cpu_ms = n_modelos_cpu * costo_cpu["A5"]["gc"] + costo_cpu["A5"]["fm"]
print(f"  Proyección CPU (peor caso A5 x {n_modelos_cpu} modelos + 1 feature_maps): "
      f"{proyeccion_cpu_ms:.1f} ms")
print(f"  Costo de una época en CPU (§3.5, A3/Fashion-MNIST): ~17600 ms  "
      f"-> margen = {17600 / proyeccion_cpu_ms:.1f}x")

if torch.cuda.is_available():
    print("  -- CUDA --")
    m_a5_cuda_red = enjambre.TalleCNN(m_a5["arquitectura"]).to("cuda")
    m_a5_cuda_red.load_state_dict(m_a5["red"].state_dict())
    m_a5_cuda_red.eval()
    m_kernel0_cuda_red = enjambre.TalleCNN(modelos_kernel[0]["arquitectura"]).to("cuda")
    m_kernel0_cuda_red.load_state_dict(modelos_kernel[0]["red"].state_dict())
    m_kernel0_cuda_red.eval()

    casos_costo_cuda = [("A5", m_a5_cuda_red), ("kernel[0]", m_kernel0_cuda_red)]
    costo_cuda = {}
    for etiqueta, red in casos_costo_cuda:
        media_gc, min_gc, max_gc = _medir(
            lambda red=red: gradcam.calcular_grad_cam(red, imagen, clase_objetivo=etiqueta_verdadera),
            "cuda")
        media_fm, min_fm, max_fm = _medir(
            lambda red=red: gradcam.extraer_feature_maps(red, imagen), "cuda")
        costo_cuda[etiqueta] = {"gc": media_gc, "fm": media_fm}
        print(f"    {etiqueta:<10} calcular_grad_cam:    media={media_gc:7.3f} ms  min={min_gc:7.3f}  max={max_gc:7.3f}")
        print(f"    {etiqueta:<10} extraer_feature_maps: media={media_fm:7.3f} ms  min={min_fm:7.3f}  max={max_fm:7.3f}")

    n_modelos_gpu = config.max_modelos_enjambre("cuda")
    proyeccion_cuda_ms = n_modelos_gpu * costo_cuda["A5"]["gc"] + costo_cuda["A5"]["fm"]
    print(f"  Proyección CUDA (peor caso A5 x {n_modelos_gpu} modelos + 1 feature_maps): "
          f"{proyeccion_cuda_ms:.1f} ms")
else:
    print("  CUDA no disponible en este proceso — solo medición en CPU.")


# ── V7 — caso usar_ae=True: el decoder queda excluido ───────────────────
print("\n" + "=" * 80)
print("V7 — usar_ae=True: localizar_convs/calcular_grad_cam/extraer_feature_maps excluyen el decoder")

m_ae = None
for m in modelos_var:
    if m["arquitectura"]["usar_ae"] and not m["arquitectura"]["usar_bn"]:
        m_ae = m
        break
if m_ae is None:
    raise RuntimeError("V7: no se encontró en el módulo Variantes ningún modelo con usar_ae=True, usar_bn=False")
print(f"  Modelo elegido: {m_ae['etiqueta']}  "
      f"usar_ae={m_ae['arquitectura']['usar_ae']}  usar_bn={m_ae['arquitectura']['usar_bn']}  "
      f"(confirmado por arquitectura, no por posición)")

red_ae = m_ae["red"]
red_ae.eval()
n_filtros_ae = len(m_ae["arquitectura"]["filtros"])

# (a) localizar_convs: exactamente N capas, ninguna ConvTranspose2d
convs_ae = gradcam.localizar_convs(red_ae)
tipos_convs_ae = [type(c).__name__ for c in convs_ae]
print(f"  (a) localizar_convs: {len(convs_ae)} capas (N esperado={n_filtros_ae})  tipos={tipos_convs_ae}")
assert len(convs_ae) == n_filtros_ae, \
    f"V7(a) FALLA: localizar_convs devolvió {len(convs_ae)}, se esperaban {n_filtros_ae}"
assert all(not isinstance(c, torch.nn.ConvTranspose2d) for c in convs_ae), \
    "V7(a) FALLA: localizar_convs devolvió una ConvTranspose2d del decoder"
assert all(isinstance(c, torch.nn.Conv2d) and not isinstance(c, torch.nn.ConvTranspose2d) for c in convs_ae), \
    "V7(a) FALLA: alguna capa devuelta no es Conv2d pura"

# (b) calcular_grad_cam corre sin excepción, cam.shape == (H,W) de la imagen
resultado_ae = gradcam.calcular_grad_cam(red_ae, imagen, clase_objetivo=etiqueta_verdadera)
forma_esperada = tuple(imagen.shape[-2:])
print(f"  (b) calcular_grad_cam: cam.shape={resultado_ae.cam.shape}  esperado={forma_esperada}")
assert resultado_ae.cam.shape == forma_esperada, \
    f"V7(b) FALLA: cam.shape={resultado_ae.cam.shape} != {forma_esperada}"

# (c) parámetros del decoder sin contaminar tras la llamada
params_decoder = list(red_ae.decoder.parameters())
n_decoder = len(params_decoder)
n_decoder_con_grad = sum(1 for p in params_decoder if p.grad is not None)
print(f"  (c) parámetros del decoder: total={n_decoder}  con .grad != None={n_decoder_con_grad}")
assert n_decoder > 0, "V7(c) FALLA: red.decoder no tiene parámetros — no es una prueba válida"
assert n_decoder_con_grad == 0, \
    f"V7(c) FALLA: {n_decoder_con_grad}/{n_decoder} parámetros del decoder quedaron con .grad != None"

# (d) extraer_feature_maps: exactamente N arrays, nada del decoder
fmaps_ae = gradcam.extraer_feature_maps(red_ae, imagen)
print(f"  (d) extraer_feature_maps: {len(fmaps_ae)} arrays (N esperado={n_filtros_ae})  "
      f"formas={[fm.shape for fm in fmaps_ae]}")
assert len(fmaps_ae) == n_filtros_ae, \
    f"V7(d) FALLA: extraer_feature_maps devolvió {len(fmaps_ae)} arrays, se esperaban {n_filtros_ae} (nada del decoder)"

print("V7: OK — decoder excluido en los cuatro puntos (localizar_convs, grad, .grad, feature_maps)")

print("\n" + "=" * 80)
print("Arnés completo — sin fallos.")
