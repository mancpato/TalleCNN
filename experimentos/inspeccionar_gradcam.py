"""
inspeccionar_gradcam.py — experimentos/, TalleCNN
Arnés de inspección visual DESECHABLE para §4.1.b: vuelca a PNG la cadena
snapshot → reconstrucción → Grad-CAM → composición con alfa, primer
consumidor real de esa cadena. Objetivo triple: (1) verificar que la cadena
produce imágenes correctas, (2) reunir evidencia para el alfa de composición
que heredará §4.3, y (3) revisar a ojo la granularidad de captura pre-pool
que D34 dejó pendiente. No es producción — no lo importa ningún otro módulo
del proyecto, y sus PNG (en experimentos/salida_41b/, sin versionar) no son
artefactos finales.

Invocación literal, desde la raíz del proyecto (sin PYTHONPATH=. falla con
ModuleNotFoundError):

    PYTHONPATH=. python experimentos/inspeccionar_gradcam.py
"""

import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import app
import config
import datos
import enjambre
import estados
import gradcam
import visual
from modelo import TalleCNN


DATASET_PRINCIPAL = "Fashion-MNIST"
MODULOS = ("kernel", "pooling")
EPOCAS_ENTRENAMIENTO = 3
ALFAS_CONSTANTES = (0.35, 0.50, 0.65)
ALFA_MODULADO_MAX = 0.85
FACTOR_CELDA = 4  # 28x28 -> 112px; TalleCNN_Plan.md:616 fija el enjambre de
                  # 4 celdas Grad-CAM en ~480px de viewport -> ~120px/celda
FACTOR_ZOOM = 8   # 28x28 -> 224px, para diagnóstico
RUTA_SALIDA = Path("experimentos/salida_41b")
NOMBRE_HOJA_CAM = "hoja_{modulo}_cam_x{factor}.png"
NOMBRE_HOJA_ALFAS = "hoja_{modulo}_e{epoca:02d}_alfas_x{factor}.png"
ETIQUETAS_FILAS_ALFA = tuple(f"a={a}" for a in ALFAS_CONSTANTES) + ("modulado",)

# Diagnóstico acumulado durante toda la corrida — no es estado de producción,
# es un registro plano para el resumen de Fase D de este script de un solo uso.
ARCHIVOS_ESCRITOS = []
TIEMPOS_RECONSTRUCCION = []
TIEMPOS_GRADCAM = []


def fondo_a_rgb(tensor, mu, sigma):
    """Desnormaliza un tensor (C,H,W) del carrete a una imagen RGB en [0,1]
    para usar como fondo. C==1 replica el canal a los tres de salida; C==3
    reordena de (C,H,W) a (H,W,C); cualquier otro C es un error de uso, no
    un caso a soportar en silencio. El recorte a [0,1] vive AQUÍ —
    datos.desnormalizar no recorta deliberadamente — así que se imprime el
    rango antes y después para que un recorte real (mu/sigma mal pasados)
    sea visible en consola en vez de quedar enmascarado."""
    desnormalizado = datos.desnormalizar(tensor, mu, sigma)
    arr = desnormalizado.detach().cpu().numpy()
    canales = arr.shape[0]
    if canales == 1:
        rgb = np.repeat(arr, 3, axis=0).transpose(1, 2, 0)
    elif canales == 3:
        rgb = arr.transpose(1, 2, 0)
    else:
        raise RuntimeError(
            f"fondo_a_rgb: se esperaban 1 o 3 canales, recibidos {canales}.")
    rgb = rgb.astype(np.float32)
    print(f"    [fondo_a_rgb] rango antes de recortar: "
          f"[{rgb.min():.4f}, {rgb.max():.4f}]")
    rgb = np.clip(rgb, 0.0, 1.0)
    print(f"    [fondo_a_rgb] rango después de recortar: "
          f"[{rgb.min():.4f}, {rgb.max():.4f}]")
    return rgb


def cam_a_rgb(resultado):
    """Convierte el ResultadoGradCAM COMPLETO (no solo .cam, para que un
    futuro rótulo de clase en §4.3 no obligue a cambiar esta firma) a RGB en
    [0,1] vía la LUT inferno de visual.py. Reforma con H,W tomados de
    resultado.cam.shape — nunca de una constante 28 o 32 — y descarta el
    canal alfa."""
    H, W = resultado.cam.shape
    rgba_flat = visual.aplicar_lut(resultado.cam, visual.LUT_INFERNO)
    rgba = rgba_flat.reshape(H, W, 4)
    return rgba[:, :, :3].astype(np.float32)


def componer(fondo_rgb, cam_rgb, alfa):
    """Blend fondo*(1-a) + cam*a. alfa puede ser un float (composición
    constante) o un array (H,W) (modulado por la propia intensidad del
    CAM); en el segundo caso se expande a (H,W,1) antes de multiplicar."""
    a = alfa
    if isinstance(a, np.ndarray):
        a = a[:, :, None]
    return fondo_rgb * (1 - a) + cam_rgb * a


def a_uint8(rgb):
    """Redondeo (no truncamiento) a uint8, tras recortar a [0,1]."""
    return np.rint(np.clip(rgb, 0.0, 1.0) * 255).astype(np.uint8)


def escribir_png(ruta, rgb_uint8, factor):
    """Escribe un array (H,W,3) uint8 a PNG, escalado por un factor entero
    con Image.Resampling.NEAREST (obligatorio: cualquier remuestreo suave
    añade un segundo desenfoque encima del que hay que juzgar en la
    revisión de D34; forma canónica, no el alias corto Image.NEAREST).

    Contrato de escalado único (cruzado con hoja_contacto): esta función
    escala las bandas sueltas de un solo cuadro (fondo, svhn_*) con su
    factor real. Para las hojas de contacto se llama con factor=1 —
    hoja_contacto ya entregó la rejilla escalada, y escalar aquí también la
    multiplicaría por segunda vez (×16 en x4, ×64 en x8)."""
    img = Image.fromarray(rgb_uint8, mode="RGB")
    if factor != 1:
        img = img.resize((img.width * factor, img.height * factor),
                         Image.Resampling.NEAREST)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    img.save(ruta)
    ARCHIVOS_ESCRITOS.append(ruta)


def hoja_contacto(celdas, factor):
    """Ensambla una rejilla de celdas (H,W,3) uint8 con separadores de 6px
    de config.COLOR_BORDE[:3]. Sin texto: la leyenda de filas/columnas se
    imprime en consola por el llamador.

    Orden de escalado corregido: cada celda se escala individualmente con
    Image.Resampling.NEAREST y factor entero ANTES de ensamblar la rejilla,
    de modo que el separador se dibuje ya en la resolución final (6px).
    Escalar la hoja completa después de ensamblarla estiraría también el
    separador (24px en x4, 48px en x8 — más ancho que media celda).

    Contrato de escalado único (cruzado con escribir_png): esta es la ÚNICA
    función que escala en la ruta de las hojas de contacto — su salida se
    pasa a escribir_png(..., factor=1), nunca con el factor real, o el
    resultado sale multiplicado dos veces."""
    SEP = 6
    filas = len(celdas)
    columnas = len(celdas[0])
    celdas_escaladas = [
        [np.array(Image.fromarray(celda, mode="RGB").resize(
            (celda.shape[1] * factor, celda.shape[0] * factor),
            Image.Resampling.NEAREST))
         for celda in fila]
        for fila in celdas
    ]
    h, w = celdas_escaladas[0][0].shape[:2]
    color_sep = np.array(config.COLOR_BORDE[:3], dtype=np.uint8)
    alto_total = filas * h + (filas - 1) * SEP
    ancho_total = columnas * w + (columnas - 1) * SEP
    hoja = np.empty((alto_total, ancho_total, 3), dtype=np.uint8)
    hoja[:, :] = color_sep
    for i, fila in enumerate(celdas_escaladas):
        for j, celda in enumerate(fila):
            y0, x0 = i * (h + SEP), j * (w + SEP)
            hoja[y0:y0 + h, x0:x0 + w] = celda
    return hoja


def reconstruir_desde_snapshot(modelo_dict, epoca):
    """Reconstruye una red evaluable desde un snapshot: TalleCNN(arquitectura)
    nuevo, load_state_dict(strict=True, explícito aunque sea el default) y
    .eval(). Nunca se llama .eval() sobre modelo_dict["red"] ni se le pasa a
    ningún consumidor — D20. Dónde vive esta reconstrucción en producción lo
    decide §4.2, no esta subtarea. Cronometra con time.perf_counter()."""
    t0 = time.perf_counter()
    red = TalleCNN(modelo_dict["arquitectura"])
    red.load_state_dict(modelo_dict["snapshots"][epoca], strict=True)
    red.eval()
    dt = time.perf_counter() - t0
    return red, dt


def max_abs_delta(sd_a, sd_b):
    """Máximo de |a-b| sobre las claves comunes de dos state_dicts. Lanza si
    los conjuntos de claves difieren.

    Detecta NaN/Inf por clave ANTES de agregar: max() de Python sobre una
    lista con NaN depende del orden de recorrido (max([1.0, nan, 2.0]) ==
    2.0 pero max([nan, 1.0]) es nan), así que agregar primero y mirar si el
    resultado final es NaN no lo detecta de forma fiable — dependería del
    orden interno de state_dict().

    Un NaN/Inf ABORTA la corrida con RuntimeError (cuáles y cuántas claves):
    no se degrada a un veredicto de V3 ni llega a la tabla de Fase D, porque
    con pesos no finitos ninguna de las comparaciones posteriores significa
    nada. Fallar ruidosamente aquí es deliberado."""
    claves_a, claves_b = set(sd_a), set(sd_b)
    if claves_a != claves_b:
        raise RuntimeError(
            f"max_abs_delta: claves distintas entre los dos state_dicts: "
            f"{claves_a ^ claves_b}")
    claves_no_finitas = [
        k for k in sd_a
        if not torch.isfinite(sd_a[k]).all() or not torch.isfinite(sd_b[k]).all()
    ]
    if claves_no_finitas:
        raise RuntimeError(
            f"max_abs_delta: NaN/Inf en {len(claves_no_finitas)} clave(s): "
            f"{claves_no_finitas}")
    return max(float((sd_a[k] - sd_b[k]).abs().max()) for k in sd_a)


def imprimir_diagnostico_cam(prefijo, epoca, resultado):
    """Imprime la línea de diagnóstico de un ResultadoGradCAM: los cinco
    campos del NamedTuple más las tres cifras derivadas (rango del cam
    normalizado, coordenada del argmax espacial y fracción de píxeles por
    encima de 0.5). Vive en una sola función porque la usan tanto Fase B
    (por modelo y época) como Fase C (el único Grad-CAM de SVHN): dos copias
    de un formato de diagnóstico divergen en cuanto una se toca, y estas dos
    salidas están para compararse entre sí."""
    fila_amax, col_amax = np.unravel_index(np.argmax(resultado.cam),
                                           resultado.cam.shape)
    frac_alta = float((resultado.cam > 0.5).mean())
    print(f"  [{prefijo}] época={epoca} "
          f"clase_predicha={resultado.clase_predicha} "
          f"prob={resultado.prob:.4f} "
          f"cam_max_bruto={resultado.cam_max_bruto:.6f} "
          f"degenerada={resultado.degenerada} "
          f"cam.min={resultado.cam.min():.4f} "
          f"cam.max={resultado.cam.max():.4f} "
          f"argmax_espacial=({fila_amax},{col_amax}) "
          f"frac(cam>0.5)={frac_alta:.4f}")


def fase_a():
    """Carga Fashion-MNIST en CPU, fija la imagen/clase objetivo del carrete
    (D35 — nunca imagen_activa_idx directamente ni el argmax de ningún
    modelo) y escribe la banda de fondo una sola vez, en ×4 y ×8. V1 vive
    aquí (no en Fase C): con Fashion (C==1) todavía cargado, los tres
    canales del fondo deben ser idénticos — colocarla en Fase C mediría un
    motor ya sobrescrito por el app.cargar_dataset() de SVHN."""
    print("=" * 70)
    print("FASE A — preparación (Fashion-MNIST, CPU)")
    print("=" * 70)
    estados.app.dataset = DATASET_PRINCIPAL
    estados.app.dispositivo = "cpu"
    app.motor.modulo_activo = "kernel"
    # Una sola llamada: ni kernel ni pooling piden aug (usar_aug solo es
    # relevante en el módulo Variantes), así que recargar entre módulos no
    # cambiaría ni loader_train ni loader_train_aug.
    app.cargar_dataset()

    imagen = app.motor.imagenes_carrete[app.motor.imagen_activa_idx]
    if imagen is None:
        raise RuntimeError("FASE A: la imagen activa del carrete es None.")
    clase_objetivo = app.motor.etiquetas_carrete[app.motor.imagen_activa_idx]
    print(f"  imagen_activa_idx={app.motor.imagen_activa_idx} "
          f"clase_objetivo={clase_objetivo}")

    fondo = fondo_a_rgb(imagen, app.motor.mu, app.motor.sigma)
    escribir_png(RUTA_SALIDA / "fondo_x4.png", a_uint8(fondo), FACTOR_CELDA)
    escribir_png(RUTA_SALIDA / "fondo_x8.png", a_uint8(fondo), FACTOR_ZOOM)

    # Los TRES canales, no solo dos: np.repeat produce tres idénticos, así
    # que comparar únicamente c0 contra c1 dejaría c2 sin cubrir.
    delta_v1_01 = float(np.abs(fondo[:, :, 0] - fondo[:, :, 1]).max())
    delta_v1_02 = float(np.abs(fondo[:, :, 0] - fondo[:, :, 2]).max())
    delta_v1 = max(delta_v1_01, delta_v1_02)
    print(f"[V1] max|c0-c1|={delta_v1_01:.10e}  max|c0-c2|={delta_v1_02:.10e}"
          f"  peor={delta_v1:.10e} (fondo Fashion, C==1)")
    v1_ok = delta_v1 == 0.0

    return imagen, clase_objetivo, fondo, v1_ok


def _procesar_modelo(modulo, modelo_dict, imagen, clase_objetivo):
    """Procesa un modelo del enjambre tras el entrenamiento: V3/V4/V5/V6,
    diagnóstico por época y las celdas RGB (uint8, sin escalar) para las
    hojas de contacto. Devuelve None si el modelo es degenerado
    (e_ultima == 0) — se reporta y se salta el par de PNG.

    V3/V4/V5 se anotan como veredictos y la corrida sigue. La excepción es
    un NaN/Inf en los pesos: max_abs_delta aborta con RuntimeError antes de
    imprimir ningún veredicto de este modelo — ver su docstring."""
    e_ultima = max(modelo_dict["snapshots"])
    etiqueta = modelo_dict["etiqueta"]
    if e_ultima == 0:
        print(f"  [{modulo}] id={modelo_dict['id']} {etiqueta}: "
              f"CASO DEGENERADO (e_ultima=0) — se salta el par de PNG.")
        return None

    red0, t0 = reconstruir_desde_snapshot(modelo_dict, 0)
    redN, tN = reconstruir_desde_snapshot(modelo_dict, e_ultima)
    TIEMPOS_RECONSTRUCCION.extend([t0, tN])

    delta_v3 = max_abs_delta(red0.state_dict(), modelo_dict["red"].state_dict())
    delta_v4 = max_abs_delta(redN.state_dict(), modelo_dict["red"].state_dict())
    print(f"  [V3] {modulo}/{etiqueta}: max|snap0-viva| = {delta_v3:.10e}")
    print(f"  [V4] {modulo}/{etiqueta}: max|snap{e_ultima}-viva| = {delta_v4:.10e}")
    v3_ok = delta_v3 > 0.0
    v4_ok = delta_v4 == 0.0

    # V5 — copia profunda deliberada de la red viva ANTES del Grad-CAM sobre
    # el clon: state_dict() devuelve referencias a los tensores vivos, y
    # comparar dos referencias al mismo storage siempre da 0.0 aunque haya
    # mutación in-place — la prueba pasaría con la implementación correcta
    # y con la que D20 prohíbe, indistintamente. La captura "después" sí
    # puede ser una referencia porque max_abs_delta solo la lee.
    antes_v5 = {k: v.detach().cpu().clone()
                for k, v in modelo_dict["red"].state_dict().items()}
    t_gc = time.perf_counter()
    resultado_eN = gradcam.calcular_grad_cam(redN, imagen,
                                             clase_objetivo=clase_objetivo)
    TIEMPOS_GRADCAM.append(time.perf_counter() - t_gc)
    despues_v5 = modelo_dict["red"].state_dict()
    delta_v5 = max_abs_delta(antes_v5, despues_v5)
    print(f"  [V5] {modulo}/{etiqueta}: max|antes-después| = {delta_v5:.10e}")
    if delta_v5 != 0.0:
        print(f"  [V5] FALLA: la red viva de {etiqueta} cambió durante el "
              f"Grad-CAM sobre el clon reconstruido.")
    v5_ok = delta_v5 == 0.0

    t_gc = time.perf_counter()
    resultado_e0 = gradcam.calcular_grad_cam(red0, imagen,
                                             clase_objetivo=clase_objetivo)
    TIEMPOS_GRADCAM.append(time.perf_counter() - t_gc)

    for epoca, resultado in ((0, resultado_e0), (e_ultima, resultado_eN)):
        imprimir_diagnostico_cam(f"{modulo}/{etiqueta}", epoca, resultado)

    delta_v6 = float(np.abs(resultado_e0.cam - resultado_eN.cam).max())
    argmax_e0 = np.unravel_index(np.argmax(resultado_e0.cam), resultado_e0.cam.shape)
    argmax_eN = np.unravel_index(np.argmax(resultado_eN.cam), resultado_eN.cam.shape)
    print(f"  [V6] {modulo}/{etiqueta}: max|cam0-cam{e_ultima}| = "
          f"{delta_v6:.10e}  argmax0={argmax_e0}  argmax{e_ultima}={argmax_eN}")

    return {
        "etiqueta": etiqueta,
        "e_ultima": e_ultima,
        "cam_e0": a_uint8(cam_a_rgb(resultado_e0)),
        "cam_eN": a_uint8(cam_a_rgb(resultado_eN)),
        "cam_rgb_e0": cam_a_rgb(resultado_e0),
        "cam_rgb_eN": cam_a_rgb(resultado_eN),
        "cam_valores_e0": resultado_e0.cam,
        "cam_valores_eN": resultado_eN.cam,
        "v3_ok": v3_ok, "v4_ok": v4_ok, "v5_ok": v5_ok,
    }


def fase_b(imagen, clase_objetivo, fondo):
    """Por cada módulo en MODULOS: genera el enjambre (solo
    enjambre.generar_enjambre siembra), entrena EPOCAS_ENTRENAMIENTO épocas
    llamando enjambre.avanzar_enjambre directamente (nunca
    app.arrancar_hilo), verifica V7, y por modelo activo construye V3-V6 y
    las celdas de las cinco hojas de contacto del módulo.

    V7 y la unicidad de época de cada hoja LANZAN en vez de anotarse: son
    precondiciones de que las hojas signifiquen algo, no veredictos. V3/V4/V5
    sí se anotan y la corrida sigue hasta la tabla de Fase D."""
    veredictos = {"v3": True, "v4": True, "v5": True, "v7": True}

    for modulo in MODULOS:
        print("=" * 70)
        print(f"FASE B — módulo: {modulo}")
        print("=" * 70)
        app.motor.modulo_activo = modulo
        modelos = enjambre.generar_enjambre(
            modulo, DATASET_PRINCIPAL, app.motor.semilla, "cpu")

        for _ in range(EPOCAS_ENTRENAMIENTO):
            enjambre.avanzar_enjambre(
                modelos, app.motor.loader_train, app.motor.loader_test,
                app.motor.loader_train_aug, "cpu", config.MAX_EPOCAS_DEFECTO)
            for m in modelos:
                if m["historial"]:
                    h = m["historial"][-1]
                    print(f"  [{modulo}] id={m['id']} {m['etiqueta']:14s} "
                          f"época={h['epoca']} J_train={h['J_train']:.4f} "
                          f"accuracy_test={h['accuracy_test']:.4f}")

        # V7 no es un veredicto que se anota y se sigue: es la precondición
        # de que las hojas signifiquen algo. Un modelo que murió antes de
        # tiempo tiene menos épocas que el resto y su celda acabaría en una
        # rejilla rotulada con la época de otro, sin que se note al mirarla.
        fallos_v7 = []
        for m in modelos:
            e_max = max(m["snapshots"])
            ok = (m["estado"] == "activo" and m["epoca_final"] is None
                  and e_max == EPOCAS_ENTRENAMIENTO)
            print(f"[V7] {modulo}/{m['etiqueta']}: estado={m['estado']} "
                  f"epoca_final={m['epoca_final']} max(snapshots)={e_max} "
                  f"-> {'OK' if ok else 'FALLA'}")
            if not ok:
                fallos_v7.append(
                    f"{m['etiqueta']} (estado={m['estado']}, "
                    f"epoca_final={m['epoca_final']}, max(snapshots)={e_max}, "
                    f"esperado estado=activo/epoca_final=None/"
                    f"max(snapshots)={EPOCAS_ENTRENAMIENTO})")
        if fallos_v7:
            raise RuntimeError(
                f"[V7] FALLA en el módulo {modulo}: {len(fallos_v7)} modelo(s) "
                f"no quedaron en el estado esperado tras "
                f"{EPOCAS_ENTRENAMIENTO} épocas — {'; '.join(fallos_v7)}")

        procesados = []
        for m in modelos:
            r = _procesar_modelo(modulo, m, imagen, clase_objetivo)
            if r is not None:
                procesados.append(r)
                veredictos["v3"] &= r["v3_ok"]
                veredictos["v4"] &= r["v4_ok"]
                veredictos["v5"] &= r["v5_ok"]

        if not procesados:
            print(f"  [{modulo}] todos los modelos fueron degenerados — "
                  f"no hay hojas de contacto que escribir para este módulo.")
            continue

        etiquetas_col = [p["etiqueta"] for p in procesados]
        print(f"  [{modulo}] leyenda de columnas (modelos incluidos): "
              f"{etiquetas_col}")

        # Una hoja de contacto solo puede rotularse con una época si TODAS
        # sus celdas son de esa época. Tomar procesados[0]["e_ultima"] como
        # representante sería el mismo defecto del nombre cableado un nivel
        # más arriba, y esta vez invisible: la hoja mezclaría épocas y se
        # vería perfectamente normal. V7 ya debería garantizarlo; esto lo
        # comprueba sobre el dato en vez de darlo por supuesto.
        e_ultimas = {p["e_ultima"] for p in procesados}
        if len(e_ultimas) != 1:
            raise RuntimeError(
                f"[{modulo}] las celdas de la hoja no comparten época: "
                f"e_ultima={sorted(e_ultimas)} entre los modelos "
                f"{etiquetas_col} — una hoja no puede rotularse con una "
                f"época única.")
        e_ultima_comun = e_ultimas.pop()

        # Hoja CAM aislada: filas = [época 0, época e_ultima], solo ×8.
        celdas_cam = [[p["cam_e0"] for p in procesados],
                      [p["cam_eN"] for p in procesados]]
        print(f"  [{modulo}] hoja_cam: filas=['época 0', 'época e_ultima'] "
              f"columnas={etiquetas_col}")
        nombre_cam = NOMBRE_HOJA_CAM.format(modulo=modulo, factor=FACTOR_ZOOM)
        escribir_png(RUTA_SALIDA / nombre_cam,
                    hoja_contacto(celdas_cam, FACTOR_ZOOM), 1)

        # Hojas de alfas: filas = ALFAS_CONSTANTES + modulado, por época.
        for epoca_tag, clave_cam, clave_valores in (
                (0, "cam_rgb_e0", "cam_valores_e0"),
                ("e_ultima", "cam_rgb_eN", "cam_valores_eN")):
            filas_alfa = []
            for alfa in ALFAS_CONSTANTES:
                filas_alfa.append([
                    a_uint8(componer(fondo, p[clave_cam], alfa))
                    for p in procesados
                ])
            filas_alfa.append([
                a_uint8(componer(fondo, p[clave_cam],
                                ALFA_MODULADO_MAX * p[clave_valores]))
                for p in procesados
            ])
            epoca_real = e_ultima_comun if epoca_tag == "e_ultima" else 0
            print(f"  [{modulo}] hoja_alfas época={epoca_real}: "
                  f"filas={list(ETIQUETAS_FILAS_ALFA)} "
                  f"columnas={etiquetas_col}")
            for factor in (FACTOR_CELDA, FACTOR_ZOOM):
                nombre = NOMBRE_HOJA_ALFAS.format(
                    modulo=modulo, epoca=epoca_real, factor=factor)
                escribir_png(RUTA_SALIDA / nombre,
                            hoja_contacto(filas_alfa, factor), 1)

    return veredictos


def fase_c():
    """SVHN, época 0, sin entrenar — ejercita la rama C==3 del escritor. No
    pasa por el bucle de entrenamiento de Fase B ni por la comprobación de
    e_ultima==0: aquí época 0 es la única y es correcto por diseño. V2
    (discriminante de canales) y V9 (naturaleza de la anomalía del cam de
    SVHN) viven aquí; V1 ya no (ver Fase A)."""
    print("=" * 70)
    print("FASE C — SVHN, época 0, sin entrenar")
    print("=" * 70)
    estados.app.dataset = "SVHN"
    app.cargar_dataset()  # motor.mu/sigma/imagenes_carrete quedan para SVHN

    imagen = app.motor.imagenes_carrete[app.motor.imagen_activa_idx]
    clase_objetivo = app.motor.etiquetas_carrete[app.motor.imagen_activa_idx]

    modelos = enjambre.generar_enjambre("kernel", "SVHN", app.motor.semilla, "cpu")
    m0 = modelos[0]

    desnorm = datos.desnormalizar(imagen, app.motor.mu, app.motor.sigma)
    arr = desnorm.detach().cpu().numpy()  # (3,H,W), SIN recortar
    medias_chw = arr.mean(axis=(1, 2))

    fondo = fondo_a_rgb(imagen, app.motor.mu, app.motor.sigma)  # (H,W,3)
    medias_hwc_correcto = fondo.mean(axis=(0, 1))

    H, W = arr.shape[1], arr.shape[2]
    medias_hwc_rota = arr.reshape(H, W, 3).mean(axis=(0, 1))

    # medias_chw viene del tensor SIN recortar y medias_hwc_correcto de la
    # salida del escritor, que YA pasó por np.clip. Comparar los dos lados
    # solo es legítimo si el recorte no tocó ningún píxel; si tocara alguno,
    # V2 fallaría señalando un problema de orden de canales inexistente —
    # acusaría al inocente. Se elige comprobar y reportar la ausencia de
    # recorte, en vez de comparar dos valores pre-recorte, para que V2 siga
    # midiendo la salida real del escritor y no una réplica de su lógica.
    fuera_de_rango = int(((arr < 0.0) | (arr > 1.0)).sum())
    print(f"[V2] píxeles fuera de [0,1] antes del recorte: {fuera_de_rango} "
          f"(rango {arr.min():.6f}..{arr.max():.6f})")
    if fuera_de_rango:
        print(f"[V2] AVISO: hubo recorte — la comparación de medias contra la "
              f"salida del escritor no discrimina el orden de canales.")

    print(f"[V2] medias por canal (C,H,W) desnormalizado: {medias_chw}")
    print(f"[V2] medias del escritor (correcto, transpose): "
          f"{medias_hwc_correcto}")
    print(f"[V2] medias de la variante ROTA (.reshape(H,W,3)): "
          f"{medias_hwc_rota}")
    v2_coincide = bool(np.allclose(medias_chw, medias_hwc_correcto, atol=1e-4))
    v2_rota_difiere = not bool(np.allclose(medias_chw, medias_hwc_rota, atol=1e-4))
    v2_ok = v2_coincide and v2_rota_difiere and fuera_de_rango == 0
    print(f"[V2] veredicto: correcto coincide={v2_coincide}  "
          f"rota difiere={v2_rota_difiere}  sin recorte={fuera_de_rango == 0}")

    red0, t0 = reconstruir_desde_snapshot(m0, 0)
    TIEMPOS_RECONSTRUCCION.append(t0)
    t_gc = time.perf_counter()
    resultado = gradcam.calcular_grad_cam(red0, imagen,
                                          clase_objetivo=clase_objetivo)
    TIEMPOS_GRADCAM.append(time.perf_counter() - t_gc)

    # Mismo formato que Fase B, para que las cifras de SVHN se puedan poner
    # al lado de las de Fashion sin traducir nada.
    imprimir_diagnostico_cam("svhn/kernel-0", 0, resultado)

    # V9 — el PNG de SVHN sale negro puro y hay dos causas posibles que no se
    # pueden distinguir mirándolo: un cam genuinamente constante (degenerada,
    # que la normalización min-max aplana a 0) o un cam con estructura real
    # pero de amplitud bruta tan baja que el estiramiento no la separa del
    # ruido. Se reporta cuál de las dos es, no se supone.
    if resultado.degenerada:
        print(f"[V9] CASO DEGENERADO CONFIRMADO — cam constante, rango bruto "
              f"= {resultado.cam_max_bruto:.6e}")
        v9_diagnostico = "degenerada=True"
    elif resultado.cam_max_bruto < 1e-6:
        print(f"[V9] ATENCIÓN — cam_max_bruto por debajo de 1e-6 con "
              f"degenerada=False (cam_max_bruto={resultado.cam_max_bruto:.6e})")
        v9_diagnostico = "cam_max_bruto<1e-6 con degenerada=False"
    else:
        print(f"[V9] sin anomalía — degenerada=False y "
              f"cam_max_bruto={resultado.cam_max_bruto:.6e} >= 1e-6")
        v9_diagnostico = "sin anomalía"

    escribir_png(RUTA_SALIDA / "svhn_fondo_x4.png", a_uint8(fondo), FACTOR_CELDA)
    escribir_png(RUTA_SALIDA / "svhn_cam_x8.png",
                a_uint8(cam_a_rgb(resultado)), FACTOR_ZOOM)
    escribir_png(RUTA_SALIDA / "svhn_comp_a050_x4.png",
                a_uint8(componer(fondo, cam_a_rgb(resultado), 0.50)),
                FACTOR_CELDA)

    return v2_ok, resultado.degenerada, resultado.cam_max_bruto, v9_diagnostico


def fase_d(v1_ok, veredictos_b, v2_ok, v9_degenerada, v9_cam_max_bruto,
           v9_diagnostico):
    """Resumen: V8 (solo medir tiempos, sin decidir nada con ellos), tabla
    final V1-V9 con el número que respalda cada veredicto, y lista de
    archivos escritos. V9 es diagnóstico: caracteriza la anomalía del cam de
    SVHN, no la aprueba ni la reprueba."""
    print("=" * 70)
    print("FASE D — resumen")
    print("=" * 70)

    media_reconstruccion = sum(TIEMPOS_RECONSTRUCCION) / len(TIEMPOS_RECONSTRUCCION)
    peor_reconstruccion = max(TIEMPOS_RECONSTRUCCION)
    media_gradcam = sum(TIEMPOS_GRADCAM) / len(TIEMPOS_GRADCAM)
    peor_gradcam = max(TIEMPOS_GRADCAM)
    print(f"[V8] reconstrucción+load_state_dict: media={media_reconstruccion*1000:.3f}ms "
          f"peor={peor_reconstruccion*1000:.3f}ms (n={len(TIEMPOS_RECONSTRUCCION)})")
    print(f"[V8] calcular_grad_cam: media={media_gradcam*1000:.3f}ms "
          f"peor={peor_gradcam*1000:.3f}ms (n={len(TIEMPOS_GRADCAM)})")

    print()
    print(f"{'Verificación':6s} {'Veredicto':10s} Respaldo")
    filas_tabla = [
        ("V1", v1_ok, "max(|c0-c1|,|c0-c2|) del fondo Fashion == 0 (ver [V1] arriba)"),
        ("V2", v2_ok, "medias correctas, variante rota difiere y sin recorte (ver [V2])"),
        ("V3", veredictos_b["v3"], "max|snap0-viva| > 0 en todos los modelos (ver [V3])"),
        ("V4", veredictos_b["v4"], "max|snap_e_ultima-viva| == 0 en todos (ver [V4])"),
        ("V5", veredictos_b["v5"], "red viva sin cambios tras Grad-CAM sobre el clon (ver [V5])"),
        ("V6", True, "diferencia cam0 vs camN y argmax impresos por modelo (ver [V6])"),
        ("V7", veredictos_b["v7"], "estado=activo, epoca_final=None, max(snapshots)==3 "
                                   "en todos; un fallo aborta antes de llegar aquí (ver [V7])"),
        ("V8", True, "solo medición, sin veredicto (ver arriba)"),
        ("V9", True, f"anomalía del cam de SVHN caracterizada: {v9_diagnostico} "
                     f"(degenerada={v9_degenerada}, "
                     f"cam_max_bruto={v9_cam_max_bruto:.6e}) — diagnóstico, "
                     f"no aprobado/reprobado (ver [V9])"),
    ]
    for nombre, ok, respaldo in filas_tabla:
        print(f"{nombre:6s} {'OK' if ok else 'FALLA':10s} {respaldo}")

    print()
    print(f"Archivos escritos ({len(ARCHIVOS_ESCRITOS)}):")
    for ruta in ARCHIVOS_ESCRITOS:
        print(f"  {ruta}")


def main():
    RUTA_SALIDA.mkdir(parents=True, exist_ok=True)
    imagen, clase_objetivo, fondo, v1_ok = fase_a()
    veredictos_b = fase_b(imagen, clase_objetivo, fondo)
    v2_ok, v9_degenerada, v9_cam_max_bruto, v9_diagnostico = fase_c()
    fase_d(v1_ok, veredictos_b, v2_ok, v9_degenerada, v9_cam_max_bruto,
           v9_diagnostico)


if __name__ == "__main__":
    main()
