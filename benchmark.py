"""
benchmark.py — TalleCNN
Batería de medición del costo real del motor de entrenamiento (§3.5 plan).
NO añade funcionalidad al motor ni modifica ninguna constante: solo mide, para
que las decisiones de operación (cap del enjambre, épocas por defecto, batch
size, estrategia de snapshots y de paralelismo) se tomen con datos.

Archivo permanente y re-ejecutable: §3.7 lo vuelve a correr para recalibrar, y
Etapa 6 lo correrá en la segunda máquina (Victus/Windows). Produce dos salidas
en la raíz del proyecto: benchmark_resultados.json (datos crudos, para
reprocesar) y benchmark_reporte.md (tablas legibles, versionado).

CUDA es OPCIONAL: la CPU es el caso base de operación, no el degradado. Sin GPU
las fases que la requieren se saltan limpiamente y el JSON registra que faltan.

Uso:
    python benchmark.py                      # todas las fases
    python benchmark.py --fases 1,2,5
    python benchmark.py --fases 4.1 --dispositivo cpu
"""

import argparse
import json
import math
import os
import platform
import resource
import statistics
import time
from pathlib import Path

import torch
import torch.optim as optim
from torch.utils.data import Subset

import config
import datos
from enjambre import generar_enjambre, paso_modelo, avanzar_enjambre

SEMILLA = 42
N_EPOCAS = 3                 # 1 de warm-up + 2 medidas
RUTA_JSON = config.RAIZ_PROYECTO / "benchmark_resultados.json"
RUTA_MD = config.RAIZ_PROYECTO / "benchmark_reporte.md"

MODULOS = ["kernel", "filtros", "profundidad", "pooling", "variantes"]
DATASET_REF = "Fashion-MNIST"

# Objetivos de proyección de memoria además del hardware detectado (D del
# encargo): portátil Victus, máquina modesta de alumno, y el umbral de VRAM que
# §17 de la spec ya menciona como disparador para bajar el batch a 32.
OBJETIVOS_RAM_GB = [16, 8]
OBJETIVOS_VRAM_GB = [4]


# ── Workaround local: EMNIST-Letters ────────────────────────────────────────

class EmnistShift(torch.utils.data.Dataset):
    """WORKAROUND LOCAL A benchmark.py — no modifica datos.py.

    torchvision entrega EMNIST-Letters con targets 1..26, pero la arquitectura
    se construye con n_clases=26 y CrossEntropyLoss espera 0..25: entrenar sin
    corregir revienta con 'IndexError: Target 26 is out of bounds'. Aquí se
    desplaza el target en 1 solo para poder MEDIR el dataset. La corrección de
    verdad es una decisión sobre datos.py y se toma fuera de §3.5.
    """

    def __init__(self, base):
        self.base = base

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        x, y = self.base[i]
        return x, int(y) - 1


# ── Infraestructura ─────────────────────────────────────────────────────────

def info_hardware():
    """Registra la máquina donde se tomaron las medidas. Sin esto los números
    no son interpretables, y §3.7 los va a comparar contra otra máquina. Nada
    hardcodeado: RAM y VRAM se detectan."""
    ram_kb = None
    try:
        for linea in open("/proc/meminfo"):
            if linea.startswith("MemTotal"):
                ram_kb = int(linea.split()[1])
                break
    except Exception:
        ram_kb = None

    info = {
        "procesador": platform.processor(),
        "plataforma": platform.platform(),
        "cpu_count": os.cpu_count(),
        "torch_threads": torch.get_num_threads(),
        "ram_total_gb": round(ram_kb / 2**20, 2) if ram_kb else None,
        "torch": torch.__version__,
        "cuda_build": torch.version.cuda,
        "cuda_disponible": torch.cuda.is_available(),
        "gpu_nombre": None,
        "vram_total_gb": None,
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info["gpu_nombre"] = props.name
        info["vram_total_gb"] = round(props.total_memory / 2**30, 2)
    return info


_CACHE_DATASETS = {}


def cargar_dataset(nombre):
    """Carga (y cachea en memoria) un dataset. La carga NO se cuenta como
    tiempo de época: se hace fuera de toda medición."""
    if nombre not in _CACHE_DATASETS:
        train, test, _, _ = datos.obtener_dataset(nombre)
        if nombre == "EMNIST-Letters":
            train, test = EmnistShift(train), EmnistShift(test)
        _CACHE_DATASETS[nombre] = (train, test)
    return _CACHE_DATASETS[nombre]


def construir_loaders(nombre, batch_size=config.BATCH_SIZE_DEFECTO,
                      num_workers=0, n_train=None):
    """Loaders directos vía datos.crear_dataloaders, que SÍ acepta
    num_workers — preparar_loaders no lo pasa y por eso siempre usa 0."""
    train, test = cargar_dataset(nombre)
    if n_train is not None and n_train < len(train):
        train = Subset(train, range(n_train))
    lt, le = datos.crear_dataloaders(train, test, batch_size, SEMILLA,
                                     num_workers=num_workers)
    return lt, le, len(train), len(test)


def rss_gb():
    """RSS pico del proceso. ru_maxrss viene en KB en Linux."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20


def _sync(dispositivo):
    if dispositivo == "cuda":
        torch.cuda.synchronize()


REGISTRO_J0 = []   # Fase 5: J_train de la época 1 de TODO modelo entrenado


def medir_modelo(modelo_dict, lt, le, dispositivo, contexto,
                 n_epocas=N_EPOCAS):
    """
    Entrena n_epocas y devuelve el perfil temporal. Las operaciones CUDA son
    asíncronas: sin torch.cuda.synchronize() alrededor de cada época se mide el
    tiempo de ENCOLAR el trabajo, no el de ejecutarlo. Se compara además contra
    el tiempo_epoca_s que paso_modelo cronometra internamente; una desviación
    > 10% se reporta.

    La época 1 se descarta de la mediana (warm-up de CUDA, caché de disco,
    compilación de kernels) pero se reporta aparte: es un dato de interés
    propio. J_train de la época 1 se registra para la Fase 5.
    """
    tiempos, internos = [], []
    j0, ultima = None, None
    for e in range(n_epocas):
        _sync(dispositivo)
        t0 = time.perf_counter()
        met = paso_modelo(modelo_dict, lt, le, dispositivo)
        _sync(dispositivo)
        tiempos.append(time.perf_counter() - t0)
        internos.append(met["tiempo_epoca_s"])
        if e == 0:
            j0 = met["J_train"]
        ultima = met

    t_mediana = statistics.median(tiempos[1:]) if len(tiempos) > 1 else tiempos[0]
    t_int_mediana = (statistics.median(internos[1:]) if len(internos) > 1
                     else internos[0])
    desv = abs(t_mediana - t_int_mediana) / t_mediana * 100 if t_mediana else 0.0

    REGISTRO_J0.append({**contexto, "J0": j0})

    return {
        **contexto,
        "n_params": modelo_dict["n_params"],
        "t_epoca_1": round(tiempos[0], 3),
        "t_epoca_mediana": round(t_mediana, 3),
        "t_interno_mediana": round(t_int_mediana, 3),
        "desviacion_pct": round(desv, 2),
        "desviacion_alta": desv > 10.0,
        "J0": j0,
        "accuracy_test_final": ultima["accuracy_test"],
        "tiempos_crudos": [round(t, 3) for t in tiempos],
    }


def log(msg):
    print(msg, flush=True)


# ── FASE 1 — Perfil de arquitectura ─────────────────────────────────────────

def fase_1(dispositivos, res):
    """Los 5 módulos sobre Fashion-MNIST completo con el cap por defecto del
    dispositivo. Da el costo relativo entre arquitecturas."""
    filas = []
    for dev in dispositivos:
        for modulo in MODULOS:
            enj = generar_enjambre(modulo, DATASET_REF, SEMILLA, dev)
            lt, le, ntr, nte = construir_loaders(DATASET_REF)
            for m in enj:
                ctx = {"fase": "1", "dispositivo": dev, "modulo": modulo,
                       "dataset": DATASET_REF, "etiqueta": m["etiqueta"]}
                r = medir_modelo(m, lt, le, dev, ctx)
                filas.append(r)
                log(f"  [1/{dev}] {modulo:12s} {m['etiqueta']:14s} "
                    f"n_params={m['n_params']:>8,}  "
                    f"ep1={r['t_epoca_1']:6.2f}s  med={r['t_epoca_mediana']:6.2f}s")
    # F — tiempo normalizado al modelo más barato del mismo módulo/dispositivo.
    for dev in dispositivos:
        for modulo in MODULOS:
            grupo = [f for f in filas
                     if f["dispositivo"] == dev and f["modulo"] == modulo]
            if not grupo:
                continue
            base = min(g["t_epoca_mediana"] for g in grupo)
            for g in grupo:
                g["t_normalizado"] = round(g["t_epoca_mediana"] / base, 3)
    res["fase_1"] = {"nota_aug": ("Variantes se mide con el loader base; el "
                                  "costo de la augmentación no está incluido."),
                     "filas": filas}
    return res


# ── FASE 2 — Factor de dataset ──────────────────────────────────────────────

def fase_2(dispositivos, res):
    """Solo la arquitectura Base (A3) de cada dataset, un modelo, 4 datasets."""
    filas = []
    for dev in dispositivos:
        for ds in config.DATASETS_DISPONIBLES:
            enj = generar_enjambre("profundidad", ds, SEMILLA, dev)
            m = enj[3]                                # A3 = Base del dataset
            lt, le, ntr, nte = construir_loaders(ds)
            ctx = {"fase": "2", "dispositivo": dev, "modulo": "profundidad",
                   "dataset": ds, "etiqueta": "A3 (Base)"}
            r = medir_modelo(m, lt, le, dev, ctx)
            r["n_train"] = ntr
            r["n_test"] = nte
            r["n_clases"] = m["arquitectura"]["n_clases"]
            r["canales"] = m["arquitectura"]["canales_entrada"]
            filas.append(r)
            log(f"  [2/{dev}] {ds:16s} train={ntr:>7,} "
                f"med={r['t_epoca_mediana']:6.2f}s")
    # f_datos normalizado a Fashion-MNIST = 1.0, y comparación con la razón
    # de tamaños: si no escala linealmente, la desviación es información útil.
    for dev in dispositivos:
        grupo = [f for f in filas if f["dispositivo"] == dev]
        ref = next((g for g in grupo if g["dataset"] == DATASET_REF), None)
        if ref is None:
            continue
        for g in grupo:
            g["f_datos"] = round(g["t_epoca_mediana"] / ref["t_epoca_mediana"], 3)
            g["f_tamano"] = round(g["n_train"] / ref["n_train"], 3)
            g["desv_linealidad_pct"] = round(
                (g["f_datos"] - g["f_tamano"]) / g["f_tamano"] * 100, 1)
    res["fase_2"] = {"filas": filas}
    return res


# ── FASE 3 — Verificación de la factorización ───────────────────────────────

def fase_3(dispositivos, res):
    """t(módulo, dataset) ≈ t_arq(módulo) · f_datos(dataset). Se predice
    Profundidad sobre SVHN y se mide de verdad. Si el error supera el 25% la
    factorización no sirve y las proyecciones del peor caso no se sostienen."""
    filas = []
    for dev in dispositivos:
        f1 = [f for f in res.get("fase_1", {}).get("filas", [])
              if f["dispositivo"] == dev and f["modulo"] == "profundidad"]
        f2 = [f for f in res.get("fase_2", {}).get("filas", [])
              if f["dispositivo"] == dev and f["dataset"] == "SVHN"]
        if not f1 or not f2:
            filas.append({"dispositivo": dev, "omitida": True,
                          "motivo": "faltan datos de fase 1 o 2"})
            continue
        f_svhn = f2[0]["f_datos"]
        enj = generar_enjambre("profundidad", "SVHN", SEMILLA, dev)
        lt, le, ntr, nte = construir_loaders("SVHN")
        medidos = []
        for m in enj:
            ctx = {"fase": "3", "dispositivo": dev, "modulo": "profundidad",
                   "dataset": "SVHN", "etiqueta": m["etiqueta"]}
            r = medir_modelo(m, lt, le, dev, ctx)
            medidos.append(r)
            log(f"  [3/{dev}] SVHN {m['etiqueta']:6s} "
                f"med={r['t_epoca_mediana']:6.2f}s")
        # Se compara el total del enjambre, no modelo a modelo: la fase 1 en
        # GPU puede tener más variantes (cap 6) que la 3 y viceversa.
        etiquetas = {m["etiqueta"] for m in enj}
        pred = sum(f["t_epoca_mediana"] for f in f1
                   if f["etiqueta"] in etiquetas) * f_svhn
        med = sum(r["t_epoca_mediana"] for r in medidos)
        err = (med - pred) / pred * 100 if pred else float("nan")
        filas.append({
            "dispositivo": dev, "f_datos_svhn": f_svhn,
            "predicho_s": round(pred, 2), "medido_s": round(med, 2),
            "error_pct": round(err, 1), "factorizacion_valida": abs(err) <= 25.0,
            "modelos": medidos,
        })
        log(f"  [3/{dev}] predicho={pred:.1f}s medido={med:.1f}s "
            f"error={err:+.1f}%")
    res["fase_3"] = {"filas": filas}
    return res


# ── FASE 4 — Palancas de rendimiento ────────────────────────────────────────

def _modelo_a3(dev, ds=DATASET_REF):
    return generar_enjambre("profundidad", ds, SEMILLA, dev)[3]


def fase_4_1(dispositivos, res):
    """num_workers del DataLoader. HALLAZGO: preparar_loaders() nunca lo pasa,
    así que el motor SIEMPRE usa 0 — un solo proceso alimentando la GPU."""
    filas = []
    for dev in dispositivos:
        for nw in (0, 2, 4, 8):
            m = _modelo_a3(dev)
            lt, le, *_ = construir_loaders(DATASET_REF, num_workers=nw)
            ctx = {"fase": "4.1", "dispositivo": dev, "num_workers": nw,
                   "modulo": "profundidad", "dataset": DATASET_REF,
                   "etiqueta": "A3"}
            r = medir_modelo(m, lt, le, dev, ctx)
            filas.append(r)
            log(f"  [4.1/{dev}] num_workers={nw}  "
                f"med={r['t_epoca_mediana']:6.2f}s")
    for dev in dispositivos:
        grupo = [f for f in filas if f["dispositivo"] == dev]
        base = next((g for g in grupo if g["num_workers"] == 0), None)
        for g in grupo:
            g["ganancia_x"] = (round(base["t_epoca_mediana"]
                                     / g["t_epoca_mediana"], 3) if base else None)
    res["fase_4_1"] = {"filas": filas}
    return res


def fase_4_2(dispositivos, res):
    """Batch size. Cambiar el batch cambia la dinámica de entrenamiento, no
    solo la velocidad: esto mide costo, no recomienda calidad."""
    filas = []
    for dev in dispositivos:
        for bs in (64, 128, 256):
            m = _modelo_a3(dev)
            lt, le, *_ = construir_loaders(DATASET_REF, batch_size=bs)
            if dev == "cuda":
                torch.cuda.reset_peak_memory_stats()
            ctx = {"fase": "4.2", "dispositivo": dev, "batch_size": bs,
                   "modulo": "profundidad", "dataset": DATASET_REF,
                   "etiqueta": "A3"}
            r = medir_modelo(m, lt, le, dev, ctx)
            r["vram_pico_gb"] = (round(torch.cuda.max_memory_allocated() / 2**30, 4)
                                 if dev == "cuda" else None)
            filas.append(r)
            log(f"  [4.2/{dev}] batch={bs:4d}  med={r['t_epoca_mediana']:6.2f}s"
                + (f"  vram={r['vram_pico_gb']:.3f}GB" if r["vram_pico_gb"] else ""))
    res["fase_4_2"] = {"filas": filas}
    return res


def fase_4_3(dispositivos, res):
    """Tamaño del subconjunto de train. Se reporta también accuracy_test tras
    3 épocas: es el dato que alimenta la decisión de recortar, no la decisión."""
    filas = []
    for dev in dispositivos:
        for n in (2000, 10000, 60000):
            m = _modelo_a3(dev)
            lt, le, ntr, _ = construir_loaders(DATASET_REF, n_train=n)
            ctx = {"fase": "4.3", "dispositivo": dev, "n_train": ntr,
                   "modulo": "profundidad", "dataset": DATASET_REF,
                   "etiqueta": "A3"}
            r = medir_modelo(m, lt, le, dev, ctx)
            filas.append(r)
            log(f"  [4.3/{dev}] n_train={ntr:>6,}  "
                f"med={r['t_epoca_mediana']:6.2f}s  "
                f"acc={r['accuracy_test_final']:.4f}")
    res["fase_4_3"] = {"filas": filas}
    return res


def fase_4_4(dispositivos, res):
    """Diagnóstico de paralelismo (NO se implementa multiprocessing, §17 sigue
    abierta). Proxy barato: VRAM pico frente a VRAM total. Si el enjambre
    secuencial deja la tarjeta mayormente ociosa, el paralelismo tiene margen."""
    if "cuda" not in dispositivos:
        res["fase_4_4"] = {"omitida": True,
                           "motivo": "GPU no disponible — fase omitida"}
        log("  [4.4] GPU no disponible — fase omitida")
        return res
    enj = generar_enjambre("filtros", DATASET_REF, SEMILLA, "cuda")   # 4 modelos
    lt, le, *_ = construir_loaders(DATASET_REF)
    torch.cuda.reset_peak_memory_stats()
    individuales = []
    for m in enj:
        ctx = {"fase": "4.4", "dispositivo": "cuda", "modulo": "filtros",
               "dataset": DATASET_REF, "etiqueta": m["etiqueta"]}
        r = medir_modelo(m, lt, le, "cuda", ctx)
        individuales.append(r)
    suma = sum(r["t_epoca_mediana"] for r in individuales)

    enj2 = generar_enjambre("filtros", DATASET_REF, SEMILLA, "cuda")
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    avanzar_enjambre(enj2, lt, le, None, "cuda", 50)
    torch.cuda.synchronize()
    t_enjambre = time.perf_counter() - t0

    props = torch.cuda.get_device_properties(0)
    pico = torch.cuda.max_memory_allocated() / 2**30
    total = props.total_memory / 2**30
    res["fase_4_4"] = {
        "n_modelos": len(enj),
        "suma_individuales_s": round(suma, 2),
        "enjambre_secuencial_s": round(t_enjambre, 2),
        "overhead_pct": round((t_enjambre - suma) / suma * 100, 1) if suma else None,
        "vram_pico_gb": round(pico, 4),
        "vram_total_gb": round(total, 2),
        "ocupacion_vram_pct": round(pico / total * 100, 2),
        "individuales": individuales,
    }
    log(f"  [4.4] enjambre={t_enjambre:.1f}s suma={suma:.1f}s  "
        f"VRAM pico={pico:.3f}/{total:.2f} GB ({pico/total*100:.1f}%)")
    return res


# ── FASE 5 — Validación de DIV_J_ABS_FACTOR ─────────────────────────────────

def fase_5(dispositivos, res):
    """max(J₀) global sobre todo modelo entrenado en cualquier fase. El riesgo
    de DIV_J_ABS_FACTOR vive en el arranque, no en el régimen estacionario, y
    SVHN/EMNIST con AE nunca se habían medido: se añaden explícitamente."""
    dev = "cpu" if "cpu" in dispositivos else dispositivos[0]
    for ds in ("SVHN", "EMNIST-Letters"):
        enj = generar_enjambre("variantes", ds, SEMILLA, dev)
        lt, le, *_ = construir_loaders(ds)
        for m in enj:
            ctx = {"fase": "5", "dispositivo": dev, "modulo": "variantes",
                   "dataset": ds, "etiqueta": m["etiqueta"]}
            r = medir_modelo(m, lt, le, dev, ctx, n_epocas=1)
            log(f"  [5/{dev}] {ds:16s} {m['etiqueta']:14s} J0={r['J0']:.4f}")

    peor = max(REGISTRO_J0, key=lambda r: r["J0"])
    umbrales = {k: config.DIV_J_ABS_FACTOR * math.log(k) for k in (10, 26)}
    res["fase_5"] = {
        "n_modelos_registrados": len(REGISTRO_J0),
        "max_J0": peor["J0"],
        "donde": {k: v for k, v in peor.items() if k != "J0"},
        "umbral_K10": round(umbrales[10], 4),
        "umbral_K26": round(umbrales[26], 4),
        "criterio_aceptacion": "max(J0) < 5.0",
        "confirmado": peor["J0"] < 5.0,
        "todos": sorted(REGISTRO_J0, key=lambda r: -r["J0"])[:15],
    }
    log(f"  [5] max(J0)={peor['J0']:.4f} en {peor.get('dataset')} / "
        f"{peor.get('etiqueta')}  → confirmado={peor['J0'] < 5.0}")
    return res


# ── FASE 6 — Memoria ────────────────────────────────────────────────────────

def fase_6(dispositivos, res):
    """6.1 RSS del proceso y 6.3 VRAM en el peor caso razonable; 6.2 peso de
    los snapshots (aritmética). §17 deja abierta la estrategia de snapshots:
    este número es el que la decide."""
    salida = {}

    # 6.2 — aritmética, no necesita GPU ni entrenar.
    enj_ref = generar_enjambre("variantes", "SVHN", SEMILLA,
                               "cuda" if "cuda" in dispositivos else "cpu")
    n_params_max = max(m["n_params"] for m in enj_ref)
    n_modelos = len(enj_ref)
    n_snap = 50 // config.SNAPSHOT_CADA_N
    bytes_snap = n_params_max * 4
    salida["6_2"] = {
        "n_params_max": n_params_max,
        "n_modelos": n_modelos,
        "snapshots_por_modelo_50ep": n_snap,
        "bytes_por_snapshot": bytes_snap,
        "mb_por_snapshot": round(bytes_snap / 2**20, 3),
        "total_gb_proyectado": round(bytes_snap * n_snap * n_modelos / 2**30, 4),
    }
    log(f"  [6.2] snapshot={bytes_snap/2**20:.2f} MB  "
        f"total {n_modelos}mod×{n_snap}snap="
        f"{bytes_snap*n_snap*n_modelos/2**30:.3f} GB")

    # 6.1 + 6.3 — peor caso: Variantes (8 modelos con AE) sobre SVHN, 12
    # épocas para que se acumulen snapshots en las épocas 5 y 10.
    if "cuda" not in dispositivos:
        salida["6_1"] = {"omitida": True,
                         "motivo": "GPU no disponible — fase omitida"}
        salida["6_3"] = {"omitida": True,
                         "motivo": "GPU no disponible — fase omitida"}
        log("  [6.1/6.3] GPU no disponible — fases omitidas")
    else:
        enj = generar_enjambre("variantes", "SVHN", SEMILLA, "cuda")
        lt, le, *_ = construir_loaders("SVHN")
        torch.cuda.reset_peak_memory_stats()
        rss_ini = rss_gb()
        t0 = time.perf_counter()
        for _ in range(12):
            avanzar_enjambre(enj, lt, le, None, "cuda", 50)
        torch.cuda.synchronize()
        t_total = time.perf_counter() - t0
        rss_fin = rss_gb()
        pico_alloc = torch.cuda.max_memory_allocated() / 2**30
        pico_reserv = torch.cuda.max_memory_reserved() / 2**30
        n_snaps = sum(len(m["snapshots"]) for m in enj)
        salida["6_1"] = {
            "modulo": "variantes", "dataset": "SVHN",
            "n_modelos": len(enj), "epocas": 12,
            "rss_inicial_gb": round(rss_ini, 3),
            "rss_pico_gb": round(rss_fin, 3),
            "snapshots_acumulados": n_snaps,
            "t_total_s": round(t_total, 1),
        }
        salida["6_3"] = {
            "vram_max_allocated_gb": round(pico_alloc, 4),
            "vram_max_reserved_gb": round(pico_reserv, 4),
        }
        log(f"  [6.1] RSS pico={rss_fin:.2f} GB  snapshots={n_snaps}  "
            f"t={t_total:.0f}s")
        log(f"  [6.3] VRAM alloc={pico_alloc:.3f} GB  reserved={pico_reserv:.3f} GB")

    # D — proyección contra varios objetivos, no solo el hardware detectado.
    hw = res["hardware"]
    rss = salida.get("6_1", {}).get("rss_pico_gb")
    vram = salida.get("6_3", {}).get("vram_max_reserved_gb")
    objetivos = []
    for gb in [hw["ram_total_gb"]] + OBJETIVOS_RAM_GB:
        if gb:
            objetivos.append({"tipo": "RAM", "objetivo_gb": gb,
                              "requerido_gb": rss,
                              "cabe": (rss < gb) if rss else None})
    for gb in ([hw["vram_total_gb"]] if hw["vram_total_gb"] else []) + OBJETIVOS_VRAM_GB:
        objetivos.append({"tipo": "VRAM", "objetivo_gb": gb,
                          "requerido_gb": vram,
                          "cabe": (vram < gb) if vram else None})
    salida["proyeccion_objetivos"] = objetivos
    res["fase_6"] = salida
    return res


# ── Proyección del peor caso ────────────────────────────────────────────────

def proyeccion(res):
    """Tiempo total de un enjambre completo hasta agotar 50 épocas. La fila de
    CPU es la que decide si TalleCNN es usable en aula: CUDA es opcional en el
    destino, la CPU es el caso base."""
    f1 = res.get("fase_1", {}).get("filas", [])
    f2 = res.get("fase_2", {}).get("filas", [])
    f41 = res.get("fase_4_1", {}).get("filas", [])
    f43 = res.get("fase_4_3", {}).get("filas", [])
    if not f1:
        return res

    def coste_modulo(dev, modulo):
        g = [f for f in f1 if f["dispositivo"] == dev and f["modulo"] == modulo]
        return sum(x["t_epoca_mediana"] for x in g), len(g)

    def f_datos(dev, ds):
        g = [f for f in f2 if f["dispositivo"] == dev and f["dataset"] == ds]
        return g[0]["f_datos"] if g else 1.0

    def mejor_nw(dev):
        g = [f for f in f41 if f["dispositivo"] == dev]
        if not g:
            return 0, 1.0
        b = max(g, key=lambda x: x.get("ganancia_x") or 0)
        return b["num_workers"], (b.get("ganancia_x") or 1.0)

    def factor_subset(dev, n):
        g = [f for f in f43 if f["dispositivo"] == dev]
        ref = next((x for x in g if x["n_train"] == 60000), None)
        cur = next((x for x in g if x["n_train"] == n), None)
        if not ref or not cur:
            return n / 60000
        return cur["t_epoca_mediana"] / ref["t_epoca_mediana"]

    escenarios = []
    # Módulo más caro en CPU sobre Fashion-MNIST.
    if any(f["dispositivo"] == "cpu" for f in f1):
        costes = {m: coste_modulo("cpu", m)[0] for m in MODULOS}
        caro = max(costes, key=costes.get)
        escenarios.append(("cpu", caro, DATASET_REF, "CRITERIO DE ACEPTACIÓN"))
        escenarios.append(("cpu", caro, "EMNIST-Letters", "dataset más grande"))
    if any(f["dispositivo"] == "cuda" for f in f1):
        escenarios.append(("cuda", "variantes", "SVHN", "mejora, no referencia"))

    filas = []
    for dev, modulo, ds, nota in escenarios:
        base, n_mod = coste_modulo(dev, modulo)
        t_epoca = base * f_datos(dev, ds)
        nw, gan = mejor_nw(dev)
        fila = {
            "dispositivo": dev, "modulo": modulo, "dataset": ds, "nota": nota,
            "n_modelos": n_mod,
            "min_50ep_actual": round(t_epoca * 50 / 60, 1),
            "num_workers_mejor": nw,
            "min_50ep_nw": round(t_epoca / gan * 50 / 60, 1),
            "min_50ep_nw_10k": round(t_epoca / gan * factor_subset(dev, 10000)
                                     * 50 / 60, 1),
            "min_50ep_nw_2k": round(t_epoca / gan * factor_subset(dev, 2000)
                                    * 50 / 60, 1),
        }
        filas.append(fila)
    res["proyeccion"] = {"filas": filas}
    return res


# ── Reporte ─────────────────────────────────────────────────────────────────

def _tabla(cabeceras, filas):
    out = ["| " + " | ".join(cabeceras) + " |",
           "|" + "|".join(["---"] * len(cabeceras)) + "|"]
    for f in filas:
        out.append("| " + " | ".join(str(x) for x in f) + " |")
    return "\n".join(out) + "\n"


def generar_reporte(res):
    hw = res["hardware"]
    L = ["# Benchmark TalleCNN — §3.5", "",
         f"Generado: {res['timestamp']}  ·  "
         f"épocas por medición: {N_EPOCAS} (se descarta la 1ª; mediana de 2ª–3ª)",
         "", "## Hardware", "",
         _tabla(["Campo", "Valor"], [
             ["Procesador", f"{hw['procesador']} · {hw['cpu_count']} núcleos"],
             ["Plataforma", hw["plataforma"]],
             ["Hilos torch", hw["torch_threads"]],
             ["RAM total", f"{hw['ram_total_gb']} GB"],
             ["GPU", hw["gpu_nombre"] or "— no disponible —"],
             ["VRAM total", f"{hw['vram_total_gb']} GB" if hw["vram_total_gb"] else "—"],
             ["torch", f"{hw['torch']} (CUDA {hw['cuda_build']})"],
         ])]

    if res.get("avisos"):
        L += ["## Avisos", ""] + [f"- {a}" for a in res["avisos"]] + [""]

    if "proyeccion" in res:
        L += ["## Proyección del peor caso — 50 épocas, enjambre completo", "",
              "La fila de **CPU es el criterio de aceptación**: CUDA es opcional "
              "en las máquinas de destino. Las filas de GPU son la mejora, no la "
              "referencia. Minutos.", ""]
        f3cpu = next((f for f in res.get("fase_3", {}).get("filas", [])
                      if f.get("dispositivo") == "cpu"), None)
        if f3cpu and f3cpu.get("error_pct", 0) > 0:
            L += [f"⚠️ **Las cifras de CPU son cota inferior.** La Fase 3 midió "
                  f"que la factorización subestima el costo real en CPU un "
                  f"{f3cpu['error_pct']}% (en GPU solo un "
                  f"{next((g['error_pct'] for g in res['fase_3']['filas'] if g.get('dispositivo')=='cuda'), '—')}%). "
                  f"Aplicar ese sesgo mentalmente a las filas de CPU.", ""]
        L.append(_tabla(
            ["Disp.", "Módulo", "Dataset", "Mod.", "Actual", "+workers",
             "+wk +10k", "+wk +2k", "Nota"],
            [[f["dispositivo"], f["modulo"], f["dataset"], f["n_modelos"],
              f["min_50ep_actual"], f["min_50ep_nw"], f["min_50ep_nw_10k"],
              f["min_50ep_nw_2k"], f["nota"]]
             for f in res["proyeccion"]["filas"]]))

    if "fase_1" in res:
        L += ["## Fase 1 — Perfil de arquitectura (Fashion-MNIST completo)", "",
              res["fase_1"]["nota_aug"], ""]
        L.append(_tabla(
            ["Disp.", "Módulo", "Etiqueta", "n_params", "ép.1 (s)",
             "mediana (s)", "×min módulo", "desv. int."],
            [[f["dispositivo"], f["modulo"], f["etiqueta"], f"{f['n_params']:,}",
              f["t_epoca_1"], f["t_epoca_mediana"], f.get("t_normalizado", "—"),
              f"{f['desviacion_pct']}%" + (" ⚠️" if f["desviacion_alta"] else "")]
             for f in res["fase_1"]["filas"]]))

    if "fase_2" in res:
        L += ["## Fase 2 — Factor de dataset (arquitectura Base A3)", ""]
        L.append(_tabla(
            ["Disp.", "Dataset", "train", "K", "C", "mediana (s)", "f_datos",
             "f_tamaño", "desv. linealidad"],
            [[f["dispositivo"], f["dataset"], f"{f['n_train']:,}", f["n_clases"],
              f["canales"], f["t_epoca_mediana"], f.get("f_datos", "—"),
              f.get("f_tamano", "—"), f"{f.get('desv_linealidad_pct', '—')}%"]
             for f in res["fase_2"]["filas"]]))

    if "fase_3" in res:
        L += ["## Fase 3 — Verificación de la factorización", "",
              "`t(módulo, dataset) ≈ t_arq(módulo) · f_datos(dataset)`, "
              "predicho vs. medido sobre Profundidad × SVHN. Umbral de validez: "
              "error ≤ 25%.", ""]
        L.append(_tabla(
            ["Disp.", "f_datos(SVHN)", "Predicho (s)", "Medido (s)", "Error",
             "¿Válida?"],
            [[f.get("dispositivo"), f.get("f_datos_svhn", "—"),
              f.get("predicho_s", "—"), f.get("medido_s", "—"),
              f"{f.get('error_pct', '—')}%",
              "sí" if f.get("factorizacion_valida") else "**NO**"]
             for f in res["fase_3"]["filas"]]))

    if "fase_4_1" in res:
        L += ["## Fase 4.1 — num_workers del DataLoader", "",
              "**Hallazgo**: `preparar_loaders()` en datos.py llama a "
              "`crear_dataloaders()` sin pasar `num_workers`, por lo que el "
              "motor SIEMPRE usa 0. No se ha corregido: es un cambio de "
              "comportamiento del motor y se decide aparte.", ""]
        L.append(_tabla(
            ["Disp.", "num_workers", "mediana (s)", "ganancia"],
            [[f["dispositivo"], f["num_workers"], f["t_epoca_mediana"],
              f"×{f.get('ganancia_x', '—')}"]
             for f in res["fase_4_1"]["filas"]]))
        mejor = max((f.get("ganancia_x") or 1.0)
                    for f in res["fase_4_1"]["filas"])
        if mejor >= 1.2:
            L += ["", "### ⚠️ Advertencia de portabilidad — num_workers en "
                  "Windows y macOS", "",
                  "`num_workers > 0` resulta una ganancia importante, así que "
                  "esta advertencia aplica:", "",
                  "- En Windows y macOS el `DataLoader` usa **`spawn`** en vez "
                  "de `fork`. Cada worker reimporta el módulo principal, lo que "
                  "**exige** que el código de arranque esté protegido por "
                  "`if __name__ == \"__main__\":`. Sin esa guarda el programa "
                  "entra en un bucle infinito de procesos al arrancar.",
                  "- El overhead de `spawn` es mucho mayor que el de `fork`, "
                  "así que el `num_workers` óptimo medido aquí **no se "
                  "transfiere** a Windows.",
                  "- Remedición en Victus/Windows: tarea de **Etapa 6** "
                  "(portabilidad), no de §3.5. `main.py` no se ha tocado.", ""]

    if "fase_4_2" in res:
        L += ["## Fase 4.2 — Batch size", "",
              "Medición de **costo**, no recomendación de calidad: cambiar el "
              "batch cambia la dinámica de entrenamiento.", ""]
        L.append(_tabla(
            ["Disp.", "batch", "mediana (s)", "VRAM pico (GB)"],
            [[f["dispositivo"], f["batch_size"], f["t_epoca_mediana"],
              f.get("vram_pico_gb") or "—"]
             for f in res["fase_4_2"]["filas"]]))

    if "fase_4_3" in res:
        L += ["## Fase 4.3 — Tamaño del subconjunto de train", "",
              "`accuracy_test` tras 3 épocas: primera idea del costo en "
              "calidad. Es el dato que alimenta la decisión, no la decisión.", ""]
        L.append(_tabla(
            ["Disp.", "n_train", "mediana (s)", "accuracy_test (3 ép.)"],
            [[f["dispositivo"], f"{f['n_train']:,}", f["t_epoca_mediana"],
              round(f["accuracy_test_final"], 4)]
             for f in res["fase_4_3"]["filas"]]))

    if "fase_4_4" in res:
        f = res["fase_4_4"]
        L += ["## Fase 4.4 — Diagnóstico de paralelismo (§17, sin implementar)", ""]
        if f.get("omitida"):
            L += [f"*{f['motivo']}*", ""]
        else:
            L.append(_tabla(["Métrica", "Valor"], [
                ["Modelos del enjambre", f["n_modelos"]],
                ["Suma de tiempos individuales", f"{f['suma_individuales_s']} s"],
                ["Enjambre secuencial", f"{f['enjambre_secuencial_s']} s"],
                ["Overhead del bucle", f"{f['overhead_pct']}%"],
                ["VRAM pico", f"{f['vram_pico_gb']} GB"],
                ["VRAM total", f"{f['vram_total_gb']} GB"],
                ["Ocupación de VRAM", f"{f['ocupacion_vram_pct']}%"],
            ]))

    if "fase_5" in res:
        f = res["fase_5"]
        veredicto = ("**CONFIRMADO**: `DIV_J_ABS_FACTOR = 10.0` queda como "
                     "definitivo." if f["confirmado"] else
                     "⚠️ **NO CONFIRMADO — DISYUNTOR**: hay riesgo de falso "
                     "positivo (un ✕ rojo sobre una configuración correcta). "
                     "Subir el factor antes de cerrar §3.5.")
        L += ["## Fase 5 — Validación de DIV_J_ABS_FACTOR", "",
              f"Modelos registrados: {f['n_modelos_registrados']}  ·  "
              f"umbrales: K=10 → {f['umbral_K10']}, K=26 → {f['umbral_K26']}", "",
              f"**max(J₀) global = {f['max_J0']:.4f}** en "
              f"{f['donde'].get('dataset')} / {f['donde'].get('modulo')} / "
              f"{f['donde'].get('etiqueta')} ({f['donde'].get('dispositivo')})", "",
              f"Criterio: {f['criterio_aceptacion']} → {veredicto}", "",
              "Los 10 arranques más altos medidos:", ""]
        L.append(_tabla(
            ["J₀", "Dataset", "Módulo", "Etiqueta", "Disp."],
            [[round(r["J0"], 4), r.get("dataset"), r.get("modulo"),
              r.get("etiqueta"), r.get("dispositivo")]
             for r in f["todos"][:10]]))

    if "fase_6" in res:
        f = res["fase_6"]
        L += ["## Fase 6 — Memoria", "", "### 6.1 RAM del proceso", ""]
        if f["6_1"].get("omitida"):
            L += [f"*{f['6_1']['motivo']}*", ""]
        else:
            g = f["6_1"]
            L.append(_tabla(["Métrica", "Valor"], [
                ["Caso", f"{g['modulo']} × {g['dataset']} × "
                         f"{g['n_modelos']} modelos × {g['epocas']} épocas"],
                ["RSS inicial", f"{g['rss_inicial_gb']} GB"],
                ["RSS pico", f"{g['rss_pico_gb']} GB"],
                ["Snapshots acumulados", g["snapshots_acumulados"]],
                ["Tiempo total", f"{g['t_total_s']} s"],
            ]))
            if g["rss_pico_gb"] <= g["rss_inicial_gb"]:
                L += ["⚠️ **Limitación de la medida**: `ru_maxrss` es una marca "
                      "de agua máxima de TODO el proceso, no del tramo medido. "
                      "Que el pico coincida con el valor inicial significa que "
                      "esta fase no superó lo que la batería ya tenía "
                      "reservado — el número es una **cota superior** del "
                      "consumo del enjambre, e incluye los 4 datasets cacheados "
                      "en memoria por las fases anteriores. La aplicación real "
                      "carga un solo dataset, así que consumirá menos. Para "
                      "aislarlo habría que correr `--fases 6` en un proceso "
                      "limpio.", ""]
        g = f["6_2"]
        L += ["### 6.2 Peso de los snapshots", "",
              f"Arquitectura más pesada del enjambre: {g['n_params_max']:,} "
              f"parámetros × 4 bytes = **{g['mb_por_snapshot']} MB por "
              f"snapshot**. Con `SNAPSHOT_CADA_N={config.SNAPSHOT_CADA_N}` y 50 "
              f"épocas son {g['snapshots_por_modelo_50ep']} snapshots por "
              f"modelo; con {g['n_modelos']} modelos, "
              f"**{g['total_gb_proyectado']} GB** proyectados.", ""]
        L += ["### 6.3 VRAM", ""]
        if f["6_3"].get("omitida"):
            L += [f"*{f['6_3']['motivo']}*", ""]
        else:
            L.append(_tabla(["Métrica", "Valor"], [
                ["max_memory_allocated", f"{f['6_3']['vram_max_allocated_gb']} GB"],
                ["max_memory_reserved", f"{f['6_3']['vram_max_reserved_gb']} GB"],
            ]))
        L += ["### Proyección contra otros objetivos", ""]
        L.append(_tabla(
            ["Tipo", "Objetivo (GB)", "Requerido (GB)", "¿Cabe?"],
            [[o["tipo"], o["objetivo_gb"], o["requerido_gb"] or "—",
              "sí" if o["cabe"] else ("**NO**" if o["cabe"] is False else "—")]
             for o in f["proyeccion_objetivos"]]))

    return "\n".join(L)


# ── Orquestación ────────────────────────────────────────────────────────────

def guardar(res):
    """Volcado incremental: se llama DESPUÉS DE CADA FASE para que una
    interrupción no pierda lo medido."""
    RUTA_JSON.write_text(json.dumps(res, indent=2, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser(description="Benchmark de TalleCNN (§3.5)")
    ap.add_argument("--fases", default="1,2,3,4,5,6",
                    help="lista separada por comas: 1,2,3,4,4.1,4.2,4.3,4.4,5,6")
    ap.add_argument("--dispositivo", default="ambos",
                    choices=["ambos", "cpu", "cuda", "auto"])
    args = ap.parse_args()

    pedidas = {t.strip() for t in args.fases.split(",") if t.strip()}
    if "4" in pedidas:
        pedidas |= {"4.1", "4.2", "4.3", "4.4"}

    hay_gpu = torch.cuda.is_available()
    if args.dispositivo == "cpu":
        dispositivos = ["cpu"]
    elif args.dispositivo == "cuda":
        dispositivos = ["cuda"] if hay_gpu else []
    else:
        dispositivos = ["cpu"] + (["cuda"] if hay_gpu else [])
    if not dispositivos:
        raise SystemExit("No hay dispositivo disponible con esa selección.")

    res = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "hardware": info_hardware(),
        "dispositivos_medidos": dispositivos,
        "fases_pedidas": sorted(pedidas),
        "avisos": [],
        "config": {k: getattr(config, k) for k in
                   ("BATCH_SIZE_DEFECTO", "SNAPSHOT_CADA_N", "CONV_J_UMBRAL",
                    "CONV_VENTANA", "CONV_EPOCAS_CONSEC", "CONV_TOL_ACC",
                    "DIV_FACTOR", "DIV_J_MIN", "DIV_J_ABS_FACTOR")},
    }
    if not hay_gpu:
        res["avisos"].append("GPU no disponible: las fases 4.4, 6.1 y 6.3 y las "
                             "columnas de GPU de las fases 1, 2, 4.1 y 4.2 no se "
                             "midieron.")
    res["avisos"].append(
        "EMNIST-Letters se mide con un desplazamiento de target local a "
        "benchmark.py (targets 1..26 vs n_clases=26). Sin él, entrenar ese "
        "dataset lanza 'IndexError: Target 26 is out of bounds'. datos.py NO "
        "se ha modificado.")

    tareas = [("1", fase_1), ("2", fase_2), ("3", fase_3),
              ("4.1", fase_4_1), ("4.2", fase_4_2), ("4.3", fase_4_3),
              ("4.4", fase_4_4), ("5", fase_5), ("6", fase_6)]

    t_inicio = time.perf_counter()
    for nombre, fn in tareas:
        if nombre not in pedidas:
            continue
        log(f"\n=== FASE {nombre} ===")
        t0 = time.perf_counter()
        try:
            res = fn(dispositivos, res)
        except Exception as e:                    # una fase no tumba la batería
            res[f"fase_{nombre.replace('.', '_')}"] = {
                "error": f"{type(e).__name__}: {e}"}
            res["avisos"].append(f"Fase {nombre} falló: {type(e).__name__}: {e}")
            log(f"  !! FASE {nombre} FALLÓ: {type(e).__name__}: {e}")
        log(f"=== fase {nombre} en {(time.perf_counter()-t0)/60:.1f} min ===")
        guardar(res)

    res = proyeccion(res)
    res["duracion_total_min"] = round((time.perf_counter() - t_inicio) / 60, 1)
    guardar(res)
    RUTA_MD.write_text(generar_reporte(res))
    log(f"\nTotal: {res['duracion_total_min']} min")
    log(f"JSON:    {RUTA_JSON}")
    log(f"Reporte: {RUTA_MD}")


if __name__ == "__main__":
    main()
