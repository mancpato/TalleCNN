"""
datos.py — TalleCNN
Motor de datos: descarga/caché de los cuatro datasets, normalización
(hardcodeada para MNIST/Fashion-MNIST, calculada y cacheada para
EMNIST-Letters/SVHN), y creación de DataLoaders reproducibles.
Sin lógica de modelos ni de UI — solo datos.
"""

import json
import numpy as np
import torch
import torchvision
import torchvision.transforms as T
from torch.utils.data import DataLoader, Subset

import config


# ── Normalización ────────────────────────────────────────────────────────────
# Valores estándar de la comunidad para MNIST y Fashion-MNIST — no requieren
# cálculo, son los que usa la inmensa mayoría de implementaciones públicas.
NORM_HARDCODED = {
    "MNIST":         {"mu": (0.1307,), "sigma": (0.3081,)},
    "Fashion-MNIST": {"mu": (0.2860,), "sigma": (0.3530,)},
}

RUTA_CACHE_NORM = config.RUTA_DATOS / "norm_cache.json"


def _calcular_norm(dataset_train, n_canales: int) -> dict:
    """Calcula media y sigma por canal sobre el dataset de entrenamiento
    completo. Usado para EMNIST-Letters y SVHN, que no tienen valores
    estándar tan establecidos como MNIST/Fashion-MNIST."""
    loader = DataLoader(dataset_train, batch_size=512, shuffle=False)
    suma = torch.zeros(n_canales)
    suma_sq = torch.zeros(n_canales)
    n_pixeles = 0

    for imgs, _ in loader:
        # imgs: (B, C, H, W) ya en [0,1] por ToTensor()
        b, c, h, w = imgs.shape
        suma += imgs.sum(dim=[0, 2, 3])
        suma_sq += (imgs ** 2).sum(dim=[0, 2, 3])
        n_pixeles += b * h * w

    mu = suma / n_pixeles
    sigma = torch.sqrt(suma_sq / n_pixeles - mu ** 2)
    return {"mu": tuple(mu.tolist()), "sigma": tuple(sigma.tolist())}


def _cargar_cache_norm() -> dict:
    if RUTA_CACHE_NORM.exists():
        with open(RUTA_CACHE_NORM, "r") as f:
            cache = json.load(f)
        # json.load() devuelve listas; normalizamos a tuplas para que el
        # tipo coincida con NORM_HARDCODED y con el cálculo fresco.
        return {
            nombre: {"mu": tuple(v["mu"]), "sigma": tuple(v["sigma"])}
            for nombre, v in cache.items()
        }
    return {}


def _guardar_cache_norm(cache: dict):
    config.RUTA_DATOS.mkdir(parents=True, exist_ok=True)
    with open(RUTA_CACHE_NORM, "w") as f:
        json.dump(cache, f, indent=2)


def obtener_normalizacion(nombre: str, dataset_train, n_canales: int) -> dict:
    """Devuelve {'mu': (...), 'sigma': (...)} para el dataset dado.
    MNIST/Fashion-MNIST usan valores hardcodeados; EMNIST-Letters/SVHN
    se calculan la primera vez y se cachean en datos/norm_cache.json."""
    if nombre in NORM_HARDCODED:
        return NORM_HARDCODED[nombre]

    cache = _cargar_cache_norm()
    if nombre in cache:
        return cache[nombre]

    norm = _calcular_norm(dataset_train, n_canales)
    cache[nombre] = norm
    _guardar_cache_norm(cache)
    return norm


# ── Descarga y caché de datasets ─────────────────────────────────────────────

def _n_canales(nombre: str) -> int:
    return 3 if nombre == "SVHN" else 1


def obtener_dataset(nombre: str, notificar_descarga=None):
    """Descarga (si hace falta) y devuelve (dataset_train, dataset_test, mu, sigma)
    ya con la normalización aplicada como transform.

    notificar_descarga: callback opcional notificar_descarga(texto) — se
    invoca antes de la descarga si la caché local no existe todavía.
    """
    config.RUTA_DATOS.mkdir(parents=True, exist_ok=True)
    n_canales = _n_canales(nombre)

    # Primero cargamos sin normalizar para poder calcular mu/sigma si hace
    # falta (EMNIST/SVHN) — y para detectar si ya estaba en caché localmente.
    transform_base = T.ToTensor()
    ya_en_cache = _dataset_en_cache(nombre)

    if not ya_en_cache and notificar_descarga is not None:
        notificar_descarga(f"Descargando {nombre}…")

    train_raw, test_raw = _cargar_torchvision(nombre, transform_base)

    norm = obtener_normalizacion(nombre, train_raw, n_canales)
    mu, sigma = norm["mu"], norm["sigma"]

    transform_norm = T.Compose([
        T.ToTensor(),
        T.Normalize(mean=mu, std=sigma),
    ])

    dataset_train, dataset_test = _cargar_torchvision(nombre, transform_norm)
    return dataset_train, dataset_test, mu, sigma


def _dataset_en_cache(nombre: str) -> bool:
    """Heurística simple: True si la carpeta de caché de torchvision para
    ese dataset ya existe y no está vacía."""
    carpetas = {
        "MNIST":          config.RUTA_DATOS / "MNIST",
        "Fashion-MNIST":  config.RUTA_DATOS / "FashionMNIST",
        "EMNIST-Letters": config.RUTA_DATOS / "EMNIST",
        "SVHN":           config.RUTA_DATOS,  # SVHN guarda .mat sueltos
    }
    carpeta = carpetas.get(nombre)
    if carpeta is None or not carpeta.exists():
        return False
    if nombre == "SVHN":
        return (config.RUTA_DATOS / "train_32x32.mat").exists()
    return any(carpeta.iterdir())


def _target_emnist(y):
    """EMNIST-Letters trae etiquetas 1..26 (1='a' … 26='z'), pero todo el resto
    del programa asume 0..n_clases-1: con n_clases=26, CrossEntropyLoss revienta
    con 'IndexError: Target 26 is out of bounds'. Se corrige aquí, en la
    construcción del dataset, para que TODO consumidor reciba ya 0..25 —
    incluido generar_carrete, que usa la etiqueta como índice de clase y
    quedaría desalineado en 1 si el arreglo viviera solo en el entrenamiento.

    Función a nivel de módulo y no lambda: debe ser picklable para num_workers>0
    bajo 'spawn' (Windows/macOS).
    """
    return y - 1


def _cargar_torchvision(nombre: str, transform):
    ruta = str(config.RUTA_DATOS)
    if nombre == "MNIST":
        train = torchvision.datasets.MNIST(ruta, train=True, download=True,
                                            transform=transform)
        test = torchvision.datasets.MNIST(ruta, train=False, download=True,
                                           transform=transform)
    elif nombre == "Fashion-MNIST":
        train = torchvision.datasets.FashionMNIST(ruta, train=True, download=True,
                                                    transform=transform)
        test = torchvision.datasets.FashionMNIST(ruta, train=False, download=True,
                                                   transform=transform)
    elif nombre == "EMNIST-Letters":
        # target_transform desplaza 1..26 → 0..25 (ver _target_emnist).
        train = torchvision.datasets.EMNIST(ruta, split="letters", train=True,
                                             download=True, transform=transform,
                                             target_transform=_target_emnist)
        test = torchvision.datasets.EMNIST(ruta, split="letters", train=False,
                                            download=True, transform=transform,
                                            target_transform=_target_emnist)
    elif nombre == "SVHN":
        train = torchvision.datasets.SVHN(ruta, split="train", download=True,
                                           transform=transform)
        test = torchvision.datasets.SVHN(ruta, split="test", download=True,
                                          transform=transform)
    else:
        raise ValueError(f"Dataset no reconocido: {nombre}")
    return train, test


# ── DataLoaders reproducibles ───────────────────────────────────────────────

def _worker_init_fn(worker_id: int, semilla_base: int):
    """Deriva una semilla distinta por worker a partir de la semilla base,
    evitando que todos los workers generen la misma secuencia aleatoria."""
    semilla_worker = semilla_base + worker_id
    np.random.seed(semilla_worker)
    torch.manual_seed(semilla_worker)


def crear_dataloaders(dataset_train, dataset_test, batch_size: int,
                       semilla: int, num_workers: int = 0):
    """Devuelve (loader_train, loader_test) reproducibles: la misma
    semilla produce el mismo orden de batches en dos ejecuciones."""
    generador = torch.Generator()
    generador.manual_seed(semilla)

    def _init_fn(worker_id):
        _worker_init_fn(worker_id, semilla)

    loader_train = DataLoader(
        dataset_train, batch_size=batch_size, shuffle=True,
        generator=generador, num_workers=num_workers,
        worker_init_fn=_init_fn if num_workers > 0 else None,
    )
    loader_test = DataLoader(
        dataset_test, batch_size=batch_size, shuffle=False,
        num_workers=num_workers,
    )
    return loader_train, loader_test


# ── Carrete de clases (§2.3) ─────────────────────────────────────────────────

def generar_carrete(dataset_test, n_clases: int, red_base=None,
                     dispositivo: str = "cpu", n_por_clase: int = 50):
    """Selecciona una imagen representativa por clase.

    Escaneo incremental con cupo por clase y early-stop (B03): recorre el
    test en orden 0,1,2,... acumulando hasta n_por_clase candidatos por
    clase, y corta en cuanto todas las clases están llenas (o se agota el
    dataset). No supone nada sobre el orden interno del dataset — algunos
    test vienen ordenados en bloques por clase (EMNIST-Letters) y otros
    intercalados; el escaneo con cupo produce un muestreo estratificado
    en ambos casos sin necesidad de conocer ese orden de antemano.

    Las etiquetas se leen siempre vía dataset_test[idx][1] (__getitem__),
    nunca de atributos crudos como .targets/.labels: en EMNIST-Letters el
    mapeo 1..26 → 0..25 se aplica con target_transform en la construcción
    del dataset (I08), y los atributos crudos no pasan por esa
    transformación — leerlos directamente da un desfase de 1.

    Si red_base es None (aún no hay ningún modelo entrenado): selecciona
    la imagen más cercana al centroide en el espacio de píxeles crudos.
    Si red_base existe: hace forward pass con torch.no_grad() y agrupa
    por features antes del centroide. Esta segunda vía se implementará
    cuando exista modelo.py (Etapa 3) — por ahora solo el fallback de
    píxeles está disponible.

    Devuelve: lista de n_clases tensores (uno por clase), o None en el
    índice de cualquier clase que quede sin candidatos. Si alguna clase
    queda vacía, se emite un aviso explícito listándolas.
    """
    imagenes_por_clase = {i: [] for i in range(n_clases)}
    clases_llenas = set()

    for idx in range(len(dataset_test)):
        img, etiqueta = dataset_test[idx]
        etiqueta = int(etiqueta)
        if etiqueta < n_clases and len(imagenes_por_clase[etiqueta]) < n_por_clase:
            imagenes_por_clase[etiqueta].append(img)
            if len(imagenes_por_clase[etiqueta]) == n_por_clase:
                clases_llenas.add(etiqueta)
                if len(clases_llenas) == n_clases:
                    break

    carrete = []
    clases_vacias = []
    for clase in range(n_clases):
        imgs = imagenes_por_clase[clase]
        if not imgs:
            carrete.append(None)
            clases_vacias.append(clase)
            continue
        stack = torch.stack(imgs)  # (N, C, H, W)
        centroide = stack.mean(dim=0, keepdim=True)
        distancias = ((stack - centroide) ** 2).flatten(1).sum(dim=1)
        idx_mas_cercano = int(distancias.argmin())
        carrete.append(stack[idx_mas_cercano])

    if clases_vacias:
        print(f"AVISO — generar_carrete: sin candidatos para las clases "
              f"{clases_vacias} (dataset agotado antes de completar el cupo).")

    return carrete


# ── Desnormalización (§4.1.b) ───────────────────────────────────────────────

def desnormalizar(tensor, mu, sigma):
    """Deshace T.Normalize: devuelve tensor * sigma + mu, por canal.

    Papel en §4.1.b: el carrete guarda los tensores tal como salen del
    dataset, es decir YA normalizados (obtener_dataset los construye con
    T.Normalize, líneas 116-119), así que sus valores no están en [0,1] y
    tienen negativos. El fondo del PNG de inspección de heatmaps necesita
    los píxeles crudos; esta función es la vuelta atrás.

    Acepta tensores (C,H,W) y (1,C,H,W), y devuelve la misma forma que
    recibió. `mu` y `sigma` son secuencias de longitud C — tuplas de float
    tal como las devuelve obtener_dataset, no tensores. El tensor de escalas
    se construye aquí con el dtype y el device del tensor de entrada, para
    no promover a float64 ni cruzar CPU/GPU de forma silenciosa.

    El broadcasting es POR CANAL, con reshape explícito a (C,1,1) o
    (1,C,1,1). Un escalar aplicado a los tres canales de SVHN produce una
    imagen plausible con la normalización equivocada — el fallo silencioso
    que esta función existe para no cometer.

    NO recorta a [0,1] deliberadamente. Un clamp enmascararía exactamente el
    fallo que esta función puede introducir: con un mu/sigma equivocado el
    resultado se sale del rango, y esa salida es la señal de que algo está
    mal. Recortar, si hace falta para escribir un PNG, es responsabilidad
    del escritor de PNG, que sabe que su destino son enteros de 8 bits.

    La firma difiere de la que anticipaba la nota diferida de PROGRESO
    (`desnormalizar(tensor, dataset_nombre)`): recibe los valores en vez del
    nombre del dataset, para quedarse pura — sin tocar config, sin conocer
    nombres de datasets y sin depender del caché de normalización. Quien
    llama ya tiene los valores en `motor.mu`/`motor.sigma` (app.py).
    """
    if tensor.dim() == 3:
        canales, forma = tensor.shape[0], (-1, 1, 1)
    elif tensor.dim() == 4:
        if tensor.shape[0] != 1:
            raise RuntimeError(
                f"desnormalizar: se esperaba batch=1 en un tensor 4D, "
                f"recibido {tensor.shape[0]}."
            )
        canales, forma = tensor.shape[1], (1, -1, 1, 1)
    else:
        raise RuntimeError(
            f"desnormalizar: tensor debe ser (C,H,W) o (1,C,H,W), forma "
            f"recibida {tuple(tensor.shape)}."
        )

    # Guarda explícita, no assert: los assert desaparecen con `python -O` y
    # esta existe justo contra un fallo silencioso (misma razón que D36).
    # Con C=3 y mu de longitud 1, el reshape a (1,1,1) broadcastea sin error
    # y devuelve una imagen plausible con la normalización equivocada.
    if len(mu) != canales or len(sigma) != canales:
        raise RuntimeError(
            f"desnormalizar: el tensor tiene {canales} canal(es) pero "
            f"len(mu)={len(mu)} y len(sigma)={len(sigma)} — deben coincidir "
            f"con el número de canales, uno por canal."
        )

    t_mu = torch.as_tensor(mu, dtype=tensor.dtype,
                           device=tensor.device).reshape(forma)
    t_sigma = torch.as_tensor(sigma, dtype=tensor.dtype,
                              device=tensor.device).reshape(forma)
    return tensor * t_sigma + t_mu


# ── Información de datasets (para barra global / notificación §2.4) ────────

def info_dataset(dataset_train, dataset_test) -> str:
    return f"{len(dataset_train)} train, {len(dataset_test)} test"


# ── Loaders para entrenamiento (§3.3) ───────────────────────────────────────

def preparar_loaders(nombre: str, semilla: int,
                     batch_size: int = config.BATCH_SIZE_DEFECTO,
                     necesita_aug: bool = False,
                     dispositivo: str = "cpu",
                     n_train: int | None = None):
    """Devuelve (loader_train, loader_train_aug, loader_test).

    loader_train_aug es None si necesita_aug=False — los módulos Kernel,
    Filtros, Profundidad y Pooling nunca necesitan aug, por lo que no se
    construye el dataset aumentado innecesariamente. Solo el módulo Variantes
    pasa necesita_aug=True. El loader_test se comparte (el test nunca se
    augmenta, §2.5).

    dispositivo determina los workers del DataLoader vía
    config.num_workers_recomendado (§3.6/B02): 4 en GPU, 0 en CPU.

    n_train recorta el train a sus primeros N ejemplos; None toma
    config.N_TRAIN_DEFECTO. Se usan los primeros índices porque el orden del
    dataset ya es fijo y el barajado lo hace el DataLoader con su generador
    sembrado, de modo que la reproducibilidad verificada en §2.2 se mantiene.
    El test NUNCA se recorta (config.N_TEST_DEFECTO = None): es el instrumento
    de medición del enjambre.
    """
    dataset_train, dataset_test, mu, sigma = obtener_dataset(nombre)

    if n_train is None:
        n_train = config.N_TRAIN_DEFECTO
    if n_train is not None and n_train < len(dataset_train):
        dataset_train = Subset(dataset_train, range(n_train))

    workers = config.num_workers_recomendado(dispositivo)
    loader_train, loader_test = crear_dataloaders(
        dataset_train, dataset_test, batch_size, semilla, num_workers=workers)

    loader_train_aug = None
    if necesita_aug:
        # Solo el train se augmenta; el test conserva la normalización base.
        transform_aug = T.Compose([
            T.RandomAffine(degrees=15, translate=(0.1, 0.1)),
            T.ToTensor(),
            T.Normalize(mean=mu, std=sigma),
        ])
        dataset_train_aug, _ = _cargar_torchvision(nombre, transform_aug)
        if n_train is not None and n_train < len(dataset_train_aug):
            dataset_train_aug = Subset(dataset_train_aug, range(n_train))
        # [0] = loader_train; se descarta el [1] (loader_test redundante).
        loader_train_aug = crear_dataloaders(
            dataset_train_aug, dataset_test, batch_size, semilla,
            num_workers=workers)[0]

    return loader_train, loader_train_aug, loader_test
