"""
datos.py — TalleCNN
Motor de datos: descarga/caché de los cuatro datasets, normalización
(hardcodeada para MNIST/Fashion-MNIST, calculada y cacheada para
EMNIST-Letters/SVHN), y creación de DataLoaders reproducibles.
Sin lógica de modelos ni de UI — solo datos.
"""

import functools
import importlib.util
import json

import numpy as np
import torch
import torchvision
import torchvision.transforms as T
from PIL import Image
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
    ya_en_cache = en_disco(nombre)       # D189 — ver en_disco

    if not ya_en_cache and notificar_descarga is not None:
        notificar_descarga(f"Descargando {nombre}...")    # I17

    train_raw, test_raw = _cargar_torchvision(nombre, transform_base)

    norm = obtener_normalizacion(nombre, train_raw, n_canales)
    mu, sigma = norm["mu"], norm["sigma"]

    transform_norm = T.Compose([
        T.ToTensor(),
        T.Normalize(mean=mu, std=sigma),
    ])

    dataset_train, dataset_test = _cargar_torchvision(nombre, transform_norm)
    return dataset_train, dataset_test, mu, sigma


def paquete_que_falta(nombre: str):
    """D189 — El primer módulo de config.PAQUETES_POR_DATASET[nombre] que no se
    encuentra, o None si están todos. Solo los BUSCA, con find_spec y sin
    importarlos, así que no tarda: la llama el callback del desplegable
    (app.pedir_dataset) sin congelar el fotograma.

    RuntimeError y no assert si el nombre no está en la tabla: un conjunto sin
    entrada pasaría por "no le falta nada" sin que nadie lo hubiera decidido."""
    if nombre not in config.PAQUETES_POR_DATASET:
        raise RuntimeError(
            f"paquete_que_falta: {nombre!r} no está en PAQUETES_POR_DATASET. "
            f"Conocidos: {sorted(config.PAQUETES_POR_DATASET)}.")
    for modulo in config.PAQUETES_POR_DATASET[nombre]:
        if importlib.util.find_spec(modulo) is None:
            return modulo
    return None


def avisar_paquete_que_falta(nombre: str, paquete: str):
    """D189 — Escribe en la consola que al conjunto `nombre` le falta
    `paquete` y el comando que lo instala. Es la ÚNICA que lo escribe: la usan
    el resumen del arranque (main._elegir_dataset_inicial) y el desplegable
    (app.pedir_dataset), y con una sola función los dos sitios no pueden decir
    cosas distintas."""
    print(config.TEXTO_CONSOLA_FALTA_PAQUETE_DATASET.format(
        nombre=nombre, paquete=paquete,
        comando=config.COMANDO_ACTUALIZAR_ENTORNO))


def en_disco(nombre: str) -> bool:
    """D189 — True si están en disco todos los archivos que torchvision
    necesita para construir el conjunto sin descargar nada
    (config.ARCHIVOS_POR_DATASET). Solo mira que existan: no los abre, no
    calcula el md5 de SVHN y no toca la red, así que no tarda.

    DECIDE TAMBIÉN EL AVISO DE DESCARGA de obtener_dataset, que antes decidía
    _dataset_en_cache. Aquella mira la carpeta, o en SVHN solo el .mat de
    entrenamiento, así que con solo ese archivo en disco SVHN descargaba el de
    prueba sin avisar. _dataset_en_cache se queda solo porque la usan los
    arneses de experimentos/.

    RuntimeError y no assert si el nombre no está en la tabla, por lo mismo que
    paquete_que_falta."""
    if nombre not in config.ARCHIVOS_POR_DATASET:
        raise RuntimeError(
            f"en_disco: {nombre!r} no está en ARCHIVOS_POR_DATASET. "
            f"Conocidos: {sorted(config.ARCHIVOS_POR_DATASET)}.")
    return all((config.RUTA_DATOS / archivo).is_file()
               for archivo in config.ARCHIVOS_POR_DATASET[nombre])


def disponibilidad(nombre: str):
    """D189 — En qué situación está un conjunto de datos, sin construirlo y
    sin tocar la red. Devuelve una pareja (estado, paquete):
    - ("no_disponible", paquete) si le falta un módulo (paquete_que_falta);
    - ("listo", None) si sus archivos están en disco (en_disco);
    - ("descargable", None) si no lo están, y obtener_dataset lo descargaría.

    LOS PAQUETES VAN PRIMERO: un conjunto al que le falta un módulo no se
    puede usar, esté o no en disco.

    NO CONSTRUYE EL CONJUNTO. Construirlo en SVHN, con scipy instalado, calcula
    el md5 del .mat y lo carga entero, y eso caería en el arranque, que es
    donde main.py llama a esta función."""
    paquete = paquete_que_falta(nombre)
    if paquete is not None:
        return "no_disponible", paquete
    if en_disco(nombre):
        return "listo", None
    return "descargable", None


def _dataset_en_cache(nombre: str) -> bool:
    """Heurística simple: True si la carpeta de caché de torchvision para
    ese dataset ya existe y no está vacía.

    D189 — LA APLICACIÓN YA NO LA USA: el aviso de descarga de obtener_dataset
    lo decide en_disco. Se queda porque la usan los arneses de experimentos/."""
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


def _trasponer_emnist(img):
    """I35, D184 — EMNIST guarda cada imagen TRASPUESTA respecto a MNIST, y
    torchvision la entrega tal cual: sin esto, las letras del carrete, de las
    celdas y de la galería salen giradas 90° y en espejo. Recibe la imagen PIL
    que construye torchvision.datasets.EMNIST y la devuelve traspuesta.

    SE TRASPONE AL CARGAR Y NO AL DIBUJAR. Va la primera en el transform de
    la rama de EMNIST-Letters de _cargar_torchvision, antes de cualquier otra
    transformación —también antes del aumento—, así que el entrenamiento, el
    carrete, los mapas y la galería ven la misma letra derecha con un cambio en
    un solo sitio. Trasponer al dibujar obligaría a acordarse en cada sitio
    que pinta, y un Grad-CAM calculado sobre la imagen traspuesta tendría que
    trasponerse igual que su fondo.

    norm_cache.json SIGUE VALIENDO: trasponer permuta los píxeles de cada
    imagen sin cambiar sus valores, así que la media y la sigma por canal son
    las mismas.

    Función de módulo y no lambda, igual que _target_emnist: los cargadores
    usan procesos forkserver (D171) y el transform viaja serializado.
    """
    return img.transpose(Image.Transpose.TRANSPOSE)


def nombres_clase(nombre: str) -> list:
    """Devuelve los nombres de clase del dataset, en orden de índice, tras
    comprobar que son tantos como clases declara la tabla de arquitectura.

    ÚNICA PUERTA a config.NOMBRES_CLASE_POR_DATASET. Nadie más la lee, y por
    eso la comprobación no se duplica en ningún sitio: duplicarla crearía dos
    guardas que se desincronizan, y la que no se ejecute dará una falsa
    sensación de cobertura.

    La comprobación existe porque el fallo que previene es MUDO. Una lista con
    un nombre de menos no revienta al cargar: revienta —o peor, no revienta— el
    día que una predicción caiga en el último índice, y para entonces el
    rótulo lleva semanas siendo el equivocado en todos los índices posteriores
    al hueco. Cuadrar los dos números al cargar el dataset lo convierte en un
    fallo ruidoso y temprano.

    ⚠️ LA GUARDA ES DE CARDINALIDAD, NO DE CONTENIDO. Comprueba CUÁNTOS
    nombres hay, no CUÁLES: cambiar "Bolso" por "Mochila" pasa esta función sin
    una queja. Lo que protege el contenido es que las listas sean literales y
    lleven anotada su procedencia (config.py), más la tabla de la §7.4 de la
    especificación — no esta función. Está dicho aquí porque una guarda cuyo
    alcance se malinterpreta es peor que no tenerla: invita a confiar en ella
    para algo que no hace.

    RuntimeError y nunca assert: `python -O` borra los assert, y esta guarda
    existe justo contra un fallo silencioso (misma razón que D36 y que las
    guardas de visual.calcular_rejilla).
    """
    if nombre not in config.NOMBRES_CLASE_POR_DATASET:
        raise RuntimeError(
            f"nombres_clase: dataset '{nombre}' no está en "
            f"NOMBRES_CLASE_POR_DATASET. Conocidos: "
            f"{sorted(config.NOMBRES_CLASE_POR_DATASET)}.")
    if nombre not in config.ARQUITECTURA_BASE_POR_DATASET:
        raise RuntimeError(
            f"nombres_clase: dataset '{nombre}' tiene nombres de clase pero no "
            f"entrada en ARQUITECTURA_BASE_POR_DATASET, así que no hay contra "
            f"qué comprobar su largo. Conocidos: "
            f"{sorted(config.ARQUITECTURA_BASE_POR_DATASET)}.")

    nombres = config.NOMBRES_CLASE_POR_DATASET[nombre]
    esperadas = config.ARQUITECTURA_BASE_POR_DATASET[nombre]["n_clases"]
    if len(nombres) != esperadas:
        raise RuntimeError(
            f"nombres_clase: '{nombre}' declara {len(nombres)} nombres de "
            f"clase y ARQUITECTURA_BASE_POR_DATASET declara n_clases="
            f"{esperadas}. Las dos tablas de config.py están desalineadas: el "
            f"índice de una predicción no tendría rótulo, o lo tendría "
            f"equivocado, sin que nada más lo delate.")
    return nombres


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
        # D184 — la trasposición va delante de todo (ver _trasponer_emnist).
        transform = T.Compose([T.Lambda(_trasponer_emnist), transform])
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


def _opciones_procesos(num_workers: int) -> dict:
    """D171 — Las opciones de multiproceso que llevan TODOS los cargadores de
    entrenamiento y prueba, o un diccionario vacío si no hay procesos de carga.

    VACÍO CON num_workers=0 Y NO "los mismos valores apagados", porque torch no
    admite ninguna de las dos opciones sin procesos y lanza ValueError:
    `persistent_workers option needs num_workers > 0`
    (torch/utils/data/dataloader.py, DataLoader.__init__) y
    `multiprocessing_context can only be used with multi-process loading
    (num_workers > 0)` (el setter de la propiedad multiprocessing_context, en
    el mismo archivo). En CPU num_workers_recomendado da 0, así que ese es el
    camino normal y no un caso raro.

    persistent_workers=True es la otra mitad de D171: sin él, los procesos se
    crean y se destruyen en CADA recorrido —dos por modelo y época— y el
    arranque por serialización de forkserver se pagaría entero cada vez. Con él
    se pagan una vez por sesión, y quien los cierra es cerrar_cargador."""
    if num_workers <= 0:
        return {}
    return {"persistent_workers": True,
            "multiprocessing_context": config.CONTEXTO_PROCESOS_CARGA}


def crear_dataloaders(dataset_train, dataset_test, batch_size: int,
                       semilla: int, num_workers: int = 0):
    """Devuelve (loader_train, loader_test) reproducibles: la misma
    semilla produce el mismo orden de batches en dos ejecuciones."""
    generador = torch.Generator()
    generador.manual_seed(semilla)

    # D171 — functools.partial y NO una función anidada. Con forkserver el
    # worker_init_fn viaja SERIALIZADO a cada proceso, y una función definida
    # dentro de otra no se puede serializar: `AttributeError: Can't pickle
    # local object`, comprobado con pickle.dumps sobre las dos formas. La de
    # arriba servía mientras el contexto era fork, que no serializa nada
    # porque copia la memoria del padre.
    init_fn = (functools.partial(_worker_init_fn, semilla_base=semilla)
               if num_workers > 0 else None)
    opciones = _opciones_procesos(num_workers)

    loader_train = DataLoader(
        dataset_train, batch_size=batch_size, shuffle=True,
        generator=generador, num_workers=num_workers,
        worker_init_fn=init_fn,
        **opciones,
    )
    loader_test = DataLoader(
        dataset_test, batch_size=batch_size, shuffle=False,
        num_workers=num_workers,
        **opciones,
    )
    return loader_train, loader_test


def calentar_cargador(loader) -> bool:
    """D172 — Paga POR ADELANTADO el arranque de los procesos de carga:
    construye el iterador y le pide el primer lote. Devuelve True si había algo
    que calentar.

    POR QUÉ, y qué se compra. Con forkserver la primera creación de los
    procesos cuesta unos 3 s por cargador: el proceso servidor arranca, el
    conjunto de datos viaja serializado y cada proceso lo reconstruye. Esos
    segundos se los comía ENTEROS el primer modelo de la primera época —el
    arnés los cronometró en el tramo de esperar el primer lote, 2.57 s en el
    cargador de entrenamiento y 2.70 s en el de prueba—, y la tarjeta
    "tiempo/época" de Panel 4 se los cargaba a ese modelo como si fueran suyos,
    que es exactamente la lectura falsa que I19 produce. Además, el hilo de
    entrenamiento es sordo a la parada mientras eso ocurre (I12), así que ese
    costo también era una ventana de casi tres segundos sin atender al botón de
    Detener.

    Calentar en el arranque no ahorra ni un segundo: los mueve a donde la
    aplicación ya está bloqueada construyendo el dataset y el carrete, y donde
    nadie está midiendo nada ni esperando que un botón responda.

    ⚠️ CONSUME UNA PERMUTACIÓN DEL GENERADOR, y por tanto DESPLAZA EL BARAJADO.
    Crear un iterador toma números del generador del cargador para barajar y
    para sembrar los procesos (_BaseDataLoaderIter.__init__ en
    torch/utils/data/dataloader.py), así que el orden de lotes que ve la
    primera época es el que habría visto la segunda. La reproducibilidad de
    §2.2 se mantiene entera —la misma semilla sigue dando la misma secuencia—,
    pero los números de una corrida calentada NO coinciden con los de una sin
    calentar.

    No agota el recorrido a propósito: basta el primer lote para que los
    procesos existan. Lo que quede pendiente lo drena el _reset del recorrido
    siguiente, que es el mismo camino que ya recorre una época abortada."""
    if loader is None:
        return False
    if getattr(loader, "num_workers", 0) <= 0:
        return False
    # Ya calentado: un cargador persistente con iterador vivo no tiene procesos
    # que crear, y volver a entrar aquí solo gastaría otra permutación.
    if getattr(loader, "_iterator", None) is not None:
        return False
    next(iter(loader), None)
    return True


def cerrar_cargador(loader) -> int:
    """D171 — Mata los procesos de carga de un cargador persistente y devuelve
    cuántos había. Acepta None y cargadores sin procesos: devuelve 0 sin hacer
    nada, para que quien llama no tenga que preguntar.

    HAY QUE LLAMARLA EN CADA SUSTITUCIÓN Y AL CERRAR. Con persistent_workers
    los procesos viven mientras viva el cargador, así que un cargador que se
    reemplaza sin cerrar deja ocho procesos esperando trabajo que no llegará.

    ⚠️ USA API PRIVADA DE TORCH, y no hay otra: la única función que mata esos
    procesos es `_MultiProcessingDataLoaderIter._shutdown_workers`
    (torch/utils/data/dataloader.py), y el único sitio donde torch la llama
    solo es el `__del__` de ese iterador. La alternativa sin API privada sería
    soltar toda referencia al cargador y confiar en que el recolector llegue a
    tiempo, que no es algo que se pueda comprobar ni ordenar. Se prefiere una
    llamada explícita y una guarda que avise si una versión futura de torch
    cambia el nombre, a un cierre que ocurre cuando ocurre.

    La guarda usa RuntimeError y no assert: con `python -O` los assert
    desaparecen y el fallo sería justamente el silencioso —procesos que se
    acumulan sin que nada lo diga."""
    if loader is None:
        return 0
    iterador = getattr(loader, "_iterator", None)
    if iterador is None:
        return 0
    if not hasattr(iterador, "_shutdown_workers"):
        raise RuntimeError(
            "cerrar_cargador: el iterador del DataLoader no tiene "
            "_shutdown_workers. D171 depende de esa función privada de torch "
            f"(versión instalada: {torch.__version__}); si cambió de nombre, "
            "hay que buscar la nueva antes de seguir usando "
            "persistent_workers, o los procesos de carga se acumularán sin "
            "que nada lo avise.")
    n = len(getattr(iterador, "_workers", ()))
    iterador._shutdown_workers()
    loader._iterator = None
    return n


# ── Subconjunto fijo de medición de accuracy_train (§10.1, D167) ────────────

def indices_medicion(n_dataset: int, tamano: int, semilla: int) -> tuple:
    """D167 — PURA: los índices del subconjunto sobre el que se mide
    accuracy_train. No toca el dataset, ni torch, ni disco — solo tres enteros
    entran y una tupla de enteros sale, para que un arnés de consola pueda
    ejercitarla sin GPU y sin haber descargado nada
    (experimentos/verificar_56_medicion.py).

    DETERMINISTA POR CONSTRUCCIÓN: la misma semilla da siempre los mismos
    índices, y dos semillas distintas dan índices distintos. Es lo único que
    este subconjunto tiene que garantizar, y lo que lo hace comparable de una
    época a la siguiente: si se resembrara en cada llamada, "gap acc" se
    movería por QUÉ imágenes tocaron y no por lo que aprendió el modelo, y el
    número seguiría pareciendo razonable. Ese es el fallo que se verifica.

    Se usa np.random.default_rng y no el np.random global: el generador global
    lo tocan _worker_init_fn y cualquier otra cosa del proceso, así que
    "determinista" dependería de quién haya llamado antes. Un Generator propio
    no depende de nadie.

    Los índices se devuelven ORDENADOS. No hace falta para la accuracy —una
    suma no depende del orden—, pero un Subset con índices ordenados recorre el
    dataset hacia delante, que es más amable con la caché de disco, y además
    hace que dos listados del mismo subconjunto se puedan comparar a ojo.

    Si el subconjunto pedido es mayor que el dataset se devuelve el dataset
    entero, sin avisar: es lo razonable con un train recortado a menos de
    TAMANO_MEDICION_ACC_TRAIN, y medir sobre todo lo que hay no es un error.

    Guardas con RuntimeError y nunca assert (los assert desaparecen con
    `python -O`, misma razón que D36): un tamaño de cero devolvería una tupla
    vacía y la accuracy se calcularía como 0/0 muy lejos de aquí.
    """
    if not isinstance(n_dataset, int) or n_dataset < 1:
        raise RuntimeError(
            f"indices_medicion: el dataset tiene que tener al menos un "
            f"ejemplo, y llegó n_dataset={n_dataset!r}.")
    if not isinstance(tamano, int) or tamano < 1:
        raise RuntimeError(
            f"indices_medicion: el subconjunto de medición tiene que tener al "
            f"menos un ejemplo, y llegó tamano={tamano!r}. Con cero, la "
            f"accuracy saldría de dividir 0 entre 0 en enjambre.paso_modelo.")
    k = min(tamano, n_dataset)
    generador = np.random.default_rng(semilla)
    elegidos = generador.choice(n_dataset, size=k, replace=False)
    return tuple(int(i) for i in np.sort(elegidos))


def crear_lotes_medicion(dataset_train, batch_size: int, semilla: int,
                         tamano: int | None = None) -> tuple:
    """D167 — Los lotes YA CONSTRUIDOS del subconjunto fijo con el que se mide
    accuracy_train al cerrar cada época: una tupla de parejas
    (imágenes, etiquetas) en CPU, listas para recorrer. UNA POR ENJAMBRE,
    compartida por todos sus modelos: es lo que hace que "gap acc" compare lo
    mismo entre el kernel 1x1 y el kernel 5x7, que es la razón de ser de la
    suite entera. Un subconjunto por modelo mediría a cada uno sobre imágenes
    distintas y las diferencias entre ellos dejarían de significar nada.

    RECIBE EL DATASET YA RECORTADO, el mismo objeto que hay debajo de
    loader_train, y no el nombre del conjunto de datos. Así el subconjunto sale
    POR CONSTRUCCIÓN de dentro de lo que los modelos entrenan —que es lo que
    D167 pide— en vez de salir de una segunda aritmética de recorte que habría
    que mantener igual a la de preparar_loaders. Dos fórmulas que hoy dan lo
    mismo son la forma en que una se queda atrás cuando la otra cambia.

    NO SE CONSTRUYE DESDE EL DATASET AUMENTADO, y con los modelos de Variantes
    tampoco. El aumento es aleatorio en cada __getitem__, así que medir sobre él
    metería ruido de la transformación en un número que existe para hablar del
    modelo; y accuracy_test se mide sin aumento, así que un gap contra una
    accuracy_train aumentada restaría dos cosas que no son comparables. Las
    imágenes de debajo son las mismas —los dos datasets recortan el mismo
    range(n_train) del mismo conjunto—, así que el subconjunto sigue estando
    dentro de lo que el modelo aumentado entrena.

    ⚠️ DEVUELVE LOS TENSORES HECHOS Y NO UN DataLoader, al revés que los otros
    tres cargadores, y es por lo que costaba reconstruirlos.

    QUÉ SE RECORRE Y CUÁNTAS VECES. Esto se recorre UNA VEZ POR MODELO Y POR
    ÉPOCA: con los cuatro modelos de Kernel son cuatro recorridos por época,
    frente a UNO por época de cada uno de los otros cargadores desde el punto de
    vista de cada modelo. Y cada recorrido reconstruía los MISMOS 2000
    tensores: descodificar el PNG, ToTensor y Normalize, 8000 veces por época
    con cuatro modelos, para obtener siempre exactamente los mismos números. La
    transformación del train sin aumento no tiene ninguna aleatoriedad, así que
    hacerlos una vez y guardarlos es EXACTAMENTE equivalente. Comprobado: los
    tensores de dos recorridos coinciden bit a bit (torch.equal).

    LO QUE CUESTA, MEDIDO en GPU con los cuatro modelos de Kernel sobre
    Fashion-MNIST: reconstruirlos, 0.3025 s por recorrido; recorrer los ya
    hechos, 0.0019 s. Ciento sesenta veces menos, por 6.3 MB de memoria en
    Fashion-MNIST y unos 24.6 MB en SVHN, que es el más grande. Sobre una época
    de unos 1.45 s eso baja el precio de la medición del 21 % al 1.0 %.

    ⚠️ LOS OTROS TRES CARGADORES NO SE TOCAN, y no es olvido: entrenamiento y
    prueba recorren 10000 imágenes cada uno, ahí los procesos de carga sí
    compensan (§3.5 H1, x2.48 en GPU) y materializarlos costaría memoria de
    verdad. Lo que esos dos sí arrastran es I19, que esta función NO cura: los
    tiempos por época de Panel 4 le cargan al primer modelo de la lista un
    costo que no es suyo. Ver la entrada de I19 en PROGRESO.md.

    El DataLoader de esta función es de un solo uso, con num_workers=0: es una
    pasada en el arranque y repartir 32 lotes entre cuatro procesos no tendría
    sentido. shuffle=False porque una accuracy es una suma y no depende del
    orden, así que barajar solo añadiría una aleatoriedad que después habría que
    justificar que no importa.

    Los tensores se quedan en CPU y quien mide los mueve al dispositivo lote a
    lote, igual que hacía con el cargador: dejarlos en la tarjeta ahorraría unos
    milisegundos por época y le quitaría memoria a los snapshots del enjambre,
    que es lo que de verdad la necesita (D22).
    """
    if tamano is None:
        tamano = config.TAMANO_MEDICION_ACC_TRAIN
    indices = indices_medicion(len(dataset_train), tamano, semilla)
    cargador = DataLoader(Subset(dataset_train, list(indices)),
                          batch_size=batch_size, shuffle=False, num_workers=0)
    return tuple((imagenes, etiquetas) for imagenes, etiquetas in cargador)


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


def tensor_a_fondo(tensor, mu, sigma) -> np.ndarray:
    """Convierte un tensor del carrete en el FONDO de una celda: deshace la
    normalización, recorta a [0,1] y devuelve el array de numpy con la forma
    que espera `visual.componer_celda` — (H,W) para un canal, (H,W,3) para
    tres. Float32, contiguo, desprendido del grafo y en CPU.

    D72 — esta función existe para que la rama de TRES CANALES sea
    verificable sin un dataset. Nació dentro del andamio de §4.3.a
    (`app._andamio_celda_43a`, apartado (f) — ese andamio fue RETIRADO en
    §4.3.b, commit `f5f7f49`, así que la función ya no existe), donde solo
    podía ejercitarse arrancando la aplicación entera, y allí solo llegó a
    correrse con Fashion-MNIST, de un canal: la rama de tres quedó escrita y
    nunca ejecutada (I15). Sacada aquí como función pura, un tensor sintético de
    (3,H,W) la recorre en milisegundos y sin descargar nada.

    EL RECORTE SE HACE AQUÍ Y NO EN `desnormalizar`. Aquella función no
    recorta a propósito: un clamp enmascararía exactamente el fallo que ella
    puede introducir —con un mu/sigma equivocado el resultado se sale del
    rango, y esa salida ES la señal de que algo está mal—. Recortar es
    responsabilidad de quien escribe a una textura, y eso es esta función,
    que sí sabe que su destino son valores en [0,1].

    LA GUARDA, Y QUÉ FALLO MUDO PREVIENE. Un número de canales que no sea 1 ni
    3 no tiene representación en una textura RGBA, y el modo de fallo no es
    una excepción sino una imagen plausible. `visual.componer_celda` comprueba
    únicamente el plano ESPACIAL (`imagen.shape[:2] != cam.shape`), así que un
    (H,W,4) PASARÍA esa guarda: se compondría contra un base de cuatro
    canales y saldría difusión silenciosa entre canales, o una imagen creíble
    con los canales mal repartidos — nunca un error. Por eso la guarda vive
    aquí, donde todavía se conoce el número de canales, y por eso lanza
    RuntimeError y no un assert: los assert desaparecen con `python -O`, misma
    razón que D36 y que la guarda de longitud de `desnormalizar`.

    ESTA GUARDA ES LA QUE AL ANDAMIO LE FALTABA, y la diferencia era
    deliberada. El apartado (f) de `_andamio_celda_43a` usaba un `if
    tensor.shape[0] == 1: ... else: permute(1,2,0)`, de modo que CUALQUIER
    número de canales distinto de 1 caía en el `else` y se transponía sin
    protestar. Sustituir ese `else` por un `elif canales == 3` más un fallo
    ruidoso fue un cambio de comportamiento, y va a favor: convierte un
    (H,W,2) o un (H,W,4) silenciosos en un error que nombra la forma
    recibida.

    Acepta (C,H,W) y (1,C,H,W), igual que `desnormalizar` — que es quien
    valida la dimensión y la longitud de mu/sigma, y a quien se delega esa
    parte para no duplicar sus guardas aquí. El batch se descarta DESPUÉS de
    llamarla: leer el número de canales de `shape[0]` sobre un tensor 4D daría
    1 en un tensor de tres canales, pasaría la guarda y devolvería un array
    con la forma equivocada, que es justo la clase de fallo que este bloque
    entero existe para no cometer.
    """
    crudo = desnormalizar(tensor, mu, sigma)

    # desnormalizar ya garantizó batch == 1 en el caso 4D; aquí solo se retira
    # esa dimensión para que shape[0] sea de verdad el número de canales.
    if crudo.dim() == 4:
        crudo = crudo[0]

    crudo = crudo.clamp(0.0, 1.0)

    canales = crudo.shape[0]
    if canales == 1:
        fondo = crudo.squeeze(0)
    elif canales == 3:
        fondo = crudo.permute(1, 2, 0)
    else:
        raise RuntimeError(
            f"tensor_a_fondo: {canales} canales — solo 1 (escala de grises) o "
            f"3 (RGB) tienen representación en una textura RGBA. Forma "
            f"recibida: {tuple(tensor.shape)}. No se recorta ni se adapta a "
            f"la brava: componer_celda solo compara el plano espacial, así "
            f"que un (H,W,{canales}) pasaría su guarda y se compondría sin "
            f"error, dando una imagen plausible con los canales mal "
            f"repartidos.")

    salida = fondo.detach().cpu().contiguous().numpy()
    return salida.astype(np.float32, copy=False)


# ── Información de datasets (para barra global / notificación §2.4) ────────

def info_dataset(dataset_train, dataset_test) -> str:
    return f"{len(dataset_train)} train, {len(dataset_test)} test"


# ── Loaders para entrenamiento (§3.3) ───────────────────────────────────────

def crear_loader_aumentado(nombre: str, dataset_test, mu, sigma,
                           batch_size: int, semilla: int,
                           dispositivo: str = "cpu",
                           n_train: int | None = None):
    """Construye el DataLoader de entrenamiento CON aumento (§2.5) y lo
    devuelve. Solo el módulo Variantes lo necesita: es el único cuyos modelos
    llevan usar_aug.

    D121 — función propia y no un bloque dentro de preparar_loaders, porque
    hacen falta DOS momentos de construcción y así solo se cubría uno: el
    arranque en Variantes, que sigue pasando por preparar_loaders, y el cambio
    a Variantes con la aplicación ya en marcha, que llama aquí directamente.
    Mientras estuvo incrustada, arrancar en otro módulo y entrar a Variantes
    después dejaba el cargador en None para el resto de la sesión (I32).

    El test NO se augmenta (§2.5): dataset_test entra solo porque
    crear_dataloaders devuelve la pareja, y de ella se toma el [0].
    """
    if n_train is None:
        n_train = config.N_TRAIN_DEFECTO

    # Solo el train se augmenta; el test conserva la normalización base.
    transform_aug = T.Compose([
        T.RandomAffine(degrees=15, translate=(0.1, 0.1)),
        T.ToTensor(),
        T.Normalize(mean=mu, std=sigma),
    ])
    dataset_train_aug, _ = _cargar_torchvision(nombre, transform_aug)
    if n_train is not None and n_train < len(dataset_train_aug):
        dataset_train_aug = Subset(dataset_train_aug, range(n_train))

    workers = config.num_workers_recomendado(dispositivo)
    # [0] = loader_train; se descarta el [1] (loader_test redundante).
    return crear_dataloaders(dataset_train_aug, dataset_test, batch_size,
                             semilla, num_workers=workers)[0]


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
        # D121 — el cuerpo vive ahora en crear_loader_aumentado, porque el
        # cambio de módulo en caliente también tiene que poder construirlo.
        # Aquí no cambia nada: se sigue construyendo en el arranque y solo si
        # el módulo de arranque es Variantes.
        loader_train_aug = crear_loader_aumentado(
            nombre, dataset_test, mu, sigma, batch_size, semilla,
            dispositivo=dispositivo, n_train=n_train)

    return loader_train, loader_train_aug, loader_test
