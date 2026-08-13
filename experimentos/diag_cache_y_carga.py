"""
diag_cache_y_carga.py — experimento desechable, TalleCNN
Diagnóstico de SOLO LECTURA, dos puntos sin relación con B03/I10:
  1. Posible falso negativo de _dataset_en_cache() para EMNIST-Letters.
  2. Trabajo posiblemente descartado en obtener_dataset() para datasets
     con normalización hardcodeada (MNIST/Fashion-MNIST).
No modifica ningún archivo del proyecto ni descarga ningún dataset.
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import config
import datos

DATASETS = ["EMNIST-Letters", "MNIST", "Fashion-MNIST", "SVHN"]


def punto1():
    print(f"{'=' * 70}\nPUNTO 1 — _dataset_en_cache()\n{'=' * 70}")

    carpetas = {
        "MNIST":          config.RUTA_DATOS / "MNIST",
        "Fashion-MNIST":  config.RUTA_DATOS / "FashionMNIST",
        "EMNIST-Letters": config.RUTA_DATOS / "EMNIST",
        "SVHN":           config.RUTA_DATOS,
    }

    print(f"\nÁrbol real bajo {config.RUTA_DATOS / 'EMNIST'} "
          f"(find -maxdepth 3):")
    carpeta_emnist = carpetas["EMNIST-Letters"]
    if not carpeta_emnist.exists():
        print("  NO DESCARGADO — deteniendo Punto 1 aquí, no se descarga nada.")
        return
    for p in sorted(carpeta_emnist.rglob("*")):
        try:
            profundidad = len(p.relative_to(carpeta_emnist).parts)
        except ValueError:
            continue
        if profundidad <= 3:
            print(f"  {p}")

    print(f"\nEvaluación a mano de _dataset_en_cache() en los 4 datasets:")
    for nombre in DATASETS:
        resultado = datos._dataset_en_cache(nombre)
        carpeta = carpetas[nombre]
        existe = carpeta.exists()
        if nombre == "SVHN":
            detalle = f"(RUTA_DATOS/train_32x32.mat existe: " \
                      f"{(config.RUTA_DATOS / 'train_32x32.mat').exists()})"
        else:
            hijos_top = list(carpeta.iterdir()) if existe else []
            detalle = f"(carpeta existe: {existe}, hijos de primer nivel: " \
                      f"{[h.name for h in hijos_top]})"
        print(f"  {nombre:<16} -> _dataset_en_cache = {resultado}  {detalle}")

    print(f"\nConfirmación/descarte del falso negativo en EMNIST-Letters "
          f"con doble llamada a obtener_dataset():")
    print("  Primera llamada:")
    datos.obtener_dataset(
        "EMNIST-Letters",
        notificar_descarga=lambda t: print(f"    NOTIFICADO: {t}"))
    print("  Segunda llamada:")
    datos.obtener_dataset(
        "EMNIST-Letters",
        notificar_descarga=lambda t: print(f"    NOTIFICADO: {t}"))


def punto2():
    print(f"\n{'=' * 70}\nPUNTO 2 — trabajo descartado en obtener_dataset()\n{'=' * 70}")

    print("\n[2.1] Lectura de código — datos.py, obtener_dataset() / "
          "obtener_normalizacion():")
    print("""
    def obtener_dataset(nombre, notificar_descarga=None):
        ...
        transform_base = T.ToTensor()
        ...
        train_raw, test_raw = _cargar_torchvision(nombre, transform_base)
        norm = obtener_normalizacion(nombre, train_raw, n_canales)
        mu, sigma = norm["mu"], norm["sigma"]
        transform_norm = T.Compose([T.ToTensor(), T.Normalize(mean=mu, std=sigma)])
        dataset_train, dataset_test = _cargar_torchvision(nombre, transform_norm)
        return dataset_train, dataset_test, mu, sigma

    def obtener_normalizacion(nombre, dataset_train, n_canales):
        if nombre in NORM_HARDCODED:
            return NORM_HARDCODED[nombre]        # <- dataset_train NO se toca aquí
        cache = _cargar_cache_norm()
        if nombre in cache:
            return cache[nombre]                  # <- dataset_train NO se toca aquí
        norm = _calcular_norm(dataset_train, n_canales)  # único uso real
        ...
    """)
    print("  test_raw: no aparece en ninguna expresión después de la asignación "
          "en obtener_dataset() — ni en la rama hardcoded ni en ninguna otra.")
    print("  train_raw: se pasa como argumento a obtener_normalizacion(), pero "
          "en la rama NORM_HARDCODED (MNIST, Fashion-MNIST) esa función retorna "
          "en la primera línea sin tocar el parámetro. En la rama de caché "
          "(EMNIST/SVHN con norm_cache.json ya poblado) tampoco se toca. Solo "
          "se usa de verdad en _calcular_norm(), que solo se alcanza si "
          "nombre NO está en NORM_HARDCODED y NO está en la caché de disco.")

    print("\n[2.2] Tiempo de pared de obtener_dataset() — 3 corridas cada uno "
          "(dataset ya en caché de descarga):")
    for nombre in ["MNIST", "Fashion-MNIST"]:
        tiempos = []
        for _ in range(3):
            t0 = time.perf_counter()
            datos.obtener_dataset(nombre)
            t1 = time.perf_counter()
            tiempos.append(t1 - t0)
        media = sum(tiempos) / len(tiempos)
        print(f"  {nombre:<16} corridas={['%.4f' % t for t in tiempos]}  "
              f"media={media:.4f} s")

    print("\n[2.3] Tiempo de pared de _cargar_torchvision(nombre, transform_base) "
          "aislado — 3 corridas cada uno:")
    import torchvision.transforms as T
    transform_base = T.ToTensor()
    for nombre in ["MNIST", "Fashion-MNIST"]:
        tiempos = []
        for _ in range(3):
            t0 = time.perf_counter()
            datos._cargar_torchvision(nombre, transform_base)
            t1 = time.perf_counter()
            tiempos.append(t1 - t0)
        media = sum(tiempos) / len(tiempos)
        print(f"  {nombre:<16} corridas={['%.4f' % t for t in tiempos]}  "
              f"media={media:.4f} s")


if __name__ == "__main__":
    punto1()
    punto2()
