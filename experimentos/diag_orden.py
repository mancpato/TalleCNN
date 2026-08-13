"""
diag_orden.py — experimento desechable, TalleCNN
Diagnóstico de SOLO LECTURA para B03: mide si los cuatro datasets vienen
ordenados por clase en test y train, y cuál sería el costo de un escaneo
incremental con early-stop para arreglar generar_carrete() y el recorte
de preparar_loaders(). No modifica ningún archivo del proyecto.
"""

import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import config
import datos

N_CLASES = {
    "Fashion-MNIST": 10,
    "MNIST": 10,
    "EMNIST-Letters": 26,
    "SVHN": 10,
}

N_TRAIN_DEFECTO = config.N_TRAIN_DEFECTO


def escanear_primera_aparicion(dataset, k_clases, limite=None):
    """Recorre dataset[i][1] en orden hasta ver las k_clases o agotar
    (o alcanzar `limite`). Devuelve (primera_aparicion: dict, n_leidos, tiempo_s)."""
    primera_aparicion = {}
    n = len(dataset) if limite is None else min(limite, len(dataset))
    t0 = time.perf_counter()
    leidos = 0
    for i in range(n):
        _, etiqueta = dataset[i]
        etiqueta = int(etiqueta)
        leidos += 1
        if etiqueta not in primera_aparicion:
            primera_aparicion[etiqueta] = i
            if len(primera_aparicion) == k_clases:
                break
    t1 = time.perf_counter()
    return primera_aparicion, leidos, (t1 - t0)


def contar_clases_en_rango(dataset, n):
    conteo = {}
    for i in range(min(n, len(dataset))):
        _, etiqueta = dataset[i]
        etiqueta = int(etiqueta)
        conteo[etiqueta] = conteo.get(etiqueta, 0) + 1
    return conteo


def chequeo_cruzado(nombre, dataset, n_muestras=20, semilla=42):
    rng = random.Random(semilla)
    n = len(dataset)
    indices = [rng.randrange(n) for _ in range(n_muestras)]

    atributo_crudo = None
    nombre_attr = None
    if hasattr(dataset, "targets"):
        atributo_crudo = dataset.targets
        nombre_attr = "targets"
    elif hasattr(dataset, "labels"):
        atributo_crudo = dataset.labels
        nombre_attr = "labels"

    filas = []
    for idx in indices:
        _, etiqueta_transformada = dataset[idx]
        etiqueta_transformada = int(etiqueta_transformada)
        if atributo_crudo is not None:
            crudo = atributo_crudo[idx]
            crudo = int(crudo)
            desfase = etiqueta_transformada - crudo
        else:
            crudo = None
            desfase = None
        filas.append((idx, etiqueta_transformada, crudo, desfase))
    return nombre_attr, filas


def diagnosticar(nombre):
    print(f"\n{'=' * 70}\n{nombre}\n{'=' * 70}")
    k = N_CLASES[nombre]

    dataset_train, dataset_test, mu, sigma = datos.obtener_dataset(nombre)

    # ── A) TEST ──────────────────────────────────────────────────────────
    n_test = len(dataset_test)
    primera_test, leidos_test, tiempo_test = escanear_primera_aparicion(
        dataset_test, k)
    ultima_clase_test = max(primera_test.items(), key=lambda kv: kv[1]) \
        if primera_test else None
    faltantes_test = [c for c in range(k) if c not in primera_test]

    conteo_500 = contar_clases_en_rango(dataset_test, 500)

    print(f"[A] TEST — N total = {n_test}, K esperadas = {k}, "
          f"K vistas = {len(primera_test)}")
    if ultima_clase_test:
        print(f"    Última clase en aparecer: clase {ultima_clase_test[0]} "
              f"en índice {ultima_clase_test[1]}")
    print(f"    Clases distintas en los primeros 500 índices: "
          f"{len(conteo_500)} -> {sorted(conteo_500.keys())}")
    print(f"    Lecturas hasta early-stop: {leidos_test}  "
          f"(tiempo de pared: {tiempo_test:.4f} s)")
    if faltantes_test:
        print(f"    FALTANTES tras agotar el test: {faltantes_test}")

    # ── B) TRAIN ─────────────────────────────────────────────────────────
    conteo_n_train = contar_clases_en_rango(dataset_train, N_TRAIN_DEFECTO)
    primera_train, leidos_train, tiempo_train = escanear_primera_aparicion(
        dataset_train, k)
    ultima_clase_train = max(primera_train.items(), key=lambda kv: kv[1]) \
        if primera_train else None
    faltantes_train = [c for c in range(k) if c not in primera_train]

    print(f"[B] TRAIN — primeros N_TRAIN_DEFECTO={N_TRAIN_DEFECTO}: "
          f"{len(conteo_n_train)} clases distintas de {k}")
    print(f"    Conteo por clase (primeros {N_TRAIN_DEFECTO}): "
          f"{dict(sorted(conteo_n_train.items()))}")
    print(f"    Escaneo completo (early-stop) — lecturas: {leidos_train}  "
          f"(tiempo de pared: {tiempo_train:.4f} s)")
    if ultima_clase_train:
        print(f"    Última clase en aparecer: clase {ultima_clase_train[0]} "
              f"en índice {ultima_clase_train[1]}")
    if faltantes_train:
        print(f"    FALTANTES tras agotar el train: {faltantes_train}")

    # ── C) Chequeo cruzado con atributo crudo ───────────────────────────
    nombre_attr, filas = chequeo_cruzado(nombre, dataset_test)
    print(f"[C] Chequeo cruzado test[i][1] vs dataset.{nombre_attr} "
          f"(20 índices, semilla=42):")
    if nombre_attr is None:
        print("    Este dataset no expone .targets ni .labels")
    else:
        desfases = set(f[3] for f in filas)
        coincide_todo = desfases == {0}
        print(f"    Desfase(s) observado(s): {sorted(desfases)}  "
              f"({'coincide siempre' if coincide_todo else 'HAY DESFASE'})")
        for idx, transf, crudo, desfase in filas:
            print(f"      idx={idx:>6}  dataset[i][1]={transf:>3}  "
                  f".{nombre_attr}[i]={crudo}  desfase={desfase}")

    return {
        "nombre": nombre,
        "n_test": n_test,
        "k": k,
        "k_vistas_test": len(primera_test),
        "ultimo_indice_test": ultima_clase_test[1] if ultima_clase_test else None,
        "clases_en_500": len(conteo_500),
        "tiempo_test_s": tiempo_test,
        "clases_en_n_train": len(conteo_n_train),
        "n_train_defecto": N_TRAIN_DEFECTO,
        "ultimo_indice_train": ultima_clase_train[1] if ultima_clase_train else None,
        "tiempo_train_s": tiempo_train,
        "leidos_train": leidos_train,
    }


def main():
    resultados = []
    for nombre in ["Fashion-MNIST", "MNIST", "EMNIST-Letters", "SVHN"]:
        resultados.append(diagnosticar(nombre))

    print(f"\n{'=' * 70}\nRESUMEN\n{'=' * 70}")
    encabezado = (f"{'dataset':<16}{'K':>4}{'clases@500':>12}"
                  f"{'ult_idx_test':>14}{'t_test_s':>10}"
                  f"{'clases@Ntrain':>15}{'ult_idx_train':>16}{'t_train_s':>12}")
    print(encabezado)
    for r in resultados:
        print(f"{r['nombre']:<16}{r['k']:>4}{r['clases_en_500']:>12}"
              f"{str(r['ultimo_indice_test']):>14}{r['tiempo_test_s']:>10.4f}"
              f"{r['clases_en_n_train']:>15}{str(r['ultimo_indice_train']):>16}"
              f"{r['tiempo_train_s']:>12.4f}")


if __name__ == "__main__":
    main()
