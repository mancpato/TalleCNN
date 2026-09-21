"""
experimentos/medir_perdida_por_lote.py — TalleCNN
Medición DESECHABLE, no verificación: la pérdida de entrenamiento LOTE A LOTE
durante cinco épocas, para decidir si dentro de una época hay forma que
merezca la pena ver en Panel 2 o solo ruido de lote sobre una bajada suave.

Panel 2 dibuja un punto por época, y ese punto es la MEDIA SIN PESAR de los
157 lotes de la época (enjambre.paso_modelo: suma de pérdidas / n_lotes, así
que el último lote, de 16 imágenes, cuenta como uno de 64). En la época 1 la
pérdida cae de log(10) = 2.303 a cerca de 0.93: esa media se toma sobre una
ventana en la que lo medido se mueve muchísimo.

Lo que se mide es lo REAL del programa: los tres modelos salen de
enjambre.generar_enjambre("kernel", "Fashion-MNIST", SEMILLA_DEFECTO) y los
cargadores de datos.preparar_loaders con los valores del arranque. El bucle de
entrenamiento se replica aquí porque paso_modelo solo devuelve la media de la
época, y hace falta el valor de CADA lote.

EL ORDEN DE LOS BUCLES ES EL DEL PROGRAMA, época por fuera y modelo por dentro,
como avanzar_enjambre: cada pasada por el cargador de entrenamiento consume una
permutación de su generador sembrado, así que con este orden cada modelo ve
los mismos lotes que vería en la aplicación. Por la misma razón, la medida cero
NO recorre ese cargador: usa uno propio, secuencial, sobre el mismo conjunto.

Salidas: experimentos/perdida_por_lote.csv (una fila por lote) y
experimentos/perdida_por_lote.png (dibujado con PIL, porque matplotlib no está
en el entorno y no se instala nada).
"""

import csv
import math
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

import torch                                   # noqa: E402
import torch.nn as nn                          # noqa: E402
from torch.utils.data import DataLoader        # noqa: E402
from PIL import Image, ImageDraw               # noqa: E402

import config                                  # noqa: E402
import datos                                   # noqa: E402
import enjambre                                # noqa: E402

DATASET = "Fashion-MNIST"
MODULO = "kernel"
N_EPOCAS = 5
VENTANA_FIN = 10          # lotes promediados para el "valor al final" de una época

SALIDA_CSV = RAIZ / "experimentos" / "perdida_por_lote.csv"
SALIDA_PNG = RAIZ / "experimentos" / "perdida_por_lote.png"


def medida_cero(red, dataset, dispositivo):
    """Pérdida media de la red SIN ENTRENAR sobre el conjunto de entrenamiento
    entero, pesada por imagen: suma de pérdidas / número de imágenes."""
    cargador = DataLoader(dataset, batch_size=config.BATCH_SIZE_DEFECTO,
                          shuffle=False, num_workers=0)
    criterio = nn.CrossEntropyLoss(reduction="sum")
    red.eval()
    suma, n = 0.0, 0
    with torch.no_grad():
        for imgs, etiquetas in cargador:
            logits, _ = red(imgs.to(dispositivo))
            suma += criterio(logits, etiquetas.to(dispositivo)).item()
            n += etiquetas.size(0)
    return suma / n


def entrenar_epoca(modelo_dict, cargador, dispositivo):
    """La fase de entrenamiento de enjambre.paso_modelo, sin la rama del
    autoencoder, devolviendo la pérdida de CADA lote."""
    red, opt = modelo_dict["red"], modelo_dict["optimizador"]
    criterio = nn.CrossEntropyLoss()
    red.train()
    perdidas = []
    for imgs, etiquetas in cargador:
        imgs, etiquetas = imgs.to(dispositivo), etiquetas.to(dispositivo)
        opt.zero_grad()
        logits, _ = red(imgs)
        L_total = criterio(logits, etiquetas)
        L_total.backward()
        opt.step()
        perdidas.append(L_total.item())
    return perdidas


def dibujar_png(modelos, cero, por_lote, medias, n_lotes, ruta):
    """Lienzo mínimo: curvas lote a lote, medias por época en el punto donde
    Panel 2 las pone (al FINAL de su época), cambios de época y log(10)."""
    ancho, alto, margen = 1200, 700, 40
    x0, y0, x1, y1 = margen, margen, ancho - margen, alto - margen
    total = n_lotes * N_EPOCAS
    y_max = max(max(cero.values()),
                max(max(v) for v in por_lote.values()))

    def px(x, v):
        return (x0 + x / total * (x1 - x0), y1 - v / y_max * (y1 - y0))

    img = Image.new("RGBA", (ancho, alto), (255, 255, 255, 255))
    d = ImageDraw.Draw(img)
    d.line([(x0, y0), (x0, y1), (x1, y1)], fill=(0, 0, 0, 255), width=1)
    for e in range(1, N_EPOCAS):
        xs, _ = px(e * n_lotes, 0)
        d.line([(xs, y0), (xs, y1)], fill=(215, 215, 215, 255), width=1)
    _, yl = px(0, math.log(10))
    xx = x0
    while xx < x1:
        d.line([(xx, yl), (min(xx + 6, x1), yl)], fill=(120, 120, 120, 255))
        xx += 12
    for m in modelos:
        color = tuple(m["color"])
        # La curva empieza en la medida cero, en x = 0, antes del primer lote.
        puntos = [px(0, cero[m["id"]])] + [
            px(i + 1, v) for i, v in enumerate(por_lote[m["id"]])]
        d.line(puntos, fill=color, width=1)
        for e, media in enumerate(medias[m["id"]], start=1):
            cx, cy = px(e * n_lotes, media)
            d.ellipse([cx - 4, cy - 4, cx + 4, cy + 4], fill=color)
    img.save(ruta)
    return y_max


def main():
    dispositivo = config.detectar_dispositivo()
    semilla = config.SEMILLA_DEFECTO
    print(f"dispositivo={dispositivo}  semilla={semilla}  "
          f"batch={config.BATCH_SIZE_DEFECTO}  n_train={config.N_TRAIN_DEFECTO}")

    # Mismo orden que el arranque: cargadores primero, enjambre después.
    carg_train, carg_aug, _ = datos.preparar_loaders(
        DATASET, semilla, batch_size=config.BATCH_SIZE_DEFECTO,
        necesita_aug=False, dispositivo=dispositivo,
        n_train=config.N_TRAIN_DEFECTO)
    if carg_aug is not None:
        raise RuntimeError("se pidió sin aumento y llegó un cargador aumentado")
    modelos = enjambre.generar_enjambre(MODULO, DATASET, semilla, dispositivo)
    for m in modelos:
        if m["arquitectura"]["usar_ae"]:
            raise RuntimeError(f"el modelo {m['id']} lleva autoencoder y este "
                               f"bucle no replica la pérdida compuesta")
    n_lotes = len(carg_train)
    print(f"modelos: {[m['etiqueta'] for m in modelos]}  "
          f"lotes por época: {n_lotes} "
          f"(último de {len(carg_train.dataset) - (n_lotes - 1) * config.BATCH_SIZE_DEFECTO})")

    cero = {m["id"]: medida_cero(m["red"], carg_train.dataset, dispositivo)
            for m in modelos}
    por_lote = {m["id"]: [] for m in modelos}
    t0 = time.perf_counter()
    for epoca in range(1, N_EPOCAS + 1):
        for m in modelos:                      # época por fuera, modelo dentro
            por_lote[m["id"]].extend(entrenar_epoca(m, carg_train, dispositivo))
        print(f"  época {epoca} hecha  ({time.perf_counter() - t0:.1f} s)")

    def epoca_de(mid, e):
        return por_lote[mid][(e - 1) * n_lotes: e * n_lotes]

    medias = {m["id"]: [sum(epoca_de(m["id"], e)) / n_lotes
                        for e in range(1, N_EPOCAS + 1)] for m in modelos}

    with open(SALIDA_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["modelo", "epoca", "lote_global", "perdida"])
        for m in modelos:
            for i, v in enumerate(por_lote[m["id"]]):
                w.writerow([m["etiqueta"], i // n_lotes + 1, i + 1, f"{v:.6f}"])
    y_max = dibujar_png(modelos, cero, por_lote, medias, n_lotes, SALIDA_PNG)

    log10 = math.log(10)
    print()
    print(f"'fin de época' = media de sus últimos {VENTANA_FIN} lotes; "
          f"fracción = (sin entrenar - fin época 1) / (sin entrenar - fin época 5)")
    for m in modelos:
        mid = m["id"]
        e1, e5 = epoca_de(mid, 1), epoca_de(mid, N_EPOCAS)
        fin1 = sum(e1[-VENTANA_FIN:]) / VENTANA_FIN
        fin5 = sum(e5[-VENTANA_FIN:]) / VENTANA_FIN
        frac = (cero[mid] - fin1) / (cero[mid] - fin5)
        print(f"\n[{mid}] {m['etiqueta']}")
        print(f"  sin entrenar          {cero[mid]:.4f}   "
              f"(log(10) = {log10:.4f}; diferencia {cero[mid] - log10:+.4f})")
        print(f"  primer lote           {e1[0]:.4f}")
        print(f"  último lote época 1   {e1[-1]:.4f}   (lote de 16 imágenes)")
        print(f"  fin de época 1        {fin1:.4f}")
        print(f"  media época 1         {medias[mid][0]:.4f}   <- el punto de Panel 2")
        print(f"  medias épocas 1..5    " + "  ".join(f"{v:.4f}" for v in medias[mid]))
        print(f"  fin de época 5        {fin5:.4f}")
        print(f"  descenso dentro de la época 1: {frac * 100:.1f} % del total de "
              f"las {N_EPOCAS} épocas")

    print(f"\nescala del PNG: eje vertical de 0 a {y_max:.4f} en "
          f"{700 - 80} px ({(700 - 80) / y_max:.1f} px por unidad); "
          f"eje horizontal de 0 a {n_lotes * N_EPOCAS} lotes en {1200 - 80} px")
    print(f"CSV: {SALIDA_CSV}")
    print(f"PNG: {SALIDA_PNG}")


if __name__ == "__main__":
    main()
