"""
experimentos/medir_kernels.py — TalleCNN
Medición DESECHABLE, no verificación: el tamaño del kernel, de 3×3 a 9×9,
contra el ruido de semilla, para decidir si se cambia el reparto del módulo
Kernel (§6.1).

Con la Base de Fashion-MNIST casi todos los parámetros están en la cabeza
FC(784→64), así que el kernel apenas mueve la capacidad; lo que mueve es el
campo receptivo. La pregunta es si la diferencia ENTRE KERNELS es mayor que la
diferencia ENTRE SEMILLAS de un mismo kernel, y por eso son tres semillas.

Los modelos se construyen como enjambre._enjambre_kernel —_arquitectura_comun
sobre la Base y _crear_modelo—, y se entrenan con enjambre.paso_modelo en el
recorrido de avanzar_enjambre: por época, y dentro de cada época los cinco
modelos en orden. Las métricas son las que imprime la aplicación.

CONTROL GRATIS: los tres primeros kernels son los del módulo y van primero, así
que con la semilla por defecto reciben la misma inicialización que en el
programa y ven los mismos lotes en la época 1. Sus J_train de la época 1 tienen
que coincidir, salvo milésimas, con los que imprimió la aplicación.

Salidas: experimentos/kernels_por_epoca.csv y experimentos/kernels_jtest.png
(PIL; matplotlib no está en el entorno).
"""

import csv
import statistics
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

import torch                                   # noqa: E402
import torch.nn as nn                          # noqa: E402
from PIL import Image, ImageDraw               # noqa: E402

import config                                  # noqa: E402
import datos                                   # noqa: E402
import enjambre                                # noqa: E402

DATASET = "Fashion-MNIST"
KERNELS = [(3, 3), (5, 5), (5, 7), (7, 7), (9, 9)]
# UN COLOR POR KERNEL MEDIDO, nombrado por su constante y en el mismo orden que
# KERNELS y que NOMBRES_COLOR. Los tres primeros son los del módulo; 7×7 y 9×9
# toman dos colores de paletas que ya existen, sin constantes nuevas.
#
# ⚠️ NO SE CONSTRUYE CON list(config.PALETA_KERNEL), y es la corrección de un
# fallo MUDO que ya ocurrió: atado a la LONGITUD de la paleta, ampliar el módulo
# mete un color por delante y corre la leyenda entera sin que nada falle. Pasó
# al añadir el 1×1 (D136): la paleta pasó a cuatro colores, el 3×3 se habría
# dibujado en gris y NOMBRES_COLOR habría seguido diciendo "azul". Con las
# constantes por su nombre, un color nuevo en la paleta no toca esta medición.
COLORES = [config.COLOR_KERNEL_3X3, config.COLOR_KERNEL_5X5,
           config.COLOR_KERNEL_5X7, config.COLOR_FILTROS_X4,
           config.COLOR_VAR_V5]
NOMBRES_COLOR = ["azul (COLOR_KERNEL_3X3)", "naranja (COLOR_KERNEL_5X5)",
                 "violeta (COLOR_KERNEL_5X7)", "verde oscuro (COLOR_FILTROS_X4)",
                 "turquesa (COLOR_VAR_V5)"]
SEMILLAS = [config.SEMILLA_DEFECTO + i for i in range(3)]
N_EPOCAS = 15
CONTROL_APP = {(3, 3): 0.9167, (5, 5): 0.8499, (5, 7): 0.8622}

SALIDA_CSV = RAIZ / "experimentos" / "kernels_por_epoca.csv"
SALIDA_PNG = RAIZ / "experimentos" / "kernels_jtest.png"


def nombre(k):
    return f"{k[0]}×{k[1]}"


def construir(base, dispositivo):
    """Los cinco modelos, en orden, como _enjambre_kernel construye los tres
    suyos. La semilla ya está fijada por quien llama."""
    modelos = []
    for i, k in enumerate(KERNELS):
        arq = enjambre._arquitectura_comun(
            base, filtros=base["filtros_base"], kernel=k,
            pool_despues=(True, True), stride_conv=(1, 1),
            fc_oculta=base["fc_oculta"])
        modelos.append(enjambre._crear_modelo(
            i, f"Kernel {nombre(k)}", COLORES[i], arq, dispositivo,
            variante=i))
    return modelos


def comprobar_construccion(modelos, base, dispositivo):
    """UN forward sobre un lote falso por modelo, y el aplanado: la primera
    capa lineal tiene que recibir 784. Si no, se para aquí."""
    c = base["canales_entrada"]
    falso = torch.zeros(2, c, 28, 28, device=dispositivo)
    for m, k in zip(modelos, KERNELS):
        red = m["red"]
        with torch.no_grad():
            logits, _ = red(falso)
        lineales = [mod for mod in red.modules() if isinstance(mod, nn.Linear)]
        entrada_fc = lineales[0].in_features if lineales else None
        print(f"  {nombre(k):>4}  n_params={m['n_params']:>7}  "
              f"logits={tuple(logits.shape)}  aplanado={entrada_fc}")
        if tuple(logits.shape) != (2, base["n_clases"]) or entrada_fc != 784:
            raise RuntimeError(f"el kernel {nombre(k)} no se construye como se "
                               f"espera: logits {tuple(logits.shape)}, "
                               f"aplanado {entrada_fc}")


def dibujar_png(res, ruta):
    """J_test por época: por kernel, las tres semillas finas y su media gruesa,
    del mismo color. Eje vertical del menor al mayor J_test observado."""
    ancho, alto, margen = 1200, 700, 40
    x0, y0, x1, y1 = margen, margen, ancho - margen, alto - margen
    todos = [v for k in KERNELS for s in SEMILLAS for v in res[k][s]["J_test"]]
    y_min, y_max = min(todos), max(todos)

    def px(e, v):
        return (x0 + (e - 1) / (N_EPOCAS - 1) * (x1 - x0),
                y1 - (v - y_min) / (y_max - y_min) * (y1 - y0))

    img = Image.new("RGBA", (ancho, alto), (255, 255, 255, 255))
    d = ImageDraw.Draw(img)
    d.line([(x0, y0), (x0, y1), (x1, y1)], fill=(0, 0, 0, 255), width=1)
    for e in range(2, N_EPOCAS):
        xs, _ = px(e, y_min)
        d.line([(xs, y0), (xs, y1)], fill=(230, 230, 230, 255), width=1)
    for k, color in zip(KERNELS, COLORES):
        color = tuple(color)
        for s in SEMILLAS:
            d.line([px(e + 1, v) for e, v in enumerate(res[k][s]["J_test"])],
                   fill=color, width=1)
        media = [statistics.mean(res[k][s]["J_test"][e] for s in SEMILLAS)
                 for e in range(N_EPOCAS)]
        d.line([px(e + 1, v) for e, v in enumerate(media)], fill=color, width=4)
    img.save(ruta)
    return y_min, y_max


def main():
    dispositivo = config.detectar_dispositivo()
    base = config.ARQUITECTURA_BASE_POR_DATASET[DATASET]
    print(f"dispositivo={dispositivo}  semillas={SEMILLAS}  épocas={N_EPOCAS}  "
          f"batch={config.BATCH_SIZE_DEFECTO}  n_train={config.N_TRAIN_DEFECTO}")

    # res[kernel][semilla] = {"J_train": [...], "J_test": [...], ...}
    res = {k: {s: {"J_train": [], "J_test": [], "accuracy_test": [],
                   "tiempo_epoca_s": []} for s in SEMILLAS} for k in KERNELS}
    n_params = {}
    t0 = time.perf_counter()

    for s in SEMILLAS:
        # Como generar_enjambre: la semilla global UNA vez, y los modelos.
        torch.manual_seed(s)
        if dispositivo == "cuda":
            torch.cuda.manual_seed_all(s)
        modelos = construir(base, dispositivo)
        if s == SEMILLAS[0]:
            print("construcción (semilla por defecto):")
            comprobar_construccion(modelos, base, dispositivo)
            n_params = {k: m["n_params"] for k, m in zip(KERNELS, modelos)}
        carg_train, carg_aug, carg_test = datos.preparar_loaders(
            DATASET, s, batch_size=config.BATCH_SIZE_DEFECTO,
            necesita_aug=False, dispositivo=dispositivo,
            n_train=config.N_TRAIN_DEFECTO)
        if carg_aug is not None:
            raise RuntimeError("se pidió sin aumento y llegó un cargador aumentado")

        for e in range(1, N_EPOCAS + 1):
            for k, m in zip(KERNELS, modelos):      # recorrido de avanzar_enjambre
                met = enjambre.paso_modelo(m, carg_train, carg_test, dispositivo)
                for campo in res[k][s]:
                    res[k][s][campo].append(met[campo])
            print(f"  semilla {s} época {e:>2}  J_test "
                  + "  ".join(f"{nombre(k)}={res[k][s]['J_test'][-1]:.4f}"
                              for k in KERNELS)
                  + f"   ({time.perf_counter() - t0:.0f} s)")

    with open(SALIDA_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["semilla", "kernel", "epoca", "J_train", "J_test",
                    "accuracy_test", "tiempo_epoca_s"])
        for s in SEMILLAS:
            for k in KERNELS:
                r = res[k][s]
                for e in range(N_EPOCAS):
                    w.writerow([s, nombre(k), e + 1, f"{r['J_train'][e]:.6f}",
                                f"{r['J_test'][e]:.6f}",
                                f"{r['accuracy_test'][e]:.6f}",
                                f"{r['tiempo_epoca_s'][e]:.3f}"])
    y_min, y_max = dibujar_png(res, SALIDA_PNG)

    # ── Control gratis ─────────────────────────────────────────────────────
    s0 = SEMILLAS[0]
    print("\nCONTROL, época 1 con la semilla por defecto, J_train frente a la "
          "aplicación:")
    for k, esperado in CONTROL_APP.items():
        obtenido = res[k][s0]["J_train"][0]
        print(f"  {nombre(k):>4}  arnés {obtenido:.4f}  aplicación {esperado:.4f}"
              f"  diferencia {obtenido - esperado:+.4f}")

    # ── Tablas por kernel ─────────────────────────────────────────────────
    medias_acc, rangos_acc = {}, {}
    for k in KERNELS:
        print(f"\n── Kernel {nombre(k)}  n_params={n_params[k]}")
        accs, brechas = [], []
        for s in SEMILLAS:
            r = res[k][s]
            jt, acc = r["J_test"][-1], r["accuracy_test"][-1]
            jmin = min(r["J_test"])
            emin = r["J_test"].index(jmin) + 1
            accs.append(acc)
            brechas.append(jt - r["J_train"][-1])
            print(f"   semilla {s}: época 15 J_test={jt:.4f} acc={acc:.4f}   "
                  f"mínimo J_test={jmin:.4f} en la época {emin}")
        medias_acc[k] = statistics.mean(accs)
        rangos_acc[k] = max(accs) - min(accs)
        tiempos = [t for s in SEMILLAS for t in res[k][s]["tiempo_epoca_s"]]
        print(f"   acc época 15: media {medias_acc[k]:.4f}  rango entre semillas "
              f"{rangos_acc[k] * 100:.2f} pp")
        print(f"   brecha J_test − J_train época 15, media: "
              f"{statistics.mean(brechas):+.4f}")
        print(f"   mediana del tiempo por época: {statistics.median(tiempos):.2f} s")

    entre_kernels = max(medias_acc.values()) - min(medias_acc.values())
    entre_semillas = max(rangos_acc.values())
    print(f"\nentre kernels:  {entre_kernels * 100:.2f} pp  "
          f"(rango de las cinco medias de accuracy_test en la época 15)")
    print(f"entre semillas: {entre_semillas * 100:.2f} pp  "
          f"(el mayor de los cinco rangos por kernel)")
    print(f"cociente entre kernels / entre semillas: "
          f"{entre_kernels / entre_semillas:.2f}")

    print(f"\nPNG: eje vertical de J_test {y_min:.4f} a {y_max:.4f} en 620 px; "
          f"eje horizontal épocas 1 a {N_EPOCAS} en 1120 px; semillas finas, "
          f"media gruesa")
    for k, c in zip(KERNELS, NOMBRES_COLOR):
        print(f"  {nombre(k):>4}: {c}")
    print(f"CSV: {SALIDA_CSV}")
    print(f"PNG: {SALIDA_PNG}")
    print(f"tiempo total: {time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    main()
