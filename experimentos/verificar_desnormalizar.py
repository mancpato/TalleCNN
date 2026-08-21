"""
experimentos/verificar_desnormalizar.py — TalleCNN
Arnés de verificación de datos.desnormalizar y de la propagación de
mu/sigma al motor (desbloqueo previo a §4.1.b). Re-ejecutable, todo por
consola, sin UI. Desechable: vive en experimentos/, no en producción.

EJECUCIÓN — desde la raíz del proyecto, con PYTHONPATH:

    PYTHONPATH=. python experimentos/verificar_desnormalizar.py

Sin PYTHONPATH=. falla con `ModuleNotFoundError: No module named 'config'`,
porque Python pone experimentos/ en sys.path y no la raíz. Es el mismo
tropiezo que la auditoría posterior a §4.1.a encontró en
verificar_gradcam.py; aquí queda documentado en vez de descubrirse otra vez.

Método: donde hay un caso correcto y uno roto, se imprimen LOS DOS con sus
números, para que la comparación sea evidencia y no afirmación. Trabaja
sobre tensores REALES del carrete (motor.imagenes_carrete), no sintéticos, y
sobre DOS datasets: Fashion-MNIST (1 canal) y SVHN (3 canales). SVHN es el
que discrimina — con un solo canal, un bug de broadcasting por canal pasa
inadvertido.
"""

import time

import torch

import config
import datos
import estados
import app


TOL = 1e-5   # tolerancia de ida y vuelta en float32


def _cargar(nombre: str):
    """Carga un dataset en el motor y devuelve (imagen_carrete, mu, sigma).

    Imprime el tiempo de pared: SVHN son ~180 MB de descarga si falta la
    caché, y generar_carrete recorre el test completo (26 032 imágenes),
    así que sin este aviso el arnés parece colgado.
    """
    print(f"\n[carga] {nombre} …")
    if not datos._dataset_en_cache(nombre):
        print(f"[carga] AVISO: {nombre} NO está en caché local — se va a "
              f"descargar. Puede tardar varios minutos.")
    estados.app.dataset = nombre
    estados.app.dispositivo = "cpu"
    t0 = time.perf_counter()
    app.cargar_dataset()
    dt = time.perf_counter() - t0

    # generar_carrete puede dejar None en la posición de una clase sin
    # candidatos: se toma el primer elemento que sí es un tensor, no [0].
    idx = next((i for i, t in enumerate(app.motor.imagenes_carrete)
                if t is not None), None)
    if idx is None:
        raise RuntimeError(
            f"{nombre}: el carrete no tiene ninguna imagen no-None — "
            f"no hay nada sobre lo que verificar.")
    imagen = app.motor.imagenes_carrete[idx]
    if not torch.is_tensor(imagen):
        raise RuntimeError(
            f"{nombre}: carrete[{idx}] no es un tensor, es "
            f"{type(imagen).__name__}.")

    mu, sigma = app.motor.mu, app.motor.sigma
    if mu is None or sigma is None:
        raise RuntimeError(
            f"{nombre}: motor.mu/motor.sigma siguen a None tras "
            f"cargar_dataset — el Cambio 2 no está en efecto.")

    n_none = sum(1 for t in app.motor.imagenes_carrete if t is None)
    print(f"[carga] {nombre} en {dt:.2f} s  ·  carrete: "
          f"{len(app.motor.imagenes_carrete)} entradas ({n_none} None), "
          f"se usa la #{idx}  ·  forma={tuple(imagen.shape)}")
    print(f"[carga] motor.mu={mu}  motor.sigma={sigma}")
    return imagen, mu, sigma


def _renormalizar(x, mu, sigma):
    """(x - mu) / sigma, por canal — la inversa de datos.desnormalizar."""
    forma = (-1, 1, 1) if x.dim() == 3 else (1, -1, 1, 1)
    t_mu = torch.as_tensor(mu, dtype=x.dtype, device=x.device).reshape(forma)
    t_sigma = torch.as_tensor(sigma, dtype=x.dtype,
                              device=x.device).reshape(forma)
    return (x - t_mu) / t_sigma


def _ida_y_vuelta(imagen, mu_des, sigma_des, mu_re, sigma_re):
    """Desnormaliza con un mu/sigma y renormaliza con otro; devuelve
    max|diff| contra el original. Con los mismos valores en ambos lados es
    la identidad; con distintos, el contraejemplo."""
    crudo = datos.desnormalizar(imagen, mu_des, sigma_des)
    vuelta = _renormalizar(crudo, mu_re, sigma_re)
    return float((vuelta - imagen).abs().max())


print("=" * 78)
print("Verificación de datos.desnormalizar — Fashion-MNIST (C=1) y SVHN (C=3)")
print("=" * 78)

img_fm, mu_fm, sigma_fm = _cargar("Fashion-MNIST")
img_sv, mu_sv, sigma_sv = _cargar("SVHN")

CASOS = [("Fashion-MNIST", img_fm, mu_fm, sigma_fm),
         ("SVHN", img_sv, mu_sv, sigma_sv)]


# ── V1 — Ida y vuelta con los valores correctos ─────────────────────────────
print("\n" + "=" * 78)
print("V1 — ida y vuelta: desnormalizar → renormalizar debe devolver el original")

v1 = {}
for nombre, imagen, mu, sigma in CASOS:
    v1[nombre] = _ida_y_vuelta(imagen, mu, sigma, mu, sigma)
    print(f"  {nombre:<14} max|diff| = {v1[nombre]:.3e}   "
          f"(tolerancia {TOL:.0e})")
    assert v1[nombre] < TOL, \
        f"V1 FALLA: {nombre} max|diff|={v1[nombre]:.3e} >= {TOL:.0e}"

print("V1: OK — la ida y vuelta es la identidad dentro de float32")


# ── V2a — mu/sigma equivocados, longitud CORRECTA ───────────────────────────
print("\n" + "=" * 78)
print("V2a — contraejemplo: mu/sigma de otro origen, MISMA longitud")
print("      (la guarda de longitud NO puede atrapar esto — son valores")
print("       válidos en forma, equivocados en contenido)")

# Fashion-MNIST desnormalizado con los valores de MNIST.
mu_mnist = datos.NORM_HARDCODED["MNIST"]["mu"]
sigma_mnist = datos.NORM_HARDCODED["MNIST"]["sigma"]
roto_fm = _ida_y_vuelta(img_fm, mu_mnist, sigma_mnist, mu_fm, sigma_fm)
print(f"  Fashion-MNIST   correcto = {v1['Fashion-MNIST']:.3e}   "
      f"roto (mu/sigma de MNIST {mu_mnist}/{sigma_mnist}) = {roto_fm:.3e}")

# SVHN desnormalizado con sus propios valores en orden de canal INVERTIDO.
mu_inv = tuple(reversed(mu_sv))
sigma_inv = tuple(reversed(sigma_sv))
roto_sv = _ida_y_vuelta(img_sv, mu_inv, sigma_inv, mu_sv, sigma_sv)
print(f"  SVHN            correcto = {v1['SVHN']:.3e}   "
      f"roto (canales invertidos) = {roto_sv:.3e}")

for nombre, correcto, roto in (("Fashion-MNIST", v1["Fashion-MNIST"], roto_fm),
                               ("SVHN", v1["SVHN"], roto_sv)):
    assert roto > TOL, (
        f"V2a NO DISCRIMINA en {nombre}: correcto={correcto:.3e} y "
        f"roto={roto:.3e} — la prueba no distingue el caso malo. "
        f"REPORTARLO, no bajar la tolerancia.")

print("V2a: OK — el mu/sigma equivocado se detecta en los dos datasets")


# ── V2b — longitud INCORRECTA: la guarda debe lanzar ────────────────────────
print("\n" + "=" * 78)
print("V2b — contraejemplo: mu de longitud 1 sobre un tensor de SVHN (C=3)")
print("      (sin la guarda, el reshape a (1,1,1) broadcastea sin error y")
print("       devuelve una imagen plausible mal normalizada)")

try:
    datos.desnormalizar(img_sv, (mu_sv[0],), (sigma_sv[0],))
except RuntimeError as e:
    print(f"  RuntimeError capturado: {e}")
else:
    raise AssertionError(
        "V2b FALLA: desnormalizar aceptó mu de longitud 1 sobre un tensor "
        "de 3 canales — la guarda del Cambio 3 no está actuando.")

print("V2b: OK — la guarda existe y lanza")


# ── V3 — broadcasting por canal vs. escalar (solo SVHN) ─────────────────────
print("\n" + "=" * 78)
print("V3 — broadcasting por canal vs. escalar (SVHN). Firma del bug:")
print("     canal 0 coincide (usa mu[0]/sigma[0] en ambos), 1 y 2 difieren")

por_canal = datos.desnormalizar(img_sv, mu_sv, sigma_sv)
# El caso roto: mu[0]/sigma[0] como escalares a los tres canales. Se hace a
# mano, porque la guarda de V2b impide pedírselo a desnormalizar.
escalar = img_sv * sigma_sv[0] + mu_sv[0]

print(f"  mu    por canal = {mu_sv}")
print(f"  sigma por canal = {sigma_sv}")
print(f"  escalar aplicado a los 3 = mu[0]={mu_sv[0]:.10f}  "
      f"sigma[0]={sigma_sv[0]:.10f}")
diffs = []
for c in range(por_canal.shape[0]):
    d = float((por_canal[c] - escalar[c]).abs().max())
    diffs.append(d)
    marca = "coincide" if d == 0.0 else "DIFIERE"
    print(f"  canal {c}: max|diff| = {d:.10e}   → {marca}")

assert diffs[0] == 0.0, \
    f"V3 FALLA: el canal 0 debería coincidir exactamente, dio {diffs[0]:.3e}"
assert diffs[1] > 0.0 and diffs[2] > 0.0, (
    f"V3 NO DISCRIMINA: los canales 1 y 2 deberían diferir, dieron "
    f"{diffs[1]:.3e} y {diffs[2]:.3e} — el broadcasting no es por canal.")

print("V3: OK — el patrón es el esperado (0, >0, >0): el reshape es por canal")


# ── V4 — rango antes y después ──────────────────────────────────────────────
print("\n" + "=" * 78)
print("V4 — rango: el normalizado sale de [0,1] (tiene negativos); el")
print("     desnormalizado vuelve a [0,1] salvo error de float")

for nombre, imagen, mu, sigma in CASOS:
    crudo = datos.desnormalizar(imagen, mu, sigma)
    n_min, n_max = float(imagen.min()), float(imagen.max())
    d_min, d_max = float(crudo.min()), float(crudo.max())
    print(f"  {nombre:<14} normalizado  min={n_min:+.6f}  max={n_max:+.6f}")
    print(f"  {'':<14} desnormaliz. min={d_min:+.6f}  max={d_max:+.6f}")
    assert n_min < 0.0, \
        f"V4 FALLA: {nombre} normalizado no tiene negativos (min={n_min})"
    assert -TOL <= d_min and d_max <= 1.0 + TOL, (
        f"V4 FALLA: {nombre} desnormalizado fuera de [0,1]: "
        f"[{d_min}, {d_max}]")

print("V4: OK — los cuatro rangos son los esperados en ambos datasets")


# ── V5 — formas aceptadas y devueltas ───────────────────────────────────────
print("\n" + "=" * 78)
print("V5 — formas: acepta (C,H,W) y (1,C,H,W), devuelve la que recibió")

for nombre, imagen, mu, sigma in CASOS:
    f3 = datos.desnormalizar(imagen, mu, sigma)
    lote = imagen.unsqueeze(0)
    f4 = datos.desnormalizar(lote, mu, sigma)
    print(f"  {nombre:<14} (C,H,W): {tuple(imagen.shape)} → "
          f"{tuple(f3.shape)}   (1,C,H,W): {tuple(lote.shape)} → "
          f"{tuple(f4.shape)}")
    assert f3.shape == imagen.shape, f"V5 FALLA: {nombre} 3D cambió de forma"
    assert f4.shape == lote.shape, f"V5 FALLA: {nombre} 4D cambió de forma"
    # Las dos vías deben dar exactamente el mismo contenido.
    d = float((f4[0] - f3).abs().max())
    assert d == 0.0, \
        f"V5 FALLA: {nombre} 3D y 4D dan resultados distintos (max|diff|={d})"

print("V5: OK — formas preservadas y 3D/4D dan idéntico contenido")


print("\n" + "=" * 78)
print("V1–V5: TODAS OK")
print("=" * 78)
