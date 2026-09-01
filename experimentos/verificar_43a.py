"""
experimentos/verificar_43a.py — TalleCNN
Arnés de verificación de visual.componer_celda (§4.3.a), re-ejecutable, todo
por consola, SIN Dear PyGui y SIN ventana.

Invocación, desde la RAÍZ del proyecto:
    PYTHONPATH=. python experimentos/verificar_43a.py
o, con el entorno sin activar:
    PYTHONPATH=. conda run -n tallecnn python experimentos/verificar_43a.py

Salida: código 0 si TODAS las verificaciones pasan, 1 en cualquier otro caso.

NO entrena, no carga datasets y no importa torch: las entradas son sintéticas,
construidas aquí mismo. Lo que se verifica es la ARITMÉTICA de composición —
que la fórmula de D39 sea la que dice ser—, y para eso una imagen real no
aporta nada que un cuadro constante no aporte, mientras que entrenar añadiría
minutos y una fuente de variación ajena.

Cada hipótesis se compara contra un valor esperado ABSOLUTO, calculado aquí a
partir de la LUT y de la fórmula, nunca contra un incremento relativo respecto
de la propia salida: una prueba que compara la salida consigo misma pasa con
cualquier implementación. Ninguna verdad está cableada a True.
"""

import numpy as np

import config
import visual


LUT = visual.LUTS_DISPONIBLES["inferno"]
ALFA = config.ALFA_CAM_MAX
N = 28                      # lado nativo de Fashion-MNIST

VEREDICTOS = {}


def anotar(clave, ok, detalle=""):
    """Registra el veredicto de una verificación para el resumen final."""
    VEREDICTOS[clave] = (bool(ok), detalle)
    print(f"  → {clave}: {'PASA' if ok else 'FALLA'}"
          f"{'  ' + detalle if detalle else ''}")


print("=" * 78)
print("verificar_43a — visual.componer_celda (§4.3.a)")
print(f"LUT = inferno    ALFA_CAM_MAX = {ALFA}    lado = {N}")
print("=" * 78)


# ── V1 FORMA ────────────────────────────────────────────────────────────────
print()
print("V1 FORMA — dtype, longitud y rango de la salida")

img_v1 = np.full((N, N), 0.5, dtype=np.float32)
cam_v1 = np.linspace(0.0, 1.0, N * N, dtype=np.float32).reshape(N, N)
out_v1 = visual.componer_celda(img_v1, cam_v1, LUT, ALFA)

esperada_long = N * N * 4
ok_dtype = (out_v1.dtype == np.float32)
ok_long = (out_v1.size == esperada_long)
ok_ndim = (out_v1.ndim == 1)
lo, hi = float(out_v1.min()), float(out_v1.max())
ok_rango = (lo >= 0.0) and (hi <= 1.0)
print(f"  dtype={out_v1.dtype}  ndim={out_v1.ndim}  size={out_v1.size} "
      f"(esperado {esperada_long})  min={lo:.6f}  max={hi:.6f}")
anotar("V1 forma: float32, aplanado, 28*28*4 valores, todos en [0,1]",
       ok_dtype and ok_long and ok_ndim and ok_rango)


# ── V2 DISCRIMINACIÓN ───────────────────────────────────────────────────────
print()
print("V2 DISCRIMINACIÓN — mitad izquierda con cam=1, derecha con cam=0")
print("  Es la que separa una composición real de un cuadro plano: una")
print("  implementación que IGNORASE el cam pasaría V1 y caería aquí.")

img_v2 = np.full((N, N), 0.5, dtype=np.float32)
cam_v2 = np.zeros((N, N), dtype=np.float32)
cam_v2[:, :N // 2] = 1.0
rgba_v2 = visual.componer_celda(img_v2, cam_v2, LUT, ALFA).reshape(N, N, 4)

derecha = rgba_v2[:, N // 2:, :3]
izquierda = rgba_v2[:, :N // 2, :3]

ok_der = bool(np.all(derecha == 0.5))
# "difieren de 0.5" con un margen que ningún error de redondeo alcanza: la
# diferencia real ronda 0.4, así que 1e-3 no es un umbral generoso, es un
# suelo por debajo del cual la implementación no estaría componiendo nada.
dif_izq = float(np.abs(izquierda - 0.5).min())
ok_izq = dif_izq > 1e-3
print(f"  derecha (cam=0): min={derecha.min():.8f}  max={derecha.max():.8f} "
      f"— esperado exactamente 0.5 en los tres canales")
print(f"  izquierda (cam=1): min|x-0.5| = {dif_izq:.6f}  "
      f"(RGB del primer píxel = {izquierda[0, 0]})")
anotar("V2 discriminación: cam=0 deja 0.5 exacto, cam=1 lo aparta",
       ok_der and ok_izq)


# ── V3 CASO DEGENERADO ──────────────────────────────────────────────────────
print()
print("V3 DEGENERADO — cam todo ceros (rama de D39)")
print("  Caso real observado en SVHN época 0 (cam_max_bruto = 0.0). Es el")
print("  argumento que cerró D39: con alfa constante habría velo uniforme.")

img_v3 = np.linspace(0.0, 1.0, N * N, dtype=np.float32).reshape(N, N)
cam_v3 = np.zeros((N, N), dtype=np.float32)
rgba_v3 = visual.componer_celda(img_v3, cam_v3, LUT, ALFA).reshape(N, N, 4)

base_v3 = np.stack([img_v3, img_v3, img_v3], axis=-1)
ok_v3 = bool(np.array_equal(rgba_v3[:, :, :3], base_v3))
peor_v3 = float(np.abs(rgba_v3[:, :, :3] - base_v3).max())
print(f"  max|salidaRGB - imagen replicada| = {peor_v3:.1e}  "
      f"(se exige 0.0 EXACTO, bit a bit)")
anotar("V3 degenerado: con cam=0 la salida RGB es la imagen limpia, bit a bit",
       ok_v3, f"max|diff|={peor_v3:.1e}")


# ── V4 EXTREMO OPUESTO ──────────────────────────────────────────────────────
print()
print("V4 EXTREMO — cam todo unos")
print("  Junto con V3 acota la fórmula por los dos extremos; ninguna de las")
print("  dos sola la acota: V3 sola pasaría con alfa siempre 0.")

img_v4 = np.linspace(0.0, 1.0, N * N, dtype=np.float32).reshape(N, N)
cam_v4 = np.ones((N, N), dtype=np.float32)
rgba_v4 = visual.componer_celda(img_v4, cam_v4, LUT, ALFA).reshape(N, N, 4)

# Esperado calculado AQUÍ desde la LUT, no copiado de la salida.
tope = LUT[255, :3]
base_v4 = np.stack([img_v4, img_v4, img_v4], axis=-1)
esperado_v4 = base_v4 * (1.0 - ALFA) + tope * ALFA
peor_v4 = float(np.abs(rgba_v4[:, :, :3] - esperado_v4).max())
tol = 1e-6
ok_v4 = peor_v4 <= tol
print(f"  lut[255,:3] = {tope}")
print(f"  max|salidaRGB - (imagen*(1-{ALFA}) + lut255*{ALFA})| = "
      f"{peor_v4:.3e}  (tolerancia float32 {tol:.0e})")
anotar("V4 extremo: con cam=1 la salida es imagen*(1-a) + lut[255]*a",
       ok_v4, f"max|diff|={peor_v4:.3e}")


# ── V5 CANAL ALFA ───────────────────────────────────────────────────────────
print()
print("V5 CANAL ALFA — el cuarto canal es 1.0 en todos los píxeles")

alfas = rgba_v2[:, :, 3]
ok_v5 = bool(np.all(alfas == 1.0))
print(f"  min={alfas.min():.8f}  max={alfas.max():.8f}  "
      f"distintos de 1.0: {int(np.count_nonzero(alfas != 1.0))}")
anotar("V5 canal alfa: todos exactamente 1.0", ok_v5)


# ── V6 TRES CANALES ─────────────────────────────────────────────────────────
print()
print("V6 TRES CANALES — imagen (28,28,3) con un valor DISTINTO por canal")
print("  Los tres valores tienen que ser distintos entre sí: un reshape")
print("  equivocado al aplanar daría las tres medias casi iguales — el mismo")
print("  modo de fallo que atrapó V2 en §4.1.b.")

valores = (0.2, 0.5, 0.8)
img_v6 = np.zeros((N, N, 3), dtype=np.float32)
for c, v in enumerate(valores):
    img_v6[:, :, c] = v
cam_v6 = np.zeros((N, N), dtype=np.float32)
rgba_v6 = visual.componer_celda(img_v6, cam_v6, LUT, ALFA).reshape(N, N, 4)

medias = [float(rgba_v6[:, :, c].mean()) for c in range(3)]
peor_v6 = max(abs(m - v) for m, v in zip(medias, valores))
ok_v6 = peor_v6 <= tol
print(f"  medias por canal = ({medias[0]:.6f}, {medias[1]:.6f}, "
      f"{medias[2]:.6f})  esperado = {valores}")
anotar("V6 tres canales: cada canal conserva SU valor, sin mezclarse",
       ok_v6, f"peor desvío={peor_v6:.3e}")


# ── V7 GUARDA DE FORMA ──────────────────────────────────────────────────────
print()
print("V7 GUARDA — cam (14,14) contra imagen (28,28): debe lanzar")

img_v7 = np.full((N, N), 0.5, dtype=np.float32)
cam_v7 = np.zeros((N // 2, N // 2), dtype=np.float32)
ok_v7 = False
detalle_v7 = "no lanzó nada — la guarda no está haciendo su trabajo"
try:
    visual.componer_celda(img_v7, cam_v7, LUT, ALFA)
except RuntimeError as e:
    ok_v7 = True
    detalle_v7 = f"RuntimeError: {e}"
except Exception as e:   # cualquier otra excepción NO cuenta como pasar
    detalle_v7 = f"lanzó {type(e).__name__}, no RuntimeError: {e}"
print(f"  {detalle_v7}")
anotar("V7 guarda de forma: formas incompatibles lanzan RuntimeError", ok_v7)


# ── Resumen ─────────────────────────────────────────────────────────────────
print()
print("=" * 78)
print("RESUMEN")
print("=" * 78)
for clave, (ok, detalle) in VEREDICTOS.items():
    print(f"  [{'PASA' if ok else 'FALLA':5}] {clave}"
          f"{'  — ' + detalle if detalle else ''}")

n_ok = sum(1 for ok, _ in VEREDICTOS.values() if ok)
total_ok = (n_ok == len(VEREDICTOS))
print()
print(f"  VEREDICTO GLOBAL: {'TODAS PASAN' if total_ok else 'HAY FALLOS'}"
      f"  ({n_ok}/{len(VEREDICTOS)} verificaciones)")
print("=" * 78)

raise SystemExit(0 if total_ok else 1)
