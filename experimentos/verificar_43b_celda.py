"""
experimentos/verificar_43b_celda.py — TalleCNN
Arnés de verificación de visual.rgba_celda (§4.3.b, D74), re-ejecutable, todo
por consola, SIN Dear PyGui, SIN ventana, SIN torch y sin entrenar.

Invocación, desde la RAÍZ del proyecto:
    PYTHONPATH=. python experimentos/verificar_43b_celda.py
o, con el entorno sin activar:
    PYTHONPATH=. conda run -n tallecnn python experimentos/verificar_43b_celda.py

Salida: código 0 si TODAS las verificaciones pasan, 1 en cualquier otro caso.

Lo que se verifica es el REPARTO EN TRES ESTADOS de D74 —no calculado, celda
fallida, composición normal—, no la aritmética de la composición, que es de
`componer_celda` y ya la cubre verificar_43a.py con sus siete verificaciones y
su control negativo. Entradas sintéticas, construidas aquí mismo; valores
esperados ABSOLUTOS, calculados fuera del código a partir de la LUT y de la
fórmula. Ningún veredicto está cableado a True.

V4 ES LA QUE DISCRIMINA, y conviene tenerlo presente al leer el resto: una
implementación que IGNORASE `calculado` y compusiera siempre pasaría V2 y V3
sin despeinarse, porque en esos dos estados la respuesta correcta ES componer.
Solo comparar los tres estados entre sí la delata.

EL CONTROL NEGATIVO
===================
Mutar `rgba_celda` para que ignore `calculado` y componga siempre. Deben caer
V1 —el estado (1) deja de ser negro— y V4 —dos de los tres estados pasan a ser
idénticos—, y deben caer MIDIENDO: V1 reporta el valor RGB que salió donde se
esperaba 0.0, y V4 la diferencia máxima de cada par, que en el par afectado
cae a 0.0 exacto. V2, V3, V5 y V6 siguen pasando, y eso es correcto: ninguna
de las cuatro mira el estado (1).

EL FONDO NO PUEDE SER OSCURO, o V4 deja de discriminar. Si el fondo fuese
negro, el estado (1) y el estado (2) coincidirían por accidente y el par
(1)-(2) daría diferencia 0 con la implementación BUENA. Por eso el fondo de
V4 es claro y con estructura — ver el comentario de FONDO_V4.
"""

import numpy as np

import config
import visual


LUT = visual.LUTS_DISPONIBLES["inferno"]
ALFA = config.ALFA_CAM_MAX
TOL = 1e-6

# Lado del fondo. CUADRADO en V1–V5 porque rgba_celda lo exige: textura_negra
# construye n×n. V7 es la que prueba justamente el caso no cuadrado.
N = 8

VEREDICTOS = {}


def anotar(clave, ok, detalle=""):
    """Registra el veredicto de una verificación para el resumen final."""
    VEREDICTOS[clave] = (bool(ok), detalle)
    print(f"  → {clave}: {'PASA' if ok else 'FALLA'}"
          f"{'  ' + detalle if detalle else ''}")


def fondo_claro(n=N):
    """Fondo de un canal, CLARO y con estructura espacial: 0.40 .. 0.90.

    Claro a propósito. Con un fondo oscuro, el estado "no calculado" (negro) y
    el estado "celda fallida" (imagen limpia) se parecerían tanto que V4
    dejaría de separarlos, y el arnés estaría midiendo la elección del fondo
    en vez del reparto de estados.
    """
    return np.linspace(0.40, 0.90, n * n, dtype=np.float32).reshape(n, n)


def cam_real(n=N):
    """Mapa de activación sintético, 0.0 .. 1.0, con gradiente espacial."""
    return np.linspace(0.0, 1.0, n * n, dtype=np.float32).reshape(n, n)


print("=" * 78)
print("verificar_43b_celda — visual.rgba_celda (§4.3.b, D74)")
print(f"lado = {N}    LUT = inferno    ALFA_CAM_MAX = {ALFA}")
print("=" * 78)


# ── V1 NO CALCULADO ─────────────────────────────────────────────────────────
print()
print("V1 NO CALCULADO — calculado=False sobre un fondo que NO es negro")
print("  El fondo va de 0.40 a 0.90: si la salida sale negra es porque el")
print("  estado (1) manda, no porque no hubiera nada que pintar.")

f_v1 = visual.rgba_celda(fondo_claro(), cam_real(), LUT, ALFA, calculado=False)
rgba_v1 = f_v1.reshape(N, N, 4)
peor_rgb = float(np.abs(rgba_v1[:, :, :3]).max())
alfas_v1 = rgba_v1[:, :, 3]
ok_long = (f_v1.size == N * N * 4)
ok_negro = (peor_rgb == 0.0)
ok_alfa = bool(np.all(alfas_v1 == 1.0))
print(f"  longitud = {f_v1.size}  (esperada {N * N * 4})")
print(f"  max|RGB| = {peor_rgb:.8f}   (se exige 0.0 EXACTO)")
print(f"  canal alfa: min={alfas_v1.min():.6f}  max={alfas_v1.max():.6f}  "
      f"(se exige 1.0 en todos)")
anotar("V1 no calculado: negro opaco exacto, longitud H·W·4",
       ok_long and ok_negro and ok_alfa, f"max|RGB|={peor_rgb:.8f}")


# ── V2 FALLIDA ──────────────────────────────────────────────────────────────
print()
print("V2 FALLIDA — calculado=True con cam=None (D42): imagen LIMPIA")

base = fondo_claro()
f_v2 = visual.rgba_celda(base, None, LUT, ALFA, calculado=True)
rgba_v2 = f_v2.reshape(N, N, 4)
esperado_v2 = np.stack([base, base, base], axis=-1)
ok_bit = bool(np.array_equal(rgba_v2[:, :, :3], esperado_v2))
peor_v2 = float(np.abs(rgba_v2[:, :, :3] - esperado_v2).max())
ok_alfa2 = bool(np.all(rgba_v2[:, :, 3] == 1.0))
print(f"  max|salidaRGB − imagen replicada| = {peor_v2:.1e}   "
      f"(se exige 0.0 EXACTO, bit a bit)")
print(f"  canal alfa todos 1.0: {ok_alfa2}")
anotar("V2 fallida: la salida RGB es la imagen limpia, bit a bit",
       ok_bit and ok_alfa2, f"max|diff|={peor_v2:.1e}")


# ── V3 NORMAL ───────────────────────────────────────────────────────────────
print()
print("V3 NORMAL — calculado=True con un cam real")
print("  El esperado se calcula AQUÍ desde la LUT y la fórmula de D39, no se")
print("  copia de la salida de rgba_celda.")

cam = cam_real()
f_v3 = visual.rgba_celda(base, cam, LUT, ALFA, calculado=True)

# Esperado reconstruido a mano: imagen·(1−a) + color_cam·a, con a = ALFA·cam.
color_cam = visual.aplicar_lut(cam, LUT).reshape(N, N, 4)[:, :, :3]
alfa_px = (ALFA * cam).astype(np.float32)[:, :, np.newaxis]
esperado_v3 = np.empty((N, N, 4), dtype=np.float32)
esperado_v3[:, :, :3] = (np.stack([base, base, base], axis=-1)
                         * (1.0 - alfa_px) + color_cam * alfa_px)
esperado_v3[:, :, 3] = 1.0

peor_v3 = float(np.abs(f_v3 - esperado_v3.flatten()).max())
ok_v3 = (peor_v3 <= TOL)
print(f"  max|rgba_celda − fórmula reconstruida| = {peor_v3:.3e}   "
      f"(tolerancia {TOL:.0e})")
anotar("V3 normal: coincide con la composición de D39 rehecha a mano",
       ok_v3, f"max|diff|={peor_v3:.3e}")


# ── V4 LOS TRES ESTADOS SON DISTINTOS ───────────────────────────────────────
print()
print("V4 TRES ESTADOS — el MISMO fondo y el MISMO cam en los tres")
print("  Es LA que discrimina: una implementación que ignorase `calculado` y")
print("  compusiera siempre pasaría V2 y V3 y caería aquí, porque haría")
print("  coincidir el estado (1) con el (3).")

e1 = visual.rgba_celda(base, cam, LUT, ALFA, calculado=False)   # no calculado
e2 = visual.rgba_celda(base, None, LUT, ALFA, calculado=True)   # fallida
e3 = visual.rgba_celda(base, cam, LUT, ALFA, calculado=True)    # normal

PARES = [("(1) no calculado", "(2) fallida", e1, e2),
         ("(1) no calculado", "(3) normal", e1, e3),
         ("(2) fallida", "(3) normal", e2, e3)]
ok_v4 = True
for a, b, xa, xb in PARES:
    d = float(np.abs(xa - xb).max())
    ok_par = (d > TOL)
    ok_v4 &= ok_par
    print(f"  {a:18} vs {b:16}: max|diff| = {d:.6f}"
          f"{'' if ok_par else '   ← IGUALES, no se separan'}")
anotar("V4 tres estados: los tres pares difieren dos a dos", ok_v4)


# ── V5 TRES CANALES ─────────────────────────────────────────────────────────
print()
print("V5 TRES CANALES — fondo (N,N,3) con un valor DISTINTO por canal")
print("  Se comprueban PÍXELES CONCRETOS y no medias por canal: una media es")
print("  invariante a una transposición espacial y no la detectaría.")

VALORES = (0.20, 0.55, 0.85)
base3 = np.zeros((N, N, 3), dtype=np.float32)
for c, v in enumerate(VALORES):
    base3[:, :, c] = v
# Un píxel distinguido, para que el fondo no sea plano en el espacio.
base3[2, 5, :] = (0.90, 0.10, 0.30)

r1 = visual.rgba_celda(base3, cam, LUT, ALFA, calculado=False).reshape(N, N, 4)
r2 = visual.rgba_celda(base3, None, LUT, ALFA, calculado=True).reshape(N, N, 4)
r3 = visual.rgba_celda(base3, cam, LUT, ALFA, calculado=True).reshape(N, N, 4)

# Esperados a mano. (1) negro; (2) la imagen tal cual; (3) la fórmula.
esp3 = np.empty((N, N, 3), dtype=np.float32)
esp3[:, :] = base3 * (1.0 - alfa_px) + color_cam * alfa_px

PIXELES_V5 = [(0, 0), (2, 5), (7, 3), (3, 7)]
ok_v5 = True
for (i, j) in PIXELES_V5:
    d1 = float(np.abs(r1[i, j, :3]).max())
    d2 = float(np.abs(r2[i, j, :3] - base3[i, j]).max())
    d3 = float(np.abs(r3[i, j, :3] - esp3[i, j]).max())
    ok_p = (d1 == 0.0) and (d2 == 0.0) and (d3 <= TOL)
    ok_v5 &= ok_p
    print(f"  [{i},{j}]  base={np.round(base3[i, j], 2)}   "
          f"(1) max|RGB|={d1:.1e}   (2) max|dif|={d2:.1e}   "
          f"(3) max|dif|={d3:.1e}{'' if ok_p else '   ← DISCREPA'}")
anotar("V5 tres canales: los tres estados aciertan en cuatro píxeles "
       "concretos", ok_v5)


# ── V6 GUARDA: fondo None ───────────────────────────────────────────────────
print()
print("V6 GUARDA — fondo=None debe lanzar RuntimeError")
print("  Cualquier excepción que NO sea RuntimeError cuenta como FALLO: un")
print("  AttributeError al pedirle .shape a None pasaría por 'lanzó algo'")
print("  sin ser la guarda que se está probando.")

ok_v6 = False
det_v6 = "no lanzó nada — la guarda no está haciendo su trabajo"
try:
    visual.rgba_celda(None, cam, LUT, ALFA, calculado=True)
except RuntimeError as e:
    ok_v6 = True
    det_v6 = f"RuntimeError: {e}"
except Exception as e:
    det_v6 = f"lanzó {type(e).__name__}, NO RuntimeError: {e}"
print(f"  {det_v6}")
anotar("V6 guarda: fondo None lanza RuntimeError", ok_v6)


# ── V7 GUARDA: fondo NO cuadrado ────────────────────────────────────────────
print()
print("V7 GUARDA — fondo (4,5), NO cuadrado, debe lanzar RuntimeError")
print("  H != W a propósito, por la misma razón que en el arnés del fondo:")
print("  con un fondo cuadrado este modo de fallo no existe y la guarda no")
print("  se podría ejercitar. textura_negra construye n×n, mientras que")
print("  componer_celda y tensor_a_fondo son generales en (H,W): sin esta")
print("  guarda saldría una textura de 4·4·4 valores en vez de 4·5·4, y Dear")
print("  PyGui la pintaría como basura sin protestar.")

f_v7 = np.full((4, 5), 0.5, dtype=np.float32)
ok_v7 = False
det_v7 = "no lanzó nada — la guarda no está haciendo su trabajo"
try:
    visual.rgba_celda(f_v7, None, LUT, ALFA, calculado=False)
except RuntimeError as e:
    ok_v7 = True
    det_v7 = f"RuntimeError: {e}"
except Exception as e:
    det_v7 = f"lanzó {type(e).__name__}, NO RuntimeError: {e}"
print(f"  {det_v7}")
anotar("V7 guarda: fondo no cuadrado lanza RuntimeError", ok_v7)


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
