"""
experimentos/verificar_43b_fondo.py — TalleCNN
Arnés de verificación de datos.tensor_a_fondo (§4.3.b, D72), re-ejecutable,
todo por consola, SIN Dear PyGui, SIN ventana y SIN entrenar.

Invocación, desde la RAÍZ del proyecto:
    PYTHONPATH=. python experimentos/verificar_43b_fondo.py
o, con el entorno sin activar:
    PYTHONPATH=. conda run -n tallecnn python experimentos/verificar_43b_fondo.py

Salida: código 0 si TODAS las verificaciones pasan, 1 en cualquier otro caso.

TENSORES SINTÉTICOS, construidos aquí mismo. No se descarga ningún dataset y
no se toca el motor. Ése es el punto entero de D72: la rama de TRES CANALES
vivía dentro del andamio de §4.3.a y solo podía ejercitarse arrancando la
aplicación con SVHN, así que nunca se ejercitó (I15). V2 es su primera
ejecución real en el proyecto.

RELACIÓN CON experimentos/verificar_desnormalizar.py
====================================================
Ese arnés verifica `datos.desnormalizar` sobre tensores REALES de
Fashion-MNIST y SVHN: ida y vuelta, mu/sigma equivocados de longitud
correcta, la guarda de longitud, el broadcasting por canal, los rangos antes
y después, y las formas 3D/4D. Éste verifica otra unidad,
`datos.tensor_a_fondo`, y el criterio NO es "no repetir hipótesis": una
prueba tiene que fallar cuando SU unidad se rompe, así que los valores
esperados de aquí se calculan A MANO, en este archivo, sin delegar en la
otra unidad ni en la otra corrida.

Lo que sí queda deliberadamente FUERA son las guardas propias de
`desnormalizar` —dimensión distinta de 3 o 4, y batch distinto de 1 en cuatro
dimensiones—, que no pertenecen a esta función: `tensor_a_fondo` se las
delega a propósito para no duplicarlas.

V4 es la excepción declarada: llama a `desnormalizar` a propósito, para
demostrar que ELLA no recorta y que el recorte pertenece a la función nueva.
Ese uso es la verificación misma, no un atajo — sin él, V4 pasaría igual el
día que alguien metiera un clamp en `desnormalizar`, y el reparto de
responsabilidades que documenta su docstring habría dejado de ser cierto sin
que nada avisara.

Ningún veredicto está cableado a True. Los valores esperados son ABSOLUTOS.

LOS DOS CONTROLES NEGATIVOS
===========================
Un 6/6 no distingue por sí solo "el arnés comprueba y el código pasa" de "el
arnés está cableado a verde". Lo que los separa es romper el código a
propósito y ver caer lo que tiene que caer. Aquí hacen falta DOS roturas, y la
segunda no es un adorno: la primera no llega a ejercitar el mecanismo que se
quiere demostrar.

(1) MUTANTE QUE CAMBIA LA FORMA: `permute(2, 1, 0)` en vez de
    `permute(1, 2, 0)`, que devuelve (W,H,C) = (5,4,3). Caen V1, V2 y V3 —
    pero las TRES por la comprobación de forma, y ninguna llega a comparar un
    solo valor. El delator es el resumen de V2, que sale con "peor desvío =
    0.000e+00": no midió nada, cortocircuitó antes. Este control NO demuestra
    que el mecanismo de comparación por PÍXELES de V3 funcione, porque ese
    mecanismo no llega a correr.

(2) MUTANTE QUE CONSERVA LA FORMA: `flip(1).permute(1, 2, 0)`, que voltea las
    filas y devuelve (4,5,3), la forma correcta. Cae V3 y SOLO V3, por los
    cinco píxeles, con valores medidos: 0.15 donde se esperaba 0.00, 0.13
    frente a 0.08, 0.01 frente a 0.16, 0.53 frente a 0.48 y 0.24 frente a
    0.39. V1 pasa porque la forma es correcta, y V2 pasa porque sus canales
    son uniformes en el espacio y un volteo de filas no los mueve — su peor
    desvío sigue en 5.960e-08, prueba de que esta vez sí midió valores.

    Éste es el control que demuestra que la comparación por píxeles
    discrimina, y es la razón por la que V3 compara PÍXELES CONCRETOS y no
    medias por canal como hacía la verificación equivalente de §4.3.a: una
    media es invariante a un volteo de filas y este mutante habría pasado
    inadvertido.
"""

import numpy as np
import torch

import datos


TOL = 1e-6

VEREDICTOS = {}


def anotar(clave, ok, detalle=""):
    """Registra el veredicto de una verificación para el resumen final."""
    VEREDICTOS[clave] = (bool(ok), detalle)
    print(f"  → {clave}: {'PASA' if ok else 'FALLA'}"
          f"{'  ' + detalle if detalle else ''}")


print("=" * 78)
print("verificar_43b_fondo — datos.tensor_a_fondo (§4.3.b, D72)")
print("tensores SINTÉTICOS, sin dataset y sin entrenar")
print("=" * 78)


# ── V1 FORMA ────────────────────────────────────────────────────────────────
print()
print("V1 FORMA — (1,H,W) → (H,W) y (3,H,W) → (H,W,3); float32, contiguo, [0,1]")

H, W = 4, 5
# H y W son DISTINTOS a propósito. Un mutante que intercambiara filas por
# columnas CONSERVANDO la forma solo es posible con un tensor cuadrado, así
# que elegir H != W hace ese modo de fallo IMPOSIBLE en vez de dejarlo sin
# detectar: con (4,5) la transposición sale (5,4) y la comprobación de forma
# la caza de inmediato.
#
# NO "simplificar" el arnés a un tensor cuadrado. Se perdería esa propiedad
# sin que nada avisara: el arnés seguiría dando 6/6 y una transposición
# espacial pasaría a depender solo de que los cinco píxeles de V3 la pillen.

# mu=0.5, sigma=0.25 sobre valores en [-2, 2] deja la salida justo en [0, 1]:
# nada se recorta, así que V1 mide la conversión y no el clamp.
t_1c = torch.linspace(-2.0, 2.0, H * W, dtype=torch.float32).reshape(1, H, W)
t_3c = torch.linspace(-2.0, 2.0, 3 * H * W,
                      dtype=torch.float32).reshape(3, H, W)

f_1c = datos.tensor_a_fondo(t_1c, (0.5,), (0.25,))
f_3c = datos.tensor_a_fondo(t_3c, (0.5, 0.5, 0.5), (0.25, 0.25, 0.25))

ok_forma_1 = (f_1c.shape == (H, W))
ok_forma_3 = (f_3c.shape == (H, W, 3))
ok_dtype = (f_1c.dtype == np.float32 and f_3c.dtype == np.float32)
ok_contig = (f_1c.flags["C_CONTIGUOUS"] and f_3c.flags["C_CONTIGUOUS"])
ok_rango = (f_1c.min() >= 0.0 and f_1c.max() <= 1.0
            and f_3c.min() >= 0.0 and f_3c.max() <= 1.0)
print(f"  1 canal:  forma {f_1c.shape} (esperada {(H, W)})   "
      f"dtype {f_1c.dtype}   contiguo {f_1c.flags['C_CONTIGUOUS']}   "
      f"rango [{f_1c.min():.6f}, {f_1c.max():.6f}]")
print(f"  3 canales: forma {f_3c.shape} (esperada {(H, W, 3)})   "
      f"dtype {f_3c.dtype}   contiguo {f_3c.flags['C_CONTIGUOUS']}   "
      f"rango [{f_3c.min():.6f}, {f_3c.max():.6f}]")
anotar("V1 forma: formas correctas, float32, contiguo y dentro de [0,1]",
       ok_forma_1 and ok_forma_3 and ok_dtype and ok_contig and ok_rango)


# ── V2 TRES CANALES — LA QUE CIERRA I15 ─────────────────────────────────────
print()
print("V2 TRES CANALES — primera ejecución real de esta rama (I15)")
print("  Un valor DISTINTO por canal y un mu/sigma DISTINTO por canal: con")
print("  los tres iguales, un broadcasting escalar o un canal cruzado daría")
print("  exactamente el mismo resultado que la versión correcta.")

VALORES = (-1.0, 0.0, 1.5)
MU_V2 = (0.30, 0.50, 0.40)
SIGMA_V2 = (0.20, 0.10, 0.20)
# Calculados a mano, fuera del código: mu[c] + sigma[c]*valor[c]
#   canal 0: 0.30 + 0.20·(-1.0) = 0.10
#   canal 1: 0.50 + 0.10·( 0.0) = 0.50
#   canal 2: 0.40 + 0.20·( 1.5) = 0.70
ESPERADOS_V2 = (0.10, 0.50, 0.70)

t_v2 = torch.zeros(3, H, W, dtype=torch.float32)
for c, v in enumerate(VALORES):
    t_v2[c] = v
f_v2 = datos.tensor_a_fondo(t_v2, MU_V2, SIGMA_V2)

ok_v2 = (f_v2.shape == (H, W, 3))
peor_v2 = 0.0
if ok_v2:
    for c, esperado in enumerate(ESPERADOS_V2):
        plano = f_v2[:, :, c]
        d = float(np.abs(plano - esperado).max())
        peor_v2 = max(peor_v2, d)
        uniforme = bool(np.all(plano == plano.flat[0]))
        print(f"  canal {c}: valor={VALORES[c]:>5}  mu={MU_V2[c]}  "
              f"sigma={SIGMA_V2[c]}  →  {plano.flat[0]:.6f}   "
              f"esperado {esperado:.6f}   max|dif| = {d:.3e}   "
              f"uniforme={uniforme}")
        ok_v2 &= (d <= TOL) and uniforme
else:
    print(f"  forma {f_v2.shape}, esperada {(H, W, 3)} — no se puede indexar")
anotar("V2 tres canales: cada canal lleva SU valor con SU mu y SU sigma",
       ok_v2, f"peor desvío={peor_v2:.3e}")


# ── V3 ORDEN DE LOS EJES ────────────────────────────────────────────────────
print()
print("V3 EJES — patrón espacialmente ASIMÉTRICO, píxeles CONCRETOS")
print("  Deliberadamente NO se comparan medias por canal, que es lo que hacía")
print("  la verificación equivalente de §4.3.a: una media es invariante a una")
print("  transposición espacial y no la detectaría. Un valor en una (fila,")
print("  columna) concreta sí.")

# tensor[c,i,j] = (c*20 + i*5 + j) / 100 → valores 0.00 .. 0.59, dentro de
# [0,1] con mu=0 y sigma=1, de modo que nada se recorta y lo único que se
# mide es dónde acabó cada píxel.
t_v3 = torch.zeros(3, H, W, dtype=torch.float32)
for c in range(3):
    for i in range(H):
        for j in range(W):
            t_v3[c, i, j] = (c * 20 + i * 5 + j) / 100.0
f_v3 = datos.tensor_a_fondo(t_v3, (0.0, 0.0, 0.0), (1.0, 1.0, 1.0))

# Esperados calculados a mano con la misma fórmula, no leídos del tensor.
# (1,3) y (3,1) están elegidos como par: una transposición espacial los
# intercambia, 0.08 ↔ 0.16.
PIXELES_V3 = [
    ((0, 0, 0), 0.00),
    ((1, 3, 0), 0.08),
    ((3, 1, 0), 0.16),
    ((1, 3, 2), 0.48),
    ((3, 4, 1), 0.39),
]
ok_v3 = (f_v3.shape == (H, W, 3))
if not ok_v3:
    print(f"  forma {f_v3.shape}, esperada {(H, W, 3)} — la reordenación de "
          f"ejes está mal y no se puede indexar por (fila, columna, canal)")
else:
    for (i, j, c), esperado in PIXELES_V3:
        obtenido = float(f_v3[i, j, c])
        d = abs(obtenido - esperado)
        ok_p = (d <= TOL)
        ok_v3 &= ok_p
        print(f"  salida[fila={i}, col={j}, canal={c}] = {obtenido:.6f}   "
              f"esperado {esperado:.6f}{'' if ok_p else '   ← DISCREPA'}")
anotar("V3 ejes: cinco píxeles concretos caen donde deben", ok_v3)


# ── V4 EL RECORTE ES DE ESTA FUNCIÓN ────────────────────────────────────────
print()
print("V4 RECORTE — se sale de [0,1] POR LOS DOS LADOS")
print("  La segunda mitad de esta prueba llama a desnormalizar A PROPÓSITO:")
print("  sin ella, V4 pasaría igual el día que alguien metiera un clamp en")
print("  desnormalizar, y el reparto de responsabilidades dejaría de ser")
print("  cierto sin que nada avisara.")

MU_V4, SIGMA_V4 = (0.5,), (1.0,)
t_v4 = torch.tensor([[[-1.00, -0.75, 0.00],
                      [0.25, 0.50, 0.75],
                      [1.00, 0.90, -0.90]]], dtype=torch.float32)
# A mano: 0.5 + 1.0·t  →  mínimo 0.5 - 1.00 = -0.50 ; máximo 0.5 + 1.00 = 1.50
CRUDO_MIN_V4, CRUDO_MAX_V4 = -0.50, 1.50

f_v4 = datos.tensor_a_fondo(t_v4, MU_V4, SIGMA_V4)
crudo_v4 = datos.desnormalizar(t_v4, MU_V4, SIGMA_V4)
c_min, c_max = float(crudo_v4.min()), float(crudo_v4.max())

ok_dentro = (f_v4.min() >= 0.0 and f_v4.max() <= 1.0)
ok_toca = (abs(float(f_v4.min())) <= TOL and abs(float(f_v4.max()) - 1.0) <= TOL)
ok_crudo = (abs(c_min - CRUDO_MIN_V4) <= TOL
            and abs(c_max - CRUDO_MAX_V4) <= TOL)
ok_sale = (c_min < 0.0 and c_max > 1.0)
print(f"  tensor_a_fondo → rango [{f_v4.min():.6f}, {f_v4.max():.6f}]   "
      f"(se exige dentro de [0,1], y que TOQUE los dos extremos)")
print(f"  desnormalizar  → rango [{c_min:.6f}, {c_max:.6f}]   "
      f"esperado [{CRUDO_MIN_V4:.6f}, {CRUDO_MAX_V4:.6f}] — SÍ se sale, "
      f"por los dos lados")
anotar("V4 recorte: la salida cae en [0,1] y desnormalizar NO recorta",
       ok_dentro and ok_toca and ok_crudo and ok_sale)


# ── V5 GUARDA ───────────────────────────────────────────────────────────────
print()
print("V5 GUARDA — un tensor de 2 canales debe lanzar RuntimeError")
print("  mu y sigma van de longitud 2 A PROPÓSITO: con longitud 1 saltaría")
print("  antes la guarda de desnormalizar y estaríamos probando la guarda")
print("  equivocada. Cualquier excepción que NO sea RuntimeError cuenta")
print("  como FALLO, no como pase.")

t_v5 = torch.zeros(2, H, W, dtype=torch.float32)
ok_v5 = False
det_v5 = "no lanzó nada — la guarda no está haciendo su trabajo"
try:
    datos.tensor_a_fondo(t_v5, (0.5, 0.5), (0.25, 0.25))
except RuntimeError as e:
    ok_v5 = True
    det_v5 = f"RuntimeError: {e}"
except Exception as e:
    det_v5 = f"lanzó {type(e).__name__}, NO RuntimeError: {e}"
print(f"  {det_v5}")
anotar("V5 guarda: 2 canales lanzan RuntimeError", ok_v5)


# ── V6 VALOR ABSOLUTO ───────────────────────────────────────────────────────
print()
print("V6 VALOR — un canal, píxeles concretos contra tensor·sigma + mu")

MU_V6, SIGMA_V6 = (0.25,), (0.5,)
t_v6 = torch.tensor([[[-0.5, 0.0, 0.5],
                      [1.0, 1.5, -0.4]]], dtype=torch.float32)
# A mano: 0.25 + 0.5·t, nada se recorta porque todo cae dentro de [0,1]
#   (0,0): 0.25 + 0.5·(-0.5) = 0.00     (0,2): 0.25 + 0.5·( 0.5) = 0.50
#   (1,1): 0.25 + 0.5·( 1.5) = 1.00     (1,2): 0.25 + 0.5·(-0.4) = 0.05
PIXELES_V6 = [((0, 0), 0.00), ((0, 2), 0.50), ((1, 1), 1.00), ((1, 2), 0.05)]

f_v6 = datos.tensor_a_fondo(t_v6, MU_V6, SIGMA_V6)
ok_v6 = (f_v6.shape == (2, 3))
if not ok_v6:
    print(f"  forma {f_v6.shape}, esperada (2, 3)")
else:
    for (i, j), esperado in PIXELES_V6:
        obtenido = float(f_v6[i, j])
        d = abs(obtenido - esperado)
        ok_p = (d <= TOL)
        ok_v6 &= ok_p
        print(f"  salida[{i}, {j}] = {obtenido:.6f}   esperado "
              f"{esperado:.6f}   |dif| = {d:.3e}"
              f"{'' if ok_p else '   ← DISCREPA'}")
anotar("V6 valor: los cuatro píxeles valen tensor·sigma + mu", ok_v6)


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
