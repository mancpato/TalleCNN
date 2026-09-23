"""
experimentos/verificar_56_costo.py — TalleCNN
Arnés de las funciones PURAS de la pestaña "Costo" de Panel 4 (§5.6): las tres
que calculan —visual.tiempo_epoca_medio, visual.tiempo_total_s y
visual.gap_accuracy— y las cuatro que formatean. Re-ejecutable, por consola,
SIN Dear PyGui, SIN ventana y SIN torch.

Invocación, desde la RAÍZ del proyecto:
    PYTHONPATH=. python experimentos/verificar_56_costo.py
o, con el entorno sin activar:
    PYTHONPATH=. conda run --no-capture-output -n tallecnn \
        python experimentos/verificar_56_costo.py

Salida: código 0 si TODAS las verificaciones pasan, 1 en cualquier otro caso.

POR QUÉ ESTO SE VERIFICA Y EL DIBUJO NO. Dónde caen las tarjetas, si el scroll
hace falta y desde cuántos modelos, si las pestañas se leen: todo eso es fallo
VISIBLE y se mira abriendo el programa. Una media sobre la ventana equivocada,
una resta con los términos cambiados o un cero donde debería decir "no hay
dato" corren limpio y escriben en la tarjeta un número que nadie sabría
distinguir del correcto.

QUÉ SE COMPRUEBA
  V1 — tiempo_epoca_medio: media de las ÚLTIMAS `ventana` épocas, y de las que
       haya si el modelo tiene menos.
  V2 — tiempo_total_s: suma del historial COMPLETO, no de la ventana.
  V3 — gap_accuracy: accuracy_train menos accuracy_test de la ÚLTIMA época, en
       los dos signos, y None si accuracy_train es None (el modelo entrenado
       sin lotes_medicion, D167).
  V4 — historial VACÍO: las tres dan None y sus formateadores dan
       TEXTO_ACCURACY_SIN_DATOS, sin excepción y sin cero (D170).
  CN — CONTROL NEGATIVO: las implementaciones ingenuas de las dos funciones de
       tiempo, sobre un historial vacío, dan `sum([]) == 0.0` —que se dibuja
       como "0 s", un número perfectamente plausible y falso— y una división
       entre cero. Sin esto, V4 no probaría nada: no se sabría si el "-" que
       devuelve es una decisión o el único resultado posible.

ENTRADAS SINTÉTICAS: modelo_dict mínimos escritos a mano, con solo los campos
que estas funciones leen. Ni redes, ni optimizadores, ni dataset.

LOS VALORES ESTÁN ELEGIDOS PARA CALCULARLOS SIN LA FUNCIÓN:

    modelo M1, historial de cinco épocas, tiempo_epoca_s 1, 2, 3, 4 y 5
      tiempo_epoca_medio(ventana=3) = (3+4+5)/3 = 4.0     <- NO (1+..+5)/5 = 3.0
      tiempo_total_s                = 1+2+3+4+5  = 15.0   <- NO la ventana
      gap_accuracy  = 0.92 - 0.84 = +0.08  ->  "+8.0%"

  La media de la ventana (4.0) y la del historial entero (3.0) son DISTINTAS a
  propósito: una función que promediara todo el historial pasaría inadvertida
  si coincidieran. Y el total (15.0) no es ninguna de las dos.

    modelo M2, una sola época: media = total = 2.5, gap = 0.80-0.86 = -0.06
      -> "-6.0%", con el signo negativo, que es el caso raro (subajuste).

Ningún veredicto está cableado a True. Los valores esperados son ABSOLUTOS.
"""

import math

import config
import visual


VEREDICTOS = {}
VENTANA = 3
TOL = 1e-12


def anotar(clave, ok, detalle=""):
    """Registra el veredicto de una verificación para el resumen final."""
    VEREDICTOS[clave] = (bool(ok), detalle)
    print(f"  → {clave}: {'PASA' if ok else 'FALLA'}"
          f"{'  ' + detalle if detalle else ''}")


def modelo_falso(etiqueta, epocas, acc_train, acc_test, n_params=63000):
    """Un modelo_dict MÍNIMO: solo los campos que leen las funciones bajo
    prueba. `epocas` es la lista de tiempo_epoca_s; accuracy_train y
    accuracy_test solo importan en la ÚLTIMA época, así que las anteriores
    llevan señuelos que una función que mirase historial[0] delataría."""
    historial = []
    for i, t in enumerate(epocas):
        ultima = (i == len(epocas) - 1)
        historial.append({
            "epoca": i + 1,
            "tiempo_epoca_s": t,
            "accuracy_train": acc_train if ultima else 0.111,
            "accuracy_test": acc_test if ultima else 0.222,
        })
    return {"etiqueta": etiqueta, "n_params": n_params,
            "historial": historial}


M1 = modelo_falso("M1", [1.0, 2.0, 3.0, 4.0, 5.0], 0.92, 0.84, n_params=63000)
M2 = modelo_falso("M2", [2.5], 0.80, 0.86, n_params=119400)
VACIO = {"etiqueta": "M0", "n_params": 4200, "historial": []}
SIN_MEDIR = modelo_falso("M3", [1.0], None, 0.84)


print("=" * 78)
print(f"V1 — tiempo_epoca_medio: media de las últimas {VENTANA} épocas")
print("=" * 78)

m1 = visual.tiempo_epoca_medio(M1, VENTANA)
m2 = visual.tiempo_epoca_medio(M2, VENTANA)
print(f"  M1, tiempos {[h['tiempo_epoca_s'] for h in M1['historial']]}")
print(f"     esperado 4.0  (=(3+4+5)/3)   obtenido {m1!r}")
print(f"     control: la media del historial ENTERO sería 3.0, y no es esto")
print(f"  M2, una sola época: esperado 2.5   obtenido {m2!r}")
print(f"  formateado: {visual.formatear_tiempo_epoca(m1)!r} y "
      f"{visual.formatear_tiempo_epoca(m2)!r}")
anotar("V1 D169: media de la ventana, no del historial entero, y con menos "
       "épocas que la ventana usa las que hay",
       math.isclose(m1, 4.0, rel_tol=0.0, abs_tol=TOL)
       and math.isclose(m2, 2.5, rel_tol=0.0, abs_tol=TOL)
       and visual.formatear_tiempo_epoca(m1) == "4.0 s"
       and visual.formatear_tiempo_epoca(m2) == "2.5 s")


print()
print("=" * 78)
print("V2 — tiempo_total_s: suma del historial completo")
print("=" * 78)

t1 = visual.tiempo_total_s(M1)
t2 = visual.tiempo_total_s(M2)
print(f"  M1: esperado 15.0  (=1+2+3+4+5)   obtenido {t1!r}")
print(f"     control: la ventana sumaría 12.0 y la media daría 4.0; ninguna "
      f"es esto")
print(f"  M2: esperado 2.5   obtenido {t2!r}")
print(f"  formateado: {visual.formatear_tiempo_total(t1)!r} y "
      f"{visual.formatear_tiempo_total(t2)!r}")
anotar("V2 D169: suma del historial completo, distinta de la ventana y de su "
       "media",
       math.isclose(t1, 15.0, rel_tol=0.0, abs_tol=TOL)
       and math.isclose(t2, 2.5, rel_tol=0.0, abs_tol=TOL)
       and visual.formatear_tiempo_total(t1) == "15 s")


print()
print("=" * 78)
print("V3 — gap_accuracy: train menos test de la ÚLTIMA época, con signo")
print("=" * 78)

g1 = visual.gap_accuracy(M1)
g2 = visual.gap_accuracy(M2)
g3 = visual.gap_accuracy(SIN_MEDIR)
print(f"  M1: 0.92 - 0.84 = +0.08   obtenido {g1!r}   -> "
      f"{visual.formatear_gap(g1)!r}")
print(f"  M2: 0.80 - 0.86 = -0.06   obtenido {g2!r}   -> "
      f"{visual.formatear_gap(g2)!r}")
print(f"  control del orden: al revés daría -0.08, y del índice: los señuelos "
      f"de historial[0] darían 0.111-0.222 = -0.111")
print(f"  M3, accuracy_train=None (entrenado sin lotes_medicion): "
      f"{g3!r} -> {visual.formatear_gap(g3)!r}")
anotar("V3 D169: la resta en el orden correcto, sobre la última época, en los "
       "dos signos, y None si accuracy_train no se midió",
       math.isclose(g1, 0.08, rel_tol=0.0, abs_tol=1e-12)
       and math.isclose(g2, -0.06, rel_tol=0.0, abs_tol=1e-12)
       and visual.formatear_gap(g1) == "+8.0%"
       and visual.formatear_gap(g2) == "-6.0%"
       and g3 is None
       and visual.formatear_gap(g3) == config.TEXTO_ACCURACY_SIN_DATOS)


print()
print("=" * 78)
print('V4 — historial VACÍO: None en las tres, y "-" al formatear (D170)')
print("=" * 78)

sin_dato = config.TEXTO_ACCURACY_SIN_DATOS
try:
    v_med = visual.tiempo_epoca_medio(VACIO, VENTANA)
    v_tot = visual.tiempo_total_s(VACIO)
    v_gap = visual.gap_accuracy(VACIO)
    excepcion = None
except Exception as e:                      # se anota, no se propaga
    v_med = v_tot = v_gap = "EXCEPCIÓN"
    excepcion = repr(e)
print(f"  excepción: {excepcion}")
print(f"  tiempo_epoca_medio -> {v_med!r}   tiempo_total_s -> {v_tot!r}   "
      f"gap_accuracy -> {v_gap!r}")
textos = (visual.formatear_tiempo_epoca(v_med if excepcion is None else None),
          visual.formatear_tiempo_total(v_tot if excepcion is None else None),
          visual.formatear_gap(v_gap if excepcion is None else None))
print(f"  formateados: {textos}   esperado los tres {sin_dato!r}")
# n_params NO depende del historial: la cuarta tarjeta sí tiene algo que decir.
p_vacio = visual.formatear_parametros(VACIO["n_params"])
print(f'  y "parámetros" del mismo modelo sin épocas: {p_vacio!r} '
      f"(4200 -> 4 K, redondeado al millar)")
anotar("V4 D170: con el historial vacío las tres dan None sin excepción, los "
       'tres formatos dan "-", y "parámetros" sigue dando su número',
       excepcion is None
       and v_med is None and v_tot is None and v_gap is None
       and textos == (sin_dato, sin_dato, sin_dato)
       and p_vacio == "4 K")


print()
print("=" * 78)
print("CN — CONTROL NEGATIVO: lo que darían las versiones ingenuas")
print("=" * 78)
print("  Si tiempo_total_s fuera un sum() a secas sobre el historial vacío,")
print("  daría 0.0, que se dibuja como un tiempo perfectamente plausible; y")
print("  si tiempo_epoca_medio dividiera sin comprobar, reventaría. Ninguno")
print("  de los dos es el \"-\" que V4 exige, así que V4 no pasa por")
print("  construcción: distingue una decisión de un accidente.")

ingenuo_total = sum(h["tiempo_epoca_s"] for h in VACIO["historial"])
print(f"  sum() ingenuo sobre historial vacío = {ingenuo_total!r}   y se "
      f"dibujaría como {visual.formatear_tiempo_total(ingenuo_total)!r}")
try:
    ultimas = VACIO["historial"][-VENTANA:]
    ingenua_media = sum(h["tiempo_epoca_s"] for h in ultimas) / len(ultimas)
    fallo_media = None
except ZeroDivisionError as e:
    ingenua_media = None
    fallo_media = repr(e)
print(f"  media ingenua sobre historial vacío: {fallo_media or ingenua_media}")
cero_es_plausible = (visual.formatear_tiempo_total(ingenuo_total) != sin_dato)
anotar("CN: la versión ingenua da 0.0 —que se dibuja como un tiempo real— y "
       "una división entre cero; ninguna da el guion, así que V4 discrimina",
       ingenuo_total == 0.0 and cero_es_plausible
       and fallo_media is not None)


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
