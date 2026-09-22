"""
experimentos/verificar_55_panel4.py — TalleCNN
Arnés de las dos funciones PURAS de Panel 4 (§5.5): visual.modelos_convergidos
y visual.estadisticas_panel4. Re-ejecutable, por consola, SIN Dear PyGui y SIN
ventana.

Invocación, desde la RAÍZ del proyecto:
    PYTHONPATH=. python experimentos/verificar_55_panel4.py
o, con el entorno sin activar:
    PYTHONPATH=. conda run --no-capture-output -n tallecnn \
        python experimentos/verificar_55_panel4.py

Salida: código 0 si TODAS las verificaciones pasan, 1 en cualquier otro caso.

POR QUÉ ESTO SE VERIFICA Y EL DIBUJO NO. Las tarjetas de §10.1 —dónde caen,
si el texto cabe, de qué color son— son fallo VISIBLE y se miran abriendo el
programa. El CÁLCULO no: un promedio sobre la población equivocada corre
limpio, no lanza, y escribe en la tarjeta un número perfectamente plausible.
Ese es el fallo que este arnés busca.

QUÉ SE COMPRUEBA
  V1 — el filtro de D165 deja fuera EXACTAMENTE a los tres estados no
       convergidos: "activo", "no_convergido" y "divergente".
  V2 — los nueve campos de EstadisticasPanel4 coinciden con lo calculado a
       mano sobre esa misma lista.
  V3 — con la lista vacía, los siete campos que dependen de un promedio son
       None, n_convergidos es 0 y n_total es el que pasó quien llamó.
  CN — CONTROL NEGATIVO: las mismas estadísticas con UN modelo de más, el
       no convergido, tienen que salir DISTINTAS en los seis campos de
       promedio y mediana. Si salieran iguales, V2 no estaría comprobando
       nada: pasaría igual con el filtro de D165 que con el de Panel 2
       (D132), que es el error concreto que se teme.

ENTRADAS SINTÉTICAS: cinco modelo_dict mínimos escritos a mano, con solo los
campos que estas dos funciones leen. No se carga dataset, no se genera enjambre
real, no se entrena y no se importa torch.

LOS VALORES ESTÁN ELEGIDOS PARA PODER CALCULARLOS SIN LA FUNCIÓN, y los
esperados de abajo son los números a mano, no lo que devuelva el código:

    convergidos      acc     J_test   epoca_final
    K1              0.86      0.300        18
    K2              0.90      0.340        22
    media           0.88      0.320    mediana 20.0   (par: la media de 18 y 22)
    sigma (ddof=0)  0.02      0.020    rango 18..22

  sigma = raiz( ((x1-m)^2 + (x2-m)^2) / 2 ), con las dos desviaciones iguales
  a 0.02 y a 0.020: la poblacional es exactamente esa desviación. La MUESTRAL
  (ddof=1) daría 0.0283 y 0.0283, así que este arnés también discrimina el
  ddof, que es la decisión que §5.5 dejó fijada en 0.

EL HISTORIAL DE CADA MODELO TIENE TRES ÉPOCAS Y LAS DOS PRIMERAS SON SEÑUELOS,
con valores que no se parecen a los finales: una función que leyera
historial[0] en vez de historial[-1] daría números muy distintos y V2 lo vería.

⚠️ LO QUE ESTE ARNÉS NO CUBRE: nada de lo que se dibuja. No comprueba el
formato de las cadenas (ui._textos_panel4), ni que las tarjetas quepan, ni que
sincronizar_panel4 se llame. Eso es pantalla.

Ningún veredicto está cableado a True. Los valores esperados son ABSOLUTOS.
"""

import math

import visual


VEREDICTOS = {}


def anotar(clave, ok, detalle=""):
    """Registra el veredicto de una verificación para el resumen final."""
    VEREDICTOS[clave] = (bool(ok), detalle)
    print(f"  → {clave}: {'PASA' if ok else 'FALLA'}"
          f"{'  ' + detalle if detalle else ''}")


def modelo_falso(etiqueta, estado, acc, j_test, epoca_final):
    """Un modelo_dict MÍNIMO: solo los campos que leen las dos funciones bajo
    prueba. Las dos primeras épocas del historial son señuelos."""
    return {
        "etiqueta": etiqueta,
        "estado": estado,
        "epoca_final": epoca_final,
        "historial": [
            {"accuracy_test": 0.111, "J_test": 7.777},
            {"accuracy_test": 0.222, "J_test": 6.666},
            {"accuracy_test": acc,   "J_test": j_test},
        ],
    }


# Cinco modelos, uno por cada estado que marca enjambre.py y dos convergidos,
# para que la mediana de épocas caiga entre dos valores.
K1 = modelo_falso("K1", "convergido",    0.86,  0.300, 18)
K2 = modelo_falso("K2", "convergido",    0.90,  0.340, 22)
K3 = modelo_falso("K3", "activo",        0.50,  1.000, None)
K4 = modelo_falso("K4", "no_convergido", 0.70,  0.800, 30)
K5 = modelo_falso("K5", "divergente",    0.05, 99.000, 4)
TODOS = [K1, K3, K2, K5, K4]     # desordenados a propósito
N_TOTAL = len(TODOS)

# Los números a mano. Ver la tabla de la cabecera.
ESPERADO = {
    "n_convergidos": 2,
    "n_total": 5,
    "acc_media": 0.88,
    "acc_sigma": 0.02,
    "j_media": 0.320,
    "j_sigma": 0.020,
    "epocas_mediana": 20.0,
    "epocas_min": 18,
    "epocas_max": 22,
}
TOL = 1e-12


print("=" * 78)
print("V1 — el filtro de D165: solo los convergidos")
print("=" * 78)

filtrados = visual.modelos_convergidos(TODOS)
etiquetas = [m["etiqueta"] for m in filtrados]
fuera = [m["etiqueta"] for m in TODOS if m not in filtrados]
estados_fuera = sorted(m["estado"] for m in TODOS if m not in filtrados)
print(f"  entran: {etiquetas}")
print(f"  quedan fuera: {fuera}  con estados {estados_fuera}")
anotar("V1 D165: entran K1 y K2, y quedan fuera activo, no_convergido y "
       "divergente",
       etiquetas == ["K1", "K2"]
       and estados_fuera == ["activo", "divergente", "no_convergido"])


print()
print("=" * 78)
print("V2 — los nueve campos, contra los números a mano")
print("=" * 78)

est = visual.estadisticas_panel4(filtrados, N_TOTAL)
campos_ok = {}
for campo, esperado in ESPERADO.items():
    obtenido = getattr(est, campo)
    ok = (obtenido == esperado if isinstance(esperado, int)
          else math.isclose(obtenido, esperado, rel_tol=0.0, abs_tol=TOL))
    campos_ok[campo] = ok
    print(f"  {campo:<16} esperado {esperado!r:<8} obtenido {obtenido!r:<24}"
          f" {'ok' if ok else 'NO'}")
anotar("V2 §10.1: los nueve campos de EstadisticasPanel4 coinciden con lo "
       "calculado a mano", all(campos_ok.values()))


print()
print("=" * 78)
print("V3 — sin convergidos: los siete promedios en None")
print("=" * 78)

vacio = visual.estadisticas_panel4([], 4)
en_none = [c for c in ESPERADO if c not in ("n_convergidos", "n_total")]
todos_none = all(getattr(vacio, c) is None for c in en_none)
print(f"  {vacio}")
print(f"  los siete campos de promedio en None: {todos_none}")
anotar("V3: con la lista vacía, n_convergidos=0, n_total el que se pasó, y "
       "los siete campos de promedio en None",
       todos_none and vacio.n_convergidos == 0 and vacio.n_total == 4)


print()
print("=" * 78)
print("CN — CONTROL NEGATIVO: con el no convergido dentro, todo cambia")
print("=" * 78)
print("  Si D165 se relajara a la regla de Panel 2 (D132) y dejara entrar a")
print("  los no convergidos, K4 entraría en el promedio. Los seis campos de")
print("  promedio y mediana TIENEN que salir distintos: si no, V2 pasaría")
print("  igual con el filtro bien y con el filtro mal.")

contaminado = visual.estadisticas_panel4(filtrados + [K4], N_TOTAL)
seis = ("acc_media", "acc_sigma", "j_media", "j_sigma",
        "epocas_mediana", "epocas_max")
distintos = {}
for campo in seis:
    bueno, malo = getattr(est, campo), getattr(contaminado, campo)
    distintos[campo] = not math.isclose(bueno, malo, rel_tol=0.0, abs_tol=TOL)
    print(f"  {campo:<16} con D165 {bueno!r:<24} con K4 dentro {malo!r:<24}"
          f" {'difiere' if distintos[campo] else 'IGUAL'}")
# Dos de ellos también se calculan a mano, para que el control negativo no se
# limite a "es distinto": accs [0.86, 0.90, 0.70] dan 0.82 de media, y las
# épocas [18, 22, 30] dan 22.0 de mediana.
media_a_mano = math.isclose(contaminado.acc_media, 0.82,
                            rel_tol=0.0, abs_tol=1e-12)
mediana_a_mano = contaminado.epocas_mediana == 22.0
print(f"  y a mano: acc_media = 0.82 -> {media_a_mano};"
      f"  epocas_mediana = 22.0 -> {mediana_a_mano}")
anotar("CN: los seis campos de promedio cambian si entra un no_convergido, y "
       "dos de ellos coinciden con el valor a mano de esa población",
       all(distintos.values()) and media_a_mano and mediana_a_mano)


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
