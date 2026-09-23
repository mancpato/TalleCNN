"""
experimentos/verificar_56_medicion.py — TalleCNN
Arnés de datos.indices_medicion (D167): el subconjunto FIJO de imágenes sobre
el que se mide accuracy_train. Re-ejecutable, por consola, SIN Dear PyGui, SIN
ventana, SIN GPU y SIN descargar ningún dataset.

Invocación, desde la RAÍZ del proyecto:
    PYTHONPATH=. python experimentos/verificar_56_medicion.py
o, con el entorno sin activar:
    PYTHONPATH=. conda run --no-capture-output -n tallecnn \
        python experimentos/verificar_56_medicion.py

Salida: código 0 si TODAS las verificaciones pasan, 1 en cualquier otro caso.

QUÉ FALLO BUSCA, y por qué no se ve. Si los índices se resembraran en cada
llamada —lo que pasa con np.random.choice a secas, sin Generator propio—, cada
época mediría accuracy_train sobre OTRAS 2000 imágenes. No lanzaría, no
avisaría, y el número seguiría cayendo donde se espera: alrededor del 85 %. Lo
que se movería es "gap acc" de Panel 4, y se movería por QUÉ imágenes tocaron y
no por lo que el modelo aprendió. Un alumno leería una tendencia en el ruido de
la muestra. Ese es exactamente el fallo silencioso que se verifica.

QUÉ SE COMPRUEBA
  V1 — la MISMA semilla da los MISMOS índices, dos llamadas seguidas.
  V2 — semillas DISTINTAS dan índices distintos.
  V3 — la forma: k = min(tamano, n), sin repetidos, todos en rango, ordenados;
       y un subconjunto mayor que el dataset devuelve el dataset entero.
  CN — CONTROL NEGATIVO: con estos mismos n y tamaño, un sorteo SIN semilla
       propia da conjuntos distintos entre dos llamadas. Sin esto, V1 no
       probaría nada: si el tamaño pedido fuera mayor o igual que el dataset,
       los índices serían SIEMPRE los mismos —todos— y V1 pasaría con
       cualquier implementación, incluida la que resiembra.

ENTRADAS SINTÉTICAS: tres enteros. La función es pura y no toca el dataset, así
que no hay nada que cargar.

⚠️ LO QUE ESTE ARNÉS NO CUBRE: que crear_lotes_medicion construya los lotes
sobre el dataset correcto, ni que enjambre.paso_modelo los recorra. Eso pide un
dataset de verdad y se ve en la aplicación.

Ningún veredicto está cableado a True. Los valores esperados son ABSOLUTOS.
"""

import numpy as np

import config
import datos


VEREDICTOS = {}

N_DATASET = 10000          # el train recortado a N_TRAIN_DEFECTO
TAMANO = config.TAMANO_MEDICION_ACC_TRAIN
SEMILLA = config.SEMILLA_DEFECTO


def anotar(clave, ok, detalle=""):
    """Registra el veredicto de una verificación para el resumen final."""
    VEREDICTOS[clave] = (bool(ok), detalle)
    print(f"  → {clave}: {'PASA' if ok else 'FALLA'}"
          f"{'  ' + detalle if detalle else ''}")


print("=" * 78)
print(f"V1 — misma semilla, mismos índices  (n={N_DATASET}, k={TAMANO}, "
      f"semilla={SEMILLA})")
print("=" * 78)

a = datos.indices_medicion(N_DATASET, TAMANO, SEMILLA)
b = datos.indices_medicion(N_DATASET, TAMANO, SEMILLA)
print(f"  primera llamada, primeros 8: {a[:8]}")
print(f"  segunda llamada, primeros 8: {b[:8]}")
anotar("V1 D167: dos llamadas con la misma semilla dan índices idénticos",
       a == b, f"{len(a)} índices")


print()
print("=" * 78)
print("V2 — semillas distintas, índices distintos")
print("=" * 78)

c = datos.indices_medicion(N_DATASET, TAMANO, SEMILLA + 1)
comunes = len(set(a) & set(c))
print(f"  semilla {SEMILLA}:     primeros 8 {a[:8]}")
print(f"  semilla {SEMILLA + 1}: primeros 8 {c[:8]}")
print(f"  índices en común: {comunes} de {TAMANO} "
      f"(por azar se esperan unos {TAMANO * TAMANO // N_DATASET})")
anotar("V2 D167: dos semillas distintas dan conjuntos distintos", a != c)


print()
print("=" * 78)
print("V3 — la forma de lo devuelto")
print("=" * 78)

sin_repetidos = len(set(a)) == len(a)
en_rango = all(0 <= i < N_DATASET for i in a)
ordenados = list(a) == sorted(a)
tamano_ok = len(a) == TAMANO
enteros = all(isinstance(i, int) for i in a)
# Subconjunto más grande que el dataset: se devuelve el dataset entero.
pequeno = datos.indices_medicion(50, TAMANO, SEMILLA)
todo = tuple(range(50))
print(f"  k == min(tamano, n): {tamano_ok}   sin repetidos: {sin_repetidos}")
print(f"  todos en [0, {N_DATASET}): {en_rango}   ordenados: {ordenados}   "
      f"enteros de Python: {enteros}")
print(f"  con n=50 < k={TAMANO}: devuelve las 50 -> {pequeno == todo}")
anotar("V3: k=min(tamano,n), sin repetidos, en rango, ordenados, y con un "
       "dataset menor que el subconjunto devuelve el dataset entero",
       tamano_ok and sin_repetidos and en_rango and ordenados and enteros
       and pequeno == todo)


print()
print("=" * 78)
print("CN — CONTROL NEGATIVO: un sorteo sin semilla propia NO se repite")
print("=" * 78)
print("  Con estos mismos n y tamaño, dos sorteos sin semilla fija dan")
print("  conjuntos distintos. Es lo que hace que V1 signifique algo: si con")
print("  estos parámetros cualquier implementación devolviera lo mismo dos")
print("  veces, V1 pasaría también con una que resembrara en cada época.")

def _sorteo_sin_semilla():
    """Lo que haría una implementación que resembrara en cada llamada."""
    return tuple(int(i) for i in np.sort(np.random.default_rng().choice(
        N_DATASET, size=TAMANO, replace=False)))


suelto_1 = _sorteo_sin_semilla()
suelto_2 = _sorteo_sin_semilla()
difieren = suelto_1 != suelto_2
print(f"  sorteo 1, primeros 8: {suelto_1[:8]}")
print(f"  sorteo 2, primeros 8: {suelto_2[:8]}")
print(f"  difieren: {difieren}")
anotar("CN: sin semilla propia, dos sorteos de k=%d sobre n=%d difieren, así "
       "que V1 no pasa por construcción" % (TAMANO, N_DATASET), difieren)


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
