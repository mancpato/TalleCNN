"""
experimentos/verificar_43c_nombres.py — TalleCNN
Arnés de la tabla de nombres de clase por dataset (§4.3.c). Re-ejecutable,
todo por consola, SIN Dear PyGui, SIN ventana y SIN descargar ni cargar ningún
dataset: lo único que se toca son dos diccionarios de config.py y la función
datos.nombres_clase, que no abre un solo archivo de datos.

Invocación, desde la RAÍZ del proyecto:
    PYTHONPATH=. python experimentos/verificar_43c_nombres.py
o, con el entorno sin activar:
    PYTHONPATH=. conda run -n tallecnn python experimentos/verificar_43c_nombres.py

Salida: código 0 si TODAS las verificaciones pasan, 1 en cualquier otro caso.

LO QUE SE VERIFICA
==================
V1  Las claves de NOMBRES_CLASE_POR_DATASET y las de
    ARQUITECTURA_BASE_POR_DATASET son las mismas, EN LOS DOS SENTIDOS. Ni una
    de más ni una de menos: comparar en un solo sentido dejaría pasar una
    tabla con un dataset extra, que es justo el caso en que alguien añadió
    nombres y se olvidó de la arquitectura.
V2  Para los cuatro datasets, el largo de la lista coincide con n_clases.
V3  datos.nombres_clase devuelve la lista correcta para los cuatro.
V4  datos._target_emnist(1) == 0. Es lo que ata el índice 0 de la tabla de
    EMNIST a la letra A: la etiqueta original va de 1 a 26 y el remapeo resta
    uno, así que la primera letra cae en el índice cero. Sin esta verificación
    la tabla de EMNIST sería una afirmación sin respaldo.

LOS DOS CONTROLES NEGATIVOS
===========================
Un 4/4 no distingue "el arnés comprueba y el código está bien" de "el arnés
está cableado a verde". Aquí hay dos roturas, y la segunda no es un adorno de
la primera: dicen cosas distintas.

(1) QUITAR UN NOMBRE de una lista, en memoria. Debe caer por la COMPROBACIÓN
    DE LARGO de nombres_clase, con RuntimeError, y el mensaje debe nombrar el
    dataset y los DOS largos. No vale que caiga por IndexError, por KeyError
    ni porque el módulo no importe: eso probaría que Python funciona, no que
    la guarda esté puesta. El arnés comprueba el TIPO de la excepción y el
    CONTENIDO del mensaje, no solo que algo falle.

(2) CAMBIAR UN NOMBRE POR OTRO sin tocar el largo — "Bolso" por "Mochila".
    nombres_clase NO debe fallar. Este control no busca un fallo: busca medir
    el ALCANCE REAL de la guarda, que es de cardinalidad y no de contenido.
    Se escribe porque una guarda cuyo alcance se malinterpreta es peor que no
    tenerla — invita a confiar en ella para algo que no hace. El día que
    alguien reordene la tabla y espere que "la comprobación lo pille", este
    control ya está diciendo por escrito que no lo va a pillar.

Las dos mutaciones se hacen SOBRE EL DICCIONARIO EN MEMORIA y se deshacen al
terminar, restaurando la lista original. El arnés lo comprueba antes de salir:
si la restauración fallara, la siguiente verificación correría sobre una tabla
mutada sin que nadie lo supiera.
"""

import copy

import config
import datos


VEREDICTOS = {}


def anotar(clave, ok, detalle=""):
    """Registra un veredicto. Ninguno está cableado: todos salen de comparar
    algo calculado contra algo escrito a mano fuera de este archivo."""
    VEREDICTOS[clave] = (bool(ok), detalle)
    print(f"  [{'PASA' if ok else 'FALLA':5}] {clave}"
          f"{'  · ' + detalle if detalle else ''}")


# Valores esperados ESCRITOS A MANO, derivados de la tabla de la §7.4 de
# TalleCNNspec.md y del remapeo de datos._target_emnist — no de la salida de
# config.py. Si el código no los reproduce, el error está en el código o en la
# hipótesis, nunca en el número: hay que PARAR, no ajustar el esperado.
ESPERADO = {
    "Fashion-MNIST": ["Camiseta", "Pantalón", "Jersey", "Vestido", "Abrigo",
                      "Sandalia", "Camisa", "Zapatilla", "Bolso", "Botín"],
    "MNIST": ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"],
    "EMNIST-Letters": ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K",
                       "L", "M", "N", "O", "P", "Q", "R", "S", "T", "U", "V",
                       "W", "X", "Y", "Z"],
    "SVHN": ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"],
}

print("=" * 78)
print("ARNÉS §4.3.c — tabla de nombres de clase por dataset")
print("=" * 78)
print()


# ── V1: las claves coinciden, en los dos sentidos ───────────────────────────
print("V1 — claves de las dos tablas, en los dos sentidos")
claves_nombres = set(config.NOMBRES_CLASE_POR_DATASET)
claves_arq = set(config.ARQUITECTURA_BASE_POR_DATASET)
sobran = claves_nombres - claves_arq
faltan = claves_arq - claves_nombres
print(f"  NOMBRES_CLASE_POR_DATASET      : {sorted(claves_nombres)}")
print(f"  ARQUITECTURA_BASE_POR_DATASET  : {sorted(claves_arq)}")
print(f"  en nombres y no en arquitectura: {sorted(sobran) or 'ninguna'}")
print(f"  en arquitectura y no en nombres: {sorted(faltan) or 'ninguna'}")
anotar("V1 las claves son exactamente las mismas",
       not sobran and not faltan,
       f"{len(claves_nombres)} claves")
print()


# ── V2: el largo coincide con n_clases ──────────────────────────────────────
print("V2 — largo de cada lista contra n_clases")
ok_v2 = True
for nombre in sorted(claves_arq):
    esperadas = config.ARQUITECTURA_BASE_POR_DATASET[nombre]["n_clases"]
    largo = len(config.NOMBRES_CLASE_POR_DATASET.get(nombre, []))
    cuadra = (largo == esperadas)
    ok_v2 = ok_v2 and cuadra
    print(f"  {nombre:<16} largo={largo:<3} n_clases={esperadas:<3} "
          f"{'ok' if cuadra else 'NO CUADRA'}")
anotar("V2 los cuatro largos coinciden con n_clases", ok_v2)
print()


# ── V3: nombres_clase devuelve la lista correcta ────────────────────────────
print("V3 — datos.nombres_clase contra los valores escritos a mano")
ok_v3 = True
for nombre in sorted(ESPERADO):
    obtenido = datos.nombres_clase(nombre)
    igual = (obtenido == ESPERADO[nombre])
    ok_v3 = ok_v3 and igual
    muestra = ", ".join(obtenido[:4]) + (", …" if len(obtenido) > 4 else "")
    print(f"  {nombre:<16} {len(obtenido):>2} nombres  [{muestra}]  "
          f"{'ok' if igual else 'DISTINTO DEL ESPERADO'}")
    if not igual:
        print(f"      esperado: {ESPERADO[nombre]}")
        print(f"      obtenido: {obtenido}")
anotar("V3 los cuatro devuelven la lista esperada", ok_v3)
print()


# ── V4: el índice 0 de EMNIST es la A ───────────────────────────────────────
print("V4 — datos._target_emnist ata el índice 0 a la letra A")
print("  _target_emnist es función de módulo, no lambda (debe ser picklable")
print("  para num_workers>0 bajo 'spawn'), así que se puede llamar suelta,")
print("  sin dataset y sin descargar nada.")
remapeo_1 = datos._target_emnist(1)
remapeo_26 = datos._target_emnist(26)
print(f"  _target_emnist(1)  = {remapeo_1}   → índice de la 'A' de la tabla")
print(f"  _target_emnist(26) = {remapeo_26}   → índice de la 'Z' de la tabla")
letra_0 = config.NOMBRES_CLASE_POR_DATASET["EMNIST-Letters"][remapeo_1]
letra_25 = config.NOMBRES_CLASE_POR_DATASET["EMNIST-Letters"][remapeo_26]
print(f"  la tabla en el índice {remapeo_1} dice {letra_0!r}, "
      f"y en el {remapeo_26} dice {letra_25!r}")
anotar("V4 etiqueta original 1 → índice 0 → 'A'",
       remapeo_1 == 0 and letra_0 == "A" and remapeo_26 == 25
       and letra_25 == "Z")
print()


# ── Control negativo 1: quitar un nombre ────────────────────────────────────
print("=" * 78)
print("CONTROL NEGATIVO 1 — quitar un nombre, en memoria")
print("=" * 78)
print("  Debe caer POR LA COMPROBACIÓN DE LARGO: RuntimeError cuyo mensaje")
print("  nombre el dataset y los dos largos. Un IndexError o un KeyError NO")
print("  valdrían — probarían que Python funciona, no que la guarda esté.")
print()

DIANA = "Fashion-MNIST"
original = copy.deepcopy(config.NOMBRES_CLASE_POR_DATASET[DIANA])
config.NOMBRES_CLASE_POR_DATASET[DIANA] = original[:-1]
print(f"  mutada la lista de {DIANA}: {len(original)} → "
      f"{len(config.NOMBRES_CLASE_POR_DATASET[DIANA])} nombres "
      f"(quitado {original[-1]!r})")

tipo_cn1, mensaje_cn1 = None, ""
try:
    datos.nombres_clase(DIANA)
    tipo_cn1 = "NO LANZÓ NADA"
except RuntimeError as e:
    tipo_cn1, mensaje_cn1 = "RuntimeError", str(e)
except Exception as e:                                   # noqa: BLE001
    tipo_cn1, mensaje_cn1 = type(e).__name__, str(e)

print(f"  excepción: {tipo_cn1}")
for linea in mensaje_cn1.splitlines() or [""]:
    print(f"      {linea}")

# El mensaje tiene que llevar las tres cosas, no solo fallar.
nombra_dataset = DIANA in mensaje_cn1
nombra_encontrado = str(len(original) - 1) in mensaje_cn1
nombra_esperado = str(
    config.ARQUITECTURA_BASE_POR_DATASET[DIANA]["n_clases"]) in mensaje_cn1
print(f"  ¿nombra el dataset?        {nombra_dataset}")
print(f"  ¿nombra el largo hallado?  {nombra_encontrado} "
      f"({len(original) - 1})")
print(f"  ¿nombra el largo esperado? {nombra_esperado} "
      f"({config.ARQUITECTURA_BASE_POR_DATASET[DIANA]['n_clases']})")
anotar("CN1 cae por la comprobación de largo, con los dos números",
       tipo_cn1 == "RuntimeError" and nombra_dataset
       and nombra_encontrado and nombra_esperado)

config.NOMBRES_CLASE_POR_DATASET[DIANA] = copy.deepcopy(original)
restaurada_1 = (config.NOMBRES_CLASE_POR_DATASET[DIANA] == original)
print(f"  mutación deshecha: {restaurada_1}")
print()


# ── Control negativo 2: cambiar un nombre sin tocar el largo ────────────────
print("=" * 78)
print("CONTROL NEGATIVO 2 — cambiar un nombre SIN cambiar el largo")
print("=" * 78)
print("  Este NO busca un fallo: mide el alcance real de la guarda. Es de")
print("  cardinalidad, no de contenido, y nombres_clase debe pasar sin una")
print("  queja. Se deja escrito para que nadie confíe en ella para más.")
print()

idx_bolso = original.index("Bolso")
mutada = copy.deepcopy(original)
mutada[idx_bolso] = "Mochila"
config.NOMBRES_CLASE_POR_DATASET[DIANA] = mutada
print(f"  índice {idx_bolso} de {DIANA}: 'Bolso' → 'Mochila' "
      f"(largo intacto: {len(mutada)})")

fallo_cn2, devuelto = None, None
try:
    devuelto = datos.nombres_clase(DIANA)
except Exception as e:                                   # noqa: BLE001
    fallo_cn2 = f"{type(e).__name__}: {e}"

if fallo_cn2 is None:
    print(f"  nombres_clase NO falló, y devolvió el índice {idx_bolso} como "
          f"{devuelto[idx_bolso]!r}")
else:
    print(f"  nombres_clase falló: {fallo_cn2}")
anotar("CN2 la guarda NO detecta el cambio de contenido (esperado)",
       fallo_cn2 is None and devuelto is not None
       and devuelto[idx_bolso] == "Mochila")

config.NOMBRES_CLASE_POR_DATASET[DIANA] = copy.deepcopy(original)
restaurada_2 = (config.NOMBRES_CLASE_POR_DATASET[DIANA] == original)
print(f"  mutación deshecha: {restaurada_2}")
print()


# ── Las dos restauraciones, verificadas ─────────────────────────────────────
print("V5 — las dos mutaciones en memoria quedaron deshechas")
final = config.NOMBRES_CLASE_POR_DATASET[DIANA]
print(f"  {DIANA} vuelve a tener {len(final)} nombres: {final}")
anotar("V5 la tabla en memoria vuelve a su estado original",
       restaurada_1 and restaurada_2 and final == ESPERADO[DIANA])
print()


# ── Resumen ─────────────────────────────────────────────────────────────────
print("=" * 78)
print("RESUMEN")
print("=" * 78)
for clave, (ok, detalle) in VEREDICTOS.items():
    print(f"  [{'PASA' if ok else 'FALLA':5}] {clave}"
          f"{'  · ' + detalle if detalle else ''}")

n_ok = sum(1 for ok, _ in VEREDICTOS.values() if ok)
total_ok = (n_ok == len(VEREDICTOS))
print()
print(f"  VEREDICTO GLOBAL: {'TODAS PASAN' if total_ok else 'HAY FALLOS'}"
      f"  ({n_ok}/{len(VEREDICTOS)} verificaciones)")
print("=" * 78)

raise SystemExit(0 if total_ok else 1)
