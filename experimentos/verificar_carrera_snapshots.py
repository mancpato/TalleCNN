"""
experimentos/verificar_carrera_snapshots.py — TalleCNN
Prueba de REGRESIÓN de I14 (§4.2.c.3.0): que siga cerrada la carrera del dict
de snapshots entre el hilo principal, que ensambla la petición visual en
app.solicitar_visual(), y el hilo de entrenamiento, que muta
modelo_dict["snapshots"]. Re-ejecutable, headless: sin dearpygui, sin ventana,
sin descargar dataset y sin tocar la GPU.

Invocación:
    PYTHONPATH=. python experimentos/verificar_carrera_snapshots.py

DE DÓNDE VIENE. Este archivo nació EN ROJO, como arnés diagnóstico, y midió el
defecto contra el código sin arreglar. Eran dos ventanas con una sola causa
—que `snapshots` fuese un ALIAS del dict vivo—:

  (a1) RuntimeError de iteración: una inserción o un borrado cayendo dentro de
       la iteración del clamp de D48, que recorría el dict vivo.
  (a2) KeyError: la purga borrando la clave elegida entre ese clamp y la
       lectura del state_dict, un subíndice pelado sin guarda.

Quien muta son tres puntos, los tres en el HILO DE ENTRENAMIENTO:
enjambre.paso_modelo (inserción), enjambre._purgar_snapshots_posteriores
(borrado por corte) y app._revertir_epoca_abortada (borrado por reversión).
Quien lee es el HILO PRINCIPAL. D41 quitó esta carrera al hilo VISUAL —recibe
la petición ya ensamblada y no toca el dict—, no a quien la ensambla. Y como
NADIE llama todavía a solicitar_visual() (el cableado del hilo visual es
§4.2.c.3.1), el defecto se cerró antes de llegar a ser alcanzable.

QUÉ LO CERRÓ. D58, con una sola operación: la ligadura pasó a ser
`modelo_dict["snapshots"].copy()`. A partir de ahí `snapshots` es un objeto
local que ningún otro hilo conoce, así que la iteración no puede ver un cambio
de tamaño y el subíndice no puede toparse con la clave borrada. Copia del
ÍNDICE, no de los pesos: los valores siguen siendo las mismas referencias a
los state_dict clonados en CPU.

QUÉ PRUEBA HOY. El género cambió: de DIAGNÓSTICO a REGRESIÓN. PASA ya no
significa "el defecto se observó" sino "el defecto no reaparece", y la
convención de salida se invirtió con él: 0 si las cuatro hipótesis PASAN y el
defecto está AUSENTE, 1 en cualquier otro caso. Un código distinto de 0
significa que algo se rompió.

LA REFERENCIA MEDIDA. Los ceros que este arnés exige no se comparan contra
"cero es bueno", sino contra números observados con ESTE mismo instrumento y
ESTE mismo montaje antes de D58, en el commit 8867e98 (ver REF, más abajo).
Esa es la única cita fechada contra un commit concreto que queda en el
archivo; todo lo demás se ancla por SÍMBOLO, no por archivo:línea, porque los
números de línea se desplazan a la primera edición y nadie lo nota.

EL ESCRITOR IMITA A PRODUCCIÓN, POR TRAMO Y NO POR CLAVE. Un escritor que
insertara y borrase la MISMA clave seguido deja el dict en {0} en régimen
estacionario: la iteración del clamp dura dos bytecodes y la clave elegida es
siempre la única intocable, así que ninguna de las dos ventanas llega a
existir. Eso se midió y dio cero por MONTAJE. Este escritor opera sobre una
COLA de claves en dos fases —borra 25..30 enteras, las reinserta enteras—, que
es lo que hacen de verdad los dos puntos de producción:
_purgar_snapshots_posteriores borra un tramo final (k >= corte) y paso_modelo
inserta arriba. Las claves 0..24 quedan SIEMPRE presentes.

LA SONDA DE MONTAJE ES PERMANENTE, y ahora importa más que nunca: bajo un
criterio de regresión, un montaje colapsado produce ceros idénticos a los del
éxito. Comprueba que el dict que ve el lector sigue poblado, que la clave
elegida sale de la cola volátil y que el tamaño CAMBIÓ durante la corrida. No
puede mirar dentro de solicitar_visual —es código de producción y no se toca—,
así que observa alrededor de la llamada, MATERIALIZANDO las claves con list():
si iterase el dict vivo levantaría el mismo RuntimeError que C2 vigila y
estaríamos midiendo el instrumento. Sus excepciones se cuentan en cubeta
APARTE y jamás entran en [1], [2] ni [3] de C2.

El hilo visual NO se arranca en ningún momento. Las peticiones publicadas se
drenan de visualizador.cola_peticiones con get_nowait(): no hay consumidor y
la cola no tiene maxsize, así que sin drenar crecería sin techo.
"""

import collections
import contextlib
import inspect
import io
import queue
import sys
import threading
import time
import tokenize
import traceback

import torch

import app
import estados
import visualizador


N_LLAMADAS = 200_000
N_MODELOS = 8
CLAVES_SNAPSHOT = range(0, 31)          # 0..30
CORTE_VOLATIL = 25                      # imita el corte de la purga (k >= corte)
CLAVES_VOLATILES = tuple(range(CORTE_VOLATIL, 31))   # 25..30 — ver Escritor
EPOCA = 30
PISO_MUTACIONES = 10_000
INTERVALO_AMPLIFICADO = 1e-5
MUESTREO_SONDA = 1_000                  # la sonda mira 1 de cada N llamadas

# Referencia MEDIDA, no estimada: lo que este mismo arnés observó contra el
# código SIN el .copy() de D58. Es evidencia fechada contra un commit concreto,
# y por eso aquí sí se cita el commit. Sirve para que cada cero de C2 se lea
# contra un valor previo verificado en vez de contra la intuición de que cero
# es bueno: un cero que sustituye a 11389 dice algo; un cero a secas, no.
REF_COMMIT = "8867e98"
REF = {
    "(i) por defecto":  {"iteracion": 119,   "keyerror": 2},
    "(ii) amplificada": {"iteracion": 11389, "keyerror": 148},
}

VEREDICTOS = {}


def titulo(clave, sub=""):
    print()
    print("=" * 78)
    print(clave)
    if sub:
        print(f"  {sub}")
    print("=" * 78)


def anotar(clave, ok, detalle=""):
    """Registra el veredicto para el resumen final."""
    VEREDICTOS[clave] = (ok, detalle)
    print(f"  → {clave}: {'PASA' if ok else 'FALLA'}"
          f"{'  ' + detalle if detalle else ''}")


def vaciar(q):
    """Drena una cola entera y devuelve cuántos elementos había."""
    return len(drenar(q))


def drenar(q):
    """Drena una cola entera y devuelve lo que había. C3 necesita mirar dentro
    de la petición publicada, no solo contarla."""
    sobras = []
    while True:
        try:
            sobras.append(q.get_nowait())
        except queue.Empty:
            return sobras


# ── Escena fabricada ────────────────────────────────────────────────────────

def sd(marca):
    """Valor de snapshot: un objeto cualquiera, distinguible al depurar. Aquí
    NO hace falta que sean pesos reales — nadie reconstruye ninguna red, y
    solicitar_visual solo mete la referencia en el NamedTuple."""
    return {"__marca__": marca}


def modelo_sintetico(id_modelo):
    """Las cuatro claves que el bucle de solicitar_visual lee de un modelo del
    enjambre. No lleva 'red' ni 'optimizador' a propósito: si el ensamblado los
    tocara, esto lo delataría con un KeyError."""
    return {
        "id": id_modelo,
        "etiqueta": f"S{id_modelo}",
        "arquitectura": {"filtros": (8, 16), "sintetica": True},
        "snapshots": {k: sd(f"m{id_modelo}-e{k}") for k in CLAVES_SNAPSHOT},
    }


def montar_escena():
    """Deja motor y estados.app en la situación que solicitar_visual va a leer,
    con los snapshots ÍNTEGROS (0..30). Se llama al principio de CADA bloque:
    el escritor puede terminar a media fase y dejar la cola volátil fuera, y un
    control que arrancara con esos restos no sería el mismo experimento que la
    condición medida. Devuelve los modelos y la lista de dicts de snapshots,
    que es lo que muta el escritor y lo que muestrea la sonda."""
    modelos = [modelo_sintetico(i) for i in range(N_MODELOS)]
    app.motor.modelos = modelos
    app.motor.imagenes_carrete = [torch.zeros(1, 8, 8)]
    app.motor.etiquetas_carrete = [0]
    app.motor.imagen_activa_idx = 0
    app.motor.modelo_seleccionado = 0
    estados.app.epoca = EPOCA
    # La petición lee la época INSPECCIONADA del motor (D114), no la global; sin
    # esta línea el clamp elegiría siempre la clave 0, que el escritor nunca
    # toca, y C2 perdería la ventana de (a2).
    app.motor.epoca_inspeccionada = EPOCA
    vaciar(visualizador.cola_peticiones)
    return modelos, [m["snapshots"] for m in modelos]


# ── Escritor ────────────────────────────────────────────────────────────────

class Escritor(threading.Thread):
    """Emula a los dos puntos de mutación del hilo de entrenamiento que operan
    por TRAMO, sobre los MISMOS dicts que el hilo principal está leyendo:

      fase A — borra la cola 25..30 entera, en una pasada. Es la purga:
               enjambre._purgar_snapshots_posteriores borra k >= corte, nunca
               huecos intermedios.
      fase B — la reinserta entera, en una pasada. Es enjambre.paso_modelo,
               que inserta arriba.

    Las claves 0..24 no se tocan NUNCA, y eso es deliberado por tres razones
    distintas. La primera es de fidelidad: todo modelo nace con snapshots[0] y
    la purga borra por corte, así que un dict vacío o con huecos no es un
    estado alcanzable en producción. La segunda es de higiene: sin ellas el
    dict podría quedar vacío y disparar la guarda dura de D48 de
    solicitar_visual, o dejar el clamp sin candidatos (ValueError), dos
    excepciones que serían ARTEFACTO DEL MONTAJE y caerían en la cubeta
    "cualquier otra cosa", cuyo criterio es cero. La tercera es la que hundió
    a un escritor anterior: con el dict nunca por debajo de 25 entradas, la
    iteración del lector es LARGA y la ventana de (a1) sería alcanzable si el
    .copy() de D58 no estuviera.

    Y como epoca=30, mientras la cola volátil está presente el clamp elige una
    clave de ella —25..30, no la 0—, así que la ventana de (a2) también estaría
    abierta aquí, y no solo en C3, donde se fuerza.

    Cuenta cada mutación en un contador propio, UNA UNIDAD POR OPERACIÓN sobre
    el dict (12 por dict y ciclo: 6 borrados + 6 inserciones), y captura
    cualquier excepción interna para reportarla: un escritor muerto tiene que
    ser VISIBLE, no silencioso — bajo un criterio de regresión, un escritor que
    no llega a mutar produce exactamente los mismos ceros que el éxito.
    """

    def __init__(self, dicts):
        super().__init__(name="escritor-snapshots", daemon=True)
        self.dicts = dicts
        self.parar = threading.Event()
        self.mutaciones = 0
        self.error = None
        self.traza = None

    def run(self):
        marca = sd("escritor")
        volatiles = CLAVES_VOLATILES
        paso = 2 * len(volatiles)
        try:
            # La condición de parada se mira ARRIBA, nunca entre las dos
            # fases: salir con la cola a medio reinsertar dejaría los dicts
            # mutilados para el bloque siguiente.
            while not self.parar.is_set():
                for d in self.dicts:
                    for k in volatiles:          # fase A — purga del tramo
                        del d[k]
                    for k in volatiles:          # fase B — reinserción
                        d[k] = marca
                    self.mutaciones += paso
        except BaseException as e:               # noqa: BLE001 — a propósito
            self.error = e
            self.traza = traceback.format_exc()


# ── Sonda de montaje ────────────────────────────────────────────────────────

class Sonda:
    """Vigila que el MONTAJE de C2 siga siendo capaz de alcanzar las ventanas
    que dice vigilar. No mide el defecto: mide el instrumento. Bajo el género
    de regresión eso deja de ser un lujo — un montaje colapsado y un arreglo
    que funciona producen el MISMO cero, y sin la sonda son indistinguibles.

    Por qué list(snapshots) y no una expresión generadora sobre el dict vivo:
    porque esa expresión es EXACTAMENTE lo que C2 vigila, y la sonda levantaría
    el mismo RuntimeError que la hipótesis busca. list() sobre un dict recorre
    el iterador en C, sin frontera de bytecode donde ceder el GIL, así que
    materializa una foto y a partir de ahí la sonda trabaja sobre una LISTA,
    donde ese error no existe por construcción.

    Aun así todo va dentro de su propio try/except y sus excepciones se cuentan
    APARTE: si la sonda se rompe, C2 queda marcada como NO INTERPRETABLE y su
    recuento de excepciones no se lee. Nunca contamina [1], [2] ni [3].

    Se muestrea 1 de cada MUESTREO_SONDA llamadas, no todas, para no cambiar el
    perfil temporal de lo que mide."""

    def __init__(self, dicts):
        self.dicts = dicts
        self.tam = collections.Counter()
        self.elegida = collections.Counter()
        self.muestras = 0
        self.errores = collections.Counter()

    @property
    def n_errores(self):
        return sum(self.errores.values())

    @property
    def n_observaciones(self):
        return sum(self.tam.values())

    def muestrear(self):
        self.muestras += 1
        try:
            for d in self.dicts:
                claves = list(d)          # foto; ver docstring
                self.tam[len(claves)] += 1
                self.elegida[max(k for k in claves if k <= EPOCA)] += 1
        except BaseException as e:        # noqa: BLE001 — a propósito
            self.errores[f"{type(e).__name__}: {e}"] += 1


@contextlib.contextmanager
def intervalo(valor):
    """Fija sys.setswitchinterval y lo RESTAURA al valor original al salir,
    pase lo que pase. Con valor None no cambia nada y solo informa del vigente."""
    previo = sys.getswitchinterval()
    if valor is not None:
        sys.setswitchinterval(valor)
    try:
        yield sys.getswitchinterval()
    finally:
        sys.setswitchinterval(previo)


# ── Martilleo y clasificación ───────────────────────────────────────────────

class Cuentas:
    """Las tres cubetas, contadas POR CLASE Y MENSAJE.

    'iteracion' recoge todo RuntimeError cuyo mensaje contenga "during
    iteration", sea cual sea el resto del texto, y lo DESGLOSA por mensaje
    exacto. CPython tiene al menos dos mensajes de esta familia —"dictionary
    changed size during iteration" cuando cambia el tamaño y "dictionary keys
    changed during iteration" cuando cambian las claves sin cambiar el tamaño—
    y en la corrida en rojo de REF_COMMIT salieron LOS DOS, el segundo en casi
    una cuarta parte de los aciertos. Filtrar solo por el primero mandaría esos
    a la cubeta 'otras', cuyo criterio es cero.

    'otras' significa entonces lo que debe significar: cualquier excepción que
    NO sea de esta familia ni KeyError. Las de la SONDA no entran aquí: van en
    su propia cubeta, dentro de Sonda."""

    def __init__(self):
        self.iteracion = collections.Counter()
        self.keyerror = collections.Counter()
        self.otras = collections.Counter()

    @property
    def n_iteracion(self):
        return sum(self.iteracion.values())

    @property
    def n_keyerror(self):
        return sum(self.keyerror.values())

    @property
    def n_otras(self):
        return sum(self.otras.values())

    @property
    def total(self):
        return self.n_iteracion + self.n_keyerror + self.n_otras


def martillear(n, sonda=None):
    """Llama n veces a app.solicitar_visual() clasificando lo que salga, y
    drena la cola tras cada llamada. La sonda, si la hay, muestrea ANTES de la
    llamada y 1 de cada MUESTREO_SONDA. Devuelve (Cuentas, segundos)."""
    c = Cuentas()
    solicitar = app.solicitar_visual
    q = visualizador.cola_peticiones
    t0 = time.perf_counter()
    for i in range(n):
        if sonda is not None and i % MUESTREO_SONDA == 0:
            sonda.muestrear()
        try:
            solicitar()
        except RuntimeError as e:
            if "during iteration" in str(e):
                c.iteracion[str(e)] += 1
            else:
                c.otras[f"{type(e).__name__}: {e}"] += 1
        except KeyError as e:
            c.keyerror[repr(e)] += 1
        except BaseException as e:             # noqa: BLE001 — a propósito
            c.otras[f"{type(e).__name__}: {e}"] += 1
        while True:
            try:
                q.get_nowait()
            except queue.Empty:
                break
    return c, time.perf_counter() - t0


def desglosar(nombre, contador):
    if not contador:
        print(f"      {nombre}: (ninguna)")
        return
    for mensaje, n in contador.most_common():
        print(f"      {nombre}: {n:>7}  {mensaje}")


def correr_bloque(amplificado, con_escritor, ref=None):
    """Cuerpo compartido de C2 y C4: escena limpia, escritor arrancado o no,
    N llamadas. La ÚNICA diferencia entre las dos hipótesis es con_escritor.

    `ref` son los números que este mismo bloque dio en REF_COMMIT, antes de
    D58; se imprimen al lado de cada cuenta para que el cero se lea contra un
    valor previo verificado.

    La sonda solo se monta cuando hay escritor: sin él nadie puede colapsar el
    dict y no habría nada que vigilar."""
    _, dicts = montar_escena()
    esc = Escritor(dicts)
    sonda = Sonda(dicts) if con_escritor else None
    with intervalo(INTERVALO_AMPLIFICADO if amplificado else None) as vigente:
        print(f"  sys.getswitchinterval()          {vigente!r}"
              f"   ({'AMPLIFICADO' if amplificado else 'POR DEFECTO'})")
        print(f"  hilo escritor                    "
              f"{'ARRANCADO' if con_escritor else 'SIN ARRANCAR'}")
        if con_escritor:
            esc.start()
        try:
            c, dt = martillear(N_LLAMADAS, sonda)
        finally:
            esc.parar.set()
            if con_escritor:
                esc.join(timeout=30.0)

    def cita(clave):
        if ref is None:
            return ""
        return f"   (en {REF_COMMIT}, sin D58: {ref[clave]})"

    print(f"  N llamadas                       {N_LLAMADAS}")
    print(f"  mutaciones del escritor          {esc.mutaciones}")
    print(f"  ritmo del escritor               {esc.mutaciones / dt:,.0f}"
          f" mutaciones/s   (sobre el tiempo de martilleo)")
    print(f"  tiempo total                     {dt:.2f} s"
          f"   ({N_LLAMADAS / dt:,.0f} llamadas/s)")
    print(f"  llamadas sin excepción           {N_LLAMADAS - c.total}"
          f"   ESPERADO {N_LLAMADAS}")
    print(f"  [1] RuntimeError de iteración    {c.n_iteracion}   ESPERADO 0"
          f"{cita('iteracion')}")
    desglosar("mensaje", c.iteracion)
    print(f"  [2] KeyError                     {c.n_keyerror}   ESPERADO 0"
          f"{cita('keyerror')}")
    desglosar("mensaje", c.keyerror)
    print(f"  [3] cualquier otra cosa          {c.n_otras}   ESPERADO 0")
    desglosar("mensaje", c.otras)
    if con_escritor:
        print(f"  excepción interna del escritor   {esc.error!r}"
              f"   ESPERADO None")
        if esc.traza:
            print(esc.traza)
        print(f"  escritor sigue vivo              {esc.is_alive()}"
              f"   ESPERADO False")
        print(f"  SONDA: muestreo                  1 de cada {MUESTREO_SONDA}"
              f" llamadas")
        print(f"  SONDA: muestras / observaciones  {sonda.muestras}"
              f" / {sonda.n_observaciones}   ({N_MODELOS} dicts por muestra)")
        print(f"  SONDA: tamaños del dict          "
              f"{dict(sorted(sonda.tam.items()))}")
        print(f"  SONDA: tamaños DISTINTOS         {len(sonda.tam)}")
        print(f"  SONDA: claves elegidas           "
              f"{dict(sorted(sonda.elegida.items()))}")
        print(f"  SONDA: excepciones (APARTE)      {sonda.n_errores}"
              f"   ESPERADO 0   (nunca entran en [1]/[2]/[3])")
        desglosar("sonda", sonda.errores)
    return c, esc, sonda, dt


# ════════════════════════════════════════════════════════════════════════════

print("=" * 78)
print("Arnés I14 — REGRESIÓN de D58 (§4.2.c.3.0): la copia del índice de")
print("            snapshots mantiene cerradas las dos ventanas de la carrera.")
print(f"  app.solicitar_visual existe:   {hasattr(app, 'solicitar_visual')}")
print(f"  Python:                        {sys.version.split()[0]}")
print(f"  sys.getswitchinterval() ini:   {sys.getswitchinterval()!r}")
print(f"  N por condición:               {N_LLAMADAS}   "
      f"modelos: {N_MODELOS}   snapshots: 0..{max(CLAVES_SNAPSHOT)}   "
      f"epoca: {EPOCA}")
print(f"  cola volátil del escritor:     {CLAVES_VOLATILES[0]}.."
      f"{CLAVES_VOLATILES[-1]}   (fijas: 0..{CORTE_VOLATIL - 1})")
print(f"  referencia medida sin D58:     {REF_COMMIT}   "
      f"iteración {REF['(i) por defecto']['iteracion']}/"
      f"{REF['(ii) amplificada']['iteracion']}   "
      f"KeyError {REF['(i) por defecto']['keyerror']}/"
      f"{REF['(ii) amplificada']['keyerror']}")
print("  SALIDA: 0 si las cuatro hipótesis PASAN y el defecto está AUSENTE;")
print("          1 en cualquier otro caso. Esto es una prueba de regresión.")
print("=" * 78)


# ── C1 ──────────────────────────────────────────────────────────────────────

titulo("C1 — INVENTARIO: el ARREGLO sigue en el texto de solicitar_visual",
       "sin hilos. Cuatro afirmaciones sobre el flujo de tokens de la "
       "función, con los comentarios descartados")

fuente = inspect.getsource(app.solicitar_visual)

# tokenize en vez de una búsqueda de texto: descarta COMMENT por construcción,
# así que ningún comentario de app.py —que nombran 'snapshots' y '.copy()'—
# puede hacer pasar a C1 por accidente. Los literales SÍ se conservan, al
# revés que en la versión diagnóstica de este arnés: hace falta distinguir
# modelo_dict["snapshots"] de modelo_dict["red"], y un docstring entero es un
# único token que no puede coincidir con el literal "snapshots".
IGNORAR = {tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE,
           tokenize.INDENT, tokenize.DEDENT, tokenize.ENDMARKER}
for _n in ("FSTRING_MIDDLE",):
    if hasattr(tokenize, _n):
        IGNORAR.add(getattr(tokenize, _n))

toks = [t.string for t in tokenize.generate_tokens(io.StringIO(fuente).readline)
        if t.type not in IGNORAR]

# Reasignaciones de `snapshots`: `snapshots =` y sus variantes aumentadas, más
# las ligaduras implícitas de `for snapshots in ...` y `... as snapshots`.
ASIGNACIONES = {"=", ":=", "+=", "-=", "*=", "/=", "//=", "**=", "%=",
                "&=", "|=", "^=", ">>=", "<<=", "@="}


def es_literal_snapshots(s):
    """El literal de la clave, en cualquiera de las dos comillas."""
    return s in ('"snapshots"', "'snapshots'")


def indices_patron(comodines):
    """TODOS los comienzos de la subsecuencia, no solo el primero: la cuarta
    afirmación no pregunta si el patrón existe sino CUÁNTAS veces. Cada
    elemento puede ser un texto exacto, None (comodín) o un predicado sobre el
    texto del token."""
    n = len(comodines)
    return [i for i in range(len(toks) - n + 1)
            if all(c is None or (c(toks[i + j]) if callable(c)
                                 else toks[i + j] == c)
                   for j, c in enumerate(comodines))]


def hay_patron(comodines):
    return bool(indices_patron(comodines))


# 1. `snapshots = modelo_dict["snapshots"].copy()` — la ligadura es una COPIA.
copia = hay_patron(["snapshots", "=", "modelo_dict", "[", es_literal_snapshots,
                    "]", ".", "copy", "(", ")"])

# 2. `snapshots` no se vuelve a ligar a nada más dentro de la función.
ligaduras = [i for i, t in enumerate(toks) if t == "snapshots"
             and ((i + 1 < len(toks) and toks[i + 1] in ASIGNACIONES)
                  or (i > 0 and toks[i - 1] in ("for", "as")))]
unica = len(ligaduras) == 1

# 3. `snapshots[epoca_efectiva]` — el subíndice de lectura sigue presente.
lectura = hay_patron(["snapshots", "[", "epoca_efectiva", "]"])

# 4. `modelo_dict["snapshots"]` aparece EXACTAMENTE UNA VEZ, y es la de la
#    ligadura. Las tres primeras vigilan que la ligadura sea una copia, pero
#    ninguna impide que un refactor abra una SEGUNDA lectura del dict vivo en
#    otro punto de la función — un `if not modelo_dict["snapshots"]:` colado
#    arriba pasaría las tres y reabriría (a1) sin que nadie chistara. Contar
#    los subíndices cierra esa mitad del enunciado. Que el único sea el de la
#    copia se comprueba por posición, no por fe: los dos tokens de delante
#    tienen que ser `snapshots =` y los cuatro de detrás `.copy()`.
subindices = indices_patron(["modelo_dict", "[", es_literal_snapshots, "]"])
i0 = subindices[0] if len(subindices) == 1 else None
en_la_copia = (i0 is not None and i0 >= 2
               and toks[i0 - 2:i0] == ["snapshots", "="]
               and toks[i0 + 4:i0 + 8] == [".", "copy", "(", ")"])

print(f"  1. ligadura por .copy()          OBSERVADO {copia}   ESPERADO True"
      f"   (snapshots = modelo_dict[\"snapshots\"].copy())")
print(f"  2. ligaduras de `snapshots`      OBSERVADO {len(ligaduras)}"
      f"   ESPERADO 1   (no se religa a nada más)")
print(f"  3. subíndice de lectura          OBSERVADO {lectura}   ESPERADO True"
      f"   (snapshots[epoca_efectiva])")
print(f"  4. subíndices del dict vivo      OBSERVADO {len(subindices)}"
      f"   ESPERADO 1   (modelo_dict[\"snapshots\"] en toda la función)")
print(f"     y ese único es el de la copia OBSERVADO {en_la_copia}"
      f"   ESPERADO True")
print(f"  tokens analizados                {len(toks)}")
ok_c1 = copia and unica and lectura and en_la_copia
print("  QUÉ SIGNIFICA: C1 ya no comprueba que el defecto siga en el texto — "
      "comprueba que siga el ARREGLO. Sin la 1 y la 2, `snapshots` podría "
      "volver a ser el dict vivo bajo otro nombre o por una religadura más "
      "abajo, y C2 y C3 dejarían de probar lo que dicen probar: darían verde "
      "sobre código roto. La 3 asegura que la lectura sigue existiendo y que "
      "C3 apunta a algo. La 4 tapa el hueco de las otras tres: vigilan la "
      "ligadura, pero no impedirían una SEGUNDA lectura del dict vivo en "
      "cualquier otro punto de la función, que reabriría (a1) sola.")
anotar("C1 inventario invertido: copia, sin religar, y un solo subíndice del "
       "dict vivo", ok_c1)

if not ok_c1:
    print()
    print("=" * 78)
    print("  PARADA: solicitar_visual ya no tiene la forma que D58 dejó.")
    print("  El arnés termina aquí SIN emitir ESTADO DEL DEFECTO — el estado")
    print("  del defecto es desconocido, no AUSENTE. Salida 1.")
    print("=" * 78)
    raise SystemExit(1)


# ── C2 ──────────────────────────────────────────────────────────────────────

titulo("C2 — REGRESIÓN: la carrera no reaparece bajo presión",
       "escritor borrando y reinsertando la cola 25..30 de los mismos dicts "
       "mientras el hilo principal ensambla")

print()
print("  ── C2 (i) — intervalo de conmutación POR DEFECTO ──")
c2_i, esc_i, sonda_i, _ = correr_bloque(amplificado=False, con_escritor=True,
                                        ref=REF["(i) por defecto"])

print()
print("  ── C2 (ii) — condiciones AMPLIFICADAS ──")
print("  La amplificación sube la FRECUENCIA con la que el intérprete cede el")
print("  GIL, y con ella la probabilidad de que una mutación caiga dentro de")
print("  la lectura del ensamblado. No inventa un camino de código nuevo: es")
print("  la misma ventana, más veces. En REF_COMMIT multiplicó los aciertos")
print("  por casi cien; si D58 se revirtiera, esta condición sería la primera")
print("  en delatarlo.")
c2_ii, esc_ii, sonda_ii, _ = correr_bloque(amplificado=True, con_escritor=True,
                                           ref=REF["(ii) amplificada"])
print(f"  sys.getswitchinterval() restaurado  {sys.getswitchinterval()!r}")

# ── Guardas ABSOLUTAS del montaje. Van ANTES del criterio: bajo un criterio de
# regresión, un montaje colapsado produce los MISMOS ceros que el éxito.
print()
print("  ── SONDA DE MONTAJE: guardas absolutas ──")
_tams = [min(s.tam) for s in (sonda_i, sonda_ii) if s.tam]
tam_min = min(_tams) if _tams else None
tamanos_vistos = set(sonda_i.tam) | set(sonda_ii.tam)
claves_vistas = set(sonda_i.elegida) | set(sonda_ii.elegida)
alguna_no_cero = any(k != 0 for k in claves_vistas)
errores_sonda = sonda_i.n_errores + sonda_ii.n_errores

print(f"  tamaño mínimo observado          {tam_min}   ESPERADO > 1")
print(f"  tamaños DISTINTOS observados     {len(tamanos_vistos)}"
      f"   ESPERADO >= 2   (por condición: {len(sonda_i.tam)} y "
      f"{len(sonda_ii.tam)})")
print(f"  claves elegidas (unión i+ii)     {sorted(claves_vistas)}"
      f"   ESPERADO al menos una != 0")
print(f"  excepciones de la sonda          {errores_sonda}   ESPERADO 0")
montaje_ok = (tam_min is not None and tam_min > 1
              and len(tamanos_vistos) >= 2 and alguna_no_cero)
sonda_ok = errores_sonda == 0
c2_interpretable = montaje_ok and sonda_ok
print("  PARA QUÉ ESTÁN: bajo regresión, un cero puede significar 'el arreglo "
      "funciona' o 'el escritor no estaba tocando nada', y los dos se leen "
      "igual. El tamaño mínimo y la clave elegida descartan el colapso a {0} "
      "que ya se midió una vez; los DOS TAMAÑOS DISTINTOS prueban que el dict "
      "cambió bajo las narices del lector durante la corrida, que es lo único "
      "que convierte el cero en una afirmación sobre D58.")
if not montaje_ok:
    print("  ⛔ EL MONTAJE COLAPSÓ: C2 no prueba nada. El cero de excepciones "
          "NO se interpreta como ausencia del defecto.")
if not sonda_ok:
    print("  ⛔ LA SONDA FALLÓ: C2 queda NO INTERPRETABLE. Sus excepciones "
          "van en cubeta aparte, así que [1]/[2]/[3] siguen limpias, pero "
          "sin sonda no hay quien certifique el montaje.")

print()
print(f"  iteración (i) / (ii)             {c2_i.n_iteracion} / "
      f"{c2_ii.n_iteracion}   ESPERADO 0 / 0   (en {REF_COMMIT}: "
      f"{REF['(i) por defecto']['iteracion']} / "
      f"{REF['(ii) amplificada']['iteracion']})")
print(f"  KeyError (i) / (ii)              {c2_i.n_keyerror} / "
      f"{c2_ii.n_keyerror}   ESPERADO 0 / 0   (en {REF_COMMIT}: "
      f"{REF['(i) por defecto']['keyerror']} / "
      f"{REF['(ii) amplificada']['keyerror']})")
print(f"  'otra cosa' (i) / (ii)           {c2_i.n_otras} / {c2_ii.n_otras}"
      f"   ESPERADO 0 / 0")
print(f"  mutaciones (i)                   {esc_i.mutaciones}"
      f"   ESPERADO >= {PISO_MUTACIONES}")
print(f"  mutaciones (ii)                  {esc_ii.mutaciones}"
      f"   ESPERADO >= {PISO_MUTACIONES}")
print(f"  C2 interpretable                 {c2_interpretable}   ESPERADO True")

ok_c2 = (c2_interpretable
         and c2_i.n_iteracion == 0 and c2_ii.n_iteracion == 0
         and c2_i.n_keyerror == 0 and c2_ii.n_keyerror == 0
         and c2_i.n_otras == 0 and c2_ii.n_otras == 0
         and esc_i.mutaciones >= PISO_MUTACIONES
         and esc_ii.mutaciones >= PISO_MUTACIONES)
print("  POR QUÉ EL PISO DE MUTACIONES: es un piso ABSOLUTO, no una medida. "
      "Está para que un escritor que nunca arrancó (o que murió en la primera "
      "vuelta) no produzca un resultado vacío con aspecto de buena noticia.")
print("  GÉNERO: REGRESIÓN. PASA significa 'el defecto no reaparece'. Si esto "
      "vuelve a FALLA, alguien deshizo el .copy() de D58 o abrió una segunda "
      "lectura del dict vivo en el ensamblado.")
anotar("C2 regresión: cero carreras bajo presión", ok_c2,
       f"iteración={c2_i.n_iteracion}+{c2_ii.n_iteracion}  "
       f"KeyError={c2_i.n_keyerror}+{c2_ii.n_keyerror}")


# ── C3 ──────────────────────────────────────────────────────────────────────

titulo("C3 — CANARIO: la ventana entre el clamp y la lectura está tapiada",
       "sin hilos, determinista: una sola llamada a solicitar_visual()")


class DictQuePurga(dict):
    """dict que, en su PRIMER __getitem__, borra la clave pedida y después
    delega en super(). Colocaba el borrado exactamente en la ventana que la
    purga puede ocupar: entre el clamp de solicitar_visual y la lectura del
    state_dict. Cuando `snapshots` era un alias del dict vivo, esto producía
    un KeyError determinista y demostraba que la lectura no tenía guarda.

    Con D58 ya no se dispara, y esa es toda su función ahora: dict.copy()
    copia las entradas a nivel C, sin pasar por __getitem__, así que la trampa
    no llega a enterarse y la petición sale entera. La subclase NO se ha
    tocado — sigue siendo exactamente el mismo mecanismo— porque su valor está
    justo en eso: si alguien revierte el .copy() en un refactor futuro, el
    primer __getitem__ vuelve a ocurrir, la trampa vuelve a saltar y C3 vuelve
    a rojo sin que nadie tenga que acordarse de por qué estaba aquí."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.disparado = False
        self.clave_borrada = None

    def __getitem__(self, clave):
        if not self.disparado:
            self.disparado = True
            self.clave_borrada = clave
            dict.__delitem__(self, clave)
        return dict.__getitem__(self, clave)


modelos, _ = montar_escena()
IDX_VICTIMA = 3
trampa = DictQuePurga(modelos[IDX_VICTIMA]["snapshots"])
modelos[IDX_VICTIMA]["snapshots"] = trampa
print(f"  modelo con la trampa             id={modelos[IDX_VICTIMA]['id']}"
      f"  (índice {IDX_VICTIMA} de {N_MODELOS})")

err_c3 = None
try:
    app.solicitar_visual()
except BaseException as e:                     # noqa: BLE001 — a propósito
    err_c3 = e
publicadas_c3 = drenar(visualizador.cola_peticiones)
entradas_c3 = (len(publicadas_c3[0][1].modelos)
               if len(publicadas_c3) == 1 else None)

print(f"  excepción                        OBSERVADO "
      f"{type(err_c3).__name__ if err_c3 is not None else None}"
      f"   ESPERADO None   (en {REF_COMMIT}, sin D58: KeyError)")
print(f"  la trampa se disparó             OBSERVADO {trampa.disparado}"
      f"   ESPERADO False   (clave borrada: {trampa.clave_borrada!r})")
print(f"  peticiones publicadas            OBSERVADO {len(publicadas_c3)}"
      f"   ESPERADO 1")
print(f"  entradas en la petición          OBSERVADO {entradas_c3}"
      f"   ESPERADO {N_MODELOS}")

ok_c3 = (err_c3 is None and not trampa.disparado
         and len(publicadas_c3) == 1 and entradas_c3 == N_MODELOS)
print("  QUÉ ES C3 AHORA: un CANARIO. dict.copy() copia las entradas a nivel "
      "C, sin pasar por __getitem__, así que la trampa no llega a enterarse: "
      "el silencio ES la prueba. Si alguien revierte el .copy() en un "
      "refactor "
      "futuro, ese __getitem__ vuelve a ocurrir, la trampa vuelve a saltar y "
      "C3 vuelve a rojo — sin depender de ninguna carrera ni de ningún azar.")
print("  QUÉ NO ES: una medida de frecuencia. La ventana la abriría la "
      "trampa, "
      "no el reloj. En producción la purga solo se dispara cuando un modelo "
      "TERMINA, así que ese camino siempre fue raro; raro nunca fue lo mismo "
      "que imposible, y de ahí D58.")
anotar("C3 canario: la trampa no se dispara y la petición sale entera", ok_c3,
       f"entradas={entradas_c3}")


# ── C4 ──────────────────────────────────────────────────────────────────────

titulo("C4 — PISO DE LIMPIEZA DEL MONTAJE (sin escritor)",
       "las mismas N llamadas, las mismas dos condiciones, escritor SIN "
       "ARRANCAR")

print()
print("  ── C4 (i) — intervalo de conmutación POR DEFECTO ──")
c4_i, _, _, dt4_i = correr_bloque(amplificado=False, con_escritor=False)

print()
print("  ── C4 (ii) — condiciones AMPLIFICADAS ──")
c4_ii, _, _, dt4_ii = correr_bloque(amplificado=True, con_escritor=False)
print(f"  sys.getswitchinterval() restaurado  {sys.getswitchinterval()!r}")

print()
print(f"  excepciones totales (i)          {c4_i.total}   ESPERADO 0")
print(f"  excepciones totales (ii)         {c4_ii.total}   ESPERADO 0")
ok_c4 = c4_i.total == 0 and c4_ii.total == 0
print("  QUÉ ES C4 AHORA: un PISO DE LIMPIEZA, no un discriminador. Cuando C2 "
      "esperaba excepciones, C4 servía para atribuirlas a la concurrencia: si "
      "el control sin escritor también rompía, el escritor era un acompañante "
      "y no la causa. Eso dejó de valer: hoy C2 y C4 esperan lo MISMO —cero—, "
      "así que C4 ya no puede discriminar a C2. Lo único que dice es que el "
      "ensamblado no revienta ni en reposo; quien separa 'la copia funciona' "
      "de 'el escritor no estaba tocando nada' son el piso de mutaciones y "
      "las guardas de la sonda, no este bloque.")
anotar("C4 piso de limpieza: cero excepciones sin escritor", ok_c4,
       f"{c4_i.total} / {c4_ii.total}   ({dt4_i:.2f} s / {dt4_ii:.2f} s)")


# ── CIERRE ──────────────────────────────────────────────────────────────────
# Informativo, sin veredicto: no es un criterio de aceptación de este arnés,
# solo deja a la vista que no queda nada corriendo ni encolado.

titulo("CIERRE (informativo)", "ni residuos en las colas ni hilos vivos: este "
       "arnés no arranca el hilo visual en ningún momento")
print(f"  residuos en cola_peticiones      {vaciar(visualizador.cola_peticiones)}")
print(f"  residuos en cola_paquetes        {vaciar(visualizador.cola_paquetes)}")
print(f"  visualizador.hilo_visual         {visualizador.hilo_visual!r}")
print(f"  hilos vivos además del principal "
      f"{[t.name for t in threading.enumerate() if t is not threading.main_thread()]}")
print(f"  sys.getswitchinterval() final    {sys.getswitchinterval()!r}")


# ── Resumen ─────────────────────────────────────────────────────────────────

print()
print("=" * 78)
print("RESUMEN")
print("=" * 78)
for clave, (ok, detalle) in VEREDICTOS.items():
    print(f"  [{'PASA' if ok else 'FALLA':5}] {clave}"
          f"{'  — ' + detalle if detalle else ''}")

n_ok = sum(1 for ok, _ in VEREDICTOS.values() if ok)
todas_pasan = n_ok == len(VEREDICTOS)
print()
print(f"  {n_ok}/{len(VEREDICTOS)} hipótesis")

# El arnés está LIMPIO si C1 encontró el arreglo, C4 no rompe en reposo, el
# escritor mutó de verdad, la sonda certifica el montaje y no salió nada fuera
# de las dos familias esperadas. Es una afirmación sobre el ARNÉS, no sobre el
# defecto: por eso se imprime aparte.
limpio = (ok_c1 and ok_c4 and c2_interpretable
          and esc_i.mutaciones >= PISO_MUTACIONES
          and esc_ii.mutaciones >= PISO_MUTACIONES
          and c2_i.n_otras == 0 and c2_ii.n_otras == 0
          and esc_i.error is None and esc_ii.error is None)
print(f"  ARNÉS: {'LIMPIO' if limpio else 'SUCIO'}")
if not limpio:
    print("  ARNÉS SUCIO: el cero de C2 no certifica nada. Bajo regresión un "
          "montaje roto y un arreglo que funciona dan el mismo resultado, así "
          "que hay que reparar el montaje antes de creerse el verde.")

# ── La línea final se DERIVA. Nunca se escribe a mano ni se fija. ────────────
# Las dos ventanas de I14, cada una observada por quien puede verla: (a1) solo
# la ve C2, bajo concurrencia; (a2) la ven las dos: C2 por azar, C3 forzada.
a1 = c2_i.n_iteracion > 0 or c2_ii.n_iteracion > 0
a2 = (c2_i.n_keyerror > 0 or c2_ii.n_keyerror > 0) or trampa.disparado
presente = a1 or a2
salida = 0 if (todas_pasan and not presente) else 1

print()
print(f"  (a1) RuntimeError de iteración observado: {a1}   [C2]")
print(f"  (a2) ventana de lectura alcanzada:       {a2}   [C2 + C3]")
print(f"  ESTADO DEL DEFECTO: {'PRESENTE' if presente else 'AUSENTE'}")
if not c2_interpretable and not presente:
    print("  AVISO: con C2 no interpretable, AUSENTE no es certificable — la "
          "salida es 1 por esa razón, no por haber visto el defecto.")
motivo = ("las cuatro PASAN y el defecto AUSENTE" if salida == 0
          else "hipótesis en FALLA o defecto PRESENTE")
print(f"  salida del proceso: {salida}   ({motivo})")
print("=" * 78)

raise SystemExit(salida)
