"""
experimentos/verificar_carrera_snapshots.py — TalleCNN
Arnés de I14 (§4.2.c.3.0): la carrera entre el hilo principal, que ensambla la
petición visual en app.solicitar_visual(), y el hilo de entrenamiento, que muta
modelo_dict["snapshots"] mientras tanto. Re-ejecutable, headless: sin
dearpygui, sin ventana, sin descargar dataset y sin tocar la GPU.

Invocación:
    PYTHONPATH=. python experimentos/verificar_carrera_snapshots.py

QUÉ SE PRUEBA. La función REAL app.solicitar_visual(), no una copia ni una
reimplementación. Son DOS defectos con naturalezas distintas:

  (a1) RuntimeError de iteración, si una inserción o un borrado caen dentro de
       la iteración del clamp de D48 (app.py:447, `max(k for k in snapshots if
       k <= epoca)`), que recorre el dict VIVO — no una copia.
  (a2) KeyError, si la purga borra la clave elegida entre ese clamp y la
       lectura del state_dict (app.py:456, `snapshots[epoca_efectiva]`), un
       subíndice pelado sin guarda.

Quien muta son tres puntos, los tres en el HILO DE ENTRENAMIENTO:
enjambre.py:368 (inserción en paso_modelo), enjambre.py:509 (borrado en
_purgar_snapshots_posteriores) y app.py:242 (borrado en
_revertir_epoca_abortada). Quien lee es el HILO PRINCIPAL. D41 quitó esta
carrera al hilo VISUAL —recibe la petición ya ensamblada y no toca el dict—,
no a quien la ensambla. Hoy es inalcanzable porque NADIE llama a
solicitar_visual(); el cableado de §4.2.c.3.1 la hace alcanzable.

EL ESCRITOR IMITA A PRODUCCIÓN, POR TRAMO Y NO POR CLAVE. Un escritor que
insertara y borrase la MISMA clave seguido (inserta k, borra k, siguiente k)
deja el dict en {0} en régimen estacionario: la iteración del clamp dura dos
bytecodes, la ventana de (a1) no existe y la clave elegida es siempre la única
que el escritor tiene prohibido tocar, con lo que la de (a2) tampoco. Eso ya se
midió y dio cero en las dos condiciones. Este escritor opera sobre una COLA de
claves en dos fases —borra 25..30 enteras, las reinserta enteras—, que es lo
que hacen de verdad los dos puntos de producción: _purgar_snapshots_posteriores
borra un tramo final (k >= corte, enjambre.py:508-509) y paso_modelo inserta
arriba (enjambre.py:368). Las claves 0..24 quedan SIEMPRE presentes.

LA SONDA DE MONTAJE ES PERMANENTE, y es lo que impide que un colapso futuro
del montaje se lea como ausencia del defecto: comprueba que el dict que ve el
clamp sigue poblado y que la clave elegida sale de la cola volátil. No puede
mirar dentro de solicitar_visual —es código de producción y no se toca—, así
que observa alrededor de la llamada, MATERIALIZANDO las claves con list(): si
iterase el dict vivo levantaría el mismo RuntimeError que C2 mide y estaríamos
midiendo el instrumento. Sus excepciones se cuentan en cubeta APARTE y jamás
entran en [1], [2] ni [3] de C2.

ESTE ARNÉS NO ARREGLA NADA. Se escribe para verlo EN ROJO y fotografiar el
estado roto en el historial antes de tocar código de producción. Los criterios
de C2 y C3 son de género DIAGNÓSTICO, no de regresión: hoy "PASA" significa
"el defecto se observó", que es lo contrario de lo que significará cuando
§4.2.c.3.1 lo arregle y otro prompt los reescriba.

CÓDIGO DE RETORNO. La última línea es `ESTADO DEL DEFECTO: PRESENTE|AUSENTE`,
DERIVADA de C2 y C3 —nunca escrita a mano—, y el proceso sale con 1 si
PRESENTE y con 0 si AUSENTE. Hoy tiene que salir con 1. Hay un único caso más
de salida con 1: que C1 falle, y entonces es una PARADA (el texto de app.py
cambió desde este análisis y las demás hipótesis ya no prueban lo que dicen
probar), no un "defecto PRESENTE"; se dice así en la salida.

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
    n = 0
    while True:
        try:
            q.get_nowait()
            n += 1
        except queue.Empty:
            return n


# ── Escena fabricada ────────────────────────────────────────────────────────

def sd(marca):
    """Valor de snapshot: un objeto cualquiera, distinguible al depurar. Aquí
    NO hace falta que sean pesos reales — nadie reconstruye ninguna red, y
    solicitar_visual solo mete la referencia en el NamedTuple."""
    return {"__marca__": marca}


def modelo_sintetico(id_modelo):
    """Las cuatro claves que solicitar_visual lee de un modelo del enjambre
    (app.py:426-455). No lleva 'red' ni 'optimizador' a propósito: si el
    ensamblado los tocara, esto lo delataría con un KeyError."""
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
    vaciar(visualizador.cola_peticiones)
    return modelos, [m["snapshots"] for m in modelos]


# ── Escritor ────────────────────────────────────────────────────────────────

class Escritor(threading.Thread):
    """Emula a los dos puntos de mutación del hilo de entrenamiento que operan
    por TRAMO, sobre los MISMOS dicts que el hilo principal está iterando:

      fase A — borra la cola 25..30 entera, en una pasada. Es la purga:
               _purgar_snapshots_posteriores borra k >= corte
               (enjambre.py:508-509), nunca huecos intermedios.
      fase B — la reinserta entera, en una pasada. Es paso_modelo, que
               inserta arriba (enjambre.py:368).

    Las claves 0..24 no se tocan NUNCA, y eso es deliberado por tres razones
    distintas. La primera es de fidelidad: todo modelo nace con snapshots[0]
    (enjambre.py:61) y la purga borra por corte, así que un dict vacío o con
    huecos no es un estado alcanzable en producción. La segunda es de higiene:
    sin ellas el dict podría quedar vacío y disparar la guarda dura de D48
    (RuntimeError de app.py:436) o dejar el clamp sin candidatos (ValueError),
    dos excepciones que serían ARTEFACTO DEL MONTAJE y caerían en la cubeta
    "cualquier otra cosa", cuyo criterio es cero. La tercera es la que hundió
    al escritor anterior: con el dict nunca por debajo de 25 entradas, la
    iteración del clamp es LARGA y la ventana de (a1) existe de verdad.

    Y como epoca=30, mientras la cola volátil está presente el clamp elige una
    clave de ella —25..30, no la 0—, así que la ventana de (a2) también queda
    abierta aquí y no solo en C3, donde es forzada.

    Cuenta cada mutación en un contador propio, UNA UNIDAD POR OPERACIÓN sobre
    el dict (12 por dict y ciclo: 6 borrados + 6 inserciones), y captura
    cualquier excepción interna para reportarla: un escritor muerto tiene que
    ser VISIBLE, no silencioso — si muriera en la primera vuelta, C2 mediría un
    hilo principal a solas y daría cero carreras con aspecto de buena noticia.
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
    que dice medir. No mide el defecto: mide el instrumento.

    Por qué list(snapshots) y no una expresión generadora sobre el dict vivo:
    porque esa expresión es EXACTAMENTE lo que C2 mide, y la sonda levantaría
    el mismo RuntimeError que la hipótesis busca. list() sobre un dict recorre
    el iterador en C, sin frontera de bytecode donde ceder el GIL, así que
    materializa una foto y a partir de ahí la sonda trabaja sobre una LISTA,
    donde no existe ese error por construcción.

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
    """Las tres cubetas del prompt, contadas POR CLASE Y MENSAJE.

    'iteracion' recoge todo RuntimeError cuyo mensaje contenga "during
    iteration", sea cual sea el resto del texto, y lo DESGLOSA por mensaje
    exacto. CPython tiene al menos dos mensajes de esta familia —"dictionary
    changed size during iteration" cuando cambia el tamaño y "dictionary keys
    changed during iteration" cuando cambian las claves sin cambiar el tamaño,
    que es justo lo que puede producir un escritor que borra y reinserta— y
    filtrar solo por el primero mandaría un acierto del segundo a la cubeta
    'otras', cuyo criterio es cero.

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


def correr_bloque(amplificado, con_escritor):
    """Cuerpo compartido de C2 y C4: escena limpia, escritor arrancado o no,
    N llamadas. La ÚNICA diferencia entre las dos hipótesis es con_escritor —
    por eso C4 discrimina: si el control sin escritor también rompe, lo de C2
    no es atribuible a la concurrencia.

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

    print(f"  N llamadas                       {N_LLAMADAS}")
    print(f"  mutaciones del escritor          {esc.mutaciones}")
    print(f"  ritmo del escritor               {esc.mutaciones / dt:,.0f}"
          f" mutaciones/s   (sobre el tiempo de martilleo)")
    print(f"  tiempo total                     {dt:.2f} s"
          f"   ({N_LLAMADAS / dt:,.0f} llamadas/s)")
    print(f"  llamadas sin excepción           {N_LLAMADAS - c.total}")
    print(f"  [1] RuntimeError de iteración    {c.n_iteracion}")
    desglosar("mensaje", c.iteracion)
    print(f"  [2] KeyError                     {c.n_keyerror}")
    desglosar("mensaje", c.keyerror)
    print(f"  [3] cualquier otra cosa          {c.n_otras}")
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
        print(f"  SONDA: claves elegidas           "
              f"{dict(sorted(sonda.elegida.items()))}")
        print(f"  SONDA: excepciones (APARTE)      {sonda.n_errores}"
              f"   ESPERADO 0   (nunca entran en [1]/[2]/[3])")
        desglosar("sonda", sonda.errores)
    return c, esc, sonda, dt


# ════════════════════════════════════════════════════════════════════════════

print("=" * 78)
print("Arnés I14 — carrera del dict de snapshots entre el hilo principal "
      "(ensambla)")
print("            y el hilo de entrenamiento (muta). §4.2.c.3.0, EN ROJO.")
print(f"  app.solicitar_visual existe:   {hasattr(app, 'solicitar_visual')}")
print(f"  Python:                        {sys.version.split()[0]}")
print(f"  sys.getswitchinterval() ini:   {sys.getswitchinterval()!r}")
print(f"  N por condición:               {N_LLAMADAS}   "
      f"modelos: {N_MODELOS}   snapshots: 0..{max(CLAVES_SNAPSHOT)}   "
      f"epoca: {EPOCA}")
print(f"  cola volátil del escritor:     {CLAVES_VOLATILES[0]}.."
      f"{CLAVES_VOLATILES[-1]}   (fijas: 0..{CORTE_VOLATIL - 1})")
print("=" * 78)


# ── C1 ──────────────────────────────────────────────────────────────────────

titulo("C1 — INVENTARIO: el defecto sigue en el texto de app.py",
       "sin hilos. Se busca por el SÍMBOLO DESNUDO sobre el flujo de tokens "
       "de solicitar_visual, con comentarios y literales descartados")

fuente = inspect.getsource(app.solicitar_visual)

# tokenize en vez de una búsqueda de texto: descarta COMMENT y STRING por
# construcción, así que ni el docstring ni los comentarios de app.py —que
# nombran 'snapshots' y '_purgar_snapshots_posteriores' varias veces— pueden
# hacer pasar a C1 por accidente. Y busca NOMBRES, no fragmentos con
# paréntesis: reformatear el max() no debe romper la comprobación.
IGNORAR = {tokenize.COMMENT, tokenize.STRING, tokenize.NL, tokenize.NEWLINE,
           tokenize.INDENT, tokenize.DEDENT}
for _n in ("FSTRING_START", "FSTRING_MIDDLE", "FSTRING_END"):
    if hasattr(tokenize, _n):
        IGNORAR.add(getattr(tokenize, _n))

toks = [t.string for t in tokenize.generate_tokens(io.StringIO(fuente).readline)
        if t.type not in IGNORAR]


def hay_patron(comodines):
    """Busca una subsecuencia de tokens. None es comodín de un token."""
    n = len(comodines)
    for i in range(len(toks) - n + 1):
        if all(c is None or toks[i + j] == c
               for j, c in enumerate(comodines)):
            return True
    return False


# `for <lo que sea> in snapshots` — la iteración del clamp sobre el dict VIVO.
clamp = hay_patron(["for", None, "in", "snapshots"])
# `snapshots[epoca_efectiva]` — el subíndice de lectura, sin guarda.
lectura = hay_patron(["snapshots", "[", "epoca_efectiva", "]"])

print(f"  iteración del clamp              OBSERVADO {clamp}   ESPERADO True"
      f"   (patrón: for _ in snapshots, app.py:447)")
print(f"  subíndice de lectura             OBSERVADO {lectura}   ESPERADO True"
      f"   (patrón: snapshots[epoca_efectiva], app.py:456)")
print(f"  tokens analizados                {len(toks)}")
ok_c1 = clamp and lectura
print("  QUÉ SIGNIFICA: C1 no mide nada del defecto, solo que el texto no ha "
      "cambiado desde el análisis. Si falta cualquiera de los dos patrones, "
      "C2/C3/C4 dejan de probar lo que dicen probar y el arnés PARA aquí.")
anotar("C1 inventario: clamp iterando el dict vivo + lectura sin guarda", ok_c1)

if not ok_c1:
    print()
    print("=" * 78)
    print("  PARADA: app.solicitar_visual ya no contiene el patrón esperado.")
    print("  El arnés termina aquí SIN emitir ESTADO DEL DEFECTO — el estado")
    print("  del defecto es desconocido, no AUSENTE. Salida 1 por PARADA.")
    print("=" * 78)
    raise SystemExit(1)


# ── C2 ──────────────────────────────────────────────────────────────────────

titulo("C2 — CARRERA DURANTE LA ITERACIÓN (hipótesis diagnóstica)",
       "escritor borrando y reinsertando la cola 25..30 de los mismos dicts "
       "mientras el hilo principal clampa")

print()
print("  ── C2 (i) — intervalo de conmutación POR DEFECTO ──")
c2_i, esc_i, sonda_i, _ = correr_bloque(amplificado=False, con_escritor=True)

print()
print("  ── C2 (ii) — condiciones AMPLIFICADAS ──")
print("  La amplificación sube la FRECUENCIA de una ventana que YA EXISTE en")
print("  producción; no inventa un camino de código nuevo. El clamp de")
print("  app.py:447 itera el dict vivo con o sin sys.setswitchinterval: lo")
print("  único que cambia es cada cuánto el intérprete cede el GIL dentro de")
print("  esa ventana, y por tanto con qué probabilidad la mutación cae dentro.")
c2_ii, esc_ii, sonda_ii, _ = correr_bloque(amplificado=True, con_escritor=True)
print(f"  sys.getswitchinterval() restaurado  {sys.getswitchinterval()!r}")

# ── Guardas ABSOLUTAS del montaje. Van ANTES del criterio de aceptación: si
# el montaje colapsó, el recuento de excepciones de C2 no se interpreta.
print()
print("  ── SONDA DE MONTAJE: guardas absolutas ──")
_tams = [min(s.tam) for s in (sonda_i, sonda_ii) if s.tam]
tam_min = min(_tams) if _tams else None
claves_vistas = set(sonda_i.elegida) | set(sonda_ii.elegida)
alguna_no_cero = any(k != 0 for k in claves_vistas)
errores_sonda = sonda_i.n_errores + sonda_ii.n_errores

print(f"  tamaño mínimo observado          {tam_min}   ESPERADO > 1")
print(f"  claves elegidas (unión i+ii)     {sorted(claves_vistas)}"
      f"   ESPERADO al menos una != 0")
print(f"  excepciones de la sonda          {errores_sonda}   ESPERADO 0")
montaje_ok = tam_min is not None and tam_min > 1 and alguna_no_cero
sonda_ok = errores_sonda == 0
c2_interpretable = montaje_ok and sonda_ok
print("  PARA QUÉ ESTÁN: para descartar el colapso que ya se midió una vez — "
      "un escritor que vaciara el dict lo dejaría en {0}, con la iteración "
      "del clamp durando dos bytecodes y la clave elegida siendo siempre la "
      "única intocable. Ahí C2 daría cero por MONTAJE, no por ausencia del "
      "defecto, y las dos cosas se leen igual si nadie mira.")
if not montaje_ok:
    print("  ⛔ EL MONTAJE COLAPSÓ: C2 no prueba nada. El recuento de "
          "excepciones NO se interpreta.")
if not sonda_ok:
    print("  ⛔ LA SONDA FALLÓ: C2 queda NO INTERPRETABLE. Sus excepciones "
          "van en cubeta aparte, así que [1]/[2]/[3] siguen limpias, pero "
          "sin sonda no hay quien certifique el montaje.")

print()
donde = []
if c2_i.n_iteracion:
    donde.append("(i) por defecto")
if c2_ii.n_iteracion:
    donde.append("(ii) amplificada")
print(f"  RuntimeError de iteración en:    {donde if donde else 'NINGUNA'}"
      f"   ESPERADO al menos una")
print(f"  mutaciones (i)                   {esc_i.mutaciones}"
      f"   ESPERADO >= {PISO_MUTACIONES}")
print(f"  mutaciones (ii)                  {esc_ii.mutaciones}"
      f"   ESPERADO >= {PISO_MUTACIONES}")
print(f"  'otra cosa' (i) / (ii)           {c2_i.n_otras} / {c2_ii.n_otras}"
      f"   ESPERADO 0 / 0")
print(f"  C2 interpretable                 {c2_interpretable}   ESPERADO True")

ok_c2 = (c2_interpretable
         and bool(donde)
         and esc_i.mutaciones >= PISO_MUTACIONES
         and esc_ii.mutaciones >= PISO_MUTACIONES
         and c2_i.n_otras == 0 and c2_ii.n_otras == 0)
print("  POR QUÉ EL PISO DE MUTACIONES: es un piso ABSOLUTO, no una medida. "
      "Está para que un escritor que nunca arrancó (o que murió en la primera "
      "vuelta) no produzca un resultado vacío con aspecto de buena noticia.")
print("  GÉNERO: DIAGNÓSTICO. Hoy PASA significa 'el defecto se observó'. "
      "Cuando §4.2.c.3.1 lo arregle, este criterio se reescribe entero.")
anotar("C2 carrera durante la iteración del clamp (a1)", ok_c2,
       f"iteración={c2_i.n_iteracion}+{c2_ii.n_iteracion}  "
       f"KeyError={c2_i.n_keyerror}+{c2_ii.n_keyerror}")


# ── C3 ──────────────────────────────────────────────────────────────────────

titulo("C3 — CARRERA ENTRE EL CLAMP Y LA LECTURA (ventana FORZADA)",
       "sin hilos, determinista: una sola llamada a solicitar_visual()")


class DictQuePurga(dict):
    """dict que, en su PRIMER __getitem__, borra la clave pedida y después
    delega en super(). Eso coloca el borrado exactamente en la ventana que
    _purgar_snapshots_posteriores (enjambre.py:509) puede ocupar: entre el
    clamp de app.py:447 y la lectura de app.py:456.

    El primer __getitem__ ES esa lectura, y no otra cosa: `if not snapshots`
    pasa por __len__ y el clamp por __iter__, ninguno por __getitem__. La
    lectura de modelo_dict["snapshots"] es un subíndice sobre el dict del
    modelo, que sigue siendo un dict normal."""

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
publicadas_c3 = vaciar(visualizador.cola_peticiones)

print(f"  excepción                        OBSERVADO "
      f"{type(err_c3).__name__ if err_c3 is not None else None}"
      f"   ESPERADO KeyError")
print(f"  mensaje                          OBSERVADO {err_c3!r}")
print(f"  la trampa se disparó             OBSERVADO {trampa.disparado}"
      f"   ESPERADO True   (clave borrada: {trampa.clave_borrada!r})")
print(f"  peticiones publicadas            OBSERVADO {publicadas_c3}"
      f"   ESPERADO 0   (la excepción sale antes del put)")

ok_c3 = isinstance(err_c3, KeyError)
print("  QUÉ DEMUESTRA C3: la AUSENCIA DE UNA GUARDA en la lectura, con una "
      "ventana FORZADA. `snapshots[epoca_efectiva]` no tiene .get(), ni "
      "try/except, ni re-chequeo de pertenencia, y el render loop de main.py "
      "no envuelve nada: el KeyError sube hasta arriba y mata la aplicación.")
print("  QUÉ NO MIDE C3: ninguna FRECUENCIA. La ventana la abre aquí la "
      "trampa, no el azar. En producción la purga solo se dispara cuando un "
      "modelo TERMINA (enjambre.py:555/578/584/590), así que este camino es "
      "raro — raro no es lo mismo que imposible, y no hay guarda ninguna.")
anotar("C3 lectura del state_dict sin guarda (a2)", ok_c3,
       f"clave borrada={trampa.clave_borrada!r}")


# ── C4 ──────────────────────────────────────────────────────────────────────

titulo("C4 — CONTROL SIN ESCRITOR (discriminación)",
       "las mismas N llamadas, las mismas dos condiciones, escritor SIN "
       "ARRANCAR")

print()
print("  ── C4 (i) — intervalo de conmutación POR DEFECTO ──")
c4_i, _, _, _ = correr_bloque(amplificado=False, con_escritor=False)

print()
print("  ── C4 (ii) — condiciones AMPLIFICADAS ──")
c4_ii, _, _, _ = correr_bloque(amplificado=True, con_escritor=False)
print(f"  sys.getswitchinterval() restaurado  {sys.getswitchinterval()!r}")

print()
print(f"  excepciones totales (i)          {c4_i.total}   ESPERADO 0")
print(f"  excepciones totales (ii)         {c4_ii.total}   ESPERADO 0")
ok_c4 = c4_i.total == 0 and c4_ii.total == 0
print("  QUÉ DISCRIMINA: si aquí saliera algo, lo de C2 no sería atribuible "
      "a la concurrencia y el arnés estaría SUCIO — el escritor sería un "
      "acompañante, no la causa, y habría que buscar el fallo en el montaje.")
anotar("C4 control sin escritor: cero excepciones", ok_c4,
       f"{c4_i.total} / {c4_ii.total}")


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
print()
print(f"  {n_ok}/{len(VEREDICTOS)} hipótesis")

# El arnés está LIMPIO si C1 inventarió el defecto, C4 no rompe sin escritor,
# el escritor mutó de verdad, la sonda certifica el montaje y no salió nada
# fuera de las dos familias esperadas. Es una afirmación sobre el ARNÉS, no
# sobre el defecto: por eso se imprime aparte.
limpio = (ok_c1 and ok_c4 and c2_interpretable
          and esc_i.mutaciones >= PISO_MUTACIONES
          and esc_ii.mutaciones >= PISO_MUTACIONES
          and c2_i.n_otras == 0 and c2_ii.n_otras == 0
          and esc_i.error is None and esc_ii.error is None)
print(f"  ARNÉS: {'LIMPIO' if limpio else 'SUCIO'}")
if not limpio:
    print("  ARNÉS SUCIO: la evidencia de C2 no es atribuible a la "
          "concurrencia. C3 sigue siendo válida — es determinista y no usa "
          "el escritor —, pero lo de C2 hay que descartarlo.")

# ── La línea final se DERIVA. Nunca se escribe a mano ni se fija. ────────────
# a1 exige que C2 sea INTERPRETABLE: con el montaje colapsado o la sonda rota,
# el recuento de excepciones no se lee, y no leerlo es distinto de leer cero.
a1 = c2_interpretable and (c2_i.n_iteracion > 0 or c2_ii.n_iteracion > 0)
a2 = isinstance(err_c3, KeyError)
presente = a1 or a2

print()
print(f"  (a1) RuntimeError de iteración observado: {a1}   [C2]")
print(f"  (a2) KeyError sin guarda observado:       {a2}   [C3]")
print(f"  ESTADO DEL DEFECTO: {'PRESENTE' if presente else 'AUSENTE'}")
print(f"  salida del proceso: {1 if presente else 0}")
print("=" * 78)

raise SystemExit(1 if presente else 0)
