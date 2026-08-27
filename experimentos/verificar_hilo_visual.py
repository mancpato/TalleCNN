"""
experimentos/verificar_hilo_visual.py — TalleCNN
Arnés de verificación del hilo visual y su canal (§4.2.c.1), tal como viven al
final de visualizador.py. Headless: no abre display, no construye UI, no toca
app.py ni main.py — la integración es §4.2.c.2 y §4.2.c.3, y meterla aquí
confundiría lo que se está verificando.

Invocación:
    PYTHONPATH=. python experimentos/verificar_hilo_visual.py

Re-ejecutable: cada verificación arranca y detiene su propio hilo, y al final
se comprueba explícitamente que no queda hilo vivo ni cola con residuos.

Ninguna verificación emite un veredicto cableado. Cada una imprime LO
OBSERVADO junto al número que se esperaba y, donde hay dos casos que deben
diferir (FIFO ingenuo contra descarte; hilo que muere contra hilo que
sobrevive), imprime la comparación entera para que la evidencia sea el
contraste y no una afirmación del arnés.

La sincronización con el hilo se hace SIEMPRE con threading.Event, nunca con
sleeps: un sleep es una carrera disfrazada de espera, y una carrera en un
arnés de concurrencia produce números que no significan nada.
"""

import ast
import pathlib
import queue
import statistics
import threading
import time

import visualizador


RAIZ = pathlib.Path(__file__).resolve().parent.parent

# Módulos que la frontera de capas de visualizador.py prohíbe (docstring del
# módulo). No es una lista de "cosas feas": cada uno de estos, importado aquí,
# reintroduce el ciclo o el estado global que D41 eliminó por construcción.
PROHIBIDOS = {"config", "app", "estados", "ui", "dearpygui", "enjambre",
              "datos"}

# Los que sí deben estar tras §4.2.c.1: los cuatro de siempre más los de la
# maquinaria del hilo, todos de la biblioteca estándar. `time` no estaba en el
# plan de la subtarea y se anota aquí a propósito: lo pide detener_hilo_visual
# para informar del tiempo REAL esperado en vez del pedido, y dejarlo fuera de
# esta lista haría que H1 lo denunciara en cada corrida como si fuera deriva.
ESPERADOS = {"typing", "torch", "torch.nn", "gradcam", "modelo", "queue",
             "threading", "time"}

# Referencia conocida de §4.1.a/§4.2.b para el coste de una celda del enjambre
# en CPU. No se ajusta desde aquí: si la medición se desvía, se reporta.
REFERENCIA_MS_POR_MODELO = 2.5


def titulo(clave, texto):
    print()
    print("=" * 78)
    print(f"{clave} — {texto}")
    print("=" * 78)


def vaciar(cola):
    """Saca todo lo que haya en una cola y lo devuelve como lista."""
    sacados = []
    while True:
        try:
            sacados.append(cola.get_nowait())
        except queue.Empty:
            return sacados


class DobleRetenido:
    """
    Doble de calcular_paquete que BLOQUEA la primera llamada dentro de un
    Event y deja pasar todas las siguientes. Sirve para retener al hilo
    dentro del cálculo de forma determinista mientras el arnés llena la cola.

    La primera llamada es una petición CEBO del propio arnés, publicada antes
    que las que se están midiendo: retener al hilo dentro de una de las
    peticiones medidas contaría su propio paquete y falsearía la cuenta.
    """

    def __init__(self):
        self.entrado = threading.Event()   # el hilo ya está retenido
        self.soltar = threading.Event()    # el arnés le da paso
        self.llamadas = 0

    def __call__(self, peticion):
        self.llamadas += 1
        if self.llamadas == 1:
            self.entrado.set()
            self.soltar.wait()
        return f"paquete-de({peticion!r})"


# ── H1 — FRONTERA ────────────────────────────────────────────────────────────

titulo("H1", "frontera de imports de visualizador.py, por AST")

arbol = ast.parse((RAIZ / "visualizador.py").read_text(encoding="utf-8"))
importados = set()
for nodo in ast.walk(arbol):
    if isinstance(nodo, ast.Import):
        for alias in nodo.names:
            importados.add(alias.name)
    elif isinstance(nodo, ast.ImportFrom):
        if nodo.module:
            importados.add(nodo.module)

print("importados por visualizador.py:", sorted(importados))
print("esperados                     :", sorted(ESPERADOS))
print("esperados que FALTAN          :", sorted(ESPERADOS - importados))
print("presentes no esperados        :", sorted(importados - ESPERADOS))
print("prohibidos PRESENTES          :", sorted(importados & PROHIBIDOS))
print("prohibidos ausentes           :", sorted(PROHIBIDOS - importados))


# ── H2 — CICLO DE VIDA ───────────────────────────────────────────────────────

titulo("H2", "arranque, idempotencia del arranque y parada con píldora")

visualizador.arrancar_hilo_visual()
handle_1 = visualizador.hilo_visual
print(f"tras arrancar_hilo_visual()  : handle={handle_1!r}")
print(f"                               vivo={handle_1.is_alive()}  "
      f"daemon={handle_1.daemon}")

visualizador.arrancar_hilo_visual()
handle_2 = visualizador.hilo_visual
print(f"tras arrancar OTRA VEZ       : handle={handle_2!r}")
print(f"  ¿mismo objeto? handle_1 is handle_2 -> {handle_1 is handle_2}  "
      f"(un arranque no idempotente daría False y dos hilos vivos)")
print(f"  hilos vivos con ese nombre : "
      f"{sum(1 for t in threading.enumerate() if t is handle_1 or t is handle_2)}")

print(f"cola_peticiones vacía antes de la píldora: "
      f"{visualizador.cola_peticiones.empty()}  "
      f"(el hilo está bloqueado en get(), ocioso)")

t0 = time.perf_counter()
murio = visualizador.detener_hilo_visual(timeout=2.0)
ms_h2 = (time.perf_counter() - t0) * 1000.0
print(f"detener_hilo_visual(2.0)     : murió={murio}  "
      f"en {ms_h2:.2f} ms (timeout era 2000 ms)")
print(f"handle.is_alive() después    : {handle_1.is_alive()}")


# ── H3 — DESCARTE ────────────────────────────────────────────────────────────

titulo("H3", "descarte: de cinco peticiones encoladas solo sobrevive la última")

doble = DobleRetenido()
real = visualizador.calcular_paquete
visualizador.calcular_paquete = doble

visualizador.arrancar_hilo_visual()

# Cebo: retiene al hilo DENTRO de calcular_paquete. Token 0, distinto de los
# cinco que se miden, para poder separar su paquete de los de la medición.
visualizador.cola_peticiones.put((0, "CEBO"))
doble.entrado.wait()
print("hilo retenido dentro de calcular_paquete (cebo, token 0)")

for token in (1, 2, 3, 4, 5):
    visualizador.cola_peticiones.put((token, f"pet-{token}"))
print(f"cinco peticiones encoladas, tokens 1..5  "
      f"(en cola: {visualizador.cola_peticiones.qsize()})")

doble.soltar.set()

# El hilo emite el paquete del cebo y luego drena. Se espera a que la cola de
# peticiones quede vacía Y a que hayan salido los dos paquetes posibles.
paquetes = []
plazo = time.perf_counter() + 5.0
while time.perf_counter() < plazo and len(paquetes) < 2:
    try:
        paquetes.append(visualizador.cola_paquetes.get(timeout=0.05))
    except queue.Empty:
        pass

tokens_salidos = [tk for tk, _ in paquetes]
de_las_cinco = [tk for tk in tokens_salidos if tk != 0]
print(f"tokens de TODOS los paquetes salidos : {tokens_salidos}  "
      f"(el 0 es el cebo)")
print(f"paquetes de las cinco medidas        : {len(de_las_cinco)}  "
      f"esperado 1")
print(f"token superviviente de las cinco     : {de_las_cinco}  "
      f"esperado [5] (la ÚLTIMA)")
print(f"descartadas()                        : "
      f"{visualizador.descartadas()}  esperado 4")
print("comparación: un FIFO ingenuo habría dado 5 paquetes de las cinco y "
      "descartadas()==0")
print(f"llamadas al doble                    : {doble.llamadas}  "
      f"(1 cebo + 1 superviviente = 2 si hubo descarte; 6 si no lo hubo)")

visualizador.detener_hilo_visual(timeout=2.0)
visualizador.calcular_paquete = real
print(f"residuos: peticiones={vaciar(visualizador.cola_peticiones)}  "
      f"paquetes={[tk for tk, _ in vaciar(visualizador.cola_paquetes)]}")


# ── H4 — PÍLDORA CON HILO OCIOSO ─────────────────────────────────────────────

titulo("H4", "latencia cruda de la píldora partiendo de bloqueo en get()")

visualizador.arrancar_hilo_visual()
handle = visualizador.hilo_visual
print(f"hilo vivo={handle.is_alive()}  "
      f"cola_peticiones vacía={visualizador.cola_peticiones.empty()}  "
      f"(nada que procesar: está bloqueado en get())")

t0 = time.perf_counter()
murio = visualizador.detener_hilo_visual(timeout=2.0)
ms_h4 = (time.perf_counter() - t0) * 1000.0
print(f"ms desde detener_hilo_visual hasta la muerte: {ms_h4:.3f} ms")
print(f"murió={murio}   timeout={2000.0:.1f} ms")
print("lectura: unos pocos ms ⇒ despertó por la píldora. Cerca del timeout ⇒ "
      "la píldora NO está despertándolo y sale por otra vía; eso se reporta, "
      "no se cuenta como éxito.")


# ── H5 — TOKEN ───────────────────────────────────────────────────────────────

titulo("H5", "el token viaja opaco: 7, 42, 1009 → sobrevive 1009 sin tocar")

doble = DobleRetenido()
real = visualizador.calcular_paquete
visualizador.calcular_paquete = doble

visualizador.arrancar_hilo_visual()
visualizador.cola_peticiones.put((0, "CEBO"))
doble.entrado.wait()

for token in (7, 42, 1009):
    visualizador.cola_peticiones.put((token, f"pet-{token}"))
print("encolados tokens 7, 42, 1009 con el hilo retenido")
doble.soltar.set()

paquetes = []
plazo = time.perf_counter() + 5.0
while time.perf_counter() < plazo and len(paquetes) < 2:
    try:
        paquetes.append(visualizador.cola_paquetes.get(timeout=0.05))
    except queue.Empty:
        pass

tokens_salidos = [tk for tk, _ in paquetes]
de_los_tres = [(tk, pq) for tk, pq in paquetes if tk != 0]
print(f"tokens salidos (incluye cebo 0): {tokens_salidos}")
print(f"tokens de los tres medidos     : {[tk for tk, _ in de_los_tres]}  "
      f"esperado [1009]")
for tk, pq in de_los_tres:
    print(f"  token devuelto={tk!r}  tipo={type(tk).__name__}  "
          f"¿igual al publicado 1009? {tk == 1009}  "
          f"¿el hilo lo modificó? {tk != 1009}")
    print(f"  carga del paquete: {pq!r}")
print(f"descartadas(): {visualizador.descartadas()}  esperado 2")

visualizador.detener_hilo_visual(timeout=2.0)
visualizador.calcular_paquete = real
print(f"residuos: peticiones={vaciar(visualizador.cola_peticiones)}  "
      f"paquetes={[tk for tk, _ in vaciar(visualizador.cola_paquetes)]}")


# ── H6 — SUPERVIVENCIA ───────────────────────────────────────────────────────

titulo("H6", "calcular_paquete lanza en la 1ª llamada; el hilo debe sobrevivir")


class DobleQueRevienta:
    """
    Falla en la primera llamada y funciona en la segunda. `fallado` avisa al
    arnés de que la excepción ya se lanzó, para publicar la segunda petición
    sin sleeps.
    """

    def __init__(self):
        self.fallado = threading.Event()
        self.llamadas = 0

    def __call__(self, peticion):
        self.llamadas += 1
        if self.llamadas == 1:
            self.fallado.set()
            raise RuntimeError("fallo inyectado por el arnés (H6)")
        return f"paquete-de({peticion!r})"


doble6 = DobleQueRevienta()
real = visualizador.calcular_paquete
visualizador.calcular_paquete = doble6

visualizador.arrancar_hilo_visual()
handle = visualizador.hilo_visual

visualizador.cola_peticiones.put((101, "pet-que-revienta"))
doble6.fallado.wait()
print("primera petición (token 101) hizo lanzar a calcular_paquete")
print(f"hilo vivo justo tras la excepción: {handle.is_alive()}")

visualizador.cola_peticiones.put((102, "pet-buena"))
try:
    segundo = visualizador.cola_paquetes.get(timeout=5.0)
except queue.Empty:
    segundo = None
print(f"segundo paquete (token 102): {segundo!r}")
print("comparación: sin try/except el hilo muere en la primera y este segundo "
      "paquete es None para siempre; con try/except sale (102, ...).")
print(f"llamadas al doble: {doble6.llamadas}  esperado 2")
print(f"hilo vivo al final: {handle.is_alive()}  esperado True")

visualizador.detener_hilo_visual(timeout=2.0)
visualizador.calcular_paquete = real
print(f"residuos: peticiones={vaciar(visualizador.cola_peticiones)}  "
      f"paquetes={[tk for tk, _ in vaciar(visualizador.cola_paquetes)]}")


# ── H7 — EXTREMO A EXTREMO, SIN PARCHEOS ─────────────────────────────────────

titulo("H7", "calcular_paquete real, módulo por defecto: forma y coste")

# Estos imports viven AQUÍ y no arriba a propósito: son el peso pesado
# (descarga/caché del dataset) y las verificaciones H1–H6 no los necesitan.
# El arnés puede importarlos; visualizador.py no (H1).
import config
import estados
import app
import enjambre

estados.app.dataset = config.DATASET_DEFECTO
estados.app.dispositivo = "cpu"
app.motor.modulo_activo = config.MODULO_DEFECTO
app.cargar_dataset()

imagen_idx = app.motor.imagen_activa_idx
imagen = app.motor.imagenes_carrete[imagen_idx]
etiqueta_verdadera = imagen_idx   # etiquetas_carrete = range(n_clases) (D35)

modelos = enjambre.generar_enjambre(config.MODULO_DEFECTO,
                                    config.DATASET_DEFECTO,
                                    config.SEMILLA_DEFECTO,
                                    "cpu")
print(f"módulo por defecto={config.MODULO_DEFECTO!r}  "
      f"dataset={config.DATASET_DEFECTO!r}  modelos={len(modelos)}")
print(f"imagen_idx={imagen_idx}  forma={tuple(imagen.shape)}  "
      f"clase_objetivo={etiqueta_verdadera}")

peticion = visualizador.PeticionVisual(
    epoca=0,
    imagen=imagen,
    imagen_idx=imagen_idx,
    clase_objetivo=etiqueta_verdadera,
    modelo_seleccionado=modelos[0]["id"],
    modelos=tuple(
        visualizador.EntradaModelo(id=m["id"],
                                   arquitectura=m["arquitectura"],
                                   state_dict=m["snapshots"][0])
        for m in modelos),
)

visualizador.arrancar_hilo_visual()

visualizador.cola_peticiones.put((77, peticion))
token, paquete = visualizador.cola_paquetes.get(timeout=60.0)
print(f"token devuelto={token}  tipo del paquete="
      f"{type(paquete).__name__}")
print(f"epoca={paquete.epoca}  imagen_idx={paquete.imagen_idx}  "
      f"clase_objetivo={paquete.clase_objetivo}  "
      f"modelo_seleccionado={paquete.modelo_seleccionado}")
print(f"resultados: {len(paquete.resultados)}  esperado {len(modelos)} "
      f"(uno por modelo)")
for r in paquete.resultados:
    print(f"  id={r.id}  cam={'None' if r.cam is None else 'ResultadoGradCAM'}"
          f"  feature_maps="
          f"{'None' if r.feature_maps is None else len(r.feature_maps)}"
          f"  error={r.error}")

# Medición: 10 de calentamiento (compilación de núcleos, cachés de torch) y 30
# medidas. MEDIANA, no media: una sola pausa del planificador desplaza la
# media y no dice nada del coste típico.
def una_vuelta():
    t = time.perf_counter()
    visualizador.cola_peticiones.put((0, peticion))
    visualizador.cola_paquetes.get(timeout=60.0)
    return (time.perf_counter() - t) * 1000.0


for _ in range(10):
    una_vuelta()
muestras = [una_vuelta() for _ in range(30)]

mediana = statistics.median(muestras)
print()
print(f"30 repeticiones tras 10 de calentamiento, {len(modelos)} modelos:")
print(f"  MEDIANA = {mediana:.3f} ms   min = {min(muestras):.3f} ms   "
      f"max = {max(muestras):.3f} ms")
print(f"  por modelo: mediana = {mediana / len(modelos):.3f} ms   "
      f"referencia conocida = {REFERENCIA_MS_POR_MODELO} ms")
print(f"  cociente observado/referencia = "
      f"{(mediana / len(modelos)) / REFERENCIA_MS_POR_MODELO:.2f}×  "
      f"(desviación grande ⇒ se REPORTA, la referencia no se toca)")

visualizador.detener_hilo_visual(timeout=2.0)


# ── CIERRE ───────────────────────────────────────────────────────────────────

titulo("CIERRE", "el arnés no puede dejar hilos vivos ni colas con residuos")

handle_final = visualizador.hilo_visual
print(f"hilo_visual={handle_final!r}")
print(f"is_alive()={handle_final.is_alive() if handle_final else None}  "
      f"esperado False")
sobras_pet = vaciar(visualizador.cola_peticiones)
sobras_paq = vaciar(visualizador.cola_paquetes)
print(f"residuos en cola_peticiones: {len(sobras_pet)}  esperado 0")
print(f"residuos en cola_paquetes  : {len(sobras_paq)}  esperado 0  "
      f"tokens={[tk for tk, _ in sobras_paq]}")
print(f"hilos no-daemon vivos ajenos al principal: "
      f"{[t.name for t in threading.enumerate() if t is not threading.main_thread()]}")
