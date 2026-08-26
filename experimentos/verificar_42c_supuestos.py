"""
verificar_42c_supuestos.py — TalleCNN

Arnés de DIAGNÓSTICO para §4.2.c. NO implementa nada y NO modifica ningún
archivo de producción: toda alteración de comportamiento se hace por
monkeypatch en memoria, dentro de este proceso (o de un subproceso hijo).

Recoge evidencia cruda para cerrar las decisiones de diseño D44–D48.
Re-ejecutable: no escribe en disco ni deja estado persistente.

Invocación exacta:

    PYTHONPATH=. python experimentos/verificar_42c_supuestos.py

El informe se imprime por consola, una sección por verificación (V1–V8), con
los números crudos. Ninguna sección emite veredicto de aceptación: solo
HECHOS OBSERVADOS y, donde el encargo lo pide, la COMPARACIÓN EXPLÍCITA entre
dos casos que deben dar salidas distintas.
"""

import ast
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent


def titulo(t):
    print()
    print("═" * 78)
    print(t)
    print("═" * 78)


def sub(t):
    print()
    print("── " + t + " " + "─" * max(0, 74 - len(t)))


# ════════════════════════════════════════════════════════════════════════════
# V1 — inventario textual (lectura pura, sin ejecutar nada de la app)
# ════════════════════════════════════════════════════════════════════════════

def archivos_py():
    """Todos los .py del repo excluyendo caché y este propio arnés."""
    salida = []
    for p in sorted(RAIZ.rglob("*.py")):
        partes = set(p.parts)
        if "__pycache__" in partes:
            continue
        if p.name == Path(__file__).name:
            continue
        salida.append(p)
    return salida


def v1():
    titulo("V1 — Inventario textual (archivo:línea contra el commit actual)")

    sub("V1.a — llamadas a estados.notificar en el repo")
    patron = re.compile(r"\bestados\.notificar\s*\(")
    # Dentro de estados.py la llamada sería `notificar(` sin prefijo: se busca
    # aparte para no dar un inventario falsamente vacío en ese archivo.
    patron_local = re.compile(r"(?<![\w.])notificar\s*\(")
    total = 0
    for p in archivos_py():
        rel = p.relative_to(RAIZ)
        lineas = p.read_text(encoding="utf-8").splitlines()
        for i, linea in enumerate(lineas, 1):
            hit = patron.search(linea)
            if not hit and p.name == "estados.py":
                hit = patron_local.search(linea)
                # excluir la propia definición
                if linea.lstrip().startswith("def "):
                    hit = None
            if hit:
                total += 1
                print(f"  {rel}:{i}: {linea.strip()}")
    print(f"  → total de llamadas encontradas: {total}")

    sub("V1.b — llamadas a funciones dpg.* dentro de estados.py")
    p = RAIZ / "estados.py"
    lineas = p.read_text(encoding="utf-8").splitlines()
    patron_dpg = re.compile(r"\bdpg\.(\w+)\s*\(")
    encontrados = []
    for i, linea in enumerate(lineas, 1):
        for m in patron_dpg.finditer(linea):
            encontrados.append((i, m.group(1), linea.strip()))
    for i, fn, txt in encontrados:
        print(f"  estados.py:{i}: dpg.{fn}(...)   |  {txt}")
    print(f"  → total: {len(encontrados)} llamadas dpg.* en estados.py")
    distintas = sorted(set(fn for _, fn, _ in encontrados))
    print(f"  → funciones distintas: {distintas}")

    sub("V1.c — orden relativo en main.main()")
    src = (RAIZ / "main.py").read_text(encoding="utf-8")
    lineas_main = src.splitlines()
    arbol = ast.parse(src)
    rango = None
    for nodo in ast.walk(arbol):
        if isinstance(nodo, ast.FunctionDef) and nodo.name == "main":
            rango = (nodo.lineno, nodo.end_lineno)
    if rango is None:
        print("  main.main() NO encontrada — PARADA de esta subverificación")
        return
    ini, fin = rango
    print(f"  main.main() ocupa main.py:{ini}-{fin}")
    marcas = [
        ("dpg.show_viewport()", re.compile(r"\bdpg\.show_viewport\s*\(")),
        ("app.arrancar()", re.compile(r"\bapp\.arrancar\s*\(")),
        ("dpg.set_exit_callback(...)", re.compile(r"\bdpg\.set_exit_callback\s*\(")),
        ("while dpg.is_dearpygui_running()",
         re.compile(r"while\s+dpg\.is_dearpygui_running\s*\(")),
    ]
    hallazgos = []
    for n in range(ini, fin + 1):
        linea = lineas_main[n - 1]
        for nombre, pat in marcas:
            if pat.search(linea):
                hallazgos.append((n, nombre, linea.strip()))
    hallazgos.sort()
    print("  Orden observado (por número de línea creciente):")
    for pos, (n, nombre, txt) in enumerate(hallazgos, 1):
        print(f"    {pos}. main.py:{n}  {nombre}")
        print(f"         {txt}")
    faltan = [nombre for nombre, _ in marcas
              if nombre not in [h[1] for h in hallazgos]]
    if faltan:
        print(f"  ⚠ NO encontradas dentro de main(): {faltan}")


# ════════════════════════════════════════════════════════════════════════════
# V2 — Dear PyGui sin contexto creado (cada caso en subproceso separado)
# ════════════════════════════════════════════════════════════════════════════
#
# El caso A seguirá muriendo con -11 para siempre, y eso es correcto: mide el
# comportamiento de dearpygui EN CRUDO, no el de nuestro código. D44 sacó dpg
# de estados.py; no cambió (ni podía cambiar) lo que hace la librería cuando se
# la llama sin contexto. Un día en que el caso A devolviera un valor sería
# noticia sobre dearpygui, no sobre TalleCNN.

CODIGO_V2_A = (
    "import dearpygui.dearpygui as dpg\n"
    "print('RESULTADO:', dpg.does_item_exist('x'))\n"
)
CODIGO_V2_B = (
    "import dearpygui.dearpygui as dpg\n"
    "dpg.create_context()\n"
    "print('RESULTADO:', dpg.does_item_exist('x'))\n"
)


def correr_subproceso(codigo, etiqueta):
    """Ejecuta `python -c codigo` en un proceso hijo y reporta todo en crudo.
    Se usa subproceso porque uno de los casos puede abortar el intérprete y no
    dejar excepción capturable."""
    r = subprocess.run([sys.executable, "-c", codigo],
                       cwd=str(RAIZ), capture_output=True, text=True)
    print(f"  [{etiqueta}] returncode = {r.returncode}")
    print(f"  [{etiqueta}] stdout ({len(r.stdout)} chars):")
    for l in (r.stdout.rstrip().splitlines() or ["<vacío>"]):
        print("      " + l)
    print(f"  [{etiqueta}] stderr ({len(r.stderr)} chars):")
    for l in (r.stderr.rstrip().splitlines() or ["<vacío>"]):
        print("      " + l)
    return r


def clasificar(r):
    """Clasifica el desenlace de un subproceso: valor devuelto, excepción
    (con tipo) o muerte del proceso sin traceback."""
    tiene_tb = "Traceback (most recent call last)" in r.stderr
    if r.returncode == 0:
        m = re.search(r"RESULTADO:\s*(.*)", r.stdout)
        return ("valor", m.group(1).strip() if m else "<sin marca RESULTADO>")
    if tiene_tb:
        lineas = [l for l in r.stderr.rstrip().splitlines() if l.strip()]
        return ("excepcion", lineas[-1] if lineas else "<traceback vacío>")
    return ("muerte_proceso",
            f"returncode={r.returncode} sin traceback")


def v2():
    titulo("V2 — dearpygui sin create_context() (subprocesos separados)")
    print("  Caso A: does_item_exist('x') SIN create_context()")
    ra = correr_subproceso(CODIGO_V2_A, "A")
    print()
    print("  Caso B: does_item_exist('x') CON create_context() previo")
    rb = correr_subproceso(CODIGO_V2_B, "B")

    ca, da = clasificar(ra)
    cb, db = clasificar(rb)
    sub("V2 — comparación explícita A vs B")
    print(f"  A → desenlace={ca}  detalle={da}")
    print(f"  B → desenlace={cb}  detalle={db}")
    if (ca, da) == (cb, db):
        print("  ⚠ A y B dan la MISMA salida: la prueba NO discrimina.")
    else:
        print("  A y B dan salidas DISTINTAS.")
    return ca


# ════════════════════════════════════════════════════════════════════════════
# V3 — caché de dataset ausente (monkeypatch en memoria, sin borrar disco)
# ════════════════════════════════════════════════════════════════════════════
#
# CAMBIO DE GÉNERO tras d5ce397 (D44). Nació como prueba DIAGNÓSTICA: el caso
# parcheado moría con -11 y el control retornaba, y su veredicto exigía que los
# dos DIFIRIERAN — la diferencia era la prueba del defecto. Ese defecto era la
# vía app.cargar_dataset → datos.obtener_dataset(notificar_descarga=
# estados.notificar) → dpg.does_item_exist sin contexto.
#
# D44 lo arregló. Los dos casos dan ahora returncode 0, y exigir que difieran
# convertiría el arreglo en un falso fallo. La capacidad de discriminación de
# una prueba es relativa a un defecto concreto: extinguido el defecto, la
# prueba no se rompe, cambia de género. V3 es hoy una prueba de REGRESIÓN y su
# criterio se reescribe en consecuencia:
#
#   AMBOS casos deben dar returncode 0.
#   Un desenlace distinto de 0 en CUALQUIERA de los dos es el fallo.
#
# La mecánica no cambia: mismo parcheo, mismos dos casos, misma ejecución en
# subproceso. Solo cambia qué significa el resultado.

CODIGO_V3 = r'''
import sys, traceback
sys.path.insert(0, {raiz!r})
PARCHEAR = {parchear!r}
import datos, app, estados
if PARCHEAR:
    datos._dataset_en_cache = lambda nombre: False
    print("MARCA: _dataset_en_cache parcheado -> False")
else:
    print("MARCA: sin parcheo (caché real)")
print("MARCA: caché real para", estados.app.dataset, "=",
      __import__("datos")._dataset_en_cache(estados.app.dataset)
      if not PARCHEAR else "<enmascarada por el parcheo>")
try:
    app.cargar_dataset()
    print("RESULTADO: cargar_dataset() retornó sin excepción")
except BaseException as e:
    print("RESULTADO: excepción", type(e).__name__, "->", e)
    traceback.print_exc()
print("MARCA: fin del caso")
'''


def v3(en_subproceso):
    titulo("V3 — app.cargar_dataset() con caché ausente (parcheada) vs control")
    print(f"  Modo de ejecución: {'SUBPROCESO' if en_subproceso else 'EN PROCESO'}")
    print("  (subproceso obligatorio si V2 caso A mata el intérprete o lanza)")
    print("  NOTA: no se borra nada del disco; solo se parchea")
    print("        datos._dataset_en_cache en memoria. NO se crea contexto dpg.")

    resultados = {}
    for etiqueta, parchear in (("PARCHEADO (caché ausente)", True),
                               ("CONTROL (caché presente)", False)):
        sub(f"V3 — caso {etiqueta}")
        if en_subproceso:
            codigo = CODIGO_V3.format(raiz=str(RAIZ), parchear=parchear)
            r = correr_subproceso(codigo, etiqueta)
            resultados[etiqueta] = clasificar(r)
        else:
            import datos, app, estados
            original = datos._dataset_en_cache
            try:
                if parchear:
                    datos._dataset_en_cache = lambda nombre: False
                    print("  MARCA: _dataset_en_cache parcheado -> False")
                else:
                    print("  MARCA: sin parcheo (caché real) =",
                          datos._dataset_en_cache(estados.app.dataset))
                try:
                    app.cargar_dataset()
                    resultados[etiqueta] = ("valor",
                                            "retornó sin excepción")
                    print("  RESULTADO: cargar_dataset() retornó sin excepción")
                except BaseException as e:
                    resultados[etiqueta] = ("excepcion",
                                            f"{type(e).__name__}: {e}")
                    print(f"  RESULTADO: excepción {type(e).__name__} -> {e}")
                    import traceback
                    traceback.print_exc()
            finally:
                datos._dataset_en_cache = original

    sub("V3 — regresión: ambos casos deben retornar (returncode 0)")
    print("  Criterio vigente desde d5ce397 (D44): la vía de notificación de")
    print("  descarga ya no toca dpg, así que cargar_dataset() debe retornar")
    print("  con y sin caché. Que los dos casos coincidan es lo CORRECTO aquí;")
    print("  antes de D44 lo correcto era que difirieran (ver cabecera).")
    print()
    for k, v in resultados.items():
        print(f"  {k}: desenlace={v[0]}  detalle={v[1]}")
    print()
    fallidos = [k for k, v in resultados.items() if v[0] != "valor"]
    if fallidos:
        print(f"  ⚠ REGRESIÓN — no retornaron limpiamente: {fallidos}")
    else:
        print("  Los dos casos retornaron limpiamente (returncode 0).")


# ════════════════════════════════════════════════════════════════════════════
# V4 — tiempo de pared de app.arrancar()
# ════════════════════════════════════════════════════════════════════════════

def v4():
    titulo("V4 — Tiempo de pared de app.arrancar() (una sola corrida)")
    import app, config, estados
    print(f"  dataset activo   : {estados.app.dataset}")
    print(f"  dispositivo      : {estados.app.dispositivo}")
    print(f"  módulo activo    : {app.motor.modulo_activo}")
    t0 = time.perf_counter()
    app.arrancar()
    t1 = time.perf_counter()
    dt = t1 - t0
    print()
    print(f"  app.arrancar()          = {dt:.4f} s")
    print(f"  config.DURACION_NOTIF_S = {config.DURACION_NOTIF_S} s")
    print(f"  cociente arrancar / DURACION_NOTIF_S = {dt / config.DURACION_NOTIF_S:.4f}")
    print("  (sin juicio: solo los dos números y su cociente)")


# ════════════════════════════════════════════════════════════════════════════
# V5 — hueco de snapshots en modelos terminados (estructural, sin entrenar)
# ════════════════════════════════════════════════════════════════════════════

def v5():
    titulo("V5 — _purgar_snapshots_posteriores sobre copias en memoria")
    import app, enjambre
    base = app.motor.modelos[0]
    print(f"  Modelo base para las copias: id={base['id']} "
          f"etiqueta={base['etiqueta']!r}")
    print(f"  Claves de snapshots reales del modelo base: "
          f"{sorted(base['snapshots'].keys())}")
    print("  Inyección: se copian snapshots[0] a las claves 1..5 en copias en")
    print("  memoria del dict; el modelo real del motor NO se toca.")

    def copia(epoca_final, motivo, estado):
        snaps = {k: base["snapshots"][0] for k in range(0, 6)}
        d = dict(base)
        d["snapshots"] = snaps
        d["epoca_final"] = epoca_final
        d["motivo"] = motivo
        d["estado"] = estado
        return d

    casos = [
        ("caso 1 (control): activo, SIN purga", None, None, "activo", False),
        ("caso 2: epoca_final=3, motivo='convergido'", 3, "convergido",
         "convergido", True),
        ("caso 3: epoca_final=3, motivo='nan'", 3, "nan", "divergido", True),
        ("caso 4: epoca_final=1, motivo='explosion'", 1, "explosion",
         "divergido", True),
    ]

    hallazgo_vacio = []
    for nombre, ef, mot, est, purgar in casos:
        sub(nombre)
        d = copia(ef, mot, est)
        print(f"  claves antes : {sorted(d['snapshots'].keys())}")
        if purgar:
            enjambre._purgar_snapshots_posteriores(d)
            print("  (purga aplicada)")
        else:
            print("  (purga NO aplicada)")
        claves = sorted(d["snapshots"].keys())
        print(f"  claves después: {claves}")

        # Pregunta 1 — ¿snapshots[5] lanza KeyError?
        try:
            d["snapshots"][5]
            print("  P1 snapshots[5] → NO lanza KeyError (la clave 5 existe)")
        except KeyError as e:
            print(f"  P1 snapshots[5] → SÍ lanza KeyError: {e!r}")

        # Pregunta 2 — max(k <= 5)
        candidatos = [k for k in d["snapshots"] if k <= 5]
        if candidatos:
            print(f"  P2 max(k for k in snapshots if k <= 5) = {max(candidatos)}")
        else:
            print("  P2 max(k for k in snapshots if k <= 5) = "
                  "ValueError (secuencia vacía)")

        # Pregunta 3 — ¿conjunto vacío?
        vacio = len(d["snapshots"]) == 0
        print(f"  P3 conjunto de claves VACÍO: {'SÍ' if vacio else 'no'}")
        if vacio:
            hallazgo_vacio.append(nombre)

    sub("V5 — comparación de la pregunta P1 entre casos")
    print("  (el caso 1 y los casos 2-4 deben diferir en P1)")
    if hallazgo_vacio:
        print()
        print("  ⛔ HALLAZGO — el conjunto de claves quedó VACÍO en: "
              f"{hallazgo_vacio}")
        print("  ⛔ PARADA: esto no debería ocurrir nunca. Se reporta tal cual.")
        raise SystemExit(1)


# ════════════════════════════════════════════════════════════════════════════
# V6 — identidad de objetos tras regenerar el enjambre
# ════════════════════════════════════════════════════════════════════════════

def v6():
    titulo("V6 — Identidad de objetos tras app.regenerar_enjambre()")
    import app, estados
    id_lista_antes = id(app.motor.modelos)
    ids_dicts_antes = [id(m) for m in app.motor.modelos]
    epoca_antes = estados.app.epoca
    print(f"  ANTES  id(motor.modelos)   = {id_lista_antes}")
    print(f"  ANTES  [id(m) for m in ...] = {ids_dicts_antes}")
    print(f"  ANTES  estados.app.epoca    = {epoca_antes}")

    app.regenerar_enjambre()

    id_lista_despues = id(app.motor.modelos)
    ids_dicts_despues = [id(m) for m in app.motor.modelos]
    epoca_despues = estados.app.epoca
    print(f"  DESPUÉS id(motor.modelos)   = {id_lista_despues}")
    print(f"  DESPUÉS [id(m) for m in ...] = {ids_dicts_despues}")
    print(f"  DESPUÉS estados.app.epoca    = {epoca_despues}")

    misma_lista = id_lista_antes == id_lista_despues
    comunes = set(ids_dicts_antes) & set(ids_dicts_despues)
    misma_epoca = epoca_antes == epoca_despues

    sub("V6 — hechos observados")
    print(f"  ¿motor.modelos es el MISMO objeto lista?  "
          f"{'SÍ' if misma_lista else 'NO'}")
    print(f"  dicts con id() compartido antes/después: {len(comunes)} de "
          f"{len(ids_dicts_antes)}  → "
          f"{'algún dict es el mismo objeto' if comunes else 'ninguno es el mismo objeto'}")
    print(f"  ¿estados.app.epoca vale lo mismo?         "
          f"{'SÍ' if misma_epoca else 'NO'} ({epoca_antes} → {epoca_despues})")
    if misma_epoca and not comunes:
        print()
        print("  → La época vale LO MISMO pero los objetos son DISTINTOS:")
        print("    ese es justo el caso que una comparación por época NO")
        print("    distingue.")


# ════════════════════════════════════════════════════════════════════════════
# V7 — tamaño en bytes de un state_dict de snapshot
# ════════════════════════════════════════════════════════════════════════════

def v7():
    titulo("V7 — Bytes de modelo_dict['snapshots'][0] por modelo y total")
    import app, config
    print(f"  módulo: {app.motor.modulo_activo}  (config.MODULO_DEFECTO="
          f"{config.MODULO_DEFECTO})")
    print()
    print(f"  {'id':>3}  {'etiqueta':<14} {'tensores':>8} {'n_params':>9} "
          f"{'bytes':>12} {'MiB':>8}")
    total = 0
    for m in app.motor.modelos:
        sd = m["snapshots"][0]
        b = sum(t.numel() * t.element_size() for t in sd.values())
        total += b
        print(f"  {m['id']:>3}  {m['etiqueta']:<14} {len(sd):>8} "
              f"{m['n_params']:>9} {b:>12} {b / 1048576:>8.4f}")
    print()
    print(f"  TOTAL del enjambre: {total} bytes = {total / 1048576:.4f} MiB")
    print(f"  (por época adicional guardada, el mismo total se repite)")


# ════════════════════════════════════════════════════════════════════════════
# V8 — imagen_rec, firma de forward y coste de un forward extra
# ════════════════════════════════════════════════════════════════════════════

def v8():
    titulo("V8 — imagen_rec, TalleCNN.forward y coste de un forward extra")

    sub("V8.a — ¿algún archivo ESCRIBE en modelo_dict['imagen_rec']?")
    # Asignaciones: <algo>["imagen_rec"] = ...  o  ...['imagen_rec'] = ...
    pat_asig = re.compile(r"\[\s*[\"']imagen_rec[\"']\s*\]\s*=(?!=)")
    pat_apar = re.compile(r"imagen_rec")
    asignaciones, apariciones = [], []
    for p in archivos_py():
        rel = p.relative_to(RAIZ)
        for i, linea in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            if pat_apar.search(linea):
                apariciones.append((rel, i, linea.strip()))
                if pat_asig.search(linea):
                    asignaciones.append((rel, i, linea.strip()))
    print("  Asignaciones encontradas:")
    if asignaciones:
        for rel, i, txt in asignaciones:
            print(f"    {rel}:{i}: {txt}")
    else:
        print("    <ninguna>")
    print(f"  → total asignaciones: {len(asignaciones)}")
    print("  Todas las apariciones (contexto, incluye la inicialización):")
    for rel, i, txt in apariciones:
        print(f"    {rel}:{i}: {txt}")
    print(f"  → total apariciones: {len(apariciones)}")

    sub("V8.b — firma y valor de retorno de modelo.TalleCNN.forward")
    import inspect
    import torch
    import modelo as mod_modelo
    print(f"  ubicación: modelo.py:"
          f"{inspect.getsourcelines(mod_modelo.TalleCNN.forward)[1]}")
    print(f"  firma    : forward{inspect.signature(mod_modelo.TalleCNN.forward)}")
    import app
    m0 = app.motor.modelos[0]
    x = app.motor.imagenes_carrete[0].unsqueeze(0).to(estados_dispositivo())
    red = m0["red"]
    red.eval()
    with torch.no_grad():
        salida = red(x)
    print(f"  retorno observado (modelo id=0, usar_ae="
          f"{m0['arquitectura']['usar_ae']}):")
    print(f"    tipo = {type(salida).__name__}, longitud = {len(salida)}")
    for i, comp in enumerate(salida):
        if comp is None:
            print(f"    [{i}] = None")
        else:
            print(f"    [{i}] = Tensor shape={tuple(comp.shape)} "
                  f"dtype={comp.dtype}")

    sub("V8.c — coste en CPU de un forward extra sobre un clon (usar_ae=True)")
    con_ae = [m for m in app.motor.modelos if m["arquitectura"]["usar_ae"]]
    if not con_ae:
        print(f"  El módulo por defecto ({app.motor.modulo_activo}) NO tiene")
        print("  ningún modelo con usar_ae=True. No se inventa uno: la medición")
        print("  de V8.c no se realiza.")
        print("  Modelos y su usar_ae:")
        for m in app.motor.modelos:
            print(f"    id={m['id']:>2} {m['etiqueta']:<14} "
                  f"usar_ae={m['arquitectura']['usar_ae']}")
        return

    m = con_ae[0]
    print(f"  modelo elegido: id={m['id']} etiqueta={m['etiqueta']!r}")
    clon = mod_modelo.TalleCNN(m["arquitectura"]).to("cpu")
    clon.load_state_dict(m["snapshots"][0])
    clon.eval()
    xc = app.motor.imagenes_carrete[0].unsqueeze(0).to("cpu")
    with torch.no_grad():
        for _ in range(10):          # calentamiento
            clon(xc)
        tiempos = []
        for _ in range(30):          # medición
            t0 = time.perf_counter()
            clon(xc)
            tiempos.append(time.perf_counter() - t0)
    print(f"  repeticiones: 30 (tras 10 de calentamiento), batch=1, CPU")
    print(f"  MEDIANA = {statistics.median(tiempos) * 1000:.4f} ms")
    print(f"  (mín={min(tiempos)*1000:.4f} ms  máx={max(tiempos)*1000:.4f} ms)")


# ════════════════════════════════════════════════════════════════════════════
# V9 — ejercer estados.py (y app.procesar_eventos) SIN contexto dpg
# ════════════════════════════════════════════════════════════════════════════
#
# D44. Cada caso corre en su propio subproceso porque, según V2, tocar dpg sin
# create_context() aborta el intérprete sin dejar excepción capturable: dentro
# del mismo proceso no habría forma de reportar el desenlace.
#
# Ningún caso llama a app.arrancar(): cuesta ~1.3 s de carga de dataset por
# subproceso (V4) y el sujeto de V9 es la frontera con dpg, no el motor. Los
# casos que necesitan app.motor.modelos inyectan en memoria la forma mínima
# que su rama recorre.
#
# Las TRES ramas de procesar_eventos no son equivalentes:
#   - "epoca_fin"  → estados.app.epoca + _imprimir_epoca. LIMPIA de dpg.
#   - "terminado"  → estados.notificar / estados.converger. Toca dpg hoy.
#   - "error"      → estados.notificar / estados.detener.  Toca dpg hoy.
# Por eso el caso 4 es un CONTROL, no una prueba del refactor: se espera que
# devuelva 0 tanto en 922b3a0 como después de D44. Su función es avisar si esa
# rama deja algún día de estar limpia de dpg. No es evidencia de nada más.
#
# Expectativas en el commit previo al refactor (D44 sin aplicar):
#   casos 1, 2, 3, 5, 6 → returncode -11 (muerte de proceso, sin traceback)
#   caso 4 (control)    → returncode 0
# Tras el refactor, 1/2/3/5/6 pasan a 0 y el caso 4 sigue en 0.
#
# Esta verificación no ajusta su expectativa al resultado: imprime el
# returncode crudo de cada caso. Un returncode 1 CON traceback en 1/2/3/5/6
# significaría que el caso aborta ANTES de llegar a dpg y por tanto no mide lo
# que pretende.

CASOS_V9 = [
    ("caso 1: estados.notificar('prueba')",
     "import estados\n"
     "estados.notificar('prueba')\n"
     "print('RESULTADO: notificar ok, texto=',\n"
     "      repr(estados.app.notificacion_texto))\n"),

    ("caso 2: estado='RUNNING' -> estados.detener()",
     "import estados\n"
     "estados.app.estado = 'RUNNING'\n"
     "estados.detener()\n"
     "print('RESULTADO: detener ok, estado=', repr(estados.app.estado))\n"),

    ("caso 3: estados.resetear()",
     "import estados\n"
     "estados.resetear()\n"
     "print('RESULTADO: resetear ok, estado=', repr(estados.app.estado),\n"
     "      'epoca=', estados.app.epoca)\n"),

    ("caso 4 [CONTROL]: procesar_eventos con ('epoca_fin', 1)",
     "import app, estados\n"
     "app.motor.modelos = [{'id': 0, 'etiqueta': 'falso',\n"
     "                      'historial': [], 'estado': 'activo'}]\n"
     "estados.app.estado = 'RUNNING'\n"
     "app.cola_eventos.put(('epoca_fin', 1))\n"
     "app.procesar_eventos()\n"
     "print('RESULTADO: procesar_eventos ok, estado=',\n"
     "      repr(estados.app.estado), 'epoca=', estados.app.epoca)\n"),

    ("caso 5: procesar_eventos con ('terminado',)",
     "import app, estados\n"
     "app.motor.modelos = [{'estado': 'activo'}]\n"
     "estados.app.estado = 'RUNNING'\n"
     "app.cola_eventos.put(('terminado',))\n"
     "app.procesar_eventos()\n"
     "print('RESULTADO: procesar_eventos ok, estado=',\n"
     "      repr(estados.app.estado))\n"),

    ("caso 6: procesar_eventos con ('error', 'prueba')",
     "import app, estados\n"
     "estados.app.estado = 'RUNNING'\n"
     "app.cola_eventos.put(('error', 'prueba'))\n"
     "app.procesar_eventos()\n"
     "print('RESULTADO: procesar_eventos ok, estado=',\n"
     "      repr(estados.app.estado))\n"),
]


def v9():
    titulo("V9 — estados.py sin ventana: transiciones y procesar_eventos (D44)")
    print("  Cada caso en subproceso propio, SIN dpg.create_context().")
    print("  Ninguno llama a app.arrancar(): se inyecta en memoria la forma")
    print("  mínima de app.motor.modelos que recorre cada rama.")
    print("  El caso 4 es CONTROL: su rama está limpia de dpg y debe dar 0")
    print("  antes y después del refactor. No es evidencia de D44.")
    print("  Se reporta returncode/stdout/stderr crudos, sin veredicto cableado.")

    desenlaces = []
    for etiqueta, cuerpo in CASOS_V9:
        sub("V9 — " + etiqueta)
        codigo = f"import sys; sys.path.insert(0, {str(RAIZ)!r})\n" + cuerpo
        r = correr_subproceso(codigo, etiqueta)
        clase, detalle = clasificar(r)
        print(f"  → desenlace={clase}  returncode={r.returncode}  detalle={detalle}")
        desenlaces.append((etiqueta, clase, r.returncode, detalle))

    sub("V9 — tabla resumen de desenlaces")
    for etiqueta, clase, rc, detalle in desenlaces:
        print(f"  rc={rc:<5} {clase:<16} {etiqueta}")

    muertos = [e for e, c, _, _ in desenlaces if c == "muerte_proceso"]
    print(f"  → casos que MATAN el proceso: {len(muertos)} de {len(desenlaces)}")
    for e in muertos:
        print(f"      {e}")

    # Un caso que aborta con traceback no llegó a dpg: no mide lo que pretende.
    # Se señala aquí porque es un modo de fallo distinto de -11 y de 0.
    abortados = [(e, d) for e, c, _, d in desenlaces if c == "excepcion"]
    print(f"  → casos que abortan con TRACEBACK (no llegan a dpg): "
          f"{len(abortados)} de {len(desenlaces)}")
    for e, d in abortados:
        print(f"      {e}  →  {d}")


def estados_dispositivo():
    import estados
    return estados.app.dispositivo


# ════════════════════════════════════════════════════════════════════════════

def main():
    import config
    titulo("TalleCNN — §4.2.c · Verificación de supuestos (arnés de diagnóstico)")
    print(f"  raíz: {RAIZ}")
    print(f"  python: {sys.version.split()[0]}")
    print(f"  DURACION_NOTIF_S={config.DURACION_NOTIF_S}  "
          f"TIMEOUT_JOIN_HILO_S={config.TIMEOUT_JOIN_HILO_S}")
    print(f"  N_TRAIN_DEFECTO={config.N_TRAIN_DEFECTO}  "
          f"MODULO_DEFECTO={config.MODULO_DEFECTO!r}  "
          f"DATASET_DEFECTO={config.DATASET_DEFECTO!r}")

    v1()
    desenlace_a = v2()
    # El encargo: V3 va en subproceso si V2 caso A mata el proceso. Se extiende
    # también al caso de excepción, porque una excepción a mitad de
    # cargar_dataset dejaría el motor en estado parcial y contaminaría V4–V8.
    v3(en_subproceso=desenlace_a in ("muerte_proceso", "excepcion"))
    v4()
    v5()
    v6()
    v7()
    v8()
    v9()

    titulo("Fin del informe")


if __name__ == "__main__":
    main()
