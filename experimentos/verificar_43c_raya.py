"""
experimentos/verificar_43c_raya.py — TalleCNN
Arnés de I17: ninguna cadena literal que LLEGUE A PANTALLA puede contener la
raya larga U+2014. Re-ejecutable, todo por consola, SIN Dear PyGui, SIN
ventana, SIN torch y sin entrenar: lo único que se toca es el árbol sintáctico
de los .py, leído del disco con `ast.parse`. Ni siquiera importa los módulos
que analiza, así que no ejecuta una sola línea del proyecto.

Invocación, desde la RAÍZ del proyecto:
    PYTHONPATH=. python experimentos/verificar_43c_raya.py
o, con el entorno sin activar:
    PYTHONPATH=. conda run -n tallecnn python experimentos/verificar_43c_raya.py

Con `--inventario` imprime además la clasificación completa de TODAS las
apariciones de la raya, incluidas las que no fallan. Ese modo es el que
produjo el inventario de §4.3.c; el modo por defecto es el que verifica.

Salida: código 0 si no hay ninguna raya en pantalla, 1 en cualquier otro caso.

POR QUÉ AST Y NO GREP
=====================
La raya larga aparece por todo el proyecto y en su inmensa mayoría es legítima:
prosa de docstrings, comentarios, mensajes de RuntimeError y avisos de consola.
Un grep las mezclaría todas y obligaría a filtrar a mano cada vez, que es
exactamente el trabajo que un arnés existe para no repetir. El árbol sintáctico
distingue lo que el texto plano no puede: qué es un docstring, qué cuelga de un
`raise` y qué es argumento de un `print`. Los comentarios ni siquiera llegan al
árbol, así que quedan fuera sin necesidad de una regla que los excluya.

CÓMO SE DECIDE QUE UNA CADENA "LLEGA A PANTALLA"
================================================
Por eliminación, y en este orden — la primera regla que encaja manda:

  1. DOCUMENTACIÓN — es el docstring de un módulo, clase o función, o una
     cadena suelta sin efecto. No se dibuja nunca.
  2. EXCEPCIÓN — tiene un `raise` entre sus ancestros. Va al traceback.
  3. CONSOLA — es argumento de `print()` o de `log()`, el envoltorio de print
     de benchmark.py. Va a stdout.
  4. NO-PINTA — vive en un módulo que no puede dibujar. "Puede dibujar" es
     importar dearpygui, con UNA puerta más: los mensajes `MSG_*` de
     estados.py, que se pintan en la zona de notificación aunque estados.py no
     importe dpg — eso es D44, no un descuido.
  5. PANTALLA — todo lo demás. Si contiene la raya, FALLA.

La regla 4 se apoya en la frontera de dependencias que el proyecto ya declara,
no en una lista de archivos escrita a ojo: hoy solo `main.py` y `ui.py`
importan dearpygui. Si mañana otro módulo la importa, entra en cobertura solo
por hacerlo, sin que haya que acordarse de añadirlo aquí.

El orden importa y no es intercambiable. Un `RuntimeError("... — ...")` es a la
vez un `raise` y una `ast.Call` dentro de ui.py; si la regla de la llamada se
evaluara antes que la del `raise`, cada mensaje de excepción del proyecto
entraría como falso positivo. La primera versión de este recorrido tenía justo
ese error y marcó 58 cadenas de pantalla donde hay 8.

EL CONTROL NEGATIVO
===================
Un verde no distingue "el arnés comprueba y el código está limpio" de "el
arnés está cableado a verde". Lo que los separa es meter la falta a propósito
y ver caer lo que tiene que caer, POR EL CAMINO que este arnés dice ejercitar:
se sustituye el punto medio por una raya larga en uno de los cuatro títulos de
panel de ui.py y el arnés tiene que señalar ESE archivo y ESA línea. La
mutación se deshace después y se demuestra con git que el árbol quedó limpio.

No vale un control negativo que caiga porque el archivo no compile o porque el
arnés reviente: eso probaría que `ast.parse` funciona, no que la clasificación
distinga pantalla de consola (A5, A6 y A7 de PROGRESO.md).
"""

import ast
import sys
from pathlib import Path

RAYA_LARGA = "—"      # — la que la fuente incrustada no cubre
PUNTO_MEDIO = "·"     # · la que sí cae dentro del rango cubierto

RAIZ = Path(__file__).resolve().parent.parent


def _nodos_de_documentacion(arbol):
    """Identidades de los Constant que son docstring de módulo, clase o
    función: el primer statement del cuerpo, cuando es una cadena suelta.

    Se identifican POR IDENTIDAD del nodo y no por su texto: dos docstrings
    con el mismo contenido son objetos distintos, y comparar por texto haría
    que una cadena normal idéntica a un docstring se colara como documentación.
    """
    ids = set()
    for nodo in ast.walk(arbol):
        if not isinstance(nodo, (ast.Module, ast.ClassDef, ast.FunctionDef,
                                 ast.AsyncFunctionDef)):
            continue
        cuerpo = getattr(nodo, "body", None)
        if not cuerpo:
            continue
        primero = cuerpo[0]
        if isinstance(primero, ast.Expr) and \
           isinstance(primero.value, ast.Constant) and \
           isinstance(primero.value.value, str):
            ids.add(id(primero.value))
    return ids


def _anotar_padres(arbol):
    """Cuelga de cada nodo una referencia a su padre. `ast` no la trae, y sin
    ella no se puede preguntar por el CONTEXTO de una cadena — que es lo único
    que distingue un mensaje de pantalla de uno de consola."""
    arbol._padre = None
    for padre in ast.walk(arbol):
        for hijo in ast.iter_child_nodes(padre):
            hijo._padre = padre


def _ancestros(nodo):
    """Cadena de ancestros del nodo, del más cercano al módulo."""
    cadena = []
    actual = getattr(nodo, "_padre", None)
    while actual is not None:
        cadena.append(actual)
        actual = getattr(actual, "_padre", None)
    return cadena


def _nombre_llamada(llamada):
    """Nombre legible de la función de una ast.Call, para el informe."""
    f = llamada.func
    if isinstance(f, ast.Name):
        return f.id
    if isinstance(f, ast.Attribute):
        return f"{ast.unparse(f.value)}.{f.attr}"
    return ast.unparse(f)


def _puede_dibujar(arbol):
    """¿Este módulo puede pintar? Sí si importa dearpygui, en cualquiera de sus
    formas. Es la frontera que el proyecto ya declara en D44, leída del código
    y no de una lista escrita a mano."""
    for nodo in ast.walk(arbol):
        if isinstance(nodo, ast.Import):
            if any(a.name.split(".")[0] == "dearpygui" for a in nodo.names):
                return True
        elif isinstance(nodo, ast.ImportFrom):
            if nodo.module and nodo.module.split(".")[0] == "dearpygui":
                return True
    return False


def _es_mensaje_de_notificacion(ancestros):
    """¿La cadena se asigna a una constante MSG_*? Esos mensajes los pinta
    ui.sincronizar_notificacion aunque estados.py no importe dpg — la puerta
    que la regla del import, por sí sola, dejaría fuera."""
    for a in ancestros:
        if isinstance(a, ast.Assign):
            for objetivo in a.targets:
                if isinstance(objetivo, ast.Name) and \
                   objetivo.id.startswith("MSG_"):
                    return True
    return False


def clasificar_archivo(ruta):
    """Devuelve [(linea, destino, contexto, texto)] de cada cadena literal del
    archivo que contenga la raya larga, ya clasificada.

    Las f-strings entran solas: sus partes de texto son nodos Constant hijos de
    un JoinedStr, y `ast.walk` los visita como a cualquier otro. Por eso los
    mensajes partidos en varios trozos —los RuntimeError largos del proyecto lo
    están— aparecen con la línea del trozo que lleva la raya y no con la del
    principio de la sentencia.
    """
    fuente = ruta.read_text(encoding="utf-8")
    arbol = ast.parse(fuente, filename=str(ruta))
    docs = _nodos_de_documentacion(arbol)
    _anotar_padres(arbol)
    pinta = _puede_dibujar(arbol)

    hallazgos = []
    for nodo in ast.walk(arbol):
        if not isinstance(nodo, ast.Constant) or \
           not isinstance(nodo.value, str) or \
           RAYA_LARGA not in nodo.value:
            continue

        ancestros = _ancestros(nodo)

        # (1) Documentación. Un Expr cuyo valor es la cadena es una sentencia
        # sin efecto: docstring reconocido, o prosa suelta entre el código.
        if id(nodo) in docs:
            hallazgos.append((nodo.lineno, "DOCUMENTACION", "docstring",
                              nodo.value))
            continue
        if ancestros and isinstance(ancestros[0], ast.Expr):
            hallazgos.append((nodo.lineno, "DOCUMENTACION",
                              "cadena suelta, sin efecto", nodo.value))
            continue

        # (2) Excepción. ANTES que la regla de la llamada, a propósito: un
        # RuntimeError(...) es las dos cosas y aquí manda el raise.
        if any(isinstance(a, ast.Raise) for a in ancestros):
            tipo = next((_nombre_llamada(a) for a in ancestros
                         if isinstance(a, ast.Call)), "raise")
            hallazgos.append((nodo.lineno, "EXCEPCION", f"raise {tipo}",
                              nodo.value))
            continue

        # (3) Consola.
        llamada_consola = next(
            (a for a in ancestros
             if isinstance(a, ast.Call) and _nombre_llamada(a) in ("print",
                                                                   "log")),
            None)
        if llamada_consola is not None:
            hallazgos.append((nodo.lineno, "CONSOLA",
                              f"{_nombre_llamada(llamada_consola)}()",
                              nodo.value))
            continue

        # (4) Módulo que no puede dibujar.
        if not pinta and not _es_mensaje_de_notificacion(ancestros):
            hallazgos.append((nodo.lineno, "NO-PINTA",
                              "módulo que no importa dearpygui", nodo.value))
            continue

        # (5) Lo que queda llega a pantalla.
        llamada = next((a for a in ancestros if isinstance(a, ast.Call)), None)
        if llamada is not None:
            ctx = f"{_nombre_llamada(llamada)}()"
        elif _es_mensaje_de_notificacion(ancestros):
            objetivo = next(ast.unparse(t) for a in ancestros
                            if isinstance(a, ast.Assign) for t in a.targets)
            ctx = f"constante de notificación {objetivo}"
        else:
            ctx = "sin envoltura reconocida"
        hallazgos.append((nodo.lineno, "PANTALLA", ctx, nodo.value))

    return sorted(hallazgos)


def recorrer_proyecto():
    """Clasifica los .py de la raíz del proyecto. Devuelve la lista completa,
    ordenada, con el archivo por delante.

    Los .py de experimentos/ quedan fuera a propósito: son andamios de consola
    que no pintan nada, y este arnés es uno de ellos — incluirlos haría que se
    señalase a sí mismo por las dos constantes que necesita para comparar.
    """
    rutas = sorted(RAIZ.glob("*.py"))
    if not rutas:
        raise RuntimeError(
            f"recorrer_proyecto: no hay ningún .py en {RAIZ} — el arnés se "
            f"está ejecutando desde un sitio del que no cuelga el proyecto, y "
            f"un recorrido vacío pasaría en verde sin haber mirado nada.")
    filas = []
    for ruta in rutas:
        for linea, destino, ctx, texto in clasificar_archivo(ruta):
            filas.append((ruta.name, linea, destino, ctx, texto))
    return rutas, sorted(filas)


def _recortar(texto, ancho=58):
    """Una línea, para que el informe quepa. El salto de línea se hace visible
    en vez de romper la tabla."""
    plano = texto.replace("\n", "\\n")
    return plano if len(plano) <= ancho else plano[:ancho - 3] + "..."


def main():
    inventario = "--inventario" in sys.argv

    rutas, filas = recorrer_proyecto()
    print("=" * 78)
    print("ARNÉS I17 — raya larga U+2014 en cadenas que llegan a pantalla")
    print("=" * 78)
    print(f"  raíz analizada     : {RAIZ}")
    print(f"  archivos recorridos: {len(rutas)} "
          f"({', '.join(r.name for r in rutas)})")
    print(f"  apariciones de la raya en cadenas literales: {len(filas)}")
    print()

    categorias = ("PANTALLA", "CONSOLA", "EXCEPCION", "NO-PINTA",
                  "DOCUMENTACION")
    conteo = {c: sum(1 for f in filas if f[2] == c) for c in categorias}
    print("  Reparto por destino:")
    for c in categorias:
        print(f"    {c:<14} {conteo[c]:>3}")
    print()

    if inventario:
        for c in categorias:
            sub = [f for f in filas if f[2] == c]
            print(f"  ===== {c}  ({len(sub)}) =====")
            for arch, linea, _, ctx, texto in sub:
                print(f"    {arch}:{linea:<4} [{ctx}]")
                print(f"        {_recortar(texto)!r}")
            print()

    en_pantalla = [f for f in filas if f[2] == "PANTALLA"]

    print("=" * 78)
    if en_pantalla:
        print(f"  FALLA — {len(en_pantalla)} cadena(s) con raya larga U+2014 "
              f"llegan a pantalla.")
        print(f"  La fuente incrustada de Dear PyGui no cubre U+2014 y la "
              f"dibuja como '?'.")
        print(f"  Sustituir por el punto medio U+00B7 ('{PUNTO_MEDIO}'), que "
              f"sí está cubierto:")
        print()
        for arch, linea, _, ctx, texto in en_pantalla:
            print(f"    {arch}:{linea}  [{ctx}]")
            print(f"        {_recortar(texto)!r}")
        print("=" * 78)
        return 1

    print("  PASA — ninguna cadena que llegue a pantalla contiene U+2014.")
    print(f"  Comprobadas {len(filas)} apariciones de la raya; las "
          f"{len(filas)} están en documentación, consola,")
    print("  excepciones o módulos que no dibujan, y ahí la raya es legítima.")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
