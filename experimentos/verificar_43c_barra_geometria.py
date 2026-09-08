"""
experimentos/verificar_43c_barra_geometria.py — TalleCNN
Arnés de la GEOMETRÍA de la barra de estado por celda (§4.3.c, D83 primera
parte). Verifica los seis campos barra_* que `visual.calcular_rejilla` añade a
`CeldaRejilla`: dónde cae la barra, cuánto mide, cómo se parte en dos mitades y
qué pasa cuando no cabe. Re-ejecutable, todo por consola, SIN Dear PyGui, SIN
ventana y SIN torch.

Invocación, desde la RAÍZ del proyecto:
    PYTHONPATH=. python experimentos/verificar_43c_barra_geometria.py
o, con el entorno sin activar:
    PYTHONPATH=. conda run --no-capture-output -n tallecnn \
        python experimentos/verificar_43c_barra_geometria.py

Salida: código 0 si TODAS las verificaciones pasan, 1 en cualquier otro caso.

LO QUE ESTE ARNÉS NO VERIFICA
=============================
NO verifica que la barra se DIBUJE, ni de qué COLOR, ni cuándo se repinta. Eso
son los dos prompts siguientes de §4.3.c. Aquí solo hay aritmética de enteros
sobre una función pura, que es justo el género de fallo que un arnés de consola
atrapa bien — y conviene recordar, con la lección de §4.3.b delante, que el
cableado y el estado NO se atrapan así.

LA BARRA VA DENTRO DE LA IMAGEN, Y DE AHÍ SALE LA MITAD DE ESTE ARNÉS
=====================================================================
La barra NO reserva espacio propio: se superpone a las últimas filas de la
imagen. Por eso `alto_rotulo` no cambia, `alto_ocupado` no cambia y `rot_y0`
SIGUE SIENDO `y1`. V7 existe entera para eso: para que si alguien decide algún
día darle banda propia a la barra, la decisión se vea en un arnés que cae y no
en tres lados de celda que encogieron sin que nadie lo notase.

Y encogerían de manera DESIGUAL, que es lo que hace que merezca una
verificación: reservar la banda bajaría el lado de 138 a 130 en los módulos de
tres y cuatro modelos —Kernel, Pooling y Filtros— y dejaría intactos los de
seis y ocho, donde manda el término del ancho. Comparar módulos entre sí es
para lo que existe el enjambre.

LOS MUTANTES SON LA FUNCIÓN REAL, NO UNA REIMPLEMENTACIÓN
=========================================================
Los cinco controles negativos NO reescriben la aritmética: toman el CÓDIGO
FUENTE de `visual.calcular_rejilla` con `inspect.getsource`, le aplican UNA
sustitución textual y lo vuelven a compilar. visual.py no se toca.

Es deliberado y va contra la tentación evidente, que era copiar la fórmula al
arnés y mutar la copia. Una copia es una SEGUNDA FUENTE de la misma aritmética,
y el docstring de `calcular_rejilla` ya dice qué pasa con esas: discrepan sin
que nadie lo note, porque cada una es consistente consigo misma. Con una copia
mal transcrita, un mutante caería por el error de transcripción y el arnés diría
"el control negativo funciona" cuando lo que funciona es otra cosa.

El precio es que la sustitución textual puede quedarse sin objetivo si alguien
reescribe esas líneas. Por eso `_mutar` EXIGE exactamente una aparición y lanza
si no la encuentra: un mutante que no muta se declara roto en voz alta en vez de
pasar por mutante que no hizo caer nada.

QUÉ DEBE HACER CAER CADA MUTANTE
================================
  M1  El píxel sobrante a la izquierda            → V6
  M2  barra_y0 = y0 (barra del alto de la celda)  → V2
  M3  hueco de 0 (der_ini = izq_fin)              → V3 y V4
  M4  barra_x1 = x1 - 1                           → V1 y V5
  M5  Quitar la guarda del ancho mínimo           → V8

M4 CAE POR DOS Y ESTÁ DECLARADO ASÍ, que no es lo mismo que caer de más. V1 y
V5 hablan de LA MISMA FRONTERA EXTERIOR por caminos distintos: V1 la compara
campo a campo contra el rectángulo de la imagen, V5 la mide como suma de las
tres partes. Un mutante que mueve esa frontera tiene que hacer caer las dos, y
que las haga caer es la prueba de que las dos la miran de verdad.

Si un mutante hace caer una verificación distinta de la declarada, se REPORTA
como fallo del control negativo (líneas CN1–CN5 del resumen) y NO se ajusta la
expectativa para que cuadre: una verificación que cae por algo que no dice
verificar no discrimina lo que dice discriminar, y eso es información, no ruido.

POR QUÉ V6 MIRA SOLO LA MITAD IZQUIERDA — Y QUÉ SE PERDIÓ AL ESTRECHARLA
========================================================================
V6 comprueba `ancho_izq == (lado − HUECO_MITADES_BARRA) // 2`. La regla dice
que el píxel sobrante va a la DERECHA, que es lo mismo que decir que la
IZQUIERDA SE LLEVA EL SUELO de la división, y eso se lee en la mitad izquierda
sola.

LA PRIMERA VERSIÓN NO ERA ASÍ, y queda registrado por qué cambió. Estaba
escrita como la DIFERENCIA de los dos anchos —`ancho_der − ancho_izq` vale 1 si
el pintable es impar y 0 si es par—, que es una formulación más directa de la
regla y la que pedía el encargo. Medido: con esa versión, M3 hacía caer V3, V4
y TAMBIÉN V6, y M4 hacía caer V1, V5 y TAMBIÉN V6.

La causa era una sola para los dos: `ancho_der` se mide como
`barra_x1 − barra_x_der_ini`, y esa resta toca los dos extremos que M3 y M4
mueven —M3 mueve barra_x_der_ini, M4 mueve barra_x1—. V6 caía por un
desplazamiento de frontera aunque la regla del redondeo estuviera intacta: era
más amplia de lo que su título decía.

LO QUE SE PERDIÓ: V6 ya no está escrita como la diferencia de los dos anchos,
que es como se enuncia la regla al explicarla. Se comprueba una condición
equivalente —el suelo en la izquierda— y no la formulación literal. A cambio,
V6 cae con M1 y con nadie más.

⚠️ Y POR ESO EL ESPERADO LEE LA CONSTANTE Y NO EL HUECO DE LA CELDA. Si V6
midiera el hueco en la celda, M3 —que lo pone a 0— movería también el valor
esperado y V6 volvería a caer por una mutación que no toca el redondeo. Es A8
en su forma más literal: en una clave compuesta, un caso de prueba solo vale si
mueve ESE campo y ningún otro, y aquí el valor esperado no puede moverse con el
campo mutado. Por lo mismo, las dos paridades se consiguen variando la FRANJA y
no el hueco.

POR QUÉ V5 MIDE EL HUECO EN VEZ DE LEER LA CONSTANTE
====================================================
V5 suma (izq_fin − barra_x0) + (der_ini − izq_fin) + (barra_x1 − der_ini) y lo
compara con el lado. El sumando de en medio es el hueco MEDIDO, no
config.HUECO_MITADES_BARRA, y la diferencia importa: con la constante, V5
comprobaría de paso que el hueco vale 2, que es exactamente lo que V3 ya
comprueba, y M3 la arrastraría a caer por tercera vez. Cada verificación tiene
que caer por lo suyo.

⚠️ Y POR ESO V5 SE LLAMA COMO SE LLAMA. Esa suma TELESCOPIA: algebraicamente
vale barra_x1 − barra_x0 pase lo que pase con las fronteras interiores. V5 no
verifica "cobertura sin huecos ni solapes" —no dice nada del reparto interior—
sino que LA BARRA ABARCA EL LADO ENTERO, de borde a borde de la imagen. Se
escribe como tres sumandos porque así se ve de dónde sale, pero el título dice
lo que comprueba y no lo que parece comprobar. El reparto interior lo cubren
V3, V4 y V6, y con V6 estrecha queda determinado sin holgura: V3 fija el hueco,
V6 fija la mitad izquierda, y la derecha sale por diferencia contra V5.
"""

import inspect

import config
import visual


VEREDICTOS = {}


def anotar(clave, ok, detalle=""):
    """Registra el veredicto de una verificación para el resumen final."""
    VEREDICTOS[clave] = (bool(ok), detalle)
    print(f"  → {clave}: {'PASA' if ok else 'FALLA'}"
          f"{'  ' + detalle if detalle else ''}")


# Geometría MEDIDA en la PCU en §4.3.b(4c) — el rectángulo real que Dear PyGui
# concedió a la lista de dibujo con Panel 1 en 768×479, no una estimación. La
# misma que usan verificar_43b_geometria y verificar_43c_rotulo.
ANCHO_PCU = 750
ALTO_PCU = 172
LADOS_ESPERADOS = {3: 138, 4: 138, 6: 118, 8: 86}
TAMANOS = (3, 4, 6, 8)


def rejilla_prod(crear, n, alto_barra=None, hueco_barra=None, franja=None):
    """La rejilla real, con las constantes de PRODUCCIÓN y la geometría de la
    PCU. `crear` es la función bajo prueba —la de visual.py o un mutante—, y
    los tres últimos argumentos permiten desviarse de los valores de producción
    en los casos que lo necesitan (V6 y V8) SIN abrir una segunda vía de
    construcción: todas las rejillas de este arnés salen de aquí."""
    return crear(ANCHO_PCU,
                 ALTO_PCU if franja is None else franja,
                 n,
                 config.SEPARACION_CELDA,
                 config.LADO_CELDA_MAX,
                 config.ALTO_ROTULO_CELDA,
                 config.ALTO_BARRA_ESTADO if alto_barra is None else alto_barra,
                 config.HUECO_MITADES_BARRA if hueco_barra is None
                 else hueco_barra)


# Las DOS franjas de V6, y por qué hacen falta dos. Con el hueco fijo en la
# constante —2, par— la paridad del ancho pintable ES la del lado, y los cuatro
# lados de la franja de la PCU son PARES: 138, 138, 118 y 86. Con esa sola
# franja la regla del píxel sobrante NO LLEGA A ACTUAR, y V6 declararía
# verificada una regla que no habría ejercido ni una vez.
#
# UN PÍXEL MENOS DE FRANJA basta: con 171 las rejillas de tres y cuatro celdas
# pasan a lado 137, impar. Y no es un caso de laboratorio — es lo que ocurre al
# REDIMENSIONAR LA VENTANA, porque alto_franja es una fracción del alto de
# Panel 1 y ancho_util lo es del ancho.
#
# ⚠️ DE AHÍ QUE LA REGLA NO SEA CÓDIGO MUERTO Y NO SE SIMPLIFIQUE. Quien la
# mire con la ventana en su tamaño por defecto verá que el sobrante nunca
# aparece y concluirá que sobra. Lo que estaría mirando es el único tamaño de
# ventana en que la regla no actúa. El mismo aviso está escrito junto a la
# regla, en visual.calcular_rejilla.
FRANJAS_V6 = (ALTO_PCU, ALTO_PCU - 1)


# ── Los mutantes: la función REAL, recompilada con una línea cambiada ────────

def _mutar(sustituciones, etiqueta):
    """Devuelve una copia de visual.calcular_rejilla con `sustituciones`
    aplicadas al CÓDIGO FUENTE. Ver la nota de la cabecera sobre por qué se
    hace así y no copiando la fórmula.

    Exige exactamente UNA aparición de cada texto a sustituir. Un mutante que
    no encuentra su objetivo es un mutante roto, y tiene que decirlo: si se
    dejara pasar, no haría caer nada y el arnés lo leería como que el control
    negativo no discrimina, que es la conclusión contraria a la verdadera."""
    fuente = inspect.getsource(visual.calcular_rejilla)
    for viejo, nuevo in sustituciones:
        n = fuente.count(viejo)
        if n != 1:
            raise RuntimeError(
                f"mutante {etiqueta} ROTO: el texto a sustituir aparece {n} "
                f"veces en el código de calcular_rejilla, se esperaba 1. "
                f"Texto: {viejo!r}. Alguien reescribió esas líneas y este "
                f"control negativo dejó de apuntar a donde creía.")
        fuente = fuente.replace(viejo, nuevo)
    # El namespace parte del de visual para que CeldaRejilla y RejillaCeldas
    # sean LAS MISMAS clases, no dobles: si fueran dobles, un cambio de campos
    # en visual.py no llegaría al mutante y este arnés se quedaría atrás.
    espacio = dict(visual.__dict__)
    exec(compile(fuente, f"<mutante {etiqueta}>", "exec"), espacio)
    return espacio["calcular_rejilla"]


MUTANTES = {
    "M1": (
        "el píxel sobrante a la IZQUIERDA en vez de a la derecha",
        [("x0 + ancho_pintable // 2", "x0 + (ancho_pintable + 1) // 2")],
        {"V6"},
    ),
    "M2": (
        "barra_y0 = y0 — la barra ocuparía el alto entero de la celda",
        [("barra_y0=y1 - alto_barra", "barra_y0=y0")],
        {"V2"},
    ),
    "M3": (
        "hueco de 0 — las dos mitades se tocan",
        [("barra_x_der_ini = barra_x_izq_fin + hueco_barra",
          "barra_x_der_ini = barra_x_izq_fin")],
        {"V3", "V4"},
    ),
    "M4": (
        "barra_x1 = x1 - 1 — la barra se queda un píxel corta",
        [("barra_x1=x0 + lado", "barra_x1=x0 + lado - 1")],
        {"V1", "V5"},
    ),
    "M5": (
        "sin la guarda del ancho mínimo de las mitades",
        [("if lado - hueco_barra < 2:", "if False:")],
        {"V8"},
    ),
}


# ── Las ocho verificaciones, en una sola función reutilizable ────────────────
# Sanas y mutantes pasan por AQUÍ, por el mismo código. Es lo que hace que un
# control negativo signifique algo: si cada uno tuviera su propia comprobación,
# un mutante podría "caer" por una diferencia entre las dos comprobaciones y no
# por la mutación.

def evaluar(crear, verboso=False):
    """Corre V1–V8 contra `crear` y devuelve {clave: (ok, detalle)}."""
    res = {}

    # V1 — La barra está DENTRO del rectángulo de la imagen.
    ok, peor = True, ""
    for n in TAMANOS:
        for c in rejilla_prod(crear, n).celdas:
            bien = (c.barra_x0 == c.x0 and c.barra_x1 == c.x1
                    and c.barra_y1 == c.y1 and c.barra_y0 >= c.y0)
            if not bien and not peor:
                peor = (f"n={n} celda {c.indice}: imagen "
                        f"({c.x0},{c.y0})-({c.x1},{c.y1}) barra "
                        f"({c.barra_x0},{c.barra_y0})-"
                        f"({c.barra_x1},{c.barra_y1})")
            ok &= bien
    res["V1"] = (ok, peor)

    # V2 — El alto es EXACTO, no "parecido".
    ok, peor = True, ""
    for n in TAMANOS:
        for c in rejilla_prod(crear, n).celdas:
            alto = c.barra_y1 - c.barra_y0
            bien = (alto == config.ALTO_BARRA_ESTADO)
            if not bien and not peor:
                peor = (f"n={n} celda {c.indice}: alto={alto}, esperado "
                        f"{config.ALTO_BARRA_ESTADO}")
            ok &= bien
    res["V2"] = (ok, peor)

    # V3 — El hueco mide lo que dice la constante.
    ok, peor = True, ""
    for n in TAMANOS:
        for c in rejilla_prod(crear, n).celdas:
            hueco = c.barra_x_der_ini - c.barra_x_izq_fin
            bien = (hueco == config.HUECO_MITADES_BARRA)
            if not bien and not peor:
                peor = (f"n={n} celda {c.indice}: hueco={hueco}, esperado "
                        f"{config.HUECO_MITADES_BARRA}")
            ok &= bien
    res["V3"] = (ok, peor)

    # V4 — Las dos mitades EXISTEN y están ordenadas. Desigualdades estrictas:
    # una mitad de ancho cero se dibuja sin error y sin verse.
    ok, peor = True, ""
    for n in TAMANOS:
        for c in rejilla_prod(crear, n).celdas:
            ancho_izq = c.barra_x_izq_fin - c.barra_x0
            ancho_der = c.barra_x1 - c.barra_x_der_ini
            bien = (c.barra_x0 < c.barra_x_izq_fin
                    < c.barra_x_der_ini < c.barra_x1
                    and ancho_izq > 0 and ancho_der > 0)
            if not bien and not peor:
                peor = (f"n={n} celda {c.indice}: x0={c.barra_x0} "
                        f"izq_fin={c.barra_x_izq_fin} "
                        f"der_ini={c.barra_x_der_ini} x1={c.barra_x1} "
                        f"(anchos {ancho_izq} y {ancho_der})")
            ok &= bien
    res["V4"] = (ok, peor)

    # V5 — Cobertura sin huecos ni solapes. El sumando de en medio es el hueco
    # MEDIDO, no la constante: ver la nota de la cabecera, y también lo que esa
    # nota advierte de que V5 no es.
    ok, peor = True, ""
    for n in TAMANOS:
        r = rejilla_prod(crear, n)
        for c in r.celdas:
            suma = ((c.barra_x_izq_fin - c.barra_x0)
                    + (c.barra_x_der_ini - c.barra_x_izq_fin)
                    + (c.barra_x1 - c.barra_x_der_ini))
            bien = (suma == r.lado)
            if not bien and not peor:
                peor = (f"n={n} celda {c.indice}: suma={suma}, "
                        f"lado={r.lado}")
            ok &= bien
    res["V5"] = (ok, peor)

    # V6 — REGLA DEL PÍXEL SOBRANTE: el que sobra va a la DERECHA, o sea que la
    # IZQUIERDA se lleva el suelo de la división. Se comprueba mirando SOLO la
    # mitad izquierda, que es donde la regla actúa. Ver la nota de la cabecera
    # sobre por qué se estrechó así y qué se perdió al hacerlo.
    #
    # ⚠️ EL ESPERADO LEE LA CONSTANTE, NO EL HUECO DE LA CELDA, y no es un
    # descuido (A8). Con el hueco medido, M3 —que pone el hueco a 0— movería
    # también el valor esperado y V6 volvería a caer por una mutación que no
    # toca la regla del redondeo. El caso de prueba tiene que mover EL campo
    # que dice mover; el valor esperado no puede moverse con él.
    #
    # Las DOS paridades se consiguen variando la FRANJA, no el hueco: ver
    # FRANJAS_V6. Variar el hueco era la otra vía y queda descartada por lo
    # mismo — el hueco entra en el esperado.
    ok, peor = True, ""
    paridades = set()
    detalle_v6 = []
    for n in TAMANOS:
        for franja in FRANJAS_V6:
            r = rejilla_prod(crear, n, franja=franja)
            pintable = r.lado - config.HUECO_MITADES_BARRA
            paridades.add(pintable % 2)
            esperado = pintable // 2
            for c in r.celdas:
                ancho_izq = c.barra_x_izq_fin - c.barra_x0
                bien = (ancho_izq == esperado)
                if not bien and not peor:
                    peor = (f"n={n} franja={franja} celda {c.indice}: "
                            f"ancho_izq={ancho_izq}, esperado {esperado} "
                            f"(lado={r.lado}, pintable={pintable}, "
                            f"{'impar' if pintable % 2 else 'par'})")
                ok &= bien
            if verboso and n == 3:
                c0 = r.celdas[0]
                detalle_v6.append(
                    f"franja={franja} lado={r.lado} pintable={pintable} "
                    f"({'impar' if pintable % 2 else 'par'})  "
                    f"izq={c0.barra_x_izq_fin - c0.barra_x0} "
                    f"der={c0.barra_x1 - c0.barra_x_der_ini}")
    if paridades != {0, 1}:
        ok = False
        peor = (f"la batería NO ejerció las dos paridades: paridades vistas "
                f"= {sorted(paridades)}. La regla no se llegó a probar.")
    res["V6"] = (ok, peor)
    if verboso:
        for d in detalle_v6:
            print(f"      n=3: {d}")

    # V7 — REGRESIÓN. Lo que la barra NO debe haber movido.
    ok, peor = True, ""
    for n in TAMANOS:
        r = rejilla_prod(crear, n)
        lado_ok = (r.lado == LADOS_ESPERADOS[n])
        if not lado_ok and not peor:
            peor = f"n={n}: lado={r.lado}, esperado {LADOS_ESPERADOS[n]}"
        ok &= lado_ok
        for c in r.celdas:
            # rot_y0 SIGUE siendo y1: la barra no baja la banda del rótulo.
            rot_ok = (c.rot_y0 == c.y1)
            # alto_ocupado sigue siendo lado + alto_rotulo. No es una variable
            # accesible desde fuera, así que se lee donde se ve: rot_y1 - y0 lo
            # vale por construcción, y y0 es el centrado de ESE bloque.
            ocupado = c.rot_y1 - c.y0
            ocupado_ok = (ocupado == r.lado + config.ALTO_ROTULO_CELDA)
            origen_ok = (c.y0 == (ALTO_PCU - ocupado) // 2)
            bien = rot_ok and ocupado_ok and origen_ok
            if not bien and not peor:
                peor = (f"n={n} celda {c.indice}: rot_y0={c.rot_y0} "
                        f"y1={c.y1} alto_ocupado={ocupado} "
                        f"(esperado {r.lado + config.ALTO_ROTULO_CELDA}) "
                        f"y0={c.y0}")
            ok &= bien
    res["V7"] = (ok, peor)

    # V8 — Las dos guardas lanzan RuntimeError, y RuntimeError y no otra cosa.
    # Un TypeError o un ValueError pasarían por "lanzó" en un except Exception
    # y no serían la guarda: serían un reventón cualquiera antes de llegar a
    # ella.
    #
    # ⚠️ EL CASO (d) LLEVA alto_barra=1 A PROPÓSITO, y no es un valor caprichoso
    # (A8). Con un lado de 3 y el alto_barra de producción, 6, saltaría PRIMERO
    # la guarda (a) —6 >= 3— y el caso estaría verificando la guarda equivocada
    # mientras parecía verificar la del ancho. Cada caso tiene que mover EL
    # campo que dice mover y ninguno más.
    casos_v8 = [
        ("(a) alto_barra=0", dict(n=8, alto_barra=0)),
        ("(a) alto_barra=lado", dict(n=8, alto_barra=LADOS_ESPERADOS[8])),
        ("(b) hueco casi tan ancho como el lado",
         dict(n=8, hueco_barra=LADOS_ESPERADOS[8] - 1)),
        ("(b) lado 3, hueco 2 → pintable 1", dict(n=1, alto_barra=1,
                                                  hueco_barra=2, franja=37)),
    ]
    ok, peor = True, ""
    for etiqueta, kw in casos_v8:
        try:
            rejilla_prod(crear, **kw)
        except RuntimeError:
            continue
        except Exception as e:                       # noqa: BLE001
            ok = False
            if not peor:
                peor = (f"{etiqueta}: lanzó {type(e).__name__} y no "
                        f"RuntimeError — no es la guarda, es un reventón")
            continue
        ok = False
        if not peor:
            peor = f"{etiqueta}: NO lanzó nada"
    res["V8"] = (ok, peor)

    return res


TITULOS = {
    "V1": "la barra está DENTRO de la imagen (bordes compartidos, y0 arriba)",
    "V2": "el alto es exacto: barra_y1 - barra_y0 == ALTO_BARRA_ESTADO",
    "V3": "el hueco mide HUECO_MITADES_BARRA, ni más ni menos",
    "V4": "las dos mitades existen, están ordenadas y ninguna es de ancho 0",
    "V5": "la barra abarca el LADO ENTERO, de borde a borde de la imagen",
    "V6": "la mitad izquierda se lleva el SUELO de la división, par E impar",
    "V7": "REGRESIÓN: lados 138/138/118/86, rot_y0==y1, alto_ocupado intacto",
    "V8": "las dos guardas lanzan RuntimeError y no otra excepción",
}

MOTIVOS = {
    "V1": "si la barra se saliera, taparía la separación entre celdas o el "
          "rótulo, y se dibujaría igual de bien",
    "V2": "un alto que no es el de la constante significa que alguien lo "
          "derivó por su cuenta en vez de leerlo",
    "V3": "sin hueco las dos mitades se leen como una sola barra, justo "
          "cuando ambas son del tono neutro y no hay anomalía que mirar",
    "V4": "una mitad de ancho cero no da error: la barra pasa a informar de "
          "una cosa en vez de dos y nada avisa",
    "V5": "una barra corta o larga por un píxel no se ve en una celda y sí en "
          "la fila entera; del reparto INTERIOR no dice nada — eso es V3, V4 "
          "y V6",
    "V6": "un reparto que depende de cómo caiga la división es un reparto que "
          "cambia sin que nadie lo decida, y con la ventana redimensionada "
          "hay lados impares de verdad",
    "V7": "la barra se superpone y NO debe reservar espacio: si lo reservara, "
          "encogería tres módulos de ocho y no los otros",
    "V8": "Panel 1 va sin barra de desplazamiento; una geometría imposible se "
          "dibuja sin quejarse, en el sitio equivocado",
}


# ── Corrida sana ─────────────────────────────────────────────────────────────

print("=" * 78)
print("verificar_43c_barra_geometria — visual.calcular_rejilla, campos barra_*")
print(f"alto_barra = {config.ALTO_BARRA_ESTADO} px   "
      f"hueco = {config.HUECO_MITADES_BARRA} px   "
      f"franja PCU = {ANCHO_PCU}×{ALTO_PCU}   "
      f"alto_rotulo = {config.ALTO_ROTULO_CELDA} px")
print(f"campos de CeldaRejilla: {len(visual.CeldaRejilla._fields)}")
print("=" * 78)

print()
print("GEOMETRÍA QUE SALE, para tenerla a la vista y no deducirla:")
print(f"  {'n':>2} {'lado':>5} {'imagen y':>12} {'barra y':>12} "
      f"{'izq':>6} {'hueco':>6} {'der':>6}")
for n in TAMANOS:
    r = rejilla_prod(visual.calcular_rejilla, n)
    c = r.celdas[0]
    print(f"  {n:>2} {r.lado:>5} {f'{c.y0}–{c.y1}':>12} "
          f"{f'{c.barra_y0}–{c.barra_y1}':>12} "
          f"{c.barra_x_izq_fin - c.barra_x0:>6} "
          f"{c.barra_x_der_ini - c.barra_x_izq_fin:>6} "
          f"{c.barra_x1 - c.barra_x_der_ini:>6}")

print()
for clave, (ok, detalle) in evaluar(visual.calcular_rejilla,
                                    verboso=True).items():
    print()
    print(f"{clave} — {TITULOS[clave]}")
    print(f"  motivo: {MOTIVOS[clave]}")
    anotar(f"{clave} {TITULOS[clave]}", ok, detalle)


# ── Controles negativos ──────────────────────────────────────────────────────

print()
print("=" * 78)
print("CONTROLES NEGATIVOS — cinco mutantes sobre la función REAL recompilada")
print("=" * 78)

for etiqueta in ("M1", "M2", "M3", "M4", "M5"):
    descripcion, sustituciones, esperadas = MUTANTES[etiqueta]
    print()
    print(f"{etiqueta} — {descripcion}")
    print(f"  debe caer: {', '.join(sorted(esperadas))}")
    try:
        mutada = _mutar(sustituciones, etiqueta)
    except RuntimeError as e:
        anotar(f"CN{etiqueta[1]} {etiqueta} cae exactamente por "
               f"{','.join(sorted(esperadas))}", False, f"MUTANTE ROTO: {e}")
        continue

    caidas = set()
    mensajes = {}
    for clave, (ok, detalle) in evaluar(mutada).items():
        if not ok:
            caidas.add(clave)
            mensajes[clave] = detalle

    for clave in sorted(caidas):
        print(f"    cayó {clave}: {mensajes[clave] or '(sin detalle)'}")
    if not caidas:
        print("    no cayó NINGUNA")

    exacto = (caidas == esperadas)
    if exacto:
        detalle = ""
    else:
        de_mas = sorted(caidas - esperadas)
        de_menos = sorted(esperadas - caidas)
        detalle = (f"cayeron {sorted(caidas)}; "
                   f"de más: {de_mas or 'ninguna'}; "
                   f"de menos: {de_menos or 'ninguna'}")
    anotar(f"CN{etiqueta[1]} {etiqueta} cae exactamente por "
           f"{','.join(sorted(esperadas))}", exacto, detalle)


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
