"""
experimentos/verificar_43c_paleta.py — TalleCNN
Arnés de la EXCLUSIVIDAD DEL VOCABULARIO DE ESTADO (§4.3.c, D85): que ningún
color con significado —convergido, no convergido, divergente, fallo del mapa,
neutro— coincida con un color de identidad de las paletas de §11.
Re-ejecutable, todo por consola, SIN ventana, SIN dearpygui y SIN torch: lo
único que importa es config.

Invocación, desde la RAÍZ del proyecto:
    PYTHONPATH=. python experimentos/verificar_43c_paleta.py
o, con el entorno sin activar:
    PYTHONPATH=. conda run --no-capture-output -n tallecnn \
        python experimentos/verificar_43c_paleta.py

Salida: código 0 si TODAS las verificaciones pasan, 1 en cualquier otro caso.

POR QUÉ ESTE ARNÉS EXISTE
=========================
D85 dice que el vocabulario de estado tiene sus colores en exclusiva. Sin algo
que lo compruebe, esa regla es una intención escrita en un comentario, y la
próxima paleta que alguien añada puede volver a pisar un color de estado sin
que nada falle: el programa arrancaría igual y pintaría bordes del color
equivocado. Lo que convierte la regla en una propiedad es esto.

SE LEEN LAS LISTAS PALETA_*, NO UNA COPIA
=========================================
Las tres verificaciones recorren `config.PALETA_KERNEL`, `PALETA_FILTROS`,
`PALETA_PROF`, `PALETA_POOL` y `PALETA_VARIANTES` tal como están en el módulo.
NO se escribe aquí una copia de los valores ni se lee config.py con una
expresión regular, y las dos cosas son deliberadas: lo que hay que comprobar es
LO QUE EL PROGRAMA USA, y `enjambre.py` indexa esas listas por posición
(`config.PALETA_POOL[i]`). Una copia local se desincroniza sin avisar, y una
regex acierta sobre el texto aunque el valor efectivo sea otro.

COLOR_J_ESTRELLA NO ENTRA
=========================
Vive en el mismo bloque de config.py pero no es vocabulario de estado: es la
línea J* de Panel 2. D85 no habla de él y este arnés tampoco.

LOS CUATRO CONTROLES NEGATIVOS
==============================
(1) LA COINCIDENCIA QUE D85 ELIMINA — devolver COLOR_POOL_NONE al verde
    #1D9E75, que es el valor que tenía antes de D85 y que es COLOR_CONVERGIDO.
    Cae V1 y SOLO V1, nombrando la pareja: "COLOR_CONVERGIDO #1D9E75 ==
    Pooling/Sin pool".

    Es exactamente la situación que la regla existe para impedir, reproducida
    a partir del estado real del archivo antes del cambio. Que V1 nombre la
    constante Y la entrada de paleta, y no diga "hay una colisión", es lo que
    convierte el fallo en algo accionable: quien lo vea sabe qué dos cosas
    mover sin volver a buscarlas.

(2) EL DUPLICADO DENTRO DE UNA PALETA — poner COLOR_VAR_V3 al valor de
    COLOR_VAR_V4, #534AB7. Cae V3 y SOLO V3, nombrando las dos entradas:
    "Variantes: V3 Aug y V4 AE+BN son los dos #534AB7".

    ⚠️ QUE V1 NO CAIGA ES PARTE DEL CONTROL, no un detalle. #534AB7 no está en
    el vocabulario de estado, así que un mutante que duplica dentro de una
    paleta no tiene por qué activar la regla de exclusividad. Si V1 cayera
    aquí, V1 y V3 estarían comprobando lo mismo por dos caminos y una de las
    dos sobraría.

    Este es además el fallo que un cambio de color puede introducir sin que se
    note: dos celdas del mismo módulo con el mismo borde no producen ningún
    error, solo dos modelos que parecen el mismo.

(3) EL VOCABULARIO CONTRA SÍ MISMO — poner COLOR_NO_CONVERGIDO al valor de
    COLOR_ESTADO_NEUTRO, #A3AEB9. Cae V2 y SOLO V2, nombrando las dos
    constantes que quedaron iguales. V1 no cae porque ese valor no coincide
    exactamente con ninguna entrada de paleta —su vecino más próximo está a
    17.94— y V3 tampoco, porque el mutante no toca ninguna paleta.

    ⚠️ M3 HACE DOS TRABAJOS, Y EL SEGUNDO ES EL QUE JUSTIFICA QUE EXISTA.
    Además de matar a V2, demuestra que este arnés lee las constantes de
    config EN VIVO. Si tuviera una copia de los cinco valores escrita a mano
    aquí arriba, V2 estaría comparando esa copia consigo misma: las tres
    verificaciones seguirían pasando con el mutante puesto y M3 no mataría
    nada. Ese "no cae" sería la señal de que el arnés comprueba su propio
    reflejo y no el archivo. Se ve también en la tabla que se imprime al
    empezar: con el mutante puesto, la línea de COLOR_NO_CONVERGIDO muestra
    #A3AEB9 y no #FFB300.

(4) LA GUARDA DE CARDINALIDAD — tiene DOS MITADES, y hacen falta las dos
    porque prueban cosas distintas.

    (4a) Emparejar la paleta de Variantes con su lista de etiquetas recortada
    en uno, dejando 8 colores contra 7 etiquetas. Salta la guarda con un
    RuntimeError que nombra el módulo y las dos longitudes, y salta ANTES de
    que se imprima la tabla de paletas.

    Que salte antes de la tabla es parte de lo que se comprueba y no un
    detalle de presentación: una tabla impresa con una paleta truncada ya ha
    mostrado como completa una paleta que no lo está, y quien la lea se
    quedará con ese recuento aunque después salte la guarda.

    (4b) Con el recorte TODAVÍA PUESTO, comentar la guarda entera. El arnés
    da 3/3 y código 0. La línea de Variantes anuncia (8) y lista siete: la
    entrada que se cae es V7 AE+BN+Aug, #D85A30, que es siempre la última,
    porque el emparejamiento trunca por el final.

    ⚠️ POR QUÉ HACEN FALTA LAS DOS. (4a) sola probaría que la guarda salta,
    no que hiciera falta: una guarda puede saltar correctamente y estar
    protegiendo de algo que no llega a ocurrir. (4b) es la que enseña qué pasa
    sin ella, y lo que enseña es un 3/3 con código 0 sobre una paleta que el
    arnés nunca vio entera. Ese verde es el fallo que la guarda impide, y es
    lo que justifica que la guarda exista.

    ⚠️ QUÉ DEMUESTRA (4b) EXACTAMENTE, Y QUÉ SE SIGUE DE ELLO. Demuestra que
    una entrada de paleta puede quedar SIN EXAMINAR mientras las tres
    verificaciones reportan verde. Que además una COLISIÓN entrada por esa vía
    pasaría desapercibida NO lo demuestra el mutante: se sigue de que V1 solo
    puede reportar colisiones entre las entradas que recorre. Es un paso corto
    y legible en el bucle, pero es un paso, y queda dicho aquí en vez de darse
    por visto. La versión plenamente demostrativa habría puesto además V7 a un
    color del vocabulario; no se hizo, y esta nota es el motivo por el que esa
    decisión no se pierde.

(1), (2) Y (3) CUBREN LOS DOS LADOS DE LA COMPARACIÓN
=====================================================
Esta sección habla de los TRES PRIMEROS, que son los que atacan la
comparación. (4) ataca otra cosa y se trata aparte, más abajo.

(1) y (2) mutan el lado de las PALETAS; (3) muta el del VOCABULARIO. La
comparación tiene dos lados y hace falta un mutante en cada uno: con solo (1)
y (2), un arnés que copiase a mano los cinco colores de estado pasaría por
correcto, porque ninguno de los dos toca esas constantes.

⚠️ (4) NO SUMA AL RECUENTO DE LA SECCIÓN SIGUIENTE, Y NO PORQUE VALGA MENOS.
Los tres primeros preguntan una cosa —si el arnés lee del archivo o de una
copia— y el cuarto pregunta otra: si mira la paleta ENTERA. Son dos preguntas
distintas, y por eso sus resultados no se suman. (4) muta la construcción del
diccionario PALETAS dentro del propio arnés y no config, así que no dice nada
sobre la lectura en vivo y las colecciones demostradas siguen siendo TRES de
diez.

Leerlo como que (4) es un control menor sería leerlo al revés: es el ÚNICO que
cubre la guarda de cardinalidad, que es el código nuevo de hoy, y los otros
tres no la tocan.

⚠️ QUÉ NO CUBREN, dicho en voz alta. (3) mueve UNA sola constante del
vocabulario, COLOR_NO_CONVERGIDO. COLOR_ESTADO_NEUTRO aparece en ese mutante
solo como valor de destino y no se toca, así que de ella no queda demostrado
nada: si estuviera copiada a mano aquí con su valor correcto y solo
COLOR_NO_CONVERGIDO se leyera en vivo, V2 seguiría encontrándolas iguales y
caería igual. Un mutante demuestra la lectura en vivo de lo que MUEVE, no de
aquello contra lo que compara.

El recuento, entonces. Hay DIEZ colecciones —cinco constantes del vocabulario
y cinco paletas— y quedan demostradas TRES: COLOR_NO_CONVERGIDO por (3),
PALETA_POOL por (1) y PALETA_VARIANTES por (2). Sin demostrar quedan SIETE:
cuatro constantes y tres paletas.

Lo que sostiene esas siete no es un mutante: es que los diccionarios
VOCABULARIO y PALETAS se construyen recorriendo config por nombre de atributo,
en una sola línea cada entrada. Escribir siete mutantes más sería pagar siete
controles por lo que esa forma de construirlos ya garantiza — y el día que
alguien sustituya esas líneas por valores literales, es esta nota la que dice
por qué no se puede.
"""

import config


VEREDICTOS = {}


def anotar(clave, ok, detalle=""):
    """Registra el veredicto de una verificación para el resumen final."""
    VEREDICTOS[clave] = (bool(ok), detalle)
    print(f"  → {clave}: {'PASA' if ok else 'FALLA'}"
          f"{'  ' + detalle if detalle else ''}")


def rgb(color):
    """(R, G, B, A) → (R, G, B). Es lo que las tres verificaciones comparan, y
    la opacidad se queda fuera a propósito.

    LA RAZÓN ES D85, no la comodidad: la regla dice que un alumno no vea el
    MISMO COLOR en dos papeles, uno de estado y otro de identidad, y el alfa no
    cambia lo que ese alumno ve. Dos entradas que solo difieran en la opacidad
    son la misma colisión.

    ⚠️ Y ES LA DIRECCIÓN ESTRICTA, que es lo que hace que este cambio sea
    seguro. Comparar tres componentes falla en TODOS los casos en que fallaría
    comparar cuatro, y además en los que solo difieren en el alfa: nunca deja
    pasar algo que la comparación de cuatro habría atrapado. La alternativa era
    relajar el comentario para que dijera que el alfa sí cuenta, y habría
    dejado el arnés más permisivo de lo que su propia prosa promete. No es
    hipotético: config.py ya tiene un color con alfa 230, el fondo de la zona
    de avisos.
    """
    return tuple(color[:3])


def a_hex(color):
    """(R, G, B, A) → '#RRGGBB', para los mensajes. Toma las mismas tres
    componentes que `rgb` por la misma razón, que está escrita allí: dos
    colores que solo difieren en la opacidad tienen que salir impresos igual,
    porque para D85 son el mismo color."""
    return "#{:02X}{:02X}{:02X}".format(*rgb(color))


# El vocabulario de estado, por nombre, para que un fallo pueda decir CUÁL de
# los cinco colisiona y no solo que hay una colisión.
VOCABULARIO = {
    "COLOR_CONVERGIDO":    config.COLOR_CONVERGIDO,
    "COLOR_NO_CONVERGIDO": config.COLOR_NO_CONVERGIDO,
    "COLOR_DIVERGENTE":    config.COLOR_DIVERGENTE,
    "COLOR_FALLO_MAPA":    config.COLOR_FALLO_MAPA,
    "COLOR_ESTADO_NEUTRO": config.COLOR_ESTADO_NEUTRO,
}

# Las cinco paletas de §11, con sus etiquetas, para que un fallo nombre la
# entrada concreta —"Pooling / Sin pool"— y no una posición.
PALETAS = {
    "Kernel":      (config.PALETA_KERNEL,    config.ETIQUETAS_KERNEL),
    "Filtros":     (config.PALETA_FILTROS,   config.ETIQUETAS_FILTROS),
    "Profundidad": (config.PALETA_PROF,      config.ETIQUETAS_PROF),
    "Pooling":     (config.PALETA_POOL,      config.ETIQUETAS_POOL),
    "Variantes":   (config.PALETA_VARIANTES, config.ETIQUETAS_VARIANTES),
}


def etiqueta_limpia(texto):
    """Las etiquetas de Filtros llevan saltos de línea para el dibujo; aquí
    estorban."""
    return " ".join(texto.split())


# ── Guarda de cardinalidad ──────────────────────────────────────────────────
# CADA PALETA VIAJA CON UNA LISTA DE ETIQUETAS APARTE, y nada en config.py
# obliga a que midan lo mismo. Hoy cuadran las cinco —3/3, 4/4, 6/6, 3/3 y
# 8/8— pero eso es un hecho de hoy, no una propiedad. El escenario que este
# arnés existe para vigilar es que alguien añada un color a una paleta y pise
# un color del vocabulario; si esa misma persona añade el color y olvida la
# etiqueta, el descuadre entra por la misma puerta que la colisión.
#
# SON DOS SÍNTOMAS DISTINTOS, y conviene distinguirlos porque no se parecen:
#
#   · La tabla de cabecera y V1 emparejan la paleta con sus etiquetas usando
#     zip, que TRUNCA por la lista más corta SIN AVISAR. Con menos etiquetas
#     que colores, las entradas sobrantes no se examinan y las verificaciones
#     dan verde sobre una paleta que nunca vieron entera.
#
#   · V3 no usa zip: indexa por posición con dos bucles. Con menos etiquetas
#     que colores lanzaría IndexError al construir el mensaje de un duplicado
#     —es decir, SOLO si además hay un duplicado— y con un error que no dice
#     nada de la causa real.
#
# Los dos tienen la misma causa, dos listas paralelas que pueden descuadrar, y
# esta guarda los cierra de una vez. Sin ella hay un fallo mudo por un lado y
# un error confuso y condicionado por el otro, y ninguno de los dos nombra el
# descuadre.
#
# NO ES UNA COMPROBACIÓN DE ESTILO. Es la condición sin la cual las tres
# verificaciones de abajo no cubren lo que dicen cubrir.
#
# RuntimeError y NUNCA assert: los assert desaparecen con `python -O` y esto
# tiene que fallar siempre. Y va ANTES de la tabla, no después: si la tabla se
# imprimiera primero, ya habría mostrado una paleta truncada como si estuviera
# entera.
_descuadres = [
    (nombre, len(paleta), len(etiquetas))
    for nombre, (paleta, etiquetas) in PALETAS.items()
    if len(paleta) != len(etiquetas)
]
if _descuadres:
    # Se reportan las CINCO de una pasada y no solo la primera: con dos
    # descuadres, quien lo lea quiere ver los dos y no descubrir el segundo
    # después de arreglar el primero.
    raise RuntimeError(
        "verificar_43c_paleta: una paleta y su lista de etiquetas no miden lo "
        "mismo, así que las tres verificaciones NO cubrirían la paleta entera. "
        + "; ".join(
            f"{nombre}: {n_col} colores contra {n_eti} etiquetas — zip "
            f"habría descartado {abs(n_col - n_eti)} entrada(s) sin "
            f"examinarlas"
            for nombre, n_col, n_eti in _descuadres)
        + ". Corrige config.py: la paleta y sus ETIQUETAS_* tienen que ir a la "
          "par.")

print("=" * 78)
print("verificar_43c_paleta — exclusividad del vocabulario de estado (D85)")
print("=" * 78)
print()
print("VOCABULARIO DE ESTADO:")
for nombre, color in VOCABULARIO.items():
    print(f"  {nombre:<22} {a_hex(color)}  {color}")
print()
print("PALETAS DE §11:")
for nombre, (paleta, etiquetas) in PALETAS.items():
    entradas = ", ".join(f"{etiqueta_limpia(e)}={a_hex(c)}"
                         for c, e in zip(paleta, etiquetas))
    print(f"  {nombre:<12} ({len(paleta)}) {entradas}")


# ── V1 — EXCLUSIVIDAD (D85) ─────────────────────────────────────────────────
print()
print("V1 — ningún color del vocabulario aparece en ninguna paleta")
print("  motivo: el mismo hexadecimal en los dos papeles enseña algo falso, y")
print("          la barra tapa el tramo inferior del borde, así que los dos")
print("          papeles se tocan en la parte baja de la misma celda")

colisiones = []
for nombre_color, color in VOCABULARIO.items():
    for nombre_paleta, (paleta, etiquetas) in PALETAS.items():
        for entrada, etiqueta in zip(paleta, etiquetas):
            if rgb(entrada) == rgb(color):
                colisiones.append(
                    f"{nombre_color} {a_hex(color)} == "
                    f"{nombre_paleta}/{etiqueta_limpia(etiqueta)}")
for c in colisiones:
    print(f"    COLISIÓN: {c}")
anotar("V1 exclusividad: ningún color de estado está en una paleta",
       not colisiones,
       "" if not colisiones else f"{len(colisiones)}: " + "; ".join(colisiones))


# ── V2 — EL VOCABULARIO ES DISTINTO ENTRE SÍ ────────────────────────────────
print()
print(f"V2 — los {len(VOCABULARIO)} colores del vocabulario son "
      f"{len(VOCABULARIO)} valores distintos")
print("  motivo: dos estados pintados igual hacen que la barra informe de")
print("          menos cosas de las que dice informar, y sin ningún error")

repetidos = []
nombres = list(VOCABULARIO)
for i, a in enumerate(nombres):
    for b in nombres[i + 1:]:
        if rgb(VOCABULARIO[a]) == rgb(VOCABULARIO[b]):
            repetidos.append(f"{a} == {b} ({a_hex(VOCABULARIO[a])})")
for r in repetidos:
    print(f"    REPETIDO: {r}")
anotar(f"V2 el vocabulario tiene {len(VOCABULARIO)} valores distintos",
       not repetidos,
       "" if not repetidos else "; ".join(repetidos))


# ── V3 — CADA PALETA NO SE REPITE POR DENTRO ────────────────────────────────
print()
print("V3 — dentro de una misma paleta no hay dos entradas iguales")
print("  motivo: dos celdas del mismo módulo con el mismo borde no producen")
print("          ningún error; es el fallo que un cambio de color puede")
print("          introducir sin que se note. Repetir ENTRE paletas SÍ es")
print("          legítimo —dos módulos nunca están en pantalla a la vez— y")
print("          esta verificación no debe caer por eso.")

duplicados = []
for nombre_paleta, (paleta, etiquetas) in PALETAS.items():
    for i in range(len(paleta)):
        for j in range(i + 1, len(paleta)):
            if rgb(paleta[i]) == rgb(paleta[j]):
                duplicados.append(
                    f"{nombre_paleta}: {etiqueta_limpia(etiquetas[i])} y "
                    f"{etiqueta_limpia(etiquetas[j])} son los dos "
                    f"{a_hex(paleta[i])}")
for d in duplicados:
    print(f"    DUPLICADO: {d}")
anotar("V3 ninguna paleta repite un color por dentro", not duplicados,
       "" if not duplicados else "; ".join(duplicados))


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

print()
print("LO QUE ESTE ARNÉS NO PUEDE VER")
print("=" * 78)
print("  · Comprueba COINCIDENCIA EXACTA, que es lo único que una máquina")
print("    puede decidir. NO comprueba cercanía perceptual: dos colores")
print("    distintos pueden ser indistinguibles en pantalla y aquí pasarían.")
print("  · Las dos parejas más estrechas del reparto, con su ΔE76 calculado")
print("    sobre CIELAB y anotado en config.py, son:")
print("      – el rojo divergente a 17.9 del coral #D85A30 (Pooling Avg 2×2")
print("        y Variantes V7);")
print("      – el gris neutro a 17.9 del azul #B5D4F4 (Filtros ×0.5 y")
print("        Profundidad A1) y a 18.0 del gris #888780 (Profundidad A0 y")
print("        Variantes V0).")
print("    Ninguna de las dos la puede juzgar un arnés: se juzgan EN PANTALLA.")
print("  · ⚠️ ESAS CIFRAS TIENEN FECHA DE CADUCIDAD Y NADA AVISARÁ. Salen de")
print("    los valores de color fijados en D85. Si cambia cualquiera de los")
print("    implicados —el rojo divergente, el gris neutro, el coral #D85A30,")
print("    el azul #B5D4F4 o el gris #888780— hay que recalcularlas a mano:")
print("    ninguna comprobación automática dirá que han dejado de")
print("    corresponder, ni aquí ni en config.py, donde están repetidas.")
print("  · POR QUÉ NO SE CALCULAN AQUÍ, que se decidió y no se olvidó: este")
print("    arnés solo compara igualdades, que es algo que no se puede calcular")
print("    mal. Meterle una conversión entre espacios de color sería añadir")
print("    aritmética sin ningún control negativo que la cubra, e imprimir")
print("    números con la autoridad de la herramienta que verifica. Una")
print("    conversión mal escrita da cifras plausibles y equivocadas, y esas")
print("    no las revisa nadie.")
print("  · Tampoco ve el contraste de la barra contra el fondo de la celda,")
print("    que con SVHN son tres canales de fotografía y no filas casi negras.")
print("=" * 78)

raise SystemExit(0 if total_ok else 1)
