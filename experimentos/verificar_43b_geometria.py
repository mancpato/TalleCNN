"""
experimentos/verificar_43b_geometria.py — TalleCNN
Arnés de verificación de la geometría de la rejilla del enjambre (§4.3.b),
re-ejecutable, todo por consola, SIN Dear PyGui, SIN ventana, SIN torch y sin
entrenar. Lo único que se ejercita es aritmética de enteros:
visual.calcular_rejilla y visual.celda_en_punto.

Invocación, desde la RAÍZ del proyecto:
    PYTHONPATH=. python experimentos/verificar_43b_geometria.py
o, con el entorno sin activar:
    PYTHONPATH=. conda run -n tallecnn python experimentos/verificar_43b_geometria.py

Salida: código 0 si TODAS las verificaciones pasan, 1 en cualquier otro caso.

Los valores esperados escritos a mano son ABSOLUTOS y están calculados FUERA
de este código, a partir de la fórmula y no de la salida de la función. Si la
implementación no los reproduce, el error está en la implementación o en la
hipótesis — nunca en el número: hay que PARAR y reportarlo, no ajustar el
esperado hasta que pase.

Ningún veredicto está cableado a True. V2 no es un veredicto suelto sino 40
combinaciones × 4 propiedades, y reporta el PEOR desvío de cada propiedad para
que el número sea evidencia y no una afirmación.

LOS TRES CONTROLES NEGATIVOS
============================
Un 7/7 no dice nada por sí solo: dice tanto "el arnés comprueba y el código
pasa" como "el arnés está cableado a verde", y desde fuera las dos cosas se
leen igual. Lo que las separa es romper el código a propósito y ver caer lo
que tiene que caer. Aquí hay TRES roturas, y cada una corresponde a una unidad
distinta — un control negativo solo prueba algo si muta la unidad que la
verificación cubre.

(1) MUTANTE DE `calcular_rejilla`: sustituir el `min(...)` de tres términos
    por el término del ancho a secas, es decir una versión que ignore el alto
    disponible y el techo. Deben caer V2, V3, V4 y V5 — las cuatro que
    verifican la geometría.

    V6 NO CAE, y no debe esperarse que caiga. No es debilidad de V6: es que
    los puntos de V6 se derivan de los rectángulos que devuelve
    `calcular_rejilla`, y `celda_en_punto` lee ESOS MISMOS rectángulos, así
    que al mutar la geometría las dos caras se mueven juntas y el resultado
    sigue siendo consistente. Esa invarianza ES D71 funcionando. Un fallo de
    la geometría lo detecta quien verifica la geometría, y eso es V2–V5.

(2) MUTANTE DE `celda_en_punto`, AMBOS EJES: que recalcule la geometría por su
    cuenta —origen en (0,0), olvidando el centrado en los dos ejes— en vez de
    leer los rectángulos que recibe. Debe caer V6, y cae POR EL CASO (b): con
    lado 146 y un origen horizontal de 148, el desplazamiento es casi de una
    celda entera y los tres centros devuelven un índice equivocado. El caso
    (a) no lo atrapa: allí el origen horizontal es 3 sobre un paso de 94 px, y
    el centro de cada celda sigue cayendo dentro de la celda desplazada. Éste
    es exactamente el fallo que D71 existe para prevenir.

(3) MUTANTE DE `celda_en_punto`, SOLO VERTICAL: que respete el centrado
    horizontal y comprueba `0 <= y < lado` en lugar del rango real de la
    celda. Debe caer V6, y cae POR EL CASO (c) y por ningún otro. En (b) el
    origen vertical vale 0, así que el mutante produce el mismo rango que el
    correcto; en (a) vale 30 con lado 86 y los centros caen en y=73, dentro
    del [0, 86) que el mutante comprueba. Solo en (c), con origen 103 y lado
    160, los centros caen en y=183 y quedan fuera.

    QUITAR EL CASO (c) POR PARECER REDUNDANTE dejaría este mutante sin cubrir
    por ninguna verificación del arnés, y nada avisaría: los otros dos casos
    seguirían dando 7/7 con el olvido vertical dentro. Es el mismo
    razonamiento con el que se protege el 145 del abanico de V2 — un caso que
    parece uno más es a veces el único que ejercita una rama.

La tabla de qué devuelve cada centro en cada caso y bajo cada mutante es lo
que justifica que los tres casos de V6 estén aquí y que ninguno sobre; por eso
los índices obtenidos se imprimen SIEMPRE, no solo cuando fallan.

LA BANDA DEL RÓTULO — V8, V9 y V10 (§4.3.c, B2)
===============================================
Añadidas al añadir los cuatro campos rot_* a CeldaRejilla. Verifican tres
cosas distintas, y las tres hacen falta:

V8   La banda está DONDE DEBE, con valores absolutos: rot_x0 y rot_x1
     idénticos a x0 y x1, rot_y0 idéntico a y1, y rot_y1 - rot_y0 igual al
     alto de rótulo. Sobre los cuatro tamaños de enjambre reales (3, 4, 6 y 8
     modelos) y la geometría MEDIDA en la PCU, 750×172.
V9   La banda NO SE SALE de la franja: rot_y1 <= alto_franja, y con la
     HOLGURA EXACTA, en los cuatro tamaños. No es redundante con V8 aunque se
     deduzca de la aritmética — deducirla es precisamente lo que hace que
     nadie la compruebe.

     ⚠️ Nació mirando solo n=8, por leer "caso peor" como el de más modelos.
     En ALTURA el caso peor es el contrario: con n=3 y n=4 el lado lo corta el
     alto de franja, el bloque celda+rótulo la llena entera y la holgura es
     CERO. Mirar solo n=8, con sus 26 px de sobra, dejaba sin comprobar los
     dos únicos casos donde no sobra nada.
V10  El clic NO CAMBIÓ: la banda sigue dando None y la imagen sigue dando su
     índice. LAS DOS MITADES. Comprobar solo que la banda da None pasaría con
     una celda_en_punto que devolviera None siempre.

⚠️ V8, V9 y V10 USAN LAS CONSTANTES DE PRODUCCIÓN, y V1–V7 no. La cabecera de
abajo declara los valores de prueba como autocontenidos a propósito, para que
el arnés no cambie de significado cuando config.py cambie, y esa decisión se
respeta: V1–V7 siguen corriendo contra ellos. Las tres nuevas leen config
porque lo que verifican son los lados REALES del aula —138, 138, 118 y 86—, y
esos números solo significan algo si salen de las constantes que gobiernan la
pantalla. Para que la diferencia no se vuelva una trampa, V8 imprime las dos
ternas y dice si coinciden: hoy coinciden, y el día que dejen de hacerlo se
verá ahí en vez de descubrirse porque V3 y V8 discrepen sin explicación.

LOS DOS CONTROLES NEGATIVOS DE LA BANDA
=======================================
(4) MUTANTE DE `calcular_rejilla`: rot_y0 = y0 en vez de y1, o sea la banda
    solapando la imagen en vez de ir debajo. Caen V8 y V10; V9 no.

    V8 cae por lo suyo: la comparación de rot_y0 contra y1.

    V10 CAE TAMBIÉN, y la primera redacción de esta nota predijo que no. El
    razonamiento era que celda_en_punto no mira los campos rot_*, lo cual es
    cierto — pero V10 SÍ los mira para decidir DÓNDE PINCHAR: su punto de la
    banda es el centro de (rot_y0, rot_y1). Con la banda solapando la imagen
    ese punto cae DENTRO de la imagen, y celda_en_punto devuelve el índice:
    la respuesta correcta a una pregunta equivocada. V10 no verifica el clic
    con independencia de la geometría, hereda de ella sus puntos de prueba —
    lo mismo que le pasa a V6 con el mutante (1), y por el mismo motivo.

    Queda anotado y NO corregido: derivar los puntos de los campos es lo que
    hace que V10 siga valiendo cuando la geometría cambie de tamaño, y el
    precio de esa robustez es que un fallo de geometría la arrastre. Lo que no
    puede pasar es que el precio no esté escrito, porque entonces el día que
    V10 caiga se buscará el fallo en celda_en_punto, que estará intacta.

    V9 NO cae: rot_y1 no se toca, y la banda sigue cabiendo en la franja
    aunque empiece donde no debe. Es la que separa "la banda está mal puesta"
    de "la banda se sale de la franja".

(5) MUTANTE DE `celda_en_punto`: aceptar hasta rot_y1 en vez de hasta y1, es
    decir tragarse la banda del rótulo. Debe caer V10, por el punto de la
    banda que deja de dar None, y de paso V6, que ya comprobaba lo mismo desde
    §4.3.b. Que caigan las DOS no es acoplamiento: es que las dos verifican esa
    conducta, V6 desde antes de que la banda tuviera coordenadas y V10 ahora
    con ellas. V8 y V9 no caen, porque calcular_rejilla no se ha tocado.
"""

import config
import visual


# Valores de prueba, NO constantes de producción: las de producción llegan en
# la subtarea siguiente. Se fijan aquí para que el arnés sea autocontenido y
# no cambie de significado cuando config.py cambie.
SEP = 8
LADO_MAX = 160
ALTO_ROTULO = 34
# Añadidas con la barra de estado (§4.3.c). Mismo criterio que las tres de
# arriba: valores de PRUEBA, no de producción, para que este arnés no cambie de
# veredicto cuando config.py cambie. Coinciden hoy con los de producción y eso
# es una coincidencia, no un acoplamiento.
ALTO_BARRA = 6
HUECO_BARRA = 2

VEREDICTOS = {}


def anotar(clave, ok, detalle=""):
    """Registra el veredicto de una verificación para el resumen final."""
    VEREDICTOS[clave] = (bool(ok), detalle)
    print(f"  → {clave}: {'PASA' if ok else 'FALLA'}"
          f"{'  ' + detalle if detalle else ''}")


def rejilla(ancho, alto, n):
    """Atajo: siempre con los mismos valores de prueba."""
    return visual.calcular_rejilla(ancho, alto, n, SEP, LADO_MAX, ALTO_ROTULO,
                                   ALTO_BARRA, HUECO_BARRA)


# Geometría MEDIDA en la PCU en §4.3.b(4c) — el rectángulo real que Dear PyGui
# concedió a la lista de dibujo con Panel 1 en 768×479, no una estimación.
ANCHO_PCU = 750
ALTO_PCU = 172


def rejilla_prod(ancho, alto, n):
    """Atajo de V8–V10: con las constantes de PRODUCCIÓN, no las de prueba.
    Ver la nota de la cabecera sobre por qué estas tres verificaciones leen
    config y las siete primeras no."""
    return visual.calcular_rejilla(ancho, alto, n, config.SEPARACION_CELDA,
                                   config.LADO_CELDA_MAX,
                                   config.ALTO_ROTULO_CELDA,
                                   config.ALTO_BARRA_ESTADO,
                                   config.HUECO_MITADES_BARRA)


print("=" * 78)
print("verificar_43b_geometria — visual.calcular_rejilla / celda_en_punto")
print(f"separacion = {SEP}    lado_max = {LADO_MAX}    "
      f"alto_rotulo = {ALTO_ROTULO}   (valores de PRUEBA, no de producción)")
print("=" * 78)


# ── V1 FORMA ────────────────────────────────────────────────────────────────
print()
print("V1 FORMA — tipos, cardinalidad, orden de índices y rectángulos válidos")

r_v1 = rejilla(750, 180, 8)
ok_tipo_r = isinstance(r_v1, visual.RejillaCeldas)
ok_tipo_t = isinstance(r_v1.celdas, tuple)
ok_tipo_c = all(isinstance(c, visual.CeldaRejilla) for c in r_v1.celdas)
ok_n = (len(r_v1.celdas) == 8)
ok_indices = [c.indice for c in r_v1.celdas] == list(range(8))
ok_pos = all(c.x0 < c.x1 and c.y0 < c.y1 for c in r_v1.celdas)
ok_enteros = all(isinstance(v, int) for c in r_v1.celdas
                 for v in (c.indice, c.x0, c.y0, c.x1, c.y1))
print(f"  tipo={type(r_v1).__name__}  celdas={len(r_v1.celdas)}  "
      f"lado={r_v1.lado}  separacion={r_v1.separacion}")
print(f"  índices = {[c.indice for c in r_v1.celdas]}")
print(f"  todos int: {ok_enteros}   x0<x1 e y0<y1 en todas: {ok_pos}")
anotar("V1 forma: tipos correctos, 8 celdas, índices 0..7 en orden, "
       "rectángulos no degenerados",
       ok_tipo_r and ok_tipo_t and ok_tipo_c and ok_n and ok_indices
       and ok_pos and ok_enteros)


# ── V2 BARRIDO DE PROPIEDADES ───────────────────────────────────────────────
print()
print("V2 BARRIDO — 4 propiedades sobre 2 anchos × 5 altos × 4 recuentos")
# El barrido de alturas NO sale de ningún cálculo de producción, y eso es
# deliberado. Los dos valores que había antes aquí (157 y 180) eran falsos: el
# 157 no procedía de ningún cálculo y el 180 era un redondeo. De la derivación
# real —descontar título, carrete y deslizador del alto de Panel 1 y repartir
# el resto a medias con la galería— salen 172 por defecto y 146 en el mínimo.
# Los cuatro valores de aquí son DELIBERADAMENTE arbitrarios y NO son
# constantes de producción: V2 comprueba propiedades que deben cumplirse con
# CUALQUIER dimensión, y además la fracción de la franja está declarada
# provisional por D68, así que va a cambiar en §4.4. Un valor de aspecto
# preciso metido dentro de un arnés se hereda sin revisar.
#
# El 260 no es un caso aparte, es una combinación más del producto: con tres
# celdas hace que mande el techo lado_max DENTRO del propio barrido, no solo
# en V5.
#
# EL 145 ESTÁ AQUÍ POR UNA RAZÓN CONCRETA, y no es "una altura más". La
# diferencia entre el margen izquierdo y el derecho vale el resto de dividir
# entre dos el sobrante horizontal. Como los dos anchos del barrido son PARES
# y la suma de las separaciones también lo es, esa diferencia solo puede valer
# 1 con un número IMPAR de celdas y un lado IMPAR. De los cuatro recuentos del
# barrido solo el 3 es impar; y con tres celdas los lados posibles del abanico
# son 86, 111, 112, 138 y 160, de los cuales SOLO EL 111 es impar — y lo trae
# la altura 145 (145 - 34 = 111 de alto disponible). Sin el 145, la tolerancia
# de 1 px de la propiedad (d) nunca llegaba a gastarse: era un veredicto que
# no podía fallar, y una verificación que no puede fallar no es una
# verificación.
#
# No quitar el 145 del abanico por parecer arbitrario: sin él la tolerancia de
# 1 px vuelve a ser un veredicto que no puede fallar, y nada avisaría.
ANCHOS = (642, 750)
ALTOS = (120, 145, 146, 172, 260)
RECUENTOS = (3, 4, 6, 8)

peor_dentro = None        # (desvío, caso) — desbordamiento de la franja
peor_hueco = None         # |hueco - SEP| máximo
peor_margen = None        # |margen_izq - margen_der| máximo
ok_creciente = True
caso_creciente = None
n_casos = 0
techo_en = []

for ancho in ANCHOS:
    for alto in ALTOS:
        for n in RECUENTOS:
            n_casos += 1
            r = rejilla(ancho, alto, n)
            caso = f"{ancho}×{alto}, n={n}, lado={r.lado}"
            if r.lado == LADO_MAX:
                techo_en.append((ancho, alto, n))

            # (a) dentro de la franja, en los DOS ejes: 0 <= x0, x1 <=
            # ancho_util, 0 <= y0, y1 <= alto_franja.
            #
            # El término HORIZONTAL es INALCANZABLE POR CONSTRUCCIÓN, y eso no
            # es una propiedad pendiente de ejercitar: el lado se deriva de
            # (ancho_util - (n-1)*separacion) // n, así que el ancho ocupado
            # nunca puede exceder el ancho útil y el origen horizontal nunca
            # puede salir negativo. Se deja porque sigue valiendo como guarda
            # contra una regresión FUTURA en la fórmula del lado — el día que
            # alguien la cambie, este término es lo que avisará.
            #
            # Ese cero NO debe forzarse con un montaje artificial que fabrique
            # un desbordamiento horizontal: un montaje así no probaría que la
            # fórmula de hoy es correcta, solo que el arnés sabe restar.
            for c in r.celdas:
                fuera = max(-c.x0, c.x1 - ancho, -c.y0, c.y1 - alto)
                if peor_dentro is None or fuera > peor_dentro[0]:
                    peor_dentro = (fuera, caso)

            # (b) x0 estrictamente creciente
            xs = [c.x0 for c in r.celdas]
            if any(b <= a for a, b in zip(xs, xs[1:])):
                ok_creciente = False
                caso_creciente = caso

            # (c) hueco entre celdas consecutivas == separacion, EXACTO
            for a, b in zip(r.celdas, r.celdas[1:]):
                d = abs((b.x0 - a.x1) - SEP)
                if peor_hueco is None or d > peor_hueco[0]:
                    peor_hueco = (d, caso)

            # (d) márgenes izquierdo y derecho iguales ±1 px (división entera)
            m_izq = r.celdas[0].x0
            m_der = ancho - r.celdas[-1].x1
            d = abs(m_izq - m_der)
            if peor_margen is None or d > peor_margen[0]:
                peor_margen = (d, caso)

def peor(par):
    """Formatea un (valor, caso). Con valor 0 NO nombra ningún caso: todos
    los casos empatan a cero, ninguno es peor que otro, y nombrar uno sugiere
    que ése tiene algo especial que no tiene. Quien lea la salida dentro de
    seis meses no tendría forma de saber que el nombre era arbitrario."""
    valor, caso = par
    return f"{valor} px" + ("" if valor == 0 else f"  [{caso}]")


print(f"  casos evaluados: {n_casos}")
print(f"  (a) desbordamiento de la franja: peor = {peor(peor_dentro)}"
      f"   (se exige <= 0)")
print(f"  (b) x0 estrictamente creciente: "
      f"{'sí en todos' if ok_creciente else 'NO en ' + str(caso_creciente)}")
print(f"  (c) |hueco - separacion|: peor = {peor(peor_hueco)}"
      f"   (se exige 0 EXACTO)")
print(f"  (d) |margen_izq - margen_der|: peor = {peor(peor_margen)}"
      f"   (se admite <= 1, resto de la división entera)")
print(f"  manda el techo (lado == {LADO_MAX}) en: {techo_en}")
ok_v2 = (peor_dentro[0] <= 0 and ok_creciente
         and peor_hueco[0] == 0 and peor_margen[0] <= 1)
anotar("V2 barrido: dentro de la franja, orden, hueco exacto y centrado",
       ok_v2,
       f"peor desborde={peor_dentro[0]}  peor hueco={peor_hueco[0]}  "
       f"peor margen={peor_margen[0]}")


# ── V3 CASOS CALCULADOS A MANO ──────────────────────────────────────────────
print()
print("V3 CASOS A MANO — rectángulos exactos, calculados fuera de este código")

CASOS = [
    ("(a) 750×180, n=8", (750, 180, 8), 86,
     {0: (3, 30, 89, 116), 7: (661, 30, 747, 116)}),
    ("(b) 750×180, n=3", (750, 180, 3), 146,
     {0: (148, 0, 294, 146), 1: (302, 0, 448, 146), 2: (456, 0, 602, 146)}),
    ("(c) 1000×400, n=3", (1000, 400, 3), 160,
     {0: (252, 103, 412, 263)}),
]

ok_v3 = True
for etiqueta, args, lado_esp, esperados in CASOS:
    r = rejilla(*args)
    ok_lado = (r.lado == lado_esp)
    print(f"  {etiqueta}: lado = {r.lado}  (esperado {lado_esp})"
          f"{'' if ok_lado else '   ← DISCREPA'}")
    ok_v3 &= ok_lado
    for i, esp in sorted(esperados.items()):
        c = r.celdas[i]
        obt = (c.x0, c.y0, c.x1, c.y1)
        ok_c = (obt == esp)
        print(f"      celda {i}: {obt}   esperado {esp}"
              f"{'' if ok_c else '   ← DISCREPA'}")
        ok_v3 &= ok_c
anotar("V3 casos a mano: los tres lados y los seis rectángulos coinciden",
       ok_v3)


# ── V4 QUIÉN MANDA ──────────────────────────────────────────────────────────
print()
print("V4 QUIÉN MANDA — dos casos que difieren SOLO en el alto de la franja")
print("  Separa un min() de verdad de una implementación que solo mirase el")
print("  ancho: ésa daría el mismo lado en los dos, porque el término de")
print("  ancho no depende del alto.")

lado_bajo = rejilla(750, 180, 3).lado
lado_alto = rejilla(750, 400, 3).lado
termino_ancho = (750 - 2 * SEP) // 3
print(f"  750×180, n=3 → lado = {lado_bajo}  (esperado 146, manda el alto)")
print(f"  750×400, n=3 → lado = {lado_alto}  (esperado 160, manda el techo)")
print(f"  término de ancho en ambos = {termino_ancho}  ← lo que daría una "
      f"implementación que ignorase alto y techo")
ok_v4 = (lado_bajo == 146 and lado_alto == 160 and lado_bajo != lado_alto)
anotar("V4 quién manda: 146 con franja 180 y 160 con franja 400, distintos",
       ok_v4, f"{lado_bajo} != {lado_alto}")


# ── V5 TECHO ────────────────────────────────────────────────────────────────
print()
print("V5 TECHO — en el caso (c) el lado es lado_max EXACTO, ni un píxel más")

r_v5 = rejilla(1000, 400, 3)
alto_disp_v5 = 400 - ALTO_ROTULO
ancho_v5 = (1000 - 2 * SEP) // 3
print(f"  términos: ancho={ancho_v5}  alto_disponible={alto_disp_v5}  "
      f"lado_max={LADO_MAX}  →  lado = {r_v5.lado}")
ok_v5 = (r_v5.lado == LADO_MAX)
anotar("V5 techo: lado == lado_max exactamente", ok_v5,
       f"lado={r_v5.lado}, lado_max={LADO_MAX}")


# ── V6 LOCALIZACIÓN DEL CLIC ────────────────────────────────────────────────
print()
print("V6 CLIC — celda_en_punto sobre TRES casos: (a) manda el ancho, "
      "(b) manda el alto,")
print("  (c) manda el techo y el origen vertical es grande")
print("  Es la única evidencia de D71: dibujo y clic leen los MISMOS")
print("  rectángulos, así que no pueden discrepar en silencio.")
print("  Corre sobre TRES porque cada uno cubre un olvido distinto: (a) no")
print("  discrimina nada por sí solo —origen horizontal 3 sobre un paso de")
print("  94 px—, (b) atrapa el olvido del centrado horizontal, y (c) es el")
print("  único que atrapa el olvido del centrado VERTICAL. Ver el encabezado")
print("  del archivo, sección LOS TRES CONTROLES NEGATIVOS.")
print("  Los puntos se CALCULAN de los rectángulos devueltos, nunca se")
print("  escriben a mano: lo que se prueba es que las dos caras leen la")
print("  misma geometría, y un punto a mano metería una tercera fuente que")
print("  no es ninguna de las dos.")

# El caso (c) NO es un tercer ejemplo por abundancia. En (a) y en (b) el
# origen VERTICAL no discrimina: en (b) vale 0, así que un mutante que
# olvidara el centrado vertical produciría exactamente el mismo rango de y que
# el correcto; y en (a) vale 30 con lado 86, de modo que los centros caen en
# y=73 y siguen dentro del rango [0, 86) que ese mutante comprobaría. Los dos
# pasarían. En (c) el origen vertical es 103 con lado 160, los centros caen en
# y=183, y ese mutante devuelve None en las tres celdas. Sin (c), el olvido
# del centrado vertical no lo atrapa ninguna verificación de este arnés.
CASOS_V6 = [
    ("(a) 750×180, n=8", (750, 180, 8)),
    ("(b) 750×180, n=3", (750, 180, 3)),
    ("(c) 1000×400, n=3", (1000, 400, 3)),
]

ok_v6 = True
for etiqueta, args in CASOS_V6:
    ancho_c, alto_c, n_c = args
    r = rejilla(*args)
    print(f"  {etiqueta}: lado = {r.lado}")

    # (1) el centro de cada celda devuelve SU índice. Los índices obtenidos se
    # imprimen SIEMPRE, no solo cuando fallan: bajo un mutante son la tabla
    # que muestra qué caso discrimina y cuál no, y esa tabla es la única
    # justificación de que los tres casos estén aquí.
    esperados_c = [c.indice for c in r.celdas]
    obtenidos_c = []
    for c in r.celdas:
        cx = (c.x0 + c.x1) // 2
        cy = (c.y0 + c.y1) // 2
        obtenidos_c.append(visual.celda_en_punto(r, cx, cy))
    centros_ok = (obtenidos_c == esperados_c)
    print(f"      centros ({n_c} puntos, y={(r.celdas[0].y0 + r.celdas[0].y1) // 2}) "
          f"→ {obtenidos_c}"
          f"{'' if centros_ok else '   ← esperado ' + str(esperados_c)}")

    # (2) el hueco entre las dos primeras celdas: punto medio del hueco, que
    # con separacion >= 1 cae siempre dentro de [x1, x0_siguiente).
    a, b = r.celdas[0], r.celdas[1]
    px = (a.x1 + b.x0) // 2
    py = (a.y0 + a.y1) // 2
    hueco = visual.celda_en_punto(r, px, py)
    ok_hueco = (hueco is None)
    print(f"      hueco ({px}, {py}) entre celda 0 (x1={a.x1}) y celda 1 "
          f"(x0={b.x0}) → {hueco}  (esperado None)")

    # (3) bajo la celda 0, dentro de la banda reservada al rótulo. Todas las
    # celdas comparten y1, así que cualquier y >= y1 queda fuera de todas.
    rx = (a.x0 + a.x1) // 2
    ry = a.y1 + ALTO_ROTULO // 2
    rotulo = visual.celda_en_punto(r, rx, ry)
    ok_rotulo = (rotulo is None)
    print(f"      rótulo ({rx}, {ry}), bajo la celda 0 (y1={a.y1}) → "
          f"{rotulo}  (esperado None)")

    # (4) claramente fuera, más allá de la última celda y de la franja
    fx = r.celdas[-1].x1 + 100
    fy = alto_c + 100
    fuera = visual.celda_en_punto(r, fx, fy)
    ok_fuera = (fuera is None)
    print(f"      fuera ({fx}, {fy}) → {fuera}  (esperado None)")

    ok_v6 &= centros_ok and ok_hueco and ok_rotulo and ok_fuera

anotar("V6 clic: en los tres casos los centros aciertan y hueco, rótulo y "
       "exterior dan None", ok_v6)


# ── V7 GUARDAS ──────────────────────────────────────────────────────────────
print()
print("V7 GUARDAS — n_celdas=0 y una franja que no da ni un píxel por celda")
print("  Cualquier excepción que NO sea RuntimeError cuenta como fallo: un")
print("  ZeroDivisionError o un ValueError pasarían por 'lanzó algo' sin ser")
print("  la guarda que se está probando.")

ok_g1 = False
det_g1 = "no lanzó nada — la guarda no está haciendo su trabajo"
try:
    rejilla(750, 180, 0)
except RuntimeError as e:
    ok_g1 = True
    det_g1 = f"RuntimeError: {e}"
except Exception as e:
    det_g1 = f"lanzó {type(e).__name__}, NO RuntimeError: {e}"
print(f"  n_celdas=0 → {det_g1}")

ok_g2 = False
det_g2 = "no lanzó nada — la guarda no está haciendo su trabajo"
try:
    rejilla(10, 180, 8)
except RuntimeError as e:
    ok_g2 = True
    det_g2 = f"RuntimeError: {e}"
except Exception as e:
    det_g2 = f"lanzó {type(e).__name__}, NO RuntimeError: {e}"
print(f"  ancho_util=10, n=8 → {det_g2}")

anotar("V7 guardas: las dos lanzan RuntimeError, ninguna otra excepción",
       ok_g1 and ok_g2)


# ── V8 BANDA DEL RÓTULO ─────────────────────────────────────────────────────
print()
print("V8 BANDA — rot_* contra el rectángulo de la imagen, valores ABSOLUTOS")
print("  Con las CONSTANTES DE PRODUCCIÓN y la geometría medida en la PCU:")
print(f"  ancho_util = {ANCHO_PCU}   alto_franja = {ALTO_PCU}")
print(f"  producción: separacion={config.SEPARACION_CELDA} "
      f"lado_max={config.LADO_CELDA_MAX} "
      f"alto_rotulo={config.ALTO_ROTULO_CELDA}")
print(f"  prueba    : separacion={SEP} lado_max={LADO_MAX} "
      f"alto_rotulo={ALTO_ROTULO}")
coinciden_ctes = (config.SEPARACION_CELDA == SEP
                  and config.LADO_CELDA_MAX == LADO_MAX
                  and config.ALTO_ROTULO_CELDA == ALTO_ROTULO)
print(f"  ¿coinciden hoy? {coinciden_ctes}   (si dejan de coincidir, V1–V7 y")
print("  V8–V10 están midiendo geometrías distintas y hay que decidirlo)")
print()

# Escritos a mano FUERA de este código, desde la fórmula: alto_disponible es
# 172 - 34 = 138, y el término de ancho es (750 - (n-1)*8) // n.
LADOS_ESPERADOS = {3: 138, 4: 138, 6: 118, 8: 86}

ok_v8 = True
for n_v8 in (3, 4, 6, 8):
    r = rejilla_prod(ANCHO_PCU, ALTO_PCU, n_v8)
    lado_ok = (r.lado == LADOS_ESPERADOS[n_v8])
    ok_v8 &= lado_ok
    print(f"  n={n_v8}: lado = {r.lado}"
          f"{'' if lado_ok else '   ← ESPERADO ' + str(LADOS_ESPERADOS[n_v8])}")

    for c in r.celdas:
        x0_ok = (c.rot_x0 == c.x0)
        x1_ok = (c.rot_x1 == c.x1)
        y0_ok = (c.rot_y0 == c.y1)
        alto_ok = (c.rot_y1 - c.rot_y0 == config.ALTO_ROTULO_CELDA)
        enteros_ok = all(isinstance(v, int) for v in
                         (c.rot_x0, c.rot_y0, c.rot_x1, c.rot_y1))
        celda_ok = x0_ok and x1_ok and y0_ok and alto_ok and enteros_ok
        ok_v8 &= celda_ok
        if not celda_ok or c.indice == 0:
            print(f"      celda {c.indice}: imagen "
                  f"({c.x0},{c.y0})-({c.x1},{c.y1})  banda "
                  f"({c.rot_x0},{c.rot_y0})-({c.rot_x1},{c.rot_y1})  "
                  f"alto banda = {c.rot_y1 - c.rot_y0}"
                  f"{'' if celda_ok else '   ← NO CUADRA'}")
        if not celda_ok:
            print(f"          rot_x0==x0:{x0_ok}  rot_x1==x1:{x1_ok}  "
                  f"rot_y0==y1:{y0_ok}  alto=={config.ALTO_ROTULO_CELDA}:"
                  f"{alto_ok}  todos int:{enteros_ok}")

anotar("V8 banda: lados 138/138/118/86 y rot_* pegados al rectángulo de la "
       "imagen en las cuatro rejillas", ok_v8)


# ── V9 LA BANDA NO SE SALE ──────────────────────────────────────────────────
print()
print("V9 CONTENCIÓN — rot_y1 <= alto_franja en LOS CUATRO tamaños")
print("  Se deduce de la aritmética de calcular_rejilla, y por eso mismo se")
print("  comprueba: lo que se deduce no lo verifica nadie.")
print()
print("  ⚠️ EL CASO PEOR VERTICAL ES EL DE MENOS MODELOS, NO EL DE MÁS. Esta")
print("  verificación nació mirando solo n=8 porque 'caso peor' se pensó en")
print("  anchura, y en anchura el peor es el de ocho. En ALTURA es al revés:")
print("  con pocas celdas el lado lo corta el alto de franja y el bloque")
print("  celda+rótulo llena la franja ENTERA; con muchas lo corta el ancho y")
print("  sobra alto. Mirar solo n=8 dejaba sin comprobar justo los dos casos")
print("  donde la holgura es CERO.")
print()

# Holguras ESCRITAS A MANO, calculadas fuera de este código desde la fórmula:
# alto_ocupado = lado + 34, y_origen = (172 - alto_ocupado) // 2, y
# rot_y1 = y_origen + alto_ocupado.
HOLGURAS_ESPERADAS = {3: 0, 4: 0, 6: 10, 8: 26}

ok_v9 = True
for n_v9 in (3, 4, 6, 8):
    r_v9 = rejilla_prod(ANCHO_PCU, ALTO_PCU, n_v9)
    desbordes = [c for c in r_v9.celdas if c.rot_y1 > ALTO_PCU]
    peor = max(c.rot_y1 for c in r_v9.celdas)
    holgura = ALTO_PCU - peor
    holgura_ok = (holgura == HOLGURAS_ESPERADAS[n_v9])
    ok_v9 &= (not desbordes) and holgura_ok
    print(f"  n={n_v9}: lado={r_v9.lado:>3}  rot_y1 máximo={peor:>3}  "
          f"holgura={holgura:>3} px"
          f"{'' if holgura_ok else '   ← ESPERADA ' + str(HOLGURAS_ESPERADAS[n_v9])}"
          f"   celdas que se salen: {len(desbordes)}")

print()
print("  LA HOLGURA CERO DE n=3 Y n=4 NO ES UN FALLO: la banda termina EXACTO")
print("  en el borde de la franja. Queda fijada por escrito porque es el")
print("  margen que se comería cualquier cambio del reparto vertical —")
print("  FRACCION_FRANJA_ENJAMBRE, ALTO_ROTULO_CELDA o el alto de Panel 1 —,")
print("  y un píxel de más ahí recorta la banda EN SILENCIO: Panel 1 va con")
print("  no_scrollbar=True y no habría ni error ni barra.")

anotar("V9 contención: ninguna banda se sale, y las cuatro holguras son "
       "0/0/10/26", ok_v9,
       f"holguras {[ALTO_PCU - max(c.rot_y1 for c in rejilla_prod(ANCHO_PCU, ALTO_PCU, n).celdas) for n in (3, 4, 6, 8)]}")


# ── V10 EL CLIC NO CAMBIÓ ───────────────────────────────────────────────────
print()
print("V10 CLIC INTACTO — la banda sigue dando None, la imagen sigue dando su")
print("  índice. LAS DOS MITADES: solo la primera pasaría con una")
print("  celda_en_punto que devolviera None siempre.")

ok_v10 = True
for n_v10 in (3, 4, 6, 8):
    r = rejilla_prod(ANCHO_PCU, ALTO_PCU, n_v10)
    en_banda, en_imagen = [], []
    for c in r.celdas:
        # Centro de la banda de ESA celda, leído de sus propios campos rot_*.
        bx = (c.rot_x0 + c.rot_x1) // 2
        by = (c.rot_y0 + c.rot_y1) // 2
        en_banda.append(visual.celda_en_punto(r, bx, by))
        # Centro de su imagen.
        ix = (c.x0 + c.x1) // 2
        iy = (c.y0 + c.y1) // 2
        en_imagen.append(visual.celda_en_punto(r, ix, iy))

    banda_ok = all(v is None for v in en_banda)
    imagen_ok = (en_imagen == [c.indice for c in r.celdas])
    ok_v10 &= banda_ok and imagen_ok
    print(f"  n={n_v10}: banda  → {en_banda}"
          f"{'' if banda_ok else '   ← todos deberían ser None'}")
    print(f"        imagen → {en_imagen}"
          f"{'' if imagen_ok else '   ← esperado ' + str([c.indice for c in r.celdas])}")

anotar("V10 clic: la banda da None y la imagen da su índice, en las cuatro "
       "rejillas", ok_v10)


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
