"""
experimentos/verificar_43c_rotulo.py — TalleCNN
Arnés del texto del rótulo por celda y de su colocación (§4.3.c). Verifica las
dos funciones puras de visual.py —`texto_rotulo` y `posicion_lineas_rotulo`—
re-ejecutable, todo por consola, SIN Dear PyGui, SIN ventana y SIN torch.

Invocación, desde la RAÍZ del proyecto:
    PYTHONPATH=. python experimentos/verificar_43c_rotulo.py
o, con el entorno sin activar:
    PYTHONPATH=. conda run -n tallecnn python experimentos/verificar_43c_rotulo.py

Salida: código 0 si TODAS las verificaciones pasan, 1 en cualquier otro caso.

EL DOBLE DEL RESULTADO — DICHO EN VOZ ALTA
==========================================
`resultado` NO es un gradcam.ResultadoGradCAM aquí: es `ResultadoFalso`, un
NamedTuple local con los dos campos que texto_rotulo lee, clase_predicha y
prob. torch ESTÁ disponible en el entorno y se podría haber importado gradcam,
pero usar el doble verifica algo que importarlo taparía: que texto_rotulo no
mira el TIPO, solo los atributos. Ese es exactamente su contrato — visual.py no
puede importar gradcam porque gradcam importa torch, y visual.py no importa
torch ni dearpygui. Si alguien añadiera un isinstance() a texto_rotulo, este
arnés caería en el acto; con gradcam importado, pasaría sin enterarse.

EL PEOR CASO DE LA SEGUNDA LÍNEA TIENE CUATRO DÍGITOS DE ÉPOCA, NO TRES
=======================================================================
El deslizador de épocas de ui.py va de min_value=10 a **max_value=1000**, y
cb_epocas_max_soltar no recorta: asigna dpg.get_value tal cual. Así que la
época rotulada puede llegar a 1000 y el peor caso de la segunda línea es
"100% ép.1000" — 12 caracteres, 84 px a 7 px por carácter.

Sobre la celda más pequeña que produce la rejilla real, lado 86 con ocho
modelos, eso deja DOS PÍXELES de holgura. Cabe, pero es el número que hay que
mirar si alguien toca la fuente, el tamaño del texto, el formato del rótulo o
FRACCION_FRANJA_ENJAMBRE. V5 lo comprueba e imprime la holgura de los cuatro
lados para que ese margen esté a la vista y no haya que recalcularlo.

LOS DOS CONTROLES NEGATIVOS
===========================
(1) MUTANTE DE `texto_rotulo`: devolver nombres_clase[clase_predicha - 1].
    Caen V2 y V1; V3, V4, V5 y V6 no.

    V2 cae por lo suyo: un NOMBRE equivocado, no una excepción. El menos uno
    y no el más uno es deliberado: con el más uno el último índice daría
    IndexError y la caída sería por reventón, que probaría que Python indexa
    listas y no que V2 compare nombres.

    V1 CAE TAMBIÉN, y no es acoplamiento indebido: V1 compara el PAR EXACTO de
    los tres casos, y en el tercero el par incluye el nombre de clase. Verifica
    el mismo camino índice→nombre que V2, solo que sobre dos casos en vez de
    trece y sin barrer los cuatro datasets. Que caigan las dos dice que V1 es
    más amplia de lo que su título sugiere, no que V2 sobre: quitar V2 dejaría
    sin cubrir los otros tres datasets y los extremos de cada tabla, que es
    donde un desfase de uno se ve.

    V3 no cae porque solo mira la segunda línea, donde el nombre no aparece.
    V4 tampoco: un índice fuera de rango lanza antes de llegar a indexar.

(2) MUTANTE DE `posicion_lineas_rotulo`: pegar el bloque a rot_y0 en vez de
    centrarlo. Debe caer V6 por la COORDENADA VERTICAL. Las dos líneas
    seguirían cabiendo dentro de la banda —28 px de bloque en 34 de banda—, así
    que un V6 que solo comprobara "está dentro" no lo vería. Que lo vea es lo
    que demuestra que V6 verifica CENTRADO y no mera contención.
"""

from typing import NamedTuple

import config
import datos
import visual


class ResultadoFalso(NamedTuple):
    """Doble del ResultadoGradCAM con los DOS campos que texto_rotulo lee, y
    ninguno más. Ver la nota de la cabecera sobre por qué es un doble."""
    clase_predicha: int
    prob: float


VEREDICTOS = {}


def anotar(clave, ok, detalle=""):
    """Registra el veredicto de una verificación para el resumen final."""
    VEREDICTOS[clave] = (bool(ok), detalle)
    print(f"  → {clave}: {'PASA' if ok else 'FALLA'}"
          f"{'  ' + detalle if detalle else ''}")


# Geometría MEDIDA en la PCU en §4.3.b(4c), la misma que usa
# verificar_43b_geometria: el rectángulo real de la lista de dibujo con Panel 1
# en 768×479, no una estimación.
ANCHO_PCU = 750
ALTO_PCU = 172
LADOS_ESPERADOS = {3: 138, 4: 138, 6: 118, 8: 86}

DATASETS = ("Fashion-MNIST", "MNIST", "EMNIST-Letters", "SVHN")

# Tope del deslizador de ui.py, leído de ui.py y no supuesto — ver la nota de
# la cabecera. Es lo que hace que el peor caso tenga cuatro dígitos.
EPOCA_MAX_POSIBLE = 1000


def rejilla_prod(n):
    """La rejilla real, con las constantes de producción y la geometría de la
    PCU. Misma construcción que V8–V10 de verificar_43b_geometria."""
    return visual.calcular_rejilla(ANCHO_PCU, ALTO_PCU, n,
                                   config.SEPARACION_CELDA,
                                   config.LADO_CELDA_MAX,
                                   config.ALTO_ROTULO_CELDA,
                                   config.ALTO_BARRA_ESTADO,
                                   config.HUECO_MITADES_BARRA)


print("=" * 78)
print("verificar_43c_rotulo — visual.texto_rotulo / posicion_lineas_rotulo")
print(f"tam_texto = {config.TAM_TEXTO_ROTULO}   "
      f"alto_linea = {config.ALTO_LINEA_ROTULO}   "
      f"ancho_char = {config.ANCHO_CHAR_ROTULO}   "
      f"separacion = {config.SEPARACION_LINEAS_ROTULO}")
print(f"banda = {config.ALTO_ROTULO_CELDA} px   "
      f"resultado = ResultadoFalso (doble, NO gradcam.ResultadoGradCAM)")
print("=" * 78)


# ── V1 LOS TRES CASOS ───────────────────────────────────────────────────────
print()
print("V1 TRES CASOS — valores exactos esperados, escritos a mano")

NOMBRES_FM = datos.nombres_clase("Fashion-MNIST")

CASOS_V1 = [
    # (recibido, resultado, epoca, esperado)
    (False, None, 7, ("esperando", "")),
    (False, ResultadoFalso(clase_predicha=7, prob=0.99), 7,
     ("esperando", "")),          # recibido=False manda sobre el resultado
    (True, None, 7, ("sin mapa", "ép.7")),
    (True, None, 0, ("sin mapa", "ép.0")),
    (True, ResultadoFalso(clase_predicha=7, prob=0.942), 30,
     ("Zapatilla", "94% ép.30")),
    (True, ResultadoFalso(clase_predicha=0, prob=0.5), 1,
     ("Camiseta", "50% ép.1")),
]

ok_v1 = True
for recibido, resultado, epoca, esperado in CASOS_V1:
    obtenido = visual.texto_rotulo(recibido, resultado, epoca, NOMBRES_FM)
    igual = (obtenido == esperado)
    ok_v1 &= igual
    etiqueta = (f"recibido={recibido}, "
                f"resultado={'None' if resultado is None else resultado}, "
                f"ép={epoca}")
    print(f"  {etiqueta}")
    print(f"      → {obtenido}"
          f"{'' if igual else '   ← ESPERADO ' + str(esperado)}")

anotar("V1 los tres casos dan el par exacto esperado", ok_v1)


# ── V2 EL NOMBRE SALE DEL ÍNDICE CORRECTO ───────────────────────────────────
print()
print("V2 ÍNDICE→NOMBRE — los CUATRO datasets, contra la tabla de config")
print("  Es el par que ata la salida del modelo con la tabla del dataset. Se")
print("  prueban el primero, el último y uno de en medio de cada tabla: un")
print("  desfase de uno solo se ve en los extremos si se mira solo el centro.")

ok_v2 = True
for dataset in DATASETS:
    nombres = datos.nombres_clase(dataset)
    ultimo = len(nombres) - 1
    medio = ultimo // 2
    for idx in (0, medio, ultimo):
        esperado = nombres[idx]
        l1, l2 = visual.texto_rotulo(
            True, ResultadoFalso(clase_predicha=idx, prob=0.8), 5, nombres)
        igual = (l1 == esperado)
        ok_v2 &= igual
        print(f"  {dataset:<16} idx {idx:>2} → {l1!r}"
              f"{'' if igual else '   ← ESPERADO ' + repr(esperado)}")

# El caso que el prompt pide por su nombre: EMNIST índice 0 es la A, y lo es
# porque datos._target_emnist resta uno a la etiqueta original.
l1_emnist, _ = visual.texto_rotulo(
    True, ResultadoFalso(clase_predicha=0, prob=0.8), 5,
    datos.nombres_clase("EMNIST-Letters"))
emnist_ok = (l1_emnist == "A")
ok_v2 &= emnist_ok
print(f"  EMNIST-Letters índice 0 → {l1_emnist!r}   (esperado 'A')")

anotar("V2 el nombre sale del índice correcto en los cuatro datasets", ok_v2)


# ── V3 EL FORMATO DEL PORCENTAJE ────────────────────────────────────────────
print()
print("V3 PORCENTAJE — valores absolutos, y el redondeo es HALF-UP DECIDIDO")
print("  texto_rotulo usa int(prob * 100 + 0.5) y NO round(). round() de")
print("  Python redondea al par (bancario) y resolvería 86.5→86 pero 87.5→88,")
print("  dos empates iguales al revés. Half-up sube siempre el empate.")

CASOS_V3 = [
    (0.87, "87%"),
    (0.999, "100%"),
    (0.0, "0%"),
    (0.5, "50%"),
    (1.0, "100%"),
    (0.865, "87%"),    # el empate: half-up sube, round() bajaría a 86
    (0.875, "88%"),    # empate donde los dos coinciden, por casualidad
    (0.004, "0%"),
]

ok_v3 = True
for prob, esperado_pct in CASOS_V3:
    _, l2 = visual.texto_rotulo(
        True, ResultadoFalso(clase_predicha=0, prob=prob), 3, NOMBRES_FM)
    esperado = f"{esperado_pct} ép.3"
    igual = (l2 == esperado)
    ok_v3 &= igual
    con_round = f"{round(prob * 100)}%"
    print(f"  prob={prob:<6} → {l2!r:<16} (half-up)"
          f"   round() daría {con_round}"
          f"{'' if igual else '   ← ESPERADO ' + repr(esperado)}")

anotar("V3 el porcentaje es entero y half-up en los ocho casos", ok_v3)


# ── V4 LA GUARDA DEL ÍNDICE ─────────────────────────────────────────────────
print()
print("V4 GUARDA — índice fuera de rango lanza RuntimeError, no IndexError")
print("  Un IndexError también pararía el programa, pero sin decir CUÁL es el")
print("  desfase ni contra qué tabla. La guarda existe por el mensaje.")

ok_v4 = True
for idx_malo in (10, -1, 26, 999):
    tipo, mensaje = None, ""
    try:
        visual.texto_rotulo(
            True, ResultadoFalso(clase_predicha=idx_malo, prob=0.8), 5,
            NOMBRES_FM)
        tipo = "NO LANZÓ NADA"
    except RuntimeError as e:
        tipo, mensaje = "RuntimeError", str(e)
    except Exception as e:                                   # noqa: BLE001
        tipo, mensaje = type(e).__name__, str(e)

    nombra_idx = str(idx_malo) in mensaje
    nombra_largo = str(len(NOMBRES_FM)) in mensaje
    caso_ok = (tipo == "RuntimeError" and nombra_idx and nombra_largo)
    ok_v4 &= caso_ok
    print(f"  clase_predicha={idx_malo:<5} → {tipo}"
          f"   ¿nombra el índice? {nombra_idx}"
          f"   ¿nombra el largo ({len(NOMBRES_FM)})? {nombra_largo}")
    if not caso_ok:
        print(f"      mensaje: {mensaje}")

print(f"  mensaje de muestra (idx=10):")
try:
    visual.texto_rotulo(True, ResultadoFalso(10, 0.8), 5, NOMBRES_FM)
except RuntimeError as e:
    print(f"      {e}")

anotar("V4 la guarda lanza RuntimeError nombrando índice y largo", ok_v4)


# ── V5 ANCHOS ───────────────────────────────────────────────────────────────
print()
print("V5 ANCHOS — peor caso de cada línea contra el lado de la celda")
print(f"  Peor caso de la 2ª línea: época de CUATRO dígitos "
      f"(el deslizador llega a {EPOCA_MAX_POSIBLE}), no de tres.")

ok_v5 = True
for n in (3, 4, 6, 8):
    r = rejilla_prod(n)
    lado_ok = (r.lado == LADOS_ESPERADOS[n])
    ok_v5 &= lado_ok
    ancho_banda = r.celdas[0].rot_x1 - r.celdas[0].rot_x0
    print(f"  n={n}: lado={r.lado}"
          f"{'' if lado_ok else '   ← ESPERADO ' + str(LADOS_ESPERADOS[n])}"
          f"   ancho de banda={ancho_banda}")

    for dataset in DATASETS:
        nombres = datos.nombres_clase(dataset)
        # Peor caso de la 1ª línea: el nombre más largo de ESA tabla, o los
        # textos fijos si alguno lo supera — "esperando" mide 9 y gana a la
        # letra de EMNIST y al dígito de MNIST/SVHN.
        candidatos_1 = list(nombres) + [config.TEXTO_ROTULO_ESPERANDO,
                                        config.TEXTO_ROTULO_SIN_MAPA]
        peor_1 = max(candidatos_1, key=len)
        # Peor caso de la 2ª línea: porcentaje de tres dígitos y la época más
        # larga posible.
        peor_2 = f"100% ép.{EPOCA_MAX_POSIBLE}"

        ancho_1 = len(peor_1) * config.ANCHO_CHAR_ROTULO
        ancho_2 = len(peor_2) * config.ANCHO_CHAR_ROTULO
        cabe_1 = (ancho_1 <= ancho_banda)
        cabe_2 = (ancho_2 <= ancho_banda)
        ok_v5 &= cabe_1 and cabe_2
        print(f"      {dataset:<16} 1ª {peor_1!r:<13} "
              f"{len(peor_1):>2}c={ancho_1:>3}px holgura {ancho_banda-ancho_1:>3}"
              f"{'' if cabe_1 else '  ← SE SALE'}"
              f"   2ª {peor_2!r} {len(peor_2)}c={ancho_2}px "
              f"holgura {ancho_banda-ancho_2}"
              f"{'' if cabe_2 else '  ← SE SALE'}")

anotar("V5 ninguna línea del peor caso excede la celda, en 4 rejillas × 4 "
       "datasets", ok_v5)


# ── V6 POSICIONES ───────────────────────────────────────────────────────────
print()
print("V6 POSICIONES — centrado horizontal exacto, bloque centrado vertical,")
print("  y las dos líneas ENTERAS dentro de [rot_y0, rot_y1].")
print("  El centrado se comprueba contra el valor DERIVADO de la banda, no")
print("  contra el 3 que hoy da: cablearlo aquí repetiría el error que")
print("  posicion_lineas_rotulo evita.")

alto_bloque = 2 * config.ALTO_LINEA_ROTULO + config.SEPARACION_LINEAS_ROTULO
print(f"  alto de bloque = 2×{config.ALTO_LINEA_ROTULO} + "
      f"{config.SEPARACION_LINEAS_ROTULO} = {alto_bloque} sobre banda de "
      f"{config.ALTO_ROTULO_CELDA}")

CASOS_V6 = [("Zapatilla", "94% ép.30"), ("esperando", ""),
            ("sin mapa", "ép.1000")]

ok_v6 = True
for n in (3, 4, 6, 8):
    r = rejilla_prod(n)
    for c in r.celdas:
        ancho_banda = c.rot_x1 - c.rot_x0
        alto_banda = c.rot_y1 - c.rot_y0
        y1_esp = c.rot_y0 + (alto_banda - alto_bloque) // 2
        y2_esp = y1_esp + config.ALTO_LINEA_ROTULO + \
            config.SEPARACION_LINEAS_ROTULO

        for l1, l2 in CASOS_V6:
            (x1, y1), (x2, y2) = visual.posicion_lineas_rotulo(c, l1, l2)

            # Centrado horizontal: el margen izquierdo y el derecho difieren
            # como mucho en un píxel, que es el resto de la división entera.
            x1_esp = c.rot_x0 + (ancho_banda
                                 - len(l1) * config.ANCHO_CHAR_ROTULO) // 2
            x2_esp = c.rot_x0 + (ancho_banda
                                 - len(l2) * config.ANCHO_CHAR_ROTULO) // 2
            horiz_ok = (x1 == x1_esp and x2 == x2_esp)

            # Centrado vertical del BLOQUE, no mera contención.
            vert_ok = (y1 == y1_esp and y2 == y2_esp)

            # Contención: las dos líneas enteras, alto incluido.
            dentro_ok = (c.rot_y0 <= y1
                         and y2 + config.ALTO_LINEA_ROTULO <= c.rot_y1)

            # Enteros, como el resto de la geometría.
            enteros_ok = all(isinstance(v, int) for v in (x1, y1, x2, y2))

            caso_ok = horiz_ok and vert_ok and dentro_ok and enteros_ok
            ok_v6 &= caso_ok
            if not caso_ok:
                print(f"  n={n} celda {c.indice} {l1!r}/{l2!r}: "
                      f"({x1},{y1}) ({x2},{y2})")
                print(f"      horiz {horiz_ok} (esperado x1={x1_esp} "
                      f"x2={x2_esp})   vert {vert_ok} (esperado y1={y1_esp} "
                      f"y2={y2_esp})   dentro {dentro_ok}   "
                      f"int {enteros_ok}")

    # Muestra de la celda 0 de cada rejilla, siempre, para que el informe
    # enseñe números y no solo un veredicto.
    c0 = r.celdas[0]
    (x1, y1), (x2, y2) = visual.posicion_lineas_rotulo(c0, "Zapatilla",
                                                       "94% ép.30")
    print(f"  n={n} celda 0: banda ({c0.rot_x0},{c0.rot_y0})-"
          f"({c0.rot_x1},{c0.rot_y1})   1ª en ({x1},{y1})   2ª en ({x2},{y2})"
          f"   margen sup={y1 - c0.rot_y0}  inf="
          f"{c0.rot_y1 - (y2 + config.ALTO_LINEA_ROTULO)}")

anotar("V6 centrado horizontal y vertical exactos y líneas dentro de la "
       "banda, en 4 rejillas × 3 textos", ok_v6)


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
