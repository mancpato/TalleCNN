"""
config.py — TalleCNN
Constantes globales: layout, tema, paletas de §11, rutas, y las tablas por
dataset. Lo consulta casi todo el proyecto.

Valores, MÁS tres funciones de detección de entorno —detectar_dispositivo,
max_modelos_enjambre y num_workers_recomendado— que solo miran el hardware y
no dependen de nada del proyecto.

⚠️ LO QUE SÍ SE RESPETA, Y ES EL INVARIANTE QUE IMPORTA: las TABLAS no llevan
lógica. Son literales que se leen tal cual, y la comprobación de cualquiera de
ellas vive fuera — por eso la puerta de los nombres de clase es
datos.nombres_clase y no una función de aquí (D78). Una tabla se compara
carácter a carácter contra la fuente que la justifica; una tabla generada hay
que ejecutarla para saber qué produjo.
"""

import os
import sys
from pathlib import Path

# ── Rutas ────────────────────────────────────────────────────────────────────
RAIZ_PROYECTO = Path(__file__).parent
RUTA_RECURSOS = RAIZ_PROYECTO / "Recursos"
RUTA_LOGO     = RUTA_RECURSOS / "logo_tallecnn.png"
RUTA_DATOS    = RAIZ_PROYECTO / "datos"

# ── Layout ───────────────────────────────────────────────────────────────────
BARRA_H = 60

# Alto que la fila de módulos (§3.2) le quita a los cuatro paneles. Entra en
# ui.calcular_geometria junto a BARRA_H, y por eso está aquí y no en el bloque
# de §3.2: es layout, no contenido.
#
# ⚠️ SALE DE LOS PANELES, no de ninguna holgura. La ventana tiene el alto que
# tiene y calcular_geometria reparte TODO lo que sobra tras descontar la barra,
# así que cada píxel de esta constante es un píxel que la fila superior y la
# inferior dejan de tener.
#
# ✅ 22 ES EL ALTO MEDIDO de la fila, no una estimación con holgura: es lo que
# Dear PyGui concede a `grp_modulos`, y coincide con la altura que se le pide a
# cada botón. La fila queda a ras entre la barra y los paneles, sin separación,
# igual que la barra ya estaba a ras de los paneles antes de esta tanda — el
# tema de la ventana raíz pone ItemSpacing a cero.
#
# El primer valor probado fue 30, y la medición lo delató: los paneles perdían
# 30 px mientras la fila usaba 22, es decir 8 px que no eran de nadie. Un
# número con holgura aquí no falla, solo encoge los paneles en silencio.
ALTO_MODULOS = 22

ANCHO_DEF, ALTO_DEF = 1280, 800
ANCHO_MIN, ALTO_MIN = 1100, 720

PROP_HORIZONTAL = 0.60   # ancho izquierdo / ancho total
PROP_VERTICAL   = 0.65   # alto superior / alto disponible

TAG_BARRA  = "barra_global"
TAG_PANEL1 = "panel1"
TAG_PANEL2 = "panel2"
TAG_PANEL3 = "panel3"
TAG_PANEL4 = "panel4"

# ── Colores base del tema (claro) ───────────────────────────────────────────
COLOR_FONDO        = (240, 244, 248, 255)  # #f0f4f8
COLOR_BORDE        = (200, 208, 216, 255)  # #c8d0d8
COLOR_TEXTO        = (51,  51,  51,  255)  # #333333
COLOR_ATENUADO     = (120, 130, 140, 255)
COLOR_GRIS_LOGO    = (136, 135, 128, 255)  # #888780 — "Talle"
COLOR_NARANJA_LOGO = (232, 131, 42,  255)  # #E8832A — "CNN"

# ── Notificaciones §9.4 ─────────────────────────────────────────────────────
COLOR_NOTIF_FONDO  = (255, 248, 225, 230)  # amarillo suave
COLOR_NOTIF_BORDE  = (200, 180, 120, 255)
COLOR_NOTIF_TEXTO  = (85,  85,  85,  255)  # #555555
DURACION_NOTIF_S   = 4.0   # segundos visibles antes de desaparecer

# ── Colores de estado de modelo (compartidos entre paneles) ────────────────
# VOCABULARIO DE ESTADO. Las cinco constantes de abajo SIGNIFICAN algo, y por
# eso se llaman vocabulario: verde que el modelo convergió (COLOR_CONVERGIDO),
# ámbar que agotó las épocas sin converger (COLOR_NO_CONVERGIDO), rojo que
# divergió (COLOR_DIVERGENTE), magenta que el mapa falló (COLOR_FALLO_MAPA, en
# el subbloque siguiente) y gris que no hay nada que reportar
# (COLOR_ESTADO_NEUTRO). Los colores de las paletas de §11 son de IDENTIDAD y
# no significan nada más que "este es el modelo del kernel 5×5".
#
# COLOR_J_ESTRELLA vivió en este bloque, en rojo #cc0000, hasta D142: el rojo
# es el de la divergencia y un color en dos papeles enseña algo falso (D85).
# Ahora es gris y vive con los demás colores de Panel 2.
#
# ⚠️ D85 — EXCLUSIVIDAD DEL VOCABULARIO. Ninguna paleta de módulo puede repetir
# un color del vocabulario de estado. Existe porque el mismo hexadecimal en los
# dos papeles enseña algo falso: un alumno que aprendió "verde igual
# convergido" lo ve en el borde de un modelo que no ha convergido. Y no es un
# riesgo teórico de dos paneles lejanos — la barra de estado se pinta encima
# del tramo inferior del borde de la celda, así que los dos papeles llegan a
# tocarse en la parte baja de la misma celda.
#
# La comprueba experimentos/verificar_43c_paleta.py. Sin ese arnés la regla
# sería una intención y no una propiedad: nada impediría que la próxima paleta
# volviera a pisar un color de estado.
#
# QUÉ SE MOVIÓ AL APLICARLA. Había DOS coincidencias exactas, las dos del verde
# #1D9E75, que era a la vez COLOR_CONVERGIDO, el "None (stride=2)" de Pooling
# y el "V3 (Aug)" de Variantes. Cedieron las paletas y no el vocabulario,
# porque un color de identidad es arbitrario —da igual de qué color sea el
# modelo sin pooling— y uno de estado no.
#
# ⚠️ LA REGLA ES DE COINCIDENCIA EXACTA, que es lo único comprobable por
# máquina. La cercanía perceptual NO queda garantizada y se juzga en pantalla.
# Las dos parejas más estrechas del reparto, con la diferencia de color ΔE76
# calculada sobre CIELAB —cálculo hecho al elegir los valores, NO medido en
# pantalla—, son estas:
#
#   · el rojo divergente a 17.9 del coral #D85A30, que es "Avg 2×2" en Pooling
#     y V7 en Variantes;
#   · el gris neutro a 17.9 del azul muy claro #B5D4F4, que es ×0.5 en Filtros
#     y A1 en Profundidad, y a 18.0 del gris cálido #888780, que es A0 en
#     Profundidad y V0 en Variantes.
#
# Son los dos primeros sitios donde mirar si en pantalla algo se confunde. Como
# referencia, por debajo de 2 dos colores son indistinguibles.
#
# ⚠️ ESAS CIFRAS TIENEN FECHA DE CADUCIDAD Y NADA AVISARÁ. Corresponden a los
# valores de color fijados en D85. Si cambia cualquiera de los implicados —el
# rojo divergente, el gris neutro, el coral #D85A30, el azul #B5D4F4 o el gris
# #888780— hay que recalcularlas a mano: ninguna comprobación automática dirá
# que han dejado de corresponder, ni aquí ni en verificar_43c_paleta.py, donde
# están repetidas. Ese arnés comprueba coincidencias exactas y no distancias, y
# allí está escrito por qué no se calculan en vivo.
#
# LOS TRES VALORES NUEVOS SON PROVISIONALES, con el mismo trato que
# ALFA_CAM_MAX y que las cuatro constantes de la rejilla: se revisan en cuanto
# la barra se vea en pantalla. La calificación es deliberada, porque un valor
# anotado como definitivo se hereda sin revisar.
#
# ⚠️ AVISO SOBRE SVHN. La barra se pinta sobre las filas de abajo de la imagen
# de la celda. Con Fashion-MNIST, MNIST y EMNIST esas filas son casi negras y
# la mitad que no se pinta se lee como un hueco vacío, que es la lectura que se
# busca. SVHN va en TRES CANALES y esas filas son fotografía: pueden salir de
# cualquier color, así que "sin pintar" no significa lo mismo en los cuatro
# datasets. Es lo primero que hay que mirar con SVHN cargado.
#
# POR QUÉ EL GRIS SE LLAMA NEUTRO Y NO ACTIVO: sirve a los dos casos
# silenciosos a la vez —el modelo que sigue entrenando y la celda que recibió
# su paquete sin problema— y los dos significan lo mismo, que no hay nada que
# reportar. Y por qué no reutiliza COLOR_ATENUADO ni ningún color del tema:
# retocar el tema no debe cambiar el vocabulario de estado.
COLOR_DIVERGENTE    = (226, 75,  74,  255)  # #E24B4A — divergió
COLOR_CONVERGIDO    = (29,  158, 117, 255)  # #1D9E75 — verde, barra de estado
COLOR_NO_CONVERGIDO = (255, 179, 0,   255)  # #FFB300 — ámbar, agotó las épocas
COLOR_ESTADO_NEUTRO = (163, 174, 185, 255)  # #A3AEB9 — gris, nada que reportar

# ── Color de fallo del canal visual ─────────────────────────────────────────
# EN SUBBLOQUE APARTE A PROPÓSITO. Verde, ámbar y rojo hablan del
# ENTRENAMIENTO: dicen cómo le fue al modelo. El magenta habla del PROGRAMA:
# dice que el Grad-CAM de esa celda no se pudo calcular. Está fuera del
# semáforo porque no es un resultado peor, es otra clase de cosa.
COLOR_FALLO_MAPA = (216, 27,  140, 255)  # #D81B8C — magenta, el mapa falló

# ── §4.3 Composición de la celda Grad-CAM ───────────────────────────────────
# D39 — el alfa de composición es MODULADO por el propio mapa, no constante:
# alfa(x,y) = ALFA_CAM_MAX * cam(x,y). Esta constante es solo el TECHO, el
# valor que alcanza el alfa donde el mapa vale 1.0; donde el mapa vale 0 el
# alfa es 0 y se ve la imagen limpia.
#
# 0.85 es un punto de partida DIDÁCTICO, elegido entre cuatro variantes en UNA
# SOLA corrida — NO es un óptimo medido, y la calificación es deliberada: un
# valor anotado como óptimo se hereda sin revisar.
ALFA_CAM_MAX = 0.85

# ── §4.3.b Rejilla del enjambre ─────────────────────────────────────────────
# Las CUATRO son PROVISIONALES y revisables en cuanto la rejilla se vea en
# pantalla — mismo trato que ALFA_CAM_MAX, y por la misma razón: un valor
# anotado como definitivo se hereda sin revisar.
#
# Las tres primeras vienen de experimentos/verificar_43b_geometria.py, donde
# eran valores de PRUEBA elegidos para ejercitar la aritmética. Aquí dejan de
# serlo y pasan a ser parámetros del aula: lo que cambia no es el número, es
# quién responde por él.
SEPARACION_CELDA  = 8      # px entre celdas contiguas de la fila
LADO_CELDA_MAX    = 160    # techo del lado, en px

# Se descuenta AUNQUE §4.3.b no dibuje ningún rótulo. Es deliberado: los
# rótulos llegan en §4.3.c, y si la franja se repartiera ahora sin reservar su
# banda, las celdas encogerían al añadirlos. Todo juicio visual hecho entre
# medias —¿se distingue el mapa?, ¿cabe el enjambre de ocho?— habría quedado
# hecho al tamaño equivocado, y esa clase de conclusión no se revisa: se
# hereda.
ALTO_ROTULO_CELDA = 34     # px reservados bajo cada celda para §4.3.c

# ── §4.3.c Texto del rótulo por celda ───────────────────────────────────────
# ✅ MEDIDOS EN LA PCU con el andamio de §4.3.c, ya retirado, sobre la fuente
# incrustada de Dear PyGui 2.3.1. No son estimaciones ni valores de diseño:
# son lo que la fuente hace.
#
# ⚠️ LOS TRES NÚMEROS SOLO VALEN A TAMAÑO 13. La fuente incrustada es de ancho
# fijo y da exactamente 7 px por carácter y 13 px de alto de línea A ESE
# TAMAÑO; a cualquier otro, el ancho por carácter deja de ser 7 y todo el
# cálculo de anchos de visual.texto_rotulo queda sin fundamento. Cambiar
# TAM_TEXTO_ROTULO sin volver a medir los otros dos es el modo de fallo que
# este comentario existe para evitar, y sería MUDO: el texto se dibujaría
# igual, solo que saliéndose de la celda.
#
# Los acentos, el punto medio y el signo × cuentan como UN carácter — también
# medido, no supuesto: en una fuente de ancho fijo podrían no hacerlo.
TAM_TEXTO_ROTULO         = 13   # el `size` que recibe dpg.draw_text
ALTO_LINEA_ROTULO        = 13   # px de alto de una línea a ese tamaño
ANCHO_CHAR_ROTULO        = 7    # px de ancho de UN carácter a ese tamaño
SEPARACION_LINEAS_ROTULO = 2    # px entre la primera línea y la segunda

# Las dos primeras líneas de los casos en que no hay predicción que rotular.
# Aquí y no incrustadas en visual.py: son texto que se ve, y el texto que se ve
# vive en config (misma razón que las etiquetas de §11).
TEXTO_ROTULO_ESPERANDO = "esperando"
TEXTO_ROTULO_SIN_MAPA  = "sin mapa"

# ── §4.3.c Barra de estado por celda ────────────────────────────────────────
# Las DOS son PROVISIONALES, mismo trato que ALFA_CAM_MAX y que las cuatro de
# la rejilla: se revisan en cuanto la barra se vea en pantalla.
#
# Alto en píxeles de la barra de estado que se pinta ENCIMA del borde inferior
# de la imagen de cada celda. NO RESERVA ESPACIO: se superpone, y por eso
# ningún módulo pierde tamaño de celda al añadirla —`alto_rotulo` no cambia,
# `alto_ocupado` no cambia y `rot_y0` sigue siendo `y1`—.
#
# El precio es que TAPA LAS FILAS DE ABAJO DEL GRAD-CAM: con celdas de 86 px y
# una imagen de 28×28, unas dos filas de origen. Es riesgo pedagógico
# registrado, no descuido, y lo que lo hace un riesgo y no una molestia es que
# la celda del enjambre es la ÚNICA vista del Grad-CAM en todo el programa
# —§7.3 es la galería de feature maps, no un Grad-CAM ampliado—, así que lo que
# la barra tapa no se puede mirar en ningún otro sitio.
ALTO_BARRA_ESTADO = 6      # px de alto, superpuestos al pie de la imagen

# Píxeles sin pintar entre la mitad izquierda (estado del modelo) y la derecha
# (estado de la celda). Sin este hueco, cuando las dos mitades sean del mismo
# tono neutro —que es el CASO NORMAL, porque el diseño calla cuando no hay nada
# que reportar— la barra se leería como una sola y la partición desaparecería
# justo cuando no hay anomalía que mirar.
HUECO_MITADES_BARRA = 2    # px sin pintar entre las dos mitades

# ⚠️ ESTA NO SE HA PROBADO NUNCA, a diferencia de las tres de arriba. Sale de
# esta aritmética, y LOS TRES SUMANDOS SON SUPUESTOS SIN MEDIR: del alto de
# Panel 1 (479 px por defecto) se descuentan ~35 del título y el separador,
# ~60 del carrete de clases (§7.4) y ~40 del deslizador temporal (§7.5); los
# ~344 restantes se reparten con la galería del modelo seleccionado (§7.3), lo
# que deja ~172 para la franja del enjambre — 0.36 del alto de Panel 1.
FRACCION_FRANJA_ENJAMBRE = 0.36

# ⚠️ VALOR CONSERVADOR, SIN VALIDAR. Descuenta del ancho de Panel 1 lo que se
# supone que ocupan el relleno interior y el borde del child_window. Nació como
# suposición —dos rellenos de 8 más dos bordes de 1— y sigue siéndolo.
#
# ESTE COMENTARIO DECÍA "VALIDADO EN LA PCU" Y ERA FALSO. El argumento era que
# §4.3.b(4c) lo había comprobado con una medición independiente: la lista de
# dibujo midió 750×172 con Panel 1 en 768×479, y 768 − 18 = 750, luego el
# descuento sería exacto. **El argumento es CIRCULAR**: ui.sincronizar_celdas
# configura la lista de dibujo con el ancho que sale de restar ESTA MISMA
# constante, así que medirla de vuelta solo demuestra que Dear PyGui concede lo
# que se le pide. No mide ningún relleno.
#
# LA MEDICIÓN INDEPENDIENTE ES OTRA, y la hizo §4.4 con
# experimentos/medir_44_espacio.py: a un hijo que pide estirarse dentro de
# Panel 1 —un add_button con width=-1— Dear PyGui le concede **767 px
# empezando en x=0**, no 750. Y la lista de dibujo del enjambre ya está pegada
# al borde izquierdo del panel: su rect_min.x vale 0, el mismo que el del
# panel. El relleno interior REAL es de **1 px**, no de 18.
#
# EL VALOR NO SE TOCA, y eso es una decisión y no un descuido: mover la rejilla
# del enjambre —cerrada, publicada, y con sus lados de celda ya juzgados en
# pantalla— para ganar 17 px de ancho no compensa hoy. Lo que se corrige aquí
# es lo que el comentario AFIRMABA, no el número.
MARGEN_INTERIOR_PANEL = 18

# El NOMBRE de la clave en visual.LUTS_DISPONIBLES, no la tabla: config.py no
# importa visual y no debe. ui.py resuelve el nombre a tabla al montar la
# rejilla.
#
# Existe como constante y no como literal porque D65 pasa la tabla POR
# PARÁMETRO a componer_celda, y lo hace para que D67 pueda usar otra en la
# época cero. Un "inferno" cableado dentro de ui.py sería lo primero que
# estorbase al llegar §4.3.c.
LUT_CAM = "inferno"

# Consecuencia sobre el viewport por defecto (1280×800). La corrida con
# pantalla en la PCU midió Panel 1 en 768×479, así que con
# MARGEN_INTERIOR_PANEL = 18 el ancho útil es 750 y la franja 172, lo que deja
# 138 de alto disponible tras descontar el rótulo:
#
#     n=3 → lado 138     n=4 → lado 138     n=6 → lado 118     n=8 → lado 86
#
# EL TECHO NO SE DISPARA en ninguno de los cuatro: el alto corta antes en n=3
# y n=4, y el ancho corta en n=6 y n=8. LADO_CELDA_MAX se conserva como guarda
# para una franja más alta, no porque hoy llegue a actuar.
#
# ✅ ESOS CUATRO LADOS SON EL NÚMERO REAL con el viewport por defecto, no una
# estimación: la lista de dibujo mide 750×172, medido otra vez en §4.4, y de
# ahí salen. Son los lados que se ven. Siguen cambiando, eso sí, con el tamaño
# de la ventana.
#
# ⚠️ LO QUE YA NO SE AFIRMA es que esa medición valide MARGEN_INTERIOR_PANEL.
# No la valida, y el porqué está escrito arriba, junto a la constante.
#
# ⚠️ EL MARGEN ES ESTRECHO, y conviene no perderlo de vista: con SEIS celdas la
# rejilla ocupa 748 de 750, y con OCHO, 744. En ventana mínima (1100×720 →
# panel 660×427, útil 642) tanto n=6 como n=8 ocupan 640 de 642. Real, pero de
# un píxel a cada lado.
#
# Esos dos recuentos son los que hay que mirar SI ALGUIEN CAMBIA
# FRACCION_FRANJA_ENJAMBRE, el ancho del panel o el tema de Dear PyGui: si el
# interior se estrechara aunque fuese dos píxeles, la última celda se
# recortaría EN SILENCIO, porque Panel 1 se construye con `no_scrollbar=True`
# — no habría error ni barra, la celda simplemente no estaría. La forma barata
# de mirarlo es poner el módulo Variantes, que da ocho modelos, y observar la
# esquina derecha con la ventana en su tamaño mínimo.
#
# HALLAZGO DE LA CORRIDA: con tres celdas el lado NO cambia al ensanchar la
# ventana, solo se recentra. Manda el alto de la franja, no el ancho. Es decir
# que el tamaño de celda de los módulos de POCOS modelos lo gobierna
# FRACCION_FRANJA_ENJAMBRE, no el ancho disponible — y por tanto la palanca
# para agrandarlas es esa fracción, no ensanchar la ventana.

# ── §4.4 Galería de mapas de características ────────────────────────────────
# Lados candidatos de miniatura, de MAYOR A MENOR: visual.elegir_lado_miniatura
# los prueba en este orden y se queda con el PRIMERO que quepa, así que el
# orden ES la política y no una comodidad de lectura.
#
# ⚠️ EL 48 ERA UN TECHO Y ESTABA MAL PUESTO. Salía de la especificación §7.3
# —"escaladas a ~48×48px"—, escrita antes de que nadie midiera el espacio de
# Panel 1. Con las medidas reales sobra sitio: el caso CORRIENTE del programa
# son 16 filtros, que es lo que tiene la segunda capa en Kernel, Pooling y
# Variantes, y a 48 px eso dejaba más de 130 px de alto vacíos. Por eso entran
# el 96, el 80 y el 64 por delante; no se quita ninguno de los que ya estaban.
#
# LAS CUENTAS, sobre los rectángulos MEDIDOS de la zona de la galería. OJO con
# de dónde salen esos anchos: NO son los de ui._medir_franja, que descuenta
# MARGEN_INTERIOR_PANEL para la franja del enjambre — la galería mide el ancho
# de su propia zona y no pasa por esa función.
#
#   arranque, 768×182 → 16 miniaturas de 80 px: 9 columnas, 2 filas,
#                       2·80 + 4 = 164 ≤ 182. El 96 NO cabe: pediría 3 filas.
#   mínimo,   660×149 → 16 miniaturas de 64 px: 9 columnas, 2 filas,
#                       2·64 + 4 = 132 ≤ 149. El 80 pediría 3 filas y tampoco.
#
# El 16 sigue estando para el caso extremo: el máximo de filtros en una sola
# capa de todo el proyecto es 128, en el módulo Filtros ×4 con SVHN.
#
# DOS CONSECUENCIAS ESPERADAS, escritas aquí para que alguien las lea ANTES de
# tomarlas por fallos y "arreglarlas":
#
# (1) Al redimensionar la ventana las miniaturas cambian DE TAMAÑO, no solo de
#     número de columnas. Es exactamente lo que hace la regla del lado
#     calculado: volver a elegir el mayor candidato que quepa cada vez que el
#     rectángulo cambia. Antes no se notaba porque el techo de 48 se alcanzaba
#     en los dos tamaños de ventana y el lado nunca llegaba a moverse.
# (2) A 80 px los mapas se ven MUY A BLOQUES, porque los de la segunda capa son
#     de 14×14 píxeles nativos. Es deliberado: D40 dice que la diferencia de
#     resolución entre modelos se le DECLARA al alumno y no se corrige, y la
#     ampliación por vecino más próximo de visual.componer_mosaico la hace
#     visible en vez de esconderla. Suavizar la interpolación para que "se vea
#     mejor" es precisamente lo que D40 prohíbe.
LADOS_MINIATURA = (96, 80, 64, 48, 32, 24, 16)

# PROVISIONAL y declarada, ni medida ni óptima: hacía falta un número para que
# la cuenta de cuántas miniaturas caben existiera. Mismo trato que ALFA_CAM_MAX
# y que las constantes de la rejilla.
SEPARACION_MINIATURA = 4

# Alto que la galería NO usa porque se lo guarda al carrete de imágenes (§7.4).
#
# Nació supuesto: la especificación §7.4 describe el carrete —una imagen por
# clase, selección por centroide, borde blanco de 2 px en la activa— pero NO
# FIJA NINGÚN TAMAÑO DE MINIATURA, así que este número salió de suponer una fila
# de miniaturas de 48 px con su separación.
#
# ✅ YA NO ES PROVISIONAL, y conviene decir con qué respaldo: §4.6 construyó el
# carrete dentro de estos 52 px —miniaturas de hasta LADO_CARRETE_MAX— y Miguel
# CONFIRMÓ EN PANTALLA que la franja aparece entera y en su sitio, también con
# la ventana en su tamaño mínimo. Es una observación de pantalla, NO una medida
# con instrumento: quien cambie el techo de miniatura o la separación no puede
# deducir de aquí el número nuevo, tiene que volver a mirarlo.
RESERVA_CARRETE = 52

# Alto que la galería NO usa porque se lo guarda el deslizador temporal (§7.5).
#
# ✅ MEDIDO, no supuesto, y es la diferencia con la constante de arriba: es el
# alto real de una fila de add_slider_int CON ETIQUETA bajo el tema de la
# aplicación, medido en experimentos/medir_44_espacio.py (M6). Calibrado por
# dos vías independientes que coincidieron —el rect_size del propio widget y el
# avance vertical entre dos marcas de 1 px puestas antes y después—, lo que
# importa porque Dear PyGui 2.3.1 no expone rect_size en todos los tipos de
# widget y la segunda vía es la única disponible para algunos.
RESERVA_DESLIZADOR = 19

# Separación vertical entre las tres piezas que se reparten el espacio libre de
# Panel 1: la galería, el carrete y el deslizador.
SEPARACION_GALERIA = 4

# La tabla de color de la galería, por NOMBRE y no por valor: config.py no
# importa visual y no debe (misma razón que LUT_CAM). "viridis" lo fija la
# especificación §7.3, que dice "cada feature map mostrado como miniatura con
# colormap viridis".
#
# ES DISTINTA DE LUT_CAM a propósito, y no por descuido de no reutilizarla: el
# inferno de la celda del enjambre pinta un mapa de ATENCIÓN superpuesto a una
# fotografía, y el viridis de aquí pinta una activación que se mira sola. Que
# los dos niveles de Panel 1 no compartan paleta ayuda a no confundir lo que
# cada uno enseña.
LUT_GALERIA = "viridis"

# Color de los huecos del mosaico: las separaciones entre miniaturas y las
# casillas que sobran en la última fila cuando el número de filtros no es
# múltiplo del de columnas.
#
# D92 — EL HUECO TIENE QUE SER UN COLOR QUE EL DATO NO PUEDA TOMAR. Ésa es la
# regla, y es lo que hace esta elección verificable en vez de una cuestión de
# gusto. La tabla viridis es saturada de punta a punta —morado oscuro, teal,
# amarillo verdoso— y no produce ningún gris neutro en ningún punto de su
# recorrido. MEDIDO sobre las 256 entradas de visual.LUT_VIRIDIS: la entrada
# MENOS cromática de todas separa sus canales extremo en 67 niveles sobre 255,
# y la media son 113. Un gris con los tres canales IGUALES tiene esa separación
# en 0, así que es inambiguo por construcción y con margen de sobra.
#
# ES LA MISMA IDEA QUE D85, la exclusividad del vocabulario de estado de la
# barra por celda. Allí ninguna paleta de módulo puede repetir un color que
# SIGNIFICA algo; aquí el hueco no puede tomar un color que el dato produce. En
# los dos casos lo que se protege es que un mismo valor no tenga dos lecturas.
#
# QUÉ ESTABA MAL EN EL VALOR ANTERIOR, que era (48, 52, 58, 255). Su comentario
# lo justificaba temiendo que un hueco claro recuadrase cada miniatura con un
# marco brillante que se leyera como estructura del dato. Ese temor pasaba por
# alto lo caro: un gris OSCURO cae en la zona del SUELO de viridis, que es
# exactamente donde cae un filtro apagado bajo la normalización por capa de
# D90. Hueco y filtro muerto se confundían, y son cosas distintas — uno dice
# que ahí no hay filtro, el otro que lo hay y no responde.
#
# ⚠️ SIN COINCIDENCIAS en config.py, comprobado contra la lista entera: no
# repite ninguno de los seis colores del vocabulario de estado, ninguno de los
# de las cinco paletas de módulo, ni ninguno del tema. El más cercano es
# COLOR_BORDE (200, 208, 216), a 12 de distancia euclídea en RGB, y esa
# cercanía se ACEPTA: los dos son cromo de la interfaz —el borde de la zona y
# el fondo del mosaico— y ninguno de los dos es dato. La cercanía que había que
# evitar es con lo que viridis pinta, y de ésa hay 67 niveles.
COLOR_HUECO_GALERIA = (205, 205, 205, 255)

# Lo que la galería escribe mientras el modelo seleccionado no tiene mapas.
# Aquí y no incrustado en ui.py por la misma razón que TEXTO_ROTULO_ESPERANDO:
# es texto que se ve, y el texto que se ve vive en config.
TEXTO_GALERIA_ESPERANDO = "esperando mapas"

# ── §4.5 Deslizador temporal ────────────────────────────────────────────────
# Etiqueta del contenedor del deslizador temporal, ENTRE la galería y el
# carrete. Se crea al construir la ventana justo antes que el del carrete, y es
# a él a quien apuntan los `before` de la lista de dibujo del enjambre y de la
# zona de la galería (D117).
TAG_CONTENEDOR_DESLIZADOR = "contenedor_deslizador"

# Etiqueta del deslizador de época. La nombran su construcción, su callback y
# el sincronizador por fotograma.
TAG_DESLIZADOR_EPOCA = "slider_epoca_inspeccionada"

# Etiqueta del rótulo que va a la derecha del deslizador.
TAG_ROTULO_EPOCA = "txt_epoca_inspeccionada"

# Texto del rótulo: la época que se está mirando y la máxima que se puede
# inspeccionar. Aquí y no en ui.py porque es texto que se ve. La "é" está
# confirmada en pantalla desde §4.3.c y la barra es ASCII.
TEXTO_ROTULO_EPOCA = "época {epoca} / {maximo}"

# Píxeles que el deslizador deja libres a su derecha para el rótulo. Se pasan
# como anchura NEGATIVA, que en ImGui quiere decir "todo el ancho disponible
# menos esto". Sale del caso más largo, "época 1000 / 1000" —el deslizador de
# épocas máximas llega a 1000—: 17 caracteres a 7 px cada uno, más los 8 px de
# separación entre elementos, dan 127 px, y se deja en 140.
#
# ✅ YA NO ES PROVISIONAL: en el Milestone 4 Miguel CONFIRMÓ EN PANTALLA que el
# rótulo tiene el sitio que necesita, y que el deslizador a todo el ancho se
# queda como está.
#
# ⚠️ LO CONFIRMADO ES EL RESULTADO, NO EL MECANISMO, y la distinción importa
# porque de aquí no se puede deducir el número siguiente. Sigue SIN MEDIR que
# una anchura de -140 deje de verdad 140 px libres —la anchura negativa solo se
# ha medido en este proyecto con -1, en un botón
# (experimentos/medir_44_espacio.py)—, y sigue siendo un supuesto que add_text
# use a tamaño 13 la misma fuente de la que salen los 7 px por carácter de
# ANCHO_CHAR_ROTULO. Lo que se sabe es que con estos valores cabe; no por qué
# cabe. Quien cambie el texto del rótulo o la fuente tiene que volver a mirarlo
# en pantalla.
ANCHO_ROTULO_EPOCA = 140

# ── §4.6 Carrete de clases ──────────────────────────────────────────────────
# Etiqueta del contenedor del carrete, al pie de Panel 1. Se crea VACÍO al
# construir la ventana, y los dos montajes dinámicos de Panel 1 —la lista de
# dibujo del enjambre y la zona de la galería— se crean DELANTE de él con
# `before` (D109). Vive aquí y no en ui.py porque la nombran tres funciones de
# montaje distintas, igual que TAG_PANEL1.
TAG_CONTENEDOR_CARRETE = "contenedor_carrete"

# Píxeles entre dos miniaturas contiguas del carrete. PROVISIONAL, mismo trato
# que SEPARACION_MINIATURA: hacía falta un número, y se revisa en pantalla.
SEPARACION_CARRETE = 4

# Techo del lado de miniatura del carrete, en px. Con diez clases manda él; con
# las veintiséis de EMNIST-Letters manda el ancho. Es el 48 que RESERVA_CARRETE
# ya suponía, y dentro de sus 52 px deja 2 arriba y 2 abajo, para que la mitad
# exterior del borde de la activa no la recorte la lista de dibujo.
LADO_CARRETE_MAX = 48

# Borde de la imagen ACTIVA del carrete: blanco y de 2 px, como pide §7.4 de la
# especificación. Se borra y se vuelve a dibujar en cada cambio de imagen.
COLOR_BORDE_CARRETE  = (255, 255, 255, 255)
GROSOR_BORDE_CARRETE = 2

# ── §8 Panel 2 — curvas de pérdida (§5.1 del plan, subtarea a) ──────────────
# Márgenes del área de dibujo DENTRO de la lista de dibujo. Los cuatro salen de
# TalleRNA (panel2.js, _panel2PlotArea), salvo el superior: allí valía 38
# porque alojaba los botones, y aquí los conmutadores tienen banda propia
# (RESERVA_CONMUTADORES_PANEL2, abajo).
#
# EL MARGEN IZQUIERDO SALE DEL ANCHO DE LA ETIQUETA MÁS LARGA del eje vertical,
# y hay dos cuentas, a ANCHO_CHAR_ROTULO = 7 px por carácter:
#   - la de D125, que justificaba 42: a tres decimales la etiqueta más larga son
#     5 caracteres —"3.421", el techo de EMNIST-Letters—, 35 px, más los 3 de
#     SEPARACION_ETIQUETA_EJE, 38;
#   - LA QUE MANDA DESDE D131: con el eje siguiendo a las curvas la etiqueta
#     llega a DECIMALES_MAX_ETIQUETA_Y = 5 decimales, 7 caracteres, 49 px, más
#     3, 52. Se dejan 54.
# Las dos suponen UNA sola cifra entera, que es lo que da un eje de pérdida
# cuyo techo no pasa de log(26)·1.05.
# D143 y D144 — LA CUENTA SE REHIZO PARA LOS TRES MODOS, y los 54 siguen
# valiendo: caben 7 caracteres (49 px + 3 = 52). La etiqueta más ancha de cada
# modo tiene 7:
#   - pérdida lineal: "0.12345", como arriba;
#   - pérdida logarítmica: "9.99e-3", la exponencial sin ceros de relleno en el
#     exponente, como TalleRNA. Llegar a un exponente de dos cifras ("e-10")
#     pediría un margen del rango de más de una década por debajo del piso de
#     1e-8, es decir un recorrido de más de veinte décadas entre modelos NO
#     divergentes; por encima de 0.01, tres cifras significativas dan como
#     mucho "0.0123", 6;
#   - accuracy: "100.00%", con DECIMALES_MAX_PORCENTAJE = 2.
# El síntoma de pasarse sería mudo: la etiqueta se dibujaría igual, solo que
# empezando fuera de la lista de dibujo.
MARGEN_IZQ_PANEL2 = 54
MARGEN_DER_PANEL2 = 12
MARGEN_SUP_PANEL2 = 6
MARGEN_INF_PANEL2 = 36

# Lo que se descuenta del ancho de Panel 2 y del alto medido bajo la lista al
# dimensionarla. NO ES MARGEN_INTERIOR_PANEL: aquel vale 18 y su propio
# comentario dice que el relleno interior REAL medido es de 1 px; se conserva
# por no mover la rejilla del enjambre, ya juzgada en pantalla, y heredarlo en
# un panel nuevo sería heredar un valor que ya se sabe equivocado. Estos 2 son
# ese píxel por cada lado.
MARGEN_INTERIOR_PANEL2 = 2

# D130 — Alto que la lista de dibujo NO usa porque se lo guarda la fila de
# conmutadores de la subtarea (d). SE RESERVA AHORA Y NO CUANDO LLEGUEN, por lo
# que explica el comentario de ALTO_ROTULO_CELDA: si la banda no se reserva, las
# curvas encogen el día que los conmutadores se añadan, y todo juicio visual
# hecho entre medias habrá quedado hecho al tamaño equivocado. Esa clase de
# conclusión no se revisa: se hereda.
#
# SE USA EN UN SOLO SITIO, el espaciador que ocupa el grupo de los
# conmutadores en ui.construir_panel2. La lista de dibujo nace debajo de ese
# grupo y su borde superior ya lo tiene descontado, así que restarla otra vez
# al medir robaría la banda dos veces, y en silencio.
#
# ⚠️ EL VALOR ES SUPUESTO. Los 19 px están MEDIDOS para una fila de
# add_slider_int CON etiqueta (RESERVA_DESLIZADOR, M6 de
# experimentos/medir_44_espacio.py); una fila de casillas o botones es del
# mismo orden pero NO se ha medido.
#
# D145 — CON LOS CONMUTADORES MONTADOS LA BANDA SIGUE MIDIENDO ESTO: el
# espaciador de alineación conserva este alto y los botones no lo pasan
# (ALTO_BOTON_CONMUTADOR_PANEL2). Si cambiara, la gráfica se desplazaría sin
# ningún aviso.
RESERVA_CONMUTADORES_PANEL2 = 19

# D145 — los dos conmutadores de Panel 2, alineados a la derecha como en
# TalleRNA: el de escala a la izquierda y el de magnitud a la derecha, para que
# ocultar el de escala en modo accuracy (D144) no mueva el otro. Cada botón
# lleva la etiqueta del modo ACTUAL. El alto no pasa de la reserva de la banda,
# y el ancho y la separación entran en la cuenta del espaciador que los alinea.
# El ancho es provisional: da para tres caracteres y el relleno del botón.
ANCHO_BOTON_CONMUTADOR_PANEL2  = 40
ALTO_BOTON_CONMUTADOR_PANEL2   = 19
SEPARACION_CONMUTADORES_PANEL2 = 6
ETIQUETA_MODO_PERDIDA   = "J"      # D145 — solo ASCII (I17)
ETIQUETA_MODO_ACCURACY  = "Acc"
ETIQUETA_ESCALA_LINEAL  = "Lin"
ETIQUETA_ESCALA_LOG     = "Log"

# D144 — piso del modo logarítmico: se dibuja log10(max(v, piso)), así que un
# valor cero o menor no revienta el logaritmo. Es el de §8.1 de la
# especificación y el de TalleRNA.
PISO_ESCALA_LOG_PANEL2 = 1e-8

# D143 — decimales de las etiquetas del eje en modo accuracy, en porcentaje:
# los que pida el paso entre marcas, entre un mínimo de 1 —"84.0%"— y un máximo
# de 2, que acota el ancho de la etiqueta (ver MARGEN_IZQ_PANEL2). Por debajo
# de un paso de 0.01 puntos las etiquetas pueden repetirse, y se acepta.
DECIMALES_MIN_PORCENTAJE = 1
DECIMALES_MAX_PORCENTAJE = 2

# Rejilla, aire y marcas. Las cinco primeras y la separación salen de TalleRNA;
# el 1.05 lo piden §8.2 de la especificación y §5.1 del plan.
DIVISIONES_REJILLA_PANEL2 = 5      # tramos del eje vertical, 6 marcas
FACTOR_AIRE_EJE_X_PANEL2  = 1.08   # D126 — aire a la derecha de la última época
MIN_RANGO_EPOCAS_PANEL2   = 10     # D126 — suelo del eje horizontal, en épocas
# Aire sobre log(K). D125 lo hizo techo FIJO del eje; desde D131 es solo el
# techo de RESPALDO, el de cuando no hay ningún valor que mirar (ver
# visual.techo_perdida). No se borra: cambia de papel.
FACTOR_TECHO_EJE_Y_PANEL2 = 1.05
# D131 — el eje vertical sigue a las curvas: el margen que se añade por arriba
# y por abajo, en fracción del recorrido, y el margen fijo que se usa cuando el
# recorrido es cero. Los dos salen de TalleRNA (_calcularRangoY de panel2.js).
MARGEN_RANGO_Y_PANEL2  = 0.05
MARGEN_MINIMO_Y_PANEL2 = 0.01
MARCAS_OBJETIVO_EJE_X     = 6      # cuántas marcas busca el paso redondeado
DECIMALES_ETIQUETA_Y      = 3      # MÍNIMO de decimales de una etiqueta
# MÁXIMO desde D131: acota el ancho de la etiqueta, y con él MARGEN_IZQ_PANEL2.
# Ver visual.etiqueta_eje_y, que declara el límite que esto deja.
DECIMALES_MAX_ETIQUETA_Y  = 5
SEPARACION_ETIQUETA_EJE   = 3      # px entre una etiqueta y su eje

# Grosores y opacidades de las curvas. Salen de §8.1 de la especificación
# —100 %, 80 % y 50 % de 255—, NO de TalleRNA, que reparte cuatro estados y
# pone el resto al 24 %.
GROSOR_CURVA_PANEL2       = 1.5
GROSOR_CURVA_SELECCIONADA = 2.5
ALFA_CURVA_SELECCIONADA   = 255
ALFA_CURVA_HOVER          = 204
ALFA_CURVA_RESTO          = 128

# Radio del punto que se dibuja cuando un modelo tiene UNA sola época: una
# polilínea de un punto no dibuja nada, y sin él el panel se quedaría vacío
# durante toda la primera época y se leería como que está roto.
RADIO_PUNTO_CURVA_PANEL2 = 2

# D147 — distancia máxima, en píxeles, entre el ratón y una curva de Panel 2
# para que cuente como encima de ella: para el resaltado cruzado (D146) y para
# el clic que selecciona (D148). Se mide al segmento más cercano de la
# polilínea, no a sus vértices. Provisional: decide la pantalla.
TOLERANCIA_HOVER_PANEL2 = 5

# D138 — Grosores y opacidades de la curva de TEST, de §8.1 de la
# especificación, por estado: seleccionada al 100 % y 1.5 px; bajo el ratón,
# 204, el mismo 80 % que su curva de train; el resto al 20 % y 1 px. La línea
# genérica "opacidad 40 %" de §8.1 no la usa ningún estado. PROVISIONAL hasta
# verla en pantalla.
ALFA_TEST_SELECCIONADA   = 255
ALFA_TEST_HOVER          = 204
ALFA_TEST_RESTO          = 51
GROSOR_TEST              = 1.0
GROSOR_TEST_SELECCIONADA = 1.5
# D138 — la curva de test va PUNTEADA, como en TalleRNA: guiones de 3 px y
# huecos de 3 px. Dear PyGui 2.3.1 no tiene líneas punteadas, así que la
# trocea visual.trocear_en_guiones y cada guion es un draw_line.
LARGO_GUION_TEST = 3
HUECO_GUION_TEST = 3

# Colores. Los ejes y el texto REUSAN el tema y no llevan constante nueva: ejes
# con COLOR_BORDE y etiquetas con COLOR_ATENUADO. Los dos nuevos conservan la
# relación que establece TalleRNA —rejilla más clara que los ejes, área de
# dibujo más clara que el panel— dentro de la familia del tema.
#
# ⚠️ LOS DOS SON CROMO DE LA INTERFAZ, no vocabulario de estado ni identidad de
# modelo. Comprobado por máquina contra los 68 colores RGBA de este archivo,
# constantes y elementos de las paletas: NINGUNO de los dos coincide
# EXACTAMENTE con ninguno. Coincidencia exacta y no cercanía, porque es lo único
# comprobable por máquina —el mismo criterio que D85 y D92—.
COLOR_REJILLA_PANEL2 = (225, 230, 235, 255)
COLOR_FONDO_GRAFICA  = (250, 252, 254, 255)

# D140 — la línea vertical de la época inspeccionada (§4.5 de la
# especificación), 1 px. Más oscura que la rejilla para que no se confunda con
# ella, y aun así cromo de la interfaz. PROVISIONAL: la especificación no fija
# su aspecto y TalleRNA no tiene esta línea.
COLOR_LINEA_EPOCA_PANEL2 = (160, 165, 170, 255)

# D142 — J* NO ES ROJA, contra el #cc0000 de §8.1. El rojo es el color de la
# divergencia en la barra de estado de Panel 1, y un color en dos papeles
# enseña algo falso (D85). Va en gris, como en TalleRNA; su rótulo usa
# COLOR_ATENUADO. Decidido por Miguel.
COLOR_J_ESTRELLA = (110, 110, 110, 255)
# D141 — J* va punteada como en TalleRNA, con guiones y huecos de 4 px, y la
# trocea visual.trocear_en_guiones como a las curvas de test (D138).
LARGO_GUION_J_ESTRELLA = 4
HUECO_GUION_J_ESTRELLA = 4

# Texto que se ve, y por eso vive aquí. Solo ASCII (I17).
TEXTO_PANEL2_SIN_DATOS = "Sin datos"
TEXTO_J_ESTRELLA = "J*"           # D141 — rótulo de la línea J*


# ── §11.1 Kernel — color por tamaño ─────────────────────────────────────────
# D164 — EL 1×1 VA EN EL GRIS DE LOS CASOS MÍNIMOS, el mismo valor exacto que
# COLOR_PROF_A0 y COLOR_VAR_V0. No es reutilizar un color por falta de sitio:
# es que los tres dicen lo mismo, "el caso mínimo de este módulo", y dos
# módulos nunca están en pantalla a la vez. El 1×1 no mira píxeles vecinos —el
# dato crudo mezclado por canal, con la información espacial entrando solo por
# el pooling y la cabeza FC—, igual que A0 es la red de un bloque sin capa
# oculta y V0 la base sin ninguna palanca.
#
# ⚠️ EL GRIS NO ES EL COLOR DE LA BASE DEL MÓDULO, y conviene no confundirlos:
# la Base es el 3×3 —`kernel_base` en los cuatro conjuntos de datos— y conserva
# su azul, igual que A3 conserva el suyo en Profundidad. El gris marca el
# extremo pobre de la comparación, no el punto de partida.
COLOR_KERNEL_1X1 = (136, 135, 128, 255)  # #888780 (= PROF_A0, = VAR_V0)
COLOR_KERNEL_3X3 = (55,  138, 221, 255)  # #378ADD
COLOR_KERNEL_5X5 = (232, 131, 42,  255)  # #E8832A
COLOR_KERNEL_5X7 = (123, 94,  167, 255)  # #7B5EA7

PALETA_KERNEL    = [COLOR_KERNEL_1X1, COLOR_KERNEL_3X3, COLOR_KERNEL_5X5,
                     COLOR_KERNEL_5X7]
ETIQUETAS_KERNEL = ["1×1", "3×3", "5×5", "5×7"]

# ── §11.2 Filtros — gradiente azul_claro → verde_oscuro ─────────────────────
COLOR_FILTROS_X05 = (181, 212, 244, 255)  # #B5D4F4
COLOR_FILTROS_X1  = (133, 183, 235, 255)  # #85B7EB
COLOR_FILTROS_X2  = (55,  138, 221, 255)  # #378ADD
COLOR_FILTROS_X4  = (59,  109, 17,  255)  # #3B6D11

PALETA_FILTROS    = [COLOR_FILTROS_X05, COLOR_FILTROS_X1,
                      COLOR_FILTROS_X2, COLOR_FILTROS_X4]
ETIQUETAS_FILTROS = ["×0.5\n(4/8)", "×1\n(8/16)", "×2\n(16/32)", "×4\n(32/64)"]

# ── §11.3 Profundidad — color por complejidad creciente ─────────────────────
COLOR_PROF_A0 = (136, 135, 128, 255)  # #888780
COLOR_PROF_A1 = (181, 212, 244, 255)  # #B5D4F4
COLOR_PROF_A2 = (133, 183, 235, 255)  # #85B7EB
COLOR_PROF_A3 = (55,  138, 221, 255)  # #378ADD (= base)
COLOR_PROF_A4 = (151, 196, 89,  255)  # #97C459
COLOR_PROF_A5 = (59,  109, 17,  255)  # #3B6D11

PALETA_PROF    = [COLOR_PROF_A0, COLOR_PROF_A1, COLOR_PROF_A2,
                   COLOR_PROF_A3, COLOR_PROF_A4, COLOR_PROF_A5]
ETIQUETAS_PROF = ["A0", "A1", "A2", "A3", "A4", "A5"]

# ── §11.4 Pooling — color por tipo ──────────────────────────────────────────
COLOR_POOL_MAX  = (24,  95,  165, 255)  # #185FA5
COLOR_POOL_AVG  = (216, 90,  48,  255)  # #D85A30
# D85 — venía del verde #1D9E75, que es COLOR_CONVERGIDO, y tuvo que ceder.
# El violeta es el MISMO valor que COLOR_KERNEL_5X7 de §11.1, y reutilizar un
# color entre módulos es correcto: dos módulos nunca están en pantalla a la
# vez. Ya ocurría antes de esto — el azul #378ADD está en cuatro paletas.
COLOR_POOL_NONE = (123, 94,  167, 255)  # #7B5EA7 — violeta (= KERNEL_5X7)

PALETA_POOL    = [COLOR_POOL_MAX, COLOR_POOL_AVG, COLOR_POOL_NONE]
ETIQUETAS_POOL = ["Max 2×2", "Avg 2×2", "Sin pool"]

# ── §11.5 Variantes — color por combinación (factorial 2³) ─────────────────
COLOR_VAR_V0 = (136, 135, 128, 255)  # #888780 — base
COLOR_VAR_V1 = (55,  138, 221, 255)  # #378ADD — AE
COLOR_VAR_V2 = (232, 131, 42,  255)  # #E8832A — BN
# D85 — venía del verde #1D9E75, que es COLOR_CONVERGIDO, y tuvo que ceder.
# ⚠️ ESTA PALETA SE QUEDÓ SIN SITIO: ocho colores de identidad más cinco
# reservados para el vocabulario de estado agotan las familias disponibles, y
# el hueco que dejó el verde no tenía un relleno cómodo. La orquídea está a
# 33.8 del magenta COLOR_FALLO_MAPA, que es la MENOR HOLGURA de todo el
# reparto. La alternativa evaluada fue el marrón #6D4C41, que no cae en ninguna
# banda reservada pero queda a 25.9 del gris de V0 DENTRO de esta misma paleta,
# y esa confusión es más cara: es entre dos celdas que sí se ven a la vez. Si
# algún módulo futuro necesita nueve modelos, este reparto no da más de sí.
COLOR_VAR_V3 = (160, 81,  149, 255)  # #A05195 — orquídea  (Aug)
COLOR_VAR_V4 = (83,  74,  183, 255)  # #534AB7 — AE+BN
COLOR_VAR_V5 = (13,  126, 138, 255)  # #0D7E8A — AE+Aug
COLOR_VAR_V6 = (184, 134, 11,  255)  # #B8860B — BN+Aug
COLOR_VAR_V7 = (216, 90,  48,  255)  # #D85A30 — AE+BN+Aug

PALETA_VARIANTES    = [COLOR_VAR_V0, COLOR_VAR_V1, COLOR_VAR_V2, COLOR_VAR_V3,
                        COLOR_VAR_V4, COLOR_VAR_V5, COLOR_VAR_V6, COLOR_VAR_V7]
ETIQUETAS_VARIANTES = ["V0 base", "V1 AE", "V2 BN", "V3 Aug",
                        "V4 AE+BN", "V5 AE+Aug", "V6 BN+Aug", "V7 AE+BN+Aug"]

# ── Requisitos de arranque (D189) ───────────────────────────────────────────
# Lo que requisitos.comprobar_ventana busca antes de importar nada de la
# aplicación: sin esto no hay ventana. Son NOMBRES DE MÓDULO, los que se
# escriben en un import, y no de paquete: Pillow se importa como PIL.
VERSION_PYTHON   = (3, 11)
PAQUETES_VENTANA = ("torch", "torchvision", "numpy", "PIL", "dearpygui")
# El comando que se imprime en la consola cuando falta algo.
COMANDO_ACTUALIZAR_ENTORNO = "conda env update -n tallecnn -f environment.yml"

# ── Mensajes de consola para el usuario (D189) ──────────────────────────────
# Lo que la consola le dice a una persona cuando falta algo: español llano, sin
# rutas, sin identificadores internos y sin trazas. Las líneas de diagnóstico
# ([D171], [estado], [semilla], [cierre]) no son de aquí.
#
# VIVEN AQUÍ, CON LOS TEXTO_ DE LA INTERFAZ, Y NO EN estados.py CON LOS MSG_ DE
# LA NOTIFICACIÓN, porque requisitos.py solo puede importar config: importar
# estados construye estados.app, que llama a detectar_dispositivo e importa
# torch, justo lo que requisitos.py comprueba antes de que se importe.
TEXTO_CONSOLA_RESUMEN_DATASET = "[datos] {nombre}: {estado}"
TEXTO_CONSOLA_ESTADO_DATASET = {
    "listo":         "listo",
    "descargable":   "se descargará la primera vez que lo elijas",
    "no_disponible": "no disponible (falta {paquete})",
}
# El conjunto de arranque, si es "descargable", no espera a que lo elijan: se
# descarga al arrancar (app.arrancar). Su línea del resumen dice esto en vez
# del texto de "descargable" de arriba.
TEXTO_CONSOLA_DESCARGA_AHORA = "se descargará ahora"
TEXTO_CONSOLA_FALTA_PAQUETE_DATASET = (
    "{nombre} necesita el paquete {paquete}, que no está instalado. Para "
    "instalarlo, desde la raíz del proyecto:\n  {comando}")
TEXTO_CONSOLA_FALTA_PAQUETE_VENTANA = (
    "Falta el paquete {paquete}, sin el que el programa no puede abrirse. Para "
    "instalarlo, desde la raíz del proyecto:\n  {comando}")
TEXTO_CONSOLA_VERSION_PYTHON = (
    "El programa necesita Python {necesaria} y se está ejecutando con Python "
    "{actual}. Ejecútalo con el entorno tallecnn activado:\n"
    "  conda activate tallecnn")
TEXTO_CONSOLA_DESCARGA_FALLIDA = (
    "No se pudo descargar {nombre}. Revisa la conexión a internet y vuelve a "
    "elegirlo.\n  Detalle: {detalle}")
TEXTO_CONSOLA_GPU_NO_CALCULA = (
    "La GPU no respondió a una prueba de cálculo. El programa sigue en la CPU, "
    "con un máximo de {n} modelos.\n  Detalle: {detalle}")
TEXTO_CONSOLA_DATASET_SUSTITUIDO = (
    "{defecto} no está disponible. El programa arranca con {nombre}.")
TEXTO_CONSOLA_SIN_DATASET = (
    "{defecto} no está disponible y no hay otro conjunto de datos en el disco, "
    "así que el programa no puede arrancar.")

# ── Datasets disponibles (§ Plan) ───────────────────────────────────────────
DATASETS_DISPONIBLES = ["Fashion-MNIST", "MNIST", "EMNIST-Letters", "SVHN"]
DATASET_DEFECTO      = "Fashion-MNIST"

# D189 — los módulos que cada conjunto de datos necesita ADEMÁS de los de la
# ventana (PAQUETES_VENTANA). Hoy solo SVHN: torchvision lee sus .mat con scipy,
# que importa dentro del constructor y no al importarse, así que su falta no se
# nota hasta construir el conjunto. Los busca datos.paquete_que_falta, sin
# importarlos. Mismas claves que DATASETS_DISPONIBLES.
PAQUETES_POR_DATASET = {
    "Fashion-MNIST":  (),
    "MNIST":          (),
    "EMNIST-Letters": (),
    "SVHN":           ("scipy",),
}

# D189 — los archivos que torchvision necesita en disco para construir cada
# conjunto sin descargar nada, relativos a RUTA_DATOS. datos.en_disco mira que
# existan, sin abrirlos. Salen del código de torchvision 0.20.1: en MNIST y
# FashionMNIST, _check_exists busca en root/<clase>/raw los nombres de
# `resources` sin el .gz; en EMNIST, images_file y labels_file de su split,
# para train y para test; en SVHN, _check_integrity busca en root el
# `filename` de split_list, uno por split. Mismas claves que
# DATASETS_DISPONIBLES.
ARCHIVOS_POR_DATASET = {
    "Fashion-MNIST": (
        "FashionMNIST/raw/train-images-idx3-ubyte",
        "FashionMNIST/raw/train-labels-idx1-ubyte",
        "FashionMNIST/raw/t10k-images-idx3-ubyte",
        "FashionMNIST/raw/t10k-labels-idx1-ubyte",
    ),
    "MNIST": (
        "MNIST/raw/train-images-idx3-ubyte",
        "MNIST/raw/train-labels-idx1-ubyte",
        "MNIST/raw/t10k-images-idx3-ubyte",
        "MNIST/raw/t10k-labels-idx1-ubyte",
    ),
    "EMNIST-Letters": (
        "EMNIST/raw/emnist-letters-train-images-idx3-ubyte",
        "EMNIST/raw/emnist-letters-train-labels-idx1-ubyte",
        "EMNIST/raw/emnist-letters-test-images-idx3-ubyte",
        "EMNIST/raw/emnist-letters-test-labels-idx1-ubyte",
    ),
    "SVHN": (
        "train_32x32.mat",
        "test_32x32.mat",
    ),
}

# ── Arquitectura base por dataset (§2.2–2.3 spec) ────────────────────────────
# Parámetros de la arquitectura Base de cada dataset. Los cinco módulos del
# enjambre parten de estos valores (no de los literales de Fashion-MNIST): los
# módulos Profundidad y Filtros escalan proporcionalmente sobre `filtros_base`
# para que A3/×1 coincidan siempre con la Base del dataset activo.
ARQUITECTURA_BASE_POR_DATASET = {
    "Fashion-MNIST":  {"canales_entrada": 1, "n_clases": 10,
                       "filtros_base": (8, 16), "fc_oculta": 64,
                       "kernel_base": (3, 3)},
    "MNIST":          {"canales_entrada": 1, "n_clases": 10,
                       "filtros_base": (8, 16), "fc_oculta": 64,
                       "kernel_base": (3, 3)},
    "EMNIST-Letters": {"canales_entrada": 1, "n_clases": 26,
                       "filtros_base": (8, 16), "fc_oculta": 128,
                       "kernel_base": (3, 3)},
    "SVHN":           {"canales_entrada": 3, "n_clases": 10,
                       "filtros_base": (16, 32), "fc_oculta": 128,
                       "kernel_base": (3, 3)},
}

# ── Nombres de clase por dataset ────────────────────────────────────────────
# Mismas claves que ARQUITECTURA_BASE_POR_DATASET, y el largo de cada lista
# tiene que ser el n_clases que aquella declara. La comprobación NO vive aquí:
# está en datos.nombres_clase, que es la única puerta a esta tabla. Aquí solo
# hay valores, como dice la cabecera de este archivo.
#
# El ÍNDICE es la etiqueta, y de ahí sale todo el riesgo de esta tabla: quien
# la reordene no rompe nada visible, solo hace que el enjambre rotule mal para
# siempre. Por eso cada lista lleva encima de dónde sale su orden, y por eso
# son listas LITERALES y no comprensiones: una lista literal se compara
# carácter a carácter contra la fuente que la justifica; un range() con un
# chr() dentro hay que ejecutarlo para saber qué produjo.
NOMBRES_CLASE_POR_DATASET = {
    # Orden de la tabla de la §7.4 de TalleCNNspec.md, que es el de torchvision.
    "Fashion-MNIST": [
        "Camiseta", "Pantalón", "Jersey", "Vestido", "Abrigo",
        "Sandalia", "Camisa", "Zapatilla", "Bolso", "Botín",
    ],
    # El índice coincide con el dígito: la etiqueta de MNIST YA es el dígito.
    "MNIST": [
        "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
    ],
    # El índice 0 es la A porque datos._target_emnist resta uno a la etiqueta
    # original, que viene de 1 a 26 (1='a' … 26='z').
    "EMNIST-Letters": [
        "A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M",
        "N", "O", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z",
    ],
    # El índice 0 es el dígito cero porque torchvision sustituye la etiqueta 10
    # por 0 al cargar SVHN, y datos.py no pone ninguna transformación encima.
    "SVHN": [
        "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
    ],
}

# ── Módulo del enjambre por defecto ─────────────────────────────────────────
MODULO_DEFECTO = "kernel"

# ── §3.2 Los cinco módulos, para la fila de pestañas ────────────────────────
# DOS LISTAS PARALELAS, no un diccionario, y por la misma razón que
# PALETA_KERNEL y ETIQUETAS_KERNEL van separadas: la clave es lo que el motor
# entiende y la etiqueta es lo que el alumno lee, y son cosas distintas que
# cambian por motivos distintos.
#
# ⚠️ LAS CLAVES TIENEN QUE SER LAS DE enjambre._DESPACHO, exactamente y en su
# mismo orden. No se importan de allí porque _DESPACHO es privado y porque
# ui.py no importa enjambre —la frontera es ui → app → estados—, así que esta
# tabla es una COPIA y nada la comprueba hoy. El día que la fila de módulos
# deje de ser inerte, quien la conecte pasará estas claves a
# app.regenerar_enjambre y una clave mal escrita reventará allí con el
# ValueError que generar_enjambre ya lanza. Mientras tanto, una discrepancia
# sería MUDA: la pestaña se dibujaría igual.
MODULOS_DISPONIBLES = ("kernel", "filtros", "profundidad", "pooling",
                       "variantes")
ETIQUETAS_MODULO    = ("Kernel", "Filtros", "Profundidad", "Pooling",
                       "Variantes")

# El azul de botón del tema. Estaba incrustado en ui.construir_tema_global y
# sube aquí porque ahora lo usan DOS sitios: ese tema y el botón del módulo
# activo, que necesita recuperar el aspecto normal por encima del tema de
# estado deshabilitado (D99). Duplicar el literal haría que retocar el tema
# dejara el módulo activo de otro color sin que nadie lo notase.
#
# ⚠️ NO ES COLOR_KERNEL_3X3 aunque compartan el tono. Aquel es IDENTIDAD del
# modelo de kernel 3×3 en el enjambre; éste es cromo de la interfaz. Que hoy
# coincidan es herencia del tema de la suite, no una relación que haya que
# conservar: si uno cambia, el otro no tiene por qué seguirlo.
COLOR_BOTON = (55, 138, 221, 200)

# ── §9.3 Aspecto de un control deshabilitado (D98) ──────────────────────────
# ⚠️ LOS TIPOS DE WIDGET QUE RECIBEN EL TEMA DESHABILITADO, Y VIVEN AQUÍ EN UNA
# SOLA LISTA PORQUE EL PRECIO DE OLVIDAR UNO ES MUDO. Añadir a la interfaz un
# widget de un tipo que NO esté en esta lista hace que ese widget **nazca con
# aspecto normal aunque esté deshabilitado**: no hay error, no hay aviso, y lo
# único que se ve es un control apagado que parece pulsable. Ése es el precio de
# esta solución, y por eso la lista está en un sitio y no repartida por ui.py.
#
# POR QUÉ HAY LISTA Y NO UN COMODÍN. El componente de tema declarado con
# `dpg.mvAll` y `enabled_state=False` **NO se aplica**: medido leyendo el color
# real de los píxeles de la ventana, un botón deshabilitado salía pintado con el
# componente HABILITADO. El mismo `enabled_state=False` declarado sobre un TIPO
# CONCRETO sí funciona — también medido, en el tema propio del botón de módulo
# activo. El fallo está acotado a esa combinación, no al mecanismo.
#
# ⚠️ ESTO NO EXPLICA POR QUÉ EL COMODÍN NO DISCRIMINA, y conviene decirlo en vez
# de dejarlo insinuado: la solución se apoya en lo que la medición demostró que
# funciona, no en entender el fallo. Si algún día alguien lee la fuente del
# paquete instalado y encuentra la causa, **el comodín vuelve y esta lista se
# borra**.
#
# SON NOMBRES Y NO LAS CONSTANTES, por la misma razón que LUT_CAM guarda el
# nombre de la tabla de color y no la tabla: config.py no importa dearpygui y no
# debe. Si lo hiciera, importar `visual` o `estados` —que sí importan config—
# arrastraría Dear PyGui detrás, y la frontera que permite ejercerlos desde una
# consola sin abrir ventana se rompería sin que nadie lo notase. Los resuelve
# ui.construir_tema_global con getattr, y un nombre inventado lanza allí.
#
# LA LISTA SALE DE RECORRER LOS add_* DE ui.py, no de la documentación de Dear
# PyGui: son los cuatro tipos que la interfaz usa HOY y que pueden estar
# deshabilitados. Los demás que aparecen —espaciadores, separadores, listas de
# dibujo, imágenes, texturas y manejadores— no tienen aspecto deshabilitado que
# pintar. En cuanto §9.2 traiga casillas o botones de radio, hay que añadirlos.
#
# ⚠️ mvCheckbox ENTRÓ CON LA SEGUNDA TANDA DEL ARMAZÓN, porque las casillas de
# §9.2 son de ese tipo. Sin esta entrada nacían con aspecto normal aunque
# estuvieran deshabilitadas, que es exactamente el fallo mudo de arriba.
#
# ⚠️ mvText ESTÁ EN LA LISTA Y NO LE LLEGA NUNCA: `add_text` NO acepta
# `enabled` en su firma en la versión instalada, así que un texto no puede
# estar deshabilitado y el componente de este tipo no se aplica a ninguno. Se
# deja porque no estorba y porque quitarlo sin comprobar si `configure_item`
# acepta `enabled` sobre un texto sería suponer en vez de mirar. Los textos que
# acompañan a controles inertes se atenúan con color puesto a mano, y eso está
# escrito donde se hace.
TIPOS_DESHABILITABLES = ("mvButton", "mvCombo", "mvSliderInt", "mvText",
                         "mvCheckbox")

# ── §9.1 Panel 3 — casilla de curvas de test ────────────────────────────────
# Etiqueta de la casilla que conmuta las curvas de test de Panel 2. Aquí y no
# incrustada en ui.py porque es texto que se ve. Desde D137 la casilla funciona
# y nace MARCADA, como la dibuja §9.1; hasta entonces estuvo inerte (D94) y
# desmarcada (D96), porque Panel 2 no dibujaba ninguna curva.
ETIQUETA_MOSTRAR_TEST = "Mostrar curvas de test"

# ── §9.2 Controles por módulo, segunda tanda del armazón ────────────────────
# ⚠️ LAS DOS TABLAS DE ABAJO SON COPIAS de reglas que viven en enjambre.py, y
# NADA COMPRUEBA QUE COINCIDAN. No se importan de allí porque ui.py no importa
# enjambre —la frontera es ui → app → estados— y porque las funciones que las
# contienen son privadas. Es la misma clase de copia que MODULOS_DISPONIBLES.
# Si enjambre._enjambre_filtros o enjambre._enjambre_profundidad cambian, estas
# tablas siguen describiendo los modelos anteriores, y Panel 3 anunciaría
# arquitecturas que ya no se construyen — sin error y sin aviso.

# Copia de los multiplicadores de enjambre._enjambre_filtros. Las etiquetas de
# las casillas se componen con ellos sobre `filtros_base` del conjunto de datos
# cargado, y NO se leen de ETIQUETAS_FILTROS: aquella lista lleva los números
# de la Base de un canal escritos a mano, y con SVHN cargado (Base 16/32)
# mentiría. Componerlos es lo que pide D96 —los controles inertes reflejan el
# estado real—.
MULTIPLICADORES_FILTROS = (0.5, 1, 2, 4)

# Copia de la tabla de variantes de enjambre._enjambre_profundidad, en el mismo
# orden A0 → A5. Cada fila es (índices de filtro, pooling tras cada bloque,
# ¿lleva capa oculta?). Los índices apuntan a (f1, f2, f3), con f1 y f2 tomados
# de `filtros_base` del conjunto cargado y f3 = 2·f2, que es la otra regla que
# esta tabla copia de enjambre.py.
VARIANTES_PROFUNDIDAD = (
    ((0,),      (False,),            False),  # A0
    ((0,),      (True,),             False),  # A1
    ((0, 1),    (True, True),        False),  # A2
    ((0, 1),    (True, True),        True),   # A3 (= la Base)
    ((0, 1, 2), (True, True, False), False),  # A4
    ((0, 1, 2), (True, True, False), True),   # A5
)

# Las tres palancas de Variantes, con su descripción, tal como las pide §9.2.
# Dear PyGui no tiene widget de interruptor, así que son casillas.
#
# ⚠️ LA DESCRIPCIÓN DE Aug NO ES LA DE LA ESPECIFICACIÓN. §9.2 escribe
# "rotación ±15°, traslación ≤10%". El signo "≤" es un operador matemático, del
# mismo tipo de bloque que la raya larga de I17, y la fuente incrustada no lo
# cubre; "±" y "°" están en Latin-1 pero NUNCA SE HAN VISTO EN PANTALLA en este
# proyecto, y la regla escrita junto a FLECHA_NOTACION es que lo que no se ha
# visto se comprueba antes de ponerlo. Se escribe con palabras.
# La flecha de la de BN es FLECHA_NOTACION, por la misma razón.
PALANCAS_VARIANTES = (
    ("AE",  "Autoencoder multitarea (reconstrucción + clasificación)"),
    ("BN",  "Batch Normalization (Conv {f} BN {f} ReLU)"),
    ("Aug", "Data Augmentation (rotación de hasta 15 grados, "
            "traslación de hasta un 10 %)"),
)

# Textos visibles de los recuentos. Aquí y no incrustados en ui.py porque son
# texto que se ve. {n} es el número de modelos; {total} el máximo posible.
TEXTO_RECUENTO_ACTIVOS       = "{n} modelos activos"
TEXTO_RECUENTO_SELECCIONADOS = "{n} modelos seleccionados"
TEXTO_RECUENTO_VARIANTES     = "{n} modelos activos (de {total} posibles)"

# Color de fondo del botón del MÓDULO ACTIVO (§3.2). Azul pizarra oscuro, con
# el texto en COLOR_FONDO encima.
#
# ⚠️ NO PUEDE SER COLOR_BOTON, que es lo que había y por lo que el módulo activo
# no se distinguía: ése es el color con el que se dibuja CUALQUIER botón normal,
# así que el resaltado dependía por completo de que los otros cuatro bajaran de
# tono, y mientras el tema deshabilitado no llegaba, los cinco salían idénticos.
# Con un color propio, el activo destaca por sí mismo aunque el resto falle.
#
# ⚠️ MISMA REGLA DE EXCLUSIVIDAD QUE D85, la del vocabulario de estado: no
# repite ninguno de los cinco colores de estado, ninguno de los de las cinco
# paletas de identidad de módulo, ni el hueco de la galería (D92), ni el botón
# normal. Comprobado contra la lista entera. El más cercano es COLOR_TEXTO, a 59
# de distancia euclídea en RGB, y ése nunca es un relleno; de colores que sí se
# usan como relleno, los más cercanos son el azul de Pooling "Max 2×2" a 67 y el
# teal de la variante V5 a 69.
COLOR_MODULO_ACTIVO = (45, 74, 105, 255)

# Fondo de marco y de botón de cualquier control que esté deshabilitado. El
# texto de esos controles usa COLOR_ATENUADO, que ya existía en el tema y hasta
# ahora no estaba atado a nada.
#
# Gris muy claro y plano, a medio camino entre el fondo del panel y el fondo de
# marco normal: un control apagado tiene que leerse como parte del fondo, no
# como un control esperando un clic.
COLOR_DESHABILITADO_FONDO = (228, 232, 236, 255)

# ── §3.1 Barra global — reparto entrenamiento / prueba ──────────────────────
# ⚠️ LAS CUATRO ESTÁN SIN USO, Y SE QUEDAN A PROPÓSITO. El rango y el paso salen
# de la tabla de §3.1 de la especificación, y el deslizador que los consumía se
# retiró en D100. NO están descartadas: lo que sigue abierto es qué significa
# mover ese reparto —rehacer la división de los conjuntos, o mover el recorte
# de N_TRAIN_DEFECTO—, y esa decisión no se tomó. Borrarlas obligaría a volver
# a buscar en la especificación de dónde salían 70, 90 y 5.
#
# POR QUÉ SE RETIRÓ EL DESLIZADOR, y esto es lo que impide que alguien lo
# restaure: el reparto que mostraba NO EXISTE en el programa. N_TRAIN_DEFECTO
# recorta el entrenamiento a 10000 y N_TEST_DEFECTO es None porque el conjunto
# de prueba NO SE RECORTA NUNCA —decisión firme, escrita unas líneas más
# abajo—. Con eso, el reparto REAL, medido sobre los conjuntos que torchvision
# descarga:
#
#     Fashion-MNIST  10000 / 10000  → 50.0 %
#     MNIST          10000 / 10000  → 50.0 %
#     EMNIST-Letters 10000 / 20800  → 32.5 %
#     SVHN           10000 / 26032  → 27.8 %
#
# NINGUNO DE LOS CUATRO CABE ENTRE 70 Y 90. No es que 80 fuera un mal valor por
# defecto: es que la verdad no era representable en ese control. Un armazón
# puede estar apagado; no puede afirmar algo falso.
#
# ⚠️ EL PASO DE 5 NUNCA LLEGÓ A APLICARSE. add_slider_int no tiene parámetro de
# paso: se consigue redondeando en el callback, y aquel control no tenía
# callback porque estaba inerte. Queda como deuda del día que se decida.
SPLIT_TRAIN_MIN     = 70
SPLIT_TRAIN_MAX     = 90
SPLIT_TRAIN_PASO    = 5
SPLIT_TRAIN_DEFECTO = 80

# El nombre del optimizador, para la notación compacta de la barra global.
# ⚠️ ES UNA COPIA: el optimizador de verdad lo instancia enjambre._crear_modelo
# con optim.Adam y los hiperparámetros fijos LR, BETAS, EPS y WEIGHT_DECAY de
# ese archivo. Si allí cambia, aquí hay que cambiarlo a mano — nada lo
# comprueba, y la barra seguiría anunciando el optimizador anterior.
OPTIMIZADOR_NOMBRE = "Adam"

# ⚠️ LA FLECHA DE LA NOTACIÓN DE §3.1 NO ES LA DE LA ESPECIFICACIÓN, y es
# deliberado. La spec escribe Conv(8)→Pool→… con la flecha U+2192, y la fuente
# incrustada de Dear PyGui no la cubre: saldría como '?' en pantalla, que es
# exactamente I17 —la raya larga U+2014— otra vez. Se sustituye por '->' en
# ASCII. En todo el proyecto esa flecha aparece solo en comentarios y en salida
# de consola, nunca en una cadena que llegue a dpg.
#
# ⚠️ EL MOTIVO NO ES "no está en Latin-1", y este comentario lo dijo mal hasta
# que se corrigió. Lo que la fuente no cubre es la PUNTUACIÓN GENERAL y los
# bloques de símbolos —la raya larga y la flecha caen ahí—, mientras que los
# ACENTOS y la equis multiplicativa SÍ se dibujan, y eso está confirmado en
# pantalla desde §4.3.c. La distinción importa porque el motivo equivocado
# lleva a la regla equivocada: no es "cualquier carácter de Latin-1 es seguro",
# es "cualquier carácter que no se haya visto en pantalla hay que comprobarlo".
# El punto medio U+00B7 está confirmado y es el separador que usa el proyecto.
FLECHA_NOTACION = "->"

# ── Dispositivo de cómputo ───────────────────────────────────────────────────
DISPOSITIVOS_DISPONIBLES = ["CPU", "CUDA (auto)"]
DISPOSITIVO_DEFECTO       = "CUDA (auto)"

# Lo que se lee en pantalla para cada valor de estados.app.dispositivo. Las
# claves son las de torch, que es lo que devuelve detectar_dispositivo.
#
# ⚠️ NO ES DISPOSITIVOS_DISPONIBLES. Aquella lista es la de un selector futuro,
# y "CUDA (auto)" es una PREFERENCIA —usar la GPU si la hay—; esta tabla nombra
# el dispositivo que se DETECTÓ y con el que de verdad se está corriendo.
ETIQUETAS_DISPOSITIVO = {"cpu": "CPU", "cuda": "GPU"}

# D103 — segmento final de la barra global, con el formato de §3.1:
# "GPU (cap: 8)". {disp} sale de ETIQUETAS_DISPOSITIVO y {cap} es el recorte de
# max_modelos_enjambre. Lo compone ui.notacion_arquitectura.
TEXTO_DISPOSITIVO_BARRA = "{disp} (cap: {cap})"

# D104 — nota que sigue al recuento de Variantes cuando el recorte deja
# combinaciones sin entrenar: "en CPU solo se entrenan V0-V3". {ultima} es el
# índice de la última variante que sí se entrena, y se compone con el recorte
# en vez de escribirse a mano porque la Etapa 6 contempla bajarlo a 2.
# ⚠️ EL GUION ES EL ASCII. Una raya corta o larga sale como '?' en pantalla,
# porque la fuente incrustada no cubre la puntuación general (I17).
TEXTO_NOTA_VARIANTES = "en {disp} solo se entrenan V0-V{ultima}"

# ── Enjambre: tamaño según hardware ─────────────────────────────────────────
MAX_MODELOS_CPU = 4
MAX_MODELOS_GPU = 8

# Margen para que el hilo de entrenamiento vea evento_parada y salga del
# batch en curso. D19 midió ~112 ms en CPU: 2.0 s es holgura, no expectativa.
TIMEOUT_JOIN_HILO_S = 2.0

# Constante PROPIA del hilo visual, y no una reutilización de la de arriba:
# los perfiles de coste no se parecen. El hilo visual solo puede estar dentro
# de calcular_paquete —el Event corta entre el drenaje y el cálculo—, y su
# muerte se midió en 0.09 ms (H2) y la píldora en 0.062 ms (H4). El de
# entrenamiento, en cambio, puede estar desmontando cuatro workers del
# DataLoader (I12), que es un orden de magnitud distinto. 0.5 s son ~5000
# veces lo medido: holgura, no expectativa.
TIMEOUT_JOIN_VISUAL_S = 0.5


def detectar_dispositivo():
    """Detecta si CUDA está disponible. Import de torch diferido para que
    config.py no dependa de PyTorch en módulos que solo necesitan colores
    o layout (por ejemplo los experimentos de sandbox)."""
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def max_modelos_enjambre(dispositivo: str = None) -> int:
    """Tamaño máximo del enjambre según el dispositivo activo. Si no se
    especifica, detecta automáticamente."""
    if dispositivo is None:
        dispositivo = detectar_dispositivo()
    return MAX_MODELOS_GPU if dispositivo == "cuda" else MAX_MODELOS_CPU

# ── Entrenamiento ───────────────────────────────────────────────────────────
BATCH_SIZE_DEFECTO = 64
# RATIFICADO como decisión de operación de cierre de Milestone 3: ×1.30 en
# CPU con batch=256 no compensa −2.1 pp de accuracy, y a 256 con
# n_train=10000 quedan solo 39 batches/época — la Fase 5 midió que pocos
# batches por época es lo que sube J0, justo donde vive el criterio de
# divergencia absoluto.
LAMBDA_AE          = 0.5    # peso de L_rec en L_total = L_clf + λ·L_rec
SNAPSHOT_CADA_N    = 1      # guardar state_dict cada N épocas (rango §3.6: 1–10)
# D22: snapshot en TODAS las épocas (incluida la 0). Con purga posterior a
# epoca_final, peor caso 8 modelos × 31 snapshots (0..30) × 1.03 MB ≈ 255 MB —
# holgado en la 3060 de 12 GB; a vigilar en el Victus (16 GB de RAM).

# RATIFICADO como decisión de operación de cierre de Milestone 3: la
# convergencia necesita ≥10 épocas por construcción y el Test 1b (§3.4)
# mostró una curva realista convergiendo en t=15; 30 deja margen. El default
# REAL anterior era 200 (no 50): la reducción efectiva es ×6.67 y el peor
# caso de la app baja de ~191 a ~28.6 min en CPU (EMNIST/filtros, con
# workers y n_train=10000). Contra la base de proyección del benchmark de
# §3.5 (50 épocas): Fashion-MNIST 23.6→14.2 min, EMNIST 47.7→28.6 min.
MAX_EPOCAS_DEFECTO = 30

# D149 — el rango y el paso del deslizador de épocas máximas de Panel 3 (§5.3
# del plan: de 10 a 100, de 5 en 5). El rango anterior, de 10 a 1000, nunca se
# decidió: con el deslizador de 220 px daba unas 4.5 épocas por píxel, y no se
# podía acertar un valor redondo. Dear PyGui no admite paso en add_slider_int,
# así que el paso se aplica REDONDEANDO AL SOLTAR, en app.fijar_epocas_max.
EPOCAS_MAX_MIN  = 10
EPOCAS_MAX_TOPE = 100
EPOCAS_MAX_PASO = 5

# D152-D154 — la estimación de tiempo restante de Panel 3 (§5.3 del plan). Se
# promedian las últimas VENTANA_TIEMPO_RESTANTE épocas de cada modelo, como
# pide la fórmula de §5.3. El texto dice "<=" porque la estimación es una COTA
# SUPERIOR (D152): un modelo que converge antes de las épocas máximas se para.
# ⚠️ LOS DOS TEXTOS SON ASCII: la fuente incrustada no dibuja "≤" ni la raya
# larga "—" (I17, y el comentario de PALANCAS_VARIANTES), y saldrían como '?'.
# El guion del texto sin datos es el ASCII por la misma razón.
VENTANA_TIEMPO_RESTANTE = 3        # épocas
TEXTO_TIEMPO_RESTANTE = "Restante: <= {}"
TEXTO_TIEMPO_RESTANTE_SIN_DATOS = "Restante: -"

# D155-D157 — las miniaturas de modelo de §9.1, dentro de los controles de
# módulo de Panel 3: un cuadrado del color del modelo y su accuracy de test.
# El cuadrado es un rectángulo relleno en una lista de dibujo, no un carácter
# (I17). El lienzo mide lo que una línea de texto, para que el cuadrado quede
# centrado en ella sin hacer crecer la fila: Profundidad solo tiene 29 px de
# holgura en la ventana mínima (D106). Tamaños provisionales.
LADO_MINIATURA_MODELO = 10         # px del cuadrado
ALTO_LIENZO_MINIATURA = 13         # px, el alto de una línea de texto
# En las filas de Kernel, Filtros, Profundidad y Pooling el cuadrado salía más
# alto que el texto de su fila; se baja este número de px sobre el centrado en
# el lienzo. Provisional: decide la pantalla. Variantes no lo usa.
DESPLAZAMIENTO_Y_MINIATURA = 2     # px hacia abajo
# Espaciador entre la etiqueta de la casilla y el cuadrado, y entre el cuadrado
# y la accuracy, en esas mismas filas. Se suma a la separación por defecto que
# el grupo horizontal ya pone entre cada par de elementos.
SEPARACION_MINIATURA_MODELO = 4    # px
# La accuracy ocupa siempre este número de caracteres, rellenada con espacios,
# para que la notación de Profundidad no se mueva cuando "-" pasa a "84.3%".
# "100.0%" son 6. Supone una fuente de ancho fijo, como ANCHO_CHAR_ROTULO.
ANCHO_TEXTO_ACCURACY = 6           # caracteres
TEXTO_ACCURACY_SIN_DATOS = "-"     # D156 — época 0; ASCII por I17
# D155 — Variantes: ocho huecos en dos filas de cuatro, debajo del recuento.
COLUMNAS_MINIATURAS_VARIANTES = 4
SEPARACION_HUECOS_VARIANTES = 16   # px entre dos huecos de la misma fila

# ── §10.1 Panel 4 — las cuatro tarjetas de métricas base ────────────────────
# D165 y D166 — las tarjetas resumen CÓMO LE FUE AL FINAL a cada modelo, y su
# población son SOLO los convergidos. Aquí solo viven los tamaños, los colores
# y los textos; quién entra en el promedio lo deciden visual.modelos_convergidos
# y visual.estadisticas_panel4, y el formato lo compone ui.sincronizar_panel4.
#
# Las cuatro tarjetas, en el orden en que §10.1 las dibuja: arriba
# "convergidos" y "acc_test final", abajo "épocas mediana" y "J_test final".
# La clave es la mitad del tag de sus dos textos (txt_p4_<clave>_valor y
# txt_p4_<clave>_nota); el rótulo es lo que se lee en pantalla.
TARJETAS_PANEL4 = (
    ("convergidos", "convergidos"),
    ("acc",         "acc_test final"),
    ("epocas",      "épocas mediana"),
    ("jtest",       "J_test final"),
)
COLUMNAS_TARJETAS_PANEL4 = 2       # cuadrícula 2x2, como dibuja §10.1

# Tamaños PROVISIONALES: los decide la pantalla. El ancho está elegido contra
# la VENTANA MÍNIMA de 1100x720, donde Panel 4 mide 440 px de ancho
# (ANCHO_MIN x PROP_HORIZONTAL deja 440 a la columna derecha): con el margen
# izquierdo, dos tarjetas y su separación son 16+190+8+190 = 404, y sobran 36.
# El alto es el de tres líneas de texto más el relleno de la tarjeta.
ANCHO_TARJETA_PANEL4      = 190    # px
ALTO_TARJETA_PANEL4       = 58     # px
SEPARACION_TARJETAS_PANEL4 = 8     # px entre las dos columnas y las dos filas
MARGEN_IZQ_TARJETAS_PANEL4 = 16    # px, el mismo sangrado que usa Panel 3
# Relleno interior de la tarjeta, por tema (mvStyleVar_WindowPadding). El de
# Dear PyGui por defecto son 8x8 px, y con él las tres líneas no caben en
# ALTO_TARJETA_PANEL4 sin subir el alto y quedarse sin sitio para la zona de
# notificación de §9.4, que va debajo.
RELLENO_X_TARJETA_PANEL4 = 6       # px
RELLENO_Y_TARJETA_PANEL4 = 3       # px

# Colores. NINGUNO ES NUEVO, y es deliberado: los cuatro salen del tema o de
# Panel 2, así que no hay que auditarlos contra el vocabulario de estado (D85)
# ni contra las paletas de identidad de §11. El fondo reusa el del área de
# dibujo de Panel 2, que ya establece la relación "lo que lleva datos es más
# claro que el panel"; el borde, el de los paneles.
#
# ⚠️ NO SE PARTE DE LA PALETA DE LAS NOTIFICACIONES aunque las tarjetas vivan
# en el mismo panel. Ese amarillo es el de un AVISO que dura cuatro segundos y
# se va (§9.4); una tarjeta que está siempre puesta y solo informa no puede
# llevar el color de algo que reclama atención. Provisional: lo decide la
# pantalla.
COLOR_TARJETA_FONDO_PANEL4  = COLOR_FONDO_GRAFICA
COLOR_TARJETA_BORDE_PANEL4  = COLOR_BORDE
COLOR_TARJETA_ROTULO_PANEL4 = COLOR_ATENUADO   # la primera línea, el nombre
COLOR_TARJETA_VALOR_PANEL4  = COLOR_TEXTO      # la segunda, el número
COLOR_TARJETA_NOTA_PANEL4   = COLOR_ATENUADO   # la tercera, sigma o rango

# Textos visibles, aquí y no incrustados en ui.py por la misma razón que
# TEXTO_RECUENTO_ACTIVOS. El número sin dato es TEXTO_ROTULO_ESPERANDO, el
# mismo "esperando" del rótulo de Panel 1: es la misma idea y no lleva texto
# propio.
#
# ⚠️ SON ASCII, Y ESO SE APARTA DEL DIBUJO DE §10.1 en dos sitios. §10.1
# escribe "σ = 2.1%" con la sigma griega (U+03C3) y "rango: 18–31" con la raya
# corta (U+2013). La raya corta es del MISMO BLOQUE Unicode que la raya larga
# que I17 destapó y D77 cerró —la fuente incrustada la dibuja como "?"—, y la
# sigma griega está aún más lejos del rango cubierto: lo que sí se ha visto en
# pantalla en este proyecto no pasa de Latin-1 (la "×" de ETIQUETAS_KERNEL y el
# punto medio de los títulos de panel). La regla escrita junto a
# FLECHA_NOTACION manda: lo que no se ha visto se comprueba antes de ponerlo.
TEXTO_CONVERGIDOS_PANEL4 = "{n} / {total}"
TEXTO_EXCLUIDO_PANEL4    = "(1 excluido)"
TEXTO_EXCLUIDOS_PANEL4   = "({n} excluidos)"
TEXTO_SIGMA_PANEL4       = "sigma = {}"        # {} ya formateado por ui.py
TEXTO_RANGO_PANEL4       = "rango: {min}-{max}"
FORMATO_J_PANEL4         = "{:.3f}"            # §10.1: tres decimales
# La mediana se lee como entero aunque np.median devuelva un float: con un
# número par de convergidos sale a la mitad de dos épocas (18 y 22 dan 20.0) y
# §10.1 escribe "22", no "22.0".
FORMATO_EPOCAS_PANEL4    = "{:.0f}"

# ── §10.1 Panel 4 — las cuatro tarjetas de COSTO COMPUTACIONAL ──────────────
# D168 a D170 — las pestañas SEGUNDA Y TERCERA de Panel 4. Se diferencian de
# las cuatro de Resumen en dos cosas, y las dos están en D169: NO filtran por
# estado —entra todo modelo con al menos una época— y cada tarjeta lista TODOS
# los modelos, una línea por modelo, en vez de enseñar un número solo.
#
# Las cuatro tarjetas de costo. La clave es la mitad del tag de cada línea
# (txt_p4c_<clave>_<i>) y el rótulo es lo que se lee; esta tupla es la que
# recorre el sincronizador, a quien no le importa en qué pestaña vive cada una.
TEXTO_TAB_RESUMEN_PANEL4 = "Resumen"
TARJETAS_COSTO_PANEL4 = (
    ("params",  "parámetros"),
    ("t_epoca", "tiempo/época"),
    ("t_total", "tiempo total"),
    ("gap",     "gap acc"),
)

# D168 — CÓMO SE REPARTEN ESAS CUATRO EN PESTAÑAS: dos y dos, cada pestaña con
# sus tarjetas EN FILA. El reparto vive aquí y no en ui.py para que cambiarlo
# —mover una tarjeta de pestaña, partir en tres— no pida tocar el constructor.
# Decidido por Miguel después de verlas en pantalla: las cuatro juntas en una
# cuadrícula 2x2 compartían el alto de la pestaña de dos en dos y se quedaban
# en unos 34 px de lista, dos modelos visibles. En fila y a pestaña por pareja,
# cada tarjeta se lleva el alto ENTERO.
PESTANAS_COSTO_PANEL4 = (
    ("Tiempos",          ("t_epoca", "t_total")),
    ("Acc y parámetros", ("params", "gap")),
)

# Tamaños PROVISIONALES: los decide la pantalla, y el que aprieta es el alto.
# La cuenta, contra la VENTANA MÍNIMA de 1100x720, que es donde Panel 4 se
# queda en 223 px de alto: la cabecera del panel se lleva unos 34, la barra de
# pestañas unos 26, la zona de notificación 32 fijos y los espaciadores unos
# 14. Con UNA SOLA FILA de tarjetas por pestaña, los ~117 px que quedan son
# para esa fila entera y no para dos, que es de donde sale el salto de 54 a
# 112. Se dimensiona contra la ventana mínima y no contra la de 1280x800,
# donde sobran unos 28 px, por la misma razón que D102: Panel 4 no tiene barra
# de desplazamiento, así que lo que no cabe no se ve y nada avisa.
#
# EL ANCHO NO CAMBIA y sigue siendo ANCHO_TARJETA_PANEL4, el de Resumen. Es
# decisión de Miguel: dos tarjetas en fila caben igual que antes
# (16+190+8+190 = 404 de los 440 de Panel 4), así que repartir el alto de otra
# manera no da derecho a gastar el ancho.
ALTO_TARJETA_COSTO_PANEL4 = 112    # px
# La lista de modelos DENTRO de la tarjeta, debajo del rótulo: el alto de la
# tarjeta menos su relleno, la línea del rótulo y la separación entre las dos
# (112 - 6 - 13 - 4 = 89, redondeado a 88). Lleva su propia barra de
# desplazamiento vertical, que ahora solo hace falta por encima de unos cinco
# modelos —Profundidad con seis y Variantes con ocho—, y ya no en Kernel,
# Filtros ni Pooling. Va en la LISTA y no en la pestaña entera para que las dos
# tarjetas de la pestaña sigan viéndose a la vez.
ALTO_LISTA_COSTO_PANEL4 = 88       # px
# Huecos de línea que se construyen por tarjeta. Es el techo duro del enjambre
# (MAX_MODELOS_GPU), no el del dispositivo de hoy: los huecos se construyen una
# sola vez y la aplicación no se reinicia al cambiar de máquina.
LINEAS_TARJETA_COSTO_PANEL4 = MAX_MODELOS_GPU

# El signo de "gap acc". Positivo = acc_train por encima de acc_test =
# SOBREAJUSTE, en rojo; negativo = subajuste, inusual, en azul.
#
# ⚠️ NO REUSAN COLOR_DIVERGENTE NI NINGÚN COLOR DEL VOCABULARIO DE ESTADO (D85),
# aunque el rojo de aquí y el de la divergencia se parezcan: aquel significa "el
# modelo falló" y éste "el modelo sobreajustó", que son cosas distintas, y una
# constante compartida ataría los dos tonos para siempre. Comprobado por
# máquina contra los 36 colores RGBA literales de este archivo: ninguno de los
# dos coincide EXACTAMENTE con ninguno. Coincidencia exacta y no cercanía,
# porque es lo único comprobable por máquina — mismo criterio que D85, D92 y los
# dos colores de Panel 2. El más cercano al rojo es COLOR_DIVERGENTE, a 32 de
# distancia euclídea en RGB, y esa cercanía es deliberada: el tono de "algo va
# mal" es el mismo, lo que no se comparte es la constante.
COLOR_GAP_POSITIVO_PANEL4 = (198, 64,  64,  255)   # sobreajuste
COLOR_GAP_NEGATIVO_PANEL4 = (54,  110, 180, 255)   # subajuste

# Textos y formatos visibles. ASCII por la misma razón que los de Resumen
# (I17, D77): aquí no hay ningún carácter fuera de Latin-1, y la "é" de
# "tiempo/época" ya se ve en pantalla en otros rótulos.
#
# Sin dato, los tres formatos devuelven TEXTO_ACCURACY_SIN_DATOS, el "-" que
# D156 ya usa para una miniatura sin época (D170). "parámetros" no lo necesita:
# n_params existe desde que el modelo se crea.
TEXTO_PARAMETROS_PANEL4   = "{n} K"      # redondeado al millar, como §10.1
FORMATO_TIEMPO_EPOCA_PANEL4 = "{:.1f} s"  # un decimal; NO formatear_duracion,
                                          # que redondea a enteros y convertiría
                                          # "4.2 s" y "4.4 s" en el mismo "4 s"
FORMATO_GAP_PANEL4        = "{:+.1f}%"   # signo SIEMPRE: "+2.1%", "-8.4%"
# Ancho en caracteres de la columna del valor dentro de una línea de tarjeta,
# para que las etiquetas de los modelos queden alineadas entre sí. "11.8 s" son
# 6 y "1 h 12 min" son 10, que es el más largo de los cuatro formatos. Supone
# una fuente de ancho fijo, como ANCHO_TEXTO_ACCURACY.
ANCHO_VALOR_COSTO_PANEL4 = 10      # caracteres


# ── §10.2 Panel 4 — las tres etiquetas de "mejor modelo" ────────────────────
# D173 — LA POBLACIÓN SON SOLO LOS CONVERGIDOS, la misma de las tarjetas de
# Resumen (D165) y no la de las de costo (D169). Aquí se premia un final, y un
# modelo que agotó las épocas o que divergió no tiene un final comparable.
# Quién gana lo calcula visual.mejores_panel4; aquí solo viven los textos.

# Cuántas épocas del final mira la etiqueta "Más estable". §10.2 dice cinco.
# Va aquí y no incrustada en visual.py por la misma razón que
# VENTANA_TIEMPO_RESTANTE, que es la constante gemela de las tarjetas de costo.
VENTANA_ESTABILIDAD_PANEL4 = 5     # épocas

TEXTO_TAB_MEJORES_PANEL4 = "Mejores"
TEXTO_TAB_RANKING_PANEL4 = "Ranking"

# Las tres etiquetas, en el orden en que §10.2 las dibuja. La clave es la mitad
# del tag de su texto (txt_p4m_<clave>) y el rótulo es lo que se lee.
ETIQUETAS_MEJOR_PANEL4 = (
    ("acc",     "Mayor accuracy_test:"),
    ("epoca",   "Convergió antes:"),
    ("estable", "Más estable:"),
)
# Ancho en caracteres del rótulo, para que las tres respuestas empiecen en la
# misma columna. "Mayor accuracy_test:" son 20, el más largo de los tres.
# Supone una fuente de ancho fijo, como ANCHO_VALOR_COSTO_PANEL4.
ANCHO_ROTULO_MEJOR_PANEL4 = 21     # caracteres

# ⚠️ ASCII SALVO LAS TILDES, por lo mismo que los textos de Resumen (I17, D77):
# "sigma" escrito con letras y no con la sigma griega (U+03C3) que dibuja §10.2.
# El signo "×" de las etiquetas de modelo —"kernel 5×7"— sí se ve en pantalla,
# así que las respuestas lo llevan sin tocar.
FORMATO_MEJOR_ACC_PANEL4     = "{modelos} (acc = {acc}, época {epoca})"
FORMATO_MEJOR_EPOCA_PANEL4   = "{modelos} (época {epoca})"
# ⚠️ ABREVIADO DESPUÉS DE VERLO EN PANTALLA: la forma larga —"sigma J_train
# últimas 5 épocas"— se salía de Panel 4 por la derecha y el número quedaba
# cortado en "= 0.014", que es el dígito que distingue a un modelo estable de
# otro. El {ventana} lo pone VENTANA_ESTABILIDAD_PANEL4 y no está escrito a
# mano: cambiar la ventana sin que el texto lo siga sería una etiqueta que
# miente sobre lo que mide.
FORMATO_MEJOR_ESTABLE_PANEL4 = "{modelos} (sigma J_train {ventana} ép. = {sigma})"
# Cuatro decimales: §10.2 escribe "0.0012", y con tres ese valor sería "0.001"
# y dos modelos estables distintos se leerían iguales.
FORMATO_SIGMA_ESTABILIDAD_PANEL4 = "{:.4f}"
# D173 — CON EMPATE SE LISTAN TODOS, separados por comas, y no se desempata por
# id: un desempate inventado diría que uno es mejor que otro cuando la cifra
# que se está comparando dice que son iguales.
SEPARADOR_EMPATE_PANEL4 = ", "
# Sin ningún convergido las tres dicen TEXTO_ROTULO_ESPERANDO, salvo con el
# entrenamiento ya terminado: entonces ya no se espera a nadie, y decir
# "esperando" para siempre sería falso. Las tarjetas de Resumen NO cambian.
TEXTO_NINGUNO_CONVERGIO_PANEL4 = "ninguno convergió"


# ── §10.3 Panel 4 — el histograma de accuracy_test final ────────────────────
# D174 y D175 — entran los modelos TERMINADOS, en el orden que devuelve
# visual.orden_panel4, que es el mismo que usa la tabla de ranking.
#
# ⚠️ ESTO SE APARTA DE §10.3, que pinta de rojo tanto a los divergentes como a
# los no convergidos. Manda el vocabulario de estado (D85): el rojo
# COLOR_DIVERGENTE es del que divergió y el ámbar COLOR_NO_CONVERGIDO del que
# agotó las épocas, y juntarlos en un color borraría una distinción que la
# barra de estado de cada celda de Panel 1 sí hace.

# ⚠️ EL ALTO NO ES UNA CONSTANTE, y lo fue hasta que se vio en pantalla: con
# ALTO_LISTA_HIST_PANEL4 = 150 px la lista no cabía en la pestaña y Dear PyGui
# la recortaba POR ABAJO Y SIN AVISO, que es justo donde viven la base del eje
# y las etiquetas de los modelos. Ahora lo mide ui._medir_hist_panel4 con la
# técnica de _medir_panel2 — el espacio que queda hasta el fondo del panel—, y
# lo único que queda aquí es lo que hay que RESERVAR ahí abajo.
#
# La zona de notificación de §9.4 va DEBAJO de la barra de pestañas y dentro
# del mismo panel (D44, D168), así que el hueco hasta el fondo del panel la
# incluye y hay que descontarla. Son los 32 px de su child_window más un par de
# píxeles de aire. Sin esto, el histograma volvería a quedar cortado por abajo
# cada vez que apareciera una notificación, que es el fallo que se acaba de
# arreglar y con otra causa.
RESERVA_NOTIFICACION_HIST_PANEL4 = 36   # px
# Márgenes dentro de la lista, como los de Panel 2: a la izquierda caben las
# etiquetas del eje vertical ("100" son 3 caracteres más la separación del
# eje), y abajo el nombre del modelo más el aire que lo despega del eje.
MARGEN_IZQ_HIST_PANEL4 = 30        # px
MARGEN_DER_HIST_PANEL4 = 8         # px
MARGEN_SUP_HIST_PANEL4 = 16        # px, el aire del valor encima de la barra
MARGEN_INF_HIST_PANEL4 = 20        # px, la etiqueta del modelo bajo el eje

# Eje vertical SIEMPRE de 0 a 100, nunca recortado al rango observado (D176):
# con las cuatro barras entre 88 y 91 un eje ajustado convertiría 0.05 puntos
# en media altura de panel, que es exactamente la lectura falsa que este
# histograma existe para no producir.
EJE_HIST_MIN_PANEL4 = 0.0          # %
EJE_HIST_MAX_PANEL4 = 100.0        # %
DIVISIONES_EJE_HIST_PANEL4 = 5     # marcas cada 20 puntos

SEPARACION_BARRAS_HIST_PANEL4 = 6  # px entre dos barras contiguas
ANCHO_MAX_BARRA_HIST_PANEL4 = 46   # px; con pocos modelos las barras no se
                                   # estiran hasta parecer bloques
# La marca del divergente: no tiene barra que dibujar —no tiene accuracy— y en
# su lugar va un trazo corto sobre el eje, para que su hueco no se lea como
# "cero por ciento", que sería un número que nadie midió.
ALTO_MARCA_DIVERGENTE_HIST_PANEL4 = 3   # px
FORMATO_VALOR_HIST_PANEL4 = "{:.1f}"    # el valor encima de cada barra
TEXTO_HIST_DIVERGIO_PANEL4 = "divergió"
TEXTO_HIST_NO_CONVERGIDO_PANEL4 = "no conv."


# ── §10.4 Panel 4 — la tabla de ranking ─────────────────────────────────────
# D176 — LÍNEAS DE TEXTO EN FUENTE DE ANCHO FIJO, no dpg.add_table: los huecos
# se construyen una sola vez (MAX_MODELOS_GPU filas más la cabecera) y solo se
# les hace set_value, que es lo que D124 obliga desde I26 y D109. Una tabla de
# Dear PyGui haría añadir y borrar filas.

# Las siete columnas de §10.4: rótulo, ancho en caracteres y alineación. El
# ancho total son 56 caracteres más seis separadores de uno: 62, que a
# ANCHO_CHAR_ROTULO = 7 px son 434 px y caben en los 440 de Panel 4 en la
# ventana mínima de 1100x720.
COLUMNAS_RANKING_PANEL4 = (
    ("#",        3, ">"),
    ("Modelo",  12, "<"),
    ("J_train",  7, ">"),
    ("J_test",   7, ">"),
    ("Acc_test", 8, ">"),
    ("Épocas",   6, ">"),
    ("Estado",  13, "<"),   # "no convergido" son 13, el más largo
)
SEPARADOR_COLUMNAS_RANKING_PANEL4 = " "
# La regla bajo la cabecera, como la dibuja §10.4. Se compone con este carácter
# repetido hasta el ancho de la tabla; es ASCII y no la raya de caja (U+2500)
# que dibuja la especificación, por I17.
CARACTER_REGLA_RANKING_PANEL4 = "-"

# Una fila por hueco, MAX_MODELOS_GPU y no len(modelos): aquí todavía no hay
# enjambre, y su tamaño cambia con el módulo y con la selección de Panel 3.
# Misma razón y mismo valor que LINEAS_TARJETA_COSTO_PANEL4.
FILAS_RANKING_PANEL4 = MAX_MODELOS_GPU
ALTO_LISTA_RANKING_PANEL4 = 150    # px; la lista lleva su propio scroll

# Cómo se escribe cada estado en la columna "Estado". No se reusan las claves
# de enjambre.py —"no_convergido" con guion bajo— porque esto se lee en
# pantalla; el guion bajo es del código.
TEXTOS_ESTADO_RANKING_PANEL4 = {
    "convergido":    "convergido",
    "no_convergido": "no convergido",
    "divergente":    "divergente",
}
# D176 — SOLO VISIBLE EN CONVERGED, como manda §10.4. En cualquier otro estado
# la pestaña enseña esta línea y nada más: una tabla de ranking a media carrera
# invitaría a leer como definitivo un orden que aún se mueve.
TEXTO_RANKING_NO_DISPONIBLE_PANEL4 = (
    "La tabla aparece al terminar el entrenamiento.")


# ── Recorte del train (§3.6, sobre datos de §3.5 Fase 4.3) ──────────────────
N_TRAIN_DEFECTO = 10000   # subconjunto del train. None = train completo.
# 10000 da ×3.17 en CPU por 4.7 pp de accuracy (0.889 → 0.842 a 3 épocas).
# 2000 daría ×7.54 pero cuesta 13.5 pp: demasiado. RATIFICADO como decisión
# de operación de cierre de Milestone 3 — no queda pendiente de revisión.

SEMILLA_DEFECTO = 42      # semilla global por defecto del motor (§14 spec)
# D187 — el rango del que el dado de la barra global elige una semilla nueva,
# con los dos extremos incluidos (random.randint).
SEMILLA_MIN = 0
SEMILLA_MAX = 9999

# D167 — CUÁNTAS IMÁGENES MIDE accuracy_train. Un subconjunto FIJO del train
# que el modelo ya entrena, elegido una vez por enjambre con SEMILLA_DEFECTO y
# compartido por todos sus modelos (datos.indices_medicion).
#
# Sustituye a la medición sobre el último lote, que era de 16 imágenes y no de
# 64: con N_TRAIN_DEFECTO = 10000 y BATCH_SIZE_DEFECTO = 64 la época tiene 157
# lotes, 156 llenos y uno final de 10000 - 156*64 = 16. Sobre 16 imágenes la
# accuracy solo puede tomar 17 valores, a saltos de 6.25 puntos porcentuales —
# más gruesos que la diferencia de 1 a 3 puntos que los módulos existen para
# enseñar, que es la misma razón por la que D143 descartó dibujarla.
#
# 2000 y no 10000 (el train entero) porque es una pasada extra por época y por
# modelo: un quinto del train da un error estándar de unos 0.8 puntos
# porcentuales sobre una accuracy de 0.85, suficiente para leer un gap, por un
# quinto del coste. Es la misma aritmética que el comentario de N_TEST_DEFECTO,
# con la conclusión contraria, y no se contradicen: allí se mide la diferencia
# ENTRE modelos y aquí la diferencia DENTRO de uno, que es de otro orden.
TAMANO_MEDICION_ACC_TRAIN = 2000

N_TEST_DEFECTO = None     # el test NO se recorta — decisión firme.
# El test es el instrumento de medición del enjambre. Con 10000 imágenes el
# error estándar de una accuracy de ~0.85 es ±0.36 pp; recortando a 2000 sube
# a ±0.8 pp, del mismo orden que las diferencias entre modelos que los módulos
# pretenden mostrar (1–3 pp). Recortarlo destruiría la comparación controlada
# que es la firma pedagógica de la suite, y además aumentaría los resets del
# contador de convergencia (cond2 compara accuracy).


# D171 — CÓMO SE ARRANCAN LOS PROCESOS DE CARGA, y por qué no es el modo por
# defecto de Linux. El valor por defecto es "fork", que copia el proceso padre
# tal como está EN ESE INSTANTE, con sus hilos ya no: el hijo nace con un solo
# hilo, pero hereda la memoria, y en ella los cerrojos que los otros hilos
# tuvieran tomados — tomados para siempre, porque el hilo que iba a soltarlos no
# existe en el hijo. TalleCNN bifurca desde un programa con tres hilos vivos
# (dibujo, entrenamiento y visual), y el hilo principal escribe en la salida
# estándar el bloque de cada época justo cuando el primer modelo empieza la
# suya: un proceso de carga que herede tomado el cerrojo del búfer de la salida
# se queda bloqueado al vaciarlo para morir, y PyTorch lo espera
# MP_STATUS_CHECK_INTERVAL —5.0 s— antes de matarlo. Eso es I19: 5, 10 o 15 s de
# más en el primer modelo, en épocas sueltas, que desaparecían al lanzar con
# `python -u`.
#
# "forkserver" pone en medio un proceso servidor que NO es una copia de la
# aplicación: multiprocessing lo lanza como un intérprete nuevo, con fork
# seguido de exec —ForkServer.ensure_running llama a util.spawnv_passfds, que es
# _posixsubprocess.fork_exec—, así que no hereda ni los hilos ni los cerrojos de
# quien lo crea, y corre con un solo hilo. Cada proceso de carga se bifurca DE
# ÉL, con el os.fork() de forkserver.main, y no del programa: no hay cerrojo
# ajeno que heredar.
#
# LO QUE CUESTA, medido en esta máquina con Fashion-MNIST y cuatro procesos por
# cargador: el conjunto de datos viaja SERIALIZADO a cada proceso en vez de
# compartirse por copia perezosa, así que la primera creación de los procesos
# pasa de 0.04 s a unos 3 s —una vez por sesión— y la memoria realmente repartida
# (Pss) de los ocho procesos sube unos 2.3 GB. A cambio, con D171 esa creación
# ocurre UNA vez y no en cada recorrido.
#
# ⚠️ EL MÓDULO PRINCIPAL SE REIMPORTA en el proceso servidor, así que todo
# programa que construya cargadores con procesos tiene que tener su cuerpo bajo
# `if __name__ == "__main__":`. main.py lo tiene; los arneses de experimentos/
# que llaman a datos.preparar_loaders, también, salvo
# verificar_d20_bn_hilo_visual.py, que entrena en CPU y por tanto no crea
# ninguno (num_workers_recomendado da 0).
#
# D186 — EN WINDOWS, "spawn". forkserver no existe en Windows, y spawn es el
# único contexto disponible allí. Con spawn cada proceso de carga es un
# intérprete nuevo que vuelve a importar el módulo principal, y con él lo que
# main.py importa; con forkserver eso ocurre una vez, en el proceso servidor.
# WSL2 se identifica como linux y sigue con forkserver.
CONTEXTO_PROCESOS_CARGA = "spawn" if sys.platform == "win32" else "forkserver"


def num_workers_recomendado(dispositivo: str) -> int:
    """Workers del DataLoader según dispositivo. En GPU la carga de datos es el
    cuello de botella (§3.5 H1): 4 workers dan ×2.48. En CPU los workers
    compiten con el entrenamiento por los mismos núcleos y no aportan (×1.09),
    por lo que se usa 0. El tope de 4 fue el óptimo medido en una máquina de 4
    núcleos (con 8 el rendimiento empeoraba); el min() evita pedir más workers
    que núcleos en máquinas pequeñas."""
    if dispositivo != "cuda":
        return 0
    return min(4, os.cpu_count() or 1)

# ── Criterios de terminación por modelo (§3.4 / §12.4 spec) ─────────────────
# CONV_J_UMBRAL — CALIBRADO en §3.7, no valor inicial. El rango original de
# la spec (5e-4..2e-3) resultó bajo por un factor de 7.5x a 30x: ninguna
# combinación de ese rango hacía converger a ningún modelo en 30 épocas.
# Validado sobre tres combinaciones módulo×dataset (Filtros/Fashion-MNIST,
# Filtros/EMNIST-Letters, Profundidad/Fashion-MNIST), una corrida de 30
# épocas por caso con barrido offline sobre el historial guardado. 0.01 se
# descartó porque deja a A5 (Profundidad) sin converger nunca. Ver
# PROGRESO.md, §3.7.
# Criterio de aceptación (corregido, D11): todo modelo del módulo Filtros
# marcado 'convergido' en Fashion-MNIST debe tener accuracy_test >= 0.80. El
# criterio original de la spec ("ninguno converge antes de la época 10") es
# vacío: por construcción la convergencia más temprana posible ES la época 10.
CONV_J_UMBRAL      = 0.015  # |mm_J[t] − mm_J[t−1]| por debajo de esto = estable
# OJO — escala efectiva: por el telescopaje de las medias móviles solapadas,
# cond1 equivale a |J[t] − J[t−5]| < 5·CONV_J_UMBRAL. Con 0.015 el umbral
# real es 0.075 sobre 5 épocas, no por época.
CONV_VENTANA       = 5      # épocas de la media móvil (J_train y accuracy_test)
CONV_EPOCAS_CONSEC = 5      # épocas consecutivas cumpliendo criterio
# CONV_TOL_ACC — SIN CAMBIO, pero §3.7 NO lo calibró: cond2 tuvo 1 solo
# reset en toda la calibración (×4 de Filtros/Fashion-MNIST, época 18, el
# modelo sobreajustado) y 0 resets en las tres corridas de validación.
# Cualquier valor entre 0.0025 y 0.01 dio resultados idénticos en el
# barrido. Se mantiene 0.005 por defecto, no por evidencia.
CONV_TOL_ACC       = 0.005  # tolerancia de caída de accuracy, escala [0,1]
# OJO — escala efectiva: cond2 equivale a acc[t] >= acc[t−5] − 5·CONV_TOL_ACC.
# Con 0.005 la tolerancia real es 2.5 puntos porcentuales sobre 5 épocas
# (equivalente a la tasa de 0.5 pp/época de la spec original).
DIV_FACTOR         = 10.0   # J_train[t] > J_train[t−1] * DIV_FACTOR
DIV_J_MIN          = 1.0    # umbral mínimo de J para considerar explosión
DIV_J_ABS_FACTOR   = 10.0   # J_train > DIV_J_ABS_FACTOR·log(K) → explosión.
                            # Detecta explosiones intra-época-1, que el
                            # criterio de ratio no puede ver (D14).

# ── Viewport ──────────────────────────────────────────────────────────────────
TITULO_VENTANA = "TalleCNN"
