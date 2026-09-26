"""
app.py — TalleCNN
Orquestación (§4.0). Posee el estado del MOTOR (datasets, loaders, carrete,
enjambre) y ejecuta la secuencia de arranque. estados.py sigue siendo la
única fuente de verdad del estado de UI; app.py la lee pero no la duplica.
Frontera estricta: ui.py llama a app.py, app.py llama a estados.py — nunca
al revés. Desde §4.2.c.2 app.py importa además visualizador, y esa dirección
también es de una sola vía: la frontera que D41 protege prohíbe
visualizador → app, no app → visualizador. visualizador.py sigue sin importar
nada de aquí; quien ensambla la petición es este archivo.
"""

import queue
import random
import sys
import threading
import time

import config
import datos
import enjambre
import estados
import requisitos
import visual
import visualizador


class EstadoMotor:
    """Contenedor del estado del motor: datasets, loaders, carrete y enjambre.
    No duplica campos que ya viven en estados.EstadoApp (dataset, dispositivo,
    epoca, epocas_max, max_modelos) — esos se leen de ahí."""

    def __init__(self):
        self.semilla = config.SEMILLA_DEFECTO
        self.modulo_activo = config.MODULO_DEFECTO

        self.dataset_test = None
        self.loader_train = None
        self.loader_test = None
        self.loader_train_aug = None
        # D167 — el subconjunto FIJO sobre el que se mide accuracy_train al
        # cerrar cada época, YA CONVERTIDO A TENSORES: una tupla de lotes, no
        # un cargador (ver datos.crear_lotes_medicion). Uno por enjambre y
        # compartido por todos sus modelos, incluidos los de usar_aug: si
        # cambiara por modelo, el "gap acc" de Panel 4 compararía cada uno
        # contra otra muestra. Lo construye cargar_dataset a partir del dataset
        # que ya hay debajo de loader_train, así que sale de dentro de lo que
        # los modelos entrenan.
        self.lotes_medicion = None

        # Normalización del dataset activo, tal como la devuelve
        # datos.obtener_dataset (tuplas de float, una entrada por canal).
        # Necesarias para deshacerla al mostrar imágenes del carrete, que se
        # guardan ya normalizadas (§4.1.b, datos.desnormalizar).
        self.mu = None
        self.sigma = None

        self.imagenes_carrete = None
        self.etiquetas_carrete = None
        # Nombres de clase del dataset activo, en orden de índice. Los
        # sirve datos.nombres_clase; la interfaz los lee de AQUÍ y no de
        # config, igual que hace con todo lo demás del motor.
        self.nombres_clase = None
        self.imagen_activa_idx = 0
        # D114 — época del enjambre que se MUESTRA en Panel 1, y la única de la
        # que lee la petición visual. Es una preferencia de visualización, como
        # la imagen activa y el modelo seleccionado, y por eso vive aquí y no
        # en estados.app, cuya época sigue siendo la del entrenamiento. En
        # RUNNING la iguala a esa _seguir_epoca_actual (D115); en PAUSED y
        # CONVERGED la mueve el deslizador temporal.
        self.epoca_inspeccionada = 0

        self.modelos = None
        self.modelo_seleccionado = 0
        self.modelo_hover = None
        # D137 — ¿dibuja Panel 2 las curvas de test? Preferencia de
        # visualización, como la época inspeccionada: nace en True porque §9.1
        # dibuja la casilla marcada, y NO se reinicia al regenerar el enjambre
        # ni al cambiar de conjunto de datos. Solo la escribe
        # fijar_mostrar_curvas_test.
        self.mostrar_curvas_test = True
        # D145 — los dos conmutadores de Panel 2: ¿accuracy en vez de pérdida?
        # y ¿escala logarítmica? Preferencias de visualización como la de
        # arriba: nacen en False y NO se reinician al regenerar el enjambre ni
        # al cambiar de conjunto de datos. Solo los escriben
        # fijar_modo_accuracy_panel2 y fijar_escala_log_panel2.
        self.modo_accuracy_panel2 = False
        self.escala_log_panel2 = False
        # D158 — la selección de casillas de Panel 3, una tupla de bool por
        # módulo (enjambre.seleccion_defecto). Dura TODA LA SESIÓN: no se
        # reinicia al regenerar el enjambre, ni al cambiar de módulo, ni al
        # cambiar de conjunto de datos, así que volver a un módulo recupera lo
        # que el alumno dejó marcado. Solo la escribe fijar_casilla_modulo.
        self.seleccion_modulo = {
            clave: enjambre.seleccion_defecto(clave, estados.app.dispositivo)
            for clave in config.MODULOS_DISPONIBLES}

        # D178 — el conjunto de datos que el alumno pidió en el desplegable de
        # la barra global y todavía no se ha cargado, o None si no hay ninguno
        # pendiente. Lo escribe pedir_dataset y lo consume
        # procesar_cambio_dataset, en el fotograma siguiente; entre los dos se
        # dibuja un fotograma con el aviso de carga (MSG_CARGANDO_DATASET).
        # NO es una segunda fuente de verdad sobre cuál es el conjunto activo:
        # ese sigue siendo estados.app.dataset, y este campo vuelve a None en
        # cuanto la petición se atiende.
        self.dataset_pendiente = None
        # D187 — lo mismo para el dado de la semilla: la semilla que eligió
        # pedir_semilla y todavía no se ha aplicado, o None. La consume
        # procesar_cambio_semilla en el fotograma siguiente. La semilla vigente
        # sigue siendo self.semilla.
        self.semilla_pendiente = None

        # Hilo de entrenamiento (D19) y su señal de parada cooperativa.
        self.hilo = None
        self.evento_parada = None


# Instancia única — importar `motor` desde otros módulos.
motor = EstadoMotor()

# Canal hilo → hilo principal (D31). Sin maxsize: son 1–2 eventos por época y
# el render loop la drena entera en cada frame.
cola_eventos = queue.Queue()

# D51 — última época efectiva por modelo, {modelo_id: epoca}. UN SOLO SLOT,
# sobrescrito ENTERO en cada solicitar_visual(): ni diccionario por token ni
# histórico. Parece que haría falta uno, porque el paquete que vuelve del hilo
# se calculó con una petición anterior y sus épocas podrían ya no ser éstas;
# pero no hace falta, y la razón es D47(d): un paquete cuyo token no es el
# vigente se descarta sin mirarlo, así que el único paquete que §4.2.c.3 llega
# a APLICAR pertenece al token vigente, y para ése el caché vigente es por
# construcción el correcto. Un histórico por token solo añadiría memoria que
# puede desincronizarse y una pregunta más que responder al depurar.
# Lo consume §4.2.c.3, no §4.2.c.2.
#
# D63 — corrección del RAZONAMIENTO de arriba, no de su código. La frase "un
# paquete cuyo token no es el vigente se descarta, así que el caché vigente es
# el correcto" es FALSA: el token NO cambia por época, así que dos peticiones
# consecutivas lo comparten mientras este caché se sobrescribe entero en cada
# una. Un paquete de la época 3 aplicado con el caché de la 4 rotularía las
# imágenes con la época equivocada — el rótulo mentiroso bajo la celda, que es
# justo lo que D23 y §5.2 prohíben. Lo que salva al caché de un slot es
# comparar la CLAVE COMPLETA en procesar_paquetes —hoy una ClaveVisual de
# cuatro campos (D75, D76, D108)—: con esa comparación el caché vuelve a ser
# correcto por construcción, y sigue sin hacer falta ningún histórico.
_ultima_epoca_efectiva = {}

# D54 — clave de la última petición publicada: una visualizador.ClaveVisual
# de cuatro campos (token, época, modelo seleccionado —D75— e índice del
# carrete —D108—). None antes de la primera. Es también la clave que un paquete tiene que TRAER de vuelta para
# ser aplicado (D57 + D63), y desde D76 se compara tal cual llega, sin
# reconstruirla.
_ultima_clave_visual = None

# D60(1) — I13 hecho código. D49 fija arranque ÚNICO del hilo visual por
# sesión, y la píldora huérfana de I13 es inerte solo mientras ese invariante
# se respete. Esto lo convierte de promesa en prosa a guarda ejecutable.
_visual_activo = False

# D60(2) — el aviso de hilo visual muerto se emite UNA SOLA VEZ. Sin bandera
# saldría en cada frame, 60 veces por segundo.
_aviso_visual_muerto = False

# D62 — paquetes tirados por no traer la clave vigente. Se CUENTAN y no se
# avisa: ocurre justo después de una acción del estudiante (Reiniciar, cambio
# de dataset), y D54 republica en el mismo frame porque la clave cambió, así
# que se cura solo. Avisar ahí enseñaría a ignorar los avisos. El contador se
# imprime en cerrar().
_paquetes_superados = 0

# Paquetes rechazados por la GUARDA de D47 (algún id sin época efectiva). Es
# un contador APARTE del de D62 a propósito: aquel cuenta información caducada
# que se cura sola y no se avisa; éste cuenta una incoherencia que sí se avisa
# y que no debería ocurrir nunca. Sumarlos haría mentir al número de D62.
_paquetes_incompletos = 0


def cargar_dataset(entre_fases=None):
    """Obtiene el dataset activo (estados.app.dataset), guarda su mu/sigma,
    prepara los tres loaders y genera el carrete a partir de
    loader_test.dataset.

    I36, D185 — entre_fases ES UNA FUNCIÓN SIN ARGUMENTOS que se llama entre
    fase y fase de la carga: después de preparar los cargadores, de construir
    los lotes de medición, de generar el carrete y de calentar cada cargador.
    main.py pasa una que dibuja un fotograma; con None la conducta es la de
    siempre, y así siguen el bloque __main__ de este archivo y los arneses de
    experimentos/. Este archivo no importa Dear PyGui: solo llama a lo que le
    pasan.

    Existe porque GNOME daba la ventana por colgada al arrancar ("TalleCNN no
    responde", con la ventana negra, I36). Dear PyGui solo le contesta cuando
    dibuja un fotograma, y hasta D185 no se dibujaba ninguno hasta que
    terminaba app.arrancar(). MEDIDO con un arnés el 2026-09-25: el plazo de
    GNOME es de 5000 ms (org.gnome.mutter check-alive-timeout); calentar los
    cargadores tardaba entre 5.2 y 6.3 s según la sesión, repartidos en dos de
    unos 3 s cada uno (loader_train 2.95-3.14 s, loader_test 3.09-3.17 s); y
    todo lo demás del arranque sumaba menos de 1 s.

    EL MARGEN ES CORTO: con un fotograma entre cargador y cargador, el tramo
    más largo sin contestar queda en unos 3.2 s en esta PC, frente a los 5 s
    del plazo. En una máquina más lenta podría no bastar; la alternativa, que
    por ahora se descarta, es calentar los cargadores en un hilo aparte."""
    nombre = estados.app.dataset
    dispositivo = estados.app.dispositivo

    # Doble propósito: notificar la descarga (si falta caché) y calentarla
    # antes de que preparar_loaders la reconstruya, Y capturar mu/sigma —
    # preparar_loaders los recibe pero no los devuelve, y el carrete guarda
    # tensores ya normalizados que §4.1.b necesita deshacer.
    # Los datasets del retorno sí se descartan: los que se usan son los que
    # construye preparar_loaders. Coste conocido y aceptado: obtener_dataset
    # llama a _cargar_torchvision dos veces (datos.py:111 y :121) y se la
    # invoca dos veces por carga (aquí y en datos.py:314), así que son 4
    # construcciones del Dataset por carga — 5 con el módulo Variantes, que
    # añade la del loader aumentado (datos.py:333). ~0.056 s cada una.
    _, _, mu, sigma = datos.obtener_dataset(
        nombre, notificar_descarga=estados.notificar)
    motor.mu = mu
    motor.sigma = sigma

    # D187 — los cargadores, en su propia función para que el dado de la
    # semilla los rehaga sin repetir el resto de la carga. Mismo punto y mismo
    # entre_fases que cuando el tramo vivía aquí.
    _preparar_cargadores(entre_fases)

    # D167 — se construye DESDE loader_train.dataset, que es el Subset ya
    # recortado a N_TRAIN_DEFECTO, y no desde el nombre del conjunto de datos:
    # así el subconjunto de medición sale por construcción de dentro de lo que
    # los modelos entrenan, sin una segunda aritmética de recorte que mantener
    # igual a la de datos.preparar_loaders. Leer .dataset de un cargador ya es
    # el modismo de la línea de arriba.
    #
    # NO DEPENDE DEL MÓDULO, solo del conjunto de datos, así que se construye
    # una vez por carga y cambiar de módulo no lo rehace — a diferencia del
    # cargador aumentado, que sí tuvo que ganarse un segundo momento de
    # construcción (D121, I32).
    #
    # LA PASADA CUESTA ~0.3 s Y SE PAGA AQUÍ, UNA VEZ, en el arranque que ya
    # bloquea unos segundos: a cambio desaparecen las cuatro por época que
    # costaba reconstruirla. Ver datos.crear_lotes_medicion.
    #
    # D188 — CON SEMILLA_DEFECTO Y NO CON motor.semilla, como ya decía el
    # comentario de D167 en config.py. Es el instrumento de medida: si cambiara
    # con el dado, parte de la diferencia entre dos corridas vendría de medir
    # con otras imágenes y no de lo que aprendieron los modelos.
    motor.lotes_medicion = datos.crear_lotes_medicion(
        motor.loader_train.dataset, config.BATCH_SIZE_DEFECTO,
        config.SEMILLA_DEFECTO)
    if entre_fases is not None:
        entre_fases()                    # D185

    n_clases = config.ARQUITECTURA_BASE_POR_DATASET[nombre]["n_clases"]
    # red_base=None: la vía por centroide en espacio de features (§2.3,
    # "✅ parcial" en PROGRESO.md) es trabajo de §4.6; por ahora fallback
    # a centroide en píxeles crudos.
    carrete = datos.generar_carrete(motor.dataset_test, n_clases, red_base=None,
                                    dispositivo=dispositivo)
    if entre_fases is not None:
        entre_fases()                    # D185
    # Clonado explícito: generar_carrete devuelve vistas de un stack mayor
    # (datos.py:274, sin .clone()) que mantendrían vivo el stack entero de los
    # 50 candidatos de esa clase durante toda la sesión si no se clonan aquí.
    #
    # ⚠️ LA CIFRA QUE ESTUVO AQUÍ, "~4 MB por clase", ERA FALSA y se propagó sin
    # fuente hasta el plan. Con 50 candidatos por clase salen unos 0.15 MB en
    # Fashion-MNIST (50 × 1×28×28 × 4 bytes) y unos 0.6 MB en SVHN
    # (50 × 3×32×32 × 4 bytes). CÁLCULO A MANO sobre las formas de los tensores,
    # hecho por Claude en la web y NO medido en máquina: se anota de dónde sale
    # precisamente porque el número anterior no lo decía.
    motor.imagenes_carrete = [t.clone() if t is not None else None
                              for t in carrete]
    motor.etiquetas_carrete = list(range(n_clases))
    motor.nombres_clase = datos.nombres_clase(nombre)
    motor.imagen_activa_idx = 0

    # D172 — LO ÚLTIMO DE LA CARGA: pagar aquí el arranque de los procesos de
    # carga, que si no se lo come el primer modelo de la primera época. Va al
    # final y no antes porque el resto de esta función ya bloquea varios
    # segundos por su cuenta, y añadirle unos más donde el usuario ya espera no
    # cambia nada de lo que ve. Ver datos.calentar_cargador.
    _calentar_cargadores(entre_fases)


def _preparar_cargadores(entre_fases=None):
    """D187 — Cierra los cargadores anteriores, construye los nuevos con
    motor.semilla para el conjunto de datos activo y los deja en el motor.
    Después llama a entre_fases (D185).

    SALE DE cargar_dataset PARA QUE EL DADO LA USE SOLA. La semilla fija el
    barajado de loader_train (datos.crear_dataloaders), así que una semilla
    nueva pide cargadores nuevos; pero no un carrete ni unos lotes de medición
    nuevos, que siguen en cargar_dataset. Allí se llama en el mismo punto donde
    estaba este tramo, así que la carga no cambia de orden.

    En Variantes, datos.preparar_loaders reconstruye también el cargador
    aumentado, con la misma semilla."""
    # D171 — LOS CARGADORES ANTERIORES SE CIERRAN ANTES DE PERDERLOS. Con
    # persistent_workers sus procesos de carga siguen vivos mientras exista el
    # cargador, y las tres asignaciones de más abajo son la última referencia
    # que queda a los de antes. D178 — ESE DÍA LLEGÓ: desde que el selector de
    # conjunto de datos funciona, procesar_cambio_dataset llama aquí en cada
    # cambio, y este es el sitio donde se sabe qué cargadores se están
    # perdiendo. Son ocho procesos, o doce si el módulo activo es Variantes o
    # se pasó por él, porque entonces el cargador aumentado también está vivo.
    _cerrar_cargadores()

    necesita_aug = motor.modulo_activo == "variantes"
    loader_train, loader_train_aug, loader_test = datos.preparar_loaders(
        estados.app.dataset, motor.semilla,
        batch_size=config.BATCH_SIZE_DEFECTO,
        necesita_aug=necesita_aug,
        dispositivo=estados.app.dispositivo,
        n_train=config.N_TRAIN_DEFECTO,
    )
    motor.loader_train = loader_train
    motor.loader_train_aug = loader_train_aug
    motor.loader_test = loader_test
    motor.dataset_test = loader_test.dataset
    if entre_fases is not None:
        entre_fases()                    # D185


def _calentar_cargadores(entre_fases=None):
    """D172 — Arranca los procesos de carga de los cargadores que el motor
    tenga puestos, para que ese costo no caiga dentro de una época medida.
    Idempotente: un cargador ya calentado no se vuelve a tocar, así que
    llamarla otra vez no desplaza el barajado (ver datos.calentar_cargador).

    Imprime lo que tardó, y no solo cuántos: es el único sitio donde ese costo
    es visible, y sin el número nadie sabría que el arranque lleva dentro tres
    segundos de procesos de carga.

    D185 — entre_fases se llama después de cada cargador que de verdad se
    calentó, porque cada uno cuesta unos 3 s y los dos seguidos pasaban del
    plazo de GNOME. Ver cargar_dataset."""
    t0 = time.perf_counter()
    calentados = 0
    for campo in ("loader_train", "loader_train_aug", "loader_test"):
        if datos.calentar_cargador(getattr(motor, campo)):
            calentados += 1
            if entre_fases is not None:
                entre_fases()
    if calentados:
        print(f"[D171] {calentados} cargador(es) con sus procesos ya en pie, "
              f"en {time.perf_counter() - t0:.2f} s")
    return calentados


def _cerrar_cargadores():
    """D171 — Mata los procesos de carga de los tres cargadores del motor y
    deja los campos en None. Idempotente: los cargadores ya cerrados, los que
    no tienen procesos y los que son None devuelven cero sin quejarse, así que
    llamarla dos veces no es un error.

    Imprime SIEMPRE que cerró algo, y calla cuando no había nada: el recuento es
    lo único que hace observable desde fuera que los procesos se están cerrando,
    y sin él la única forma de saberlo sería contar procesos a mano.

    Los lotes de medición de D167 NO entran: son tensores ya construidos, no un
    cargador, y su DataLoader de un solo uso murió en el arranque con
    num_workers=0."""
    total = 0
    for campo in ("loader_train", "loader_train_aug", "loader_test"):
        total += datos.cerrar_cargador(getattr(motor, campo))
        setattr(motor, campo, None)
    if total:
        print(f"[D171] procesos de carga cerrados: {total}")
    return total


def regenerar_enjambre():
    """Genera el enjambre para el módulo y dataset activos y deja los campos
    de selección en su estado inicial. No fija semilla aquí: generar_enjambre
    ya la fija internamente (§4.5). Construye lo marcado en las casillas de
    Panel 3 del módulo activo (D158)."""
    nombre = estados.app.dataset
    dispositivo = estados.app.dispositivo

    modelos = enjambre.generar_enjambre(
        motor.modulo_activo, nombre, motor.semilla, dispositivo,
        seleccion=motor.seleccion_modulo[motor.modulo_activo])

    # D25 — RuntimeError y no assert: es una guarda, y un assert desaparece
    # con -O. Con selecciones salteadas (D160) sigue valiendo: el id es la
    # posición, y lo que se saltea es la variante.
    for i, m in enumerate(modelos):
        if m["id"] != i:
            raise RuntimeError(
                f"Invariante D25 violada: modelos[{i}]['id'] == {m['id']!r}, "
                f"se esperaba {i} (id debe ser siempre la posición en "
                f"modelos[])")

    motor.modelos = modelos
    motor.modelo_seleccionado = 0
    motor.modelo_hover = None
    # D114 — el enjambre nuevo solo tiene la época cero. Una época inspeccionada
    # heredada del anterior dejaría el deslizador y la clave de la petición en
    # una época que este enjambre no tiene.
    motor.epoca_inspeccionada = 0

    # D50 — el enjambre anterior acaba de dejar de existir: cualquier paquete
    # visual en vuelo se calculó sobre modelos que ya nadie tiene. Se invalida
    # subiendo el token, no parando el hilo (D49).
    estados.incrementar_token_visual()


def reiniciar_enjambre():
    """D16 — 'Reiniciar': pone el enjambre a cero (misma semilla,
    historiales y snapshots limpios) y deja la app en IDLE; el usuario
    decide cuándo entrenar. Solo tiene efecto en PAUSED o CONVERGED: la
    guarda se repite aquí para no pagar la regeneración cuando la
    transición va a ser rechazada por estados.reiniciar()."""
    # En PAUSED/CONVERGED el hilo ya debería estar muerto; si sigue vivo es
    # un bug y queremos verlo, no regenerar los modelos bajo sus pies.
    if motor.hilo is not None and motor.hilo.is_alive():
        estados.notificar(estados.MSG_HILO_OCUPADO)
        return
    if not estados.app.en_estado(estados.PAUSED, estados.CONVERGED):
        return
    regenerar_enjambre()
    estados.reiniciar()


def cambiar_modulo(clave: str):
    """D120 — Cambia el módulo activo y regenera el enjambre para el nuevo.
    Es el motor de los cinco botones de módulo; el cableado de la interfaz va
    aparte, así que hoy nada de la pantalla llama aquí todavía.

    PARAR EL ENTRENAMIENTO SE DELEGA EN detener() Y NO SE HACE A MANO, y es
    deliberado: detener() drena la cola de eventos llamando a
    procesar_eventos(). Un fin de época que el hilo publicara justo antes de
    morir, si no se drena, se aplicaría DESPUÉS de haber regenerado el enjambre
    y escribiría la época vieja sobre el nuevo — un enjambre recién creado, en
    IDLE, diciendo estar en la época 7 sin haber entrenado ninguna.

    EL AVISO SALE SIEMPRE QUE EL CAMBIO TIRE ÉPOCAS ENTRENADAS, no solo cuando
    había entrenamiento en marcha: lo que el alumno pierde es lo mismo en
    RUNNING, en PAUSED y en CONVERGED — el enjambre que estaba mirando. Por eso
    la condición se lee de la época y no del estado.
    """
    if clave == motor.modulo_activo:
        return
    # RuntimeError y no assert: es una guarda, y un assert desaparece con -O.
    # Las cinco claves no se repiten aquí; la lista vive en config.
    if clave not in config.MODULOS_DISPONIBLES:
        raise RuntimeError(
            f"Módulo desconocido: {clave!r}. "
            f"Opciones: {sorted(config.MODULOS_DISPONIBLES)}")

    if estados.app.en_estado(estados.RUNNING):
        detener()
        # NO es redundante con lo que detener() acaba de hacer. detener() NO
        # DEVUELVE NADA: cuando el hilo sigue ocupado avisa con
        # MSG_HILO_OCUPADO y se va con un return desnudo, así que mirar
        # motor.hilo es la única forma de saber si la parada funcionó. Si sigue
        # vivo no se cambia nada y se sale en silencio, porque el aviso ya lo
        # dio detener() y repetirlo solo pisaría su propia notificación.
        if motor.hilo is not None and motor.hilo.is_alive():
            return
    elif motor.hilo is not None and motor.hilo.is_alive():
        # Misma guarda que reiniciar_enjambre(): fuera de RUNNING el hilo
        # debería estar muerto, y si no lo está queremos verlo y no regenerar
        # los modelos bajo sus pies.
        estados.notificar(estados.MSG_HILO_OCUPADO)
        return

    # Se lee ANTES de tocar nada: estados.resetear() pone la época a cero, y a
    # partir de ahí ya no hay forma de saber si el cambio tiró algo entrenado.
    habia_epocas = estados.app.epoca > 0

    # ANTES de escribir el módulo, para que un fallo construyendo el cargador no
    # deje el cambio a medias: con el módulo ya en 'variantes' y el cargador sin
    # construir, el enjambre nuevo reventaría en su primera época contra la
    # guarda de D121. Se construye una sola vez por sesión y se conserva: el
    # cargador no depende del módulo, solo del conjunto de datos.
    if clave == "variantes" and motor.loader_train_aug is None:
        motor.loader_train_aug = datos.crear_loader_aumentado(
            estados.app.dataset, motor.dataset_test, motor.mu, motor.sigma,
            config.BATCH_SIZE_DEFECTO, motor.semilla,
            dispositivo=estados.app.dispositivo,
            n_train=config.N_TRAIN_DEFECTO,
        )
        # D172 — el cargador aumentado nace aquí, fuera de cargar_dataset, así
        # que su calentamiento también. Sin esto, entrar a Variantes con la
        # aplicación en marcha le regalaría sus tres segundos de arranque al
        # primer modelo con aumento de la primera época del módulo nuevo.
        datos.calentar_cargador(motor.loader_train_aug)

    motor.modulo_activo = clave
    regenerar_enjambre()
    estados.resetear()

    if habia_epocas:
        estados.notificar(estados.MSG_MODULO_CAMBIADO)


# ── Cambio de conjunto de datos (§3.1 — D178) ───────────────────────────────

def pedir_dataset(nombre: str):
    """D178 — ANOTA la petición del desplegable de conjunto de datos y avisa;
    NO carga nada. La carga la hace procesar_cambio_dataset en el fotograma
    siguiente.

    POR QUÉ EN DOS TIEMPOS. Cargar un conjunto tarda unos diez segundos con
    EMNIST-Letters: el escaneo del carrete (3,05 s, I10), la carga y el
    arranque de los procesos de carga (D172). Desde D118 los callbacks corren
    en el hilo del bucle de dibujo, así que hacerlo aquí congelaría la ventana
    SIN QUE NADA EN PANTALLA DIGA POR QUÉ: el alumno vería la interfaz muerta
    diez segundos y pensaría que el programa se colgó. Anotando la petición y
    avisando, el fotograma en curso termina de dibujarse CON el aviso puesto, y
    la congelación empieza después, ya explicada.

    NO TOCA ESTADOS, NI EL TOKEN VISUAL, NI LOS HILOS, NI LOS CARGADORES. Todo
    eso es trabajo de procesar_cambio_dataset. Esta función solo escribe un
    campo y una notificación, que es lo que un callback puede permitirse hacer.

    PEDIR EL QUE YA ESTÁ CARGADO NO ES UN ERROR y no avisa: el desplegable
    puede reabrirse y volver a elegir lo mismo, y eso no debe tirar el
    enjambre ni sacar un aviso de carga que no va a ocurrir. Deja el campo en
    None para no dejar pendiente una petición vacía.

    D189 — PEDIR UNO AL QUE LE FALTA UN PAQUETE NO ANOTA NADA: avisa con
    MSG_DATASET_NO_DISPONIBLE, escribe en la consola el paquete y el comando
    que lo instala, y vuelve, sin aviso de carga. El desplegable vuelve solo
    al conjunto vigente, porque ui._sincronizar_combo_dataset compara contra el
    widget. Se usa datos.paquete_que_falta y no datos.disponibilidad, que
    construye el conjunto y tardaría dentro del callback.
    """
    # RuntimeError y no assert: es una guarda, y un assert desaparece con -O.
    # La lista de nombres vive en config y no se repite aquí.
    if nombre not in config.DATASETS_DISPONIBLES:
        raise RuntimeError(
            f"Conjunto de datos desconocido: {nombre!r}. "
            f"Opciones: {list(config.DATASETS_DISPONIBLES)}")

    if nombre == estados.app.dataset:
        motor.dataset_pendiente = None
        return

    paquete = datos.paquete_que_falta(nombre)            # D189
    if paquete is not None:
        estados.notificar(estados.MSG_DATASET_NO_DISPONIBLE.format(
            nombre=nombre, paquete=paquete))
        datos.avisar_paquete_que_falta(nombre, paquete)
        return

    motor.dataset_pendiente = nombre
    estados.notificar(estados.MSG_CARGANDO_DATASET.format(nombre=nombre))


def procesar_cambio_dataset(entre_fases=None):
    """D178 — Atiende la petición que pedir_dataset dejó anotada: carga el
    conjunto, regenera el enjambre y reinicia el estado. La llama main.py como
    PRIMERA línea del bucle, antes de run_callbacks, para que entre el clic y
    la carga se haya dibujado un fotograma entero con el aviso.

    EL CAMPO SE VACÍA ANTES DE HACER NADA MÁS, y es deliberado: si la carga
    falla, la excepción sube con la petición ya consumida. Vaciándolo después,
    un conjunto que reviente al cargarse lo volvería a intentar en CADA
    fotograma, y lo que el alumno vería sería una catarata de trazas idénticas
    en vez de una.

    LA MECÁNICA DE PARADA ES LA DE cambiar_modulo (D120), por los mismos
    motivos: parar se delega en detener(), que drena la cola de eventos, para
    que un fin de época publicado justo antes de morir no se aplique sobre el
    enjambre nuevo. detener() no devuelve nada, así que mirar motor.hilo es la
    única forma de saber si la parada funcionó.

    D189 — OBTENER EL CONJUNTO VA LO PRIMERO, Y SI FALLA SE AVISA EN VEZ DE
    CERRAR. D178 dejaba que la excepción cerrara el programa con su traza
    porque un fallo de carga dejaba la aplicación a medias: el nombre nuevo
    escrito en estados.app.dataset y los cargadores del conjunto anterior.
    D189 lo evita obteniendo el conjunto, con su descarga si hace falta, antes
    de tocar nada: antes de detener el entrenamiento, de escribir el nombre y
    de cerrar los cargadores. SOLO ESA LLAMADA VA PROTEGIDA, Y SOLO CUANDO
    DESCARGA: si los archivos del conjunto no estaban en disco (datos.en_disco)
    y la llamada lanza, es una descarga fallida, que se explica en la consola
    sin traza, se avisa con MSG_DATASET_SIN_DESCARGA y deja la aplicación como
    estaba. Si estaban y aun así lanza, no es un fallo previsto: la excepción
    sube y cierra con la traza, como en D178, igual que cualquier fallo de todo
    lo demás. El precio es construir el conjunto una vez más, porque
    cargar_dataset vuelve a llamar a obtener_dataset.

    D189 — DETRÁS DE LA OBTENCIÓN SE DIBUJA UN FOTOGRAMA (entre_fases, D185),
    antes del primero de cargar_dataset: obtener el conjunto tarda segundos en
    SVHN y minutos si hay que descargarlo.

    EL AVISO DE ÉPOCAS PERDIDAS ES EL MISMO CRITERIO DE D120: sale siempre que
    el cambio tire épocas entrenadas, en RUNNING, en PAUSED o en CONVERGED,
    porque lo que el alumno pierde es lo mismo en los tres — el enjambre que
    estaba mirando. Por eso la condición se lee de la época y no del estado.
    """
    if motor.dataset_pendiente is None:
        return

    nombre = motor.dataset_pendiente
    motor.dataset_pendiente = None

    # D189 — LO PRIMERO, antes de detener, de escribir el nombre y de cerrar
    # cargadores; ver el docstring. Solo esta llamada va protegida, y solo si
    # descarga.
    descarga = not datos.en_disco(nombre)
    try:
        datos.obtener_dataset(nombre, notificar_descarga=estados.notificar)
    except Exception as e:
        if not descarga:
            raise
        print(config.TEXTO_CONSOLA_DESCARGA_FALLIDA.format(
            nombre=nombre, detalle=requisitos.detalle_en_una_linea(e)))
        estados.notificar(
            estados.MSG_DATASET_SIN_DESCARGA.format(nombre=nombre))
        return
    if entre_fases is not None:
        entre_fases()                    # D185, D189

    if estados.app.en_estado(estados.RUNNING):
        detener()
        # Si el hilo sigue vivo no se cambia nada y se sale en silencio: el
        # aviso ya lo dio detener() y repetirlo pisaría su notificación.
        if motor.hilo is not None and motor.hilo.is_alive():
            return
    elif motor.hilo is not None and motor.hilo.is_alive():
        # Fuera de RUNNING el hilo debería estar muerto; si no lo está,
        # queremos verlo y no regenerar los modelos bajo sus pies.
        estados.notificar(estados.MSG_HILO_OCUPADO)
        return

    # Se lee ANTES de tocar nada: estados.resetear() pone la época a cero, y a
    # partir de ahí ya no hay forma de saber si el cambio tiró algo entrenado.
    habia_epocas = estados.app.epoca > 0

    estados.app.dataset = nombre
    cargar_dataset(entre_fases)          # D185 — ver cargar_dataset
    regenerar_enjambre()
    estados.resetear()

    if habia_epocas:
        estados.notificar(estados.MSG_BARRA_DETENIDA)


# ── El dado de la semilla (§3.1 — D187) ─────────────────────────────────────

def pedir_semilla():
    """D187 — ANOTA una semilla nueva para el dado de la barra global y avisa;
    NO rehace nada. Lo hace procesar_cambio_semilla en el fotograma siguiente,
    por lo mismo que pedir_dataset (D178): rehacer los cargadores tarda unos
    segundos, y el aviso tiene que llegar a dibujarse antes.

    SOLO EN IDLE. Fuera de IDLE no hace nada: cambiar la semilla a mitad de un
    experimento tiraría lo entrenado, y para cambiarla después de uno se
    reinicia primero. El botón está deshabilitado fuera de IDLE, pero
    deshabilitar no bloquea la interacción en Dear PyGui (I27), así que la
    barrera es esta. Tampoco hace nada si el hilo de entrenamiento sigue vivo.

    LA SEMILLA SALE DE random, EL DE PYTHON, Y NO DE torch: elegirla no debe
    consumir el generador global de torch, que es el estado que la semilla
    existe para fijar. Se repite hasta que sea distinta de la actual, para que
    el clic siempre cambie algo."""
    if not estados.app.en_estado(estados.IDLE):
        return
    if motor.hilo is not None and motor.hilo.is_alive():
        return
    nueva = motor.semilla
    while nueva == motor.semilla:
        nueva = random.randint(config.SEMILLA_MIN, config.SEMILLA_MAX)
    motor.semilla_pendiente = nueva
    estados.notificar(estados.MSG_SEMILLA_NUEVA.format(semilla=nueva))


def procesar_cambio_semilla(entre_fases=None):
    """D187 — Atiende la semilla que pedir_semilla dejó anotada: la escribe,
    rehace los cargadores y regenera el enjambre. La llama main.py al principio
    del bucle, justo detrás de procesar_cambio_dataset y antes de
    run_callbacks, por lo mismo que aquélla: entre el clic y el trabajo se ha
    dibujado un fotograma con el aviso.

    EL CAMPO SE VACÍA ANTES DE NADA, como en procesar_cambio_dataset: si algo
    falla, la petición no se reintenta en cada fotograma.

    SI YA NO ESTAMOS EN IDLE, O EL HILO SIGUE VIVO, SE DESCARTA Y SE AVISA. El
    caso es pulsar el dado y Entrenar dentro del mismo fotograma: run_callbacks
    ejecuta los dos, el segundo arranca el entrenamiento, y regenerar ahora
    tiraría el enjambre bajo los pies del hilo.

    QUÉ SE REHACE Y QUÉ NO. La semilla fija la inicialización de los modelos
    (generar_enjambre la siembra) y el barajado de loader_train
    (datos.crear_dataloaders): por eso se rehacen los cargadores —en Variantes
    también el aumentado, que datos.preparar_loaders reconstruye con la semilla
    nueva— y el enjambre. NO se rehacen el carrete, que no depende de la
    semilla, ni los lotes de medición, que usan siempre SEMILLA_DEFECTO
    (D188)."""
    if motor.semilla_pendiente is None:
        return

    nueva = motor.semilla_pendiente
    motor.semilla_pendiente = None

    if (not estados.app.en_estado(estados.IDLE)
            or (motor.hilo is not None and motor.hilo.is_alive())):
        estados.notificar(estados.MSG_CAMBIO_IGNORADO)
        return

    anterior = motor.semilla
    motor.semilla = nueva
    _preparar_cargadores(entre_fases)
    _calentar_cargadores(entre_fases)
    regenerar_enjambre()
    estados.resetear()
    print(f"[semilla] {anterior} → {nueva}")


# ── Hilo de entrenamiento (§4.0.c — D19, D30, D31) ──────────────────────────

def _bucle_entrenamiento(evento_parada):
    """Cuerpo del hilo de entrenamiento (D19). D31: NO escribe en estados.app
    ni llama a dpg jamás. Lee estados.app una sola vez antes del bucle para
    copiar a locales; a partir de ahí solo escribe en motor.modelos y publica
    en cola_eventos. Toda transición de estado y todo dpg ocurren en
    procesar_eventos(), en el hilo principal."""
    epoca = estados.app.epoca
    epocas_max = estados.app.epocas_max      # copia local: cambiarlo a medio
    dispositivo = estados.app.dispositivo    # entrenamiento no tiene efecto

    try:
        while not evento_parada.is_set():
            # Comprobación AL INICIO, no al final: un enjambre ya terminal
            # (p.ej. 'Continuar' tras una carrera fin/parada) no debe
            # incrementar epoca sin que ningún historial crezca — eso rompe
            # el invariante epoca == len(historial) por la otra punta.
            if enjambre.enjambre_terminado(motor.modelos):
                cola_eventos.put(("terminado",))
                break

            previo = _capturar_estado_modelos()

            enjambre.avanzar_enjambre(
                motor.modelos, motor.loader_train, motor.loader_test,
                motor.loader_train_aug, dispositivo, epocas_max,
                evento_parada=evento_parada,
                lotes_medicion=motor.lotes_medicion)

            if evento_parada.is_set():
                _revertir_epoca_abortada(previo)
                break

            epoca += 1
            cola_eventos.put(("epoca_fin", epoca))
    except Exception as e:
        # Sin esto, un fallo (p.ej. MemoryError en CPU, que el except
        # RuntimeError de avanzar_enjambre no atrapa — ver nota ⚠️ de
        # PROGRESO) mata el hilo daemon y deja la app en RUNNING para
        # siempre, con el traceback perdido en consola.
        import traceback
        traceback.print_exc()
        cola_eventos.put(("error", repr(e)))


def _capturar_estado_modelos():
    """Foto de los campos que avanzar_enjambre muta en una época (D30). No
    basta len(historial): los criterios de §3.4 escriben también
    contador_conv, estado, motivo y epoca_final."""
    return [{"n": len(m["historial"]), "contador_conv": m["contador_conv"],
             "estado": m["estado"], "motivo": m["motivo"],
             "epoca_final": m["epoca_final"]} for m in motor.modelos]


def _revertir_epoca_abortada(previo):
    """D30 — restaura el invariante 'todos los modelos llevan el mismo número
    de épocas completadas'. avanzar_enjambre entrena en serie: al parar a
    media época unos ya la completaron y otros no. Se descartan historial y
    snapshots de esas épocas y se restauran los otros cuatro campos — un
    modelo que cruzó a terminal en la época abortada quedaría muerto por una
    época inexistente, y contador_conv inflado adelantaría la convergencia.

    Coste aceptado: se tira una medición ya calculada y los pesos quedan un
    paso adelantados respecto al historial, misma clase de coste que D19. A
    cambio se conserva la comparación controlada de §5.2/D23."""
    descartadas_por_modelo = []
    for modelo_dict, p in zip(motor.modelos, previo):
        descartadas = [h["epoca"] for h in modelo_dict["historial"][p["n"]:]]
        del modelo_dict["historial"][p["n"]:]
        # snapshots es un dict indexado por época 1-indexed (enjambre.py:340)
        snapshots_borrados = [k for k in modelo_dict["snapshots"] if k > p["n"]]
        for e in snapshots_borrados:
            del modelo_dict["snapshots"][e]
        modelo_dict["contador_conv"] = p["contador_conv"]
        modelo_dict["estado"]        = p["estado"]
        modelo_dict["motivo"]        = p["motivo"]
        modelo_dict["epoca_final"]   = p["epoca_final"]
        descartadas_por_modelo.append((modelo_dict["id"], descartadas,
                                       snapshots_borrados))

    # Instrumentación en producción (§4.0.c.1): barata y hace observable el
    # invariante de D30 en vivo, no solo inferible por longitudes iguales —
    # una parada que no revierte nada también da longitudes iguales.
    print(f"[D30] descartadas={[d for _, d, _ in descartadas_por_modelo]} "
          f"snapshots={[s for _, _, s in descartadas_por_modelo]}")


def arrancar_hilo() -> bool:
    """Lanza el hilo de entrenamiento. Guarda dura: nunca dos hilos vivos —
    escribirían motor.modelos a la vez."""
    if motor.hilo is not None and motor.hilo.is_alive():
        estados.notificar(estados.MSG_HILO_OCUPADO)
        return False
    motor.evento_parada = threading.Event()
    motor.hilo = threading.Thread(target=_bucle_entrenamiento,
                                  args=(motor.evento_parada,), daemon=True)
    motor.hilo.start()
    return True


def detener_hilo() -> bool:
    """Pide la parada y espera al hilo. Cronometra el join para verificar los
    ~112 ms de D19. Deja motor.hilo en None solo si el hilo murió de verdad:
    un hilo vivo tras el timeout sigue escribiendo motor.modelos y perderlo
    de vista sería peor que reportarlo."""
    if motor.hilo is None or not motor.hilo.is_alive():
        motor.hilo = None
        return True

    t0 = time.perf_counter()
    motor.evento_parada.set()
    motor.hilo.join(timeout=config.TIMEOUT_JOIN_HILO_S)
    dt = time.perf_counter() - t0

    if motor.hilo.is_alive():
        print(f"[hilo] ADVERTENCIA: sigue vivo tras {dt:.3f} s "
              f"(timeout={config.TIMEOUT_JOIN_HILO_S} s)")
        return False

    print(f"[hilo] parada en {dt * 1000:.0f} ms")
    motor.hilo = None
    return True


# Los retornos de arrancar_hilo/detener_hilo NO se ignoran: quedar en RUNNING
# sin hilo, o en PAUSED con un hilo vivo escribiendo motor.modelos, son los dos
# estados que estas guardas existen para impedir.

def iniciar():
    """IDLE → RUNNING. Transición primero, sin esperar al arranque del hilo:
    la etiqueta del botón la repinta ui.sincronizar_controles() en el frame
    siguiente (~16 ms), no esta llamada (D44)."""
    estados.iniciar_entrenamiento()
    if not arrancar_hilo():
        estados.detener()          # revertir: nada de RUNNING vacío


def continuar():
    """PAUSED → RUNNING."""
    estados.continuar()
    if not arrancar_hilo():
        estados.detener()


def detener():
    """RUNNING → PAUSED. Parada primero: no queremos quedar en PAUSED con el
    hilo todavía corriendo."""
    if not detener_hilo():
        estados.notificar(estados.MSG_HILO_OCUPADO)
        return                     # sigue en RUNNING: refleja la realidad
    procesar_eventos()             # drena un ('terminado',) pendiente
    # Esta llamada NO está por frescura, está por la máquina de estados: si el
    # hilo publicó ('terminado',) antes de morir hay que consumirlo MIENTRAS
    # seguimos en RUNNING, porque estados.converger() solo transiciona desde
    # ahí; dejarlo al frame siguiente lo encontraría en PAUSED y la app se
    # quedaría en PAUSED debiendo estar en CONVERGED.
    #
    # Que NO estén aquí procesar_paquetes() ni sincronizar_peticion_visual()
    # es DELIBERADO, no un descuido: D56 rige el render loop y solo el render
    # loop. El canal visual no tiene esa restricción — la comparación de clave
    # es idempotente y el frame siguiente drena y publica 16 ms después.
    # Copiar aquí las otras dos llamadas sería copiar la forma sin la razón.
    estados.detener()              # mientras seguimos en RUNNING


def procesar_eventos():
    """Drena cola_eventos en el hilo principal. Único sitio donde el
    entrenamiento toca estados.app o dispara transiciones (D31)."""
    while True:
        try:
            evento = cola_eventos.get_nowait()
        except queue.Empty:
            break

        if evento[0] == "epoca_fin":
            estados.app.epoca = evento[1]
            # D115 — una de las dos llamadas, y ninguna sobra: ver el docstring
            # de _seguir_epoca_actual.
            _seguir_epoca_actual()
            _imprimir_epoca(evento[1])
        elif evento[0] == "terminado":
            msg = _motivo_terminacion()
            if msg is not None:
                estados.notificar(msg)
            estados.converger()
        elif evento[0] == "error":
            estados.notificar(estados.MSG_ERROR_HILO)
            estados.detener()


def _imprimir_epoca(epoca: int):
    """Métricas por modelo leídas del historial del propio modelo — fuente
    correcta por el corolario de D25: el retorno de avanzar_enjambre salta los
    inactivos y no está alineado ni por índice ni por longitud.

    Se indexa por número de época (historial[epoca-1]), no por historial[-1]:
    si se drena más de un evento 'epoca_fin' de golpe, historial[-1] ya es la
    última época entrenada y las tres cabeceras saldrían con los mismos
    números. Un modelo muerto antes de esta época tiene el historial más corto
    y cae al último registro que sí tiene, marcado con †."""
    print(f"── época {epoca} " + "─" * 46)
    for m in motor.modelos:
        if not m["historial"]:
            print(f"  [{m['id']}] {m['etiqueta']:<14} sin épocas          "
                  f"          estado={m['estado']}")
            continue
        if len(m["historial"]) >= epoca:
            h, marca = m["historial"][epoca - 1], " "
        else:
            h, marca = m["historial"][-1], "†"
        print(f"  [{m['id']}] {m['etiqueta']:<14}{marca}"
              f"J_train={h['J_train']:.4f}  J_test={h['J_test']:.4f}  "
              f"acc={h['accuracy_test']:.4f}  {h['tiempo_epoca_s']:5.1f}s  "
              f"estado={m['estado']}")


def _motivo_terminacion():
    """Deriva el motivo del fin leyendo el estado de los modelos. Devuelve None
    cuando algún modelo convergió de verdad: eso no necesita aviso."""
    est = [m["estado"] for m in motor.modelos]
    if all(e == "divergente" for e in est):
        return estados.MSG_TODOS_DIVERGIERON
    if any(e == "no_convergido" for e in est):
        return estados.MSG_EPOCAS_MAX
    return None


# ── Lo que el motor expone a la rejilla (§4.3.b(4b)) ────────────────────────
# Dos lecturas, ninguna escritura. Viven aquí y no en ui.py porque la frontera
# del proyecto es ui → app → estados: la interfaz pregunta, el motor responde.

# Caché del fondo del carrete. La CLAVE ES LA PAREJA (dataset, índice), nunca
# el índice a secas — ver el porqué en el docstring de fondo_carrete.
_fondo_cache_clave = None
_fondo_cache_valor = None


def fondo_imagen_carrete(idx: int):
    """D110 — el fondo de UNA imagen del carrete, la de índice `idx` y no la
    activa: desnormalizado y recortado a [0,1], listo para `visual.rgba_celda`.
    Devuelve None, sin lanzar, si esa entrada del carrete es None (D52).

    La llama ui.py en dos sitios: al poblar el carrete, una vez por clase, y
    en cada celda de la rejilla que se repinta, con la imagen de su mapa
    (D183). SIGUE SIN CACHÉ porque solo corre cuando una celda se repinta y la
    imagen es pequeña.

    ⚠️ ES EL ÚNICO SITIO DE ESTE ARCHIVO QUE DESNORMALIZA. `fondo_carrete`
    delega aquí y se queda solo con su caché y sus guardas. Dos llamadas
    idénticas a `datos.tensor_a_fondo` serían dos fórmulas que hoy dan lo
    mismo, que es la forma en que una se queda atrás cuando la otra cambia.

    Guarda de rango con RuntimeError y no assert (los assert desaparecen con
    `python -O`): un índice fuera del carrete no fallaría aquí, sino como un
    IndexError en el bucle de dibujo y sin decir de dónde viene.
    """
    n = len(motor.imagenes_carrete) if motor.imagenes_carrete else 0
    if not isinstance(idx, int) or idx < 0 or idx >= n:
        raise RuntimeError(
            f"fondo_imagen_carrete: índice {idx!r} fuera del carrete vigente, "
            f"que tiene {n} imagen(es) — válidos 0..{n - 1}.")
    imagen = motor.imagenes_carrete[idx]
    if imagen is None:
        return None
    return datos.tensor_a_fondo(imagen, motor.mu, motor.sigma)


def fondo_carrete():
    """Devuelve el fondo de la imagen ACTIVA del carrete, ya desnormalizado y
    recortado a [0,1], listo para `visual.rgba_celda`: float32 contiguo, (H,W)
    en los datasets de un canal y (H,W,3) en SVHN.

    Devuelve **None**, sin lanzar, cuando la entrada del carrete en el índice
    activo es None. Eso no es un error: es D52 —`generar_carrete` deja None en
    la clase que se quedó sin candidatos— y la decisión de qué pintar entonces
    es de quien pinta, no de esta función.

    CACHÉ, y por qué hace falta. La conversión es idéntica para las OCHO celdas
    del enjambre —todas comparten la misma imagen— y se repetiría en cada
    frame mientras la imagen no cambie. Sin caché, eso son ocho
    desnormalizaciones por frame de una imagen que no se ha movido.

    ⚠️ LA CLAVE ES (dataset, índice), NO el índice a secas. Cachear solo por el
    índice tiene un fallo MUDO: al cambiar de dataset conservando el índice
    activo —que es lo normal, porque `regenerar_enjambre` lo deja en 0— la
    caché devolvería el fondo del dataset ANTERIOR. Y no se notaría: sería una
    imagen perfectamente plausible, del tamaño correcto, simplemente de otro
    conjunto. El dataset se lee de `estados.app`, que es su única fuente de
    verdad.
    """
    global _fondo_cache_clave, _fondo_cache_valor

    if motor.imagenes_carrete is None:
        return None

    idx = motor.imagen_activa_idx
    imagen = motor.imagenes_carrete[idx]
    if imagen is None:
        return None

    clave = (estados.app.dataset, idx)
    if clave == _fondo_cache_clave:
        return _fondo_cache_valor

    _fondo_cache_valor = fondo_imagen_carrete(idx)
    _fondo_cache_clave = clave
    return _fondo_cache_valor


def firma_enjambre():
    """Identidad ESTRUCTURAL del enjambre, como tupla, o None si todavía no hay
    enjambre. La rejilla la compara contra la que tenía para saber cuándo hay
    que **reconstruirse** —rehacer texturas y rectángulos—, frente a cuándo
    basta con **repintar**, que es lo que decide la clave triple de D73.

    Los seis campos, y para qué sirve cada uno:

    - **módulo activo**. Entra aunque dos módulos puedan tener el mismo número
      de modelos: el color de cada celda sale del esquema de §11, que es POR
      MÓDULO, y §4.3.b(4c) lo va a necesitar. Sin este campo, pasar de
      `pooling` a `kernel` —tres modelos los dos— dejaría los colores del
      módulo anterior.
    - **número de modelos**. Cambia con el módulo y con el cap de hardware, y
      es lo que determina cuántas celdas hay.
    - **tupla de ids**. Redundante con el número solo mientras los ids sean
      0..n-1 (D25); se incluye para que deje de ser una suposición el día que
      un módulo no los numere así.
    - **lado nativo de las imágenes del carrete**. Cambia con el DATASET —28 en
      Fashion-MNIST, MNIST y EMNIST-Letters; 32 en SVHN— y obliga a rehacer las
      texturas dinámicas, cuyas dimensiones **quedan fijas al crearlas**. Sin
      este campo, cambiar de Fashion-MNIST a SVHN dejaría texturas de 28×28
      recibiendo 32×32 valores.
    - **tupla de variantes** (D160), el índice de cada modelo en la tabla de
      su módulo. Los ids son siempre 0..n-1, así que no distinguen QUÉ modelos
      hay, y el color de cada celda sale de la variante. El caso que lo exige:
      Variantes en CPU, al pasar de AE+BN a las tres palancas, hay cuatro
      modelos con ids 0..3 antes y después —V0, V1, V2, V4 y luego V0..V3—, y
      sin este campo la firma no cambiaría y la cuarta celda se quedaría con
      el color de V4. Va el QUINTO y no antes porque ui.py lee el lado por
      posición.
    - **conjunto de datos** (D178). Va el SEXTO, al final, por el mismo motivo
      que la tupla de variantes fue la quinta: el único sitio que lee la firma
      por posición es el lado, y añadir al final no lo mueve.

      ⚠️ EL CASO QUE LO EXIGE ES UN FALLO MUDO, y no está en la rejilla sino en
      Panel 4. Pasar de Fashion-MNIST a EMNIST-Letters en el MISMO módulo y en
      IDLE no cambiaba ninguno de los cinco campos anteriores: mismo módulo,
      mismos modelos, mismos ids, mismas variantes, y lado 28 los dos. La
      clave de repintado de Panel 4 (D177) se construye sobre esta firma, así
      que no se movía, y la pestaña de accuracy y parámetros se quedaba
      enseñando los de Fashion-MNIST —10 salidas y FC(64)— con EMNIST cargado,
      que tiene 26 y FC(128). Números plausibles, del modelo equivocado, sin
      ningún error que mirar.

      EFECTO ACEPTADO: la rejilla del enjambre se rehace en CADA cambio de
      conjunto, aunque el lado no cambie. Es trabajo de más —texturas y
      rectángulos nuevos— por el camino que los cinco botones de módulo ya
      ejercitan desde D124, y el conjunto no cambia sesenta veces por segundo:
      cambia cuando el alumno lo elige, y esa operación ya tarda segundos.

    El lado se toma de la PRIMERA entrada NO None del carrete, no de la activa:
    la activa puede ser None por D52, y la firma no puede depender de qué
    imagen esté seleccionada — sería confundir estructura con contenido.

    ⚠️ REINICIAR **NO** CAMBIA LA FIRMA, y es correcto. `regenerar_enjambre`
    crea modelos NUEVOS pero con los mismos ids, el mismo recuento y el mismo
    lado, así que la rejilla **no se rehace**. Lo único que cambia es el
    CONTENIDO de las celdas —los mapas vuelven a no existir—, y de eso se ocupa
    la clave triple de D73, cuyo token de vigencia visual sí se incrementa al
    reiniciar.
    """
    if not motor.modelos:
        return None

    lado = None
    if motor.imagenes_carrete:
        for imagen in motor.imagenes_carrete:
            if imagen is not None:
                lado = int(imagen.shape[-1])
                break

    return (motor.modulo_activo,
            len(motor.modelos),
            tuple(m["id"] for m in motor.modelos),
            lado,
            tuple(m["variante"] for m in motor.modelos),
            estados.app.dataset)


# ── Petición visual (§4.2.c.2 — D47(d), D48, D51, D52) ──────────────────────

def solicitar_visual():
    """Ensambla la petición visual del estado ACTUAL del motor y la publica en
    visualizador.cola_peticiones como (token, peticion) — D47(d): el token va
    FUERA del NamedTuple, para que el hilo lo transporte de vuelta sin tener
    que interpretarlo.

    Ni arranca ni para el hilo visual (D49), ni consume paquetes: solo
    construye y publica. Quién la llama y con qué cadencia es §4.2.c.3, y por
    eso HOY NADIE LA LLAMA — publicar sin consumidor llenaría la cola.

    Época efectiva POR MODELO (D48). snapshots[epoca] no existe para un modelo
    ya terminado: _purgar_snapshots_posteriores borra las claves a partir de
    su época final (enjambre.py:494). Esos modelos NO se excluyen de la
    petición — la celda de un convergido debe verse CONGELADA en su último
    estado sano, no en negro. El panel sirve para comparar trayectorias, y un
    hueco negro se lee como "esta celda falló", que es una cosa distinta de
    "este modelo terminó antes que los otros".

    Quien clampa es el hilo principal, no el visual: la petición tiene que
    llegar autocontenida (D41), y hacer que el hilo razone sobre qué épocas
    existen le devolvería el conocimiento del enjambre que D41 le quitó.
    """
    global _ultima_epoca_efectiva

    idx = motor.imagen_activa_idx
    imagen = motor.imagenes_carrete[idx]

    # D52 — esto no es un error, es que no hay nada que dibujar:
    # generar_carrete deja None en el índice de una clase que se quedó sin
    # candidatos (datos.py:267). Se avisa por consola y se vuelve, sin
    # excepción y sin publicar.
    if imagen is None:
        print(f"[visual] carrete sin imagen en idx={idx}: no hay nada que "
              f"dibujar, no se publica petición (D52).")
        return

    # D114 — la época INSPECCIONADA, siempre y sin ramas: un solo camino de
    # código para la época en vivo y para la rebobinada. En RUNNING las dos
    # coinciden porque _seguir_epoca_actual ya las igualó.
    epoca = motor.epoca_inspeccionada

    entradas = []
    efectivas = {}
    for modelo_dict in motor.modelos:
        id_modelo = modelo_dict["id"]
        # D58 — COPIA DEL ÍNDICE, no alias. El hilo de entrenamiento inserta
        # y borra en este mismo dict mientras el principal lo recorre
        # (enjambre.py:368, enjambre.py:509 y app.py:242), y de ahí salían las
        # dos ventanas de I14: la iteración del clamp podía morir con
        # "dictionary changed size during iteration", y el subíndice de lectura
        # con KeyError si la purga borraba la clave elegida entre una cosa y la
        # otra. Una sola copia cierra las dos porque las dos tienen una sola
        # causa — a partir de aquí `snapshots` es un objeto local que ningún
        # otro hilo conoce.
        #
        # Se copia el ÍNDICE, NO los pesos: los valores siguen siendo las
        # mismas referencias a los state_dict ya clonados en CPU, un puntero
        # por snapshot. Por eso esto NO contradice el comentario del state_dict
        # en el append de EntradaModelo, más abajo: aquel prohíbe duplicar el
        # enjambre entero, y aquí no se duplica ni un tensor.
        #
        # Residuo declarado: la copia no elimina el desfase temporal, lo vuelve
        # INOFENSIVO. Si la purga borra un snapshot justo después de copiar,
        # seguiremos mostrando ese estado UNA vez; en el divergente por NaN esa
        # celda sale calculada sobre pesos corruptos, cae en la captura por
        # modelo de D42 y queda vacía con aviso. El arreglo convierte "puede
        # matar la aplicación" en "puede pintar una celda rara una vez".
        #
        # No quitar el .copy() por parecer redundante: sin él vuelve I14, y
        # experimentos/verificar_carrera_snapshots.py lo denuncia.
        snapshots = modelo_dict["snapshots"].copy()

        # Guarda dura de D48. Todo modelo nace con snapshots[0] (_crear_modelo,
        # enjambre.py:61), así que llegar aquí con el dict vacío significa que
        # alguien lo vació y hay un bug aguas arriba. Sin esta guarda el max()
        # de abajo lanzaría ValueError("max() arg is an empty sequence"), que
        # no dice de QUÉ modelo se trata — inservible con ocho celdas en
        # pantalla.
        if not snapshots:
            raise RuntimeError(
                f"solicitar_visual: el modelo id={id_modelo} "
                f"({modelo_dict['etiqueta']!r}) no tiene ni un snapshot. Todo "
                f"modelo nace con snapshots[0] (D22), así que esto es un bug "
                f"de quien los purgó, no un estado alcanzable.")

        # El generador no puede quedar vacío: la clave 0 solo desaparece si
        # desaparecen todas (el corte de _purgar_snapshots_posteriores borra
        # k >= corte, nunca un hueco intermedio), y ese caso lo atrapa la
        # guarda de arriba. Con snapshots[0] presente y epoca >= 0, siempre
        # hay al menos un candidato.
        epoca_efectiva = max(k for k in snapshots if k <= epoca)
        efectivas[id_modelo] = epoca_efectiva

        entradas.append(visualizador.EntradaModelo(
            id=id_modelo,
            arquitectura=modelo_dict["arquitectura"],
            # Referencia al snapshot, no copia: son clones en CPU creados una
            # vez y nunca mutados (D41), y copiarlos aquí duplicaría el
            # enjambre entero en cada época.
            state_dict=snapshots[epoca_efectiva],
        ))

    # Sustitución completa, nunca update(): ver el comentario de
    # _ultima_epoca_efectiva. Se escribe aquí, con todas las entradas ya
    # construidas, para que una petición abortada por la guarda de arriba no
    # deje el caché a medias describiendo un enjambre que nunca se publicó.
    _ultima_epoca_efectiva = efectivas

    peticion = visualizador.PeticionVisual(
        epoca=epoca,
        imagen=imagen,
        imagen_idx=idx,
        # D35 — etiqueta VERDADERA de la imagen, una sola para todo el
        # enjambre. etiquetas_carrete es list(range(n_clases)) y hoy coincide
        # con el índice, pero se lee de ahí en vez de asumirlo: el día que el
        # carrete deje de ser una imagen por clase, esto sigue siendo cierto.
        clase_objetivo=motor.etiquetas_carrete[idx],
        modelo_seleccionado=motor.modelo_seleccionado,
        modelos=tuple(entradas),
    )

    # La clave se lee AQUÍ, en el último momento, y no al principio de la
    # función: entre la lectura y el put() no hay nada que pueda invalidarla,
    # porque solicitar_visual corre entera en el hilo principal, que es el
    # único que escribe sus cuatro campos.
    #
    # D76 — se publica la ClaveVisual ENTERA, con los mismos cuatro valores que
    # sincronizar_peticion_visual guarda en _ultima_clave_visual. Ésa es la
    # clave que volverá con el paquete y la que procesar_paquetes comparará.
    visualizador.cola_peticiones.put((
        visualizador.ClaveVisual(
            token=estados.app.token_visual,
            # D114 — la inspeccionada, igual que en sincronizar_peticion_visual.
            # Leerla aquí de una fuente y allí de otra es el caso mudo del
            # precio de D108: las dos claves no coincidirían nunca.
            epoca=motor.epoca_inspeccionada,
            modelo_seleccionado=motor.modelo_seleccionado,
            imagen_idx=motor.imagen_activa_idx),
        peticion))


def sincronizar_peticion_visual():
    """D54 — CADENCIA. Una petición por CLAVE, no una por frame: la clave es
    (token_visual, epoca, modelo_seleccionado, imagen_idx) —el tercer campo lo
    añade D75 y el cuarto D108, ver el cuerpo— y solo se publica cuando cambia. El render
    loop llama a esto 60 veces por segundo, pero una época dura segundos, así
    que sin la clave se publicarían cientos de peticiones idénticas por época y
    el hilo visual se pasaría la vida drenando y descartando.

    La clave se actualiza SIEMPRE, aunque solicitar_visual aborte sin publicar
    por D52 (carrete sin imagen en el índice activo). Si solo se actualizara al
    publicar de verdad, el aviso de consola de D52 saldría 60 veces por segundo
    en vez de una por época — un fallo legible convertido en ruido ilegible.

    Que la clave lleve el TOKEN y no solo la época es lo que hace que Reiniciar
    se note: reiniciar no cambia la época (vuelve a 0, que puede ser el valor
    que ya había), pero sí incrementa el token (D50). Comparar solo por época
    no detectaría esa invalidación.

    D114 — la época de la clave es la INSPECCIONADA, no la del entrenamiento:
    es lo que hace que mover el deslizador temporal publique una petición."""
    global _ultima_clave_visual

    # D115 — PRIMERA INSTRUCCIÓN, y aquí y no en main.py a propósito. El orden
    # del fotograma está fijado y justificado en main.py (D56), y añadirle un
    # paso obligaría a reescribir esa justificación; esto corre una vez por
    # fotograma y está pegado a lo único que consume la época inspeccionada.
    # Es una de las dos llamadas, y ninguna sobra: ver _seguir_epoca_actual.
    _seguir_epoca_actual()

    # D75 — el TERCER campo es el modelo seleccionado, y no se puede inferir
    # de los otros dos: un cambio de selección NO mueve el token ni la época,
    # así que sin este campo no existe señal ninguna de que hay que pedir un
    # paquete nuevo. En reposo —sin entrenar— la clave no cambiaría por ningún
    # otro motivo, y los feature maps se quedarían para siempre en el modelo
    # anterior mientras la celda marcada dice otra cosa: celda seleccionada y
    # galería de otro modelo, incoherencia visible y permanente.
    #
    # Hasta §4.3.b(4c) nadie escribía modelo_seleccionado, así que el agujero
    # no existía. Lo abre el clic de esta misma subtarea, y por eso se cierra
    # aquí y no dos subtareas más tarde.
    #
    # ⚠️ ESTA CLAVE NO ES LA CLAVE TRIPLE DE D73, aunque se le parezca y
    # comparta el token. Aquélla vive en ui.py y decide CUÁNDO SE REPINTA UNA
    # CELDA —lleva la época del mapa de ESE modelo y el índice del carrete—;
    # ésta decide QUÉ SE LE PIDE AL HILO VISUAL. Confundirlas lleva a añadirle
    # campos a la que no era.
    #
    # D108 — el CUARTO campo, el índice del carrete, por el mismo argumento
    # que D75. Se lee de la MISMA fuente que en solicitar_visual: ver el
    # precio en el docstring de visualizador.ClaveVisual.
    clave = visualizador.ClaveVisual(
        token=estados.app.token_visual,
        # D114 — la inspeccionada, igual que en el put() de solicitar_visual.
        epoca=motor.epoca_inspeccionada,
        modelo_seleccionado=motor.modelo_seleccionado,
        imagen_idx=motor.imagen_activa_idx)
    if clave == _ultima_clave_visual:
        return
    _ultima_clave_visual = clave
    solicitar_visual()


def seleccionar_modelo(idx: int):
    """Fija el modelo seleccionado del enjambre. La llama ui.py cuando el
    usuario hace clic en una celda, y es el PRIMER escritor real de
    `motor.modelo_seleccionado` — hasta §4.3.b(4c) solo se inicializaba a 0.

    La interfaz NO escribe el motor directamente. La frontera del proyecto es
    ui.py → app.py → estados.py, y saltársela "por una línea" es exactamente
    como se erosiona: la primera excepción no rompe nada, y la quinta ya hace
    imposible saber quién movió qué.

    Guarda con RuntimeError, no assert (los assert desaparecen con `python -O`,
    misma razón que D36). Un índice fuera de rango seleccionaría un modelo que
    no existe, y el fallo no aparecería aquí sino más tarde y lejos: en
    `calcular_paquete`, que lanza si el seleccionado no está entre los ids de
    la petición, o peor, en una galería vacía sin explicación.

    Cambiar la selección mueve la clave de petición visual (D75), así que el
    hilo visual recalcula el paquete con los feature maps del modelo nuevo.
    """
    n = len(motor.modelos) if motor.modelos else 0
    if not isinstance(idx, int) or idx < 0 or idx >= n:
        raise RuntimeError(
            f"seleccionar_modelo: índice {idx!r} fuera del rango del enjambre "
            f"vigente, que tiene {n} modelo(s) — válidos 0..{n - 1}. Un índice "
            f"inventado no falla aquí: falla después y lejos, en "
            f"calcular_paquete o en una galería vacía sin causa visible.")
    motor.modelo_seleccionado = idx


def seleccionar_imagen_carrete(idx: int):
    """D111 — fija la imagen activa del carrete. La llama ui.py cuando el
    usuario pulsa una miniatura del carrete de Panel 1, y es el primer escritor
    de `motor.imagen_activa_idx` fuera de la carga del conjunto de datos.

    NO TOCA LA MÁQUINA DE ESTADOS, NO INCREMENTA EL TOKEN DE VIGENCIA VISUAL Y
    NO PARA NINGÚN HILO, y conviene decirlo aquí porque es lo primero que se
    preguntará quien la lea al lado de `reiniciar_enjambre`. Aquella invalida
    un enjambre entero; ésta no invalida nada: los modelos, sus historiales y
    sus snapshots siguen siendo los mismos, y lo único que cambia es qué imagen
    se les enseña. Por eso funciona en cualquier estado, RUNNING incluido, y el
    entrenamiento sigue sin enterarse.

    El recálculo no lo pide esta función. El índice forma parte de la clave de
    la petición visual (D108), así que `sincronizar_peticion_visual` publica en
    el fotograma siguiente, y las claves de repintado de ui.py lo llevan
    también.

    Misma frontera y misma guarda que `seleccionar_modelo`: la interfaz no
    escribe el motor directamente, y un índice fuera de rango lanza
    RuntimeError, nunca assert. NO rechaza las entradas None del carrete (D52):
    un clic del usuario no puede tumbar la aplicación, y quien sabe qué clases
    salieron sin imagen es ui.py, que lo descubrió al poblar y filtra el clic
    antes de llegar aquí.
    """
    n = len(motor.imagenes_carrete) if motor.imagenes_carrete else 0
    if not isinstance(idx, int) or idx < 0 or idx >= n:
        raise RuntimeError(
            f"seleccionar_imagen_carrete: índice {idx!r} fuera del carrete "
            f"vigente, que tiene {n} imagen(es) — válidos 0..{n - 1}.")
    motor.imagen_activa_idx = idx


def _seguir_epoca_actual():
    """D115 — en RUNNING la época inspeccionada ES la actual del entrenamiento.
    Fuera de RUNNING no hace nada: en PAUSED y CONVERGED la mueve el
    deslizador temporal, y en IDLE solo existe la época cero.

    SE LLAMA DESDE DOS SITIOS Y NINGUNO SOBRA. Quien lea esto dentro de unos
    meses intentará quitar uno, así que va el porqué de cada uno:

    - DESDE procesar_eventos, justo después de escribir la época global, que
      es el único sitio donde se escribe. Cubre el AVANCE de época. Sin esta
      llamada el marcador se queda una época por detrás al terminar o al
      pausar: el hilo publica 'epoca_fin' y 'terminado' con milisegundos de
      diferencia, procesar_eventos drena los dos en la misma pasada y acaba en
      estados.converger(), así que cuando corre la otra llamada el estado ya no
      es RUNNING. Al pausar pasa lo mismo: detener() drena un 'epoca_fin'
      pendiente y pasa a PAUSED antes del fotograma siguiente.
    - AL PRINCIPIO DE sincronizar_peticion_visual. Cubre el paso de PAUSED a
      RUNNING: al pulsar Continuar el estado cambia sin que llegue ningún
      evento, y sin esta llamada el marcador se quedaría donde el alumno lo
      dejó hasta la primera época nueva.

    Con las dos, reanudar después de rebobinar devuelve el marcador al extremo
    por construcción, sin ninguna regla aparte.

    No toca la máquina de estados, ni el token de vigencia visual, ni ningún
    hilo: lee el estado y escribe una preferencia de visualización.
    """
    if estados.app.en_estado(estados.RUNNING):
        motor.epoca_inspeccionada = estados.app.epoca


def maximo_epoca_inspeccionable() -> int:
    """D116 — la mayor época que el deslizador temporal deja inspeccionar: la
    última en que ALGÚN modelo del enjambre cambió. Para cada modelo, su
    `epoca_final` si ya terminó o la época global si sigue activo; y de todo
    eso, la mayor. 0 si todavía no hay enjambre.

    LAS DOS RAMAS ESTÁN EN LA MISMA ESCALA, sin un desplazamiento de uno que
    temer, y lo respalda un invariante escrito: `_bucle_entrenamiento` declara
    que epoca == len(historial). Para un modelo activo, la época global ES la
    longitud de su historial; para uno terminado, enjambre.py escribe
    `epoca_final` precisamente como len(modelo_dict["historial"]).

    Un modelo que terminó antes que el máximo NO tiene snapshot de esa época,
    porque sus snapshots posteriores se purgaron. No hace falta nada aquí:
    solicitar_visual ya toma el mayor snapshot menor o igual a la época pedida
    (D48), así que ese modelo se muestra en su estado final. No duplicar ese
    recorte.

    No toca la máquina de estados, ni el token de vigencia visual, ni ningún
    hilo: solo lee.
    """
    if not motor.modelos:
        return 0
    return max(m["epoca_final"] if m["epoca_final"] is not None
               else estados.app.epoca
               for m in motor.modelos)


def accuracy_mostrada(modelo_dict):
    """D156 — La accuracy de test que enseña la miniatura de un modelo en
    Panel 3, o None si todavía no hay época que enseñar.

    ES LA DE LA ÉPOCA QUE ENSEÑA SU CELDA DE PANEL 1, y la regla no se copia:
    se lee de modelo_dict["grad_cam_epoca"], que _aplicar_paquete escribe con
    la época EFECTIVA de ese modelo —la de su mayor snapshot sin pasar de la
    época inspeccionada, D48 y D51— y que es lo que rotula la celda. Así la
    miniatura y la celda dicen siempre la misma época, también al rebobinar.

    Se recorta además a estados.app.epoca y a la longitud del historial, por
    la misma razón que D153: el hilo de entrenamiento puede ir por delante del
    principal, y nunca se lee una época que este todavía no conoce.

    Un modelo divergente se muestra igual: su estado ya lo dice la barra de su
    celda. Solo lee: no toca la máquina de estados ni ningún hilo."""
    epoca = min(modelo_dict["grad_cam_epoca"], estados.app.epoca,
                len(modelo_dict["historial"]))
    if epoca < 1:
        return None
    return modelo_dict["historial"][epoca - 1]["accuracy_test"]


def tiempo_restante_s():
    """D153 — Segundos que faltan hasta las épocas máximas, estimados con
    visual.estimar_tiempo_restante (D152), o None si no hay con qué estimarlo:
    antes de la primera época, o sin ningún modelo activo con historial.

    Una serie por modelo en estado "activo", con los tiempo_epoca_s de
    historial[:epoca], donde epoca es estados.app.epoca.

    SE LEE SOLO HASTA LA ÉPOCA QUE CONOCE EL HILO PRINCIPAL, y no el último
    elemento del historial. Mientras el hilo de entrenamiento está con la época
    siguiente, unos modelos ya la tienen anexada y otros todavía no; leer el
    final de cada historial mezclaría épocas distintas entre modelos. Es el
    mismo criterio que _imprimir_epoca, que indexa por número de época y no
    por historial[-1].

    Solo lee: no toca la máquina de estados, ni el token, ni ningún hilo."""
    epoca = estados.app.epoca
    if epoca == 0 or not motor.modelos:
        return None
    series = [[h["tiempo_epoca_s"] for h in m["historial"][:epoca]]
              for m in motor.modelos if m["estado"] == "activo"]
    return visual.estimar_tiempo_restante(
        series, estados.app.epocas_max - epoca,
        config.VENTANA_TIEMPO_RESTANTE)


def fijar_epoca_inspeccionada(epoca: int):
    """D114 — fija la época del enjambre que se muestra en Panel 1. La llama
    ui.py desde el deslizador temporal, en PAUSED y en CONVERGED.

    SE REBOBINA EL ENJAMBRE ENTERO, nunca un modelo suelto (D23). La época es
    UNA para todas las celdas, y cada modelo se muestra en su mayor snapshot
    menor o igual a ella: celdas de épocas distintas entre sí romperían la
    comparación controlada.

    NO TOCA LA MÁQUINA DE ESTADOS, NO INCREMENTA EL TOKEN DE VIGENCIA VISUAL Y
    NO PARA NINGÚN HILO, y conviene decirlo porque es la pregunta que se hará
    quien la lea al lado de `reiniciar_enjambre`. Rebobinar no invalida ningún
    enjambre: los modelos, sus historiales y sus snapshots siguen siendo los
    mismos, y lo único que cambia es qué época se les pide. El recálculo sale
    solo, porque la época forma parte de la clave de la petición visual.

    En RUNNING no tiene efecto duradero: _seguir_epoca_actual la iguala a la
    actual antes de que se arme la petición (D115).

    Guarda de rango con RuntimeError y no assert, en el estilo de
    seleccionar_modelo. La interfaz filtra antes de llamar, así que un valor
    fuera de rango aquí es un error de programa y no un gesto del alumno.
    """
    maximo = maximo_epoca_inspeccionable()
    if not isinstance(epoca, int) or epoca < 0 or epoca > maximo:
        raise RuntimeError(
            f"fijar_epoca_inspeccionada: época {epoca!r} fuera del rango "
            f"inspeccionable, que va de 0 a {maximo}. Un valor inventado no "
            f"falla aquí sino después y en silencio: la petición recortaría "
            f"cada modelo a su último snapshot y el rótulo diría una época "
            f"que el enjambre no ha alcanzado.")
    motor.epoca_inspeccionada = epoca


def fijar_epocas_max(n: int):
    """D149 y D150 — fija las épocas máximas del entrenamiento. La llama ui.py
    al soltar el deslizador de Panel 3.

    D149 — REDONDEA AL PASO Y RECORTA AL RANGO: n va al múltiplo de
    EPOCAS_MAX_PASO más cercano, con las mitades hacia arriba, y después a
    [EPOCAS_MAX_MIN, EPOCAS_MAX_TOPE]. Dear PyGui no admite paso en el
    deslizador, así que es aquí donde el paso existe.

    D150 — QUÉ HACE SEGÚN EL ESTADO, como pide §9.3 de la especificación:
    - en IDLE, solo escribe el valor, que el entrenamiento siguiente usará;
    - en CONVERGED, escribe el valor y llama a reiniciar_enjambre(): un cambio
      ahí pasa a IDLE y regenera el enjambre;
    - en RUNNING y PAUSED lanza RuntimeError. El deslizador está deshabilitado
      en esos dos estados, y como deshabilitar no bloquea la interacción en
      Dear PyGui (I27), el callback de ui.py filtra antes de llamar. Llegar
      aquí es un fallo de programa, no un gesto del alumno.
    Si el valor redondeado es el que ya había, no hace nada más: soltar el
    deslizador sin moverlo no debe regenerar un enjambre convergido.

    Guarda de tipo con RuntimeError, en el estilo de seleccionar_modelo."""
    if not isinstance(n, int) or isinstance(n, bool):
        raise RuntimeError(
            f"fijar_epocas_max: se esperaba un entero y llegó {n!r} "
            f"({type(n).__name__}).")
    if estados.app.en_estado(estados.RUNNING, estados.PAUSED):
        raise RuntimeError(
            f"fijar_epocas_max: llamada en {estados.app.estado}, donde el "
            f"deslizador está deshabilitado y el callback filtra (D150). "
            f"Llegar aquí es un fallo de programa.")
    paso = config.EPOCAS_MAX_PASO
    # Múltiplo más cercano con las mitades hacia arriba, en aritmética entera:
    # (2n + paso) // (2·paso) es floor(n/paso + 1/2).
    redondeado = (2 * n + paso) // (2 * paso) * paso
    valor = min(max(redondeado, config.EPOCAS_MAX_MIN), config.EPOCAS_MAX_TOPE)
    if valor == estados.app.epocas_max:
        return
    estados.app.epocas_max = valor
    if estados.app.en_estado(estados.CONVERGED):
        reiniciar_enjambre()


def fijar_casilla_modulo(clave: str, indice: int, valor: bool):
    """D161 — Marca o desmarca una casilla de Panel 3 del módulo activo y
    regenera el enjambre con la selección nueva. La llama ui.py desde el
    callback de la casilla, en el hilo del bucle de dibujo (D118).

    QUÉ HACE SEGÚN EL CASO, en este orden:
    - RuntimeError si el valor no es bool, si el estado es RUNNING o PAUSED, si
      la clave no es la del módulo activo, si es "pooling" o si el índice se
      sale de la selección. Las casillas están deshabilitadas en RUNNING y
      PAUSED, deshabilitar no bloquea la interacción (I27) y el callback filtra
      antes de llamar, como en fijar_epocas_max (D150); las de Pooling no
      tienen callback y las de los módulos ocultos no se ven. Llegar aquí con
      cualquiera de esas cosas es un fallo de programa.
    - Si el valor es el que ya había, nada.
    - Si la selección nueva baja del mínimo o pasa del máximo
      (enjambre.problema_seleccion, D159), avisa y no cambia nada. La casilla
      la devuelve a su sitio ui._sincronizar_casillas_modulo, que compara
      contra el widget (D162).
    - Si el hilo de entrenamiento sigue vivo, MSG_HILO_OCUPADO y nada, con la
      misma guarda que reiniciar_enjambre.
    - Si no, escribe la selección, regenera el enjambre y pasa a IDLE. En
      CONVERGED eso tira lo entrenado, y no se avisa: igual que el deslizador
      de épocas máximas, el cambio lo hace el alumno con la mano en el
      control, y lo que ve cambiar es el enjambre entero."""
    if not isinstance(valor, bool):
        raise RuntimeError(
            f"fijar_casilla_modulo: se esperaba un bool y llegó {valor!r} "
            f"({type(valor).__name__}).")
    if estados.app.en_estado(estados.RUNNING, estados.PAUSED):
        raise RuntimeError(
            f"fijar_casilla_modulo: llamada en {estados.app.estado}, donde las "
            f"casillas están deshabilitadas y el callback filtra (D161). "
            f"Llegar aquí es un fallo de programa.")
    if clave != motor.modulo_activo:
        raise RuntimeError(
            f"fijar_casilla_modulo: la clave {clave!r} no es la del módulo "
            f"activo, {motor.modulo_activo!r}; sus casillas no se ven.")
    if clave == "pooling":
        raise RuntimeError(
            "fijar_casilla_modulo: las casillas de Pooling son informativas "
            "y no editables (§9.2); no tienen callback.")
    actual = motor.seleccion_modulo[clave]
    if (not isinstance(indice, int) or isinstance(indice, bool)
            or not 0 <= indice < len(actual)):
        raise RuntimeError(
            f"fijar_casilla_modulo: índice {indice!r} fuera de la selección de "
            f"{clave!r}, que tiene {len(actual)} casillas.")

    if actual[indice] == valor:
        return
    nueva = actual[:indice] + (valor,) + actual[indice + 1:]

    problema = enjambre.problema_seleccion(clave, nueva,
                                           estados.app.dispositivo)
    if problema == "minimo":
        estados.notificar(estados.MSG_MINIMO_MODELOS)
        return
    if problema == "maximo":
        estados.notificar(estados.MSG_MAXIMO_MODELOS.format(
            n=estados.app.max_modelos,
            disp=config.ETIQUETAS_DISPOSITIVO[estados.app.dispositivo]))
        return

    if motor.hilo is not None and motor.hilo.is_alive():
        estados.notificar(estados.MSG_HILO_OCUPADO)
        return

    motor.seleccion_modulo[clave] = nueva
    regenerar_enjambre()
    estados.resetear()


def fijar_mostrar_curvas_test(valor: bool):
    """D137 — fija si Panel 2 dibuja las curvas de test. La llama ui.py desde la
    casilla "Mostrar curvas de test" de Panel 3, directamente desde el
    callback: desde D118 los callbacks corren en el hilo del bucle de dibujo.

    No toca la máquina de estados, ni el token de vigencia visual, ni ningún
    hilo: cambia qué dibuja Panel 2, que lleva este campo en su clave de
    repintado (D139). Funciona en cualquier estado.

    Guarda con RuntimeError y no assert, en el estilo de seleccionar_modelo. Un
    valor que no sea bool —un 0, un None, el `sender` pasado por error— se
    leería como verdadero o falso sin que nada lo denunciara.
    """
    if not isinstance(valor, bool):
        raise RuntimeError(
            f"fijar_mostrar_curvas_test: se esperaba un bool y llegó "
            f"{valor!r} ({type(valor).__name__}).")
    motor.mostrar_curvas_test = valor


def fijar_modelo_hover(id_modelo):
    """D146 — fija el modelo bajo el ratón, o None si no hay ninguno. La llama
    ui.sincronizar_hover una vez por fotograma, y solo cuando el valor cambia.
    Es el primer escritor de motor.modelo_hover fuera de su inicialización y
    del reinicio del enjambre.

    Lo leen los dos paneles: Panel 1 engrosa el borde de la celda y Panel 2
    sube la opacidad de sus curvas, y los dos lo llevan en su clave de
    repintado.

    No toca la máquina de estados, ni el token de vigencia visual, ni ningún
    hilo. Guarda con RuntimeError, en el estilo de seleccionar_modelo: un id
    que no sea el de un modelo del enjambre vigente resaltaría algo que no
    existe, y no fallaría aquí sino en ningún sitio."""
    ids = [m["id"] for m in motor.modelos] if motor.modelos else []
    if id_modelo is not None and (isinstance(id_modelo, bool)
                                  or id_modelo not in ids):
        raise RuntimeError(
            f"fijar_modelo_hover: {id_modelo!r} no es el id de ningún modelo "
            f"del enjambre vigente, cuyos ids son {ids}.")
    motor.modelo_hover = id_modelo


def fijar_modo_accuracy_panel2(valor: bool):
    """D145 — fija si Panel 2 dibuja accuracy de test (D143) en vez de pérdida.
    La llama ui.py desde el conmutador de magnitud de Panel 2, directamente
    desde el callback (D118). No toca la máquina de estados, ni el token de
    vigencia visual, ni ningún hilo: Panel 2 lleva este campo en su clave de
    repintado. Misma guarda que fijar_mostrar_curvas_test, y por la misma
    razón."""
    if not isinstance(valor, bool):
        raise RuntimeError(
            f"fijar_modo_accuracy_panel2: se esperaba un bool y llegó "
            f"{valor!r} ({type(valor).__name__}).")
    motor.modo_accuracy_panel2 = valor


def fijar_escala_log_panel2(valor: bool):
    """D145 — fija si Panel 2 dibuja la pérdida en escala logarítmica (D144).
    La llama ui.py desde el conmutador de escala. En modo accuracy el valor se
    conserva pero no se usa: el botón está oculto y la escala es lineal. Misma
    guarda y misma frontera que fijar_modo_accuracy_panel2."""
    if not isinstance(valor, bool):
        raise RuntimeError(
            f"fijar_escala_log_panel2: se esperaba un bool y llegó "
            f"{valor!r} ({type(valor).__name__}).")
    motor.escala_log_panel2 = valor


def _vigilar_hilo_visual():
    """D60(2) — VITALIDAD. Un hilo visual muerto no tiene ningún síntoma: la
    interfaz responde, el entrenamiento sigue y las celdas simplemente se
    congelan. El estudiante leería "los modelos dejaron de aprender", que es
    una conclusión razonable y falsa. Por eso el silencio hay que romperlo
    explícitamente.

    Solo vigila mientras _visual_activo sea True: cerrar() lo pone a False
    ANTES de parar nada, para que la parada ordenada no dispare el aviso."""
    global _aviso_visual_muerto

    if not _visual_activo or _aviso_visual_muerto:
        return
    if (visualizador.hilo_visual is not None
            and visualizador.hilo_visual.is_alive()):
        return

    _aviso_visual_muerto = True
    estados.notificar(estados.MSG_VISUAL_DETENIDA)
    print("[visual] ADVERTENCIA: el hilo visual no está vivo. Las celdas de "
          "Grad-CAM quedarán congeladas en su última época, y eso NO significa "
          "que los modelos hayan dejado de aprender: el entrenamiento sigue.")


def procesar_paquetes():
    """D57 + D63 + D76 — drena cola_paquetes ENTERA y aplica UN SOLO paquete:
    aquel cuya ClaveVisual, la que VOLVIÓ con él, sea igual a
    _ultima_clave_visual. Los demás se cuentan (D62) y se tiran sin mirarlos.

    Se compara la clave COMPLETA y no solo el token porque el token no cambia
    por época (D63): dos paquetes de épocas distintas comparten token, y
    aplicar el de la época 3 con el caché de épocas efectivas de la 4 pondría
    un rótulo mentiroso bajo la celda.

    D76 — la clave llega con el paquete y NO se reconstruye aquí. Ver el
    comentario del bucle: reconstruirla era lo que permitió que D75 rompiese
    el canal en silencio.

    No hay inanición. El hilo visual drena y se queda con la ÚLTIMA petición
    (D46), así que el paquete de la clave vigente siempre acaba llegando; un
    paquete superado no es trabajo pendiente, es información caducada. Y no
    puede haber dos paquetes con la misma clave, porque D54 publica una sola
    petición por clave."""
    global _paquetes_superados

    _vigilar_hilo_visual()

    aplicable = None
    while True:
        try:
            clave, paquete = visualizador.cola_paquetes.get_nowait()
        except queue.Empty:
            break
        # D76 — LA CLAVE YA NO SE CONSTRUYE EN DOS SITIOS. Aquí se compara la
        # que VOLVIÓ con el paquete, tal cual, sin reconstruir nada.
        #
        # Antes había un sitio que publicaba la clave y otro que la rehacía al
        # comparar, y eso rompió el canal entero en silencio: D75 añadió el
        # modelo seleccionado al que publicaba y no al que rehacía, con lo que
        # una tupla de dos se comparaba contra una de tres y NUNCA coincidían.
        # Ningún paquete volvió a aplicarse, las celdas se quedaron negras
        # porque grad_cam_recibido jamás pasó a True, y no saltó ninguna
        # excepción: el único rastro era _paquetes_superados, que solo se
        # imprime al cerrar la aplicación.
        #
        # Con la clave viajando como dato, un campo nuevo NO PUEDE
        # desincronizar nada, porque ya no hay dos sitios que sincronizar.
        if clave == _ultima_clave_visual:
            aplicable = paquete
        else:
            _paquetes_superados += 1

    if aplicable is not None:
        _aplicar_paquete(aplicable)


def _aplicar_paquete(paquete):
    """D47 — vuelca un paquete en los diccionarios de modelo. Indexa por
    motor.modelos[resultado.id] (D25: id == índice)."""
    global _paquetes_incompletos

    # GUARDA de D47, ANTES de escribir nada: todos los ids tienen que estar en
    # el caché de épocas efectivas. Un paquete aplicado a medias dejaría unas
    # celdas rotuladas con una época y otras con otra, que es exactamente la
    # comparación descontrolada que D23 prohíbe. Mejor no aplicar nada.
    faltan = [r.id for r in paquete.resultados
              if r.id not in _ultima_epoca_efectiva]
    if faltan:
        _paquetes_incompletos += 1
        print(f"[visual] paquete de la época {paquete.epoca} NO aplicado: los "
              f"ids {faltan} no están en _ultima_epoca_efectiva. El paquete se "
              f"descarta entero; aplicarlo a medias mezclaría épocas en el "
              f"mismo enjambre.")
        return

    fallidas = []
    for r in paquete.resultados:
        modelo_dict = motor.modelos[r.id]
        # D51 — la época que se rotula es la EFECTIVA POR MODELO, no
        # paquete.epoca: un modelo terminado se muestra congelado en su última
        # época sana, y el rótulo tiene que decir cuál es.
        epoca_efectiva = _ultima_epoca_efectiva[r.id]

        # (a) el ResultadoGradCAM ENTERO, no solo el array: §4.3 necesita
        #     degenerada y cam_max_bruto para D39/D40.
        # (b) celda fallida: r.cam ya viene None, y la época se actualiza
        #     IGUAL. Conservar la imagen vieja bajo la etiqueta nueva es la
        #     comparación descontrolada de D23.
        modelo_dict["grad_cam_actual"] = r.cam
        modelo_dict["grad_cam_epoca"] = epoca_efectiva

        # (b-bis) D74 — la marca se pone AQUÍ, FUERA de cualquier condición, y
        # por tanto TAMBIÉN en la celda fallida, donde r.cam viene None. Que el
        # paquete LLEGÓ es un hecho aunque el mapa no se pudiera calcular, y esa
        # es exactamente la distinción que D74 necesita: negro solo mientras no
        # haya llegado nada; en cuanto llega algo, aunque venga roto, la celda
        # pasa a pintar la imagen limpia.
        #
        # ⚠️ Meter esta línea dentro de un `if r.cam is not None` es el error
        # más fácil de cometer aquí y NO SE VE: una celda que falla siempre
        # seguiría en negro y se leería como "esta celda nunca ha recibido
        # nada", que es la lectura contraria a la verdadera. V6 de
        # experimentos/verificar_43b_motor.py existe contra eso.
        modelo_dict["grad_cam_recibido"] = True
        # (b-ter) I34, D183 — la imagen con la que se calculó este paquete, por
        # la misma razón y en el mismo sitio que la marca de arriba: que el
        # paquete llegó con esa imagen es un hecho aunque la celda fallara. Las
        # claves de repintado de ui.py y el fondo de cada celda leen esto, y no
        # la imagen activa, que cambia un paquete antes que el mapa.
        modelo_dict["imagen_visual_idx"] = paquete.imagen_idx

        # (c) feature maps SOLO en el modelo seleccionado.
        if r.id == paquete.modelo_seleccionado:
            modelo_dict["feature_maps"] = r.feature_maps
            modelo_dict["feature_maps_epoca"] = epoca_efectiva
        else:
            modelo_dict["feature_maps"] = None
            # feature_maps_epoca NO se toca: con feature_maps a None su época
            # no significa nada, y escribirla inventaría un dato.

        if r.cam is None:
            fallidas.append(r)

    # D61(1) — aviso PERMANENTE. UNA línea por paquete, no una por celda: ocho
    # celdas rotas por la misma causa no pueden dar ocho líneas idénticas. Los
    # mensajes se deduplican, así que la causa única sale una sola vez y dos
    # causas distintas siguen siendo legibles.
    #
    # SU HERMANA D61(2) YA NO EXISTE: era la línea por época con la amplitud
    # bruta y la bandera de degenerada, temporal desde §4.2.c.3.1, y se retiró
    # en §4.3.b(4c-2) porque su condición se cumplió — el panel ya dibuja eso
    # mismo, y la amplitud del mapa se ve en la celda. Quien busque una D61(2)
    # en el código no la encontrará, y no es que falte: es que cumplió.
    #
    # Ésta, en cambio, SE QUEDA. Una celda fallida sigue sin ser distinguible
    # en pantalla de una que aún no ha recibido nada —las dos acaban pintando
    # algo plausible—, y hasta que el anillo de estado de §4.3.c las separe,
    # esta línea es la única señal de que una celda se rompió.
    if fallidas:
        motivos = " | ".join(sorted({r.error or "sin mensaje"
                                     for r in fallidas}))
        print(f"[visual] época {paquete.epoca}: celdas fallidas "
              f"{[r.id for r in fallidas]} — {motivos}")


def cerrar():
    """Llamada desde el exit callback de main.py: para los DOS hilos y espera,
    para que el proceso no muera con el entrenamiento a media época.

    D55 — las dos paradas se piden EN PARALELO, no en serie. El orden de las
    tres primeras líneas es lo que hace que el peor caso sea ~2 s y no ~4:
    evento_parada.set() no espera a nadie, así que el hilo de entrenamiento ya
    está saliendo del batch mientras detener_hilo_visual hace lo suyo, y el
    join de después solo consume lo que QUEDE del presupuesto.

    El reloj de TIMEOUT_JOIN_HILO_S arranca en el set(), no en el join(): eso
    es exactamente lo que su comentario en config.py dice que mide, "margen
    para que el hilo vea evento_parada y salga del batch". Mover el set()
    debajo del detener_hilo_visual restauraría la suma de los dos timeouts sin
    que nada falle visiblemente — el cierre solo sería el doble de lento, y
    nadie cronometra un cierre."""
    global _visual_activo

    # ANTES de parar nada (D60): si no, la parada ordenada dispararía el aviso
    # de hilo visual muerto que _vigilar_hilo_visual existe para dar.
    _visual_activo = False

    t0 = time.perf_counter()
    if motor.evento_parada is not None:
        motor.evento_parada.set()          # no espera: ver el docstring

    murio_visual = visualizador.detener_hilo_visual(
        config.TIMEOUT_JOIN_VISUAL_S)
    t_visual = time.perf_counter() - t0

    t_train = 0.0
    murio_train = True
    if motor.hilo is not None and motor.hilo.is_alive():
        restante = max(0.0, config.TIMEOUT_JOIN_HILO_S -
                       (time.perf_counter() - t0))
        t1 = time.perf_counter()
        motor.hilo.join(timeout=restante)
        t_train = time.perf_counter() - t1
        murio_train = not motor.hilo.is_alive()

    total = time.perf_counter() - t0
    # Milisegundos con DECIMALES, no redondeados: la parada del hilo visual se
    # midió en 0.09 ms (H2) y con :.0f saldría "0 ms", que se lee como "no
    # ocurrió" y no como "ocurrió y fue instantánea". Un cero de redondeo donde
    # se espera una medida es peor que no imprimir nada.
    print(f"[cierre] visual {t_visual * 1000:.3f} ms (murió={murio_visual})  "
          f"entrenamiento {t_train * 1000:.3f} ms (murió={murio_train})  "
          f"total {total * 1000:.3f} ms")
    # D62 — aquí es donde se leen los dos contadores del canal visual, que
    # durante la sesión no interrumpen a nadie. descartadas() son peticiones
    # que el hilo tiró por ir por detrás; superados son paquetes que llegaron
    # tarde para una clave ya cambiada.
    print(f"[cierre] peticiones descartadas por el hilo visual: "
          f"{visualizador.descartadas()}   paquetes superados: "
          f"{_paquetes_superados}   paquetes incompletos: "
          f"{_paquetes_incompletos}")

    # D171 — DESPUÉS de los dos joins y no antes: mientras el hilo de
    # entrenamiento siga vivo puede estar a media época recorriendo un
    # cargador, y cerrarle los procesos por debajo lo haría fallar en la
    # salida, que es el peor momento para un error nuevo. Si el hilo sobrevivió
    # a su plazo (I12) esto se salta igualmente, por la misma razón: se prefiere
    # dejar los procesos al sistema operativo, que los recoge al morir el
    # proceso, antes que tocarle los cargadores a un hilo vivo.
    if murio_train:
        _cerrar_cargadores()
    else:
        print("[D171] cargadores NO cerrados: el hilo de entrenamiento sigue "
              "vivo y puede estar recorriéndolos. Sus procesos mueren con el "
              "proceso principal.")


def arrancar(entre_fases=None, sustitutos=()):
    """Punto de entrada único de arranque del motor: carga el dataset, genera
    el enjambre y arranca el hilo visual. La llama main.py tras show_viewport().

    D189 — sustitutos son los conjuntos de datos que main.py encontró listos en
    disco, en el orden de config.DATASETS_DISPONIBLES. Si la descarga del
    conjunto de arranque falla, se explica en la consola sin traza, se arranca
    con el primero de ellos y se avisa con MSG_DATASET_SUSTITUIDO. Si no hay
    ninguno, se dice en la consola y se termina con sys.exit(1). Como en
    procesar_cambio_dataset, solo esa llamada va protegida, y solo cuando
    descarga: con los archivos ya en disco, un fallo sube con su traza.

    D59 — el hilo visual se arranca AQUÍ, al final, y nunca desde main.py: la
    dirección de dependencia del proyecto es ui → app → estados, y main.py no
    debe conocer a visualizador. Al final, y no al principio, porque el hilo
    empieza a consumir peticiones que hablan de un enjambre que hasta
    regenerar_enjambre() no existe.

    D60(1) — la guarda de doble arranque es I13 hecho código. D49 fija arranque
    ÚNICO por sesión; visualizador.arrancar_hilo_visual() es idempotente y
    volvería en silencio, así que sin esta guarda un segundo arranque no dejaría
    ni rastro. Y la píldora huérfana de I13 solo es inerte mientras ese
    invariante se cumpla."""
    global _visual_activo

    if _visual_activo:
        raise RuntimeError(
            "app.arrancar(): el hilo visual ya está activo. D49 fija arranque "
            "ÚNICO por sesión — si hace falta rearrancar el motor, la vía es "
            "cerrar() y un proceso nuevo, no una segunda llamada aquí.")

    defecto = estados.app.dataset
    descarga = not datos.en_disco(defecto)
    try:
        datos.obtener_dataset(defecto, notificar_descarga=estados.notificar)
    except Exception as e:
        if not descarga:
            raise
        print(config.TEXTO_CONSOLA_DESCARGA_FALLIDA.format(
            nombre=defecto, detalle=requisitos.detalle_en_una_linea(e)))
        alternativas = [n for n in sustitutos if n != defecto]
        if not alternativas:
            print(config.TEXTO_CONSOLA_SIN_DATASET.format(defecto=defecto))
            sys.exit(1)
        estados.app.dataset = alternativas[0]
        estados.notificar(estados.MSG_DATASET_SUSTITUIDO.format(
            defecto=defecto, nombre=alternativas[0]))
        print(config.TEXTO_CONSOLA_DATASET_SUSTITUIDO.format(
            defecto=defecto, nombre=alternativas[0]))

    cargar_dataset(entre_fases)          # D185 — ver cargar_dataset
    regenerar_enjambre()
    visualizador.arrancar_hilo_visual()
    _visual_activo = True


if __name__ == "__main__":
    arrancar()

    print("── Motor arrancado ─────────────────────────────────────────")
    print(f"Dispositivo: {estados.app.dispositivo}  "
          f"(cap. enjambre: {estados.app.max_modelos})")
    n_train_efectivo = len(motor.loader_train.dataset)
    n_test_efectivo = len(motor.loader_test.dataset)
    print(f"Dataset: {estados.app.dataset}  "
          f"train={n_train_efectivo}  test={n_test_efectivo}")
    print(f"Carrete: {len(motor.imagenes_carrete)} imágenes  "
          f"forma primer tensor: {tuple(motor.imagenes_carrete[0].shape)}")
    print(f"Enjambre ({motor.modulo_activo}): {len(motor.modelos)} modelos")
    for m in motor.modelos:
        print(f"  id={m['id']:>2}  {m['etiqueta']:<12}  "
              f"n_params={m['n_params']:>7}  color={m['color']}")
