"""
ui.py — TalleCNN
Construcción de la interfaz: ventana raíz, barra global, cuatro paneles,
tema visual, logo, zona de notificación. Funciones de renderizado que NO
modifican el estado de la app — solo construyen y devuelven referencias.
La lógica de negocio vive en estados.py, app.py, enjambre.py.
"""

import dearpygui.dearpygui as dpg

import config
import visual
import estados
import app as orq


def calcular_geometria(ancho: int, alto: int) -> dict:
    """Calcula las dimensiones de los cuatro paneles para un tamaño de
    viewport dado. Pura — no toca dpg.

    Se descuentan DOS bandas fijas del alto de la ventana, no una: la barra
    global (§3.1) y la fila de módulos (§3.2). Lo que quede se reparte entre la
    fila superior y la inferior con PROP_VERTICAL.

    ⚠️ LA FILA DE MÓDULOS SALE DE LOS PANELES. No había holgura que gastar: esta
    función reparte TODO lo que sobra, así que los 30 px de
    config.ALTO_MODULOS son 30 px que los cuatro paneles dejan de tener. Se
    midió lo que cuesta antes de dejarlo así, y lo que había que proteger era la
    galería de §4.4, cuyo lado de miniatura se recalcula contra el alto del
    panel."""
    alto_disp = alto - config.BARRA_H - config.ALTO_MODULOS - 2
    ancho_izq = int(ancho * config.PROP_HORIZONTAL)
    ancho_der = ancho - ancho_izq
    alto_sup  = int(alto_disp * config.PROP_VERTICAL)
    alto_inf  = alto_disp - alto_sup
    return {
        "ancho_izq": ancho_izq, "ancho_der": ancho_der,
        "alto_sup": alto_sup, "alto_inf": alto_inf,
    }


def cb_boton_principal(sender, app_data):
    """El botón principal despacha a la transición correcta según el
    estado actual — la etiqueta ya refleja qué transición corresponde."""
    if estados.app.en_estado(estados.IDLE):
        orq.iniciar()
    elif estados.app.en_estado(estados.RUNNING):
        orq.detener()
    elif estados.app.en_estado(estados.PAUSED):
        orq.continuar()
    elif estados.app.en_estado(estados.CONVERGED):
        orq.reiniciar_enjambre()


def cb_boton_reiniciar(sender, app_data):
    """Reinicia el enjambre desde época 0. D17: disponible solo en
    PAUSED (detenido a medio entrenamiento)."""
    orq.reiniciar_enjambre()


def cb_mostrar_test(sender, app_data):
    """D137 — la casilla "Mostrar curvas de test" de Panel 3. Llama al motor
    directamente: desde D118 los callbacks corren en el hilo del bucle de
    dibujo. Panel 2 recoge el cambio por su clave de repintado (D139)."""
    orq.fijar_mostrar_curvas_test(app_data)


def cb_modo_panel2(sender, app_data):
    """D145 — el conmutador pérdida/accuracy de Panel 2. Llama al motor
    directamente (D118). La etiqueta del botón NO se toca aquí: la corrige
    _sincronizar_conmutadores_panel2 desde el estado del motor."""
    orq.fijar_modo_accuracy_panel2(not orq.motor.modo_accuracy_panel2)


def cb_escala_panel2(sender, app_data):
    """D145 — el conmutador lineal/log de Panel 2. Como cb_modo_panel2."""
    orq.fijar_escala_log_panel2(not orq.motor.escala_log_panel2)


def cb_epocas_max_soltar(sender, app_data):
    """on_deactivated_after_edit — confirma el valor SOLO AL SOLTAR, no durante
    el arrastre: en CONVERGED cada confirmación regenera el enjambre (D150), y
    confirmar por fotograma lo regeneraría decenas de veces.

    D150 — EN RUNNING Y PAUSED VUELVE SIN LLAMAR AL MOTOR. El deslizador está
    deshabilitado ahí, pero deshabilitar no bloquea la interacción (I27) y no
    consta que silencie este manejador, que no es el callback del widget. Es
    la barrera de _cb_deslizador_epoca: un gesto del alumno no puede tumbar la
    aplicación, y app.fijar_epocas_max lanzaría. El valor arrastrado lo
    deshace _sincronizar_epocas_max.

    DESPUÉS DE LLAMAR AL MOTOR SE INVALIDA LA CACHÉ DEL VALOR PINTADO. Si el
    alumno suelta en 31 estando en 30, el redondeo da 30, el estado no cambia y
    la caché diría que no hay nada que escribir: el deslizador se quedaría
    mostrando 31. Invalidada, el fotograma siguiente escribe el 30."""
    global _ultimo_valor_epocas_max
    if estados.app.en_estado(estados.RUNNING, estados.PAUSED):
        return
    orq.fijar_epocas_max(dpg.get_value("slider_epocas_max"))
    _ultimo_valor_epocas_max = None


def _cb_casilla_modulo(sender, app_data, user_data):
    """D161 — Una casilla de Kernel, Filtros, Profundidad o Variantes en Panel
    3. user_data es (clave del módulo, índice de la casilla). Llama al motor
    directamente (D118); los avisos de mínimo y máximo los da el motor.

    EN RUNNING Y PAUSED VUELVE SIN LLAMAR AL MOTOR, que lanzaría: la casilla
    está deshabilitada ahí, pero deshabilitar no bloquea la interacción (I27).
    Es la barrera de cb_epocas_max_soltar (D150). El valor que el clic dejó en
    el widget lo deshace _sincronizar_casillas_modulo (D162)."""
    if estados.app.en_estado(estados.RUNNING, estados.PAUSED):
        return
    clave, indice = user_data
    orq.fijar_casilla_modulo(clave, indice, app_data)


# Último valor aplicado a cada widget de control (D44). sincronizar_controles
# se invoca ~60 veces por segundo: sin este caché haría cuatro llamadas a dpg
# por frame para reescribir lo que ya estaba puesto.
_ultima_etiqueta_btn = None
_ultimo_show_reiniciar = None
# D150 — lo último aplicado al deslizador de épocas máximas: si está
# habilitado, y el valor de estados.app.epocas_max que se escribió. None =
# todavía nada, o invalidado por cb_epocas_max_soltar.
_ultimo_enabled_epocas_max = None
_ultimo_valor_epocas_max = None
# D154 — la clave (estado, época, épocas máximas) con la que se calculó por
# última vez el tiempo restante, y el texto que se escribió. None = todavía
# nada.
_clave_tiempo_restante = None
_texto_tiempo_restante = None
# D162 — por módulo: si sus casillas se pintaron habilitadas, y el último texto
# escrito en su recuento. Por módulo porque los juegos ocultos conservan lo que
# tenían. El VALOR de las casillas no tiene caché: ver
# _sincronizar_casillas_modulo.
_casillas_enabled_pintado = {}
_recuentos_pintados = {}
# D187 — lo último aplicado al dado de la semilla (si está habilitado) y al
# texto de la semilla (el valor escrito). None = todavía nada.
_ultimo_enabled_semilla = None
_ultima_semilla_pintada = None

# Ancho de `grp_barra_izquierda` con el que se calculó por última vez el
# espaciador que empuja el logo a la derecha. None = todavía ninguno.
_ancho_izq_pintado = None

# D123 — el tema del botón del módulo resaltado. Es variable de MÓDULO y no
# local de construir_modulos porque ahora hay que moverlo de botón: con los
# cinco habilitados, el resaltado ya no puede enlazarse una sola vez.
_tema_modulo_activo = None
# Clave cuyo botón lleva hoy ese tema y cuyo juego de casillas de Panel 3 está
# visible. None = todavía ninguna, así que el primer fotograma pinta los dos.
_modulo_pintado = None


# Último texto escrito en el reparto (D44). None = todavía ninguno.
_ultimo_reparto = None


def _sincronizar_reparto():
    """Escribe en la barra global los tamaños REALES de los dos conjuntos
    cargados y el porcentaje que sale de ellos: "10000 train · 10000 test
    (50 %)".

    D100 — SUSTITUYE AL DESLIZADOR DE REPARTO DE §3.1, y el motivo no es que
    aquel estuviera apagado sino que AFIRMABA ALGO FALSO. Su rango iba de 70 a
    90, y el reparto real del programa —N_TRAIN_DEFECTO recorta el
    entrenamiento a 10000, N_TEST_DEFECTO es None porque el conjunto de prueba
    no se recorta nunca— es 50.0 % en Fashion-MNIST y MNIST, 32.5 % en
    EMNIST-Letters y 27.8 % en SVHN. Medido sobre los conjuntos que torchvision
    descarga, no estimado. NINGUNO DE LOS CUATRO CABE EN ESE RANGO: no era un
    mal valor por defecto, era que la verdad no se podía representar allí. Un
    armazón puede estar apagado; no puede mentir.

    **Alternativa rechazada**: ensanchar el rango del deslizador hasta que los
    cuatro valores cupieran. Seguiría sugiriendo que ese número se puede mover,
    y hoy no se puede — y cuando se pueda, habrá que decidir antes qué
    significa moverlo, que es una decisión abierta y no una de dibujo.

    LOS NÚMEROS SALEN DE LOS CONJUNTOS CARGADOS, no de las constantes: si
    mañana cambia el recorte, o el conjunto de datos, el texto cambia solo y
    nadie tiene que acordarse de nada.

    ⚠️ ES EL PRIMER CONSUMIDOR REAL DE LA DISCIPLINA DE D95 —repintar por
    fotograma desde el estado, con caché de idempotencia (D44)— y por eso no se
    puede pintar al construir: cuando `construir_barra_global` corre, los
    conjuntos NO ESTÁN CARGADOS. `main.py` llama a `app.arrancar()` después de
    `ui.construir_ventana_raiz()`, y es `arrancar()` quien llama a
    `cargar_dataset()`. El texto nace vacío y aparece en el primer fotograma
    posterior a la carga. La caché evita las 60 escrituras por segundo que
    costaría reescribir lo mismo.

    El separador es el punto medio U+00B7, que está CONFIRMADO en pantalla
    desde §4.3.c. Sin separador de millares: no se ha comprobado ningún
    carácter para eso y I17 dice qué pasa cuando se supone en vez de mirar.
    """
    global _ultimo_reparto

    if not dpg.does_item_exist("txt_reparto"):
        return

    tr = orq.motor.loader_train
    te = orq.motor.loader_test
    if tr is None or te is None:
        # Todavía no hay conjuntos. No es un error: es el hueco entre construir
        # la interfaz y arrancar el motor.
        texto = ""
    else:
        n_tr, n_te = len(tr.dataset), len(te.dataset)
        total = n_tr + n_te
        pct = (100.0 * n_tr / total) if total else 0.0
        texto = f"{n_tr} train · {n_te} test ({pct:.0f} %)"

    if texto != _ultimo_reparto:
        dpg.set_value("txt_reparto", texto)
        _ultimo_reparto = texto


def _sincronizar_spacer_barra():
    """Recalcula el espaciador del logo cuando el ancho real de los controles
    de la barra deja de ser el que se usó para calcularlo.

    ⚠️ POR QUÉ HACE FALTA, Y ES I25 OTRA VEZ. `_ajustar_spacer_barra` mide
    `grp_barra_izquierda` con `get_item_rect_size`, y `construir_barra_global`
    la llama en el mismo momento en que acaba de crear ese grupo — cuando Dear
    PyGui todavía **no le ha concedido tamaño y devuelve 0**. El espaciador
    salía, por tanto, calculado contra un ancho de cero.

    Hasta esta tanda eso no se notaba porque el grupo **estaba vacío de
    verdad**: contenía un solo texto sin contenido. Con los cuatro controles de
    §3.1 dentro mide 821 px, y el espaciador se quedaba 821 px de más: **el
    logo salía empujado fuera de la ventana** y no volvía hasta que el usuario
    redimensionase, porque `recalcular_paneles` es el único otro sitio que lo
    recalcula. Medido, no supuesto.

    Se COMPARA el ancho en vez de esperar un fotograma fijo, que es el mismo
    recurso que el bloque (2-ter) de `_sincronizar_rejilla` y por la misma
    razón: comparar funciona con cualquier desfase.

    No oscila: ajustar el espaciador cambia dónde queda el logo, y mostrarlo u
    ocultarlo (D105) cambia si se ve, pero ninguna de las dos cosas cambia el
    ancho del grupo que se mide, así que la comparación converge en una pasada.
    """
    global _ancho_izq_pintado

    if not dpg.does_item_exist("grp_barra_izquierda"):
        return
    ancho_izq = int(dpg.get_item_rect_size("grp_barra_izquierda")[0])
    if ancho_izq <= 0 or ancho_izq == _ancho_izq_pintado:
        return
    _ajustar_spacer_barra(dpg.get_viewport_client_width(),
                          _ancho_logo_actual["valor"])
    _ancho_izq_pintado = ancho_izq


def _sincronizar_modulo_activo():
    """D123 — Mueve el resaltado del botón de módulo y el juego de casillas de
    Panel 3 al módulo activo. Disciplina de D95: se repinta por fotograma desde
    `orq.motor.modulo_activo`, con caché de idempotencia, y no desde el callback
    que hizo el cambio.

    UNA SOLA CACHÉ PARA LAS DOS COSAS, y no dos, porque las dos leen la MISMA
    fuente y cambian a la vez. Con cachés separadas podrían desincronizarse
    —el resaltado en un módulo y las casillas en otro— y eso es precisamente la
    interfaz mintiendo en pantalla que D96 prohíbe.

    EL CAMBIO DE VISIBILIDAD ES CONMUTACIÓN Y NO RECONSTRUCCIÓN: los cinco
    juegos se construyen al arrancar y no se destruyen nunca (D101), porque un
    widget reconstruido nace con su valor por defecto mientras la caché de
    idempotencia cree haber pintado el anterior. Aquí solo se mueve un `show`.
    """
    global _modulo_pintado

    activo = orq.motor.modulo_activo
    if activo == _modulo_pintado:
        return
    if _tema_modulo_activo is None:
        return                     # construir_modulos todavía no ha corrido

    # El tema se desenlaza del botón anterior ANTES de enlazarlo al nuevo. Con
    # 0 se suelta: es como Dear PyGui expresa "sin tema de item".
    if _modulo_pintado is not None:
        tag_viejo = f"btn_modulo_{_modulo_pintado}"
        if dpg.does_item_exist(tag_viejo):
            dpg.bind_item_theme(tag_viejo, 0)
    tag_nuevo = f"btn_modulo_{activo}"
    if not dpg.does_item_exist(tag_nuevo):
        return
    dpg.bind_item_theme(tag_nuevo, _tema_modulo_activo)

    # Los cinco juegos de Panel 3, uno visible y cuatro ocultos. Se recorren los
    # cinco y no solo el par que cambia: cuesta lo mismo y deja la pantalla
    # coherente aunque alguien haya tocado un `show` por otra vía.
    for clave in config.MODULOS_DISPONIBLES:
        tag_grupo = f"grp_modulo_{clave}"
        if dpg.does_item_exist(tag_grupo):
            dpg.configure_item(tag_grupo, show=(clave == activo))

    _modulo_pintado = activo


def _sincronizar_epocas_max():
    """D150 y D151 — Refleja en el deslizador de épocas máximas si está
    habilitado y su valor, desde el estado. La llama sincronizar_controles una
    vez por fotograma.

    SE DESHABILITA EN RUNNING Y PAUSED, Y ESO NO ES LA BARRERA. El atenuado
    comunica que ahí no se puede cambiar, pero deshabilitar no bloquea la
    interacción en Dear PyGui (I27): el deslizador se arrastra igual. La
    barrera real son dos cosas, las mismas que usa el deslizador temporal:
    el filtro de cb_epocas_max_soltar, que vuelve sin llamar al motor, y el
    repintado contra el widget de aquí abajo. El precedente es
    _cb_deslizador_epoca con _sincronizar_deslizador (D113).

    - DESHABILITADO, SE COMPARA CONTRA EL VALOR LEÍDO DEL WIDGET, como D113: si
      el alumno lo arrastra, el widget cambia y la caché no se enteraría; así
      se reescribe en el fotograma siguiente.
    - HABILITADO, en IDLE y CONVERGED, CACHÉ SOBRE estados.app.epocas_max: ahí
      manda el alumno, y comparar contra el widget pelearía con su mano
      mientras arrastra. cb_epocas_max_soltar la invalida al soltar (el caso de
      31 → 30)."""
    global _ultimo_enabled_epocas_max, _ultimo_valor_epocas_max
    tag = "slider_epocas_max"
    if not dpg.does_item_exist(tag):
        return
    habilitado = estados.app.en_estado(estados.IDLE, estados.CONVERGED)
    if habilitado != _ultimo_enabled_epocas_max:
        dpg.configure_item(tag, enabled=habilitado)
        _ultimo_enabled_epocas_max = habilitado
    valor = estados.app.epocas_max
    if not habilitado:
        if dpg.get_value(tag) != valor:
            dpg.set_value(tag, valor)
        _ultimo_valor_epocas_max = valor
    elif valor != _ultimo_valor_epocas_max:
        dpg.set_value(tag, valor)
        _ultimo_valor_epocas_max = valor


def _sincronizar_tiempo_restante():
    """D154 — Escribe en Panel 3, junto al botón principal, cuánto falta para
    las épocas máximas. La llama sincronizar_controles una vez por fotograma,
    con la disciplina de D95: repintado desde el estado, con caché.

    LA CLAVE ES (estado, época, épocas máximas): solo cuando cambia se
    recalcula, y solo si el texto sale distinto del pintado se escribe. El
    tiempo de cada época cambia a la vez que la época, así que no hace falta
    mirarlo por fotograma.

    - IDLE y CONVERGED: texto vacío. No hay nada que esperar.
    - RUNNING y PAUSED: "Restante: <= ..." con app.tiempo_restante_s()
      formateado, o "Restante: -" si todavía no hay con qué estimarlo. El "<="
      es porque es una cota superior (D152); los textos son ASCII por I17."""
    global _clave_tiempo_restante, _texto_tiempo_restante
    tag = "txt_tiempo_restante"
    if not dpg.does_item_exist(tag):
        return
    clave = (estados.app.estado, estados.app.epoca, estados.app.epocas_max)
    if clave == _clave_tiempo_restante:
        return
    _clave_tiempo_restante = clave
    if not estados.app.en_estado(estados.RUNNING, estados.PAUSED):
        texto = ""
    else:
        segundos = orq.tiempo_restante_s()
        texto = (config.TEXTO_TIEMPO_RESTANTE_SIN_DATOS if segundos is None
                 else config.TEXTO_TIEMPO_RESTANTE.format(
                     visual.formatear_duracion(segundos)))
    if texto != _texto_tiempo_restante:
        dpg.set_value(tag, texto)
        _texto_tiempo_restante = texto


def _texto_recuento(clave: str, modelos: list) -> str | None:
    """D162 — El recuento de un módulo, contado sobre los modelos CONSTRUIDOS y
    no sobre la selección ni el recorte: así dice lo que se entrena aunque una
    regla de enjambre.py cambie. None en Pooling, que no lleva recuento (§9.2).

    En Variantes la nota "solo se entrenan V0-Vk" sale cuando las palancas
    encendidas dan más combinaciones (2 elevado a su número) que modelos hay,
    es decir, cuando el recorte truncó; k es la mayor variante construida."""
    n = len(modelos)
    if clave in ("kernel", "filtros"):
        return config.TEXTO_RECUENTO_ACTIVOS.format(n=n)
    if clave == "profundidad":
        return config.TEXTO_RECUENTO_SELECCIONADOS.format(n=n)
    if clave == "variantes":
        texto = config.TEXTO_RECUENTO_VARIANTES.format(
            n=n, total=len(config.ETIQUETAS_VARIANTES))
        palancas = sum(orq.motor.seleccion_modulo[clave])
        if 2 ** palancas > n:
            texto += " · " + config.TEXTO_NOTA_VARIANTES.format(
                disp=config.ETIQUETAS_DISPOSITIVO[estados.app.dispositivo],
                ultima=max(m["variante"] for m in modelos))
        return texto
    return None


def _sincronizar_casillas_modulo():
    """D161 y D162 — Refleja en las casillas del módulo VISIBLE si están
    habilitadas, su valor y el recuento. La llama sincronizar_controles una vez
    por fotograma. Los juegos ocultos no se tocan.

    - HABILITADAS en IDLE y CONVERGED, salvo en Pooling, que es informativo.
      Con caché por módulo (D95): los juegos ocultos conservan lo que tenían.
    - EL VALOR SE COMPARA SIEMPRE CONTRA EL WIDGET, con dpg.get_value, y se
      reescribe si difiere del de orq.motor.seleccion_modulo. SIN CACHÉ, y es
      deliberado: un clic rechazado —por mínimo, por máximo, o sobre una
      casilla deshabilitada, que I27 deja marcar— cambia el widget y no el
      estado, y una caché sobre el estado no se enteraría. La razón de D150
      para no comparar contra el widget, no pelear con la mano del alumno
      mientras arrastra, no aplica: una casilla no se arrastra.
    - EL RECUENTO sale de orq.motor.modelos (_texto_recuento) y se escribe solo
      si el texto cambia."""
    clave = orq.motor.modulo_activo
    seleccion = orq.motor.seleccion_modulo[clave]
    if not dpg.does_item_exist(f"chk_{clave}_0"):
        return                     # construir_controles_modulo no ha corrido

    habilitado = (estados.app.en_estado(estados.IDLE, estados.CONVERGED)
                  and clave != "pooling")
    if _casillas_enabled_pintado.get(clave) != habilitado:
        for i in range(len(seleccion)):
            dpg.configure_item(f"chk_{clave}_{i}", enabled=habilitado)
        _casillas_enabled_pintado[clave] = habilitado

    for i, valor in enumerate(seleccion):
        tag = f"chk_{clave}_{i}"
        if dpg.get_value(tag) != valor:
            dpg.set_value(tag, valor)

    tag_recuento = f"txt_recuento_{clave}"
    modelos = orq.motor.modelos
    if modelos and dpg.does_item_exist(tag_recuento):
        texto = _texto_recuento(clave, modelos)
        if texto is not None and texto != _recuentos_pintados.get(clave):
            dpg.set_value(tag_recuento, texto)
            _recuentos_pintados[clave] = texto


# D180 — el nombre del conjunto con cuyos números se escribieron los textos
# que dependen de él: la notación de la barra global y las etiquetas y
# notaciones de los cinco juegos de casillas de Panel 3. None = todavía
# ninguno. Es la caché de idempotencia de D95, y basta con el nombre porque
# todo lo que estos textos leen sale de config.ARQUITECTURA_BASE_POR_DATASET,
# que está indexada por él.
_textos_dataset_pintados = None


def _sincronizar_textos_dataset():
    """D180 — Reescribe los textos que dependen del conjunto de datos cuando el
    conjunto cambia (D178). La llama sincronizar_controles una vez por
    fotograma, con caché sobre el nombre del conjunto (D95).

    QUÉ SE REESCRIBE, y por qué estos y no otros:

    - LA NOTACIÓN DE LA BARRA GLOBAL (txt_arquitectura). Cambian el número de
      clases y el tamaño de la capa FC: Fashion-MNIST termina en FC(64)->10 y
      EMNIST-Letters en FC(128)->26.
    - LAS ETIQUETAS DE LAS CASILLAS DE PANEL 3 y el texto a la derecha de cada
      fila. Los números salen de la Base del conjunto ACTIVO (D96): con SVHN,
      Filtros ×1 son 16/32 y no 8/16, y las seis notaciones de Profundidad
      cambian enteras.

    LOS CINCO JUEGOS SE RECORREN, TAMBIÉN LOS CUATRO OCULTOS, y es deliberado:
    un grupo oculto conserva lo que tenía pintado, así que dejar fuera los
    ocultos significaría que volver a un módulo que no estaba visible al
    cambiar de conjunto enseñaría los números del conjunto anterior — números
    plausibles, del conjunto equivocado, sin nada que delate el desfase. Es el
    mismo razonamiento por el que la caché de las casillas es por módulo.

    ⚠️ SOLO CAMBIAN TEXTO Y ETIQUETA; LOS WIDGETS NO SE RECONSTRUYEN (D101). El
    número de filas de cada módulo no depende del conjunto de datos —sale de
    config, no de la Base— así que las filas que hay son las mismas y basta con
    reescribir lo que dicen. Reconstruirlos volvería a abrir el fallo MUDO que
    D101 cerró: un widget recreado nace con su valor por defecto mientras la
    caché de idempotencia sigue creyendo haber pintado el anterior.

    LA GUARDA DE LONGITUD ES LA MISMA DE construir_controles_modulo, y hace
    falta aquí por el mismo motivo: si _filas_modulo devolviera de pronto otro
    número de filas, esto escribiría sobre tags que no existen o dejaría filas
    sin tocar, y en el segundo caso sin ningún error.
    """
    global _textos_dataset_pintados

    dataset = estados.app.dataset
    if dataset == _textos_dataset_pintados:
        return
    if not dpg.does_item_exist("txt_arquitectura"):
        return                     # la barra global todavía no existe

    dpg.set_value("txt_arquitectura", notacion_arquitectura(dataset))

    base = config.ARQUITECTURA_BASE_POR_DATASET[dataset]
    for clave in config.MODULOS_DISPONIBLES:
        if not dpg.does_item_exist(f"chk_{clave}_0"):
            return                 # construir_controles_modulo no ha corrido
        filas, _, _ = _filas_modulo(clave, base)
        if len(filas) != len(orq.motor.seleccion_modulo[clave]):
            raise RuntimeError(
                f"_sincronizar_textos_dataset: {clave!r} tiene {len(filas)} "
                f"filas con el conjunto {dataset!r} y "
                f"{len(orq.motor.seleccion_modulo[clave])} entradas de "
                f"selección en enjambre.py. El número de filas de un módulo "
                f"no debe depender del conjunto de datos.")
        for i, (etiqueta, derecha) in enumerate(filas):
            dpg.configure_item(f"chk_{clave}_{i}", label=etiqueta)
            tag_der = f"txt_der_{clave}_{i}"
            if derecha is not None and dpg.does_item_exist(tag_der):
                dpg.set_value(tag_der, derecha)

    _textos_dataset_pintados = dataset


def _sincronizar_combo_dataset():
    """D178 — Refleja en el desplegable de la barra global cuál es el conjunto
    de datos vigente. La llama sincronizar_controles una vez por fotograma.

    EL VALOR A MOSTRAR ES EL PENDIENTE SI LO HAY, Y SI NO EL CARGADO. Durante
    el fotograma que va entre el clic y la carga, estados.app.dataset todavía
    dice el anterior; escribirlo devolvería el desplegable a su valor viejo
    justo en el fotograma en que el alumno acaba de elegir, y lo que vería es
    su elección deshaciéndose sola un instante antes de que la ventana se
    congele.

    SE COMPARA CONTRA EL WIDGET, con dpg.get_value, Y NO CONTRA UNA CACHÉ.
    Mismo motivo que las casillas de Panel 3 (D162): quien cambia el widget es
    la mano del alumno, no este código, así que una caché sobre el estado no se
    entera de un cambio que el estado no llegó a registrar. El caso concreto:
    elegir el conjunto que YA está cargado. pedir_dataset no anota nada y no
    hay estado que cambie, pero el widget sí cambió si venía mostrando otra
    cosa; sin comparar contra él, se quedaría mintiendo.

    La razón de D150 para no comparar contra el widget —no pelear con la mano
    del alumno mientras arrastra— no aplica: un desplegable no se arrastra."""
    if not dpg.does_item_exist("combo_dataset"):
        return
    valor = orq.motor.dataset_pendiente or estados.app.dataset
    if dpg.get_value("combo_dataset") != valor:
        dpg.set_value("combo_dataset", valor)


def _texto_semilla(semilla: int) -> str:
    """El texto de la semilla en la barra global. Un solo sitio para el
    formato, que usan la construcción y _sincronizar_semilla."""
    return f"semilla: {semilla}"


def _sincronizar_semilla():
    """D187 — Refleja en la barra global la semilla vigente y si el dado está
    habilitado. La llama sincronizar_controles una vez por fotograma, con la
    disciplina de D95: repintar desde el estado, con caché.

    - EL DADO SE HABILITA SOLO EN IDLE, con caché sobre el booleano, como el
      deslizador de épocas máximas (D150). Deshabilitarlo no es la barrera,
      porque no bloquea la interacción (I27): la barrera está en
      app.pedir_semilla.
    - EL TEXTO SE ESCRIBE DESDE orq.motor.semilla, con caché sobre el valor y
      sin reconstruir el widget. Aquí no hace falta comparar contra el widget
      como en el desplegable (D178): el texto no lo cambia la mano del alumno,
      solo este código."""
    global _ultimo_enabled_semilla, _ultima_semilla_pintada
    if dpg.does_item_exist("btn_semilla"):
        habilitado = estados.app.en_estado(estados.IDLE)
        if habilitado != _ultimo_enabled_semilla:
            dpg.configure_item("btn_semilla", enabled=habilitado)
            _ultimo_enabled_semilla = habilitado
    if dpg.does_item_exist("txt_semilla"):
        semilla = orq.motor.semilla
        if semilla != _ultima_semilla_pintada:
            dpg.set_value("txt_semilla", _texto_semilla(semilla))
            _ultima_semilla_pintada = semilla


def sincronizar_controles():
    """Refleja estados.app.estado en los dos botones de Panel 3 (D44): la
    etiqueta del botón principal y la visibilidad del secundario 'Reiniciar'
    (D17: visible solo en PAUSED — en CONVERGED el principal ya se llama
    'Reiniciar' y hace lo mismo).

    La llama main.py una vez por frame, después de app.procesar_eventos(), así
    que una transición nacida de un evento del hilo se ve en el mismo frame.
    Idempotente: no llama a dpg si nada cambió. Conserva las guardas
    does_item_exist porque puede correr antes de que los tags existan.

    ⚠️ D95 — ESTA ES LA DISCIPLINA DE SINCRONIZACIÓN DEL PROYECTO, y desde el
    armazón de controles no hay empate: **repintar por fotograma desde el
    estado, con caché de idempotencia** (D44). Todo control que se conecte se
    escribe así.

    **Alternativa rechazada: el callback que se autocorrige**, como funcionaba
    `slider_epocas_max` con `cb_epocas_max_soltar` hasta D151. Se rechaza por
    dos motivos y el primero es dirimente: **un control inerte no tiene
    callback donde agarrarse**. Los cuatro controles de la barra global y los
    cinco botones de módulo nacen sin `callback=`, así que si la sincronización
    viviera en el callback, no habría ninguna. El segundo es que el estado es
    la única fuente de verdad —D31 y D44 lo fijaron para la máquina de
    estados— y un control que se corrige a sí mismo tiene una segunda.

    `slider_epocas_max` **fue la excepción documentada, y D151 la cerró**:
    desde §5.3 el deslizador se repinta por fotograma desde el estado, en
    _sincronizar_epocas_max, y su callback ya no se corrige a sí mismo. Esto
    cierra la nota diferida de §4.3 que decía que quien añadiera el cuarto
    widget de Panel 3 no tendría una regla que seguir. Ya la tiene, y es ésta.

    LOS CINCO BOTONES DE MÓDULO YA ESTÁN AQUÍ, por _sincronizar_modulo_activo
    (D123): se conectaron en D122 y con ellos se mueven el resaltado y el juego
    de casillas de Panel 3. LAS CASILLAS DE ESE JUEGO TAMBIÉN, desde D161, por
    _sincronizar_casillas_modulo, con una excepción a la caché que explica su
    docstring (D162). EL DESPLEGABLE DE CONJUNTO DE DATOS, desde D178, por
    _sincronizar_combo_dataset, y con él los textos que dependen del conjunto
    (D180): la notación de la barra global y las etiquetas de Panel 3. EL DADO
    Y EL TEXTO DE LA SEMILLA, desde D187, por _sincronizar_semilla.

    El reparto de la barra global es un texto (D100) y lo escribe
    _sincronizar_reparto, justo abajo."""
    global _ultima_etiqueta_btn, _ultimo_show_reiniciar

    # El espaciador del logo, que depende del ancho REAL de los controles de la
    # barra y por tanto no se puede calcular al construirla. Va aquí y no en
    # main.py porque main.py está fuera del alcance de esta tanda; su sitio
    # natural es una línea propia del bucle de dibujo.
    _sincronizar_reparto()
    _sincronizar_spacer_barra()
    # El deslizador temporal de Panel 1 (§4.5). Sigue esta disciplina con UNA
    # excepción, en RUNNING, que explica su docstring (D113).
    _sincronizar_deslizador()
    # El resaltado del módulo activo y el juego de casillas de Panel 3 (D123).
    _sincronizar_modulo_activo()
    # Las casillas del módulo visible y su recuento (D161, D162).
    _sincronizar_casillas_modulo()
    # El deslizador de épocas máximas (D150, D151).
    _sincronizar_epocas_max()
    # El tiempo restante junto al botón principal (D154).
    _sincronizar_tiempo_restante()
    # Las miniaturas de modelo de los controles de módulo (D155-D157).
    _sincronizar_miniaturas()
    # El desplegable de conjunto de datos de la barra global (D178).
    _sincronizar_combo_dataset()
    # Los textos que dependen del conjunto de datos (D180).
    _sincronizar_textos_dataset()
    # El dado y el texto de la semilla (D187).
    _sincronizar_semilla()

    etiqueta = estados.ETIQUETA_BOTON[estados.app.estado]
    if etiqueta != _ultima_etiqueta_btn:
        if dpg.does_item_exist("btn_principal"):
            dpg.configure_item("btn_principal", label=etiqueta)
            _ultima_etiqueta_btn = etiqueta

    mostrar = estados.app.en_estado(estados.PAUSED)
    if mostrar != _ultimo_show_reiniciar:
        if dpg.does_item_exist("btn_reiniciar"):
            dpg.configure_item("btn_reiniciar", show=mostrar)
            _ultimo_show_reiniciar = mostrar


def construir_panel3_controles():
    """Contenido real de Panel 3 §1.2/§1.3: botón principal, épocas máx. y la
    casilla de curvas de test de §9.1. Se llama después de
    construir_panel_vacio() para TAG_PANEL3, agregando contenido dentro del
    child_window ya existente."""
    with dpg.group(parent=config.TAG_PANEL3):
        dpg.add_spacer(height=4)
        with dpg.group(horizontal=True):
            dpg.add_spacer(width=16)
            dpg.add_button(tag="btn_principal",
                           label=estados.ETIQUETA_BOTON[estados.app.estado],
                           callback=cb_boton_principal, width=200)
            dpg.add_spacer(width=8)
            dpg.add_button(tag="btn_reiniciar", label="Reiniciar",
                           callback=cb_boton_reiniciar, width=110,
                           show=estados.app.en_estado(estados.PAUSED))
            # D154 — el tiempo restante, vacío al nacer. Lo escribe
            # _sincronizar_tiempo_restante.
            dpg.add_spacer(width=12)
            dpg.add_text("", tag="txt_tiempo_restante")
        dpg.add_spacer(height=10)
        with dpg.group(horizontal=True):
            dpg.add_spacer(width=16)
            dpg.add_slider_int(tag="slider_epocas_max",
                               label="Épocas máx.",
                               default_value=estados.app.epocas_max,
                               min_value=config.EPOCAS_MAX_MIN,
                               max_value=config.EPOCAS_MAX_TOPE, width=220)
            # D107 — LA CASILLA DE CURVAS DE TEST VA EN LA FILA DEL DESLIZADOR,
            # a su derecha, y no debajo como dibuja §9.1. Es una desviación
            # deliberada del esquema: una fila propia gastaría unos 19 px de
            # alto, y Panel 3 no tiene alto que gastar (ver D106, más abajo).
            # Aquí no añade ninguna fila. Hay precedente: la zona de
            # notificaciones que §9.1 pone en Panel 3 vive hoy en Panel 4.
            #
            # D137 — HABILITADA, CON CALLBACK Y NACIDA MARCADA. Marcada porque
            # §9.1 la dibuja marcada; el motivo de D96 para nacer desmarcada
            # —que Panel 2 no dibujaba curvas— ya no vale. El estado vive en
            # orq.motor.mostrar_curvas_test, que también nace en True.
            #
            # ⚠️ VA DENTRO DEL GRUPO HORIZONTAL y no entre el deslizador y su
            # registro de manejadores de abajo, que tiene que seguir enlazado a
            # "slider_epocas_max".
            dpg.add_spacer(width=24)
            dpg.add_checkbox(tag="chk_mostrar_test",
                             label=config.ETIQUETA_MOSTRAR_TEST,
                             default_value=True, enabled=True,
                             callback=cb_mostrar_test)
        with dpg.item_handler_registry() as hr:
            dpg.add_item_deactivated_after_edit_handler(
                callback=cb_epocas_max_soltar)
        dpg.bind_item_handler_registry("slider_epocas_max", hr)
        # D102 — AQUÍ HABÍA UN ESPACIADOR DE 16 PX, y se quitó para que los
        # controles del módulo quepan. Medido: en la ventana mínima, el bloque
        # de Profundidad —el de más filas— se salía de Panel 3 por 5 px con él
        # puesto, y Panel 3 no tiene barra de desplazamiento. No devolverlo
        # sin volver a medir en 1100×720.
        #
        # D106 — LAS MINIATURAS DE MODELO DE §9.1 SE APLAZARON hasta que la
        # métrica llegara a la interfaz: sin accuracy solo habrían enseñado una
        # etiqueta y un color, que la rejilla de Panel 1 ya da.
        #
        # D155 — EL APLAZAMIENTO TERMINÓ, y no en sección propia: con los 29 px
        # de abajo, una fila de miniaturas dejaría unos 10 px de holgura, la
        # fragilidad que D102 descartó. Van dentro de los controles de módulo,
        # detrás de cada casilla, y en Variantes en un bloque de ocho huecos
        # debajo del recuento. Ver construir_controles_modulo.
        #
        # LA MEDIDA QUE LO MOTIVÓ: en 1100×720 con Profundidad activo quedan
        # 29 px libres al pie de Panel 3. Es una MEDIDA, no una estimación:
        # sale de la captura de la ventana, localizando las filas de píxeles
        # que no son del color de fondo del panel (última fila con contenido
        # en y=687, borde inferior en y=717). Lo aplazado —la casilla en fila
        # propia, un separador y una fila de miniaturas— pedía unos 40 px, y
        # ESA cifra sí es una estimación, hecha a partir de la separación de
        # 19 px entre filas de casillas.


def _notacion_variante(filtros, pool_despues, fc_oculta, n_clases) -> str:
    """Notación compacta de UNA variante de Profundidad: Conv(8)->Pool->…->10.
    Mismo formato que `notacion_arquitectura` de la barra global, sin el
    optimizador, que ahí ya se anuncia una vez. La variante A3 es la Base y su
    notación coincide con la de la barra; es la forma rápida de ver en pantalla
    que la tabla copiada de enjambre.py sigue cuadrando."""
    f = config.FLECHA_NOTACION
    partes = [f"Conv({n})" + (f"{f}Pool" if pool else "")
              for n, pool in zip(filtros, pool_despues)]
    if fc_oculta is not None:
        partes.append(f"FC({fc_oculta})")
    partes.append(str(n_clases))
    return f.join(partes)


def _filas_modulo(clave: str, base: dict) -> tuple:
    """Las filas de controles de un módulo, como (etiqueta, texto a la derecha),
    más dos banderas: si el módulo lleva recuento y si ese recuento comparte la
    primera fila.

    Los valores salen de §9.2 y los números de la Base del conjunto CARGADO, no
    de listas escritas a mano (D96): con SVHN, Filtros ×1 son 16/32 y no 8/16.

    D162 — NI QUÉ CASILLAS NACEN MARCADAS NI QUÉ DICE EL RECUENTO SE DECIDEN
    AQUÍ. Las casillas nacen con orq.motor.seleccion_modulo (D158), y el
    recuento nace vacío y lo escribe _sincronizar_casillas_modulo contando los
    modelos construidos. Hasta D162 esta función copiaba la regla de recorte de
    enjambre.py (D104) para adivinar las dos cosas; ya no hay copia.
    """
    f1, f2 = base["filtros_base"]
    if clave == "kernel":
        return [(e, None) for e in config.ETIQUETAS_KERNEL], True, True
    if clave == "filtros":
        filas = [(f"×{m} ({round(f1 * m)}/{round(f2 * m)})", None)
                 for m in config.MULTIPLICADORES_FILTROS]
        return filas, True, True
    if clave == "profundidad":
        fs = (f1, f2, 2 * f2)
        filas = []
        for i, (idx, pools, usa_fc) in enumerate(config.VARIANTES_PROFUNDIDAD):
            filas.append((f"A{i}", _notacion_variante(
                [fs[j] for j in idx], pools,
                base["fc_oculta"] if usa_fc else None, base["n_clases"])))
        return filas, True, True
    if clave == "pooling":
        # §9.2: "siempre 3 modelos, todos activos, checkboxes informativos no
        # editables". No pide recuento.
        return [(e, None) for e in config.ETIQUETAS_POOL], False, False
    if clave == "variantes":
        filas = [(nombre, desc.format(f=config.FLECHA_NOTACION))
                 for nombre, desc in config.PALANCAS_VARIANTES]
        # El recuento de Variantes va en FILA PROPIA y no comparte la primera,
        # a diferencia de los otros. MEDIDO en la ventana mínima: la fila de AE
        # ocupa 447 px y "8 modelos activos (de 8 posibles)" 231, así que
        # juntas con su separación de 24 suman 702 px, y Panel 3 tiene 660. Con
        # el recuento en su fila el bloque mide 601 de ancho y 76 de alto:
        # Variantes tiene alto de sobra y lo que le falta es ancho.
        return filas, True, False
    raise RuntimeError(
        f"_filas_modulo: módulo {clave!r} desconocido. Los válidos son los de "
        f"config.MODULOS_DISPONIBLES; si se añadió uno allí, falta aquí su "
        f"juego de controles y Panel 3 lo dejaría vacío sin avisar.")


# D155 — cuántos huecos de miniatura tiene cada módulo: una por fila en los
# cuatro primeros, ocho en Variantes. Lo escribe construir_controles_modulo y
# lo lee _sincronizar_miniaturas para saber qué variantes tienen sitio.
_huecos_miniaturas = {}
# D95 — lo último escrito en cada miniatura, por (tag, atributo). Los juegos
# ocultos conservan lo que tenían, así que la caché sigue siendo verdad al
# volver a un módulo.
_miniaturas_pintadas = {}


def _construir_miniatura(tag_base: str, desplazamiento_y: int = 0):
    """D155 — El cuadrado de una miniatura: una lista de dibujo pequeña con un
    rectángulo relleno, centrado en el alto de una línea de texto y bajado
    `desplazamiento_y` px. Nace oculto y con un color provisional; lo enciende
    y lo colorea _sincronizar_miniaturas.

    El desplazamiento lo pasan las filas de los cuatro módulos, donde el
    cuadrado salía más alto que el texto (DESPLAZAMIENTO_Y_MINIATURA); los
    huecos de Variantes no lo pasan. Si el cuadrado bajado se sale del lienzo,
    se recorta sin aviso, así que no puede pasar de alto − lado − centrado."""
    lado, alto = config.LADO_MINIATURA_MODELO, config.ALTO_LIENZO_MINIATURA
    y0 = (alto - lado) // 2 + desplazamiento_y
    if not 0 <= y0 <= alto - lado:
        raise RuntimeError(
            f"_construir_miniatura: con un desplazamiento de "
            f"{desplazamiento_y} px el cuadrado de {lado} px empieza en "
            f"y={y0} y no cabe en un lienzo de {alto} px de alto; se "
            f"dibujaría recortado.")
    with dpg.drawlist(width=lado, height=alto, tag=f"mini_{tag_base}",
                      show=False):
        dpg.draw_rectangle((0, y0), (lado, y0 + lado),
                           color=config.COLOR_ATENUADO,
                           fill=config.COLOR_ATENUADO,
                           tag=f"mini_rect_{tag_base}")


def construir_controles_modulo():
    """Los controles específicos de cada módulo (§9.2), en Panel 3, debajo del
    deslizador de épocas.

    D161 — LAS CASILLAS DE KERNEL, FILTROS, PROFUNDIDAD Y VARIANTES FUNCIONAN:
    llevan _cb_casilla_modulo con user_data (clave, índice) y nacen con el
    valor de orq.motor.seleccion_modulo. Nacen deshabilitadas y las habilita
    _sincronizar_casillas_modulo en IDLE y CONVERGED. Las de Pooling siguen
    inertes, deshabilitadas y sin `callback=` (D94): §9.2 las quiere
    informativas.

    D101 — LOS CINCO JUEGOS SE CONSTRUYEN A LA VEZ, AL ARRANCAR, y se muestra
    solo el del módulo activo ocultando los otros cuatro. NINGUNO SE DESTRUYE NI
    SE RECONSTRUYE NUNCA. **El motivo es un fallo MUDO registrado en las notas
    diferidas de §4.3**: un widget reconstruido nace con su valor por defecto
    mientras la caché de idempotencia sigue creyendo haber pintado el anterior,
    así que el sincronizador se salta la escritura y la interfaz queda
    desfasada sin error, sin excepción y sin nada que mirar. Construyendo los
    cinco una sola vez, ese fallo no puede ocurrir. Es la misma razón por la que
    la barra global se construye una vez (D97).

    **Alternativa rechazada**: crear solo el juego del módulo activo y rehacerlo
    al cambiar de módulo. Es lo natural, y es lo que hará falta el día que los
    módulos se conecten de verdad —el juego de Profundidad dependerá de cuántas
    variantes permita el hardware—. Ese coste se paga entonces, cuando haya
    algo que perder, no mientras solo se dibuja.

    ⚠️ OCULTAR NO SE DA POR SUPUESTO. En este proyecto la configuración de Dear
    PyGui ya ha mentido cuatro veces sobre su conducta (I26, I27, I30 y el
    comodín del tema deshabilitado), así que que `show=False` exista no prueba
    que un grupo oculto deje de ocupar sitio. Se comprobó midiendo en pantalla
    dónde queda el bloque visible.

    D102 — EL RECUENTO COMPARTE LA PRIMERA FILA, y se quitó el espaciador de
    16 px que cerraba el bloque de épocas. Medido en la ventana mínima
    (1100×720): Panel 3 tiene 223 px y el bloque de Profundidad —seis casillas
    más el recuento en fila propia— medía 133 px y se salía por 5 px, sin barra
    de desplazamiento que lo delatara. **Alternativas rechazadas**: quitar solo
    el espaciador (11 px de holgura, que cualquier retoque de fuente vuelve a
    desbordar en silencio), dar barra de desplazamiento a Panel 3, y poner las
    casillas en dos columnas, que no cabe a lo ancho con la notación que §9.2
    pide a la derecha de cada una.

    ⚠️ LOS TEXTOS SE ATENÚAN A MANO, y no por descuido de D98: `add_text` no
    acepta `enabled` en la versión instalada, así que un texto no puede estar
    deshabilitado y el tema deshabilitado no le llega nunca. Es el mismo
    recurso que ya usa `txt_arquitectura`.

    El mínimo de modelos activos que §9.2 exige —dos en Kernel, Filtros y
    Profundidad— y el máximo de Profundidad los aplica el motor, en
    enjambre.problema_seleccion (D159), y los avisa app.fijar_casilla_modulo.

    D155 — LAS MINIATURAS DE MODELO VAN AQUÍ, y se construyen una vez con todo
    lo demás (D101). En Kernel, Filtros, Profundidad y Pooling cada casilla ya
    ES un modelo, así que detrás de ella van su cuadrado de color y su
    accuracy; es lo que por fin relaciona en pantalla el color de un modelo con
    su hiperparámetro. En Variantes las casillas son palancas y no modelos, y
    los ocho modelos van en un bloque propio debajo del recuento, en dos filas
    de cuatro, con cuadrado, etiqueta y accuracy. Las columnas se alinean
    rellenando con espacios hasta la etiqueta más larga de cada columna, lo
    que supone una fuente de ancho fijo: es la misma suposición de un ancho por
    carácter que ya usan las etiquetas de Panel 2 (ANCHO_CHAR_ROTULO, D127), y
    no está comprobada en pantalla para estos textos.
    """
    base = config.ARQUITECTURA_BASE_POR_DATASET[estados.app.dataset]
    activo = orq.motor.modulo_activo
    for clave in config.MODULOS_DISPONIBLES:
        filas, recuento, recuento_en_fila = _filas_modulo(clave, base)
        seleccion = orq.motor.seleccion_modulo[clave]
        # Las filas salen de las copias de config y la selección de las tablas
        # de enjambre.py. Si dejan de tener la misma longitud, una casilla
        # quedaría sin entrada en la selección, o al revés, sin ningún aviso.
        if len(filas) != len(seleccion):
            raise RuntimeError(
                f"construir_controles_modulo: {clave!r} tiene {len(filas)} "
                f"filas en Panel 3 y {len(seleccion)} entradas de selección "
                f"en enjambre.py. Las copias de config han dejado de coincidir.")
        with dpg.group(parent=config.TAG_PANEL3, tag=f"grp_modulo_{clave}",
                       show=(clave == activo)):
            for i, (etiqueta, derecha) in enumerate(filas):
                with dpg.group(horizontal=True):
                    dpg.add_spacer(width=16)
                    if clave == "pooling":
                        dpg.add_checkbox(tag=f"chk_{clave}_{i}", label=etiqueta,
                                         default_value=seleccion[i],
                                         enabled=False)
                    else:
                        dpg.add_checkbox(tag=f"chk_{clave}_{i}", label=etiqueta,
                                         default_value=seleccion[i],
                                         enabled=False,
                                         callback=_cb_casilla_modulo,
                                         user_data=(clave, i))
                    if clave != "variantes":
                        # D155 — la miniatura del modelo de esta fila, con un
                        # espaciador a cada lado del cuadrado.
                        sep = config.SEPARACION_MINIATURA_MODELO
                        dpg.add_spacer(width=sep)
                        _construir_miniatura(
                            f"{clave}_{i}", config.DESPLAZAMIENTO_Y_MINIATURA)
                        dpg.add_spacer(width=sep)
                        dpg.add_text(" " * config.ANCHO_TEXTO_ACCURACY,
                                     tag=f"txt_acc_{clave}_{i}")
                    if derecha is not None:
                        dpg.add_spacer(width=8)
                        # D180 — CON TAG, que hasta ahora no tenía: este texto
                        # es la notación de la variante y depende del conjunto
                        # de datos, así que hay que poder reescribirlo. Solo lo
                        # llevan las filas que tienen texto a la derecha; las
                        # de Kernel y Pooling no lo tienen y no lo necesitan.
                        dpg.add_text(derecha, tag=f"txt_der_{clave}_{i}",
                                     color=config.COLOR_ATENUADO)
                    # D162 — el recuento nace vacío; lo escribe
                    # _sincronizar_casillas_modulo.
                    if i == 0 and recuento and recuento_en_fila:
                        dpg.add_spacer(width=24)
                        dpg.add_text("", tag=f"txt_recuento_{clave}",
                                     color=config.COLOR_ATENUADO)
            if recuento and not recuento_en_fila:
                with dpg.group(horizontal=True):
                    dpg.add_spacer(width=16)
                    dpg.add_text("", tag=f"txt_recuento_{clave}",
                                 color=config.COLOR_ATENUADO)
            if clave == "variantes":
                _construir_huecos_variantes()
                _huecos_miniaturas[clave] = len(config.ETIQUETAS_VARIANTES)
            else:
                _huecos_miniaturas[clave] = len(filas)


def _anchos_columnas_variantes() -> list:
    """D155 — El ancho en caracteres de cada columna de huecos de Variantes: la
    etiqueta más larga de esa columna. Sale de ETIQUETAS_VARIANTES, no de
    números escritos a mano."""
    etiquetas = config.ETIQUETAS_VARIANTES
    cols = config.COLUMNAS_MINIATURAS_VARIANTES
    return [max(len(e) for e in etiquetas[c::cols]) for c in range(cols)]


def _construir_huecos_variantes():
    """D155 — Los ocho huecos de miniatura de Variantes, en filas de
    COLUMNAS_MINIATURAS_VARIANTES, debajo del recuento. Cada hueco: cuadrado y
    un texto con la etiqueta del modelo y su accuracy. Los grupos van con
    separación horizontal CERO y espaciadores explícitos, para que el ancho de
    la fila dependa solo de lo que se pone en ella: la separación por defecto
    se suma entre cada par de elementos, y con doce por fila la ESTIMACIÓN es
    que la fila se saldría del ancho de Panel 3 en la ventana mínima. No está
    medido."""
    cols = config.COLUMNAS_MINIATURAS_VARIANTES
    n = len(config.ETIQUETAS_VARIANTES)
    for inicio in range(0, n, cols):
        with dpg.group(horizontal=True, horizontal_spacing=0):
            dpg.add_spacer(width=16)
            for j in range(inicio, min(inicio + cols, n)):
                if j > inicio:
                    dpg.add_spacer(width=config.SEPARACION_HUECOS_VARIANTES)
                _construir_miniatura(f"variantes_{j}")
                dpg.add_spacer(width=4)
                dpg.add_text("", tag=f"txt_acc_variantes_{j}")


def _pintar_miniatura(tag: str, atributo: str, valor):
    """D95 — Escribe un atributo de un elemento de miniatura solo si difiere
    de lo último escrito."""
    if _miniaturas_pintadas.get((tag, atributo)) == valor:
        return
    if atributo == "valor":
        dpg.set_value(tag, valor)
    else:
        dpg.configure_item(tag, **{atributo: valor})
    _miniaturas_pintadas[(tag, atributo)] = valor


def _sincronizar_miniaturas():
    """D155-D157 — Colores y textos de las miniaturas del módulo ACTIVO, desde
    orq.motor.modelos. La llama sincronizar_controles una vez por fotograma, y
    solo escribe lo que difiere de lo último pintado (D95). Los juegos ocultos
    no se tocan.

    D157, ENMENDADA POR D160 — CADA HUECO SE EMPAREJA CON SU MODELO POR EL
    CAMPO "variante", NUNCA POR POSICIÓN NI POR "id". La variante es el índice
    del modelo en la tabla de enjambre.py, y las filas de _filas_modulo van en
    ese mismo orden (A0 → variante 0 … A5 → variante 5; en Variantes, V0 →
    variante 0 …). D157 emparejaba por id, que entonces era ese índice; desde
    que las casillas eligen variantes salteadas el id es la posición en la
    lista (D25) y ya no lo es: con Kernel sin 5×5, el modelo 5×7 tiene id 2 y
    variante 3, y por id pintaría su color en la fila de 5×5.
    - Un modelo sin hueco lanza RuntimeError: sería un modelo sin sitio en
      Panel 3, y la tabla copiada de enjambre.py habría dejado de coincidir.
    - UN HUECO SIN MODELO CONSERVA SU SITIO (D163): tiene los mismos
      caracteres que uno con modelo, para que no se mueva lo que va detrás
      —la notación de Profundidad, el recuento de la primera fila y los
      huecos siguientes de Variantes—. El lienzo sigue visible y se oculta
      solo el rectángulo; en Variantes el texto es la etiqueta de
      ETIQUETAS_VARIANTES con el relleno de su columna, un espacio y
      ANCHO_TEXTO_ACCURACY espacios en lugar de la accuracy, y en Kernel,
      Filtros y Profundidad son esos espacios solos. Ocultar el lienzo no
      basta: los espaciadores de alrededor están fuera de él y se quedan, el
      hueco se encoge y lo de detrás se corre a la izquierda.

    D156 — la accuracy es app.accuracy_mostrada, la de la época que enseña la
    celda del modelo en Panel 1."""
    clave = orq.motor.modulo_activo
    modelos = orq.motor.modelos
    if not modelos or clave not in _huecos_miniaturas:
        return
    n_huecos = _huecos_miniaturas[clave]
    por_variante = {}
    for m in modelos:
        if not 0 <= m["variante"] < n_huecos:
            raise RuntimeError(
                f"_sincronizar_miniaturas: el modelo de variante "
                f"{m['variante']} ({m['etiqueta']!r}) no tiene hueco en el "
                f"módulo {clave!r}, que tiene {n_huecos}. La tabla de Panel 3 "
                f"ha dejado de coincidir con la de enjambre.py (D157, D160).")
        por_variante[m["variante"]] = m
    anchos = (_anchos_columnas_variantes() if clave == "variantes" else None)
    for i in range(n_huecos):
        base = f"{clave}_{i}"
        m = por_variante.get(i)
        # El lienzo se ve SIEMPRE, con modelo o sin él: es lo que guarda el
        # sitio del hueco. Sin modelo se apaga solo el rectángulo de dentro.
        _pintar_miniatura(f"mini_{base}", "show", True)
        if m is None:
            _pintar_miniatura(f"mini_rect_{base}", "show", False)
            etiqueta = (config.ETIQUETAS_VARIANTES[i] if anchos is not None
                        else None)
            acc = " " * config.ANCHO_TEXTO_ACCURACY
        else:
            color = tuple(m["color"])
            _pintar_miniatura(f"mini_rect_{base}", "color", color)
            _pintar_miniatura(f"mini_rect_{base}", "fill", color)
            _pintar_miniatura(f"mini_rect_{base}", "show", True)
            etiqueta = m["etiqueta"]
            acc = visual.formatear_accuracy(orq.accuracy_mostrada(m)).ljust(
                config.ANCHO_TEXTO_ACCURACY)
        if anchos is not None:
            ancho = anchos[i % config.COLUMNAS_MINIATURAS_VARIANTES]
            texto = f"{etiqueta.ljust(ancho)} {acc}"
        else:
            texto = acc
        _pintar_miniatura(f"txt_acc_{base}", "valor", texto)


_ancho_logo_actual = {"valor": 0}


def recalcular_paneles(ancho: int, alto: int):
    """Callback de resize: reaplica las proporciones 60/40, 65/35 y
    reajusta el spacer de la barra para mantener el logo a la derecha."""
    g = calcular_geometria(ancho, alto)
    dpg.configure_item(config.TAG_BARRA,  width=ancho, height=config.BARRA_H)
    dpg.configure_item(config.TAG_PANEL1, width=g["ancho_izq"], height=g["alto_sup"])
    dpg.configure_item(config.TAG_PANEL2, width=g["ancho_der"], height=g["alto_sup"])
    dpg.configure_item(config.TAG_PANEL3, width=g["ancho_izq"], height=g["alto_inf"])
    dpg.configure_item(config.TAG_PANEL4, width=g["ancho_der"], height=g["alto_inf"])
    if _ancho_logo_actual["valor"]:
        _ajustar_spacer_barra(ancho, _ancho_logo_actual["valor"])


# ── I27 — la configuración de Dear PyGui NO ES AUTORIDAD SOBRE SU CONDUCTA ──
# Tres casos ya, y por eso deja de ser anécdota y pasa a ser un patrón que hay
# que dar por supuesto al escribir contra esta biblioteca:
#
# (1) `enabled=False` NO BLOQUEA LA INTERACCIÓN. Apaga el callback —eso lo
#     verificó el Patrón 1 de experimentos/05_controles.py en la Etapa 0— y
#     aplica el tema deshabilitado, que es literalmente lo que promete su
#     documentación instalada: "turns off functionality of widget and applies
#     the disabled theme". Pero el deslizador SE ARRASTRA y vuelve solo, y el
#     desplegable SE ABRE. Observado en pantalla, no deducido.
# (2) `delete_item` NO LIBERA EL ALIAS en la misma pasada, y recrear con el
#     mismo tag revienta con "Alias already exists" envuelto en un SystemError
#     desde el binario. Es I26, resuelta en la galería y todavía viva en la
#     rejilla del enjambre.
# (3) UN `tab_bar` DICE ACEPTAR `enabled` Y LO RECHAZA. `get_item_configuration`
#     devuelve la clave con valor True para un tab_bar y para un tab, pero
#     `configure_item(tag, enabled=False)` lanza SystemError. La clave existe
#     para leerla y no para escribirla. Es lo que llevó a D95.
#
# LO QUE LOS TRES TIENEN EN COMÚN: preguntarle a Dear PyGui por la
# configuración de un item devuelve lo que se le pidió, no lo que hace. La
# única autoridad sobre la conducta es la pantalla.
#
# ⚠️ Y UN HUECO DE COBERTURA QUE CONVIENE NO REPETIR. El Patrón 1 de la Etapa 0
# verificó UNA cosa —que el callback no dispara— y de ahí se dio por supuesta
# OTRA —que el control es inerte—. Son distintas: un control puede no llamar a
# nadie y seguir moviéndose bajo el dedo, que es exactamente lo que pasaba. Una
# verificación cubre lo que ejercita y ni un milímetro más.
#
# ESTADO: (1) NO TIENE ARREGLO desde este archivo. Dear PyGui no expone la
# desactivación real de ImGui, así que lo que hay es mitigación: el tema de D98
# atenúa el control e IGUALA los colores de paso del ratón a los de reposo,
# para quitarle la señal de que reacciona. Un control que se arrastra y vuelve
# parece roto; uno atenuado que se arrastra y vuelve parece apagado, y esa
# segunda lectura es la que se busca.


def construir_tema_global() -> int:
    """Tema claro de la suite. Devuelve el tag del tema para bind_theme."""
    with dpg.theme() as tema:
        with dpg.theme_component(dpg.mvAll):
            dpg.add_theme_color(dpg.mvThemeCol_WindowBg,
                                config.COLOR_FONDO, category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_ChildBg,
                                config.COLOR_FONDO, category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_Border,
                                config.COLOR_BORDE, category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_Text,
                                config.COLOR_TEXTO, category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_FrameBg,
                                (220, 226, 232, 255), category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_FrameBgHovered,
                                (200, 210, 220, 255), category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_FrameBgActive,
                                (180, 194, 208, 255), category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_Button,
                                config.COLOR_BOTON, category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_ButtonHovered,
                                (55, 138, 221, 255), category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_ButtonActive,
                                (24,  95, 165, 255), category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_SliderGrab,
                                config.COLOR_KERNEL_3X3, category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_SliderGrabActive,
                                (24, 95, 165, 255), category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_CheckMark,
                                config.COLOR_KERNEL_3X3, category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_Header,
                                (210, 220, 230, 255), category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_HeaderHovered,
                                (190, 205, 220, 255), category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_ScrollbarBg,
                                config.COLOR_FONDO, category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_ScrollbarGrab,
                                (180, 190, 200, 255), category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_TitleBg,
                                config.COLOR_FONDO, category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_TitleBgActive,
                                (220, 226, 232, 255), category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_PopupBg,
                                (230, 236, 242, 255), category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_Tab,
                                (220, 226, 232, 255), category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_TabHovered,
                                (55, 138, 221, 180), category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_TabActive,
                                (55, 138, 221, 255), category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_Separator,
                                config.COLOR_BORDE, category=dpg.mvThemeCat_Core)

        # ── D98 — CÓMO SE VE UN CONTROL DESHABILITADO ───────────────────────
        # `theme_component(..., enabled_state=False)` es el mecanismo que Dear
        # PyGui ofrece para esto, y lo dice su propia documentación instalada:
        # el parámetro `enabled` de cualquier widget "turns off functionality of
        # widget and applies the disabled theme". Ese tema deshabilitado
        # EXISTE, pero hasta ahora este proyecto no lo había definido, así que
        # estaba vacío y un control apagado se dibujaba EXACTAMENTE IGUAL que
        # uno vivo. El botón del dado de la barra global y el botón "Reiniciar"
        # de Panel 3 eran indistinguibles en pantalla.
        #
        # **Alternativa rechazada**: atenuar a mano cada control, poniéndole un
        # color al construirlo. Se rechaza porque el aspecto de "apagado"
        # dejaría de ser una propiedad del ESTADO y pasaría a ser una propiedad
        # de quién se acordó de pintarlo: el control número doce que alguien
        # añada nacería con aspecto normal, y el fallo sería mudo. Con el tema,
        # todo lo que se deshabilite se atenúa sin que nadie tenga que
        # acordarse, hoy y cuando estos controles se conecten y empiecen a
        # apagarse y encenderse según la tabla de §9.3.
        #
        # LOS COLORES DE PASO DEL RATÓN SE IGUALAN A LOS DE REPOSO, y no es
        # adorno: es lo único que este tema puede hacer contra I27. Dear PyGui
        # NO bloquea la interacción de un control deshabilitado —el deslizador
        # se arrastraba y el desplegable se abría—, así que al menos se le quita
        # la señal de "esto reacciona": un control que no se ilumina al pasar
        # por encima invita mucho menos a pulsarlo.
        # ⚠️ UN COMPONENTE POR TIPO, Y NO UN `dpg.mvAll`. El comodín NO
        # DISCRIMINA: declarado con `enabled_state=False` no se aplica, y un
        # control deshabilitado sigue recibiendo el componente HABILITADO.
        # MEDIDO leyendo el color real de los píxeles de la ventana — con un
        # magenta chillón puesto en el componente habilitado, el botón del dado
        # y los botones de módulo inactivos salieron magenta. El mismo
        # `enabled_state=False` sobre un TIPO CONCRETO sí se aplica, y eso
        # también está medido: el tema propio del módulo activo, que es de tipo
        # `mvButton`, entró correctamente en la misma corrida.
        #
        # LA LISTA DE TIPOS VIVE EN config.TIPOS_DESHABILITABLES, en un solo
        # sitio, y allí está escrito el precio: un tipo que falte hace que ese
        # widget nazca con aspecto normal aunque esté deshabilitado, sin error y
        # sin aviso.
        #
        # Los nombres se resuelven aquí con getattr y no llegan ya resueltos
        # porque config.py no importa dearpygui y no debe — si lo hiciera,
        # importar `visual` o `estados` arrastraría Dear PyGui detrás y la
        # frontera que permite ejercerlos sin abrir ventana se rompería.
        for nombre_tipo in config.TIPOS_DESHABILITABLES:
            tipo = getattr(dpg, nombre_tipo, None)
            if tipo is None:
                raise RuntimeError(
                    f"construir_tema_global: config.TIPOS_DESHABILITABLES "
                    f"nombra {nombre_tipo!r}, que no existe en dearpygui "
                    f"{dpg.get_dearpygui_version()}. La lista guarda NOMBRES "
                    f"porque config.py no puede importar dearpygui, así que un "
                    f"nombre mal escrito no falla al cargar el módulo: falla "
                    f"aquí, que es donde se resuelve.")
            with dpg.theme_component(tipo, enabled_state=False):
                for col in (dpg.mvThemeCol_Text, dpg.mvThemeCol_TextDisabled):
                    dpg.add_theme_color(col, config.COLOR_ATENUADO,
                                        category=dpg.mvThemeCat_Core)
                # LOS TRES ESTADOS AL MISMO VALOR — reposo, ratón encima y
                # pulsado. No es adorno: un control deshabilitado que se
                # OSCURECE al pasar el ratón está diciendo que reacciona, y con
                # I27 —deshabilitar no bloquea la interacción— esa es la única
                # señal que se le puede quitar desde aquí.
                for col in (dpg.mvThemeCol_FrameBg,
                            dpg.mvThemeCol_FrameBgHovered,
                            dpg.mvThemeCol_FrameBgActive,
                            dpg.mvThemeCol_Button,
                            dpg.mvThemeCol_ButtonHovered,
                            dpg.mvThemeCol_ButtonActive,
                            dpg.mvThemeCol_Header,
                            dpg.mvThemeCol_HeaderHovered,
                            dpg.mvThemeCol_HeaderActive):
                    dpg.add_theme_color(col, config.COLOR_DESHABILITADO_FONDO,
                                        category=dpg.mvThemeCat_Core)
                for col in (dpg.mvThemeCol_SliderGrab,
                            dpg.mvThemeCol_SliderGrabActive):
                    dpg.add_theme_color(col, config.COLOR_BORDE,
                                        category=dpg.mvThemeCat_Core)
    return tema


def construir_tema_raiz() -> int:
    """Sin padding ni espaciado en la ventana raíz — elimina scroll."""
    with dpg.theme() as tema:
        with dpg.theme_component(dpg.mvWindowAppItem):
            dpg.add_theme_style(dpg.mvStyleVar_WindowPadding, 0, 0,
                                category=dpg.mvThemeCat_Core)
            dpg.add_theme_style(dpg.mvStyleVar_ItemSpacing,   0, 0,
                                category=dpg.mvThemeCat_Core)
    return tema


def construir_tema_notificacion() -> int:
    """Tema de la zona de notificación §9.4. Debe aplicarse al child_window
    contenedor, NUNCA a un group interior (ChildBg no afecta a group)."""
    with dpg.theme() as tema:
        with dpg.theme_component(dpg.mvAll):
            dpg.add_theme_color(dpg.mvThemeCol_ChildBg,
                                config.COLOR_NOTIF_FONDO, category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_Border,
                                config.COLOR_NOTIF_BORDE, category=dpg.mvThemeCat_Core)
    return tema


def construir_tema_tarjeta_panel4() -> int:
    """Tema de una tarjeta de métricas de §10.1. Como el de la zona de
    notificación, se aplica al child_window y NUNCA a un group interior: ChildBg
    no afecta a un group.

    Además de los dos colores lleva el RELLENO, que el de la notificación no
    necesita. Con los 8x8 px que Dear PyGui pone por defecto, las tres líneas
    de texto de la tarjeta piden unos 16 px más de alto, y esos 16 px por fila
    son 32 que Panel 4 no tiene: debajo de las dos filas va la zona de
    notificación de §9.4, que ocupa 32 px de alto fijos."""
    with dpg.theme() as tema:
        with dpg.theme_component(dpg.mvAll):
            dpg.add_theme_color(dpg.mvThemeCol_ChildBg,
                                config.COLOR_TARJETA_FONDO_PANEL4,
                                category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_Border,
                                config.COLOR_TARJETA_BORDE_PANEL4,
                                category=dpg.mvThemeCat_Core)
            dpg.add_theme_style(dpg.mvStyleVar_WindowPadding,
                                config.RELLENO_X_TARJETA_PANEL4,
                                config.RELLENO_Y_TARJETA_PANEL4,
                                category=dpg.mvThemeCat_Core)
    return tema


# El tema de tarjeta se construye UNA vez y lo comparten las ocho tarjetas de
# los dos paneles. Mismo modismo que _ancho_logo_actual: un dict de un solo
# campo, porque una reasignación a nivel de módulo pediría un `global` en cada
# lector. Llamar al constructor dos veces dejaría dos temas idénticos vivos y,
# peor, dos sitios donde retocar el relleno.
_tema_tarjeta_panel4_cache = {"valor": None}
_tema_lista_costo_cache = {"valor": None}


def _tema_tarjeta_panel4() -> int:
    if _tema_tarjeta_panel4_cache["valor"] is None:
        _tema_tarjeta_panel4_cache["valor"] = construir_tema_tarjeta_panel4()
    return _tema_tarjeta_panel4_cache["valor"]


def construir_tema_lista_costo_panel4() -> int:
    """D168 — Tema de la LISTA de modelos que va dentro de una tarjeta de
    costo: el mismo fondo que la tarjeta, sin borde propio y SIN RELLENO.

    Hacen falta las tres cosas. El fondo, porque un child_window anidado hereda
    el ChildBg del tema global —COLOR_FONDO, el del panel— y se recortaría
    dentro de la tarjeta como un rectángulo de otro color. El relleno a cero,
    porque el de la tarjeta ya se aplicó por fuera y volver a aplicarlo aquí lo
    sumaría dos veces sobre el alto de la lista. El borde no se apaga con un
    color sino con border=False al construirla."""
    with dpg.theme() as tema:
        with dpg.theme_component(dpg.mvAll):
            dpg.add_theme_color(dpg.mvThemeCol_ChildBg,
                                config.COLOR_TARJETA_FONDO_PANEL4,
                                category=dpg.mvThemeCat_Core)
            dpg.add_theme_style(dpg.mvStyleVar_WindowPadding, 0, 0,
                                category=dpg.mvThemeCat_Core)
    return tema


def _tema_lista_costo_panel4() -> int:
    if _tema_lista_costo_cache["valor"] is None:
        _tema_lista_costo_cache["valor"] = construir_tema_lista_costo_panel4()
    return _tema_lista_costo_cache["valor"]


def construir_logo(tex_logo: int, ancho_logo: int, alto_logo: int):
    """Inserta el add_image del logo. Se asume que ya está dentro de un
    group horizontal con el spacer expansivo aplicado por el caller.
    Lleva etiqueta porque `_ajustar_spacer_barra` lo oculta cuando no cabe
    (D105)."""
    dpg.add_image(tex_logo, tag="img_logo", width=ancho_logo,
                  height=alto_logo)


def notacion_arquitectura(dataset: str) -> str:
    """Notación compacta de la arquitectura Base del dataset más el
    optimizador, tal como la pide §3.1: Conv(8)->Pool->Conv(16)->Pool->FC(64)
    ->10 · Adam.

    Se COMPONE aquí y no hay constante con el texto ya hecho, porque el texto
    depende del dataset —la spec dice "Varía al cambiar dataset"— y una
    constante por dataset sería cuatro copias de la misma aritmética que
    config.ARQUITECTURA_BASE_POR_DATASET ya contiene. Vive en ui.py y no en
    config.py porque config.py no lleva lógica.

    ⚠️ DESCRIBE LA ARQUITECTURA BASE, NO EL ENJAMBRE QUE SE ESTÁ VIENDO. Los
    cinco módulos varían justo esto —el kernel, el número de filtros, la
    profundidad, el pooling—, así que en el módulo Filtros ninguno de los
    cuatro modelos en pantalla tiene los filtros que esta línea anuncia. Es lo
    que §3.1 pide: la barra global describe el punto de partida común, y de las
    variaciones habla el rótulo de cada celda. Quien lo conecte no debe
    "arreglarlo" haciéndolo seguir al modelo seleccionado.

    El pooling se da por hecho tras cada bloque porque es lo que hace la Base
    de los cuatro datasets: pool_despues=(True, True) en enjambre.py para todos
    los módulos salvo el de Pooling, que es precisamente el que lo varía.

    D103 — EL TEXTO TERMINA CON EL DISPOSITIVO Y SU RECORTE: "... · Adam · GPU
    (cap: 8)", como pide §3.1. Hace falta porque el recorte cambia cuántos
    modelos construyen Profundidad y Variantes, y sin este segmento nada en
    pantalla dice con qué máquina se corre. El fallo no aparece en una máquina
    con GPU: aparece en clase, en la de otro. Se lee de `estados.app`, que es
    quien detectó el dispositivo al arrancar.

    ⚠️ ESTO DECÍA QUE SE ESCRIBE UNA VEZ Y NO PASA POR `sincronizar_controles`,
    porque el dispositivo no cambia durante la sesión. LO QUE NO CAMBIA EN LA
    SESIÓN ES EL DISPOSITIVO, NO EL CONJUNTO DE DATOS, y este texto depende de
    los dos: el número de clases y el tamaño de la capa FC salen de
    ARQUITECTURA_BASE_POR_DATASET. Desde D178 el conjunto sí cambia, así que
    desde D180 este texto se repinta por fotograma desde el estado, en
    `_sincronizar_textos_dataset`, con caché sobre el nombre del conjunto
    (D95).
    """
    base = config.ARQUITECTURA_BASE_POR_DATASET[dataset]
    f = config.FLECHA_NOTACION
    partes = [f"Conv({n}){f}Pool" for n in base["filtros_base"]]
    partes.append(f"FC({base['fc_oculta']})")
    partes.append(str(base["n_clases"]))
    disp = config.TEXTO_DISPOSITIVO_BARRA.format(
        disp=config.ETIQUETAS_DISPOSITIVO[estados.app.dispositivo],
        cap=estados.app.max_modelos)
    return f.join(partes) + f" · {config.OPTIMIZADOR_NOMBRE} · {disp}"


def _cb_combo_dataset(sender, app_data, user_data):
    """D178 — El desplegable de conjunto de datos de la barra global. app_data
    es el nombre elegido. Llama al motor directamente, que desde D118 es lo
    permitido: los callbacks corren en el hilo del bucle de dibujo.

    NO HACE LA BARRERA DE ESTADO QUE HACEN LAS CASILLAS (D161), y es
    deliberado: cambiar de conjunto de datos SÍ está permitido en RUNNING, y lo
    que hace entonces es detener el entrenamiento y avisar, igual que cambiar
    de módulo (D120). La barrera de las casillas existía porque el motor
    lanzaría; aquí no hay nada que lanzar.

    Tampoco carga nada: pedir_dataset solo anota y notifica. Un callback que
    tardara diez segundos congelaría la ventana desde dentro del propio
    fotograma, sin haber llegado a presentar el aviso."""
    orq.pedir_dataset(app_data)


def _cb_dado(sender, app_data, user_data):
    """D187 — El dado de la semilla de la barra global. Solo llama a
    app.pedir_semilla, que anota la semilla nueva y avisa; la carga la hace
    app.procesar_cambio_semilla al principio del fotograma siguiente. La
    barrera de estado también está allí, porque el botón deshabilitado todavía
    puede recibir el clic (I27)."""
    orq.pedir_semilla()


def _controles_barra_global():
    """Los cuatro controles de §3.1. EL DESPLEGABLE DE CONJUNTO DE DATOS
    FUNCIONA desde D178, y EL DADO DE LA SEMILLA desde D187; el reparto es un
    texto (D100). Van dentro de `grp_barra_izquierda`, que es el grupo que
    `_ajustar_spacer_barra` mide para empujar el logo a la derecha — así que
    ensanchar esto no descoloca el logo, solo le deja menos sitio.

    D94 — UN CONTROL QUE TODAVÍA NO FUNCIONA SE DIBUJA DESHABILITADO. Atenuado
    y sin `callback=`, con el Patrón 1 verificado en la Etapa 0
    (`experimentos/05_controles.py`), cuya propiedad medida es que un control
    deshabilitado NO dispara su callback. **Alternativa rechazada**: dibujarlo
    con aspecto normal y sin conectar. Un control que se ve vivo invita a
    pulsarlo y **miente sobre lo que hace**; uno atenuado dice la verdad, que es
    "esto existirá y todavía no". El coste de la alternativa no es estético: un
    alumno que pulsa y no ve reacción concluye que el programa se ha colgado.

    D96 — LOS VALORES SON LOS REALES, NO VALORES DE DIBUJO. El desplegable marca
    `estados.app.dataset`, que es el conjunto de datos que de verdad está
    cargado, y la semilla sale de `orq.motor.semilla`. **Alternativa
    rechazada**: marcar siempre el primero de la lista y escribir un número de
    ejemplo, que es más simple y **miente desde el arranque** — hoy coincidirían
    por casualidad, porque los dos por defecto son los primeros, y dejaría de
    coincidir en cuanto alguien cambie una constante.

    La semilla se LEE del motor por la frontera ui → app, que es la permitida.
    Es un texto y no un campo editable, y lo sigue siendo con el dado conectado:
    §3.1 dice "Entero visible, no editable", y quien la cambia es el botón del
    dado.
    """
    # D178 — EL DESPLEGABLE DE CONJUNTO DE DATOS YA NO ES INERTE: nace
    # HABILITADO y con callback. Su callback no carga nada, solo anota la
    # petición; la carga ocurre al principio del fotograma siguiente, para que
    # el aviso llegue a dibujarse antes de que la ventana se congele. Ver
    # app.pedir_dataset y el comentario del orden del bucle en main.py.
    dpg.add_combo(config.DATASETS_DISPONIBLES,
                  tag="combo_dataset",
                  default_value=estados.app.dataset,
                  width=150, callback=_cb_combo_dataset)
    dpg.add_spacer(width=12)
    # D100 — EL REPARTO ES UN TEXTO CON LOS TAMAÑOS REALES, NO UN DESLIZADOR.
    # Nace VACÍO y lo rellena `_sincronizar_reparto` en cuanto los conjuntos
    # estén cargados; ver allí el porqué de las dos cosas.
    dpg.add_text("", tag="txt_reparto", color=config.COLOR_TEXTO)
    dpg.add_spacer(width=12)
    dpg.add_text(_texto_semilla(orq.motor.semilla), tag="txt_semilla",
                 color=config.COLOR_TEXTO)
    dpg.add_spacer(width=6)
    # D187 — el dado de §3.1, CONECTADO. Nace deshabilitado y lo habilita
    # _sincronizar_semilla en IDLE; su callback solo anota la semilla nueva, y
    # la carga ocurre al principio del fotograma siguiente, como en el
    # desplegable. Ver app.pedir_semilla.
    dpg.add_button(tag="btn_semilla", label="Dado", width=52, height=22,
                   enabled=False, callback=_cb_dado)
    dpg.add_spacer(width=12)
    dpg.add_text(notacion_arquitectura(estados.app.dataset),
                 tag="txt_arquitectura", color=config.COLOR_ATENUADO)


def construir_barra_global(ancho_viewport: int, tex_logo: int,
                            ancho_logo: int, alto_logo: int):
    """Construye la barra global de §3.1: los cuatro controles a la izquierda
    y el logo al extremo derecho. El spacer se recalcula en cada resize
    via recalcular_paneles(), igual que los paneles.

    D97 — SE CONSTRUYE UNA VEZ Y VIVE TODA LA SESIÓN. Ni esta barra ni la fila
    de módulos se destruyen ni se reconstruyen nunca. **Alternativa
    rechazada**: rehacerlas al cambiar de módulo, que es lo que haría falta si
    su contenido dependiera del módulo activo — y no depende, justamente porque
    §3.1 dice "persiste independientemente del módulo activo".

    **El motivo no es de gusto, es un fallo MUDO que está registrado como nota
    diferida de §4.3**: un widget reconstruido nace con su valor por defecto
    mientras la caché de idempotencia de `sincronizar_controles` sigue creyendo
    haber pintado el valor anterior, así que el sincronizador **se salta la
    escritura** y la interfaz queda desfasada sin error, sin excepción y sin
    nada que mirar. Construyendo una sola vez, ese fallo **no puede ocurrir
    aquí**. Los controles específicos por módulo (§9.2) SÍ cambian de forma al
    cambiar de módulo, y esa tanda tendrá que enfrentarlo de verdad.
    """
    with dpg.child_window(tag=config.TAG_BARRA, width=ancho_viewport,
                          height=config.BARRA_H, border=True,
                          no_scrollbar=True):
        with dpg.group(horizontal=True):
            dpg.add_spacer(width=16)
            # Grupo vertical con espaciador de centrado, el mismo recurso que
            # ya usaba el logo: sin él los controles se pegan al borde superior
            # de una barra de 60 px y quedan descolgados del logo, que sí está
            # centrado.
            with dpg.group():
                dpg.add_spacer(height=(config.BARRA_H - 22) // 2)
                with dpg.group(horizontal=True, tag="grp_barra_izquierda"):
                    dpg.add_text("", tag="txt_barra_info",
                                 color=(100, 100, 140, 255))
                    _controles_barra_global()
            dpg.add_spacer(width=1, tag="spacer_barra_derecha")
            with dpg.group():
                dpg.add_spacer(height=(config.BARRA_H - alto_logo) // 2)
                construir_logo(tex_logo, ancho_logo, alto_logo)
        _ajustar_spacer_barra(ancho_viewport, ancho_logo)


def _cb_boton_modulo(sender, app_data, user_data):
    """D122 — Un botón de módulo pulsado cambia el módulo activo.

    LA CLAVE VIAJA POR user_data Y NO POR CIERRE sobre la variable del bucle
    que crea los cinco botones: un cierre capturaría la VARIABLE y no su valor,
    así que los cinco acabarían pidiendo el último módulo de la lista. Es un
    fallo mudo —los botones responden, y todos hacen lo mismo— y por eso se
    evita por construcción en vez de comprobarse.

    LLAMA DIRECTAMENTE Y NO DIFIERE NADA AL BUCLE DE DIBUJO, que es lo que
    habría hecho falta antes: desde D118 los callbacks corren en el hilo del
    bucle, así que esto YA está dentro del fotograma. Sin esta frase, dentro de
    unos meses la llamada directa parece un descuido en vez de una consecuencia.
    """
    orq.cambiar_modulo(user_data)


def construir_modulos():
    """La fila de módulos de §3.2: cinco controles, uno por módulo, con el del
    módulo activo resaltado. Va entre la barra global y los cuatro paneles.

    D95 — SON BOTONES DESHABILITADOS Y NO UN `tab_bar`, y es una limitación
    MEDIDA de Dear PyGui 2.3.1, no una preferencia. Ni `add_tab_bar` ni
    `add_tab` ni `add_tab_button` aceptan `enabled` en su firma;
    `get_item_configuration` **sí devuelve la clave `enabled` con valor True**
    para un tab_bar y para un tab, así que parece que se puede, pero
    `configure_item(tag, enabled=False)` sobre cualquiera de los dos **se
    rechaza con un SystemError desde el binario** — la clave existe para leerla
    y no para escribirla. La misma forma de fallo que I26.

    La consecuencia es que un `tab_bar` no puede cumplir a la vez las dos cosas
    que este armazón necesita: **verse deshabilitado** (D94) y **no hacer nada
    al pulsarlo**. Sin `callback` sigue cambiando de pestaña, y no hay forma de
    atenuarlo. Un botón deshabilitado cumple las dos por construcción.

    **Alternativas rechazadas, las dos por lo mismo**: un `tab_bar` sin
    callback deja la marca donde el usuario la ponga mientras el módulo real
    sigue siendo otro —la interfaz mintiendo en pantalla, que es justo lo que
    D96 prohíbe—; y un `tab_bar` corregido cada fotograma desde el estado sería
    inerte de hecho, pero enseñaría un parpadeo al hacer clic y seguiría sin
    poder atenuarse.

    **Precio, y conviene tenerlo escrito**: esto NO es un `tab_bar`, así que
    cuando los módulos se conecten no basta con añadir `callback=`; habrá que
    decidir si se quedan como botones —que ya se ven y ya funcionan— o si se
    migran al widget de pestañas, y esa migración toca el layout.

    D96 — EL RESALTADO VA EN EL MÓDULO ACTIVO DE VERDAD, que sale de
    `orq.motor.modulo_activo`, no en el primero de la lista. Hoy coinciden
    porque `config.MODULO_DEFECTO` es "kernel" y kernel es el primero, y esa
    coincidencia es exactamente lo que haría invisible el error: leerlo del
    motor cuesta lo mismo y no deja de ser cierto cuando alguien cambie la
    constante por defecto.
    """
    # D99, REESCRITA POR D123 — EL MÓDULO ACTIVO SE DISTINGUE POR UN COLOR
    # PROPIO. Lo que decía antes describía un mundo que ya no existe: los cinco
    # botones deshabilitados, atenuados por el tema de estado deshabilitado de
    # D98, y el activo distinguido por llevar encima un tema que le devolvía el
    # aspecto NORMAL — se reconocía por ausencia de atenuación. Con D122 los
    # cinco están habilitados, así que ni el tema de D98 ni aquel tema de
    # rescate se aplican ya nunca, y no queda atenuación de la que el activo
    # pueda distinguirse por ausencia. Ahora lleva color propio y los otros
    # cuatro, el aspecto normal de cualquier botón del programa.
    #
    # ⚠️ EL enabled_state ES LA PARTE QUE MUERDE, y ya se pagó una vez: un tema
    # declarado con `theme_component(dpg.mvButton)` lleva por omisión
    # `enabled_state=True` y NO SE APLICA a un botón deshabilitado, y al revés
    # con `enabled_state=False`. El error no da excepción ni aviso: el color
    # declarado simplemente no llega a la pantalla. Este tema se declara con el
    # estado por omisión porque sus botones están habilitados; si algún día
    # vuelven a deshabilitarse, esta línea hay que cambiarla con ellos.
    #
    # Anotado y SIN COMPROBAR: la incidencia del botón del módulo activo que no
    # se distingue de los otros cuatro (I29) sigue abierta con la causa sin
    # establecer. Este cambio mueve el estado para el que se declara el tema,
    # así que si el resaltado pasa a verse habrá que comprobar si I29 se cierra
    # con esto. No se da por resuelta aquí: eso lo dice la pantalla.
    #
    # La mezcla de significados que D99 aceptaba a sabiendas —atenuado como "no
    # disponible" y como "no es el módulo activo"— DEJA DE EXISTIR, que es lo
    # que aquel comentario ya anticipaba: hoy los cinco se pueden pulsar y la
    # única lectura posible del resaltado es la buena.
    global _tema_modulo_activo
    with dpg.theme() as tema_modulo_activo:
        with dpg.theme_component(dpg.mvButton):
            # Los tres estados con el MISMO color: pulsar el módulo que ya está
            # activo no hace nada —cambiar_modulo vuelve en la primera línea—,
            # así que iluminarlo al pasar por encima prometería una respuesta
            # que no llega.
            for col in (dpg.mvThemeCol_Button, dpg.mvThemeCol_ButtonHovered,
                        dpg.mvThemeCol_ButtonActive):
                dpg.add_theme_color(col, config.COLOR_MODULO_ACTIVO,
                                    category=dpg.mvThemeCat_Core)
            # Texto claro sobre el azul pizarra. Se reusa COLOR_FONDO, que es el
            # tono más claro del tema, en vez de inventar una constante para un
            # solo uso.
            dpg.add_theme_color(dpg.mvThemeCol_Text, config.COLOR_FONDO,
                                category=dpg.mvThemeCat_Core)
    _tema_modulo_activo = tema_modulo_activo

    # D122 — LOS CINCO NACEN HABILITADOS Y EN LOS CUATRO ESTADOS. Lo manda §3.2
    # de la especificación: cambiar de módulo con el entrenamiento activo lo
    # detiene, conserva conjunto de datos y semilla, regenera el enjambre y deja
    # la aplicación en IDLE. La tabla de §9.3 NO tiene fila para estos botones
    # —su fila "Config. módulo" es la de las casillas de Panel 3, que siguen
    # inertes—, así que no hay nada ahí que los apague en ningún estado.
    #
    # NO SE ENLAZA AQUÍ EL TEMA DEL ACTIVO, aunque se sepa cuál es: lo hace
    # _sincronizar_modulo_activo en el primer fotograma, para que el resaltado
    # tenga UN SOLO escritor. Enlazarlo también aquí dejaría la caché de aquella
    # función creyendo que no ha pintado nada, y a partir de ahí las dos vías
    # podrían discrepar sin que nada avise.
    with dpg.group(horizontal=True, tag="grp_modulos"):
        dpg.add_spacer(width=16)
        for clave, etiqueta in zip(config.MODULOS_DISPONIBLES,
                                   config.ETIQUETAS_MODULO):
            tag = f"btn_modulo_{clave}"
            dpg.add_button(tag=tag, label=etiqueta, width=110, height=22,
                           callback=_cb_boton_modulo, user_data=clave)
            dpg.add_spacer(width=4)


def _ajustar_spacer_barra(ancho_viewport: int, ancho_logo: int):
    """Recalcula el ancho del spacer que empuja el logo a la derecha,
    a partir del ancho real ya ocupado por el contenido izquierdo, y decide si
    el logo cabe.

    D105 — CUANDO EL LOGO NO CABE, SE OCULTA en vez de dibujarse cortado. El
    nombre de la herramienta sigue en el título de la ventana, así que
    ocultarlo no quita información, y un logo partido por el borde ("Talle")
    parece un fallo de dibujo. **Alternativa rechazada**: subir
    config.ANCHO_MIN hasta que quepa. Dejaría obsoletas todas las medidas
    tomadas "en ventana mínima": el lado de miniatura de 64 px de la galería,
    el ancho de la rejilla del enjambre y la tabla de §4.4.

    I31 — EL CLAMP ESCONDÍA EL DESBORDAMIENTO. Antes de D105 esta función solo
    escribía `max(1, restante)`: cuando el contenido no cabía, `restante` salía
    negativo, el espaciador se quedaba en 1 px y el logo se dibujaba a partir
    de ahí, saliéndose de la ventana sin error ni aviso. El fallo existía desde
    que se construyó la barra. Lo tenía dormido un margen de un par de píxeles
    en 1100×720, y el segmento del dispositivo (D103), de unos 105 px, lo
    gastó. El espaciador se sigue escribiendo con ese clamp; lo que cambia es
    que no caber ya tiene una consecuencia visible y deliberada.

    ⚠️ EL ANCHO DEL LOGO SE RESTA AUNQUE ESTÉ OCULTO, y eso es lo que impide que
    la barra parpadee. Si se restara solo con el logo visible, al ocultarlo
    pasaría a caber, se volvería a mostrar, dejaría de caber, y así en cada
    llamada. Restándolo siempre, la decisión depende solo del ancho de la
    ventana, del ancho medido del grupo izquierdo y del ancho NOMINAL del logo
    que llega por parámetro, y ninguno de los tres cambia al mostrar u ocultar
    la imagen.
    """
    margen_derecho = 16
    ancho_izquierda = dpg.get_item_rect_size("grp_barra_izquierda")[0]
    restante = ancho_viewport - 16 - ancho_izquierda - ancho_logo - margen_derecho
    dpg.configure_item("spacer_barra_derecha", width=max(1, restante))
    dpg.configure_item("img_logo", show=(restante >= 1))


def construir_panel_vacio(tag: str, ancho: int, alto: int, titulo: str):
    """Panel placeholder con solo título — usado mientras no hay contenido
    real para ese panel en la etapa actual."""
    with dpg.child_window(tag=tag, width=ancho, height=alto, border=True,
                          no_scrollbar=True, no_scroll_with_mouse=True):
        dpg.add_spacer(height=8)
        dpg.add_text(f" {titulo}", color=config.COLOR_TEXTO)
        dpg.add_separator()


# ── Rejilla del enjambre — Panel 1, nivel superior (§4.3.b(4b)) ────────────
# Estado privado del módulo, en el mismo estilo que los cachés de idempotencia
# de D44: la interfaz recuerda qué pintó para no repintarlo, y todo lo que
# recuerda es reconstruible desde el motor.

_rejilla_actual = None          # RejillaCeldas vigente, o None si no hay
_firma_montada = None           # firma_enjambre() con la que se montó
_texturas_celda = {}            # {id_modelo: tag de su textura dinámica}
_claves_pintadas = {}           # {id_modelo: clave QUÍNTUPLE ya pintada}
_geometria_sucia = True         # ¿hay que recalcular rectángulos y redibujar?

_seleccion_pintada = None       # modelo_seleccionado con el que se dibujaron
                                # los bordes; None = todavía ninguno
_hover_pintado = None           # D146 — modelo_hover con el que se dibujaron
                                # los bordes; None es también "ninguno"
_medida_pintada = None          # (ancho_util, alto_franja) con la que se
                                # construyó la rejilla vigente (I25);
                                # None = todavía ninguna

TAG_DRAWLIST_ENJAMBRE = "drawlist_enjambre"
TAG_REGISTRO_CELDAS = "registro_texturas_celdas"
TAG_HANDLERS_ENJAMBRE = "handlers_enjambre"


def marcar_geometria_sucia():
    """Marca que los rectángulos de la rejilla hay que recalcularlos.

    TRES LLAMADORES, y conviene tenerlos contados: `al_redimensionar`, que es
    el callback de resize, y `_cb_clic_enjambre` y `_cb_clic_panel2` (D148),
    que la reusan para que el borde grueso de la selección se mueva sin esperar
    a la época siguiente. Durante un tiempo este docstring dijo que la llamaba
    el redimensionado y NADIE más, y era falso desde que el clic existe.

    No es una errata sin consecuencias: es el modo de fallo de I24 —el
    razonamiento en un sitio y la decisión en otro— y llegó a costar tiempo. Al
    investigar I25 el síntoma era que un clic SOBRE una celda corregía la
    rejilla y un clic en el HUECO no, que es exactamente lo que produce el
    segundo llamador junto con la guarda de `celda_en_punto`; este docstring
    invitaba a descartarlo justo cuando había que mirarlo.

    No recalcula ni redibuja aquí a propósito: el callback de resize se dispara
    muchas veces por segundo mientras se arrastra el borde, y redibujar en cada
    disparo haría el trabajo veinte veces para el mismo resultado. Marcando y
    dejando que el bucle lo recoja, veinte eventos se coalescen en UN
    redibujado.

    ⚠️ DESDE I25 EL REDIMENSIONADO YA NO DEPENDE DE ESTA MARCA para corregirse.
    El bloque (2-ter) de `sincronizar_celdas` compara la medida actual contra
    la que se pintó y marca por su cuenta, porque esta marca llegaba un
    fotograma ANTES que la medida nueva y se consumía en vano. La marca sigue
    haciendo falta —coalesce la ráfaga de eventos y cubre el clic—, pero ya no
    es lo único que puede corregir la rejilla.

    Es la filosofía de D44 aplicada a la rejilla: primero se mueve el estado,
    después se pinta.
    """
    global _geometria_sucia
    _geometria_sucia = True


def _cb_clic_enjambre(sender, app_data, user_data):
    """Clic sobre la lista de dibujo del enjambre: traduce el punto a índice de
    celda y selecciona ese modelo.

    ESTE ES EL CONSUMIDOR de `visual.celda_en_punto`, escrita y verificada en
    el primer commit de §4.3.b y sin usar hasta ahora. Y es lo que hace
    VERDADERA la afirmación de D71: el dibujo y el clic leen LOS MISMOS
    rectángulos, los que devolvió `calcular_rejilla` y que viven en
    `_rejilla_actual`. Aquí NO se recalcula geometría — recalcularla sería
    crear una segunda fuente que puede discrepar de la primera sin que nadie
    lo note, que es justo el modo de fallo que D71 elimina.

    Un clic que no cae en ninguna celda —el hueco entre dos, la banda del
    rótulo, o fuera de la fila— devuelve None y NO HACE NADA: ni selecciona ni
    imprime. Avisar de un clic en el vacío convertiría el uso normal del panel
    en ruido de consola.
    """
    if _rejilla_actual is None:
        return

    x, y = dpg.get_drawing_mouse_pos()
    indice = visual.celda_en_punto(_rejilla_actual, int(x), int(y))
    if indice is None:
        return

    orq.seleccionar_modelo(orq.motor.modelos[indice]["id"])
    # El borde grueso tiene que moverse YA, sin esperar a la época siguiente.
    # Se reusa la marca de geometría sucia en vez de inventar un camino nuevo:
    # el que existe ya redibuja los rectángulos, y redibujar tres u ocho es
    # gratis frente a la alternativa de una segunda ruta que mantener.
    marcar_geometria_sucia()


def _destruir_rejilla():
    """Borra los HIJOS de la lista de dibujo y el registro de texturas de la
    rejilla anterior.

    D124 — LA LISTA DE DIBUJO Y EL REGISTRO DE MANEJADORES NO SE TOCAN. Se crean
    una vez y sobreviven a todos los cambios de firma, porque ninguno de los dos
    depende de ella: el tamaño de la lista lo fija el bloque de geometría en
    cada redibujado, y el manejador es UNO para toda la lista, no uno por celda.
    Destruirlos y rehacerlos en la misma pasada costaba dos cosas, y las dos
    dejaban de ser teóricas en cuanto los botones de módulo se conectaron:

    1. LA REJILLA SE IRÍA DEBAJO DE LA GALERÍA (D109). La lista se creaba con
       `before=config.TAG_CONTENEDOR_DESLIZADOR`, y la zona de la galería se
       monta con ESE MISMO `before`. Recreada con la galería ya montada, la
       rejilla nueva aterrizaba detrás de ella. Mientras la firma solo cambiaba
       una vez por sesión no había galería todavía y no se notaba.
    2. EL ALIAS QUE NO SE LIBERA (I26). Las texturas `tex_celda_{id}` y el
       propio registro se recrean con el MISMO tag en la MISMA pasada, que es
       exactamente lo que revienta con "Alias already exists".

    De ahí que la liberación de alias vaya DESPUÉS del borrado y nunca antes:
    `delete_item` no suelta el alias en el acto, así que pedirlo antes no
    liberaría nada y el tag seguiría ocupado al recrearlo.
    """
    global _rejilla_actual
    if dpg.does_item_exist(TAG_DRAWLIST_ENJAMBRE):
        # children_only: la lista sobrevive, sus primitivas no.
        dpg.delete_item(TAG_DRAWLIST_ENJAMBRE, children_only=True)

    # Los tags a liberar se anotan ANTES de borrar nada, porque después
    # _texturas_celda queda vacío y ya no habría de dónde sacarlos. El registro
    # entra en la lista por derecho propio: también se recrea con su mismo tag.
    tags_alias = list(_texturas_celda.values()) + [TAG_REGISTRO_CELDAS]
    if dpg.does_item_exist(TAG_REGISTRO_CELDAS):
        dpg.delete_item(TAG_REGISTRO_CELDAS)
    _liberar_alias(tags_alias)

    _texturas_celda.clear()
    _claves_pintadas.clear()
    _rejilla_actual = None


def _medir_franja():
    """Mide Panel 1 y devuelve (ancho_util, alto_franja), o None si todavía no
    se puede medir.

    El ancho útil NO es el ancho del panel: se le descuenta
    config.MARGEN_INTERIOR_PANEL por el relleno y el borde del child_window,
    que es un valor SUPUESTO y no medido — ver su comentario en config.py. El
    alto de la franja es la fracción de D68 sobre el alto del panel.

    Mismo recurso que ya usa _ajustar_spacer_barra con el grupo de la barra:
    preguntarle a dpg por el tamaño real en vez de recalcularlo a partir del
    viewport, que daría el tamaño PEDIDO y no el concedido.
    """
    if not dpg.does_item_exist(config.TAG_PANEL1):
        return None
    ancho_panel, alto_panel = dpg.get_item_rect_size(config.TAG_PANEL1)
    if ancho_panel <= 0 or alto_panel <= 0:
        return None
    ancho_util = int(ancho_panel) - config.MARGEN_INTERIOR_PANEL
    alto_franja = int(alto_panel * config.FRACCION_FRANJA_ENJAMBRE)
    return ancho_util, alto_franja


def _clave_celda(modelo_dict):
    """Clave de repintado de UNA celda — textura, rótulo Y BARRA, la misma
    para las tres. SÉXTUPLE desde D84; era quíntuple, y antes triple.

    Devolver una sola clave para las dos cosas ES el mecanismo del invariante:
    con un único `if` y un único registro, textura y rótulo no pueden pintarse
    en fotogramas distintos ni contradecirse. No es una propiedad que haya que
    vigilar, es una que no se puede violar sin volver a partir la clave.

    QUÉ APORTA CADA CAMPO, Y POR QUÉ NINGUNO SE DEDUCE DE LOS OTROS. Esto está
    escrito con detalle a propósito: el comentario de `grad_cam_recibido` en
    enjambre.py ya explicaba el caso del cuarto campo con estas mismas palabras
    —y llevaba razón—, pero la clave no lo usaba. El fallo duró porque el
    razonamiento vivía en un sitio y la decisión en otro. Que los dos digan lo
    mismo es la mitad del arreglo.

    (1) token_visual — INVALIDACIÓN GLOBAL (D50). Reiniciar no cambia la época
        (vuelve a 0, que puede ser el valor que ya había) pero sí sube el
        token. Sin este campo, un reinicio no repintaría nada.
    (2) grad_cam_epoca — EL AVANCE. Es la época EFECTIVA de ESE modelo (D51),
        no la del enjambre: un modelo terminado se queda congelado en su última
        época sana mientras los demás avanzan.
    (3) imagen_visual_idx — LA IMAGEN CON LA QUE SE CALCULÓ EL MAPA (D183).
        Un clic en el carrete no mueve ni el token ni la época, y el mapa
        entero cambia. Antes este campo era la imagen ACTIVA, y fallaba (I34):
        la activa cambia en el fotograma del clic y el mapa un paquete
        después, así que la celda se repintaba con el fondo nuevo y el mapa
        viejo, la clave quedaba guardada con el índice nuevo, y al llegar el
        mapa nuevo ningún campo cambiaba y no se volvía a repintar. Con la
        imagen del mapa, la celda sigue enseñando la imagen vieja con su mapa
        hasta que llega el paquete, y entonces cambia entera. Nunca se pinta
        un mapa sobre una imagen para la que no se calculó.
    (4) grad_cam_recibido — ¿HA LLEGADO ALGO? NO se deduce de la época: esa
        época vale 0 al nacer el modelo, y una celda que FALLA en la época 0 la
        deja también en 0. Los dos casos darían el mismo número y son cosas
        distintas — es literalmente lo que dice enjambre.py. Sin este campo,
        el primer paquete del arranque no repinta: medido, con la celda
        pintada en (1, 0, 0), aplicar un paquete de época 0 la deja en
        (1, 0, 0), y la celda se queda en negro con "esperando" hasta la época
        siguiente. En reposo, para siempre.
    (5) grad_cam_actual is None — ¿TRAJO MAPA? NO se deduce de (4): con la
        celda fallida `recibido` también es True. Cierra el caso de DOS
        PAQUETES EN LA MISMA ÉPOCA, que existe por D75 — un clic en otra celda
        mueve la clave de petición y el hilo visual recalcula con el mismo
        token, la misma época y la misma imagen. Si la celda falló en el
        primero y no en el segundo, sin este campo la clave no se movería y la
        celda se quedaría en "sin mapa" con el mapa ya disponible.

    HACEN FALTA LOS DOS BOOLEANOS, no uno. Los estados de una celda son TRES
    —no ha llegado nada, llegó y falló, llegó bien— y el mapa es nulo en los
    dos primeros, así que un solo booleano no los separa.

    ALTERNATIVA RECHAZADA, y conviene que quede dicha porque es de las que se
    proponen solas: sustituir los dos booleanos por UN campo de tres valores
    calculado por una función compartida con visual.texto_rotulo, que ya
    distingue esos mismos tres estados. Es más elegante y ataría el rótulo y la
    clave a una sola definición. Se rechaza porque una clave de caché tiene que
    ser TONTA Y LOCAL: si dependiera de una función de presentación, cualquier
    refactor del texto cambiaría EN SILENCIO cuándo se repinta la celda, y ese
    acoplamiento no se ve al leer ninguno de los dos lados.

    (6) estado — CÓMO LE FUE AL MODELO (D84). Es el que pinta la mitad
        IZQUIERDA de la barra de estado. La mitad DERECHA ya la cubrían (4) y
        (5), que miran si llegó el paquete y si el mapa es nulo, pero el estado
        del modelo no lo cubría ninguno de los cinco: converger no mueve la
        época efectiva, ni la imagen del carrete, ni el token. Sin este campo,
        un modelo que converge no repintaría su barra hasta que cambiara otra
        cosa, y en reposo podría no cambiar nunca.

        Lo escribe el HILO DE ENTRENAMIENTO y se lee aquí, en el principal. No
        es un acceso nuevo ni hace falta sincronización: app.py ya lo lee desde
        el hilo principal en `_imprimir_cabecera` y en `_motivo_terminacion`.

    ⚠️ SUPOSICIÓN EXPLÍCITA, NO PROPIEDAD ESTRUCTURAL. La quíntuple cierra la
    transición mapa↔sin mapa dentro de una época, pero NO vería un segundo
    paquete que trajera mapa bueno con una probabilidad DISTINTA: los cinco
    campos serían idénticos. Hoy no puede ocurrir porque el cálculo es
    determinista — mismo snapshot, misma imagen y misma clase objetivo dan el
    mismo Grad-CAM—, y eso es una propiedad DEL CÁLCULO, no de la clave. El día
    que entre aleatoriedad en el camino visual (dropout en evaluación, una
    muestra al azar, cualquier no-determinismo de GPU que llegue al argmax)
    esta suposición deja de valer y nada avisará.
    """
    return (estados.app.token_visual,
            modelo_dict["grad_cam_epoca"],
            modelo_dict["imagen_visual_idx"],
            modelo_dict["grad_cam_recibido"],
            modelo_dict["grad_cam_actual"] is None,
            modelo_dict["estado"])


def _dibujar_rotulo(celda, modelo_dict):
    """Dibuja las dos líneas del rótulo de UNA celda, borrando antes las de la
    pasada anterior. Todo lo que decide QUÉ dice y DÓNDE va está en visual.py:
    aquí se extraen los datos, se llama y se dibuja.

    NO RECALCULA GEOMETRÍA. El rectángulo de la banda son los campos rot_* de
    la celda, y las coordenadas de cada línea salen de
    visual.posicion_lineas_rotulo. Ni una suma paralela — es D71 aplicado a lo
    que se pinta.

    LOS TAGS SON NECESARIOS, y no un adorno. Un draw_text es hijo del drawlist
    y no se puede "actualizar": o se reemplaza o se acumula encima del
    anterior, y el texto viejo asomando bajo el nuevo es ilegible sin ser un
    error. Con tag por modelo y línea, cada repintado borra exactamente lo
    suyo.

    ⚠️ EL COLOR REPITE LA PARTICIÓN QUE texto_rotulo YA HACE, y es una deuda
    consciente: "esperando" y "sin mapa" son AUSENCIAS y van atenuadas, pero
    texto_rotulo devuelve dos cadenas y no dice cuál de los tres casos produjo.
    Comparar linea1 con las constantes de config funcionaría hoy y sería frágil
    —bastaría una clase que se llamase igual—, así que se repite la condición.
    La forma de cerrarlo sería que texto_rotulo devolviera también el caso, y
    eso toca visual.py, que está fuera del alcance de este commit.
    """
    modelo_id = modelo_dict["id"]
    nombres = orq.motor.nombres_clase

    # Guarda de arranque. Ver el comentario de sincronizar_celdas sobre por qué
    # hoy no es alcanzable y por qué se pone igualmente.
    if nombres is None:
        raise RuntimeError(
            f"_dibujar_rotulo: motor.nombres_clase es None con el enjambre ya "
            f"montado (modelo id={modelo_id}). app.cargar_dataset() lo llena "
            f"ANTES de que regenerar_enjambre() cree motor.modelos, y sin "
            f"modelos no hay rejilla que dibujar, así que llegar aquí con None "
            f"significa que ese orden se rompió — un cambio de dataset que "
            f"falle a medias es el camino previsto (§7.4). Sin esta guarda el "
            f"fallo sería un TypeError dentro de visual.texto_rotulo, en el "
            f"bucle de render y sin decir de dónde viene.")

    recibido = modelo_dict["grad_cam_recibido"]
    resultado = modelo_dict["grad_cam_actual"]
    linea1, linea2 = visual.texto_rotulo(
        recibido, resultado, modelo_dict["grad_cam_epoca"], nombres)
    (p1, p2) = visual.posicion_lineas_rotulo(celda, linea1, linea2)

    atenuado = (not recibido) or (resultado is None)
    color = config.COLOR_ATENUADO if atenuado else config.COLOR_TEXTO

    for tag, texto, pos in ((f"rotulo_l1_{modelo_id}", linea1, p1),
                            (f"rotulo_l2_{modelo_id}", linea2, p2)):
        if dpg.does_item_exist(tag):
            dpg.delete_item(tag)
        # La cadena vacía NO se dibuja: un draw_text de "" es un item más que
        # mantener, borrar y contar, sin un solo píxel a cambio.
        if not texto:
            continue
        dpg.draw_text(pos, texto, size=config.TAM_TEXTO_ROTULO, color=color,
                      tag=tag, parent=TAG_DRAWLIST_ENJAMBRE)


def _dibujar_barra_estado(celda, modelo_dict):
    """Dibuja las dos mitades de la barra de estado de UNA celda, borrando
    antes las de la pasada anterior.

    QUÉ DICE CADA MITAD. La izquierda, cómo le fue al MODELO; la derecha, cómo
    le fue al CANAL VISUAL de esa celda. Los colores los deciden
    `visual.color_barra_modelo` y `visual.color_barra_celda`, y la regla que
    comparten está escrita allí: callar por defecto.

    NO RECALCULA GEOMETRÍA. Los tres rectángulos salen de los campos barra_*
    de la celda, que `visual.calcular_rejilla` ya resolvió. Es D71 aplicado a
    lo que se pinta, igual que en el rótulo.

    RECTÁNGULOS MACIZOS. `fill` y `color` con el mismo valor: `fill` pinta el
    interior y `color` el contorno, y con `fill` solo quedaría un borde blanco
    de un píxel alrededor —el defecto de `color` es blanco opaco—. El defecto
    de `fill` es (0, 0, 0, -255), un centinela de "sin relleno" y no un negro.

    LA MITAD DERECHA PUEDE NO EXISTIR. Cuando `color_barra_celda` devuelve
    None, su tag se borra y no se crea nada: misma regla que el rótulo con la
    cadena vacía. Un rectángulo transparente sería un item más que mantener,
    borrar y contar, sin un solo píxel a cambio.
    """
    modelo_id = modelo_dict["id"]
    color_izq = visual.color_barra_modelo(modelo_dict["estado"])
    color_der = visual.color_barra_celda(
        modelo_dict["grad_cam_recibido"],
        modelo_dict["grad_cam_actual"] is None)

    for tag, x_ini, x_fin, color in (
            (f"barra_izq_{modelo_id}", celda.barra_x0,
             celda.barra_x_izq_fin, color_izq),
            (f"barra_der_{modelo_id}", celda.barra_x_der_ini,
             celda.barra_x1, color_der)):
        if dpg.does_item_exist(tag):
            dpg.delete_item(tag)
        if color is None:
            continue
        dpg.draw_rectangle((x_ini, celda.barra_y0), (x_fin, celda.barra_y1),
                           color=color, fill=color,
                           tag=tag, parent=TAG_DRAWLIST_ENJAMBRE)


def sincronizar_celdas():
    """Los DOS niveles de Panel 1, en el orden en que se apilan: la rejilla del
    enjambre arriba y la galería del modelo seleccionado debajo. La llama
    main.py UNA VEZ POR FRAME, en el segundo tiempo — el de pintar.

    ⚠️ POR QUÉ LA GALERÍA SE LLAMA DESDE AQUÍ Y NO DESDE main.py. Lo natural
    sería una línea propia en el bucle de main.py, junto a las otras tres
    sincronizaciones. Está aquí porque §4.4 se declaró con un alcance de tres
    archivos —config.py, visual.py y ui.py— y main.py no era uno de ellos. No
    es una dependencia: las dos funciones son independientes y ninguna lee lo
    que la otra escribe. Cuando §4.6 tenga que tocar main.py de todas formas,
    esta llamada se sube ahí y este párrafo sobra.

    LA GALERÍA VA FUERA de _sincronizar_rejilla y no dentro, y eso sí importa:
    aquella tiene seis `return` tempranos —sin panel, sin enjambre, sin fondo
    del carrete (D52), sin poder medir la franja— y ninguno de los seis es
    motivo para dejar la galería sin sincronizar. Metida dentro, un carrete sin
    imagen en el índice activo congelaría también el nivel inferior.

    El CARRETE de clases de §4.6, al pie, va fuera por la misma razón.
    """
    _sincronizar_rejilla()
    _sincronizar_galeria()
    _sincronizar_carrete()


def _sincronizar_rejilla():
    """Monta, redimensiona y refresca la rejilla del enjambre.

    Idempotente: si nada ha cambiado, no toca dpg. Los tres motivos por los que
    sí hace algo están separados a propósito, porque cuestan cosas distintas:

    - cambia la FIRMA del enjambre → se rehacen las texturas y las primitivas
      de la lista de dibujo. Es lo caro, y pasa al cambiar de módulo o de
      dataset. NO es una reconstrucción completa desde D124: la lista de dibujo
      y su registro de manejadores se crean una vez y sobreviven — ver
      _destruir_rejilla, que explica qué costaba rehacerlas.
    - la GEOMETRÍA está sucia → se recalculan rectángulos y se redibuja, pero
      las texturas NO se tocan: son de resolución nativa y el escalado lo hace
      el widget, así que redimensionar la ventana no obliga a recrear ninguna.
    - cambia la CLAVE QUÍNTUPLE de un modelo (D73 revisada en §4.3.c) → se
      recompone solo esa celda, textura y rótulo a la vez.

    Conserva las guardas does_item_exist, como sincronizar_controles y
    sincronizar_notificacion: esto puede correr antes de que los tags existan.

    motor.nombres_clase A None NO ES ALCANZABLE DESDE AQUÍ HOY, y aun así
    _dibujar_rotulo lo comprueba. Lo que sostiene el "no es alcanzable" son
    cuatro hechos del disco, no la costumbre: (1) cargar_dataset() es el único
    que escribe nombres_clase; (2) arrancar() lo llama ANTES de
    regenerar_enjambre(), que es el único que crea motor.modelos; (3) esta
    función vuelve temprano si firma_enjambre() es None, y lo es sin modelos;
    y (4) las dos llamadas de arrancar() corren seguidas en el hilo principal,
    sin que el render loop pueda meter un frame entre medias.

    El cuarto hecho es el que caduca. Hoy NO EXISTE ningún control de cambio de
    dataset —estados.app.dataset se fija en el constructor y nadie lo mueve—,
    pero §7.4 de la spec ya lo describe, y ese día cargar_dataset() correrá con
    un enjambre montado. Si fallara a medias dejaría el carrete del dataset
    nuevo con los nombres del viejo, o con None. Por eso la guarda se pone
    ahora, mientras es barata.
    """
    global _rejilla_actual, _firma_montada, _geometria_sucia
    global _seleccion_pintada, _medida_pintada, _hover_pintado

    if not dpg.does_item_exist(config.TAG_PANEL1):
        return

    # (1) ¿Hay enjambre? En los primeros frames NO lo hay, y eso es normal:
    # app.arrancar() se llama con la ventana ya visible.
    firma = orq.firma_enjambre()
    if firma is None:
        return

    lado_nativo = firma[3]
    if not lado_nativo:
        return

    # (2) La firma cambió: reconstrucción completa.
    if firma != _firma_montada:
        _destruir_rejilla()

        negro = visual.textura_negra(lado_nativo)
        with dpg.texture_registry(tag=TAG_REGISTRO_CELDAS):
            for modelo_dict in orq.motor.modelos:
                tag = f"tex_celda_{modelo_dict['id']}"
                dpg.add_dynamic_texture(lado_nativo, lado_nativo, negro,
                                        tag=tag)
                _texturas_celda[modelo_dict["id"]] = tag

        # D124 — LA LISTA DE DIBUJO Y SU MANEJADOR, UNA SOLA VEZ EN TODA LA
        # SESIÓN. El `before` de aquí es lo que las ordena dentro de Panel 1, y
        # es el mismo que usa la galería: recrear la lista con la galería ya
        # montada dejaría la rejilla DEBAJO (D109). Creándola una vez, el orden
        # se fija cuando todavía no hay galería y ya no vuelve a decidirse.
        # Ver _destruir_rejilla, que es quien conserva las dos.
        if not dpg.does_item_exist(TAG_DRAWLIST_ENJAMBRE):
            dpg.add_drawlist(width=1, height=1, tag=TAG_DRAWLIST_ENJAMBRE,
                             parent=config.TAG_PANEL1,
                             before=config.TAG_CONTENEDOR_DESLIZADOR)

            # El clic va sobre la LISTA DE DIBUJO entera, no sobre cada celda:
            # las celdas son primitivas de dibujo, no widgets, y no tienen
            # manejadores propios. Es lo que D71 pedía de todas formas — una
            # sola lista, y la geometría resuelta por celda_en_punto.
            with dpg.item_handler_registry(tag=TAG_HANDLERS_ENJAMBRE):
                dpg.add_item_clicked_handler(callback=_cb_clic_enjambre)
            dpg.bind_item_handler_registry(TAG_DRAWLIST_ENJAMBRE,
                                           TAG_HANDLERS_ENJAMBRE)

        _firma_montada = firma
        _geometria_sucia = True
        _claves_pintadas.clear()
        _seleccion_pintada = None
        # Una rejilla destruida no tiene medida pintada. Sin esto, la
        # comparación de (2-ter) creería que la rejilla nueva ya se construyó
        # con la medida vigente.
        _medida_pintada = None

    # (2-bis) La selección cambió sin pasar por el clic. Ocurre al Reiniciar,
    # que devuelve modelo_seleccionado a 0 (regenerar_enjambre): sin esto, el
    # borde grueso se quedaría en la celda vieja hasta que otra cosa marcase la
    # geometría sucia, y podría no ocurrir nunca en reposo. El clic ya marca
    # por su cuenta; esto cubre a todos los demás escritores, presentes y
    # futuros, sin que tengan que acordarse.
    if orq.motor.modelo_seleccionado != _seleccion_pintada:
        _geometria_sucia = True
    # D146 — lo mismo para el modelo bajo el ratón, que también engrosa el
    # borde. Aquí no hay otro camino: el hover no pasa por ningún callback.
    if orq.motor.modelo_hover != _hover_pintado:
        _geometria_sucia = True

    # (2-ter) LA MEDIDA CAMBIÓ SIN QUE NADIE MARCARA — I25. El redimensionado
    # marca la geometría sucia en el MISMO fotograma en que pide los tamaños
    # nuevos con configure_item, pero `_medir_franja` pregunta por el tamaño
    # CONCEDIDO —a propósito, ver su docstring— y el concedido va exactamente
    # UN FOTOGRAMA por detrás del pedido. Está MEDIDO, no supuesto. Así que el
    # bloque (3) recalculaba con las medidas VIEJAS, ponía la marca a False, y
    # la medida buena llegaba al fotograma siguiente sin nadie que marcase: la
    # rejilla se quedaba del tamaño anterior PARA SIEMPRE. Solo la corregía un
    # clic SOBRE una celda, porque ese marca; uno en el hueco no.
    #
    # SE COMPARA EN VEZ DE ESPERAR UN FOTOGRAMA. Esperar ataría el arreglo a
    # que el desfase sea de uno, que es lo que hoy se mide pero no algo que
    # Dear PyGui prometa. Comparar funciona con cualquier desfase, y también
    # cuando el gestor de ventanas concede algo distinto de lo que se pidió —
    # que es un caso que `configure_item` no puede descartar.
    #
    # ES EL PATRÓN DEL BLOQUE (2-bis), y por su misma razón. Aquel cubre a los
    # escritores de la selección que no se acuerdan de marcar; aquí el que no
    # se acuerda es el gestor de ventanas, que ni siquiera podría.
    #
    # SI NO SE PUEDE MEDIR NO SE HACE NADA. El bloque (3) ya tiene su propio
    # camino para eso —vuelve con la marca PUESTA, para reintentar al fotograma
    # siguiente— y decidir lo mismo en dos sitios es la forma en que los dos
    # acaban discrepando.
    medida_actual = _medir_franja()
    if medida_actual is not None and medida_actual != _medida_pintada:
        _geometria_sucia = True

    # (3) Geometría sucia: recalcular rectángulos y redibujar. Las texturas se
    # conservan; solo cambian los pmin/pmax de cada draw_image.
    if _geometria_sucia:
        medida = _medir_franja()
        if medida is None:
            return
        ancho_util, alto_franja = medida
        n = len(orq.motor.modelos)
        try:
            _rejilla_actual = visual.calcular_rejilla(
                ancho_util, alto_franja, n,
                config.SEPARACION_CELDA, config.LADO_CELDA_MAX,
                config.ALTO_ROTULO_CELDA, config.ALTO_BARRA_ESTADO,
                config.HUECO_MITADES_BARRA)
        except RuntimeError as e:
            # La rejilla no cabe. No se dibuja nada, pero se avisa: Panel 1 va
            # sin barra de desplazamiento (no_scrollbar), así que sin este
            # aviso el fallo sería MUDO — las celdas simplemente no estarían.
            print(f"[rejilla] no se puede montar: {e}")
            _rejilla_actual = None
            # SE GUARDA LA MEDIDA QUE FALLÓ, y NO es simetría con el camino de
            # éxito. Sin esta línea la comparación de (2-ter) seguiría siendo
            # cierta en la pasada siguiente —la medida cambió y no consta que
            # se haya atendido—, el bloque volvería a entrar, volvería a fallar
            # y este aviso saldría UNA VEZ POR FOTOGRAMA, decenas por segundo,
            # mientras la ventana siguiera demasiado pequeña. Guardándola sale
            # una vez por cada TAMAÑO distinto que no quepa, que es la
            # frecuencia con la que el aviso informa en vez de estorbar.
            _medida_pintada = medida
            _geometria_sucia = False
            return

        dpg.configure_item(TAG_DRAWLIST_ENJAMBRE,
                           width=ancho_util, height=alto_franja)
        dpg.delete_item(TAG_DRAWLIST_ENJAMBRE, children_only=True)
        # ⚠️ LAS CLAVES SE INVALIDAN AQUÍ porque los RÓTULOS acaban de
        # desaparecer. La textura de una celda sobrevive a este delete_item
        # —vive en el registro de texturas y el draw_image solo la referencia—,
        # pero los draw_text son primitivas HIJAS del drawlist y se han
        # borrado con él. Sin este clear, la clave diría que la celda ya está
        # pintada y el rótulo no se volvería a dibujar: se esfumarían al
        # redimensionar la ventana, en silencio y solo entonces.
        #
        # El precio es un set_value de textura por celda que antes no se hacía,
        # y es despreciable donde está: este bloque solo corre al redimensionar
        # o al cambiar la firma, ya viene coalescido por marcar_geometria_sucia
        # y acaba de recrear el drawlist entero. Pagarlo aquí es lo que permite
        # que textura y rótulo compartan UNA clave, que es lo que garantiza que
        # no se separen.
        _claves_pintadas.clear()
        seleccionado = orq.motor.modelo_seleccionado
        hover = orq.motor.modelo_hover
        for celda in _rejilla_actual.celdas:
            modelo_dict = orq.motor.modelos[celda.indice]
            modelo_id = modelo_dict["id"]
            dpg.draw_image(_texturas_celda[modelo_id],
                           (celda.x0, celda.y0), (celda.x1, celda.y1),
                           parent=TAG_DRAWLIST_ENJAMBRE)
            # El color sale del DICCIONARIO DEL MODELO, no de una tabla local:
            # _crear_modelo ya lo asigna desde la paleta de §11 del módulo, y
            # duplicarlo aquí crearía dos fuentes que se desincronizan en
            # cuanto una de las dos cambie. Va tal cual, sin conversión: las
            # paletas de config.py ya son tuplas RGBA de enteros 0–255, que es
            # exactamente lo que draw_rectangle espera.
            #
            # Grosores de §7.2: 3 px, y 5 si es el seleccionado. El borde rojo
            # del divergente NO entra aquí — depende del estado del modelo, no
            # de la selección, y va con el anillo de estado en §4.3.c.
            # D146 — el modelo bajo el ratón lleva también los 5 px, en
            # cualquiera de los dos paneles. Provisional: decide la pantalla.
            grosor = 5 if modelo_id in (seleccionado, hover) else 3
            dpg.draw_rectangle((celda.x0, celda.y0), (celda.x1, celda.y1),
                               color=modelo_dict["color"], thickness=grosor,
                               parent=TAG_DRAWLIST_ENJAMBRE)
        _seleccion_pintada = seleccionado
        _hover_pintado = hover
        # La medida CON LA QUE SE CONSTRUYÓ esta rejilla: la que devolvió
        # `_medir_franja` arriba en esta misma pasada, y no una nueva pedida
        # aquí. Es lo que hace que la comparación de (2-ter) signifique "la
        # rejilla está construida con esta medida" y no otra cosa parecida.
        #
        # ⚠️ HOY LA DIFERENCIA NO ES OBSERVABLE, y conviene decirlo en vez de
        # insinuar un peligro que no existe. Volver a medir aquí daría
        # EXACTAMENTE lo mismo, porque `_medir_franja` es idempotente dentro de
        # una pasada: entre aquella llamada y esta línea no ha pasado ningún
        # fotograma. Se comprobó comparando la traza de `_medida_pintada` con y
        # sin ese cambio a lo largo de un redimensionado completo, y salieron
        # idénticas paso por paso. Por eso NINGÚN control negativo cubre esta
        # elección: el mutante que la ejercía era equivalente y se retiró.
        #
        # Se escribe así de todos modos por no descansar en esa idempotencia,
        # que es una propiedad de hoy y no un contrato de nadie.
        _medida_pintada = medida

        _geometria_sucia = False

    if _rejilla_actual is None:
        return

    # (4) El fondo YA NO SE CALCULA AQUÍ UNA VEZ PARA TODAS: va por celda,
    # dentro del bucle de (5) y después de comprobar la clave, así que solo se
    # calcula para las celdas que se repintan. Es la imagen con la que se
    # calculó el mapa de esa celda (imagen_visual_idx, D183), no la activa:
    # tras un clic en el carrete cada celda sigue con la imagen vieja y su
    # mapa hasta que llega su paquete (I34). Sin paquete todavía, el índice es
    # None y se usa la activa, que da igual porque la celda se pinta en negro.
    # Un fondo None es D52 —carrete sin imagen en ese índice— y no un error:
    # esa celda se salta sin guardar su clave, que es lo que antes hacía aquí
    # un return temprano para todas.

    lut = visual.LUTS_DISPONIBLES[config.LUT_CAM]

    # (5) Refresco por celda. UNA clave, UN `if`, y textura y rótulo dentro:
    # así es imposible que uno se repinte sin el otro. Con dos claves separadas
    # el invariante había que vigilarlo; con una sola no hay nada que vigilar.
    if len(_rejilla_actual.celdas) != len(orq.motor.modelos):
        raise RuntimeError(
            f"sincronizar_celdas: la rejilla tiene "
            f"{len(_rejilla_actual.celdas)} celdas y el enjambre "
            f"{len(orq.motor.modelos)} modelos. Se emparejan POR POSICIÓN, así "
            f"que un desajuste rotularía cada celda con los datos de otro "
            f"modelo — legible y falso. La firma del enjambre debería haber "
            f"forzado la reconstrucción antes de llegar aquí.")

    for celda, modelo_dict in zip(_rejilla_actual.celdas, orq.motor.modelos):
        modelo_id = modelo_dict["id"]
        clave = _clave_celda(modelo_dict)
        if _claves_pintadas.get(modelo_id) == clave:
            continue

        # (4) El fondo de ESTA celda — ver el comentario de (4) arriba.
        idx_visual = modelo_dict["imagen_visual_idx"]
        if idx_visual is None:
            fondo = orq.fondo_carrete()
        else:
            fondo = orq.fondo_imagen_carrete(idx_visual)
        if fondo is None:
            continue

        # ⚠️ TRAMPA: `grad_cam_actual` NO es el array del mapa, es el
        # ResultadoGradCAM ENTERO; el array vive en su atributo `.cam`. El
        # nombre del campo invita al error y casi lo provoca.
        resultado = modelo_dict["grad_cam_actual"]
        if resultado is not None and not hasattr(resultado, "cam"):
            raise RuntimeError(
                f"sincronizar_celdas: grad_cam_actual del modelo "
                f"id={modelo_id} es {type(resultado).__name__} y no un "
                f"ResultadoGradCAM — se esperaba el objeto entero, cuyo array "
                f"2D vive en su atributo .cam. Pasarle a rgba_celda el objeto "
                f"equivocado fallaría DENTRO del bucle de render, que es el "
                f"peor sitio del programa para depurar.")
        mapa = resultado.cam if resultado is not None else None

        rgba = visual.rgba_celda(fondo, mapa, lut, config.ALFA_CAM_MAX,
                                 modelo_dict["grad_cam_recibido"])
        # ⚠️ RESERVA ABIERTA: numpy no lanza aquí en modo sin ventana —
        # comprobado en §4.3.b(4b)—, pero eso NO demuestra que el píxel llegue
        # a la pantalla: sin viewport no hay GPU detrás. Si en la corrida real
        # las celdas salieran NEGRAS, la conversión a lista (`rgba.tolist()`)
        # es el primer sospechoso, antes que la composición.
        dpg.set_value(_texturas_celda[modelo_id], rgba)

        # El rótulo y la barra, en el MISMO paso y bajo la MISMA clave. Que
        # estas tres líneas estén pegadas no es estilo: es el invariante.
        #
        # LA BARRA VA AQUÍ Y NO EN EL BLOQUE DE GEOMETRÍA, y el motivo es que
        # allí solo se repinta al redimensionar la ventana: un modelo que
        # converge no redimensiona nada, y su barra se quedaría del color
        # anterior hasta que alguien tocase el borde. Aquí la mueve el sexto
        # campo de la clave (D84).
        #
        # Y VA DESPUÉS DEL set_value DE LA TEXTURA por el orden de creación en
        # la lista de dibujo: Dear PyGui pinta los hijos en el orden en que se
        # añadieron, así que un rectángulo creado antes que la imagen quedaría
        # DEBAJO y no se vería. La imagen se crea en el bloque de geometría,
        # que ya corrió; estos tags se crean ahora y quedan encima.
        _dibujar_rotulo(celda, modelo_dict)
        _dibujar_barra_estado(celda, modelo_dict)
        _claves_pintadas[modelo_id] = clave


# ── Galería del modelo seleccionado — Panel 1, nivel inferior (§4.4) ───────
# Mismo estilo que el bloque de la rejilla de arriba: estado privado de módulo,
# todo reconstruible desde el motor, y la interfaz recordando qué pintó para no
# repintarlo.

_capas_montadas = None          # nº de capas con el que se montó la barra de
                                # pestañas; None = no hay galería montada
_geometria_galeria = None       # (filtros, medida) con la que se crearon las
                                # texturas vigentes (I25); None = ninguna
_clave_galeria_pintada = None   # clave de repintado ya volcada a las texturas
_texturas_galeria = {}          # {indice_capa: tag de su textura}
_drawlists_galeria = {}         # {indice_capa: tag de su lista de dibujo}
_tabs_galeria = {}              # {tag de la pestaña: indice_capa}
_mosaicos_galeria = {}          # {indice_capa: MosaicoGaleria vigente}

TAG_ZONA_GALERIA = "zona_galeria"
TAG_TABS_GALERIA = "tabs_galeria"
TAG_REGISTRO_GALERIA = "registro_texturas_galeria"


def _clave_galeria(modelo_dict):
    """Clave de repintado de la galería ENTERA — las tres pestañas a la vez,
    porque las tres se recomponen del mismo paquete y del mismo modelo.

    Hermana de _clave_celda y con su misma disciplina, pero NO la misma clave:
    aquélla habla de UNA celda del enjambre y mira su Grad-CAM; ésta habla del
    modelo SELECCIONADO y mira sus mapas de características. Comparten tres
    campos y difieren en los otros, y mezclarlas repintaría de más en un lado y
    de menos en el otro.

    (1) token_visual — INVALIDACIÓN GLOBAL (D50). Reiniciar no cambia la época
        —vuelve a 0, que puede ser el valor que ya había— pero sí sube el
        token. Sin este campo, un reinicio dejaría la galería del enjambre
        anterior en pantalla.
    (2) feature_maps_epoca — EL AVANCE. La época de los mapas que hay ahora
        mismo en el diccionario, que es la EFECTIVA de ese modelo (D51) y no la
        del enjambre: un modelo terminado se queda congelado en su última época
        sana mientras los demás avanzan.
    (3) imagen_visual_idx — LA IMAGEN CON LA QUE SE CALCULARON LOS MAPAS
        (D183). Cambiar de imagen no mueve ni el token ni la época, y los mapas
        cambian enteros. Antes este campo era la imagen ACTIVA, y fallaba
        (I34): en el fotograma del clic la clave cambiaba, la galería se
        repintaba con los mapas viejos y la clave quedaba guardada con el
        índice nuevo; al llegar los mapas nuevos ningún campo cambiaba y la
        galería se quedaba con la imagen anterior. Pasar el ratón por la
        rejilla no la arreglaba, porque eso solo vacía las claves de la
        rejilla. Con la imagen de los mapas, la clave cambia cuando cambian
        ellos.
    (4) modelo_seleccionado — QUÉ MODELO SE MIRA. Éste es el que más se parece
        a un campo deducible, así que conviene decir por qué no lo es. Hoy,
        cuando se selecciona otro modelo, app._aplicar_paquete deja su
        feature_maps a None hasta que llegue su paquete, así que el campo (5)
        se movería de todas formas y el repintado ocurriría igual. PERO eso es
        una propiedad de app.py, no de esta clave, y una clave de caché tiene
        que ser TONTA Y LOCAL — el mismo argumento que _clave_celda usa para
        rechazar un campo calculado por una función de presentación. Si algún
        día app.py conservara los mapas de los modelos no seleccionados, sin
        este campo la galería se quedaría en el modelo anterior EN SILENCIO,
        con la celda marcada diciendo otra cosa.
    (5) feature_maps is None — ¿HAY MAPAS? Separa "todavía no ha llegado nada"
        de "ya hay galería que pintar", que es lo que decide entre el rótulo de
        espera y el mosaico. NO se deduce de (2): feature_maps_epoca nace en 0
        y un modelo sin mapas en la época 0 la tiene también en 0.

    NO ENTRA el número de capas ni el de filtros. No es un olvido: eso es
    ESTRUCTURA y no contenido, y lo gobierna _geometria_galeria, que es quien
    rehace las texturas. Meterlo aquí repintaría sin que las texturas tuvieran
    el tamaño nuevo.
    """
    return (estados.app.token_visual,
            modelo_dict["feature_maps_epoca"],
            modelo_dict["imagen_visual_idx"],
            orq.motor.modelo_seleccionado,
            modelo_dict["feature_maps"] is None)


def _alto_zona_galeria():
    """Alto que le toca al child_window de la galería, o None si todavía no se
    puede medir.

    Es el espacio LIBRE bajo la franja del enjambre menos las dos reservas de
    D91 y sus separaciones. El libre se mide, no se calcula desde el viewport:
    el borde inferior de Panel 1 menos el borde inferior de la lista de dibujo
    del enjambre, los dos como Dear PyGui los concede.

    ⚠️ DOS MARCOS DE COORDENADAS, y confundirlos da un número plausible y
    falso. `pos` de Panel 1 es relativo a su padre, la ventana raíz, que está
    en (0,0) y ocupa el viewport entero — así que ahí `pos` coincide con la
    pantalla. `rect_min` de una lista de dibujo SÍ viene en pantalla. Los dos
    valores de esta resta están, por tanto, en el mismo marco. Medido, no
    supuesto: un child_window anidado da `pos` relativo a su padre, y Dear PyGui
    2.3.1 ni siquiera expone `rect_min` en el estado de un child_window.
    """
    if not (dpg.does_item_exist(config.TAG_PANEL1)
            and dpg.does_item_exist(TAG_DRAWLIST_ENJAMBRE)):
        return None
    est_panel = dpg.get_item_state(config.TAG_PANEL1)
    est_draw = dpg.get_item_state(TAG_DRAWLIST_ENJAMBRE)
    if "rect_min" not in est_draw or est_panel["rect_size"][1] <= 0:
        return None

    fin_franja = est_draw["rect_min"][1] + est_draw["rect_size"][1]
    libre = (est_panel["pos"][1] + est_panel["rect_size"][1]) - fin_franja
    alto = (libre - config.RESERVA_CARRETE - config.RESERVA_DESLIZADOR
            - 2 * config.SEPARACION_GALERIA)
    return alto if alto > 0 else None


def _medir_galeria():
    """Rectángulo disponible para el mosaico DENTRO de la pestaña activa, como
    (ancho, alto), o None si todavía no se puede medir.

    EL ALTO SE DESCUENTA DESDE LA ESQUINA QUE DEAR PYGUI CONCEDE a la lista de
    dibujo, y NO restando los 19 px que midió el arnés de §4.4 para una barra de
    pestañas. Los 19 sirvieron para dimensionar la reserva; usarlos aquí sería
    volver a calcular el tamaño PEDIDO en vez de preguntar por el concedido, que
    es justo lo que _medir_franja evita para la franja del enjambre. Si el tema
    cambia el relleno de las pestañas, esto lo sigue y aquello no.

    SE MIDE LA PESTAÑA ACTIVA Y NINGUNA OTRA. Una lista de dibujo dentro de una
    pestaña NO activa no está dispuesta: devuelve rect_min y rect_size a cero.
    Está medido. Las tres pestañas son estructuralmente idénticas, así que el
    rectángulo de la activa vale para las tres.

    EL ANCHO SALE DE LA ZONA Y NO DE LA LISTA DE DIBUJO, y es deliberado: el
    ancho de la zona no depende de lo que tenga dentro, mientras que la región
    disponible que reporta un hijo sí puede moverse cuando a ese hijo se le
    cambia el tamaño. Con la segunda fuente, configurar la lista de dibujo
    podría cambiar la medida que decidió configurarla, y el bloque de geometría
    entraría en bucle, rehaciendo texturas en cada fotograma.

    ⚠️ NO SE DESCUENTA EL RELLENO INTERIOR de la zona, que §4.4 midió en 1 px.
    Es sabido y aceptado: el mosaico se compone al mismo ancho con el que se
    cuentan las columnas, así que lo más que puede recortarse es UNA COLUMNA DE
    PÍXELES del borde de la última miniatura — no una miniatura entera.
    """
    indice = _tabs_galeria.get(dpg.get_value(TAG_TABS_GALERIA)) \
        if dpg.does_item_exist(TAG_TABS_GALERIA) else None
    if indice is None or indice not in _drawlists_galeria:
        return None
    tag_dl = _drawlists_galeria[indice]
    if not (dpg.does_item_exist(TAG_ZONA_GALERIA)
            and dpg.does_item_exist(tag_dl)):
        return None

    est_dl = dpg.get_item_state(tag_dl)
    est_zona = dpg.get_item_state(TAG_ZONA_GALERIA)
    est_panel = dpg.get_item_state(config.TAG_PANEL1)
    if "rect_min" not in est_dl or est_zona["rect_size"][0] <= 0:
        return None

    ancho = int(est_zona["rect_size"][0])
    fondo_zona = (est_panel["pos"][1] + est_zona["pos"][1]
                  + est_zona["rect_size"][1])
    alto = int(fondo_zona - est_dl["rect_min"][1])
    if ancho <= 0 or alto <= 0:
        return None
    return ancho, alto


def _liberar_alias(tags):
    """Suelta los alias de una tanda de tags ya borrados.

    ⚠️ delete_item NO LIBERA EL ALIAS EN EL ACTO. Borrar un item y volver a
    crear otro con el MISMO tag dentro de la misma pasada revienta con
    "Alias already exists", y no es una excepción tranquila: llega envuelta en
    un SystemError desde el binario de Dear PyGui, en medio del bucle de
    dibujo.

    Está MEDIDO, no supuesto, y se descubrió aquí, en la galería, que rehace
    sus texturas cada vez que se redimensiona la ventana o se selecciona un
    modelo con otro número de filtros y por tanto da con ello a la segunda.

    ⚠️ LA REJILLA DEL ENJAMBRE YA NO ESTÁ A SALVO, y este docstring decía que lo
    estaba. Decía que hacía lo mismo en _destruir_rejilla "y nunca lo pisó,
    porque su firma solo cambia una vez por sesión". Eso valía mientras los
    cinco botones de módulo eran inertes; desde D122 se puede cambiar de módulo
    cuantas veces se quiera, así que la rejilla rehace sus texturas con el mismo
    tag tantas veces como clics haya. Por eso _destruir_rejilla llama aquí desde
    D124.
    """
    for tag in tags:
        if dpg.does_alias_exist(tag):
            dpg.remove_alias(tag)


def _destruir_galeria():
    """Borra la zona, sus pestañas y las texturas de la galería anterior. Las
    pestañas y las listas de dibujo son hijas de la zona y se van con ella."""
    for tag in (TAG_ZONA_GALERIA, TAG_REGISTRO_GALERIA):
        if dpg.does_item_exist(tag):
            dpg.delete_item(tag)
    # Después del borrado y nunca antes: ver _liberar_alias.
    _liberar_alias([*_texturas_galeria.values(), *_drawlists_galeria.values(),
                    *_tabs_galeria])
    _texturas_galeria.clear()
    _drawlists_galeria.clear()
    _tabs_galeria.clear()
    _mosaicos_galeria.clear()


def _montar_galeria(n_capas: int, alto_zona: int):
    """Crea la zona de la galería con una pestaña por bloque convolucional y,
    dentro de cada una, la lista de dibujo que llevará su mosaico.

    ⚠️ RECONSTRUIR LA BARRA DEVUELVE LA PESTAÑA ACTIVA A LA PRIMERA. Ocurre
    solo cuando cambia el NÚMERO de capas, que hoy es únicamente al saltar entre
    modelos del módulo Profundidad (A0 tiene un bloque y A5 tres). Se acepta por
    ahora y queda anotado; la alternativa —conservar la pestaña y añadir o
    quitar solo las que sobran— es más código para un caso que el estudiante
    provoca a propósito y en el que mirar Conv1 es lo razonable.
    """
    with dpg.child_window(tag=TAG_ZONA_GALERIA, parent=config.TAG_PANEL1,
                          before=config.TAG_CONTENEDOR_DESLIZADOR,
                          height=alto_zona, border=True, no_scrollbar=True,
                          no_scroll_with_mouse=True):
        with dpg.tab_bar(tag=TAG_TABS_GALERIA):
            for i in range(n_capas):
                tag_tab = f"tab_galeria_{i}"
                with dpg.tab(label=f"Conv{i + 1}", tag=tag_tab):
                    tag_dl = f"dl_galeria_{i}"
                    dpg.add_drawlist(width=1, height=1, tag=tag_dl)
                    _drawlists_galeria[i] = tag_dl
                _tabs_galeria[tag_tab] = i


def _rehacer_texturas_galeria(filtros, medida):
    """Recrea UNA textura por capa al tamaño del mosaico que le toca. Devuelve
    False si no cabe a ningún lado candidato.

    D88 — UNA TEXTURA POR CAPA, NO UNA POR FILTRO. Con 128 filtros y tres capas
    serían hasta 384 texturas que crear y destruir en cada clic del enjambre, y
    ese trabajo es SILENCIOSO: una etiqueta reutilizada o una textura huérfana
    no lanzan nada, pintan una miniatura vieja donde debería haber una nueva y
    el estudiante compara con un filtro que ya no existe. Con una por capa hay
    tres cosas que gobernar y el fallo, si lo hay, es VISIBLE: la pestaña entera
    está mal, no una casilla dentro de ella.

    EL LADO ES COMÚN A LAS TRES PESTAÑAS, y sale de la capa con MÁS filtros. Si
    cada capa eligiera el suyo, Conv1 con ocho filtros saldría a 48 px y Conv2
    con dieciséis a 32, y el estudiante leería la diferencia de tamaño como una
    diferencia del dato cuando solo es cuántos cabían. Calculado sobre la capa
    más poblada, ese lado cabe en todas por construcción.

    La segunda llamada a elegir_lado_miniatura pasa una lista de UN SOLO
    candidato, el lado ya elegido: la misma función resuelve columnas y filas de
    cada capa sin que haya una segunda aritmética que mantener.
    """
    ancho, alto = medida
    mayor = visual.elegir_lado_miniatura(
        max(filtros), ancho, alto, config.SEPARACION_MINIATURA,
        config.LADOS_MINIATURA)
    if mayor is None:
        # Panel 1 va sin barra de desplazamiento, así que sin este aviso el
        # fallo sería MUDO: la galería simplemente no estaría. Sale UNA VEZ POR
        # CADA MEDIDA DISTINTA que no quepa, no una por fotograma, porque quien
        # llama guarda la geometría que falló — mismo mecanismo que el bloque de
        # geometría de _sincronizar_rejilla.
        print(f"[galeria] no cabe: {max(filtros)} filtros no entran en "
              f"{ancho}×{alto} px ni con miniaturas de "
              f"{min(config.LADOS_MINIATURA)} px.")
        _mosaicos_galeria.clear()
        return False

    if dpg.does_item_exist(TAG_REGISTRO_GALERIA):
        dpg.delete_item(TAG_REGISTRO_GALERIA)
    # Después del borrado y nunca antes: ver _liberar_alias. Este es el camino
    # que lo destapó — se recorre en cada redimensionado.
    _liberar_alias(_texturas_galeria.values())
    _texturas_galeria.clear()
    _mosaicos_galeria.clear()

    with dpg.texture_registry(tag=TAG_REGISTRO_GALERIA):
        for i, n_filtros in enumerate(filtros):
            mosaico = visual.elegir_lado_miniatura(
                n_filtros, ancho, alto, config.SEPARACION_MINIATURA,
                (mayor.lado,))
            if mosaico is None:
                continue
            tag = f"tex_galeria_{i}"
            dpg.add_dynamic_texture(
                mosaico.ancho_px, mosaico.alto_px,
                visual.lienzo_hueco(mosaico.ancho_px, mosaico.alto_px,
                                    config.COLOR_HUECO_GALERIA),
                tag=tag)
            _texturas_galeria[i] = tag
            _mosaicos_galeria[i] = mosaico

    # Las listas de dibujo ocupan el rectángulo ENTERO, no el del mosaico: así
    # el rótulo de espera se ve cuando no hay mapas, y el mosaico queda arriba a
    # la izquierda cuando los hay.
    for tag_dl in _drawlists_galeria.values():
        dpg.configure_item(tag_dl, width=ancho, height=alto)
    return True


def _pintar_galeria(modelo_dict):
    """Vuelca los mapas del modelo seleccionado a las texturas de las pestañas.

    ⚠️ EL ORDEN DENTRO DE LA LISTA DE DIBUJO IMPORTA: Dear PyGui pinta los
    hijos en el orden en que se añadieron. Se borra el contenido anterior y se
    añade UNA sola primitiva —la imagen o el rótulo—, así que aquí no hay nada
    que se pueda quedar debajo; el aviso queda por si mañana se añade una
    segunda.

    SIN MAPAS NO ES UN ERROR y no lleva excepción ni línea de consola: el campo
    vale None hasta que llega el primer paquete, y también en todos los modelos
    que no son el seleccionado. Se escribe una línea corta y se espera.
    """
    mapas = modelo_dict["feature_maps"]
    lut = visual.LUTS_DISPONIBLES[config.LUT_GALERIA]

    for i, tag_dl in _drawlists_galeria.items():
        dpg.delete_item(tag_dl, children_only=True)
        if i not in _mosaicos_galeria:
            continue
        if mapas is None or i >= len(mapas):
            dpg.draw_text((6, 6), config.TEXTO_GALERIA_ESPERANDO,
                          size=config.TAM_TEXTO_ROTULO,
                          color=config.COLOR_ATENUADO, parent=tag_dl)
            continue
        mosaico = _mosaicos_galeria[i]
        bloque, ancho_px, alto_px = visual.componer_mosaico(
            mapas[i], lut, mosaico.lado, mosaico.columnas, mosaico.filas,
            config.SEPARACION_MINIATURA, config.COLOR_HUECO_GALERIA)
        dpg.set_value(_texturas_galeria[i], bloque)
        dpg.draw_image(_texturas_galeria[i], (0, 0), (ancho_px, alto_px),
                       parent=tag_dl)


def _sincronizar_galeria():
    """Monta, redimensiona y refresca la galería del modelo seleccionado.

    Tres motivos para hacer algo, separados porque cuestan cosas distintas —
    misma estructura que _sincronizar_rejilla:

    - cambia el NÚMERO DE CAPAS → se rehace la barra de pestañas entera. Solo
      ocurre en el módulo Profundidad.
    - cambia la GEOMETRÍA, que aquí son dos cosas a la vez: el rectángulo
      concedido (redimensionar la ventana) o los filtros por capa del modelo
      seleccionado (un clic en otra celda del enjambre). Se rehacen las
      texturas, porque add_dynamic_texture fija sus dimensiones al crearla.
    - cambia la CLAVE de repintado → se recomponen los mosaicos.

    ⚠️ EL DESFASE DE UN FOTOGRAMA (I25). Dear PyGui concede el tamaño de un item
    UN FOTOGRAMA DESPUÉS de que se pida con configure_item. Está medido, y en la
    rejilla del enjambre costó una incidencia: el bloque de geometría recalculaba
    con las medidas viejas, apagaba su marca, y la medida buena llegaba al
    fotograma siguiente sin nadie que la recogiera — la rejilla se quedaba del
    tamaño anterior PARA SIEMPRE.

    Aquí se cierra con el mismo recurso y no con una espera: se guarda la
    geometría CON LA QUE SE CONSTRUYÓ la galería y se compara con la actual en
    cada pasada. Comparar funciona con cualquier desfase, y también cuando el
    gestor de ventanas concede algo distinto de lo que se pidió, que es un caso
    que configure_item no puede descartar. Esperar un fotograma ataría el
    arreglo a que el desfase sea de uno, que es lo que hoy se mide pero no algo
    que Dear PyGui prometa.
    """
    global _capas_montadas, _geometria_galeria, _clave_galeria_pintada

    if not dpg.does_item_exist(config.TAG_PANEL1):
        return
    if orq.firma_enjambre() is None:
        return

    modelo_dict = orq.motor.modelos[orq.motor.modelo_seleccionado]
    filtros = tuple(modelo_dict["arquitectura"]["filtros"])

    alto_zona = _alto_zona_galeria()
    if alto_zona is None:
        return

    # (1) Cambió el número de capas: se rehace la barra de pestañas.
    if len(filtros) != _capas_montadas:
        _destruir_galeria()
        _montar_galeria(len(filtros), alto_zona)
        _capas_montadas = len(filtros)
        _geometria_galeria = None
        _clave_galeria_pintada = None
        # Se vuelve SIN medir: la zona acaba de crearse y su rectángulo todavía
        # no está concedido. Lo estará al fotograma siguiente, y el bloque (3)
        # lo recogerá por comparación.
        return

    # (1-bis) La ventana cambió de tamaño y el alto que le toca a la zona ya no
    # es el que tiene. Se pide el nuevo; el concedido llegará después y lo
    # recoge (3).
    if dpg.get_item_configuration(TAG_ZONA_GALERIA)["height"] != alto_zona:
        dpg.configure_item(TAG_ZONA_GALERIA, height=alto_zona)

    # (2) y (3) La geometría con la que se construyeron las texturas: el
    # rectángulo CONCEDIDO más los filtros por capa. Cualquiera de los dos que
    # se mueva obliga a texturas nuevas, porque sus dimensiones son fijas.
    medida = _medir_galeria()
    if medida is None:
        return
    geometria = (filtros, medida)
    if geometria != _geometria_galeria:
        cabe = _rehacer_texturas_galeria(filtros, medida)
        # SE GUARDA LA GEOMETRÍA AUNQUE NO QUEPA, y no es simetría con el camino
        # de éxito: sin esta línea la comparación seguiría siendo cierta en la
        # pasada siguiente, se volvería a entrar, se volvería a fallar y el
        # aviso saldría una vez por fotograma. Guardándola sale una vez por cada
        # tamaño distinto que no quepa, que es la frecuencia con la que informa
        # en vez de estorbar.
        _geometria_galeria = geometria
        _clave_galeria_pintada = None
        if not cabe:
            return

    # (4) Refresco. Una clave para las tres pestañas: se recomponen a la vez o
    # ninguna, porque las tres salen del mismo paquete.
    clave = _clave_galeria(modelo_dict)
    if clave == _clave_galeria_pintada:
        return
    _pintar_galeria(modelo_dict)
    _clave_galeria_pintada = clave


# ── Deslizador temporal — Panel 1, entre la galería y el carrete (§4.5) ─────
# Estado privado de módulo, como los bloques de alrededor: la interfaz recuerda
# qué escribió para no reescribirlo, y todo es reconstruible desde el motor.

_ultimo_max_epoca = None        # max_value ya escrito en el deslizador
_ultimo_valor_epoca = None      # época inspeccionada ya escrita en el widget
_ultimo_rotulo_epoca = None     # texto ya escrito en el rótulo


def construir_deslizador_temporal():
    """D117 — el contenedor del deslizador temporal, con el deslizador y su
    rótulo dentro, entre la galería y el carrete de Panel 1.

    SE CREA JUSTO ANTES QUE EL CONTENEDOR DEL CARRETE, y los dos montajes
    dinámicos de Panel 1 —la lista de dibujo del enjambre y la zona de la
    galería— se crean delante de él con `before`. El orden queda enjambre,
    galería, deslizador y carrete. Es el mecanismo de D109 con otro destino:
    hasta §4.5 los dos `before` apuntaban al carrete.

    A DIFERENCIA DEL CARRETE, EL CONTENIDO SE CREA YA. El deslizador no depende
    de nada que genere app.arrancar(): nace con rango de cero a cero, y
    _sincronizar_deslizador le escribe el máximo cuando el enjambre exista.

    SIEMPRE PRESENTE, también en IDLE, donde el rango es de cero a cero y no hay
    nada que inspeccionar. No aparece ni desaparece según el estado, así que el
    reparto vertical de Panel 1 no cambia; su alto ya lo reserva la galería
    (config.RESERVA_DESLIZADOR).

    Sin etiqueta: lo que acompaña al deslizador es el rótulo, a su derecha, en
    el hueco que deja la anchura negativa. `clamped=True` recorta al rango lo
    que se escriba con Ctrl+clic, y aun así el callback filtra.
    """
    with dpg.group(tag=config.TAG_CONTENEDOR_DESLIZADOR,
                   parent=config.TAG_PANEL1):
        with dpg.group(horizontal=True):
            dpg.add_slider_int(tag=config.TAG_DESLIZADOR_EPOCA, label="",
                               default_value=0, min_value=0, max_value=0,
                               width=-config.ANCHO_ROTULO_EPOCA,
                               clamped=True, callback=_cb_deslizador_epoca)
            dpg.add_text("", tag=config.TAG_ROTULO_EPOCA,
                         color=config.COLOR_TEXTO)


def _cb_deslizador_epoca(sender, app_data):
    """Arrastrar el deslizador temporal: fija la época inspeccionada a través
    de app.py. La interfaz no escribe el motor directamente.

    EN RUNNING NO HACE NADA. El deslizador no se deshabilita, porque
    deshabilitar no bloquea la interacción (I27) y se arrastraría igual. Lo que
    impide inspeccionar otra época mientras se entrena es que el sincronizador
    reescribe el valor en cada fotograma (D113) y que la petición se arma con
    la época actual (D115). Ignorar aquí lo arrastrado es una barrera más, y la
    más barata.

    Un valor fuera del rango inspeccionable no llega a app.py, que lanzaría: un
    gesto del alumno no puede tumbar la aplicación.
    """
    if estados.app.en_estado(estados.RUNNING):
        return
    if not isinstance(app_data, int):
        return
    if not 0 <= app_data <= orq.maximo_epoca_inspeccionable():
        return
    orq.fijar_epoca_inspeccionada(app_data)


def _sincronizar_deslizador():
    """Refleja en el deslizador temporal y en su rótulo el máximo del rango y la
    época inspeccionada. La llama sincronizar_controles una vez por fotograma, y
    conserva las guardas does_item_exist.

    D113 — EN RUNNING SE COMPARA CONTRA EL VALOR REAL DEL WIDGET, LEYÉNDOLO, y
    no contra el último valor escrito. Es una excepción a la caché de
    idempotencia de D95, y es la que hace funcionar la mitigación de I27: como
    deshabilitar no bloquea la interacción, el marcador se mantiene en su sitio
    reescribiéndolo en cada fotograma. CON LA CACHÉ DE SIEMPRE ESA REESCRITURA
    NO OCURRIRÍA: el alumno arrastra, el widget cambia de valor, el recuerdo
    sigue diciendo el mismo número, el sincronizador se salta la escritura y el
    marcador se queda donde lo soltó, sin error y sin aviso. El tirón que se ve
    al intentar arrastrarlo es esperado y aceptado.

    FUERA DE RUNNING SÍ SE USA LA CACHÉ, y sobre el valor del MOTOR, no sobre el
    del widget. Ahí manda el alumno, y comparar contra el widget podría pelear
    con su mano mientras arrastra si el callback llegara después del cambio de
    valor. Con la caché solo se escribe cuando el motor cambia por otra vía
    —Reiniciar lo devuelve a cero, o se viene de RUNNING—; cuando lo mueve el
    callback, se escribe el mismo número que el widget ya tiene.
    """
    global _ultimo_max_epoca, _ultimo_valor_epoca, _ultimo_rotulo_epoca

    if not (dpg.does_item_exist(config.TAG_DESLIZADOR_EPOCA)
            and dpg.does_item_exist(config.TAG_ROTULO_EPOCA)):
        return

    maximo = orq.maximo_epoca_inspeccionable()
    if maximo != _ultimo_max_epoca:
        dpg.configure_item(config.TAG_DESLIZADOR_EPOCA, max_value=maximo)
        _ultimo_max_epoca = maximo

    epoca = orq.motor.epoca_inspeccionada
    if estados.app.en_estado(estados.RUNNING):
        if dpg.get_value(config.TAG_DESLIZADOR_EPOCA) != epoca:
            dpg.set_value(config.TAG_DESLIZADOR_EPOCA, epoca)
        _ultimo_valor_epoca = epoca
    elif epoca != _ultimo_valor_epoca:
        dpg.set_value(config.TAG_DESLIZADOR_EPOCA, epoca)
        _ultimo_valor_epoca = epoca

    texto = config.TEXTO_ROTULO_EPOCA.format(epoca=epoca, maximo=maximo)
    if texto != _ultimo_rotulo_epoca:
        dpg.set_value(config.TAG_ROTULO_EPOCA, texto)
        _ultimo_rotulo_epoca = texto


# ── Carrete de clases — Panel 1, al pie (§4.6) ──────────────────────────────
# Mismo estilo que los dos bloques de arriba: estado privado de módulo, todo
# reconstruible desde el motor, y la interfaz recordando qué pintó para no
# repintarlo.

_clases_pobladas = None            # nº de clases con que se pobló el carrete;
                                   # None = todavía sin poblar
_dataset_poblado = None            # D179 — NOMBRE del conjunto con que se
                                   # pobló. Es el disparador del repoblado, y
                                   # el nº de clases NO SERVIRÍA: Fashion-MNIST
                                   # y MNIST tienen diez las dos, así que pasar
                                   # de uno a otro dejaría el carrete con las
                                   # miniaturas del anterior — diez imágenes
                                   # perfectamente plausibles, del conjunto
                                   # equivocado.
_clases_con_imagen = frozenset()   # índices que tienen textura; el resto son
                                   # clases sin imagen (D52) y su clic se ignora
_rejilla_carrete = None            # RejillaCeldas vigente, o None si no cabe
_medida_carrete_pintada = None     # (ancho_util, alto) con la que se dibujó;
                                   # None = todavía ninguna
_activa_pintada = None             # imagen_activa_idx con la que se dibujó el
                                   # borde; None = todavía ninguno

TAG_REGISTRO_CARRETE = "registro_texturas_carrete"
TAG_DRAWLIST_CARRETE = "drawlist_carrete"
TAG_HANDLERS_CARRETE = "handlers_carrete"
TAG_BORDE_CARRETE = "borde_carrete_activa"


def construir_contenedor_carrete():
    """D109 — el contenedor VACÍO del carrete, al pie de Panel 1. Se crea al
    construir la ventana, antes de que exista nada que poner dentro.

    ESTE CONTENEDOR DECIDE EL ORDEN DE PANEL 1. Panel 1 apila sus hijos en el
    orden en que se crean, y la lista de dibujo del enjambre y la zona de la
    galería se crean más tarde, en el bucle de dibujo; la galería, además,
    cada vez que cambia el número de capas. Sin decir delante de qué van, cada
    una se colocaría al final y el carrete quedaría entre las dos o encima.
    Desde §4.5 las dos llevan `before=config.TAG_CONTENEDOR_DESLIZADOR`: el
    deslizador temporal va entre la galería y el carrete, y su contenedor se
    crea justo antes que éste (D117). El carrete se queda abajo.

    ⚠️ LO QUE ESTO NO CUBRE. Si la lista de dibujo del enjambre se recreara con
    la galería ya montada, `before` la pondría justo encima del deslizador, es
    decir DEBAJO de la galería. ESE DÍA LLEGÓ —los botones de módulo desde
    D122 y el desplegable de conjunto desde D178 cambian la firma cuantas veces
    se quiera— y la respuesta fue D124: la lista de dibujo del enjambre NO se
    recrea, solo se le borran los hijos. La del carrete hace lo mismo desde
    D179, por este mismo motivo.
    """
    dpg.add_group(tag=config.TAG_CONTENEDOR_CARRETE, parent=config.TAG_PANEL1)


def _poblar_carrete():
    """D110 y D179 — crea UNA textura ESTÁTICA por clase con imagen, la lista
    de dibujo del carrete y su manejador de clic. UNA VEZ POR CONJUNTO DE
    DATOS: al arrancar, y otra vez cada vez que el conjunto cambia.

    ⚠️ ESTO DECÍA "UNA SOLA VEZ POR SESIÓN", y D179 lo cambió. Valía mientras
    el desplegable de conjunto de datos era inerte; desde D178 el alumno puede
    cambiar de conjunto cuantas veces quiera, y con cada cambio las imágenes
    del carrete son otras, y pueden ser otras tantas — veintiséis con
    EMNIST-Letters frente a diez con los otros tres.

    POR QUÉ NO AL CONSTRUIR LA VENTANA: las imágenes del carrete todavía no
    existen. main.py llama a app.arrancar() después de
    ui.construir_ventana_raiz(), y es arrancar() quien las genera; es el mismo
    hueco que obligó al texto del reparto a nacer vacío (D100). Por eso el
    contenedor nace vacío y esto corre en el primer fotograma en que el
    carrete existe.

    QUÉ SOBREVIVE Y QUÉ NO, que es el patrón de la rejilla (D124): la LISTA DE
    DIBUJO y su REGISTRO DE MANEJADORES se crean una vez y sobreviven a todos
    los cambios, porque ninguno de los dos depende del conjunto —el tamaño de
    la lista lo fija el bloque de geometría en cada redibujado, y el manejador
    es UNO para toda la lista, no uno por miniatura—; las TEXTURAS y su
    REGISTRO sí se borran y se rehacen, porque son las imágenes.

    ⚠️ Y POR ESO ESTA FUNCIÓN YA NO ESTÁ A SALVO DEL ALIAS QUE NO SE LIBERA
    (I26). Las texturas `tex_carrete_{i}` y el registro se recrean con el MISMO
    tag en la MISMA pasada, que es exactamente lo que revienta con "Alias
    already exists". De ahí que _liberar_alias vaya DESPUÉS del borrado y nunca
    antes: delete_item no suelta el alias en el acto.

    Estáticas y no dinámicas porque una imagen del carrete no cambia mientras
    el conjunto sea el mismo, y cuando cambia se rehacen todas.

    NO HAY ARITMÉTICA NUEVA. El fondo sale de app.fondo_imagen_carrete, y el
    RGBA de visual.rgba_celda con el mapa a None y calculado=True, que compone
    contra un mapa de ceros y devuelve la imagen EXACTA bit a bit (V3 de
    experimentos/verificar_43a.py), con uno o con tres canales. La tabla de
    color y el alfa no pesan nada con un mapa nulo; se pasan los de la celda
    porque la firma los pide.

    Las clases sin imagen (D52) no tienen textura y su índice queda FUERA de
    _clases_con_imagen, que es lo que consulta el manejador de clic.
    """
    global _clases_pobladas, _clases_con_imagen, _dataset_poblado

    # D179 — las texturas del conjunto anterior, si las había. Los tags a
    # liberar se anotan ANTES de borrar nada, porque después _clases_con_imagen
    # queda vacío y ya no habría de dónde sacarlos; el registro entra en la
    # lista por derecho propio, porque también se recrea con su mismo tag.
    if _dataset_poblado is not None:
        tags_alias = [f"tex_carrete_{i}" for i in sorted(_clases_con_imagen)]
        tags_alias.append(TAG_REGISTRO_CARRETE)
        if dpg.does_item_exist(TAG_REGISTRO_CARRETE):
            dpg.delete_item(TAG_REGISTRO_CARRETE)
        _liberar_alias(tags_alias)
        # Las miniaturas y el borde son hijos de la lista de dibujo, que
        # sobrevive; sus primitivas no, porque apuntan a texturas ya muertas.
        if dpg.does_item_exist(TAG_DRAWLIST_CARRETE):
            dpg.delete_item(TAG_DRAWLIST_CARRETE, children_only=True)

    n = len(orq.motor.imagenes_carrete)
    lut = visual.LUTS_DISPONIBLES[config.LUT_CAM]
    con_imagen = set()
    with dpg.texture_registry(tag=TAG_REGISTRO_CARRETE):
        for i in range(n):
            fondo = orq.fondo_imagen_carrete(i)
            if fondo is None:
                continue
            alto, ancho = fondo.shape[:2]
            rgba = visual.rgba_celda(fondo, None, lut, config.ALFA_CAM_MAX,
                                     True)
            dpg.add_static_texture(ancho, alto, rgba, tag=f"tex_carrete_{i}")
            con_imagen.add(i)

    # D179 — LA LISTA DE DIBUJO Y EL MANEJADOR, SOLO LA PRIMERA VEZ. Rehacerlos
    # en cada cambio de conjunto costaría las dos cosas que D124 midió en la
    # rejilla: el contenedor del carrete fija el orden de Panel 1 (D109) y una
    # lista recreada aterrizaría en otro sitio, y los dos tags volverían a
    # chocar con el alias que no se libera.
    if not dpg.does_item_exist(TAG_DRAWLIST_CARRETE):
        dpg.add_drawlist(width=1, height=1, tag=TAG_DRAWLIST_CARRETE,
                         parent=config.TAG_CONTENEDOR_CARRETE)
        # El clic va sobre la lista de dibujo ENTERA, igual que en el enjambre:
        # las miniaturas son primitivas de dibujo y no tienen manejadores
        # propios.
        with dpg.item_handler_registry(tag=TAG_HANDLERS_CARRETE):
            dpg.add_item_clicked_handler(callback=_cb_clic_carrete)
        dpg.bind_item_handler_registry(TAG_DRAWLIST_CARRETE,
                                       TAG_HANDLERS_CARRETE)

    _clases_con_imagen = frozenset(con_imagen)
    _clases_pobladas = n
    _dataset_poblado = estados.app.dataset


def _cb_clic_carrete(sender, app_data, user_data):
    """Clic sobre la lista de dibujo del carrete: traduce el punto a índice de
    clase con visual.celda_en_punto, sobre los MISMOS rectángulos que se
    dibujaron (D71), y fija esa imagen como activa a través de app.py.

    No mueve el borde: solo escribe el motor. El borde lo mueve
    _sincronizar_carrete en el fotograma siguiente, desde el estado (D95).

    DOS CLICS NO HACEN NADA, ni seleccionan ni imprimen, igual que en el
    enjambre: el que no cae en ninguna miniatura y el que cae en el hueco de
    una clase SIN IMAGEN (D52). El segundo no puede llegar a app.py: con el
    índice activo en una clase vacía, app.fondo_carrete devuelve None, la
    rejilla del enjambre deja de pintarse y el enjambre se quedaría congelado
    en la imagen anterior, sin excepción y con un solo aviso en consola.
    """
    if _rejilla_carrete is None:
        return

    x, y = dpg.get_drawing_mouse_pos()
    indice = visual.celda_en_punto(_rejilla_carrete, int(x), int(y))
    if indice is None or indice not in _clases_con_imagen:
        return

    orq.seleccionar_imagen_carrete(indice)


def _sincronizar_carrete():
    """Puebla, redimensiona y mueve el borde de la imagen activa. Misma
    disciplina que la rejilla y la galería: repintar por fotograma desde el
    estado, con caché de idempotencia (D95, D44). Conserva las guardas
    does_item_exist, porque puede correr antes de que los tags existan.

    Tres motivos para hacer algo, separados porque cuestan cosas distintas:

    - el carrete existe y todavía no está poblado, o el conjunto de datos ya
      no es el que se pobló (D179) → se puebla. Lo segundo invalida además las
      tres cachés de geometría y borde, para que el fotograma vuelva a
      calcular los rectángulos y a redibujarlo todo: el número de clases pudo
      cambiar —veintiséis con EMNIST-Letters frente a diez—, así que la
      rejilla anterior ya no describe nada.
    - cambió el ancho CONCEDIDO de Panel 1 → se recalculan los rectángulos y
      se redibujan las miniaturas. Se compara contra la medida pintada, con el
      mismo recurso que el bloque (2-ter) de _sincronizar_rejilla (I25).
    - cambió el índice activo → se borra el borde y se vuelve a dibujar, como
      el rótulo y la barra de estado de cada celda.
    """
    global _rejilla_carrete, _medida_carrete_pintada, _activa_pintada

    if not dpg.does_item_exist(config.TAG_CONTENEDOR_CARRETE):
        return
    # El hueco entre construir la ventana y arrancar el motor: no es un error.
    if orq.motor.imagenes_carrete is None:
        return

    # (1) Poblado inicial, y repoblado al cambiar de conjunto (D179). El
    # disparador es el NOMBRE y no el número de clases: ver _dataset_poblado.
    if _clases_pobladas is None or _dataset_poblado != estados.app.dataset:
        _poblar_carrete()
        # Las tres cachés dejan de ser verdad a la vez: los rectángulos son de
        # otra cantidad de miniaturas y el borde se fue con las primitivas.
        _rejilla_carrete = None
        _medida_carrete_pintada = None
        _activa_pintada = None

    # (2) Geometría. El ancho útil es el de la franja del enjambre y se pide a
    # la misma función, para que el descuento del margen del panel viva en un
    # solo sitio. El alto es la reserva que la galería ya le deja.
    medida = _medir_franja()
    if medida is None:
        return
    medida_carrete = (medida[0], config.RESERVA_CARRETE)

    if medida_carrete != _medida_carrete_pintada:
        # Se guarda ANTES de intentarlo, también si no cabe: así el aviso sale
        # una vez por cada tamaño que no quepa y no una vez por fotograma. Es
        # el mismo tratamiento que el bloque (3) de _sincronizar_rejilla.
        _medida_carrete_pintada = medida_carrete
        # Las miniaturas y el borde son hijos de la lista de dibujo y se van
        # juntos; el borde se vuelve a dibujar en el bloque (3).
        dpg.delete_item(TAG_DRAWLIST_CARRETE, children_only=True)
        _activa_pintada = None
        ancho_util, alto = medida_carrete
        try:
            # D112 — alto_barra=1 ES UN VALOR FALSO, puesto solo para sortear
            # la guarda de calcular_rejilla, que exige 1 <= alto_barra < lado.
            # Es inocuo: alto_barra no entra en la aritmética del lado —el alto
            # ocupado es lado + alto_rotulo, sin barra, porque la barra se
            # pinta superpuesta a la imagen— y los campos barra_* del resultado
            # no los lee nadie en el carrete. alto_rotulo=0 y hueco_barra=0 sí
            # son verdad: el carrete no lleva rótulo ni barra partida.
            #
            # Esa guarda se mide CONTRA EL LADO, así que con veintiséis clases
            # y la ventana estrecha puede lanzar en pleno fotograma. Sin este
            # except, un redimensionado agresivo tumbaría el bucle de dibujo.
            _rejilla_carrete = visual.calcular_rejilla(
                ancho_util, alto, _clases_pobladas,
                config.SEPARACION_CARRETE, config.LADO_CARRETE_MAX,
                0, 1, 0)
        except RuntimeError as e:
            print(f"[carrete] no se puede montar: {e}")
            _rejilla_carrete = None
            return

        dpg.configure_item(TAG_DRAWLIST_CARRETE, width=ancho_util,
                           height=alto)
        for celda in _rejilla_carrete.celdas:
            if celda.indice not in _clases_con_imagen:
                continue
            dpg.draw_image(f"tex_carrete_{celda.indice}",
                           (celda.x0, celda.y0), (celda.x1, celda.y1),
                           parent=TAG_DRAWLIST_CARRETE)

    if _rejilla_carrete is None:
        return

    # (3) El borde de la activa. Va DESPUÉS de las imágenes en la lista de
    # dibujo: Dear PyGui pinta los hijos en el orden en que se añadieron, y un
    # rectángulo creado antes quedaría debajo.
    activa = orq.motor.imagen_activa_idx
    if activa == _activa_pintada:
        return
    if dpg.does_item_exist(TAG_BORDE_CARRETE):
        dpg.delete_item(TAG_BORDE_CARRETE)
    if activa in _clases_con_imagen:
        celda = _rejilla_carrete.celdas[activa]
        dpg.draw_rectangle((celda.x0, celda.y0), (celda.x1, celda.y1),
                           color=config.COLOR_BORDE_CARRETE,
                           thickness=config.GROSOR_BORDE_CARRETE,
                           tag=TAG_BORDE_CARRETE,
                           parent=TAG_DRAWLIST_CARRETE)
    _activa_pintada = activa


# ── Panel 2 — curvas de pérdida (§5.1 del plan, subtarea a) ─────────────────
# Estado privado del módulo, en el mismo estilo que el de la rejilla del
# enjambre: la interfaz recuerda qué pintó para no repintarlo, y todo lo que
# recuerda es reconstruible desde el motor.

TAG_DRAWLIST_PANEL2 = "drawlist_panel2"
TAG_GRUPO_CONMUTADORES_PANEL2 = "grupo_conmutadores_panel2"
TAG_ALINEAR_CONMUTADORES_PANEL2 = "alinear_conmutadores_panel2"
TAG_BOTON_ESCALA_PANEL2 = "boton_escala_panel2"
TAG_BOTON_MODO_PANEL2 = "boton_modo_panel2"
TAG_HANDLERS_PANEL2 = "handlers_panel2"

_area_panel2 = None             # AreaGrafica vigente, o None si no hay
_clave_panel2_pintada = None    # _clave_panel2() con la que se pintó
_medida_panel2_pintada = None   # (ancho, alto) con la que se pintó (I25)
_geometria_panel2_sucia = True  # ¿hay que redimensionar y redibujar?
# (etiquetas, visibilidad, ancho del espaciador) que aplicó por última vez
# _sincronizar_conmutadores_panel2 (D145). None = todavía ninguno.
_conmutadores_panel2_pintados = None
# D147 — las curvas que _dibujar_panel2 acaba de dibujar, EN PÍXELES, como
# pares (id_modelo, puntos): la geometría que leen el hover y el clic. Se
# vacía en cada repintado y la vuelve a llenar el dibujo, entera.
_polilineas_panel2 = []


def construir_panel2():
    """Monta, dentro de config.TAG_PANEL2 y debajo de su cabecera, la banda de
    los conmutadores y la lista de dibujo. Se llama UNA vez, desde
    construir_ventana_raiz, después de los cuatro construir_panel_vacio.

    D130 — EL GRUPO DE LOS CONMUTADORES SE CREÓ VACÍO en la subtarea (a), con
    un espaciador de config.RESERVA_CONMUTADORES_PANEL2 px de alto. Dos
    razones: que la banda ocupe desde el primer día el alto que ocupará
    siempre, para que ningún juicio visual se haga al tamaño equivocado; y que
    el orden vertical quede fijado antes de que exista nada más. Es el
    mecanismo de D109 y D117 con otro destino.

    D145 — DESDE LA SUBTAREA (d) LA BANDA TIENE SUS DOS BOTONES, en un grupo
    horizontal: un espaciador de alineación, el conmutador de escala y el de
    magnitud. El espaciador CONSERVA el alto de la reserva y los botones no lo
    pasan, así que la banda sigue midiendo lo mismo y la lista de dibujo no se
    mueve. Su ancho, que empuja los botones a la derecha, lo calcula
    _sincronizar_conmutadores_panel2.

    LA LISTA DE DIBUJO SE CREA UNA SOLA VEZ Y NO SE DESTRUYE NUNCA, con 1×1
    que el sincronizador corrige. Es la lección de D124: lo que se destruye y
    se recrea con el mismo tag es lo que revienta con "Alias already exists"
    (I26) y lo que acaba colocado en el sitio equivocado (D109).
    """
    etiqueta_modo, etiqueta_escala, ver_escala = (
        _etiquetas_conmutadores_panel2())
    with dpg.group(tag=TAG_GRUPO_CONMUTADORES_PANEL2,
                   parent=config.TAG_PANEL2, horizontal=True,
                   horizontal_spacing=config.SEPARACION_CONMUTADORES_PANEL2):
        dpg.add_spacer(tag=TAG_ALINEAR_CONMUTADORES_PANEL2, width=0,
                       height=config.RESERVA_CONMUTADORES_PANEL2)
        dpg.add_button(tag=TAG_BOTON_ESCALA_PANEL2, label=etiqueta_escala,
                       width=config.ANCHO_BOTON_CONMUTADOR_PANEL2,
                       height=config.ALTO_BOTON_CONMUTADOR_PANEL2,
                       show=ver_escala, callback=cb_escala_panel2)
        dpg.add_button(tag=TAG_BOTON_MODO_PANEL2, label=etiqueta_modo,
                       width=config.ANCHO_BOTON_CONMUTADOR_PANEL2,
                       height=config.ALTO_BOTON_CONMUTADOR_PANEL2,
                       callback=cb_modo_panel2)
    dpg.add_drawlist(width=1, height=1, tag=TAG_DRAWLIST_PANEL2,
                     parent=config.TAG_PANEL2)
    # D148 — el clic va sobre la lista de dibujo entera, como en la rejilla:
    # las curvas son primitivas de dibujo y no tienen manejadores propios. Se
    # crea UNA vez, junto con la lista, que no se destruye nunca (D124).
    with dpg.item_handler_registry(tag=TAG_HANDLERS_PANEL2):
        dpg.add_item_clicked_handler(callback=_cb_clic_panel2)
    dpg.bind_item_handler_registry(TAG_DRAWLIST_PANEL2, TAG_HANDLERS_PANEL2)


def _polilineas_panel2_vigentes():
    """Las polilíneas de Panel 2 si se dibujaron para el enjambre VIGENTE, o
    una lista vacía. Justo después de cambiar de módulo, y hasta el repintado
    siguiente, las guardadas son del enjambre anterior y sus ids pueden no
    existir ya; el campo 1 de la clave pintada es la firma del enjambre con el
    que se dibujaron."""
    if (_clave_panel2_pintada is None
            or _clave_panel2_pintada[1] != orq.firma_enjambre()):
        return []
    return _polilineas_panel2


def _cb_clic_panel2(sender, app_data, user_data):
    """D148 — Clic sobre la lista de dibujo de Panel 2: selecciona el modelo
    de la curva más cercana, si alguna queda dentro de la tolerancia. Lo mismo
    que _cb_clic_enjambre hace con las celdas, y con la misma forma: la
    geometría es la que se dibujó (D147) y un clic lejos de toda curva no hace
    nada."""
    polilineas = _polilineas_panel2_vigentes()
    if not polilineas:
        return
    x, y = dpg.get_drawing_mouse_pos()
    id_modelo = visual.curva_en_punto(polilineas, x, y,
                                      config.TOLERANCIA_HOVER_PANEL2)
    if id_modelo is None:
        return
    orq.seleccionar_modelo(id_modelo)
    # El borde grueso de Panel 1 tiene que moverse ya, como en el clic sobre la
    # rejilla. Panel 2 no necesita nada: lleva la selección en su clave.
    marcar_geometria_sucia()


def sincronizar_hover():
    """D146 — Consulta UNA vez por fotograma qué modelo está bajo el ratón, en
    cualquiera de los dos paneles, y lo escribe en el motor si cambió. La llama
    main.py ANTES de sincronizar Panel 1 y Panel 2, para que los dos pinten el
    cambio en el mismo fotograma.

    - Sobre la lista de dibujo del enjambre: la celda sale de
      visual.celda_en_punto sobre _rejilla_actual, los mismos rectángulos que
      se dibujaron (D71).
    - Sobre la de Panel 2: la curva sale de visual.curva_en_punto sobre las
      polilíneas que se dibujaron (D147).
    - En otro sitio: None.

    Cada panel solo se consulta si lo que tiene dibujado es del enjambre
    VIGENTE: en el fotograma en que cambia el módulo, la rejilla y las curvas
    todavía son del anterior, y un índice o un id viejo haría saltar la guarda
    de app.fijar_modelo_hover.

    El punto sale de dpg.get_drawing_mouse_pos(), como en los dos clics, y solo
    se lee con el ratón encima de la lista: así el punto es de ESA lista."""
    nuevo = None
    modelos = orq.motor.modelos
    firma = orq.firma_enjambre()
    if modelos and firma is not None:
        if (dpg.does_item_exist(TAG_DRAWLIST_ENJAMBRE)
                and dpg.is_item_hovered(TAG_DRAWLIST_ENJAMBRE)
                and _rejilla_actual is not None
                and _firma_montada == firma):
            x, y = dpg.get_drawing_mouse_pos()
            indice = visual.celda_en_punto(_rejilla_actual, int(x), int(y))
            if indice is not None and indice < len(modelos):
                nuevo = modelos[indice]["id"]
        elif (dpg.does_item_exist(TAG_DRAWLIST_PANEL2)
                and dpg.is_item_hovered(TAG_DRAWLIST_PANEL2)):
            polilineas = _polilineas_panel2_vigentes()
            if polilineas:
                x, y = dpg.get_drawing_mouse_pos()
                nuevo = visual.curva_en_punto(polilineas, x, y,
                                              config.TOLERANCIA_HOVER_PANEL2)
    if nuevo != orq.motor.modelo_hover:
        orq.fijar_modelo_hover(nuevo)


def _etiquetas_conmutadores_panel2():
    """D145 — (etiqueta del botón de magnitud, etiqueta del de escala, ¿se ve
    el de escala?), leídos del motor. Cada botón dice el modo ACTUAL. El de
    escala se oculta en modo accuracy (D144): deshabilitarlo no bastaría,
    porque en Dear PyGui deshabilitar no bloquea el clic (I27)."""
    modo_acc = orq.motor.modo_accuracy_panel2
    etiqueta_modo = (config.ETIQUETA_MODO_ACCURACY if modo_acc
                     else config.ETIQUETA_MODO_PERDIDA)
    etiqueta_escala = (config.ETIQUETA_ESCALA_LOG
                       if orq.motor.escala_log_panel2
                       else config.ETIQUETA_ESCALA_LINEAL)
    return etiqueta_modo, etiqueta_escala, not modo_acc


def _sincronizar_conmutadores_panel2(medida):
    """D145 — Corrige las etiquetas y la visibilidad de los dos conmutadores
    desde el estado del motor, y el ancho del espaciador que los alinea a la
    derecha. Disciplina de D95: por fotograma, con caché, y sin tocar dpg si
    nada cambió. Los callbacks solo escriben el motor.

    EL BORDE DERECHO DEL ÚLTIMO BOTÓN CAE EN EL DEL ÁREA DE DIBUJO: el grupo y
    la lista de dibujo empiezan en la misma x, así que el espaciador mide el
    ancho de la lista menos MARGEN_DER_PANEL2, menos los botones visibles y
    menos una separación por cada botón visible —el grupo pone una entre cada
    par de elementos, y el espaciador es el primero—.

    ⚠️ OCULTAR EL BOTÓN DE ESCALA LIBERA SU SITIO en un grupo horizontal: los
    elementos que vienen detrás se corren a la izquierda. Por eso el ancho del
    espaciador depende también de la visibilidad, y el botón de magnitud se
    queda donde estaba. Sin medida todavía, se reintenta al fotograma
    siguiente."""
    global _conmutadores_panel2_pintados
    if medida is None:
        return
    etiqueta_modo, etiqueta_escala, ver_escala = (
        _etiquetas_conmutadores_panel2())
    n_visibles = 2 if ver_escala else 1
    por_boton = (config.ANCHO_BOTON_CONMUTADOR_PANEL2
                 + config.SEPARACION_CONMUTADORES_PANEL2)
    ancho_espaciador = max(0, medida[0] - config.MARGEN_DER_PANEL2
                           - n_visibles * por_boton)
    estado = (etiqueta_modo, etiqueta_escala, ver_escala, ancho_espaciador)
    if estado == _conmutadores_panel2_pintados:
        return
    dpg.configure_item(TAG_ALINEAR_CONMUTADORES_PANEL2, width=ancho_espaciador)
    dpg.configure_item(TAG_BOTON_ESCALA_PANEL2, label=etiqueta_escala,
                       show=ver_escala)
    dpg.configure_item(TAG_BOTON_MODO_PANEL2, label=etiqueta_modo)
    _conmutadores_panel2_pintados = estado


def _medir_panel2():
    """Tamaño que le toca a la lista de dibujo de Panel 2, como (ancho, alto),
    o None si todavía no se puede medir.

    EL ALTO NO SALE DEL rect_size DE PANEL 2. El panel lleva una cabecera
    —espaciador, título y separador— que construir_panel_vacio pone antes que
    nada, y restar desde el alto del panel entero daría una lista más alta que
    el hueco que le queda. Con no_scrollbar=True lo que sobrase se recortaría
    por abajo SIN AVISO, y abajo viven el eje horizontal y sus etiquetas.

    Se mide como _alto_zona_galeria mide la galería: desde donde el elemento
    anterior ACABA DE VERDAD, que aquí es el borde superior de la propia lista
    —el borde inferior del panel menos el rect_min de la lista—. Es el argumento
    de _alto_zona_galeria y de _medir_galeria: preguntar por el tamaño
    CONCEDIDO en vez de recalcular el PEDIDO. Si mañana el tema cambia y la
    cabecera mide otra cosa, esto lo sigue solo.

    ⚠️ DOS MARCOS DE COORDENADAS, medidos y escritos en _alto_zona_galeria:
    `pos` de Panel 2 es relativo a la ventana raíz, que está en (0,0) y ocupa el
    viewport, así que coincide con la pantalla; `rect_min` de una lista de
    dibujo ya viene en pantalla. Los dos están en el mismo marco.

    ⚠️ AQUÍ NO SE RESTA RESERVA_CONMUTADORES_PANEL2. El grupo de los
    conmutadores se crea antes que la lista, así que la lista ya nace debajo y
    su rect_min lo tiene descontado. Restarla otra vez robaría la banda dos
    veces, y sería mudo: la gráfica saldría 19 px más baja y nada lo diría.

    NO HAY BUCLE DE REALIMENTACIÓN, que es justo lo que _medir_galeria evita
    para el ancho: aquí se lee el borde SUPERIOR de la lista, que depende de lo
    que tiene encima y no de su propio alto. Configurarla no mueve la medida
    que decidió configurarla. El ancho sí sale del panel, como en
    _medir_franja, porque no depende de lo que tenga dentro.

    En el primer fotograma la lista todavía no tiene posición concedida y esto
    devuelve None. No es un error: es el desfase de siempre, y la comparación de
    _sincronizar_panel2 lo recoge al fotograma siguiente.
    """
    if not (dpg.does_item_exist(config.TAG_PANEL2)
            and dpg.does_item_exist(TAG_DRAWLIST_PANEL2)):
        return None
    est_panel = dpg.get_item_state(config.TAG_PANEL2)
    est_draw = dpg.get_item_state(TAG_DRAWLIST_PANEL2)
    if "rect_min" not in est_draw:
        return None
    ancho = int(est_panel["rect_size"][0]) - config.MARGEN_INTERIOR_PANEL2
    fondo_panel = est_panel["pos"][1] + est_panel["rect_size"][1]
    alto = (int(fondo_panel - est_draw["rect_min"][1])
            - config.MARGEN_INTERIOR_PANEL2)
    if ancho <= 0 or alto <= 0:
        return None
    return ancho, alto


def _clave_panel2():
    """D129 — Lo que, si cambia, obliga a repintar Panel 2. Once campos desde
    D145, y ninguno sobra:

    - estados.app.token_visual: sube al regenerar el enjambre y al volver a
      IDLE (D50), y con él las curvas desaparecen. Es también lo que cumple
      §8.4 —limpiar el gráfico al volver a IDLE— sin ninguna regla aparte.
    - orq.firma_enjambre(): cambia con el módulo, y con él los colores y el
      número de curvas. ⚠️ NO CONTIENE EL CONJUNTO DE DATOS —es módulo, número
      de modelos, sus ids y el lado de la imagen—, así que por sí sola no
      detecta un cambio entre dos conjuntos de 28 px con distinto número de
      clases. No hace falta que lo haga: cambiar de conjunto regenera el
      enjambre, y eso sube el token del primer campo.
    - las longitudes de historial, una por modelo. Detectan que una curva
      creció, y también que MENGUÓ: _revertir_epoca_abortada descarta épocas al
      parar a media época (D30), y sin este campo el panel seguiría dibujando
      una época que ya no existe. _dibujar_panel2 corta cada historial por ESTA
      MISMA longitud, así que la clave describe exactamente lo que se dibujó.
    - motor.modelo_seleccionado: cambia el grosor de una curva.
    - motor.modelo_hover: cambia la opacidad. Lo escribe desde §5.2
      sincronizar_hover (D146), con el ratón sobre una celda de Panel 1 o
      sobre una curva de Panel 2.
    - D134 — la tupla de ESTADOS de los modelos. El rango vertical depende de
      qué modelos son divergentes (D132), y NO SE DEDUCE DE LOS OTROS CINCO
      porque hay un camino que cambia el estado SIN mover ninguna longitud: la
      muerte por falta de memoria. avanzar_enjambre marca "divergente" y
      motivo "sin_memoria" en el except del OOM SIN anexar la época, porque
      paso_modelo abortó antes del append. Las longitudes no se moverían, la
      clave no cambiaría y el rango se quedaría calculado contando a un modelo
      que acaba de dejar de contar. Panel 1 lleva el estado en su clave por la
      misma clase de razón (D84).
      ⚠️ Los otros tres caminos a un estado terminal —convergencia, divergencia
      numérica y límite de épocas— SÍ anexan la época primero, y para ésos el
      campo es redundante. Se dice para que nadie lo quite: un campo que solo
      hace falta en uno de los cuatro caminos parece de sobra al leerlo, y quien
      lo quite no verá romperse nada hasta que alguien se quede sin memoria.
    - D139 — motor.mostrar_curvas_test, el conmutador de la casilla de Panel 3
      (D137). Marcar o desmarcar la casilla no mueve ninguno de los otros seis
      campos: sin éste, el clic no repintaría hasta la época siguiente. Además
      cambia el rango vertical, que con la casilla marcada incluye J_test.
    - D140 — motor.epoca_inspeccionada, donde va la línea vertical. En PAUSED y
      CONVERGED la mueve el deslizador temporal sin tocar ningún historial, así
      que ninguno de los otros campos la detectaría.
    - D141 — estados.app.estado, que decide si se dibuja J*. El paso a
      CONVERGED lo da el hilo principal y puede no mover ninguna longitud de
      historial.
    - D145 — motor.modo_accuracy_panel2 y motor.escala_log_panel2, los dos
      conmutadores de la banda. Como la casilla de test: un clic no mueve
      ninguno de los otros campos, y sin ellos no se repintaría.

    LA LONGITUD SE LEE UNA VEZ Y SE REUSA porque el historial lo escribe el
    hilo de entrenamiento. `len()` y el corte `[:n]` son atómicos y no pueden
    ver un append a medias; leer la longitud dos veces sí podría dar dos
    números distintos. Es la disciplina de la copia del índice de snapshots de
    D58, aplicada a una lista. LO MISMO VALE PARA LOS ESTADOS: los escribe el
    mismo hilo, y _dibujar_panel2 usa los de la clave, no los relee. El
    conmutador no lo escribe ese hilo, pero también se toma de la clave: así lo
    dibujado es exactamente lo que la clave describe.
    """
    modelos = orq.motor.modelos or []
    return (estados.app.token_visual,
            orq.firma_enjambre(),
            tuple(len(m["historial"]) for m in modelos),
            orq.motor.modelo_seleccionado,
            orq.motor.modelo_hover,
            tuple(m["estado"] for m in modelos),
            orq.motor.mostrar_curvas_test,
            orq.motor.epoca_inspeccionada,
            estados.app.estado,
            orq.motor.modo_accuracy_panel2,
            orq.motor.escala_log_panel2)


def _dibujar_panel2(area, longitudes, estados_modelos, mostrar_test,
                    epoca_inspeccionada, estado_app, modo_accuracy,
                    escala_log):
    """Repuebla la lista de dibujo de Panel 2, ya vaciada, dentro de `area`.

    TRES MODOS, que eligen los dos conmutadores de la banda (D145):
    - PÉRDIDA LINEAL: J_train por modelo, J_test punteada si la casilla está
      marcada y J* en CONVERGED.
    - PÉRDIDA LOGARÍTMICA (D144): lo mismo, pero cada valor dibujado, J*
      incluida, pasa por visual.a_escala_log ANTES de calcular el rango,
      recortar y pasar a píxeles, y todo lo demás es lineal en ese espacio.
      Solo las etiquetas vuelven a la escala original. El suelo no se limita
      a cero.
    - ACCURACY (D143): una curva por modelo, la de accuracy_test, con el
      aspecto de las de train; la casilla de test no tiene efecto y J* no se
      dibuja. El techo del rango no pasa de 1.0. En este modo la escala es
      siempre lineal, aunque escala_log valga True.
    La línea vertical de la época inspeccionada se dibuja en los tres.

    EL ORDEN DE CREACIÓN ES EL ORDEN EN QUE DEAR PYGUI PINTA, de abajo arriba:
    fondo del área, rejilla, los dos ejes, etiquetas; si hay datos, la línea
    vertical de la época inspeccionada (D140), la línea J* con su rótulo en
    CONVERGED (D141), y las curvas del resto de modelos y, la última, la del
    seleccionado, para que quede encima; dentro de cada modelo, la de test
    primero y la de train encima (D138). Las dos líneas quedan así encima de la
    rejilla y debajo de las curvas. Es la
    misma razón por la que en la rejilla el rótulo y la barra se crean después
    de la imagen.

    D127 — EL TEXTO DE LOS EJES VA A TAMAÑO 13, el de config.TAM_TEXTO_ROTULO,
    porque es el único tamaño al que ANCHO_CHAR_ROTULO y ALTO_LINEA_ROTULO están
    medidos. A cualquier otro, centrar y alinear las etiquetas dejaría de tener
    fundamento, y el error sería mudo.
    """
    global _polilineas_panel2
    modelos = orq.motor.modelos
    n_clases = config.ARQUITECTURA_BASE_POR_DATASET[
        estados.app.dataset]["n_clases"]

    # Cada historial cortado por la longitud que ya está en la clave, nunca
    # releída. La época de cada punto sale del campo "epoca", NUNCA de su
    # posición: en TalleCNN historial[0] es la época 1, y usar la posición
    # desplazaría todas las curvas una época a la izquierda sin que nada
    # fallara.
    #
    # D139 — con la casilla marcada, cada modelo lleva además su serie de
    # J_test, cortada por la MISMA longitud; sin marcar, None.
    #
    # D143 — en modo accuracy la serie principal es accuracy_test y no hay
    # serie de test aparte. D144 — en log, cada valor pasa ya aquí por
    # a_escala_log, y desde este punto todo trabaja en ese espacio.
    log = escala_log and not modo_accuracy
    campo = "accuracy_test" if modo_accuracy else "J_train"
    con_test = mostrar_test and not modo_accuracy

    def transformar(valor):
        return visual.a_escala_log(valor) if log else valor

    series = []
    for m, n in zip(modelos, longitudes):
        historial = m["historial"][:n]
        serie_test = ([(h["epoca"], transformar(h["J_test"]))
                       for h in historial] if con_test else None)
        series.append((m, [(h["epoca"], transformar(h[campo]))
                           for h in historial], serie_test))

    # D126 — el rango horizontal se deriva de LO QUE SE DIBUJA, la mayor época
    # de estas series, y no de app.maximo_epoca_inspeccionable(). Aquella lee
    # estados.app.epoca, que NO está en la clave y que el hilo principal mueve
    # un fotograma después de que el historial crezca: el eje quedaría calculado
    # con una época vieja hasta que otra cosa forzara el repintado. Derivado de
    # las series, el rango depende solo de la clave, y además contiene por
    # construcción todos los puntos dibujados, que es la primera suposición de
    # visual.recortar_por_banda. En reposo las dos fuentes dan el mismo número.
    max_epoca = max((s[-1][0] for _, s, _ in series if s), default=0)
    rango = visual.rango_epocas(max_epoca)

    # D131 y D132 — la banda vertical sigue a las curvas de los modelos NO
    # divergentes, con el techo de log(K) como respaldo cuando no hay ningún
    # valor que mirar. El estado sale de la clave, igual que la longitud.
    # D139 — con la casilla marcada, las series de test entran también, con la
    # misma marca de divergente que su serie de train, como en TalleRNA.
    marcadas = []
    for (_, s, s_test), estado in zip(series, estados_modelos):
        marcadas.append((s, estado == "divergente"))
        if s_test is not None:
            marcadas.append((s_test, estado == "divergente"))
    # D141 — J* solo en CONVERGED, calculado sobre series de J_test que se
    # construyen AQUÍ y siempre, marcada o no la casilla, cortadas por la misma
    # longitud de la clave. Entra en el rango como una serie de un punto, no
    # divergente, para que reciba el mismo margen que el resto y nunca quede
    # fuera del área.
    # D143 — en modo accuracy no hay J*. D144 — en log se calcula sobre los
    # valores ya transformados; el logaritmo es creciente, así que el menor
    # sigue siendo el mismo.
    j_est = None
    if estado_app == estados.CONVERGED and not modo_accuracy:
        j_est = visual.j_estrella(
            [([(h["epoca"], transformar(h["J_test"]))
               for h in m["historial"][:n]],
              estado == "divergente")
             for m, n, estado in zip(modelos, longitudes, estados_modelos)])
        if j_est is not None:
            marcadas.append(([(0, j_est)], False))

    # El rango y su respaldo según el modo: en accuracy, techo en 1.0 y
    # respaldo (0, 1); en log, sin suelo mínimo y respaldo de una década bajo
    # log10 del techo de pérdida; en lineal, como hasta ahora.
    if modo_accuracy:
        suelo, techo = visual.rango_perdida(marcadas, 1.0, techo_maximo=1.0)
    elif log:
        suelo, techo = visual.rango_perdida(
            marcadas, visual.a_escala_log(visual.techo_perdida(n_clases)),
            suelo_minimo=None)
    else:
        suelo, techo = visual.rango_perdida(marcadas,
                                            visual.techo_perdida(n_clases))
    paso_y = (techo - suelo) / config.DIVISIONES_REJILLA_PANEL2

    def etiqueta_y(valor):
        if modo_accuracy:
            return visual.etiqueta_eje_y_porcentaje(valor, paso_y)
        if log:
            return visual.etiqueta_eje_y_log(valor)
        return visual.etiqueta_eje_y(valor, paso_y)

    tam = config.TAM_TEXTO_ROTULO
    ancho_char = config.ANCHO_CHAR_ROTULO
    alto_linea = config.ALTO_LINEA_ROTULO
    sep = config.SEPARACION_ETIQUETA_EJE
    dl = TAG_DRAWLIST_PANEL2

    def px(epoca, valor):
        return visual.punto_a_pixel(epoca, valor, area, rango, suelo, techo)

    # Fondo del área de dibujo.
    dpg.draw_rectangle((area.x0, area.y0), (area.x1, area.y1),
                       color=config.COLOR_FONDO_GRAFICA,
                       fill=config.COLOR_FONDO_GRAFICA, parent=dl)

    # Rejilla: horizontales en las marcas del eje vertical, verticales en las
    # del horizontal. Las del suelo y del cero no se dibujan: ahí van los ejes.
    marcas_y = visual.marcas_eje_y(suelo, techo,
                                   config.DIVISIONES_REJILLA_PANEL2)
    marcas_x = visual.marcas_eje_x(rango)
    for valor in marcas_y[1:]:
        _, y = px(0, valor)
        dpg.draw_line((area.x0, y), (area.x1, y),
                      color=config.COLOR_REJILLA_PANEL2, parent=dl)
    for epoca in marcas_x[1:]:
        x, _ = px(epoca, 0)
        dpg.draw_line((x, area.y0), (x, area.y1),
                      color=config.COLOR_REJILLA_PANEL2, parent=dl)

    # Los dos ejes.
    dpg.draw_line((area.x0, area.y0), (area.x0, area.y1),
                  color=config.COLOR_BORDE, parent=dl)
    dpg.draw_line((area.x0, area.y1), (area.x1, area.y1),
                  color=config.COLOR_BORDE, parent=dl)

    # Etiquetas: las del eje vertical alineadas a la derecha junto al eje y
    # centradas en su marca; las del horizontal centradas bajo su marca. El
    # ancho para alinear se calcula sobre la cadena YA COMPUESTA y no sobre el
    # peor caso: alinear con el peor caso dejaría las etiquetas cortas
    # despegadas del eje.
    for valor in marcas_y:
        texto = etiqueta_y(valor)
        _, y = px(0, valor)
        dpg.draw_text((area.x0 - sep - len(texto) * ancho_char,
                       y - alto_linea / 2),
                      texto, color=config.COLOR_ATENUADO, size=tam, parent=dl)
    for epoca in marcas_x:
        texto = str(epoca)
        x, _ = px(epoca, 0)
        dpg.draw_text((x - len(texto) * ancho_char / 2, area.y1 + sep),
                      texto, color=config.COLOR_ATENUADO, size=tam, parent=dl)

    # Sin ninguna curva que dibujar, el marco se queda y se dice por qué.
    if not any(s for _, s, _ in series):
        texto = config.TEXTO_PANEL2_SIN_DATOS
        dpg.draw_text(((area.x0 + area.x1) / 2 - len(texto) * ancho_char / 2,
                       (area.y0 + area.y1) / 2 - alto_linea / 2),
                      texto, color=config.COLOR_ATENUADO, size=tam, parent=dl)
        return

    # D140 — la línea vertical de la época inspeccionada, de arriba abajo del
    # área. No se dibuja si la época cae fuera del rango horizontal.
    if 0 <= epoca_inspeccionada <= rango:
        x, _ = px(epoca_inspeccionada, suelo)
        dpg.draw_line((x, area.y0), (x, area.y1),
                      color=config.COLOR_LINEA_EPOCA_PANEL2, thickness=1,
                      parent=dl)

    # D141 y D142 — J*, punteada y en gris, a lo ancho del área, con su rótulo
    # a la izquierda y justo encima de la línea.
    if j_est is not None:
        _, y = px(0, j_est)
        for ini, fin in visual.trocear_en_guiones(
                [(area.x0, y), (area.x1, y)],
                config.LARGO_GUION_J_ESTRELLA, config.HUECO_GUION_J_ESTRELLA):
            dpg.draw_line(ini, fin, color=config.COLOR_J_ESTRELLA, parent=dl)
        dpg.draw_text((area.x0 + sep, y - alto_linea),
                      config.TEXTO_J_ESTRELLA, color=config.COLOR_ATENUADO,
                      size=tam, parent=dl)

    # Las curvas: primero el resto, después el seleccionado, para que quede
    # encima. Un modelo con historial vacío no dibuja nada; con una sola
    # entrada, un punto, porque una polilínea de un punto no dibuja nada; con
    # dos o más, una polilínea por tramo de los que devuelva el recorte.
    # Dentro de cada modelo, la de test primero y la de train encima (D138).
    #
    # D147 — cada tramo que se dibuja se guarda también EN PÍXELES, con el id
    # de su modelo: esa lista es la que leen el hover y el clic. La de test se
    # guarda como la polilínea entera del tramo, no como sus guiones: el ratón
    # entre dos guiones sigue estando sobre la curva.
    polilineas = []
    seleccionado = orq.motor.modelo_seleccionado
    hover = orq.motor.modelo_hover
    orden = ([x for x in series if x[0]["id"] != seleccionado]
             + [x for x in series if x[0]["id"] == seleccionado])
    for m, serie, serie_test in orden:
        if not serie:
            continue
        es_sel = m["id"] == seleccionado
        es_hover = m["id"] == hover
        r, g, b = m["color"][:3]

        # D138 — la de test, punteada y recortada contra la misma banda. Cada
        # tramo de dos o más puntos pasa a píxeles y se trocea en guiones; uno
        # de un solo punto se dibuja como en train, con un círculo.
        if serie_test:
            color_test = (r, g, b, visual.alfa_curva_test(es_sel, es_hover))
            grosor_test = visual.grosor_curva_test(es_sel)
            for tramo in visual.recortar_por_banda(serie_test, suelo, techo):
                puntos_px = [px(e, v) for e, v in tramo]
                polilineas.append((m["id"], puntos_px))
                if len(tramo) == 1:
                    dpg.draw_circle(puntos_px[0],
                                    config.RADIO_PUNTO_CURVA_PANEL2,
                                    color=color_test, fill=color_test,
                                    parent=dl)
                    continue
                for ini, fin in visual.trocear_en_guiones(
                        puntos_px,
                        config.LARGO_GUION_TEST, config.HUECO_GUION_TEST):
                    dpg.draw_line(ini, fin, color=color_test,
                                  thickness=grosor_test, parent=dl)

        color = (r, g, b, visual.alfa_curva(es_sel, es_hover))
        for tramo in visual.recortar_por_banda(serie, suelo, techo):
            puntos_px = [px(e, v) for e, v in tramo]
            polilineas.append((m["id"], puntos_px))
            if len(tramo) == 1:
                dpg.draw_circle(puntos_px[0],
                                config.RADIO_PUNTO_CURVA_PANEL2,
                                color=color, fill=color, parent=dl)
            else:
                dpg.draw_polyline(puntos_px, color=color,
                                  thickness=visual.grosor_curva(es_sel),
                                  parent=dl)
    _polilineas_panel2 = polilineas


def _sincronizar_panel2():
    """Monta, redimensiona y repinta Panel 2. Disciplina de D95, la misma que
    _sincronizar_rejilla: se repinta por fotograma desde el estado, con caché
    de idempotencia, y si nada cambió no toca dpg.

    Lo llama main.py una vez por fotograma, en el segundo tiempo del bucle, el
    de pintar: lee el estado del motor y no lo escribe.

    REDIBUJA LA LISTA ENTERA cuando algo cambia, y no por partes: ocho
    polilíneas como mucho y, con las curvas de test, unos cientos de guiones,
    y solo cuando cambia la clave o la medida. Es lo que evita tener que
    vigilar que los ejes y las curvas no se separen.
    """
    global _area_panel2, _clave_panel2_pintada, _medida_panel2_pintada
    global _geometria_panel2_sucia, _polilineas_panel2

    # (1) Sin el panel o sin la lista no hay nada que hacer.
    if not (dpg.does_item_exist(config.TAG_PANEL2)
            and dpg.does_item_exist(TAG_DRAWLIST_PANEL2)):
        return
    # (1-bis) D145 — los conmutadores se corrigen antes de mirar el enjambre:
    # no dependen de él, y así no pasan ningún fotograma con la etiqueta
    # equivocada.
    medida = _medir_panel2()
    _sincronizar_conmutadores_panel2(medida)
    # (2) Sin enjambre no hay gráfica: en los primeros fotogramas no lo hay.
    if orq.firma_enjambre() is None:
        return

    # (3) LA MEDIDA SE COMPARA, no se espera a que alguien la marque. Es el
    # bloque (2-ter) de _sincronizar_rejilla y su razón es la misma, I25: el
    # tamaño CONCEDIDO va un fotograma por detrás del pedido, así que comparar
    # contra lo pintado es lo único que funciona con cualquier desfase.
    if medida is not None and medida != _medida_panel2_pintada:
        _geometria_panel2_sucia = True

    # (4) Si no cambió ni la geometría ni la clave, no se llama a dpg.
    clave = _clave_panel2()
    if not _geometria_panel2_sucia and clave == _clave_panel2_pintada:
        return
    if medida is None:
        return                     # se reintenta al fotograma siguiente

    ancho, alto = medida
    dpg.configure_item(TAG_DRAWLIST_PANEL2, width=ancho, height=alto)
    dpg.delete_item(TAG_DRAWLIST_PANEL2, children_only=True)
    # D147 — lo dibujado acaba de borrarse, y con ello su geometría. La vuelve
    # a llenar _dibujar_panel2; si no llega a dibujar, se queda vacía.
    _polilineas_panel2 = []
    _medida_panel2_pintada = medida
    _clave_panel2_pintada = clave
    _geometria_panel2_sucia = False
    try:
        _area_panel2 = visual.geometria_panel2(
            ancho, alto, config.MARGEN_IZQ_PANEL2, config.MARGEN_DER_PANEL2,
            config.MARGEN_SUP_PANEL2, config.MARGEN_INF_PANEL2)
    except RuntimeError as e:
        # No cabe. Se avisa UNA vez por medida, no una por fotograma: lo
        # pintado ya quedó anotado arriba, así que hasta que algo cambie no se
        # vuelve a entrar aquí.
        _area_panel2 = None
        print(f"[panel2] no se puede dibujar: {e}")
        return
    _dibujar_panel2(_area_panel2, clave[2], clave[5], clave[6], clave[7],
                    clave[8], clave[9], clave[10])


def al_redimensionar(ancho: int, alto: int):
    """Callback de resize con nombre, en vez de la lambda que había: reaplica
    las proporciones de los paneles y MARCA la geometría de la rejilla.

    Las dos cosas, y en este orden. Recalcular la rejilla aquí sería un error:
    esto se dispara muchas veces por segundo al arrastrar el borde, y el bucle
    de render coalesce todos esos eventos en un solo redibujado."""
    recalcular_paneles(ancho, alto)
    marcar_geometria_sucia()


# Último texto pintado en la zona de notificación (D44). None = todavía sin
# sincronizar; "" = notificación oculta.
_ultimo_texto_notif = None


def sincronizar_notificacion():
    """Pinta en Panel 4 la notificación que estados.app tenga registrada y
    muestra u oculta su child_window (D44). estados.notificar() solo escribe
    el texto; el reloj lo lleva estados.actualizar_notificacion().

    La llama main.py una vez por frame. Idempotente: no llama a dpg si el
    texto no cambió. Conserva las guardas does_item_exist."""
    global _ultimo_texto_notif

    texto = estados.app.notificacion_texto
    if texto == _ultimo_texto_notif:
        return
    if not dpg.does_item_exist("txt_notif"):
        return

    dpg.set_value("txt_notif", texto)
    if dpg.does_item_exist("grp_notif_cw"):
        dpg.configure_item("grp_notif_cw", show=bool(texto))
    _ultimo_texto_notif = texto


def construir_zona_notificacion(parent_tag: str, ancho: int):
    """Zona de notificación §9.4 dentro de un panel dado. Oculta por
    defecto (show=False); la muestra sincronizar_notificacion() en el frame
    siguiente a un estados.notificar() (D44)."""
    tema_notif = construir_tema_notificacion()
    with dpg.group(tag="grp_notif_outer", parent=parent_tag):
        with dpg.child_window(tag="grp_notif_cw", width=ancho - 20, height=32,
                              border=True, no_scrollbar=True,
                              show=False) as cw_notif:
            dpg.add_spacer(height=4)
            dpg.add_text("", tag="txt_notif", color=config.COLOR_NOTIF_TEXTO)
    dpg.bind_item_theme(cw_notif, tema_notif)


# ── Panel 4 — las cuatro tarjetas de métricas (§10.1) ───────────────────────
# Estado privado del módulo, en el mismo estilo que los demás cachés de
# idempotencia: lo que la interfaz recuerda haber pintado, todo reconstruible
# desde el motor.

_clave_panel4_pintada = None    # la clave con la que se pintaron las tarjetas
_textos_panel4_pintados = {}    # {tag: última cadena escrita}
_costos_pintados = {}           # {(tag, atributo): último valor escrito}

# D168 — la barra de pestañas de Panel 4. La crea construir_panel4_tarjetas y
# la usa como padre construir_panel4_costos.
TAG_TABBAR_PANEL4 = "tabs_panel4"


def construir_panel4_tarjetas():
    """Las cuatro tarjetas de métricas de §10.1, en cuadrícula 2x2 dentro de
    Panel 4: arriba "convergidos" y "acc_test final", abajo "épocas mediana" y
    "J_test final".

    CONSTRUCCIÓN ÚNICA, y no se vuelve a tocar. Cada número vive en su propio
    dpg.add_text con tag propio, y sincronizar_panel4 solo hace set_value sobre
    él: nada se destruye ni se recrea. Es lo que D124 obliga a hacer desde que
    se vio el precio de lo contrario — un elemento que se borra y se vuelve a
    crear con el mismo tag revienta con "Alias already exists" (I26) o aparece
    donde no toca (D109).

    D168 — VA DENTRO DE LA PESTAÑA "Resumen", la PRIMERA de las tres, y esta
    función es la que CREA la barra de pestañas de Panel 4. Las otras dos
    —"Tiempos" y "Acc y parámetros"— las añade después construir_panel4_costos,
    con la barra ya puesta como padre.

    VA ANTES QUE construir_zona_notificacion, y el orden importa porque en Dear
    PyGui lo que se añade a un contenedor se apila en el orden en que se añade:
    la notificación de §9.4 es la franja de abajo (§3.3) y no entra en ninguna
    pestaña, para que se vea con cualquiera de las tres activa (D44, D168).

    LOS TAGS DE LAS CUATRO TARJETAS NO CAMBIAN al mudarse a la pestaña, y por
    eso sincronizar_panel4 no se enteró: en Dear PyGui el tag es global al
    contexto y no depende de quién sea el padre."""
    tema = _tema_tarjeta_panel4()
    tarjetas = config.TARJETAS_PANEL4
    cols = config.COLUMNAS_TARJETAS_PANEL4
    with dpg.tab_bar(tag=TAG_TABBAR_PANEL4, parent=config.TAG_PANEL4):
        with dpg.tab(label=config.TEXTO_TAB_RESUMEN_PANEL4,
                     tag="tab_p4_resumen"):
            dpg.add_spacer(height=6)
            for inicio in range(0, len(tarjetas), cols):
                fila = tarjetas[inicio:inicio + cols]
                # Separación horizontal CERO y espaciadores explícitos, como
                # los huecos de Variantes (D155): así el ancho de la fila
                # depende solo de lo que se pone en ella y no de la separación
                # que el grupo añadiría por su cuenta entre cada par de
                # elementos.
                with dpg.group(horizontal=True, horizontal_spacing=0):
                    dpg.add_spacer(width=config.MARGEN_IZQ_TARJETAS_PANEL4)
                    for j, (clave, rotulo) in enumerate(fila):
                        if j > 0:
                            dpg.add_spacer(
                                width=config.SEPARACION_TARJETAS_PANEL4)
                        with dpg.child_window(
                                tag=f"tarj_p4_{clave}",
                                width=config.ANCHO_TARJETA_PANEL4,
                                height=config.ALTO_TARJETA_PANEL4,
                                border=True, no_scrollbar=True,
                                no_scroll_with_mouse=True) as tarjeta:
                            dpg.add_text(
                                rotulo,
                                color=config.COLOR_TARJETA_ROTULO_PANEL4)
                            # Los dos nacen VACÍOS y los escribe
                            # sincronizar_panel4 en el primer fotograma que
                            # tenga enjambre. No nacen con "esperando" para que
                            # no haya dos sitios que decidan qué se lee en una
                            # tarjeta.
                            dpg.add_text(
                                "", tag=f"txt_p4_{clave}_valor",
                                color=config.COLOR_TARJETA_VALOR_PANEL4)
                            dpg.add_text(
                                "", tag=f"txt_p4_{clave}_nota",
                                color=config.COLOR_TARJETA_NOTA_PANEL4)
                        dpg.bind_item_theme(tarjeta, tema)
                dpg.add_spacer(height=config.SEPARACION_TARJETAS_PANEL4)


def construir_panel4_costos():
    """D168 y D169 — Las pestañas de costo computacional de Panel 4, las dos que
    van detrás de "Resumen": "Tiempos", con tiempo/época y tiempo total, y "Acc
    y parámetros", con parámetros y gap acc. El reparto lo dice
    config.PESTANAS_COSTO_PANEL4, no este código.

    DOS PESTAÑAS Y NO UNA, Y SUS DOS TARJETAS EN FILA. Decidido por Miguel
    después de verlo en pantalla: las cuatro juntas en una cuadrícula 2x2 se
    repartían el alto de la pestaña entre dos filas y a cada lista le quedaban
    unos 34 px, dos modelos visibles de los ocho de Variantes. Con una fila por
    pestaña, la misma altura disponible va entera a una sola tarjeta y la lista
    pasa a 88 px, unos cinco modelos. El ANCHO no cambia, sigue siendo el de
    Resumen: dos tarjetas en fila ya cabían, así que repartir el alto de otra
    manera no da derecho a gastar el ancho.

    CONSTRUCCIÓN ÚNICA, igual que las de Resumen y por la misma razón (D124,
    I26, D109). Se llama DESPUÉS de construir_panel4_tarjetas, que es quien crea
    la barra de pestañas, y antes de construir_zona_notificacion.

    LOS TAGS DE LAS CUATRO TARJETAS NO DEPENDEN DE LA PESTAÑA: son
    tarj_p4c_<clave>, lista_p4c_<clave> y txt_p4c_<clave>_<i>, los mismos que
    cuando las cuatro vivían juntas. Por eso mover una tarjeta de pestaña no
    obliga a tocar _sincronizar_costos, que las recorre por
    config.TARJETAS_COSTO_PANEL4 sin saber dónde está cada una.

    CADA TARJETA LISTA TODOS LOS MODELOS, una línea por modelo, y ahí está la
    diferencia con Resumen: allí una tarjeta es un número del enjambre entero y
    aquí es una columna de números, uno por modelo, que es lo que permite
    compararlos. §10.1 dibuja dos líneas por modelo —etiqueta encima y valor
    debajo—; aquí va UNA, con la etiqueta y el valor en la misma línea.

    SE CONSTRUYEN LINEAS_TARJETA_COSTO_PANEL4 HUECOS Y NO len(modelos), porque
    aquí todavía no hay enjambre y porque el número de modelos cambia con el
    módulo y con la selección de Panel 3. Los que sobran se ocultan en
    _sincronizar_costos; los huecos, como los tags, se crean una vez.

    LA LISTA LLEVA SU PROPIO SCROLL y la pestaña no, para que las dos tarjetas
    de la pestaña se sigan viendo a la vez: comparar el costo es mirarlas juntas,
    y una pestaña con scroll escondería una de ellas."""
    tema_tarjeta = _tema_tarjeta_panel4()
    tema_lista = _tema_lista_costo_panel4()
    rotulos = dict(config.TARJETAS_COSTO_PANEL4)

    # Guarda de REPARTO, con RuntimeError y nunca assert (los assert
    # desaparecen con `python -O`). Las dos tablas de config.py tienen que
    # cuadrar: una clave repartida que no exista, o una tarjeta que no llegue a
    # ninguna pestaña, no falla aquí sino después y lejos — _sincronizar_costos
    # haría set_value sobre un tag que nadie construyó, dentro del bucle de
    # dibujo y sin decir de dónde viene. Es la misma clase de guarda de
    # cardinalidad que datos.nombres_clase.
    repartidas = [c for _, claves in config.PESTANAS_COSTO_PANEL4
                  for c in claves]
    if sorted(repartidas) != sorted(rotulos):
        raise RuntimeError(
            f"construir_panel4_costos: PESTANAS_COSTO_PANEL4 reparte "
            f"{sorted(repartidas)} y TARJETAS_COSTO_PANEL4 declara "
            f"{sorted(rotulos)}. Las dos tablas de config.py están "
            f"desalineadas: una tarjeta sin construir se descubriría en el "
            f"bucle de dibujo, no aquí.")

    for i, (etiqueta, claves) in enumerate(config.PESTANAS_COSTO_PANEL4):
        with dpg.tab(label=etiqueta, tag=f"tab_p4c_{i}",
                     parent=TAG_TABBAR_PANEL4):
            dpg.add_spacer(height=6)
            # Separación horizontal CERO y espaciadores explícitos, como en
            # Resumen y en los huecos de Variantes (D155): el ancho de la fila
            # depende solo de lo que se pone en ella.
            with dpg.group(horizontal=True, horizontal_spacing=0):
                dpg.add_spacer(width=config.MARGEN_IZQ_TARJETAS_PANEL4)
                for j, clave in enumerate(claves):
                    if j > 0:
                        dpg.add_spacer(
                            width=config.SEPARACION_TARJETAS_PANEL4)
                    with dpg.child_window(
                            tag=f"tarj_p4c_{clave}",
                            width=config.ANCHO_TARJETA_PANEL4,
                            height=config.ALTO_TARJETA_COSTO_PANEL4,
                            border=True, no_scrollbar=True,
                            no_scroll_with_mouse=True) as tarjeta:
                        dpg.add_text(
                            rotulos[clave],
                            color=config.COLOR_TARJETA_ROTULO_PANEL4)
                        with dpg.child_window(
                                tag=f"lista_p4c_{clave}",
                                width=-1,
                                height=config.ALTO_LISTA_COSTO_PANEL4,
                                border=False) as lista:
                            for k in range(
                                    config.LINEAS_TARJETA_COSTO_PANEL4):
                                # Nacen vacíos y ocultos: los enciende
                                # _sincronizar_costos con el enjambre delante.
                                dpg.add_text(
                                    "", tag=f"txt_p4c_{clave}_{k}",
                                    color=config.COLOR_TARJETA_VALOR_PANEL4,
                                    show=False)
                        dpg.bind_item_theme(lista, tema_lista)
                    dpg.bind_item_theme(tarjeta, tema_tarjeta)
            dpg.add_spacer(height=config.SEPARACION_TARJETAS_PANEL4)


def _pintar_costo(tag: str, atributo: str, valor):
    """D95 — Escribe un atributo de una línea de tarjeta de costo solo si
    difiere de lo último escrito. Gemela de _pintar_miniatura, con su propio
    diccionario para que las dos zonas no compartan estado."""
    if _costos_pintados.get((tag, atributo)) == valor:
        return
    if atributo == "valor":
        dpg.set_value(tag, valor)
    else:
        dpg.configure_item(tag, **{atributo: valor})
    _costos_pintados[(tag, atributo)] = valor


def _valores_costo(modelo_dict) -> dict:
    """D169 — Las cuatro cifras de UN modelo, ya formateadas: {clave: texto},
    con las cuatro claves de config.TARJETAS_COSTO_PANEL4.

    NO FILTRA POR ESTADO. Un modelo divergente o todavía activo tiene parámetros
    y ha costado tiempo, y eso es lo que estas tarjetas enseñan; quién convergió
    lo dice la pestaña Resumen (D165).

    D170 — un modelo SIN NINGUNA ÉPOCA da "-" en las tres cifras que dependen
    del historial y su número real de parámetros en la cuarta, que existe desde
    que el modelo se crea. Es lo que hace que la pestaña diga algo en IDLE, con
    el enjambre recién generado y sin entrenar."""
    return {
        "params": visual.formatear_parametros(modelo_dict["n_params"]),
        "t_epoca": visual.formatear_tiempo_epoca(
            visual.tiempo_epoca_medio(modelo_dict,
                                      config.VENTANA_TIEMPO_RESTANTE)),
        "t_total": visual.formatear_tiempo_total(
            visual.tiempo_total_s(modelo_dict)),
        "gap": visual.formatear_gap(visual.gap_accuracy(modelo_dict)),
    }


def _sincronizar_costos(modelos: list):
    """D169 y D170 — Escribe las cuatro tarjetas de costo desde motor.modelos.
    La llama sincronizar_panel4 bajo la MISMA clave de repintado que las de
    Resumen, así que se actualizan las tres pestañas a la vez.

    RECORRE config.TARJETAS_COSTO_PANEL4 Y NO LAS PESTAÑAS, así que no sabe ni
    le importa en cuál vive cada tarjeta: el reparto de
    config.PESTANAS_COSTO_PANEL4 es asunto del constructor. Mover una tarjeta
    de una pestaña a otra no toca esta función.

    SE ESCRIBEN ESTÉ LA PESTAÑA A LA VISTA O NO, y es deliberado: un tag existe
    en el árbol aunque su pestaña esté inactiva, así que set_value llega igual,
    y condicionarlo a la pestaña activa obligaría a repintar al cambiar de
    pestaña — un segundo camino que mantener sincronizado con éste.

    LAS ETIQUETAS SE ALINEAN CONTRA LA MÁS LARGA DEL ENJAMBRE VIGENTE, no
    contra un ancho fijo: los módulos tienen etiquetas de largos muy distintos
    ("1x1" en Kernel, "AE+BN+Aug" en Variantes) y un ancho fijo dejaría a unos
    con un hueco enorme y a otros descuadrados. Supone una fuente de ancho fijo,
    la misma suposición que ANCHO_TEXTO_ACCURACY.

    UN MODELO SIN HUECO LANZA RuntimeError, como _sincronizar_miniaturas: sería
    un modelo sin sitio en la tarjeta, y el recorte de hardware habría dejado de
    acotar el enjambre por debajo de MAX_MODELOS_GPU."""
    n_huecos = config.LINEAS_TARJETA_COSTO_PANEL4
    if len(modelos) > n_huecos:
        raise RuntimeError(
            f"_sincronizar_costos: el enjambre tiene {len(modelos)} modelos y "
            f"cada tarjeta de costo solo tiene {n_huecos} líneas "
            f"(LINEAS_TARJETA_COSTO_PANEL4 = MAX_MODELOS_GPU). El recorte de "
            f"hardware ha dejado de acotar el enjambre.")

    ancho_etiqueta = max((len(m["etiqueta"]) for m in modelos), default=0)
    ancho_valor = config.ANCHO_VALOR_COSTO_PANEL4
    for i in range(n_huecos):
        modelo_dict = modelos[i] if i < len(modelos) else None
        if modelo_dict is None:
            for clave, _ in config.TARJETAS_COSTO_PANEL4:
                _pintar_costo(f"txt_p4c_{clave}_{i}", "show", False)
            continue
        valores = _valores_costo(modelo_dict)
        etiqueta = modelo_dict["etiqueta"].ljust(ancho_etiqueta)
        for clave, _ in config.TARJETAS_COSTO_PANEL4:
            tag = f"txt_p4c_{clave}_{i}"
            _pintar_costo(tag, "valor",
                          f"{etiqueta} {valores[clave].rjust(ancho_valor)}")
            # SOLO "gap acc" LLEVA COLOR POR SIGNO. Las otras tres se quedan en
            # COLOR_TARJETA_VALOR_PANEL4, con el que nacieron: un tiempo o un
            # recuento de parámetros no tienen un lado bueno y uno malo, y
            # colorearlos gastaría la señal que aquí sí significa algo.
            if clave == "gap":
                _pintar_costo(tag, "color", _color_gap(modelo_dict))
            _pintar_costo(tag, "show", True)


def _color_gap(modelo_dict):
    """D169 — El color de la línea de "gap acc": rojo si el modelo sobreajusta
    (acc_train por encima de acc_test), azul si subajusta. Sin dato, o con un
    gap exactamente cero, el color neutro de los valores.

    El cero va al neutro y no al rojo a propósito: "+0.0%" no es sobreajuste,
    es que no hay brecha, y pintarlo del color de la alarma diría lo contrario
    de lo que el número dice."""
    gap = visual.gap_accuracy(modelo_dict)
    if gap is None or gap == 0:
        return config.COLOR_TARJETA_VALOR_PANEL4
    return (config.COLOR_GAP_POSITIVO_PANEL4 if gap > 0
            else config.COLOR_GAP_NEGATIVO_PANEL4)


def _textos_panel4(est) -> dict:
    """Las dos líneas de cada tarjeta —el número y su nota— a partir de unas
    EstadisticasPanel4, en el formato exacto que dibuja §10.1. Devuelve
    {clave: (valor, nota)} con las cuatro claves de config.TARJETAS_PANEL4.

    Vive en ui.py y no en visual.py porque es la composición del texto que se
    lee, con las constantes de config.py: lo que se calcula —quién entra y
    cuánto vale— ya está hecho antes de llegar aquí.

    CON CERO CONVERGIDOS, LAS TRES TARJETAS DE PROMEDIO DICEN "esperando", que
    es config.TEXTO_ROTULO_ESPERANDO, el mismo texto que el rótulo de una celda
    de Panel 1 cuando todavía no le ha llegado nada. Es la misma idea y no
    lleva texto propio. La cuarta, el recuento, sí tiene algo que decir desde
    la primera época: "0 / 4" es información, no una ausencia.

    LA NOTA DEL RECUENTO DESAPARECE CUANDO NO HAY NADIE FUERA. §10.1 la dibuja
    como "(1 excluido)" sobre un enjambre de cuatro con tres convergidos;
    escribir "(0 excluidos)" con el enjambre entero convergido sería ruido."""
    n_excluidos = est.n_total - est.n_convergidos
    if n_excluidos == 0:
        nota_recuento = ""
    elif n_excluidos == 1:
        nota_recuento = config.TEXTO_EXCLUIDO_PANEL4
    else:
        nota_recuento = config.TEXTO_EXCLUIDOS_PANEL4.format(n=n_excluidos)
    textos = {
        "convergidos": (
            config.TEXTO_CONVERGIDOS_PANEL4.format(n=est.n_convergidos,
                                                   total=est.n_total),
            nota_recuento),
    }
    if est.n_convergidos == 0:
        for clave in ("acc", "epocas", "jtest"):
            textos[clave] = (config.TEXTO_ROTULO_ESPERANDO, "")
        return textos
    # La accuracy y su sigma se formatean los dos con formatear_accuracy: las
    # dos son la misma magnitud en la misma escala [0,1] y §10.1 las escribe
    # igual, "88.4%" y "2.1%". Reusarla deja el formato en un solo sitio.
    textos["acc"] = (
        visual.formatear_accuracy(est.acc_media),
        config.TEXTO_SIGMA_PANEL4.format(
            visual.formatear_accuracy(est.acc_sigma)))
    textos["epocas"] = (
        config.FORMATO_EPOCAS_PANEL4.format(est.epocas_mediana),
        config.TEXTO_RANGO_PANEL4.format(min=est.epocas_min,
                                         max=est.epocas_max))
    textos["jtest"] = (
        config.FORMATO_J_PANEL4.format(est.j_media),
        config.TEXTO_SIGMA_PANEL4.format(
            config.FORMATO_J_PANEL4.format(est.j_sigma)))
    return textos


# ── Panel 4 — pestañas "Mejores" y "Ranking" (§10.2, §10.3, §10.4) ──────────
# D176 — LAS DOS VAN DETRÁS DE LAS TRES QUE YA HABÍA, y es PROVISIONAL: dónde
# acaban viviendo estas piezas lo decide la pantalla. Lo que no es provisional
# es cómo se construyen — una sola vez, sin destruir ni recrear nada (D124,
# I26, D109) — ni de dónde salen los números, que es visual.py.

TAG_DRAWLIST_HIST_PANEL4 = "drawlist_hist_panel4"

# La lista de dibujo del histograma sigue el patrón de la de Panel 2: se crea
# 1x1 y no se destruye nunca, la medida se COMPARA contra la que se pintó en
# vez de esperar a que alguien la marque (I25), y cuando algo cambia se redibuja
# ENTERA y no por partes, que es lo que evita tener que vigilar que el eje y las
# barras no se separen.
_medida_hist_pintada = None     # (ancho, alto) con la que se dibujó
_clave_hist_pintada = None      # _clave_panel4() con la que se dibujó
_textos_mejores_pintados = {}   # {tag: última cadena escrita}
_ranking_pintado = {}           # {(tag, atributo): último valor escrito}


def _clave_panel4():
    """D177 — La clave de repintado de Panel 4: la firma del enjambre, el
    (estado, longitud del historial) de cada modelo y EL ESTADO GLOBAL de la
    aplicación.

    EL ESTADO GLOBAL ES EL CAMPO NUEVO, y sin él la tabla de ranking —que solo
    se enseña en CONVERGED (D176)— puede no aparecer nunca. El motivo está en
    app._bucle_entrenamiento: el hilo marca terminal al último modelo dentro de
    enjambre.avanzar_enjambre, y con eso la clave YA CAMBIA mientras
    estados.app.estado sigue en RUNNING. El paso a CONVERGED llega después, con
    el evento "terminado", que el hilo publica en la vuelta SIGUIENTE del bucle
    porque la comprobación de enjambre_terminado está al inicio; para entonces
    la clave vieja ya no cambia y el repintado no se dispara.

    ⚠️ ESTO ESTÁ CONFIRMADO LEYENDO EL CÓDIGO, NO OBSERVADO, y el fallo que
    describe es INTERMITENTE y no seguro: si un fotograma drena los eventos
    "epoca_fin" y "terminado" en la misma pasada de app.procesar_eventos, la
    clave cambia ya con CONVERGED puesto y la tabla aparece igual. Que ocurra lo
    demuestra la primera verificación de experimentos/verificar_57_panel4.py, no
    esta lectura.

    ES FUNCIÓN PROPIA Y NO UNA EXPRESIÓN DENTRO DE sincronizar_panel4 para que
    el arnés pueda SUSTITUIRLA por la clave antigua y comprobar que sin el
    estado global la tabla se queda oculta. Un control negativo que no se pueda
    montar no es un control negativo.

    LAS TRES PESTAÑAS QUE YA EXISTÍAN SIGUEN BAJO ESTA MISMA CLAVE (D168): el
    campo nuevo solo añade repintados, nunca los quita, así que lo que antes se
    refrescaba se sigue refrescando."""
    return (orq.firma_enjambre(),
            tuple((m["estado"], len(m["historial"]))
                  for m in orq.motor.modelos),
            estados.app.estado)


def construir_panel4_mejores():
    """D173 y D176 — La pestaña "Mejores", la CUARTA de Panel 4: arriba las
    tres etiquetas de §10.2, una por línea, y debajo el histograma de §10.3 en
    su lista de dibujo.

    Se llama DESPUÉS de construir_panel4_tarjetas, que es quien crea la barra de
    pestañas, y antes de construir_zona_notificacion, que es la franja de abajo
    y no entra en ninguna pestaña (D44, D168).

    LAS TRES ETIQUETAS NACEN VACÍAS y las escribe _sincronizar_mejores en el
    primer fotograma que tenga enjambre, por la misma razón que las tarjetas de
    Resumen: que no haya dos sitios decidiendo qué se lee en una de ellas.

    LA LISTA DE DIBUJO SE CREA 1x1 Y NO SE DESTRUYE NUNCA, como la de Panel 2.
    Lo que se destruye y se recrea con el mismo tag es lo que revienta con
    "Alias already exists" (I26) y lo que acaba colocado donde no toca (D109).
    """
    with dpg.tab(label=config.TEXTO_TAB_MEJORES_PANEL4, tag="tab_p4_mejores",
                 parent=TAG_TABBAR_PANEL4):
        dpg.add_spacer(height=6)
        with dpg.group(horizontal=True, horizontal_spacing=0):
            dpg.add_spacer(width=config.MARGEN_IZQ_TARJETAS_PANEL4)
            with dpg.group():
                for clave, _ in config.ETIQUETAS_MEJOR_PANEL4:
                    dpg.add_text("", tag=f"txt_p4m_{clave}",
                                 color=config.COLOR_TARJETA_VALOR_PANEL4)
        dpg.add_spacer(height=config.SEPARACION_TARJETAS_PANEL4)
        # 1x1 como la de Panel 2, y por lo mismo: el tamaño de verdad lo pone
        # _sincronizar_histograma_panel4 con la medida concedida, que en el
        # primer fotograma todavía no existe.
        dpg.add_drawlist(width=1, height=1, tag=TAG_DRAWLIST_HIST_PANEL4)


def construir_panel4_ranking():
    """D176 — La pestaña "Ranking", la QUINTA y última de Panel 4: la tabla de
    §10.4 como LÍNEAS DE TEXTO en fuente de ancho fijo.

    NO ES UN dpg.add_table, y es deliberado: una tabla de Dear PyGui obliga a
    añadir y borrar filas según cuántos modelos haya, que es exactamente lo que
    D124 prohíbe desde I26. Aquí los huecos —config.FILAS_RANKING_PANEL4, que
    es MAX_MODELOS_GPU— se construyen una sola vez y lo único que pasa después
    es set_value y show, igual que en las tarjetas de costo (D168, D169).

    TRES PIEZAS CON TAGS PROPIOS: la línea de aviso que se ve fuera de
    CONVERGED, la cabecera con su regla, y las filas. Quien las enciende y las
    apaga es _sincronizar_ranking; ninguna se destruye.

    LA LISTA LLEVA SU PROPIO SCROLL, vertical y horizontal: las siete columnas
    miden 62 caracteres y caben en Panel 4 a la anchura mínima por poco margen,
    así que si un tema futuro ensancha la fuente la tabla se podrá recorrer en
    vez de recortarse en silencio."""
    with dpg.tab(label=config.TEXTO_TAB_RANKING_PANEL4, tag="tab_p4_ranking",
                 parent=TAG_TABBAR_PANEL4):
        dpg.add_spacer(height=6)
        with dpg.group(horizontal=True, horizontal_spacing=0):
            dpg.add_spacer(width=config.MARGEN_IZQ_TARJETAS_PANEL4)
            with dpg.child_window(tag="lista_p4r", width=-1,
                                  height=config.ALTO_LISTA_RANKING_PANEL4,
                                  border=False) as lista:
                # El aviso de fuera de CONVERGED. Nace VISIBLE: antes de
                # arrancar no hay nada que rankear, y es lo que corresponde ver.
                dpg.add_text(config.TEXTO_RANKING_NO_DISPONIBLE_PANEL4,
                             tag="txt_p4r_aviso",
                             color=config.COLOR_TARJETA_NOTA_PANEL4)
                dpg.add_text("", tag="txt_p4r_cabecera", show=False,
                             color=config.COLOR_TARJETA_ROTULO_PANEL4)
                dpg.add_text("", tag="txt_p4r_regla", show=False,
                             color=config.COLOR_TARJETA_ROTULO_PANEL4)
                for k in range(config.FILAS_RANKING_PANEL4):
                    dpg.add_text("", tag=f"txt_p4r_{k}", show=False,
                                 color=config.COLOR_TARJETA_VALOR_PANEL4)
            dpg.bind_item_theme(lista, _tema_lista_costo_panel4())


def _lista_etiquetas(modelos) -> str:
    """D173 — Los nombres de varios modelos empatados en una sola cadena,
    separados por comas. Con uno solo devuelve su etiqueta y nada más."""
    return config.SEPARADOR_EMPATE_PANEL4.join(m["etiqueta"] for m in modelos)


def _textos_mejores_panel4(mejores, terminado: bool) -> dict:
    """D173 — Las tres líneas de §10.2 ya compuestas: {clave: texto} con las
    tres claves de config.ETIQUETAS_MEJOR_PANEL4.

    Vive en ui.py y no en visual.py por lo mismo que _textos_panel4: lo que se
    calcula —quién gana y con cuánto— ya está hecho en visual.mejores_panel4, y
    aquí solo se compone el texto que se lee, con las constantes de config.py.

    EL RÓTULO VA DENTRO DE LA MISMA CADENA, alineado con ljust, y no en un
    segundo dpg.add_text: dos textos en un grupo horizontal se separarían por el
    espaciado del tema y las tres respuestas no arrancarían en la misma columna.
    Supone una fuente de ancho fijo, la misma suposición que _sincronizar_costos.

    SIN NINGÚN CONVERGIDO dicen "esperando" —TEXTO_ROTULO_ESPERANDO, el mismo
    texto del rótulo de una celda de Panel 1 que aún no ha recibido nada—, salvo
    con el entrenamiento YA TERMINADO, donde dicen "ninguno convergió": ahí ya
    no se espera a nadie y "esperando" sería falso para siempre. Las tarjetas de
    Resumen NO cambian por esto; siguen como las dejó D166.

    CON EMPATE se enseñan también varias épocas o varias sigmas, separadas por
    las mismas comas que los nombres: dos modelos pueden empatar en accuracy y
    haberla alcanzado en épocas distintas, y escribir solo la del primero
    atribuiría a los dos un dato que es de uno."""
    vacio = (config.TEXTO_NINGUNO_CONVERGIO_PANEL4 if terminado
             else config.TEXTO_ROTULO_ESPERANDO)
    if not mejores.acc_modelos:
        cuerpos = {clave: vacio for clave, _ in config.ETIQUETAS_MEJOR_PANEL4}
    else:
        cuerpos = {
            "acc": config.FORMATO_MEJOR_ACC_PANEL4.format(
                modelos=_lista_etiquetas(mejores.acc_modelos),
                acc=visual.formatear_accuracy(mejores.acc_valor),
                epoca=config.SEPARADOR_EMPATE_PANEL4.join(
                    str(m["epoca_final"]) for m in mejores.acc_modelos)),
            "epoca": config.FORMATO_MEJOR_EPOCA_PANEL4.format(
                modelos=_lista_etiquetas(mejores.epoca_modelos),
                epoca=mejores.epoca_valor),
            "estable": (
                config.FORMATO_MEJOR_ESTABLE_PANEL4.format(
                    modelos=_lista_etiquetas(mejores.estable_modelos),
                    ventana=config.VENTANA_ESTABILIDAD_PANEL4,
                    sigma=config.FORMATO_SIGMA_ESTABILIDAD_PANEL4.format(
                        mejores.estable_valor))
                if mejores.estable_modelos else vacio),
        }
    ancho = config.ANCHO_ROTULO_MEJOR_PANEL4
    return {clave: f"{rotulo.ljust(ancho)}{cuerpos[clave]}"
            for clave, rotulo in config.ETIQUETAS_MEJOR_PANEL4}


def _sincronizar_mejores(modelos: list):
    """D173 — Escribe las tres etiquetas de §10.2. La llama sincronizar_panel4
    bajo la misma clave de repintado que todo lo demás de Panel 4.

    La población son los CONVERGIDOS, reusando visual.modelos_convergidos: es
    literalmente la misma regla de D165 y llamar a la misma función es lo que
    impide que las dos se separen."""
    mejores = visual.mejores_panel4(
        visual.modelos_convergidos(modelos),
        config.VENTANA_ESTABILIDAD_PANEL4)
    terminado = estados.app.en_estado(estados.CONVERGED)
    for clave, texto in _textos_mejores_panel4(mejores, terminado).items():
        tag = f"txt_p4m_{clave}"
        if _textos_mejores_pintados.get(tag) != texto:
            dpg.set_value(tag, texto)
            _textos_mejores_pintados[tag] = texto


# ── La tabla de ranking (§10.4) ─────────────────────────────────────────────

def _fila_ranking(celdas) -> str:
    """Una fila de la tabla ya compuesta: cada celda rellenada al ancho de su
    columna y alineada como diga config.COLUMNAS_RANKING_PANEL4.

    Una celda MÁS LARGA que su columna se deja entera y desborda, no se trunca:
    una etiqueta cortada a la mitad es un modelo que no se puede identificar, y
    el desbordamiento lo ve quien mire mientras que el truncado se lee como si
    fuera el nombre."""
    partes = []
    for (_, ancho, alineacion), celda in zip(config.COLUMNAS_RANKING_PANEL4,
                                             celdas):
        partes.append(celda.rjust(ancho) if alineacion == ">"
                      else celda.ljust(ancho))
    return config.SEPARADOR_COLUMNAS_RANKING_PANEL4.join(partes)


def _celdas_ranking(puesto: int, modelo_dict) -> list:
    """D175 — Las siete celdas de §10.4 para UN modelo terminado, en texto.

    UN DIVERGENTE LLEVA GUIONES en J_train, J_test y Acc_test —no tiene esos
    números, ver visual.finales_panel4— PERO SÍ SU COLUMNA DE ÉPOCAS, porque
    epoca_final es un dato real: dice en qué época se rompió, y eso es
    información. El guion es TEXTO_ACCURACY_SIN_DATOS, el mismo "-" de D156 y
    D170, y no uno propio."""
    f = visual.finales_panel4(modelo_dict)
    sin = config.TEXTO_ACCURACY_SIN_DATOS
    return [
        str(puesto),
        modelo_dict["etiqueta"],
        sin if f.j_train is None else config.FORMATO_J_PANEL4.format(f.j_train),
        sin if f.j_test is None else config.FORMATO_J_PANEL4.format(f.j_test),
        visual.formatear_accuracy(f.accuracy_test),
        str(modelo_dict["epoca_final"]),
        config.TEXTOS_ESTADO_RANKING_PANEL4[modelo_dict["estado"]],
    ]


def _pintar_ranking(tag: str, atributo: str, valor):
    """D95 — Escribe un atributo de una línea de la tabla solo si difiere de lo
    último escrito. Gemela de _pintar_costo, con su propio diccionario para que
    las dos zonas no compartan estado."""
    if _ranking_pintado.get((tag, atributo)) == valor:
        return
    if atributo == "valor":
        dpg.set_value(tag, valor)
    else:
        dpg.configure_item(tag, **{atributo: valor})
    _ranking_pintado[(tag, atributo)] = valor


def _sincronizar_ranking(modelos: list):
    """D174 y D176 — Escribe la tabla de §10.4, o el aviso que la sustituye.

    SOLO EN CONVERGED se ve la tabla; en cualquier otro estado se ve una sola
    línea y nada más. Es lo que manda §10.4, y el motivo es que un orden a media
    carrera se lee como definitivo cuando todavía se mueve. De ahí que
    estados.app.estado esté en la clave de repintado (D177): sin él este cambio
    podría no llegar a dispararse nunca.

    EL ORDEN ES visual.orden_panel4, el MISMO que usa el histograma (D174), y
    por eso lo pide en vez de ordenar por su cuenta.

    UN MODELO SIN HUECO LANZA RuntimeError, como _sincronizar_costos: sería un
    modelo sin fila, y el recorte de hardware habría dejado de acotar el
    enjambre por debajo de MAX_MODELOS_GPU."""
    ver_tabla = estados.app.en_estado(estados.CONVERGED)
    _pintar_ranking("txt_p4r_aviso", "show", not ver_tabla)
    _pintar_ranking("txt_p4r_cabecera", "show", ver_tabla)
    _pintar_ranking("txt_p4r_regla", "show", ver_tabla)

    orden = visual.orden_panel4(modelos) if ver_tabla else []
    if len(orden) > config.FILAS_RANKING_PANEL4:
        raise RuntimeError(
            f"_sincronizar_ranking: el enjambre tiene {len(orden)} modelos "
            f"terminados y la tabla solo tiene {config.FILAS_RANKING_PANEL4} "
            f"filas (FILAS_RANKING_PANEL4 = MAX_MODELOS_GPU). El recorte de "
            f"hardware ha dejado de acotar el enjambre.")

    cabecera = _fila_ranking([r for r, _, _ in config.COLUMNAS_RANKING_PANEL4])
    _pintar_ranking("txt_p4r_cabecera", "valor", cabecera)
    _pintar_ranking("txt_p4r_regla", "valor",
                    config.CARACTER_REGLA_RANKING_PANEL4 * len(cabecera))
    for k in range(config.FILAS_RANKING_PANEL4):
        tag = f"txt_p4r_{k}"
        if k >= len(orden):
            _pintar_ranking(tag, "show", False)
            continue
        _pintar_ranking(tag, "valor",
                        _fila_ranking(_celdas_ranking(k + 1, orden[k])))
        _pintar_ranking(tag, "show", True)


# ── El histograma de accuracy_test (§10.3) ──────────────────────────────────

def _medir_hist_panel4():
    """El tamaño de la lista de dibujo del histograma, como (ancho, alto), o
    None si todavía no se puede medir.

    LAS DOS MEDIDAS SALEN DEL PANEL, con la técnica de _medir_panel2. El ALTO
    fue una constante hasta que se vio en pantalla: 150 px no cabían en la
    pestaña, y con no_scrollbar lo que sobra se recorta POR ABAJO Y SIN AVISO
    —ahí están la base del eje y las etiquetas de los modelos—. Se mide como
    allí: desde donde la lista EMPIEZA DE VERDAD, su rect_min concedido, hasta
    el fondo del panel. Preguntar por el tamaño CONCEDIDO en vez de recalcular
    el PEDIDO es lo que hace que esto siga solo a las tres etiquetas de encima
    si mañana el tema les cambia el alto.

    SE DESCUENTA LA ZONA DE NOTIFICACIÓN, y ahí está la diferencia con Panel 2,
    donde no hay nada debajo. Aquí la franja de §9.4 vive en el MISMO panel, por
    debajo de la barra de pestañas (D44, D168), así que el hueco hasta el fondo
    la incluye; sin descontarla el histograma volvería a quedar cortado por
    abajo en cuanto apareciera una notificación.

    NO HAY BUCLE DE REALIMENTACIÓN, que es lo que hace legítimo medir así: se
    lee el borde SUPERIOR de la lista, que depende de lo que tiene ENCIMA y no
    de su propio alto. Configurarla no mueve la medida que decidió configurarla.

    En los primeros fotogramas la lista todavía no tiene posición concedida y
    esto devuelve None. No es un error: es el desfase de siempre, y la
    comparación de _sincronizar_histograma_panel4 lo recoge al fotograma
    siguiente."""
    if not (dpg.does_item_exist(config.TAG_PANEL4)
            and dpg.does_item_exist(TAG_DRAWLIST_HIST_PANEL4)):
        return None
    est_panel = dpg.get_item_state(config.TAG_PANEL4)
    est_draw = dpg.get_item_state(TAG_DRAWLIST_HIST_PANEL4)
    if "rect_min" not in est_draw or "rect_size" not in est_panel:
        return None
    ancho = (int(est_panel["rect_size"][0])
             - config.MARGEN_IZQ_TARJETAS_PANEL4
             - config.MARGEN_INTERIOR_PANEL2)
    fondo_panel = est_panel["pos"][1] + est_panel["rect_size"][1]
    alto = (int(fondo_panel - est_draw["rect_min"][1])
            - config.RESERVA_NOTIFICACION_HIST_PANEL4
            - config.MARGEN_INTERIOR_PANEL2)
    if ancho <= 0 or alto <= 0:
        return None
    return (ancho, alto)


def _dibujar_hist_panel4(area, orden: list):
    """D175 y D176 — Dibuja el histograma de §10.3 dentro de `area`, que ya
    tiene los márgenes descontados (D71).

    EL EJE VERTICAL VA SIEMPRE DE 0 A 100, nunca recortado al rango observado, y
    es la mitad de D176: con las barras entre 88 y 91 un eje ajustado convertiría
    una diferencia de 0.05 puntos en media altura de panel. Un histograma existe
    para que se vea cuánto se parecen los modelos, y un eje recortado enseña lo
    contrario de eso.

    LOS COLORES SON LOS DEL VOCABULARIO DE ESTADO (D85) Y NO LOS DE §10.3, que
    pinta de rojo tanto al divergente como al no convergido: el convergido lleva
    su color de IDENTIDAD, el mismo del borde de su celda y de su curva; el no
    convergido, el ámbar COLOR_NO_CONVERGIDO con el texto "no conv." encima; y
    el divergente NO LLEVA BARRA —no tiene accuracy que dibujar— sino una marca
    corta en rojo COLOR_DIVERGENTE sobre el eje, con el texto "divergió". Un
    hueco a ras de suelo se leería como "cero por ciento", que es un número que
    nadie midió.

    SIN NINGÚN MODELO TERMINADO se dibujan el marco y los ejes y se dice
    "esperando" en medio, como hace _dibujar_panel2 con TEXTO_PANEL2_SIN_DATOS:
    un panel vacío no distingue "no hay datos" de "el dibujo está roto"."""
    dl = TAG_DRAWLIST_HIST_PANEL4
    tam = config.TAM_TEXTO_ROTULO
    ancho_char = config.ANCHO_CHAR_ROTULO
    alto_linea = config.ALTO_LINEA_ROTULO
    sep = config.SEPARACION_ETIQUETA_EJE
    y_min, y_max = config.EJE_HIST_MIN_PANEL4, config.EJE_HIST_MAX_PANEL4

    def y_px(valor):
        t = (valor - y_min) / (y_max - y_min)
        return area.y1 - t * (area.y1 - area.y0)

    dpg.draw_rectangle((area.x0, area.y0), (area.x1, area.y1),
                       color=config.COLOR_FONDO_GRAFICA,
                       fill=config.COLOR_FONDO_GRAFICA, parent=dl)

    # Rejilla y etiquetas del eje vertical. La marca del suelo no lleva línea
    # de rejilla: ahí va el eje.
    paso = (y_max - y_min) / config.DIVISIONES_EJE_HIST_PANEL4
    for i in range(config.DIVISIONES_EJE_HIST_PANEL4 + 1):
        valor = y_min + i * paso
        y = y_px(valor)
        if i > 0:
            dpg.draw_line((area.x0, y), (area.x1, y),
                          color=config.COLOR_REJILLA_PANEL2, parent=dl)
        texto = f"{valor:.0f}"
        dpg.draw_text((area.x0 - sep - len(texto) * ancho_char,
                       y - alto_linea / 2),
                      texto, color=config.COLOR_ATENUADO, size=tam, parent=dl)

    dpg.draw_line((area.x0, area.y0), (area.x0, area.y1),
                  color=config.COLOR_BORDE, parent=dl)
    dpg.draw_line((area.x0, area.y1), (area.x1, area.y1),
                  color=config.COLOR_BORDE, parent=dl)

    if not orden:
        texto = config.TEXTO_ROTULO_ESPERANDO
        dpg.draw_text(((area.x0 + area.x1) / 2 - len(texto) * ancho_char / 2,
                       (area.y0 + area.y1) / 2 - alto_linea / 2),
                      texto, color=config.COLOR_ATENUADO, size=tam, parent=dl)
        return

    # El ancho de barra se reparte el área y se ACOTA por arriba: con dos o tres
    # modelos, barras a todo lo ancho parecerían bloques de color y no barras.
    hueco = (area.x1 - area.x0) / len(orden)
    ancho_barra = min(hueco - config.SEPARACION_BARRAS_HIST_PANEL4,
                      config.ANCHO_MAX_BARRA_HIST_PANEL4)
    ancho_barra = max(ancho_barra, 1.0)

    for i, modelo_dict in enumerate(orden):
        centro = area.x0 + hueco * (i + 0.5)
        x0, x1 = centro - ancho_barra / 2, centro + ancho_barra / 2
        acc = visual.finales_panel4(modelo_dict).accuracy_test

        if acc is None:
            # El divergente: marca corta sobre el eje, sin barra.
            dpg.draw_rectangle(
                (x0, area.y1 - config.ALTO_MARCA_DIVERGENTE_HIST_PANEL4),
                (x1, area.y1),
                color=config.COLOR_DIVERGENTE, fill=config.COLOR_DIVERGENTE,
                parent=dl)
            encima, color_encima = (config.TEXTO_HIST_DIVERGIO_PANEL4,
                                    config.COLOR_DIVERGENTE)
            y_encima = area.y1 - config.ALTO_MARCA_DIVERGENTE_HIST_PANEL4
        else:
            es_no_conv = modelo_dict["estado"] == "no_convergido"
            color = (config.COLOR_NO_CONVERGIDO if es_no_conv
                     else tuple(modelo_dict["color"]))
            y_barra = y_px(acc * 100.0)
            dpg.draw_rectangle((x0, y_barra), (x1, area.y1),
                               color=color, fill=color, parent=dl)
            encima = (config.TEXTO_HIST_NO_CONVERGIDO_PANEL4 if es_no_conv
                      else config.FORMATO_VALOR_HIST_PANEL4.format(acc * 100.0))
            color_encima = (config.COLOR_NO_CONVERGIDO if es_no_conv
                            else config.COLOR_ATENUADO)
            y_encima = y_barra

        dpg.draw_text((centro - len(encima) * ancho_char / 2,
                       y_encima - alto_linea - 1),
                      encima, color=color_encima, size=tam, parent=dl)
        # La etiqueta del modelo, COMPLETA y sin truncar, bajo el eje: es el
        # mismo criterio que RP06 para el rótulo de una celda de Panel 1 — un
        # nombre cortado no identifica a nadie.
        etiqueta = modelo_dict["etiqueta"]
        dpg.draw_text((centro - len(etiqueta) * ancho_char / 2,
                       area.y1 + sep),
                      etiqueta, color=config.COLOR_ATENUADO, size=tam,
                      parent=dl)


def _sincronizar_histograma_panel4(clave):
    """D174 — Redibuja el histograma de §10.3 cuando cambia la clave de Panel 4
    o cuando cambia la MEDIDA de su lista.

    VA FUERA DE LA GUARDA DE CLAVE de sincronizar_panel4 y lleva la suya, y la
    razón es la de I25: el tamaño se mueve al redimensionar la ventana sin que
    ningún modelo cambie, así que un histograma que solo mirase la clave se
    quedaría dibujado a la anchura anterior para siempre. LA MEDIDA SE COMPARA
    contra la que se pintó en vez de esperar a que alguien la marque, porque el
    tamaño concedido va un fotograma por detrás del pedido.

    REDIBUJA LA LISTA ENTERA y no por partes, como _sincronizar_panel2: son ocho
    barras como mucho y unas pocas líneas de eje, y así no hay que vigilar que
    el eje y las barras no se separen."""
    global _medida_hist_pintada, _clave_hist_pintada
    if not dpg.does_item_exist(TAG_DRAWLIST_HIST_PANEL4):
        return
    medida = _medir_hist_panel4()
    if medida is None:
        return                     # se reintenta al fotograma siguiente
    if medida == _medida_hist_pintada and clave == _clave_hist_pintada:
        return

    ancho, alto = medida
    dpg.configure_item(TAG_DRAWLIST_HIST_PANEL4, width=ancho, height=alto)
    dpg.delete_item(TAG_DRAWLIST_HIST_PANEL4, children_only=True)
    _medida_hist_pintada = medida
    _clave_hist_pintada = clave
    try:
        area = visual.geometria_panel2(
            ancho, alto, config.MARGEN_IZQ_HIST_PANEL4,
            config.MARGEN_DER_HIST_PANEL4, config.MARGEN_SUP_HIST_PANEL4,
            config.MARGEN_INF_HIST_PANEL4)
    except RuntimeError as e:
        # No cabe. Se avisa UNA vez por medida y no una por fotograma: lo
        # pintado ya quedó anotado arriba. Igual que _sincronizar_panel2.
        print(f"[panel4] el histograma no se puede dibujar: {e}")
        return
    _dibujar_hist_panel4(area, visual.orden_panel4(orq.motor.modelos))


def sincronizar_panel4():
    """Escribe en las cuatro tarjetas de §10.1 lo que digan los modelos del
    motor. La llama main.py una vez por fotograma, con la disciplina de D95:
    repintado desde el estado, con caché de idempotencia.

    LA CLAVE LA CONSTRUYE _clave_panel4(): la firma del enjambre, el (estado,
    longitud del historial) de cada modelo y, desde D177, EL ESTADO GLOBAL. Los
    tres campos hacen falta:

    - la firma (app.firma_enjambre) cambia con el módulo y con el dataset, y
      con ella cambian cuántos modelos hay y cuál es el total de la tarjeta de
      recuento;
    - el ESTADO, porque de él sale la población entera (D165): un modelo que
      pasa de "activo" a "convergido" entra en los tres promedios sin que su
      historial crezca en ese mismo fotograma;
    - la LONGITUD DEL HISTORIAL, porque los valores salen de historial[-1] y
      cambian con cada época;
    - el ESTADO GLOBAL (D177), porque la tabla de ranking solo se enseña en
      CONVERGED y el paso a CONVERGED llega DESPUÉS de que el último modelo se
      haya marcado terminal — para entonces los otros dos campos ya no se
      mueven. Ver el docstring de _clave_panel4.

    ⚠️ LA FIRMA SOLA NO BASTA, y es la trampa que tiene: "Reiniciar" NO la
    cambia —lo dice su propio docstring— porque regenera modelos con los mismos
    ids y el mismo recuento. Lo que sí cambia al reiniciar es el estado de cada
    modelo, que vuelve a "activo", y el historial, que vuelve a cero; sin esos
    dos campos las tarjetas se quedarían con los números del enjambre anterior.

    Sin enjambre no escribe nada y las tarjetas se quedan vacías, que es como
    nacen: antes de app.arrancar() no hay nada que resumir.

    D168 y D176 — ESCRIBE LAS CINCO PESTAÑAS —Resumen, Tiempos, Acc y
    parámetros, Mejores y Ranking— BAJO LA MISMA CLAVE. No hace falta una
    segunda: las tarjetas de costo salen de n_params, que no cambia nunca, y
    del historial, cuya longitud ya está en la clave. Que la clave sea más
    estrecha de lo que las de costo necesitarían no es un riesgo —sobra
    información, no falta—, y una clave por pestaña sería un segundo sitio que
    mantener a la par de éste.

    ⚠️ LAS CINCO SE ESCRIBEN ESTÉ CUAL ESTÉ A LA VISTA. Ver _sincronizar_costos:
    un tag existe en el árbol aunque su pestaña esté inactiva."""
    global _clave_panel4_pintada
    modelos = orq.motor.modelos
    # Las CINCO pestañas, porque esta función escribe en las cinco y las
    # construyen cuatro llamadas distintas: con una sola guarda, un orden de
    # construcción incompleto fallaría dentro de _sincronizar_costos o de
    # _sincronizar_ranking y no aquí. Basta un tag por llamada:
    # construir_panel4_costos construye sus dos pestañas en la misma pasada,
    # así que o están las cuatro tarjetas o no está ninguna.
    if (not modelos
            or not dpg.does_item_exist("txt_p4_convergidos_valor")
            or not dpg.does_item_exist("txt_p4c_params_0")
            or not dpg.does_item_exist("txt_p4m_acc")
            or not dpg.does_item_exist("txt_p4r_cabecera")):
        return
    # D177 — la clave sale de _clave_panel4() y no de una expresión aquí
    # dentro, para que el arnés la pueda sustituir por la antigua.
    clave = _clave_panel4()
    # §10.3 — el histograma VA ANTES DE LA GUARDA y lleva la suya: su lista de
    # dibujo también se repinta cuando cambia el TAMAÑO de la ventana, que no
    # mueve la clave (I25).
    _sincronizar_histograma_panel4(clave)
    if clave == _clave_panel4_pintada:
        return
    _clave_panel4_pintada = clave

    estadisticas = visual.estadisticas_panel4(
        visual.modelos_convergidos(modelos), len(modelos))
    # Se escribe solo lo que difiere de lo último pintado, como _pintar_
    # miniatura (D95). La clave de arriba ya filtra el fotograma en que nada
    # cambió; esto filtra las tarjetas que no se movieron dentro de un
    # fotograma que sí — una época nueva mueve J_test y deja igual el recuento.
    for base, lineas in _textos_panel4(estadisticas).items():
        for sufijo, texto in zip(("valor", "nota"), lineas):
            tag = f"txt_p4_{base}_{sufijo}"
            if _textos_panel4_pintados.get(tag) != texto:
                dpg.set_value(tag, texto)
                _textos_panel4_pintados[tag] = texto

    # D168 — las cuatro tarjetas de costo, repartidas en las pestañas "Tiempos"
    # y "Acc y parámetros", bajo esta misma clave. Va detrás y no delante por
    # legibilidad: el orden es indiferente, porque escriben tags disjuntos y
    # ninguna lee lo que la otra escribe.
    _sincronizar_costos(modelos)

    # §10.2 y §10.4 — las dos pestañas nuevas, bajo esta misma clave, que desde
    # D177 lleva el estado global. Escriben tags disjuntos de los de arriba.
    _sincronizar_mejores(modelos)
    _sincronizar_ranking(modelos)


def construir_ventana_raiz() -> dict:
    """Construye toda la interfaz inicial: tema, logo, barra, cuatro
    paneles vacíos. Devuelve un diccionario con tags y texturas relevantes
    para que main.py pueda seguir poblando los paneles."""

    tema_global = construir_tema_global()
    dpg.bind_theme(tema_global)
    tema_raiz = construir_tema_raiz()

    alto_logo = config.BARRA_H - 28
    datos_logo, ancho_logo, alto_logo = visual.cargar_logo_rgba(alto_logo)
    with dpg.texture_registry():
        tex_logo = dpg.add_static_texture(ancho_logo, alto_logo, datos_logo)

    g = calcular_geometria(config.ANCHO_DEF, config.ALTO_DEF)

    with dpg.window(tag="ventana_raiz", no_title_bar=True, no_move=True,
                    no_resize=True, no_scrollbar=True, no_scroll_with_mouse=True,
                    pos=(0, 0), width=config.ANCHO_DEF,
                    height=config.ALTO_DEF) as ventana_raiz:
        dpg.bind_item_theme(ventana_raiz, tema_raiz)

        construir_barra_global(config.ANCHO_DEF, tex_logo, ancho_logo, alto_logo)
        _ancho_logo_actual["valor"] = ancho_logo

        # §3.2, entre la barra global y los paneles. Su alto lo descuenta
        # calcular_geometria vía config.ALTO_MODULOS: si esta llamada se mueve
        # o se quita, hay que mover también ese descuento o los paneles
        # quedarán mal repartidos.
        construir_modulos()

        with dpg.group(horizontal=True):
            construir_panel_vacio(config.TAG_PANEL1, g["ancho_izq"],
                                  g["alto_sup"], "Panel 1 · Enjambre Grad-CAM")
            construir_panel_vacio(config.TAG_PANEL2, g["ancho_der"],
                                  g["alto_sup"], "Panel 2 · Curvas de pérdida")

        with dpg.group(horizontal=True):
            construir_panel_vacio(config.TAG_PANEL3, g["ancho_izq"],
                                  g["alto_inf"], "Panel 3 · Controles")
            construir_panel_vacio(config.TAG_PANEL4, g["ancho_der"],
                                  g["alto_inf"], "Panel 4 · Estadísticas")

    # Panel 2 (§5.1): la banda de los conmutadores y la lista de dibujo, debajo
    # de la cabecera que construir_panel_vacio acaba de poner.
    construir_panel2()

    # D117 — el deslizador temporal, justo ANTES que el carrete: los dos
    # montajes dinámicos de Panel 1 se crean delante de él.
    construir_deslizador_temporal()
    # D109 — el contenedor del carrete, VACÍO y antes de que el bucle de
    # dibujo cree nada más en Panel 1. Ver construir_contenedor_carrete.
    construir_contenedor_carrete()
    construir_panel3_controles()
    construir_controles_modulo()
    # §5.5 — las tarjetas de métricas de Panel 4, ANTES que la notificación:
    # lo que se añade primero queda encima, y la zona de notificación es la
    # franja de abajo (§3.3, §9.4).
    construir_panel4_tarjetas()
    # §5.6 — las pestañas "Tiempos" y "Acc y parámetros", DESPUÉS de la
    # llamada de arriba, que es la que crea la barra de pestañas.
    construir_panel4_costos()
    # §5.7 — las pestañas "Mejores" y "Ranking", las dos últimas, también
    # después de la llamada que crea la barra de pestañas (D176).
    construir_panel4_mejores()
    construir_panel4_ranking()
    construir_zona_notificacion(config.TAG_PANEL4, g["ancho_der"])

    dpg.set_primary_window("ventana_raiz", True)

    return {
        "ventana_raiz": ventana_raiz,
        "tex_logo": tex_logo,
        "ancho_logo": ancho_logo,
        "alto_logo": alto_logo,
    }
