"""
estados.py — TalleCNN
Máquina de estados (IDLE/RUNNING/PAUSED/CONVERGED) y sistema de
notificaciones temporales. Única fuente de verdad sobre el estado de la app.
Las funciones de transición son las únicas que deben modificar `estado_actual`;
ui.py y main.py consultan pero no modifican directamente.

D44 — estado puro, cero widgets: este módulo NO importa dearpygui y no llama
a dpg por ninguna vía. Las transiciones solo cambian estado; el pintado de los
controles y de la notificación vive en ui.sincronizar_controles() y
ui.sincronizar_notificacion(), que main.py invoca una vez por frame. La
dirección de dependencia es ui → estados, nunca al revés.

El motivo es verificable: tocar dpg sin create_context() aborta el proceso con
SIGSEGV y sin traceback, así que mientras estados.py llamara a dpg no se podía
ejercer ni la máquina de estados ni app.procesar_eventos() sin abrir ventana
(V2 y V9 de experimentos/verificar_42c_supuestos.py).
"""

import time

import config

# ── Estados válidos ──────────────────────────────────────────────────────────
IDLE      = "IDLE"
RUNNING   = "RUNNING"
PAUSED    = "PAUSED"
CONVERGED = "CONVERGED"

ETIQUETA_BOTON = {
    IDLE:      "Entrenar enjambre",
    RUNNING:   "Detener",
    PAUSED:    "Continuar",
    CONVERGED: "Reiniciar",
}


class EstadoApp:
    """Contenedor del estado global de la aplicación."""

    def __init__(self):
        self.estado = IDLE
        self.epoca = 0
        self.epocas_max = config.MAX_EPOCAS_DEFECTO
        self.dataset = config.DATASET_DEFECTO
        self.dispositivo = config.detectar_dispositivo()
        self.max_modelos = config.max_modelos_enjambre(self.dispositivo)
        self.notificacion_texto = ""
        self.notificacion_hasta = 0.0  # time.time() en que debe ocultarse

        # D47(d)/D50 — token de vigencia del canal visual. Entero monótono que
        # viaja FUERA de la PeticionVisual, en tuplas (token, peticion), y que
        # el hilo visual devuelve sin interpretarlo: el hilo transporta la
        # etiqueta, no decide qué caduca. Vive aquí y no en app.py porque
        # ui.py ya llama a estados.py directamente para cosas simples (D44), y
        # un envoltorio en app.py no cubriría los callbacks futuros que
        # resetearan sin pasar por el motor.
        self.token_visual = 0

    def transicionar(self, nuevo_estado: str):
        anterior = self.estado
        self.estado = nuevo_estado
        print(f"[estado] {anterior} → {nuevo_estado}")

    def en_estado(self, *estados) -> bool:
        return self.estado in estados


# Instancia única — importar `app` desde otros módulos.
app = EstadoApp()


# ── Transiciones nombradas (§12.2 del spec, adaptado) ───────────────────────

def iniciar_entrenamiento():
    """IDLE → RUNNING. D18: las ramas PAUSED y CONVERGED eran
    inalcanzables — ui.cb_boton_principal despacha por estado."""
    if app.en_estado(IDLE):
        app.transicionar(RUNNING)


def detener():
    if app.en_estado(RUNNING):
        app.transicionar(PAUSED)


def continuar():
    if app.en_estado(PAUSED):
        app.transicionar(RUNNING)


def converger():
    if app.en_estado(RUNNING):
        app.transicionar(CONVERGED)


def reiniciar():
    """PAUSED o CONVERGED → IDLE (D16). Pone la época a cero y deja al
    usuario decidir cuándo entrenar. NO regenera el enjambre: eso lo
    hace app.reiniciar_enjambre(), que llama aquí después de
    regenerarlo. Corrige I06 y la spec §12.2."""
    if app.en_estado(PAUSED, CONVERGED):
        resetear()


def resetear():
    """Cualquier estado → IDLE. Llamado al cambiar config. de barra global
    o módulo activo."""
    app.epoca = 0
    # D50: poner la época a cero deja obsoleto todo lo que viaje por el canal
    # visual — un paquete de la época 7 aplicado tras un reset pintaría un
    # enjambre que ya no es el que hay.
    incrementar_token_visual()
    app.transicionar(IDLE)


# ── Vigencia del canal visual (D49, D50) ────────────────────────────────────

def incrementar_token_visual():
    """Invalida todo paquete visual en tránsito (D50). Se llama desde los dos
    puntos en que el enjambre que originó esas peticiones deja de ser el
    vigente: app.regenerar_enjambre() y resetear(), justo arriba.

    NO para ni rearranca el hilo visual (D49): el hilo es único por sesión y
    sobrevive a los cambios de enjambre. Lo que caduca es el CONTENIDO en
    vuelo, no el canal. Descartar por token evita tener que vaciar colas y
    sincronizarse con un hilo que puede estar a media época, que es la clase
    de coordinación que produce carreras.

    Monótono y sin techo: solo se compara por igualdad, así que no hay orden
    que interpretar ni aritmética que pueda desbordar. Que un mismo camino lo
    incremente dos veces (app.reiniciar_enjambre llama a regenerar_enjambre y
    después aquí, vía reiniciar()) es correcto y deliberado: cada función
    tiene que ser válida por sí sola sin depender de quién la llame, y dos
    saltos invalidan exactamente lo mismo que uno.
    """
    app.token_visual += 1


# ── Sistema de notificaciones (§9.4) ────────────────────────────────────────

def notificar(texto: str):
    """Registra un mensaje temporal, sin pintarlo: lo pinta
    ui.sincronizar_notificacion() en el siguiente frame (D44).

    notificacion_hasta queda en 0.0, que aquí significa PENDIENTE DE MOSTRAR,
    no 'caducada' — el reloj lo arranca actualizar_notificacion()."""
    app.notificacion_texto = texto
    app.notificacion_hasta = 0.0


def actualizar_notificacion():
    """Llamada en cada frame desde main.py. Lógica pura de reloj, sin dpg.

    El reloj arranca cuando el render loop VE la notificación por primera vez,
    no cuando se registra. Sin esto, un aviso emitido mientras el loop está
    bloqueado (p. ej. durante app.arrancar(), 0.5–1.3 s medidos en V4) podría
    consumir su ventana de config.DURACION_NOTIF_S y caducar sin haberse
    pintado nunca."""
    if app.notificacion_texto and app.notificacion_hasta == 0.0:
        app.notificacion_hasta = time.time() + config.DURACION_NOTIF_S
    elif app.notificacion_hasta > 0.0 and time.time() > app.notificacion_hasta:
        app.notificacion_texto = ""
        app.notificacion_hasta = 0.0


# Mensajes estándar de notificación (§9.4 de la spec de TalleRNA, adaptado)
MSG_CAMBIO_IGNORADO   = "Cambio ignorado durante entrenamiento"
MSG_BARRA_DETENIDA    = "Animación detenida · configuración regenerada"
MSG_MODULO_CAMBIADO   = "Módulo cambiado · enjambre reiniciado"
MSG_EPOCAS_MAX        = "Épocas máximas alcanzadas sin convergencia"
MSG_TODOS_DIVERGIERON = "Todas las trayectorias divergieron"
MSG_HILO_OCUPADO      = "Hilo de entrenamiento aún activo"
MSG_ERROR_HILO        = "Error en el entrenamiento · ver consola"
MSG_VISUAL_DETENIDA   = "Visualización detenida · ver consola"
# D161 — avisos de las casillas de Panel 3. Sin raya larga (I17). {n} es el
# recorte del dispositivo y {disp} su nombre en config.ETIQUETAS_DISPOSITIVO.
MSG_MINIMO_MODELOS    = "Mínimo dos modelos activos"
MSG_MAXIMO_MODELOS    = "Máximo {n} modelos en {disp}"
# D178 — el aviso que se dibuja ANTES de congelarse al cambiar de conjunto de
# datos. Cargar uno tarda unos diez segundos con EMNIST-Letters —el escaneo del
# carrete (I10), la carga y el arranque de los procesos de carga (D172)— y los
# callbacks corren en el hilo del bucle de dibujo (D118), así que la ventana se
# queda quieta todo ese rato. El aviso sale un fotograma antes para que el
# alumno vea POR QUÉ se congela; el orden que lo garantiza está en main.py.
#
# TRES PUNTOS Y NO EL CARÁCTER DE PUNTOS SUSPENSIVOS: el de un solo carácter no
# está comprobado en la fuente de la ventana (I17), y un aviso que se dibuja una
# vez y desaparece es el peor sitio para descubrir que sale un cuadrado.
MSG_CARGANDO_DATASET  = "Cargando {nombre}..."
# D187 — el aviso del dado de la barra global, un fotograma antes de rehacer
# los cargadores y regenerar el enjambre, por lo mismo que el de arriba. Tres
# puntos ASCII por la misma razón (I17).
MSG_SEMILLA_NUEVA     = "Semilla {semilla} · preparando los datos..."
# D189 — los avisos de la comprobación de lo que el programa necesita. El
# detalle —el paquete y el comando, o la traza— va a la consola, y por eso
# "ver consola". Sin el carácter único de puntos suspensivos (I17).
MSG_DATASET_NO_DISPONIBLE = "{nombre} no disponible · necesita {paquete} · ver consola"
MSG_DATASET_SIN_DESCARGA = "No se pudo descargar {nombre} · ver consola"
MSG_DATASET_SUSTITUIDO = "{defecto} no disponible · se usa {nombre}"
MSG_GPU_NO_UTILIZABLE = "GPU no utilizable · se usa CPU · ver consola"
