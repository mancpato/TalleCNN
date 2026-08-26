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
    app.transicionar(IDLE)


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
MSG_BARRA_DETENIDA    = "Animación detenida — configuración regenerada"
MSG_MODULO_CAMBIADO   = "Módulo cambiado — enjambre reiniciado"
MSG_EPOCAS_MAX        = "Épocas máximas alcanzadas sin convergencia"
MSG_TODOS_DIVERGIERON = "Todas las trayectorias divergieron"
MSG_HILO_OCUPADO      = "Hilo de entrenamiento aún activo"
MSG_ERROR_HILO        = "Error en el entrenamiento — ver consola"
