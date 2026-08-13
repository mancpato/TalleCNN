"""
estados.py — TalleCNN
Máquina de estados (IDLE/RUNNING/PAUSED/CONVERGED) y sistema de
notificaciones temporales. Única fuente de verdad sobre el estado de la app.
Las funciones de transición son las únicas que deben modificar `estado_actual`;
ui.py y main.py consultan pero no modifican directamente.
"""

import time
import dearpygui.dearpygui as dpg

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
    if app.en_estado(IDLE, PAUSED, CONVERGED):
        if app.estado == CONVERGED:
            app.epoca = 0
        app.transicionar(RUNNING)
        _actualizar_boton_principal()


def detener():
    if app.en_estado(RUNNING):
        app.transicionar(PAUSED)
        _actualizar_boton_principal()


def continuar():
    if app.en_estado(PAUSED):
        app.transicionar(RUNNING)
        _actualizar_boton_principal()


def converger():
    if app.en_estado(RUNNING):
        app.transicionar(CONVERGED)
        _actualizar_boton_principal()


def reiniciar():
    """PAUSED o CONVERGED → RUNNING, reinicia el enjambre desde época 0."""
    if app.en_estado(PAUSED, CONVERGED):
        app.epoca = 0
        app.transicionar(RUNNING)
        _actualizar_boton_principal()


def resetear():
    """Cualquier estado → IDLE. Llamado al cambiar config. de barra global
    o módulo activo."""
    app.epoca = 0
    app.transicionar(IDLE)
    _actualizar_boton_principal()


def _actualizar_boton_principal():
    """Sincroniza la etiqueta del botón principal con el estado actual.
    Solo actúa si el tag ya existe (la UI fue construida)."""
    if dpg.does_item_exist("btn_principal"):
        dpg.configure_item("btn_principal",
                            label=ETIQUETA_BOTON[app.estado])


# ── Sistema de notificaciones (§9.4) ────────────────────────────────────────

def notificar(texto: str):
    """Registra un mensaje temporal. Se muestra en la zona de notificación
    de Panel 3/4 durante config.DURACION_NOTIF_S segundos."""
    app.notificacion_texto = texto
    app.notificacion_hasta = time.time() + config.DURACION_NOTIF_S
    if dpg.does_item_exist("txt_notif"):
        dpg.set_value("txt_notif", texto)
        dpg.configure_item("grp_notif_cw", show=True)


def actualizar_notificacion():
    """Llamado en cada frame desde main.py. Oculta la notificación si
    expiró el tiempo de visualización."""
    if app.notificacion_hasta and time.time() > app.notificacion_hasta:
        app.notificacion_texto = ""
        app.notificacion_hasta = 0.0
        if dpg.does_item_exist("grp_notif_cw"):
            dpg.configure_item("grp_notif_cw", show=False)


# Mensajes estándar de notificación (§9.4 de la spec de TalleRNA, adaptado)
MSG_CAMBIO_IGNORADO   = "Cambio ignorado durante entrenamiento"
MSG_BARRA_DETENIDA    = "Animación detenida — configuración regenerada"
MSG_MODULO_CAMBIADO   = "Módulo cambiado — enjambre reiniciado"
MSG_EPOCAS_MAX        = "Épocas máximas alcanzadas sin convergencia"
MSG_TODOS_DIVERGIERON = "Todas las trayectorias divergieron"
