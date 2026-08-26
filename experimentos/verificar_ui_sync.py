"""
verificar_ui_sync.py — TalleCNN

Arnés de REGRESIÓN de D44 (§4.2.c.0). Comprueba que el pintado que salió de
estados.py hacia ui.sincronizar_controles() y ui.sincronizar_notificacion() se
comporta igual que cuando vivía dentro de las transiciones. Es la evidencia
re-ejecutable de la parte más visible del refactor: la que un grep de imports
no puede cubrir.

Invocación exacta:

    PYTHONPATH=. python experimentos/verificar_ui_sync.py

⚠ NECESITA DISPLAY. Crea un contexto Dear PyGui real y muestra el viewport,
porque el sujeto de la prueba es la configuración EFECTIVA de los widgets
(dpg.get_item_configuration), no el estado interno de estados.app — leer
estados.app no probaría nada, ya que es justo lo que el refactor desacopló del
pintado. Por eso NO corre headless, a diferencia de
verificar_42c_supuestos.py, que corre entero sin ventana precisamente gracias
a D44.

Imprime los valores observados en cada paso. No cablea veredictos: la tabla de
etiquetas, los tiempos del reloj y el contador de llamadas a dpg son lo que se
lee, y la comparación la hace quien mira el informe. Re-ejecutable; no deja
contexto dpg vivo al terminar.
"""

import time

import dearpygui.dearpygui as dpg

import app
import config
import estados
import ui


def titulo(t):
    print()
    print("═" * 78)
    print(t)
    print("═" * 78)


def sub(t):
    print()
    print("── " + t + " " + "─" * max(0, 74 - len(t)))


def frame():
    """Un frame del render loop de main.py, en el MISMO orden. Si este orden
    se separa del de main.py la prueba deja de medir lo que la app hace."""
    estados.actualizar_notificacion()
    app.procesar_eventos()
    ui.sincronizar_controles()
    ui.sincronizar_notificacion()
    dpg.render_dearpygui_frame()


def leer_widgets():
    """Configuración efectiva de los cuatro widgets que D44 movió a ui.py.
    Se pregunta a dpg, no a estados.app: el objeto de la prueba es que lo
    pintado siga los cambios de estado, y leer el estado sería circular."""
    return {
        "btn_label": dpg.get_item_configuration("btn_principal")["label"],
        "reiniciar_show": dpg.get_item_configuration("btn_reiniciar")["show"],
        "notif_texto": dpg.get_value("txt_notif"),
        "notif_show": dpg.get_item_configuration("grp_notif_cw")["show"],
    }


def linea(paso):
    w = leer_widgets()
    print(f"  {paso:<36} estado={estados.app.estado:<10} "
          f"btn={w['btn_label']!r:<20} reiniciar_show={str(w['reiniciar_show']):<5} "
          f"notif={w['notif_texto']!r} cw_show={w['notif_show']}")


# ════════════════════════════════════════════════════════════════════════════
# U1 — ciclo de etiquetas del botón principal y visibilidad de 'Reiniciar'
# ════════════════════════════════════════════════════════════════════════════

def u1():
    titulo("U1 — Ciclo IDLE → RUNNING → PAUSED → RUNNING → CONVERGED → IDLE")
    print("  Se leen los widgets con dpg tras cada transición + un frame.")
    print("  D17: 'Reiniciar' visible solo en PAUSED — en CONVERGED el botón")
    print("  principal ya se llama 'Reiniciar' y hace lo mismo.")
    print()

    frame()
    linea("inicial (IDLE)")

    for paso, transicion in (
        ("tras Entrenar (IDLE→RUNNING)",      estados.iniciar_entrenamiento),
        ("tras Detener (RUNNING→PAUSED)",     estados.detener),
        ("tras Continuar (PAUSED→RUNNING)",   estados.continuar),
        ("tras converger (RUNNING→CONVERGED)", estados.converger),
        ("tras Reiniciar (→IDLE)",            estados.resetear),
    ):
        transicion()
        frame()
        linea(paso)

    print()
    print("  ETIQUETA_BOTON declarada en estados.py:")
    for est, etq in estados.ETIQUETA_BOTON.items():
        print(f"    {est:<10} → {etq!r}")


# ════════════════════════════════════════════════════════════════════════════
# U2 — ciclo de la notificación: pendiente → reloj → caducidad
# ════════════════════════════════════════════════════════════════════════════

def u2():
    titulo("U2 — Notificación: pendiente de mostrar, reloj y caducidad sola")
    print("  D44(a): notificar() deja notificacion_hasta = 0.0, que significa")
    print("  PENDIENTE DE MOSTRAR. El reloj lo arranca actualizar_notificacion()")
    print("  cuando el render loop ve el aviso por primera vez.")
    print()

    estados.notificar(estados.MSG_CAMBIO_IGNORADO)
    print(f"  justo tras notificar(): notificacion_texto="
          f"{estados.app.notificacion_texto!r}")
    print(f"  justo tras notificar(): notificacion_hasta="
          f"{estados.app.notificacion_hasta}  (0.0 = pendiente de mostrar)")
    linea("aún sin frame")

    frame()
    linea("primer frame tras notificar")
    restante = estados.app.notificacion_hasta - time.time()
    print(f"  reloj arrancado en el primer frame: quedan {restante:.3f} s")
    print(f"  config.DURACION_NOTIF_S = {config.DURACION_NOTIF_S} s")

    t0 = time.perf_counter()
    frames = 0
    while estados.app.notificacion_texto and time.perf_counter() - t0 < 8.0:
        frame()
        frames += 1
    transcurrido = time.perf_counter() - t0
    print(f"  desapareció sola tras {transcurrido:.3f} s y {frames} frames")
    linea("tras caducar")


# ════════════════════════════════════════════════════════════════════════════
# U3 — idempotencia: sincronizar sin cambios no debe llamar a dpg
# ════════════════════════════════════════════════════════════════════════════

N_PARES = 120


def u3():
    titulo("U3 — Idempotencia de los sincronizadores")
    print(f"  {N_PARES} pares sincronizar_controles() + sincronizar_notificacion()")
    print("  sin ninguna transición de estado entre medias. Se cuenta cuántas")
    print("  veces llaman a dpg.configure_item envolviéndola temporalmente.")
    print("  Importa porque main.py las invoca ~60 veces por segundo.")

    contador = {"n": 0}
    original = dpg.configure_item

    def contando(*a, **k):
        contador["n"] += 1
        return original(*a, **k)

    # Un frame previo deja las cachés al día: lo que se mide es el régimen
    # estacionario, no la primera sincronización (que sí debe pintar).
    frame()

    dpg.configure_item = contando
    try:
        for _ in range(N_PARES):
            ui.sincronizar_controles()
            ui.sincronizar_notificacion()
    finally:
        dpg.configure_item = original

    print()
    print(f"  llamadas a dpg.configure_item en {N_PARES} pares: {contador['n']}")

    sub("U3 — control: una transición real SÍ debe llamar a dpg")
    contador["n"] = 0
    estados.iniciar_entrenamiento()
    dpg.configure_item = contando
    try:
        ui.sincronizar_controles()
        ui.sincronizar_notificacion()
    finally:
        dpg.configure_item = original
    print(f"  llamadas tras IDLE→RUNNING en un solo par: {contador['n']}")
    estados.detener()
    estados.resetear()
    frame()


# ════════════════════════════════════════════════════════════════════════════

def main():
    titulo("TalleCNN — D44 · Sincronización de UI (arnés de regresión)")
    print(f"  requiere display: sí (contexto dpg real)")
    print(f"  DURACION_NOTIF_S = {config.DURACION_NOTIF_S}")

    dpg.create_context()
    try:
        ui.construir_ventana_raiz()
        dpg.create_viewport(
            title=config.TITULO_VENTANA,
            width=config.ANCHO_DEF, height=config.ALTO_DEF,
        )
        dpg.setup_dearpygui()
        dpg.set_viewport_clear_color(config.COLOR_FONDO)
        # show_viewport es obligatorio: sin él, render_dearpygui_frame aborta
        # el proceso en glfwWindowShouldClose (assert window != NULL).
        dpg.show_viewport()

        u1()
        u2()
        u3()

        titulo("Fin del informe")
    finally:
        # No dejar contexto vivo pase lo que pase: un contexto huérfano hace
        # fallar de forma confusa cualquier ejecución posterior en el mismo
        # intérprete.
        dpg.destroy_context()


if __name__ == "__main__":
    main()
