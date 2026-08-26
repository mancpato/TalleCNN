"""
main.py — TalleCNN
Punto de entrada. Crea el contexto dpg, construye la interfaz (ui.py),
registra callbacks de resize y notificación, arranca el motor y ejecuta el
render loop manual — el mismo patrón verificado en experimentos/04_hilo.py.
El loop no entrena: drena en cada frame los eventos que publica el hilo de
entrenamiento de app.py (D19/D31).
"""

import dearpygui.dearpygui as dpg

import config
import ui
import estados
import app


def main():
    dpg.create_context()

    refs = ui.construir_ventana_raiz()

    dpg.create_viewport(
        title=config.TITULO_VENTANA,
        width=config.ANCHO_DEF, height=config.ALTO_DEF,
        min_width=config.ANCHO_MIN, min_height=config.ALTO_MIN,
    )
    dpg.set_viewport_resize_callback(
        lambda s, a, u: ui.recalcular_paneles(a[0], a[1])
    )

    dpg.setup_dearpygui()
    dpg.set_viewport_clear_color(config.COLOR_FONDO)
    dpg.show_viewport()

    # El motor arranca con la ventana ya visible: carga el dataset, prepara
    # los loaders y genera el enjambre. Bloquea unos segundos la primera vez.
    app.arrancar()
    dpg.set_exit_callback(lambda: app.cerrar())

    # Render loop manual: en cada frame se actualiza la notificación y se
    # drena cola_eventos con lo que el hilo de entrenamiento haya publicado.
    # El entrenamiento NO se trocea aquí (D19 descartó ese diseño): corre en
    # un hilo aparte que nunca toca dpg ni escribe en estados.app — todas las
    # transiciones de estado nacen de app.procesar_eventos(), en este hilo
    # (D31).
    #
    # El orden de las cuatro llamadas importa (D44). estados.py ya no pinta
    # nada, así que el frame se compone en dos tiempos: primero se mueve el
    # estado (reloj de la notificación y drenaje de la cola), después se pinta
    # lo que ese estado dice. Sincronizar ANTES de procesar_eventos() pintaría
    # el estado del frame anterior y retrasaría un frame toda transición
    # nacida del hilo — un 'terminado' cambiaría la etiqueta del botón con
    # 16 ms de desfase respecto al resto del frame.
    while dpg.is_dearpygui_running():
        estados.actualizar_notificacion()
        app.procesar_eventos()
        ui.sincronizar_controles()
        ui.sincronizar_notificacion()
        dpg.render_dearpygui_frame()

    dpg.destroy_context()


if __name__ == "__main__":
    main()
