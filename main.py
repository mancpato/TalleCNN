"""
main.py — TalleCNN
Punto de entrada. Crea el contexto dpg, construye la interfaz (ui.py),
registra callbacks de resize y notificación, y ejecuta el render loop
manual — el mismo patrón verificado en experimentos/04_hilo.py, necesario
porque Etapa 3+ requerirá ejecutar épocas de entrenamiento dentro del loop.
"""

import dearpygui.dearpygui as dpg

import config
import ui
import estados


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

    # Render loop manual: en cada frame se actualiza la notificación y,
    # a partir de Etapa 3, se ejecutarán los pasos de entrenamiento del
    # enjambre cuando estados.app.estado == estados.RUNNING.
    while dpg.is_dearpygui_running():
        estados.actualizar_notificacion()
        dpg.render_dearpygui_frame()

    dpg.destroy_context()


if __name__ == "__main__":
    main()
