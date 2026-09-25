"""
main.py — TalleCNN
Punto de entrada. Crea el contexto dpg, construye la interfaz (ui.py),
registra callbacks de resize y notificación, arranca el motor y ejecuta el
render loop manual — el mismo patrón verificado en experimentos/04_hilo.py.
El loop no entrena: drena en cada frame los eventos que publica el hilo de
entrenamiento de app.py (D19/D31) y los paquetes que publica el hilo visual
(§4.2.c.3.1), y pide una petición visual nueva cuando la clave cambia (D54).
"""

import dearpygui.dearpygui as dpg

import config
import ui
import estados
import app


def _fotograma_intermedio():
    """I36, D185 — dibuja UN fotograma entre fase y fase de la carga del
    conjunto de datos, para que la ventana conteste a GNOME mientras carga. Es
    la función que main() pasa a app.arrancar, a app.procesar_cambio_dataset
    y a app.procesar_cambio_semilla (D187); el porqué y las cifras están en
    app.cargar_dataset.

    SOLO DIBUJA: no llama a dpg.run_callbacks ni a ninguna sincronización de
    ui.py. Con la gestión manual de callbacks (D118), los clics que el usuario
    haga durante la carga se quedan en la cola y se ejecutan en la primera
    vuelta del bucle, cuando la carga ya terminó. Ejecutarlos aquí dejaría que
    un callback tocara el motor a media carga —Entrenar con los cargadores a
    medio poner, u otro cambio de conjunto dentro de este—, que es la carrera
    que D118 cerró. Tampoco sincroniza la interfaz: el fotograma repite lo que
    ya había en pantalla, y basta con que se dibuje."""
    dpg.render_dearpygui_frame()


def main():
    dpg.create_context()

    # D118 — GESTIÓN MANUAL DE CALLBACKS, para que los callbacks corran en el
    # hilo del bucle de dibujo y no en uno propio de Dear PyGui.
    # POR QUÉ: MEDIDO, no supuesto. Con una impresión temporal sobre `0515513`
    # el bucle imprimió `MainThread` y el callback del botón principal
    # (`ui.cb_boton_principal`), `Dummy-1` — dos hilos distintos.
    # QUÉ CIERRA: la carrera con el motor. Un callback escribe en
    # `app.motor` mientras el bucle lo recorre para dibujarlo, y el caso peor ya
    # está en pantalla: `ui.cb_boton_reiniciar` regenera el enjambre ENTERO.
    # Cuando los cinco botones de módulo dejen de ser inertes, cambiar de módulo
    # sustituirá la lista de modelos por otra de longitud distinta, que es la
    # misma carrera con las consecuencias más visibles.
    # QUÉ CUESTA: un callback lento congela el dibujo mientras corre, porque
    # deja de ser concurrente con él. El caso real es Detener, que espera al
    # hilo de entrenamiento hasta `config.TIMEOUT_JOIN_HILO_S`. Precio aceptado:
    # una ventana quieta durante esa espera es preferible a un enjambre que se
    # sustituye por debajo del dibujo.
    dpg.configure_app(manual_callback_management=True)

    refs = ui.construir_ventana_raiz()

    dpg.create_viewport(
        title=config.TITULO_VENTANA,
        width=config.ANCHO_DEF, height=config.ALTO_DEF,
        min_width=config.ANCHO_MIN, min_height=config.ALTO_MIN,
    )
    # Función con nombre y no lambda: al redimensionar hay que hacer DOS cosas
    # —reaplicar las proporciones y marcar sucia la geometría de la rejilla—, y
    # la rejilla NO se recalcula aquí. Ver ui.al_redimensionar.
    dpg.set_viewport_resize_callback(
        lambda s, a, u: ui.al_redimensionar(a[0], a[1])
    )

    dpg.setup_dearpygui()
    dpg.set_viewport_clear_color(config.COLOR_FONDO)
    dpg.show_viewport()

    # El motor arranca con la ventana ya visible: carga el dataset, prepara
    # los loaders y genera el enjambre. Bloquea unos segundos la primera vez;
    # D185 — entre fase y fase dibuja un fotograma, para que GNOME no dé la
    # ventana por colgada (I36). Ver _fotograma_intermedio.
    app.arrancar(entre_fases=_fotograma_intermedio)

    # Render loop manual: en cada frame se actualiza la notificación y se
    # drena cola_eventos con lo que el hilo de entrenamiento haya publicado.
    # El entrenamiento NO se trocea aquí (D19 descartó ese diseño): corre en
    # un hilo aparte que nunca toca dpg ni escribe en estados.app — todas las
    # transiciones de estado nacen de app.procesar_eventos(), en este hilo
    # (D31).
    #
    # El orden de las llamadas importa (D44 y D56). estados.py ya no pinta
    # nada, así que el frame se compone en dos tiempos: primero se mueve el
    # estado (reloj de la notificación, drenaje de las dos colas y publicación
    # de la petición visual), después se pinta lo que ese estado dice.
    # Sincronizar ANTES de procesar_eventos() pintaría el estado del frame
    # anterior y retrasaría un frame toda transición nacida del hilo — un
    # 'terminado' cambiaría la etiqueta del botón con 16 ms de desfase
    # respecto al resto del frame.
    #
    # D56 — dentro del primer tiempo el orden también está fijado:
    #   procesar_cambio_dataset()   atiende el cambio de conjunto de datos que
    #                               el desplegable de la barra global dejó
    #                               anotado en el fotograma ANTERIOR (D178).
    #                               VA LA PRIMERA, POR DELANTE INCLUSO DE
    #                               run_callbacks(), y ese orden es el que hace
    #                               visible el aviso de carga. Cargar un
    #                               conjunto tarda unos diez segundos con
    #                               EMNIST-Letters y bloquea el bucle, porque
    #                               los callbacks corren en este mismo hilo
    #                               (D118). Desde D185 la ventana no se congela
    #                               entera: se dibuja un fotograma entre fase y
    #                               fase (_fotograma_intermedio), aunque la de
    #                               obtener el conjunto de datos, con
    #                               EMNIST-Letters, sigue sin medir. La
    #                               secuencia es: en el fotograma N
    #                               run_callbacks() ejecuta el clic, que solo
    #                               anota la petición y notifica; el resto del
    #                               fotograma N se dibuja y se presenta CON el
    #                               aviso en pantalla; al principio del N+1
    #                               esta línea carga y congela. Si estuviera
    #                               detrás de run_callbacks(), el clic y la
    #                               carga caerían en el MISMO fotograma y la
    #                               ventana se congelaría sin haber llegado a
    #                               dibujar el aviso: el alumno vería diez
    #                               segundos de interfaz muerta sin saber por
    #                               qué;
    #   procesar_cambio_semilla()   D187 — lo mismo para el dado de la semilla,
    #                               justo detrás y también antes de
    #                               run_callbacks(), por el mismo motivo;
    #   run_callbacks()             ejecuta lo que el usuario pulsó desde la
    #                               última vuelta (D118). Va por delante de
    #                               todo lo que PINTA —era la primera de la
    #                               lista hasta D178— porque los callbacks
    #                               MUEVEN ESTADO —arrancan,
    #                               detienen, reinician el enjambre, mueven el
    #                               deslizador temporal—, y ponerla aquí hace
    #                               que ESTE fotograma pinte su efecto en vez
    #                               del siguiente. Detrás de render_frame() el
    #                               clic se vería con un fotograma de retraso;
    #   procesar_eventos()          mueve estados.app.epoca con lo que llegó
    #                               del hilo de entrenamiento;
    #   procesar_paquetes()         aplica el paquete visual cuya clave sea la
    #                               VIGENTE, es decir la de la petición
    #                               anterior — por eso va DESPUÉS de mover la
    #                               época y ANTES de publicar la siguiente;
    #   sincronizar_peticion_visual() publica, y va la ÚLTIMA para que la
    #                               clave sea la más fresca del frame.
    # Cambiar este orden no rompe nada visiblemente: solo desfasa un frame lo
    # que se aplica o lo que se publica, que es la clase de error que nadie
    # encuentra mirando la pantalla.
    while dpg.is_dearpygui_running():
        # D178 — antes que nada: ver arriba. D185 — con fotogramas entre fases.
        app.procesar_cambio_dataset(entre_fases=_fotograma_intermedio)
        # D187 — el dado de la semilla, con el mismo esquema.
        app.procesar_cambio_semilla(entre_fases=_fotograma_intermedio)
        dpg.run_callbacks(dpg.get_callback_queue())
        estados.actualizar_notificacion()
        app.procesar_eventos()
        app.procesar_paquetes()
        app.sincronizar_peticion_visual()
        ui.sincronizar_controles()
        ui.sincronizar_notificacion()
        ui.sincronizar_hover()        # D146 — antes de pintar Panel 1 y 2
        ui.sincronizar_celdas()
        ui._sincronizar_panel2()
        ui.sincronizar_panel4()      # §5.5 — las tarjetas de métricas
        dpg.render_dearpygui_frame()

    # D119 — EL CIERRE NO DEPENDE DE DEAR PYGUI. Antes, app.cerrar() se
    # registraba con dpg.set_exit_callback(); con la gestión manual de callbacks
    # (D118) el de salida se encola como cualquier otro, y la cola solo se vacía
    # dentro del bucle de arriba, que para entonces YA SE ROMPIÓ: nadie lo
    # sacaba y app.cerrar() no llegaba a correr. MEDIDO: las dos líneas [cierre]
    # que imprime app.cerrar(), que son incondicionales, dejaron de aparecer al
    # cerrar la ventana con su botón. Llamarla aquí no depende de que Dear PyGui
    # ejecute nada — es la línea siguiente del hilo del bucle en cuanto
    # is_dearpygui_running() da False. Lo que hace es el cierre ordenado de los
    # dos hilos que describe §13.6 de la especificación: las dos señales
    # primero y los dos joins después, con los presupuestos de tiempo solapados.
    app.cerrar()
    dpg.destroy_context()


if __name__ == "__main__":
    main()
