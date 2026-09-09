"""
medir_44_espacio.py — TalleCNN

INSTRUMENTACIÓN DESECHABLE de §4.4. No verifica nada: sin aserciones, sin
control negativo, no puede fallar. Su producto son números medidos con
get_item_rect_min / get_item_rect_size sobre la interfaz REAL.

    PYTHONPATH=. python -u experimentos/medir_44_espacio.py

⚠ NECESITA DISPLAY: mide el tamaño CONCEDIDO, que sin ventana no existe.
⚠ TRAMPA DE UN FOTOGRAMA (I25, bloque 2-ter de ui.sincronizar_celdas): el
tamaño concedido llega un fotograma después de pedirlo, así que
`medida_estable` exige que dos medidas consecutivas coincidan.
"""

import dearpygui.dearpygui as dpg

import config, estados, app, ui, gradcam, visualizador

SEP = 4   # separación PROVISIONAL entre miniaturas, declarada en el prompt.


def frame():
    """Un fotograma en el MISMO orden que main.py."""
    estados.actualizar_notificacion()
    app.procesar_eventos()
    app.procesar_paquetes()
    app.sincronizar_peticion_visual()
    ui.sincronizar_controles()
    ui.sincronizar_notificacion()
    ui.sincronizar_celdas()
    dpg.render_dearpygui_frame()


def rect(tag):
    """(x, y, ancho, alto) concedidos, nunca calculados desde el viewport.

    MEDIDO: Dear PyGui 2.3.1 NO expone 'rect_min' en el estado de un
    child_window (Panel 1 lanza KeyError), solo en la lista de dibujo. Para el
    panel se cae a 'pos', que aquí equivale a coordenadas de pantalla porque la
    ventana raíz está en (0,0) y ocupa el viewport entero."""
    e = dpg.get_item_state(tag)
    x, y = e.get("rect_min", e["pos"])
    w, h = e["rect_size"]
    return int(x), int(y), int(w), int(h)


def medida_estable(minimo=5, tope=90):
    """Renderiza y sigue hasta que dos medidas consecutivas coincidan."""
    for _ in range(minimo):
        frame()
    previa = None
    for i in range(tope):
        actual = (rect(config.TAG_PANEL1), rect(ui.TAG_DRAWLIST_ENJAMBRE))
        if actual == previa:
            return actual[0], actual[1], minimo + i, True
        previa = actual
        frame()
    return previa[0], previa[1], minimo + tope, False


def bloque_medidas(titulo):
    """M1–M5 para el estado actual de ventana y enjambre."""
    (px, py, pw, ph), (dx, dy, dw, dh), n, ok = medida_estable()
    ancho_util, alto_franja = ui._medir_franja()
    libre = (py + ph) - (dy + dh)
    print(f"\n── {titulo} " + "─" * max(0, 58 - len(titulo)))
    print(f"  fotogramas hasta estabilizar={n}  estable={ok}"
          + ("" if ok else "   ⚠ NÚMERO NO FIABLE"))
    print(f"  M1 viewport         {dpg.get_viewport_width()}×"
          f"{dpg.get_viewport_height()} pedido / "
          f"{dpg.get_viewport_client_width()}×"
          f"{dpg.get_viewport_client_height()} cliente")
    print(f"  M2 Panel 1          min=({px},{py})  tamaño={pw}×{ph}")
    print(f"  M3 lista de dibujo  min=({dx},{dy})  tamaño={dw}×{dh}")
    print(f"  M4 bloque título    {dy - py} px  [derivado: dy − py]")
    print(f"  M5 LIBRE bajo franja  alto={libre}  ancho_panel={pw}  "
          f"ancho_util={ancho_util}  (alto_franja={alto_franja})")
    # Cuál de los dos anchos MANDA: se le pide a un hijo temporal que se estire
    # (width=-1) y se lee el que Dear PyGui le concede de verdad.
    b = dpg.add_button(label="", width=-1, height=1, parent=config.TAG_PANEL1)
    frame(); frame()
    bx, _, bw, _ = rect(b)
    dpg.delete_item(b); frame()
    print(f"  M5b hijo a ancho completo (width=-1): x={bx}  ancho={bw}")
    return ancho_util, libre


def aritmetica(ancho, alto, alto_slider):
    """PASO 2 — miniaturas que caben, con el rectángulo entero y con reservas.
    Cuentas derivadas de las medidas, no medidas."""
    print(f"  libre {ancho}×{alto}, sep={SEP} px")
    for lado in (48, 32, 24):
        paso = lado + SEP
        c, f = (ancho + SEP) // paso, (alto + SEP) // paso
        r = alto_slider + lado + 2 * SEP          # §7.5 medido + §7.4 supuesto
        f2 = max(0, (alto - r + SEP)) // paso
        print(f"    {lado}px → entero: {c}×{f}={c * f}   "
              f"con reserva {r}px: {c}×{f2}={c * f2}")


def alto_widget(constructor=None):
    """M6/M7 — lo que un widget ocupa en la columna de Panel 1, con el tema ya
    aplicado. Se mide como AVANCE entre dos marcas de 1 px puestas antes y
    después: MEDIDO que Dear PyGui 2.3.1 no expone 'rect_size' en un tab_bar
    (KeyError) y sí en un slider, y el avance sí se puede medir en los dos.
    Con constructor=None da la línea base (marca + espaciado), que hay que
    restar para quedarse con lo que aporta el widget."""
    a = dpg.add_drawlist(width=1, height=1, parent=config.TAG_PANEL1)
    tag = constructor() if constructor else None
    b = dpg.add_drawlist(width=1, height=1, parent=config.TAG_PANEL1)
    frame(); frame()
    avance = int(dpg.get_item_rect_min(b)[1] - dpg.get_item_rect_min(a)[1])
    propio = dpg.get_item_state(tag).get("rect_size") if tag else None
    for t in (a, tag, b):
        if t:
            dpg.delete_item(t)
    frame()
    return avance, (int(propio[1]) if propio else None)


def _slider():
    return dpg.add_slider_int(label="Época", parent=config.TAG_PANEL1,
                              default_value=0, min_value=0, max_value=30)


def _pestanas():
    tag = dpg.add_tab_bar(parent=config.TAG_PANEL1)
    for n in ("Conv1", "Conv2", "Conv3"):
        dpg.add_tab(label=n, parent=tag)
    return tag


def formas_mapas():
    """PASO 3 — formas reales de los mapas de UN modelo. El clon se reconstruye
    desde el snapshot (D20): la red viva está en modo train."""
    m = app.motor.modelos[0]
    imagen = app.motor.imagenes_carrete[app.motor.imagen_activa_idx]
    red = visualizador.reconstruir_desde_snapshot(m["arquitectura"],
                                                  m["snapshots"][0])
    print(f"  modelo id={m['id']} ({m['etiqueta']!r})  "
          f"filtros declarados={m['arquitectura']['filtros']}")
    for i, mapa in enumerate(gradcam.extraer_feature_maps(red, imagen), 1):
        print(f"    Conv{i}: {mapa.shape[0]} filtros, "
              f"forma espacial {mapa.shape[1]}×{mapa.shape[2]}, {mapa.dtype}")


def main():
    dpg.create_context()
    ui.construir_ventana_raiz()
    dpg.create_viewport(title=config.TITULO_VENTANA,
                        width=config.ANCHO_DEF, height=config.ALTO_DEF,
                        min_width=config.ANCHO_MIN, min_height=config.ALTO_MIN)
    dpg.set_viewport_resize_callback(
        lambda s, a, u: ui.al_redimensionar(a[0], a[1]))
    dpg.setup_dearpygui()
    dpg.set_viewport_clear_color(config.COLOR_FONDO)
    dpg.show_viewport()
    app.arrancar()

    n = len(app.motor.modelos)
    print(f"\n{'═' * 68}\nM8  modelos={n}  módulo={app.motor.modulo_activo!r}  "
          f"dispositivo={estados.app.dispositivo!r}  "
          f"tope={estados.app.max_modelos}\n{'═' * 68}")

    ancho_def, libre_def = bloque_medidas(
        f"ARRANQUE {config.ANCHO_DEF}×{config.ALTO_DEF} · {n} modelos")
    dpg.set_viewport_width(config.ANCHO_MIN)
    dpg.set_viewport_height(config.ALTO_MIN)
    ancho_min, libre_min = bloque_medidas(
        f"MÍNIMO {config.ANCHO_MIN}×{config.ALTO_MIN} · {n} modelos")
    dpg.set_viewport_width(config.ANCHO_DEF)
    dpg.set_viewport_height(config.ALTO_DEF)
    medida_estable()

    base, _ = alto_widget()
    av_sl, propio_sl = alto_widget(_slider)
    av_tb, propio_tb = alto_widget(_pestanas)
    a_sl, a_tb = av_sl - base, av_tb - base
    print(f"\n  línea base (marca de 1 px + espaciado): {base} px")
    print(f"  M6 slider_int con etiqueta: ocupa {a_sl} px de columna   "
          f"(rect_size propio: {propio_sl})")
    print(f"  M7 tab_bar con tres pestañas: ocupa {a_tb} px de columna   "
          f"(rect_size propio: {propio_tb} — no lo expone)")

    print(f"\n{'═' * 68}\nPASO 2 — aritmética de miniaturas (derivada)\n{'═' * 68}")
    print(f"[arranque {config.ANCHO_DEF}×{config.ALTO_DEF}]")
    aritmetica(ancho_def, libre_def, a_sl)
    print(f"[mínimo {config.ANCHO_MIN}×{config.ALTO_MIN}]")
    aritmetica(ancho_min, libre_min, a_sl)

    print(f"\n{'═' * 68}\nPASO 3 — formas reales de los mapas\n{'═' * 68}")
    formas_mapas()

    app.cerrar()
    dpg.destroy_context()


if __name__ == "__main__":
    main()
