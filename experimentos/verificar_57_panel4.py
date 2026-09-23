"""
experimentos/verificar_57_panel4.py — TalleCNN
Arnés de §5.7, las dos cosas de Panel 4 que corren en silencio y no se ven:
la CLAVE de repintado (D177) y la SIGMA de estabilidad (D173).

Invocación, desde la RAÍZ del proyecto:
    PYTHONPATH=. python experimentos/verificar_57_panel4.py
o, con el entorno sin activar:
    PYTHONPATH=. conda run --no-capture-output -n tallecnn \
        python experimentos/verificar_57_panel4.py

Salida: código 0 si TODAS las verificaciones pasan, 1 en cualquier otro caso.

POR QUÉ SOLO ESTAS DOS. Todo lo demás de §5.7 —dónde caen las tres etiquetas,
si las barras del histograma se ven, si la tabla cabe a lo ancho, de qué color
es cada barra— es fallo VISIBLE, y se comprueba abriendo el programa. Estas dos
no: una clave a la que le falta un campo corre limpio y deja la pantalla
enseñando lo de antes, y una sigma mal calculada escribe en la etiqueta un
número perfectamente plausible sobre el modelo equivocado.

QUÉ SE COMPRUEBA

  V1 — LA CLAVE (D177). Con Panel 4 construido de verdad y SIN viewport: se
       monta un enjambre ficticio con el último modelo ya marcado terminal y el
       estado global todavía en RUNNING, se llama a ui.sincronizar_panel4(), se
       pasa a CONVERGED y se vuelve a llamar. La tabla de ranking tiene que
       acabar con show=True.
       CONTROL NEGATIVO: lo mismo, sustituyendo ui._clave_panel4 por la clave
       ANTIGUA —firma más (estado, longitud) por modelo, sin el estado
       global—. Entonces la segunda llamada no dispara repintado y la tabla se
       tiene que quedar OCULTA. Sin este control, V1 pasaría igual con las dos
       claves y no estaría comprobando nada.

  V2 — LA SIGMA (D173). J_train del 5x7 en las épocas 14 a 18 de una corrida
       real: 0.2123, 0.1980, 0.1832, 0.1788, 0.1673. Con la ventana de cinco
       épocas, visual.sigma_estabilidad tiene que dar 0.0157 redondeado a
       cuatro decimales.
       CONTROL NEGATIVO: la MISMA función sobre la misma serie con 0.2239
       delante y ventana de seis da 0.0196. Si diera 0.0157 otra vez, la
       ventana no se estaría aplicando y V2 estaría midiendo una constante.

ENTRADAS SINTÉTICAS: modelo_dict mínimos escritos a mano, con solo los campos
que estas funciones leen. No se carga dataset, no se genera enjambre real, no
se entrena y no se importa torch.

⚠️ SIN VIEWPORT, Y ESO ACOTA LO QUE V1 PUEDE DECIR. Los elementos existen en
el árbol de Dear PyGui y set_value/configure_item/get_item_configuration
funcionan, pero nada se renderiza: los rect_size valen cero, así que el
histograma no llega a dibujarse y V1 no dice nada sobre él. Es deliberado — el
histograma es dibujo, y el dibujo se mira.

Ningún veredicto está cableado a True. Los valores esperados son ABSOLUTOS.
"""
import sys

import dearpygui.dearpygui as dpg

import app as orq
import config
import estados
import ui


fallos = []


def comprobar(nombre: str, obtenido, esperado):
    ok = obtenido == esperado
    print(f"  [{'OK ' if ok else 'FALLO'}] {nombre}: "
          f"obtenido={obtenido!r} esperado={esperado!r}")
    if not ok:
        fallos.append(nombre)
    return ok


def modelo(id_, etiqueta, estado, epoca_final, j_trains):
    """Un modelo_dict mínimo: solo los campos que lee Panel 4."""
    return {
        "id": id_,
        "etiqueta": etiqueta,
        "estado": estado,
        "epoca_final": epoca_final,
        "n_params": 63000,
        "color": (55, 138, 221, 255),
        "historial": [
            # accuracy_train va porque lo lee gap_accuracy (D167), no porque
            # §5.7 lo necesite: sincronizar_panel4 escribe las CINCO pestañas
            # bajo la misma clave, así que un historial al que le falte un
            # campo de las de costo tumba también a las de §5.7.
            {"epoca": i + 1, "J_train": j, "J_test": j + 0.05,
             "accuracy_test": 0.90 - 0.01 * id_,
             "accuracy_train": 0.93 - 0.01 * id_, "tiempo_epoca_s": 4.2}
            for i, j in enumerate(j_trains)
        ],
    }


def enjambre_ficticio():
    """Dos modelos, el SEGUNDO ya terminal. Es la situación que D177 describe:
    avanzar_enjambre acaba de marcar al último y el estado global sigue en
    RUNNING porque el evento 'terminado' aún no se ha procesado."""
    return [
        modelo(0, "kernel 3x3", "convergido", 3, [0.40, 0.33, 0.30]),
        modelo(1, "kernel 5x5", "convergido", 3, [0.42, 0.35, 0.31]),
    ]


def montar_panel4():
    """Contexto de Dear PyGui con Panel 4 construido y SIN viewport."""
    dpg.create_context()
    with dpg.window(tag="ventana_raiz"):
        dpg.add_child_window(tag=config.TAG_PANEL4)
    ui.construir_panel4_tarjetas()
    ui.construir_panel4_costos()
    ui.construir_panel4_mejores()
    ui.construir_panel4_ranking()


def reiniciar_caches():
    """Deja la interfaz como recién construida entre las dos pasadas de V1: sin
    esto, el caché de idempotencia de la pasada anterior enmascararía el
    resultado de la siguiente."""
    ui._clave_panel4_pintada = None
    ui._textos_panel4_pintados.clear()
    ui._costos_pintados.clear()
    ui._textos_mejores_pintados.clear()
    ui._ranking_pintado.clear()
    ui._clave_hist_pintada = None
    ui._medida_hist_pintada = None


def pasada_v1(clave_fn) -> bool:
    """Las dos llamadas a sincronizar_panel4 con `clave_fn` como constructor de
    la clave. Devuelve si la tabla acabó visible."""
    original = ui._clave_panel4
    ui._clave_panel4 = clave_fn
    try:
        reiniciar_caches()
        orq.motor.modelos = enjambre_ficticio()
        estados.app.estado = estados.RUNNING
        ui.sincronizar_panel4()
        estados.app.estado = estados.CONVERGED
        ui.sincronizar_panel4()
        return dpg.get_item_configuration("txt_p4r_0")["show"]
    finally:
        ui._clave_panel4 = original


def clave_antigua():
    """La clave de antes de D177: sin el estado global. Es el control negativo."""
    return (orq.firma_enjambre(),
            tuple((m["estado"], len(m["historial"]))
                  for m in orq.motor.modelos))


def main() -> int:
    print(__doc__.strip().splitlines()[1])
    print()

    # ── V1: la clave ────────────────────────────────────────────────────────
    print("V1 — la clave de repintado de Panel 4 (D177)")
    montar_panel4()
    # La firma del enjambre se sustituye por una constante: este arnés no monta
    # un enjambre real, y lo que V1 mira es el campo del ESTADO GLOBAL, no la
    # firma. Una firma constante es además el caso más exigente — si cambiara,
    # dispararía el repintado ella sola y taparía el fallo que se busca.
    orq.firma_enjambre = lambda: ("arnes", 2)

    comprobar("la tabla aparece con la clave de D177",
              pasada_v1(ui._clave_panel4), True)
    comprobar("CONTROL NEGATIVO: con la clave antigua la tabla NO aparece",
              pasada_v1(clave_antigua), False)
    dpg.destroy_context()
    print()

    # ── V2: la sigma ────────────────────────────────────────────────────────
    # Se importa aquí abajo a propósito: visual no necesita el contexto de Dear
    # PyGui, y montarlo antes escondería que es una función pura.
    import visual

    print("V2 — la sigma de estabilidad (D173)")
    serie = [0.2123, 0.1980, 0.1832, 0.1788, 0.1673]
    m5 = {"historial": [{"J_train": j} for j in serie]}
    comprobar("sigma de las últimas 5 épocas del 5x7",
              round(visual.sigma_estabilidad(m5, 5), 4), 0.0157)

    m6 = {"historial": [{"J_train": j} for j in [0.2239] + serie]}
    comprobar("CONTROL NEGATIVO: la misma serie con 0.2239 delante y "
              "ventana de 6",
              round(visual.sigma_estabilidad(m6, 6), 4), 0.0196)
    print()

    if fallos:
        print(f"FALLAN {len(fallos)} de 4: {', '.join(fallos)}")
        return 1
    print("PASAN 4 de 4.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
