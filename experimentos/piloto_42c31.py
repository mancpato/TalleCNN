"""
piloto_42c31.py — TalleCNN

Piloto del cableado del hilo visual (§4.2.c.3.1). Ejecuta la aplicación REAL
—main.main() entero, con su render loop— y le inyecta las pulsaciones, para
dejar evidencia re-ejecutable de que el canal visual funciona de punta a punta.
Sin esto la única prueba del cableado sería una sesión de consola perdida, y
§4.3 va a volver a tocar app.py y main.py.

Invocación exacta:

    PYTHONPATH=. python experimentos/piloto_42c31.py       # las dos secuencias
    PYTHONPATH=. python experimentos/piloto_42c31.py 1     # solo la primera
    PYTHONPATH=. python experimentos/piloto_42c31.py 2     # solo la segunda

Sin argumento lanza cada secuencia en un PROCESO NUEVO, y no por comodidad: la
guarda de D60(1) prohíbe un segundo app.arrancar() en el mismo proceso —D49
fija arranque ÚNICO del hilo visual por sesión— así que dos secuencias
seguidas en memoria chocarían con el invariante que esta subtarea existe para
proteger.

⚠ NECESITA DISPLAY, igual que verificar_ui_sync.py: el sujeto es la aplicación
con su ventana, no una simulación del loop.

⚠ LIMITACIÓN DECLARADA. Las pulsaciones se inyectan envolviendo
dpg.render_dearpygui_frame, de modo que el piloto corre una vez por vuelta del
render loop real, en el hilo principal, justo antes del render — el hueco
inmediatamente anterior al punto donde DPG entrega un clic de ratón. Invoca
ui.cb_boton_principal y ui.cb_boton_reiniciar tal cual, y esos callbacks no
hacen más que llamar a app.iniciar(), app.detener() y app.reiniciar_enjambre(),
así que la ruta ejercitada es la misma que la de un clic. Lo que NO se prueba
aquí es el DESPACHO DEL RATÓN por parte de DPG: si algún día falla el botón y
no la lógica, este piloto seguirá en verde.

    Por qué NO se usan frame callbacks, que sería lo natural: se probó y es
    FRÁGIL. dpg.set_frame_callback dispara una sola vez, así que hay que
    re-registrarse para el frame siguiente en cada invocación, y DPG salta
    números de frame bajo carga — se midió el contador del piloto en 480
    mientras el de DPG iba por 489. Una cadena que se registra para "el
    siguiente" se rompe cuando ese siguiente no llega, y se rompe EN SILENCIO:
    en una corrida real el piloto dejó de actuar tras pulsar Entrenar y la
    aplicación siguió entrenando hasta converger sin una sola excepción. De ahí
    también el LATIDO de más abajo: el fallo no puede volver a ser mudo.

LAS DOS SECUENCIAS CUBREN COSAS DISTINTAS, y la segunda existe justamente
porque la primera deja un hueco:

  Secuencia 1 — recorrido del estudiante: arrancar y no tocar nada, Entrenar,
    Detener, Reiniciar, cerrar. Verifica D54 (se publica en época 0 sin que
    haya ocurrido ninguna época), una línea por época sin huecos, y que
    Reiniciar devuelve el panel a la época 0 — que es invalidación por TOKEN,
    porque la época sola no distingue el 0 de partida del 0 de después.

  Secuencia 2 — cierre EN CALIENTE: arrancar, Entrenar y cerrar la ventana con
    el entrenamiento EN MARCHA. La secuencia 1 no ejercita D55: al llegar a
    (e) el hilo de entrenamiento ya murió en Detener y motor.hilo es None, así
    que cerrar() se salta el join y su "entrenamiento 0 ms" está VACÍO, no es
    rápido. Solo aquí se ejercitan las dos señales en paralelo, el reparto del
    presupuesto y el terreno de I12 (desmontaje de los workers del DataLoader).

No cablea veredictos. Imprime lo observado —los tres tiempos del cierre, los
contadores del canal visual y los fps durante el entrenamiento— y la lectura
la hace quien mira el informe.
"""

import subprocess
import sys
import time

import dearpygui.dearpygui as dpg

import app
import estados
import ui
import main


# Épocas que se dejan correr antes de actuar, por secuencia.
EPOCAS_S1 = 4
EPOCAS_S2 = 2

ESPERA_ARRANQUE_S = 5.0      # (a): arrancado y sin tocar nada
ESPERA_TRAS_DETENER_S = 2.5
ESPERA_TRAS_REINICIAR_S = 3.5
TIMEOUT_EPOCAS_S = 420.0     # tope por si el entrenamiento se atasca
TOPE_TOTAL_S = 600.0         # tope de pared: el piloto nunca cuelga la sesión
LATIDO_CADA = 600            # frames entre latidos (~10 s a 60 fps)

T0 = time.perf_counter()
_fase = 0
_t = 0.0
_frames = 0
_frames_entrenando = 0


def marca(txt):
    """Separador legible en una consola que también escupe el entrenamiento."""
    print(f"\n>>>>> {txt}   [t={time.perf_counter() - T0:6.1f}s  "
          f"estado={estados.app.estado}  epoca={estados.app.epoca}]\n",
          flush=True)


def _instalar(piloto):
    """Envuelve dpg.render_dearpygui_frame para que el piloto corra una vez por
    vuelta del render loop. main.py llama a la función por su nombre de módulo,
    así que sustituirla aquí basta y no hay que duplicar el loop.

    Frente a la cadena de frame callbacks esto no puede romperse: no hay
    registro que perder, y si el loop gira el piloto corre."""
    real = dpg.render_dearpygui_frame

    def render_con_piloto():
        if _fase >= 0:
            piloto()
        real()

    dpg.render_dearpygui_frame = render_con_piloto


def _latido():
    """Un fallo del piloto no puede ser mudo: la primera versión se quedó
    parada tras Entrenar y la aplicación siguió entrenando 15 épocas más sin
    que nada lo dijera."""
    if _frames % LATIDO_CADA == 0:
        print(f"    [latido] frame={_frames}  fase={_fase}  "
              f"epoca={estados.app.epoca}", flush=True)


def _tope_de_pared(ahora):
    """Tope duro. Un piloto versionado que puede colgar una sesión indefinida
    es peor que no tenerlo: aquí se cierra solo y lo dice."""
    if ahora - T0 > TOPE_TOTAL_S:
        marca(f"TOPE DE PARED ({TOPE_TOTAL_S:.0f} s) — se cierra la ventana "
              f"sin completar la secuencia")
        dpg.stop_dearpygui()
        return True
    return False


def _hilo_vivo():
    return app.motor.hilo is not None and app.motor.hilo.is_alive()


# ── Secuencia 1 ─────────────────────────────────────────────────────────────

def piloto_1():
    global _fase, _t, _frames, _frames_entrenando
    _frames += 1
    ahora = time.perf_counter()
    _latido()
    if _tope_de_pared(ahora):
        _fase = -1
        return

    if _fase == 0 and ahora - _t > ESPERA_ARRANQUE_S:
        marca("(b) PULSAR «Entrenar»")
        _t, _fase = ahora, 1
        ui.cb_boton_principal(None, None)
    elif _fase == 1:
        _frames_entrenando += 1
        if (estados.app.epoca >= EPOCAS_S1
                or ahora - _t > TIMEOUT_EPOCAS_S):
            fps = _frames_entrenando / (ahora - _t)
            marca(f"(c) PULSAR «Detener»   [UI durante el entrenamiento: "
                  f"{_frames_entrenando} frames en {ahora - _t:.1f}s = "
                  f"{fps:.1f} fps]")
            _t, _fase = ahora, 2
            ui.cb_boton_principal(None, None)
    elif _fase == 2 and ahora - _t > ESPERA_TRAS_DETENER_S:
        marca("(d) PULSAR «Reiniciar»")
        _t, _fase = ahora, 3
        ui.cb_boton_reiniciar(None, None)
    elif _fase == 3 and ahora - _t > ESPERA_TRAS_REINICIAR_S:
        marca(f"(e) CERRAR LA VENTANA   [hilo de entrenamiento vivo: "
              f"{_hilo_vivo()}]")
        _fase = -1
        dpg.stop_dearpygui()


# ── Secuencia 2 ─────────────────────────────────────────────────────────────

def piloto_2():
    global _fase, _t, _frames, _frames_entrenando
    _frames += 1
    ahora = time.perf_counter()
    _latido()
    if _tope_de_pared(ahora):
        _fase = -1
        return

    if _fase == 0 and ahora - _t > ESPERA_ARRANQUE_S:
        marca("(b) PULSAR «Entrenar»")
        _t, _fase = ahora, 1
        ui.cb_boton_principal(None, None)
    elif _fase == 1:
        _frames_entrenando += 1
        if (estados.app.epoca >= EPOCAS_S2
                or ahora - _t > TIMEOUT_EPOCAS_S):
            # NO se pulsa Detener. Se cierra con el hilo dentro de la época
            # siguiente, que es la única forma de que cerrar() llegue al join
            # con un hilo vivo y D55 tenga algo que repartir.
            marca(f"(c) CERRAR LA VENTANA CON EL ENTRENAMIENTO EN MARCHA   "
                  f"[hilo de entrenamiento vivo: {_hilo_vivo()}]")
            _fase = -1
            dpg.stop_dearpygui()


# ── Enganche y despacho ─────────────────────────────────────────────────────

def _con_piloto(piloto, etiqueta_a):
    """Envuelve app.arrancar para colgar el piloto en cuanto el motor esté en
    pie. main.main() llama a app.arrancar() por su nombre de módulo, así que
    sustituirlo aquí basta y no hace falta duplicar el render loop."""
    real = app.arrancar

    def envuelto():
        global _t
        real()
        _t = time.perf_counter()
        marca(etiqueta_a)
        _instalar(piloto)

    app.arrancar = envuelto


def correr(n):
    cab = {1: "SECUENCIA 1 — recorrido del estudiante "
              "(Entrenar, Detener, Reiniciar, cerrar)",
           2: "SECUENCIA 2 — cierre EN CALIENTE "
              "(cerrar con el entrenamiento en marcha)"}[n]
    print("=" * 78, flush=True)
    print(f"PILOTO §4.2.c.3.1 · {cab}", flush=True)
    print("=" * 78, flush=True)
    if n == 1:
        _con_piloto(piloto_1, f"(a) ARRANCADO — no se pulsa nada durante "
                              f"{ESPERA_ARRANQUE_S:.0f} s")
    else:
        _con_piloto(piloto_2, f"(a) ARRANCADO — no se pulsa nada durante "
                              f"{ESPERA_ARRANQUE_S:.0f} s")
    main.main()
    print(f"\n[piloto] fin de la secuencia {n}. frames={_frames}  "
          f"t={time.perf_counter() - T0:.1f}s", flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        correr(int(sys.argv[1]))
    else:
        # Un proceso por secuencia: ver la nota de D60(1) en el docstring.
        for n in ("1", "2"):
            print(flush=True)
            subprocess.run([sys.executable, "-u", __file__, n], check=False)
