"""
app.py — TalleCNN
Orquestación (§4.0). Posee el estado del MOTOR (datasets, loaders, carrete,
enjambre) y ejecuta la secuencia de arranque. estados.py sigue siendo la
única fuente de verdad del estado de UI; app.py la lee pero no la duplica.
Frontera estricta: ui.py llama a app.py, app.py llama a estados.py — nunca
al revés.
"""

import queue
import threading
import time

import config
import datos
import enjambre
import estados


class EstadoMotor:
    """Contenedor del estado del motor: datasets, loaders, carrete y enjambre.
    No duplica campos que ya viven en estados.EstadoApp (dataset, dispositivo,
    epoca, epocas_max, max_modelos) — esos se leen de ahí."""

    def __init__(self):
        self.semilla = config.SEMILLA_DEFECTO
        self.modulo_activo = config.MODULO_DEFECTO

        self.dataset_test = None
        self.loader_train = None
        self.loader_test = None
        self.loader_train_aug = None

        # Normalización del dataset activo, tal como la devuelve
        # datos.obtener_dataset (tuplas de float, una entrada por canal).
        # Necesarias para deshacerla al mostrar imágenes del carrete, que se
        # guardan ya normalizadas (§4.1.b, datos.desnormalizar).
        self.mu = None
        self.sigma = None

        self.imagenes_carrete = None
        self.etiquetas_carrete = None
        self.imagen_activa_idx = 0

        self.modelos = None
        self.modelo_seleccionado = 0
        self.modelo_hover = None

        # Hilo de entrenamiento (D19) y su señal de parada cooperativa.
        self.hilo = None
        self.evento_parada = None


# Instancia única — importar `motor` desde otros módulos.
motor = EstadoMotor()

# Canal hilo → hilo principal (D31). Sin maxsize: son 1–2 eventos por época y
# el render loop la drena entera en cada frame.
cola_eventos = queue.Queue()


def cargar_dataset():
    """Obtiene el dataset activo (estados.app.dataset), guarda su mu/sigma,
    prepara los tres loaders y genera el carrete a partir de
    loader_test.dataset."""
    nombre = estados.app.dataset
    dispositivo = estados.app.dispositivo

    # Doble propósito: notificar la descarga (si falta caché) y calentarla
    # antes de que preparar_loaders la reconstruya, Y capturar mu/sigma —
    # preparar_loaders los recibe pero no los devuelve, y el carrete guarda
    # tensores ya normalizados que §4.1.b necesita deshacer.
    # Los datasets del retorno sí se descartan: los que se usan son los que
    # construye preparar_loaders. Coste conocido y aceptado: obtener_dataset
    # llama a _cargar_torchvision dos veces (datos.py:111 y :121) y se la
    # invoca dos veces por carga (aquí y en datos.py:314), así que son 4
    # construcciones del Dataset por carga — 5 con el módulo Variantes, que
    # añade la del loader aumentado (datos.py:333). ~0.056 s cada una.
    _, _, mu, sigma = datos.obtener_dataset(
        nombre, notificar_descarga=estados.notificar)
    motor.mu = mu
    motor.sigma = sigma

    necesita_aug = motor.modulo_activo == "variantes"
    loader_train, loader_train_aug, loader_test = datos.preparar_loaders(
        nombre, motor.semilla,
        batch_size=config.BATCH_SIZE_DEFECTO,
        necesita_aug=necesita_aug,
        dispositivo=dispositivo,
        n_train=config.N_TRAIN_DEFECTO,
    )
    motor.loader_train = loader_train
    motor.loader_train_aug = loader_train_aug
    motor.loader_test = loader_test
    motor.dataset_test = loader_test.dataset

    n_clases = config.ARQUITECTURA_BASE_POR_DATASET[nombre]["n_clases"]
    # red_base=None: la vía por centroide en espacio de features (§2.3,
    # "✅ parcial" en PROGRESO.md) es trabajo de §4.6; por ahora fallback
    # a centroide en píxeles crudos.
    carrete = datos.generar_carrete(motor.dataset_test, n_clases, red_base=None,
                                    dispositivo=dispositivo)
    # Clonado explícito: generar_carrete devuelve vistas de un stack mayor
    # (datos.py:274, sin .clone()) que mantendrían vivos ~4 MB por clase
    # durante toda la sesión si no se clonan aquí.
    motor.imagenes_carrete = [t.clone() if t is not None else None
                              for t in carrete]
    motor.etiquetas_carrete = list(range(n_clases))
    motor.imagen_activa_idx = 0


def regenerar_enjambre():
    """Genera el enjambre para el módulo y dataset activos y deja los campos
    de selección en su estado inicial. No fija semilla aquí: generar_enjambre
    ya la fija internamente (§4.5)."""
    nombre = estados.app.dataset
    dispositivo = estados.app.dispositivo

    modelos = enjambre.generar_enjambre(
        motor.modulo_activo, nombre, motor.semilla, dispositivo)

    for i, m in enumerate(modelos):
        assert m["id"] == i, (
            f"Invariante D25 violada: modelos[{i}]['id'] == {m['id']!r}, "
            f"se esperaba {i} (id debe ser siempre la posición en modelos[])")

    motor.modelos = modelos
    motor.modelo_seleccionado = 0
    motor.modelo_hover = None


def reiniciar_enjambre():
    """D16 — 'Reiniciar': pone el enjambre a cero (misma semilla,
    historiales y snapshots limpios) y deja la app en IDLE; el usuario
    decide cuándo entrenar. Solo tiene efecto en PAUSED o CONVERGED: la
    guarda se repite aquí para no pagar la regeneración cuando la
    transición va a ser rechazada por estados.reiniciar()."""
    # En PAUSED/CONVERGED el hilo ya debería estar muerto; si sigue vivo es
    # un bug y queremos verlo, no regenerar los modelos bajo sus pies.
    if motor.hilo is not None and motor.hilo.is_alive():
        estados.notificar(estados.MSG_HILO_OCUPADO)
        return
    if not estados.app.en_estado(estados.PAUSED, estados.CONVERGED):
        return
    regenerar_enjambre()
    estados.reiniciar()


# ── Hilo de entrenamiento (§4.0.c — D19, D30, D31) ──────────────────────────

def _bucle_entrenamiento(evento_parada):
    """Cuerpo del hilo de entrenamiento (D19). D31: NO escribe en estados.app
    ni llama a dpg jamás. Lee estados.app una sola vez antes del bucle para
    copiar a locales; a partir de ahí solo escribe en motor.modelos y publica
    en cola_eventos. Toda transición de estado y todo dpg ocurren en
    procesar_eventos(), en el hilo principal."""
    epoca = estados.app.epoca
    epocas_max = estados.app.epocas_max      # copia local: cambiarlo a medio
    dispositivo = estados.app.dispositivo    # entrenamiento no tiene efecto

    try:
        while not evento_parada.is_set():
            # Comprobación AL INICIO, no al final: un enjambre ya terminal
            # (p.ej. 'Continuar' tras una carrera fin/parada) no debe
            # incrementar epoca sin que ningún historial crezca — eso rompe
            # el invariante epoca == len(historial) por la otra punta.
            if enjambre.enjambre_terminado(motor.modelos):
                cola_eventos.put(("terminado",))
                break

            previo = _capturar_estado_modelos()

            enjambre.avanzar_enjambre(
                motor.modelos, motor.loader_train, motor.loader_test,
                motor.loader_train_aug, dispositivo, epocas_max,
                evento_parada=evento_parada)

            if evento_parada.is_set():
                _revertir_epoca_abortada(previo)
                break

            epoca += 1
            cola_eventos.put(("epoca_fin", epoca))
    except Exception as e:
        # Sin esto, un fallo (p.ej. MemoryError en CPU, que el except
        # RuntimeError de avanzar_enjambre no atrapa — ver nota ⚠️ de
        # PROGRESO) mata el hilo daemon y deja la app en RUNNING para
        # siempre, con el traceback perdido en consola.
        import traceback
        traceback.print_exc()
        cola_eventos.put(("error", repr(e)))


def _capturar_estado_modelos():
    """Foto de los campos que avanzar_enjambre muta en una época (D30). No
    basta len(historial): los criterios de §3.4 escriben también
    contador_conv, estado, motivo y epoca_final."""
    return [{"n": len(m["historial"]), "contador_conv": m["contador_conv"],
             "estado": m["estado"], "motivo": m["motivo"],
             "epoca_final": m["epoca_final"]} for m in motor.modelos]


def _revertir_epoca_abortada(previo):
    """D30 — restaura el invariante 'todos los modelos llevan el mismo número
    de épocas completadas'. avanzar_enjambre entrena en serie: al parar a
    media época unos ya la completaron y otros no. Se descartan historial y
    snapshots de esas épocas y se restauran los otros cuatro campos — un
    modelo que cruzó a terminal en la época abortada quedaría muerto por una
    época inexistente, y contador_conv inflado adelantaría la convergencia.

    Coste aceptado: se tira una medición ya calculada y los pesos quedan un
    paso adelantados respecto al historial, misma clase de coste que D19. A
    cambio se conserva la comparación controlada de §5.2/D23."""
    descartadas_por_modelo = []
    for modelo_dict, p in zip(motor.modelos, previo):
        descartadas = [h["epoca"] for h in modelo_dict["historial"][p["n"]:]]
        del modelo_dict["historial"][p["n"]:]
        # snapshots es un dict indexado por época 1-indexed (enjambre.py:340)
        snapshots_borrados = [k for k in modelo_dict["snapshots"] if k > p["n"]]
        for e in snapshots_borrados:
            del modelo_dict["snapshots"][e]
        modelo_dict["contador_conv"] = p["contador_conv"]
        modelo_dict["estado"]        = p["estado"]
        modelo_dict["motivo"]        = p["motivo"]
        modelo_dict["epoca_final"]   = p["epoca_final"]
        descartadas_por_modelo.append((modelo_dict["id"], descartadas,
                                       snapshots_borrados))

    # Instrumentación en producción (§4.0.c.1): barata y hace observable el
    # invariante de D30 en vivo, no solo inferible por longitudes iguales —
    # una parada que no revierte nada también da longitudes iguales.
    print(f"[D30] descartadas={[d for _, d, _ in descartadas_por_modelo]} "
          f"snapshots={[s for _, _, s in descartadas_por_modelo]}")


def arrancar_hilo() -> bool:
    """Lanza el hilo de entrenamiento. Guarda dura: nunca dos hilos vivos —
    escribirían motor.modelos a la vez."""
    if motor.hilo is not None and motor.hilo.is_alive():
        estados.notificar(estados.MSG_HILO_OCUPADO)
        return False
    motor.evento_parada = threading.Event()
    motor.hilo = threading.Thread(target=_bucle_entrenamiento,
                                  args=(motor.evento_parada,), daemon=True)
    motor.hilo.start()
    return True


def detener_hilo() -> bool:
    """Pide la parada y espera al hilo. Cronometra el join para verificar los
    ~112 ms de D19. Deja motor.hilo en None solo si el hilo murió de verdad:
    un hilo vivo tras el timeout sigue escribiendo motor.modelos y perderlo
    de vista sería peor que reportarlo."""
    if motor.hilo is None or not motor.hilo.is_alive():
        motor.hilo = None
        return True

    t0 = time.perf_counter()
    motor.evento_parada.set()
    motor.hilo.join(timeout=config.TIMEOUT_JOIN_HILO_S)
    dt = time.perf_counter() - t0

    if motor.hilo.is_alive():
        print(f"[hilo] ADVERTENCIA: sigue vivo tras {dt:.3f} s "
              f"(timeout={config.TIMEOUT_JOIN_HILO_S} s)")
        return False

    print(f"[hilo] parada en {dt * 1000:.0f} ms")
    motor.hilo = None
    return True


# Los retornos de arrancar_hilo/detener_hilo NO se ignoran: quedar en RUNNING
# sin hilo, o en PAUSED con un hilo vivo escribiendo motor.modelos, son los dos
# estados que estas guardas existen para impedir.

def iniciar():
    """IDLE → RUNNING. Transición primero, sin esperar al arranque del hilo:
    la etiqueta del botón la repinta ui.sincronizar_controles() en el frame
    siguiente (~16 ms), no esta llamada (D44)."""
    estados.iniciar_entrenamiento()
    if not arrancar_hilo():
        estados.detener()          # revertir: nada de RUNNING vacío


def continuar():
    """PAUSED → RUNNING."""
    estados.continuar()
    if not arrancar_hilo():
        estados.detener()


def detener():
    """RUNNING → PAUSED. Parada primero: no queremos quedar en PAUSED con el
    hilo todavía corriendo."""
    if not detener_hilo():
        estados.notificar(estados.MSG_HILO_OCUPADO)
        return                     # sigue en RUNNING: refleja la realidad
    procesar_eventos()             # drena un ('terminado',) pendiente
    estados.detener()              # mientras seguimos en RUNNING


def procesar_eventos():
    """Drena cola_eventos en el hilo principal. Único sitio donde el
    entrenamiento toca estados.app o dispara transiciones (D31)."""
    while True:
        try:
            evento = cola_eventos.get_nowait()
        except queue.Empty:
            break

        if evento[0] == "epoca_fin":
            estados.app.epoca = evento[1]
            _imprimir_epoca(evento[1])
        elif evento[0] == "terminado":
            msg = _motivo_terminacion()
            if msg is not None:
                estados.notificar(msg)
            estados.converger()
        elif evento[0] == "error":
            estados.notificar(estados.MSG_ERROR_HILO)
            estados.detener()


def _imprimir_epoca(epoca: int):
    """Métricas por modelo leídas del historial del propio modelo — fuente
    correcta por el corolario de D25: el retorno de avanzar_enjambre salta los
    inactivos y no está alineado ni por índice ni por longitud.

    Se indexa por número de época (historial[epoca-1]), no por historial[-1]:
    si se drena más de un evento 'epoca_fin' de golpe, historial[-1] ya es la
    última época entrenada y las tres cabeceras saldrían con los mismos
    números. Un modelo muerto antes de esta época tiene el historial más corto
    y cae al último registro que sí tiene, marcado con †."""
    print(f"── época {epoca} " + "─" * 46)
    for m in motor.modelos:
        if not m["historial"]:
            print(f"  [{m['id']}] {m['etiqueta']:<14} sin épocas          "
                  f"          estado={m['estado']}")
            continue
        if len(m["historial"]) >= epoca:
            h, marca = m["historial"][epoca - 1], " "
        else:
            h, marca = m["historial"][-1], "†"
        print(f"  [{m['id']}] {m['etiqueta']:<14}{marca}"
              f"J_train={h['J_train']:.4f}  J_test={h['J_test']:.4f}  "
              f"acc={h['accuracy_test']:.4f}  {h['tiempo_epoca_s']:5.1f}s  "
              f"estado={m['estado']}")


def _motivo_terminacion():
    """Deriva el motivo del fin leyendo el estado de los modelos. Devuelve None
    cuando algún modelo convergió de verdad: eso no necesita aviso."""
    est = [m["estado"] for m in motor.modelos]
    if all(e == "divergente" for e in est):
        return estados.MSG_TODOS_DIVERGIERON
    if any(e == "no_convergido" for e in est):
        return estados.MSG_EPOCAS_MAX
    return None


def cerrar():
    """Llamada desde el exit callback de main.py: pide la parada y espera, para
    que el proceso no muera con el hilo a media época."""
    if motor.evento_parada is not None:
        motor.evento_parada.set()
    if motor.hilo is not None and motor.hilo.is_alive():
        motor.hilo.join(timeout=config.TIMEOUT_JOIN_HILO_S)


def arrancar():
    """Punto de entrada único de arranque del motor: carga el dataset y
    genera el enjambre. La llama main.py tras show_viewport()."""
    cargar_dataset()
    regenerar_enjambre()


if __name__ == "__main__":
    arrancar()

    print("── Motor arrancado ─────────────────────────────────────────")
    print(f"Dispositivo: {estados.app.dispositivo}  "
          f"(cap. enjambre: {estados.app.max_modelos})")
    n_train_efectivo = len(motor.loader_train.dataset)
    n_test_efectivo = len(motor.loader_test.dataset)
    print(f"Dataset: {estados.app.dataset}  "
          f"train={n_train_efectivo}  test={n_test_efectivo}")
    print(f"Carrete: {len(motor.imagenes_carrete)} imágenes  "
          f"forma primer tensor: {tuple(motor.imagenes_carrete[0].shape)}")
    print(f"Enjambre ({motor.modulo_activo}): {len(motor.modelos)} modelos")
    for m in motor.modelos:
        print(f"  id={m['id']:>2}  {m['etiqueta']:<12}  "
              f"n_params={m['n_params']:>7}  color={m['color']}")
