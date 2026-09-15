"""
visualizador.py — TalleCNN
Produce el paquete visual de UNA época completa del enjambre (§7.2, §7.3) a
partir de una petición autocontenida: reconstruye un clon de cada modelo desde
su snapshot (D20), le calcula el Grad-CAM y, solo al modelo seleccionado,
además los feature maps. No sabe nada de hilos, colas, descarte de peticiones
y no lee estado global. Desde §4.2.c.1 vive además, al final del archivo, el
hilo que consume esas peticiones y su canal de dos colas; la función de
cálculo sigue siendo pura y sin saber que hay un hilo llamándola.

D41, modelo PUSH: este archivo NO importa `app`. Quien llama ensambla la
petición con todo lo que hace falta dentro (arquitectura, referencia al
state_dict del snapshot, imagen, clase objetivo, id de modelo, época) y la
publica. Eso elimina por construcción el ciclo de imports app ↔ visualizador
y la carrera entre _purgar_snapshots_posteriores (hilo de entrenamiento) y una
iteración del hilo visual sobre ese mismo dict.

Frontera de capas: importa SOLO torch, typing, gradcam, modelo.TalleCNN y
—desde §4.2.c.1— queue, threading y time, las tres de la biblioteca estándar
y sin dependencia ninguna del resto del programa (time entra solo para que
detener_hilo_visual pueda informar del tiempo REAL que esperó, no del que se
le pidió esperar; numpy cabría dentro de la frontera, pero hoy no hace falta:
los arrays los produce gradcam.py y aquí solo se transportan) — nunca config,
app, estados, ui, dearpygui, enjambre ni datos. Si un dato de esos módulos
hiciera falta aquí, viene dentro de la petición; no se importa el módulo.
Propiedad auditable por grep de imports, igual que la autocontención de
gradcam.py.
"""

import queue
import threading
import time
from typing import NamedTuple, Optional

import torch
import torch.nn as nn

import gradcam
from modelo import TalleCNN


# D41(a): el clon se reconstruye SIEMPRE en CPU, sea cual sea el dispositivo de
# entrenamiento. Los snapshots ya se guardan como clones en CPU, así que no hay
# transferencia que ahorrar; V6 (§4.1.a) midió estas redes más LENTAS en CUDA
# que en CPU para una sola imagen (1.665 ms contra 0.945 ms, dominadas por el
# arranque del núcleo), y dejar el hilo visual fuera de la tarjeta la deja
# entera para entrenar. Candidata a config.py cuando alguien necesite tocarla
# desde la UI, igual que EPS_NORM y TOL_DEGENERADA en gradcam.py.
DISPOSITIVO_VISUAL = "cpu"


class EntradaModelo(NamedTuple):
    """
    Un modelo del enjambre, reducido a lo único que el hilo visual necesita
    para reconstruirlo. Deliberadamente NO lleva la red viva: D20 obliga a
    trabajar sobre un clon, y no llevarla hace imposible tocarla por descuido.

    state_dict es una REFERENCIA al snapshot, no una copia: los state_dict de
    snapshot son clones en CPU creados una vez y nunca mutados (D41), así que
    compartir la referencia es seguro y evita copiar el enjambre entero en
    cada época. V6 del arnés defiende esa afirmación.
    """
    id: int                  # id del modelo (== índice en modelos[], D25)
    arquitectura: dict       # modelo_dict["arquitectura"]
    state_dict: dict         # referencia a modelo_dict["snapshots"][epoca]


class ClaveVisual(NamedTuple):
    """D76 — identifica QUÉ estado describe una petición, y viaja con ella de
    ida y de vuelta por las dos colas.

    Tipo con nombre y no tupla desnuda a propósito. Una tupla anónima que
    cruza un hilo no documenta qué lleva ni en qué orden: quien añada un
    cuarto campo dentro de seis meses necesita ver el contrato, no deducirlo
    del sitio donde se desempaqueta. Y ese fue exactamente el fallo que D76
    existe para no repetir — ver el comentario de app.procesar_paquetes.

    Vive aquí y no en app.py porque LOS DOS LADOS tienen que verlo, y la
    dirección de dependencia es app → visualizador, nunca al revés (D41).

    EL HILO VISUAL LA TRANSPORTA SIN INTERPRETARLA. Es lo que D47(d) ya decía
    del token cuando la clave era un entero suelto: el hilo la desempaqueta,
    la reenvía con el paquete y, como mucho, la imprime en un aviso. No
    compara sus campos, no los ordena y no decide nada con ellos. Quien decide
    qué significa es el hilo principal, que es el único que conoce el
    enjambre.

    D108 — EL PRECIO DEL CUARTO CAMPO, en dos casos que no fallan igual.
    OLVIDARLO en uno de los dos sitios de construcción de app.py lanza
    TypeError, porque el campo no tiene valor por defecto; y no debe tenerlo,
    porque con uno el olvido volvería a ser mudo. Lo que SIGUE siendo
    silencioso es que los dos sitios lo pasen leído de fuentes distintas, o en
    momentos distintos del fotograma: las dos claves nunca coinciden, ningún
    paquete se aplica y las celdas se congelan sin excepción y sin nada en
    consola.
    """
    token: int               # vigencia visual (D50): se incrementa al
                             # reiniciar o al regenerar el enjambre
    epoca: int               # época del enjambre que describe la petición
    modelo_seleccionado: int # D75: sin este campo, un cambio de selección no
                             # mueve la clave y en reposo no se pediría nada
    imagen_idx: int          # D108, como D75: sin él, cambiar de imagen del
                             # carrete no mueve la clave ni pide paquete nuevo


class PeticionVisual(NamedTuple):
    """
    Descripción autocontenida de "el estado que hay que mostrar ahora" (D41).
    La unidad de trabajo es el ENJAMBRE COMPLETO, no el modelo suelto: publicar
    celda a celda dejaría durante unos milisegundos unas celdas en la época
    nueva y otras en la vieja, que es la comparación descontrolada que D23 y
    §5.2 existen para impedir.

    La imagen va NORMALIZADA, tal como vive en el carrete: el Grad-CAM opera
    sobre la entrada de la red, no sobre píxeles crudos. Deshacer la
    normalización para pintar el fondo de la celda es asunto del consumidor
    (§4.3, datos.desnormalizar), no de este archivo — que no importa datos.

    clase_objetivo es la etiqueta VERDADERA de la imagen (D35), una sola para
    todo el enjambre, no el argmax de cada modelo: si cada celda explicara su
    propia predicción, las celdas dejarían de ser comparables entre sí, que es
    justo para lo que sirve el panel.
    """
    epoca: int
    imagen: torch.Tensor     # (C,H,W) NORMALIZADA, tal como vive en el carrete
    imagen_idx: int          # índice en el carrete, para que el consumidor
                             # sepa a qué imagen corresponde el paquete
    clase_objetivo: int      # etiqueta verdadera de la imagen (D35), NO el
                             # argmax por modelo
    modelo_seleccionado: int # id del modelo cuyos feature maps se calculan
    modelos: tuple           # tupla de EntradaModelo


class ResultadoModelo(NamedTuple):
    """
    Lo calculado para UNA celda del enjambre.

    Se anida el ResultadoGradCAM de gradcam.py entero en vez de copiar sus
    cuatro campos aquí, para no duplicar el contrato de esa función en dos
    sitios: si gradcam.py añade un campo, este archivo no hay que tocarlo.

    cam y feature_maps son None cuando la celda falló, y entonces error trae el
    mensaje (D42): una celda rota deja su hueco vacío con aviso y el resto del
    enjambre se sigue dibujando. feature_maps también es None, sin que haya
    fallo ninguno, en todos los modelos salvo el seleccionado — para
    distinguir los dos casos está error.
    """
    id: int
    cam: Optional[gradcam.ResultadoGradCAM]  # None si la celda falló
    feature_maps: Optional[list]  # None salvo en el modelo seleccionado
    error: Optional[str]          # mensaje si la celda falló (D42), si no None


class PaqueteVisual(NamedTuple):
    """
    Todo lo que la interfaz necesita para repintar Panel 1 de una vez.

    Repite epoca, imagen_idx, clase_objetivo y modelo_seleccionado de la
    petición para que el paquete sea interpretable por sí solo: cuando §4.2.c
    lo saque de la cola, la petición que lo originó puede haber sido ya
    descartada, y el consumidor tiene que poder saber de qué época y de qué
    imagen es lo que está a punto de dibujar sin consultar estado global.
    """
    epoca: int
    imagen_idx: int
    clase_objetivo: int
    modelo_seleccionado: int
    resultados: tuple        # tupla de ResultadoModelo, MISMO orden que
                             # peticion.modelos


def reconstruir_desde_snapshot(arquitectura: dict,
                               state_dict: dict) -> nn.Module:
    """
    Construye un clon nuevo de TalleCNN y le carga el state_dict del snapshot,
    en .eval(). D20: el hilo visual NUNCA toca la red viva del modelo que se
    está entrenando — la reconstruye desde una copia y trabaja sobre esa.

    Nunca llama .to(...): TalleCNN nace en CPU y el clon se queda ahí, aunque
    el enjambre esté entrenando en CUDA (D41(a), DISPOSITIVO_VISUAL). El
    state_dict del snapshot ya está en CPU, así que no hay transferencia. Esa
    invariante se COMPRUEBA aquí abajo, no solo se declara: cumplirla por
    ausencia de una llamada es frágil ante un refactor futuro.

    strict=True es explícito aunque sea el default de load_state_dict: es la
    guarda que detecta que alguien emparejó un snapshot con la arquitectura
    equivocada, y dejarla implícita invitaría a que un refactor futuro la
    aflojara sin darse cuenta de lo que protege.
    """
    red = TalleCNN(arquitectura)
    red.load_state_dict(state_dict, strict=True)
    red.eval()

    # DISPOSITIVO_VISUAL portante, no decorativa: verifica que el clon vive de
    # verdad donde D41(a) dice. Sin esto, un .to(dispositivo) añadido más
    # adelante "por rendimiento" pasaría inadvertido y la constante quedaría
    # mintiendo. Cae dentro de la captura por modelo (D42), así que sería una
    # celda vacía con aviso, no una caída de la aplicación.
    dispositivo_clon = next(red.parameters()).device.type
    if dispositivo_clon != DISPOSITIVO_VISUAL:
        raise RuntimeError(
            f"reconstruir_desde_snapshot: el clon quedó en "
            f"{dispositivo_clon!r}, pero D41(a) fija DISPOSITIVO_VISUAL="
            f"{DISPOSITIVO_VISUAL!r}. El clon se reconstruye SIEMPRE en CPU, "
            f"aunque el enjambre entrene en CUDA."
        )

    # D42: comprobación de coherencia de D26, en producción y como excepción
    # explícita — no assert, que desaparece con python -O. Este es el único
    # punto del programa con la arquitectura DECLARADA y la red CONSTRUIDA a
    # la vez: gradcam.py no puede hacerla (no recibe la arquitectura, rompería
    # su frontera) y TalleCNN no guarda self.arquitectura.
    convs = gradcam.localizar_convs(red)
    n_declarados = len(arquitectura["filtros"])
    if len(convs) != n_declarados:
        raise RuntimeError(
            f"reconstruir_desde_snapshot: incoherencia D26/D42 — la red "
            f"construida tiene {len(convs)} capas nn.Conv2d en el encoder "
            f"pero la arquitectura declara {n_declarados} bloques en "
            f"arquitectura['filtros']. El número de bloques Conv va de 1 a 3 "
            f"(D26) y ambos números tienen que coincidir."
        )

    return red


def calcular_paquete(peticion: PeticionVisual) -> PaqueteVisual:
    """
    Calcula el paquete visual de una época completa. Función PURA respecto del
    estado del programa: solo lee lo que trae la petición y devuelve el
    resultado — no escribe en modelo_dict, ni en estados.app, ni en ninguna
    cola. Publicar el paquete es trabajo de §4.2.c.

    Asimetría deliberada (spec §13.2): Grad-CAM para TODOS los modelos, feature
    maps SOLO para el seleccionado. La galería de §7.3 muestra un modelo a la
    vez, así que calcular los mapas de los demás sería trabajo tirado en cada
    época.

    Captura POR MODELO (D42): el trabajo de cada entrada va dentro de su propio
    try/except, y una celda que falla queda con cam=None y error poblado
    mientras el bucle continúa. Tumbar la aplicación entera por una celda es
    desproporcionado en una herramienta de aula; silenciar el fallo sería peor,
    de ahí el aviso en consola y el campo error.

    No instrumenta tiempos: medir es trabajo del arnés
    (experimentos/verificar_visualizador.py, V5).
    """
    ids = [entrada.id for entrada in peticion.modelos]
    if peticion.modelo_seleccionado not in ids:
        # Única cosa que aborta el paquete entero, y a propósito: esto no es
        # una celda rota, es que quien ensambló la petición se equivocó.
        # Silenciarlo dejaría al usuario sin galería y sin explicación.
        raise RuntimeError(
            f"calcular_paquete: modelo_seleccionado="
            f"{peticion.modelo_seleccionado} no está entre los modelos de la "
            f"petición (ids={ids}). La petición está mal ensamblada por el "
            f"llamador (§4.2.c)."
        )

    resultados = []
    for entrada in peticion.modelos:
        try:
            red = reconstruir_desde_snapshot(entrada.arquitectura,
                                             entrada.state_dict)
            cam = gradcam.calcular_grad_cam(
                red, peticion.imagen,
                clase_objetivo=peticion.clase_objetivo)

            fmaps = None
            if entrada.id == peticion.modelo_seleccionado:
                fmaps = gradcam.extraer_feature_maps(red, peticion.imagen)

            resultados.append(ResultadoModelo(id=entrada.id, cam=cam,
                                              feature_maps=fmaps, error=None))
        except Exception as e:
            print(f"[visual] modelo {entrada.id}: celda vacía por error "
                  f"— {e!r}")
            resultados.append(
                ResultadoModelo(id=entrada.id, cam=None,
                                feature_maps=None, error=repr(e)))

    return PaqueteVisual(
        epoca=peticion.epoca,
        imagen_idx=peticion.imagen_idx,
        clase_objetivo=peticion.clase_objetivo,
        modelo_seleccionado=peticion.modelo_seleccionado,
        resultados=tuple(resultados),
    )


# ── Hilo visual y su canal (§4.2.c.1) ────────────────────────────────────────
#
# Todo lo de aquí abajo es maquinaria de concurrencia: ni una línea de cálculo.
# El cálculo es calcular_paquete, que sigue siendo puro y no sabe que hay un
# hilo llamándolo — por eso el arnés puede sustituirlo por un doble y medir el
# comportamiento del hilo aislado del coste de las redes.

# Ninguna de las dos colas tiene límite, y es deliberado: una cola acotada
# bloquearía al publicador cuando se llenara, y el publicador es el hilo de
# entrenamiento (D41, modelo PUSH). El entrenamiento no puede quedarse
# esperando a que el visualizador se ponga al día. El crecimiento lo controla
# el DRENAJE del consumidor, no una capacidad máxima: por muchas peticiones
# que se acumulen, el hilo se queda con la última y tira el resto en una sola
# pasada.
cola_peticiones = queue.Queue()   # (ClaveVisual, PeticionVisual)
cola_paquetes = queue.Queue()     # (ClaveVisual, PaqueteVisual)

# Señal de parada. NO basta por sí sola: un hilo bloqueado en get() sin
# timeout no despierta porque alguien ponga un Event, y ponerle timeout al
# get() para poder mirar el Event sería un sondeo periódico despertando a un
# hilo que casi siempre no tiene nada que hacer. Por eso la parada es doble —
# Event más píldora envenenada — y el Event sirve para lo que un put() no
# puede: cortar entre el drenaje y el cálculo, cuando el hilo ya tiene trabajo
# en la mano y todavía no lo ha empezado.
evento_parada_visual = threading.Event()

# Handle del hilo a nivel de módulo. None antes del primer arranque; tras una
# parada queda el objeto muerto, que sigue siendo informativo (is_alive() da
# False) y permite comprobar desde fuera que la parada ocurrió de verdad.
hilo_visual = None

# Peticiones tiradas sin procesar desde el último arranque. Se lee con
# descartadas(); es un contador de diagnóstico, no estado de la aplicación.
# Solo lo escribe el propio hilo, en un único punto, así que no necesita
# candado: en CPython el += sobre un int desde un solo escritor no puede
# perder incrementos.
_descartadas = 0


def descartadas() -> int:
    """
    Cuántas peticiones se tiraron sin procesar desde el último arranque del
    hilo. Sirve para leer la salud del canal: un número que sube despacio es
    lo normal (el enjambre produce épocas más rápido de lo que se dibujan),
    uno que sube en avalancha dice que el visualizador va muy por detrás.
    """
    return _descartadas


def _bucle_visual() -> None:
    """
    Bucle del hilo visual. Espera una petición, DRENA la cola quedándose con
    la más reciente, calcula y publica.

    La regla de descarte vive AQUÍ, en el consumidor, y en ningún otro sitio.
    Los publicadores solo hacen put(): si cada uno decidiera por su cuenta si
    su petición "merece la pena", la política quedaría repartida entre varios
    archivos y sería imposible razonar sobre ella. Además el publicador no
    tiene la información que hace falta — no sabe si el hilo está ocupado ni
    cuántas peticiones hay ya esperando.

    Lo que se dibuja tiene que ser el estado ACTUAL del enjambre, no el de
    hace ocho épocas: procesar la cola en FIFO estricto haría que el panel
    fuera acumulando retraso sin límite mientras el entrenamiento avanza.
    Una petición vieja no es trabajo pendiente, es información caducada.
    """
    global _descartadas

    while True:
        item = cola_peticiones.get()          # bloqueante: sin sondeo
        if item is None:                      # píldora envenenada
            return

        # DRENAJE. Se toma todo lo que haya acumulado y se conserva solo el
        # último. get_nowait() en vez de qsize(): qsize() es orientativo en
        # presencia de varios publicadores y usarlo para decidir cuántas
        # vueltas dar dejaría elementos dentro o levantaría Empty.
        while True:
            try:
                siguiente = cola_peticiones.get_nowait()
            except queue.Empty:
                break
            if siguiente is None:
                # La píldora adelanta a cualquier trabajo pendiente: quien
                # pide parar no quiere que antes se pinte una época más.
                return
            _descartadas += 1
            item = siguiente

        # Segundo punto de corte, entre tener el trabajo y empezarlo. Sin él,
        # una parada que llega justo aquí pagaría el cálculo entero de una
        # época antes de morir, y detener_hilo_visual agotaría su timeout por
        # nada.
        if evento_parada_visual.is_set():
            return

        clave, peticion = item
        try:
            paquete = calcular_paquete(peticion)
        except Exception as e:
            # El hilo NO puede morir aquí. Un hilo visual muerto deja la
            # aplicación sin Grad-CAM y sin ningún síntoma: la UI sigue
            # respondiendo, el entrenamiento sigue, y el panel simplemente se
            # congela sin que nadie sepa por qué. Esto es distinto de D42, que
            # cubre el fallo de UN MODELO dentro de calcular_paquete y deja su
            # celda vacía; lo de aquí es que falle la llamada entera —
            # petición mal ensamblada, o un fallo que D42 no atrapó.
            # La clave ENTERA y no solo el token: un número suelto no dice
            # qué petición se perdió. Con época y modelo seleccionado, el
            # aviso identifica el estado concreto que se quedó sin pintar.
            print(f"[visual] hilo: petición {clave} descartada por "
                  f"error en calcular_paquete — {e!r}")
            continue

        cola_paquetes.put((clave, paquete))


def arrancar_hilo_visual() -> None:
    """
    Arranca el hilo visual si no hay uno vivo. Idempotente a propósito: los
    puntos desde los que se puede querer arrancar (primer RUNNING, reanudar
    tras PAUSED, cambio de dataset) son varios y ninguno sabe lo que hicieron
    los otros. Crear un segundo hilo consumiendo de la misma cola daría dos
    lectores compitiendo, descarte impredecible y paquetes fuera de orden.

    daemon=True: si la ventana se cierra sin pasar por detener_hilo_visual, el
    proceso no se queda colgado esperando a este hilo. La parada ordenada
    sigue siendo la vía normal; esto es la red debajo.
    """
    global hilo_visual, _descartadas

    if hilo_visual is not None and hilo_visual.is_alive():
        return

    # El Event se limpia ANTES de crear el hilo: si quedara puesto de una
    # parada anterior, el hilo nuevo moriría en la primera petición que
    # atendiera, y lo haría en silencio.
    evento_parada_visual.clear()
    _descartadas = 0

    hilo_visual = threading.Thread(target=_bucle_visual,
                                   name="hilo-visual",
                                   daemon=True)
    hilo_visual.start()


def detener_hilo_visual(timeout: float) -> bool:
    """
    Pide la parada y espera hasta timeout segundos. Devuelve si el hilo murió.

    Hacen falta LAS DOS COSAS, Event y píldora. El Event solo no despierta a
    un hilo bloqueado en get() sin timeout — se quedaría ahí para siempre. La
    píldora sola no corta el cálculo de una petición ya tomada. El Event corta
    entre drenaje y cálculo; la píldora despierta al que está esperando.

    No lanza nunca. Se llama al cerrar la aplicación y desde manejadores de la
    UI, y una excepción en el camino de salida convertiría un cierre lento en
    un cierre roto. Si el hilo no muere a tiempo lo dice por consola con el
    tiempo REAL esperado — el número medido, no el timeout pedido, porque
    saber si tardó 2.0 s o 2.4 s distingue "está calculando una época larga"
    de "se quedó bloqueado en otra parte".
    """
    global hilo_visual

    if hilo_visual is None:
        return True

    evento_parada_visual.set()
    cola_peticiones.put(None)

    t0 = time.perf_counter()
    hilo_visual.join(timeout)
    esperado = time.perf_counter() - t0

    if hilo_visual.is_alive():
        print(f"[visual] hilo: sigue vivo tras esperar {esperado * 1000:.1f} "
              f"ms (timeout={timeout} s). Es daemon, así que no impedirá el "
              f"cierre del proceso, pero puede publicar un paquete tardío.")
        return False

    return True
