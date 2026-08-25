"""
visualizador.py — TalleCNN
Produce el paquete visual de UNA época completa del enjambre (§7.2, §7.3) a
partir de una petición autocontenida: reconstruye un clon de cada modelo desde
su snapshot (D20), le calcula el Grad-CAM y, solo al modelo seleccionado,
además los feature maps. No sabe nada de hilos, colas, descarte de peticiones
ni interfaz — todo eso es §4.2.c — y no lee estado global.

D41, modelo PUSH: este archivo NO importa `app`. Quien llama ensambla la
petición con todo lo que hace falta dentro (arquitectura, referencia al
state_dict del snapshot, imagen, clase objetivo, id de modelo, época) y la
publica. Eso elimina por construcción el ciclo de imports app ↔ visualizador
y la carrera entre _purgar_snapshots_posteriores (hilo de entrenamiento) y una
iteración del hilo visual sobre ese mismo dict.

Frontera de capas: importa SOLO torch, typing, gradcam y modelo.TalleCNN
(numpy cabría dentro de la frontera, pero hoy no hace falta: los arrays los
produce gradcam.py y aquí solo se transportan) — nunca config, app, estados,
ui, dearpygui, enjambre ni datos. Si un dato de esos módulos hiciera falta
aquí, viene dentro de la petición; no se importa el módulo. Propiedad
auditable por grep de imports, igual que la autocontención de gradcam.py.
"""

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
