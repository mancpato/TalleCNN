"""
experimentos/verificar_d20_bn_hilo_visual.py — TalleCNN
Arnés del criterio D20 del Milestone 4: el hilo visual NO contamina las
estadísticas de normalización por lotes del modelo que se está entrenando.

QUÉ SE VERIFICA. Una capa nn.BatchNorm2d acumula running_mean y running_var en
cada pasada hacia delante mientras la red está en modo entrenamiento. El hilo
visual calcula mapas con pasadas hacia delante; si las hiciera sobre la
instancia viva, esas estadísticas quedarían contaminadas con las de UNA imagen,
y el entrenamiento seguiría sin error y con números distintos. La defensa es
D20: el hilo reconstruye un clon desde el snapshot y lo pone en .eval(). Aquí se
entrena el mismo modelo DOS veces —misma semilla, mismos datos, mismas épocas—,
una sin hilo visual y otra con él trabajando en paralelo, y se comparan las
estadísticas.

Invocación, desde la raíz y con el entorno tallecnn activado:
    PYTHONPATH=. python -u experimentos/verificar_d20_bn_hilo_visual.py [--mutante]

--mutante es el control negativo: el hilo hace la pasada sobre la INSTANCIA
VIVA en vez de sobre el clon. Con él, la comparación TIENE que fallar.

Salida: una línea OK/FALLO por comprobación y código distinto de cero si alguna
falla. NO leer solo el código de salida: leer las líneas.
"""

import sys
import threading

import torch
import torch.nn as nn

import config
import datos
import enjambre
import gradcam
import visualizador

# UN SOLO HILO DE CÁLCULO, y va antes de cualquier operación de torch. Sin esta
# línea las dos corridas no son comparables: en la que lleva hilo visual hay dos
# hilos de Python compitiendo por el mismo grupo de hilos de PyTorch, y eso puede
# cambiar cómo se reparten las sumas dentro de una operación y mover el último
# bit. Las estadísticas saldrían distintas SIN que nadie haya tocado la red viva,
# y este arnés lo reportaría como contaminación.
torch.set_num_threads(1)

# CPU a propósito, no por comodidad: en CUDA los algoritmos de convolución de
# cuDNN no son deterministas salvo que se pidan explícitamente, y este proyecto
# no lo pide. Sin determinismo, comparar dos corridas no significa nada. El hilo
# visual calcula siempre en CPU de todas formas (visualizador.DISPOSITIVO_VISUAL).
DISPOSITIVO = "cpu"
DATASET = "Fashion-MNIST"
SEMILLA = 42
N_TRAIN = 2000
EPOCAS = 2
# V2 de la tabla de combinaciones de enjambre._enjambre_variantes: normalización
# por lotes SIN autoencoder. Entra en el recorte de CPU, que son cuatro modelos.
IDX_BN = 2

fallos = 0


def comprobar(nombre, ok, detalle=""):
    global fallos
    if not ok:
        fallos += 1
    print(f"{'OK   ' if ok else 'FALLO'} {nombre}"
          f"{'  — ' + detalle if detalle else ''}")


def capas_bn(modelo_dict):
    return [m for m in modelo_dict["red"].encoder
            if isinstance(m, nn.BatchNorm2d)]


def estadisticas(modelo_dict):
    """Media y varianza acumuladas de todas las capas de normalización."""
    return [(m.running_mean.detach().clone(), m.running_var.detach().clone())
            for m in capas_bn(modelo_dict)]


def diferencia_maxima(a, b):
    """Mayor diferencia absoluta entre dos juegos de estadísticas, y la escala
    de los valores comparados. La magnitud distingue de un vistazo la
    contaminación —gruesa, del orden de los propios valores— del ruido
    numérico, que es del último bit."""
    peor = 0.0
    escala = 0.0
    for (m1, v1), (m2, v2) in zip(a, b):
        peor = max(peor, float((m1 - m2).abs().max()),
                   float((v1 - v2).abs().max()))
        escala = max(escala, float(m1.abs().max()), float(v1.abs().max()))
    return peor, escala


def construir_modelo_bn():
    """El modelo con normalización por lotes, por la vía pública: generar_enjambre
    fija la semilla por sí misma y la tabla de variantes no se duplica aquí."""
    modelos = enjambre.generar_enjambre("variantes", DATASET, SEMILLA,
                                        DISPOSITIVO)
    modelo = modelos[IDX_BN]
    arq = modelo["arquitectura"]
    if not arq["usar_bn"] or arq["usar_ae"] or not capas_bn(modelo):
        raise RuntimeError(
            f"construir_modelo_bn: la variante {IDX_BN} no es la de "
            f"normalización por lotes sin autoencoder — usar_bn="
            f"{arq['usar_bn']}, usar_ae={arq['usar_ae']}, capas de "
            f"normalización={len(capas_bn(modelo))}. Si la tabla de "
            f"combinaciones de enjambre.py cambió de orden, este índice ya no "
            f"vale y el arnés estaría midiendo otro modelo.")
    return modelo


def cargadores():
    """Cargadores NUEVOS en cada corrida: el generador del barajado avanza
    durante la primera, y reusarlo daría otro orden de lotes en la segunda."""
    loader_train, _aug, loader_test = datos.preparar_loaders(
        DATASET, SEMILLA, batch_size=config.BATCH_SIZE_DEFECTO,
        necesita_aug=False, dispositivo=DISPOSITIVO, n_train=N_TRAIN)
    return loader_train, loader_test


def entrenar(modelo_dict, loader_train, loader_test):
    for _ in range(EPOCAS):
        enjambre.paso_modelo(modelo_dict, loader_train, loader_test,
                             DISPOSITIVO)


class HiloVisual(threading.Thread):
    """Pide cálculos visuales sin descanso mientras el modelo se entrena, y
    cuenta cuántos completó. Sin ese número, "idénticas" no demuestra nada:
    podría significar que no llegó a solaparse ni una vez."""

    def __init__(self, modelo_dict, imagen, mutante):
        super().__init__(name="hilo-visual-arnes", daemon=True)
        self.modelo = modelo_dict
        self.imagen = imagen
        self.mutante = mutante
        self.parar = threading.Event()
        self.completados = 0
        self.error = None

    def _peticion(self):
        """El camino de producción sin las colas: EntradaModelo lleva la
        arquitectura y el state_dict del SNAPSHOT, nunca la red viva, y
        calcular_paquete reconstruye el clon en .eval() (D20)."""
        snapshots = self.modelo["snapshots"].copy()
        epoca = max(snapshots)
        entrada = visualizador.EntradaModelo(
            id=self.modelo["id"], arquitectura=self.modelo["arquitectura"],
            state_dict=snapshots[epoca])
        return visualizador.PeticionVisual(
            epoca=epoca, imagen=self.imagen, imagen_idx=0, clase_objetivo=0,
            modelo_seleccionado=self.modelo["id"], modelos=(entrada,))

    def _pasada_mutante(self):
        """CONTROL NEGATIVO: la pasada va sobre la INSTANCIA VIVA. Hay que
        ponerla en modo evaluación porque la guarda de gradcam.py rechaza una
        red en modo entrenamiento, y ése es justo el caso que ese archivo
        declara no poder detectar por sí solo. Se restaura el modo anterior
        para no dejar la red apagada."""
        red = self.modelo["red"]
        modo_previo = red.training
        red.eval()
        try:
            gradcam.calcular_grad_cam(red, self.imagen, clase_objetivo=0)
        finally:
            red.train(modo_previo)

    def run(self):
        while not self.parar.is_set():
            try:
                if self.mutante:
                    self._pasada_mutante()
                else:
                    paquete = visualizador.calcular_paquete(self._peticion())
                    if paquete.resultados[0].error is not None:
                        self.error = paquete.resultados[0].error
                        return
                self.completados += 1
            except Exception as e:
                self.error = repr(e)
                return


mutante = "--mutante" in sys.argv[1:]

print("=" * 78)
print("verificar_d20_bn_hilo_visual — D20: el hilo visual no toca la red viva")
print(f"  {DATASET} · {DISPOSITIVO} · semilla {SEMILLA} · train {N_TRAIN} · "
      f"{EPOCAS} épocas · torch.set_num_threads(1)")
if mutante:
    print("  MUTANTE puesto: el hilo hace la pasada sobre la INSTANCIA VIVA.")
    print("  La diferencia puede venir de la contaminación de esa pasada o de "
          "que la red viva")
    print("  pasó por modo evaluación mientras el entrenamiento seguía. El "
          "arnés NO afirma cuál")
    print("  de las dos fue: lo que demuestra es que la comparación detecta "
          "que alguien la tocó.")
print("=" * 78)

# (1-2) Corrida de referencia, sin hilo visual.
modelo_ref = construir_modelo_bn()
loader_train, loader_test = cargadores()
entrenar(modelo_ref, loader_train, loader_test)
ref = estadisticas(modelo_ref)
print(f"  referencia entrenada: {len(ref)} capas de normalización, "
      f"{len(modelo_ref['historial'])} épocas")

# (3-4) Modelo nuevo desde cero, misma semilla, y entrenamiento con el hilo
# visual trabajando en paralelo de principio a fin.
modelo_hilo = construir_modelo_bn()
loader_train, loader_test = cargadores()
imagen, _etiqueta = loader_test.dataset[0]

hilo = HiloVisual(modelo_hilo, imagen, mutante)
hilo.start()
entrenar(modelo_hilo, loader_train, loader_test)
hilo.parar.set()
hilo.join(timeout=30.0)
con_hilo = estadisticas(modelo_hilo)
print(f"  corrida con hilo: {hilo.completados} cálculos visuales completados, "
      f"hilo vivo={hilo.is_alive()}")

# (5) Comparación.
print()
comprobar("el hilo visual no falló durante el entrenamiento",
          hilo.error is None, hilo.error or "")
comprobar("se completaron cálculos visuales durante el entrenamiento",
          hilo.completados > 0, f"{hilo.completados} cálculos")

peor, escala = diferencia_maxima(ref, con_hilo)
comprobar("las estadísticas acumuladas son IDÉNTICAS a las de la referencia",
          peor == 0.0,
          f"diferencia máxima {peor:.3e} sobre valores de escala {escala:.3e}")

print()
print("=" * 78)
print(f"  VEREDICTO: {'TODO OK' if not fallos else f'{fallos} FALLO(S)'}")
print("=" * 78)

sys.exit(1 if fallos else 0)
