"""
app.py — TalleCNN
Orquestación (§4.0). Posee el estado del MOTOR (datasets, loaders, carrete,
enjambre) y ejecuta la secuencia de arranque. estados.py sigue siendo la
única fuente de verdad del estado de UI; app.py la lee pero no la duplica.
Frontera estricta: ui.py llama a app.py, app.py llama a estados.py — nunca
al revés.
"""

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

        self.imagenes_carrete = None
        self.etiquetas_carrete = None
        self.imagen_activa_idx = 0

        self.modelos = None
        self.modelo_seleccionado = 0
        self.modelo_hover = None


# Instancia única — importar `motor` desde otros módulos.
motor = EstadoMotor()


def cargar_dataset():
    """Obtiene el dataset activo (estados.app.dataset), prepara los tres
    loaders y genera el carrete a partir de loader_test.dataset."""
    nombre = estados.app.dataset
    dispositivo = estados.app.dispositivo

    # Único propósito: notificar la descarga (si falta caché) y calentarla
    # antes de que preparar_loaders la reconstruya. No se guarda el retorno
    # — la doble construcción del Dataset (~0.056 s, PROGRESO.md) es
    # conocida y aceptada.
    datos.obtener_dataset(nombre, notificar_descarga=estados.notificar)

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
    if not estados.app.en_estado(estados.PAUSED, estados.CONVERGED):
        return
    regenerar_enjambre()
    estados.reiniciar()


def arrancar():
    """Punto de entrada único de arranque del motor: carga el dataset y
    genera el enjambre. Lo llamará 4.0.c desde main.py."""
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
