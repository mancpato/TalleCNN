"""
experimentos/verificar_ciclo_procesos.py — TalleCNN
ARNÉS DE VERIFICACIÓN de D171, desechable. Cuenta los PROCESOS DE CARGA vivos
en cada momento del ciclo de vida de la aplicación, sin abrir ventana.

QUÉ FALLO BUSCA, y por qué es silencioso. Con persistent_workers=True los
procesos de carga viven mientras viva el cargador, en vez de morir al acabar
cada recorrido. Un cargador que se sustituye sin cerrar deja sus procesos
esperando trabajo que no llegará: no fallan, no avisan, y solo se ven contando
procesos del sistema. Una sesión larga que cambie de conjunto de datos varias
veces los va acumulando de ocho en ocho.

QUÉ SE RECORRE: arranque, primera época —que es cuando nacen—, Reiniciar,
cambio a Variantes y vuelta, una segunda carga de conjunto de datos (que es lo
que hará el selector cuando deje de estar inerte, I28) y la salida.

CONTROL NEGATIVO, obligatorio y no opcional: con --sin-cierre se desactiva
datos.cerrar_cargador y se repite la misma secuencia. Si los recuentos salieran
iguales con y sin cierre, esta verificación no estaría comprobando nada — el
recuento no distinguiría el arreglo de su ausencia.

Invocación, desde la raíz y con el entorno tallecnn activado:
    PYTHONPATH=. python -u experimentos/verificar_ciclo_procesos.py
    PYTHONPATH=. python -u experimentos/verificar_ciclo_procesos.py --sin-cierre

⚠️ EN CPU NO VERIFICA NADA y lo dice: config.num_workers_recomendado da 0 sin
CUDA, así que no hay procesos que contar. Sale con código 2.
"""

import os
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))


def arbol() -> dict:
    """{pid: ppid} de todo el sistema. Se lee /proc y no psutil, que no está en
    el entorno."""
    padres = {}
    for entrada in os.listdir("/proc"):
        if not entrada.isdigit():
            continue
        try:
            with open(f"/proc/{entrada}/status") as f:
                for linea in f:
                    if linea.startswith("PPid:"):
                        padres[int(entrada)] = int(linea.split()[1])
                        break
        except OSError:
            pass
    return padres


def descendientes(padres: dict) -> list:
    """Todos los descendientes de este proceso, no solo los hijos: con
    forkserver los procesos de carga cuelgan del proceso servidor, que a su vez
    cuelga de este."""
    fuera, frontera = [], [os.getpid()]
    while frontera:
        p = frontera.pop()
        hijos = [k for k, v in padres.items() if v == p]
        fuera += hijos
        frontera += hijos
    return fuera


def _cmdline(pid: int) -> str:
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            return f.read().decode(errors="replace")
    except OSError:
        return ""


def procesos_de_carga() -> int:
    """Cuenta los procesos de carga y descarta los dos de servicio del
    multiproceso de Python: el servidor de forkserver y el vigilante de
    recursos, que viven desde el primer cargador hasta el final del proceso y
    no son de nadie.

    ⚠️ NO SE DISTINGUEN POR LA LÍNEA DE ÓRDENES, aunque la nombre. Bajo
    forkserver los procesos de carga se bifurcan DEL SERVIDOR y heredan su
    línea de órdenes tal cual, así que filtrar por ella los descarta a todos y
    el recuento sale cero mientras hay ocho vivos — comprobado: la primera
    versión de este arnés contaba cero justo cuando app.cerrar() informaba de
    doce cerrados.

    Lo que sí los distingue es la POSICIÓN EN EL ÁRBOL: los dos de servicio
    son hijos DIRECTOS de este proceso, y bajo forkserver los de carga cuelgan
    del servidor. La segunda mitad de la condición cubre el contexto 'fork',
    donde los de carga sí son hijos directos: allí su línea de órdenes es la
    del programa y no menciona ninguno de los dos servicios."""
    padres = arbol()
    yo = os.getpid()
    n = 0
    for pid in descendientes(padres):
        directo = padres.get(pid) == yo
        linea = _cmdline(pid)
        servicio = "forkserver" in linea or "resource_tracker" in linea
        if not directo or not servicio:
            n += 1
    return n


def principal():
    sin_cierre = "--sin-cierre" in sys.argv
    import config
    import datos
    import estados

    if config.num_workers_recomendado(estados.app.dispositivo) == 0:
        print(f"dispositivo={estados.app.dispositivo}: "
              f"num_workers_recomendado da 0, no hay procesos de carga que "
              f"contar. Esta verificación necesita CUDA.")
        return 2

    if sin_cierre:
        # CONTROL NEGATIVO: el cierre explícito de D171 se desactiva, y nada
        # más cambia. Los procesos de un cargador sustituido quedan entonces a
        # merced del recolector, que es justo lo que D171 no quiere.
        datos.cerrar_cargador = lambda loader: 0
        print("── CONTROL NEGATIVO: datos.cerrar_cargador desactivado ──")

    import app
    import enjambre

    fallos = []
    observado = {}

    def marcar(etiqueta, esperado=None):
        n = procesos_de_carga()
        observado[etiqueta] = n
        veredicto = ""
        if esperado is not None and not sin_cierre:
            ok = n == esperado
            veredicto = f"   {'ok' if ok else 'FALLA'} (se esperaban {esperado})"
            if not ok:
                fallos.append(f"{etiqueta}: {n} procesos, se esperaban {esperado}")
        print(f"  {etiqueta:<52} {n:>3} procesos{veredicto}", flush=True)
        return n

    def una_epoca():
        m = app.motor
        enjambre.avanzar_enjambre(m.modelos, m.loader_train, m.loader_test,
                                  m.loader_train_aug, estados.app.dispositivo,
                                  30, lotes_medicion=m.lotes_medicion)

    print(f"dispositivo={estados.app.dispositivo}  "
          f"workers={config.num_workers_recomendado(estados.app.dispositivo)}  "
          f"contexto={config.CONTEXTO_PROCESOS_CARGA}\n")

    marcar("antes de arrancar", 0)
    app.arrancar()
    # OCHO Y NO CERO desde D172: cargar_dataset calienta los cargadores, así
    # que sus procesos existen antes de que nadie entrene. Antes del
    # calentamiento aquí no había ninguno y nacían en la primera época.
    marcar("tras arrancar (los cargadores ya vienen calientes)", 8)

    una_epoca()
    n_una_epoca = marcar("tras la primera época (train + test)", 8)

    # Reiniciar: NO toca los cargadores, y el recuento no debe moverse. Hay que
    # pasar por la máquina de estados porque reiniciar_enjambre solo actúa en
    # PAUSED o CONVERGED.
    estados.iniciar_entrenamiento()
    estados.detener()
    app.reiniciar_enjambre()
    marcar("tras Reiniciar (los cargadores se conservan)", n_una_epoca)

    app.cambiar_modulo("variantes")
    una_epoca()
    marcar("tras cambiar a Variantes y entrenar (nace el aumentado)", 12)

    app.cambiar_modulo("kernel")
    marcar("tras volver a Kernel (el aumentado se conserva, D121)", 12)

    # Lo que hará el selector de conjunto de datos cuando se conecte (I28): una
    # segunda carga que SUSTITUYE los tres cargadores.
    #
    # ⚠️ SE RETIENE A PROPÓSITO UNA REFERENCIA al cargador de entrenamiento
    # viejo, y ahí está lo que este arnés verifica. Sin esa referencia, soltar
    # el cargador basta para que el recolector de CPython dispare el __del__ de
    # su iterador y mate los procesos, así que el recuento sale cero con y sin
    # cierre explícito y NO DISTINGUE NADA — es lo que pasó con la primera
    # versión de este control negativo. Con una referencia viva, el recolector
    # no puede hacer nada y solo queda el cierre explícito, que es justo lo que
    # D171 añade. Retener una referencia no es un caso rebuscado: la tiene
    # cualquier variable local de un hilo a media época, cualquier arnés que
    # envuelva los cargadores y cualquier caché que los guarde.
    retenido = app.motor.loader_train
    app.cargar_dataset()
    # OCHO son los cargadores NUEVOS, ya calientes. Los cuatro procesos del
    # viejo retenido no están porque cerrar_cargador los mató; sin él serían
    # doce, y esa es la diferencia que mide el control negativo.
    tras_recarga = marcar("tras sustituir, reteniendo el cargador viejo", 8)
    una_epoca()
    marcar("tras una época con los cargadores nuevos", 8)

    app.cerrar()
    time.sleep(1.0)
    tras_salir = marcar("tras app.cerrar()", 0)
    # La referencia retenida se suelta aquí y no antes: soltarla antes del
    # recuento dejaría trabajar al recolector y borraría la diferencia que este
    # arnés mide.
    del retenido

    print()
    if sin_cierre:
        print("CONTROL NEGATIVO — lo que hay que mirar es si los recuentos "
              "DIFIEREN de la corrida normal.")
        print(f"  tras sustituir reteniendo el viejo: {tras_recarga} "
              f"(con cierre: 8 — solo los nuevos)")
        print(f"  tras app.cerrar():                  {tras_salir} "
              f"(con cierre: 0)")
        if tras_recarga == 8 and tras_salir == 0:
            print("  ⚠️ NO DIFIEREN: con este recorrido el recuento no "
                  "distingue el cierre explícito de su ausencia, así que no "
                  "verifica lo que dice verificar.")
            return 1
        print("  DIFIEREN: el recuento sí distingue el arreglo de su ausencia.")
        return 0

    print("=" * 78)
    if fallos:
        print(f"  VEREDICTO: {len(fallos)} FALLO(S)")
        for f in fallos:
            print(f"    - {f}")
    else:
        print("  VEREDICTO: TODO OK")
    print("=" * 78)
    return 1 if fallos else 0


if __name__ == "__main__":
    sys.exit(principal())
