"""
medir_ciclo_cargadores.py — ARNÉS DE MEDICIÓN, DESECHABLE. No vive en el
camino de producción: parchea por fuera y arranca la aplicación normal.

PARA QUÉ. La incidencia del pico del índice cero (I19) dice que el modelo que
entrena primero marca 1.6 s más un múltiplo exacto de 5.0 s en épocas sueltas.
5.0 s es MP_STATUS_CHECK_INTERVAL de torch 2.5.1, y ese plazo se usa en DOS
sitios distintos: esperando datos de un proceso de carga y esperando a que un
proceso de carga muera. Mirar la duración total de la época no distingue cuál
de los dos fue, y de esa distinción depende el arreglo. Este arnés parte cada
recorrido de un cargador en cinco tramos cronometrados por separado:

    crear         construir el iterador — aquí se bifurcan los procesos
    primer_lote   esperar el PRIMER lote — aquí espera datos
    espera_resto  esperar los demás lotes, sumado; y su máximo
    computo       lo que tarda el consumidor, o sea el entrenamiento
    agotar        la ÚLTIMA llamada al iterador, la que lanza StopIteration —
                  aquí es donde torch 2.5.1 cierra los procesos de carga de un
                  iterador no persistente, ver _MultiProcessingDataLoaderIter.
                  _next_data en torch/utils/data/dataloader.py
    cierre        soltar el iterador ya agotado — para entonces los procesos ya
                  murieron, así que este tramo sale casi siempre en cero

y, por cada paso de modelo, resto_paso_s: lo que transcurre dentro de
enjambre.paso_modelo FUERA de los dos recorridos, para que ningún segundo
quede sin asignar.

y anota, para el instante de cada tramo, si el hilo visual estaba dentro de
visualizador.calcular_paquete. Escribe una línea por consola y una fila por
recorrido en un CSV.

CÓMO SE LANZA, con el entorno tallecnn activado y desde la raíz del proyecto:

    python -u experimentos/medir_ciclo_cargadores.py

Abre la ventana de siempre; hay que pulsar Entrenar y usarla como siempre. Al
cerrarla queda el CSV en experimentos/ciclo_cargadores_<fecha>.csv.

    CUDA_VISIBLE_DEVICES="" python -u experimentos/medir_ciclo_cargadores.py

es la misma corrida en CPU, donde config.num_workers_recomendado da 0 y no hay
procesos de carga que esperar.

    python -u experimentos/medir_ciclo_cargadores.py --autocomprueba

no abre ventana: ejercita el instrumento contra retardos inyectados de tamaño
conocido y comprueba que los atribuye al tramo que les toca, con su control
negativo. Si el instrumento no distingue los tramos, la medición no dice nada,
así que esto se corre antes de creerse ninguna cifra.
"""

import csv
import sys
import threading
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

T0 = time.perf_counter()


# ── el hilo visual: cuándo estuvo calculando ─────────────────────────────────
# Intervalos (inicio, fin) de cada calcular_paquete, en segundos desde T0. Se
# guardan y no un simple "ocupado sí/no" porque la pregunta se hace DESPUÉS del
# tramo: hay que poder mirar hacia atrás. La lista la escribe el hilo visual y
# la lee el de entrenamiento, con su cerrojo.
_VISUAL = []
_CERROJO_VISUAL = threading.Lock()


def _registrar_visual(ini: float, fin: float) -> None:
    with _CERROJO_VISUAL:
        _VISUAL.append((ini, fin))
        if len(_VISUAL) > 4000:
            del _VISUAL[:2000]


def visual_activo(ini: float, fin: float) -> bool:
    """¿Solapó el tramo [ini, fin] con algún cálculo del hilo visual?"""
    with _CERROJO_VISUAL:
        marcas = list(_VISUAL)
    return any(not (fin < a or ini > b) for a, b in marcas)


# ── el proxy que parte un recorrido en tramos ────────────────────────────────
# Envuelve un DataLoader sin sustituirlo: delega todo atributo que no conozca,
# de modo que .dataset, .batch_size y len() siguen funcionando para el resto de
# la aplicación, que los usa (app.cargar_dataset lee loader_train.dataset).
class CargadorCronometrado:
    def __init__(self, fuente, nombre):
        self.fuente = fuente
        self.nombre = nombre

    def __len__(self):
        return len(self.fuente)

    def __getattr__(self, n):
        return getattr(self.fuente, n)

    def __setattr__(self, n, v):
        # D171 — lo que se escriba sobre el proxy va al cargador de verdad, y
        # no al proxy. datos.cerrar_cargador pone _iterator a None después de
        # matar los procesos; si esa escritura se quedara aquí, el DataLoader
        # seguiría creyendo que tiene un iterador vivo y el siguiente recorrido
        # intentaría reanudar procesos muertos.
        if n in ("fuente", "nombre"):
            object.__setattr__(self, n, v)
        else:
            setattr(self.fuente, n, v)

    def __iter__(self):
        registro = {"nombre": self.nombre, "crear": 0.0, "primer_lote": 0.0,
                    "espera_resto": 0.0, "max_espera": 0.0, "computo": 0.0,
                    "agotar": 0.0, "cierre": 0.0, "n_lotes": 0,
                    "abortado": True, "visual_al_crear": False,
                    "visual_primer_lote": False, "visual_al_agotar": False,
                    "visual_al_cerrar": False}
        t_ini = time.perf_counter()
        it = iter(self.fuente)          # aquí se bifurcan los procesos de carga
        t_creado = time.perf_counter()
        registro["crear"] = t_creado - t_ini
        registro["visual_al_crear"] = visual_activo(t_ini - T0, t_creado - T0)
        try:
            primero = True
            while True:
                t_pide = time.perf_counter()
                try:
                    lote = next(it)
                except StopIteration:
                    # LA LLAMADA QUE AGOTA EL ITERADOR NO ES GRATIS, y hasta
                    # aquí no se cronometraba: torch cierra dentro de ella los
                    # procesos de carga, con un join de MP_STATUS_CHECK_INTERVAL
                    # por proceso. Sin esta medida esos segundos no aparecen en
                    # ningún tramo y el desglose no cuadra con la época.
                    t_agotado = time.perf_counter()
                    registro["agotar"] = t_agotado - t_pide
                    registro["visual_al_agotar"] = visual_activo(
                        t_pide - T0, t_agotado - T0)
                    registro["abortado"] = False
                    break
                t_tiene = time.perf_counter()
                espera = t_tiene - t_pide
                if primero:
                    registro["primer_lote"] = espera
                    registro["visual_primer_lote"] = visual_activo(
                        t_pide - T0, t_tiene - T0)
                    primero = False
                else:
                    registro["espera_resto"] += espera
                    registro["max_espera"] = max(registro["max_espera"], espera)
                registro["n_lotes"] += 1
                yield lote               # aquí corre el entrenamiento
                registro["computo"] += time.perf_counter() - t_tiene
        finally:
            # El finally cubre también el abandono a media época: cuando el
            # hilo de entrenamiento atiende la parada (D19) rompe el bucle, y
            # ese cierre es justamente uno de los dos sitios donde cabe el
            # plazo de 5.0 s. Sin el finally, ese caso no se mediría.
            t_suelta = time.perf_counter()
            del it
            t_muerto = time.perf_counter()
            registro["cierre"] = t_muerto - t_suelta
            registro["visual_al_cerrar"] = visual_activo(
                t_suelta - T0, t_muerto - T0)
            _anotar_recorrido(registro)


# ── dónde se acumulan los recorridos de una misma época ──────────────────────
# El hilo de entrenamiento recorre train y luego test dentro de la misma
# llamada a enjambre.paso_modelo, así que los dos recorridos se juntan en un
# almacén por hilo y se emiten cuando la llamada termina.
_LOCAL = threading.local()


def _anotar_recorrido(registro: dict) -> None:
    caja = getattr(_LOCAL, "caja", None)
    if caja is None:
        return          # recorrido fuera de un paso de modelo: no interesa
    caja.append(registro)


# ── salida ───────────────────────────────────────────────────────────────────
CAMPOS = ["t_desde_arranque", "epoca", "id_modelo", "etiqueta", "cargador",
          "crear", "primer_lote", "espera_resto", "max_espera", "computo",
          "agotar", "cierre", "n_lotes", "abortado", "visual_al_crear",
          "visual_primer_lote", "visual_al_agotar", "visual_al_cerrar",
          "total_paso_s", "medido_paso_s", "resto_paso_s"]

_RUTA_CSV = RAIZ / "experimentos" / time.strftime(
    "ciclo_cargadores_%Y%m%d_%H%M%S.csv")
_CERROJO_CSV = threading.Lock()


def _emitir(epoca, id_modelo, etiqueta, total_paso, medido_paso, recorridos):
    ahora = time.perf_counter() - T0
    # RESTO DEL PASO: lo que el cronómetro del arnés vio durar la llamada a
    # paso_modelo menos todo lo que los recorridos explican. Con esta resta,
    # cada segundo de una época está asignado a un tramo o a este resto.
    suma = sum(r[c] for r in recorridos for c in
               ("crear", "primer_lote", "espera_resto", "computo", "agotar",
                "cierre"))
    resto = medido_paso - suma
    with _CERROJO_CSV:
        nuevo = not _RUTA_CSV.exists()
        with _RUTA_CSV.open("a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=CAMPOS)
            if nuevo:
                w.writeheader()
            for r in recorridos:
                w.writerow({
                    "t_desde_arranque": f"{ahora:.3f}", "epoca": epoca,
                    "id_modelo": id_modelo, "etiqueta": etiqueta,
                    "cargador": r["nombre"], "crear": f"{r['crear']:.4f}",
                    "primer_lote": f"{r['primer_lote']:.4f}",
                    "espera_resto": f"{r['espera_resto']:.4f}",
                    "max_espera": f"{r['max_espera']:.4f}",
                    "computo": f"{r['computo']:.4f}",
                    "agotar": f"{r['agotar']:.4f}",
                    "cierre": f"{r['cierre']:.4f}", "n_lotes": r["n_lotes"],
                    "abortado": int(r["abortado"]),
                    "visual_al_crear": int(r["visual_al_crear"]),
                    "visual_primer_lote": int(r["visual_primer_lote"]),
                    "visual_al_agotar": int(r["visual_al_agotar"]),
                    "visual_al_cerrar": int(r["visual_al_cerrar"]),
                    "total_paso_s": ("" if total_paso is None
                                     else f"{total_paso:.4f}"),
                    "medido_paso_s": f"{medido_paso:.4f}",
                    "resto_paso_s": f"{resto:.4f}"})
    for r in recorridos:
        tot = "abortada" if total_paso is None else f"{total_paso:6.2f}"
        print(f"@@ ep{epoca:<3} id{id_modelo} {etiqueta:<12} {r['nombre']:<5}"
              f" tot={tot} | crear={r['crear']:6.3f}"
              f" 1er={r['primer_lote']:6.3f} resto={r['espera_resto']:6.3f}"
              f" (max={r['max_espera']:5.3f}) comp={r['computo']:6.3f}"
              f" agotar={r['agotar']:6.3f} cierre={r['cierre']:6.3f}"
              f" resto_paso={resto:6.3f} | lotes={r['n_lotes']}"
              f" visual: crear={'SI' if r['visual_al_crear'] else 'no'}"
              f" 1er={'SI' if r['visual_primer_lote'] else 'no'}"
              f" agotar={'SI' if r['visual_al_agotar'] else 'no'}"
              f" cierre={'SI' if r['visual_al_cerrar'] else 'no'}"
              f"{' ABORTADA' if r['abortado'] else ''}", flush=True)


# ── el paso de modelo, cronometrado por fuera ────────────────────────────────
# Función aparte y no un cierre dentro de instalar(): así la autocomprobación
# puede ejercitarla con un paso falso, que es la única forma de verificar el
# resto_paso_s sin abrir la aplicación.
def envolver_paso(paso_real):
    def paso_instr(modelo_dict, *a, **k):
        epoca = len(modelo_dict["historial"]) + 1
        _LOCAL.caja = []
        t_ini = time.perf_counter()
        try:
            r = paso_real(modelo_dict, *a, **k)
        finally:
            medido = time.perf_counter() - t_ini
            recorridos = _LOCAL.caja
            _LOCAL.caja = None
        total = r["tiempo_epoca_s"] if r else None
        if recorridos:
            _emitir(epoca, modelo_dict["id"], modelo_dict["etiqueta"],
                    total, medido, recorridos)
        return r
    return paso_instr


# ── instalación de los parches ───────────────────────────────────────────────
def instalar():
    import datos
    import enjambre
    import visualizador

    _preparar_real = datos.preparar_loaders
    _aug_real = datos.crear_loader_aumentado
    _calc_real = visualizador.calcular_paquete

    def preparar_instr(*a, **k):
        lt, lta, lte = _preparar_real(*a, **k)
        return (CargadorCronometrado(lt, "train"),
                None if lta is None else CargadorCronometrado(lta, "aug"),
                CargadorCronometrado(lte, "test"))

    def aug_instr(*a, **k):
        return CargadorCronometrado(_aug_real(*a, **k), "aug")

    def calc_instr(peticion):
        a = time.perf_counter() - T0
        try:
            return _calc_real(peticion)
        finally:
            _registrar_visual(a, time.perf_counter() - T0)

    datos.preparar_loaders = preparar_instr
    datos.crear_loader_aumentado = aug_instr
    enjambre.paso_modelo = envolver_paso(enjambre.paso_modelo)
    visualizador.calcular_paquete = calc_instr


# ── autocomprobación: el instrumento antes que la medición ───────────────────
def autocomprobar():
    """Ejercita el proxy contra retardos INYECTADOS de tamaño conocido y
    comprueba que cada uno aparece en el tramo que le toca y NO en los otros —
    ese "y no en los otros" es el control negativo de cada caso: un
    instrumento que sumara todo a un solo tramo pasaría una comprobación que
    solo mirase el tramo esperado. Corre sin ventana, sin GPU y sin procesos
    de carga: lo que se verifica es el reparto, no la carga de datos."""
    import torch
    from torch.utils.data import DataLoader, Dataset

    RETARDO = 0.30
    HOLGURA = 0.10

    class ConjuntoLento(Dataset):
        """Tarda RETARDO en entregar el primer elemento y nada en los demás."""
        def __init__(self, n, lento_en_el_primero):
            self.n = n
            self.lento = lento_en_el_primero

        def __len__(self):
            return self.n

        def __getitem__(self, i):
            if self.lento and i == 0:
                time.sleep(RETARDO)
            return torch.zeros(2), 0

    def recorrer(conjunto, dormir_en_consumidor):
        caja = []
        _LOCAL.caja = caja
        try:
            cargador = CargadorCronometrado(
                DataLoader(conjunto, batch_size=1, shuffle=False), "prueba")
            for _ in cargador:
                if dormir_en_consumidor:
                    time.sleep(RETARDO)
                    dormir_en_consumidor = False
        finally:
            _LOCAL.caja = None
        if len(caja) != 1:
            raise RuntimeError(f"se esperaba 1 recorrido y hubo {len(caja)}")
        return caja[0]

    fallos = []

    def exigir(cond, texto):
        print(("  ok   " if cond else "  FALLA") + " " + texto, flush=True)
        if not cond:
            fallos.append(texto)

    print("1. retardo en el consumidor -> tramo 'computo'", flush=True)
    r = recorrer(ConjuntoLento(4, False), True)
    exigir(r["computo"] >= RETARDO, f"computo={r['computo']:.3f} >= {RETARDO}")
    exigir(r["primer_lote"] < HOLGURA,
           f"primer_lote={r['primer_lote']:.3f} < {HOLGURA} (control negativo)")
    exigir(r["crear"] < HOLGURA,
           f"crear={r['crear']:.3f} < {HOLGURA} (control negativo)")
    exigir(r["cierre"] < HOLGURA,
           f"cierre={r['cierre']:.3f} < {HOLGURA} (control negativo)")

    print("2. retardo entregando el primer dato -> tramo 'primer_lote'",
          flush=True)
    r = recorrer(ConjuntoLento(4, True), False)
    exigir(r["primer_lote"] >= RETARDO,
           f"primer_lote={r['primer_lote']:.3f} >= {RETARDO}")
    exigir(r["computo"] < HOLGURA,
           f"computo={r['computo']:.3f} < {HOLGURA} (control negativo)")
    exigir(r["espera_resto"] < HOLGURA,
           f"espera_resto={r['espera_resto']:.3f} < {HOLGURA} (control negativo)")

    print("3. recorrido abandonado a media época", flush=True)
    caja = []
    _LOCAL.caja = caja
    try:
        for _ in CargadorCronometrado(
                DataLoader(ConjuntoLento(8, False), batch_size=1), "prueba"):
            break
    finally:
        _LOCAL.caja = None
    exigir(len(caja) == 1 and caja[0]["abortado"] and caja[0]["n_lotes"] == 1,
           f"el abandono se registra: {len(caja)} recorrido(s), "
           f"abortado={caja and caja[0]['abortado']}, "
           f"lotes={caja and caja[0]['n_lotes']}")

    print("4. detector de solape con el hilo visual", flush=True)
    with _CERROJO_VISUAL:
        _VISUAL.clear()
    exigir(not visual_activo(10.0, 11.0),
           "sin cálculos registrados no hay solape (control negativo)")
    _registrar_visual(10.5, 10.7)
    exigir(visual_activo(10.0, 11.0), "un cálculo dentro del tramo da solape")
    exigir(not visual_activo(20.0, 21.0),
           "un cálculo fuera del tramo no da solape (control negativo)")
    with _CERROJO_VISUAL:
        _VISUAL.clear()

    print("5. retardo en la ÚLTIMA llamada al iterador -> tramo 'agotar'",
          flush=True)

    class FuenteQueTardaEnAgotarse:
        """Imita lo que hace un DataLoader no persistente: el trabajo de cerrar
        los procesos de carga ocurre DENTRO de la llamada que lanza
        StopIteration, no después. Es una fuente cualquiera, no un DataLoader,
        porque lo que se verifica aquí es el reparto del arnés."""
        def __init__(self, n, retardo):
            self.n, self.retardo = n, retardo

        def __len__(self):
            return self.n

        def __iter__(self):
            for i in range(self.n):
                yield i
            time.sleep(self.retardo)      # el join de los procesos

    caja = []
    _LOCAL.caja = caja
    try:
        for _ in CargadorCronometrado(FuenteQueTardaEnAgotarse(4, RETARDO),
                                      "prueba"):
            pass
    finally:
        _LOCAL.caja = None
    r = caja[0]
    exigir(r["agotar"] >= RETARDO, f"agotar={r['agotar']:.3f} >= {RETARDO}")
    exigir(r["espera_resto"] < HOLGURA,
           f"espera_resto={r['espera_resto']:.3f} < {HOLGURA} (control negativo)")
    exigir(r["computo"] < HOLGURA,
           f"computo={r['computo']:.3f} < {HOLGURA} (control negativo)")
    exigir(r["cierre"] < HOLGURA,
           f"cierre={r['cierre']:.3f} < {HOLGURA} (control negativo)")

    caja = []
    _LOCAL.caja = caja
    try:
        for _ in CargadorCronometrado(FuenteQueTardaEnAgotarse(4, 0.0),
                                      "prueba"):
            pass
    finally:
        _LOCAL.caja = None
    exigir(caja[0]["agotar"] < HOLGURA,
           f"sin retardo, agotar={caja[0]['agotar']:.3f} < {HOLGURA} "
           "(control negativo)")

    print("6. retardo fuera de los recorridos -> resto_paso_s", flush=True)
    emitido = []
    _emitir_real = globals()["_emitir"]
    globals()["_emitir"] = lambda *a: emitido.append(a)
    try:
        def paso_falso(modelo_dict, dormir):
            for _ in CargadorCronometrado(FuenteQueTardaEnAgotarse(4, 0.0),
                                          "train"):
                pass
            time.sleep(dormir)           # lo que no explica ningún recorrido
            return {"tiempo_epoca_s": 9.99}
        envuelto = envolver_paso(paso_falso)
        modelo = {"historial": [], "id": 7, "etiqueta": "falso"}
        envuelto(modelo, RETARDO)
        envuelto(modelo, 0.0)
    finally:
        globals()["_emitir"] = _emitir_real
    if len(emitido) != 2:
        raise RuntimeError(f"se esperaban 2 emisiones y hubo {len(emitido)}")

    def resto_de(emision):
        _, _, _, _, medido, recorridos = emision
        return medido - sum(r[c] for r in recorridos for c in
                            ("crear", "primer_lote", "espera_resto", "computo",
                             "agotar", "cierre"))

    exigir(resto_de(emitido[0]) >= RETARDO,
           f"resto_paso={resto_de(emitido[0]):.3f} >= {RETARDO}")
    exigir(resto_de(emitido[1]) < HOLGURA,
           f"sin retardo fuera, resto_paso={resto_de(emitido[1]):.3f} < "
           f"{HOLGURA} (control negativo)")

    if fallos:
        raise RuntimeError(
            f"{len(fallos)} comprobación(es) del instrumento fallaron: "
            + "; ".join(fallos))
    print("\nEl instrumento reparte los tramos como dice. "
          "Las cifras de una corrida real se pueden leer.", flush=True)


def main():
    if "--autocomprueba" in sys.argv:
        autocomprobar()
        return
    instalar()
    import main as principal
    print(f"[arnés] CSV en {_RUTA_CSV}", flush=True)
    import config
    import estados
    print(f"[arnés] dispositivo={estados.app.dispositivo} "
          f"workers={config.num_workers_recomendado(estados.app.dispositivo)}",
          flush=True)
    principal.main()
    print(f"[arnés] CSV escrito en {_RUTA_CSV}", flush=True)


if __name__ == "__main__":
    main()
