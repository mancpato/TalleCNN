"""
experimentos/verificar_42c2.py — TalleCNN
Arnés de §4.2.c.2 (ensamblado de la petición visual en app.py), re-ejecutable,
headless: sin dearpygui, sin ventana, sin hilos y SIN CARGAR EL DATASET.

Invocación:
    PYTHONPATH=. python experimentos/verificar_42c2.py

Por qué no hace falta cargar el dataset: generar_enjambre solo lee
config.ARQUITECTURA_BASE_POR_DATASET[nombre] y despacha al módulo
(enjambre.py:250), así que app.regenerar_enjambre() construye redes reales sin
tocar disco ni descargar nada. W1 y W9, los únicos que recorren el camino de
producción, corren en segundos.

Por qué W2–W8 usan modelos SINTÉTICOS: esta subtarea NO llama a
calcular_paquete, así que los state_dict no necesitan ser pesos reales —
necesitan ser objetos DISTINGUIBLES POR IDENTIDAD, para poder comprobar que el
clamp de D48 eligió el snapshot correcto con `is` y no con `==`. Un state_dict
real de dos redes con la misma semilla sería igual por valor y la prueba no
distinguiría la época 2 de la 3. La arquitectura sí sale del enjambre real de
W1, para que la petición siga siendo coherente con reconstruir_desde_snapshot
aunque aquí nadie la reconstruya.

Este arnés se escribe ANTES de que app.solicitar_visual() exista, y su primera
ejecución tiene que FALLAR. Por eso ninguna hipótesis está cableada a "pass":
la ausencia de la función se observa como AttributeError y arrastra a FALLA a
todo lo que dependa de ella. Cada hipótesis imprime el valor OBSERVADO, el
ESPERADO y qué se vería si el mecanismo estuviera roto.

El hilo visual NO se arranca en ningún momento: las peticiones publicadas se
leen directamente de visualizador.cola_peticiones con get_nowait().
"""

import queue
import threading

import torch

import config
import enjambre
import estados
import app
import visualizador


VEREDICTOS = {}

# El CIERRE se registra aparte: es de género REGRESIÓN (comprueba que el arnés
# no dejó residuos), no de género diagnóstico como W1–W9. Mezclarlo en el
# recuento daría "1/10 hipótesis" cuando las hipótesis son nueve.
REGRESIONES = {}


def titulo(clave, sub=""):
    print()
    print("=" * 78)
    print(clave)
    if sub:
        print(f"  {sub}")
    print("=" * 78)


def anotar(clave, ok, detalle=""):
    """Registra el veredicto para el resumen final."""
    VEREDICTOS[clave] = (ok, detalle)
    print(f"  → {clave}: {'PASA' if ok else 'FALLA'}"
          f"{'  ' + detalle if detalle else ''}")


def anotar_regresion(clave, ok, detalle=""):
    """Igual que anotar, pero fuera del recuento de hipótesis."""
    REGRESIONES[clave] = (ok, detalle)
    print(f"  → {clave}: {'PASA' if ok else 'FALLA'}"
          f"{'  ' + detalle if detalle else ''}")


def vaciar(q):
    """Drena una cola entera y devuelve lo que había. Sirve tanto para leer lo
    publicado como para dejar el canal limpio entre hipótesis."""
    sobras = []
    while True:
        try:
            sobras.append(q.get_nowait())
        except queue.Empty:
            return sobras


def token():
    """Token vigente, o un marcador legible si el atributo aún no existe. No
    usa un default numérico: un 0 de relleno se confundiría con un token real
    de valor 0 y haría pasar W1 por accidente."""
    return getattr(estados.app, "token_visual", "<no existe token_visual>")


def cache():
    """Caché de época efectiva (D51), o marcador si aún no existe."""
    return getattr(app, "_ultima_epoca_efectiva",
                   "<no existe _ultima_epoca_efectiva>")


def esperado(valor, delta):
    """Suma delta solo si el observado es un entero; si no, dice que no se
    puede calcular. Evita que la ausencia del atributo reviente el arnés antes
    de haber podido reportarla."""
    return valor + delta if isinstance(valor, int) else "<no calculable>"


def solicitar():
    """Llama a app.solicitar_visual() y devuelve la excepción que salió, o
    None si no salió ninguna. Que la función no exista todavía se devuelve como
    un AttributeError, para que las hipótesis lo vean como cualquier otro fallo
    en vez de abortar el arnés en la primera."""
    fn = getattr(app, "solicitar_visual", None)
    if fn is None:
        return AttributeError("app.solicitar_visual no existe todavía")
    try:
        fn()
        return None
    except Exception as e:
        return e


def sd(marca):
    """state_dict sintético: un objeto distinto por cada (modelo, época), para
    poder comprobar la elección del clamp por IDENTIDAD."""
    return {"__marca__": marca}


def modelo_sintetico(id_modelo, epocas, arq):
    """Los cuatro campos que el ensamblado lee de un modelo del enjambre. No
    lleva 'red' ni 'optimizador' a propósito: si solicitar_visual los tocara,
    esto lo delataría con un KeyError."""
    return {
        "id": id_modelo,
        "etiqueta": f"S{id_modelo}",
        "arquitectura": arq,
        "snapshots": {k: sd(f"m{id_modelo}-e{k}") for k in epocas},
    }


def montar_escena(modelos, epoca, idx=0, seleccionado=None, imagen_none=False):
    """Deja motor y estados.app en la situación que solicitar_visual va a leer.
    Escribe directamente en motor porque el arnés está probando el ensamblado,
    no los caminos de la UI que llevan hasta él."""
    n = max(3, idx + 1)
    app.motor.modelos = modelos
    app.motor.imagenes_carrete = [torch.zeros(1, 28, 28) for _ in range(n)]
    if imagen_none:
        app.motor.imagenes_carrete[idx] = None
    app.motor.etiquetas_carrete = list(range(n))
    app.motor.imagen_activa_idx = idx
    app.motor.modelo_seleccionado = (modelos[0]["id"] if seleccionado is None
                                     else seleccionado)
    estados.app.epoca = epoca
    # La petición lee la época INSPECCIONADA del motor (D114), no la global:
    # sin esta línea el clamp miraría siempre la época 0 y W2, W3, W4 y W7
    # fallarían por el montaje, no por el mecanismo que dicen probar.
    app.motor.epoca_inspeccionada = epoca
    vaciar(visualizador.cola_peticiones)


estados.app.dispositivo = "cpu"

print("=" * 78)
print("Arnés §4.2.c.2 — ensamblado de la petición visual")
print(f"  solicitar_visual existe:       {hasattr(app, 'solicitar_visual')}")
print(f"  estados.app.token_visual:      {token()!r}")
print(f"  app._ultima_epoca_efectiva:    {cache()!r}")
print("=" * 78)


# ── W1 ──────────────────────────────────────────────────────────────────────

titulo("W1 — Token de vigencia (D50): valor inicial y sus dos subidas",
       "regenerar_enjambre y resetear incrementan, cada una por su cuenta")

t_ini = token()
print(f"  token inicial                    OBSERVADO {t_ini!r}   ESPERADO 0")

app.regenerar_enjambre()
t_reg = token()
print(f"  tras app.regenerar_enjambre()    OBSERVADO {t_reg!r}   ESPERADO 1")

estados.resetear()
t_res = token()
print(f"  tras estados.resetear()          OBSERVADO {t_res!r}   ESPERADO 2")

# Números ABSOLUTOS, no t_ini+1: W1 es el primer punto del arnés que toca el
# token y nada lo ha movido antes, así que 0/1/2 son verificables por sí
# solos. Comparar contra t_ini+1 pasaría con cualquier valor de arranque y
# dejaría sin denunciar un token que empezara en, digamos, -1 o None.
ok_w1 = (t_ini, t_reg, t_res) == (0, 1, 2)
print("  ROTO SI: uno de los dos puntos no incrementa — se vería el mismo "
      "número dos veces seguidas, y los paquetes en tránsito de un enjambre "
      "ya tirado se aplicarían como si fueran vigentes.")
anotar("W1 token inicial + los dos incrementos",
       ok_w1, f"{t_ini!r} → {t_reg!r} → {t_res!r}")

# La arquitectura de los modelos sintéticos sale del enjambre REAL que acaba de
# construir W1: así la petición que se ensambla es coherente con lo que
# reconstruir_desde_snapshot esperaría, aunque en §4.2.c.2 nadie reconstruya.
ARQ = app.motor.modelos[0]["arquitectura"]
print(f"  arquitectura tomada del enjambre real: filtros="
      f"{ARQ.get('filtros')}  ({len(app.motor.modelos)} modelos generados)")


# ── W2 ──────────────────────────────────────────────────────────────────────

titulo("W2 — Clamp D48, caso normal",
       "snapshots {0,1,2,3} con epoca=3 → época efectiva 3, y el state_dict "
       "que viaja es EL DE ESA ÉPOCA (identidad, no igualdad)")

m0 = modelo_sintetico(0, [0, 1, 2, 3], ARQ)
montar_escena([m0], epoca=3)
err = solicitar()
publicado = vaciar(visualizador.cola_peticiones)

print(f"  excepción                        OBSERVADO {err!r}   ESPERADO None")
print(f"  peticiones publicadas            OBSERVADO {len(publicado)}"
      f"   ESPERADO 1")

ok_w2 = err is None and len(publicado) == 1
if ok_w2:
    _, pet = publicado[0]
    entrada = pet.modelos[0]
    esperado_sd = m0["snapshots"][3]
    identidad = entrada.state_dict is esperado_sd
    marca = entrada.state_dict.get("__marca__")
    print(f"  epoca de la petición             OBSERVADO {pet.epoca}"
          f"   ESPERADO 3")
    print(f"  época efectiva en el caché       OBSERVADO {cache()!r}"
          f"   ESPERADO {{0: 3}}")
    print(f"  state_dict is snapshots[3]       OBSERVADO {identidad}"
          f"   ESPERADO True   (marca={marca!r}, esperada 'm0-e3')")
    ok_w2 = identidad and pet.epoca == 3 and cache() == {0: 3}
print("  ROTO SI: el clamp cogiera el snapshot equivocado — la marca diría "
      "'m0-e0' o 'm0-e2' y la identidad daría False aunque la época impresa "
      "en la petición fuera la correcta.")
anotar("W2 clamp caso normal: época y snapshot correctos", ok_w2)


# ── W3 ──────────────────────────────────────────────────────────────────────

titulo("W3 — Clamp D48, caso terminado",
       "snapshots {0,1,2} con epoca=5 → época efectiva 2, sin KeyError")

m0 = modelo_sintetico(0, [0, 1, 2], ARQ)
montar_escena([m0], epoca=5)
err = solicitar()
publicado = vaciar(visualizador.cola_peticiones)

print(f"  excepción                        OBSERVADO {err!r}   ESPERADO None")
print(f"  peticiones publicadas            OBSERVADO {len(publicado)}"
      f"   ESPERADO 1")

ok_w3 = err is None and len(publicado) == 1
if ok_w3:
    _, pet = publicado[0]
    entrada = pet.modelos[0]
    identidad = entrada.state_dict is m0["snapshots"][2]
    print(f"  época efectiva en el caché       OBSERVADO {cache()!r}"
          f"   ESPERADO {{0: 2}}")
    print(f"  state_dict is snapshots[2]       OBSERVADO {identidad}"
          f"   ESPERADO True   "
          f"(marca={entrada.state_dict.get('__marca__')!r}, esperada 'm0-e2')")
    ok_w3 = identidad and cache() == {0: 2}
print("  ROTO SI: sin clamp, esto lanza KeyError(5) — un modelo convergido "
      "cuyos snapshots purgó _purgar_snapshots_posteriores tumbaría la "
      "petición del enjambre entero, no solo su celda.")
anotar("W3 clamp caso terminado: sin KeyError, congelado en la última sana",
       ok_w3)


# ── W4 ──────────────────────────────────────────────────────────────────────

titulo("W4 — Clamp heterogéneo: la época efectiva es POR MODELO (D48)",
       "misma petición, uno con {0..5} y otro con {0,1,2}, epoca=5")

m0 = modelo_sintetico(0, [0, 1, 2, 3, 4, 5], ARQ)
m1 = modelo_sintetico(1, [0, 1, 2], ARQ)
montar_escena([m0, m1], epoca=5)
err = solicitar()
publicado = vaciar(visualizador.cola_peticiones)

print(f"  excepción                        OBSERVADO {err!r}   ESPERADO None")
print(f"  peticiones publicadas            OBSERVADO {len(publicado)}"
      f"   ESPERADO 1")

ok_w4 = err is None and len(publicado) == 1
if ok_w4:
    _, pet = publicado[0]
    marcas = [e.state_dict.get("__marca__") for e in pet.modelos]
    ident = (pet.modelos[0].state_dict is m0["snapshots"][5]
             and pet.modelos[1].state_dict is m1["snapshots"][2])
    print(f"  caché de épocas efectivas        OBSERVADO {cache()!r}"
          f"   ESPERADO {{0: 5, 1: 2}}")
    print(f"  marcas de los state_dict         OBSERVADO {marcas!r}"
          f"   ESPERADO ['m0-e5', 'm1-e2']")
    print(f"  ambas identidades correctas      OBSERVADO {ident}"
          f"   ESPERADO True")
    ok_w4 = ident and cache() == {0: 5, 1: 2}
print("  ROTO SI: una sola época global daría el MISMO valor a los dos — "
      "['m0-e2','m1-e2'] si clampara al mínimo común, o un KeyError en el "
      "modelo 1 si no clampara nada.")
anotar("W4 época efectiva independiente por modelo", ok_w4)


# ── W5 ──────────────────────────────────────────────────────────────────────

titulo("W5 — Guarda dura D48: snapshots vacío es RuntimeError del llamador",
       "el modelo roto es el id 1, y el mensaje tiene que nombrarlo")

m0 = modelo_sintetico(0, [0, 1, 2], ARQ)
m1 = modelo_sintetico(1, [], ARQ)
montar_escena([m0, m1], epoca=2)
err = solicitar()
publicado = vaciar(visualizador.cola_peticiones)

es_runtime = isinstance(err, RuntimeError)
nombra_id = es_runtime and "1" in str(err)
print(f"  tipo de excepción                OBSERVADO {type(err).__name__}"
      f"   ESPERADO RuntimeError")
print(f"  mensaje                          OBSERVADO {str(err)!r}")
print(f"  el mensaje nombra el id 1        OBSERVADO {nombra_id}"
      f"   ESPERADO True")
print(f"  peticiones publicadas            OBSERVADO {len(publicado)}"
      f"   ESPERADO 0")
ok_w5 = es_runtime and nombra_id and len(publicado) == 0
print("  ROTO SI: sin la guarda, max() sobre un dict vacío lanza ValueError "
      "con un mensaje que no dice de qué modelo se trata ('max() arg is an "
      "empty sequence'), y depurarlo con 8 modelos en pantalla sería ciego.")
anotar("W5 guarda dura de snapshots vacío, con el id en el mensaje", ok_w5)


# ── W6 ──────────────────────────────────────────────────────────────────────

titulo("W6 — Publicación: qué acaba dentro de cola_peticiones",
       "una sola tupla (ClaveVisual, PeticionVisual) —desde D76 la clave viaja "
       "entera, no el token suelto—, con el token vigente dentro de la clave y "
       "los campos tomados de motor. El hilo visual NO se arranca")

m0 = modelo_sintetico(0, [0, 1, 2], ARQ)
m1 = modelo_sintetico(1, [0, 1, 2], ARQ)
m2 = modelo_sintetico(2, [0, 1, 2], ARQ)
montar_escena([m0, m1, m2], epoca=2, idx=3, seleccionado=1)
t_vigente = token()
err = solicitar()
publicado = vaciar(visualizador.cola_peticiones)

print(f"  excepción                        OBSERVADO {err!r}   ESPERADO None")
print(f"  elementos en cola_peticiones     OBSERVADO {len(publicado)}"
      f"   ESPERADO 1")

ok_w6 = err is None and len(publicado) == 1
if ok_w6:
    item = publicado[0]
    es_tupla = isinstance(item, tuple) and len(item) == 2
    print(f"  el elemento es tupla de 2       OBSERVADO {es_tupla}"
          f"   ESPERADO True   (tipo={type(item).__name__})")
    if es_tupla:
        tk, pet = item
        es_peticion = isinstance(pet, visualizador.PeticionVisual)
        es_clave = isinstance(tk, visualizador.ClaveVisual)
        print(f"  segundo campo es PeticionVisual  OBSERVADO {es_peticion}"
              f"   ESPERADO True   (tipo={type(pet).__name__})")
        print(f"  primer campo es ClaveVisual      OBSERVADO {es_clave}"
              f"   ESPERADO True   (tipo={type(tk).__name__})")
        print(f"  token DENTRO de la clave         OBSERVADO "
              f"{getattr(tk, 'token', None)!r}   ESPERADO {t_vigente!r}"
              f"  (el vigente)")
        print(f"  imagen_idx                       OBSERVADO "
              f"{getattr(pet, 'imagen_idx', None)!r}   ESPERADO 3")
        print(f"  clase_objetivo                   OBSERVADO "
              f"{getattr(pet, 'clase_objetivo', None)!r}   ESPERADO 3"
              f"  (etiquetas_carrete[3], D35)")
        print(f"  modelo_seleccionado              OBSERVADO "
              f"{getattr(pet, 'modelo_seleccionado', None)!r}   ESPERADO 1")
        print(f"  len(modelos)                     OBSERVADO "
              f"{len(getattr(pet, 'modelos', ()))}   ESPERADO "
              f"{len(app.motor.modelos)}")
        imagen_ok = (getattr(pet, 'imagen', None)
                     is app.motor.imagenes_carrete[3])
        print(f"  imagen is carrete[3]             OBSERVADO {imagen_ok}"
              f"   ESPERADO True")
        ok_w6 = (es_peticion and es_clave and tk.token == t_vigente
                 and pet.imagen_idx == 3
                 and pet.clase_objetivo == 3 and pet.modelo_seleccionado == 1
                 and len(pet.modelos) == len(app.motor.modelos) and imagen_ok)
    else:
        ok_w6 = False
print("  ROTO SI: la clave viajara DENTRO del NamedTuple de la petición (contra "
      "D47(d), que la mantiene fuera para que el hilo la transporte sin "
      "interpretarla) se vería un solo objeto en la cola en vez de una tupla de "
      "dos; si se publicara celda a celda, len(publicado) sería 3 y no 1.")
anotar("W6 forma y contenido de lo publicado", ok_w6)


# ── W7 ──────────────────────────────────────────────────────────────────────

titulo("W7 — Slot único del caché (D51): la segunda llamada SOBRESCRIBE",
       "ids distintos en cada llamada, para que acumular se vea como 4 claves")

a0 = modelo_sintetico(0, [0, 1, 2, 3], ARQ)
a1 = modelo_sintetico(1, [0, 1, 2, 3], ARQ)
montar_escena([a0, a1], epoca=3)
err_1 = solicitar()
cache_1 = dict(cache()) if isinstance(cache(), dict) else cache()
vaciar(visualizador.cola_peticiones)
print(f"  caché tras la 1ª llamada         OBSERVADO {cache_1!r}"
      f"   ESPERADO {{0: 3, 1: 3}}")

b7 = modelo_sintetico(7, [0, 1], ARQ)
b8 = modelo_sintetico(8, [0, 1], ARQ)
montar_escena([b7, b8], epoca=9)
err_2 = solicitar()
cache_2 = cache()
print(f"  caché tras la 2ª llamada         OBSERVADO {cache_2!r}"
      f"   ESPERADO {{7: 1, 8: 1}}")
print(f"  nº de claves                     OBSERVADO "
      f"{len(cache_2) if isinstance(cache_2, dict) else '<n/a>'}"
      f"   ESPERADO 2")
vaciar(visualizador.cola_peticiones)

ok_w7 = (err_1 is None and err_2 is None
         and cache_1 == {0: 3, 1: 3} and cache_2 == {7: 1, 8: 1})
print("  ROTO SI: el caché se actualizara con update() en vez de sustituirse "
       "entero, quedarían las 4 claves {0,1,7,8} y §4.2.c.3 leería épocas de "
       "un enjambre que ya no existe.")
anotar("W7 caché de un solo slot, sobrescrito entero", ok_w7)


# ── W8 ──────────────────────────────────────────────────────────────────────

titulo("W8 — D52: imagen del carrete a None no es una excepción",
       "no hay nada que dibujar: no se publica, no se lanza, se avisa")

m0 = modelo_sintetico(0, [0, 1, 2], ARQ)
montar_escena([m0], epoca=2, idx=1, imagen_none=True)
print(f"  imagenes_carrete[1]              OBSERVADO "
      f"{app.motor.imagenes_carrete[1]!r}   ESPERADO None")
err = solicitar()
publicado = vaciar(visualizador.cola_peticiones)

print(f"  excepción                        OBSERVADO {err!r}   ESPERADO None")
print(f"  peticiones publicadas            OBSERVADO {len(publicado)}"
      f"   ESPERADO 0")
ok_w8 = err is None and len(publicado) == 0
print("  ROTO SI: sin la guarda, la petición viajaría con imagen=None y el "
      "hilo visual la reventaría dentro de calcular_paquete, con las 8 celdas "
      "vacías y un traceback por modelo en consola.")
anotar("W8 carrete vacío: ni publica ni lanza", ok_w8)


# ── W9 ──────────────────────────────────────────────────────────────────────

titulo("W9 — Camino compuesto: reiniciar_enjambre sube el token en 2",
       "y eso es CORRECTO: regenerar_enjambre y resetear son correctas cada "
       "una por su cuenta, y el token solo se compara por igualdad")

# La guarda de reiniciar_enjambre (app.py:140-144) aborta si el hilo sigue vivo
# o si el estado no es PAUSED/CONVERGED. Sin dejar la escena en PAUSED con el
# hilo en None, la función retornaría temprano y W9 mediría la guarda en vez
# del doble incremento. El estado se pone directo porque IDLE→PAUSED no es una
# transición nombrada legal, y aquí el objeto de la prueba no es la máquina de
# estados sino el recorrido del token.
app.motor.hilo = None
estados.app.estado = estados.PAUSED
print(f"  estados.app.estado (previo)      OBSERVADO {estados.app.estado!r}"
      f"   ESPERADO 'PAUSED'  (si no, la guarda aborta y el token no sube)")
print(f"  app.motor.hilo (previo)          OBSERVADO {app.motor.hilo!r}"
      f"   ESPERADO None      (si no, retorna con MSG_HILO_OCUPADO)")

t_antes = token()
app.reiniciar_enjambre()
t_despues = token()
estado_final = estados.app.estado

print(f"  token antes                      OBSERVADO {t_antes!r}")
print(f"  token después                    OBSERVADO {t_despues!r}"
      f"   ESPERADO {esperado(t_antes, 2)!r}")
print(f"  estado tras la llamada           OBSERVADO {estado_final!r}"
      f"   ESPERADO 'IDLE'    (demuestra que el camino se recorrió entero)")
print("  POR QUÉ 2 Y NO 1: reiniciar_enjambre llama a regenerar_enjambre "
      "(+1, D50) y luego a estados.reiniciar() → resetear() (+1, D50). "
      "Ninguna de las dos puede depender de quién la llame para ser correcta, "
      "y como el token es monótono y solo se compara por igualdad, dos saltos "
      "invalidan exactamente lo mismo que uno.")
ok_w9 = t_despues == esperado(t_antes, 2) and estado_final == estados.IDLE
print("  ROTO SI: se esperara 1 aquí, se denunciaría como defecto algo que no "
      "lo es. Un 0 significaría que la guarda abortó y la prueba no midió "
      "nada del doble incremento.")
anotar("W9 doble incremento por el camino compuesto (invariante conocida)",
       ok_w9, f"{t_antes!r} → {t_despues!r}")


# ── CIERRE ──────────────────────────────────────────────────────────────────

titulo("CIERRE", "sin residuos en las colas y sin hilos vivos: este arnés no "
       "arranca el hilo visual en ningún momento")

sobras_pet = vaciar(visualizador.cola_peticiones)
sobras_paq = vaciar(visualizador.cola_paquetes)
ajenos = [t.name for t in threading.enumerate()
          if t is not threading.main_thread()]
print(f"  residuos en cola_peticiones      OBSERVADO {len(sobras_pet)}"
      f"   ESPERADO 0")
print(f"  residuos en cola_paquetes        OBSERVADO {len(sobras_paq)}"
      f"   ESPERADO 0")
print(f"  visualizador.hilo_visual         OBSERVADO "
      f"{visualizador.hilo_visual!r}   ESPERADO None")
print(f"  hilos vivos además del principal OBSERVADO {ajenos!r}"
      f"   ESPERADO []")
ok_cierre = (not sobras_pet and not sobras_paq and not ajenos
             and visualizador.hilo_visual is None)
print("  ROTO SI: quedaran peticiones sin leer, alguna hipótesis habría "
      "publicado de más; un hilo vivo aquí significaría que §4.2.c.2 arrancó "
      "algo, y esta subtarea no debe arrancar ni parar nada.")
anotar_regresion("CIERRE colas limpias y sin hilos", ok_cierre)


# ── Resumen ─────────────────────────────────────────────────────────────────

print()
print("=" * 78)
print("RESUMEN")
print("=" * 78)
for clave, (ok, detalle) in VEREDICTOS.items():
    print(f"  [{'PASA' if ok else 'FALLA':5}] {clave}"
          f"{'  — ' + detalle if detalle else ''}")
for clave, (ok, detalle) in REGRESIONES.items():
    print(f"  [{'PASA' if ok else 'FALLA':5}] {clave}  (regresión)"
          f"{'  — ' + detalle if detalle else ''}")
n_ok = sum(1 for ok, _ in VEREDICTOS.values() if ok)
n_reg = sum(1 for ok, _ in REGRESIONES.values() if ok)
total_ok = (n_ok == len(VEREDICTOS)) and (n_reg == len(REGRESIONES))
print()
print(f"  VEREDICTO GLOBAL: {'TODAS PASAN' if total_ok else 'HAY FALLOS'}"
      f"  ({n_ok}/{len(VEREDICTOS)} hipótesis"
      f" + {n_reg}/{len(REGRESIONES)} regresión)")
print("=" * 78)

# El código de salida TIENE que reflejar el veredicto. Sin esta línea el arnés
# salía con 0 aunque hubiera fallos, que es una trampa para quien lo corra
# después: el resumen decía HAY FALLOS y el proceso decía que todo bien.
raise SystemExit(0 if total_ok else 1)
