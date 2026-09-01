# CLAUDE.md — TalleCNN

## Qué es este proyecto

TalleCNN es la tercera herramienta de la suite SuiteRNA a la que pertenecen también TalleRNA y TalleRNAmulti. Este es P3 en el roadmap.
Visualizador de enjambre de redes neuronales convolucionales con entrenamiento
en tiempo real, Grad-CAM en vivo y galería de feature maps animados.

Stack: Python 3.11 · PyTorch 2.5.1+cu121 · Dear PyGui 2.3.1 · conda
Entorno conda: `tallecnn` — **NO está activado** en el shell de una sesión
nueva. Usar `conda run -n tallecnn python ...` o el intérprete del entorno por
ruta absoluta. Si el intérprete no aparece, parar y reportarlo: nunca ejecutar
con el python del sistema ni instalar nada.
Hardware primario: CPU o RTX 3060 (o 3050) (CUDA 12.1)
Sistema operativo: Ubuntu o Pop!_OS, pero debe correr sin problemas en otros.

## Documentos de referencia

Lee estos cuatro antes de cualquier tarea. **Cada uno manda sobre una cosa
distinta**, y confundirlos produce auditorías con falsos positivos:

- `PROGRESO.md` — qué se decidió, por qué y con qué evidencia. **Manda sobre
  cualquier cosa tocada por las decisiones D16–D63.** También registra los
  bugs abiertos y los riesgos pedagógicos.
- `TalleCNNspec.md` — cómo funciona el sistema hoy. Autoridad sobre el
  **comportamiento**, no sobre las decisiones. Lleva correcciones marcadas
  `⚠️` in situ y hay que leerlas (ver la regla de auditoría más abajo).
- `TalleCNN_Plan.md` — qué está hecho y qué falta, etapa a etapa, con el
  desglose en subtareas.
- `CLAUDE.md` (este archivo) — orientación de arranque. **Apunta, no
  contiene**: si algo de aquí contradice a los otros tres, ellos tienen razón.

## Estado actual

Milestones 1, 2 y 3 cerrados. De la Etapa 4 están **cerradas por completo
§4.0 (orquestación), §4.1 (Grad-CAM) y §4.2 (hilo asíncrono de
visualización)**, esta última incluyendo §4.2.c.3 en sus **dos mitades**: el
arreglo de la carrera del ensamblado (§4.2.c.3.0 — I14 y D58) y el cableado
del hilo visual (§4.2.c.3.1 — D54–D63).

**El pipeline asíncrono de visualización funciona de extremo a extremo.** La
aplicación arranca, entrena, y los diccionarios de modelo reciben Grad-CAM
real época a época en `grad_cam_actual`, `grad_cam_epoca`, `feature_maps` y
`feature_maps_epoca`. **Pero NO SE PINTA NADA todavía**: hoy eso solo se ve
por consola.

> La consola imprime una línea por paquete con `cam_max_bruto` y
> `degenerada`. Es **instrumentación temporal**, marcada como tal en `app.py`,
> y **se retira en §4.3** cuando el panel dibuje lo mismo. El aviso de celdas
> fallidas, en cambio, es permanente y se queda.

**Siguiente: §4.3 — Panel 1**, desglosada en el plan en §4.3.a (una sola celda
pintada), §4.3.b (la rejilla del enjambre) y §4.3.c (los adornos por celda).
§4.3 **no cambia el mecanismo del canal visual**: lee esos cuatro campos y los
dibuja. Sí toca `app.py` y `visualizador.py`, pero solo para saldar las dos
deudas que el plan le enumera — retirar la instrumentación de consola e
instrumentar `calcular_paquete` para medir de verdad su coste.

Dónde está cada cosa, para no duplicarla aquí:

- **Decisiones vigentes: D16–D63**, en `PROGRESO.md`. No son material a
  decidir, son restricciones de partida — leerlas antes de proponer diseño.
- **Mecanismo del canal visual**: `TalleCNNspec.md` §13.5 (ciclo completo de
  una petición, del disparo a la aplicación) y §13.6 (cierre ordenado de los
  dos hilos).
- **Desglose de §4.3 y las deudas que hereda**: `TalleCNN_Plan.md`, §4.3.
- **Riesgos pedagógicos RP01–RP04**, en `PROGRESO.md`: configuraciones que
  corren limpio pero pueden enseñar algo falso — género distinto del de la
  deuda técnica de `NOTAS DIFERIDAS`. **RP04 es el que más afecta a §4.3**: lo
  que delata a una red sin entrenar es `cam_max_bruto`, no la bandera
  `degenerada`, que no se dispara ni en la época 0.

Directorio de experimentos desechables: `experimentos/`

## Estructura de archivos del proyecto
TalleCNN/
    ├── TalleCNNspec.md
    ├── TalleCNN_Plan.md
    ├── PROGRESO.md
    ├── CLAUDE.md
    ├── README.md
    ├── environment.yml
    ├── config.py             ← constantes globales, sin lógica
    ├── estados.py            ← máquina de estados IDLE/RUNNING/PAUSED/CONVERGED
    ├── app.py                ← ORQUESTACIÓN. Dueño del motor (datasets,
    │                           loaders, carrete, enjambre) y del hilo de
    │                           entrenamiento. Ensambla y publica la petición
    │                           visual, aplica el paquete que vuelve a los
    │                           dicts de modelo, y cierra los dos hilos.
    │                           Es el archivo que §4.3 va a tocar.
    ├── ui.py                 ← construcción de la interfaz Dear PyGui
    ├── main.py               ← punto de entrada, render loop
    ├── datos.py              ← descarga/caché de datasets, DataLoaders, carrete
    ├── modelo.py             ← TalleCNN(nn.Module), arquitectura parametrizada
    ├── enjambre.py           ← generación del enjambre, entrenamiento, criterios
    ├── gradcam.py            ← Grad-CAM y feature maps. Autocontenido: solo
    │                           numpy, torch y typing, sin saber del proyecto.
    ├── visualizador.py       ← hilo visual y su canal de dos colas
    │                           (cola_peticiones / cola_paquetes); reconstruye
    │                           el modelo desde snapshot y calcula el paquete.
    ├── visual.py             ← LUTs viridis/inferno, logo
    ├── benchmark.py          ← script de benchmarking de hardware (§3.5)
    ├── benchmark_reporte.md
    ├── benchmark_resultados.json
    ├── Recursos/             ← assets (logo, etc.)
    ├── datos/                ← caché local de datasets descargados
    └── experimentos/         ← sandbox desechable, no va a producción

## Frontera de dependencias

No es estilo: cada una cierra un modo de fallo concreto, documentado en
`PROGRESO.md`.

- `ui.py` → `app.py` → `estados.py`. **Nunca al revés.**
- `estados.py` no importa `torch` ni `dearpygui` (D44). Eso es lo que permite
  ejercer la máquina de estados y `procesar_eventos()` sin abrir ventana.
- `visualizador.py` **no importa `app`** (D41): recibe peticiones
  autocontenidas. La dirección `app → visualizador` sí es legal.
- El **hilo de entrenamiento** nunca toca `dpg` ni escribe en `estados.app`
  (D31): publica en `cola_eventos` y es el hilo principal quien transiciona.
- El **hilo visual** no escribe en ninguna estructura de la aplicación (D47):
  devuelve un `PaqueteVisual` inmutable en `cola_paquetes`, y lo aplica el
  hilo principal.

## Reglas de trabajo

- Una subtarea a la vez. No combinar tareas de distintas secciones del plan.
- Mostrar diff antes de aplicar cualquier edición a un archivo existente.
- Verificar que el cambio aterrizó en disco después de cada edición.
- No tocar archivos fuera del alcance explícito de la tarea.
- Cuando un archivo es nuevo, generarlo. Cuando se trata de edición, escribir el prompt para CC en VSC.
- Cuando se use CC indicar cambios necesarios en el modelo, plan first o think hard según se necesite.
- Cuando una tarea requiera decisión de diseño no resuelta, preguntar
  antes de asumir.
- **La documentación se escribe cuando una subtarea CIERRA**, no cuando
  termina una sesión, y **sus commits van separados de los de código**. Lo
  normal en una subtarea es varios commits de código y, al cerrarla, los de
  documentación aparte; si la documentación se reparte entre `PROGRESO.md`, la
  spec y el plan, cada documento va en su propio commit. Un commit que mezcle
  código y documentación esconde el estado del código en un diff de prosa.
- **Ningún commit lleva trailers** de ninguna clase, en particular
  `Co-Authored-By` (D53).
- `TalleCNNspec.md` contiene correcciones marcadas `⚠️` in situ,
  posteriores al texto base, que documentan dónde la implementación real
  difiere de (y corrige a) la especificación original. Auditar el código
  contra el texto base sin leer las marcas `⚠️` genera falsos positivos
  de deriva — verificar siempre si ya existe una corrección anotada antes
  de reportar una discrepancia como nueva.
- El hilo visual (Grad-CAM y feature maps) nunca escribe estado global ni toca
  la red que se está entrenando: reconstruye el modelo desde un snapshot y
  trabaja sobre esa copia en `.eval()`. Solo publica en **`cola_paquetes`** —el
  canal de vuelta; el de ida es `cola_peticiones`— y solo lee copias: nunca
  `estados.app`, nunca `modelo_dict["red"]` en vivo (D20, D41, D47,
  `PROGRESO.md`).

## Convenciones

- **Idioma del código: español.** Variables, funciones y clases en español,
  con dos excepciones: lo que **impone una API externa** (`forward`, `main`,
  `_worker_init_fn`) y los **términos técnicos sin forma compacta en español**
  (`hook`, `flatten`, `log`, `sync`). El patrón habitual es **híbrido** —raíz
  española más término técnico incrustado—: `calcular_grad_cam`,
  `extraer_feature_maps`, `preparar_loaders`, `mapa_a_rgba_gris`. Es el patrón
  a imitar.
  Medido sobre las 143 funciones y clases de producción: **133 tienen raíz
  española** y las 10 restantes caen en las dos excepciones. El número sale de
  **clasificar los 143 nombres a mano**; una regex dio 40 % de "inglés o
  ambiguo" y era falso — no rehacer la cuenta así.
- Comentario al inicio de cada archivo sobre su papel en el proyecto
- Comentario como párrafo al inicio de cada función importante
- Idioma de comentarios y commits: español
- Colores siempre como tuplas (R, G, B, A) con valores 0–255
- Constantes globales en `config.py`, nunca hardcodeadas en otros archivos
- `pathlib.Path` para todos los paths — nunca strings con separadores
