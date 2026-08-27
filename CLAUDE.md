# CLAUDE.md — TalleCNN

## Qué es este proyecto

TalleCNN es la tercera herramienta de la suite SuiteRNA a la que pertenecen también TalleRNA y TalleRNAmulti. Este es P3 en el roadmap.
Visualizador de enjambre de redes neuronales convolucionales con entrenamiento
en tiempo real, Grad-CAM en vivo y galería de feature maps animados.

Stack: Python 3.11 · PyTorch 2.5.1+cu121 · Dear PyGui 2.3.1 · conda
Entorno conda: `tallecnn`
Hardware primario: CPU o RTX 3060 (o 3050) (CUDA 12.1)
Sistema operativo: Ubuntu o Pop!_OS, pero debe correr sin problemas en otros.

## Documentos de referencia

Lee estos archivos antes de cualquier tarea:
- `TalleCNNspec.md` — especificación completa (fuente de verdad)
- `TalleCNN_Plan.md` — plan de desarrollo por etapas y milestones
- `PROGRESO.md` — estado actual, bugs y decisiones tomadas

## Estado actual

Milestones 1, 2 y 3 cerrados. En curso Etapa 4 — Hilo asíncrono y Panel 1.
§4.0 (Orquestación), §4.1.a (`gradcam.py`, verificado en consola sin UI),
§4.1.b (inspección visual de heatmaps a PNG), §4.2.a, §4.2.b
(`visualizador.py`, paquete visual sin hilos), §4.2.b.1 y §4.2.c.0 (D44,
`estados.py` sin Dear PyGui) cerradas — ver `PROGRESO.md`, "Decisiones de
Etapa 4 (D16–D28)", D33–D38, D39–D40 y "§4.2.c.0 — D44".
Siguiente: §4.2.c (hilo asíncrono de visualización).
Las decisiones que gobiernan §4.2.c ya están tomadas: **D41, D42 y D43**
(en `PROGRESO.md`) más **D44**, recién cerrada. Leerlas antes de proponer
diseño — no son material a decidir, son restricciones de partida.
Directorio de experimentos desechables: `experimentos/`
`PROGRESO.md` tiene además una sección `OBSERVACIONES DE RIESGO PEDAGÓGICO`
(RP01–RP03): configuraciones que corren limpio pero pueden enseñar algo
falso — género distinto del de la deuda técnica de `NOTAS DIFERIDAS`.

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
    ├── ui.py                 ← construcción de la interfaz Dear PyGui
    ├── main.py               ← punto de entrada, render loop
    ├── datos.py              ← descarga/caché de datasets, DataLoaders, carrete
    ├── modelo.py             ← TalleCNN(nn.Module), arquitectura parametrizada
    ├── enjambre.py           ← generación del enjambre, entrenamiento, criterios
    ├── visual.py             ← LUTs viridis/inferno, logo
    ├── benchmark.py          ← script de benchmarking de hardware (§3.5)
    ├── benchmark_reporte.md
    ├── benchmark_resultados.json
    ├── Recursos/             ← assets (logo, etc.)
    ├── datos/                ← caché local de datasets descargados
    └── experimentos/         ← sandbox desechable, no va a producción

## Reglas de trabajo

- Una subtarea a la vez. No combinar tareas de distintas secciones del plan.
- Mostrar diff antes de aplicar cualquier edición a un archivo existente.
- Verificar que el cambio aterrizó en disco después de cada edición.
- No tocar archivos fuera del alcance explícito de la tarea.
- Cuando un archivo es nuevo, generarlo. Cuando se trata de edición, escribir el prompt para CC en VSC.
- Cuando se use CC indicar cambios necesarios en el modelo, plan first o think hard según se necesite.
- Cuando una tarea requiera decisión de diseño no resuelta, preguntar
  antes de asumir.
- Al final de cada sesión, siempre actualizar PROGRESO y hacer commit.
- `TalleCNNspec.md` contiene correcciones marcadas `⚠️` in situ,
  posteriores al texto base, que documentan dónde la implementación real
  difiere de (y corrige a) la especificación original. Auditar el código
  contra el texto base sin leer las marcas `⚠️` genera falsos positivos
  de deriva — verificar siempre si ya existe una corrección anotada antes
  de reportar una discrepancia como nueva.
- El hilo visual (Grad-CAM y feature maps, Etapa 4) nunca escribe estado
  global ni toca la red que se está entrenando: reconstruye el modelo
  desde un snapshot y trabaja sobre esa copia en `.eval()`. Solo escribe
  en `cola_ui` y solo lee copias — nunca `estados.app`, nunca
  `modelo_dict["red"]` en vivo (D20, `PROGRESO.md`).

## Convenciones

- Idioma del código: inglés para nombres de variables y funciones, a menos que haya versión compacta adecuada en español.
- Comentario al inicio de cada archivo sobre su papel en el proyecto
- Comentario como párrafo al inicio de cada función importante
- Idioma de comentarios y commits: español
- Colores siempre como tuplas (R, G, B, A) con valores 0–255
- Constantes globales en `config.py`, nunca hardcodeadas en otros archivos
- `pathlib.Path` para todos los paths — nunca strings con separadores