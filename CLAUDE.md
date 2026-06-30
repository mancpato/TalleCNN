# CLAUDE.md — TalleCNN

## Qué es este proyecto

TalleCNN es la tercera herramienta de la suite SuiteRN a la que pertenecen también TalleRNA y TalleRNAmulti. Este es P3 en el roadmap.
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

Etapa 0 — Familiarización Dear PyGui (en curso)
Directorio de experimentos desechables: `experimentos/`
Milestone 1 pendiente.

## Estructura de archivos del proyecto
TalleCNN/
    ├── TalleCNNspec.md
    ├── TalleCNN_Plan.md
    ├── PROGRESO.md
    ├── CLAUDE.md
    ├── environment.yml
    ├── experimentos/        ← sandbox desechable, no va a producción
    └── (src vendrá en Etapa 1)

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

## Convenciones

- Idioma del código: inglés para nombres de variables y funciones, a menos que haya versión compacta adecuada en español.
- Comentario al inicio de cada archivo sobre su papel en el proyecto
- Comentario como párrafo al inicio de cada función importante
- Idioma de comentarios y commits: español
- Colores siempre como tuplas (R, G, B, A) con valores 0–255
- Constantes globales en `config.py`, nunca hardcodeadas en otros archivos
- `pathlib.Path` para todos los paths — nunca strings con separadores