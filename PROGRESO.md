# PROGRESO: TalleCNN
## Visualizador de Enjambre de Redes Neuronales Convolucionales

**Última actualización**: 2026-06-30
**Etapa actual**: Etapa 1 completada — próximo: Milestone 2 y Etapa 2
**Estado general**: Etapas 0 y 1 completas. Infraestructura base funcional
(config, estados, ui, main). Pendiente: Milestone 2 de verificación y
comienzo de Etapa 2 (motor de datos).

---

## ETAPAS COMPLETADAS

### §0.1 — Ventana básica y layout de paneles ✅
`experimentos/01_layout.py`
- Cuatro paneles con proporciones 60/40 horizontal, 65/35 vertical
- Barra global de 60px en la parte superior
- Tema claro: fondo `#f0f4f8`, bordes `#c8d0d8`
- Resize funcional con mínimo 1100×720
- Scroll eliminado con `ItemSpacing=(0,0)` y `WindowPadding=(0,0)`
  en ventana raíz

### §0.2 — Tema visual y paletas ✅
`experimentos/02_tema.py`
- Tema claro global via `dpg.create_theme()` con colores base,
  controles (botón, slider, checkbox) y headers
- Todas las paletas de §11 definidas como constantes RGBA:
  §11.1 Kernel (3 colores), §11.2 Filtros (4), §11.3 Profundidad (6),
  §11.4 Pooling (3), §11.5 Variantes (8)
- Colores de estado: `COLOR_DIVERGENTE` #E24B4A, `COLOR_J_ESTRELLA` #cc0000
- Zona de notificación §9.4 prototipada: fondo amarillo suave
  `(255,248,225,230)`, texto `#555555`; `bind_item_theme` aplicado
  correctamente sobre `child_window` (no sobre group interior)
- Logo TalleCNN cargado como imagen PNG (`Recursos/logo_tallecnn.png`,
  675×106 px con fondo transparente), escalado a altura de barra,
  posicionado al extremo derecho con `add_image`

### §0.3 — Texturas y colormaps ✅
`experimentos/03_texturas.py`
- Textura 28×28 RGBA float32 registrada con `add_raw_texture`,
  actualizada con `set_value` sin reiniciar la app
- LUTs `viridis` e `inferno` implementadas como arrays `(256,4)`
  float32 interpoladas desde puntos de control canónicos de matplotlib
  (sin dependencia de matplotlib en runtime)
- Aplicación vectorizada de LUT: `lut[indices]` sobre array 28×28 →
  RGBA aplanado listo para `set_value`
- Franjas de verificación 256×30 px para ambas LUTs
- Medición de tiempo con `time.perf_counter()`: LUT + set_value
  en < 1 ms para arrays 28×28

### §0.4 — Hilo asíncrono ✅
`experimentos/04_hilo.py`
- Hilo productor daemon con `threading.Thread`: genera datos cada 0.5s,
  los mete en `queue.Queue(maxsize=4)` con `put(timeout=0.5)` bloqueante
- Render loop consumidor con `while dpg.is_dearpygui_running()` +
  `queue.get_nowait()` — nunca bloquea el hilo principal
- Flag de parada `threading.Event` verificado en bucle de pausa y antes
  de cada `put`; flag de pausa con espera granular de 0.1s
- Botones Iniciar/Pausar/Detener con habilitación/deshabilitación correcta
- `set_exit_callback` → `flag_parada.set()` + `join(timeout=2.0)`:
  cerrar la ventana termina el hilo limpiamente
- Verificado: "Dropped" siempre 0; "En cola" nunca supera 4;
  Detener + Iniciar funciona sin reiniciar la app

### §0.5 — Controles interactivos ✅
`experimentos/05_controles.py`
- **Patrón 1** — `configure_item(tag, enabled=False/True)` sobre lista
  de tags; controles deshabilitados no disparan callbacks
- **Patrón 2** — Slider int con `item_handler_registry` +
  `add_item_deactivated_after_edit_handler` + `bind_item_handler_registry`;
  callback solo al soltar, no en cada frame
- **Patrón 3** — Checkboxes con `callback=` inmediato; estado
  independiente por widget
- **Patrón 4** — `add_combo` con `default_value` y `callback=` inmediato
- **Patrón 5** — Slider float con doble callback: `callback=` para
  display en tiempo real + handler `deactivated_after_edit` para acción
  al soltar; ambos coexisten sin interferir

### §1 — Infraestructura base ✅
`config.py`, `estados.py`, `ui.py`, `main.py`
- **`config.py`**: constantes globales definitivas — rutas (`RAIZ_PROYECTO`,
  `RUTA_LOGO`, etc.), layout (BARRA_H, proporciones, tags de paneles),
  colores del tema claro, paletas completas de los 5 módulos (§11),
  parámetros de hardware (CPU máx 4, GPU máx 8), lista de datasets
- **`estados.py`**: máquina de estados IDLE/RUNNING/PAUSED/CONVERGED;
  transiciones nombradas (`iniciar_entrenamiento`, `detener`, `continuar`,
  `converger`, `reiniciar`, `resetear`); sistema de notificaciones temporales
  con expiración por tiempo (`notificar`, `actualizar_notificacion`)
- **`ui.py`**: interfaz completa — barra global con logo PNG posicionado a
  la derecha, 4 paneles con proporciones reales, Panel 3 con botón principal
  (etiqueta dinámica por estado) + botón secundario "Reiniciar"
  (visible solo en PAUSED/CONVERGED) + slider épocas máx. con handler
  `deactivated_after_edit`, zona de notificación en Panel 4, resize
  funcional con recálculo de proporciones en cada evento
- **`main.py`**: render loop manual (`while is_dearpygui_running`) con
  `actualizar_notificacion()` en cada frame; viewport con callback de
  resize enlazado a `ui.recalcular_paneles`

---

## DECISIONES DE IMPLEMENTACIÓN (adicionales a las del Plan)

- **Tema claro** (no oscuro): el Plan §0.1 menciona fondo `#1a1a2e`
  (oscuro), pero se adoptó tema claro `#f0f4f8` coherente con
  TalleRNA y TalleRNAmulti. Decisión confirmada y definitiva.
- **Logo como imagen PNG**: el Plan §0.2 propone dos `add_text`
  consecutivos. Se optó por cargar `Recursos/logo_tallecnn.png`
  (generado externamente con tipografía bold) via `add_static_texture`
  + `add_image`. Más robusto multiplataforma que depender de fuentes
  del sistema.
- **Notificaciones §9.4**: en Dear PyGui, `ChildBg` solo afecta a
  `child_window`, no a `group`. El `bind_item_theme` debe aplicarse
  al `child_window` contenedor.
- **Render loop manual para consumidor de cola**: `set_frame_callback(N, fn)`
  solo se dispara en el frame N — no es permanente. Para consumir la cola
  en cada frame se usa `while dpg.is_dearpygui_running(): fn(); render_frame()`.
- **LUTs sin matplotlib en runtime**: los 9 puntos de control de viridis
  e inferno están hardcodeados desde la fuente de matplotlib; `np.interp`
  produce la tabla de 256 entradas al arrancar.
- **`item_handler_registry` para handlers de ítem**: en DPG, los handlers
  (`deactivated_after_edit`, `clicked`, etc.) no pueden ponerse con
  `parent=tag_del_widget`. Requieren un `item_handler_registry` como
  contenedor y `bind_item_handler_registry(tag_widget, registry)`.
- **Constantes de paleta listas para `config.py`**: las tuplas RGBA
  de `02_tema.py` se copiarán sin cambios a `config.py` en Etapa 1.

---

## PENDIENTE INMEDIATO

- **Milestone 2** — verificar criterios de aceptación de Etapa 1:
  layout correcto, máquina de estados funcional, notificaciones,
  resize, paletas en `config.py`
- **Etapa 2** — motor de datos: datasets (Fashion-MNIST, MNIST,
  EMNIST-Letters, SVHN), DataLoaders, normalización, carrete de lotes

---

## PENDIENTE (Etapas 1–6)

Ver `TalleCNN_Plan.md` para detalle completo.

| Etapa | Contenido | Milestone |
|-------|-----------|-----------|
| 1 | Infraestructura base: layout real, estados, notificaciones, paletas | M2 |
| 2 | Motor de datos: datasets, DataLoaders, normalización, carrete | — |
| 3 | Motor PyTorch: modelos, enjambre, entrenamiento, criterios | M3 |
| 4 | Hilo asíncrono y Panel 1: Grad-CAM, feature maps, slider temporal | M4 |
| 5 | Paneles 2, 3 y 4: curvas, controles, estadísticas | M5 |
| 6 | Módulos restantes, portabilidad Victus, casos borde, benchmark | — |

---

## ENTORNO

- **SO**: Pop!\_OS (PCU primaria), Windows/Victus (cross-platform pendiente)
- **Hardware PCU**: RTX 3060, 32 GB RAM
- **Conda env**: `tallecnn` — Python 3.11, PyTorch + cu121, torchvision,
  dearpygui 2.3.1, Pillow, scipy
- **CUDA**: confirmado en RTX 3060

---

## BUGS / ISSUES RESUELTOS

| ID | Descripción |
|----|-------------|
| I01 | `bind_item_theme` sobre `group` no aplica `ChildBg` — corregido moviendo el bind al `child_window` contenedor |
| I02 | Logo con fuente bold: `draw_text` en dpg no soporta bold nativo ni posicionamiento relativo confiable — resuelto cargando PNG externo |
| I03 | `add_item_deactivated_after_edit_handler(parent=widget)` falla con error de padre incompatible — requiere `item_handler_registry` + `bind_item_handler_registry` |
| I04 | `cb_pausar` no actualizaba el texto de estado — añadido `set_value("txt_estado_p1", "Estado: PAUSED")` |
| I05 | Checkboxes del Patrón 3 quedaban deshabilitados por estar en `TAGS_CONFIG` — removidos de la lista; solo sliders y combos se deshabilitan al entrenar |
| I06 | `reiniciar()` transitaba a RUNNING en vez de IDLE — el entrenamiento arrancaba automáticamente sin esperar que el usuario presionara "Entrenar"; corregido cambiando destino de transición a IDLE en `estados.py:83` |
