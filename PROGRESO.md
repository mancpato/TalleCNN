# PROGRESO: TalleCNN
## Visualizador de Enjambre de Redes Neuronales Convolucionales

**Última actualización**: 2026-06-26
**Etapa actual**: Etapa 0 — Familiarización con Dear PyGui
**Estado general**: Subtareas §0.1 y §0.2 completas como experimentos
de verificación. Pendiente: §0.3 (texturas y colormaps), §0.4 (hilo
asíncrono), §0.5 (controles interactivos).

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
- Logo TalleCNN cargado como imagen PNG (`recursos/logo_tallecnn.png`,
  675×106 px con fondo transparente), escalado a altura de barra,
  posicionado al extremo derecho

---

## DECISIONES DE IMPLEMENTACIÓN (adicionales a las del Plan)

- **Tema claro** (no oscuro): el Plan §0.1 menciona fondo `#1a1a2e`
  (oscuro), pero se adoptó tema claro `#f0f4f8` coherente con
  TalleRNA y TalleRNAmulti. Decisión confirmada y definitiva.
- **Logo como imagen PNG**: el Plan §0.2 propone dos `add_text`
  consecutivos. Se optó por cargar `recursos/logo_tallecnn.png`
  (generado externamente con tipografía bold) via `add_static_texture`
  + `add_image`. Más robusto multiplataforma que depender de fuentes
  del sistema.
- **Notificaciones §9.4**: en Dear PyGui, `ChildBg` solo afecta a
  `child_window`, no a `group`. El `bind_item_theme` debe aplicarse
  al `child_window` contenedor.
- **Constantes de paleta listas para `config.py`**: las tuplas RGBA
  de `02_tema.py` se copiarán sin cambios a `config.py` en Etapa 1.

---

## PENDIENTE (Etapa 0)

| Subtarea | Prioridad | Notas |
|----------|-----------|-------|
| **§0.3 Texturas y colormaps** | 🔴 Siguiente | `add_raw_texture`, LUT viridis/inferno, textura 28×28 actualizable |
| §0.4 Hilo asíncrono | 🟡 | `threading.Thread` + `queue.Queue`, flag de parada, sin bloqueo de UI |
| §0.5 Controles interactivos | 🟡 | Botón enable/disable, slider `on_deactivated_after_edit`, combo |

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
- **Conda env**: `tallecnn` — Python 3.11, PyTorch + cu121, torchvision, dearpygui 2.3.1
- **CUDA**: confirmado en RTX 3060

---

## BUGS / ISSUES RESUELTOS

| ID | Descripción |
|----|-------------|
| I01 | `bind_item_theme` sobre `group` no aplica `ChildBg` — corregido moviendo el bind al `child_window` contenedor |
| I02 | Logo con fuente bold: `draw_text` en dpg no soporta bold nativo ni posicionamiento relativo confiable — resuelto cargando PNG externo |
