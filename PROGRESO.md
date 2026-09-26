# PROGRESO: TalleCNN
## Visualizador de Enjambre de Redes Neuronales Convolucionales

**Última actualización**: 2026-08-21
**Etapa actual**: **§4.0 y §4.1.a completas, auditadas** — el enjambre
entrena de verdad en un hilo aparte, con la UI viva, "Detener" por debajo
de 55 ms medidos, snapshot navegable de toda época con purga correcta, y
`gradcam.py` (Grad-CAM D21 + feature maps) verificado en consola con 7
pruebas discriminantes, sin UI todavía. Cerrado eso, se hizo una
**auditoría general de conjunto** de la cadena completa (ver su entrada más
abajo): D21, D26, D30 y D33 verificados sin hallazgos contra disco; D35
anotada en spec §7.2 y numeración D33→D34 corregida.
**Desbloqueo mu/sigma: HECHO y verificado.** La auditoría lo identificó
como trabajo de código bloqueante previo a §4.1.b, y ya está aplicado:
`mu`/`sigma` viven en `EstadoMotor` y existe `datos.desnormalizar`. El
porqué, en una línea: el carrete guarda tensores ya normalizados y el fondo
del PNG de §4.1.b necesita píxeles crudos en [0,1].
**Siguiente**: §4.1.b (inspección visual de heatmaps a PNG, sin Dear PyGui
todavía).
**Estado general**: Etapas 0, 1, 2 y 3 (§3.1–§3.7) completas, M3 cerrado.
Motor de datos (datos.py) y motor PyTorch (modelo.py, enjambre.py)
funcionales, con el costo real medido (`benchmark_reporte.md`), la
configuración de operación aplicada (train recortado a 10 000, test
intacto, `num_workers` condicional por dispositivo, `MAX_EPOCAS_DEFECTO=30`)
y `CONV_J_UMBRAL=0.015` calibrado en §3.7. I08 (EMNIST), I09
(`num_workers`) e I10 (carrete de EMNIST-Letters, antes B03) resueltos.
OOM real verificado en CUDA (no medido en CPU, ver NOTAS DIFERIDAS).
Pendiente: §4.1.b–§4.6 (inspección visual, hilo asíncrono, Panel 1).
Ninguna UI de visualización todavía: `gradcam.py` corre por consola.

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
  ⚠️ **Desde D142, `COLOR_J_ESTRELLA` es gris, (110, 110, 110, 255)**, y vive
  con los colores de Panel 2: el rojo era el de la divergencia.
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

### Etapa 2 — Motor de datos ✅
`datos.py`

#### §2.1 — Descarga y caché de datasets ✅
- `obtener_dataset(nombre, notificar_descarga=None)`: descarga con
  torchvision si no existe caché local; detección heurística de caché
  existente por carpeta/archivo según dataset
- Rutas con `pathlib.Path` vía `config.RUTA_DATOS`
- Datasets ya descargados previamente en `datos/`: EMNIST, FashionMNIST,
  MNIST, SVHN (train_32x32.mat, test_32x32.mat)

#### §2.2 — Normalización y DataLoaders ✅
- `NORM_HARDCODED`: valores estándar de la comunidad para MNIST
  (mu=0.1307, sigma=0.3081) y Fashion-MNIST (mu=0.2860, sigma=0.3530)
- `_calcular_norm()`: calcula mu/sigma por canal sobre el dataset
  completo de train para EMNIST-Letters y SVHN (sin valores estándar
  tan establecidos); resultado cacheado en `datos/norm_cache.json`
- `crear_dataloaders(dataset_train, dataset_test, batch_size, semilla)`:
  usa `torch.Generator` con semilla fija en el train loader; verificado
  que la misma semilla produce exactamente el mismo orden de batches
  en dos llamadas distintas
- `_worker_init_fn`: semilla derivada por worker para reproducibilidad
  en DataLoader multi-proceso (num_workers > 0)

**Verificado con Fashion-MNIST** (rama hardcodeada):
train=60000, test=10000, mu=(0.286,), sigma=(0.353,);
mismo batch en dos llamadas con semilla=42: True.

**Verificado con EMNIST-Letters** (rama calculada+cacheada):
train=124800, test=20800, mu=(0.1722...,), sigma=(0.3309...,);
primera llamada (calcula norm): 12.53s; segunda llamada (lee caché):
0.23s; valores iguales entre ambas llamadas: True (tras fix, ver
bugs resueltos).

#### §2.3 — Carrete de clases ✅ (parcial)
- `generar_carrete(dataset_test, n_clases, red_base=None, dispositivo,
  n_muestra=500)`: agrupa imágenes por clase sobre una submuestra del
  test, selecciona la más cercana al centroide L2 en espacio de
  píxeles (fallback sin modelo)
- Verificado con Fashion-MNIST: 10/10 clases con imagen representativa
- **Pendiente** (según el plan, depende de Etapa 3): la vía con
  `red_base` real — forward pass con `torch.no_grad()` y selección por
  centroide en espacio de features en vez de píxeles crudos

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
- **`ui.py`**: barra global con logo PNG posicionado a
  la derecha, 4 paneles con proporciones reales, Panel 3 con botón principal
  (etiqueta dinámica por estado) + botón secundario "Reiniciar"
  (visible solo en PAUSED/CONVERGED) + slider épocas máx. con handler
  `deactivated_after_edit`, zona de notificación en Panel 4, resize
  funcional con recálculo de proporciones en cada evento
- **`main.py`**: render loop manual (`while is_dearpygui_running`) con
  `actualizar_notificacion()` en cada frame; viewport con callback de
  resize enlazado a `ui.recalcular_paneles`

> ⚠️ **CORREGIDO — EL VISTO BUENO DE ESTA SECCIÓN ERA FALSO, y se corrige en vez
> de borrarse.** Esta entrada decía que `ui.py` era la **«interfaz completa»** y
> hablaba de la **barra global**. Esa barra global **no tenía ningún control**:
> llevaba un texto informativo vacío y el logo, y nada más. Los cuatro controles
> que la §3.1 de la especificación le pide —desplegable de conjunto de datos,
> reparto, semilla con su botón y notación de la arquitectura— y las **cinco
> pestañas de módulo de §3.2** no existían en ninguna parte del programa: se
> saltaron al empezar la Etapa 1 y todo lo demás se levantó encima.
>
> **Es de la misma clase que la validación circular de `MARGEN_INTERIOR_PANEL`**
> (**A10**): no es un dato equivocado, es un **visto bueno que le dice al
> siguiente que no mire ahí**. Y funcionó — nadie miró durante toda la Etapa 4.
>
> **Qué se construyó de verdad entonces**: el `child_window` de la barra con el
> logo alineado a la derecha, los cuatro paneles con sus proporciones, los dos
> botones y el deslizador de épocas de Panel 3, la zona de notificación de Panel
> 4 y el redimensionado.
>
> **Qué se completó después**, en `8401663` y `0755fd6`, fuera de orden y ya
> terminada la Etapa 4: los controles de §3.1 y la fila de módulos de §3.2, los
> dos **inertes**. Ver la entrada de §3.1 y §3.2 más arriba. **Sigue pendiente**
> la segunda tanda —los controles por módulo (§9.2), las miniaturas de Panel 3
> (§9.1) y la casilla de curvas de test— y **dos incidencias vivas**, **I28** e
> **I29**.
>
> ⚠️ **Actualizado.** La segunda tanda está hecha: los controles por módulo en
> `6d19e86` (D101, D102) y la casilla de curvas de test en `35b4ce9` (D107). Las
> miniaturas de Panel 3 no se hicieron: se **aplazan** (D106). **I28** e **I29**
> siguen vivas y sin causa establecida.

### Etapa 3 §3.3 — Bucle de entrenamiento ✅
- `preparar_loaders()` en datos.py: loader base + loader aumentado
  opcional (None si no se necesita aug — solo Variantes lo activa).
- `paso_modelo()` en enjambre.py: una época completa por modelo —
  forward, pérdida compuesta (L_clf + 0.5·L_rec si AE), backward,
  step, evaluación test completa, accuracy_train sobre último batch,
  append a historial, snapshot a CPU cada SNAPSHOT_CADA_N épocas.
- `avanzar_enjambre()` en enjambre.py: avanza todos los modelos
  activos una época secuencialmente; despacha loader_train_aug a
  los modelos con usar_aug=True.
- 4 constantes nuevas en config.py: BATCH_SIZE_DEFECTO=64,
  LAMBDA_AE=0.5, SNAPSHOT_CADA_N=5, CONV_J_UMBRAL=1e-3.
- Verificados: J_train baja de 0.53 a 0.26 en 5 épocas (A3,
  Fashion-MNIST); snapshots en épocas {5,10}; AE loss > sin AE;
  aug loader funcional; avanzar_enjambre con V0–V3 correcto.

### Etapa 3 §3.4 — Criterios de terminación por modelo ✅ CERRADA (incluye §3.4b)
`enjambre.py`, `config.py`

- `verificar_convergencia(modelo_dict) -> bool` — dos medias móviles de
  ventana 5 sobre `J_train` **y** sobre `accuracy_test`, más la guardia
  de calidad `J_test < log(n_clases)/2`. Efecto secundario documentado:
  actualiza `contador_conv` (incremento o reset a 0, nunca decremento).
- `verificar_divergencia(modelo_dict) -> str|None` — devuelve
  `'nan'` / `'explosion'` / `None`. Orden: NaN/Inf en `J_train` →
  NaN/Inf en los parámetros → explosión absoluta (`J > 10·log K`,
  añadida en §3.4b, D14) → explosión por ratio (×10 y > 1.0, t≥2).
- `verificar_limite(modelo_dict, max_epocas) -> bool`.
- `enjambre_terminado(modelos) -> bool` — la consultará `main.py` para
  saber cuándo llamar a `estados.converger()`.
- `avanzar_enjambre(..., max_epocas)` — nueva firma; `try/except
  RuntimeError` con detección de OOM (`empty_cache()` + `continue`), y
  aplicación de los criterios en orden divergencia → convergencia →
  límite.
- Campo `motivo` añadido al dict de modelo en `_crear_modelo`.
- 6 constantes nuevas en `config.py`: `CONV_VENTANA=5`,
  `CONV_EPOCAS_CONSEC=5`, `CONV_TOL_ACC=0.005`, `DIV_FACTOR=10.0`,
  `DIV_J_MIN=1.0` y `DIV_J_ABS_FACTOR=10.0` (§3.4b); comentario de
  `CONV_J_UMBRAL` actualizado con el nuevo criterio de calibración, y
  notas de escala efectiva en `CONV_J_UMBRAL` y `CONV_TOL_ACC` (D15).

**Verificado** con batería de 8 casos (`verify_34.py`, temporal):

| Test | Resultado |
|---|---|
| 1a Frontera exacta (historial plano) | False en t=1..9, **True por primera vez en t=10** |
| 1b Curva realista 2.30→0.30 | primera True en t=15 — la época 10 es cota inferior, no la típica |
| 2 Modelo muerto (J=2.302, acc=0.10) | `contador_conv=0` en las 15 épocas, nunca True (cond3 bloquea: 2.302 > 1.1513) |
| 3a Adam lr=10.0 desde cero | J=7.8e7 en época 1 → **no detectado**, ver nota diferida |
| 3b lr sano 3 épocas → lr=50.0 | J=3.99e11 en época 4 → `divergente` / `explosion` |
| 4 NaN inyectado en parámetro | `verificar_divergencia` → `'nan'` |
| 5 Límite | `verificar_limite(50)=True`, `(51)=False` |
| 6 Integración V0–V3 con V1 corrupto | V1 `divergente`/`nan`/`epoca_final=1`; V0,V2,V3 activos con historial=1; 4 métricas devueltas |
| 7 `epoca_final` 1-based + `enjambre_terminado` | `epoca_final == 7 == historial[-1]['epoca']`; False/False/True |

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
- **Valores de normalización**: MNIST y Fashion-MNIST usan los
  estándares de la comunidad (no se calculan); EMNIST-Letters y SVHN
  se calculan en el primer uso y se cachean en
  `datos/norm_cache.json`, evitando recalcular en cada arranque.
- **Carrete con fallback de píxeles**: hasta que exista `modelo.py`
  (Etapa 3), el carrete de clases selecciona por centroide en espacio
  de píxeles crudos, no de features.
- **Conteo de parámetros ≠ capacidad cuando el pooling difiere**: el
  conteo total de parámetros no es un proxy fiable de capacidad
  representacional al comparar arquitecturas con distinto pooling. A0
  (sin pooling) tiene más parámetros que A3 (con pooling), pese a tener
  menos capacidad representacional, porque su flatten — y la `Linear`
  final — son mucho mayores al no reducir la resolución espacial.
  Verificado al construir `modelo.py`, §3.1.
- **Escalado proporcional de Profundidad y Filtros (§3.2)** ⚠️
  *extrapolación razonada, no literal de la spec — revisar con
  cuidado*: los módulos Profundidad (A0–A5) y Filtros (×0.5/×1/×2/×4)
  escalan proporcionalmente sobre `filtros_base` del dataset activo, en
  lugar de usar los valores absolutos de las tablas de la spec (que
  están calculados solo sobre Fashion-MNIST). Garantiza que A3
  (Profundidad) y ×1 (Filtros) coincidan **siempre** con la Base del
  dataset activo, preservando la comparabilidad de §5.2 también entre
  datasets. Verificado: ×1 en SVHN da (16,32) = Base SVHN, y A3 en
  Fashion-MNIST iguala exactamente los n_params de la Base.
- **Tiempo por época en CPU (Fashion-MNIST, A3, batch=64)**: 20–30s
  medido en PCU (RTX 3060, CPU). Con cap=4 y 50 épocas máximas el
  peor caso es ~100 min en CPU — excesivo para clase. A revisar en
  §3.5 (benchmark): posible reducción de cap a 2 en CPU o de épocas
  máximas por defecto. No bloquea §3.4.
- **accuracy_train en `paso_modelo`**: calculada solo sobre el último
  batch de train (aproximación eficiente — evita un segundo forward
  pass completo). Suficiente para mostrar tendencia, no para
  comparación rigurosa con accuracy_test.

### §3.4 — Criterios de terminación (D1–D13)

- **D1** ⚠️ *corrige la spec* — §12.4 decía "el criterio solo puede
  activarse a partir de la época 5". Es incorrecto: comparar dos medias
  móviles de ventana 5 requiere **6** épocas de historial. La primera
  época evaluable es la 6 y, con contador de 5 épocas consecutivas, la
  primera convergencia posible es la **10**.
- **D2** — campo `motivo` nuevo en el dict de modelo, con valores
  `{None, 'explosion', 'nan', 'sin_memoria'}`. No se amplió el enum de
  `estado`: habría roto todos los `!= "activo"`.
- **D3** — `avanzar_enjambre` recibe `max_epocas` como parámetro
  posicional final, sin valor por defecto.
- **D4** — `enjambre_terminado()` se implementa en `enjambre.py`; la
  necesita `main.py` para saber cuándo llamar a `estados.converger()`.
- **D5** — orden de verificación: divergencia → convergencia → límite.
  Divergencia primero porque toda comparación con NaN devuelve False y
  un modelo con NaN quedaría `'activo'` para siempre.
- **D6** — chequeo de NaN sobre `J_train` **y** sobre los parámetros de
  la red, con el barato (`J_train`) primero para cortocircuitar.
- **D7** — ante OOM: `torch.cuda.empty_cache()` antes de seguir con el
  resto del enjambre. El modelo muere sin anexar esa época, por lo que
  los historiales quedan de longitudes desiguales.
- **D8** ⚠️ *extrapola la spec — la más importante* — tercera condición
  de convergencia: `J_test < log(n_clases)/2`. El criterio de la spec
  detecta únicamente estabilidad, y un modelo que no aprende nada tiene
  `J_train` plano y accuracy constante (que no empeora): sería marcado
  'convergido' en verde en la época 10. Este bug exacto ocurrió en
  TalleRNA (B15, B19) y costó dos rondas de corrección. Misma guardia
  que usa TalleRNAmulti. Umbrales: K=10 → 1.151; K=26 → 1.629.
- **D9** ⚠️ *extrapola la spec* — media móvil de 5 épocas aplicada
  también a `accuracy_test`. La spec suaviza `J_train` para evitar
  falsos positivos por ruido de mini-batch, pero luego comparaba
  accuracy puntualmente; con fluctuación de ±0.3–0.8 pp y tolerancia de
  0.5 pp, el contador se resetearía por ruido y casi nada convergiría.
- **D10** — la tolerancia de accuracy son 0.005 **absolutos** en escala
  [0,1]. Verificado: `paso_modelo` guarda `accuracy_test =
  correctos/total`; no hay conversión de porcentaje.
- **D11** ⚠️ *corrige la spec* — el criterio de aceptación de
  `CONV_J_UMBRAL` ("ningún modelo de Filtros debe marcar convergencia
  antes de la época 10") es **vacío**: por construcción la convergencia
  más temprana posible es exactamente la época 10, para cualquier valor
  del umbral, incluso absurdo. Sustituido por un criterio de calidad:
  todo modelo de Filtros marcado 'convergido' en Fashion-MNIST debe
  tener `accuracy_test >= 0.80`.
- **D12** — `epoca_final = len(historial)`, que coincide numéricamente
  con el campo `epoca` 1-based de la última entrada (`paso_modelo` usa
  `epoca = len(historial) + 1`). Verificado en TEST 7.
- **D13** — las constantes van a `config.py`, no como literales en
  `enjambre.py`, porque §3.7 va a requerir calibrarlas.

### Etapa 3 §3.5 — Benchmarking ✅
`benchmark.py` (nuevo, permanente) · `benchmark_reporte.md` (versionado)

Batería de 9 fases, **114.3 min** en PCU (4 núcleos, RTX 3060, 32 GB).
Re-ejecutable y parametrizable (`--fases`, `--dispositivo`); §3.7 y Etapa 6
la vuelven a correr. Tablas completas en `benchmark_reporte.md`; aquí solo
los hallazgos.

**H1 — El cuello de botella es el `DataLoader`, no el cómputo.** En GPU las
24 arquitecturas de la Fase 1 tardan todas 12.7–14.2 s (±5%) pese a ir de
9 098 a 220 234 parámetros: perfil completamente plano. `num_workers=4` baja
la época de 13.55 s a 5.47 s (**×2.48**).

**H2 — La palanca no sirve en CPU (×1.09).** Entrenamiento y carga compiten
por los mismos 4 núcleos: los workers no añaden capacidad, la reparten.
Como la CPU es el caso base de operación (CUDA es opcional en las máquinas
de los alumnos), la palanca principal **no ayuda al criterio de aceptación**.

**H3 — El costo no escala con `n_params`.** A2 (9 098 par.) cuesta 17.57 s y
A0 (62 810 par.) 14.77 s: manda la resolución espacial que atraviesan las
convoluciones, no el tamaño del modelo. `n_params` no es un proxi válido
para decidir la cap por módulo.

**H4 — El número de clases no cuesta; los canales sí.** EMNIST (K=26) escala
linealmente con el tamaño (−2.8%). SVHN se desvía **+58.1%** en CPU: 3
canales × 32×32 son ×3.9 en píxeles con solo ×1.22 en imágenes. SVHN cuesta
en CPU casi lo mismo que EMNIST (40.71 s vs 42.62 s) con un 41% menos de
imágenes.

**H5 — Memoria: no hay problema en ningún escenario.** VRAM pico del peor
caso (Variantes × SVHN × 8 modelos con AE) = 0.111 GB reservados; cabe hasta
en 4 GB. Snapshots: 1.03 MB cada uno, 0.081 GB proyectados para 8 modelos ×
10 snapshots. RSS ≤ 2.03 GB, cabe en 8 GB.

**Proyección del peor caso** (50 épocas, enjambre completo, minutos):

| Disp. | Módulo | Dataset | Actual | +workers | +wk +10k | +wk +2k |
|---|---|---|---:|---:|---:|---:|
| **CPU** | filtros | Fashion-MNIST | **81.3** | 74.7 | 23.6 | 9.9 |
| CPU | filtros | EMNIST-Letters | 164.3 | 151.0 | 47.7 | 20.0 |
| GPU | variantes | SVHN | 140.1 | 56.5 | 15.5 | 9.4 |

La fila de CPU es el criterio de aceptación. Las cifras de CPU son **cota
inferior**: la Fase 3 midió que la factorización subestima el costo real en
CPU un +16.9% (en GPU solo +1.7%). Validación cruzada: la proyección de
GPU/Variantes/SVHN (140.1 min) coincide con la medida directa de la Fase 6.1
escalada a 50 épocas (143 min), 2% de error.

**Conclusión operativa**: TalleCNN **no cabe hoy en una clase sobre CPU**
(81 min en el mejor módulo, 164 en el peor dataset). Las dos palancas de CPU
disponibles (`num_workers` ×1.09 × batch 256 ×1.30) dan un techo de ×1.4,
insuficiente. La única palanca gruesa del caso base es **recortar el train**:
10 000 imágenes dan ×3.17 en CPU a cambio de 4.7 pp de accuracy (0.889 →
0.842 a 3 épocas), lo que deja el peor caso en 23.6 min. Decisión pendiente.

**Fase 5 — `DIV_J_ABS_FACTOR = 10.0` CONFIRMADO.** max(J₀) sobre 92 modelos
= **1.5882**, frente al criterio de 5.0 y al umbral real de 23.03 (K=10);
margen ×14.5. La hipótesis de que el riesgo estaría en SVHN+AE resultó
**falsa** (1.1431): el arranque más alto vino de A3 con `n_train=2000`, donde
la época 1 tiene solo 32 batches. El factor que sube J₀ es **tener pocos
batches por época**, no la complejidad del dataset — relevante porque
recortar el train es justo una de las palancas propuestas. El máximo
histórico del proyecto sigue siendo 2.3828 (§3.4b TEST D), también holgado.

### Etapa 3 §3.6 — Correcciones y configuración derivadas del benchmark ✅
`datos.py`, `config.py`, `benchmark.py`, `README.md`

Aplica las decisiones tomadas sobre los datos de §3.5. Cambios acotados:

- **I08 / B01 — etiquetas de EMNIST-Letters**, corregido **aguas arriba**:
  `datos.py::_target_emnist` pasado como `target_transform` en la
  construcción del dataset. Función a nivel de módulo, no lambda, para que
  sea picklable con `num_workers>0` bajo `spawn` (Windows/macOS). Va en la
  construcción y no en el bucle de entrenamiento porque `generar_carrete`
  usa la etiqueta como índice de clase y quedaría desalineado en 1 — un
  fallo silencioso, peor que el `IndexError`.
- **I09 / B02 — `num_workers`**: `config.num_workers_recomendado(dispositivo)`
  devuelve `min(4, os.cpu_count())` en GPU y 0 en CPU. `preparar_loaders`
  acepta `dispositivo="cpu"` y lo propaga a los tres loaders (train, test,
  train_aug).
- **Recorte del train**: `N_TRAIN_DEFECTO = 10000`, `N_TEST_DEFECTO = None`.
  `preparar_loaders` aplica `Subset` sobre los primeros N índices y acepta
  `n_train` explícito.
- **benchmark.py**: retirado el workaround local `EmnistShift`; el
  desplazamiento vive ahora en datos.py.
- **README.md**: sección nueva de requisitos mínimos de hardware.

**Decisiones de §3.6**: train a 10 000 (fijo por ahora), test intacto
(firme), batch en 64 (sin cambios), cap de modelos sin cambios.

**Verificado** con 4 comprobaciones (`verify_36.py`, temporal):

| Test | Resultado |
|---|---|
| V1 alineamiento EMNIST (B01) | targets 0..25; una época sin excepción, J_train=1.6777, acc=0.7090 ✅ |
| V1 carrete EMNIST | **✕ falla por B03**, no por B01 — resuelto en I10. |
| V2 recorte train / test intacto | train=10 000, test=10 000, `n_train=60000` → 60 000 ✅ |
| V3 `num_workers` condicional | cpu→0, cuda→4, loaders coherentes ✅ |
| V4 reproducibilidad (§2.2) | primer batch idéntico con semilla 42 y recorte activo ✅ |

**Cifras del README** (30 épocas, `n_train=10000`, enjambre completo, del
módulo más barato al más caro): CPU 9–18 min en Fashion-MNIST y 15–29 min en
EMNIST-Letters; GPU 2–6 y 3–9 min. Con el recorte, **EMNIST deja de ser 2×
más caro que Fashion-MNIST** (baja a ×1.61): su train pasa a ser idéntico y
solo difiere el test, que sigue entero. La descomposición train/test usada
para derivarlas se validó contra la Fase 2 con −0.1% de error en CPU y −1.3%
en GPU.

### §3.4b — Cierre (D14, D15)

- **D14** ⚠️ *extrapola la spec* — **criterio de divergencia absoluto**:
  `J_train > DIV_J_ABS_FACTOR · log(n_clases)` ⇒ `'explosion'`, con
  `DIV_J_ABS_FACTOR = 10.0` (K=10 → 23.03; K=26 → 32.58). Resuelve el
  hallazgo de TEST 3a: el criterio de ratio tiene un punto ciego
  permanente y no puede ver una explosión que ocurre **dentro de la
  época 1** — en t=1 no existe `J[t−1]`, y desde t=2 Adam re-normaliza
  y J *baja*, cerrando la ventana de detección para siempre. Sin él, un
  modelo con `lr=10.0` entrenaba 10 épocas de basura y terminaba
  `'no_convergido'`: cierto pero engañoso para el alumno. Reutiliza el
  motivo `'explosion'` — la causa física es la misma, solo cambia el
  detector. Se evalúa después de los chequeos de NaN (un `J_train` NaN
  debe reportarse como `'nan'`) y antes del de ratio.
  **Margen verificado**: modelo sano max J=1.67 (×13.8 de holgura);
  modelo con AE y pérdida compuesta max J=2.38 (×9.7). Beneficio
  secundario: mata el modelo en la época 1 en vez de gastar 9 épocas
  más (~4 min de CPU por modelo explotado).
- **D15** ⚠️ *corrige la justificación de la spec, no el criterio* — las
  medias móviles solapadas **telescopan**:
  `mean(J[t−4..t]) − mean(J[t−5..t−1]) = (J[t] − J[t−5])/5`. Los cinco
  términos centrales se cancelan, así que `cond1` **no promedia nada**:
  sigue siendo una diferencia puntual entre dos épocas separadas por 5.
  La justificación original de §12.4 ("evita falsos positivos por
  variación estocástica entre mini-batches") era falsa como mecanismo.
  El criterio sí es robusto al ruido, pero por otras dos razones:
  (a) alarga el horizonte de comparación de 1 a 5 épocas, exigiendo que
  la mejora se haya detenido de forma sostenida; (b) escala el umbral
  efectivo por 5. Consecuencia práctica: `cond1` ⟺
  `|J[t] − J[t−5]| < 5·CONV_J_UMBRAL` y `cond2` ⟺
  `acc[t] >= acc[t−5] − 5·CONV_TOL_ACC`. **El criterio se conserva sin
  cambios**; lo que se corrigió fue la explicación y las escalas
  documentadas en `config.py` y §12.4/§16, para que §3.7 no calibre en
  la escala equivocada.

**Verificado** con batería de 4 casos (`verify_34b.py`, temporal):

| Test | Resultado |
|---|---|
| A Adam lr=10.0 desde cero (era 3a) | J=9.74e7 en ep 1 → `divergente`/`explosion`/`epoca_final=1` ✅ |
| B lr sano → lr=50.0 (era 3b, no regresión) | J=2.51e11 en ep 4 → `divergente`/`explosion`/`epoca_final=4`; disparó el **absoluto** (va primero; el de ratio también se cumplía) |
| C Kernel 3×3 sano, 8 épocas reales | `activo` en las 8; max J=1.6706 vs umbral 23.03 (margen ×13.78) |
| D V1 AE, 5 épocas reales | `activo` en las 5; max J=2.3828 vs umbral 23.03 (margen ×9.66) |

### Etapa 3 §3.7 — Calibración de los criterios de convergencia ✅

`config.py` (valores + comentarios)

**Método**: una sola corrida de 30 épocas por caso, registrando el
historial completo (J_train, J_test, accuracy_train, accuracy_test) a
JSON en `experimentos/`, con `paso_modelo()` en bucle directo — sin
criterios de terminación, para tener las 30 épocas completas de todos los
modelos. El barrido de la rejilla se evaluó **offline** sobre ese
historial, reutilizando `verificar_convergencia()` tal cual (con
`config.CONV_J_UMBRAL`/`CONV_TOL_ACC` sobrescritos en memoria antes de
cada combinación) — nunca se reimplementaron las tres condiciones. No se
usó el método iterativo del Plan (correr, ver si falla, bajar el umbral,
repetir): el barrido completo de 28 combinaciones sobre tres corridas
costó **0 s de GPU adicionales**, solo relectura del JSON ya guardado.

**Hallazgo previo al barrido**: el rango original de la spec
(`CONV_J_UMBRAL` 5e-4..2e-3) no produjo convergencia en NINGUNA
combinación ni modelo en 30 épocas — el rango estaba mal calibrado por un
factor de 7.5x a 30x frente al valor finalmente elegido.

**Tres casos módulo × dataset, con `CONV_J_UMBRAL = 0.015`,
`CONV_TOL_ACC = 0.005`**:

| Caso | Modelos que convergen (30 ép.) | Épocas de convergencia | Margen hasta 30 | accuracy_test en convergencia |
|---|---|---|---|---|
| Filtros × Fashion-MNIST | 4/4 | t=16 (×0.5) .. t=23 (×4) | 7–14 ép. | 0.864–0.887 |
| Filtros × EMNIST-Letters | 4/4 | t=17 (×4) .. t=21 (×0.5) | 9–13 ép. | 0.871–0.886 |
| Profundidad × Fashion-MNIST | 6/6 | t=15 (A1,A2) .. t=18 (A5) | 12–15 ép. | 0.854–0.880 |

**Decisión final: `CONV_J_UMBRAL = 0.015`. `CONV_TOL_ACC` sin cambio
(0.005), sin calibrar** — ver más abajo.

**Por qué se descartó 0.01**: en Profundidad × Fashion-MNIST, A5 no
converge nunca dentro de 30 épocas con ese umbral. Calibrar sobre un solo
módulo (Filtros, donde 0.01 sí hacía converger a los 4) habría congelado
un umbral que deja un modelo colgado en otro módulo — el mismo patrón que
el bug B15/B19 de TalleRNA (un criterio de convergencia que no se prueba
contra el caso que lo rompe).

**Por qué se descartó 0.02**: corta prematuro. En Filtros × Fashion-MNIST,
×0.5 se detiene en accuracy_test=0.8508 (t=14) cuando con más margen
llegaría a 0.8746 (época 30) — **−2.4 pp** perdidos por cortar temprano.

⚠️ **Dispersión entre modelos, sin solución única**: a 0.015, los 6
modelos de Profundidad convergen entre t=15 y t=18 (3 épocas de
dispersión) — apretado. Umbrales más ajustados (0.01, 0.0075, 0.005) dan
más dispersión pero dejan modelos sin converger (ver tabla de la
subtarea de validación). No hay un valor de `CONV_J_UMBRAL` que maximice
dispersión Y garantice que converjan todos: en el módulo Profundidad la
señal pedagógica relevante está en la accuracy final y la forma de las
curvas, no en el instante de convergencia.

⚠️ **`CONV_TOL_ACC` no se calibró**: en las cuatro corridas de esta
subtarea (calibración + 3 de validación), `cond2` (la condición que
`CONV_TOL_ACC` controla) solo resetó el contador **una vez** en total —
×4 de Filtros/Fashion-MNIST, época 18, justo el modelo que sobreajusta
(ver hallazgo siguiente) — y **cero veces** en las tres corridas de
validación. Cualquier valor de la rejilla (0.0025 a 0.01) dio resultados
idénticos. Se mantiene 0.005 por ser el valor por defecto ya vigente, no
porque haya evidencia que lo respalde sobre otro.

**Hallazgo pedagógico no previsto**: ×4 en Filtros/Fashion-MNIST muestra
sobreajuste manual y visible en el propio historial: la media móvil de
accuracy_test hace pico en t=17 (0.8874) y cae a 0.8796 en t=20, mientras
la media móvil de J_train sigue bajando monótonamente de 0.083 a 0.013 en
el mismo tramo. Es exactamente el fenómeno que §6.2 de la spec quiere que
el alumno vea en el módulo Filtros — y el recorte a `n_train=10000`
(decidido en §3.6 por costo, no por pedagogía) lo hace **más visible, no
menos**: con menos datos de entrenamiento el modelo grande sobreajusta
antes y más marcado. Una decisión tomada por presupuesto de cómputo
resultó tener un beneficio pedagógico no buscado.

### Cierre de Milestone 3 ✅

Tres criterios de aceptación del Plan quedaban sin verificar o
verificados a medias. Script desechable en
`experimentos/verif_m3_criterios.py`.

- **Criterio 10 (OOM)**: vía **real**, no inyectada, en CUDA. Arquitectura
  con 200 000 canales en la 2ª conv; el forward con batch_size=64 (el de
  operación) intenta reservar 9.35 GiB sobre 11.63 GiB de capacidad de la
  GPU. `str(e)` contiene literalmente "CUDA out of memory", así que la
  guarda `"out of memory" in str(e).lower()` de `avanzar_enjambre` dispara
  tal como está escrita. Enjambre de 4 modelos (3 sanos + 1 OOM), 5
  épocas: ninguna excepción se propagó fuera de `avanzar_enjambre`; el
  modelo OOM quedó `estado='divergente'`, `motivo='sin_memoria'`,
  `epoca_final=0`, `len(historial)=0` (murió en su primer intento, antes
  de completar ninguna época), saltado sin error desde la segunda
  llamada en adelante; los 3 modelos sanos completaron sus 5 épocas con
  historial íntegro y `avanzar_enjambre` devolvió exactamente 3 métricas
  por época.
- **Criterio 8 (snapshots, forward distinto)**: snapshots de época 5 vs
  10 del modelo ×1 (8/16, arquitectura Base), misma imagen de entrada,
  ambas redes en `eval()` + `torch.no_grad()`: **norma L2 de la
  diferencia de logits = 4.956**. Difieren. La redacción del Plan pedía
  época 2 vs 5, que es imposible con `SNAPSHOT_CADA_N=5` — no existe
  snapshot en la época 2 (ver corrección en `TalleCNN_Plan.md`).
- **Criterio 12 (`len(snapshots)`)**: `len(snapshots)=6` con épocas
  `[5, 10, 15, 20, 25, 30]` tras 30 épocas completas — ya verificado en
  §3.7 (`experimentos/calibracion_37.py`), no se repitió la prueba.

Con esto los 12 criterios de aceptación de Milestone 3 quedan cubiertos
— ver `TalleCNN_Plan.md`.

---

## Decisiones de Etapa 4 (D16–D28)

Trece decisiones tomadas tras la auditoría de verificación previa a
Etapa 4, que encontró que M3 estaba cerrado en el motor pero que nada lo
conecta con la aplicación (`main.py`/`ui.py`/`estados.py`), y que la
entrada I06 de este archivo era falsa contra disco (ver BUGS ABIERTOS).

**D16** — "Reiniciar" pone el enjambre a cero y transiciona a IDLE.
Corrige el código actual, la spec §12.2 (CONVERGED → RUNNING) y reabre
I06. Regenera el enjambre desde época 0 con la misma semilla, limpia
historiales y snapshots, y deja visibles los Grad-CAMs de época 0
(§5.4). El usuario decide cuándo entrenar.

**D17** — El botón secundario "Reiniciar" solo es visible en PAUSED.
Con D16, en CONVERGED el botón principal ya es "Reiniciar" y hace
exactamente lo mismo: mantenerlo en ambos estados duplica la acción.

**D18** — `iniciar_entrenamiento()` solo admite IDLE. Sus ramas PAUSED
y CONVERGED son inalcanzables: `ui.cb_boton_principal` despacha por
estado y nunca la llama desde ahí. Se retira la rama muerta con su
reseteo de `app.epoca`.

**D19** — Arquitectura de hilos: hilo de entrenamiento + hilo visual.
No se trocea el entrenamiento en el render loop, porque exigiría
refactorizar `paso_modelo` —código verificado y cerrado en M3, del que
además depende `benchmark.py`—. Único cambio a `paso_modelo`: un
parámetro opcional `evento_parada` que se consulta entre batches y
aborta la época en curso. Con eso "Detener" responde en ~112 ms en CPU
en vez de esperar una época-modelo completa (~17.6 s). Una época
abortada no se anexa al historial; los pesos quedan a medio camino y al
continuar esa época se reinicia — coste pedagógicamente irrelevante,
documentado.

**D20** — El hilo visual nunca toca la red viva. Reconstruye
`TalleCNN(arquitectura)`, carga el snapshot y llama `.eval()`. Dos
razones concretas, no de higiene: (1) `paso_modelo` mantiene
`red.train()` durante toda la fase de entrenamiento, así que un forward
visual sobre un modelo con `usar_bn=True` actualizaría
`running_mean`/`running_var` con una sola imagen del carrete; (2) un
backward visual escribiría en `.grad` de los parámetros dentro de la
ventana `zero_grad` → `step`, corrompiendo la actualización de forma
silenciosa.

**D21** — Grad-CAM con `torch.autograd.grad(logit_c, activaciones)`,
no `.backward()` con `register_full_backward_hook` como dice la spec
§7.2/§16. Devuelve lo único que Grad-CAM necesita y no toca `.grad` de
ningún parámetro: elimina el modo de fallo (2) de D20 por construcción
y no por disciplina. El `register_forward_hook` para activaciones se
mantiene.

**D22** — `SNAPSHOT_CADA_N = 1`, snapshot de época 0, y purga de
snapshots posteriores a `epoca_final`. Con `MAX_EPOCAS_DEFECTO=30`, el
peor caso son 8 × 30 × 1.03 MB ≈ 247 MB (§3.5 Fase 6.2), holgado. A
cambio: el slider es continuo con paso 1, y el hilo visual usa
`snapshots[e]` tanto en tiempo real como al rebobinar — un solo camino
de código. La purga resuelve la nota diferida de snapshots con pesos
NaN: `paso_modelo` los guarda (línea 338) antes de que
`avanzar_enjambre` marque divergencia (línea 513).

**D23** — El slider rebobina el enjambre completo, no solo el modelo
seleccionado. Mostrar celdas de épocas distintas rompe la comparación
controlada de §5.2, que es la firma pedagógica de la suite. Cierra la
opción (c) de §3.6.

**D24** — Propiedad del estado. La lista `modelos` no vive hoy en
ningún sitio. Nace un módulo de orquestación que la posee junto con
dataset activo, carrete, `modulo_activo`, `imagen_activa_idx` y
semilla. `estados.py` sigue sin importar torch: conserva estado y
transiciones de UI. `ui.py` llama al orquestador, que a su vez llama a
`estados`.

**D25** — Contrato de identidad: `id == índice` en `modelos[]`. Se
cumple hoy en los cuatro generadores vivos; el único camino que lo
rompería (`_enjambre_profundidad` con `seleccionados` no contiguo) es
inalcanzable porque `generar_enjambre` ignora `config_modulo`. Se
congela como invariante ahora, antes de que Etapa 5 active ese
parámetro. Corolario: el valor de retorno de `avanzar_enjambre` se
ignora —salta inactivos con `continue`, así que no está alineado ni
por índice ni por longitud—; la fuente es siempre
`modelo["historial"][-1]`.

**D26** — Galería dinámica. Los sub-paneles de §7.3 se generan por
`len(arquitectura['filtros'])`, que va de 1 (A0/A1) a 3 (A4/A5). Hooks
y extracción de feature maps localizan capas por escaneo de tipo,
nunca por índice: el encoder va de 2 a 11 módulos según `usar_bn` y
`pool_despues`.

**D27** — Espacio latente de SVHN: 32×8×8 = 2048 dims. El código
coincide con el diagrama de spec:77; la prosa de spec:426 ("16×8×8 =
1024") es una inconsistencia interna. Esa cifra es texto de una
etiqueta de UI de §4.4.

**D28** — Invariante frágil del decoder AE. Está hardcodeado a 16/32
canales de entrada; hoy ningún generador puede violarlo (verificado, 0
divergencias en 5×4×2 combinaciones), pero el día que Etapa 5 permita
AE fuera de Variantes, revienta por formas. Se anota como invariante,
no como no-problema.

---

### §4.0.a — app.py (orquestación, estado del motor) ✅

`EstadoMotor` con instancia única `motor` (patrón de `estados.EstadoApp`):
posee `semilla`, `modulo_activo`, `dataset_test`, `loader_train`,
`loader_test`, `loader_train_aug`, `imagenes_carrete`,
`etiquetas_carrete`, `imagen_activa_idx`, `modelos`,
`modelo_seleccionado`, `modelo_hover`. No duplica `dataset`,
`dispositivo`, `epoca`, `epocas_max` ni `max_modelos`, que siguen en
`estados.app` y se leen de ahí (D24). Frontera respetada: `app.py` llama
a `estados.py`, nunca al revés; `estados.py` sigue sin importar torch.

- `SEMILLA_DEFECTO = 42` añadida a `config.py` (única constante de
  semilla por defecto que faltaba).
- Carrete clonado en el consumidor (`[t.clone() for t in carrete]`):
  `generar_carrete` devuelve vistas de un stack mayor (datos.py:274) que
  sin clonar mantendrían vivos ~4 MB por clase toda la sesión (⚠️ cifra que
  no cuadra: ver las notas diferidas, §4.6).
  `red_base=None` — la vía por centroide en espacio de features sigue
  pendiente de §4.6 (§2.3 "✅ parcial").
- Invariante D25 (`id == índice` en `modelos[]`) verificado con `assert`
  explícito tras `generar_enjambre`.
- `motor.dataset_test` se toma de `loader_test.dataset`, no de una
  llamada directa a `obtener_dataset` — verificado `FashionMNIST` sin
  envolver (no `Subset`, porque `N_TEST_DEFECTO=None`), `len=10000`; las
  10 imágenes del carrete generado por esta vía son idénticas
  (`torch.equal`) a las de la vía anterior. Cierra de paso el
  acoplamiento del carrete con un `dataset_test` distinto del
  efectivamente evaluado (ver I11).
- Verificado en ejecución real: `kernel · Fashion-MNIST · cuda` → 3
  modelos, `train=10000`, `test=10000`, `n_params` y colores
  coincidentes con §11.1.

---

### §4.0.b — D16, D17, D18, D29 + `config.MODULO_DEFECTO` ✅

Cierra I06 y las tres ramas muertas/duplicadas detectadas en la
auditoría previa a Etapa 4.

- `config.MODULO_DEFECTO = "kernel"` añadida. No existía una lista de
  módulos válidos en `config.py` — solo duplicada en `benchmark.py:MODULOS`
  y `enjambre.py:_DESPACHO` (ver nota ⚠️ nueva en NOTAS DIFERIDAS); se
  añadió únicamente la constante pedida, sin unificar esas dos listas
  (fuera de alcance de esta subtarea).
- `app.py`: `EstadoMotor.modulo_activo` lee `config.MODULO_DEFECTO` en vez
  del literal `"kernel"`. Nueva función `reiniciar_enjambre()`: efecto
  solo en PAUSED/CONVERGED, regenera el enjambre y **después**
  transiciona a IDLE vía `estados.reiniciar()` — orden deliberado: si
  `regenerar_enjambre()` lanza (p. ej. OOM), `motor.modelos` conserva el
  enjambre anterior y el estado de UI se queda en PAUSED/CONVERGED,
  coherente con lo que sigue en pantalla. Con el orden inverso quedaría
  IDLE con un enjambre viejo, incoherente.
- `estados.py`:
  - `iniciar_entrenamiento()` (**D18**) solo admite IDLE; se retira la
    rama muerta PAUSED/CONVERGED (inalcanzable porque
    `ui.cb_boton_principal` ya despacha por estado).
  - `reiniciar()` (**D16**) va a IDLE en vez de RUNNING, delegando en
    `resetear()` en vez de duplicar su cuerpo. Cierra I06 de verdad esta
    vez, verificado contra disco (ver abajo).
  - `_actualizar_boton_principal` renombrada a
    `_actualizar_controles_estado` (**D29**): además de la etiqueta del
    botón principal, sincroniza ahora la visibilidad de `btn_reiniciar`
    (**D17**: visible solo en PAUSED). Motivo del renombre/traslado: la
    sincronización vivía en `ui.py` y solo se disparaba desde clics de
    botón; en §4.0.c el hilo puede llamar `converger()` sin que medie un
    clic, y nadie habría actualizado la visibilidad del botón. Centralizar
    en `estados.py` (que ya conocía el tag `btn_principal` y ya toca dpg)
    elimina esa clase de bug por construcción.
- `ui.py`: alias `import app as orq` (evita colisión con `estados.app`
  vivo ya en el módulo). `cb_boton_principal` (rama CONVERGED) y
  `cb_boton_reiniciar` llaman ahora `orq.reiniciar_enjambre()` en vez de
  `estados.reiniciar()` a secas. Eliminada `_sincronizar_boton_reiniciar()`
  por completo — su trabajo lo hace `estados._actualizar_controles_estado()`.
  `show=` inicial de `btn_reiniciar` pasa de `en_estado(PAUSED, CONVERGED)`
  a `en_estado(PAUSED)`. Docstring del módulo corregido
  (`motor.py` no existe, es `app.py`).

**Verificación contra disco:**
- `grep -rn "_actualizar_boton_principal\|_sincronizar_boton_reiniciar" *.py`
  → 0 líneas.
- `grep -n "transicionar(RUNNING)" estados.py` → solo en
  `iniciar_entrenamiento()` y `continuar()`.
- `grep -n "_actualizar_controles_estado" estados.py` → 6 líneas (5
  llamadas: `iniciar_entrenamiento`, `detener`, `continuar`, `converger`,
  `resetear`; + 1 definición).
- `grep -n "import torch" estados.py` → 0 líneas (D24 conservado:
  `estados.py` sigue sin importar torch — `ui.py` sí lo hace ahora de
  forma transitiva vía `orq`, sin violar el invariante porque este es
  sobre `estados.py`).
- `grep -n "^import\|^from" ui.py` → aparece `import app as orq`, ningún
  `import app` a secas.
- `reiniciar()` con contexto DPG inicializado: `PAUSED→ IDLE 0` y
  `IDLE→ IDLE 7` (la guarda rechaza sin tocar `epoca` cuando el estado no
  es PAUSED/CONVERGED).
- `python app.py` arranca y `Enjambre (kernel): 3 modelos` confirma
  `config.MODULO_DEFECTO` en efecto.
- `python main.py`, prueba manual IDLE→RUNNING→PAUSED (botón Reiniciar
  visible)→clic Reiniciar→IDLE→... repetida varias veces, traza real:
  ```
  [estado] IDLE → RUNNING
  [estado] RUNNING → PAUSED
  [estado] PAUSED → RUNNING
  [estado] RUNNING → PAUSED
  [estado] PAUSED → IDLE
  ```
  (y repeticiones análogas) — nunca aparece `PAUSED → RUNNING` como
  resultado del botón Reiniciar, solo `PAUSED → IDLE`.

Nota de rendimiento a vigilar en §4.0.c (no bug de esta subtarea): en
CONVERGED, el clic en el botón principal ahora dispara
`regenerar_enjambre()` de forma síncrona dentro del callback. Con hasta 8
modelos es solo construcción de redes, no entrenamiento — debería ser
imperceptible; si se nota un tirón en la UI al pulsar Reiniciar, es
candidato a mover al hilo de entrenamiento, no un defecto de D16.

---

### §4.0.c — Hilo de entrenamiento (D19), evento_parada, cola de eventos (D31) y rollback (D30) ✅

El enjambre entrena de verdad desde la aplicación. `config.TIMEOUT_JOIN_HILO_S = 2.0`.

- **`enjambre.py` — parada cooperativa, cambio mínimo sobre código de M3.**
  `paso_modelo(..., evento_parada=None) -> dict | None`: al inicio de cada
  iteración del `for` de batches (línea 276) devuelve `None` si el evento está
  activo. El aborto queda antes del append al historial (336) y del snapshot
  (338–343), así que una época abortada no deja rastro (D19).
  `avanzar_enjambre(..., evento_parada=None)` lo propaga, comprueba el evento
  antes de arrancar cada modelo, y ante un `None` hace `break` — no `continue`:
  `verificar_convergencia` tiene efecto secundario sobre `contador_conv` (401)
  y lo evaluaría contra la época ANTERIOR, adelantando la convergencia. Su
  valor de retorno se sigue ignorando (corolario D25).
  Ambos parámetros son el ÚLTIMO y con default `None`: `benchmark.py` llama a
  las dos funciones solo con posicionales y no se tocó.

- **`app.py` — el hilo vive junto al estado que manipula.** `motor.hilo`,
  `motor.evento_parada`, y `cola_eventos = queue.Queue()` a nivel de módulo.
  `arrancar_hilo()` / `detener_hilo()` devuelven bool y **esos retornos no se
  ignoran**: `iniciar()` y `continuar()` revierten a PAUSED si el hilo no
  arrancó (nada de RUNNING sin hilo) y `detener()` se queda en RUNNING si el
  join expiró (nada de PAUSED con un hilo vivo escribiendo `motor.modelos`).
  `detener()` drena la cola antes de transicionar, para procesar un
  `('terminado',)` pendiente mientras todavía estamos en RUNNING.

- **D31 (nueva) — el hilo nunca toca la UI.** `_bucle_entrenamiento` no
  escribe en `estados.app` ni llama a `dpg` jamás: lee `estados.app` tres
  veces *antes* del `while` (época, tope de épocas y dispositivo, copiados a
  locales) y a partir de ahí solo escribe en `motor.modelos` y publica en
  `cola_eventos`. Toda transición de estado y todo `dpg` ocurren en
  `procesar_eventos()`, que corre en el hilo principal desde el render loop.
  Verificado: `grep -n "dpg\." app.py` → **0 coincidencias en todo el
  archivo**; las únicas líneas `estados.` dentro del cuerpo del hilo
  (140–142) son las tres lecturas previas al bucle.
  *Justificación*: es la misma frontera que D20 impone al hilo visual, pero
  por el otro lado — Dear PyGui no es thread-safe, y una transición de estado
  disparada desde el hilo dejaría la etiqueta del botón desincronizada del
  estado real sin que ningún callback lo note.

- **D30 (nueva) — rollback de la época abortada.** `avanzar_enjambre` entrena
  los modelos EN SERIE, así que al parar a media época unos modelos ya la
  completaron y otros no: sin revertir, los historiales quedarían de
  longitudes desiguales y el enjambre dejaría de ser comparable.
  `_capturar_estado_modelos()` fotografía **cinco** campos por modelo antes de
  cada época y `_revertir_epoca_abortada()` los restaura. No basta
  `len(historial)`: los criterios de §3.4 escriben también `contador_conv`,
  `estado`, `motivo` y `epoca_final` — un modelo que cruzó a terminal durante
  la época abortada quedaría muerto por una época inexistente, y un
  `contador_conv` inflado adelantaría la convergencia después.
  *Coste aceptado*: se tira una medición ya calculada y los pesos quedan un
  paso adelantados respecto al historial — la misma clase de coste que D19 ya
  acepta. A cambio se conserva la comparación controlada de §5.2/D23.

- **Comprobación de `enjambre_terminado` AL INICIO del `while`**, no al final:
  un enjambre ya terminal (p.ej. "Continuar" tras la carrera fin/parada de
  más abajo) emitiría `('epoca_fin', n)` sin que ningún historial creciera,
  rompiendo el invariante `epoca == len(historial)` por la otra punta.

- **`try/except Exception` alrededor del bucle** → evento `('error', repr)`,
  `MSG_ERROR_HILO` y vuelta a PAUSED. Sin él, un `MemoryError` en CPU (que el
  `except RuntimeError` de `avanzar_enjambre` NO atrapa — ver la nota ⚠️ de
  portabilidad) mataría el hilo daemon dejando la app en RUNNING para siempre.

- **`_imprimir_epoca` indexa por número de época**, no por `historial[-1]`.
  Detectado en la verificación de esta subtarea: con más de un `epoca_fin`
  drenado de golpe, `historial[-1]` ya es la última época entrenada y las
  cabeceras "época 2/3/4" salían con **los mismos números a cuatro decimales**.
  Se usa `historial[epoca-1]`, con caída a `historial[-1]` marcada `†` para un
  modelo muerto antes de esa época (historial más corto). Sigue leyendo del
  historial, así que el corolario de D25 se respeta igual.

- **`main.py`**: `app.arrancar()` tras `show_viewport()` (el motor no se
  arrancaba desde ningún sitio — `motor.modelos` era `None` y el primer clic
  habría reventado el hilo), `dpg.set_exit_callback(lambda: app.cerrar())`, y
  `app.procesar_eventos()` en cada frame. Se reescribió además la prosa del
  render loop y del docstring del módulo: ambos anunciaban "ejecutar épocas de
  entrenamiento dentro del loop", que es exactamente el diseño que **D19
  descartó**.

**Verificación** (evidencia en la sesión, no afirmaciones):
- `grep -n "dpg\." app.py` → 0. Las tres lecturas de `estados.app` del hilo
  están en 140–142, antes del `while` de 145. `enjambre_terminado` (150)
  aparece antes de `_capturar_estado_modelos` (154).
- `benchmark.py` sin tocar (`git diff --name-only` vacío): su propia
  `medir_modelo` (que llama `paso_modelo` con 4 posicionales, línea 147) y
  `avanzar_enjambre` con los 6 posicionales de 393/490 corren sin error.
- **D30, la prueba que justifica la subtarea**: harness headless con tres
  paradas en momentos distintos de la época (1.5 s, 4 s, 7 s) →
  `longitudes=[0,0,0] epoca=0`, `[0,0,0] epoca=0`, `[1,1,1] epoca=1`; todas
  iguales entre sí E iguales a `estados.app.epoca` en las tres. Reanudar tras
  la última parada: `antes=[1,1,1] despues=[4,4,4] epoca=4`, sin duplicar
  entradas. 0 fallos, y 0 snapshots huérfanos.
- GUI: la ventana responde a resize, hover y arrastre del slider mientras
  entrena; consola con métricas época a época. Corrida ininterrumpida de 10
  épocas → `RUNNING → CONVERGED` con los tres modelos en `no_convergido`
  (`MSG_EPOCAS_MAX`), épocas estrictamente 1→10 sin repeticiones. Cierre de
  ventana entrenando: proceso termina limpio, sin traceback.

**Tiempo de parada medido en este hardware (RTX 3060, kernel/Fashion-MNIST,
n_train=10000), primera medición en esta subtarea**: 10 paradas → mín. 28 ms,
máx. 674 ms, mediana ~46 ms. Se partía en dos grupos limpios: **28–47 ms**
cuando la parada llegaba durante los batches de entrenamiento (consistente
con los ~112 ms de D19, aquí más rápido por GPU) y **518–674 ms** cuando
llegaba durante la **fase test** (`enjambre.py` 306–325), que recorría las
10000 imágenes de test **sin ningún check de `evento_parada`**. 3 de 10
paradas quedaron por encima del medio segundo del criterio de aceptación del
Plan por esta razón. **Corregido en §4.0.c.1** — ver esa sección: con el
check añadido a la fase test, la medición de seguimiento da 10/10 paradas
por debajo de 55 ms.

**D22 se implementó en §4.0.d** (ver esa sección): `SNAPSHOT_CADA_N = 1`,
snapshot de época 0 y purga posterior a `epoca_final`.

---

### §4.0.c.1 — cierre de la verificación de D30 y del criterio de parada de §4.0 ✅

Tres correcciones pequeñas sobre §4.0.c, encontradas al someter esa
verificación a más escrutinio.

- **Instrumentación de D30 en producción** (`app.py`,
  `_revertir_epoca_abortada`): la prueba de longitudes iguales de §4.0.c no
  distingue "el rollback revirtió algo" de "no había nada que revertir" —
  ambos dan el mismo resultado observable. Ahora imprime
  `[D30] descartadas=[...] snapshots=[...]` con las épocas y snapshots
  descartados por modelo. Queda en producción: es barato y hace observable el
  invariante en vivo, no solo inferible.

- **Check de `evento_parada` en la fase test** (`enjambre.py`, dentro del
  `with torch.no_grad():` del bucle de test, antes de mover cada batch al
  dispositivo): la fase test recorría 10000 imágenes sin ninguna
  comprobación — la causa exacta, medida en §4.0.c, de que 3 de 10 paradas
  superaran el medio segundo (hasta 674 ms). Mismo patrón que en train: el
  `return None` queda antes del append al historial (336) y del snapshot
  (338), así que abortar a media evaluación tampoco deja rastro. Docstring de
  `paso_modelo` actualizado: el aborto puede ocurrir en train o en test.

- **Offset de `_imprimir_epoca` confirmado, no solo argumentado**: `historial`
  es 0-indexed y `epoca` 1-indexed; `historial[epoca-1]` es el índice
  correcto. Verificado con datos reales (ver abajo): la cabecera "época 3" y
  `historial[2]` del mismo modelo coinciden dígito a dígito en `J_train`,
  `J_test` y `accuracy_test`.

**Verificación** (evidencia en la sesión, no afirmaciones):

- **(a)+(b) — 10 paradas en momentos aleatorios de la época** (semilla fija,
  esperas entre 0.3 s y 6.0 s), con el print de D30 y el tiempo de join
  medidos en cada una:

  | # | espera | join (ms) | descartadas (por modelo) | longitudes | época |
  |---|--------|-----------|---------------------------|------------|-------|
  | 1 | 2.15s | 37.4 | `[], [], []` | [0,0,0] | 0 |
  | 2 | 1.16s | 55.4 | `[], [], []` | [0,0,0] | 0 |
  | 3 | 4.01s | 39.4 | `[1], [1], []` | [0,0,0] | 0 |
  | 4 | 0.71s | 44.0 | `[], [], []` | [0,0,0] | 0 |
  | 5 | 3.35s | 41.4 | `[1], [], []` | [0,0,0] | 0 |
  | 6 | 2.38s | 44.6 | `[1], [], []` | [0,0,0] | 0 |
  | 7 | 0.63s | 46.8 | `[], [], []` | [0,0,0] | 0 |
  | 8 | 3.19s | 42.8 | `[1], [], []` | [0,0,0] | 0 |
  | 9 | 0.51s | 32.7 | `[], [], []` | [0,0,0] | 0 |
  | 10 | 2.77s | 53.0 | `[1], [], []` | [0,0,0] | 0 |

  6 de las 10 paradas reportan `descartadas` con al menos un valor distinto
  de `[]` (paradas 3, 5, 6, 8, 10, y la que abre la corrida siguiente:
  `descartadas=[[4], [4], []]`) — **no** el caso `descartadas=[0,0,0]` en las
  diez que habría exigido detenerse a investigar. Cada vez que un modelo
  completa la época antes de que llegue la parada, D30 la descarta y el
  historial vuelve a la longitud previa: por eso `longitudes` sigue en
  `[0,0,0]` incluso cuando `descartadas` no está vacío — es la prueba de que
  el rollback tiene efecto, no de que no hacía falta. En las 10, todas las
  longitudes son iguales entre sí e iguales a `estados.app.epoca`.
  Tiempos de join: `[37.4, 55.4, 39.4, 44.0, 41.4, 44.6, 46.8, 42.8, 32.7,
  53.0]` ms — **máx. 55.4 ms, 0/10 por encima de 500 ms** (antes: 3/10, hasta
  674 ms). El check de la fase test cierra la brecha que medía §4.0.c.

- **(c) — `benchmark.py` sigue sin tocarse** y corre con el nuevo check:
  `medir_modelo` (4 posicionales) → `ep1=2.77s med=1.87s`; `avanzar_enjambre`
  (6 posicionales) → 3 métricas, historiales `[3, 1, 1]`.

- **(d) — offset de `_imprimir_epoca`**: corrida de 3 épocas sin interrupción,
  cabecera de consola vs. `historial[2]` directo del mismo modelo:
  ```
  ── época 3 ──
    [0] Kernel 3×3   J_train=0.2618  J_test=0.3752  acc=0.8693

  [offset] historial[2]: epoca=3 J_train=0.261845 J_test=0.375246 acc=0.869300
  ```
  Coinciden dígito a dígito en la precisión mostrada por consola.

**Criterio de §4.0 del Plan: de parcial a cumplido.** Con el check en ambas
fases, las 10 paradas de esta verificación (y las 10 de §4.0.c que ya caían
en entrenamiento) quedan todas por debajo de 100 ms, muy por debajo del medio
segundo exigido.

---

### §4.0.d — D22 (`SNAPSHOT_CADA_N=1`, snapshot de época 0, purga posterior a `epoca_final`) y D32 (purga del snapshot NaN del divergente) ✅

Última subtarea de §4.0. Sin UI, sin visualización, sin slider — eso es §4.5.

- **`config.py`**: `SNAPSHOT_CADA_N` 5 → 1. Se guarda snapshot en todas las
  épocas, incluida la 0.

- **`enjambre.py` — snapshot de época 0 en `_crear_modelo`**, no en
  `app.regenerar_enjambre()`: la red ya está construida e inicializada justo
  después de `red = TalleCNN(arquitectura).to(dispositivo)`, antes de
  cualquier paso de optimización. Va ahí para que sea cierto por **todos**
  los caminos, incluido `benchmark.py` — D16 exige que tras "Reiniciar" los
  Grad-CAM de época 0 se puedan mostrar sin haber entrenado nada.

- **D32 (nueva) — la purga distingue divergencia real de OOM.**
  `paso_modelo` guarda el snapshot de la época **antes** de que
  `avanzar_enjambre` evalúe la divergencia de esa misma época (§7.5 de la
  spec ya lo documentaba). Un modelo que diverge por `nan`/`explosion` en la
  época `t` deja `snapshots[t]` con pesos `NaN`: la purga corta en
  `epoca_final` **inclusive** para esos dos motivos. Para convergencia,
  límite de épocas y `sin_memoria` (OOM), `epoca_final` es una época sana y
  se conserva: corte en `epoca_final + 1`.
  El caso `sin_memoria` es la razón de que la distinción sea por *motivo* y
  no por `estado == "divergente"`: el OOM aborta `paso_modelo` a media
  época, ANTES del append al historial y del snapshot — la época que falló
  nunca se anexó ni se snapshoteó, así que `epoca_final = len(historial)`
  apunta a la última época sana, ya snapshoteada en una pasada anterior.
  Tratarla como las otras dos purgaría el único snapshot navegable que le
  queda a ese modelo, dejándolo sin ninguna época inspeccionable — un caso
  límite (OOM en la primera época, `epoca_final=0`) que además habría
  intentado purgar el snapshot de época 0, violando D16.
  Implementado como `_purgar_snapshots_posteriores(modelo_dict)`, llamado en
  los 4 puntos de `avanzar_enjambre` donde un modelo pasa a estado terminal
  (OOM, divergencia, convergencia, límite), justo después de asignar
  `epoca_final`.
  El snapshot de época 0 nunca se purga: con claves ≥ 1 en toda terminación
  real (incluida `sin_memoria` en la primera época, donde `epoca_final=0` y
  el corte es `0+1=1`), `k >= corte` no lo alcanza.

**Verificación** (evidencia en la sesión, no afirmaciones):
- Modelo entrenado 8 épocas sin terminar: `sorted(snapshots.keys()) ==
  [0,1,2,3,4,5,6,7,8]`, 9 claves.
- Época 0 no es un alias: forward de `snapshots[0]` vs. `snapshots[3]` sobre
  la misma imagen → `max|diff| = 4.14` (difieren).
- Convergencia forzada en la época `t`: `estado=convergido epoca_final=t`,
  `max(snapshots.keys()) == t`, `t` presente.
- **Divergencia NaN forzada en la época `t` (D32)**, con corrupción real de
  los pesos replicando el orden exacto de `paso_modelo` (snapshot antes de
  detectar): `estado=divergente motivo=nan`, `t` purgado —
  `max(snapshots.keys()) == t-1`, `0` sigue presente, y
  `torch.isfinite(...).all()` es `True` sobre **todos** los tensores
  supervivientes.
- **OOM en la primera época** (caso límite señalado en revisión, no
  contemplado por la primera redacción de esta subtarea): `epoca_final=0`,
  `snapshots == {0: ...}` — el snapshot de época 0 sobrevive porque
  `motivo="sin_memoria"` queda fuera del corte agresivo. Sin la exclusión
  por motivo, este caso habría dejado al modelo sin ningún snapshot
  navegable, un fallo silencioso del mismo tipo que la nota de OOM-solo-en-CUDA
  de NOTAS DIFERIDAS.
- **Compatibilidad con D30**: hilo real vía `app.py`, parada forzada tras
  completar 1 de 3 modelos en la época 4 → `[D30] descartadas=[[4], [], []]
  snapshots=[[4], [], []]` — exactamente un snapshot descartado por modelo
  que completó la época abortada. Longitudes iguales entre sí e iguales a
  `estados.app.epoca` tras el rollback; snapshot de época 0 intacto en los
  tres modelos.
- **Memoria real** (no solo estimación): 3 modelos del módulo Kernel × 10
  épocas → **6.803 MB**. Contraste con la estimación de la spec (§7.5: 8
  modelos × 30 épocas × A5/1.03 MB ≈ 247 MB) — consistente, Kernel usa
  arquitecturas más chicas que A5.
- `benchmark.py --fases 6` corre sin tocarlo: `[6.2] snapshot=1.03 MB total
  4mod×50snap=0.202 GB`, con `n_snap = 50 // SNAPSHOT_CADA_N = 50` (antes 10)
  — confirma que la aritmética de §6.2 sigue la constante sin cambios de
  código en `benchmark.py`.

Con esto, §4.0 (a, b, c, c.1, d) queda completo. Sigue §4.1 (Grad-CAM).

---

### §4.1.a — gradcam.py verificado en consola, sin UI (D33–D38) ✅

Dos archivos nuevos: `gradcam.py` (producción, raíz) con
`localizar_convs`, `_localizar_puntos_captura`, `ResultadoGradCAM`,
`calcular_grad_cam` y `extraer_feature_maps`; `experimentos/verificar_gradcam.py`
(arnés desechable, re-ejecutable) con V1–V7. Imports de `gradcam.py`
limitados a `numpy`, `torch`, `torch.nn`, `torch.nn.functional` y
`typing` — nunca `config`/`app`/`estados`/`ui`/`dearpygui`/`enjambre`/
`datos`/`modelo`, para no romper la frontera de capas. Sin hilos, sin
snapshots: recibe la red ya construida y en `.eval()`; la reconstrucción
del clon desde snapshot (D20) es responsabilidad de quien llama, en §4.2.

`TalleCNN` (`modelo.py`) NO guarda `self.arquitectura` como atributo —
solo `self.canales_entrada` y `self.usar_ae`. El assert de coherencia de
D26 (`len(convs) == len(arquitectura["filtros"])`) no se pudo instalar
dentro de `localizar_convs` por esa razón; vive solo en el arnés, donde
`modelo_dict["arquitectura"]` sí está disponible por separado (detalle en
NOTAS DIFERIDAS, deuda de §4.2).

**Verificación** (evidencia de la corrida V1–V7 en esta sesión, no
afirmaciones):

- **V1 — formas en A0–A5** (los seis modelos, no el cap de 4 de CPU):
  conteo de bloques Conv coincidente con `len(arquitectura["filtros"])`
  en los seis (A0=1, A1=1, A2=2, A3=2, A4=3, A5=3). `cam.shape==(28,28)`
  y rango en `[0,1]` en los seis. Formas nativas de captura (pre-pool):
  A0/A1 en `(28,28)`, A2/A3 en `(14,14)`, A4/A5 en `(7,7)`.
  `extraer_feature_maps`: A0 → `[(8,28,28)]`; A3 → `[(8,28,28), (16,14,14)]`
  — no `[(8,14,14), (16,7,7)]` como sugiere la prosa de §7.3 (ver D34).

- **V2 — identidad de `F.interpolate` a tamaño igual, diferencia real al
  cambiar tamaño**: A0 (captura nativa 28×28) da `max|diff|=0.0` exacto
  contra sí mismo interpolado a 28×28, tanto en `mode="bilinear"` como en
  `mode="nearest"`. A3 (captura nativa 14×14), al subir a 28×28,
  `max|diff|` entre `bilinear` y `nearest` = **1.0394117271061987e-04**
  — > 0, confirma que la interpolación bilineal sí actúa y que el 0.0 de
  A0 no es un artefacto de una comparación trivial.

- **V3 — D20 y BatchNorm** (modelo `V2 BN`, `usar_bn=True usar_ae=False`,
  confirmado por arquitectura, no por posición): clon en `.eval()`, 5
  llamadas a `calcular_grad_cam` → `max|diff running_mean|=0.0`,
  `max|diff running_var|=0.0`. Contraejemplo — clon en `.train()`, un
  forward directo (sin pasar por `calcular_grad_cam`) →
  `max|diff running_mean|=0.08484140038490295`,
  `max|diff running_var|=0.08651202917098999` (discrimina: si (a) diera
  0.0 con este contraejemplo también, no probaría nada). La guarda de
  D20 dispara `RuntimeError` sobre el clon en `.train()`, mensaje
  capturado y citando D20 explícitamente.

- **V4 — D21, sin contaminación de `.grad`**: tras `calcular_grad_cam`,
  **0 de 12** parámetros con `.grad != None`. Contraejemplo — mismo
  modelo, `logits[0,c].backward()` directo → **12 de 12** parámetros con
  `.grad != None`.

- **V5 — caso degenerado forzado** (modelo `Kernel 3×3`, `usar_bn=False`
  confirmado antes de forzar nada — con BN entre Conv y ReLU la prueba no
  mediría lo mismo): pesos de la última Conv a cero y bias a `-1e6` →
  `degenerada=True`, `cam_max_bruto=0.0` exacto. Contraejemplo — mismo
  modelo sin tocar → `degenerada=False`,
  `cam_max_bruto=0.0004953566240146756` (discrimina).

- **V6 — costo** (CPU y CUDA, 20 repeticiones tras 3 de calentamiento):
  en CPU, `calcular_grad_cam` media 0.945 ms (A5) / 1.101 ms (kernel[0]);
  `extraer_feature_maps` media 0.450 ms (A5) / 0.302 ms (kernel[0]).
  Proyección de una actualización completa del enjambre (A5 × 4 modelos
  + 1 `feature_maps`, peor caso CPU) ≈ **4.2 ms**, frente a ~17 600 ms de
  una época medidos en §3.5 (A3/Fashion-MNIST) — margen ≈ **4159×**. En
  CUDA, `calcular_grad_cam` media 1.665 ms (A5) / 1.615 ms (kernel[0]);
  proyección (A5 × 8 modelos + 1 `feature_maps`) ≈ **14.0 ms**. Esto
  mide solo `calcular_grad_cam`/`extraer_feature_maps`, NO el costo real
  del hilo visual por época — ver deuda en NOTAS DIFERIDAS.

- **V7 — `usar_ae=True`, el decoder queda excluido** (modelo `V1 AE`,
  `usar_ae=True usar_bn=False`, confirmado por arquitectura): (a)
  `localizar_convs` devuelve exactamente **2** capas (`N` esperado = 2),
  tipos `['Conv2d', 'Conv2d']` — ninguna `ConvTranspose2d`. (b)
  `calcular_grad_cam` corre sin excepción, `cam.shape=(28,28)`, igual a
  la forma de la imagen de entrada. (c) `red.decoder` tiene **4**
  parámetros; tras la llamada, **0** de esos 4 tienen `.grad != None`.
  (d) `extraer_feature_maps` devuelve exactamente **2** arrays
  (`[(8,28,28), (16,14,14)]`), no 2+2 — nada del decoder aparece en el
  resultado.

**Decisiones de diseño cerradas en esta sesión** (siguiendo la numeración
de D16–D32; D33 es la corrección de la pseudocódigo de §7.2, ver también
`TalleCNNspec.md`):

**D33** — La pseudocódigo de §7.2 tiene cuatro errores, corregidos en
`gradcam.py` (comentario in situ) y anotados en la spec:
`pesos_canal * activaciones` revienta por broadcasting (`[B,K]` contra
`[B,K,H,W]`) — correcto: `pesos_canal[:, :, None, None] * activaciones`
con `.sum(dim=1, keepdim=True)`; `F.interpolate` sin `mode` usa
`"nearest"`, no bilinear — correcto: `mode="bilinear",
align_corners=False`, con `size=imagen.shape[-2:]`, nunca una constante
28/32; la normalización `(cam-min)/(max+eps)` no resta el mínimo en el
denominador — correcto: `(cam-min)/(max-min+EPS_NORM)`; `logits[:,c]` es
`[B]` y `torch.autograd.grad` exige escalar — correcto: `logits[0,c]`
(contrato de una imagen por llamada).

**D34** — Punto de captura = salida del ReLU de cada bloque Conv
(pre-pool), la misma para Grad-CAM y feature maps. Alternativa
descartada: post-pool, que igualaría resoluciones en el módulo Pooling
pero dejaría las miniaturas de A3 en 7×7 en vez de 14×14 — la resolución
de origen se prefiere el doble de grande para una miniatura mostrada a
~48 px. Efecto colateral anotado: en el módulo Pooling, Max y Avg
capturan a 14×14 y "sin pool" (stride 2) a 7×7 — todas se interpolan a
28×28 para mostrarse, pero la granularidad real difiere entre celdas del
mismo enjambre; a revisar visualmente en §4.1.b antes de que §4.4 se
comprometa con una política de normalización.

**D35** — Clase objetivo = etiqueta verdadera de la imagen del carrete,
igual para todos los modelos del enjambre. Se descarta el argmax por
modelo (lectura literal de §7.2) porque en época 0 cada modelo predice
una clase arbitraria y las celdas responderían preguntas distintas justo
donde la comparación tiene que ser controlada. Como el carrete tiene una
imagen por clase y `etiquetas_carrete = list(range(n_clases))`
(`app.py:91`), la etiqueta verdadera es exactamente `imagen_activa_idx`.

**D36** — La guarda de D20 dentro de `gradcam.py` es `raise RuntimeError`,
no `assert` (los `assert` desaparecen con `python -O`, y esta guarda
existe precisamente contra un fallo silencioso). Es PARCIAL: detecta la
red en modo entrenamiento durante la fase de train, pero no durante la
fase de test, donde `paso_modelo` ya la dejó en `.eval()` — contra eso no
hay defensa posible desde este archivo sin romper la frontera de capas.
La protección real sigue siendo D20 en el llamador (reconstruir siempre
desde snapshot, nunca pasar la red viva).

**D37** — `gradcam.py` deriva el dispositivo de
`next(red.parameters()).device` y mueve la IMAGEN ahí; no lleva
parámetro de dispositivo y nunca llama `red.to(...)`, que es in-place
sobre los módulos y mutaría la red del llamador como efecto secundario.
La política CPU-por-defecto/CUDA-si-disponible es de §4.2.

**D38** — `calcular_grad_cam` devuelve `ResultadoGradCAM(cam,
clase_predicha, prob, cam_max_bruto, degenerada)`, no un array crudo.
`cam_max_bruto` existe porque la normalización min-max estira a `[0,1]`
incluso un mapa casi plano: sin la amplitud bruta no se distingue
estructura real de ruido reescalado, justo lo que hay que juzgar en
época 0. El caso degenerado se reporta en el campo `degenerada`, NO se
imprime desde `gradcam.py` — correría 8 veces por época en el hilo
visual y sería ruido; avisar al usuario es responsabilidad de §4.3.

Con esto, §4.1.a queda cerrada. Sigue §4.1.b (inspección visual de
heatmaps a PNG, sin Dear PyGui todavía).

---

### Auditoría general de conjunto tras el cierre de §4.1.a ✅ (documentación)

Primera auditoría de la cadena completa dataset → enjambre → entrenamiento en
hilo → snapshots → Grad-CAM/feature maps, hecha antes de abrir §4.1.b. Fue de
lectura y reporte: las correcciones se aplican una a una después. Esta entrada
registra las dos que ya aterrizaron en `TalleCNNspec.md`. **Ningún `.py` se
tocó**, ni en la auditoría ni en esta sesión de documentación.

**Verificado sin hallazgos** (grep contra disco, no prosa — el método que
cerró I06):

- **D21** — un solo `.backward()` en todo el código de producción
  (`enjambre.py:308`, dentro de `paso_modelo`, entrenamiento legítimo); cero
  `register_full_backward_hook` / `register_backward_hook`; `autograd.grad`
  solo en `gradcam.py:223`.
- **D26** — cero accesos por índice literal `encoder[...]` en producción.
- **D30** — `gradcam.py` no toca `historial` ni `snapshots`: cero
  referencias en código, las 5 apariciones de "snapshot" son prosa de
  docstring.
- **D33** — las cuatro correcciones de la pseudocódigo están en el cuerpo de
  la función, no solo en el comentario: `gradcam.py:228` (broadcasting),
  `:230-231` (`mode="bilinear"` y `size=x.shape[-2:]`), `:240`
  (normalización con el mínimo en el denominador), `:223` (`logits[0, c]`
  escalar).
- **Texto base intacto** en las 14 secciones anotadas con ⚠️: nadie lo
  reescribió al insertar la corrección posterior.

**Corrección 1 — D35 anotada en spec §7.2.** Era el hallazgo que bloqueaba
§4.1.b. El bullet del heatmap (`TalleCNNspec.md:391`) decía "para la clase
predicha por ese modelo" — argmax por modelo, exactamente lo que D35
descartó — y **no tenía ninguna anotación**: quien implementara §7.2 leyendo
la spec habría implementado el argmax. La ⚠️ va **inmediatamente después de
ese bullet**, no al final de la lista, aunque eso parta la enumeración en
dos. El criterio es el modo de fallo, no la estética: la regla del patrón no
es "el bloque `>` va tras un párrafo" sino "va pegado a lo que corrige", y
una anotación tres bullets más abajo deja un camino real en que el lector se
detiene antes de llegar — el mismo patrón de I06, información correcta en un
sitio que nadie miró. El texto base se conserva verbatim bajo la ⚠️
(verificado: `grep -n "clase predicha por ese modelo"` sigue dando su línea
original, intacta). La anotación añade además el **contrato para los
consumidores** de §4.1.b/§4.2/§4.3: la clase objetivo se lee de
`motor.etiquetas_carrete[motor.imagen_activa_idx]`, nunca de
`imagen_activa_idx` directamente ni del argmax del modelo — hoy coinciden,
pero solo por accidente del carrete actual (una imagen por clase, en orden de
clase) y §4.6 puede romperlo.

**Corrección 2 — D34 estaba anotada con el número de D33.** El bloque de
anotación pre-pool de §7.3 (entonces `spec:468`, hoy `spec:490` tras la
Edición 1) abría con "Corregido — D33 (§4.1.a…)" pero su contenido
—punto de captura pre-pool y dimensiones reales, 28×28 y 14×14 para A3— es
**D34**. D33 son los cuatro errores de la pseudocódigo, correctamente
anotados unas líneas antes. Corregido únicamente el número; ni una palabra
más de ese bloque se tocó.

**Pendiente de la auditoría, fuera del alcance de esta sesión** (el informe
completo tiene el detalle y la evidencia de cada uno):

- **Bloquean §4.1.b**: `datos.desnormalizar` no existe y `mu`/`sigma` no se
  propagan al motor — `preparar_loaders` los recibe (`datos.py:314`), los usa
  solo para el transform de aug (`:331`) y no los devuelve. Vía limpia
  disponible sin recalcular: `datos.obtener_normalizacion`, que para los
  cuatro datasets resuelve por `NORM_HARDCODED` o por el caché sin tocar
  `dataset_train`.
  **→ ✅ RESUELTO en el commit siguiente** (el hallazgo se conserva tal como
  la auditoría lo encontró). La solución no fue la vía que este bullet
  proponía: en vez de llamar a `obtener_normalizacion`, se capturan mu/sigma
  del retorno de `obtener_dataset` que `cargar_dataset` **ya llamaba y
  descartaba** (`app.py:65`), sin añadir ninguna llamada. La firma de la
  función nueva es `desnormalizar(tensor, mu, sigma)`.
- **Bloquean §4.2**: `feature_maps_conv1`/`conv2` fijos en
  `enjambre.py:64-65`, que además contradicen D26 **también en spec §14**
  (los dos campos del bloque de estructura de datos — el informe de auditoría
  los citó como `spec:1035-1037`, **cita equivocada**: la ubicación real
  era `:1062-1063`, hoy `:1084-1085`), donde no hay anotación — corregir el
  código sin anotar §14 dejaría la spec contradiciéndose a sí misma; el assert de
  coherencia de D26 ausente de producción; y el costo de reconstruir
  `TalleCNN` + `load_state_dict` por modelo por época, nunca medido (V6 midió
  solo `calcular_grad_cam`/`extraer_feature_maps`).
  **→ ✅ RESUELTO / DECIDIDO en §4.1.b y §4.2.a** (el hallazgo se conserva tal
  como la auditoría lo encontró). Los tres elementos, por separado: (1) los
  campos fijos `feature_maps_conv1`/`conv2` — resueltos en §4.2.a, D43, tanto
  en `enjambre._crear_modelo` como en la spec §14, que queda anotada; (2) el
  assert de coherencia de D26 — decidido en D42 (excepción explícita
  `RuntimeError`, capturada por modelo, alojada donde se reconstruye el clon
  desde snapshot), pendiente de implementar en §4.2.b; (3) el costo de
  reconstruir `TalleCNN` + `load_state_dict` por modelo por época — MEDIDO en
  §4.1.b, V8: ~1.358 ms de reconstrucción y ~0.923 ms de Grad-CAM por modelo
  (n=13, segunda corrida, sin coste de inicialización en frío), ~18–20 ms por
  época con ocho modelos.
  **Cita corregida**: este bullet situaba los dos campos de la spec en
  `:1084-1085`; la ubicación real hoy es `:1114-1115` (verificado en §4.2.a).
  El archivo volvió a crecer por encima del punto citado — mismo modo de fallo
  que el commit `d0d9317`. Se ancla por símbolo: spec §14, bloque
  `modelos: list[{...}]`.
- **Del arnés de §4.1.a**: V7(c) es **vacua** — medido, `logits[0,c].backward()`
  deja el decoder con **0 de 4** parámetros con `.grad`, porque `logits` no
  depende del decoder; la sub-prueba pasaría igual con la implementación que
  D21 prohíbe. V7(a), (b) y (d) no están afectadas, y V4 ya cubre lo que
  V7(c) pretendía probar (0/12 vs 12/12). Además, el determinismo del arnés
  es **posicional**: reproducible entre procesos (dos corridas dieron
  `cam_max_bruto=0.0004953566240146756` idéntico) pero no intra-proceso
  (dos `_enjambre_kernel` seguidos tras una sola siembra dan valores
  distintos), porque V1/V5/V7 llaman a los generadores internos saltándose
  `generar_enjambre`, la única que siembra. Y el arnés necesita
  `PYTHONPATH=.` para correr desde la raíz, cosa que no está documentada.
- **`TalleCNN_Plan.md` quedó explícitamente fuera de alcance** y arrastra tres
  desajustes: el slider de épocas máximas (`:459`, "10–100, paso 5, default
  según dataset") sin la ⚠️ que la spec sí tiene; `SNAPSHOT_CADA_N = 5` como
  default en `:226` y `:293`, superado por D22; y el `.clone()` del carrete
  pedido en `datos.py` (`:432`) cuando se hizo en `app.py:89-90`, por razón
  documentada.

---

### Desbloqueo previo a §4.1.b — mu/sigma en el motor y `datos.desnormalizar` ✅

Trabajo de código que la auditoría identificó como bloqueante de §4.1.b: el
carrete guarda tensores **ya normalizados** (`obtener_dataset` los construye
con `T.Normalize`) y el fondo del PNG de inspección necesita los píxeles
crudos en [0,1]. Alcance cerrado a `app.py`, `datos.py` y un arnés nuevo; no
se tocó `preparar_loaders` (ni su firma ni su retorno) ni ninguno de los
otros ocho módulos de producción.

- **`app.py` — `EstadoMotor.mu` y `EstadoMotor.sigma`.** Junto a los campos
  de dataset/loaders, con el comentario de por qué existen.
- **`app.py` — `cargar_dataset` captura los valores.** La llamada a
  `datos.obtener_dataset` de `app.py:65` **ya existía** y descartaba su
  retorno entero; ahora se le toman `mu`/`sigma`. **No se añadió ninguna
  llamada nueva** y no se usó `obtener_normalizacion` (la vía que proponía
  el bullet de la auditoría): los valores ya venían en el camino existente.
  De paso se corrigió la cuenta de construcciones del Dataset del comentario
  de esa llamada — ver la nota ampliada en NOTAS DIFERIDAS.
- **`datos.py` — `desnormalizar(tensor, mu, sigma)`.** Deshace `T.Normalize`
  por canal. Decisiones que quedan en el docstring, no solo aquí:
  - **Firma con los valores, no con el nombre del dataset.** La nota
    diferida anticipaba `desnormalizar(tensor, dataset_nombre)`; se
    descartó para que la función quede pura — sin `config`, sin conocer
    nombres de datasets y sin depender del caché de normalización.
  - **`mu`/`sigma` son tuplas de `float`, no tensores** (verificado en el
    Paso 0: `(0.286,)` para Fashion-MNIST, tres valores para SVHN). El
    tensor de escalas se construye dentro con el `dtype` y el `device` del
    tensor de entrada, para no promover a float64 ni cruzar CPU/GPU en
    silencio.
  - **Broadcasting por canal con reshape explícito** a `(C,1,1)` o
    `(1,C,1,1)`, nunca escalar.
  - **Guarda de longitud, `RuntimeError` y no `assert`** (misma razón que
    D36: los `assert` desaparecen con `python -O`). Con `C=3` y `mu` de
    longitud 1, el reshape a `(1,1,1)` broadcastea **sin error** y devuelve
    una imagen plausible mal normalizada — el fallo silencioso exacto que
    esta función podía introducir.
  - **No recorta a [0,1], deliberadamente.** Un clamp enmascararía ese mismo
    fallo: con un mu/sigma equivocado el resultado se sale del rango, y esa
    salida *es* la señal. Recortar es del escritor de PNG.

**Arnés**: `experimentos/verificar_desnormalizar.py`, desechable, todo por
consola. Se ejecuta desde la raíz con
`PYTHONPATH=. python experimentos/verificar_desnormalizar.py` — sin
`PYTHONPATH=.` falla con `ModuleNotFoundError: No module named 'config'`, y
esta vez la invocación está en el docstring del propio arnés en vez de
descubrirse de nuevo (hallazgo de la auditoría sobre `verificar_gradcam.py`).
Trabaja sobre tensores **reales** del carrete, tomando el primer elemento
no-`None` (`generar_carrete` puede dejar `None` en una clase sin
candidatos), y sobre **dos** datasets: Fashion-MNIST (C=1) y SVHN (C=3).
Cargas medidas: Fashion-MNIST 0.37 s, SVHN 11.65 s con caché presente.

**Verificación** (números de la corrida, no afirmaciones):

| Prueba | Resultado |
|---|---|
| **V1** ida y vuelta (desnormalizar → renormalizar = original) | Fashion-MNIST `1.192e-07`; SVHN `0.000e+00`. Tolerancia `1e-05` |
| **V2a** mu/sigma equivocado, longitud CORRECTA (la guarda no puede atraparlo) | FM: correcto `1.192e-07` vs roto `6.972e-01` (valores de MNIST). SVHN: correcto `0.000e+00` vs roto `1.831e-01` (canales invertidos) |
| **V2b** longitud INCORRECTA | `RuntimeError: desnormalizar: el tensor tiene 3 canal(es) pero len(mu)=1 y len(sigma)=1 — deben coincidir con el número de canales, uno por canal.` |
| **V3** broadcasting por canal vs. escalar (SVHN) | canal 0 `0.0000000000e+00` coincide; canal 1 `8.3496570587e-03` DIFIERE; canal 2 `3.5687386990e-02` DIFIERE — la firma exacta del bug |
| **V4** rango | FM: normalizado `[-0.810198, +2.022663]` → desnormalizado `[0.000000, 1.000000]`. SVHN: `[-1.140822, +1.003794]` → `[0.211765, 0.670588]` |
| **V5** formas | `(C,H,W)` y `(1,C,H,W)` preservadas en ambos datasets; 3D y 4D dan contenido idéntico (`max\|diff\|=0.0`) |

Sobre el `0.000e+00` **exacto** de V1 en SVHN: un cero exacto es el tipo de
resultado que puede significar "la prueba no mide nada". No es el caso —
V2a, sobre el mismo tensor y la misma ruta de código, da `1.831e-01`, así
que la comparación sí tiene resolución. El cero es el redondeo de float32
cayendo justo en la vuelta.

**Observación para §4.1.b — no es deuda, es un diagnóstico hecho por
adelantado**: la imagen de SVHN del carrete desnormaliza a
`[0.211765, 0.670588]`, un rango estrecho. La causa está identificada y no
tiene nada que ver con la normalización: el carrete elige por cercanía al
centroide de la clase, así que su representante es de **bajo contraste por
construcción**. El fondo del PNG de SVHN saldrá apagado. Si al inspeccionar
§4.1.b se ve así, no hay que ir a buscar un bug en `desnormalizar`.

**No-regresión**: `app.arrancar()` completo fuera del arnés →
`dataset=Fashion-MNIST mu=(0.286,) sigma=(0.353,)`, `train=10000
test=10000 carrete=10 modelos=3`, y `carrete[0]` normalizado
`[-0.8102, +2.0227]` → crudo `[0.0000, 1.0000]` por la ruta real de la app.

---

### §4.1.b — inspección visual de heatmaps a PNG (D39–D40) ✅

Primer consumidor real de la cadena **snapshot → reconstrucción → Grad-CAM →
composición → PNG**. Cierra las dos deudas que §4.1.a dejó condicionadas a
evidencia visual: el alfa de composición que §4.3 hereda (D39) y la revisión
de granularidad pre-pool que D34 comprometió (D40).

**Arnés**: `experimentos/inspeccionar_gradcam.py`, **versionado** (a
diferencia de los arneses anteriores: es re-ejecutable y respalda una
decisión de diseño). Sus PNG van a `experimentos/salida_41b/`, ignorado por
`experimentos/.gitignore`. Se ejecuta desde la raíz con
`PYTHONPATH=. python experimentos/inspeccionar_gradcam.py`, invocación
documentada en el docstring del propio arnés.

**Configuración**: Fashion-MNIST, CPU, módulos `kernel` y `pooling`, 3
épocas. `max_epocas = config.MAX_EPOCAS_DEFECTO` (30) **deliberadamente, no
3**: con 3 los modelos morirían por límite, `epoca_final` pasaría a 3 y
coincidiría con `max(snapshots)`, con lo que V7 dejaría de discriminar entre
las dos reglas de "última época". Más SVHN en época 0 sin entrenar, solo
para ejercitar la rama `C==3` del escritor de PNG.

**Verificación** (números literales de `experimentos/salida_41b/consola.txt`,
no afirmaciones):

| Prueba | Resultado |
|---|---|
| **V1** fondo Fashion (C==1), los tres canales | `max(\|c0−c1\|, \|c0−c2\|) = 0.0` exacto |
| **V2** SVHN, discriminante de canales | medias por canal `[0.43235677, 0.467199, 0.52812886]` idénticas entre el tensor `(C,H,W)` y la salida `(H,W,3)` del escritor; la variante rota `.reshape(H,W,3)` da `[0.47582683, 0.47591132, 0.47594568]` — **difiere, la prueba discrimina**. Cero píxeles fuera de `[0,1]` antes del recorte, así que la comparación no mezcla recortado con crudo |
| **V3** `max\|snap0 − viva\|` | entre `1.70e−01` y `3.33e−01` en los seis modelos: **difieren** |
| **V4** `max\|snap3 − viva\|` | `0.0000000000e+00` **exacto** en los seis: coinciden |
| **V5** red viva antes/después del Grad-CAM sobre el clon | `0.0` en los seis, **con copia profunda** |
| **V6** `max\|cam0 − cam3\|` | entre `7.48e−01` y `1.00e+00`; el argmax migra del borde al interior |
| **V7** estado tras 3 épocas | los seis `estado=activo`, `epoca_final=None`, `max(snapshots)=3` |
| **V8** coste (régimen) | reconstrucción + `load_state_dict` media `1.358 ms`, peor `2.494 ms`, n=13; `calcular_grad_cam` media `0.923 ms`, peor `1.184 ms`, n=13 |
| **V9** SVHN época 0 | `degenerada=True`, `cam_max_bruto = 0.000000e+00`, `cam.min = cam.max = 0.0` |

**V3 y V4 juntas son la prueba; ninguna por separado prueba nada.** V4 sola
(el snapshot de la última época coincide con la red viva) la pasaría también
una reconstrucción que ignorara el snapshot y devolviera la propia red viva;
V3 sola (el snapshot de época 0 difiere) la pasaría una reconstrucción que
cargara cualquier cosa. Solo el par acota: carga *ese* snapshot y no *otro*.

**V5 no podía fallar nunca en su primera redacción.** `red.state_dict()`
devuelve **referencias** a los tensores vivos: capturar antes y después y
compararlos era comparar el mismo objeto consigo mismo, que da `0.0` incluso
si el Grad-CAM mutara los pesos in-place. La prueba pasaba con la
implementación correcta y con la que D20 prohíbe, indistintamente. Corregido
con copia profunda (`.detach().cpu().clone()`) en la captura previa.

**Nota sobre V8 — frío contra régimen.** Las cifras de la tabla son de
**régimen**. Una corrida en frío da tiempos de `calcular_grad_cam` **un orden
de magnitud mayores**, por la inicialización de los kernels de PyTorch en la
primera llamada; observado en la primera ejecución, cuyas cifras **no quedaron
archivadas** (ver la nota de determinismo más abajo). Deliberadamente no se
anotan aquí de memoria: quien necesite el número lo mide en dos minutos, y una
cifra sin respaldo envejece peor que su ausencia. Para §4.2 la cifra de
planificación es la de régimen: ~1 ms por Grad-CAM y ~1.4 ms por
reconstrucción, ≈20 ms por época con ocho modelos. **Esto cierra el
bloqueante de la deuda de §4.2** "coste real de reconstrucción por snapshot
nunca medido"; los otros tres siguen abiertos.

**Determinismo entre procesos: verificado.** Dos corridas completas dieron
Fases A y B **idénticas dígito a dígito**, incluidos los `cam_max_bruto` de
época 0, comparadas directamente entre sí. La primera **no quedó archivada**:
el `tee` de la segunda escribió al mismo `consola.txt` y la sobrescribió.
**Pendiente menor registrado aquí**: el arnés debería escribir a un nombre con
marca de tiempo (o el `tee` apuntar a uno distinto por corrida) para que una
segunda ejecución no destruya la evidencia de la primera. Ésa es la lección
del episodio y vale más que la afirmación que costó.

---

**D39** — **Alfa de composición: `alfa = 0.85 · cam`, modulado por la
intensidad del propio CAM.** Sustituye al `alpha≈0.5` **constante** del Plan
(`TalleCNN_Plan.md:610`), que nunca se había re-verificado. Elegido por
evidencia visual con el criterio fijado **antes** de mirar las hojas: (1)
silueta identificable, (2) máximo localizable, (3) las celdas del enjambre
siguen distinguiéndose entre sí — siendo **(3) dominante**, porque un alfa
que aplana las diferencias entre celdas destruye la comparación controlada
que es la firma pedagógica de la suite.

A tamaño de celda real (×4, ≈112 px, derivado de `TalleCNN_Plan.md:616`) las
tres filas de alfa constante oscurecen la prenda — el extremo frío de
`inferno` es casi negro — y a `0.65` el cuerpo es una mancha. El modulado
conserva la silueta y localiza mejor el foco.

**El argumento que cerró la decisión** es el caso degenerado: con α constante
un CAM idénticamente cero produce un **velo oscuro uniforme** y el alumno ve
algo donde no hay nada; con `α = 0.85 · 0 = 0` la celda muestra la imagen
limpia. V9 lo documenta con un caso **real**, no hipotético.

**`0.85` es un punto de partida didáctico, no un óptimo medido.** Se eligió
sobre cuatro variantes en una sola corrida; un barrido más fino queda
abierto. Esta calificación es deliberada: un valor anotado como óptimo se
hereda sin revisar, que es exactamente lo que le pasó al `alpha≈0.5`
original.

**D40** — **D34 cerrada.** La diferencia de granularidad de captura (14×14 en
Max/Avg contra 7×7 en "sin pool", ambas interpoladas a 28×28) **se ve** en
`hoja_pooling_cam_x8.png`, y donde mejor se distingue es en la **fila de
época 0**: el ruido revela la resolución intrínseca mejor que la estructura.
**Conclusión para §4.4**: es una diferencia de **resolución espacial, no de
intensidad**, así que ninguna política de normalización la toca y ninguna
debe intentar compensarla. **Se declara, no se corrige** — coherente con el
principio de la casa sobre requisitos de hardware.

**D41** — El hilo visual vive en `visualizador.py` (archivo nuevo), no en
`gradcam.py` como decía `TalleCNN_Plan.md` §4.2. Alojarlo ahí obligaría a
importar `threading`, `queue` y `modelo.TalleCNN`, y a conocer la forma de
`modelo_dict`, que es concepto de enjambre; se perdería el invariante auditable
por grep de §4.1.a. Modelo de lectura PUSH, no pull: `visualizador.py` NO importa
`app`. El hilo principal ensambla una petición autocontenida (arquitectura,
referencia al `state_dict` del snapshot, tensor de imagen, clase objetivo, id de
modelo, época) y la publica. Esto elimina de una vez el ciclo de imports
`app ↔ visualizador` y la carrera entre `_purgar_snapshots_posteriores` (hilo de
entrenamiento, `del snapshots[k]`) y una iteración del hilo visual sobre ese
mismo dict. Es seguro porque los `state_dict` de snapshot son clones en CPU
creados una vez y nunca mutados. Tres subdecisiones: (a) el clon se reconstruye
SIEMPRE en CPU, sea cual sea el dispositivo de entrenamiento — los snapshots ya
están en CPU, V6 midió estas redes más lentas en CUDA que en CPU para una sola
imagen (1.665 ms contra 0.945 ms, dominadas por el arranque del núcleo) y así la
tarjeta queda entera para entrenar; (b) la unidad de trabajo es el ENJAMBRE
COMPLETO, no el modelo suelto: publicar celda a celda dejaría durante unos
milisegundos unas celdas en la época nueva y otras en la vieja, que es la
comparación descontrolada que D23 y §5.2 existen para impedir; el costo es la
latencia de los ~18–20 ms que midió V8, irrelevante; (c) la cola de peticiones
conserva solo la más reciente y descarta la anterior sin procesarla — una
petición describe "el estado que hay que mostrar ahora", así que una vieja no
vale nada. Con épocas de segundos casi nunca se dispara; al arrastrar el slider
de §4.5 se disparará continuamente.

**D42** — La comprobación de coherencia de D26 (`len(convs) ==
len(arquitectura["filtros"])`) entra en producción como excepción explícita
(`RuntimeError`), no como `assert`: un `assert` desaparece con `python -O`, y la
forma explícita es además la que ya usa todo `gradcam.py`. Vive donde se
reconstruye el clon desde snapshot, único punto del programa con la arquitectura
declarada y la red construida a la vez — `visualizador.py`, en §4.2.b. El hilo la
captura POR MODELO: la celda afectada queda vacía con aviso en consola y el resto
del enjambre se sigue dibujando. Tumbar la aplicación entera por una celda es
desproporcionado en una herramienta de aula; silenciar el fallo sería peor.

**D43** — Los campos `feature_maps_conv1`/`feature_maps_conv2` del dict de
modelo (`enjambre._crear_modelo`) se sustituyen por una única lista
`feature_maps` de longitud variable, más `feature_maps_epoca` como hermano de
`grad_cam_epoca`. Se descartó la alternativa de sacar los cinco campos de
visualización del dict a un contenedor aparte del lado de la interfaz: es
defendible, pero el dict ya trae `grad_cam_epoca`, o sea que la estructura ya
preveía la distinción entre "época del modelo" y "época de lo dibujado", y ningún
módulo lee todavía esos campos, así que migrar más adelante sería mecánico.

---

**Observaciones de la corrida** (las tres de riesgo pedagógico van en su
sección propia, más abajo):

1. **Primer caso degenerado observado en el proyecto.** La rama `degenerada`
   de `ResultadoGradCAM` existía desde §4.1.a **sin cobertura de ejecución**.
   SVHN en época 0 la ejercita: la suma ponderada por gradientes sale
   negativa en todo el mapa y `F.relu` la aplana. La cadena se comporta bien
   — no lanza, lo reporta en el valor de retorno y produce un PNG coherente
   con lo que hay.
2. **`degenerada` no detecta el ruido de época 0; `cam_max_bruto` sí.** En
   los doce casos de Fashion `degenerada=False`, porque el rango nunca es
   literalmente cero, pero `cam_max_bruto` pasa de ~`1e−4` en época 0 a entre
   `1.3e−2` y `6.1e−2` en época 3 (**×47 a ×854** según el modelo). La
   bandera booleana no es el instrumento. **Condiciona §4.3**: el tooltip de
   normalización que la spec ya contempla advierte de no comparar
   intensidades entre modelos, pero **no** de que el mapa de época 0 sea
   ruido reescalado, y la amplitud bruta tiene que llegar a la celda de
   alguna forma.
3. **Citas de línea derivadas tras `d0d9317`.** La inserción de
   `desnormalizar` en `datos.py` (~63 líneas) y de `mu`/`sigma` en `app.py`
   (~17) movió toda cita **posterior al punto de inserción**: `app.py:91`→
   `:108` (citada en spec §7.2 dentro del bloque ⚠️ de D35, en PROGRESO y en
   `verificar_gradcam.py:34`), `app.py:65`→`:79`, `app.py:89-90`→`:106-107`,
   `datos.py:314`→`:358` (citada en `app.py:76`, comentario de producción),
   `datos.py:333`→`:400` (en `app.py:78`), `datos.py:316-319`→`:385-386`,
   `enjambre.py:340`→`:364` (en `app.py:218`). Las **anteriores** al punto de
   inserción siguen exactas (`datos.py:111`, `:121`, `:274`, y las cuatro de
   `gradcam.py`), lo que confirma la causa. **Convención nueva**: anclar por
   **símbolo** (`app.cargar_dataset`, `datos.preparar_loaders`) y reservar
   `archivo:línea` para citas de **evidencia fechadas contra un commit**. La
   corrección de las citas ya escritas **queda pendiente, registrada aquí**.
   Es la familia de **I06**: información correcta en un sitio que ya no dice
   lo que decía.
4. **Transporte de identificadores.** Los nombres de archivo con guiones
   bajos alrededor de un marcador (`hoja_{modulo}_cam_x8.png`) se **degradan**
   al pasar por renderizado markdown, que interpreta `_{modulo}_` como
   cursiva. Ocurrió en varias vueltas y llevó a CC a redactar una
   justificación de una **asimetría inexistente**. **Regla**: todo
   identificador, ruta o nombre de archivo va en backticks o bloque de
   código, **en ambas direcciones**. Y los nombres se generan por plantilla
   con `.format()`, nunca se transcriben a mano.
5. ✅ **RESUELTO por D44 (§4.2.c.0, `d5ce397`)** — *era*: "**`cargar_dataset`
   cablea un callback de UI en una función del motor.** Pasa
   `estados.notificar` como `notificar_descarga`, y ese callback llama a
   `dpg.does_item_exist`. Sin contexto de Dear PyGui creado, **cualquier
   consumidor sin ventana entra ahí** si falta la caché del dataset. En la app
   está bien; para arneses y para cualquier uso headless es una **dependencia
   oculta**. Material de §4.2, no se corrige ahora."

   **En qué se quedó corta**, que es donde está su valor documental. Por
   partida doble:

   - **Describía UNA vía cuando había CUATRO.** El callback de descarga era
     una; las otras tres pasaban por `_actualizar_controles_estado`, alcanzable
     desde `detener()`, `converger()` y `resetear()` — es decir, desde las
     ramas `"terminado"` y `"error"` de `app.procesar_eventos()`, que es el
     corazón de §4.2.c. Mirar el callback y no las transiciones dejó fuera el
     camino que de verdad bloqueaba el trabajo siguiente.
   - **Calificaba el desenlace de "dependencia oculta" cuando es SIGSEGV.**
     `dpg.does_item_exist` sin contexto no lanza una excepción incómoda de
     manejar: **mata el proceso** con `returncode -11`, sin traceback y sin
     `stderr`. La diferencia no es de grado. Una dependencia oculta se descubre
     leyendo un traceback; esto no deja ninguno, y un arnés que lo pisara
     moriría mudo.

   La nota acertó en el diagnóstico y en el aplazamiento; falló en la
   **medida** del problema, y esa es la parte que cuesta ver desde dentro.

---

### §4.2.b — visualizador.py, paquete visual verificado sin hilos (D41, D42) ✅

La función PURA que convierte una **petición autocontenida** en el paquete
visual de una época completa del enjambre. Sin hilos, sin colas y sin descarte
de peticiones: eso es §4.2.c. El orden es deliberado — verificar la corrección
de la función antes de meterle concurrencia de por medio, para que un fallo
posterior no sea ambiguo entre "el cálculo está mal" y "la sincronización está
mal".

**Archivos** (dos, ambos nuevos; ningún archivo de código existente se tocó):

- **`visualizador.py`** (raíz, producción). Cuatro `NamedTuple`
  (`EntradaModelo`, `PeticionVisual`, `ResultadoModelo`, `PaqueteVisual`) y dos
  funciones: `reconstruir_desde_snapshot(arquitectura, state_dict)` y
  `calcular_paquete(peticion)`.
- **`experimentos/verificar_visualizador.py`**, **versionado** (re-ejecutable y
  respalda decisiones de diseño, como `inspeccionar_gradcam.py`). Invocación
  `PYTHONPATH=. python experimentos/verificar_visualizador.py`, documentada en
  su docstring. **No entrena**: `snapshots[0]` existe por construcción (D22) y
  basta para las **cinco verificaciones y la medición** (V1–V4 y V6 pasan o
  fallan; V5 informa, ver más abajo).

**Frontera de capas declarada y verificada por grep** — el núcleo de D41, que
es lo que elimina el ciclo de imports `app ↔ visualizador` y obliga al modelo
PUSH:

```
24:from typing import NamedTuple, Optional
26:import torch
27:import torch.nn as nn
29:import gradcam
30:from modelo import TalleCNN
```

Ni `config`, ni `app`, ni `estados`, ni `ui`, ni `dearpygui`, ni `enjambre`, ni
`datos`. Ningún dato de esos módulos hizo falta: todo lo que el cálculo
necesita viaja dentro de la petición, que es justo lo que D41 predecía.
`numpy` cabe dentro de la frontera pero hoy no se importa — los arrays los
produce `gradcam.py` y aquí solo se transportan.

**`DISPOSITIVO_VISUAL = "cpu"` es portante, no decorativa.** Se definió primero
como constante muerta (leída solo por un docstring) y se corrigió antes de
commitear: `reconstruir_desde_snapshot` comprueba
`next(red.parameters()).device.type` contra ella y lanza si no coinciden. Sin
esa comprobación, un `.to(dispositivo)` añadido más adelante "por rendimiento"
pasaría inadvertido y la constante quedaría mintiendo — la invariante de D41(a)
se cumplía por **ausencia** de una llamada, que es la clase de garantía que un
refactor rompe sin avisar. La comprobación cae dentro de la captura por modelo
(D42): sería una celda vacía con aviso, no una caída.

**Verificación** (números literales de la salida del arnés, no afirmaciones):

| Prueba | Resultado |
|---|---|
| **V1** forma del paquete y asimetría de §13.2 | 3 resultados en el orden de la petición (`ids=[0, 3, 5]`), `cam.shape=(28, 28)` = `imagen.shape[-2:]` en los tres. Con **A3 seleccionado**: `feature_maps=2` en A3, `None` en A0 y A5. Con **A5 seleccionado**: `feature_maps=3` en A5, `None` en A3 — la asimetría **sigue al seleccionado, no a una posición fija**. `len(feature_maps) == len(arquitectura["filtros"])` en ambos casos |
| **V2** guarda D42 discrimina | **(a) sano**: no lanza — `training=False`, `dispositivo='cpu'`, `convs=3`, `declarados=3`. **(b) roto** (parche temporal de `localizar_convs` a `[:-1]`): lanza `RuntimeError` citando D26/D42 y con **los dos números** (`tiene 2 … declara 3`). Restaurado en `finally` y comprobado: `localizar_convs restaurado: True` |
| **V3** captura por modelo (D42) | Celda saboteada (arquitectura de A3 con snapshot de A0, rechazado por `strict=True`): el paquete sigue trayendo **3** resultados; el saboteado con `cam=None` y `error` poblado; los otros dos con `cam` no `None` y `error=None` |
| **V4** D20 sobre la red viva (modelo con BN) | `V2 BN` elegido **leyendo `arquitectura["usar_bn"]`**, no por posición. 18 claves comparadas, 4 buffers BN. Comparación **separada en dos grupos** (§4.2.b.1): tras `calcular_paquete`, **estadísticas `max\|diff\| = 0`** (16 claves) y **contador `= 0`** (2 claves). **Contraejemplo** en `.train()`: **estadísticas `0.0884995`**, contador `1` — las cuatro condiciones (a)(b)(c)(d) se cumplen |
| **V5** costo real por época *(medición, sin veredicto)* | Enjambre real de la máquina: **`cuda`, 8 modelos** (cap GPU), clones en CPU. `calcular_paquete` entero, reconstrucción incluida, n=20 tras **8** de calentamiento (`max(3, n_modelos)`): **mediana `22.511 ms`, p90 `26.243 ms`, min `20.086 ms`, max `30.488 ms`**; `2.814 ms` por modelo. Media `23.070 ms`, informativa — no describe esta distribución |
| **V6** los snapshots no se mutan | 3 entradas, 22 claves comparadas, `max\|diff\| = 0` |

#### Corrección de §4.2.b.1 — la proyección de V8 era correcta

La primera redacción de esta entrada afirmaba que V5 medía 33 ms contra los
18–20 ms proyectados por V8 (§4.1.b) y daba por bueno el desfase. **Era V5 lo
que estaba mal, no V8.** Mediciones de diagnóstico posteriores, todas con
enjambre `variantes` (8 modelos), Fashion-MNIST, enjambre en `cuda` y clones en
CPU:

- **Hipótesis "el autoencoder lo explica" — DESCARTADA.** Coste por modelo:
  `kernel` **2.960 ms** contra `variantes` **3.104 ms**. Un 5% entre un módulo
  sin AE/BN y otro con la mitad de cada uno; no explica un 65%.
- **Hipótesis "el régimen de medición lo explica" — DESCARTADA.** Régimen
  repetido (cada modelo 30 veces seguidas) contra régimen secuencia (los 8
  distintos en fila, 30 pasadas), mediana por modelo: V0 `1.881`/`1.886`, V1 AE
  `2.288`/`2.311`, V2 BN `2.440`/`2.382`, V3 Aug `1.875`/`1.871`, V4 AE+BN
  `2.794`/`2.798`, V5 AE+Aug `2.305`/`2.297`, V6 BN+Aug `2.376`/`2.374`, V7
  AE+BN+Aug `2.832`/`2.803`. Diferencias **por debajo del 3% en los ocho**.
- **La causa era el estadístico.** V5 reportaba la **media** de una distribución
  con cola derecha larga, con solo 3 pasadas de calentamiento para 8
  arquitecturas distintas. Esa media varía entre corridas **sin que cambie el
  código**: esta entrada documentó `33.053 ms` y la corrida de auditoría dio
  `24.213 ms` (min `19.739`, max `68.642`) del mismo commit.

**La cifra que vale es la mediana.** Diagnóstico en régimen secuencia: mediana
**`19.091 ms`** por pasada, p90 `20.772`, min `18.815`, max `22.264`; la suma de
medianas individuales da `18.792 ms`. Sumados los `0.3–0.45 ms` de
`extraer_feature_maps` del seleccionado que midió V6 de §4.1.a, salen
~`19.2–19.5 ms`, contra el `min=19.739` que la propia V5 reportaba. **La
proyección de V8 (18–20 ms/época con 8 modelos) era correcta.** El arnés
corregido, en su corrida de §4.2.b.1, da mediana `22.511 ms` y p90 `26.243 ms`
—algo por encima del diagnóstico, misma máquina en otro momento— frente a una
media que oscilaba entre 24 y 33.

**Hallazgo que las medias con cola enterraban: la arquitectura sí cuesta.** V0
base `1.881 ms` contra V7 AE+BN+Aug `2.832 ms`, un **50% más**. El autoencoder
añade ~`0.42 ms` y BatchNorm ~`0.53 ms`, y **se suman**. Es coste por modelo, no
ruido, y §4.2.c debe contar con que un enjambre de variantes pesadas cuesta
sensiblemente más que uno de arquitecturas base.

**El veredicto de V5 estaba cableado, no solo era ancho.** La primera redacción
registró que la banda `0.5×–2×` en torno a la proyección de V8 la había elegido
quien escribió el arnés y era lo bastante ancha para tragarse casi cualquier
cosa. Al auditarla se vio algo peor: **su resultado nunca llegaba al veredicto**
— `anotar()` recibía `True` cableado y la comparación solo se imprimía. **V5 no
podía fallar bajo ninguna circunstancia.** Por eso se retiró entera en vez de
estrecharla: V5 pasa a ser una **medición sin veredicto**, y el recuento global
del arnés es ahora 5 verificaciones más 1 medición. Se deja el registro porque
un criterio de aceptación elegido por quien ejecuta la prueba, y encima
desconectado del resultado, es exactamente lo que no debe borrarse.

**V4 discriminaba por el motivo equivocado (corregido en §4.2.b.1).** El
contraejemplo daba `max|diff| = 1` **exacto**, y ese `1` no venía de
`running_mean` ni de `running_var`: venía de `num_batches_tracked`, un contador
entero que pasa de 0 a 1 con un solo forward en modo entrenamiento y que domina
cualquier `max|diff|` global. Demostraba que **algo** mutaba —lo mínimo— pero no
que mutaran las estadísticas de normalización, que es lo que D20 afirma. Ahora
la comparación separa **estadísticas** de **contador** en los dos lados y exige
cuatro condiciones: tras `calcular_paquete`, ambos `= 0`; tras el contraejemplo,
ambos `> 0`. La que sostiene D20 es la tercera, y da **`0.0884995`** — que cae
justo sobre el `~0.085` que la V3 de §4.1.a midió como contaminación real de las
estadísticas, confirmación independiente de que ahora se mide lo que se dice
medir. Sin la separación, un contraejemplo que solo moviera el contador pasaría
la prueba sin demostrar nada.

**V4 sin el contraejemplo no probaría nada.** Un `max|diff| = 0` es compatible
con "el paquete no muta la red viva" y con "en este arnés nada muta nunca". El
forward en `.train()` que sí mueve las estadísticas es lo que separa las dos
lecturas.

**El parche de V2(b) es necesario porque la incoherencia de D26 no se puede
provocar por datos**: la arquitectura declarada y la red construida salen del
mismo dict, así que `TalleCNN` siempre construye tantas `Conv2d` como filtros
declara. El modo de fallo que D42 teme es un cambio futuro en `modelo.py` o en
el escaneo, y simularlo exige parchear. Por eso el restaurado va en `finally`
y no al final del bloque feliz: una excepción que dejara `gradcam` parcheado
haría que V3–V6 corrieran contra un módulo corrupto y sus veredictos no
significarían nada.

**Único caso que aborta el paquete entero**: que `modelo_seleccionado` no esté
entre los ids de la petición. No es una celda rota sino una petición mal
ensamblada por el llamador (§4.2.c), y silenciarlo dejaría al usuario sin
galería y sin explicación.

---

### §4.2.c.0 — D44: `estados.py` sin Dear PyGui ✅

Refactor de **fronteras entre capas**, no de concurrencia. Se hizo aparte y
antes de §4.2.c para que un fallo posterior en el hilo visual no fuera ambiguo
entre "la frontera está mal" y "la sincronización está mal".

**Tres commits, en este orden deliberado:**

| commit | qué es |
|---|---|
| `7acdd10` | el arnés `verificar_42c_supuestos.py` tal cual, sin modificar una línea — **fotografía del estado ROTO** antes de tocar nada |
| `cde4f14` | V9 con seis casos, **fallando a propósito**: la prueba se escribe y se ve fallar antes de existir el arreglo |
| `d5ce397` | el refactor |

**V9, antes y después.** Cada caso en subproceso propio, sin
`dpg.create_context()`, sin `app.arrancar()` (se inyecta en memoria la forma
mínima de `motor.modelos` que recorre cada rama).

| caso | antes (`cde4f14`) | después (`d5ce397`) |
|---|---|---|
| 1 `estados.notificar('prueba')` | −11 | **0** |
| 2 `RUNNING` → `estados.detener()` | −11 | **0** |
| 3 `estados.resetear()` | −11 | **0** |
| 4 **CONTROL** `procesar_eventos(('epoca_fin', 1))` | 0 | **0** |
| 5 `procesar_eventos(('terminado',))` | −11 | **0** |
| 6 `procesar_eventos(('error', 'prueba'))` | −11 | **0** |

El caso 4 es **CONTROL, no evidencia del refactor**: la rama `"epoca_fin"` está
limpia de `dpg` —solo escribe `estados.app.epoca` y llama a `_imprimir_epoca`—
y por eso debía dar 0 en los dos commits. Su función es avisar si algún día
deja de estarlo. Ninguno de los seis casos abortó con traceback en ninguna de
las dos corridas: los dicts falsos inyectados llegaban de verdad hasta `dpg`.

**Resto de la evidencia del arnés:**

- **V1.b** — llamadas `dpg.*` dentro de `estados.py`: **de 9 a 0**.
- **V3 parcheado** (`cargar_dataset` con caché ausente): **de −11 a 0**. Es la
  vía que la nota 5 de §4.2.a había anticipado, y que subestimaba (ver abajo).
- **V2 caso A** (`does_item_exist` sin contexto): **−11 antes y después**, y es
  correcto — mide `dearpygui` en crudo, no nuestro código. D44 no cambió (ni
  podía cambiar) lo que hace la librería cuando se la llama sin contexto.

**Confirmación manual de Miguel** sobre la app real, los tres caminos visibles:
la etiqueta del botón principal cambia al pulsar "Entrenar" y al pulsar
"Detener"; el botón secundario "Reiniciar" aparece en PAUSED; una notificación
se muestra y desaparece sola.

**Argumento estructural que cierra el segundo camino sin depender de
testimonio.** `PAUSED → IDLE` solo es alcanzable desde `cb_boton_reiniciar`,
que está atado a `btn_reiniciar`. El log de la sesión muestra esa transición
**tres veces** y **ningún** `CONVERGED`. Luego el botón estuvo visible y
clicable las tres veces: si no lo hubiera estado, la transición no habría
podido producirse por ningún otro camino. La visibilidad de un widget no se
puede leer del log, pero sí se puede **deducir** de una transición que solo ese
widget dispara.

**Arnés de regresión recuperado** (`55b1107`): la evidencia del pintado vivía
en el scratchpad, fuera del repositorio. Ahora es
`experimentos/verificar_ui_sync.py`, re-ejecutable. Necesita display —crea
contexto `dpg` real, porque lee la configuración **efectiva** de los widgets y
no `estados.app`, que es justo lo que el refactor desacopló del pintado. Cubre
el ciclo completo de etiquetas, el ciclo de la notificación y la idempotencia:
**120 pares de sincronización sin cambio de estado → 0 llamadas a
`dpg.configure_item`**, frente a 1 tras una transición real.

**Principio de verificación (añadido a los ya registrados).**

> **La capacidad de discriminación de una prueba es RELATIVA A UN DEFECTO.**
> Una vez arreglado el defecto, la prueba no se rompe: **cambia de género**, de
> diagnóstica a de regresión, y su criterio de aceptación debe reescribirse.
> Una prueba cuyo veredicto sigue redactado contra el defecto ya extinto
> **miente aunque el código esté bien**. Caso vivo: V3 exigía que el caso
> parcheado y el control DIFIRIERAN —la diferencia era la prueba del defecto—
> y tras `d5ce397` imprimía "los dos casos dan la MISMA salida", que se lee
> como fallo y era el arreglo. Reescrito en `55b1107`: ambos deben dar 0, y un
> desenlace distinto de 0 en cualquiera de los dos es el fallo.

---

### §4.2.c.1 — el hilo visual y su canal de dos colas (D45–D48) ✅

**D45** — **Ciclo de vida: hilo perenne.** Se arranca una vez y muere en
`app.cerrar()`; el resto del tiempo está bloqueado en `get()`, sin consumir
nada. Se descartaron dos alternativas: (a) atar el hilo al entrenamiento,
arrancándolo con RUNNING y parándolo con PAUSED — no sirve porque §4.3, §4.5
y §4.6 publican peticiones en PAUSED y CONVERGED, cuando no hay entrenamiento
vivo que ampare al hilo; (b) `ThreadPoolExecutor`, que parece gratis pero no
trae el descarte de D41(c) de fábrica, así que habría que construirlo igual
encima. **La parada es DOBLE — `Event` más píldora envenenada (`None` en la
cola) — y hacen falta las dos**: un `set()` no despierta a un hilo bloqueado
en `get()` sin timeout, y ponerle timeout al `get()` sería sondeo periódico
sobre un hilo que casi siempre no tiene nada que hacer; la píldora despierta
al que espera, y el `Event` corta entre el drenaje y el cálculo, cuando el
hilo ya tiene el trabajo en la mano y todavía no lo ha empezado. `daemon=True`
es la red por si la ventana se cierra sin pasar por la parada ordenada, y el
`join` va cronometrado informando del tiempo **real** esperado, no del pedido:
saber si tardó 2.0 s o 2.4 s distingue "está calculando una época larga" de
"se quedó bloqueado en otra parte".

**D46** — **Canal de peticiones: `queue.Queue()` sin límite, con el descarte
en el CONSUMIDOR.** El hilo drena hasta quedarse con la última petición y tira
el resto en una sola pasada, contándolas en `descartadas()`. Sin límite porque
una cola acotada bloquearía al publicador, y el publicador es el hilo de
entrenamiento (D41, modelo PUSH): el entrenamiento no puede quedarse esperando
a que el visualizador se ponga al día. El descarte vive en un solo sitio y no
en los publicadores por dos razones: si cada uno decidiera si su petición
"merece la pena", la política quedaría repartida por varios archivos y sería
imposible razonar sobre ella; y además el publicador no tiene la información
que hace falta — no sabe si el hilo está ocupado ni cuántas peticiones hay ya
esperando. Se descartó la alternativa **slot + `Lock`**: su única ventaja era
la memoria, y V7 midió el enjambre entero del módulo kernel en **0.62 MiB**.

**D47** — **Aplicación del paquete: el hilo NO escribe en el dict de modelo.**
Devuelve un `PaqueteVisual` inmutable por una segunda cola, y el hilo principal
lo aplica en `app.procesar_paquetes()`, drenada desde el loop de `main.py`
junto a `procesar_eventos()`. Cuatro subdecisiones: (a) `grad_cam_actual`
guarda el `ResultadoGradCAM` **entero** y no solo el array, porque §4.3
necesita `degenerada` y `cam_max_bruto` para D39/D40; (b) una celda fallida
deja `grad_cam_actual = None` y actualiza `grad_cam_epoca` **igual**, porque
conservar la imagen vieja bajo la etiqueta nueva es exactamente la comparación
descontrolada que D23 prohíbe — con un aviso **por paquete y no por modelo**,
para que ocho celdas rotas no produzcan ocho líneas idénticas; (c) al aplicar,
`feature_maps = None` en todo modelo cuyo `id` no sea
`paquete.modelo_seleccionado`, reverso de la asimetría de cálculo de §4.2.b;
(d) **TOKEN de vigencia**, entero monótono que viaja **FUERA** de los
`NamedTuple`, en tuplas `(token, peticion)` y `(token, paquete)`, para no
reabrir `visualizador.py` — el hilo lo devuelve sin interpretarlo y el hilo
principal solo aplica si coincide con el vigente.

**D48** — **Época efectiva POR MODELO.** `snapshots[epoca]` **no existe** para
un modelo terminado, porque `_purgar_snapshots_posteriores` borra las claves
`>= corte`. Se clampa a `max(k for k in snapshots if k <= epoca)`, y quien
clampa es el **hilo principal**, que escribe `grad_cam_epoca` **por modelo**
con la época realmente usada, para que §4.3 pueda etiquetar el desfase. Guarda
dura: `snapshots` vacío es `RuntimeError` del llamador, no un caso a tolerar.
Se descartó excluir esos modelos de la petición: la celda de un convergido
debe verse **CONGELADA**, no en negro — el panel compara trayectorias, y un
hueco negro se lee como "esta celda falló", que es una cosa distinta de "este
modelo terminó antes que los otros".

**Evidencia** — arnés `experimentos/verificar_hilo_visual.py` (H1–H7),
commits `9ae4171` (arnés en rojo, con el `AttributeError` fotografiado) y
`1837323` (el hilo). **H2**: arranque idempotente y muerte en **0.09 ms**
contra un timeout de 2000 ms. **H3**: cinco peticiones encoladas → **1
procesada y `descartadas() == 4`**, contra las 5 procesadas que daría un FIFO
ingenuo. **H4**: píldora en **0.062 ms** partiendo de bloqueo real en `get()`.
**H5**: token **1009** devuelto sin modificar. **H6**: el hilo sobrevive a una
excepción de `calcular_paquete` y procesa la siguiente petición. **H7**: forma
real del paquete con el módulo por defecto.

**Dos desviaciones declaradas por CC y aceptadas.** (1) Un tercer import de la
biblioteca estándar, `time`, necesario para informar del tiempo real esperado
en la parada — añadido **a la frontera declarada del docstring Y a la lista de
esperados del arnés**, para que H1 no lo denuncie como deriva. (2) H3 y H5
necesitaron una petición **CEBO** que retuviera al hilo: sin ella una de las
cinco se procesaría mientras se encolaban las demás, y los números serían 2
paquetes y 3 descartes en vez de 1 y 4.

**Medición que no cuadra, registrada sin ajustar.** H7 dio **2.975 ms/modelo**
contra la referencia conocida de **~2.5 ms**: **1.19×**. No se ajustó ninguno
de los dos números. Y la comparación **mezcla dos variables**, así que el
cociente no es atribuible a nada: la referencia salió del módulo **Variantes**
(8 modelos, arquitecturas heterogéneas, con AE) y H7 midió **kernel** (3
modelos, uniformes), además de incluir el viaje por las dos colas. Queda como
**dato, no como conclusión**.

**I13 — riesgo registrado, no corregido.** Ver la tabla de bugs abiertos.

---

### §4.2.c.2 — ensamblado de la petición, token de vigencia y clamp (D49–D53) ✅

**D49** — **Arranque único por sesión.** El hilo visual se arranca una vez
desde `app.arrancar()` y se para en `app.cerrar()`. **No se para ni se
rearranca** al regenerar el enjambre ni al resetear: lo que cambia es el
token, que invalida los paquetes en tránsito. Es más barato invalidar un
paquete que reconstruir un hilo. **Consecuencia a no malinterpretar**: el
docstring de `arrancar_hilo_visual` menciona "cambio de dataset" como punto
desde el que se podría querer arrancar — eso describe una **idempotencia
defensiva**, no el diseño vigente, y queda anotado aquí para que nadie lo lea
como intención de rearranque.

**D50** — **Dónde vive el token.** En `estados.EstadoApp`, inicializado a
**0**, con `estados.incrementar_token_visual()`. Lo llaman
`app.regenerar_enjambre()` explícitamente (`app → estados` es dirección legal
de la frontera) y `estados.resetear()` in situ. Se descartó alojarlo en
`app.py`: el callback de cambio de dataset/módulo **no existe todavía**
—verificado: `ui.py` no tiene ninguna llamada a `estados.resetear`— y `ui.py`
ya llama a `estados.py` directamente para otras cosas (escribe
`estados.app.epocas_max`, llama a `estados.notificar`), así que un envoltorio
en `app.py` no garantizaría cobertura del callback futuro. Se descartó también
alojarlo en `visualizador.py`: "qué cuenta como el mismo enjambre" es pregunta
de **dominio**, no de mecanismo de hilo, y la frontera de ese archivo está
auditada por AST justamente para que no sepa nada de la aplicación.

> **Nota de D50 — doble incremento, invariante conocida.**
> `app.reiniciar_enjambre()` sube el token en **2, no en 1**: llama a
> `regenerar_enjambre()` (+1) y luego a `estados.reiniciar()` → `resetear()`
> (+1). **No es defecto y no se corrige.** Ninguna de las dos funciones puede
> depender de quién la llame para ser correcta, y como el token es monótono y
> solo se compara por igualdad, dos saltos invalidan exactamente lo mismo que
> uno. Verificado por **W9**, que exige el 2 y trataría un 1 como fallo.

**D51** — **Caché de época efectiva.** La época que D48 clampa se conoce en un
solo instante —dentro de `solicitar_visual()`— y §4.2.c.3 la necesita
**después**, al escribir `grad_cam_epoca`. Ni `PeticionVisual` ni
`ResultadoModelo` llevan época por modelo, y esos `NamedTuple` no se reabren.
**Re-clampar al aplicar el paquete sería incorrecto**: se clamparía contra el
estado **actual** de `snapshots`, que pudo cambiar entre la petición y el
paquete. Solución: `app._ultima_epoca_efectiva`, dict `{modelo_id: epoca}`,
**sobrescrito ENTERO** en cada llamada. Un solo slot, sin diccionario por
token, porque D47(d) ya descarta los paquetes de token no vigente: cuando
§4.2.c.3 vaya a aplicar uno, el caché vigente es **por construcción** el
correcto. El mecanismo de vigencia que ya existe cubre la limpieza gratis.

**D52** — **Carrete vacío.** Si `motor.imagenes_carrete[imagen_activa_idx]` es
`None`, `solicitar_visual()` **no publica** y avisa por consola. No es
excepción: es "no hay nada que dibujar". El `None` es real y tiene origen
concreto — `datos.generar_carrete` lo mete en el índice de toda clase que se
quedó sin candidatos, y `app.cargar_dataset` lo propaga al clonar el carrete.

**D53** — **Política de trailers en commits** (decisión de proceso, no de
código). **Ningún commit del proyecto lleva trailers**, en particular
`Co-Authored-By`. El repo es de un solo autor humano y CC es herramienta, no
coautor; un trailer en cada commit convierte el historial en ruido sin añadir
nada que `PROGRESO.md` no registre mejor. **Origen**: CC añadió un
`Co-Authored-By` no pedido al commit `e5f56b3` y declaró "ninguna desviación".
Desde §4.2.c.1 los prompts lo dicen explícitamente; esta entrada lo fija como
**norma del proyecto** y no como instrucción que haya que repetir cada vez.

**Evidencia** — arnés `experimentos/verificar_42c2.py` (W1–W9 más un CIERRE de
género regresión), commit `b58a88d` en rojo y el commit de código en verde:
**0/9 antes, 9/9 después**. Lo que discrimina cada hipótesis: **W2/W3/W4**
comprueban el snapshot por **IDENTIDAD** y no solo la época impresa en la
petición, y el caso heterogéneo da épocas efectivas **5 y 2 en la misma
petición**, que una época global no podría producir; **W5** exige que el
`RuntimeError` **nombre el id** del modelo roto, porque sin eso `max()` sobre
vacío daría `"max() arg is an empty sequence"` y depurarlo con ocho celdas en
pantalla sería ciego; **W6** comprueba que lo publicado es una **tupla de
dos** y no un solo objeto, que es como se vería un token metido dentro del
`NamedTuple` contra D47(d); **W7** usa ids **7 y 8 en las posiciones 0 y 1**,
violando D25 a propósito, para que un caché indexado por posición en vez de
por `m["id"]` se delate.

**W1 compara contra ABSOLUTOS (0, 1, 2)**, no contra incrementos relativos: un
`t_reg == t_ini + 1` habría pasado con un token arrancando en −1 o en `None`, y
W1 es el primer punto del arnés que toca el token, así que no hay valor previo
verificado del que colgarse.

**Procedencia de la ejecución.** Los arneses de §4.2.c.2 se corrieron en la
**Victus**, no en la PCU: torch 2.5.1, torchvision 0.20.1, entorno creado desde
`environment.yml`. No afecta al resultado —W1–W9 no tocan la GPU: usan dicts
sintéticos y `generar_enjambre`, que solo lee `config`— pero queda registrado
porque **las mediciones de tiempo no son comparables entre máquinas**.

**`solicitar_visual()` está escrita y NO LA LLAMA NADIE.** Es deliberado: la
cadencia es §4.2.c.3, y publicar sin consumidor llenaría la cola. Hoy solo la
ejercita el arnés. **Resuelto en §4.2.c.3.1**: desde `a08d957` la llama
`app.sincronizar_peticion_visual()` desde el render loop (D54).

---

### §4.2.c.3 — la carrera del ensamblado (I14, D58) y el cableado del hilo visual (D54–D63) ✅

Cerrada en cuatro commits: `8867e98` (arnés en rojo), `51c6503` (D58 y el arnés
convertido en regresión), `a08d957` (cableado, los cuatro archivos de
producción) y `696d5ce` (piloto). Al terminar, la aplicación arranca, entrena y
escupe por consola una línea por época con el Grad-CAM real de cada modelo.
**No pinta nada**: el Panel 1 es §4.3.

#### §4.2.c.3.0 — I14 y D58

**I14 — la carrera del dict de snapshots.** `app.solicitar_visual()` iteraba
`modelo_dict["snapshots"]` **a nivel de Python** y en el **hilo principal**,
mientras el hilo de entrenamiento inserta claves (`enjambre.paso_modelo`) y las
borra (`enjambre._purgar_snapshots_posteriores`, `app._revertir_epoca_abortada`).
Dos ventanas con **una sola causa** —que `snapshots` fuese un **alias** del dict
vivo—: **(a1)** `RuntimeError` durante la iteración del clamp de D48; **(a2)**
`KeyError` entre ese clamp y la lectura del `state_dict`, un subíndice pelado.
**Ninguna capturada**: el render loop de `main.py` no envuelve nada, así que
cualquiera de las dos mataba la aplicación.

**Precisión sobre D41 — la carrera no desapareció, se MUDÓ.** El modelo PUSH
eliminó esta carrera para el **hilo visual**, que recibe la petición ya
ensamblada y no toca el dict. **No la eliminó para el ENSAMBLADOR**, que es
quien la recorre. Leer D41 como "esto ya está resuelto" es exactamente el error
que dejó I14 vivo hasta aquí.

**D58 — copia del ÍNDICE.** La ligadura pasa a ser
`modelo_dict["snapshots"].copy()`. **Una sola operación cierra las dos ventanas
porque las dos tienen una sola causa**: a partir de ahí `snapshots` es un objeto
local que ningún otro hilo conoce, así que la iteración no puede ver un cambio
de tamaño y el subíndice no puede toparse con la clave borrada. Se copia el
**índice, no los pesos**: los valores siguen siendo referencias a los **mismos**
`state_dict` ya clonados en CPU, un puntero por snapshot. Por eso **no
contradice** el comentario de `EntradaModelo` que prohíbe duplicar el enjambre.

**Alternativas descartadas.** `list(snapshots)` cierra **solo (a1)** y obligaría
a dos remedios para un defecto con una causa. **Reintento acotado** tolera en
vez de prevenir, y mete un bucle en el camino caliente. **Candado** toca
`enjambre.py` y devuelve la coordinación entre hilos que D46 y D49 quitaron.

**Residuo declarado de D58, que no es lo mismo que "resuelto".** La copia **no
elimina el desfase temporal, lo vuelve inofensivo**. Si la purga borra un
snapshot justo después de copiar, se muestra ese estado **una vez**; en el
divergente por NaN eso es una celda calculada sobre pesos corruptos, que cae en
la captura por modelo de D42 y queda vacía con aviso. El arreglo convierte
**"puede matar la aplicación" en "puede pintar una celda rara una vez"**.

**Evidencia — los mismos números en las dos direcciones.** Con el arnés
`experimentos/verificar_carrera_snapshots.py`, N=200 000 llamadas por condición,
ocho modelos sintéticos y claves 0..30:

| | sin D58 (`8867e98`) | con D58 (`51c6503`) |
|---|---|---|
| C2 (i) intervalo por defecto — `RuntimeError` de iteración | **119** | **0** |
| C2 (i) — `KeyError` | **2** | **0** |
| C2 (ii) amplificado a `1e-5` — `RuntimeError` de iteración | **11389** | **0** |
| C2 (ii) — `KeyError` | **148** | **0** |
| mutaciones del escritor | ~107 M / ~107 M | ~133 M / ~141 M |
| C3 (ventana forzada) | `KeyError(30)` | ninguna excepción |

Los ceros se obtuvieron con **más presión que el rojo**, no con menos: el
escritor mutó ~133 M y ~141 M de veces contra ~107 M. Que **(a1) dispare
también con el intervalo por defecto** —119 aciertos, sin amplificar nada— es lo
que impide leer la carrera como un artefacto del instrumento.

**Coste, medido en C4 y nunca en C2.** C4 (i), sin escritor, pasó de **4.34 s a
4.73 s**: **+9.0 %**, ≈**244 ns por copia** de un índice de 31 claves, ~2 µs por
llamada con el enjambre entero. (C4 (ii) osciló entre 4.71 y 4.99 s entre
corridas; el ruido de máquina es del mismo orden que el efecto, por eso la
medida limpia es (i).) **Por qué C2 no puede medir coste, en su forma general**:
el trabajo del escritor es **variable dependiente** —martillea hasta que el hilo
principal termina—, así que alargar al principal alarga la ventana y **aumenta**
las mutaciones. Un tiempo de pared que crece con la carga que él mismo provoca
no mide nada.

**El arnés queda probado en AMBAS direcciones, por medición y no por
argumento.** Es una posición poco común y merece decirse: **C1** falla contra el
`app.py` de `8867e98` y pasa contra el de hoy —comprobado extrayendo el fuente
con `git show`, sin tocar el árbol—; **C2** dio 119/11389 sin `.copy()` y 0/0
con él; **C3** lanzaba `KeyError` y ahora calla. Cada hipótesis se ha observado
en el estado en que debe fallar y en el estado en que debe pasar.

**Cambio de género del arnés: de DIAGNÓSTICO a REGRESIÓN.** En `8867e98`, PASA
significaba "el defecto se observó"; desde `51c6503` significa "el defecto no
reaparece", y con él se invirtió la **convención de salida**: 0 si las cuatro
hipótesis pasan y el defecto está AUSENTE, 1 en cualquier otro caso. Lo que
cambió en cada una:

- **C1 invertido.** Ya no comprueba que el defecto siga en el texto sino que
  siga el **arreglo**: que la ligadura pase por `.copy()`, que `snapshots` no se
  religue a nada más, que el subíndice de lectura siga existiendo, y —cuarta
  afirmación, añadida al detectarse el hueco— que `modelo_dict["snapshots"]`
  aparezca **exactamente una vez** en la función y sea la de la copia. Sin la
  cuarta, un `if not modelo_dict["snapshots"]:` colado por un refactor pasaría
  las otras tres y reabriría (a1) sola; comprobado inyectando esa línea en el
  fuente real, que pasa 1-2-3 y **cae en la 4**.
- **C2 compara contra la REFERENCIA MEDIDA**, no contra "cero es bueno". Cada
  cero se imprime al lado del número que ese mismo bloque dio sin D58.
- **C3 convertido en CANARIO.** `dict.copy()` copia las entradas **a nivel C,
  sin pasar por `__getitem__`**, así que la trampa —una subclase de `dict` que
  borra la clave en su primer `__getitem__`— no llega a enterarse: **el silencio
  es la prueba**. Su código ejecutable **no se tocó ni una línea** (verificado
  por AST contra la versión anterior); solo cambió lo que se espera de él. Si
  alguien revierte el `.copy()`, ese `__getitem__` vuelve a ocurrir y C3 vuelve
  a rojo, sin depender de ninguna carrera ni de ningún azar.
- **C4 degradado de discriminador a PISO DE LIMPIEZA.** Cuando C2 esperaba
  excepciones, C4 servía para atribuirlas a la concurrencia. Hoy C2 y C4 esperan
  lo mismo —cero—, así que **C4 ya no discrimina a C2**: quien separa "la copia
  funciona" de "el escritor no tocaba nada" son el piso de mutaciones y las
  guardas de la sonda.

**`REF_COMMIT = "8867e98"`** es una constante del arnés, y los 119/11389 y 2/148
cuelgan de ella. **Quien cambie esos números sin actualizarla dejará una
comparación mintiendo**, y mintiendo en verde.

**Discrepancia de numeración, registrada y NO corregida.** El cuerpo del commit
`8867e98` dice que **§4.2.c.3.1** arreglará el defecto. Es erróneo: lo arregló
**§4.2.c.3.0 en su segunda mitad**, y §4.2.c.3.1 es el cableado. **No se
reescribe historia**; se anota aquí, y las referencias equivocadas dentro del
arnés sí se corrigieron al reescribirlo.

#### Dos falsos arranques que produjeron hallazgo

Se registran porque valen más que el resultado limpio: los dos son modos de
fallo en los que el instrumento da un resultado **correcto en apariencia**.

**El montaje que no alcanzaba su ventana.** La primera especificación del
escritor —"alternar inserción y borrado en las claves 1..30"— admite la lectura
**clave a clave** (inserta *k*, borra *k*, siguiente), y esa lectura **vacía el
dict**: en régimen estacionario queda `{0}`, la iteración del clamp dura dos
bytecodes y la clave elegida es siempre la única que el escritor tiene prohibido
tocar. **C2 dio cero por MONTAJE, no por ausencia del defecto — y las dos cosas
se leen igual.** No se descubrió razonando sino **midiendo el instrumento**: una
sonda sobre 200 000 muestras dio tamaño del dict `{1: 200000}` y clave elegida
`{0: 200000}`, es decir el 100 % de las veces un dict de una entrada y la clave
intocable. El escritor se rehízo **por tramo y no por clave** —borra 25..30
enteras, las reinserta enteras—, que además es lo que hacen de verdad los dos
puntos de producción: la purga borra un tramo final (`k >= corte`) y
`paso_modelo` inserta arriba.

De ahí salió la **SONDA DE MONTAJE permanente**, con guardas absolutas —tamaño
mínimo > 1, alguna clave elegida != 0, al menos **dos tamaños distintos**—. Es
**la única parte del arnés que GANA importancia al pasar a regresión**: mientras
C2 esperaba excepciones, un montaje colapsado se delataba solo; bajo regresión,
un cero puede significar "el arreglo funciona" o "el escritor no tocaba nada", y
sin la sonda son indistinguibles.

**Dos mensajes, no uno.** CPython produce **`dictionary changed size during
iteration`** y también **`dictionary keys changed during iteration`**, el
segundo cuando las claves cambian sin cambiar el tamaño. En la corrida en rojo
salieron **los dos**: **2732 de 11508 aciertos, el 23.7 %**, fueron del segundo
(29 en la condición por defecto y 2703 en la amplificada). El criterio original
solo contaba el primero, así que esos 2732 habrían caído en la cubeta "cualquier
otra cosa", **cuyo criterio es cero**: el arnés se habría **autodenunciado como
sucio sobre un resultado correcto**. El filtro es hoy `"during iteration"`, con
desglose por mensaje exacto.

#### §4.2.c.3.1 — el cableado (D54–D63)

**D54** — **Cadencia por clave.** `app.sincronizar_peticion_visual()` calcula
`(estados.app.token_visual, estados.app.epoca)` cada frame; si no cambió, vuelve
sin hacer nada. La clave se actualiza **SIEMPRE**, aunque `solicitar_visual`
aborte sin publicar por D52: si solo se actualizara al publicar de verdad, el
aviso de consola de D52 saldría **60 veces por segundo** en vez de una por
época — un fallo legible convertido en ruido ilegible. **Se descartó publicar
desde `procesar_eventos()`**: cubre un solo motivo de repintado y dejaría el
panel negro tras Reiniciar, que no genera ningún evento. Que la clave lleve el
**token** y no solo la época es lo que hace que Reiniciar se note: reiniciar
devuelve la época a 0, que puede ser el valor que ya había.

**D55** — **Cierre con las dos señales primero.** `app.cerrar()` marca `t0`,
hace `motor.evento_parada.set()` **sin esperar**, llama a
`visualizador.detener_hilo_visual(config.TIMEOUT_JOIN_VISUAL_S)` y solo entonces
hace el join del hilo de entrenamiento con **lo que quede** del presupuesto:
`max(0.0, TIMEOUT_JOIN_HILO_S - transcurrido)`. El reloj de esa constante
**arranca en el `set()`, no en el `join()`**, que es exactamente lo que su
comentario dice que mide. **Peor caso ~2 s, no ~4.** Mover el `set()` debajo del
`detener_hilo_visual` restauraría la suma **sin que nada falle visiblemente**:
el cierre solo sería el doble de lento, y nadie cronometra un cierre.
`TIMEOUT_JOIN_VISUAL_S = 0.5` es **constante propia** y no una reutilización:
el hilo visual solo puede estar dentro de `calcular_paquete` (el Event corta
entre drenaje y cálculo) y H2/H4 midieron su muerte en 0.09 y 0.062 ms, mientras
el de entrenamiento puede estar desmontando cuatro workers del `DataLoader`
(I12). Son perfiles de coste incomparables.

**D56** — **Orden en el render loop.** `procesar_eventos()` →
`procesar_paquetes()` → `sincronizar_peticion_visual()`, las tres **antes** de
`ui.sincronizar_controles()` y `ui.sincronizar_notificacion()`. Primero se mueve
el estado, después se pinta (D44). La publicación va **última** para que la
clave sea la más fresca del frame, y el drenaje va **después** de mover la época
para que aplique contra la clave que corresponde.

> **Omisión DELIBERADA en `app.detener()`.** Es el único punto del programa
> donde D56 no se cumple, y sin esta nota parece un descuido. La llamada a
> `procesar_eventos()` que hay ahí **no está por frescura, está por la máquina
> de estados**: si el hilo publicó `('terminado',)` antes de morir hay que
> consumirlo **mientras seguimos en RUNNING**, porque `estados.converger()` solo
> transiciona desde ahí; dejarlo al frame siguiente lo encontraría en PAUSED y
> la app se quedaría en PAUSED debiendo estar en CONVERGED. **El canal visual no
> tiene esa restricción**: la comparación de clave es idempotente y el frame
> siguiente drena y publica 16 ms después. Copiar ahí las otras dos llamadas
> sería copiar la forma sin la razón.

**D57** — **Drenar entero, aplicar uno.** `procesar_paquetes()` vacía
`cola_paquetes` y aplica **un solo** paquete: aquel cuya `(token, paquete.epoca)`
sea igual a `_ultima_clave_visual`. Los demás se cuentan (D62) y se tiran sin
mirarlos. **No hay inanición**: el hilo drena y se queda con la última petición
(D46), así que el paquete de la clave vigente siempre acaba llegando — un
paquete superado **no es trabajo pendiente, es información caducada**.

**D59** — **Arranque al final de `arrancar()`.** `visualizador.arrancar_hilo_visual()`
se llama desde `app.arrancar()`, **después** de `regenerar_enjambre()`, y nunca
desde `main.py`: la dirección de dependencia es ui → app → estados, y `main.py`
no debe conocer a `visualizador`. Al final, porque el hilo empieza a consumir
peticiones que hablan de un enjambre que hasta `regenerar_enjambre()` no existe.

**D60** — **I13 hecho código, y vitalidad.** Dos cosas, y la segunda es la
importante. **(1)** `app._visual_activo` y un `RuntimeError` si `arrancar()` se
llama dos veces: `arrancar_hilo_visual` es **idempotente y silenciosa**, así que
sin esta guarda un segundo arranque no dejaría ni rastro. D49 deja de ser una
promesa en prosa. **(2)** `procesar_paquetes()` comprueba que el hilo visual
siga vivo y, si no lo está, notifica `MSG_VISUAL_DETENIDA` y lo imprime **una
sola vez** (bandera de módulo). Existe porque **un hilo visual muerto no tiene
ningún síntoma**: la interfaz responde, el entrenamiento sigue y las celdas se
congelan — el estudiante leería "los modelos dejaron de aprender", que es una
conclusión razonable y falsa. `cerrar()` pone `_visual_activo` a `False`
**antes** de parar nada, para que la parada ordenada no dispare el aviso.

**D61** — **Dos avisos distintos, que no se fusionan.** **(1) PERMANENTE**: si
un paquete trae celdas fallidas, **una** línea por paquete con la época, la
lista de ids y los mensajes de error **deduplicados** — ocho celdas rotas por la
misma causa no pueden dar ocho líneas idénticas. **(2) TEMPORAL**: una línea por
paquete aplicado con la época y, por modelo, `cam_max_bruto` y `degenerada`.
**Marcada en el código para RETIRARSE en §4.3**, cuando el panel la sustituya;
sin esa marca nadie la quitaría.

**D62** — **Los paquetes superados se cuentan, no se avisan.** Ocurre justo
después de una acción del estudiante (Reiniciar, cambio de dataset), y D54
republica **en el mismo frame** porque la clave cambió: se cura solo. Avisar ahí
enseñaría a ignorar los avisos. El contador se imprime en `cerrar()`, junto a
`visualizador.descartadas()`, que hasta hoy no leía nadie.

> **D63 — CORRIGE EL RAZONAMIENTO DE D51, no su código.** D51 afirmaba que un
> token vigente implica un caché correcto. **Es falso**, y la razón es que **el
> token NO cambia por época**: dos peticiones consecutivas lo comparten mientras
> `_ultima_epoca_efectiva` se sobrescribe **entera** en cada una. Un paquete de
> la época 3 podía aplicarse con el caché de la 4 y rotular las imágenes con la
> época equivocada — **el rótulo mentiroso bajo la celda**, que es justo lo que
> D23 y §5.2 prohíben. Se corrige comparando la **clave completa**, la misma que
> D54 ya calcula: `(token, paquete.epoca)`. Con eso el caché de un slot vuelve a
> ser correcto **por construcción** —ahora sí— y sigue sin hacer falta ningún
> histórico. **D51 conserva su código; lo que cambia es su justificación**, y se
> registra así porque un código correcto por una razón equivocada es un código
> que el próximo refactor rompe sin enterarse.

**Aplicación (D47 + D51).** Por resultado, indexando `motor.modelos[r.id]` (D25:
id == índice): `grad_cam_actual` recibe el **`ResultadoGradCAM` entero**, no solo
el array, porque §4.3 necesita `degenerada` y `cam_max_bruto` para D39/D40; una
celda fallida trae `cam=None` y **`grad_cam_epoca` se actualiza igual**, porque
conservar la imagen vieja bajo la etiqueta nueva es la comparación descontrolada
de D23; `feature_maps` solo en el modelo seleccionado y `None` en los demás, con
`feature_maps_epoca` **sin tocar** ahí, porque con `feature_maps` a `None` su
época no significa nada y escribirla inventaría un dato. Las dos épocas se
rotulan con `_ultima_epoca_efectiva[r.id]`, la **efectiva por modelo**, no con
`paquete.epoca`. **Guarda**: si algún `r.id` falta en el caché, el paquete **no
se aplica** —se cuenta aparte, se avisa y se sigue—, porque un paquete aplicado
a medias deja unas celdas en una época y otras en otra.

#### Evidencia del cableado — el piloto (`696d5ce`)

`experimentos/piloto_42c31.py`, dos secuencias, ejecuta el `main.main()` **real**
con su render loop.

**Limitación declarada.** Las pulsaciones se inyectan envolviendo
`dpg.render_dearpygui_frame`, de modo que el piloto corre una vez por vuelta del
loop, en el hilo principal, justo antes del render — el hueco inmediatamente
anterior al punto donde DPG entrega un clic. Invoca `ui.cb_boton_principal` y
`ui.cb_boton_reiniciar` **sin tocar `ui.py`**, y esos callbacks no hacen más que
llamar a `app.iniciar()`, `app.detener()` y `app.reiniciar_enjambre()`. **No
prueba el despacho del ratón**: si algún día falla el botón y no la lógica, este
piloto seguirá en verde.

> **Por qué NO usa frame callbacks, que sería lo natural.** Se probó y es
> **frágil**. `dpg.set_frame_callback` dispara una sola vez, así que hay que
> re-registrarse para el frame siguiente, y **DPG salta números de frame bajo
> carga** —se midió el contador del piloto en 480 mientras el de DPG iba por
> 489—. Una cadena que se registra para "el siguiente" se rompe cuando ese
> siguiente no llega, y se rompe **EN SILENCIO**: en una corrida real el piloto
> dejó de actuar tras pulsar Entrenar y la aplicación siguió entrenando hasta
> converger, quince épocas de más, **sin una sola excepción**. De ahí también el
> **latido** y el **tope de pared** del piloto: ese fallo no puede volver a ser
> mudo.

**Secuencia 1 — recorrido del estudiante.** Línea de paquete con **época 0 en
IDLE, antes de entrenar** (D54 publica sin que ocurra ninguna época: es el
"antes" de la comparación de §5.2). Una línea por época, **1 a 4 sin huecos**.
Tras Reiniciar, línea nueva con **época 0**. Cierre en frío: `visual 0.155 ms`,
`entrenamiento 0.000 ms`, `total 0.158 ms`, con `descartadas: 0`, `superados: 0`,
`incompletos: 0`. **La interfaz no se congeló**: 1162 frames en 19.6 s = **59.3
fps** con el enjambre entrenando.

> **Alcance que hay que acotar.** Que los `cam_max_bruto` tras Reiniciar sean
> **idénticos** a los del arranque **NO demuestra que el enjambre se
> regenerara**: con la misma semilla, `snapshots[0]` del enjambre viejo y del
> nuevo son iguales bit a bit, así que ese número sale idéntico en ambos casos.
> Lo que **sí** demuestran, y era lo que se pedía, es que el panel volvió a la
> **época 0** en vez de quedarse en la 4 — `8.18e-05` contra `1.99e-02`.

**Secuencia 2 — cierre EN CALIENTE**, que existe porque la primera deja un
hueco: al llegar a (e) el hilo de entrenamiento ya murió en Detener y
`motor.hilo` es `None`, así que `cerrar()` **se salta el join** y su
"entrenamiento 0 ms" está **vacío, no es rápido**. Cerrando con el entrenamiento
en marcha (`hilo vivo: True`, estado RUNNING, época 2):

| | medido | presupuesto |
|---|---|---|
| parada del hilo visual | **32.784 ms** | 500 ms (`TIMEOUT_JOIN_VISUAL_S`) |
| join del entrenamiento | **28.775 ms** | resto de 2000 ms |
| **total del cierre** | **61.572 ms** | 2000 ms (`TIMEOUT_JOIN_HILO_S`) — **3.1 %** |

Tres cosas que este número dice y el de la secuencia 1 no podía decir. La
**parada visual pasó de 0.155 ms a 32.784 ms**: no es ruido, es que el hilo
estaba **dentro de `calcular_paquete`** y el Event no corta un cálculo empezado,
solo entre drenaje y cálculo — es la cola de un Grad-CAM en vuelo. **Las dos
paradas se solaparon**, que es el punto entero de D55: el hilo de entrenamiento
consumió sus 28.8 ms **después** de llevar ya 32.8 ms reaccionando a
`evento_parada`; en serie, su reloj no habría empezado hasta el final de la
parada visual. Y **I12 no asomó** en esta observación.

#### Caminos escritos y no vistos correr

**D62 y `descartadas()` están en 0, y NO por ser tres modelos.** Con la cadencia
de D54 se publica **una vez por época**, la época dura **~1.6 s** (medida del
piloto) y el cálculo del paquete es mucho más corto que eso, así que un paquete
**no llega a quedar superado ni con ocho modelos**. La evidencia directa es
observacional: cero superados y `descartadas() == 0` en las cuatro corridas. Son
**provisiones para §4.5 (slider) y §4.6 (carrete)**, donde habrá muchas
publicaciones por segundo. Queda escrito así a propósito: un cero leído como "no
probado" invita a forzarlo con un montaje artificial que no probaría nada.

> **Inciso sobre la duración del paquete, marcado como lo que es.** La única
> medida que la roza son los **32.784 ms** que tardó el hilo visual en morir
> estando **dentro** de `calcular_paquete`, en el cierre en caliente. Es una
> **COTA INFERIOR de la cola de un cálculo ya empezado**, no una duración, y con
> **tres modelos del módulo kernel**. No se puede usar como duración del paquete
> ni extrapolar a otros módulos. **Medirla de verdad queda pendiente para
> §4.3**: con ocho modelos del módulo Variantes será varias veces esa cota, y
> ahí el margen contra los ~1.6 s de época sí merece número. Exigiría
> instrumentar `calcular_paquete`.

Igualmente **escritos y sin ejercitar**: el texto de **D60(2)** (nunca se
disparó, que es la buena noticia, pero su mensaje no se ha leído en pantalla),
el aviso deduplicado de **D61(1)** (ninguna celda falló) y la **guarda de
paquete incompleto** de D47, que es la que no debería dispararse nunca.

#### Cabos que siguen sueltos

Ninguno se cierra aquí y ninguno debe perderse: **V1.a** de
`verificar_42c_supuestos.py` sigue con el patrón viejo de inventario; las
**mediciones de `V4`** siguen sin salida localizable y por tanto sin valer como
evidencia; **`conda env export --from-history`** sigue pendiente de la PCU; y la
nota de **Etapa 5** sobre que la interfaz no muestra el cap del enjambre. Los
cuatro están registrados en sus secciones respectivas de este documento.

#### Una lección de método

Varias comprobaciones de CPython de esta subtarea las hizo el **asistente en
otro contenedor y con otra versión de Python**: sirvieron de **orientación, no
de evidencia** sobre el proyecto. Dos episodios lo dejan claro. **(1)** Un techo
de ritmo de mutaciones medido **a nivel de módulo con variables globales** llevó
a señalar como sospechoso un número **correcto** de CC; remedido con locales —en
igualdad de condiciones— la discrepancia desapareció. **(2)** No conseguir
reproducir la segunda variante de `RuntimeError` **no fue evidencia de que no
ocurriera**: ocurrió, en el **23.7 %** de los aciertos. En los dos casos, la
medición hecha *dentro* del proyecto y con su instrumento fue la que valía.

---

### §4.3.a — la primera celda pintada (D64–D67) ✅

**Qué se logró.** El **primer píxel del proyecto**. Panel 1 muestra UNA celda:
la imagen activa del carrete con el Grad-CAM del modelo `id=0` compuesto
encima, subida como **textura estática** una sola vez. Lo que queda probado de
punta a punta es el **camino de composición** —desnormalizar → recortar a
[0,1] → tabla de color → alfa modulado → textura—, verificado en una **corrida
de `main.py` con pantalla en la PCU**: la celda aparece a **≈110 px** con el
mapa concentrado en el **contorno** de la prenda.

Sin rejilla, sin refresco por época y sin adornos: eso es §4.3.b y §4.3.c. Y
**que el enjambre entrene sin que la celda cambie es CORRECTO y esperado**, no
un bug: la textura es estática y se sube una vez. El refresco es §4.3.b.

#### D64 — composición a RESOLUCIÓN NATIVA, escalado en el widget

Se compone a **28×28** (Fashion-MNIST) y el estirado a **≈112 px** lo hace el
`add_image`, no la composición. **Alternativa descartada**: remuestrear dentro
de `componer_celda`. **Por qué**: mezclar un remuestreo en el camino que esta
subtarea existe para probar haría **imposible atribuir un fallo** — un mapa
mal alineado y un escalado mal hecho producen la misma celda plausible, y no
habría forma de decidir cuál fue.

Los **≈112 px** salen de la justificación de D39 en `TalleCNNspec.md`, y **NO
son un tamaño de producción**: el tamaño real de celda depende del número de
modelos y del ancho de Panel 1, que es §4.3.b.

#### D65 — la tabla de color va POR PARÁMETRO; el alfa máximo, en `config`

`visual.componer_celda(imagen, cam, lut, alfa_max)` recibe la LUT **como
parámetro** en vez de fijar `"inferno"` por dentro. **Por qué**: D67 usará
**otra tabla** para marcar la época cero, y esta función no debe tener que
cambiar para eso. El techo del alfa vive en **`config.ALFA_CAM_MAX = 0.85`**.
**Por qué una constante y no un literal**: D39 califica ese 0.85 de **punto de
partida didáctico y NO de óptimo medido** —cuatro variantes en UNA corrida—,
y un valor así tiene que ser **localizable y revisable**; un literal enterrado
en la función se hereda sin que nadie lo vuelva a mirar.

**⚠️ LOS DOS ALFAS HOMÓNIMOS.** La LUT trae su **cuarto canal fijo a 1.0**
(`_construir_lut`, `lut[:, 3] = 1.0`) y **ése NO es el alfa de composición**:
son dos cosas distintas con el mismo nombre. El de la LUT dice *"este color es
opaco"*; el de la composición dice *"cuánto pesa el mapa frente a la imagen en
este píxel"*. `componer_celda` **descarta** el cuarto canal a propósito
(`reshape(H,W,4)[:, :, :3]`). Usar el de la LUT daría un **mapa opaco tapando
la imagen entera** — exactamente el fallo que D39 existe para evitar.

#### D66 — el ANDAMIO: una época síncrona antes del bucle de render

`app._andamio_celda_43a()` entrena **una época del modelo `id=0`** de forma
síncrona justo después de `app.arrancar()`, y compone con ese mapa.
**SE RETIRA EN §4.3.b.**

Tres alternativas descartadas, cada una por su motivo:

- **Componer desde `snapshots[0]`.** El mapa de época 0 es casi plano (RP04):
  la celda saldría vistosa igual —la normalización min-max estira a [0,1]— y
  no permitiría responder *"¿se está pintando el mapa, o estoy viendo la
  imagen sola?"*. **Prueba débil justo de lo que la subtarea quiere probar.**
- **Esperar a la primera época real.** Reintroduce el problema de refresco que
  la textura estática evita, y §4.3.a no es la subtarea del refresco.
- **Recortar el `train` solo para el andamio.** El mapa dejaría de ser el de
  una época real, y entonces lo que se pinta ya no es lo que §4.3.b pintará.

Se **aceptó el congelamiento de la interfaz**, con aviso por consola antes de
empezar, sabiendo que **la ventana YA está visible** cuando ocurre —
`app.arrancar()` se llama después de `dpg.show_viewport()`. Sin el aviso, la
aplicación parece colgada. El coste real de esa decisión está en **RP05**, no
aquí.

#### D67 — qué ve el estudiante en la ÉPOCA CERO (se decide aquí, se APLICA en §4.3.c)

**El problema, medido.** `calcular_grad_cam` normaliza con
`(cam − min) / (max − min + EPS)`, que estira **SIEMPRE** a [0,1] salvo rango
literalmente cero, y **RP04 midió que la bandera `degenerada` no se disparó en
ninguna celda** — tampoco en época cero. Consecuencia: en época cero el mapa
llega al alfa **a plena intensidad** y se pinta **tan vistoso como uno
entrenado**, con una amplitud bruta **cien veces menor**. El alumno ve
estructura donde solo hay ruido reescalado.

**DECISIÓN: marcado visual CATEGÓRICO en época cero** — tabla de color
distinta —, disparado **estructuralmente por `epoca == 0`**, sin umbral ni
constante calibrada. Es la razón por la que D65 pasa la LUT por parámetro.

Alternativas descartadas:

- **No pintar hasta la primera época.** Tira el *"antes"* que D22 y D54
  colocaron a propósito: el snapshot de época 0 existe precisamente para que
  se pueda ver el estado inicial.
- **Atenuar por amplitud bruta.** Es **la respuesta correcta a largo plazo**,
  pero **no hay datos para calibrarla**: solo Fashion-MNIST y un único caso de
  SVHN en época cero con `cam_max_bruto = 0.0` exacto. Y tiene un modo de
  fallo propio — un modelo **entrenado pero flojo** se vería como no
  entrenado.
- **Plena intensidad con rótulo de texto.** La imagen grita y el texto susurra:
  el rótulo pierde contra el mapa a pantalla completa.

**⚠️ QUÉ DEJA ABIERTO, y hay que decirlo.** El caso general *"esta celda no
tiene una lectura que valga"* **NO queda resuelto**, solo la época cero. Un
modelo **divergente en la época cinco** puede tener una amplitud igual de
pobre, y este criterio **no lo atrapa**.

#### Evidencia — `experimentos/verificar_43a.py`, 7/7

Sin Dear PyGui, sin ventana y **sin entrenar**: entradas sintéticas, y cada
hipótesis contra un valor esperado **absoluto** calculado en el propio arnés
desde la LUT y la fórmula.

| V | Qué acota | Cifra literal |
|---|---|---|
| V1 | forma | `dtype=float32`, `ndim=1`, `size=3136` (= 28·28·4), `min=0.203461`, `max=1.000000` |
| V2 | discriminación | derecha (`cam=0`): `min=max=0.50000000` **exacto**; izquierda (`cam=1`): `min\|x−0.5\| = 0.123185`, RGB del primer píxel `[0.9151077 0.9236094 0.6231854]` |
| V3 | degenerado, rama de D39 | `max\|salidaRGB − imagen replicada\|` = **0.0e+00** — igualdad **bit a bit** |
| V4 | extremo opuesto | `max\|salidaRGB − (imagen·0.15 + lut[255]·0.85)\|` = **5.960e-08**, tolerancia `1e-06`; `lut[255,:3] = [0.988362 0.998364 0.644924]` |
| V5 | canal alfa | `min=max=1.00000000`; **0** píxeles distintos de 1.0 |
| V6 | tres canales sin mezcla | medias `(0.200000, 0.500000, 0.800000)` contra esperado `(0.2, 0.5, 0.8)`; **peor desvío 7.153e-08** |
| V7 | guarda de forma | `RuntimeError` con **ambas** formas en el mensaje |

**CONTROL NEGATIVO — y es lo que hace legible el 7/7.** Sustituida
`componer_celda` por una versión que **ignora el mapa** y devuelve la imagen
replicada, el arnés cae a **4/7 con salida 1**: fallan **V2** (la mitad
izquierda ya no se aparta de 0.5), **V4** (`max|diff| = 8.486e-01`, contra
`5.960e-08` de la buena) y **V7**. Sin esa corrida, un 7/7 no distingue *"el
arnés comprueba y pasa"* de *"el arnés está cableado a verde"*; con ella, sí.
V1, V3, V5 y V6 **siguen pasando** con la implementación rota, que es
exactamente por qué V2 y V4 tienen que existir.

#### Evidencia — el andamio corriendo sin ventana

`app.arrancar()` + `app._andamio_celda_43a()` sin Dear PyGui, para ejercitar
el camino que el arnés **no** cubre:

```
época 1 entrenada  J_test=0.5950  acc_test=0.7825  (1.8 s)
Grad-CAM listo: clase_predicha=0  prob=0.929  cam_max_bruto=1.66e-02  degenerada=False
celda compuesta 28×28 px (3136 valores RGBA)
```

**Ese `cam_max_bruto = 1.66e-02` con `degenerada=False` es RP04 en acción**:
**una sola época basta** para tener estructura real —dos órdenes de magnitud
por encima de los `8.18e-05 … 2.81e-04` de época 0 que midió el piloto—, y lo
que la delata es la **amplitud bruta**, no la bandera, que sigue sin
dispararse ni una vez. Es también la confirmación de que D66 elige bien: con
`snapshots[0]` la prueba habría sido ciega.

⚠️ La comprobación de esa corrida **no discrimina**; ver **I16**.

#### Lo que la corrida con pantalla confirmó, y no era un número

**RP03 deja de ser una tabla.** La atención entrenada vive en el **CONTORNO**
de la prenda, no en su interior, y ahora se ve. Es **lo primero que preguntará
un alumno** delante de la celda, y §4.3 tiene que llegar con la respuesta
preparada en vez de improvisarla.

#### Deuda que esta subtarea deja anotada

- **RP05** — el andamio desincroniza el enjambre. Aceptado, con fecha de
  muerte en §4.3.b.
- **I15, I16, I17** — rama de tres canales nunca ejecutada, verificación del
  andamio que no discrimina, y la raya larga que no renderiza.
- **I18** — citas `archivo:línea` stale. §4.3.a **añade UNA línea** (el
  `import visual` en `app.py`) sobre una deriva **preexistente de 38**; no la
  causa, solo la hereda.

---

### §4.3.b — la rejilla del enjambre (D68–D76) ✅ CERRADA

**CERRADA EN CÓDIGO, en nueve commits, de `1a4fb34` a `b429ca4`.** Panel 1
dibuja la rejilla del enjambre: una celda por modelo, el fondo del carrete, el
Grad-CAM encima, el borde del color del modelo y la selección por clic. Las
piezas **puras** de los cuatro primeros commits ya estaban verificadas sin
ventana; lo que entra después es el **cableado** —§4.3.b(4b)—, los **adornos de
interacción** —§4.3.b(4c)— y el arreglo del canal visual que el cableado
destapó (**I20**).

**Dos decisiones nuevas, D75 y D76, no estaban previstas al abrir la
subtarea**: nacieron del clic y del fallo que el clic destapó, y las dos
**tocan el canal visual**, que §4.3 declaraba no tocar. Su apartado registra
por qué la frontera se cruzó y con qué autorización.

#### Los nueve commits, y qué aporta cada uno

| Commit | Qué entra |
|---|---|
| `1a4fb34` | **La geometría.** `visual.calcular_rejilla` y `visual.celda_en_punto`, aritmética de enteros pura, más `experimentos/verificar_43b_geometria.py` con **7/7** y **tres** controles negativos. |
| `d236c49` | **El fondo de la celda.** `datos.tensor_a_fondo`, y `experimentos/verificar_43b_fondo.py` con **6/6** y **dos** controles negativos. **Cierra I15.** |
| `f5f7f49` | **La retirada del andamio.** 178 líneas borradas, **ninguna añadida**, en `app.py`, `ui.py` y `main.py`. **Cierra RP05 e I16.** |
| `4673fee` | **Las constantes y el contenido de la celda.** Cuatro constantes en `config.py`, `visual.rgba_celda`, y `experimentos/verificar_43b_celda.py` con **7/7** y control negativo. |
| `8b3e928` | **El motor expone lo que la rejilla lee.** `app.fondo_carrete` con su caché, `app.firma_enjambre`, y la marca `grad_cam_recibido` que D74 exigía en el diccionario de cada modelo (`enjambre._crear_modelo`). Arnés `experimentos/verificar_43b_motor.py`, **6/6**, con control negativo sobre la **celda fallida**. |
| `dbe4e48` | **La rejilla en pantalla — los primeros píxeles.** `config.MARGEN_INTERIOR_PANEL`, `config.LUT_CAM` y los tags de la lista de dibujo; en `ui.py`, `sincronizar_celdas`, `marcar_geometria_sucia`, `_medir_franja`, `_destruir_rejilla` y `al_redimensionar`. |
| `28faa2e` | **La clave viaja por las colas (D76).** `visualizador.ClaveVisual`, tipo con nombre, publicada por `app.solicitar_visual` y comparada **tal cual** en `app.procesar_paquetes`. **Arregla I20**, el canal roto. Arnés `experimentos/verificar_43b_clave.py`, **4/4**, cuyo control negativo **reproduce ese bug exacto**. |
| `8cbb1b8` | **Bordes de color y selección por clic.** `app.seleccionar_modelo`, y en `ui.py` el manejador `_cb_clic_enjambre` apoyado en `visual.celda_en_punto`. Grosor **3 px**, **5 px** en el seleccionado, con el color leído del **diccionario del modelo** y no de una tabla local. |
| `b429ca4` | **Retirada de las dos instrumentaciones temporales**: la línea por época de D61(2) y la medición del rectángulo de §4.3.b(4b). **El aviso de celdas fallidas SE QUEDA**: es permanente hasta que la pantalla distinga "falló" de "aún no ha llegado nada". ✅ Lo hace la **barra de estado** (`1360ad0`), no el anillo que aquí se anticipaba: el anillo nunca existió. |

Los tres archivos que tocó `f5f7f49` quedaron **byte a byte idénticos a su
estado previo a §4.3.a**: el andamio no dejó ni un espaciado ni un comentario
huérfano. Es la comprobación que convierte "lo borré" en "no queda nada".

#### D68 — presupuesto vertical de Panel 1

La franja del enjambre ocupa una **fracción declarada y provisional** del alto
del panel (`config.FRACCION_FRANJA_ENJAMBRE`), y el resto queda **vacío** hasta
§4.4, §4.5 y §4.6.

**Alternativa descartada**: que la rejilla tome **todo** Panel 1 ahora y encoja
cuando lleguen la galería, el carrete y el deslizador. **Por qué**: todo juicio
visual hecho hoy quedaría hecho a un tamaño que **no es el definitivo**, y el
alfa de D39 está calibrado **por tamaño de celda** —su justificación habla de
≈112 px—, así que un tamaño provisional grande falsearía también esa lectura.
Un panel medio vacío durante tres subtareas es feo; una conclusión sobre
legibilidad tomada al tamaño equivocado no se revisa, se hereda.

#### D69 — fila única siempre, sin excepción por módulo

**El motivo es un umbral aritmético, no una preferencia.** En una fila el lado
lo limita el **ancho**; partir en dos filas **no libera ancho**, solo lo
duplica —las mismas celdas repartidas en dos pasadas—, mientras que el **alto**
y la **banda de rótulo** se pagan **dos veces**. Dos filas solo compensarían
con una franja de **más de unos 240 px**, es decir **más de la mitad del alto
útil de Panel 1**, que es justo lo que D68 evita.

**Alternativas descartadas**: dos filas a partir de cinco modelos; y una
**excepción para el módulo Variantes**, donde las dos filas sí tendrían sentido
propio —separarían la base y los tres toggles sueltos de los tres pares y el
triple—. Se descarta aun reconociendo ese mérito: una disposición que cambia
con el módulo obliga al alumno a reaprender a leer el panel al cambiar de
pestaña, y §5.2 existe para que la comparación sea la misma en todas.

#### D70 — el lado de celda, el menor de tres términos

`lado = min(lo que permite el ancho, lo que permite el alto, un techo)`, con
las celdas **centradas** en los dos ejes.

**Alternativas descartadas**: un **lado constante**, que con ocho modelos no
cabe y se recorta **EN SILENCIO**, porque Panel 1 se construye con
`no_scrollbar=True, no_scroll_with_mouse=True` y las celdas sobrantes
simplemente desaparecen sin error ni barra; y un lado **sin techo**, que con
tres modelos daría una ampliación de **casi ocho aumentos** sobre una fuente de
28×28 — píxeles del tamaño de un dedo, que no enseñan más y sugieren una
resolución que no existe.

#### D71 — una sola lista de dibujo, y la geometría compartida con el clic

Toda la rejilla se dibuja en **una** lista de dibujo, y la geometría vive en
**una función pura** que sirve **a la vez** para dibujar y para localizar el
clic. Las dos caras leen los **MISMOS rectángulos**, así que un error de
colocación **no puede esconderse** detrás de un dibujo correcto: no son dos
datos que puedan discrepar, son **el mismo dato**.

**Alternativa descartada**: una lista de dibujo **por celda**, que daría las
zonas de clic gratis —cada widget sabe dónde está— pero **delegaría la
colocación a Dear PyGui** y la volvería **inverificable sin abrir ventana**. Con
la función pura, `experimentos/verificar_43b_geometria.py` comprueba 40
combinaciones y tres casos calculados a mano **por consola y en un segundo**.

#### D72 — la conversión del tensor al fondo, función pura en `datos.py`

`datos.tensor_a_fondo` deshace la normalización, recorta a [0,1] y devuelve el
array con la forma que espera `visual.componer_celda`.

**Alternativa descartada**: moverla a `app.py`. **Por qué**: dejaba **I15
durmiendo** hasta una corrida real con SVHN. Como función pura en `datos.py`,
un tensor sintético de (3,H,W) recorre la rama de tres canales en milisegundos.

**La guarda de canales es la que al andamio le faltaba.** Su rama `else`
mandaba **cualquier** recuento distinto de 1 al `permute`. El caso peligroso es
el de **cuatro canales**: `componer_celda` compara **solo el plano espacial**
(`imagen.shape[:2] != cam.shape`), así que un (H,W,4) **pasaría su guarda** y se
compondría **sin error** contra un base de cuatro canales — difusión silenciosa
o una imagen creíble con los canales mal repartidos, nunca una excepción.

#### D73 — el refresco se sincroniza una vez por frame, desde `ui.py`

Con una **clave triple**: token de vigencia visual, época del mapa e índice de
la imagen activa del carrete.

> ⚠️ **REVISADA por D82 (§4.3.c, `ebe471d`): la clave es QUÍNTUPLE.** El texto
> de abajo describe lo que D73 decidió **entonces**, y era correcto entonces.
> Le faltaban dos campos —`grad_cam_recibido` y si el mapa es nulo—, y esa
> falta es **I24**: el mapa de la época cero no se pintaba nunca. La misma
> clave gobierna hoy la textura **y el rótulo**.

**Por qué las tres, y ninguna sobra.** La **época sola no basta**: tras
*Reiniciar*, los modelos nuevos vuelven a **época 0** y la clave **no
cambiaría**, de modo que la rejilla seguiría mostrando los mapas del enjambre
anterior. El **token** cubre eso. Y el **índice del carrete** cubre el cambio de
imagen activa, que **no mueve** ni el token ni la época y sin embargo cambia
por completo lo que hay que pintar.

**Alternativa descartada**: que `app.py` **avise a la interfaz por un
callback**. Es el patrón que **D44 desmontó** — `estados.py` dejó de pintar
justamente para que la dirección fuese `ui → app → estados` y nunca al revés.

#### D74 — tres estados por celda

**(1)** Negro opaco mientras **no haya llegado ningún paquete visual** para esa
celda en esta vida del enjambre. **(2)** Imagen **limpia** en la celda fallida
(D42). **(3)** Composición normal cuando hay mapa.

La imagen limpia **se COMPONE** con un mapa de ceros, dejando **un solo camino
de código**; la verificación **V3 de `verificar_43a.py`** demuestra que eso da
la imagen **exacta bit a bit**, así que la uniformidad no cuesta nada.

**Alternativas descartadas**: **negro también en la celda fallida**, que se
leería como **avería permanente** —y el argumento contrario ya estaba escrito
en `solicitar_visual`, donde D48 razona que un hueco negro se lee como "esta
celda falló" y no como "este modelo terminó antes"—; e **imagen limpia en los
dos estados**, que no distinguiría **"aún no"** de nada.

**⚠️ D74 NECESITA UN CAMPO QUE TODAVÍA NO EXISTE.** Para distinguir (1) de (2)
hace falta un **booleano nuevo** en el diccionario de cada modelo. La época del
mapa **no sirve**: su valor inicial es **cero**, y una celda fallida en la época
cero sería **indistinguible** de una que aún no ha recibido nada. Ese campo
llega en **§4.3.b(4b)**, y hasta entonces **no se documenta en la §14 de la
spec** — documentar un campo que no existe es exactamente la clase de deriva
que I18 registra.

#### D75 — el modelo seleccionado entra en la CLAVE de petición visual

La clave del canal visual pasa de **(token, época)** a **tres campos**: token
de vigencia, época y **`modelo_seleccionado`**.

**El tercero NO se puede inferir de los otros dos.** Un cambio de selección
**no mueve el token** —el enjambre es el mismo— y **no mueve la época** —el
entrenamiento no ha avanzado—, así que sin ese campo **no existe señal alguna**
de que hay que recalcular. Sin él, al hacer clic el **borde grueso se movería**
pero el **canal visual no se enteraría**: en reposo, los mapas de
características podrían quedarse en el modelo anterior **indefinidamente**.

**Se decidió al escribir el clic, pero se COMPROMETIÓ con D76**, en `28faa2e`,
y no en `8cbb1b8`. La razón es que D75, aplicada sola, **rompe el canal** —ver
**I20**—, y D76 es lo que lo arregla: **un arreglo no puede ir sin su causa**.
Por eso **no existe ningún commit con D75 sin D76**, y buscarlo no dará nada.

#### D76 — la CLAVE viaja por las colas, como tipo con nombre

Por `cola_peticiones` y `cola_paquetes` viaja ahora la **clave entera**
—`visualizador.ClaveVisual`— donde antes viajaba **solo el token**. El hilo
visual la **transporta sin interpretarla**, que es exactamente lo que **D47(d)**
ya decía del token, y `app.procesar_paquetes` **compara la clave que volvió**
en vez de **reconstruirla**.

**Por qué un tipo CON NOMBRE y no una tupla anónima.** Una tupla que cruza un
hilo **no documenta qué lleva ni en qué orden**: quien la recibe tiene que
saberlo de memoria o ir a leer quien la puso. Un `NamedTuple` lleva los nombres
consigo, y el desajuste de campos —que es justo lo que causó **I20**— deja de
ser un acierto de posición para pasar a ser un error visible.

**Alternativa descartada: reconstruir la clave desde el paquete.** Era **una
línea** —añadir el tercer campo también en el sitio que compara— y habría
arreglado el síntoma. Se descartó porque **dejaba en pie el mecanismo que causó
el fallo**: dos sitios que construyen la misma clave y que **hay que acordarse
de sincronizar**. D76 elimina el segundo sitio; ya no hay nada que sincronizar.

**⚠️ ESTO CRUZA UNA FRONTERA DECLARADA, y se registra como EXCEPCIÓN, no como
precedente.** `CLAUDE.md` y la entrada de §4.3 dicen que **§4.3 no cambia el
canal visual**: lee `grad_cam_actual`, `grad_cam_epoca`, `feature_maps` y
`feature_maps_epoca`, y los dibuja. D75 **ya la había cruzado** al ampliar la
clave, y llegado ese punto solo quedaban dos salidas: **terminar de cruzarla o
volver atrás** y renunciar al refresco por selección. **Autorizada
explícitamente por Miguel** para esta subtarea. Lo que **no** autoriza es que
la próxima subtarea de §4.3 toque el canal por su cuenta: cualquier otro cambio
del canal vuelve a necesitar decisión propia.

#### D68 y D73 faltaron en la spec durante tres commits, y no fue un olvido

**Este subapartado ya no describe el presente: es el registro de POR QUÉ
faltaron.** De las siete decisiones de apertura, **cinco** quedaron registradas
en `TalleCNNspec.md` §7.2 desde el primer momento —D69, D70, D71, D72 y D74—.
**D68 y D73 se dejaron fuera a propósito**, y así estuvieron desde `4673fee`
hasta `dbe4e48`.

El motivo: la spec manda sobre **cómo funciona el sistema HOY**, y cuando se
tomaron esas dos decisiones ni el presupuesto vertical de Panel 1 ni el refresco
por clave existían **en código**. Escribirlas entonces habría sido **documentar
comportamiento inexistente**, que es exactamente la deriva que **I18** registra
— información correcta en un sitio que no dice lo que el código dice. Mientras
tanto vivieron aquí, que es donde este documento manda: en las decisiones y su
porqué.

**AHORA SÍ EXISTEN EN CÓDIGO.** D68 entró con `config.FRACCION_FRANJA_ENJAMBRE`
consumida por `ui._medir_franja`, y D73 con `ui.sincronizar_celdas`, ambas en
`dbe4e48`. **Entran en `TalleCNNspec.md` §7.2 con la documentación de cierre de
§4.3.b**, en su propio commit y no en éste. Lo mismo vale para **D75 y D76**,
que nacieron ya con código detrás: van en esa misma pasada de documentación.

**⚠️ AL DOCUMENTARLAS, NO CONFUNDIR LAS DOS CLAVES.** La **clave triple de
D73** sigue siendo triple y **D75 no la tocó**: vive en `ui.sincronizar_celdas`
y decide **CUÁNDO SE REPINTA UNA CELDA**, con el token, la **época del mapa de
ESE modelo** y el índice del carrete. La que D75 amplió a tres campos es
**otra**: `visualizador.ClaveVisual`, que decide **QUÉ SE LE PIDE AL HILO
VISUAL**, y lleva token, época del enjambre y modelo seleccionado. Comparten el
token y se parecen lo bastante como para que el aviso esté escrito también en
el cuerpo de `app.sincronizar_peticion_visual`. Confundirlas lleva a añadirle
campos a la que no era.

> ⚠️ **REVISADO por D82 (§4.3.c, `ebe471d`).** Dos cosas de este párrafo
> caducaron y una no. **Caducó** que la de repintado sea triple: hoy tiene
> **cinco** campos y vive en `ui._clave_celda`, extraída a función propia.
> **Caducó** que las dos tengan el mismo número de campos. **NO caducó** que
> sean **dos claves distintas**: la de petición sigue con sus tres campos y
> sigue decidiendo otra cosa.
>
> Y el aviso del final falló por el lado que no vigilaba. Advertía que
> confundirlas lleva a **añadirle campos a la que no era**; lo que ocurrió fue
> **el reverso** — no se le añadió nada a la equivocada, **faltaba un campo en
> la correcta** (**I24**). Es la misma forma que **I20**, una clave ampliada en
> un extremo y no en el otro, y que **A6**, dos trozos correctos por separado
> que tenían que coincidir: un aviso que vigila un sentido deja el otro sin
> vigilar, y quien lo lee siente que el tema está cubierto.

#### Las seis constantes, y por qué su procedencia no es la misma

**Fueron cuatro al abrir la subtarea y son SEIS al cerrarla**: `dbe4e48` añadió
`MARGEN_INTERIOR_PANEL` y `LUT_CAM`. Las **cuatro de apertura** son
**PROVISIONALES**, con el mismo trato que `ALFA_CAM_MAX` y por la misma razón:
un valor anotado como definitivo se hereda sin revisar. **Las dos de `dbe4e48`
no comparten ese estatuto**, y por eso van aparte más abajo.

- `SEPARACION_CELDA`, `LADO_CELDA_MAX` y `ALTO_ROTULO_CELDA` son los valores
  con los que **se verificó la geometría** en `verificar_43b_geometria.py`.
  Allí eran valores de **prueba**; aquí pasan a ser **parámetros del aula**. Lo
  que cambia no es el número, es **quién responde por él**.
- `FRACCION_FRANJA_ENJAMBRE = 0.36` **no se ha probado nunca**. Sale de
  descontar del alto de Panel 1 unos **35 px** de título y separador, unos
  **60** del carrete (§7.4) y unos **40** del deslizador (§7.5), y repartir los
  ~344 restantes a medias con la galería (§7.3). **Los tres sumandos son
  SUPUESTOS SIN MEDIR.**

Las dos que entraron con el cableado, en `dbe4e48`:

- `MARGEN_INTERIOR_PANEL = 18` **nació como suposición** —dos rellenos de 8 más
  dos bordes de 1— y **quedó VALIDADO POR MEDICIÓN** en la corrida con pantalla
  de §4.3.b(4c); la nota que lo recoge entró en `config.py` con `b429ca4`, el
  mismo commit que retiró el instrumento que lo midió. **Ya no es provisional**,
  pero deja de serlo bajo una condición explícita: el relleno y el borde **salen
  del tema de Dear PyGui**, así que si el tema cambia hay que **volver a
  medirlo**, no ajustarlo a ojo.
- `LUT_CAM = "inferno"` guarda el **NOMBRE** de la tabla, no la tabla:
  `config.py` **no importa `visual`** y no debe. Existe como constante y no como
  literal porque **D65** pasa la tabla **por parámetro**, para que **D67** pueda
  usar otra en la época cero; un `"inferno"` cableado dentro de `ui.py` sería lo
  primero que estorbara al llegar §4.3.c.

**⚠️ Los lados anotados aquí eran ESTIMACIÓN SUPERIOR — y YA NO LO SON.** Lo
que se estimó, con el viewport por defecto y partiendo del ancho del **PANEL
COMPLETO** (`ancho_izq = 768`, `alto_sup = 479`), fue **138** con tres o cuatro
modelos, **121** con seis y **89** con ocho. La objeción que acompañaba a esos
números era correcta: el ancho que la rejilla recibe de verdad es el
**INTERIOR del `child_window`**, menor en el relleno y el borde, y ese descuento
no estaba medido.

**Se midió en §4.3.b(4c)**, con `get_item_rect_size` sobre la lista de dibujo
—igual que ya hacía `ui._ajustar_spacer_barra` con el grupo de la barra—, y el
resultado es **750×172** de interior útil. **Los lados reales son 138, 138, 118
y 86.** Los dos que cambian son exactamente los dos que **cortaba el ancho**
—seis y ocho, tres píxeles menos cada uno—, y los que **cortaba el alto** —tres
y cuatro— **no se movieron**: la estimación falló donde tenía que fallar, que es
la comprobación de que ambos números describen el mismo mecanismo.
`LADO_CELDA_MAX` **sigue sin dispararse** en ninguno de los cuatro. El detalle
completo, con el margen de 748 de 750 y 744 de 750, está más abajo en **La
validación del margen**.

#### Evidencia

Seis arneses, **37 verificaciones**, todas por consola y sin ventana:

| Arnés | Veredicto | Controles negativos |
|---|---|---|
| `verificar_43b_geometria.py` | 7/7 | **tres**, uno por unidad mutada |
| `verificar_43b_fondo.py` | 6/6 | **dos** — el segundo hizo falta |
| `verificar_43b_celda.py` | 7/7 | uno |
| `verificar_43b_motor.py` | 6/6 | uno, sobre la **celda fallida** |
| `verificar_43b_clave.py` | 4/4 | uno, que **reproduce I20** |
| `verificar_43a.py` (regresión) | 7/7 | el suyo, de §4.3.a |

Y los **nueve arneses sin ventana** pasan tras la retirada del andamio, seis de
ellos importando `app`, que es el archivo que perdió 140 líneas.
`verificar_ui_sync.py` queda fuera porque llama a `show_viewport` y exige
pantalla.

Lo que esos controles negativos enseñaron **no se queda aquí**: ver la sección
transversal **APRENDIZAJES SOBRE VERIFICACIÓN Y CONTROLES NEGATIVOS**.

#### Lo observado en la corrida de verificación de `f5f7f49`

**I17 se repitió**: los títulos de panel siguen saliendo como `Panel 1 ?`. La
retirada del andamio no lo toca ni podía tocarlo —es anterior—, pero confirma
que sigue vivo de cara a los rótulos de §4.3.c.

Y apareció una anomalía de tiempos que **no está explicada** y queda registrada
como **I19**.

#### La validación del margen: de suposición a número medido

`config.MARGEN_INTERIOR_PANEL = 18` **era una suposición** —dos rellenos de 8
más dos bordes de 1— y quedó **CONFIRMADO por medición independiente** en la
PCU: la **lista de dibujo mide 750×172**, exactamente el ancho útil calculado
sobre un Panel 1 de **768×479**.

Con eso, los cuatro lados **dejan de ser estimación superior** y pasan a ser el
**número real** con el viewport por defecto:

| Modelos | Lado de celda | Qué corta |
|---|---|---|
| 3 y 4 | **138** | el alto de la franja |
| 6 | **118** | el ancho |
| 8 | **86** | el ancho |

Con **seis** la rejilla ocupa **748 de 750**, y con **ocho**, **744**: margen
**estrecho pero real**. La nota de `config.py` que lo recoge es la que hay que
mirar si alguien cambia `FRACCION_FRANJA_ENJAMBRE`, el ancho del panel o el
tema de Dear PyGui.

#### Por qué hizo falta una MEDICIÓN INDEPENDIENTE

La instrumentación imprimía un **ancho útil** que **no verificaba nada**:
era `panel − MARGEN_INTERIOR_PANEL`, es decir, **la propia resta impresa** —
nuestra suposición con otro formato, comparándose consigo misma. **Solo el
rectángulo real de la lista de dibujo**, medido con `get_item_rect_size`, era
un dato **ajeno** a esa suposición, y es su coincidencia con el ancho útil lo
que dice que el 18 es correcto y no corto ni largo. Es la misma forma del
hallazgo de **I16**: una cifra que se ofrece como evidencia y que **no puede
salir mal**, no es evidencia.

#### El hallazgo de la corrida: con pocas celdas, el ancho no manda

**Con tres celdas, ensanchar la ventana NO agranda las celdas: solo las
recentra.** El tamaño lo gobierna el **alto de la franja**, porque el mínimo de
D70 lo fija ahí y no en el ancho. Dicho de otro modo: el tamaño de celda de los
**módulos de pocos modelos** lo decide **`FRACCION_FRANJA_ENJAMBRE`**, no el
ancho del panel — y esa constante es precisamente la que **no se ha probado
nunca** y sigue anotada como provisional.

#### El hueco de cobertura, DECLARADO

`experimentos/verificar_ui_sync.py` pasa sus **tres** verificaciones, pero
**ninguna llama a `ui.sincronizar_celdas`**: ese arnés cubre los **controles**
y la **notificación**, no la **rejilla**. `ui.py` creció **más de trescientas
líneas** en esta subtarea y ese arnés **no las ejercita**.

Lo nuevo lo cubren los **arneses sin ventana** —geometría, fondo, celda, motor
y clave— más las **corridas en pantalla** de abajo. **Es hueco declarado, no
olvido**: se anota aquí para que nadie lea "verificar_ui_sync pasa" como si
significara que la rejilla está cubierta.

#### La verificación EN PANTALLA, que aquí fue el veredicto

Donde el arnés no llegaba, el veredicto lo dio la corrida con ventana. Lo
comprobado, uno por uno:

- **Tres celdas con mapas visiblemente distintos entre sí** — no una imagen
  repetida tres veces, que es el fallo que un cableado por índice equivocado
  produciría.
- **Refresco por época**: el contenido cambia al avanzar el entrenamiento.
- **Negro al arrancar y al reiniciar**, hasta el primer paquete — D74(1)
  funcionando, y la prueba de que `grad_cam_recibido` nace y renace en `False`.
- **Bordes de color** por modelo, con el **grueso saltando al clic**.
- **Clic fuera de toda celda sin efecto**, y **clic rápido sin trabar** la
  interfaz.
- **Redimensionado sin recorte** de la última celda.

---

### §4.3.c — los adornos por celda (D77–D87) ✅ CERRADA

Dos adornos: el **rótulo de dos líneas** bajo cada celda, con el nombre de la
clase predicha, la probabilidad y la época del mapa; y la **barra de estado**
superpuesta al pie de la imagen, partida en dos mitades. Lo que estaba previsto
y **no se construyó** —la marca de la época cero y el aviso de normalización—
quedó **descartado** por **D86** y **D87**, no pendiente.

Diez commits de código: de `66c1838` a `ebe471d` el rótulo, y después
`66139e3` (la geometría de la barra), `79c4ada` (sus colores) y `1360ad0` (el
dibujo).

**Lo que no se ha visto en pantalla.** De los cinco colores del vocabulario de
estado solo se ha observado el **ámbar**: en la corrida de verificación los tres
modelos agotaron las épocas sin converger. El **verde**, el **rojo** y el
**magenta** existen en el código y nunca se han visto. El verde y el rojo
necesitan un enjambre que converja o diverja; el magenta, un fallo del cálculo
del Grad-CAM.

#### D77 — el punto medio sustituye a la raya larga en las cadenas visibles

La fuente incrustada de Dear PyGui **no cubre la raya larga** (U+2014) y la
dibuja como interrogante; el **punto medio** (U+00B7) cae dentro del rango que
sí cubre, y se confirmó **en pantalla**, no por medición: un interrogante ocupa
lo mismo que el carácter que sustituye, así que ningún ancho medido lo habría
delatado. El cambio alcanza a las **ocho** cadenas que llegan a la pantalla
—cuatro títulos de panel y cuatro mensajes de notificación— y a ninguna más:
las de consola, las de excepción y las de documentación conservan la raya,
donde se dibuja bien. El arnés recorre el **árbol sintáctico**, clasifica cada
cadena literal por destino y falla si alguna que llegue a pantalla lleva la
raya; un grep no sirve, porque de las **128** apariciones que la raya tenía al
hacer el cambio, solo **ocho** llegaban a pantalla. Cierra **I17**.

El recuento total **se mueve solo**: hoy, dos commits después, vuelve a haber
128 apariciones porque los docstrings nuevos de `ui.py` traen raya larga,
repartidas en 6 de consola, 18 de excepción, 32 que van a un `.md` y 72 de
documentación. El arnés no cuenta apariciones, **clasifica por destino**, y por
eso su veredicto sigue valiendo cuando el total cambia.

**Alternativas descartadas**: **cargar una fuente propia desde archivo**, que
daría tipografía completa y mejor legibilidad en proyección — `add_font` exige
la ruta a un archivo y el paquete no trae ninguno (verificado en Dear PyGui
2.3.1), así que habría que meter un `.ttf` redistribuible con su licencia, un
modo de fallo nuevo si falta, y sobre todo **cambiaría la métrica del texto
justo cuando `ALTO_ROTULO_CELDA` acababa de fijarse**; queda para la revisión
de aspecto de una etapa posterior. Y **bajar a ASCII puro**, innecesario una
vez confirmado que el punto medio se ve.

#### D78 — una sola tabla de nombres de clase, literal, con puerta única

`NOMBRES_CLASE_POR_DATASET` en `config.py`, con las mismas claves que
`ARQUITECTURA_BASE_POR_DATASET` y **listas literales escritas a mano**, cada
una con un comentario de procedencia encima. El **único** acceso es
`datos.nombres_clase`, que comprueba que el largo coincida con `n_clases` y
lanza `RuntimeError` si no. El motor la guarda en `cargar_dataset` junto a
`etiquetas_carrete`; la interfaz lee del motor, **nunca** de `config`.

Dos procedencias que no se deducen del nombre del dataset y por eso van
escritas: en **EMNIST-Letters** el índice 0 es la `A`, porque `_target_emnist`
resta uno a la etiqueta original; en **SVHN** el índice 0 es el dígito cero,
porque torchvision sustituye la etiqueta 10 por 0 al cargar.

**Alternativas descartadas**: **dos tablas**, una de nombres largos y otra de
cortos — el nombre más largo de las cuatro tablas es `Zapatilla`, **nueve**
caracteres, así que la segunda tabla existiría para acortar **una** palabra y a
cambio dejaría dos listas que pueden separarse en silencio. **Generar las
listas con comprensiones**, más corto, pero produciría lo equivocado sin avisar
el día que cambiara el remapeo de EMNIST. Y **una guarda de contenido** además
de la de cardinalidad: descartada y **declarada en voz alta** — un control
negativo del arnés cambia un nombre sin cambiar el largo y comprueba que la
guarda **NO** lo detecta, para que nadie se apoye en ella para lo que no hace.

#### D79 — la banda del rótulo entra en la geometría, cuatro campos por celda

`rot_x0`, `rot_y0`, `rot_x1`, `rot_y1` en `CeldaRejilla`, calculados en
`calcular_rejilla` y **en ningún otro sitio**. `celda_en_punto` **no cambia**:
la banda sigue devolviendo `None`, y los campos existen para dibujar, no para
acertar clics.

**Alternativas descartadas**: **derivar la banda en el punto de dibujo**, que
sería una **segunda fuente de geometría** — exactamente el modo de fallo que
**D71** eliminó para el clic. Y **añadir solo la altura** a `RejillaCeldas`, un
campo en vez de cuatro, descartada porque el rótulo de dos líneas usa el
rectángulo entero.

**Número que conviene no perder**: `rot_y1` vale **172, 172, 162 y 146** para 3,
4, 6 y 8 modelos, sobre una franja de 172. Es decir, **holgura CERO** en los dos
módulos de menos modelos: la banda termina justo en el borde de la franja. Ese
cero es el margen que se comería cualquier cambio futuro del reparto vertical.
Lo verifica V9, que **imprime las cuatro holguras** en vez de solo aprobar,
porque un veredicto binario diría «cabe» tanto con cero como con veintiséis.

#### D80 — el rótulo de dos líneas

Arriba, el **nombre de la clase predicha, completo y sin truncar** (RP06).
Abajo, la probabilidad redondeada a entero y la época del mapa, en la forma
`100% ép.30`. Tamaño de texto **13**. Tres casos: si aún no ha llegado ningún
paquete, `esperando`; si llegó y el mapa falló, `sin mapa` con su época; si
llegó bien, nombre y cifras. Los dos primeros en `COLOR_ATENUADO`, porque **no
son datos, son ausencias**. Qué dice el rótulo y dónde va lo deciden **dos
funciones puras** de `visual.py`; `ui.py` extrae, llama y dibuja.

**La medición que sostiene todo esto** se hizo en la PCU con un andamio
temporal que se retiró y **nunca se confirmó en git**, sobre la fuente
incrustada de Dear PyGui 2.3.1: la fuente es de **ancho fijo, 7 píxeles por
carácter** —las cinco cadenas medidas cuadran al píxel con 7×n—, el **alto de
línea es 13**, los **saltos de línea se respetan** (el alto se duplica y el
ancho no), y los acentos, el punto medio y el `×` cuentan como **un** carácter.
Los tres números **solo valen a tamaño 13**.

Para rehacer la medición: con la ventana abierta y después del primer
fotograma, `dpg.get_text_size` sobre las cadenas de interés; el ancho fijo se
confirma comparando una cadena de cinco emes con una de cinco íes, que deben
medir lo mismo; y el alto de línea, con una cadena de una línea frente a la
misma con un salto en medio. `get_text_size` mide con la fuente vinculada y
**no acepta el tamaño de `draw_text`**, que es un parámetro aparte: por eso los
tres números solo valen a tamaño 13, y por eso el rótulo se dibuja a 13 y no a
otro tamaño.

**El presupuesto, con esos números**: con ocho modelos la celda mide 86 px, o
sea **12 caracteres**. `Zapatilla` son 63. El peor caso de la segunda línea es
`100% ép.1000` —el deslizador de épocas llega a **1000**, no a 30— con **84 px:
DOS píxeles de holgura**. Ese es el primer sitio donde mirar si alguien toca la
fuente, el tamaño del texto, el formato del rótulo o `FRACCION_FRANJA_ENJAMBRE`.

**Alternativas descartadas**: **tres líneas**, conservando la etiqueta del
modelo que §7.2 pedía — tres líneas ocupan 39 px y la banda son 34, y subir la
banda encoge las celdas de los módulos de 3 y 4 modelos, que son los que mandan
por alto. **Conservar el decimal** de la probabilidad que §7.2 pedía:
`94.2% ép.1000` son 98 px sobre una celda de 86. Y **un formato que cambie
según cuántos modelos haya**, descartado porque nadie lo recuerda al leer una
captura de pantalla.

#### D81 — el redondeo del porcentaje, medio hacia arriba y explícito

`int(prob * 100 + 0.5)`, documentado como decisión y no como casualidad. El
caso que discrimina **no es 0.5** —que da 50 con cualquier redondeo— sino
**0.865**, que en coma flotante vale exactamente 86.5: medio hacia arriba da
**87** y el `round()` de Python da **86**, porque redondea al par. También
difieren 0.005, 0.125 y 0.945, así que no es un caso de borde raro. El arnés
imprime **lo que `round()` habría dado** en cada caso, para que la diferencia
esté a la vista.

**Alternativa descartada**: dejar el `round()` por defecto, que cambiaría
números en pantalla sin que nadie lo hubiera decidido.

#### D82 — la clave de repintado pasa a QUÍNTUPLE y gobierna textura y rótulo

`(token visual, época del mapa, índice de imagen activa, ¿ha llegado algo?,
¿el mapa es nulo?)`. Una sola clave para la textura y el rótulo, de modo que
**no pueden repintarse en fotogramas distintos**, que es lo que compra la
unificación.

**Ninguno de los cinco campos se deduce de los demás**, y los dos últimos
tampoco entre sí: hay **tres** estados de celda —no ha llegado nada, llegó y
falló, llegó bien— y el mapa es nulo en los **dos primeros**, así que hacen
falta dos booleanos para separarlos. Es el mismo razonamiento que ya estaba
escrito en el comentario de `grad_cam_recibido` en `enjambre.py` **desde antes
de este fallo**: ver **I24**.

**Alternativas descartadas**: la **cuádruple**, solo con la marca de recibido —
arregla el arranque pero es un **intercambio**, no una mejora: la clave propia
que el rótulo tuvo durante dos commits detectaba el paso de mapa a nulo dentro
de una misma época, y unificar en la cuádruple lo perdía. Con la quíntuple no
hay intercambio, y además **cierra ese mismo punto ciego para la textura**, que
lo tenía. Y **un único campo de tres valores calculado por una función
compartida con `visual.texto_rotulo`**, que ya distingue esos tres estados: más
elegante y ataría rótulo y clave a una sola definición, descartada porque una
clave de caché debe ser **tonta y local** — si dependiera de una función de
presentación, cualquier refactor del texto cambiaría en silencio cuándo se
repinta la celda.

**Una suposición, marcada como suposición**: la quíntuple no ve dos paquetes de
la misma época que trajeran mapas **distintos**. Hoy no puede pasar porque el
cálculo es determinista con el mismo estado guardado y la misma imagen — pero
eso es propiedad **del cálculo**, no de la clave, y dejará de valer sin que
nada avise el día que entre aleatoriedad en el camino visual.

**Lo que se midió, no se argumentó**: el invariante se comprueba contando
repintados de textura y de rótulo **emparejados** en ocho escenarios, con cero
en reposo durante sesenta fotogramas. El mutante que saca el rótulo del
condicional produce **480** repintados en esos mismos sesenta fotogramas: ese
número es la prueba de que el ahorro de **D73** sigue vivo y de que el arreglo
no se hizo repintando siempre.

#### D83 — la geometría de la barra de estado, seis campos por celda

`CeldaRejilla` pasa de 9 campos a 15 y `calcular_rejilla` de 6 parámetros a 8.
La barra **se superpone** al pie de la imagen en vez de reservar banda propia,
así que `alto_rotulo`, `alto_ocupado` y los campos `rot_*` no cambian y
`rot_y0` sigue siendo `y1`. Reservarle banda habría encogido el lado de celda
de 138 a 130 **solo** en los módulos de tres y cuatro modelos, donde manda el
término del alto, y no en los de seis y ocho: un encogimiento desigual altera
la comparación entre módulos, que es para lo que existe el enjambre.

Se anota aquí a posteriori: la decisión se tomó y se implementó en `66139e3`
pero nunca se registró.

#### D84 — la clave de repintado pasa a SÉXTUPLE

El sexto campo es `estado`, y es el que pinta la mitad izquierda de la barra.
Los campos (4) y (5) —si llegó el paquete y si el mapa es nulo— ya cubrían la
mitad derecha, pero **ninguno de los cinco cubría el estado del modelo**:
converger no mueve la época efectiva, ni la imagen del carrete, ni el token.
Sin este campo, un modelo que converge no repintaría su barra hasta que
cambiara otra cosa, y en reposo podría no cambiar nunca.

El estado lo escribe el hilo de entrenamiento y lo lee el bucle de dibujo. No
es un acceso nuevo: `app.py` ya lo leía desde el hilo principal en
`_imprimir_cabecera` y en `_motivo_terminacion`.

**Coste lateral, y no es menor**: los dos arneses que ejercitan
`ui.sincronizar_celdas` mueren con `KeyError` si su modelo falso no trae el
campo. Un campo nuevo en la clave obliga a revisar todos los dobles.

Implementada en `1360ad0`, junto con el dibujo de la barra.

#### D85 — el vocabulario de estado tiene sus colores en exclusiva

Cinco constantes significan algo —verde convergido, ámbar agotó las épocas,
rojo divergente, magenta el mapa falló, gris nada que reportar— y **ninguna
paleta de módulo puede repetir un color del vocabulario**. Los colores de §11
son de identidad y no significan nada más que "este es el modelo del kernel
5×5"; el mismo hexadecimal en los dos papeles enseña algo falso, porque un
alumno que aprendió "verde igual convergido" lo ve en el borde de un modelo que
no ha convergido. Y los dos papeles llegan a tocarse: la barra tapa el tramo
inferior del borde de la celda.

Había **dos coincidencias exactas**, las dos del verde `#1D9E75`. Cedieron las
paletas y no el vocabulario, porque un color de identidad es arbitrario y uno
de estado no: Pooling "None (stride=2)" pasó a violeta `#7B5EA7` y Variantes
"V3 (Aug)" a orquídea `#A05195`.

Forma parte de la decisión **el criterio de cuándo dos colores son el mismo**:
se comparan las tres componentes de color y **no la opacidad**, porque la
opacidad no cambia lo que el alumno ve. Es la dirección estricta — falla en
todos los casos en que fallaría comparar cuatro, y además en los que solo
difieren en opacidad.

La regla es de **coincidencia exacta**, que es lo único comprobable por
máquina, y la comprueba `experimentos/verificar_43c_paleta.py`. La **cercanía
perceptual no queda garantizada** y se juzga en pantalla: las dos parejas más
estrechas del reparto están anotadas en `config.py` con su diferencia de color,
y son cifras que caducan si alguno de esos colores cambia, sin que nada avise.

Implementada en `79c4ada`.

#### D86 — SE DESCARTA la marca de la época cero (responde a RP04)

**D67** decidió marcar la época cero con una tabla de color distinta. Se
descarta, y con ello **RP04 queda respondida por esta decisión y no por D67**.

**Motivo**: D67 se diseñó cuando no había rótulo bajo la celda. El rótulo
muestra la probabilidad de la clase predicha, y en la época cero sale **pegada
al azar** —11 % y 12 % sobre diez clases, visto en pantalla—. Eso delata la
situación por una vía que el alumno puede **razonar**, en vez de por una
convención de color que hay que aprenderse.

**Lo que el rótulo NO cubre, y se acepta**: la probabilidad delata que el
modelo no clasifica, pero **no dice nada sobre el mapa de activación**. El mapa
de la época cero sigue saliendo con estructura aparente, porque la
normalización min-max estira a [0,1] también un mapa de amplitud bruta cien
veces menor. Ese resto se explica en clase. Queda anotado para que la decisión
se pueda revisar con conocimiento de lo que deja fuera.

#### D87 — SE DESCARTA el aviso emergente de normalización

Una celda del enjambre es una **primitiva de dibujo**, no un control: no admite
emergente propio ni manejador de ratón individual. Habría que resolver el
sobrevuelo con un manejador sobre la lista de dibujo entera y `celda_en_punto`,
como se hizo con el clic. Cuesta más de lo que informa.

---

### §4.4 — la galería del modelo seleccionado (D88–D93) ✅ CERRADA

El nivel inferior de Panel 1 muestra los mapas de características del modelo
seleccionado, repartidos en una pestaña por bloque convolucional —de una a
tres— con el mosaico de esa capa dentro, en `viridis`. Cuatro commits de
código: `34b6e70` el arnés de medición, `156d468` las constantes y las
funciones puras, `1ca134a` el cableado, `de43419` el acabado.

Queda **fuera y sin construir**: el sub-panel del autoencoder de §7.3 —imagen
original, reconstruida y diferencia—, porque el paquete visual no transporta
hoy la reconstrucción, y el control en pantalla de las tres políticas de
normalización, que necesita el armazón de controles. Ninguna de las dos es
deuda de esta subtarea: son subtareas propias.

#### D88 — una textura por CAPA, no una por filtro

Cada pestaña tiene una sola textura dinámica, del tamaño del mosaico completo,
y `visual.componer_mosaico` la rellena entera.

**Alternativa rechazada: una textura por filtro.** Con 128 filtros —el máximo
del proyecto, Filtros ×4 sobre SVHN— y tres capas serían hasta **384 texturas
creadas y destruidas en cada clic del enjambre**. Ese trabajo **falla en
silencio**: una etiqueta reutilizada o una textura huérfana no lanzan nada,
pintan una miniatura vieja donde debería haber una nueva, y el alumno compara
con un filtro que ya no existe. Con una textura por capa hay tres cosas que
gobernar y el fallo, si lo hay, **es visible**: la pestaña entera está mal, no
una casilla dentro de ella.

#### D89 — el lado de la miniatura se CALCULA al dibujar

`visual.elegir_lado_miniatura` prueba los candidatos de `config.LADOS_MINIATURA`
de mayor a menor y se queda con el **primero que quepa**. La política vive en el
orden de esa constante, no dentro de la función.

**Alternativa rechazada: una tabla fija de umbrales por número de filtros**
—«hasta 16 filtros, 48 px; hasta 64, 32 px»—. Codificaría el rectángulo medido
**un día concreto**, y ese rectángulo cambia por cuatro vías distintas: cuando
lleguen el carrete (§7.4) y el deslizador (§7.5) y se coman su reserva, cuando
se redimensione la ventana, y si alguna vez se corrige el margen interior del
panel. Una tabla fija seguiría dando 32 px donde ya cabrían 48 **y nadie se
enteraría**, porque un mosaico pequeño de más se ve correcto.

#### D90 — la normalización por defecto es POR CAPA

Un solo máximo sobre todos los mapas de la capa, y todo se divide por él. Sin
restar mínimo: los valores vienen de después de un ReLU y son no negativos por
construcción. Con máximo nulo no se divide y el mosaico sale oscuro, que es una
capa entera apagada y un estado real de la época cero, no un error.

**Alternativa rechazada: por mapa individual como valor de arranque.**
Normalizar cada miniatura por su propio máximo **estira un filtro muerto hasta
que parece activo**, y ése es precisamente el descubrimiento que el control de
las tres políticas tiene que provocar en el alumno. Si es lo que sale por
defecto, el alumno **no lo descubre**, porque es lo único que ha visto. Por
modelo tampoco: capas distintas tienen escalas distintas y la profunda apagaría
entera a la superficial.

⚠️ **La trampa que obliga a que la división sea explícita**: `visual.aplicar_lut`
recorta a [0,1] **en silencio**. Una normalización mal hecha no lanza nada —
satura los mapas fuertes y deja los flojos donde estaban—, y el resultado es
perfectamente plausible en pantalla.

#### D91 — el espacio del carrete y del deslizador se reserva DESDE AHORA

`config.RESERVA_CARRETE` (52 px, **provisional**: la §7.4 de la spec describe el
carrete pero no fija ningún tamaño de miniatura, así que no hay de dónde
derivarlo y responde por él §4.6; ⚠️ §4.6 cerró sin medirlo, ver las notas
diferidas) y `config.RESERVA_DESLIZADOR` (19 px,
**medido**) se descuentan del espacio libre aunque ninguna de las dos piezas
exista todavía.

**Alternativa rechazada: usar todo el rectángulo ahora y encoger después.** El
precedente es directo y del mismo proyecto: `visual.calcular_rejilla` descuenta
la banda del rótulo desde §4.3.b, **antes de que hubiera un solo rótulo**, y por
el mismo motivo — todo juicio visual hecho entre medias quedaría hecho **al
tamaño equivocado**, y esa clase de conclusión no se revisa: se hereda.

#### D92 — el color del hueco tiene que ser un color que el DATO NO PUEDA TOMAR

`config.COLOR_HUECO_GALERIA` pinta las separaciones entre miniaturas y las
casillas que sobran en la última fila. Pasa de `(48, 52, 58, 255)` a
`(205, 205, 205, 255)`, un gris con los tres canales iguales.

**Lo que estaba mal en el valor anterior**: un gris oscuro cae en la zona del
**suelo de viridis**, que es exactamente donde cae un filtro apagado bajo D90.
Hueco y filtro muerto se confundían, y son cosas distintas — uno dice que ahí no
hay filtro, el otro que lo hay y no responde.

**Lo que hace la regla demostrable y no una cuestión de gusto**: viridis es
saturada de punta a punta y no produce ningún gris neutro en ningún punto de su
recorrido. Medido sobre las 256 entradas de `visual.LUT_VIRIDIS`: **la entrada
menos cromática de todas separa sus canales extremos en 67 niveles sobre 255**,
y la media son **113**. Un gris de tres canales iguales tiene esa separación en
**0**, así que es inambiguo por construcción y con margen de sobra.

**Es la misma idea que D85**, la exclusividad del vocabulario de estado de la
barra por celda. Allí ninguna paleta de módulo puede repetir un color que
SIGNIFICA algo; aquí el hueco no puede tomar un color que el dato PRODUCE. En
los dos casos lo que se protege es que un mismo valor no tenga dos lecturas.
Comprobado que el gris no coincide con ninguno de los seis colores del
vocabulario, ninguno de los de las cinco paletas de módulo ni ninguno del tema;
el más cercano es `COLOR_BORDE`, a 12 de distancia euclídea en RGB, y esa
cercanía se acepta porque los dos son cromo de la interfaz y ninguno es dato.

**El techo de los lados, en el mismo commit.** `config.LADOS_MINIATURA` pasa de
`(48, 32, 24, 16)` a `(96, 80, 64, 48, 32, 24, 16)`. El 48 venía de la §7.3 de
la spec, escrita **antes de que nadie midiera** Panel 1. Con las medidas reales
el caso corriente del programa —16 filtros, la segunda capa de Kernel, Pooling y
Variantes— cabe a **80 px al arranque** y a **64 px en ventana mínima**, y se
estaba dibujando a 48 dejando más de 130 px de alto vacíos.

Dos consecuencias que son esperadas y no fallos, anotadas en el comentario de la
constante para que se lean antes de que alguien las "arregle": al redimensionar
la ventana las miniaturas cambian **de tamaño** y no solo de número de columnas
—antes no se notaba porque el techo de 48 se alcanzaba en los dos tamaños—, y a
80 px los mapas de la segunda capa se ven **muy a bloques**, porque son de 14×14
nativos y **D40** dice que esa diferencia de resolución se le declara al alumno
y no se corrige.

#### D93 — todas las pestañas de un modelo comparten el LADO de miniatura

El lado se calcula una sola vez, sobre la capa con **más filtros**, y las demás
capas resuelven sus columnas y filas con ese lado ya fijado.

**Motivo**: si el lado cambiara al pasar de una pestaña a otra, el alumno vería
crecer las miniaturas al cambiar de capa y **lo leería como una propiedad de la
red**, cuando es una propiedad del reparto de espacio. Calculado sobre la capa
más poblada, el lado cabe en todas por construcción.

**Coste aceptado, y es visible**: una capa de pocos filtros deja su pestaña
medio vacía. Con el módulo por defecto y el viewport de arranque, Conv1 ocupa
**80 px de alto de una zona de 182** y Conv2 ocupa **164**.

**Alternativa rechazada: un lado por capa**, que llenaría mejor cada pestaña a
cambio de esa lectura falsa.

**Esta decisión se tomó al implementar y no se declaró**: no tenía identificador
en ninguna parte del código y se le pone aquí. Es el caso que el aprendizaje
**A11** describe, visto desde el otro lado — allí sobraban identificadores en el
código y faltaban aquí; aquí faltaba en los dos sitios.

#### Medición de capacidad de Panel 1, y las formas reales de los mapas

**Va en `PROGRESO.md` y no en `TalleCNNspec.md` por lo que cada archivo manda**:
la spec es autoridad sobre **cómo se comporta el sistema**, y esto no es
comportamiento sino **evidencia con fecha** — números que salieron de un
instrumento concreto y que van a cambiar. Puestos en la spec, un lector futuro
los leería como contrato.

Medido con `experimentos/medir_44_espacio.py`, que **queda en el repositorio y
es re-ejecutable** precisamente porque estos números caducan: el rectángulo se
encoge en cuanto el carrete (§7.4) y el deslizador (§7.5) dejen de ser una
reserva y pasen a ocupar su sitio.

| Medida | Arranque 1280×800 | Mínimo 1100×720 |
|---|---|---|
| Panel 1 | 768×479 | 660×427 |
| Bloque de título de Panel 1 | 27 px | 27 px |
| Lista de dibujo del enjambre | 750×172 | 642×153 |
| Libre bajo la franja, antes de reservas | 280 px de alto | 247 px |
| **Rectángulo del mosaico**, ya descontadas las reservas y la barra de pestañas | **768×182** | **660×149** |

**El espacio libre NO depende del número de modelos.** Medido con tres modelos
(Kernel) y con ocho (Variantes): las cinco medidas salen **idénticas**. El
motivo está en el código y no en la casualidad — `ui._medir_franja` calcula el
alto de la franja como una **fracción del alto del panel** y el bloque de
geometría configura la lista de dibujo con ese alto; ninguno de los dos mira
cuántos modelos hay. El número de modelos solo mueve el **lado de la celda**
dentro de la franja.

**Dos altos de widget que no están en ninguna constante de Dear PyGui**: una
fila de `add_slider_int` **con etiqueta** mide **19 px**, y una `add_tab_bar`
con tres pestañas mide también **19 px**. El primero se pudo leer por dos vías
independientes que coincidieron; el segundo solo por una, porque Dear PyGui
2.3.1 **no expone `rect_size` en el estado de un `tab_bar`** (ni `rect_min` en
el de un `child_window`), y hubo que medirlo como avance vertical entre dos
marcas de 1 px.

**Formas reales de los mapas del modelo base** (Fashion-MNIST, Kernel 3×3, dos
bloques Conv): **Conv1, 8 filtros a 28×28; Conv2, 16 filtros a 14×14.**
**Confirma D34**: el punto de captura está **antes** del pooling, así que la
galería real es 28×28 y 14×14, no 14×14 y 7×7.

---

### §3.1 y §3.2 — armazón inerte de controles, primera tanda (D94–D100)

La barra global y la fila de módulos que la especificación pone en §3.1 y §3.2
**nunca se habían construido**: se saltaron al empezar la Etapa 1 y todo lo
demás se levantó encima. Esta subtarea las construye **inertes** — se dibujan y
se deshabilitan, sin un solo `callback`— para tener el instrumento completo a la
vista desde el principio, que es como se desarrolló TalleRNA.

**Dónde encaja en el plan**: construye lo que la especificación pone en §3.1 y
§3.2, que el plan situaba en la **Etapa 1**. Es, por tanto, una parte de la
Etapa 1 que se completa **fuera de orden**, después de toda la Etapa 4.

Dos commits de código: `8401663` la construcción, `0755fd6` el acabado.

**Queda fuera y es la segunda tanda**: los controles específicos de cada módulo
(§9.2), las miniaturas de los modelos dentro de Panel 3 (§9.1) y la casilla de
mostrar curvas de test. Se separan porque **esos sí cambian de forma al cambiar
de módulo**, y eso despierta el fallo mudo que D97 evita aquí por construcción.

#### D94 — un control que todavía no funciona se dibuja DESHABILITADO

Atenuado y sin `callback=`, con el Patrón 1 de `experimentos/05_controles.py`.

**Alternativa rechazada**: dibujarlo con aspecto normal y sin conectar. Un
control que se ve vivo **invita a pulsarlo y miente sobre lo que hace**, y el
coste no es estético: un alumno que pulsa y no ve reacción concluye que el
programa se ha colgado. Uno atenuado dice la verdad, que es "esto existirá y
todavía no".

#### D95 — la disciplina de sincronización del proyecto, sin empate

**Repintar por fotograma desde el estado, con caché de idempotencia** (D44).
Todo control que se conecte se escribe así.

**Alternativa rechazada: el callback que se autocorrige**, que es como funciona
`ui.cb_epocas_max_soltar` sobre `slider_epocas_max`. Dos motivos, y el primero
es dirimente: **un control inerte no tiene callback donde agarrarse**. Los
controles de la barra global y los cinco botones de módulo nacen sin
`callback=`, así que si la sincronización viviera ahí, no habría ninguna. El
segundo es que el estado es la única fuente de verdad —D31 y D44 lo fijaron
para la máquina de estados— y un control que se corrige a sí mismo tiene una
segunda.

`slider_epocas_max` **queda como excepción documentada**, no como la mitad de un
empate: funciona, y reescribirlo no entraba en esta tanda.

**✅ CIERRA UNA NOTA DIFERIDA DE §4.3**, la que registraba la asimetría de
sincronización dentro de Panel 3 y decía, con estas palabras, que *«quien añada
el cuarto widget no tendrá una regla que seguir»*. Ya la tiene, y es ésta.

#### D96 — los controles inertes reflejan el estado REAL

El desplegable marca `estados.app.dataset`, la semilla sale de
`orq.motor.semilla` y el resaltado va en `orq.motor.modulo_activo`.

**Alternativa rechazada**: marcar siempre el primero de la lista y escribir un
número de ejemplo. Es más simple y **miente desde el arranque**. Hoy
coincidirían por casualidad —`MODULO_DEFECTO` es `"kernel"` y kernel es el
primero, `DATASET_DEFECTO` es Fashion-MNIST y es el primero—, y esa coincidencia
es exactamente lo que haría invisible el error: dejaría de coincidir en cuanto
alguien cambiara una constante por defecto, y nadie lo notaría.

#### D97 — la barra y la fila de módulos se construyen UNA VEZ

No se destruyen ni se reconstruyen nunca, en toda la sesión.

**Alternativa rechazada**: rehacerlas al cambiar de módulo. **El motivo no es de
gusto, es un fallo MUDO que ya estaba registrado como nota diferida de §4.3**:
un widget reconstruido nace con su valor por defecto mientras la caché de
idempotencia de `ui.sincronizar_controles` sigue creyendo haber pintado el valor
anterior, así que el sincronizador **se salta la escritura** y la interfaz queda
desfasada sin error, sin excepción y sin nada que mirar. Construyendo una sola
vez, ese fallo **no puede ocurrir aquí**. Su contenido no depende del módulo, y
§3.1 lo dice: la barra *«persiste independientemente del módulo activo»*.

#### D98 — se define el tema deshabilitado del proyecto

`theme_component(..., enabled_state=False)` es el mecanismo que Dear PyGui
ofrece, y lo dice su documentación instalada: el parámetro `enabled` de
cualquier widget *«turns off functionality of widget and applies the disabled
theme»*. **Ese tema existe desde siempre y este proyecto nunca lo había
definido**, así que estaba vacío y un control apagado se dibujaba **idéntico** a
uno vivo — el botón del dado de la barra global y el botón "Reiniciar" de Panel
3 eran indistinguibles en pantalla.

**Alternativa rechazada**: atenuar a mano cada control al construirlo. El
aspecto de "apagado" dejaría de ser una propiedad del **estado** y pasaría a ser
una propiedad de **quién se acordó de pintarlo**: el control número doce que
alguien añada nacería con aspecto normal, y el fallo sería mudo.

**⚠️ POR QUÉ ESTO IMPORTA MÁS ALLÁ DEL ARMAZÓN, y es el hallazgo de la
subtarea.** La tabla de **§9.3** de la especificación dice qué control se
habilita en cada estado de la aplicación: Épocas máx. y Config. módulo van a `✗`
en RUNNING y en PAUSED, por ejemplo. **Esa tabla entera dependía de que
deshabilitar se viera.** Con el tema vacío, el día que los controles se
conectaran, un control deshabilitado por estar la aplicación entrenando habría
parecido pulsable, y el alumno habría pulsado y no habría pasado nada. El
armazón encontró un defecto que iba a golpear a los controles reales más
adelante, cuando costaría mucho más atribuirlo.

#### D99 — el módulo activo se distingue POR CONTRASTE, sin vocabulario nuevo

Los cinco botones están deshabilitados y reciben el tema de D98; el activo lleva
encima un tema propio que le devuelve el aspecto normal, y los otros cuatro se
quedan atenuados como cualquier control apagado del programa.

**Alternativa rechazada**: un tratamiento visual propio para el módulo activo.
Añadiría un significado nuevo para distinguir algo que **deja de existir en
cuanto los módulos se conecten** — ese día los cinco estarán habilitados y la
única lectura posible del resaltado será la buena.

**Coste aceptado a sabiendas**: hoy un botón normal entre cuatro atenuados
mezcla dos significados. Se puede leer como "éste es el módulo que corre", que
es lo que se busca, y también como "éste sí se puede pulsar", que **hoy es
falso**.

**⚠️ ESTA DECISIÓN NO HA SURTIDO EFECTO EN PANTALLA.** Ver **I29**.

#### D100 — fuera el deslizador de reparto; en su lugar, los tamaños reales

`config.SPLIT_TRAIN_MIN`, `_MAX`, `_PASO` y `_DEFECTO` **se quedan en el archivo
sin uso**, y el deslizador que las consumía se retira. En su lugar,
`ui._sincronizar_reparto` escribe un texto con los tamaños de los dos conjuntos
cargados y el porcentaje que sale de ellos: `10000 train · 10000 test (50 %)`.

**El motivo no es que el deslizador estuviera apagado, es que AFIRMABA ALGO
FALSO**, y va entero porque es lo que impide que alguien lo restaure.
`N_TRAIN_DEFECTO` recorta el entrenamiento a 10000 y `N_TEST_DEFECTO` es `None`
porque **el conjunto de prueba no se recorta nunca** —decisión firme, escrita
así en `config.py`—. Con eso, el reparto real, **medido sobre los conjuntos que
torchvision descarga y no estimado**:

| Conjunto | Bruto | Efectivo | % train |
|---|---|---|---|
| Fashion-MNIST | 60000 / 10000 | 10000 / 10000 | **50,0 %** |
| MNIST | 60000 / 10000 | 10000 / 10000 | **50,0 %** |
| EMNIST-Letters | 124800 / 20800 | 10000 / 20800 | **32,5 %** |
| SVHN | 73257 / 26032 | 10000 / 26032 | **27,8 %** |

El rango del deslizador iba de **70 a 90**: **ninguno de los cuatro cabe
dentro**. No es que 80 fuera un mal valor por defecto — es que **la verdad no
era representable en ese control**. Un armazón puede estar apagado; no puede
afirmar algo falso.

**Alternativa rechazada**: ensanchar el rango hasta que los cuatro valores
cupieran. Seguiría sugiriendo que ese número se puede mover, y hoy no se puede.

**Las constantes se quedan porque la decisión sigue ABIERTA, no descartada**: lo
que no se ha decidido es **qué significa mover ese reparto** —rehacer la
división de los conjuntos, o mover el recorte de `N_TRAIN_DEFECTO`—. Borrarlas
obligaría a volver a buscar en la especificación de dónde salían 70, 90 y 5.

**Es el primer consumidor real de D95**, y no podía ser de otra forma: cuando
`ui.construir_barra_global` corre, los conjuntos **no están cargados**, porque
`main.py` llama a `app.arrancar()` después de `ui.construir_ventana_raiz()` y es
`arrancar()` quien llama a `cargar_dataset()`. El texto nace vacío y aparece en
el primer fotograma posterior a la carga.

#### Lo que el armazón NO pudo hacer, y el precio que deja

**Los cinco módulos son BOTONES y no una barra de pestañas**, por la limitación
de Dear PyGui que registra **I30**. El precio, que conviene tener escrito:
conectarlos **no será añadir un `callback`**. Habrá que decidir si se quedan
como botones —que ya se ven y ya funcionan— o si se migran al widget de
pestañas, y esa migración toca el reparto vertical, porque `config.ALTO_MODULOS`
está medido contra una fila de botones.

---

### Armazón de controles, segunda tanda: controles por módulo y recorte por hardware (D101–D105, I31)

Dos commits de código. `6d19e86` construye en Panel 3 los controles específicos
de cada módulo (§9.2), inertes como los de la primera tanda (D94). `e561252` hace
que la barra global y esas casillas reflejen el recorte de modelos que impone el
hardware.

**Queda fuera y sigue pendiente de esta tanda**: las miniaturas de los modelos
dentro de Panel 3 (§9.1) y la casilla de mostrar curvas de test.

> ⚠️ **Actualizado.** La casilla se hizo en `35b4ce9` (D107) y las miniaturas se
> aplazaron (D106): ver la entrada de §9.1, después de D105.

#### D101 — los cinco juegos de controles se construyen a la vez y no se destruyen

Al arrancar se construyen los juegos de los cinco módulos y se muestra solo el
del activo, ocultando los otros cuatro. Ninguno se destruye ni se reconstruye
nunca. El motivo es el fallo mudo de la nota diferida de §4.3, el mismo de D97:
un widget reconstruido nace con su valor por defecto mientras la caché de
idempotencia cree haber pintado el anterior, y la interfaz queda desfasada sin
error.

**Alternativa rechazada**: crear solo el juego del módulo activo y rehacerlo al
cambiar de módulo. Es lo natural, y hará falta el día que los módulos se
conecten; ese coste se paga entonces, cuando haya algo que perder.

Ocultar no se dio por supuesto (I27): se comprobó midiendo en pantalla dónde
queda el bloque visible.

#### D102 — el recuento comparte la primera fila, y fuera el espaciador tras las épocas

Medido en la ventana mínima (1100×720): Panel 3 tiene 223 px de alto, y el
bloque de Profundidad —seis casillas más el recuento en fila propia— medía 133 px
y se salía por 5 px, sin barra de desplazamiento que lo delatara. El recuento
pasa a la primera fila y se quita el espaciador de 16 px que cerraba el bloque de
épocas.

**Excepción**: Variantes lleva el recuento en fila propia, porque le falta ancho
y no alto: la fila de AE y el recuento suman 702 px, y Panel 3 tiene 660.

**Alternativas rechazadas**: quitar solo el espaciador (11 px de holgura, que
cualquier retoque de fuente desborda en silencio), dar barra de desplazamiento a
Panel 3, y poner las casillas en dos columnas, que no cabe a lo ancho con la
notación que §9.2 pide a la derecha de cada una.

#### D103 — la barra global termina con el dispositivo y su recorte

`… · Adam · GPU (cap: 8)` o `CPU (cap: 4)`, que es lo que pide §3.1 y nunca se
había construido. El recorte —`config.max_modelos_enjambre()`, 4 en CPU y 8 en
GPU— cambia cuántos modelos construyen Profundidad y Variantes, y sin este
segmento nada en pantalla decía con qué máquina se corre. Es un fallo que no se
ve en las dos máquinas del proyecto, las dos con GPU, y que sale en clase en la
máquina de otro.

La etiqueta sale de `config.ETIQUETAS_DISPOSITIVO`, que traduce los nombres de
torch; no se reutiliza `DISPOSITIVOS_DISPONIBLES`, que es la lista de un selector
futuro y dice "CUDA (auto)". El texto se escribe una vez al construir la barra y
no entra en `sincronizar_controles()`, porque el dispositivo no cambia durante la
sesión.

#### D104 — las casillas por módulo nacen marcadas según el recorte — ⚠️ ENMENDADA POR D158 Y D159

Antes todo nacía marcado desde las tablas de §9.2, y eso solo coincidía con lo
que se entrena en GPU. `ui._filas_modulo` recibe el recorte de
`estados.app.max_modelos` y devuelve cuántas casillas nacen marcadas.

- **Profundidad**: las primeras min(recorte, 6), y el recuento dice eso. En CPU
  quedan marcadas A0 a A3.
- **Variantes**: las tres palancas siguen marcadas —AE, BN y Aug existen igual en
  CPU— y lo que cambia es el recuento: `4 modelos activos (de 8 posibles) · en
  CPU solo se entrenan V0-V3`. La nota se compone con el recorte y no con un
  cuatro escrito a mano, porque la Etapa 6 contempla bajarlo a 2. Lleva el guion
  ASCII porque una raya corta saldría como `?` (I17).
- **Kernel, Filtros y Pooling no cambian**: `enjambre.py` no les aplica el
  recorte.

⚠️ Es una copia de la regla de recorte de `enjambre.py`, igual que las tablas de
§9.2 son copias de sus variantes, y nada comprueba que coincidan.

⚠️ **Esa copia ya no existe** (D159): `ui._filas_modulo` ni recibe el recorte ni
decide qué nace marcado. Las casillas nacen con `motor.seleccion_modulo` (D158),
cuyo valor de partida lo da `enjambre.seleccion_defecto` —lo de aquí arriba,
pero en el archivo donde vive la regla—, y el recuento se cuenta sobre los
modelos construidos (D162). Lo que sigue copiado en `config.py` son las tablas
de §9.2, y eso lo vigila ahora la guarda de longitudes de
`construir_controles_modulo`.

#### D105 — el logo se oculta cuando no cabe

En vez de dibujarse cortado. El nombre de la herramienta sigue en el título de la
ventana, así que ocultarlo no quita información. La decisión vive en
`ui._ajustar_spacer_barra`, la única función que calcula ese espacio, y el
cálculo **sigue restando el ancho del logo aunque esté oculto**: si solo lo
restara con el logo visible, ocultarlo haría que cupiera, volvería a mostrarse,
dejaría de caber, y la barra parpadearía sin parar. Nace de **I31**.

**Alternativa rechazada**: subir `ANCHO_MIN`. Deja obsoletas todas las
mediciones que la documentación tomó "en ventana mínima": el lado de miniatura de
64 px, el ancho de la rejilla, la tabla de §4.4.

**Procedencia de la evidencia.** Claude Code comprobó por captura, a 1100×720 y
con y sin `CUDA_VISIBLE_DEVICES=""`, que el logo no está y el texto de la barra
se lee entero. **La observación del logo al estrechar y ensanchar la ventana la
hizo Miguel a mano**, porque arrastrar el borde no está al alcance de Claude
Code. **La corrida al tamaño de arranque, 1280 de ancho, quedó sin hacer**: la
ventana se abrió a 1100. No es deuda grave, porque a 1280 hay más sitio y no
menos. El ancho al que el logo desaparece no se registra como número: se oculta
cuando el sitio que queda no le alcanza.

> ⚠️ **Ya no es deuda**: la comprobación del logo a 1280 de ancho se hizo
> después.

### §9.1 — casilla de curvas de test y miniaturas de Panel 3 aplazadas (D106, D107)

Un commit de código, `35b4ce9`. Cierra la segunda tanda del armazón de
controles.

#### D106 — las miniaturas de modelo de Panel 3 se aplazan

Hasta que la accuracy llegue a la interfaz. Sin ella, cada miniatura solo
enseñaría una etiqueta y un color, y la rejilla del enjambre de Panel 1 ya da las
dos cosas por modelo: hoy duplicarían información. Entran junto con la accuracy
y con la estimación de tiempo restante que §5.3 también le debe a Panel 3, y ese
día habrá que decidir qué cabe en la ventana mínima.

**La medida que lo motivó**: en 1100×720 con el módulo Profundidad quedan **29 px
libres** al pie de Panel 3. Es una medida, tomada sobre la captura de la ventana
buscando las filas de píxeles que no son del color de fondo del panel. Lo
aplazado —la casilla en fila propia, un separador y una fila de miniaturas—
pedía unos 40 px, y **esa** cifra sí es una estimación, hecha con la separación
de 19 px entre filas de casillas.

#### D107 — la casilla de curvas de test va en la fila del deslizador de épocas

A la derecha del deslizador de épocas máximas, y no debajo como la dibuja §9.1:
una fila propia gastaría unos 19 px de alto que Panel 3 no tiene (D106). Nace
inerte como la primera tanda (D94) —deshabilitada y sin `callback`, porque Panel
2 no dibuja ninguna curva— y **desmarcada** aunque §9.1 la dibuje marcada, porque
marcada afirmaría algo que la pantalla desmiente (D96). Hay precedente de
desviación del esquema: la zona de notificaciones que §9.1 pone en Panel 3 vive
en Panel 4.

### §4.6, paso 1 — el índice del carrete entra en la clave de la petición visual (D108)

Un commit de código, `4906d28`. Es el paso previo, y silencioso, al dibujo del
carrete.

#### D108 — la clave de la petición visual gana un cuarto campo, `imagen_idx`

`visualizador.ClaveVisual` pasa de tres campos a cuatro: token, época, modelo
seleccionado e **índice del carrete**, con el mismo nombre que ya usaba
`PeticionVisual`. Lo propagan los dos sitios de `app.py` que construyen la clave,
`solicitar_visual` y `sincronizar_peticion_visual`.

**Por qué**: es el argumento de D75 aplicado a la imagen. Sin el campo, cambiar
de imagen no mueve la clave y no se publica petición; y como el fondo de cada
celda y la clave de repintado de `ui.py` sí siguen al índice, las celdas
pintarían la imagen nueva con el mapa de activación de la anterior encima,
indefinidamente.

**El precio, en dos casos que no fallan igual.** El campo **no tiene valor por
defecto**, a propósito: **olvidarlo** en un sitio de construcción lanza
`TypeError` en la primera llamada. Lo que **sigue siendo silencioso** es que los
dos sitios lo lean de **fuentes distintas o en momentos distintos del
fotograma**: las dos claves no coinciden nunca, ningún paquete se aplica y las
celdas se congelan sin error, sin excepción y sin nada en consola. Un valor por
defecto convertiría el primer caso en el segundo.

**Evidencia**: `experimentos/verificar_clave_carrete.py` recorre el canal real
sin ventana —motor arrancado, hilo visual vivo—, mueve el índice y comprueba que
el mapa de una celda cambia y que el contador de paquetes superados no crece. Con
su **mutante**, una clave que ignora el campo, la comprobación del mapa **falla**
con el contador en cero: el paquete no se pidió, no se descartó. Eso es lo que
demuestra que el campo discrimina. `verificar_43b_clave.py` se ajustó en su única
construcción de la clave.

### §4.6 — el carrete de clases (D109–D112) ✅ CERRADA

Un commit de código, `f897221`. Franja al pie de Panel 1 con una imagen por clase
y borde blanco en la activa; al pulsar una, el enjambre entero recalcula sus
mapas para esa imagen sin tocar el entrenamiento.

#### D109 — el orden de Panel 1 lo fija un contenedor creado al arrancar

Panel 1 apila sus hijos en el orden en que se crean, y la lista de dibujo del
enjambre y la zona de la galería se crean más tarde, en el bucle de dibujo —la
galería, cada vez que cambia el número de capas—. El contenedor del carrete se
crea **vacío** en `ui.construir_ventana_raiz`, y esos dos montajes dinámicos se
crean **delante de él** con el argumento `before` de Dear PyGui. Desde §4.5
apuntan al contenedor del deslizador (D117).

**Límite, no ejercitado**: si la lista de dibujo del enjambre se recreara con la
galería ya montada, `before` la dejaría **debajo** de la galería. Hoy no ocurre,
porque la lista solo se recrea al cambiar la firma del enjambre y ningún control
cambia de módulo ni de conjunto de datos. Se cobra junto con I26.

#### D110 — poblado único con texturas estáticas, y una sola función que desnormaliza

Las imágenes del carrete no existen cuando se construye la interfaz: `main.py`
llama a `app.arrancar()` después, y es arrancar quien las genera —el mismo hueco
que D100—. Por eso el contenido se puebla **una vez**, en el primer fotograma en
que el carrete existe (`ui._poblar_carrete`): una **textura estática por clase**,
creada una vez y **nunca destruida**, y un `draw_image` por clase en una sola
lista de dibujo. Nada se borra ni se recrea con el mismo identificador, así que
I26 no entra. El RGBA sale de `visual.rgba_celda` con el mapa a `None`, que
compone contra ceros y da la imagen exacta, con uno o con tres canales.

El fondo sale de `app.fondo_imagen_carrete(idx)`, **sin caché**, y
`app.fondo_carrete` **delega en ella** conservando su caché de un espacio: la
desnormalización queda escrita en un solo sitio. Pasar las N imágenes por
`fondo_carrete` habría dejado su caché cargada con la última.

Las clases sin imagen (D52) conservan su hueco —la posición sigue siendo el
índice de clase—, no se dibujan, y **su clic se ignora en `ui.py`**: con el
índice activo en una clase vacía, `fondo_carrete` devuelve `None` y la rejilla
dejaría de pintarse, congelada en la imagen anterior con un solo aviso en consola.

**⚠️ ESTE LÍMITE YA ESTÁ EJERCITADO, y esta entrada decía que no.** Decía que el
carrete de **veintiséis** clases de EMNIST-Letters no se había visto nunca,
porque ningún control cambiaba de conjunto de datos. Desde D178 el desplegable
funciona y el carrete se ha visto: las 26 miniaturas encogen y caben en una fila,
también con la ventana en su tamaño mínimo, y por eso **D182** lo deja sin
scroll. **El poblado único tampoco sobrevive**: D179 lo convierte en un poblado
por conjunto de datos, así que I26 sí entra aquí y los alias se liberan después
del borrado. Lo que sigue sin dispararse es la guarda del lado de
`calcular_rejilla` y su `except` (D112).

#### D111 — la vía de selección no toca estados, token ni hilos

`app.seleccionar_imagen_carrete(idx)`, con guarda de rango con `RuntimeError`, en
el estilo de `seleccionar_modelo`. **No toca la máquina de estados, no incrementa
el token de vigencia visual y no para ningún hilo**: cambiar de imagen no
invalida ningún enjambre. El recálculo sale solo, porque el índice está en la
clave (D108). Funciona en cualquier estado, RUNNING incluido.

#### D112 — alto de barra de un píxel para sortear la guarda de `calcular_rejilla`

La geometría del carrete reutiliza `visual.calcular_rejilla` y
`visual.celda_en_punto`, sin aritmética paralela (D71). Pero `calcular_rejilla`
exige `1 <= alto_barra < lado`, y el carrete no tiene barra. Se pasa
`alto_barra=1`: un **valor falso** e **inocuo**, porque la barra no entra en la
aritmética del lado —el alto ocupado es lado más alto de rótulo, sin barra, porque
la barra se pinta superpuesta— y los campos de barra del resultado no los lee
nadie. Como la guarda se mide contra el lado, con muchas clases y la ventana
estrecha puede lanzar: la llamada va dentro del mismo `except RuntimeError` que
protege la de la rejilla del enjambre.

#### Lo observado

En pantalla, Miguel confirmó en bloque las seis observaciones de la verificación:
la franja queda debajo de la galería, el clic cambia las celdas y mueve el borde,
el hueco entre miniaturas no hace nada, funciona entrenando y aguanta la ventana
mínima.

**Corrida posterior a `f897221`**, leída de consola: una pausa que descartó
correctamente la época 8 a medias (D30) y su reanudación, dos modelos
convergidos en la época 17 y uno en la 20, paso a CONVERGED, y los tres
contadores del canal visual en **cero**. Matiz: cero paquetes superados significa
que el hilo visual llegó siempre a tiempo; **no es lo que demuestra D108**, que
lo demostraron el arnés con su mutante y el cambio visible al pulsar una clase.

### §4.5 — el deslizador temporal (D113–D117) ✅ CERRADA

Un commit de código, `3640dea`. Franja entre la galería y el carrete con un
deslizador de época y un rótulo "época e / máx". En PAUSED y CONVERGED se
rebobina **el enjambre entero** (D23); en RUNNING el marcador sigue a la época
actual. No se guarda nada nuevo: los snapshots por época ya existían (D22).

#### D113 — en RUNNING el valor se reescribe, comparando contra el widget

Deshabilitar no bloquea la interacción (**I27**): un deslizador apagado se
arrastra igual. Por eso no se deshabilita: mientras el estado es RUNNING,
`ui._sincronizar_deslizador` reescribe el valor con la época actual en cada
fotograma, y el callback no hace nada. El tirón al intentar arrastrarlo es
esperado.

**La excepción a la caché de D95, que es donde esto se rompía sin avisar**: en
RUNNING se compara contra el valor **leído del widget** (`dpg.get_value`), no
contra el último escrito. Con la caché de siempre, el alumno arrastra, el widget
cambia, el recuerdo sigue diciendo lo mismo, no se reescribe y el marcador se
queda donde lo soltó. Fuera de RUNNING sí hay caché, sobre el valor del motor,
para no pelear con la mano del alumno mientras arrastra.

#### D114 — la época inspeccionada, fuente única de la petición

`motor.epoca_inspeccionada` vive en el motor de `app.py`, junto a la imagen activa
y el modelo seleccionado, porque es una preferencia de visualización; la época de
`estados.app` sigue siendo la del entrenamiento. Las **tres** lecturas pasan
juntas a ella: la de `solicitar_visual` y las dos que construyen el campo de
época de la clave. Sin ramas: un solo camino para la época en vivo y para la
rebobinada. Leerla de fuentes distintas en los dos sitios de la clave sería el
caso mudo del precio de D108. Vuelve a **cero** en `regenerar_enjambre`, junto al
modelo seleccionado. `app.fijar_epoca_inspeccionada` la fija con guarda de rango,
y nada de este bloque toca la máquina de estados, el token ni los hilos:
rebobinar no invalida ningún enjambre.

#### D115 — en RUNNING la inspeccionada es la actual, con dos llamadas

`app._seguir_epoca_actual` la iguala a la época global si el estado es RUNNING.
Se llama desde **dos sitios, y ninguno sobra**:

- en `procesar_eventos`, justo después de escribir la época global: cubre el
  **avance**. Sin ella, el marcador se queda una época por detrás al terminar o al
  pausar, porque `epoca_fin` y `terminado` se drenan en la misma pasada y el
  estado ya no es RUNNING cuando corre la otra llamada;
- como primera instrucción de `sincronizar_peticion_visual`: cubre el paso de
  **PAUSED a RUNNING**, que llega sin evento. No va en `main.py` para no reescribir
  la justificación del orden del fotograma (D56).

Con las dos, reanudar después de rebobinar devuelve el marcador al extremo por
construcción.

#### D116 — el máximo del rango

`app.maximo_epoca_inspeccionable`: para cada modelo, su `epoca_final` si terminó o
la época global si sigue activo; y de todo, la mayor. Las dos ramas están en la
misma escala por el invariante `epoca == len(historial)` que declara
`_bucle_entrenamiento`, y `epoca_final` se escribe como la longitud del historial.
Un modelo que terminó antes no tiene snapshot de la época máxima, y no hace falta
nada: `solicitar_visual` ya toma el mayor snapshot menor o igual (D48).

#### D117 — el orden de Panel 1 y el control siempre presente

El contenedor del deslizador se crea al arrancar justo antes que el del carrete,
y los dos `before` de D109 se reapuntan a él: enjambre, galería, deslizador,
carrete. El deslizador está **presente también en IDLE**, con rango de cero a
cero, y no aparece ni desaparece según el estado, así que el reparto vertical de
Panel 1 no cambia. Es una desviación de §7.5, que lo ocultaba en IDLE.

#### Lo observado

Miguel respondió a las nueve observaciones una por una en un mensaje y corrigió
después la tercera: todas valen. Entre ellas, que **un deslizador con el mínimo
igual al máximo queda clavado** y no hace nada raro —en IDLE, "época 0 / 0"—,
que era lo único que no se podía saber sin mirar.

La sesión de pantalla dio **12 paquetes superados**, frente a cero en la de §4.6.
**Explicación que encaja, no comprobada**: arrastrar el deslizador mueve la clave
muchas veces seguidas, y cada paquete en vuelo cuando la clave vuelve a moverse
llega caducado. En la sesión anterior, sin rebobinado, el contador quedó en cero.

**✅ CERRADO en el Milestone 4, por observación de Miguel en pantalla**: los 140
px reservados al rótulo (`config.ANCHO_ROTULO_EPOCA`) dejan de ser provisionales
—el rótulo tiene el sitio que necesita— y el control a todo el ancho se acepta
como está.

### Milestone 4 — Panel 1 verificado ✅ CERRADO

Cierra la Etapa 4. **Siete criterios aceptados**, seis por pantalla y el de D20
por consola; dos quedan sin marcar por falta de camino, no por fallo.

**Observaciones de PANTALLA, hechas por Miguel**, las ocho en un solo mensaje,
una por punto: recién arrancado y sin entrenar hay tres celdas y cada una
muestra su mapa de activación sobre la imagen del carrete; entrenando, los mapas
cambian de una época a otra y la ventana responde sin congelarse; al pulsar una
celda el nivel inferior muestra los mapas de características de ese modelo; al
pulsar una imagen del carrete todas las celdas actualizan su mapa y el
entrenamiento sigue sin reiniciarse; con el enjambre pausado y el deslizador en
la época 2 el mapa es distinto y cada época se muestra; la ventana se cierra sin
colgarse y sin error; el rótulo de la época tiene el sitio que necesita; y el
deslizador a todo el ancho se deja como está.

**La corrida de esa tanda, por CONSOLA (Claude Code)**: 18 líneas y cero
errores. Tres épocas, una pausa que descartó correctamente la época 4 a medias
en el modelo 0 (D30) y paró el hilo en 56 ms, y cierre limpio con los dos hilos
muertos y los tres contadores del canal visual en cero.

⚠️ **QUE NO SE DESCARTARA NINGÚN PAQUETE NO CONTRADICE QUE EL DESLIZADOR SE
MOVIERA**, y conviene dejarlo escrito para que nadie lo lea al revés. En una
corrida de tres épocas, ir de la época actual a la dos es un salto corto: si el
hilo devuelve el paquete antes de que la clave vuelva a moverse, no queda
ninguno caducado. Los 12 paquetes superados de la sesión de §4.5 salieron de
arrastrar a lo largo de un rango mucho más ancho.

#### El criterio D20, verificado por consola

`experimentos/verificar_d20_bn_hilo_visual.py`, en `5defb1a`. Entrena **dos
veces** el mismo modelo con normalización por lotes —la variante V2 del módulo
Variantes, misma semilla, mismos datos, dos épocas—, una **sin** hilo visual y
otra **con** un hilo pidiendo paquetes sin descanso, y compara `running_mean` y
`running_var` de todas sus capas de normalización.

- **Corrida limpia**: 2491 cálculos visuales completados durante el
  entrenamiento y diferencia máxima **0.000e+00** sobre valores de escala 1.067.
- **Control negativo**, con la pasada hecha sobre la **instancia viva**:
  diferencia máxima **1.026e-01** sobre esa misma escala, es decir del orden de
  los propios valores y no del último bit. El arnés **no afirma** si nace de la
  pasada contaminante o de que la red viva pasara por modo evaluación; lo que
  demuestra es que la comparación detecta que alguien la tocó.

**Por qué cuenta los cálculos completados**, y falla si fueron cero: sin ese
número, "idénticas" podría significar que el hilo no llegó a solaparse ni una
vez.

**Por qué fija UN SOLO hilo de cálculo y corre en CPU**: con dos hilos de Python
compitiendo por el grupo de hilos de PyTorch, el reparto de las sumas dentro de
una operación puede mover el último bit, y eso se leería como contaminación; y
en CUDA los algoritmos de cuDNN no son deterministas salvo que se pidan
explícitamente, así que comparar dos corridas no significaría nada. Los
cargadores se reconstruyen en cada corrida porque el generador del barajado
avanza con la primera.

#### Nota anexa a D20 — la mitad SILENCIOSA del riesgo vive en la galería

El control negativo reventó el hilo a las pocas pasadas con un error de
autograd: el entrenamiento mete una pasada por medio y el tensor capturado deja
de estar en el grafo. Pero eso ocurre por el camino del **Grad-CAM**, que
construye grafo. La **extracción de mapas de características no lo construye**
—corre bajo `torch.no_grad()`—, así que por ESE camino no reventaría nada y la
contaminación sería **muda**. De las dos mitades del riesgo que D20 cubre, la
ruidosa está en la rejilla y la silenciosa en la galería.

#### Las dos casillas que se quedan sin marcar

El sub-panel del autoencoder y las dimensiones del espacio latente dependen de
modelos con autoencoder activo, que solo genera el módulo Variantes, y a ese
módulo no se puede llegar porque los botones siguen inertes. Además el sub-panel
está declarado desde §4.4 como **subtarea propia y no como deuda**, porque el
paquete visual no transporta la reconstrucción. Quedan para cuando se conecten
los módulos; no son un fallo del Milestone.

⚠️ **Actualizado en `6589574`: EL CAMINO YA EXISTE, Y LAS DOS CASILLAS SIGUEN SIN
MARCAR.** Con los botones de módulo conectados (D122) se llega a Variantes, pero
el sub-panel del autoencoder **no existe**: sigue siendo subtarea propia, porque
el paquete visual no transporta la reconstrucción. Lo que se levantó es el
bloqueo, no el trabajo.

### Etapa 5, primera subtarea — los cinco botones de módulo (D118–D124) ✅ CERRADA

Tres commits de código: `9fac003` (D118, D119), `9148f16` (D120, D121) y
`6589574` (D122, D123, D124). Pulsar un módulo cambia el enjambre.

#### D118 — los callbacks corren en el hilo del bucle de dibujo

`dpg.configure_app(manual_callback_management=True)` tras `create_context()`, y
`dpg.run_callbacks(dpg.get_callback_queue())` como **primera** llamada del bucle
de `main.py`. Dear PyGui ejecutaba los callbacks en un hilo propio, así que todo
lo que un callback escribe en el motor corría a la vez que el bucle lo recorría
para dibujarlo. La carrera estaba en el código, **sin fallo observado**, y su
caso peor era `cb_boton_reiniciar`, que regenera el enjambre entero; conectar
los módulos la habría agravado, porque cambiar de módulo sustituye la lista de
modelos por otra de longitud distinta. Va la primera del fotograma porque los
callbacks mueven estado, y así el mismo fotograma pinta su efecto.

**Precio aceptado**: un callback lento deja de ser concurrente con el dibujo y
lo congela mientras corre. El caso real es Detener, que espera al hilo de
entrenamiento hasta `TIMEOUT_JOIN_HILO_S`.

#### D119 — el cierre se llama después del bucle, no desde el callback de salida

`app.cerrar()` deja de registrarse con `dpg.set_exit_callback()` y se llama
después del `while`, antes de `destroy_context()`. Es consecuencia directa de
D118: el callback de salida se encola como cualquier otro, y la cola solo se
vacía dentro del bucle, que al cerrar la ventana ya se ha roto. Nadie lo sacaba y
`app.cerrar()` no corría. El fallo no se veía porque los dos hilos son daemon y
el proceso terminaba igual; lo que se perdía era el cierre ordenado de los dos
hilos (§13.6 de la especificación) y los contadores del canal visual (D62).
**Ningún commit tuvo ese fallo**: se midió en el árbol de trabajo, con D118
puesto y el registro antiguo, y D118 y D119 entraron juntos en `9fac003`.
**Descartadas, no pendientes**: vaciar la cola otra vez después del bucle, una
guarda de idempotencia en `app.cerrar()`, y envolver el bucle en `try/finally`.

#### D120 — `app.cambiar_modulo`, el motor del cambio de módulo

Valida la clave contra `config.MODULOS_DISPONIBLES` y lanza `RuntimeError` si no
es una de las cinco. Para el entrenamiento **delegando en `detener()`** y no
parando el hilo a mano, porque `detener()` drena la cola de eventos: un fin de
época publicado justo antes de morir el hilo, sin drenar, se aplicaría después
de regenerar el enjambre y escribiría la época vieja sobre el nuevo —un enjambre
recién creado, en IDLE, diciendo estar en la época 7 sin haber entrenado
ninguna—. Como `detener()` no devuelve nada y se va con un `return` desnudo
cuando el hilo sigue ocupado, después hay que mirar `motor.hilo`: es la única
forma de saber si la parada funcionó. Fuera de RUNNING con el hilo todavía vivo,
la misma guarda que `reiniciar_enjambre()`.

**El aviso `MSG_MODULO_CAMBIADO` sale siempre que el cambio tire épocas
entrenadas**, no solo en RUNNING: lo que el alumno pierde es lo mismo en PAUSED y
en CONVERGED. Por eso se lee de la época, y antes de `estados.resetear()`, que
la pone a cero.

#### D121 — el cargador aumentado, a función propia y con guarda (cierra I32)

`datos.crear_loader_aumentado()` saca a función propia lo que era un bloque de
`preparar_loaders`. El arranque no cambia: se sigue construyendo al cargar el
conjunto de datos si el módulo de arranque es Variantes. Lo nuevo es un segundo
momento de construcción, que `cambiar_modulo` usa al entrar en Variantes y
**antes** de escribir el módulo, para que un fallo ahí no deje el cambio a
medias. En `avanzar_enjambre`, la caída silenciosa al cargador normal pasa a
`RuntimeError` con el número del modelo, su etiqueta y el motivo.

#### D122 — los cinco botones, conectados

Nacen habilitados y con callback, que llama a `orq.cambiar_modulo` con la clave
por `user_data` —no por cierre sobre la variable del bucle, que haría que los
cinco pidieran el último módulo de la lista, un fallo mudo—. La llamada es
directa porque desde D118 los callbacks ya corren en el hilo del bucle.
Habilitados en los cuatro estados, como manda §3.2 de la especificación; la
fila "Config. módulo" de §9.3 es la de las casillas de Panel 3, que siguen
inertes.

#### D123 — el resaltado se declara para el estado habilitado y se mueve por fotograma

El tema del módulo activo se declara con el `enabled_state` por omisión: con los
botones habilitados, uno declarado para el deshabilitado no se aplicaría nunca,
sin excepción ni aviso. Los tres colores siguen siendo el mismo porque pulsar el
activo no hace nada. El tema pasa a variable de módulo y lo mueve
`ui._sincronizar_modulo_activo`, desde `sincronizar_controles`, con la
disciplina de D95. La misma función conmuta la visibilidad de los cinco juegos
de casillas de Panel 3 (D101), con **una sola caché** para las dos cosas: leen la
misma fuente y cambian a la vez, y con dos podrían desincronizarse. El
comentario de D99 se reescribió para el mundo que hay ahora.

#### D124 — la lista de dibujo del enjambre y su manejador no se destruyen nunca

Se crean una vez; ninguno de los dos depende de la firma del enjambre.
`_destruir_rejilla` borra solo los hijos de la lista y el registro de texturas, y
**después**, nunca antes, libera los alias de las texturas y del propio registro,
que también se recrea con su mismo tag. Rehacerlo todo en la misma pasada dejaba
la rejilla nueva **debajo** de la galería, porque las dos se montan con el mismo
`before` (D109), y chocaba con el alias que no se libera (I26).

#### Lo observado

**Todas las ejecuciones, los clics y las observaciones de pantalla son de
Miguel**; Claude Code no ejecutó el programa en ninguna de las corridas.

- **D118**, primera corrida, sobre `0515513` con impresiones temporales puestas
  para medirlo y retiradas después: el bucle imprimió `MainThread
  principal=True` y el callback del botón principal, `Dummy-1 principal=False`.
  Segunda corrida, con D118: las tres líneas de callback, `MainThread
  principal=True`, y la rejilla seguía cambiando de tamaño al arrastrar el borde.
  En esa misma corrida no apareció ninguna línea `[cierre]`, que es lo que
  motivó D119.
- **D119**, tercera corrida: `[cierre] visual 0.188 ms (murió=True)
  entrenamiento 0.000 ms (murió=True) total 0.191 ms` y la línea de contadores.
- **D120 y D121**, corrida en Kernel con cuatro épocas y cierre con el
  entrenamiento en marcha: consola limpia, con la reversión `[D30]` y las dos
  líneas de cierre. La **lectura** de esa salida es de Claude Code.
- **D122 a D124**: en cada uno de los cinco módulos cambian el número de celdas y
  el juego de casillas de Panel 3; en Kernel, tres celdas con 3×3, 5×5 y 5×7, y
  al pasar a Filtros la rejilla pasa de tres celdas a cuatro. El resaltado se
  mueve al botón pulsado y el anterior deja de estarlo. Con la galería montada,
  al pasar de Kernel a Filtros la rejilla queda **encima** de ella. Tras cambiar
  de módulo con el entrenamiento en marcha, el botón principal vuelve a decir
  "Entrenar enjambre". Consola sin errores con varios cambios seguidos.
- **El cargador aumentado**, dos corridas en este orden. La buena: entrada a
  Variantes y entrenamiento sin error, con `crear_loader_aumentado` recorrido por
  primera vez. El **control negativo**, con la construcción anulada
  temporalmente en `app.cambiar_modulo` y la guarda intacta: `RuntimeError: El
  modelo 3 ('V3 Aug') pide entrenamiento con aumento (usar_aug=True) y el
  cargador aumentado no está construido (loader_train_aug is None)`, y después
  RUNNING → PAUSED y las dos líneas de cierre.

**De Claude Code** son las comprobaciones de disco de los tres commits —los
identificadores libres con control positivo, que los archivos fuera de alcance no
se tocaron, que las líneas temporales se retiraron, con control positivo— y una
ejecución propia en `9148f16`: un `python -c` sin archivo que importa los
módulos y comprueba que `cambiar_modulo('no_existe')` lanza `RuntimeError` y deja
`motor.modulo_activo` intacto.

**QUEDA SIN EJERCITAR**: el aviso "Módulo cambiado", que **no se miró** en
pantalla; la guarda de `cambiar_modulo` para cuando `detener()` no consigue parar
el hilo; y la liberación de alias en la rejilla no tiene control negativo propio
—que el alias revienta sin liberarse está medido en la galería, no en la
rejilla—.

### Etapa 5, §5.1 (a) — Panel 2: marco, ejes y curva de J_train (D125–D134) ✅ CERRADA

Dos commits de código: `83ccc2b` (D125–D130) y `5d86ffd` (D131–D134). Panel 2
dibuja el marco, la rejilla, los dos ejes con sus etiquetas y una polilínea de
J_train por modelo con el color de identidad del módulo. Faltan las curvas de
test, la línea de la época inspeccionada, J* y los conmutadores: son (b), (c) y
(d) de §5.1 del plan.

#### D125 — el eje vertical, fijo de 0 a log(K)·1.05 — ⚠️ REVISADA POR D131

K es el número de clases del conjunto cargado; log(K) es la pérdida de una red
que reparte la probabilidad por igual, más un 5 % de aire. Se prefirió a
autoescalar porque así dos capturas de momentos distintos son comparables y un
modelo divergente no aplasta a los demás. La regla que escribían la
especificación y el plan —el mayor J_train de la época cero— no es calculable:
el historial arranca en la época 1.

**Revisada por D131** tras verla en pantalla: con el módulo Kernel, las tres
curvas quedaban separadas por el 0.74 % del alto del eje y no se distinguían.

#### D126 — el eje horizontal crece

Máximo de épocas por 1.08, con un suelo de 10 que permite dibujar el marco desde
IDLE. El máximo sale de las series que se dibujan y no de
`app.maximo_epoca_inspeccionable()`, que lee `estados.app.epoca`: esa época no
está en la clave de repintado y se mueve un fotograma después de que el
historial crezca.

#### D127 — el texto de los ejes va a tamaño 13

Para alinear las etiquetas hay que saber cuánto mide el texto, y el ancho por
carácter (`ANCHO_CHAR_ROTULO`) solo está medido a tamaño 13. A otro tamaño la
alineación saldría mal sin ningún aviso.

#### D128 — el recorte de las curvas, en espacio de valores — ⚠️ AMPLIADA POR D133

Las curvas se recortan antes de convertir a píxeles, y la curva se parte ante un
valor no finito: `paso_modelo` anexa las métricas antes de que
`verificar_divergencia` mire la época, así que un J_train NaN queda en el
historial. Recortaba solo contra el techo, apoyado en dos suposiciones: que el
eje horizontal contiene todas las épocas, y que nada se sale por abajo porque las
magnitudes son no negativas. La segunda cayó con D131.

#### D129 — la clave de repintado de Panel 2

Cinco campos: el token de vigencia visual, la firma del enjambre, la tupla de
longitudes de historial, el modelo seleccionado y el modelo bajo el ratón. Las
longitudes detectan que una curva creció y también que menguó, al revertir una
época abortada (D30). El token cubre el cambio de conjunto de datos. El campo
del ratón no lo escribe nadie todavía: lo escribirá §5.2. D134 añade un sexto.

#### D130 — la banda de los conmutadores se reserva ya

Un grupo vacío con un espaciador de 19 px, creado antes que la lista de dibujo,
para que las curvas no encojan el día que lleguen los conmutadores de (d) y los
juicios visuales hechos entre medias no queden hechos al tamaño equivocado. Los
19 px están medidos para una fila de deslizador y supuestos para una de
casillas.

#### D131 — el eje vertical sigue a las curvas (revisa D125)

Del mínimo al máximo de los valores finitos de las series dibujadas, con un
margen del 5 % de la amplitud, de 0.01 si la amplitud es cero, y sin bajar de
cero. Es la regla de TalleRNA. `visual.techo_perdida` no desaparece: pasa a ser
el respaldo cuando no hay ningún valor finito, y con él el marco se dibuja desde
IDLE. Las dos objeciones de D125 se aceptan como coste —las capturas dejan de
ser comparables y el panel se mueve cada época— frente a un panel que no
distingue lo que existe para distinguir. Las etiquetas del eje eligen de 3 a 5
decimales según el paso entre marcas; por debajo de unas cinco diezmilésimas de
amplitud vuelven a repetirse, y se acepta. `MARGEN_IZQ_PANEL2` pasa de 42 a 54.

#### D132 — los divergentes se dibujan pero no entran en el rango

Una pérdida que explota arrastraría el techo y aplastaría a los demás. Se
excluyen del cálculo, no del dibujo: su curva se ve recortada en el borde, como
pide §8.2.

⚠️ **LA ÚLTIMA FRASE DECÍA «es la regla que §10.1 aplica a las tarjetas de
Panel 4», y era falsa.** Aclarado al abrir §5.5, sin tocar la especificación,
que es la que tiene razón. §10.1 **no** excluye solo los divergentes: excluye
los divergentes **y** los no convergidos, y **D165** la estrecha todavía más
—en las tarjetas solo entran los convergidos—. La regla de D132 excluye
**solo** los divergentes, así que **no** son la misma regla y nunca lo fueron.
La misma frase estaba copiada en el docstring de `visual.rango_perdida` y se
corrigió allí en el commit de código de §5.5. Por qué son distintas: Panel 2
dibuja la **trayectoria** de cada modelo, y un modelo que agotó las épocas
tiene trayectoria que enseñar; las tarjetas resumen **cómo acabó**, y un valor
que nunca se estabilizó no es un final comparable.

#### D133 — el recorte es contra una banda (amplía D128)

Con el suelo flotando, un modelo excluido del rango puede caer por debajo, así
que se recorta por arriba y por abajo, y la función pasa de `recortar_por_techo`
a `recortar_por_banda` para que el nombre no mienta. De las dos suposiciones de
D128 sobrevive la del eje horizontal.

#### D134 — la clave de repintado gana la tupla de estados

El rango depende de qué modelos son divergentes, y eso no se deduce de los otros
cinco campos: la muerte por falta de memoria marca 'divergente' sin anexar la
época, porque `paso_modelo` aborta antes del append. En los otros caminos a un
estado terminal el campo es redundante, y por eso parece de sobra al leerlo.

#### Lo observado

Las observaciones de pantalla son de Miguel. En `83ccc2b`, Kernel sobre
Fashion-MNIST con nueve épocas: marco, ejes, tres curvas, redimensionado y
resaltado al cambiar de modelo; y el límite de D125, con los J_train de la época
9 en 0.3020, 0.2866 y 0.2840. En `5d86ffd`, con once épocas: las tres curvas
separadas, la del seleccionado más gruesa y encima, el eje vertical entre 0.218 y
0.950 con seis marcas a tres decimales y el horizontal hasta 12; en IDLE, el
marco con "Sin datos". Claude Code ejercitó las funciones puras de `visual.py`
desde consola, sin archivo: divergente que no mueve el rango, respaldo sin
valores, banda de 0.02 con valores iguales, decimales de 3 a 5 y el recorte
contra el suelo y ante un NaN.

### Mediciones de `255923a` — dos decisiones sobre qué dibujar (D135, D136)

Dos arneses en `experimentos/`: `medir_perdida_por_lote.py` y
`medir_kernels.py`. Los promedios de las épocas 11 a 15, la brecha semilla a
semilla y la comparación de separación contra ruido los calculó Claude en la
conversación de diseño a partir de los CSV; no están en la salida de los
scripts.

#### D135 — el historial sigue siendo por época

No se registran métricas por lote. Entre el 84 y el 88 % del descenso de cinco
épocas ocurre dentro de la primera, pero dentro de una época la separación entre
modelos (0.070–0.085) es menor que el ruido de un lote al siguiente
(0.097–0.124), con un cociente estable de 0.7. Muestrear por lote enseñaría
ruido y no diferencias entre modelos. El invariante época = longitud del
historial no se toca.

#### D136 — el módulo Kernel pasa a cuatro modelos: 1×1, 3×3, 5×5 y 5×7 — ✅ IMPLEMENTADA en `d5317b3` (§5.8, D164)

Descartado añadir 7×7 y 9×9. El mensaje de `255923a` dice "no se amplía el
módulo Kernel": se refería a esos dos, y D136 lo sustituye en parte.

Evidencia: `medir_kernels.py`, tres semillas (42, 43, 44), quince épocas, media
de las épocas 11 a 15. El 1×1 se corrió con el mismo script y la lista reducida
a `[(1,1)]`, desde una copia temporal fuera del repositorio. ⚠️ **Corregido**:
aquí decía que su CSV no se versionaba. Miguel versionó los tres CSV de
`experimentos/` a propósito en `6ed466d`, para conservar los datos.

| kernel | accuracy test (42, 43, 44) | brecha J_test − J_train |
|---|---|---|
| 1×1 | 84.85 · 84.32 · 84.09 | 0.060 · 0.054 · 0.047 |
| 3×3 | 86.82 · 87.10 · 86.93 | 0.129 · 0.101 · 0.110 |
| 5×5 | 87.42 · 87.30 · 87.21 | 0.141 · 0.143 · 0.139 |
| 5×7 | 87.05 · 87.23 · 87.06 | 0.162 · 0.169 · 0.151 |
| 7×7 | 87.59 · 87.04 · 86.77 | 0.174 · 0.161 · 0.163 |
| 9×9 | 87.26 · 87.03 · 86.74 | 0.164 · 0.164 · 0.179 |

De 1×1 a 3×3 se ganan 2.5 pp de accuracy, y la peor semilla del 3×3 supera a la
mejor del 1×1; de 3×3 a 9×9 la accuracy no se mueve (0.36 pp, dentro del ruido
de semilla). La brecha crece en tres escalones sin solape —3×3, 5×5, 5×7— y se
aplana después. J_test medio forma una U: 0.430, 0.371, 0.368, 0.381, 0.378,
0.387, con el fondo en 3×3–5×5. El 1×1 subajusta y los grandes memorizan: el
equilibrio entre sesgo y varianza en un solo módulo. Cuatro modelos caben en el
tope de CPU (4). El 1×1 no mira píxeles vecinos: es el dato crudo mezclado por
canal, y la información espacial solo entra por el pooling y la cabeza FC.

### Etapa 5, §5.1 (b) — Panel 2: curvas de test y su casilla (D137–D139) ✅ CERRADA

Un commit de código: `e8ca99d`.

#### D137 — la casilla "Mostrar curvas de test", en Panel 3 y nacida marcada

Se queda en Panel 3, en la fila del deslizador (D107), porque §9.1 fija ese
sitio. Nace marcada, como la dibuja §9.1; el motivo de D96 para nacer
desmarcada, que Panel 2 no dibujaba curvas, ya no vale. El estado vive en
`orq.motor.mostrar_curvas_test` y lo escribe `app.fijar_mostrar_curvas_test`
desde el callback.

#### D138 — el aspecto de la curva de test

Según §8.1, por estado: seleccionado, opacidad 255 y 1.5 px; bajo el cursor,
204; resto, 51 y 1 px. Punteada con guiones y huecos de 3 px, como TalleRNA,
dibujada por segmentos (`visual.trocear_en_guiones`) porque Dear PyGui 2.3.1 no
tiene líneas punteadas. **Provisional**: al 20 %, las curvas de test del resto
apenas se ven.

#### D139 — el rango vertical incluye J_test

Con la casilla marcada, el rango vertical incluye J_test de los modelos no
divergentes. La clave de repintado lleva el conmutador como séptimo campo.

#### Lo observado

Miguel, en pantalla, con Fashion-MNIST, semilla 42, módulo Kernel y GPU: la
casilla nace marcada y habilitada; al pulsarla, las curvas de test aparecen y
desaparecen; al hacer clic en otra celda cambian a la vez el grosor del borde
en Panel 1 y el de las curvas en Panel 2. Claude Code: `py_compile` de los
cuatro archivos y grep de cada cambio en disco. Claude, en la conversación de
diseño, leyendo en píxeles dos capturas de Miguel: brecha media entre J_test y
J_train en las épocas 11 a 15 de unas 0.12 en el 3×3 y 0.14 en el 5×7.

El criterio de pantalla se cumple en el sentido y no en la magnitud. La brecha
del 5×7 sale mayor que la del 3×3, como en `255923a`, pero la diferencia son
unos 10 px y Miguel ve los dos pares de curvas parecidos. El arnés daba 0.129 y
0.162 para la semilla 42, con cinco modelos por semilla y otro orden de lotes,
así que no es la misma corrida. El dibujo no altera la brecha: pone cada valor
en su altura.

### Etapa 5, §5.1 (c) — Panel 2: época inspeccionada y J* (D140–D142) ✅ CERRADA

Un commit de código: `0ab5c63`.

#### D140 — la línea vertical de la época inspeccionada

En `motor.epoca_inspeccionada` (§4.5 de la especificación), 1 px, gris más
oscuro que la rejilla, encima de la rejilla y debajo de las curvas. La clave de
repintado lleva la época inspeccionada como octavo campo. **Aspecto
provisional**: ni la especificación ni TalleRNA lo fijan.

#### D141 — la línea horizontal J*

Solo en CONVERGED: el menor J_test finito de los modelos no divergentes, sobre
todas sus épocas (`visual.j_estrella`). Se dibuja con o sin la casilla de curvas
de test, entra en el rango vertical y va punteada, con guiones y huecos de 4 px
y el rótulo "J*" encima, como en TalleRNA. La clave lleva el estado de la
aplicación como noveno campo, porque el paso a CONVERGED puede no mover ninguna
longitud de historial.

#### D142 — J* va en gris, no en el #cc0000 de §8.1

El rojo es el color de la divergencia en la barra de estado de Panel 1, y un
color en dos papeles enseña algo falso (D85). Decidido por Miguel. Había una
`COLOR_J_ESTRELLA` roja en el bloque del vocabulario de estado de `config.py`;
se quita, para que la constante quede definida una sola vez.

#### Lo observado

Miguel, en pantalla, con Fashion-MNIST, semilla 42, módulo Kernel y GPU: en
RUNNING la línea vertical avanza con cada época; en PAUSED, con el deslizador en
la época 3 de 9, la línea está en la época 3 (captura); al llegar a CONVERGED,
sin tocar nada, aparece J* con su rótulo; con la casilla de test marcada, J*
toca el punto más bajo de una curva punteada; al pulsar Reiniciar desaparecen
las dos líneas. Claude Code: `py_compile` de los tres archivos, grep de cada
cambio en disco, e import de `config` que confirma una sola `COLOR_J_ESTRELLA`,
con valor (110, 110, 110, 255).

### Etapa 5, §5.1 (d) — Panel 2: conmutadores pérdida/accuracy y lin/log (D143–D145) ✅ CERRADA

Un commit de código: `67a51c2`. **Cierra §5.1.**

#### D143 — el modo accuracy

Una curva de accuracy_test por modelo, continua, con el aspecto de las de train.
Solo test porque §8.1 lo fija. El historial guarda también accuracy_train, pero
sale del último lote de la época, de 16 imágenes con 10000 muestras y lotes de
64, y se mueve a saltos de 6.25 puntos: no se dibuja. En este modo la casilla de
curvas de test no tiene efecto y J* no se dibuja; la línea de la época
inspeccionada, sí. El eje sigue a las curvas (D131), con techo 1.0 y etiquetas
en porcentaje.

#### D144 — el modo logarítmico, solo en pérdida

Todos los valores, incluida J*, pasan a log10(max(v, 1e-8)) antes de calcular el
rango, recortar y dibujar; solo las etiquetas vuelven a la escala original. En
modo accuracy el botón de escala se oculta, porque deshabilitar no bloquea el
clic en Dear PyGui (I27).

#### D145 — los dos botones en la banda reservada

Llenan la banda reservada (D130), alineados a la derecha como en TalleRNA, con
la etiqueta del modo actual: "Lin"/"Log" y "J"/"Acc". La banda sigue midiendo
19 px. Al ocultarse el botón de escala, el espaciador de alineación se ensancha
para que "Acc" no se mueva. El estado vive en `orq.motor`
(`modo_accuracy_panel2` y `escala_log_panel2`) y la clave de repintado lo lleva
en los campos décimo y undécimo.

#### Lo observado

Miguel, en pantalla: el paso a escala logarítmica cambia el eje, el conmutador
J/Acc funciona y los dos botones quedan a la misma altura. Claude Code:
`py_compile` de los cuatro archivos, grep de cada cambio en disco, y la cuenta
de que la etiqueta más ancha de cada modo cabe en el margen izquierdo: 7
caracteres, 52 px de 54.

### Etapa 5, §5.2 — hover cruzado entre Panel 1 y Panel 2, y clic sobre curva (D146–D148) ✅ CERRADA

Un commit de código: `438af61`.

#### D146 — el hover, una vez por fotograma

Se consulta una vez por fotograma, antes de sincronizar los dos paneles
(`ui.sincronizar_hover`, llamada desde `main.py`). La celda sale de
`visual.celda_en_punto` sobre la rejilla dibujada (D71); la curva, de D147. El
motor solo se escribe cuando el valor cambia, con `app.fijar_modelo_hover`. En
Panel 1, el modelo bajo el cursor lleva el borde a 5 px, como el seleccionado;
la rejilla compara el hover contra `_hover_pintado`, como ya hacía con la
selección. Cada panel solo se consulta si lo dibujado es del enjambre vigente:
en el fotograma del cambio de módulo, un índice viejo haría saltar la guarda.
**Grosor provisional.**

#### D147 — la geometría de las curvas, guardada al dibujarlas

`_dibujar_panel2` guarda las polilíneas en píxeles que dibuja, con el id de su
modelo; las de test, enteras y no por guiones, para que el hueco entre dos
guiones siga contando. `visual.curva_en_punto` devuelve el modelo de la más
cercana, por distancia de punto a segmento, dentro de
`TOLERANCIA_HOVER_PANEL2` = 5 px. Dibujo y búsqueda leen la misma geometría,
como en D71.

#### D148 — clic sobre una curva de Panel 2

Selecciona su modelo, con la misma búsqueda, igual que el clic en una celda. Un
clic lejos de toda curva no hace nada. El manejador se crea una vez en
`construir_panel2` (D124).

#### Lo observado

Miguel, en pantalla: el hover funciona en los dos sentidos, de celda a curva y
de curva a celda. **El clic sobre curva (D148) no se ha observado.** Claude
Code: `py_compile` de los cinco archivos y grep de cada pieza en disco.

### Etapa 5, §5.3 (1): el deslizador de épocas máximas (D149-D151) ✅ CERRADA

Un commit de código: `4135d18`.

#### D149 — rango de 10 a 100 con paso 5

El rango anterior, de 10 a 1000, nunca se decidió y daba unas 4.5 épocas por
píxel en 220 px. Dear PyGui no admite paso en `add_slider_int`, así que
`app.fijar_epocas_max` redondea al múltiplo de 5 más cercano al soltar. Las
constantes están en `config.py`. El valor por defecto sigue en 30 para los
cuatro conjuntos.

#### D150 — el comportamiento por estado de §9.3, y la barrera por I27

Deshabilitado en RUNNING y PAUSED; en CONVERGED, un cambio pasa a IDLE y
regenera el enjambre con `app.reiniciar_enjambre`. Deshabilitar no bloquea la
interacción (I27), así que la barrera real es otra: `cb_epocas_max_soltar` no
llama al motor en esos estados, y `_sincronizar_epocas_max` reescribe el widget
si difiere del estado, como el deslizador temporal (D113). La guarda
`RuntimeError` de `fijar_epocas_max` queda para otros llamadores; un gesto del
alumno no llega a ella.

#### D151 — el deslizador se repinta desde el estado

Se repinta por fotograma desde el estado (D95) y deja de ser la excepción
documentada. El callback invalida la caché del valor: si el redondeo devuelve el
valor que ya había, el estado no cambia y, sin invalidarla, el deslizador
seguiría mostrando lo arrastrado.

De paso, el comentario de `ETIQUETA_MOSTRAR_TEST` en `config.py` dejó de decir
que la casilla está inerte (D137).

#### Lo observado

Claude Code: el paso 0 da D148 como máximo en los cuatro sitios; py_compile de
los tres archivos y grep en disco de cada cambio. Miguel, en pantalla: el
deslizador va de 10 a 100 y al soltarlo en 31 salta a 30; en RUNNING y PAUSED
sale atenuado y, si se arrastra, vuelve solo a su valor sin error; en CONVERGED,
soltarlo en otro valor pasa a IDLE y regenera el enjambre, y soltarlo sin
cambiarlo no hace nada.

### Etapa 5, §5.3 (2): estimación de tiempo restante (D152-D154) ✅ CERRADA

Un commit de código: `72d52a1`.

#### D152 — la estimación es por modelo, y es una cota superior

Para cada modelo activo, la media de sus últimos `VENTANA_TIEMPO_RESTANTE` (3)
tiempos de época; se suman y se multiplican por las épocas que faltan hasta
`epocas_max`. Por modelo y no por enjambre, para que un modelo que termina deje
de contar en seguida. Es una cota superior: un modelo que converge antes se
para. Las funciones son puras y viven en `visual.py`
(`estimar_tiempo_restante`, `formatear_duracion`).

#### D153 — se lee hasta la época que conoce el hilo principal

`app.tiempo_restante_s` lee cada historial solo hasta `estados.app.epoca`.
Mientras el hilo entrena la época siguiente, unos modelos ya la tienen y otros
no; leer el último elemento mezclaría épocas. Mismo criterio que
`_imprimir_epoca`.

#### D154 — dónde y cuándo se ve el texto

En la fila del botón principal, detrás de Reiniciar cuando está visible. En
RUNNING y PAUSED dice "Restante: <= ..." o "Restante: -" antes de la primera
época; en IDLE y CONVERGED queda vacío. Repintado por fotograma con caché (D95),
clave (estado, epoca, epocas_max). Los textos van en ASCII porque la fuente no
dibuja el menor-o-igual ni la raya (I17).

#### Lo observado

Claude Code: el paso 0 da D151 como máximo en los cuatro sitios; py_compile de
los cuatro archivos y grep en disco de cada cambio. Miguel, en pantalla: el
texto funciona y queda a la derecha de los botones en RUNNING y en PAUSED.

### Etapa 5, §5.3 (3): miniaturas de modelo (D155-D157) ✅ CERRADA

Un commit de código: `ca00711`. **Cierra §5.3.**

#### D155 — las miniaturas van en las filas del módulo, no en sección propia

Con Profundidad quedan 29 px libres en la ventana mínima (D106) y una fila
dejaría unos 10 px de holgura, la fragilidad que D102 descartó. En Kernel,
Filtros, Profundidad y Pooling cada casilla ya es un modelo, y detrás de su
etiqueta van un cuadrado del color del modelo y su accuracy de test. En
Variantes las casillas son palancas, así que lleva debajo del recuento un bloque
de ocho huecos en dos filas de cuatro, con cuadrado, etiqueta y accuracy. Cierra
la deuda viva del plan: nada en pantalla relacionaba el color de un modelo con
su hiperparámetro.

#### D156 — la accuracy es la de la época que rotula Panel 1

La de `grad_cam_epoca`, recortada a `estados.app.epoca` (D153) y a la longitud
del historial: `app.accuracy_mostrada`. Un decimal, porque las diferencias que
los módulos enseñan son de 1 a 3 puntos; "-" en la época 0. Se rellena a ancho
fijo para que la notación de Profundidad no se mueva.

#### D157 — cada fila se empareja con su modelo por el campo id — ⚠️ ENMENDADA POR D160 Y D163

Nunca por posición. Un modelo sin fila lanza `RuntimeError`; una fila sin modelo
(Profundidad con el recorte de CPU) oculta cuadrado y accuracy.

⚠️ **El emparejamiento pasa a ser por el campo `"variante"`** (D160). El id era
el índice de tabla mientras se construían todas las variantes; desde que las
casillas eligen, es la posición en la lista (D25) y ya no sirve para esto.
⚠️ **Una fila sin modelo conserva su sitio** (D163): se oculta el rectángulo y no
el lienzo, y el texto conserva sus caracteres.

El cuadrado se dibuja en un lienzo de 13 px, el alto de una línea, para no
hacer crecer las filas; lleva un espaciador de 4 px a cada lado y baja 2 px. Las
constantes nuevas llevan sufijo `_MODELO` donde chocaban o se confundían con las
de la galería de Panel 1.

#### Lo observado

Claude Code: el paso 0 da D154 como máximo en los cuatro sitios; py_compile de
los cuatro archivos, grep en disco de cada cambio y ningún nombre duplicado en
config.py. Miguel, en pantalla y con capturas: en Kernel las tres filas enseñan
cuadrado y accuracy durante el entrenamiento; en Profundidad y Variantes,
cuadrado y "-" en IDLE; en Variantes, en PAUSED con el deslizador temporal en la
época 3 de 6, las ocho miniaturas con su accuracy. Tras separar el cuadrado de
la etiqueta y de la cifra, "luce bien".

### Etapa 5, §5.4: los controles de cada módulo seleccionan el enjambre (D158-D163) ✅ CERRADA

Un commit de código: `0e82476`. Las casillas de Kernel, Filtros y Profundidad y
las palancas de Variantes dejan de ser inertes: un clic cambia qué modelos se
construyen. Con ellas cae la última parte del armazón de controles de §4.3 que
seguía sin conectar, salvo la barra global.

#### D158 — la selección vive en el motor y dura la sesión

`motor.seleccion_modulo` es un diccionario de módulo a tupla de bool, con una
entrada por casilla de Panel 3 y en el orden de sus filas. Nace de
`enjambre.seleccion_defecto` y **no se reinicia**: ni al regenerar el enjambre,
ni al cambiar de módulo, ni al cambiar de conjunto de datos. Es la misma clase
de preferencia de visualización que `mostrar_curvas_test` (D137), y por el mismo
motivo: el alumno que vuelve a un módulo encuentra lo que dejó marcado. La única
que la escribe es `app.fijar_casilla_modulo`.

#### D159 — las reglas de selección viven en enjambre.py

Dos funciones públicas nuevas: `seleccion_defecto(modulo, dispositivo)` y
`problema_seleccion(modulo, seleccion, dispositivo)`, que devuelve `None`,
`"minimo"` o `"maximo"`. `generar_enjambre` recibe la selección —donde antes
recibía un `config_modulo` que nunca usaba— y la valida: una selección que no
se puede entrenar lanza `RuntimeError`, y una mal formada —módulo desconocido,
longitud distinta, algo que no es bool, Pooling sin las tres— también.

- **Mínimo dos modelos** en Kernel, Filtros y Profundidad: con uno no hay nada
  que comparar, y es lo que pide §9.2. En Variantes el mínimo es una palanca.
- **El máximo es el recorte de hardware, y solo lo puede tocar Profundidad**:
  Kernel, Filtros y Pooling no llegan a él, y Variantes lo aplica truncando
  combinaciones. Marcar de más **se rechaza** en vez de entrenar las primeras
  marcadas: eso dejaría una casilla marcada cuyo modelo no existe, que es la
  interfaz mintiendo en pantalla que D96 prohíbe.
- **Variantes es un diseño factorial**: una palanca apagada fija ese factor en
  "sin", así que con k palancas salen 2^k combinaciones, en el orden V0 a V7 y
  truncadas por el recorte. AE y BN dan V0, V1, V2 y V4; las tres en CPU dan
  V0 a V3, que es lo que se construía antes.
- **Pooling sigue informativo**, con sus tres modelos y sus casillas no
  editables.

Las tablas de los cinco módulos suben a nivel de módulo en `enjambre.py`, porque
de su longitud sale cuántas casillas tiene cada uno. Con esto, **la regla del
recorte deja de estar copiada en `ui.py`** (enmienda a D104).

#### D160 — el campo "variante", distinto del id

Cada modelo lleva `"variante"`: su índice en la tabla de su módulo, de donde
salen su etiqueta y su color. **El `id` sigue siendo la posición en la lista**
(D25), y eso no se toca: de ahí dependen el modelo seleccionado, el hover, las
curvas de Panel 2 y el canal visual entero. Los dos coinciden solo mientras se
construye la tabla completa; con Kernel sin 5×5, el 5×7 tiene id 1 y variante 2.

- **Las miniaturas se emparejan por `"variante"`** (enmienda a D157, que
  emparejaba por id porque entonces el id ERA el índice de tabla).
- **La firma del enjambre gana la tupla de variantes**, como quinto campo y no
  antes, porque `ui.py` lee el lado nativo por posición. El caso que lo exige:
  en CPU, al pasar de AE+BN a las tres palancas hay cuatro modelos con ids 0 a
  3 antes y después, así que sin este campo la firma no cambiaría y la cuarta
  celda se quedaría con el color de V4.

#### D161 — qué hace un clic en una casilla, según el estado

`app.fijar_casilla_modulo(clave, indice, valor)`, calcada de `fijar_epocas_max`
(D150) y de `cambiar_modulo`:

- **RuntimeError** si el valor no es bool, si el estado es RUNNING o PAUSED, si
  la clave no es la del módulo activo, si es `"pooling"` o si el índice se sale.
  En RUNNING y PAUSED el callback filtra antes, porque deshabilitar no bloquea
  la interacción (I27); llegar aquí es un fallo de programa.
- **Avisa y no cambia nada** si la selección nueva violaría el mínimo o el
  máximo. Dos mensajes nuevos en `estados.py`: `MSG_MINIMO_MODELOS` y
  `MSG_MAXIMO_MODELOS`, ASCII salvo acentos por I17.
- **Avisa** con `MSG_HILO_OCUPADO` si el hilo de entrenamiento sigue vivo, con
  la misma guarda que `reiniciar_enjambre`.
- **Si no**, escribe la selección, regenera el enjambre y pasa a IDLE, que en
  CONVERGED es lo que pide §9.3. **Sin aviso de enjambre reiniciado**, igual que
  el deslizador de épocas: el alumno tiene la mano en el control y lo que ve
  cambiar es el enjambre entero.

#### D162 — las casillas se repintan contra el widget, y el recuento sale de los modelos

`ui._sincronizar_casillas_modulo`, una vez por fotograma y solo para el juego
visible, con la disciplina de D95.

- **Habilitadas en IDLE y CONVERGED**, salvo Pooling, con caché por módulo
  porque los juegos ocultos conservan lo que tenían.
- **El valor se compara SIEMPRE contra el widget**, no contra una caché: un clic
  rechazado —por mínimo o por máximo— o sobre una casilla deshabilitada cambia
  el widget y no el estado, y una caché sobre el estado no se enteraría. El
  motivo de D150 para no leer el widget, no pelear con la mano del alumno
  mientras arrastra, no aplica: una casilla no se arrastra.
- **El recuento sale de `motor.modelos`**, no de la selección ni del recorte,
  así que dice cuántos modelos se construyeron de verdad. En Variantes, la nota
  "solo se entrenan V0-Vk" aparece cuando las palancas encendidas dan más
  combinaciones que modelos hay.
- `construir_controles_modulo` lanza `RuntimeError` si el número de filas de
  Panel 3 no coincide con el de la selección. Es donde se cruzan las copias de
  `config.py` y las tablas de `enjambre.py`, y hasta ahora nada las comparaba.

#### D163 — un hueco de miniatura sin modelo conserva su sitio

Se oculta **el rectángulo y no el lienzo**, y el texto lleva **los mismos
caracteres que con modelo**: en Variantes, la etiqueta con el relleno de su
columna y espacios en lugar de la accuracy; en los demás, esos espacios solos.
Así no se mueven la notación de Profundidad, el recuento de la primera fila ni
los huecos siguientes de la fila en Variantes.

Ocultar el lienzo no basta, y es lo que se hacía: los espaciadores de alrededor
están fuera de él y se quedan, así que el hueco se encoge sin desaparecer y lo
de detrás se corre a la izquierda. Antes, con el texto vacío, los huecos de A4 y
A5 en CPU habrían dejado la notación corrida; nadie llegó a verlo en pantalla.

#### Lo observado

**Claude Code, en disco**: el paso 0 da D157, I32, RP06 y A14 como máximos en
los cuatro sitios; `py_compile` de los archivos tocados y grep en disco de cada
cambio; el caso nuevo del bloque `__main__` de `enjambre.py` da id=0 variante=0
para el 3×3 e id=1 variante=2 para el 5×7 con la selección (True, False, True);
las reglas dan las variantes 0, 1, 2 y 4 para AE+BN y 0, 1, 2 y 3 para las tres
palancas en CPU, los motivos `"minimo"` y `"maximo"` donde deben y
`RuntimeError` en las selecciones mal formadas; `verificar_43c_raya.py` en
verde; `verificar_visualizador.py` 5 de 5 y `verificar_43b_motor.py` 7 de 7 tras
repararlos, con sus errores observados antes de la reparación;
`medir_kernels.py` compila y las seis llamadas a `_crear_modelo` llevan
`variante=`.

**Miguel, en pantalla y con capturas.** En GPU: en Variantes, las tres palancas
dan ocho modelos, quitar BN deja V0, V1, V3 y V5, y quitar también AE deja V0 y
V3, con el recuento, las celdas y las miniaturas siguiendo cada cambio, y el
enjambre de V0 y V3 entrena hasta CONVERGED; en Kernel, sin 5×7 quedan dos
modelos y la fila del 5×7 se queda sin cuadrado, y la selección se conserva al
cambiar de módulo y volver; el aviso de mínimo aparece; en RUNNING los controles
no cambian; en CONVERGED, un clic en una palanca pasa a IDLE y el botón vuelve a
"Entrenar enjambre". En CPU: en Profundidad, marcar A4 saca el aviso de máximo,
y A4 y A5 salen sin cuadrado; en Variantes, quitar Aug deja la cuarta celda en
índigo y volver a marcarla la pasa a orquídea.

**Claude en la web, midiendo sobre las capturas de Miguel**: en Variantes sin
BN, los huecos sin modelo V2 y V6 empiezan los dos en x=308 y los cuadrados de
V1 y V5 en x=152; en Profundidad, la notación de las seis filas empieza en
x=126; en Kernel, el recuento queda a 105 px de la etiqueta del 3×3 con y sin
modelo; las etiquetas de las casillas salen grises en PAUSED y negras en
CONVERGED; y el rectángulo oculto con `show` desaparece en pantalla, **la
primera vez en el proyecto que se oculta así un elemento de dibujo suelto**.

### Etapa 5, §5.8: el módulo Kernel pasa a cuatro modelos (D164) ✅ CERRADA

Un commit de código: `d5317b3`. **Implementa D136**, que llevaba decidida desde
las mediciones de `255923a` sin llegar al programa. El módulo entrena 1×1, 3×3,
5×5 y 5×7, y con el 1×1 el equilibrio entre sesgo y varianza cabe dentro de un
solo módulo: subajusta porque no mira píxeles vecinos —es el dato crudo mezclado
por canal, con la información espacial entrando solo por el pooling y la cabeza
FC—, mientras los kernels grandes memorizan.

El cambio de código es pequeño: la lista de `enjambre._enjambre_kernel` y dos
entradas en `config.py`. Lo que sostiene la decisión está en D136, arriba, con
su tabla de mediciones.

#### D164 — el 1×1 va en el gris de los casos mínimos

`COLOR_KERNEL_1X1` es `#888780`, **el mismo valor exacto** que `COLOR_PROF_A0` y
`COLOR_VAR_V0`. No es reutilizar un color por falta de sitio: los tres dicen lo
mismo, "el caso mínimo de este módulo", y dos módulos nunca están en pantalla a
la vez. Repetir un color de identidad entre paletas ya ocurría —el azul `#378ADD`
está en cuatro—; lo que no puede repetirse es un color de estado (D85), y el gris
neutro del vocabulario queda a 74 de distancia en RGB.

⚠️ **El gris NO es el color de la Base del módulo.** La Base es el 3×3 —el
`kernel_base` de los cuatro conjuntos de datos— y conserva su azul, igual que A3
conserva el suyo en Profundidad. El gris marca el extremo pobre de la
comparación, no el punto de partida.

El relleno sale de `kernel // 2`, así que con (1, 1) es (0, 0) y, con paso 1, la
salida conserva el tamaño: la cabeza FC no cambia y el aplanado sigue siendo 784
en Fashion-MNIST.

#### Los tres sitios que la tabla nueva dejó desfasados

Ninguno fallaba solo; se arreglan en el mismo commit.

- **El bloque `__main__` de `enjambre.py`**: el caso de §5.4 pasaba una selección
  de tres entradas y **reventaba** contra la guarda de D159 en cuanto Kernel tuvo
  cuatro casillas. Pasa a `(False, True, False, True)`, que deja los mismos dos
  kernels y ahora enseña dos modelos cuyo id NO coincide con su variante: el 3×3
  es id 0 variante 1, y el 5×7 es id 1 variante 3.
- **El docstring de `ui._sincronizar_miniaturas`**: su ejemplo decía que sin 5×5
  el 5×7 tiene id 1 y variante 2; con cuatro kernels son id 2 y variante 3.
- **`experimentos/medir_kernels.py`**: componía sus colores con
  `list(config.PALETA_KERNEL)` más dos, **atado a la LONGITUD de la paleta**.
  Ampliar el módulo mete un color por delante y corre la leyenda entera sin que
  nada falle: el 3×3 se habría dibujado en gris con `NOMBRES_COLOR` diciendo
  "azul". Ahora escribe sus cinco colores por nombre de constante.

#### Lo observado

**Claude Code, en disco**: el paso 0 da D163 como máximo en los cuatro sitios y
D164 libre; `py_compile` de los archivos tocados y grep en disco de cada cambio;
`python -u enjambre.py` entero llega al final con los cinco módulos y sus tres
comprobaciones en `True`, y el caso de §5.4 da id=0 variante=1 para el 3×3 e
id=1 variante=3 para el 5×7; el caso de Kernel da cuatro modelos con 51 050,
52 138, 54 314 y 55 674 parámetros; `verificar_43c_paleta.py` pasa 3 de 3 y
reconoce la paleta de cuatro colores, que es la comprobación de que el gris
nuevo no pisa el vocabulario de estado (D85); `medir_kernels.py` no se ejecuta,
y su emparejamiento de kernel, color y nombre se cita desde disco, con los
mismos cinco colores y el mismo orden que antes.

**Miguel, en pantalla y con capturas, en GPU**: en Kernel salen cuatro filas,
con el 1×1 en gris y su cuadrado, y cuatro celdas en Panel 1; en la época 8 las
accuracies son 84.2 % el 1×1, 86.2 % el 3×3, 87.0 % el 5×5 y 86.0 % el 5×7; el
deslizador temporal rebobina a la época 1 y a la 0, con las accuracies siguiendo
a la época inspeccionada (D156); desmarcar el 1×1 funciona.

**Claude en la web, leyendo la salida de Claude Code y las capturas de Miguel**:
los saltos de parámetros entre kernels consecutivos son 1 088, 2 176 y 1 360,
exactamente los que exige cada tamaño en las dos capas convolucionales, así que
ningún otro término de la red cambió; la curva del 1×1 es la más alta de Panel 2
durante todo el entrenamiento; y su galería reproduce la silueta de la entrada
en cada mapa. ⚠️ **Del orden de las accuracies solo se sostiene que el 1×1 queda
por debajo**: las cifras de la captura son de una semilla y una época, y no son
comparables con las de D136, que promedia tres semillas y quince épocas.

### Etapa 5, §5.5 — Panel 4: las cuatro tarjetas de métricas base (D165–D166) ✅ CERRADA

Un commit de código: `4109bde`. Panel 4 deja de estar vacío. La cuadrícula 2×2
de §10.1 —"convergidos",
"acc_test final", "épocas mediana" y "J_test final"— se construye una sola vez,
antes de la zona de notificación, que sigue siendo la franja fija de abajo. El
cálculo vive en dos funciones puras de `visual.py`, `modelos_convergidos` y
`estadisticas_panel4`, y el formato en `ui._textos_panel4`.

#### D165 — la población de las tarjetas son SOLO los convergidos

Quedan fuera divergente, no_convergido y activo. **No es la regla de Panel 2**
(D132), que deja entrar a los no convergidos: allí se dibuja la trayectoria
completa y un modelo que agotó las épocas tiene trayectoria; aquí se resume cómo
acabó, y un valor que no se estabilizó no es un final comparable. §10.1 ya
excluía divergentes y no convergidos; D165 añade que el todavía activo tampoco
cuenta, porque su última época no es su época final.

#### D166 — "épocas mediana" usa la misma población

Un modelo no convergido no tiene época de convergencia que contar, solo el tope
al que llegó. No hay alternativa razonable.

Sigma **poblacional**, `ddof=0`: no había convención previa y con enjambres de 3
a 8 modelos la diferencia no cambia la lectura. Los textos van en **ASCII**
—"sigma = 2.1%" y "rango: 18-31"— apartándose del dibujo de §10.1, que usa la
sigma griega (U+03C3) y la raya corta (U+2013): la raya corta es del mismo bloque
Unicode que la raya larga de **I17**, que la fuente incrustada dibuja como `?`.
Con cero convergidos, las tres tarjetas de promedio dicen "esperando",
`TEXTO_ROTULO_ESPERANDO`, el mismo texto del rótulo de Panel 1.

#### Lo observado

**Claude Code, en disco**: el paso 0 da D164 como máximo en los cuatro sitios;
`experimentos/verificar_55_panel4.py` pasa 4 de 4 con un control negativo que
mete un no convergido en la población y comprueba que los seis campos de promedio
y mediana cambian — sin él, las comprobaciones pasarían igual con el filtro de
D165 que con el de D132.

---

### Etapa 5, §5.6 — Panel 4: tiempos, acc y parámetros, y el arreglo de accuracy_train (D167–D170) ✅ CERRADA

Un commit de código: `ffedcc5`.

#### D167 — accuracy_train se mide sobre un subconjunto fijo

`TAMANO_MEDICION_ACC_TRAIN = 2000` imágenes de dentro del train que los modelos
ya entrenan, elegidas una vez por enjambre con la semilla del enjambre y
**compartidas por todos sus modelos**: si cada uno midiera sobre otra muestra,
"gap acc" compararía cada modelo contra un listón distinto.

Lo que sustituye era la accuracy del **último lote**, que con los valores por
defecto son **16 imágenes y no 64** —10000 en lotes de 64 son 156 llenos y un
resto de 16—, así que solo podía tomar 17 valores, a saltos de 6.25 puntos
porcentuales, cuando las diferencias que los módulos existen para enseñar son de
uno a tres. Es la misma aritmética por la que D143 no dibujó aquella curva.

Los 2000 ejemplos **se convierten a tensores una sola vez**, al cargar el
conjunto (`datos.crear_lotes_medicion`), y lo que se guarda es una tupla de lotes
en CPU. La primera versión usaba un `DataLoader` y se recorría una vez por modelo
y por época, reconstruyendo los mismos tensores 8000 veces por época con cuatro
modelos. Medido: **21 % de sobrecosto con el DataLoader, 1.0 % con los lotes
hechos**; 0.3025 s por recorrido frente a 0.0019 s, por 6.3 MB en Fashion-MNIST y
24.6 MB en SVHN. Equivalencia comprobada con `torch.equal`: coinciden bit a bit,
porque la transformación del train sin aumento no tiene aleatoriedad.

#### D168 — Panel 4 pasa a tres pestañas

"Resumen", "Tiempos" y "Acc y parámetros". La zona de notificación (§9.4, D44)
**no entra en ninguna**: se construye la última, bajo `TAG_PANEL4`, para verse
con cualquiera activa. Las tres se escriben bajo la misma clave de repintado, y
esté cual esté a la vista, porque un tag existe en el árbol aunque su pestaña
esté inactiva.

Fueron dos pestañas de costo y no una, con sus tarjetas **en fila**, después de
verlas en pantalla: las cuatro juntas en 2×2 se repartían el alto entre dos filas
y a cada lista le quedaban unos 34 px, dos modelos visibles de los ocho de
Variantes. Con una fila por pestaña la lista pasa a 88 px, unos cinco.

#### D169 — las tarjetas de costo NO filtran por estado

Al revés que las de Resumen. Un modelo sigue costando parámetros, tiempo y gap
aunque haya divergido o aún no haya convergido. Una línea por modelo, con la
etiqueta y el valor juntos.

⚠️ **La tarjeta "tiempo/época" carga al primer modelo un costo que no es suyo:
ver I19**, que esta subtarea deja de tener como observación única. Hasta que se
arregle, esa tarjeta rompe la comparación entre modelos en su primera línea.

#### D170 — sin épocas, el guion que ya existe

Un modelo sin ninguna época da `TEXTO_ACCURACY_SIN_DATOS`, el mismo `-` de D156,
en tiempo/época, tiempo total y gap acc. "Parámetros" sigue dando su número,
porque `n_params` existe desde que el modelo se crea: es lo que hace que la
pestaña diga algo en IDLE. `visual.tiempo_total_s` devuelve **None y nunca 0.0**
con el historial vacío, y la guarda va antes del `sum()`: un cero se leería como
"entrenó y no tardó nada" y se dibujaría como un tiempo plausible.

#### Lo observado

**Claude Code**: `verificar_56_medicion.py` 4 de 4 y `verificar_56_costo.py` 5 de
5, cada uno con su control negativo —uno sortea sin semilla propia para probar
que el determinismo no es trivial, el otro ejecuta las versiones ingenuas sobre
un historial vacío y comprueba que dan 0.0 y una división entre cero, ninguna el
guion—. El sobrecosto de la medición, 15 ms sobre una época de 1.453 s.

**Miguel, en pantalla**: las tres pestañas, y el pico del índice 0 que reabre
I19.

---

### Etapa 5 — el ciclo de vida de los procesos de carga: I19 cerrada (D171–D172) ✅ CERRADA en `51ca052`

El pico del primer modelo activo —5, 10 o 15 s en épocas sueltas— tenía causa,
y no era la máquina ni el azar. Esta subtarea la establece, la arregla y cierra
**I19**, que llevaba abierta desde §4.3.b.

#### La causa, y qué parte está medida

**MEDIDO**, con el arnés de `experimentos/medir_ciclo_cargadores.py` y por
Miguel en su terminal: los segundos caen **enteros** en la llamada que agota el
iterador del cargador de **entrenamiento** —nunca en el de prueba—, y el residuo
es un múltiplo **exacto** de 5.0 s. Ninguna otra columna se mueve: una fila con
pico y una sin él son indistinguibles en crear, primer lote, resto, cómputo y
cierre.

**LEÍDO** en el torch instalado:
`_MultiProcessingDataLoaderIter._next_data` llama a `_shutdown_workers()` justo
antes de lanzar `StopIteration`, y esa función hace
`w.join(timeout=MP_STATUS_CHECK_INTERVAL)` —5.0 s— por cada proceso de carga que
no muera solo, y lo mata después. Cinco, diez y quince segundos son **uno, dos y
tres procesos atascados**.

**INFERIDO, y sigue siéndolo dentro de TalleCNN**: que lo que los atasca es el
cerrojo del búfer de la salida estándar. `fork()` copia la memoria del padre con
sus cerrojos en el estado en que estén, pero en el hijo **solo existe el hilo que
bifurcó**; si el fork cae mientras el hilo principal imprime el bloque de la
época, el hijo nace con ese cerrojo tomado y se bloquea al vaciar la salida para
morir. **Nadie lo ha cronometrado ocurriendo en la aplicación.** Lo que hay es el
mecanismo reproducido **aparte**, en `experimentos/fork_cerrojo.py`, y un arreglo
que quita el síntoma.

#### D171 — forkserver, procesos persistentes y cierre explícito

`config.CONTEXTO_PROCESOS_CARGA = "forkserver"`. El servidor **no es una copia de
la aplicación**: multiprocessing lo lanza como un intérprete nuevo, con fork
seguido de exec —`ForkServer.ensure_running` llama a `util.spawnv_passfds`, que
es `_posixsubprocess.fork_exec`—, así que no hereda hilos ni cerrojos de quien lo
crea y corre con un solo hilo. Los procesos de carga se bifurcan **de él**, con
el `os.fork()` de `forkserver.main`.

`persistent_workers=True` es la otra mitad: sin él los procesos se crearían y
destruirían en cada recorrido —dos por modelo y época— y el arranque por
serialización de forkserver se pagaría entero cada vez. Las dos opciones van
juntas en `datos._opciones_procesos`, que devuelve un diccionario **vacío** con
`num_workers=0`, porque torch lanza `ValueError` con cualquiera de las dos sin
procesos y en CPU ese es el camino normal.

`worker_init_fn` deja de ser una función anidada y pasa a `functools.partial`:
con forkserver viaja **serializado** a cada proceso, y una función definida
dentro de otra no se puede serializar. Comprobado con `pickle.dumps` sobre las
dos formas. Los cuatro conjuntos de datos y el aumentado sí serializan.

`datos.cerrar_cargador` mata los procesos antes de sustituir un cargador, y
`app.py` la llama en `cargar_dataset` —antes de reasignar los tres campos— y en
`cerrar()`, después de los dos joins y **solo si el hilo de entrenamiento
murió**. ⚠️ **Usa API privada de torch y no hay otra**: `_shutdown_workers` solo
se invoca desde el `__del__` de su iterador. Por eso lleva una guarda con
`RuntimeError` que avisa si una versión futura le cambia el nombre.

#### D172 — el arranque de los procesos se paga en la carga, no en la época 1

`datos.calentar_cargador` crea el iterador y pide el primer lote;
`app.cargar_dataset` lo hace con los tres cargadores al final de la carga, y
`app.cambiar_modulo` con el aumentado al construirlo. **No ahorra ni un segundo**:
mueve unos **5.28 s** a donde la aplicación ya está bloqueada y nadie mide nada.

Sin esto, el arranque de forkserver se lo comía el primer modelo de la primera
época: **2.57 s** esperando el primer lote del cargador de entrenamiento y
**2.70 s** en el de prueba, medidos por Miguel — la misma lectura falsa que
produce I19 en la tarjeta "tiempo/época".

⚠️ **CONSECUENCIA PROPIA DE D172, que D171 no tiene**: crear un iterador consume
números del generador del cargador (`_BaseDataLoaderIter.__init__`), así que
calentar **desplaza el barajado** una posición. La misma semilla sigue dando
resultados idénticos en CPU, y en GPU salvo lo que registra **I33**, pero los
números de una corrida calentada **no coinciden** con los de una sin calentar.

#### Lo que cuesta en memoria, y la palanca que no se aplicó

Medido por Claude Code con SVHN, el conjunto más grande, en GPU y con cuatro
procesos por cargador. Pss y no RSS: el RSS cuenta entera en cada proceso la
memoria compartida.

| | procesos | Pss total | s/época |
|---|---|---|---|
| Kernel, dos cargadores | 8 | 4.64 GB | 10.46 |
| **Variantes, tres cargadores** | **12** | **6.93 GB** | 33.69 |
| Kernel con dos procesos | 4 | 3.01 GB | 14.86 |
| Variantes con dos procesos | 6 | 4.35 GB | 37.79 |

El caso peor, **6.93 GB**, cabe en los **8 GB de H5** con 1.07 GB de margen.
**PALANCA NO APLICADA**: bajar a dos procesos ahorraría 2.58 GB en ese caso y
costaría un 42 % más de tiempo por época en Kernel y un 12 % en Variantes. **Se
quedan cuatro**, decisión de Miguel.

#### Lo observado

**Miguel**, con el arnés y sin `-u`: la columna "agotar" en cero en todas las
filas y sin un solo pico (`ciclo_cargadores_20260923_091233.csv`), contra los
picos de `081156` y `083504`; con `-u`, `084001`, nunca hubo pico.

**Claude Code**, en GPU y sin ventana: la época 1 del primer modelo baja de
**7.58 s a 1.66 s**, en línea con los otros tres, y su espera del primer lote
queda en **0.013 s**. Doce paradas cronometradas con la misma semilla: la peor
**315 ms**, ninguna fuera del plazo de 2 s, contra una de **2002.9 ms** y otra de
**1607.0 ms** antes del calentamiento. `experimentos/verificar_ciclo_procesos.py`
pasa 8 de 8, con su control negativo. `verificar_55_panel4`,
`verificar_56_medicion` y `verificar_56_costo` siguen en verde, y
`benchmark.construir_loaders` funciona con 0, 2 y 4 procesos.

⚠️ **EL CONTROL NEGATIVO HUBO QUE REHACERLO, y la primera versión no verificaba
nada.** Desactivar `cerrar_cargador` daba los mismos recuentos que dejarlo: al
soltar el cargador, el recolector de CPython dispara el `__del__` de su iterador
y mata los procesos igual. El control negativo válido **retiene a propósito una
referencia** al cargador sustituido: entonces el recolector no puede hacer nada y
sin el cierre explícito quedan **cuatro procesos vivos tras salir**, frente a
ninguno con él. Lo que D171 compra no es evitar una fuga que el recolector ya
evitaba: es que el cierre ocurra **cuando se decide** y quede impreso.

#### ⚠️ Lo que este arreglo rompe, y se acepta

**Los números exactos anteriores ya no se reproducen**, y eso alcanza a las
mediciones que respaldan **D135** y **D136**: un cargador no persistente tomaba
un número del generador **en cada recorrido**, y calentar toma otro. Sus
**conclusiones** no dependen de eso —hablan de diferencias entre kernels, no de
decimales—, pero repetir aquellas corridas hoy dará otras cifras. Y la **fase 4.1
de `benchmark.py`** mide ahora unos segundos más en su primer recorrido con
procesos, así que sus medianas dejan de ser comparables con las de agosto.

---

### Etapa 5, §5.7 — Panel 4: etiquetas de mejor modelo, histograma y tabla de ranking (D173–D177) ✅ CERRADA

Un commit de código: `d9fc90e`. **Panel 4 queda completo.** A las tres pestañas
que ya tenía se le añaden dos: "Mejores", con las tres etiquetas de §10.2 y el
histograma de accuracy_test de §10.3, y "Ranking", con la tabla de §10.4. El
cálculo vive en cuatro funciones puras de `visual.py` —`sigma_estabilidad`,
`mejores_panel4`, `orden_panel4` y `finales_panel4`—, el formato en `ui.py`, y
todas las medidas y los textos en `config.py`.

#### D173 — las tres etiquetas de mejor modelo

La población son SOLO los convergidos, la misma de las tarjetas de Resumen
(D165): estas etiquetas premian un final, y un modelo que agotó las épocas o que
divergió no tiene un final comparable. La mayor accuracy_test sale del último
registro del historial y la época que se enseña es `epoca_final`; el que
convergió antes es el de menor `epoca_final`; y el más estable, el de menor sigma
poblacional de J_train en las últimas `VENTANA_ESTABILIDAD_PANEL4` épocas, que
son cinco.

Con empate se listan todos los empatados separados por comas, y también sus
épocas: dos modelos pueden empatar en accuracy y haberla alcanzado en épocas
distintas. No se desempata por id, que sería inventar que uno es mejor cuando la
cifra comparada dice que son iguales.

Los textos van en ASCII salvo las tildes, por **I17** y **D77**. Sin ningún
convergido las tres dicen "esperando", `TEXTO_ROTULO_ESPERANDO`, salvo con el
entrenamiento ya terminado, donde dicen "ninguno convergió". Las tarjetas de
Resumen no cambian.

`sigma_estabilidad` usa las épocas que haya si el historial es más corto que la
ventana. **Con la población de D173 esa rama no se ejecuta nunca** —la primera
convergencia posible es la época 10, por el docstring de
`enjambre.verificar_convergencia`, y la ventana son cinco—; existe solo para que
la función no lance ante un historial corto.

#### D174 — qué modelos entran en el histograma y en la tabla, y en qué orden

Solo los TERMINADOS, y por dos razones de las que basta cualquiera: el último
registro de un modelo activo no es su final, y su historial sigue creciendo
mientras se lee, que es la lectura que D153 evita en las miniaturas de Panel 3.
El orden va en tres tramos: los convergidos de mayor a menor accuracy_test,
después los no convergidos igual, y al final los divergentes por id.

Lo devuelve UNA sola función, `visual.orden_panel4`, y la usan las dos piezas.
Dos ordenaciones escritas por separado son dos que se pueden separar, y un
histograma y una tabla que discreparan enseñarían que el ranking depende de
dónde se mire.

#### D175 — qué números se muestran

Un no convergido enseña sus valores reales del último registro. Un **DIVERGENTE
no enseña ninguno**: su último registro puede ser la época que falló, con los
pesos ya en NaN, y escribir ese J_train sería enseñar como resultado el número
que precisamente dice que no hay resultado. En la tabla le salen guiones
—`TEXTO_ACCURACY_SIN_DATOS`, el mismo `-` de D156 y D170— y en el histograma, en
vez de barra, una marca corta sobre el eje con el texto "divergió", porque un
hueco a ras de suelo se leería como "cero por ciento". Su columna de épocas sí
lleva `epoca_final`: en qué época se rompió es un dato real. Un divergente con el
historial vacío, el que se quedó sin memoria en la época 1, atraviesa las dos
piezas sin que nada lance.

⚠️ **LOS COLORES SIGUEN EL VOCABULARIO DE ESTADO (D85) Y NO §10.3**, que pinta de
rojo tanto al divergente como al no convergido. La barra de un convergido lleva
su color de identidad; la de un no convergido, el ámbar `COLOR_NO_CONVERGIDO` con
el texto "no conv." encima; y la marca del divergente, el rojo
`COLOR_DIVERGENTE`. Juntar los dos en un color borraría una distinción que la
barra de estado de cada celda de Panel 1 sí hace.

#### D176 — dónde va, de forma PROVISIONAL

Dos pestañas detrás de las tres actuales. **La disposición la decide la pantalla
y puede moverse**; lo que no es provisional es cómo se construyen, una sola vez y
sin destruir ni recrear nada (D124, I26, D109).

El eje vertical del histograma va SIEMPRE de 0 a 100 con sus marcas, nunca
recortado al rango observado: con las barras entre 88 y 91, un eje ajustado
convertiría 0.05 puntos en media altura de panel. Encima de cada barra va su
valor con un decimal y debajo la etiqueta del modelo, completa y sin truncar
(RP06). Sin ningún modelo terminado dice "esperando".

**El alto de la lista de dibujo SE MIDE, no es una constante**, con la técnica de
`_medir_panel2`: desde el `rect_min` CONCEDIDO de la propia lista hasta el fondo
del panel, leyendo su borde superior, que depende de lo que tiene encima y no de
su propio alto, así que no hay realimentación. Se descuenta una reserva de 36 px
—`RESERVA_NOTIFICACION_HIST_PANEL4`— porque la zona de notificación de §9.4 vive
en el mismo panel por debajo de las pestañas (D44, D168) y entra en ese hueco. Si
el área no cabe, el `RuntimeError` de `geometria_panel2` y el aviso una sola vez
por medida, como en Panel 2.

La tabla son líneas de texto en fuente de ancho fijo, con sus huecos construidos
una sola vez —`FILAS_RANKING_PANEL4`, que es `MAX_MODELOS_GPU`, más la
cabecera—, igual que las tarjetas de costo (D168, D169) y **no con
`dpg.add_table`**, que obligaría a añadir y borrar filas. Son las siete columnas
de §10.4, con los estados escritos "convergido", "no convergido" y "divergente".
Solo se ve en CONVERGED; en cualquier otro estado la pestaña enseña una sola
línea, porque un orden a media carrera se lee como definitivo cuando todavía se
mueve.

#### D177 — la clave de repintado de Panel 4 lleva el estado global

`estados.app.estado` entra en la clave. El motivo está en
`app._bucle_entrenamiento`: el hilo marca terminal al último modelo dentro de
`enjambre.avanzar_enjambre`, y con eso la clave ya cambia mientras el estado
global sigue en RUNNING; el paso a CONVERGED llega con el evento "terminado", que
se publica en la vuelta siguiente porque la comprobación de `enjambre_terminado`
está al inicio, y para entonces la clave vieja ya no se mueve. Sin este campo, la
tabla podría no aparecer.

⚠️ **ESTO ESTÁ DEDUCIDO LEYENDO EL CÓDIGO, no observado en el programa**, y el
fallo sería **INTERMITENTE** y no seguro: si un fotograma drena "epoca_fin" y
"terminado" en la misma pasada de `procesar_eventos`, la clave cambia ya con
CONVERGED puesto y la tabla aparece igual. El arnés lo reproduce con **estado
simulado** —un enjambre ficticio y las transiciones a mano—, no en una corrida
del programa.

La construcción de la clave sale a `_clave_panel4`, función propia, para que el
arnés la pueda sustituir por la antigua: un control negativo que no se pueda
montar no es un control negativo. Las tres pestañas que ya existían siguen bajo
esa misma clave.

#### Lo observado

**Miguel, en pantalla y en palabras**: la tabla ocultándose al pulsar Reiniciar,
y el histograma entero con la ventana en su tamaño mínimo.

**En capturas de Miguel, leído por Claude en la web**: con el módulo Kernel y sus
cuatro modelos convergidos, las tres etiquetas, el histograma y la tabla en el
mismo orden, y la tabla apareciendo en CONVERGED. En la primera versión, la
tercera etiqueta cortada por la derecha y el histograma cortado por abajo;
enteros los dos después del arreglo. Con 10 épocas máximas, los cuatro modelos en
ámbar con "no conv.", las tres etiquetas en "ninguno convergió" y la tabla con
sus números reales.

**Las líneas finales de consola las pegó Miguel y las leyó Claude en la web**: un
cierre ordenado y sin trazas en esas líneas.

**Claude Code**: `experimentos/verificar_57_panel4.py`, 4 de 4, cada verificación
con su control negativo —la clave antigua deja la tabla oculta, y la ventana de
seis épocas mueve la sigma de 0.0157 a 0.0196—, y el programa abriendo sin `-u`.

#### Queda sin ejercitar

El divergente en pantalla —la marca roja sobre el eje y los guiones de la tabla—
y un enjambre de ocho modelos, donde las etiquetas del eje horizontal pueden no
caber.

### Etapa 5 — el selector de conjunto de datos (D178–D182) ✅ CERRADA en `1ef9425`

El desplegable de la barra global deja de ser inerte. Con él se ejercitan por
primera vez MNIST, EMNIST-Letters y SVHN dentro de la aplicación.

#### D178 — el cambio se pide en un fotograma y se hace en el siguiente

Cargar un conjunto congela la ventana unos segundos, porque los callbacks corren
en el hilo del bucle (D118). `app.pedir_dataset` solo **anota** la petición y
avisa con `MSG_CARGANDO_DATASET`, y `app.procesar_cambio_dataset` la atiende como
**primera línea del bucle**, antes de `run_callbacks`: entre el clic y la carga
se dibuja siempre un fotograma con el aviso puesto. La parada del entrenamiento
es la de `cambiar_modulo` (D120), y `MSG_BARRA_DETENIDA` sale cuando el cambio
tira épocas entrenadas, con el criterio de D120. **Sin recuperación** ante un
fallo de carga. El desplegable nace habilitado y se sincroniza contra el widget,
mostrando el conjunto pendiente mientras lo hay.

#### D179 — el carrete se repuebla al cambiar de conjunto

El disparador es el **nombre** del conjunto, no el número de clases:
Fashion-MNIST y MNIST tienen diez las dos. La lista de dibujo y su manejador
sobreviven, que es el patrón de D124; las texturas y su registro se borran y sus
alias se liberan **después** del borrado (I26).

#### D180 — los textos que dependen del conjunto se repintan

La notación de la barra global y las etiquetas y notaciones de los cinco juegos
de Panel 3, **también los cuatro ocultos**, se repintan desde la Base del
conjunto activo, con caché sobre su nombre (D95) y **sin reconstruir widgets**
(D101).

#### D181 — el conjunto de datos es el sexto campo de la firma del enjambre

Sin él, al pasar de Fashion-MNIST a EMNIST-Letters en el mismo módulo y en IDLE,
la clave de Panel 4 (D177) no cambiaba y los parámetros se quedaban los del
conjunto anterior. Va el sexto y al final porque `ui.py` lee el lado nativo por
posición.

#### D182 — el carrete de veintiséis clases se queda SIN SCROLL

**Decisión sin código.** El lado de cada miniatura encoge con el número de
clases, y las veintiséis de EMNIST-Letters **siempre caben en una fila**, también
con la ventana en su tamaño mínimo. Lo decidió Miguel mirándolo, que es como se
decide un fallo visible. Con esto queda hecha la comprobación de EMNIST-Letters
que §6.2 del plan exigía antes del Milestone 5.

#### Lo observado

**Miguel, en pantalla y en palabras**: el desplegable enseña los cuatro
conjuntos; el aviso de carga sale antes de que la ventana se quede quieta, y SVHN
es el más lento; las 26 miniaturas de EMNIST-Letters encogen y siempre caben, sin
scroll; en la pestaña "Acc y parámetros" cambian los parámetros; un cambio en
RUNNING saca el aviso de carga y después "Animación detenida".

**En una captura de Miguel, leído por Claude en la web**: con EMNIST-Letters las
seis notaciones de Profundidad terminan en `->26` y llevan `FC(128)`, y la más
larga cabe; el carrete enseña las 26 letras en una fila.

**En la consola que pegó Miguel, leída por Claude en la web**: dos cambios de
conjunto en RUNNING con Kernel, cada uno con su época abortada descartada (D30),
la parada en 1 y 4 ms, 8 procesos de carga cerrados y dos cargadores arrancados
en unos 5 s. En el primer bloque de esa consola, lanzada **sin `-u`**, el modelo
1×1 tardó 5,7 s en la época 1 frente a unos 1,6 s de los otros; Miguel no lo
reprodujo al repetir con dos kernels. Ver I12.

**Claude Code**: `experimentos/verificar_selector_dataset.py` pasa, y su control
negativo, con la firma de cinco campos, deja las dos claves **idénticas**;
`verificar_57_panel4.py` pasa 4 de 4; el programa corre 45 s sin `-u` sin ninguna
traza.

#### Queda sin ejercitar

Los textos de Panel 3 con SVHN y la ventana mínima, y el recuento de 12 procesos
de carga con el módulo Variantes.

### Cierre del Milestone 5 ✅ (2026-09-25)

El sistema completo, verificado en pantalla. Tres commits de código: el lanzador
`experimentos/provocar_m5.py` en `a2f02a4`, la imagen del mapa de Panel 1 en
`972e56c` (I34, D183) y la trasposición de EMNIST-Letters en `94ee360` (I35,
D184).

#### Verificación en pantalla

**Observado por Miguel**, con Fashion-MNIST y el módulo Kernel, salvo el gap de
accuracy, que se mira en Profundidad. Se cumplen: los conmutadores de pérdida y
accuracy y la casilla de curvas de test cambian Panel 2 sin reiniciar; el hover
cruzado entre Panel 1 y Panel 2 funciona en los dos sentidos; las tarjetas de
costo enseñan los parámetros antes de entrenar y el tiempo por época tras la
primera; el gap de accuracy es positivo en A5 (+7.1 %); la tabla de ranking sale
solo en CONVERGED y desaparece al reiniciar; en PAUSED y CONVERGED el Grad-CAM
de una época es visiblemente distinto al de otra; la línea vertical de Panel 2
sigue al deslizador temporal; y las notificaciones salen donde deben.

#### El divergente y la falta de memoria

La interfaz no permite provocar ninguno de los dos, así que se provocaron con el
lanzador `experimentos/provocar_m5.py` (`a2f02a4`), que sustituye en tiempo de
ejecución `generar_enjambre` y `paso_modelo` sin tocar el código de la
aplicación. En el módulo Kernel, el modelo 5×7 con Adam a lr=10 divergió en la
época 1 (J_train ≈ 1.4e8 en la consola), y el 1×1 se quedó sin memoria de CUDA
al empezar la época 3, con el error real del asignador.

**Observado por Miguel**: la barra inferior de las dos celdas sale roja —es la
primera vez que se ve el rojo del vocabulario de estado—; Resumen dice
"2 / 4 (2 excluidos)"; el histograma lleva dos marcas "divergió"; el ranking
pone guiones en los dos; y los dos modelos sanos siguieron hasta converger.

**Decisión sin identificador.** El modelo que muere por falta de memoria queda
fuera del rango del eje de Panel 2, como cualquier divergente (D132), aunque
sus valores sean sanos, y su curva sale recortada. Se deja así.

#### I34 y D183 — el mapa de Panel 1 se pinta con la imagen con la que se calculó

**I34.** En PAUSED o CONVERGED, al pulsar otra imagen del carrete, las celdas
cambiaban al fondo nuevo pero conservaban el mapa y el rótulo de la imagen
anterior, y solo se corregían al pasar el ratón por la rejilla; la galería ni
así. La causa: las claves de repintado de la celda y de la galería llevaban la
imagen **activa** del carrete, que cambia en el fotograma del clic, mientras
que el mapa nuevo llega un paquete después. La celda se repintaba con el fondo
nuevo y el mapa viejo, y al llegar el mapa nuevo ningún campo de la clave
cambiaba.

**D183** (`972e56c`). El diccionario de modelo gana `imagen_visual_idx`, la
imagen con la que se calculó lo último aplicado del canal visual, que escribe
`app._aplicar_paquete`. Las dos claves y el fondo de cada celda la usan en
lugar de la activa: tras un clic, cada celda sigue con la imagen vieja y su
mapa hasta que llega el paquete, y entonces cambia entera.

**Observado por Miguel**: el fallo, antes del arreglo, y el arreglo, en
pantalla.

#### I35 y D184 — EMNIST-Letters se traspone al cargar

**I35.** Con EMNIST-Letters, las letras del carrete, de las celdas y de la
galería salían giradas 90° y en espejo: EMNIST guarda cada imagen traspuesta
respecto a MNIST, y torchvision la entrega tal cual.

**D184** (`94ee360`). La rama de EMNIST-Letters de
`datos._cargar_torchvision` antepone `datos._trasponer_emnist` a su transform,
así que el entrenamiento y todo lo que se dibuja ven la letra derecha, con un
cambio en un solo sitio. `norm_cache.json` sigue valiendo, porque trasponer no
cambia la media ni la sigma.

**Observado por Miguel**, antes y después del arreglo.

#### I36 — "TalleCNN no responde" al arrancar, ABIERTA

Desde el 2026-09-24, al arrancar, GNOME muestra "TalleCNN no responde" con la
ventana negra. **Inferido, no medido**: `app.arrancar()` bloquea el bucle de
dibujo antes del primer fotograma, y ahora tarda más de unos 5 s, que es cuando
GNOME avisa. Se decide después del cierre: primero se mide cada fase de
`arrancar()`; si ninguna pasa de 5 s, el arranque se parte en fases con un
fotograma entre ellas.

#### Queda sin ejercitar

El aviso "Descargando…", que solo sale la primera vez que se descarga un
conjunto de datos. Usa el carácter único de puntos suspensivos, y no está
comprobado que la fuente lo tenga (I17).

### I36 cerrada (D185) ✅ (2026-09-25)

"TalleCNN no responde" al arrancar, con la ventana negra. Código en `f240d0b`.

**Medido por Claude Code con dos arneses de un solo uso**, sin `-u` y sin
versionar. El plazo de GNOME es de 5000 ms (`org.gnome.mutter
check-alive-timeout`). El primer arnés cronometró cada fase entre
`show_viewport` y el primer fotograma: todo el arranque suma menos de 1 s salvo
`app._calentar_cargadores`, que es lo que pasa del plazo. El segundo midió cada
cargador por separado: `loader_train` tarda entre 2.95 y 3.14 s y `loader_test`
entre 3.09 y 3.17 s. El calentamiento entero tarda entre 5.2 y 6.3 s según la
sesión.

**D185 — un fotograma entre fases de la carga.** `app.arrancar`,
`app.cargar_dataset`, `app._calentar_cargadores` y
`app.procesar_cambio_dataset` reciben una función opcional, `entre_fases`, que
`cargar_dataset` llama después de preparar los cargadores, de construir los
lotes de medición, de generar el carrete y de calentar cada cargador.
`main.py` les pasa `_fotograma_intermedio`, que **solo dibuja** un fotograma:
no ejecuta callbacks ni sincroniza la interfaz, así que un clic hecho durante
la carga espera en la cola hasta la primera vuelta del bucle y ningún callback
toca el motor a media carga. `app.py` sigue sin importar Dear PyGui. El tramo
más largo sin contestar a GNOME queda en unos 3.2 s en esta PC.

**Observado por Miguel**: el aviso de GNOME ya no sale al arrancar y la carga
va bien; un clic en "Entrenar enjambre" durante el arranque se ejecuta al
terminar la carga; y cerrar la ventana a media carga termina limpio. El
segundo punto comprueba la premisa de la que depende D185 y que hasta ahora
estaba sin escribir: con la gestión manual de callbacks (D118),
`dpg.render_dearpygui_frame()` no ejecuta callbacks por sí sola.

#### Queda sin ejercitar

La fase de obtener el conjunto de datos con EMNIST-Letters no está medida. En
una máquina más lenta, el margen de unos 1.8 s podría no bastar; la
alternativa, descartada por ahora, es calentar los cargadores en un hilo
aparte.

### Etapa 6 — el dado de la semilla (D187–D188) ✅ CERRADA en `9e1ae8e`

#### D187 — el dado solo actúa en IDLE

En IDLE elige una semilla nueva entre `SEMILLA_MIN` y `SEMILLA_MAX`, rehace y
calienta los cargadores y regenera el enjambre: cambian la inicialización y el
orden de los lotes. La semilla sirve para planear experimentos, no para
cambiarla a mitad de uno: fuera de IDLE el dado se dibuja deshabilitado y el
callback no hace nada (I27). Tras un experimento se pulsa "Reiniciar" y luego
el dado. La carga va un fotograma después del clic, como el cambio de conjunto
de datos (D178), y no rehace el carrete ni los lotes de medición, que no
dependen de la semilla. La parte de los cargadores salió de `cargar_dataset` a
`_preparar_cargadores`.

#### D188 — el subconjunto de medición no depende de la semilla

`crear_lotes_medicion` recibe siempre `SEMILLA_DEFECTO`, como ya decía el
comentario de D167; el código le pasaba `motor.semilla`. Es el instrumento de
medida: si cambiara con el dado, parte de la diferencia entre dos corridas
vendría de medir con otras imágenes.

#### Lo observado

**Miguel, en pantalla**: al pulsar el dado sale el aviso de carga, y el dado
solo está habilitado cuando no hay ejecución.

**Claude Code**, con un arnés de un solo uso en CPU, sin versionar: con una
semilla nueva cambian las etiquetas del primer lote; con la misma semilla,
control negativo, no cambian.

#### Queda sin ejercitar

El dado con el módulo Variantes, donde se calientan tres cargadores.

### Etapa 6 — el programa comprueba lo que necesita (D189) ✅ en `9905b8d`; scipy en `61defa6`

#### D189 — correr con lo que hay y avisar de lo que falta

Antes de abrir la ventana, `main.main()` comprueba la versión de Python y los
paquetes sin los que no hay interfaz (`requisitos.py`, sin importarlos),
prueba la GPU con un cálculo real y cae a la CPU si falla, y clasifica cada
conjunto de datos por sus archivos en disco en listo, descargable o no
disponible (`datos.disponibilidad`, sin construirlo). Si el conjunto de
arranque no se puede cargar, se arranca con el primero que esté listo. Al
elegir en el desplegable un conjunto al que le falta un paquete, o cuya
descarga falla, se avisa y la aplicación queda como estaba.

Modifica D178: el conjunto se obtiene antes de detener el entrenamiento, de
escribir su nombre y de cerrar los cargadores, así que un fallo ya no deja la
aplicación a medias. Los fallos no previstos, también el de un conjunto que ya
estaba en disco, siguen cerrando con la traza.

La consola habla al usuario en español llano y sin trazas (los
`TEXTO_CONSOLA_*` de `config.py`). El aviso "Can't initialize NVML" de torch se
silencia porque la prueba real de la GPU ya decide. Las líneas de diagnóstico
([D171], [estado], [semilla], [cierre]) se quedan; un modo de diagnóstico
aparte queda para una versión posterior.

Como `main.py` ya no importa torch al nivel del módulo —sus imports pasan
dentro de `main()`—, el servidor de forkserver precarga `datos`, para que los
procesos de carga no importen torch cada uno.

#### Lo observado, en la Victus con Linux

**Miguel, en pantalla y en la consola**:

- Sin scipy: el resumen de la consola dice que SVHN no está disponible y da el
  comando; al elegirlo sale el aviso, el desplegable vuelve al conjunto que
  había y se sigue entrenando.
- Sin red y sin `test_32x32.mat`: "No se pudo descargar SVHN · ver consola", la
  aplicación como estaba, y en la consola la explicación con el error en una
  línea.
- Con red: "Descargando SVHN..." (tres puntos ASCII, I17) y la carga termina
  bien.
- Calentamiento de los dos cargadores al arrancar, con la precarga: 1.46–1.50
  s.
- scipy faltaba en `environment.yml` desde siempre; en la PCU se había
  instalado a mano.

#### Queda sin ejercitar

La caída a CPU cuando la GPU no calcula, la sustitución del conjunto de
arranque y todo D189 en Windows.

### Etapa 6 — la Victus con Linux (§6.3, primera plataforma)

**Miguel, en pantalla y en la consola**:

- Entorno recreado desde `environment.yml` fijado: torch 2.5.1+cu121 por pip,
  scipy 1.17.1.
- `nvidia-smi` falla ("Driver/library version mismatch") y torch avisa "Can't
  initialize NVML", pero la GPU calcula: con SVHN y el módulo Kernel —cuatro
  modelos, 1×1, 3×3, 5×5 y 5×7—, tres épocas, 1.2–1.4 s por época y modelo en
  GPU y 5.4–7.6 s con `CUDA_VISIBLE_DEVICES=""`. Una época de cuatro modelos en
  CPU suma unos 26 s, lejos del umbral de 3 minutos de §6.5 del plan.
- Con la misma semilla, GPU y CPU no dan el mismo resultado: el 1×1 llegó a
  29.6 % en GPU y a 35.3 % en CPU tras tres épocas; los demás difieren en menos
  de un punto. La semilla fija la inicialización y el orden de los lotes, no el
  orden de las operaciones en coma flotante de cada dispositivo.
- SVHN, Kernel 3×3 y 5×5, 30 épocas: J_train baja a 0.001 y 0.028; J_test tiene
  su mínimo hacia la época 5 (≈0.68) y sube hasta 1.63 y 1.84, mientras
  acc_test se queda en 82.4 % y 82.2 %. Los dos terminan "no convergido"
  porque J_test nunca cruza J*. Es sobreajuste visible con 10 000 imágenes de
  entrenamiento, y una muestra de que la pérdida mide confianza y la accuracy
  solo acierto. Posible riesgo pedagógico: "no convergido" con 82 % puede
  leerse como "falló". Sin identificador hasta que Miguel decida.

## NOTAS DIFERIDAS (afectan a Etapas 4–5)

- ✅ **[§3.2] CERRADA en `c716ac7`.** El docstring de
  `enjambre._enjambre_variantes` decía que `usar_aug` "aún no tiene efecto" y
  ahora dice lo contrario: `avanzar_enjambre` lo consume para elegir cargador. De
  paso queda escrita ahí la incidencia del cargador aumentado (**I32**), que es
  donde la necesita quien lea esa función.
- ✅ **[§4.5] CERRADA en `c716ac7`: los dos arneses desfasados, reparados.**
  `experimentos/verificar_42c2.py` pasa 9 de 9 hipótesis más su regresión. Los
  cuatro casos que caían por la época inspeccionada (D114) —W2, W3, W4 y W7— se
  levantan con UNA línea en `montar_escena`, que fija `motor.epoca_inspeccionada`
  junto a la época global; y W6, que ya caía desde D76, compara la `ClaveVisual`
  que viaja en vez de un token entero suelto. Se corrigieron también su subtítulo
  y su línea "ROTO SI", que describían un mecanismo desaparecido: un arnés cuyo
  texto miente es peor que uno caído, porque el caído se ve al correrlo. Además
  **sale ya con código distinto de cero cuando algo falla** — antes calculaba el
  veredicto global y no lo usaba para salir.
- ✅ **[§4.5] La sospecha sobre `verificar_carrera_snapshots.py` queda RESUELTA, y
  era cierta A MEDIAS.** La mitad que perdía cobertura era **C2**: con la época
  inspeccionada en cero, el recorte elegía siempre la clave 0, que el hilo
  escritor de la prueba no toca, así que la ventana de lectura de (a2) no podía
  alcanzarse ni aunque alguien revirtiera la copia de D58. **C3 no la perdía**: su
  trampa se dispara en el PRIMER acceso al diccionario vivo, sea cual sea la
  clave, y lo que la mantiene sin disparar es `dict.copy()`, que copia sin pasar
  por `__getitem__`. La misma línea que arregla el otro arnés —fijar la época
  inspeccionada en `montar_escena`— le devuelve a C2 su ventana, y la evidencia es
  la sonda del propio arnés: las claves elegidas pasan a ser `{24: 10, 25: 44,
  26: 13, 27: 9, 28: 7, 29: 15, 30: 1502}`, las volátiles que el escritor borra y
  reinserta. Sigue en 4 de 4, con el defecto declarado AUSENTE.
- ✅ **[§4.6] CERRADA en `c716ac7`.** El comentario de `config.RESERVA_CARRETE` ya
  no dice que §4.6 lo medirá: deja constancia de que el valor está **confirmado
  por observación de pantalla y no medido con instrumento**. Lo mismo se hizo con
  `config.ANCHO_ROTULO_EPOCA`, los 140 px del rótulo, separando lo confirmado —que
  el rótulo cabe— de lo que sigue **sin medir** —que una anchura de −140 deje de
  verdad 140 px libres—.
- **[§4.6] La cifra de ~4 MB por entrada del carrete no cuadra.** Aparece en el
  plan, en dos notas de este archivo y en un comentario de `app.cargar_dataset`.
  Con 50 candidatos por clase salen unos **0.15 MB** por clase en Fashion-MNIST
  (50 × 1×28×28 × 4 bytes) y unos **0.6 MB** en SVHN (50 × 3×32×32 × 4 bytes).
  **Cálculo de Claude en la web, hecho a mano sobre las formas de los tensores; no
  medido en la máquina.** ✅ **CERRADA**: el plan se corrigió en su commit, y el
  comentario de `app.cargar_dataset` en `c716ac7`, con la cifra nueva y su
  procedencia escrita al lado — que es lo que le faltaba a la anterior.
- **[§4.0] Deuda de código NUEVA: el comentario de `app.cargar_dataset` cita
  `datos.py` POR NÚMERO DE LÍNEA en dos sitios** (`datos.py:274` y `datos.py:314`).
  Es la incidencia de las citas obsoletas (**I18**) y lo que CLAUDE.md prohíbe
  para referencias durables, que se anclan por símbolo o por hash. No entró en
  `c716ac7` a propósito: reanclarlas no es corregir un texto falso, es un cambio
  que hay que verificar, y aquello era limpieza de textos.
- **[§3.1/§9.2] La marca que aparece un instante al pulsar una casilla inerte NO
  es un caso de I27.** En I27 el control **cambia de valor** bajo el dedo; en la
  casilla el valor no cambia.
- **[§4.3.c] El segmento verde de la barra de estado, MEDIO confirmado.**
  Verificado contra el código: `visual.color_barra_modelo` tiene cuatro entradas,
  **lanza** ante cualquier otro estado —no hay color por defecto por el que
  colarse— y su único verde es `COLOR_CONVERGIDO`; y en el módulo Kernel los tres
  colores de identidad son azul, naranja y violeta, así que ahí no hay otro verde.
  Sigue sin verificar que lo visto en aquellas capturas fuera la barra de estado y
  no otra cosa de la celda: eso solo lo puede decir quien miró. El rojo y el
  magenta siguen sin observarse.

- **[§3.1, sin investigar] La ventana se abrió a 1100 de ancho pidiendo 1280.**
  Al verificar D105, `main.py` abrió la ventana a 1100×800 con `ANCHO_DEF` en
  1280 y `ALTO_DEF` en 800, en una pantalla de 1920×1080: el alto salió bien y
  el ancho no. Las corridas anteriores de la misma sesión habían pedido 1100 a
  propósito. No está establecido que sea un defecto.
- ⚠️ **[§4.4] Los dos cargadores levantan y desmontan procesos, y lo hacen DOS
  veces por época.** `datos.crear_dataloaders` construye `loader_train` **y**
  `loader_test` con el mismo `num_workers` —4 en GPU— y **ninguno de los dos
  lleva `persistent_workers`**, que por omisión es `False`. Así que cada época
  levanta cuatro procesos para entrenar, los desmonta al agotar el iterador,
  levanta otros cuatro para evaluar y los vuelve a desmontar: **cuatro
  operaciones de proceso por época, no una**. Es **el volumen del problema de
  I12** — el hilo de entrenamiento es sordo a la parada mientras cualquiera de
  esas construcciones está en marcha, porque la guarda de D19 vive dentro del
  bucle de lotes. **No se arregla aquí**: `persistent_workers=True` toca el
  motor y §4.4 era dibujo. Anotado para que se decida junto con I12 y no antes.
- ⚠️ **[§6.3, portabilidad] Lo que se le pasa al cargador como
  `worker_init_fn` NO es serializable.** `datos._target_emnist` está a nivel de
  módulo **y su docstring dice por qué**: *«debe ser picklable para
  `num_workers>0` bajo 'spawn' (Windows/macOS)»*. El razonamiento es correcto y
  el archivo lo tiene escrito. Pero **`crear_dataloaders` no lo aplica a la
  otra función que cruza la misma frontera**: lo que recibe `worker_init_fn` es
  `_init_fn`, una función **LOCAL definida dentro de `crear_dataloaders`** que
  envuelve a `_worker_init_fn` para inyectarle la semilla, y una función local
  **no es picklable**. Bajo `fork` —Linux— no se nota, porque los hijos heredan
  el espacio de memoria y nada se serializa. Bajo `spawn` **reventaría al
  arrancar el primer worker**. **Ancla al paso de portabilidad (§6.3) del
  Plan**, que es donde el proyecto se plantea Windows. **Corrección cuando se
  toque**: `functools.partial(_worker_init_fn, semilla_base=semilla)`, que sí
  es serializable, o un objeto con `__call__`. **Por qué es una nota y no una
  incidencia**: hoy no hay ningún camino que la ejecute, y el proyecto declara
  Pop!\_OS y Ubuntu como plataforma. Lo que la hace anotable es que **el
  archivo ya conoce la regla y la aplica en un sitio y no en el otro**, que es
  la clase de asimetría que nadie vuelve a mirar.
- ⚠️ **[§4.3] La caché de idempotencia de `ui.sincronizar_*` no sobrevive a la
  destrucción de widgets.** `sincronizar_controles` y `sincronizar_notificacion`
  recuerdan el último valor aplicado para no llamar a `dpg` 60 veces por
  segundo (D44). **Hoy no puede fallar**: `ui.recalcular_paneles` solo hace
  `configure_item`, nunca `delete_item`, y los cuatro tags (`btn_principal`,
  `btn_reiniciar`, `txt_notif`, `grp_notif_cw`) viven toda la sesión. **§4.3 y
  §4.4 crean y destruyen widgets**, y entonces un widget reconstruido nacería
  con su valor por defecto mientras la caché sigue creyendo haber pintado el
  anterior: el sincronizador se saltaría la escritura y la UI quedaría
  desfasada **sin ningún error visible**. Es el modo de fallo mudo, el peor de
  detectar. **Mitigación propuesta**: que `construir_panel3_controles` y
  `construir_zona_notificacion` invaliden la caché al construir, que es el
  único punto que sabe con certeza que los widgets son nuevos.
- ⚠️ **[§4.3] Asimetría de sincronización dentro de Panel 3.**
  `slider_epocas_max` se autocorrige por callback (`ui.cb_epocas_max_soltar`),
  mientras que `btn_principal` y `btn_reiniciar` se sincronizan por frame
  (D44). Dos disciplinas distintas para tres widgets del mismo panel. **No es
  un defecto** —ambas funcionan— sino deuda de coherencia: quien añada el
  cuarto widget no tendrá una regla que seguir. Decidir en §4.3 cuál de las dos
  es la disciplina del proyecto.
- ⚠️ **SIN VERIFICAR: que el slider VUELVA a su valor anterior al ignorarse el
  cambio.** La *notificación* de cambio ignorado durante el entrenamiento sí
  está confirmada (`MSG_CAMBIO_IGNORADO`, observada apareciendo y caducando).
  El salto de vuelta del slider a su valor previo **no se observó** en ninguna
  corrida. Son dos comportamientos distintos y solo uno tiene evidencia;
  anotarlos juntos sería dar por probado lo que no se miró.
- **Convención de inventarios previos a un renombrado**: buscar el **NOMBRE
  DESNUDO**, no el nombre seguido de paréntesis. Un patrón con paréntesis
  (`notificar\s*\(`) encuentra las *llamadas* y pierde los pasos del símbolo
  **COMO VALOR**. Se perdió `app.py:80`
  (`notificar_descarga=estados.notificar`) en la primera corrida del inventario
  de D44 — y era justamente el uso peligroso, el que metía una función que
  tocaba `dpg` dentro del motor de datos. El uso que hay que encontrar antes de
  mover un símbolo es precisamente el que no se parece a una llamada.

- ⚠️ **Historiales de longitud desigual**: un modelo muerto por OOM o
  divergencia se detiene antes que el resto. Panel 2 debe manejar
  curvas de distinta longitud. Además, Panel 4 calcula "tiempo/época"
  como media de las últimas 3 épocas — un modelo que muere en la época
  1 o 2 rompe ese cálculo. **Caso real medido en el cierre de M3, más
  extremo que el anticipado**: un modelo que muere por OOM en su primer
  intento queda con `epoca_final=0` y `len(historial)=0` — no con 1 o 2
  épocas. Panel 2 tendría que dibujar una curva sin ningún punto, y
  Panel 4 no tiene ni una época sobre la que calcular tiempo/época.
- ⚠️ **Colisión `accuracy_train` / "gap acc" de Panel 4**: `paso_modelo`
  calcula `accuracy_train` sobre un solo batch (n=64, σ ≈ 3.8 puntos
  porcentuales). La spec §10.1 muestra una tarjeta
  "gap acc = acc_train − acc_test" con ejemplos de +2.1% vs +8.4%,
  valores indistinguibles del ruido con n=64. En Etapa 5 hay que
  decidir: evaluar `accuracy_train` sobre un subconjunto fijo de ~2000
  imágenes, o retirar la tarjeta de gap.
- ⚠️ **Slider de épocas máximas no cumple `TalleCNN_Plan.md:372`**, que lo
  especifica como rango 10–100, paso 5, y "default según dataset". El
  slider real es 10–1000 con default único. A 1000 épocas el peor caso de
  EMNIST/filtros en CPU son ~954 min. El "default según dataset" es una
  decisión de diseño no tomada. Resolver en Etapa 5, no ahora.
- ⚠️ **[Etapa 6, portabilidad] El manejo de OOM está verificado SOLO en
  CUDA.** La guarda de `avanzar_enjambre` busca la cadena "out of memory"
  en `str(e)`, y en CPU el asignador de PyTorch (`DefaultCPUAllocator`)
  produce un mensaje distinto que probablemente NO contiene esa cadena;
  en algunos casos la excepción puede ser `MemoryError`, que el
  `except RuntimeError` no captura en absoluto. Si se confirma, en CPU la
  excepción se propagaría y caería el enjambre entero — y CPU es el
  criterio de aceptación del proyecto (§3.5). **NO MEDIDO**: es una
  hipótesis, barata de comprobar forzando un OOM en CPU. Objetivo real:
  Victus con 16 GB.
- ⚠️ **Carrera fin/parada: `('terminado',)` drenado ya en PAUSED.** Si el
  usuario pulsa "Detener" en el instante entre el `put` de `terminado` y
  el drenaje, `estados.converger()` guarda por RUNNING y es un no-op: la
  app queda en PAUSED con el enjambre acabado. `app.detener()` cierra la
  ventana normal drenando la cola ANTES de transicionar, así que solo
  queda el caso del render loop drenando justo en medio. No degenera:
  la comprobación de `enjambre_terminado` al INICIO del `while` hace que
  un "Continuar" posterior emita `terminado` otra vez en vez de entrenar
  una época fantasma. Revisar en Etapa 5.
- ⚠️ **Lista de módulos válidos duplicada**: `('kernel','filtros',
  'profundidad','pooling','variantes')` aparece como literal en
  `benchmark.py:MODULOS` y como claves de `enjambre.py:_DESPACHO`, sin una
  constante única en `config.py`. §4.0.b solo añadió `MODULO_DEFECTO`
  (verificado contra la lista existente); unificar en una
  `MODULOS_VALIDOS` queda pendiente para cuando se toque alguno de esos
  dos archivos.
- ⚠️ **Nombres de clase inexistentes en el código**: la spec los tabula para
  los cuatro datasets en la tabla de §7.4 (entonces `spec:503`, hoy `:525`)
  — Fashion-MNIST: Camiseta, Pantalón, Jersey, Vestido, Abrigo, Sandalia,
  Camisa, Zapatilla, Bolso, Botín — y §7.2 los exige en pantalla
  ("Zapatilla 94.2%"), pero
  `grep -rn "Camiseta\|Zapatilla\|NOMBRES_CLASES" --include=*.py .` → **0
  líneas**: no existen en ninguna parte del código. `app.py:91` pone
  `etiquetas_carrete = list(range(n_clases))` — índices, no nombres.
  **Decisión tomada**: van a `config.py` como dict por dataset, con la misma
  forma que `ARQUITECTURA_BASE_POR_DATASET` (clave = nombre del dataset,
  valor = lista de `n_clases` nombres en orden de índice). **Se crean en
  §4.3, no antes**: §4.1.b vuelca el PNG sin rótulo de clase, así que no los
  necesita. Bloquea §4.3, no §4.1.b.
- ⚠️ **El instrumento del inventario por nombre desnudo no se corrigió.**
  `V1.a` de `experimentos/verificar_42c_supuestos.py` **sigue usando el patrón
  viejo** y por tanto omite el paso de `estados.notificar` **como valor**
  (`notificar_descarga=estados.notificar`, en `app.cargar_dataset`). La
  convención está documentada más arriba en esta misma sección, pero **la
  convención se escribió y el instrumento no se tocó**, que es justo la forma
  en que una lección se pierde. Ese punto de llamada **hoy es legítimo**: tras
  D44, `notificar` solo escribe estado y no toca `dpg`, así que no hay nada
  que corregir en producción — lo que falta corregir es la prueba.
- **Política de trailers en commits: RESUELTA como D53** (§4.2.c.2). Deja de
  ser cabo suelto y pasa a norma del proyecto.
- ⚠️ **Mediciones de `V4` sin salida localizable: NINGÚN rango cuenta como
  evidencia hoy.** Son **dos casos distintos** y conviene no confundirlos.
  **(1)** El rango **0.5–1.3 s**, atribuido a `V4`, **sí está en disco**:
  vive dentro del docstring de `estados.actualizar_notificacion`, en
  producción. Ese es el problema real, porque forma un **bucle** — una
  medición sin salida guardada, alojada en un docstring, que después se cita a
  sí misma como corroboración. **(2)** El rango **0.4585–0.4686 s** **no
  aparece en ningún archivo del repo** (`grep` sobre `*.py` y `*.md` → 0
  líneas): existe solo en conversación. Ahí no hay bucle, hay una cifra citada
  sin fuente localizable, y se registra para que no reaparezca como evidencia.
  **(3)** Lo que agrava los dos: `v4()` es explícitamente **una sola corrida**
  e imprime **un único número** con `.4f`. "Tres mediciones" es **incompatible
  con el instrumento tal como está escrito** — exigiría tres ejecuciones cuyas
  salidas nadie guardó. Esto lo mueve de "falta un log" a "el número no pudo
  salir de ahí". **Hasta que se localicen esas salidas o se vuelva a medir con
  un instrumento que repita y agregue, ninguno de los dos rangos cuenta como
  evidencia — y especialmente el de producción**, porque su presencia en un
  docstring le da una apariencia de respaldo que no tiene.

### ⚠️ Nota de revisión pendiente (§3.6) — no perder

**Revisar `N_TRAIN_DEFECTO` y las épocas máximas tras la primera
experimentación real con la configuración nueva.** Dos incógnitas acopladas
que solo se resuelven entrenando:

- **(a) Menos pasos de gradiente por época.** Con train de 10 000, cada época
  tiene 156 batches en vez de 938: seis veces menos actualizaciones. El
  criterio de convergencia cuenta **épocas**, no pasos, así que las curvas
  pueden tardar más épocas en aplanarse. 30 épocas podrían quedarse cortas
  donde con el train completo sobrarían.
- **(b) Interacción con `DIV_J_ABS_FACTOR`.** §3.5 Fase 5 encontró que lo que
  sube J₀ es tener pocos batches por época, no la complejidad del dataset. El
  margen se estrecha al recortar el train — sigue holgadísimo (×14.5 con
  2 000 imágenes) y la relación es monótona, pero conviene tenerlo presente si
  alguna vez se recorta más.

### Notas para Etapa 5 — comunicación de tiempos al usuario

La decisión de no diseñar para hardware modesto obliga a que el programa sea
explícito al respecto. Tres elementos:

- **Estimación de tiempo ANTES de arrancar el enjambre**, calculada con los
  datos del benchmark y la configuración elegida. La espera debe ser una
  decisión informada, no una sorpresa.
- **Progreso visible por época en Panel 3.** En máquinas lentas es la
  diferencia entre "va lento" y "se colgó".
- **Los requisitos del README, accesibles también desde la app.**
- ⚠️ **La interfaz no muestra el cap del enjambre.**
  `config.max_modelos_enjambre()` recorta el número de modelos según el
  hardware (4 en CPU, 8 en GPU), pero **eso no aparece en pantalla**: el
  estudiante ve menos celdas de las que el módulo define y no tiene forma de
  saber si faltan por diseño del módulo o por su máquina. Es la misma clase de
  problema que los otros dos puntos de esta lista — una decisión del programa
  que el usuario padece sin verla.
  **✅ RESUELTA en `e561252`** (D103, D104): la barra global muestra el
  dispositivo y el recorte, y las casillas de Panel 3 nacen marcadas según él.
  ⚠️ **Acotado**: resuelta en la barra global y en Panel 3. La rejilla del
  enjambre, por su cuenta, sigue sin decir que faltan celdas por el hardware.

### Notas para §3.7 (calibración) — RESUELTA en §3.7

- ⚠️ **Calibración conjunta de `CONV_J_UMBRAL` y `CONV_TOL_ACC`**: son las
  dos perillas del mismo criterio y, por el telescopaje, ambas operan
  sobre una ventana de 5 épocas, no por época. Escalas efectivas:
  `5·CONV_J_UMBRAL` y `5·CONV_TOL_ACC`. Con los valores de entonces la
  tolerancia de accuracy era de **2.5 puntos porcentuales sobre 5
  épocas** — laxa: detectaría un colapso severo, no un sobreajuste
  gradual. Si se quiere que `cond2` muerda, `CONV_TOL_ACC` baja a 0.001
  (→ 0.5 pp sobre la ventana). Decidir con datos reales del módulo
  Filtros.
  **Desenlace (§3.7)**: los datos ya existen — en las 4 corridas de
  calibración/validación, `cond2` resetó el contador de convergencia
  **1 vez** (×4 de Filtros/Fashion-MNIST, época 18, el modelo
  sobreajustado) y **0 veces** en las tres corridas de validación. Se
  mantuvo `CONV_TOL_ACC = 0.005` sin bajar a 0.001: no hay evidencia de
  que `cond2` esté fallando — dispara donde debe, solo que es raro.
- **Nota empírica de la batería de §3.4**: con una curva de descenso
  realista (2.30 → 0.30), la convergencia se marcó en la época **15**,
  no en la 10. La frontera teórica de la época 10 es una cota inferior
  que solo se alcanza con un historial artificialmente plano desde el
  inicio.

### Hallazgos del diagnóstico de orden (B03 / I10)

- Verificado que el train está intercalado en los **cuatro** datasets, así
  que el recorte `Subset(range(10000))` de `preparar_loaders` es sano:
  26/26 clases en los primeros 10 000 de EMNIST, ~385 por letra; el peor
  índice de primera aparición en train es 52 (SVHN). Se comprobó por
  sospecha explícita de que el recorte pudiera truncar EMNIST a dos
  letras; no ocurre.
- ⚠️ **Aviso ligado a la decisión de operación pendiente "recortar también
  el test"** (punto 3 de las decisiones de operación pendientes): sobre el
  test de EMNIST, `Subset(range(N))` NO submuestrea, **trunca por
  clase** — con `N=10000` el test quedaría con ~13 de 26 letras. Si esa
  decisión se toma, el recorte del test debe ser estratificado o por
  permutación, nunca `range(N)`.
- El muestreo por `n_muestra` fijo repartía candidatos de forma desigual
  entre clases dentro del mismo dataset: en Fashion-MNIST, de 39
  (clase 5) a 65 (clase 2) en los primeros 500, un rango de ×1.67. El
  centroide de unas clases se estimaba con 40% menos evidencia que el de
  otras, de forma invisible. El cupo por clase lo iguala.
- Costo del escaneo, medido: EMNIST 3.05 s y 20050 lecturas
  (= 20000 + cupo); los otros tres entre 0.09 y 0.20 s con 583–856
  lecturas. El costo es íntegramente escaneo — centroides y selección no
  son medibles. Se ejecuta una vez por cambio de dataset, no por época.
  Ruta conocida si en Etapa 4 el stall molesta, por orden de
  preferencia: caché del carrete por dataset, generarlo en el hilo
  asíncrono, o índice de etiquetas rápido aplicando el
  `target_transform` del dataset (ahorraría los 3 s, a cambio de
  acoplarse a atributos internos).
- Nota para Etapa 4: `generar_carrete` devuelve `stack[i]`, una vista que
  mantiene vivo el tensor de los 50 candidatos de esa clase (~4 MB en el
  peor caso; ⚠️ no cuadra, ver las notas diferidas, §4.6). Irrelevante hoy; un `.clone()` lo libera cuando el carrete
  se conserve durante toda la sesión.
- Revisada _dataset_en_cache() por sospecha de falso negativo en
  EMNIST-Letters (estructura anidada en EMNIST/raw/, no en el primer
  nivel). Descartado: any(carpeta.iterdir()) cuenta a raw/ como
  entrada válida sin importar su contenido, así que detecta bien el
  caché en los 4 datasets — MNIST y Fashion-MNIST tienen la misma
  estructura anidada y también se detectan bien. Nota sin medir: la
  misma heurística es un falso positivo latente si raw/ existe vacía
  o a medio descomprimir (descarga interrumpida) — no observado, no
  accionable hoy.
- obtener_dataset() construye el dataset dos veces (transform_base y
  transform_norm); en MNIST/Fashion-MNIST, donde mu/sigma ya están
  hardcodeados, la primera construcción es trabajo descartado — mide
  ~0.056 s de ~0.12 s totales por llamada. Ocurre una vez por dataset
  por sesión, no por época; irrelevante frente al costo del enjambre.
  No se abre subtarea; limpieza legítima si se toca esa función por
  otra razón.
  **Ampliación — el total por carga, contado de verdad** (tarea de
  desbloqueo mu/sigma): lo de arriba describe las **dos** llamadas internas
  de `obtener_dataset` (`datos.py:111` y `:121`) y es correcto tal cual. El
  total por carga del motor es mayor, porque `obtener_dataset` se invoca
  **dos veces**: una en `app.cargar_dataset` (`app.py:65`) y otra dentro de
  `preparar_loaders` (`datos.py:314`). Son, por tanto, **4 llamadas a
  `_cargar_torchvision` por carga**, y **5 con el módulo Variantes**, que
  añade UNA más en la rama de aug (`datos.py:333`) — una, no dos: esa rama
  construye solo el train aumentado.
  ⚠️ **El informe de la auditoría posterior a §4.1.a citó "6 en
  Variantes"**, cifra producida de vista y no contada. Son 5. El conteo
  quedó verificado por grep al reescribir el comentario de
  `app.cargar_dataset` en esta tarea, y ese comentario lleva el mismo
  número que esta nota, a propósito: si vuelven a divergir, uno de los dos
  se contó mal otra vez.
- El benchmark de §3.5 proyectó todo el peor caso sobre 50 épocas, pero
  el motor corría con `epocas_max=200` por defecto (`estados.py`). El
  costo real de la app era ~4× el proyectado y el desajuste no se
  detectó porque benchmark y motor nunca se compararon en ese
  parámetro. Detectado al aplicar la decisión de operación 2 en el
  cierre de M3.

### Deuda de §4.2 (de §4.1.a)

- ⚠️ **Assert de coherencia D26 fuera de producción**: `len(convs) ==
  len(arquitectura["filtros"])` vive SOLO en `experimentos/verificar_gradcam.py`
  porque `TalleCNN` no guarda `self.arquitectura` como atributo y
  `gradcam.py` no debe recibirla (rompería la frontera de capas — ver
  imports permitidos de §4.1.a). Producción queda sin esa guarda. El
  llamador de §4.2 sí tiene `modelo_dict["arquitectura"]` a mano: ahí es
  donde toca reinstalarla.
  **Decisión tomada — D42 (§4.2.a)**: excepción explícita `RuntimeError`, no
  `assert`, capturada por modelo, alojada donde se reconstruye el clon desde
  snapshot. Se implementa en §4.2.b — todavía no está en producción.
- ✅ **RESUELTO** — *era*: "`feature_maps_conv1`/`feature_maps_conv2` de
  `enjambre._crear_modelo` contradicen D26 (N va de 1 a 3, no siempre 2):
  convertir a lista en §4.2 cuando se empiece a escribir en esos campos. No
  se toca en §4.1.a — fuera de su alcance (solo `gradcam.py` y el arnés)."
  **Resuelto en §4.2.a, D43**: sustituidos por una única lista `feature_maps`
  de longitud variable, más `feature_maps_epoca` como hermano de
  `grad_cam_epoca`, tanto en `enjambre._crear_modelo` como en la spec §14,
  que queda anotada.
- ⚠️ **`EPS_NORM` y `TOL_DEGENERADA`** son constantes de módulo en
  `gradcam.py`. Mover a `config.py` cuando §4.3 (o quien primero
  necesite tocarlas desde la UI) lo justifique.
- ✅ **RESUELTO** — *era*: "V6 (§4.1.a) mide solo
  `calcular_grad_cam`/`extraer_feature_maps`, NO el costo real por época del
  hilo visual. D20 obliga, antes de cualquiera de las dos, a construir
  `TalleCNN(arquitectura)` nuevo (con inicialización Xavier completa) y
  cargarle el `state_dict` del snapshot correspondiente — por modelo y por
  época. Ese costo de reconstrucción NO está medido. La conclusión de margen
  holgado (§4.1.a, ~4159× en CPU) se apoya en el número fácil de obtener, no
  en el costo real del hilo visual; medirlo en §4.2 antes de darlo por bueno."
  **Medido en §4.2.b, V5; cifras corregidas en §4.2.b.1**: `calcular_paquete`
  ENTERO — reconstrucción incluida — sobre el enjambre real de la máquina
  (`cuda`, 8 modelos, clones en CPU), n=20 tras 8 de calentamiento: **mediana
  `22.511 ms`, p90 `26.243 ms`, min `20.086 ms`, max `30.488 ms`**, `2.814 ms`
  por modelo. Diagnóstico en régimen secuencia, más controlado: mediana
  **`19.091 ms`**, p90 `20.772`, min `18.815`, max `22.264`. Margen holgado
  confirmado contra épocas de segundos, ahora sí sobre el costo real.
  **La primera redacción de este bullet daba `33.053 ms` de media y trataba
  el desfase contra V8 como real: era falso.** V8 (§4.1.b, 18–20 ms/época con
  8 modelos) **era correcta**; lo que fallaba era el estadístico de V5, que
  reportaba la media de una distribución con cola derecha larga y variaba
  entre 24 y 33 ms de una corrida a otra sin cambiar el código. V5 usa ahora
  mediana y p90, y **dejó de emitir veredicto**: su banda `0.5×–2×` no solo era
  ancha, es que su resultado nunca llegaba a `anotar()`, que recibía `True`
  cableado. Detalle completo en la entrada de §4.2.b.
- ✅ **RESUELTO** — *era*: "§4.1.b necesita `datos.desnormalizar(tensor,
  dataset_nombre) -> tensor en [0,1]`, que NO existe todavía. Arranca
  importando las LUTs viridis/inferno de `visual.py` (ya existe) para el
  heatmap, pero el carrete guarda tensores ya normalizados (`T.Normalize`,
  `datos.py:116-121`) y el fondo del PNG de inspección necesita los píxeles
  crudos en [0,1]."
  **Resuelto en la tarea de desbloqueo mu/sigma** (ver su entrada más
  arriba). Dos precisiones sobre lo que esta nota anticipaba:
  - **La firma real es `desnormalizar(tensor, mu, sigma)`**, no
    `desnormalizar(tensor, dataset_nombre)`. Recibe los valores en vez del
    nombre del dataset para quedarse pura: sin importar `config`, sin
    conocer nombres de datasets y sin depender del caché de normalización.
    Quien llama ya tiene los valores a mano.
  - **`mu`/`sigma` viven ahora en `EstadoMotor`** (`app.py`), y salen del
    retorno de `datos.obtener_dataset` que `cargar_dataset` **ya llamaba y
    descartaba**. No se añadió ninguna llamada nueva, ni se usó
    `obtener_normalizacion`: los valores ya venían en el camino existente.

---

## OBSERVACIONES DE RIESGO PEDAGÓGICO

**Qué distingue esta sección de NOTAS DIFERIDAS.** Ahí se registra deuda
técnica: cosas que fallan, o que fallarán, y hay que arreglar. Aquí se
registra un género distinto: **configuraciones que corren limpio y pueden
enseñar algo falso**. No hay bug que corregir, no hay excepción que capturar,
la salida es la correcta — y aun así un alumno puede extraer de ella una
conclusión que la evidencia no sostiene. El riesgo no está en el código sino
en la lectura, así que la mitigación tampoco es un fix: es un rótulo, un
tooltip, una advertencia en clase, o más muestras antes de afirmar nada.

**RP01 — Orden de lotes entre módulos: ruido del mismo orden que la señal.**
`kernel/Kernel 3×3` y `pooling/Max 2×2` son **la misma arquitectura**
(filtros `(8,16)`, kernel 3×3, pool max, stride 1). En época 0 son
**bit-idénticos** — `prob=0.1103`, `cam_max_bruto=0.000082`, `argmax=(27,6)`
— lo que confirma que `generar_enjambre` siembra correctamente. En época 3
**divergen**: `accuracy_test` `0.8256` contra `0.8376`, **1.2 pp** de
diferencia debidos **solo** a que `kernel` entrenó primero y dejó avanzado el
generador del `DataLoader`. `TalleCNNspec.md:114` documenta que las
diferencias que los cinco módulos existen para mostrar son de **1–3 pp**: el
ruido por orden de datos es **del mismo orden que la señal**. No afecta a la
app — solo hay un módulo activo a la vez y todos sus modelos comparten el
barajado — pero cualquier comparación *entre* módulos, o cualquier corrida de
arnés que los encadene, arrastra este sesgo.

**RP02 — Max contra Avg: material de primera y riesgo, con n=1.** Sobre la
misma imagen, misma inicialización y mismo entrenamiento, Max y Avg producen
mapas **casi opuestos**: Max deja la prenda fría y el contorno caliente, Avg
la enciende entera (`frac(cam>0.5)` = `0.2207` contra `0.6250`), y "sin pool"
da bandas verticales. Es material pedagógico excelente para el módulo Pooling
**y** un riesgo: con **n=1 imagen y 3 épocas**, un alumno concluiría que el
tipo de pooling determina qué mira la red. **Puede ser cierto; con esta
evidencia no está demostrado.** Se anota como observación — nunca se
proclama.

**RP03 — La atención entrenada vive en el contorno, no en el interior de la
prenda.** Consistente en los seis modelos. Tiene explicación razonable — la
silueta es lo que distingue una camiseta de un pantalón — pero es **lo
primero que preguntará un alumno** al ver la celda, y §4.3 debería tener la
respuesta preparada en vez de improvisarla.

**RP04 — Lo que delata a una red sin entrenar es la AMPLITUD BRUTA, no la
bandera `degenerada`.** Medido en las cuatro corridas del piloto de §4.2.c.3.1:
en la **época 0**, con pesos aleatorios, los tres modelos dieron
`cam_max_bruto` de **8.18e-05, 2.81e-04 y 1.33e-04**, contra **~1.2e-02 a
2.0e-02** ya entrenados — **dos órdenes de magnitud**. En cambio **`degenerada`
NO se disparó en ninguna celda**, ni una vez, ni en la época 0. La expectativa
previa era la contraria, y la medición no la respalda: el indicador útil para
"esta red todavía no ha aprendido nada" es **`cam_max_bruto`**, que es
exactamente lo que anticipa el docstring de `gradcam.ResultadoGradCAM` ("sin la
amplitud bruta no se puede distinguir estructura real de ruido reescalado, que
es justo lo que hay que juzgar en época 0"). **Consecuencia para §4.3 y §4.5**:
un panel que solo mirara `degenerada` **no distinguiría la época 0 de una época
entrenada**, porque la normalización min-max estira a [0,1] también un mapa
casi plano. El rótulo, el umbral o el aviso de "aún no ha aprendido" tienen que
colgar de la amplitud bruta.

✅ **RESPONDIDA por D86**, no por D67. El rótulo de §4.3.c muestra la
probabilidad de la clase predicha, que en la época cero sale pegada al azar, y
eso delata la situación por una vía que el alumno puede razonar. Queda fuera lo
que el rótulo no cubre —el mapa sigue saliendo con estructura aparente—, y ese
resto se acepta y se explica en clase. Ver D86.

**RP05 — EL ANDAMIO DE §4.3.a DESINCRONIZA EL ENJAMBRE.** `_andamio_celda_43a`
entrena **una época del modelo `id=0`** ANTES de que el usuario pulse
"Entrenar enjambre". Como `paso_modelo` **anexa al historial y guarda
instantánea**, el modelo cero arranca la sesión con **una época hecha** y los
demás con cero, y `avanzar_enjambre` los avanza **por igual**: el modelo cero
queda **permanentemente una época por delante** durante toda la sesión, y sus
**criterios de terminación cuentan sobre un historial más largo**.

**Segunda capa, y es peor**: el generador del `DataLoader` **avanzó**, que es
**RP01 al pie de la letra** — ahí se midió que dos arquitecturas **idénticas**
divergen **1.2 pp** solo por el orden de los lotes, ruido **del mismo orden
que la señal de 1–3 pp** que los cinco módulos existen para mostrar.

Se **ACEPTA deliberadamente** porque el andamio **muere en §4.3.b**. **PERO**:
cualquier número medido o enseñado mientras el andamio viva **arrastra este
sesgo**, y **no se ve en pantalla** — la celda se pinta igual de bien con el
enjambre desincronizado que con él alineado.

> ✅ **CERRADA en `f5f7f49`** (§4.3.b, retirada del andamio). Ya no se entrena
> ninguna época antes de que el usuario pulse: el enjambre arranca **alineado**,
> los modelos con el historial vacío y el generador del `DataLoader` sin
> avanzar. A partir de ahí **ningún número medido arrastra el sesgo del orden
> de los lotes** que RP01 midió en **1.2 pp** entre arquitecturas idénticas. Se
> conserva el texto de arriba porque el riesgo fue **real durante cuatro
> commits**, y cualquier medición tomada en esa ventana lo lleva dentro.

**RP06 — un rótulo truncado puede hacer indistinguibles dos clases.** Truncar
los nombres de Fashion-MNIST a **cinco caracteres o menos** produce la **MISMA
cadena** para «Camiseta» y «Camisa»: `Camis` y `Camis`. No son parecidas, son
idénticas: dos celdas del enjambre podrían mostrar predicciones distintas y
rotularlas igual. Con seis se distinguen las diez, pero por la **última letra**
—`Camise` frente a `Camisa`—, que a tamaño de rótulo y en proyección de aula es
indistinguible en la práctica. «Bolso» y «Botín» colisionan con dos o menos. Y
el truncado que sí sería seguro, siete u ocho, **no compra nada**: el nombre más
largo tiene nueve, así que ahorraría un carácter a cambio de abrir esta puerta.

**DECISIÓN: no truncar nunca.** Si un nombre no cupiera, las palancas son el
tamaño del texto o la banda, no el nombre. Ninguna de las dos falsea lo que el
alumno lee; el truncado sí.

Alternativas descartadas:

- **Una segunda tabla de nombres cortos curados**, que evitaría el truncado
  mecánico pero deja dos listas que pueden separarse (ver D78).
- **Truncar con elipsis**, que no arregla nada: `Camis…` es igual para las dos.

---

## APRENDIZAJES SOBRE VERIFICACIÓN Y CONTROLES NEGATIVOS

**Por qué esto es transversal y no vive dentro de una subtarea.** Los cuatro
aprendizajes de abajo no dicen nada sobre la rejilla del enjambre: dicen cómo
se escribe **cualquier arnés futuro**, empezando por los de §4.3.c y §4.4. Un
aprendizaje enterrado en el relato de una subtarea solo lo encuentra quien vaya
a leer **esa** subtarea, que es precisamente quien ya no lo necesita. **La
sección está pensada para crecer**: cada vez que un control negativo enseñe
algo que sobreviva a su subtarea, su sitio es aquí.

Queda un candidato a migrar que **hoy no se mueve**: el subapartado *"Una
lección de método"* de la entrada de §4.2.c.3, sobre medir dentro del proyecto
y con su instrumento en vez de en otro contenedor. Mover es reescribir, y no
tocaba en el commit que abrió esta sección.

**A1 — Un control negativo debe mutar LA UNIDAD QUE LA VERIFICACIÓN CUBRE.**
En §4.3.b el criterio de aceptación original exigía que la verificación del
**clic** cayera al mutar la **geometría**. Es **imposible por construcción**:
los puntos de prueba se derivan de los rectángulos que devuelve
`calcular_rejilla`, y `celda_en_punto` lee **esos mismos** rectángulos, así que
al mutar la geometría **las dos caras se mueven juntas** y el resultado sigue
siendo consistente. Esa invarianza **no es debilidad de la prueba: ES D71
funcionando**. El control negativo correcto para esa verificación muta
`celda_en_punto`, y entonces sí cae. Regla: antes de escribir un control
negativo, preguntarse **de qué función es** la propiedad que se quiere
demostrar.

**A2 — Un control negativo no vale si hace caer la prueba POR UN CAMINO
DISTINTO del que la prueba dice ejercitar.** El mutante que cambiaba la forma
—`permute(2,1,0)`— hacía caer **tres** verificaciones del arnés del fondo, y
parecía un éxito. Las tres cayeron en la **comprobación de forma**: las
comparaciones de **píxeles concretos**, que son el mecanismo por el que esa
verificación existe, **nunca llegaron a correr**. **El delator fue un número**:
el peor desvío salió `0.000e+00`, es decir, la prueba **no midió nada**. Hizo
falta un segundo mutante que **conservara la forma** —un volteo de filas— para
demostrar que la comparación por píxeles discrimina. Regla: cuando una prueba
cae, mirar **por dónde** cayó, no solo que cayó.

**A3 — Una tolerancia que nunca se gasta es un veredicto que no puede
fallar.** El arnés de geometría admitía **1 px** de diferencia entre el margen
izquierdo y el derecho, por el resto de la división entera. En las 32
combinaciones del barrido esa diferencia salía **siempre 0**: la tolerancia
**jamás se ejercitaba**. La razón es de **paridad** —con anchos pares y
separaciones pares, la diferencia solo puede valer 1 con un número **impar** de
celdas y un lado **impar**—, y de los cuatro recuentos del barrido solo el 3
era impar, con lados todos pares. Se cerró **añadiendo una altura** que produce
lado 111. Regla: si una rama de una condición no se ha ejecutado nunca, esa
rama **no está verificada**, esté escrita como esté.

**A4 — Hay casos que DISCRIMINAN y casos que CUBREN, y no son lo mismo.** En el
arnés de geometría, el caso de **ocho celdas** no atrapa a **ninguno** de los
tres mutantes: su origen horizontal es de 3 px sobre un paso de 94, y todos los
olvidos de centrado pasan inadvertidos ahí. Y aun así **tiene que estar**: es
el único que ejercita el **recuento máximo del enjambre**, que es el caso real
más exigente. Confundir las dos cosas lleva a podar el caso "inútil" y perder
cobertura. Regla: al documentar por qué un caso está en un arnés, decir si está
por lo que **atrapa** o por lo que **cubre**.

**A5 — Un cambio de clave hay que hacerlo en LOS DOS EXTREMOS A LA VEZ, porque
el extremo que no se toca NO FALLA: solo deja de coincidir.** En §4.3.b, D75
amplió la clave del canal visual de dos campos a tres en el sitio que la
**publica**, y el sitio que la **reconstruía para comparar** se quedó con dos.
Una comparación de tuplas de **distinta longitud** no es un error: **devuelve
falso, educadamente**, y el canal se apagó **sin una sola excepción**. Si
hubiera lanzado, se habría visto en el **primer arranque**. Regla: al ampliar
una clave, un identificador o cualquier valor que **se construya en más de un
sitio**, buscar **todos** los sitios antes de tocar el primero — y, mejor
todavía, dejar **uno solo**, que es lo que hizo D76. Ver **I20**.

**A6 — Un docstring CORRECTO no protege de nada cuando lo desincronizado es
código con código.** El de `app.procesar_paquetes` describía **con exactitud**
lo que el código hacía, y **lo que el código hacía era el bug**. No había
deriva entre prosa y código —la clase de fallo que **I18** registra—, sino
entre **dos trozos de código** que tenían que coincidir y no coincidían. **La
revisión por lectura no puede atrapar esto**: leer la función rota y su
docstring da la impresión de un par bien sincronizado. Solo una **verificación
que ejecute los dos extremos** —la clave que sale y la que vuelve— lo delata.
Ver **I20**.

**A7 — Un fallo cuyo ÚNICO síntoma se imprime AL CERRAR es un fallo sin
síntoma.** El contador de paquetes superados **subía correctamente**: el
instrumento funcionaba. Pero se imprime **al salir**, cuando ya **nadie mira la
pantalla** que se quedó negra, y para entonces la sesión de trabajo ha
terminado. Regla: un **contador de anomalías** necesita un **momento de lectura
que coincida con el momento en que la anomalía importa**. Si solo se lee al
final, no es un aviso: es una **autopsia**, y solo sirve si alguien ya
sospechaba.

**A8 — En una clave compuesta, quitar un campo solo es un control negativo
válido si el caso de prueba mueve ESE campo y ningún otro.** El primer intento
de control negativo sobre la clave quíntuple quitó el cuarto campo y **todo
siguió en verde**. No fallaba el control: fallaba el caso. La transición que se
probaba —de «nada» a «llegó con mapa»— mueve el cuarto campo **y el quinto a la
vez**, así que la ausencia de uno la tapaba el otro. El caso que aísla es el de
**D74**: de «nada» a «llegó y falló», donde la marca de recibido pasa a cierta
mientras el mapa **sigue siendo nulo** y ningún otro campo se mueve.

No es lo mismo que una tolerancia que nunca se dispara: aquí el veredicto **sí
podía fallar**, y el camino ejercitado era el correcto. Lo que faltaba era poder
**atribuir** la caída a un campo y no a otro. La regla vieja —mutar la unidad
cubierta y caer por el camino declarado— no lo cubre.

**Consecuencia operativa**: la verificación que aísla el cuarto campo es **la
única** que lo hace. Si alguien la ve redundante con su hermana y la quita, ese
campo vuelve a ser inverificable y el mutante vuelve a pasar. Queda anotado
también en la cabecera de `experimentos/verificar_43c_cableado.py`.

### A9 — el mensaje de un commit se verifica ANTES de publicar, con un diff mecánico

Se escribe el mensaje a un archivo, se confirma con `git commit -F`, y **antes
del push** se compara el cuerpo del commit contra ese archivo:

```
diff <(cat /tmp/mensaje.txt; echo) <(git log -1 --pretty=%B)
```

La comparación va contra `cat archivo; echo` porque el cuerpo que devuelve git
lleva un **salto de línea final** que el archivo no tiene; sin el `echo`, el
diff sale sucio por esa única diferencia y se aprende a ignorarlo.

**De dónde sale**: un commit se publicó con el mensaje en inglés, contra la
convención del proyecto. La verificación de entonces miró los trailers y el
recuento de archivos, pero **no el texto**, y el fallo pasó. Corregirlo obligó a
reescribir un commit ya publicado y a un `push --force-with-lease`, que es lo
que esta regla existe para no volver a necesitar.

### A10 — una medición que el propio código produjo NO valida la constante de la que salió

`config.MARGEN_INTERIOR_PANEL` estuvo marcado **«✅ VALIDADO EN LA PCU»** con
este argumento: la lista de dibujo del enjambre midió **750** de ancho sobre un
Panel 1 de **768**, y 768 − 18 = 750, luego el descuento sería exacto.

**El argumento es CIRCULAR.** `ui.sincronizar_celdas` configura esa lista de
dibujo con el ancho que sale de restar **esa misma constante**, así que medir el
resultado de vuelta solo demuestra que **Dear PyGui concede lo que se le pide**.
No mide ningún relleno. La medición y la constante no son independientes: una es
función de la otra.

**La medición independiente da otra cosa.** A un hijo que pide estirarse dentro
de Panel 1 —un `add_button` con `width=-1`— Dear PyGui le concede **767 px
empezando en x=0**, no 750. Y la lista de dibujo del enjambre **ya está pegada
al borde izquierdo del panel**: su `rect_min.x` vale 0, el mismo que el del
panel. El relleno interior real es de **1 px**, no de 18.

**⚠️ EL ALCANCE DEL HALLAZGO ES LA MITAD DE LO QUE PARECE, y conviene fijarlo
porque ya se dijo mal una vez.** La constante cuesta **17 px de ancho a la
franja del enjambre**, que es quien pasa por `ui._medir_franja`. A la **galería
no le cuesta ninguno**: mide el ancho de su propia zona y recibe el completo —
**768 y 660**, no 750 y 642. Cualquier frase que diga "la constante cuesta 17
px" sin nombrar a la franja está sobreestimando el daño al doble.

**El valor NO se toca**, y eso es una decisión: mover la rejilla del enjambre
—cerrada, publicada y con sus lados de celda ya juzgados en pantalla— para ganar
17 px no compensa hoy. Lo que se corrigió es lo que el comentario **afirmaba**.

**La regla que queda**: antes de escribir "validado" al lado de una constante,
preguntarse **quién produjo el número medido**. Si lo produjo el mismo código
que consume la constante, la medición no es evidencia — es un eco. Y una
validación falsa **es peor que ninguna**: le dice al siguiente que no mire.

### A11 — el siguiente identificador libre se busca EN LOS CUATRO SITIOS

Para D##, I##, RP## y A##: mirar `PROGRESO.md`, **los comentarios del código**,
**los mensajes de commit** y **la especificación más el plan**, y tomar el mayor
de los cuatro.

⚠️ **ESTA REGLA NACIÓ DICIENDO DOS SITIOS Y SU PROPIA EVIDENCIA LA
CONTRADECÍA.** La versión original mandaba mirar `PROGRESO.md` y los comentarios
del código, y en el mismo párrafo citaba **D89**, que vivía **solo en un mensaje
de commit** y en ningún comentario. Siguiendo la regla al pie de la letra, D89
se habría vuelto a gastar. **I25** estaba en el mismo caso por partida doble:
comentarios y mensaje, ausente de este archivo.

⚠️ **CONSECUENCIA QUE NO ES DE NUMERACIÓN SINO DE PÉRDIDA: una decisión que vive
SOLO en un mensaje de commit está prácticamente perdida.** No aparece leyendo el
código, no aparece leyendo la documentación, y solo la encuentra quien piense en
buscar en el registro de commits — que es exactamente lo que nadie hace al
escribir código. **D89** —que el lado de la miniatura de la galería se calcula
al dibujar y no sale de una tabla fija de umbrales— es hoy el único caso vivo:
está en este archivo desde el cierre de §4.4, pero **sigue sin un comentario en
`visual.elegir_lado_miniatura`, que es la función que la implementa**. Queda
como deuda: cuando se toque esa función, se le pone el identificador.

**Motivo**: los commits de documentación van separados de los de código (D53),
así que entre escribir una decisión en un comentario —o en el mensaje del commit
que la implementa— y recogerla aquí **pasan días**. Durante esa ventana
`PROGRESO.md` **no es autoridad sobre cuál fue el último número usado**, aunque
siga siendo el archivo que manda sobre las decisiones. Las dos cosas no son la
misma: manda sobre **qué dice** cada identificador, no sobre **cuántos hay**.

**Ocurrió, y por eso está escrito.** Al abrir el acabado de §4.4, `PROGRESO.md`
llegaba hasta **D87** mientras el código ya gastaba **D88, D90 y D91** en
comentarios y **D89** en un mensaje de commit. Mirar solo `PROGRESO.md` habría
reutilizado cuatro identificadores, y el resultado no habría fallado: habría
quedado una documentación con dos decisiones distintas bajo el mismo número, que
es de las cosas que solo se descubren cuando alguien las cita.

**No fue un caso aislado, que es el motivo de que la regla valga la pena.** El
mismo barrido encontró **I25** —la remedida de la rejilla— viviendo en seis
comentarios de `ui.py` y en un mensaje de commit, y **ausente por completo** de
este archivo, que llegaba hasta I24. Llevaba huérfana desde antes de §4.4.

**Y el barrido hay que hacerlo con cuidado**, porque los identificadores no
tienen un formato único: en este archivo A1–A8 son texto en negrita y **A9 es un
encabezado**, así que un patrón que solo busque uno de los dos deja fuera al
otro y devuelve un máximo demasiado bajo. Pasó en este mismo barrido.

**Va también en `CLAUDE.md`**, que es lo que se lee al arrancar una sesión sin
memoria de las anteriores.

### A12 — una verificación cubre lo que ejercita, y la generalización la hace quien la lee

El **Patrón 1** de `experimentos/05_controles.py`, en la Etapa 0, verificó una
cosa concreta y la verificó bien: **un control deshabilitado no dispara su
callback**. De ahí el proyecto dio por supuesta otra: **que el control era
inerte**.

Son **tres cosas distintas**, y solo la primera estaba verificada:

1. que **no dispare el callback** — verificado;
2. que **no responda al tacto** — falso, ver **I27**: el deslizador se arrastra
   y el desplegable se abre;
3. que **se vea apagado** — falso hasta D98, porque el tema deshabilitado del
   proyecto estaba sin definir y un control apagado se dibujaba idéntico a uno
   vivo.

**El experimento no generalizó nada. Generalizó quien lo leyó**, y el salto
—"no llama a nadie, luego es inerte"— es tan corto que no se ve al darlo. Pasó
casi dos años sin que nadie lo notase, porque hasta esta subtarea **ningún
control del programa se dibujaba deshabilitado**: la propiedad no verificada no
tenía a quién morder.

**La regla**: al citar una verificación anterior como respaldo de una decisión
nueva, releer **qué ejercitó** y no qué se recuerda que demostró. Es hermana de
**A1** —un control negativo debe mutar la unidad que la verificación cubre— y
del mismo tronco: el alcance de una prueba es exactamente el de su caso, y ni un
milímetro más.

### A13 — el párrafo de evidencia de un commit se escribe DESPUÉS de las observaciones, y dice quién hizo cada una

El mensaje de `e561252` enumeraba como verificado en pantalla que el logo
desaparece al estrechar la ventana y vuelve entero al ensancharla, sin parpadeo.
**Ese párrafo se escribió antes de que la observación existiera**: arrastrar el
borde no está al alcance de Claude Code, y quedó pedida a Miguel. Resultó cierta
porque Miguel la hizo después, pero el commit la daba por verificada sin que
nadie la hubiera visto, y tampoco decía quién había mirado qué.

**La regla**: el párrafo de evidencia se escribe al final, con las observaciones
ya hechas, y cada una dice quién la hizo —Claude Code por captura, Miguel a
mano—. Una observación pendiente se escribe como pendiente o no se escribe. Es
hermana de **A9**: aquélla cuida que el mensaje describa el diff, y ésta que
describa lo que de verdad se observó.

**Desde el 2026-09-25 los mensajes de commit no llevan párrafo de evidencia**:
dicen qué cambió y por qué, y lo observado va a PROGRESO.md.

---

### A14 — una comprobación contra disco que sale VACÍA no demuestra ausencia

Vacío se lee igual que "no está" y que "no supe buscarlo". Mientras no se haya
verificado que el patrón encuentra algo que SÍ está, un resultado vacío no
distingue las dos cosas.

**Ha ocurrido dos veces seguidas.** En el commit de documentación de D106–D117,
dos comprobaciones quedaron sin demostrar por patrones mal escritos —una barra
vertical que la expresión regular leyó como alternativa— y lo que buscaban sí
estaba en disco. Y al verificar el arnés de D20, la búsqueda fallida era del
propio buscador: el patrón decía `self.completados > 0` y la línea del arnés
dice `hilo.completados > 0`.

**La regla**: cuando una comprobación salga vacía, buscar primero algo que se
sepa presente; solo si ESE patrón acierta, el vacío significa ausencia. Es el
mismo mecanismo que **A11** recoge para el máximo de identificadores — el
resultado de una búsqueda depende de cómo se buscó, no solo de lo que hay.

### A15 — lanzar siempre con `-u` escondía el fallo, porque `-u` cambia la conducta del programa

**Todas** las corridas cuidadosas del proyecto usaban `python -u`, que es lo que
`CLAUDE.md` pide para ver la salida según se produce. Y `-u` **cambia la conducta
del programa, no solo la de la consola**: quita el `BufferedWriter` de la salida
estándar, y con él el cerrojo que los procesos de carga heredaban tomado. El
fallo de **I19** no aparece nunca bajo `-u`.

Desde **§4.3.b**, que es cuando se observó el pico por primera vez, "no se
reproduce" significó **"no se reproduce en mis condiciones"**, y la condición que
faltaba estaba en la propia línea de lanzamiento — no en el código, ni en la
carga de la máquina, ni en la interacción, que fue lo que se estuvo mirando.

**QUÉ LO ENCONTRÓ**, y es lo reutilizable:

1. **Variar UNA sola condición cada vez.** La misma corrida con `-u` y sin `-u`,
   todo lo demás igual, separó el fallo de todo lo que lo acompañaba.
2. **Repartir el tiempo hasta no dejar ningún segundo sin asignar.** El arnés
   cronometraba crear, primer lote, resto, cómputo y cierre, y las filas con pico
   tenían **todas** esas columnas normales. Lo que delató el sitio fue restar:
   total menos suma de tramos daba 5.07, 10.08 o 15.06 s. El residuo apareció
   entero en el **único tramo que no se estaba cronometrando** —la llamada que
   agota el iterador—, y ahí estaba la causa.

**LA LECCIÓN DE CONCURRENCIA**, más general que este proyecto: `fork()` en un
programa con hilos hereda los cerrojos **tomados** y sin nadie que los suelte,
porque en el hijo solo existe el hilo que bifurcó. El plazo de 5 s de PyTorch
convirtió un bloqueo permanente en un **retraso intermitente**; sin ese plazo el
programa se habría congelado, y se habría visto mucho antes. Un mecanismo de
seguridad convirtió un fallo ruidoso en uno silencioso.

Reproducción mínima, sin torch y en veinte líneas:
`experimentos/fork_cerrojo.py`. **Claude en la web**, que lo escribió, en Python
3.12: 100 de 100 hijos bloqueados sin `-u`, ninguno con `-u`, 8 de 100 a ráfagas.
**Claude Code**, en el Python 3.11.15 de este entorno: 100 de 100, ninguno y 14
de 100.

## PENDIENTE INMEDIATO

- **Etapa 3** — motor PyTorch:
  - **§3.1 `modelo.py` ✅** — clase `TalleCNN(nn.Module)` parametrizada
    por dict `arquitectura`; encoder Conv configurable, cabeza FC,
    BatchNorm opcional, decoder AE estático (fiel a spec §4.6), forward
    `(logits, reconstruccion)`, `contar_parametros()`. Verificada con 6
    casos (A0, A3, A5, Kernel 5×7, EMNIST, SVHN+AE): formas correctas.
  - **§3.2 `enjambre.py` ✅** — `generar_enjambre(modulo, dataset,
    semilla, dispositivo, config_modulo=None)`: fija semilla global una
    vez (§4.5, sin semillas por modelo) y despacha a una de las 5
    funciones internas (kernel/filtros/profundidad/pooling/variantes).
    Cada modelo es un dict (red `.to(dispositivo)`, optimizador Adam
    lr=1e-3, metadatos, estado 'activo', historial vacío). Cap por
    hardware vía `config.max_modelos_enjambre()`. Añadido a config.py:
    `ARQUITECTURA_BASE_POR_DATASET`. Verificado con los 5 módulos sobre
    Fashion-MNIST/SVHN (CPU y GPU): formas, n_params, colores y caps OK.
  - **§3.3 Bucle de entrenamiento ✅** — `preparar_loaders`,
    `paso_modelo`, `avanzar_enjambre` (ver ETAPAS COMPLETADAS).
  - **§3.4 ✅ CERRADA** (incluye §3.4b) — Criterios de terminación:
    `verificar_convergencia`, `verificar_divergencia`,
    `verificar_limite`, `enjambre_terminado` + integración en
    `avanzar_enjambre` (OOM handling incluido). §3.4b añadió el criterio
    de divergencia absoluto (D14) y corrigió la justificación de la
    media móvil y las escalas de calibración (D15).
    Ver ETAPAS COMPLETADAS y decisiones D1–D15.
  - **§3.5 ✅** — Benchmarking: `benchmark.py` permanente, 9 fases,
    114.3 min. Ver ETAPAS COMPLETADAS y `benchmark_reporte.md`.
  - **§3.6–§3.7** — Calibración de `SNAPSHOT_CADA_N`, `CONV_J_UMBRAL` y
    `CONV_TOL_ACC` (criterio de aceptación corregido D11; escalas
    efectivas ×5 por el telescopaje, D15 — ver notas para §3.7).
    `SNAPSHOT_CADA_N`: §3.5 midió que la memoria no es restricción
    (0.081 GB proyectados), así que puede bajarse sin coste si el slider
    temporal lo pide.

### Decisiones de operación (resueltas)

Tomadas al cierre de Milestone 3, con los datos de §3.5:

1. **¿Se recorta el train por defecto?** Es la única palanca gruesa del caso
   base: 10 000 imágenes dejan el peor caso de CPU en 23.6 min a cambio de
   4.7 pp de accuracy. Si se recorta, **recortar también el test**: las
   10 000 de test son coste fijo y a `n_train=2000` ya dominan el tiempo.
   **Decisión**: se mantiene `N_TRAIN_DEFECTO = 10000`, ratificado como
   decisión de operación (no pendiente de revisión).
   ⚠️ **Advertencia vigente, no cerrada por esta decisión**: si en el
   futuro se recorta también el test, el recorte debe ser estratificado o
   por permutación, nunca `range(N)` — sobre EMNIST, `range(N)` trunca por
   clase en vez de submuestrear (con `N=10000` dejaría ~13 de 26 letras).
   Ver hallazgos de I10.
2. **¿Se baja la cap de CPU o las épocas máximas por defecto?** El disparador
   de la spec (">5 min/época") no se cumple; el problema es el total del
   enjambre, no la época individual.
   **Decisión**: cap de modelos sin cambio (4 CPU / 8 GPU); épocas máximas
   por defecto baja de 200 a 30 — la convergencia necesita ≥10 épocas por
   construcción y el Test 1b mostró una curva realista convergiendo en
   t=15, así que 30 deja margen. Contra el default REAL anterior (200): la
   reducción es ×6.67 y el peor caso efectivo de la app pasa de ~191 min a
   ~28.6 min en CPU (EMNIST/filtros, con workers y n_train=10000). Contra
   la base de proyección del benchmark de §3.5 (50 épocas): Fashion-MNIST
   23.6→14.2 min, EMNIST 47.7→28.6 min. Aplicado en
   `config.MAX_EPOCAS_DEFECTO`.
3. **¿Se sube el batch por defecto a 128/256?** ×1.30 en CPU, −2.1 pp de
   accuracy a igualdad de épocas.
   **Decisión**: se mantiene `BATCH_SIZE_DEFECTO = 64` — el ×1.30 en CPU no
   compensa −2.1 pp, y a 256 con `n_train=10000` quedan 39 batches/época,
   justo donde la Fase 5 midió que pocos batches por época sube J0.

---

## PENDIENTE (Etapas 1–6)

Ver `TalleCNN_Plan.md` para detalle completo.

| Etapa | Contenido | Milestone |
|-------|-----------|-----------|
| 3 | Motor PyTorch: modelos, enjambre, entrenamiento, criterios | M3 |
| 4 | Hilo asíncrono y Panel 1: Grad-CAM, feature maps, slider temporal | M4 |
| 5 | Paneles 2, 3 y 4: curvas, controles, estadísticas | M5 |
| 6 | Módulos restantes, portabilidad Victus, casos borde, benchmark | — |

---

## ENTORNO

**Dos máquinas, las dos con Linux, y las dos crean el entorno `tallecnn` desde
`environment.yml` fijado** (`d4618fa`, y scipy desde `61defa6`).

- **PCU (primaria)**: Pop!\_OS — RTX 3060, 32 GB RAM. CUDA confirmado.
- **Victus (secundaria)**: Linux — RTX 3050 Laptop 6 GB, 16 GB RAM. Entorno
  `tallecnn` con **torch 2.5.1** y **torchvision 0.20.1**.
- **Conda env** `tallecnn`: Python 3.11 y Pillow por conda; torch y
  torchvision **por pip, con el índice cu121 de PyTorch**; numpy, scipy y
  `dearpygui` 2.3.1 también por pip. Todo con versión exacta.

**En la Victus `nvidia-smi` falla, pero torch usa la GPU.** `nvidia-smi` sale
con `Driver/library version mismatch` (NVML 595.84) y torch avisa "Can't
initialize NVML", mientras `torch.cuda.is_available()` devuelve `True` y la
GPU calcula. Desde D189 quien decide si la GPU sirve es la prueba real de
cálculo de `main._probar_gpu`, no `config.detectar_dispositivo()`.

---

## BUGS ABIERTOS — NO CORREGIDOS

> ⚠️ **EL PATRÓN QUE ENSEÑAN I26, I27 e I30, y que conviene leer antes que las
> tres entradas sueltas: LA CONFIGURACIÓN DE DEAR PYGUI NO ES AUTORIDAD SOBRE
> SU COMPORTAMIENTO.** Van tres casos y deja de ser anécdota. **I26**:
> `delete_item` no libera el alias en la misma pasada, y recrear con el mismo
> tag revienta. **I30**: un `tab_bar` devuelve la clave `enabled` con valor
> `True` al leerla y **rechaza** que se le escriba. **I27**: `enabled=False`
> apaga el callback y aplica el tema deshabilitado —que es exactamente lo que
> promete su documentación— pero **no bloquea la interacción**. Lo que los tres
> tienen en común: preguntarle a Dear PyGui por la configuración de un item
> devuelve **lo que se le pidió, no lo que hace**. La única autoridad sobre la
> conducta es **la pantalla**, y por eso las subtareas de dibujo de este
> proyecto se verifican abriendo el programa.

| ID | Descripción |
|----|-------------|
| I27 | **`enabled=False` NO BLOQUEA LA INTERACCIÓN.** Apaga el callback —eso lo verificó el Patrón 1 de `experimentos/05_controles.py` en la Etapa 0— y aplica el tema deshabilitado, que es literalmente lo que promete la documentación instalada: *«turns off functionality of widget and applies the disabled theme»*. **Lo que no promete en ningún sitio es bloquear la interacción, y no la bloquea**: observado en pantalla, el deslizador de reparto **se arrastraba** y volvía solo a su valor, y el desplegable de conjunto de datos **se abre**. **NO TIENE ARREGLO desde `ui.py`**: Dear PyGui no expone la desactivación real de ImGui. Lo que hay es **mitigación**, en el tema de D98: los colores de paso del ratón se igualan a los de reposo, para quitarle al control la señal de que reacciona. Un control que se arrastra y vuelve **parece roto**; uno atenuado que se arrastra y vuelve **parece apagado**, y esa segunda lectura es la que se busca. **Cerrarla de verdad exigiría otro widget**, no una opción que se nos haya pasado. Ver el patrón de arriba y **A12**. |
| I30 | **Dear PyGui no deja deshabilitar una pestaña.** ⚠️ **ENTRADA RETROACTIVA**: la limitación se descubrió al abrir la primera tanda del armazón y **vivía solo en un comentario** de `ui.construir_modulos` y en el mensaje de `8401663`; nunca llegó a este archivo. **Ni `add_tab_bar`, ni `add_tab`, ni `add_tab_button` aceptan `enabled` en su firma.** `get_item_configuration` **sí devuelve la clave `enabled` con valor `True`** para un `tab_bar` y para un `tab`, así que parece que se puede; pero `configure_item(tag, enabled=False)` sobre cualquiera de los dos **se rechaza con un `SystemError` desde el binario**. La clave existe **para leerla y no para escribirla**. **CONSECUENCIA, y es la que se paga**: un `tab_bar` no puede cumplir a la vez las dos cosas que el armazón necesita —**verse deshabilitado** (D94) y **no hacer nada al pulsarlo**—, porque sin `callback` sigue cambiando de pestaña y no hay forma de atenuarlo. Por eso la fila de módulos de §3.2 son **cinco botones** y no una barra de pestañas (D95 del commit `8401663`). **PRECIO**: conectar los módulos **no será añadir un `callback`**; habrá que decidir si se quedan como botones o se migran al widget de pestañas, y esa migración **toca el reparto vertical**, porque `config.ALTO_MODULOS` está medido contra una fila de botones. Ver el patrón de arriba. |
| I12 | **Parada del hilo de entrenamiento por encima del timeout.** Observado en sesión interactiva sobre `d5ce397`: `[hilo] ADVERTENCIA: sigue vivo tras 2.000 s (timeout=2.0 s)`. En la **misma sesión** hubo cuatro paradas rápidas (147, 28, 31 y 38 ms) y una lenta — no es determinista. **NO es regresión de D44**: ese commit no tocó hilos (`estados.py`, `ui.py`, el loop de `main.py` y un docstring de `app.py`). **El comportamiento posterior fue correcto**: `detener_hilo()` devolvió `False`, `app.detener()` notificó `MSG_HILO_OCUPADO` y la app se quedó en RUNNING, que era la realidad — la guarda hizo exactamente lo que existe para hacer. **Hipótesis SIN CONFIRMAR, registrada como hipótesis y no como causa**: desmontaje de los workers del `DataLoader` (`config.num_workers_recomendado` da 4 en GPU) al abandonar el iterador a media época. **Hipótesis rival**: sincronización de CUDA en el punto de salida. Distinguirlas exige instrumentar `detener_hilo` con marcas de tiempo alrededor del `join`. **Riesgo para §4.2.c**: `app.cerrar()` usa el mismo `TIMEOUT_JOIN_HILO_S` al cerrar la ventana, así que el mismo evento puede dejar el proceso saliendo con un hilo vivo. **ACTUALIZACIÓN §4.2.c.3.1**: ese riesgo pasa de teórico a **ALCANZABLE**. `app.cerrar()` ya para los dos hilos (D55) y el piloto lo ejercitó cerrando la ventana **con el entrenamiento en marcha**: join del entrenamiento **28.775 ms**, cierre total **61.572 ms** contra un presupuesto de 2000 ms — el **3.1 %**. **Esa observación NO refuta I12**: la propia entrada registra que el fallo **no es determinista** y que en la misma sesión hubo cuatro paradas rápidas y una lenta, así que una corrida holgada es exactamente lo que se espera ver casi siempre. **Queda ABIERTO.** Lo que sí cambia es que ahora hay un camino de producción que lo recorre en cada cierre, y un piloto re-ejecutable (`experimentos/piloto_42c31.py`, secuencia 2) que lo ejercita a voluntad. **⚠️ ACTUALIZACIÓN §4.4 — HAY PATRÓN, Y UNA HIPÓTESIS DESCARTADA.** Reproducida con patrón por primera vez: **siete paradas seguidas funcionaron** (33, 38, 8, 42, 52, 157 y 43 ms), **todas dentro de una época**, y **la que falló cayó al cerrar la época**. **LO ESTABLECIDO LEYENDO EL DISCO, no midiendo**: la guarda cooperativa de **D19** vive **DENTRO** del bucle de lotes de `enjambre.paso_modelo`, así que el hilo **no puede mirar `evento_parada` hasta que el iterador del `DataLoader` le entrega el primer lote**. Durante la construcción de ese iterador el hilo es **sordo por construcción**, y esa construcción ocurre **al empezar cada época** — que es exactamente donde se detectó. Encaja con las siete rápidas: a media época el iterador ya existe y los lotes fluyen, y la guarda dispara en decenas de ms. **⚠️ HIPÓTESIS DESMENTIDA, anotada para que nadie la vuelva a proponer**: se propuso que los dos hilos se esperaban mutuamente —el de entrenamiento bloqueado escribiendo en una cola llena, el principal bloqueado esperándolo—. **NO PUEDE SER**: `app.cola_eventos` es un `queue.Queue()` **sin `maxsize`**, y en una cola sin límite `put()` **no puede bloquear**; y en `app.py` **no hay ni un `Lock` ni una espera sobre un `Event`** en el camino del hilo de entrenamiento — el único `join` es el del hilo principal sobre él. El orden invertido de las líneas de consola que la sugería se explica sin ella. **CRITERIO DE REAPERTURA, sin instrumentar nada**: el **orden de dos líneas** distingue los casos. La de reversión (`[D30] descartadas=…`) la imprime el **hilo de entrenamiento**; la de `[hilo] parada en N ms`, el **principal**. **Reversión primero** significa que el hilo oyó a tiempo; **advertencia primero y reversión después** significa que al vencer el plazo aún no había mirado el evento. Se **reabre** si aparece cualquiera de estas tres: que el tiempo de la advertencia sea **claramente mayor** que el plazo en vez de estar clavado en él, que salga **en medio de una época** y no al cerrarla, o que **el segundo clic deje de bastar**. **NO SE ARREGLA AHORA**, por proporción: el arreglo natural —mover la guarda antes del iterador, o `persistent_workers`— toca el hilo de entrenamiento, y §4.4 era dibujo. **✅ DESCARTADO EL MIEDO A DOS HILOS SOLAPADOS**: `app.arrancar_hilo` rechaza el arranque si ya hay uno vivo y notifica `MSG_HILO_OCUPADO`, y las dos transiciones que la llaman —`iniciar` y `continuar`— **revierten el estado** si falla. Ningún número medido en el proyecto está en duda por esa vía. **⚠️ ACTUALIZACIÓN D171–D172 — REDUCIDA, NO CERRADA.** El arreglo de I19 acorta la ventana sorda pero no la elimina, y la guarda cooperativa de D19 sigue **dentro** del bucle de lotes. Medido por Claude Code, doce paradas cronometradas con la misma semilla: **la peor 315 ms y ninguna fuera del plazo de 2 s**, frente a una de **2002.9 ms** y otra de **1607.0 ms** con el mismo arnés antes del calentamiento. La ventana en que el hilo no mira `evento_parada` pasa de unos **2.9 s en la primera época** —construir los procesos de carga— a unos **0.3 s**, y de unos 0.20 s a unos 0.03 s en las demás. **SIGUE ABIERTA**: basta con que construir o reanudar un iterador tarde para que vuelva a asomar, y la hipótesis del desmontaje de los workers que esta entrada registraba queda **descartada** —con `persistent_workers` ya no hay desmontaje y el fenómeno seguía apareciendo en la primera época—. **I21 tampoco se mueve**: sigue sin haber reintento cuando la parada agota su plazo. **⚠️ OBSERVACIÓN SUELTA DE D178, SIN CONCLUSIÓN**: con el selector de conjunto de datos ya conectado y D171–D172 en el árbol, el modelo 1×1 de Kernel tardó **5,7 s en la época 1** frente a unos 1,6 s de los otros, en una consola lanzada **sin `-u`**. Miguel **no lo reprodujo** al repetir con dos kernels. Se anota porque la aritmética es la de siempre —1,6 s más un múltiplo de 5,0 s— y porque sin `-u` es donde el fenómeno vivía (A15), pero **n=1 y no reproducido no es una conclusión**. |
| I13 | **Píldora huérfana por carrera en `detener_hilo_visual`.** Las dos líneas `evento_parada_visual.set()` y `cola_peticiones.put(None)` **no son atómicas**. Si el hilo está entre el drenaje y el cálculo cuando llega el `set()`, muere por el `Event` **antes** de que la píldora entre en la cola, y esa píldora queda sin consumir. `arrancar_hilo_visual` limpia el `Event` y el contador de `descartadas`, pero **no las colas**, así que un hilo arrancado después se comería esa píldora vieja y moriría en su primer `get()`, **en silencio y sin excepción**. **INERTE POR INVARIANTE, NO POR CANDADO**: D49 fija arranque único por sesión, así que hoy no hay dos ciclos de parada/arranque en la misma sesión y la carrera no puede dispararse. Se registra porque **el invariante puede romperse sin que nadie lo note**. **Corrección propuesta cuando se toque**: drenar **ambas** colas en `arrancar_hilo_visual` — un residuo de una sesión visual anterior no debería sobrevivir a un rearranque en ningún escenario —, con una hipótesis que **fuerce la carrera antes de arreglarla**. **Hallado por lectura de código, no por ejecución**: ningún H de §4.2.c.1 lo cubre — H2/H4 prueban el hilo **ocioso**, donde la píldora sola basta, y H3/H5 lo retienen **dentro** de `calcular_paquete`, que es una ventana distinta y mucho más ancha. **ACTUALIZACIÓN §4.2.c.3.1**: sigue **INERTE**, pero ya **por código y no solo por prosa**. D60(1) añade `app._visual_activo` y un `RuntimeError` explícito si `app.arrancar()` se llama dos veces en la misma sesión, de modo que el invariante de D49 del que depende esta inercia **falla en voz alta** en vez de romperse en silencio. Hacía falta porque `visualizador.arrancar_hilo_visual()` es **idempotente y silenciosa**: sin la guarda, un segundo arranque no dejaría ni rastro. **La corrección propuesta —drenar ambas colas en `arrancar_hilo_visual`— sigue pendiente**; lo que hay hoy protege el invariante, no elimina la carrera. |
| I18 | **Citas `archivo:línea` stale en documentación y en comentarios de producción.** **Quince ocurrencias** de la forma `app.py:NNN` en `app.py`, `PROGRESO.md` y `TalleCNNspec.md`, cuyos números **no corresponden ya** a lo que citan. **ANCLADAS POR SÍMBOLO, no por línea** (ver la nota de §4.3.b al final de esta entrada): **(a)** la **AUTOCITA** del comentario de la copia del índice de snapshots, dentro de `app.solicitar_visual`, cita `app.py:242`; su ancla real es la línea `del modelo_dict["snapshots"][e]` de `app._revertir_epoca_abortada`. Verificado: en `51c6503`, cuando se escribió el comentario, `app.py:242` **SÍ era** esa línea. **(b)** tres sitios —dos en `PROGRESO.md` y el bloque ⚠️ de D35 en `TalleCNNspec.md` §7.2— citan `app.py:91` para la asignación `motor.etiquetas_carrete = list(range(n_clases))`, dentro de `app.regenerar_enjambre`. **(c)** tres sitios de `PROGRESO.md` citan `app.py:65` para la llamada a `datos.obtener_dataset` dentro de `app.cargar_dataset`. **(d)** un sitio cita `app.py:89-90` para la asignación de `motor.mu` y `motor.sigma`, también en `app.cargar_dataset`. **(e)** un sitio cita `app.py:80`. **⚠️ DISTINCIÓN QUE NO SE PUEDE PERDER**: **seis de las quince ocurrencias — las del punto 3 de la observación de §4.1.b, el mapeo viejo→nuevo (`app.py:91`→`:108`, `app.py:65`→`:79`…)— NO SON CITAS VIVAS.** Son el **registro histórico** de aquel episodio de deriva, sus números **son el dato**, y **renumerarlas o simbolizarlas falsearía el registro**. Cualquier corrección futura tiene que **distinguir cita viva de número histórico**, y un buscar-y-reemplazar **las trata igual**. **POR QUÉ ES UNA INCIDENCIA Y NO OTRA NOTA**: la **observación 3 de §4.1.b** ya declaró esta corrección "pendiente, registrada aquí" y ya fijó la convención de **anclar por SÍMBOLO**; sesiones después las citas seguían sin corregir y habían acumulado **más deriva**. El mecanismo de "pendiente en un párrafo" **no recogió la deuda**, y por eso lleva número. Es la familia de **I06**: información correcta en un sitio que ya no dice lo que decía. **⚠️ ACTUALIZACIÓN §4.3.b — ESTA ENTRADA SE PUDRIÓ A SÍ MISMA EN DOS COMMITS.** Nació en `ca26348` registrando las derivas con números concretos, y esos números dejaron de valer casi de inmediato. **`f5f7f49`** retiró `import visual` de `app.py` y desplazó **una línea** todo lo posterior: la autocita pasó de la 479 a la 478, su ancla de la 281 a la 280, `etiquetas_carrete` de la 163 a la 162 y `obtener_dataset` de la 134 a la 133. Y el propio **`ca26348`**, al insertar la entrada de §4.3.a, movió sus referencias a `PROGRESO.md` y a la spec. Una entrada **sobre citas podridas** que **se pudre en dos commits** es la evidencia más limpia que esta incidencia va a tener, y por eso sus anclas **pasan a ser simbólicas**: un nombre de función no se desplaza porque entre o salga un import. Lo que queda por hacer es **lo mismo en los quince sitios citados**, que siguen con su número; esta entrada ya no. **CORRECCIÓN PROPUESTA cuando se toque**: sustituir cada **cita viva** por su ancla de **símbolo**, y reservar `archivo:línea` para **evidencia fechada contra un commit** concreto —donde el número es parte del dato, como en las seis históricas. **⚠️ AMPLIACIÓN §4.3.c — UNA CITA VIVA MÁS, encontrada al auditar el alcance de un commit de documentación y registrada aquí SIN corregirla.** La §14 de `TalleCNNspec.md` cita `estados.EstadoApp` (`estados.py:28-39`) y afirma que tiene **7 campos**. **Las dos cosas son falsas hoy**: esas líneas son la constante `CONVERGED`, el diccionario `ETIQUETA_BOTON` y, en la última, el `class EstadoApp:`; la clase empieza después y tiene **9 campos**. **NO ES UNA DE LAS SEIS HISTÓRICAS** —las seis son `app.py:NNN` y viven en este archivo—, así que **no está protegida y SÍ se corrige** cuando se aborde I18, anclando **por símbolo** (`estados.EstadoApp`, sin números) y arreglando también el recuento de campos. **POR QUÉ SE REGISTRA AQUÍ EN VEZ DE ARREGLARSE ALLÍ**: el commit que la encontró tocaba la §14 por otra deuda (I22), y colar la corrección de una deuda ajena en el commit de otra cosa **esconde su procedencia** — es exactamente lo que I22 dice por escrito que no se haga. Pero dejarla sin anotar la habría perdido hasta un commit futuro que puede no llegar, así que **registrar la deuda sí entra**: eso es lo que esta entrada hace. |
| I33 | **Los números en GPU no son bit a bit reproducibles entre corridas.** Dos corridas idénticas dan el **primer modelo igual** y los demás distintos, del orden de **1e-5** en `J_train`. **NO LA INTRODUCE D171**, y está comprobado por las tres vías: el **orden de lotes es el mismo** en las dos corridas —huella del primer lote de cada recorrido—, la diferencia **aparece igual con `num_workers=0`**, sin forkserver ni procesos persistentes, y **desaparece** con `torch.backends.cudnn.deterministic = True`. En **CPU la reproducción es exacta**. La causa es la elección de algoritmos de cuDNN, que no es determinista por defecto. **NO SE ARREGLA**: fijarla cuesta velocidad, y 1e-5 no cambia ninguna lectura de la suite —las diferencias que los módulos enseñan son de 1 a 3 puntos porcentuales. **Lo que sí exige** es no atribuir a un cambio de código diferencias de ese orden: para comparar dos versiones en GPU hay que mirar milésimas, no cienmilésimas. Medida por Claude Code al comprobar el cambio de barajado de D172. |
| I21 | **No hay REINTENTO cuando la parada del hilo de entrenamiento agota su plazo.** Cuando `app.detener()` no logra parar el hilo dentro de `TIMEOUT_JOIN_HILO_S`, **vuelve SIN transicionar** y el estado se queda en **RUNNING**. **Eso es correcto y deliberado**, y su propio comentario lo dice: refleja **la realidad**, porque el hilo **sigue vivo**. Lo que **NO existe** es el **camino de vuelta** para cuando el hilo muere **un instante después**: **nadie vuelve a comprobarlo**, el bucle de render **no consulta si sigue vivo**, y el programa se queda en **RUNNING con un hilo muerto** hasta que el usuario **pulsa por segunda vez**. **Ese segundo clic es el ÚNICO mecanismo de recuperación que hay**, y no está documentado en ninguna parte de la interfaz. **⚠️ DISTINTA DE I12, y la distinción importa**: **I12** es que el hilo **tarde más del plazo** —no determinista, sin patrón, causa sin confirmar—; **I21** es que, **cuando eso pasa, no hay reintento**. La una **destapa** a la otra, pero se **arreglan por separado**: registrarlas juntas ataría el arreglo de I21 —local y acotado— a resolver antes I12, que lleva **meses abierta** y exige instrumentar el `join`. **Observada en la PCU durante §4.3.b**; en la misma sesión hubo **cuatro paradas rápidas y una lenta**, el mismo reparto que I12 registra. **POR QUÉ NO SE ACOMETE AQUÍ**: el arreglo natural —que el bucle de render compruebe si el hilo murió y **complete la transición**— toca la **máquina de estados**, que es lo más delicado del programa y lo que D31 y D44 dejaron con una dirección de dependencia estricta. No es una línea, y no va dentro de una subtarea de dibujo. **⚠️ ACTUALIZACIÓN §4.4 — CONFIRMADA POR LECTURA, con la cita delante.** La transición a PAUSED **cuelga del éxito de la espera**, y está en `app.detener()`: `if not detener_hilo(): estados.notificar(...); return` — `estados.detener()`, que es la única línea que hace RUNNING → PAUSED, queda **después de ese `return`**. Por eso el botón sigue diciendo «Detener»: `ui.sincronizar_controles` lo repinta desde `estados.ETIQUETA_BOTON`, y el estado no se movió. Y por eso el **segundo clic es inmediato**: para entonces el hilo ya murió y `detener_hilo` sale por su primera rama, sin `join`. **LO QUE ESTO AÑADE**: el segundo clic no completa la parada anterior — **funciona porque el hilo ya se murió solo**. Entre el `return False` y ese clic, `motor.modelos` estuvo siendo escrito por un hilo que la aplicación creía detenido. **Sigue ABIERTA y sigue siendo distinta de I12**: I12 es que el hilo tarde de más, I21 es que cuando eso pasa no haya reintento. **NO SE ARREGLA AHORA**, por proporción y por la misma razón que ya registraba esta entrada: toca la máquina de estados. |


> ✅ **LAS CUATRO COSAS QUE SE COBRABAN EL MISMO DÍA YA ESTÁN COBRADAS.** Esta
> caja avisaba de cuatro, para el día que se conectaran los cinco botones de
> módulo o el selector de conjunto de datos. Las dos primeras se pagaron al
> conectar los módulos: **I26** en la rejilla del enjambre y la lista de dibujo
> que `before` dejaría debajo de la galería (D109), las dos por **D124**, y
> **I32**, el cargador aumentado, por **D121**. La cuarta se pagó al conectar el
> selector: las veintiséis clases de EMNIST-Letters, no vistas nunca (D110), se
> vieron con **D178**, y con ellas **I26 entró también en el carrete**, que
> desde **D179** repuebla sus texturas y libera sus alias después del borrado.

## BUGS / ISSUES RESUELTOS

| ID | Descripción |
|----|-------------|
| I36 | **"TalleCNN no responde" al arrancar, con la ventana negra.** Desde el 2026-09-24. **Medido**: el plazo de GNOME es de 5000 ms y `app._calentar_cargadores` bloqueaba el bucle de dibujo entre 5.2 y 6.3 s antes del primer fotograma, unos 3 s por cargador. **✅ RESUELTA en `f240d0b` (D185)**: la carga dibuja un fotograma entre fase y fase, sin ejecutar callbacks. **Observado por Miguel**: el aviso ya no sale. Ver "I36 cerrada (D185)". |
| I19 | **Una época ocho veces más lenta, en un solo modelo y una sola vez.** En la corrida de verificación de `f5f7f49`, **época 3**, el modelo `id=0` (Kernel 3×3) tardó **11.5 s** mientras los otros dos tardaron **1.4 s** y **1.5 s**; las épocas contiguas volvieron a **1.4–1.5 s en los tres**. Un factor de **ocho**, sin correlato en ninguna otra celda ni en ninguna otra época. **UNA SOLA OBSERVACIÓN, no reproducida, causa DESCONOCIDA.** Se registra como observación y no como diagnóstico: la hipótesis más barata es **interferencia ajena de la máquina** —otro proceso, térmica, planificador— y no hay nada que la respalde ni que la descarte. **Por qué se anota pese a ser n=1**: la **duración de época es el denominador** contra el que hay que medir el coste de `visualizador.calcular_paquete`, y esa medición **sigue PENDIENTE** desde §4.2.c.3 —hoy solo existe una cota inferior de 32.784 ms, que no es una duración—. Si el denominador puede variar ×8 sin aviso, el margen que se calcule contra él **no significa lo que parece**. **Qué haría falta para cerrarla**: instrumentar la duración por modelo y por época y mirar si vuelve a aparecer; una segunda observación la convertiría en un bug y su ausencia en varias sesiones la cerraría como ruido. **⚠️ ACTUALIZACIÓN §4.3.b — LO QUE FALTABA YA NO ES INSTRUMENTAR.** La instrumentación pedida **YA EXISTE**: las líneas de entrenamiento imprimen la duración **por modelo y por época**, y en **todas** las corridas de §4.3.b los tres modelos se mantuvieron en **1.4–1.5 s**, **sin reaparición del pico**. **NO SE CIERRA**: una ausencia no es prueba, y el pico sigue siendo **n=1**. Lo que cambia es el *qué haría falta*: no hace falta instrumentar —eso está hecho—, hace falta **que vuelva a ocurrir**, y entonces es un bug, **o que pasen suficientes sesiones sin que ocurra**, y entonces se cierra como ruido. **⚠️ ACTUALIZACIÓN §5.6 — VOLVIÓ A OCURRIR, MUCHAS VECES: DEJA DE SER n=1 Y ES UN BUG.** Observado por Miguel con §5.6 en el árbol: el modelo del **índice 0** marca **6.6, 11.6 o 16.6 s** en épocas sueltas mientras los demás se quedan en 1.5–1.6. Sigue a la **posición** y no al modelo —probado con 1×1, 3×3 y 5×5 en primer lugar— ni al modelo **seleccionado**: con la segunda celda seleccionada se quedó en el índice 0, lo que descarta los feature maps del seleccionado. **LA ARITMÉTICA ES LA MISMA QUE LA DE ESTA ENTRADA**: los tiempos son 1.6 s más un múltiplo **exacto** de 5.0 s, y el 11.5 s original es 1.5 más dos de esos múltiplos. 5.0 s es `MP_STATUS_CHECK_INTERVAL` de torch 2.5.1, el plazo con que PyTorch espera a cada proceso de carga de un `DataLoader` al matarlo y también el que usa para esperar datos en la cola. **Esto es una LECTURA de las cifras, no una medición**: nadie ha cronometrado ese plazo ocurriendo. **MEDIDO POR CLAUDE CODE**, cuatro modelos y 20 épocas, descomponiendo cada recorrido en crear iterador / bucle de lotes / cierre: **solo el índice 0 crea sus procesos de carga mientras el hilo visual calcula —14 de 14 épocas, contra 3 de 17, 0 de 16 y 2 de 19 en los otros tres—**, que es la asimetría que explica por qué siempre le toca al primero: entrena justo en el cambio de época, cuando el hilo visual recalcula los mapas del enjambre. Y con `persistent_workers=True` el índice 0 baja de **1.597 s a 1.340 s** y solo queda **una** bifurcación de procesos en toda la sesión, frente a unas 160. **⚠️ CLAUDE CODE NO REPRODUJO EL PICO** en ninguna corrida, todas en la misma máquina: 66 pasos medidos, el cierre de procesos más largo fue de **2 ms** y ninguno pasó de 4.5 s. El solape con el hilo visual es necesario pero **no suficiente**: aquí solapó 14 de 14 veces sin atascarse una sola. **QUÉ SIGNIFICA HOY**: el costo viene de los procesos de carga de `loader_train` y `loader_test` —no del subconjunto de medición de D167, que ya no los usa— y se le carga a quien entrena primero en cada época, así que la tarjeta "tiempo/época" de Panel 4 (D169) **rompe la comparación entre modelos en su primera línea**. **QUÉ FALTA**: el desglose dirá sin ambigüedad si los segundos caen al crear el iterador, esperando el primer lote o al cerrar —el plazo de 5.0 s se usa en dos sitios, así que un proceso atascado al nacer no cuesta en el cierre sino esperando datos—, pero hay que correrlo **donde el fallo aparece**. El arreglo va con **I12** y con la nota de §4.4 sobre `persistent_workers`: los tres son la misma familia, hilos y plazos de PyTorch. **✅ CERRADA en `51ca052` — CAUSA ESTABLECIDA Y ARREGLADA (D171, D172).** El desglose que faltaba se hizo, y los segundos no estaban en ninguno de los dos sitios que esta entrada barajaba: caían **enteros** en la llamada que **agota** el iterador del cargador de **entrenamiento** —nunca el de prueba—, que es donde `_MultiProcessingDataLoaderIter._next_data` llama a `_shutdown_workers()` antes de lanzar `StopIteration`, con un `join` de 5.0 s por proceso. Cinco, diez y quince segundos son uno, dos y tres procesos atascados. **LA CAUSA DEL ATASCO SIGUE SIENDO INFERIDA dentro de TalleCNN**: el cerrojo del búfer de la salida estándar, heredado tomado por `fork()` desde un programa con hilos. Nadie lo ha cronometrado ocurriendo aquí; el mecanismo está reproducido aparte en `experimentos/fork_cerrojo.py`. **QUIÉN VIO QUÉ**: *Miguel*, en pantalla y en su terminal — el pico con `python main.py` y su ausencia con `-u`, la columna "agotar" con 5, 10 y 15 s solo en el cargador de entrenamiento del primer modelo activo (CSV `081156` y `083504` sin `-u`, `084001` con `-u`), los huecos sin actividad en btop —el proceso espera, no trabaja—, y "agotar" en cero con el arreglo puesto (CSV `091233`); *Claude Code* — el arnés que reparte cada recorrido hasta no dejar ningún segundo sin asignar, la lectura del torch instalado, la memoria, las paradas cronometradas, el control negativo del cierre y la explicación del cambio de números; *Claude en la web* — la lectura de los 5.0 s como `MP_STATUS_CHECK_INTERVAL`, la hipótesis del cerrojo y la reproducción mínima. **HIPÓTESIS DESCARTADAS**: los procesos del cargador de medición de D167 —el arreglo no curó el pico—; la carga de CPU de la máquina; la interacción con la ventana; y el modelo seleccionado —el pico se quedó en el índice 0 con la segunda celda seleccionada—. Ver la sección de D171–D172 y **A15**. |
| I32 | **El cargador de datos aumentado solo existía si el arranque fue en Variantes.** `app.cargar_dataset` lo construía una sola vez, dentro de `app.arrancar()`, y solo si el módulo activo en ese momento era Variantes. Entrar a Variantes después lo dejaba en `None`, y `avanzar_enjambre` caía al cargador normal **sin aviso**: los modelos de aumento entrenaban sin aumento con sus etiquetas diciendo lo contrario, una **comparación falsa y plausible**. **✅ RESUELTA en `9148f16` (D121) y vista funcionar en `6589574`**: la construcción sale a `datos.crear_loader_aumentado`, que `app.cambiar_modulo` llama al entrar en Variantes, y la caída silenciosa pasa a `RuntimeError`. **Corrida buena, de Miguel**: entrada a Variantes y entrenamiento sin error. **Control negativo, de Miguel**, con la construcción anulada temporalmente: `RuntimeError: El modelo 3 ('V3 Aug') pide entrenamiento con aumento (usar_aug=True) y el cargador aumentado no está construido`. |
| I29 | **El botón del módulo activo no se distinguía de los otros cuatro.** Observado después de `0755fd6`, con el tema enlazado solo a ese botón —`dpg.get_item_theme` lo confirmaba— y sin que se viera. **✅ CERRADA POR SÍNTOMA Y NO POR CAUSA, en `6589574`.** El resaltado se ve: el botón pulsado se resalta y el anterior deja de estarlo, observación de pantalla de Miguel. **Pero D122 y D123 cambiaron a la vez dos cosas** —que los botones estén habilitados y el estado para el que se declara el tema— **y no se probó una sin la otra**, así que no se sabe cuál de las dos lo arregló, ni si fue la combinación. **La causa sigue sin aislar.** Las dos hipótesis de la entrada original —que el tema de item con `enabled_state=False` no ganara al componente `mvAll` del tema global, o que `mvThemeCol_Button` no fuera el color con que Dear PyGui dibuja un botón deshabilitado— **ni se confirmaron ni se descartaron**. Si algún día se vuelve a deshabilitar un botón con tema propio, esto vuelve a estar abierto. |
| I28 | **El desplegable de conjunto de datos SIGUE mostrando un solo elemento.** Observado en pantalla **después** de `0755fd6`, al arrancar y también después de reiniciar: al abrirlo aparece solo `Fashion-MNIST` en vez de los cuatro conjuntos. **⚠️ EL INFORME DE `0755fd6` LO DIO POR RESUELTO Y NO LO ESTÁ.** Aquel commit afirmó, tanto en su mensaje como en su informe, que *«que se viera uno solo era consecuencia del tema deshabilitado sin definir»*. **Esa afirmación es FALSA**: el tema se definió y el síntoma persiste. Se registra aquí y **no se corrige en el comentario del código**, porque éste es un commit de documentación (D53) — quien lea aquel mensaje tiene que poder llegar a esta entrada. **LO QUE SÍ QUEDA ESTABLECIDO**: el cableado es correcto. `ui._controles_barra_global` construye el desplegable con `config.DATASETS_DISPONIBLES` entera, y `get_item_configuration("combo_dataset")["items"]` devuelve los cuatro, con `Fashion-MNIST` como valor seleccionado porque es el que de verdad está cargado. Así que el problema **no es de qué se le pasó al widget**. **LO QUE NO QUEDA ESTABLECIDO ES LA CAUSA.** Hipótesis sin comprobar, y se registran como hipótesis: que un `combo` deshabilitado no dibuje sus selectables dentro del emergente, o que el tema de D98 los pinte de un color que no se distingue del fondo del emergente. **Cómo empezar a cerrarla**: habilitar el desplegable temporalmente y mirar si entonces salen los cuatro — eso separa "es por estar deshabilitado" de "es por otra cosa" con una sola observación. **✅ CERRADA POR SÍNTOMA Y NO POR CAUSA, en `1ef9425`.** Con el desplegable **habilitado** (D178) salen los cuatro conjuntos: observación de pantalla de Miguel. Eso responde a la pregunta con que se cerraba la entrada —separar «es por estar deshabilitado» de «es por otra cosa»— y es la primera de las dos. **LO QUE SIGUE SIN ESTABLECERSE ES EL MECANISMO**: qué hacía Dear PyGui con el desplegable deshabilitado para enseñar un solo elemento. Las dos hipótesis que registraba la entrada —que un `combo` deshabilitado no dibuje sus selectables, o que el tema de D98 los pinte de un color que no se distingue del fondo del emergente— **ni se confirmaron ni se descartaron**, y nadie va a volver a deshabilitarlo, así que seguramente no se sabrá nunca. Es el mismo patrón de I29 y el mismo de la caja de arriba: la configuración de Dear PyGui no es autoridad sobre su comportamiento. |
| I26 | **`delete_item` no libera el alias en la misma pasada.** Borrar un item y volver a crear otro con el **mismo tag** dentro de la misma pasada revienta con `Alias already exists`, envuelto en un `SystemError` desde el binario de Dear PyGui, en medio del bucle de dibujo. **✅ Resuelta en la galería en §4.4** con `ui._liberar_alias`, que suelta los alias **después** del borrado. **✅ RESUELTA TAMBIÉN EN LA REJILLA en `6589574` (D124)**, que estaba viva y a salvo solo porque la firma del enjambre cambiaba una vez por sesión: con los botones de módulo conectados dejó de ser cierto. `_destruir_rejilla` libera ahora los alias de las texturas `tex_celda_{id}` y del propio registro, que también se recrea con su mismo tag. **Por construcción, sin control negativo propio en la rejilla**: que el alias revienta sin liberarse está medido en la galería. Lo observado por Miguel es que varios cambios de módulo seguidos no dan ningún error en consola. |
| I31 | **El desbordamiento de la barra global estaba oculto por un clamp.** `ui._ajustar_spacer_barra` escribía el espacio restante con `max(1, restante)`, y ese `max` convertía en 1 un resultado negativo: cuando el contenido no cabía, el espaciador se quedaba en 1 px y el logo se dibujaba a partir de ahí, **saliéndose de la ventana sin que nada lo registrara**. Existía desde que se construyó la barra y estaba dormido porque el logo cabía por un margen de un par de píxeles; el segmento del dispositivo (D103) gastó ese margen. Medido a 1100×720 contra el árbol del commit anterior: el texto pasó a terminar unos 105 px más a la derecha y el logo, de unos 204 px de ancho, perdió unos 100. **✅ CERRADA por D105** (`e561252`): el logo se oculta cuando no cabe. |
| I25 | **La rejilla del enjambre se quedaba del tamaño anterior para siempre al redimensionar.** ⚠️ **ENTRADA RETROACTIVA**: esta incidencia se resolvió en `1b4e525`, durante §4.3.c, y **su identificador vivía solo en seis comentarios de `ui.py` y en el mensaje de ese commit** — nunca llegó a este archivo, que se quedaba en I24. La encontró el barrido de identificadores de §4.4; ver **A11**. **La causa**: el redimensionado marca la geometría sucia en el **mismo** fotograma en que pide los tamaños nuevos con `configure_item`, pero `ui._medir_franja` pregunta por el tamaño **CONCEDIDO** —a propósito— y el concedido va **un fotograma por detrás** del pedido. El bloque de geometría recalculaba con las medidas **viejas**, apagaba la marca, y la medida buena llegaba al fotograma siguiente **sin nadie que la recogiera**. **El síntoma que despistaba**: un clic **sobre** una celda corregía la rejilla y un clic en el **hueco** no, porque `_cb_clic_enjambre` reusa `marcar_geometria_sucia` y `celda_en_punto` devuelve `None` en el hueco. **La corrección**: el bloque **(2-ter)** de `ui.sincronizar_celdas` **compara** la medida actual contra la que se pintó (`_medida_pintada`) y marca por su cuenta. **Se compara en vez de esperar un fotograma**, y eso es lo que la hace robusta: esperar ataría el arreglo a que el desfase sea de uno, que es lo medido hoy pero no algo que Dear PyGui prometa, y comparar funciona además cuando el gestor de ventanas concede algo distinto de lo que se pidió. **El patrón se reutilizó tal cual en §4.4** para la galería, con `_geometria_galeria` haciendo de `_medida_pintada`. |
| I22 | **La §14 de la spec declara el diccionario de modelo con una clave MENOS de las que crea el código.** Falta **`usar_aug`**, ausente de `TalleCNNspec.md` §14 desde que entró en `enjambre._crear_modelo` con **`9064e7e`** (Etapa 3, §3.3). **Detectada al documentar §4.3.b**, contando las claves para añadir `grad_cam_recibido`. Con esa clave añadida en la misma pasada, **la spec declara 19 y el código crea 20**. **NO SE CORRIGIÓ ALLÍ A PROPÓSITO**: colar una clave de **Etapa 3** en el commit de cierre de una subtarea de **dibujo** escondería su procedencia, y el historial diría que `usar_aug` se documentó al pintar la rejilla — que es exactamente la clase de rastro falso que estas entradas existen para evitar. **POR QUÉ ES UNA INCIDENCIA Y NO UN OLVIDO**: una estructura de datos declarada **incompleta no falla, solo miente**. No hay excepción, no hay aviso y no hay forma de que una corrida la delate; lo único que hace es que quien lea la §14 para saber qué campos tiene un modelo **se lleve una respuesta incorrecta**, y ya costó **un turno entero de trabajo con la §14 en la mano**. Es la familia de **I06** y **I18**: información correcta en un sitio que **ya no dice lo que decía**. **CORRECCIÓN cuando se toque**: es **una línea** —añadir `usar_aug: bool` al bloque `modelos: list[{…}]` de la §14—, pero **su commit tiene que ser de documentación y propio**, y **citar `9064e7e`**, para que el registro diga las dos cosas: **cuándo entró la clave** y **cuándo se documentó**. Un arreglo de una línea metido de rebote en otro commit borra esa distancia, que es justamente el dato. **Conviene además contar el resto**: esta entrada nace de encontrar UNA clave sin declarar, y nadie ha verificado que sea la única discrepancia entre la §14 y las estructuras reales. **✅ CERRADA en el commit de higiene documental de §4.3.c.** `usar_aug` queda declarada en la §14, **entre `optimizador` e `historial`**, que es su posición en el diccionario real, y el commit **cita `9064e7e`** como pedía esta entrada: el registro dice ahora las dos cosas, **cuándo entró la clave** y **cuándo se documentó**, y la distancia entre ambas se conserva. **EL RECUENTO QUEDA CERRADO EN 20**, y esta vez comprobado **en las dos direcciones** —ninguna clave del código falta en la §14 y ninguna de la §14 sobra en el código—, que era la reserva con la que nació la entrada: *«nadie ha verificado que sea la única discrepancia»*. Lo era. **Y NO ERA EL ÚNICO DEFECTO DE LA §14**: en la misma pasada se encontró que `grad_cam_actual` estaba declarado `np.ndarray|None` cuando guarda el `ResultadoGradCAM` **entero** — una clave sin declarar y un tipo falso, en la sección que se consulta para escribir contra el diccionario de modelo. De ahí sale la regla que queda anotada en la §14: **cuando se toque el diccionario, se toca la §14 en el mismo commit**. |
| I24 | **La clave de repintado no detectaba el primer paquete de la época CERO, y ese mapa no se pintaba nunca.** **QUÉ PASÓ**: la clave triple de **D73** no contenía `grad_cam_recibido`, así que no detectaba el paso de falso a cierto cuando la época no cambiaba. Y no cambia **justo en el arranque**: `grad_cam_epoca` nace valiendo cero y el primer paquete es de época cero, de modo que la clave era idéntica antes y después. Consecuencia: **el mapa de la época cero no se pintaba nunca**. La celda se quedaba negra hasta la primera época, y el desfase **no duraba unos fotogramas**: era permanente — sesenta fotogramas seguidos con cero repintados, y en reposo, sin pulsar Entrenar, no se repintaba jamás. **POR QUÉ NO SE VIO**: porque el síntoma se parecía a la conducta correcta. Una celda negra al arrancar es exactamente lo que **D74** manda pintar mientras no ha llegado nada, y a la primera época todo se ponía en su sitio. Y porque el diagnóstico **ya estaba escrito**: el comentario de `grad_cam_recibido` en `enjambre.py` explica con precisión que esa marca no se deduce de la época, **porque esa época vale cero al nacer el modelo**. Alguien razonó el caso, creó un campo entero para distinguirlo, y el campo se quedó fuera de la clave que decide si la celda se repinta. No hubo deriva entre prosa y código: hubo un **razonamiento correcto que no se aplicó donde hacía falta**. **CÓMO SE ENCONTRÓ**: sondeando la clave antes y después del primer paquete —`(1,0,0)` y `(1,0,0)`— **antes de escribir una línea**, al ir a conectar el rótulo con el motor. **LO QUE DEJÓ POR EL CAMINO**: el rótulo tuvo clave propia durante dos commits (`34ffc35` y hasta `ebe471d`), y esa clave parcheaba el rótulo pero **empeoraba la coherencia**: en el arranque la del rótulo detectaba el cambio y la de la textura no, de modo que el peor caso era **un cuadro negro con una predicción segura debajo**. Antes, con las dos mitades desincronizadas hacia el mismo lado, el error era invisible; con el parche pasó a ser **visible y contradictorio**. **Y BLOQUEABA LO QUE VENÍA**: el mapa que no se pintaba es el de la época cero, que es el objeto entero de **D67** y de **RP04**. No era una incidencia de §4.3.b para archivar: sin cerrarla, D67 no habría tenido nada que marcar. **✅ CERRADA por D82** (`ebe471d`), que mete la marca en la clave, la lleva a cinco campos y **retira la clave propia del rótulo**. |
| I23 | **Ningún arnés afirmaba qué TIPO quedaba en `grad_cam_actual`.** **QUÉ PASÓ**: los dos arneses que pasaban un paquete por el motor verificaban la **marca de recibido** (`verificar_43b_motor.py`) y la **clave** (`verificar_43b_clave.py`), pero ninguno el tipo del campo. **POR QUÉ NO SE VIO**: porque el productor y el consumidor están en archivos distintos y el nombre del campo **invita al error** — hay **dos niveles de `.cam` anidados**, ya que `app._aplicar_paquete` guarda `r.cam` siendo `r` un `visualizador.ResultadoModelo` cuyo campo `cam` contiene el `gradcam.ResultadoGradCAM` **entero**, y el array vive un nivel más abajo. `ui.sincronizar_celdas` ya tenía escrito por qué es una trampa. Si alguien hubiera escrito `r.cam.cam`, los arneses habrían seguido **en verde** y el fallo solo habría aparecido **dentro del bucle de render**, con la ventana abierta. **✅ CERRADA por V7 de `verificar_43b_motor.py`** (`0505196`), que comprueba el contrato **por atributos y no por `isinstance`** —que es lo que de verdad exigen `ui.sincronizar_celdas` y `visual.texto_rotulo`—, sobre la celda sana y sobre la fallida. Su control negativo muta `app._aplicar_paquete` para que guarde el array: cae **solo V7**, y las seis anteriores siguen en verde — que es la prueba de que el hueco existía. |
| I17 | **La raya larga no renderiza en Dear PyGui.** Los títulos de panel salen como `Panel 1 ? Enjambre Grad-CAM`: el carácter `—` (raya larga) **no está en la fuente por defecto**. Los acentos y la `×` **sí** se ven (`pérdida`, `Épocas máx.`), así que el hueco es de **puntuación general** y **no** de Latin-1. **NO viene de §4.3.a**, es anterior — se registra ahora porque **los rótulos de §4.3.c usarán ese carácter** y saldría el mismo `?` bajo cada celda del enjambre. **✅ CERRADA en `66c1838`** (§4.3.c, **D77**). La raya se sustituyó por el **punto medio** (U+00B7) en las **ocho** cadenas que llegan a pantalla —cuatro títulos de panel y cuatro mensajes de notificación—, y en ninguna más. El punto medio **se confirmó EN PANTALLA**, no por medición: un interrogante ocupa lo mismo que el carácter que sustituye, así que ningún ancho medido habría delatado que no se dibujaba. **LA CAUSA NO DESAPARECE**: la fuente incrustada sigue sin cubrir U+2014, y cualquier cadena nueva que la lleve volverá a salir como `?`. Lo que impide que vuelva **no es una convención que haya que recordar**, es `experimentos/verificar_43c_raya.py`: recorre el árbol sintáctico, clasifica cada cadena literal por destino —documentación, excepción, consola, módulo que no dibuja, pantalla— y **falla** si alguna que llegue a pantalla lleva la raya. Un grep no servía: de las 128 apariciones que había al hacer el cambio, solo ocho llegaban a pantalla. |
| I20 | **El canal visual quedó ROTO por un cambio de clave hecho en UN SOLO extremo.** **QUÉ PASÓ**: **D75** amplió la clave de petición de **dos campos a tres**, pero la clave se construía en **DOS SITIOS** —`app.solicitar_visual` la **publicaba**, y `app.procesar_paquetes` la **RECONSTRUÍA** al comparar, formando `(token, paquete.epoca)`— y **solo se cambió el primero**. Una tupla de **dos** nunca es igual a una de **tres**, así que **NINGÚN paquete pudo volver a aplicarse**: `grad_cam_recibido` **jamás pasó a True** y las tres celdas se quedaron en **negro para siempre**. **POR QUÉ NO SE VIO**: **no lanza** —comparar tuplas de distinta longitud es legal y devuelve `False`—, **no avisa**, y el **único síntoma** era el contador de paquetes superados, que **solo se imprime al cerrar**. Y el **docstring de `procesar_paquetes` describía CORRECTAMENTE el código roto**, así que **leerlo no delataba nada**. **CÓMO SE ENCONTRÓ**: por el **contador al cerrar** y por **descarte** —volver al commit anterior devolvía las imágenes—, **no por lectura del código**. **QUÉ FALTABA**: **ninguna verificación comparaba la clave publicada con la que volvía**. Ahora la hay: `experimentos/verificar_43b_clave.py`, **4/4**, cuyo **control negativo reproduce este bug exacto**. **✅ CERRADA en `28faa2e` por D76**, que elimina el segundo sitio: la clave **viaja como dato** por las colas y ya no hay nada que sincronizar. **⚠️ NO BUSQUES EL COMMIT CULPABLE**: el estado con **D75 sin D76** existió **solo en el árbol de trabajo** y **NUNCA se comprometió**, precisamente porque un arreglo no puede ir sin su causa. Buscar un commit con D75 sola **no dará nada**. |
| I16 | **La verificación extra del andamio NO discrimina.** La cifra ofrecida como evidencia de que la celda no era un cuadro plano fue `varianza espacial del RGB: 0.056898 (0.0 sería un cuadro plano)`. **No sirve**: una imagen de Fashion-MNIST **sin ningún mapa encima** también tiene varianza espacial, así que una `componer_celda` que **ignorase el mapa** pasaría esa comprobación — precisamente lo que el **control negativo** del arnés demuestra que hay que poder detectar. Un reshape equivocado en la conversión `(C,H,W)→(H,W)` **tampoco** se detectaría. **LO QUE SÍ DISCRIMINARÍA, y sin montar ventana**: componer **dos veces**, una con el mapa real y otra con un mapa de ceros, y medir la **diferencia máxima entre ambas salidas** — distinta de cero, y con su **posición** donde el mapa es alto. Muere con el andamio en §4.3.b, pero **mientras viva, su verificación no vale como evidencia**. **✅ CERRADA en `f5f7f49`, por desaparición de su objeto.** La verificación que no discriminaba era del andamio y murió con él. No se "arregló": dejó de existir, que para una prueba que no probaba nada es el desenlace correcto. |
| I15 | **Rama de tres canales escrita y NUNCA ejecutada.** La conversión de `(3,H,W)` a `(H,W,3)` en `_andamio_celda_43a` (`app.py`, rama `else` del `if tensor.shape[0] == 1`) **no se ha corrido ni una vez**: la única corrida fue **Fashion-MNIST, de un canal**. **Que V6 pase NO cubre esto** — V6 prueba `componer_celda` recibiendo **ya** un `(H,W,3)` bien formado, no la conversión que se lo entrega, que es la pieza sin ejercitar. Es exactamente el modo de fallo que atrapó **V2 en §4.1.b**, donde la variante rota con `.reshape(H,W,3)` daba las tres medias **casi idénticas** y hubo que **medirlas** para verlo: a ojo, la celda era plausible. **Se pisa al primer arranque con SVHN.** **✅ CERRADA DEL TODO en `f5f7f49`.** La rama nueva y verificada entró en `d236c49` (`datos.tensor_a_fondo`, V2 del arnés la ejercita con valor, mu y sigma distintos por canal), pero hasta `f5f7f49` **convivían dos ramas**: la nueva y la vieja del andamio, que seguía sin ejecutarse. La incidencia no era "falta una función" sino "hay código no ejecutado", y eso no se cierra escribiendo la buena: se cierra borrando la mala. |
| I14 | **Carrera del dict de snapshots en el ensamblado de la petición visual.** `app.solicitar_visual()` iteraba `modelo_dict["snapshots"]` a nivel de Python en el **hilo principal** mientras el hilo de entrenamiento inserta claves (`enjambre.paso_modelo`) y las borra (`enjambre._purgar_snapshots_posteriores`, `app._revertir_epoca_abortada`). Dos ventanas con una sola causa —`snapshots` era un **alias** del dict vivo—: **(a1)** `RuntimeError` durante la iteración del clamp de D48, **(a2)** `KeyError` entre el clamp y la lectura del `state_dict`. **Ninguna capturada**: el render loop no envuelve nada, así que cualquiera de las dos mataba la aplicación. **Por qué sobrevivió a D41**: el modelo PUSH eliminó la carrera para el **hilo visual**, que recibe la petición ya ensamblada, pero no para el **ensamblador** — la carrera no desapareció, se **mudó**, y D41 se leyó como si la hubiera cerrado del todo. **Era inalcanzable** mientras nadie llamara a `solicitar_visual()`; el cableado de §4.2.c.3.1 la habría hecho alcanzable. **CORREGIDO por D58** (`51c6503`): la ligadura pasa a `modelo_dict["snapshots"].copy()`, copia del **índice** y no de los pesos. **Evidencia en las dos direcciones**, con `experimentos/verificar_carrera_snapshots.py`: sin D58 (`8867e98`) C2 dio **119 y 11389** `RuntimeError` de iteración y **2 y 148** `KeyError`, y C3 un `KeyError` determinista; con D58, **0 en las cuatro cubetas** y bajo **más presión** (~133 M y ~141 M mutaciones contra ~107 M), y C3 en silencio. Coste **+9.0 %** en C4, ≈244 ns por copia. **Guardián**: ese mismo arnés, convertido de diagnóstico a **regresión**, con la referencia medida fijada en `REF_COMMIT = "8867e98"`. **Residuo declarado**: la copia no elimina el desfase temporal, lo vuelve inofensivo — ver §4.2.c.3.0. |
| I06 | **REABIERTO tras auditoría de verificación previa a Etapa 4** (2026-08-14), **RESUELTO en §4.0.b** (2026-08-17). La entrada I06 original afirmaba que `reiniciar()` se había corregido para transicionar a IDLE, pero el código real transicionaba a RUNNING — el fix reportado no había aterrizado en disco. **Corrección real aplicada en §4.0.b (D16)**: `reiniciar()` ahora delega en `resetear()` y va a IDLE. Verificado contra disco: `grep -n "transicionar(RUNNING)" estados.py` → solo en `iniciar_entrenamiento()` y `continuar()`, nunca en `reiniciar()`; y prueba programática con contexto DPG: `estados.app.estado='PAUSED'; estados.reiniciar()` → `IDLE 0`. **Lección que se mantiene**: un cambio reportado por CC no está aplicado hasta verificarlo contra disco; el resumen de una sesión no es evidencia. |
| I01 | `bind_item_theme` sobre `group` no aplica `ChildBg` — corregido moviendo el bind al `child_window` contenedor |
| I02 | Logo con fuente bold: `draw_text` en dpg no soporta bold nativo ni posicionamiento relativo confiable — resuelto cargando PNG externo |
| I03 | `add_item_deactivated_after_edit_handler(parent=widget)` falla con error de padre incompatible — requiere `item_handler_registry` + `bind_item_handler_registry` |
| I04 | `cb_pausar` no actualizaba el texto de estado — añadido `set_value("txt_estado_p1", "Estado: PAUSED")` |
| I05 | Checkboxes del Patrón 3 quedaban deshabilitados por estar en `TAGS_CONFIG` — removidos de la lista; solo sliders y combos se deshabilitan al entrenar |
| I07 | `_cargar_cache_norm()` devolvía mu/sigma como listas (json.load), no tuplas — `mu == mu2` daba False entre caché y cálculo fresco aunque los valores numéricos coincidieran. Corregido convirtiendo a tuplas al leer el JSON. |
| I08 | ⚠️ **EMNIST-Letters no se podía entrenar** (era B01). torchvision entrega targets `1..26` pero la arquitectura usa `n_clases=26` y `CrossEntropyLoss` espera `0..25`: `IndexError: Target 26 is out of bounds`. **Uno de los cuatro datasets estaba roto en producción.** Detectado en §3.5 al preparar la Fase 2; corregido en §3.6 con `target_transform=_target_emnist` en `_cargar_torchvision`. **Por qué pasó**: §2.2 se dio por verificada habiendo validado carga, normalización y reproducibilidad de los DataLoaders, pero nunca un `paso_modelo` — el bug vivía justo detrás de esa frontera. Lección: la verificación de un motor de datos no está completa hasta que un modelo consume un batch. |
| I09 | `preparar_loaders()` llamaba a `crear_dataloaders()` sin pasar `num_workers`, así que el motor siempre corría con 0 pese a que la función aceptaba el parámetro (era B02). Impacto medido en §3.5 Fase 4.1: ×2.48 en GPU, ×1.09 en CPU. Corregido en §3.6 con `config.num_workers_recomendado(dispositivo)`, condicional porque en CPU los workers compiten con el entrenamiento por los mismos núcleos. Pendiente de Etapa 6: con `num_workers>0`, Windows/macOS usan `spawn` y exigen la guarda `if __name__ == "__main__":` en `main.py`; sin ella el programa entra en bucle infinito de procesos. `main.py` no se tocó en §3.6. |
| I10 | **Síntoma**: `generar_carrete` devolvía 25 de 26 entradas `None` en EMNIST-Letters (era B03). **Causa**: la función muestreaba solo los primeros `n_muestra=500` ejemplos del test, y el test de EMNIST viene ordenado en bloques de 800 por clase. Diagnóstico medido: la última clase aparece por primera vez en el índice 20000 de 20800, y los primeros 500 contienen una sola clase. Los otros tres datasets traen el test intercalado (última primera aparición en los índices 19, 61 y 82), por eso nunca se notó. **Impacto**: el carrete alimenta Panel 1 (feature maps y Grad-CAM), así que uno de los cuatro datasets se quedaba sin el núcleo visual de la herramienta. Bloqueaba Etapa 4 para EMNIST-Letters. **Corregido** con escaneo incremental con cupo por clase y early-stop: recorre el test en orden acumulando hasta `n_por_clase` candidatos de cada clase y corta cuando todas están llenas. No supone nada sobre el orden interno del dataset. Las etiquetas se leen vía `__getitem__` y nunca de `.targets`/`.labels`, porque esos atributos no pasan por el `target_transform` de I08 (desfase de 1 confirmado por medición). **Cambio de firma**: `n_muestra=500` sustituido por `n_por_clase=50`; ningún caller pasaba `n_muestra`, verificado con grep. **Guarda estructural nueva**: si alguna clase queda sin candidatos se emite un aviso explícito listándolas. B03 sobrevivió sin detectarse porque el modo de fallo era mudo. **Por qué pasó**: la verificación original de §2.3 comprobó "10 de 10 clases con imagen representativa" en Fashion-MNIST, un dataset intercalado. La misma lección que I08 en otro punto: el supuesto implícito (el test viene intercalado) nunca se enunció, así que nunca se probó contra un dataset que lo violara. |
| I11 | La verificación de `app.py` imprimía `train=60000` pese a `N_TRAIN_DEFECTO=10000`. **Diagnóstico**: bug de reporte, no de recorte — `preparar_loaders` sí aplica el `Subset` (datos.py:316-319), pero sobre su copia interna; la línea de verificación leía `motor.dataset_train`, el objeto sin recortar que devolvía la llamada directa a `obtener_dataset`. **Causa de fondo**: `EstadoMotor` guardaba un campo `Dataset` que ningún consumidor leía y que contradecía lo que realmente entrenaba (spec §14 declara `datos_train` como `DataLoader`, no `Dataset`). **Corregido** eliminando `dataset_train` y leyendo los tamaños de `loader_train.dataset`/`loader_test.dataset`. **Lección**: la verificación pedía imprimir el tamaño *tras el recorte*; imprimir la cifra que importa, y no la fácil de obtener, fue lo que separó un bug de reporte de una configuración de operación inerte. |
