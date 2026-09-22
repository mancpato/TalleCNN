# PLAN DE TRABAJO: TalleCNN
## Visualizador de Enjambre de Redes Neuronales Convolucionales
**Versión 1.0** — Python 3.11 · PyTorch · Dear PyGui · conda

---

## Estructura general

El desarrollo se organiza en **7 etapas** con **5 milestones de verificación**. Cada etapa produce código funcional e integrable. Las etapas 0–1 son exclusivamente de infraestructura y framework; las etapas 2–3 construyen el motor; las etapas 4–6 construyen la experiencia visible.

```
Etapa 0 → [M1] → Etapa 1 → [M2] → Etapas 2–3 → [M3] → Etapa 4 → [M4] → Etapas 5–6 → [M5]
```

La regla de oro: **no avanzar a la siguiente etapa sin verificar el milestone anterior**. En TalleCNN esto es más crítico que en TalleRNA: el hilo asíncrono de Grad-CAM y la gestión de GPU introducen clases de bugs que son invisibles en etapas tempranas y muy difíciles de depurar después.

Hay una etapa adicional respecto a TalleRNA: la **Etapa 0 de familiarización con Dear PyGui**. No es opcional — Dear PyGui tiene un modelo mental distinto al de p5.js o del DOM, y construir sobre él sin entenderlo produce código que parece funcionar pero que se rompe al escalar. Esta etapa no produce funcionalidad real: produce comprensión verificada.

---

## Etapa 0 — Familiarización con Dear PyGui

**Objetivo**: comprender el modelo mental de Dear PyGui antes de construir nada real del proyecto. Esta etapa se hace en un directorio separado (`/sandbox_dpg/`), completamente desechable. Nada de lo que se escriba aquí va al proyecto.

Dear PyGui difiere de p5.js en cuatro puntos que hay que internalizar antes de continuar:

1. **El layout es imperativo, no declarativo**: no existe `panelRect()`. Los paneles son `child_window` con dimensiones fijas en píxeles. Redimensionar la ventana no reescala automáticamente — hay que manejar el callback `set_viewport_resize_callback`.
2. **Las texturas son ciudadanos de primera clase**: los feature maps y los Grad-CAMs se cargan como texturas en un `texture_registry`. No se dibujan con comandos de trazo sino que se registran una vez y se actualizan.
3. **El render loop no es tuyo**: Dear PyGui llama a `start_dearpygui()` y toma el control. La lógica propia va en callbacks de items o en `set_frame_callback`. El hilo de entrenamiento es externo al render loop.
4. **Los temas son globales y se aplican por árbol**: un `add_theme` aplicado a un `child_window` afecta todos sus hijos. Esto es una ventaja para el fondo oscuro uniforme.

### 0.1 Ventana básica y layout de paneles

- Crear ventana con `create_viewport` usando tamaño por defecto 1280×800 y mínimo 1100×720
- Registrar `set_viewport_resize_callback` que llama a `recalcular_paneles(ancho, alto)` — función que recalcula los píxeles de cada `child_window` a partir de los porcentajes (60/40, 65/35) y los aplica con `configure_item`. Implementar esto desde el sandbox: si se construye sobre tamaño fijo y se añade resize después, se reescribe todo el sistema de coordenadas
- Verificar redimensionamiento: reducir la ventana al mínimo (1100×720) no rompe ningún panel; agrandar al doble no deja espacios vacíos
- Cuatro `child_window` en proporciones 60/40 horizontal, 65/35 vertical
- Fondo `#1a1a2e` como tema global del viewport
- Bordes entre paneles `#333355`
- Verificar que los paneles mantienen proporciones al redimensionar la ventana

### 0.2 Tema visual y logo

- Definir el tema oscuro de la suite en `dpg.add_theme()` con todos los colores de §11 como constantes
- Renderizar el texto "TalleCNN" con "Talle" en gris `#888780` y "CNN" en naranja `#E8832A` usando dos `add_text` consecutivos en el mismo grupo horizontal
- Verificar que la tipografía y el estilo general son coherentes con la filosofía de la suite (sin imitar los pixels exactos de p5.js — coherencia de tono, no de píxeles)

### 0.3 Texturas y colormaps

- Registrar una textura de 28×28 con `add_raw_texture` y actualizarla con `set_value`
- Implementar la LUT `viridis` (256 entradas RGB) como array numpy precalculado
- Implementar la LUT `inferno` (256 entradas RGB)
- Aplicar una LUT a un array numpy 28×28 de valores [0,1] y mostrarlo como textura actualizable
- Este experimento es el núcleo técnico de la visualización de feature maps — verificarlo aquí evita una sorpresa en Etapa 4

### 0.4 Prototipo del hilo asíncrono

- Crear un hilo (`threading.Thread`) que genera números aleatorios cada 0.5s y los mete en una `queue.Queue`
- El render loop consume la cola en un `set_frame_callback` y actualiza un `add_text` en la UI
- Verificar que: (a) el hilo no bloquea la UI, (b) la cola no crece sin límite si el render loop es más lento que el productor, (c) cerrar la ventana también termina el hilo limpiamente (flag de parada compartido)
- Este patrón es el **antecedente** del hilo de Grad-CAM, no su forma final: §13.3 acabó con **dos** colas, `get()` bloqueante en vez de sondeo, parada doble (`Event` + píldora envenenada) y drenaje en `app.procesar_paquetes()`, no en un `set_frame_callback`. Dominarlo aquí evitó el peor bug posible en Etapa 4.

### 0.5 Controles interactivos básicos

- Botón que habilita/deshabilita otros controles: `configure_item(tag, enabled=False)`
- Slider con callback al soltar (`on_deactivated_after_edit`)
- Checkbox con callback inmediato
- Combo/selector con lista de opciones
- Estos patrones cubren el 90% de los controles del Panel 3

---

## Milestone 1 — Familiarización verificada

**Criterios de aceptación**:

- [ ] Cuatro paneles visibles con proporciones 60/40 y 65/35; fondo `#1a1a2e`; bordes correctos
- [ ] Logo "Talle**CNN**" con colores diferenciados visible en la barra superior
- [ ] Textura de 28×28 actualizable: cambiar el array numpy se refleja en la UI sin reiniciar
- [ ] LUTs `viridis` e `inferno` producen el gradiente de colores correcto (verificar visualmente con un gradiente lineal 0→1)
- [ ] Hilo asíncrono: números aleatorios aparecen en la UI sin bloquear el render loop; cerrar la ventana termina el hilo limpiamente
- [ ] Botón habilita/deshabilita controles correctamente
- [ ] Todo el código del sandbox es desechable y no entra al repositorio del proyecto

---

## Etapa 1 — Infraestructura base de la aplicación

**Objetivo**: el esqueleto completo de TalleCNN. Sin datos reales ni modelos, pero con la arquitectura correcta desde el inicio. Todo lo que se construya después se apoya en esta etapa.

### 1.1 Layout definitivo y estructura de archivos

- Crear la estructura de archivos del proyecto (§15.2): `main.py`, `config.py`, `datos.py`, `modelo.py`, `enjambre.py`, `gradcam.py`, `visual.py`, `ui.py`, `estados.py`
- Layout de cuatro paneles con proporciones exactas de §3.3 (60/40, 65/35)
- Barra global con todos los controles de §3.1: selector de dataset, slider split, display semilla, botón ⚄, display de arquitectura + dispositivo
- Cinco pestañas de módulos debajo de la barra global
- Logo "TalleCNN" en barra global

> ⚠️ **ESTAS DOS LÍNEAS SE SALTARON AL HACER LA ETAPA 1, y se completan fuera de
> orden en `8401663` y `0755fd6`, ya terminada la Etapa 4.** La barra global que
> la Etapa 1 dejó llevaba **el logo y un texto informativo vacío**, sin ningún
> control, y las cinco pestañas de módulo **no existían en ninguna parte**.
> `PROGRESO.md` marcaba la sección con visto bueno y describía `ui.py` como
> "interfaz completa"; ese visto bueno era falso y está corregido allí.
>
> **PRIMERA TANDA, HECHA (D94–D100)**: los controles de §3.1 y la fila de §3.2,
> **todos inertes** — se dibujan y se deshabilitan, sin un solo `callback`. Se
> define además el **tema deshabilitado** del proyecto, que nunca se había
> definido y sin el cual la tabla de §9.3 entera —§1.3 de este plan— no se
> habría podido ver funcionar.
>
> **Dos desviaciones respecto a lo que estas líneas piden**, las dos con su
> motivo en `PROGRESO.md`: la fila de módulos son **cinco botones y no una barra
> de pestañas**, porque Dear PyGui no deja deshabilitar una pestaña (**I30**); y
> el **deslizador de reparto no existe** — en su lugar hay un texto con los
> tamaños reales de los conjuntos, porque el reparto real (50,0 % / 50,0 % /
> 32,5 % / 27,8 % según el conjunto) **no cabe en el rango 70–90** que ese
> deslizador ofrecía (**D100**).
>
> **SEGUNDA TANDA, PENDIENTE**: los controles específicos de cada módulo
> (§9.2), las miniaturas de los modelos dentro de Panel 3 (§9.1) y la casilla de
> mostrar curvas de test. Se separan porque **esos sí cambian de forma al
> cambiar de módulo**, y eso despierta el fallo mudo de la caché de idempotencia
> que D97 evita en la primera tanda por construcción.
>
> ⚠️ **Actualizado: la segunda tanda está HECHA.** Los controles por módulo, en
> `6d19e86` (D101, D102), y la casilla de curvas de test, en `35b4ce9`, colocada
> en la fila del deslizador de épocas (D107). Las miniaturas de Panel 3 se
> **aplazan** hasta que la accuracy llegue a la interfaz (D106).
>
> ⚠️ **DOS SÍNTOMAS SIN CAUSA, que la segunda tanda hereda**: el desplegable de
> conjunto de datos **sigue mostrando un solo elemento** (**I28**) y el botón
> del módulo activo **sigue sin distinguirse** de los otros cuatro (**I29**).
> Los dos se dieron por resueltos en el informe de `0755fd6` y **no lo están**.
>
> ⚠️ **Actualizado: LA FILA DE MÓDULOS ESTÁ CONECTADA** (`6589574`, D122–D124),
> y se quedó como cinco botones. El resto del armazón —la barra global y las
> casillas de Panel 3— sigue inerte. **I29 está cerrada por síntoma y no por
> causa**: el resaltado se ve, pero cambiaron a la vez dos cosas y no se probó
> una sin la otra. **I28 sigue viva.**

### 1.2 Máquina de estados

- Variable global `estado: 'IDLE'|'RUNNING'|'PAUSED'|'CONVERGED'` en `estados.py`
- Función `transicionar(nuevo_estado)` con logging en consola
- Todas las transiciones de §12.2 como funciones nombradas: `iniciar_entrenamiento()`, `detener()`, `continuar()`, `converger()`, `reiniciar()`, `resetear()`
- Función `en_estado(*estados) → bool` para consultas limpias en callbacks

### 1.3 Habilitación/deshabilitación de controles

- Implementar la tabla de §9.3 completa: cada control tiene un tag y `configurar_controles(estado)` recorre todos los tags aplicando `enabled=True/False`
- Verificar cada combinación de la tabla antes de avanzar — los errores aquí aparecen como controles que se pueden usar cuando no deberían

> ⚠️ **DOS COSAS QUE ESTA SECCIÓN DABA POR HECHAS Y NO LO ERAN**, descubiertas al
> construir el armazón inerte de §1.1 y registradas en `PROGRESO.md`:
>
> **`enabled=False` no basta para que un control se vea deshabilitado.** Hay que
> definir además el **tema deshabilitado** con `theme_component(...,
> enabled_state=False)`; sin definirlo está vacío y un control apagado se dibuja
> **idéntico** a uno vivo. Ya está definido (**D98**), y sin eso esta tabla
> entera habría sido invisible: un control apagado por estar la aplicación
> entrenando habría parecido pulsable.
>
> **`enabled=False` tampoco bloquea la interacción** (**I27**): apaga el
> callback, pero el desplegable se abre y un deslizador se arrastra. La segunda
> viñeta de arriba —"controles que se pueden usar cuando no deberían"— describe,
> sin saberlo, un estado que Dear PyGui **no permite evitar** por esta vía.

### 1.4 Sistema de notificaciones

- Estructura `notificacion: {texto, tiempo_inicio, duracion}` en `config.py`
- Función `notificar(texto)` — registra texto y `time.time()` actual
- Renderizado en zona inferior de Panel 3: fondo `rgba(40,40,80,0.95)`, borde redondeado, fuente 11px color `#aaaacc`
- Desaparece tras 4 segundos; el callback de frame comprueba `time.time() - tiempo_inicio`

### 1.5 Estructura de datos global y paletas

- Declarar todas las variables de §14 en `config.py` con valores vacíos o None
- Todas las paletas de color de §11 como constantes (tuplas RGB 0–255)
- LUTs `viridis` e `inferno` precalculadas al inicio (arrays numpy de forma (256,3))
- Detección de dispositivo al arrancar: `dispositivo = 'cuda' if torch.cuda.is_available() else 'cpu'`; `cap_enjambre = 8 if dispositivo == 'cuda' else 4`; mostrar en barra global

---

## Milestone 2 — Infraestructura verificada

**Criterios de aceptación**:

- [ ] Cuatro paneles con proporciones correctas; barra global y pestañas funcionales
- [ ] Cambio de pestaña actualiza `modulo_activo` — verificar en consola
- [ ] Transiciones de estado correctas al presionar el botón principal (aunque no hagan nada aún)
- [ ] Etiqueta del botón cambia: "Entrenar enjambre" / "Detener" / "Continuar" / "Reiniciar"
- [ ] `configurar_controles()` habilita/deshabilita correctamente en los cuatro estados — probar cada combinación
- [ ] Botón ⚄ genera nueva semilla visible en barra
- [ ] Notificaciones aparecen y desaparecen a los 4 segundos
- [ ] GPU detectada (o CPU si no hay GPU): mostrado correctamente en barra global
- [ ] `cap_enjambre` vale 4 en CPU y 8 en GPU — verificar en consola

---

## Etapa 2 — Motor de datos

**Objetivo**: datasets descargados, normalizados y disponibles como DataLoaders. El carrete de clases funcional. Nada de modelos aún — solo datos.

### 2.1 Descarga y caché de datasets

- `datos.py`: función `obtener_dataset(nombre, ruta_cache)` que descarga con `torchvision.datasets` si no existe la caché local y devuelve `(dataset_train, dataset_test)`
- Rutas de caché con `pathlib.Path` para portabilidad Linux/Windows
- Notificación "Descargando [nombre]…" durante la descarga (primer uso)
- Verificar con Fashion-MNIST: segunda ejecución no descarga, carga de caché

### 2.2 Normalización y DataLoaders

- `normalizar_dataset(dataset_train, dataset_test, n_canales)` → parámetros `(mu, sigma)` calculados sobre train, aplicados a ambos
- Valores hardcodeados para Fashion-MNIST y MNIST (§2.4); calculados dinámicamente para EMNIST y SVHN en el primer uso y guardados en caché junto al dataset
- `crear_dataloaders(dataset_train, dataset_test, batch_size, semilla)` → `(loader_train, loader_test)`
- `worker_init_fn` con semilla derivada para reproducibilidad en multi-proceso
- Verificar: mismo `semilla` produce exactamente el mismo orden de batches en dos ejecuciones

### 2.3 Carrete de clases

- `generar_carrete(dataset_test, n_clases, red_base, dispositivo)` → lista de tensores, uno por clase
- Selección por centroide: forward pass sobre un subconjunto del test con `torch.no_grad()`, agrupar features por clase, seleccionar imagen más cercana al centroide L2 de cada clase
- Si `red_base` es None (antes de crear ningún modelo): seleccionar la imagen más cercana al centroide en el espacio de píxeles como fallback
- `imagenes_carrete[i]` es el tensor normalizado de la imagen representativa de la clase `i`
- Verificar visualmente: las 10 imágenes del carrete de Fashion-MNIST son ejemplos limpios y reconocibles de cada clase

### 2.4 Cambio de dataset

- Al cambiar dataset en la barra global: `resetear()` → re-ejecutar §2.1–§2.3 → regenerar carrete → IDLE
- Si el dataset ya estaba en caché: el proceso completo tarda menos de 3 segundos (Fashion-MNIST)
- Notificación "Dataset cargado: [nombre] — N_train imágenes, N_test imágenes"

---

## Etapa 3 — Motor PyTorch

**Objetivo**: toda la lógica de modelos y entrenamiento implementada y verificada en consola antes de conectarla a la UI. Esta etapa no produce nada visible — produce clases y funciones correctas.

### 3.1 Definición de modelos (nn.Module)

- `modelo.py`: clase `TalleCNN(nn.Module)` parametrizada por `arquitectura: dict` que cubre todos los casos de §4: arquitectura base, EMNIST, SVHN, variantes de profundidad A0–A5, toggles BN/AE
- El dict `arquitectura` incluye: `{canales_entrada, n_clases, bloques_conv, filtros, kernel, stride_pool, tipo_pool, usar_bn, usar_ae, fc_oculta}`
- `forward(x)` devuelve `(logits, reconstruccion)` — `reconstruccion` es None si AE está inactivo; esto simplifica el bucle de entrenamiento
- `contar_parametros(modelo) → int`: una línea, disponible antes de entrenar
- Verificar: `TalleCNN({'canales_entrada':1, 'n_clases':10, ...})` con arquitectura base produce la forma de salida correcta (batch×10) para un tensor de entrada (batch×1×28×28)

### 3.2 Generación del enjambre por módulo

- `enjambre.py`: función `generar_enjambre(modulo_activo, config_modulo, semilla, dispositivo) → list[dict]`
- Cada elemento del enjambre: `{id, etiqueta, color, red, optimizador, historial, estado, contador_conv, n_params, snapshots, ...}` (estructura completa de §14)
- Una función por módulo: `_enjambre_kernel()`, `_enjambre_filtros()`, `_enjambre_profundidad()`, `_enjambre_pooling()`, `_enjambre_variantes()`
- `torch.manual_seed(semilla)` antes de instanciar cualquier modelo
- Verificar: `generar_enjambre('kernel', ...)` produce 3 modelos con `n_params` distintos y colores correctos según §11.1

### 3.3 Bucle de entrenamiento

- `paso_modelo(modelo_dict, loader_train, loader_test, dispositivo) → dict` — una época completa para un modelo: forward, pérdida, backward, step, evaluación test
- Pérdida compuesta si AE activo: `L_total = L_clf + 0.5 * L_rec`
- `accuracy_train` calculada sobre el último batch de train (aproximación eficiente; no requiere segundo forward pass completo)
- Guardar `{epoca, J_train, J_test, accuracy_train, accuracy_test, tiempo_epoca_s}` en `modelo['historial']`
- Guardar `model.state_dict()` en `modelo['snapshots'][epoca]` para el slider temporal
- Verificar: 5 épocas de Fashion-MNIST con arquitectura base reducen J_train visiblemente respecto a época 0

### 3.4 Criterios de terminación

- `verificar_convergencia(modelo_dict) → bool`: media móvil de 5 épocas de J_train, condición dual (§12.4), `contador_conv` por modelo
- `verificar_divergencia(modelo_dict) → str|None`: devuelve `'explosion'`, `'nan'` o None
- `verificar_limite(modelo_dict, max_epocas) → bool`
- Verificar: con `lr=10.0` sobre Fashion-MNIST, `verificar_divergencia` dispara en pocas épocas; con `lr=1e-3`, no dispara en 30 épocas

### 3.5 Benchmark de hardware

- Antes de fijar la estrategia de paralelismo: medir tiempo por época para 1, 2, 4 y 8 modelos en CPU y en GPU (si disponible), con Fashion-MNIST y arquitectura base
- Registrar en `PROGRESO.md`: tiempo por época × N_modelos, consumo de VRAM en GPU
- Este benchmark informa la decisión abierta de §17 sobre estrategia de paralelismo — no se puede tomar antes de medir

### 3.6 Política de snapshots para slider temporal

- Usando los resultados del benchmark de §3.5, elegir la estrategia
  de almacenamiento de snapshots antes de continuar. Opciones en orden
  de preferencia por costo de memoria:
  (a) guardar `state_dict()` cada N épocas (N configurable en
  `config.py`, default `SNAPSHOT_CADA_N = 5`);
  (b) guardar solo las visualizaciones precalculadas (arrays de
  Grad-CAM y feature maps) en lugar de pesos — mayor disco, menor RAM;
  (c) guardar pesos completos únicamente del modelo seleccionado
- Estimaciones de referencia: 4 modelos × A3 × 50 épocas × opción (a)
  con N=5 → ~10 MB RAM; 8 modelos × A5 × 50 épocas × opción (a) con
  N=1 → ~400 MB — inaceptable en CPU, borderline en GPU
- Implementar la estrategia elegida y verificar: `len(snapshots)` para
  un modelo entrenado 50 épocas con N=5 es exactamente 10
- La constante `SNAPSHOT_CADA_N` entra en `config.py` junto a las
  demás constantes de convergencia

### 3.7 Calibración de CONV_J_UMBRAL

- Tras completar §3.3–3.4, entrenar el módulo Filtros (4 modelos)
  durante 15 épocas con Fashion-MNIST usando el umbral default 1e-3
- Criterio de aceptación: ningún modelo debe marcar convergencia antes
  de la época 10. Si alguno lo hace, reducir `CONV_J_UMBRAL` en
  `config.py` hasta que el criterio se cumpla y documentar el valor
  final en `PROGRESO.md`
- Esta calibración es obligatoria antes de M3 — un umbral demasiado
  laxo invalida todos los experimentos de convergencia posteriores

⚠️ **Nota de cierre (§3.7 real, PROGRESO.md)**: no se usó el método
iterativo descrito arriba (correr, ver si falla, bajar el umbral,
repetir). Se hizo una sola corrida de 30 épocas por caso registrando el
historial completo a JSON, y el barrido de la rejilla se evaluó offline
sobre ese historial reutilizando `verificar_convergencia()` con
`config` sobrescrito en memoria — sin gasto de GPU adicional por
combinación. Además se validó sobre tres combinaciones módulo×dataset,
no solo Filtros/Fashion-MNIST a 15 épocas: el umbral final es 0.015, no
1e-3.

---

## Milestone 3 — Motor verificado

**Criterios de aceptación** (todo en consola, sin UI):

- [x] `TalleCNN` con arquitectura base: salida correcta para Fashion-MNIST, MNIST, EMNIST, SVHN — verificar formas
- [x] `TalleCNN` con toggle AE: devuelve `(logits, reconstruccion)` con formas correctas; sin AE devuelve `(logits, None)`
- [x] `generar_enjambre('kernel', ...)`: 3 modelos, colores `#378ADD / #E8832A / #7B5EA7`, `n_params` distintos
- [x] `generar_enjambre('variantes', ...)`: en CPU, 4 modelos (V0–V3); en GPU, 8 modelos (V0–V7)
- [x] 5 épocas en Fashion-MNIST reducen J_train al menos un 10% respecto a época 0 (con lr=1e-3)
- [x] `verificar_convergencia` no dispara antes de época 5 (necesita historial suficiente)
- [x] `verificar_divergencia` detecta NaN e explosión correctamente con casos de prueba forzados
- [x] `snapshots[epoca]` guardado correctamente: cargar `state_dict` de **época 5** y hacer forward produce salida diferente a la de **época 10**. Redacción original decía "época 2 vs 5"; con `SNAPSHOT_CADA_N=5` no existe snapshot en la época 2, así que se leyó como 5 vs 10 (cierre M3, PROGRESO.md).
- [x] Benchmark registrado en `PROGRESO.md`: tiempos por época × N_modelos en el hardware disponible
- [x] OOM manejado: provocar OOM artificial (batch_size=4096 o modelo
      con capas excesivamente grandes) y verificar que el modelo se
      marca como `'divergente'` con etiqueta "sin memoria" y la
      aplicación continúa entrenando los demás modelos sin crashear.
      Verificado con OOM REAL en CUDA (forward de 9.35 GiB sobre 11.63 GiB
      de capacidad), no inyectado. ⚠️ NO verificado en CPU, que es el
      criterio de aceptación de hardware del proyecto (§3.5): la guarda
      busca la cadena "out of memory", que el asignador de CPU
      probablemente no produce. Ver NOTAS DIFERIDAS de PROGRESO.md,
      Etapa 6.
- [x] Calibración completada: `CONV_J_UMBRAL` en `config.py` tiene un
      valor documentado y verificado; ningún modelo del módulo Filtros
      marca convergencia antes de época 10 con Fashion-MNIST. Este
      criterio original quedó **sustituido por D11** (declarado vacío:
      la convergencia más temprana posible es exactamente la época 10
      sea cual sea el umbral). Criterio real usado: todo modelo del
      módulo Filtros marcado 'convergido' en Fashion-MNIST tiene
      `accuracy_test >= 0.80`, verificado en §3.7 sobre tres
      combinaciones módulo×dataset con `CONV_J_UMBRAL=0.015`.
- [x] Política de snapshots implementada: `SNAPSHOT_CADA_N` definido;
      `len(snapshots)` correcto para modelo entrenado 50 épocas.
      Comprobado a **30** épocas, no a 50: `len(snapshots)=6` (épocas
      5,10,15,20,25,30). Se verificó a 30 y no a 50 porque
      `MAX_EPOCAS_DEFECTO` pasó a 30 en el cierre de M3, así que 50 dejó
      de ser el caso de operación.

---

## Etapa 4 — Hilo asíncrono y Panel 1 ✅ CERRADA

**Objetivo**: la visualización central de TalleCNN. Es la etapa más compleja técnicamente. Se construye en orden estricto: primero la orquestación, luego el hilo aislado, luego Grad-CAM, luego la UI.

### 4.0 Orquestación

> ⚠️ Subtarea nueva — auditoría de verificación previa a Etapa 4 encontró
> que nada conecta el motor (`datos.py`, `modelo.py`, `enjambre.py`) con
> la aplicación (`main.py`/`ui.py`/`estados.py`): las únicas llamadas
> vivas a `preparar_loaders`, `obtener_dataset`, `generar_carrete`,
> `generar_enjambre`, `paso_modelo` y `avanzar_enjambre` están en
> `benchmark.py` y en bloques `if __name__ == "__main__":`. Sin esta
> subtarea, §4.1–§4.6 no tienen datos reales que visualizar.

- Crear el módulo de orquestación que posee `modelos` y el resto del estado real de §14 (dataset activo, carrete, `modulo_activo`, `imagen_activa_idx`, semilla) — D24. `estados.py` sigue sin importar `torch`: conserva solo estado y transiciones de UI; `ui.py` llama al orquestador, que a su vez llama a `estados`.
- Cablear la carga de dataset (`datos.obtener_dataset`), la construcción del carrete (`datos.generar_carrete`) y la generación del enjambre (`enjambre.generar_enjambre`) al arranque y al cambiar dataset/módulo desde la barra global.
- Aplicar D16–D18 sobre `estados.py` y `ui.py`: `reiniciar()` transiciona a IDLE regenerando el enjambre (D16); el botón secundario "Reiniciar" visible solo en PAUSED (D17); retirar la rama muerta de `iniciar_entrenamiento()` que atendía PAUSED/CONVERGED (D18). Esto reabre y cierra I06 (`PROGRESO.md`).
- Montar el hilo de entrenamiento de D19: bucle que llama `avanzar_enjambre` época a época, consulta `enjambre_terminado()` y llama `estados.converger()` cuando corresponde. `paso_modelo` gana el parámetro opcional `evento_parada` (D19) para que "Detener" no espere una época-modelo completa.
- **Sin ninguna visualización todavía** — ni Grad-CAM, ni feature maps, ni curvas. Esta subtarea termina cuando el enjambre entrena de verdad y la UI sigue respondiendo, nada más.

**Split en subtareas** (el alcance original resultó demasiado grande para una sola sesión verificable):

- **§4.0.a — `app.py`, orquestación y estado del motor** ✅. `EstadoMotor` con instancia única `motor` (D24), carga de dataset/loaders/carrete y `regenerar_enjambre()`.
- **§4.0.b — D16, D17, D18, D29 + `config.MODULO_DEFECTO`** ✅. `reiniciar()` a IDLE (cierra I06), rama muerta de `iniciar_entrenamiento()` retirada, botón secundario solo en PAUSED, y la sincronización de ambos botones centralizada en `estados._actualizar_controles_estado()` (D29) para que el hilo pueda disparar `converger()` sin que medie un clic.
- **§4.0.c — hilo de entrenamiento (D19), `evento_parada`, cola de eventos (D31) y rollback de época abortada (D30)** ✅. El enjambre entrena de verdad desde la app. El hilo nunca toca `dpg` ni escribe en `estados.app` (D31); una parada a media época se revierte para conservar el invariante de comparación controlada (D30).
- **§4.0.c.1 — cierre de la verificación de D30 y del criterio de parada** ✅. Instrumentación de D30 en producción (`[D30] descartadas=...`), check de `evento_parada` también en la fase test (cerraba la brecha de los 518–674 ms), y confirmación con datos reales del offset de `_imprimir_epoca`.
- **§4.0.d — D22 y D32** ✅. `SNAPSHOT_CADA_N = 1` (snapshot en todas las épocas, incluida la 0, tomado en `_crear_modelo` antes de cualquier paso de optimización) y purga de snapshots posteriores a `epoca_final` al terminar cada modelo. D32 distingue el corte: `epoca_final` inclusive para divergencia por NaN/explosión (el snapshot de esa época ya quedó con pesos corruptos — `paso_modelo` lo guarda antes de que se evalúe la divergencia), pero `epoca_final + 1` para convergencia, límite de épocas y `sin_memoria`/OOM (ese snapshot es sano). §4.0 queda completo (a, b, c, c.1, d).

**Criterio de verificación**: con el enjambre entrenando, la ventana de Dear PyGui sigue respondiendo (resize, hover, click) mientras la consola imprime la métrica de cada modelo época a época; "Detener" responde en menos de medio segundo (consistente con los ~112 ms medidos en D19), no al terminar la época en curso.

> ✅ Cumplido en §4.0.c.1: la UI sigue respondiendo y las métricas salen época a época. §4.0.c midió "Detener" en 28–47 ms cuando la parada caía en entrenamiento, pero 518–674 ms si caía en la fase test (sin check de `evento_parada`), 3 de 10 por encima del medio segundo. §4.0.c.1 añadió el mismo check a la fase test: 10 paradas de seguimiento, todas por debajo de 55 ms. Ver `PROGRESO.md`, §4.0.c.1.

### 4.1 Implementación de Grad-CAM

- `gradcam.py`: `calcular_grad_cam(red, imagen, clase_objetivo, capa_target) → np.ndarray (H, W, [0,1])`
- Hooks: `register_forward_hook` en `capa_target` para activaciones; `register_full_backward_hook` para gradientes
- En modelos con AE: `capa_target` es siempre la última Conv del encoder (no del decoder)
- Upsampling bilinear al tamaño de entrada con `F.interpolate`; normalización min-max con epsilon
- En A0 (Conv sin pool, salida 28×28): el upsampling es identidad — verificar que no introduce artefacto
- `extraer_feature_maps(red, imagen, nombre_capa) → np.ndarray (N_filtros, H, W)`: forward con hook, sin gradientes

> ⚠️ **Corregido — D33 (§4.1.a, auditoría previa a Etapa 4).** Dos puntos
> de este párrafo quedaron obsoletos, resueltos en la implementación real
> (`gradcam.py`, verificada en `experimentos/verificar_gradcam.py`):
> - **Gradientes**: `register_full_backward_hook` es la vía que D21 ya
>   había descartado (escribe en `.grad` de todos los parámetros —
>   inaceptable con el hilo de entrenamiento corriendo en paralelo, ver
>   §13.4). La implementación real usa `torch.autograd.grad(logit_c,
>   activaciones)` dirigido; el `register_forward_hook` de activaciones sí
>   se mantiene tal cual dice este párrafo.
> - **Firma de `extraer_feature_maps`**: `nombre_capa` no existe como
>   concepto — `TalleCNN.encoder` es un `nn.Sequential` anónimo (D26), no
>   named layers. Firma real: `extraer_feature_maps(red, imagen) ->
>   list[np.ndarray]`, una entrada por bloque Conv del encoder (N = 1 a
>   3, D26), obtenida con un SOLO forward bajo `torch.no_grad()` (hooks en
>   todos los puntos de captura a la vez, no N forwards).

### 4.2 Hilo asíncrono de visualización ✅ CERRADA

> ⚠️ **Corregido — D41 (§4.2.a).** La primera viñeta de esta sección pone
> `HiloVisual` en `gradcam.py`. Es incorrecto: ese archivo declara autocontención
> en su docstring (solo `numpy`, `torch` y `typing`), propiedad verificada por
> grep de imports en §4.1.a, y su propio docstring ya asigna a §4.2 tanto la
> reconstrucción del clon desde snapshot (D20) como el hilo llamador. El hilo
> vive en `visualizador.py`, archivo nuevo. Además, el hilo NO lee el estado del
> motor: recibe peticiones autocontenidas desde el hilo principal (ver D41 en
> `PROGRESO.md`).

> ⚠️ **Corregido — D41, D45–D63 (§4.2.b a §4.2.c.3).** Las cuatro viñetas
> originales describían un diseño que **no se implementó**: `HiloVisual` en
> `gradcam.py` con una `cola_ui` y una `señal_epoca`, resultados publicados
> celda a celda como tuplas `('grad_cam', id, array)`, Dear PyGui consumiendo
> esa cola en un frame callback, y un flag `_detener` como única parada. **No
> queda nada de eso en pie.** Lo vigente es lo de abajo; el porqué de cada
> pieza vive en `PROGRESO.md` y la descripción del sistema, en
> `TalleCNNspec.md` §13.3–§13.6.

- El hilo vive en `visualizador.py` a nivel de módulo (`hilo_visual`), no como clase. **Dos** colas y ninguna acotada: `cola_peticiones` lleva `(token, PeticionVisual)` del hilo principal al visual, `cola_paquetes` lleva `(token, PaqueteVisual)` de vuelta (D46).
- El hilo **no espera ninguna señal**: se bloquea en `cola_peticiones.get()`, drena quedándose con la petición más reciente y calcula **un paquete por época entera** —Grad-CAM de todos los modelos y feature maps del seleccionado—, nunca celda a celda (D41, D41b, D46).
- El hilo **no escribe en ninguna estructura de la aplicación**: devuelve un `PaqueteVisual` inmutable. Quien lo aplica al dict de cada modelo es el hilo principal, en `app.procesar_paquetes()`, y solo si la **clave completa** `(token, paquete.epoca)` es la vigente (D47, D57, D63).
- La parada es **doble**: `evento_parada_visual` más una píldora envenenada (`None` en `cola_peticiones`). Un `Event` no despierta a un hilo bloqueado en `get()`, y la píldora sola no corta un cálculo ya empezado (D45).
- Verificar el patrón aisladamente antes de integrar: un hilo que simula cálculos lentos (0.5s sleep) y actualiza texturas en la UI sin bloquear el render loop

**Split en subtareas** (todas cerradas; detalle y evidencia en `PROGRESO.md`):

- **§4.2.a — frontera de `visualizador.py` y modelo PUSH (D41)** ✅. El hilo no lee el estado del motor: recibe peticiones autocontenidas.
- **§4.2.b — `visualizador.py`, paquete visual verificado sin hilos (D41–D43)** ✅. `PeticionVisual`, `PaqueteVisual`, `calcular_paquete` y la captura por modelo de D42, todo sin arrancar ningún hilo.
- **§4.2.b.1 — corrección: la proyección de V8 era correcta** ✅.
- **§4.2.c.0 — D44: `estados.py` sin Dear PyGui** ✅. El pintado sale de las transiciones y pasa a `ui.sincronizar_*`, lo que permite ejercer la máquina de estados sin ventana.
- **§4.2.c.1 — el hilo visual y su canal de dos colas (D45–D48)** ✅.
- **§4.2.c.2 — ensamblado de la petición, token de vigencia y clamp (D49–D53)** ✅. `app.solicitar_visual()` escrita, sin llamador todavía.
- **§4.2.c.3.0 — la carrera del ensamblado: I14 y D58** ✅. La iteración del clamp recorría el dict vivo de snapshots mientras el hilo de entrenamiento lo mutaba; se cierra copiando el **índice**. Arnés de regresión permanente en `experimentos/verificar_carrera_snapshots.py`.
- **§4.2.c.3.1 — cableado del hilo visual (D54–D63)** ✅. Cadencia por clave, orden del render loop, aplicación del paquete vigente, arranque y cierre. Piloto re-ejecutable en `experimentos/piloto_42c31.py`.

**Criterio de verificación**: ✅ Cumplido en §4.2.c.3.1. La aplicación arranca, entrena y escupe por consola una línea por época con el Grad-CAM real de cada modelo del enjambre, **sin pintar nada todavía**; la UI se mantuvo a ~59 fps con el enjambre entrenando, y el cierre con el entrenamiento en marcha tardó 61.6 ms sobre un presupuesto de 2000 ms. Ver `PROGRESO.md`, §4.2.c.3.

### 4.3 Nivel superior de Panel 1 — Enjambre de Grad-CAMs

**Punto de partida**: los datos ya están ahí. Desde §4.2.c.3.1 el hilo
principal escribe `grad_cam_actual`, `grad_cam_epoca`, `feature_maps` y
`feature_maps_epoca` en el dict de cada modelo, época a época, y hoy eso solo se
ve por consola. §4.3 **no toca el canal visual**: solo lee esos cuatro campos y
los pinta.

> ⚠️ **Esa frontera se cruzó en §4.3.b, como EXCEPCIÓN DECLARADA y autorizada,
> no como precedente.** **D75** metió `modelo_seleccionado` en la clave de
> petición visual —sin él, el clic mueve el borde y el canal no se entera— y
> **D76** hizo que la clave viajara entera por las colas. Llegados a D75 solo
> quedaban dos salidas: terminar de cruzarla o volver atrás y renunciar al
> refresco por selección. **Cualquier otro cambio del canal en §4.3 vuelve a
> necesitar decisión propia.** Ver `PROGRESO.md`, D75 y D76.

- Una celda por modelo: imagen de muestra como textura + Grad-CAM superpuesto como textura semitransparente
- Colormap `inferno` aplicado al heatmap antes de subir a textura
- Borde de color del modelo (§11): 3px normal, 5px si seleccionado, rojo `#E24B4A` si divergente
- Etiqueta del modelo debajo de la celda: nombre del hiperparámetro
- Predicción actual: clase + probabilidad, leídas de `grad_cam_actual` (`clase_predicha` y `prob` del `ResultadoGradCAM`)
- Epoch tag: "Grad-CAM @ época N" debajo de la predicción, con `grad_cam_epoca` — la época **efectiva de ese modelo**, que en un modelo terminado no es la del enjambre
- Click en celda → `modelo_seleccionado = modelo_id` → actualizar nivel inferior

**Split en subtareas**, partido por lo que el estudiante ve y no por capas
técnicas:

- **§4.3.a — una sola celda pintada (D64–D67)** ✅ **CERRADA**. La imagen del carrete como textura con el CAM encima. Es el primer píxel y prueba el camino entero de texturas: desnormalizar, aplicar el colormap, subir la textura, componer las dos capas. Una celda que se pinta bien vuelve triviales las ocho; ocho celdas mal compuestas no dicen dónde está el fallo.
  **Criterio de verificación**: ✅ cumplido. **Corrida de `main.py` con pantalla en la PCU**: la celda aparece en Panel 1 a **≈110 px**, con el mapa concentrado en el **contorno** de la prenda —RP03 deja de ser una tabla y se ve—. **`experimentos/verificar_43a.py` pasa 7/7** sin Dear PyGui y sin entrenar, con **control negativo**: sustituida `componer_celda` por una versión que ignora el mapa, cae a **4/7 y salida 1** (V2, V4, V7). La composición vive en `visual.componer_celda` (numpy puro) y el alfa máximo en `config.ALFA_CAM_MAX`. **La celda no se refresca**: es una textura estática montada por un **andamio** (`app._andamio_celda_43a`) que **§4.3.b retira**. Ver `PROGRESO.md`, §4.3.a.
- **§4.3.b — la rejilla del enjambre completo (D68–D76)** ✅ **CERRADA**, con su layout, los colores de §11 y la selección por clic. Aquí aparecieron el número variable de modelos (3 a 8 según módulo y cap de hardware) y el redimensionado.
  **Nueve commits, de `1a4fb34` a `b429ca4`**, en cuatro pasos:
    - **(1–3) las piezas PURAS**, verificadas por consola antes de existir un solo píxel: `1a4fb34` la geometría (`visual.calcular_rejilla`, `visual.celda_en_punto`, 7/7 con **tres** controles negativos); `d236c49` el fondo (`datos.tensor_a_fondo`, 6/6 con **dos**, **cierra I15**); `f5f7f49` la retirada del andamio (178 borradas, **cero añadidas**, **cierra RP05 e I16**); `4673fee` las constantes y `visual.rgba_celda` (7/7 con control negativo).
    - **(4a) lo que el motor expone** — `8b3e928`: `app.fondo_carrete` con su caché, `app.firma_enjambre`, y la marca `grad_cam_recibido` que D74 exigía en el dict de cada modelo. Arnés `verificar_43b_motor.py`, **6/6**, con control negativo sobre la **celda fallida**.
    - **(4b) el cableado** — `dbe4e48`: `config.MARGEN_INTERIOR_PANEL` y `config.LUT_CAM`; en `ui.py`, `sincronizar_celdas`, `marcar_geometria_sucia`, `_medir_franja`, `_destruir_rejilla` y `al_redimensionar`. **Los primeros píxeles.**
    - **(4c) los adornos y la limpieza** — `28faa2e` la clave viajando por las colas (**D76**, **arregla I20**, arnés `verificar_43b_clave.py` **4/4**); `8cbb1b8` los bordes de color y el clic (`app.seleccionar_modelo`, `ui._cb_clic_enjambre`); `b429ca4` la retirada de las **dos** instrumentaciones temporales.
  **37 verificaciones en seis arneses**, más la corrida con pantalla en la PCU: tres celdas con mapas visiblemente distintos, refresco por época, negro al arrancar y al reiniciar, bordes de color con el grueso saltando al clic, clic fuera sin efecto y redimensionado sin recorte.
  **La lista de dibujo mide 750×172** sobre un Panel 1 de 768×479, así que los cuatro lados de celda pasan de estimados a medidos —**138, 138, 118 y 86**—, cambiando exactamente los dos que cortaba el ancho.
  ⚠️ **CORREGIDO en §4.4: esta línea decía que esa medición dejaba `MARGEN_INTERIOR_PANEL` VALIDADO, y era falso.** El argumento —768 − 18 = 750, luego el descuento es exacto— es **circular**: `ui.sincronizar_celdas` configura esa lista de dibujo con el ancho que sale de restar **la propia constante**, así que medir el resultado solo demuestra que Dear PyGui concede lo que se le pide. La medición **independiente**, de §4.4, dice que un hijo que pide estirarse dentro de Panel 1 recibe **767 px empezando en x=0** y que la lista del enjambre ya está pegada al borde: el relleno real es de **1 px**. La constante se queda en 18 —mover una rejilla publicada por 17 px no compensa—, pero **no está validada**, y una validación falsa es peor que ninguna porque le dice al siguiente que no mire. Los cuatro lados de celda **siguen siendo correctos**: son los que la rejilla usa hoy. Ver **A10** en `PROGRESO.md`.
  **Decisiones nuevas, no previstas al abrir**: **D75** y **D76**, que cruzan la frontera del canal visual — ver el aviso del punto de partida y `PROGRESO.md`.
- **§4.3.c — los adornos por celda (D77–D87)** ✅ **CERRADA**: el **rótulo de dos líneas** bajo cada celda —clase predicha, probabilidad y época **efectiva de ese modelo**— y la **barra de estado** superpuesta al pie de la imagen, que es la que separa en pantalla "celda fallida" de "aún no ha llegado nada". La marca de la época cero y el aviso de normalización **quedaron descartados** por **D86** y **D87**; no son pendientes.
  **✅ LAS DOS DEUDAS QUE LA BLOQUEABAN ESTÁN CERRADAS.** Bloquearon de verdad, y por eso no se borra que lo hacían:
    - **I17** — la raya larga (`—`) salía como `?` en Dear PyGui, y **los rótulos de esta subtarea la usaban**. ✅ **CERRADA en `66c1838`** (**D77**): el **punto medio** (U+00B7) la sustituye en las ocho cadenas que llegan a pantalla, confirmado **en pantalla**. La causa no desaparece —la fuente sigue sin cubrir U+2014—; lo que impide que vuelva es `experimentos/verificar_43c_raya.py`, que clasifica cada cadena literal por destino sobre el árbol sintáctico.
    - **Nombres de clase por dataset** — no existían, y §7.2 exige "Zapatilla 94.2%" en pantalla mientras `etiquetas_carrete` son **índices**. ✅ **CERRADA en `9c6e74d`** (**D78**): `config.NOMBRES_CLASE_POR_DATASET`, listas literales con su procedencia anotada, y `datos.nombres_clase` como **puerta única** con guarda de cardinalidad.
  **Diez commits de código:**
    - `66c1838` — I17: la raya larga se sustituye por el punto medio en las ocho cadenas visibles
    - `9c6e74d` — §4.3.c: tabla de nombres de clase por dataset, con su puerta y su arnés
    - `8cc2b38` — §4.3.c B2: la banda del rótulo entra en la geometría, como cuatro campos de celda
    - `7f02401` — §4.3.c: el texto del rótulo por celda y su colocación, las dos funciones puras
    - `0505196` — §4.3.c: los dos huecos de cobertura que dejaron abiertos B2 y la comprobación del campo
    - `34ffc35` — §4.3.c: cada celda pinta su rótulo de dos líneas, y un arnés que ejercita el cableado
    - `ebe471d` — §4.3.c: la clave de repintado pasa a QUÍNTUPLE y gobierna textura y rótulo
    - `66139e3` — §4.3.c: la barra de estado entra en la geometría, seis campos por celda (**D83**)
    - `79c4ada` — §4.3.c: colores de la barra y exclusividad del vocabulario (**D85**)
    - `1360ad0` — §4.3.c: dibujar la barra de estado por celda (**D84**)
  **LO QUE SE DESCARTÓ, y no es pendiente:**
    - **La marca de la época cero** — descartada por **D86**, que es ahora la respuesta a **RP04**. El rótulo muestra la probabilidad de la clase predicha, que en la época cero sale pegada al azar, y eso delata la situación por una vía que el alumno puede razonar. Queda fuera lo que el rótulo no cubre —el mapa sigue con estructura aparente—, y se acepta.
    - **El aviso de normalización** de D39/D40 — descartado por **D87**: una celda es una primitiva de dibujo y no admite emergente propio, así que costaría más de lo que informa.
  **Lo que NO se ha visto en pantalla**: de los cinco colores del vocabulario de estado solo el **ámbar**. El verde, el rojo y el magenta existen en el código y nunca se han observado.

**Deudas que §4.3 hereda, ya marcadas en el código y en `PROGRESO.md`:**

- **Retirar la instrumentación de consola de D61(2)**, la línea por paquete con `cam_max_bruto` y `degenerada`. Está marcada como tal en `app.py` y su razón de ser desaparece en cuanto el panel dibuje lo mismo. El aviso de celdas fallidas de D61(1) **se queda**: es permanente.
- **Medir la duración real de `calcular_paquete`**, instrumentándola. Hoy solo hay una **cota inferior de 32.784 ms** —lo que tardó el hilo visual en morir estando dentro del cálculo, con tres modelos del módulo kernel—, que no es una duración y no se extrapola. Con ocho modelos del módulo Variantes será varias veces esa cota, y ahí el margen contra los ~1.6 s de época deja de ser obvio.
- **RP04**: un panel que solo mirara `degenerada` no distinguiría la época 0 de una época entrenada. Lo que delata a una red sin entrenar es `cam_max_bruto`. Ver `PROGRESO.md`, OBSERVACIONES DE RIESGO PEDAGÓGICO.
- **Nombres de clase por dataset**: siguen sin existir en el código. §7.2 los exige en pantalla y `etiquetas_carrete` son índices. Bloquean §4.3.c. Ver `PROGRESO.md`, NOTAS DIFERIDAS. ✅ **CERRADOS en `9c6e74d`** (§4.3.c, **D78**): `config.NOMBRES_CLASE_POR_DATASET` con listas literales por dataset, y `datos.nombres_clase` como puerta única con guarda de cardinalidad.

**Deudas añadidas por §4.3.a — las cuatro de arriba siguen abiertas, y se suman estas:**

- **Retirar el ANDAMIO de §4.3.a** (`app._andamio_celda_43a`, `ui.montar_celda_43a` y la llamada de `main.py`), los tres marcados en el código. **Es trabajo de §4.3.b**, no opcional: mientras viva, la celda no se refresca y el enjambre queda desincronizado. ✅ **HECHO en `f5f7f49`**: 178 líneas borradas y ninguna añadida; los tres archivos quedaron byte a byte idénticos a su estado previo a §4.3.a.
- **RP05 — el andamio desincroniza el enjambre.** Entrena una época del modelo `id=0` antes de que el usuario pulse nada, así que ese modelo queda **una época por delante toda la sesión** y el generador del `DataLoader` avanza — **RP01 al pie de la letra**, donde se midieron **1.2 pp** de divergencia entre arquitecturas idénticas solo por el orden de los lotes. Aceptado hasta §4.3.b, pero **cualquier número medido mientras viva arrastra el sesgo**. ✅ **CERRADA en `f5f7f49`**: el enjambre vuelve a arrancar alineado. Cualquier medición tomada entre `89107ad` y `f5f7f49` sigue llevando el sesgo dentro.
- **I15 — la rama de tres canales nunca se ha ejecutado.** La conversión `(3,H,W)→(H,W,3)` del andamio solo se ha corrido con Fashion-MNIST, de un canal. **V6 no la cubre**: prueba `componer_celda` recibiendo ya un `(H,W,3)`. Se pisa al primer arranque con **SVHN**. ✅ **CERRADA en `f5f7f49`**. La rama nueva y verificada entró en `d236c49`, pero hasta la retirada del andamio **convivían dos ramas** y la vieja seguía sin ejecutarse: esto no se cerraba escribiendo la buena, sino borrando la mala.
- **I16 — la verificación extra del andamio no discrimina.** La varianza espacial del RGB la pasaría también una composición que ignorase el mapa. Lo que sí discriminaría: componer dos veces, con el mapa real y con ceros, y medir la diferencia máxima. ✅ **CERRADA en `f5f7f49`, por desaparición de su objeto**: la verificación era del andamio.
- **I17 — la raya larga (`—`) no renderiza en Dear PyGui**, sale como `?`. Anterior a §4.3.a, pero **bloquea los rótulos de §4.3.c**. ✅ **CERRADA en `66c1838`** (§4.3.c, **D77**): la sustituye el punto medio (U+00B7) en las ocho cadenas que llegan a pantalla. La causa no desaparece —la fuente sigue sin cubrir U+2014—; lo que impide que vuelva es `experimentos/verificar_43c_raya.py`.
- **I18 — citas `archivo:línea` stale**, quince ocurrencias de `app.py:NNN` con derivas de 39 a 72 líneas. §4.3.a añade **una** sobre deriva preexistente. Al corregirlas hay que **distinguir cita viva de número histórico**: seis de las quince son el registro del episodio anterior y renumerarlas lo falsearía.

**Deudas VIVAS al entrar en §4.3.c — lo que sigue abierto, en un solo sitio:**

- **Medir la duración real de `calcular_paquete`.** Sigue sin instrumentar; hoy solo hay la cota inferior de 32.784 ms, que no es una duración. Con ocho modelos del módulo Variantes será varias veces esa cota, y ahí el margen contra la época deja de ser obvio.
- **I12** — la parada del hilo de entrenamiento puede superar su plazo. No determinista, sin patrón, causa sin confirmar; lleva meses abierta.
- **I13** — píldora huérfana por carrera en `detener_hilo_visual`. **INERTE** por el invariante de arranque único (D49), hoy protegido por código y no solo por prosa (D60(1)). La corrección propuesta —drenar **ambas** colas en `arrancar_hilo_visual`— sigue pendiente.
- **I18** — las quince citas `archivo:línea` siguen con su número. Al corregirlas hay que **distinguir cita viva de número histórico**: seis de las quince son el registro del episodio de §4.1.b y renumerarlas lo falsearía.
- **I19** — una época ×8 más lenta en un solo modelo y una sola vez. **La instrumentación que pedía YA EXISTE** y en todas las corridas de §4.3.b los tres modelos se mantuvieron en 1.4–1.5 s sin reaparición del pico; no se cierra porque una ausencia no es prueba y sigue siendo n=1.
- **I21** — **NUEVA en §4.3.b**: cuando la parada del hilo agota su plazo no hay **reintento**, y el segundo clic del usuario es el único mecanismo de recuperación. **Distinta de I12 a propósito**, para que su arreglo no quede atado a resolver antes la que lleva meses abierta. Su arreglo natural toca la **máquina de estados**.
- **RP04** ✅ — lo que delata a una red sin entrenar es `cam_max_bruto`, no `degenerada`. **RESPONDIDA por D86**, no por D67: el rótulo de §4.3.c delata la época cero por la probabilidad, y la marca categórica se descartó. Queda aceptado lo que el rótulo no cubre.
- **Hueco de cobertura de `verificar_ui_sync.py`** — **SIGUE ABIERTO**, y **DECLARADO, no olvido**. Sus tres verificaciones pasan, pero **ninguna llama a `ui.sincronizar_celdas`**: cubre los controles y la notificación, no la **rejilla**. Ese arnés además **necesita DISPLAY** —crea viewport real y no corre headless—, que es parte de por qué no creció con la rejilla. **⚠️ LO QUE CADUCÓ ES LA CONSECUENCIA, NO LA DEUDA**: la frase "ninguna verificación llama a `ui.sincronizar_celdas`" **dejó de ser cierta en `34ffc35`**, que trajo `experimentos/verificar_43c_cableado.py` —el primer arnés del proyecto que la ejercita, **sin ventana**, comprobando lo que queda en el drawlist con `get_item_configuration`—. Hoy la ejercitan **dos**: ése y `verificar_43b_motor.py`. La deuda de `verificar_ui_sync.py` sigue siendo suya y sin resolver; lo que ya no se puede decir es que la rejilla esté sin cubrir.

**Deudas CERRADAS en §4.3.b y §4.3.c, que no se borran para no perder su rastro.** La lista se lee para saber **qué ya no bloquea**, no en qué subtarea dejó de bloquear — eso lo dice el hash de cada entrada:

- **I15** ✅ `f5f7f49` — la rama de tres canales dejó de existir en vez de duplicarse.
- **I16** ✅ `f5f7f49` — por desaparición de su objeto: la verificación que no discriminaba era del andamio.
- **RP05** ✅ `f5f7f49` — el enjambre vuelve a arrancar alineado. Cualquier medición tomada entre `89107ad` y `f5f7f49` sigue llevando el sesgo dentro.
- **I20** ✅ `28faa2e` — **NUEVA y cerrada en la misma subtarea**: el cambio de clave de D75 se hizo en un solo extremo y ningún paquete volvió a aplicarse; las celdas se quedaron negras sin lanzar, sin avisar y con el docstring describiendo correctamente el código roto. La cierra **D76**, que elimina el segundo sitio donde la clave se construía.
- **Retirar la instrumentación de consola de D61(2)** ✅ `b429ca4` — su condición se cumplió: el panel dibuja lo mismo. El aviso de **celdas fallidas** se quedaba hasta que la pantalla distinguiera "falló" de "aún no ha llegado nada": lo hace la **barra de estado** (`1360ad0`), cuya mitad derecha no se pinta si no ha llegado nada y sale magenta si el mapa falló.
- **I17** ✅ `66c1838` (**D77**) — **cerrada en §4.3.c**, era una de las dos que la bloqueaban. El **punto medio** (U+00B7) sustituye a la raya larga en las ocho cadenas que llegan a pantalla, confirmado **en pantalla** y no por medición. La causa **no desaparece**: la fuente incrustada sigue sin cubrir U+2014, y lo que impide que vuelva es `experimentos/verificar_43c_raya.py`, que clasifica cada cadena literal por destino sobre el árbol sintáctico y falla si alguna que llegue a pantalla lleva la raya.
- **Nombres de clase por dataset** ✅ `9c6e74d` (**D78**) — **cerrados en §4.3.c**, la otra que la bloqueaba. `config.NOMBRES_CLASE_POR_DATASET`, listas literales con su procedencia anotada encima de cada una, y `datos.nombres_clase` como **puerta única**, con guarda de cardinalidad y su alcance declarado: comprueba **cuántos** nombres hay, no cuáles.

### 4.4 Nivel inferior de Panel 1 — Galería del modelo seleccionado

> ⚠️ **Corregido — D26 (auditoría previa a Etapa 4): galería dinámica**,
> no "Conv1"/"Conv2" fijos. `len(arquitectura['filtros'])` va de 1
> (A0/A1) a 3 (A4/A5) según la variante de Profundidad, y `encoder` es un
> `nn.Sequential` cuya composición (2 a 11 módulos) varía con `usar_bn` y
> `pool_despues` — los hooks y la extracción de feature maps deben
> localizar las capas Conv por escaneo de tipo (`isinstance(m, nn.Conv2d)`), nunca por índice fijo.

✅ **CERRADA (D88–D93).** Cuatro commits de código: `34b6e70` el arnés de medición
del espacio de Panel 1, `156d468` las constantes y las dos funciones puras de
`visual.py`, `1ca134a` el cableado en `ui.py`, `de43419` el acabado —techo de
lados y color del hueco—. Detalle y alternativas rechazadas en `PROGRESO.md`,
§4.4.

**Lo que se construyó**: una pestaña por bloque Conv del modelo seleccionado, con
**una textura por capa** (D88) y el mosaico compuesto por `visual.componer_mosaico`;
el **lado de miniatura se calcula al dibujar** tomando el mayor candidato que quepa
(D89) y es **común a todas las pestañas** de un modelo (D93); la **normalización es
por capa** (D90); el espacio del carrete y del deslizador se **reserva desde ahora**
aunque no existan (D91); y el **color del hueco** es un gris neutro, que es un color
que viridis no puede producir (D92).

**Lo que queda fuera y no es deuda de §4.4, sino subtarea propia:**

- **El sub-panel "Latente"** del AE. El paquete visual **no transporta hoy la
  reconstrucción**, así que no es cuestión de dibujarla: hay que ampliar antes el
  canal entre hilos.
- **El control en pantalla de las tres políticas de normalización.** §4.4 deja fija
  la de por capa (D90) y el control necesita el armazón de controles.
- ⚠️ **APLAZADO, NO DESCARTADO: renombrar las pestañas.** "Conv1" y "Conv2" se
  quedan como están por decisión explícita. Un nombre que dijera también el número
  de filtros o la resolución nativa —que es lo que un alumno necesita para leer el
  mosaico— es una mejora real, pero se decide cuando la galería se haya visto en
  clase, no antes.

- Sub-paneles "Conv1".."ConvN" generados dinámicamente, uno por cada bloque Conv del modelo seleccionado (N = `len(arquitectura['filtros'])`, 1 a 3): galería de N_filtros texturas 48×48 por sub-panel, colormap `viridis`
  ⚠️ **Corregido en §4.4**: no son "N_filtros texturas" sino **UNA por capa** (D88), y el lado no es 48 fijo sino **calculado** entre los candidatos de `config.LADOS_MINIATURA` (D89) — con el módulo por defecto salen **80 px** al arranque y **64 px** en ventana mínima.
- Sub-panel "Latente" (solo si AE activo en el modelo seleccionado): imagen original + reconstruida + diferencia absoluta (colormap `hot`) + etiqueta de dimensiones del espacio latente ("32×8×8 = 2048 dims" para SVHN, D27) + L_rec de la última época
- Los sub-paneles se muestran como pestañas o secciones con título; "Latente" aparece y desaparece dinámicamente según el modelo seleccionado; el número de sub-paneles Conv también cambia dinámicamente al cambiar el modelo seleccionado

### 4.5 Slider temporal ✅ CERRADA

> ⚠️ **Corregido — D22, D23 (auditoría previa a Etapa 4).**

✅ **CERRADA (D113–D117)** en `3640dea`. Detalle y alternativas en
`PROGRESO.md`, §4.5.

**Lo que se construyó**: una franja entre la galería y el carrete con el
deslizador y un rótulo "época e / máx"; la época inspeccionada en el motor como
fuente única de la petición visual y de su clave (D114), igualada a la actual en
RUNNING desde dos sitios (D115); el máximo del rango para todo el enjambre (D116).

**Desviaciones de las líneas de abajo**: el control está **presente también en
IDLE**, con rango de cero a cero, en vez de oculto (D117); en RUNNING **no se
deshabilita** sino que se reescribe su valor, porque deshabilitar no bloquea la
interacción (I27, D113); y el rango no es "por modelo" sino uno para el enjambre.

**Queda fuera**: la línea vertical en las curvas de Panel 2, que no existe hasta
la Etapa 5. **Provisional, para el Milestone 4**: los 140 px del rótulo, y que el
control no se reconoce como deslizador hasta que hay épocas.

- Slider horizontal entre nivel inferior y carrete: rango `[0, epoca_final]` por modelo, paso 1, continuo (`SNAPSHOT_CADA_N=1`, snapshot de época 0 incluido, D22)
- En RUNNING: marcador sigue la época actual automáticamente, no es arrastrable
- En PAUSED/CONVERGED: arrastrable — mover a época `e` señaliza al hilo asíncrono que cargue `snapshots[e]` **del enjambre completo, no solo del modelo seleccionado** (D23: rebobinar un único modelo rompe la comparación controlada de §5.2) y recalcule Grad-CAM y feature maps de todas las celdas
- Línea vertical en Panel 2 en la época inspeccionada (sincronizada con el slider)
- Slider visible desde la época 0 (existe snapshot inicial, D22); oculto solo en IDLE (no hay historial todavía)

### 4.6 Carrete de clases ✅ CERRADA

✅ **CERRADA (D108–D112)**: `4906d28` mete el índice del carrete en la clave de
la petición visual y `f897221` dibuja el carrete. Detalle en `PROGRESO.md`, §4.6.
Franja al pie de Panel 1, bajo el deslizador, con una miniatura por clase de hasta
48 px y borde blanco en la activa; el clic recalcula el enjambre entero sin tocar
el entrenamiento ni la máquina de estados (D111); las clases sin imagen conservan
su hueco y su clic se ignora. **Queda fuera**: la selección por centroide en
espacio de características de `generar_carrete` (`red_base`), que sigue siendo
trabajo de §2.3; hoy se elige siempre por centroide en píxeles.

> ⚠️ **Nota — auditoría previa a Etapa 4.** La vía `red_base` de
> `generar_carrete` sigue pendiente: `PROGRESO.md` marca §2.3 "✅
> (parcial)" por esto — hoy la selección es siempre por centroide en
> espacio de píxeles crudos, nunca por centroide en espacio de features
> de una red entrenada, aunque la firma de la función ya acepta el
> parámetro.

- Franja horizontal fija en la parte inferior del Panel 1
- N texturas (una por clase), borde `#ffffff` en la imagen activa
- Click en imagen → `imagen_activa_idx` actualizado → señalizar al hilo asíncrono para recalcular Grad-CAMs y feature maps de todos los modelos para la nueva imagen
- El cambio de imagen no reinicia el entrenamiento
- Añadir `.clone()` al tensor que devuelve `generar_carrete` (`datos.py`, `carrete.append(stack[idx_mas_cercano])`): sin él, cada entrada del carrete mantiene vivo el tensor completo de los `n_por_clase` candidatos de su clase durante toda la sesión, porque el carrete se conserva en memoria desde Etapa 4 en adelante. ✅ Hecho: el clon se hace en `app.cargar_dataset`. ⚠️ **Cifra corregida**: aquí decía ~4 MB, y no cuadra; con 50 candidatos por clase salen unos 0.15 MB por clase en Fashion-MNIST y unos 0.6 MB en SVHN. Es un cálculo de Claude en la web, hecho a mano sobre las formas de los tensores, **no medido** en la máquina

---

## Milestone 4 — Panel 1 verificado ✅ CERRADO

> ✅ **CERRADO, y con él la Etapa 4.** Siete criterios aceptados: seis por
> observación de pantalla de Miguel, dadas las ocho respuestas en un solo
> mensaje, y el de **D20** por consola con su arnés (`5defb1a`). Detalle en
> `PROGRESO.md`, Milestone 4. **Lo siguiente es la Etapa 5.**
>
> ⚠️ **DOS CASILLAS SE QUEDAN SIN MARCAR, y no es un fallo**: el sub-panel
> "Latente" y las dimensiones del espacio latente necesitan modelos con AE
> activo, que solo genera el módulo Variantes, y a ese módulo no se puede llegar
> porque los botones de módulo siguen inertes. El sub-panel, además, está
> declarado desde §4.4 como **subtarea propia y no como deuda**, porque el
> paquete visual no transporta la reconstrucción. Quedan para cuando se conecten
> los módulos.
>
> ⚠️ **Actualizado en `6589574`: el camino existe y LAS DOS SIGUEN SIN MARCAR.**
> Con los módulos conectados ya se llega a Variantes, pero el sub-panel
> "Latente" **no está construido**: sigue siendo subtarea propia. Se levantó el
> bloqueo, no el trabajo.

**Criterios de aceptación**:

- [x] Enjambre de 3 modelos (módulo Kernel) con Grad-CAMs visibles sobre imagen del carrete en época 0
- [x] Los Grad-CAMs se actualizan cada época sin bloquear la UI (el render loop no se congela)
- [x] Click en celda del enjambre: nivel inferior muestra feature maps del modelo seleccionado
- [ ] Sub-panel "Latente" aparece para modelos con AE activo y desaparece para los demás — **camino abierto desde `6589574`; el sub-panel no existe todavía**, ver la nota de arriba
- [ ] Dimensiones del espacio latente mostradas correctamente: "16×7×7 = 784 dims" para Fashion-MNIST — **camino abierto desde `6589574`; sin construir**, ver la nota de arriba
- [x] Slider temporal: en PAUSED, mover al epoch 2 muestra Grad-CAM distinto al de época actual
- [x] Cerrar la ventana termina el hilo asíncrono limpiamente (sin bloqueo ni error)
- [x] Click en carrete: todo el enjambre actualiza Grad-CAMs para la nueva imagen sin reiniciar entrenamiento
- [~] ~~Tooltip de normalización: aparece al hover sobre cualquier celda Grad-CAM~~ — **descartado por D87**: una celda es una primitiva de dibujo y no admite emergente propio.
- [x] **D20** (verificado por consola, `experimentos/verificar_d20_bn_hilo_visual.py` en `5defb1a`: 2491 cálculos visuales completados y diferencia máxima 0.000e+00; con el control negativo sobre la instancia viva, 1.026e-01): entrenar un modelo con `usar_bn=True` mientras el hilo visual calcula Grad-CAMs en paralelo no altera `running_mean`/`running_var` de sus capas `BatchNorm2d` respecto a una corrida equivalente sin hilo visual (mismo modelo, misma semilla, mismos datos) — confirma que el hilo visual reconstruye la red desde el snapshot en vez de hacer forward sobre la instancia que se está entrenando

---

## Etapa 5 — Paneles 2, 3 y 4

**Objetivo**: los tres paneles restantes y todos los controles de módulo. Al terminar esta etapa, la aplicación es completamente funcional con Fashion-MNIST y el módulo Kernel.

> ✅ **PRIMERA SUBTAREA HECHA: los cinco botones de módulo, conectados.** Tres
> commits de código: `9fac003` (D118, D119: los callbacks corren en el hilo del
> bucle de dibujo y el cierre se llama después del bucle), `9148f16` (D120,
> D121: `app.cambiar_modulo` y el cargador aumentado a función propia, que
> cierra I32) y `6589574` (D122–D124: los botones, el resaltado y la lista de
> dibujo del enjambre que ya no se destruye, que cierra I26 en la rejilla).
> Detalle en `PROGRESO.md`. **Lo siguiente es §5.1, Panel 2.**
>
> **Queda sin ejercitar** de esa subtarea: el aviso "Módulo cambiado", que no se
> miró en pantalla, y la guarda de `cambiar_modulo` para cuando `detener()` no
> consigue parar el hilo.
>
> ✅ **§5.1 (a) HECHA**: marco, ejes, una curva de J_train por modelo y eje
> vertical que sigue a las curvas, en `83ccc2b` y `5d86ffd` (D125–D134).
>
> ✅ **§5.1 (b) HECHA**: curvas de test y su casilla, en `e8ca99d` (D137–D139).
>
> ✅ **§5.1 (c) HECHA**: línea de la época inspeccionada y J*, en `0ab5c63`
> (D140–D142).
>
> ✅ **§5.1 (d) HECHA**: conmutadores pérdida/accuracy y lin/log, en `67a51c2`
> (D143–D145). **§5.1 CERRADA.**
>
> ✅ **§5.2 HECHA**: hover cruzado entre Panel 1 y Panel 2, y clic sobre curva,
> en `438af61` (D146–D148). **§5.2 CERRADA.**
>
> ✅ **§5.3 (1) HECHA**: el deslizador de épocas máximas, en `4135d18`
> (D149–D151).
>
> ✅ **§5.3 (2) HECHA**: la estimación de tiempo restante, en `72d52a1`
> (D152–D154).
>
> ✅ **§5.3 (3) HECHA**: las miniaturas de modelo, en `ca00711` (D155–D157).
> **§5.3 CERRADA.** El botón principal ya existía (D44) y la zona de
> notificaciones vive en Panel 4 (D107).
>
> ✅ **§5.4 HECHA**: los controles específicos de cada módulo seleccionan el
> enjambre, en `0e82476` (D158–D163). **§5.4 CERRADA.**
>
> ✅ **§5.8 HECHA**: el módulo Kernel pasa a cuatro modelos —1×1, 3×3, 5×5 y
> 5×7—, en `d5317b3` (D136, D164). **§5.8 CERRADA**, y con ella la única
> decisión de la etapa que estaba tomada y sin implementar. Lo siguiente en el
> plan es §5.5, salvo que Miguel elija otra.
>
> ✅ **Deuda CERRADA por D155**: en pantalla nada relacionaba el color de un
> modelo con su hiperparámetro; la etiqueta se cayó de la celda (D80), que
> remite a la leyenda de §11, y esa leyenda solo existiría en las miniaturas de
> Panel 3, aplazadas (D106). Observado por Miguel. Las miniaturas ponen el
> cuadrado de color detrás de la casilla de cada modelo.

### 5.1 Panel 2 — curvas de pérdida y accuracy ✅ CERRADA

- Una curva de train por modelo (color de §11, grosor 1.5px), extendida cada época
- Toggle "Mostrar test": curvas de test (opacidad 40%, grosor 1px)
- Toggle Pérdida/Accuracy: conmuta eje Y
- Toggle lineal/log: piso en 1e-8 en modo log
- Eje Y fijado al inicio: `[0, J_max_época0 × 1.05]`; curvas cortadas si salen del rango
- Modelo seleccionado: grosor 2.5px, opacidad 100%
- Modelo en hover: opacidad 80%
- Línea vertical de epoch inspeccionado (sincronizada con slider de Panel 1)
- Línea punteada horizontal J*: aparece en CONVERGED

> ⚠️ **Subtarea (a) HECHA** en `83ccc2b` y `5d86ffd` (D125–D134): marco, ejes,
> una curva de J_train por modelo con grosores de seleccionado y resto, y eje
> vertical que **sigue a las curvas** (D131, D132). La línea "Eje Y fijado al
> inicio" de arriba ya no vale: la regla de la época cero no es calculable (D125)
> y el eje fijo se abandonó por D131.
>
> ✅ **Subtarea (b) HECHA** en `e8ca99d` (D137–D139): curvas de test punteadas y
> la casilla de Panel 3, habilitada y nacida marcada.
>
> ✅ **Subtarea (c) HECHA** en `0ab5c63` (D140–D142): línea vertical de la época
> inspeccionada y J*, en gris y no en rojo (D142).
>
> ✅ **Subtarea (d) HECHA** en `67a51c2` (D143–D145): conmutadores
> pérdida/accuracy y lineal/log. **§5.1 CERRADA.**
>
> **Queda sin ejercitar** de (d), descrito en el código y no observado en
> pantalla:
>
> - que "Acc" no se mueva al ocultarse el botón de escala (D145);
> - que J* desaparezca en modo accuracy y vuelva en modo pérdida (D143).
>
> **Pendiente, sin decidir: el punto de la época cero.** La red sin entrenar da
> log(K) a la milésima (`255923a`), pero dibujar un valor teórico como si fuera
> dato choca con D96. Se decide en su momento.

### 5.2 Hover cruzado entre paneles ✅ CERRADA

- Hover sobre curva en Panel 2 → resaltar celda Grad-CAM correspondiente en Panel 1
- Hover sobre celda Grad-CAM en Panel 1 → resaltar curva correspondiente en Panel 2
- `modelo_hover` como variable global; ambos paneles la consultan en el render loop

> ✅ **HECHA** en `438af61` (D146–D148): hover en los dos sentidos y clic sobre
> curva que selecciona el modelo.
>
> **Queda sin ejercitar**: el clic sobre una curva (D148), no observado en
> pantalla.

### 5.3 Panel 3 — controles comunes ✅ CERRADA

- Botón principal con etiqueta dinámica por estado
- Slider épocas máximas: 10–100, paso 5, default según dataset
- Toggle "Mostrar curvas de test"
- Miniaturas de modelo: nombre de hiperparámetro + accuracy_test actual; borde de color del modelo
- Estimación de tiempo restante: `(max_epocas − epoca_actual) × tiempo_medio_últimas_3_épocas`
- Zona de notificaciones en la parte inferior

> ✅ **Subtarea (1) HECHA** en `4135d18` (D149–D151): el deslizador de épocas
> máximas, de 10 a 100 con paso 5. ⚠️ La línea "default según dataset" de
> arriba ya no vale: el valor por defecto es 30 para todos los conjuntos.
>
> ✅ **Subtarea (2) HECHA** en `72d52a1` (D152–D154): la estimación de tiempo
> restante.
>
> ✅ **Subtarea (3) HECHA** en `ca00711` (D155–D157): las miniaturas de modelo,
> en las filas de cada módulo y, en Variantes, en un bloque bajo el recuento.
> **§5.3 CERRADA.** El botón principal ya existía (D44) y la zona de
> notificaciones vive en Panel 4 (D107).

### 5.4 Panel 3 — controles específicos por módulo ✅ CERRADA

- **Kernel**: checkboxes 3×3 / 5×5 / 5×7; display "N modelos activos"; mínimo 2 activos
- **Filtros**: checkboxes ×0.5 / ×1 / ×2 / ×4 con etiquetas (4/8), (8/16), (16/32), (32/64); mínimo 2 activos
- **Profundidad**: checkboxes A0–A5 con notación compacta; mínimo 2 activos
- **Pooling**: checkboxes informativos no editables (siempre 3 modelos)
- **Variantes**: tres toggles grandes AE / BN / Aug; display "N modelos activos (de 8 posibles)"; nota en CPU si cap < 8

> ✅ **HECHA** en `0e82476` (D158–D163): un clic en una casilla cambia qué
> modelos se construyen, regenera el enjambre y deja la aplicación en IDLE. La
> selección vive en `motor.seleccion_modulo` y dura toda la sesión (D158); las
> reglas —mínimos, máximo de Profundidad y el factorial de Variantes— viven en
> `enjambre.py` (D159); cada modelo lleva su `"variante"`, distinta del id
> (D160). Los cinco juegos ya estaban construidos (D101, D102) y el visible
> sigue al módulo activo desde `6589574` (D123).
>
> ⚠️ **La nota "en CPU si cap < 8" de arriba cuenta combinaciones, no
> palancas**: el recorte se queda con las primeras de las que las palancas
> permiten, así que solo con las tres encendidas son V0–V3.
>
> **Queda sin ejercitar**: la selección con un conjunto de datos distinto de
> Fashion-MNIST, y el módulo Filtros, cuyas casillas no se han tocado en
> pantalla.

### 5.5 Panel 4 — tarjetas de métricas base

- Tarjeta "convergidos": N / total, excluidos entre paréntesis
- Tarjeta "acc_test final": media y σ (excluyendo divergentes)
- Tarjeta "épocas mediana": mediana y rango
- Tarjeta "J_test final": media y σ

### 5.6 Panel 4 — tarjetas de costo computacional

- Tarjeta "parámetros": lista compacta modelo → N_params (disponible desde IDLE, antes de entrenar)
- Tarjeta "tiempo/época": lista compacta modelo → media últimas 3 épocas en segundos
- Tarjeta "tiempo total": lista compacta modelo → tiempo acumulado
- Tarjeta "gap acc": lista compacta modelo → `acc_train − acc_test` con signo; positivo en rojo, negativo en azul

> ⚠️ **Deuda viva, a resolver antes de la tarjeta "gap acc"**: resta
> `accuracy_train − accuracy_test`, y `accuracy_train` sale solo del último lote
> de la época —16 imágenes con la configuración actual, a saltos de 6.25
> puntos— (`enjambre.paso_modelo`). Ver D143.

### 5.7 Panel 4 — etiquetas, histograma y tabla

- Tres etiquetas "mejor modelo": mayor accuracy_test, convergió antes, más estable (σ últimas 5 épocas)
- Histograma de barras: una por modelo, ordenadas por accuracy_test descendente, barras rojas para divergentes
- Tabla de ranking: solo en CONVERGED, columnas según §10.4

### 5.8 Módulo Kernel a cuatro modelos (D136) ✅ CERRADA

El módulo Kernel entrena 1×1, 3×3, 5×5 y 5×7. La evidencia que lo decidió está
en `PROGRESO.md` (D136) y en `experimentos/medir_kernels.py` (`255923a`). Fuera
de §5.1.

- Lista de kernels de `enjambre._enjambre_kernel`
- Color y etiqueta del 1×1 en `config.py`, respetando la exclusividad de los colores de estado (D85)
- Reescribir §6.1 de la especificación

> ✅ **HECHA** en `d5317b3` (D164): el 1×1 lleva el gris `#888780`, el mismo del
> caso mínimo de Profundidad y de Variantes, y la Base del módulo sigue siendo
> el 3×3 con su azul. `verificar_43c_paleta.py` confirma que el gris no pisa el
> vocabulario de estado. De paso se arreglaron los tres sitios que la tabla
> nueva dejaba desfasados: el caso de §5.4 del bloque `__main__` de
> `enjambre.py`, el ejemplo del docstring de `ui._sincronizar_miniaturas` y los
> colores de `medir_kernels.py`, que estaban atados a la longitud de la paleta.
>
> **Queda sin ejercitar**: los cuatro kernels con un conjunto de datos distinto
> de Fashion-MNIST, y en CPU, donde los cuatro llenan el tope.

---

## Milestone 5 — Sistema completo verificado (Fashion-MNIST)

**Criterios de aceptación**:

- [ ] Módulo Kernel completo: 4 modelos entrenan en Fashion-MNIST (D136, `d5317b3`; eran 3), todos los paneles se actualizan en tiempo real
- [ ] Toggle Pérdida/Accuracy funciona; Toggle Mostrar test muestra/oculta curvas sin reiniciar
- [ ] Hover cruzado Panel 1 ↔ Panel 2 funciona en ambas direcciones
- [ ] Panel 4: tarjetas de métricas excluyendo divergentes — provocar un modelo divergente con lr=10.0 y verificar
- [ ] Tarjetas de costo: parámetros visibles antes de entrenar; tiempo/época aparece tras la primera época
- [ ] Gap acc positivo para modelo que sobreajusta (verificar con A5 en módulo Profundidad)
- [ ] Tabla de ranking visible solo en CONVERGED; desaparece al reiniciar
- [ ] Slider temporal en PAUSED: Grad-CAM de época 1 visualmente distinto al de época 20
- [ ] Línea vertical en Panel 2 sincronizada con el slider temporal
- [ ] Notificaciones de §9.4 aparecen en las situaciones correctas
- [ ] OOM en GPU (provocado con batch grande artificial): modelo marcado como divergente, aplicación continúa

---

## Etapa 6 — Módulos restantes, robustez y portabilidad

**Objetivo**: los cuatro módulos restantes funcionando, verificación cruzada entre módulos, portabilidad a Victus, y casos borde.

### 6.1 Módulos Filtros, Profundidad, Pooling y Variantes

- Verificar cada módulo con Fashion-MNIST antes de pasar al siguiente
- Verificar fenómenos pedagógicos esperados:
  - Filtros ×0.5 (4/8): peor accuracy que ×2 (16/32) tras 20 épocas
  - Profundidad A0: accuracy claramente inferior a A3 (no puede aprender features jerárquicas)
  - Pooling None (stride=2): accuracy comparable a Max pero curva de pérdida más irregular
  - Variantes V2 (BN): convergencia más rápida y estable que V0 (base)

### 6.2 Módulos con datasets alternativos

- Verificar MNIST: arquitectura base funciona igual que con Fashion-MNIST; carrete con dígitos 0–9
- Verificar EMNIST-Letters: arquitectura documentada (FC→128,
    salida→26); carrete de 26 letras. Medir el ancho total requerido
    por 26 miniaturas con el tamaño actual y comparar con el ancho
    disponible de Panel 1 en la ventana mínima (1100px). Si no cabe:
    implementar scroll horizontal con rueda del ratón sobre la franja
    del carrete (opción preferida por no reducir el tamaño de las
    miniaturas) y documentar la solución en `PROGRESO.md`. Esta
    verificación es obligatoria antes de M5 — no dejarla para después.
- Verificar SVHN: arquitectura documentada (3 canales, filtros ×2); normalización por canal RGB

### 6.3 Portabilidad a Victus (Windows)

- Clonar repositorio en Victus
- `conda env create -f environment.yml` — verificar que instala sin conflictos
- Ejecutar `main.py`: GPU detectada si disponible (RTX 3050 con driver WSL2 o nativo Windows)
- Verificar que los paths de caché de datasets funcionan con `pathlib.Path` en Windows
- Ejecutar el módulo Kernel con Fashion-MNIST: 3 modelos entrenan correctamente
- Registrar cualquier diferencia de comportamiento respecto a PCU en `PROGRESO.md`
- ⚠️ **DEUDA CONOCIDA QUE REVIENTA AQUÍ Y SOLO AQUÍ, anotada en §4.4.** Lo que
  `datos.crear_dataloaders` pasa como `worker_init_fn` es `_init_fn`, una función
  **LOCAL** definida dentro de esa misma función para inyectar la semilla, y una
  función local **no es picklable**. Bajo `fork` (Linux) no se nota porque nada se
  serializa; bajo `spawn` —que es el mecanismo de Windows— **falla al arrancar el
  primer worker**, con `num_workers > 0`, es decir en cuanto haya GPU. El archivo
  **ya conoce la regla**: el docstring de `datos._target_emnist` explica que está a
  nivel de módulo precisamente por esto, y la aplica ahí y no aquí. **Arreglo**:
  `functools.partial(_worker_init_fn, semilla_base=semilla)`. Es lo primero que hay
  que tocar de esta sección, antes de cualquier prueba con GPU.

### 6.4 Casos borde y robustez

- Módulo Profundidad con solo A0 seleccionado (mínimo 2 activos bloqueado en UI, pero verificar si se llega por código)
- Módulo Variantes en CPU con los tres toggles activos: solo V0–V3 entrenan, V4–V7 no se crean
- Todos los modelos divergen: Panel 4 muestra "Todos divergentes", sin division-by-zero en estadísticas
- Cambio de dataset en PAUSED: enjambre reiniciado correctamente, historial limpio, snapshots liberados
- Cambio de módulo en PAUSED: ídem
- Ventana redimensionada: paneles mantienen proporciones (o se fija tamaño mínimo si la adaptación es costosa)

### 6.5 Benchmark final y ajuste de cap

- Con el hardware real verificado en PCU y Victus, confirmar o ajustar `cap_enjambre`
- Si una época con 4 modelos tarda más de 3 minutos en CPU: reducir cap a 2 y documentar
- Registrar tiempos definitivos en `PROGRESO.md` para cada dataset y módulo

---

## Resumen de etapas y dependencias

```
Etapa 0: Familiarización Dear PyGui (sandbox desechable)
   ↓
   [M1: layout, texturas, hilo asíncrono, controles básicos]
   ↓
Etapa 1: Infraestructura base (layout real, estados, notificaciones, paletas)
   ↓
   [M2: infraestructura completa verificada]
   ↓
Etapa 2: Motor de datos (datasets, DataLoaders, normalización, carrete)
Etapa 3: Motor PyTorch (modelos, enjambre, entrenamiento, criterios, benchmark)
   ↓
   [M3: motor verificado en consola — diferencias finitas de snapshots obligatorias]
   ↓
Etapa 4: Hilo asíncrono y Panel 1 (Grad-CAM, feature maps, carrete, slider temporal)
   ↓
   [M4: Panel 1 verificado con hilo asíncrono limpio]
   ↓
Etapa 5: Paneles 2, 3 y 4 (curvas, controles, estadísticas, costo computacional)
   ↓
   [M5: sistema completo verificado con Fashion-MNIST + módulo Kernel]
   ↓
Etapa 6: Módulos restantes, portabilidad Victus, casos borde, benchmark final
```

---

## Orden recomendado dentro de cada sesión de Claude Code

1. **Describir la tarea** en términos de la spec (número de sección) antes de pedir código
2. **Una subtarea a la vez**: no combinar, por ejemplo, Grad-CAM y UI en la misma sesión
3. **Verificar en consola o visualmente** antes de pasar a la siguiente subtarea
4. **M1 y M3 son las puertas más duras**: sin Dear PyGui dominado y sin motor verificado, nada de lo que sigue funciona
5. **La Etapa 4 es la inversión más importante**: el hilo asíncrono mal implementado produce una clase de bugs (condiciones de carrera, bloqueos de UI, memoria creciente) que son casi imposibles de depurar una vez integrados. El prototipo aislado de §4.2 es obligatorio antes de integrar

---

## Decisiones de implementación que afectan el desarrollo

Registradas aquí para referencia al escribir prompts de Claude Code:

- **Texturas de Dear PyGui**: siempre registrar con `add_raw_texture` y actualizar con `set_value(tag, datos_flat)`. Los datos deben ser un array numpy aplanado en formato RGBA float32 [0,1]. Nunca recrear la textura en cada frame — solo actualizar el valor.
- **LUTs como arrays numpy (256, 4) RGBA**: aplicar con indexación vectorizada `lut[indices]` sobre el array 2D del feature map convertido a uint8. Más rápido que aplicar colormap píxel a píxel.
- **Superposición Grad-CAM**: combinar imagen original y heatmap con `alpha_blend = imagen * (1−alpha) + heatmap * alpha`, alpha≈0.5, antes de subir a textura. No usar dos texturas superpuestas.

  > ⚠️ **Corregido — D39 (§4.1.b, inspección visual a PNG).** La fórmula de
  > composición sigue siendo válida; el **`alpha≈0.5` constante no**. Queda
  > sustituido por **`alpha = 0.85 · cam`**, modulado por la intensidad del
  > propio CAM. Razón corta: a tamaño de celda real (×4, ≈112 px) cualquier
  > alfa constante oscurece la prenda y aplana las diferencias entre celdas
  > del enjambre, que es justo lo que la comparación controlada necesita
  > preservar; y ante un CAM degenerado (todo cero, caso real medido en V9)
  > un alfa constante pinta un velo uniforme donde no hay nada, mientras que
  > `0.85 · 0 = 0` deja la imagen limpia. **`0.85` es un punto de partida
  > didáctico, no un óptimo medido.** Evidencia, criterio de elección y
  > barrido pendiente: `PROGRESO.md`, entrada "§4.1.b — inspección visual de
  > heatmaps a PNG (D39–D40)".
- ⚠️ **`queue.Queue(maxsize=N_modelos)` — DESCARTADO (D46).** Se implementó lo contrario: **ninguna de las dos colas tiene límite**. Una cola acotada bloquearía al **publicador**, y el publicador es el hilo principal en el camino del render loop; el entrenamiento no puede quedarse esperando a que el visualizador se ponga al día. El crecimiento lo controla el **drenaje del consumidor** —el hilo se queda con la última petición y tira el resto en una pasada—, no una capacidad máxima.
- **`model.state_dict()` para snapshots**: llamar `{k: v.cpu().clone() for k, v in model.state_dict().items()}` para garantizar que el snapshot está en CPU y no comparte memoria con el modelo activo en GPU.
- **`torch.no_grad()` para Grad-CAM**: el Grad-CAM requiere gradientes respecto a las activaciones, no respecto a los parámetros. Usar `torch.enable_grad()` dentro del hilo de visualización aunque el contexto exterior esté en `no_grad`.
- **Separación estricta de hilos** (D20, D41, D47): el hilo de visualización **no escribe en ninguna estructura de la aplicación** — ni en el dict de un modelo, ni en `estados.app`, ni en una cola de eventos de UI. Publica un `PaqueteVisual` **inmutable** en `cola_paquetes` y ahí se acaba su responsabilidad. El hilo principal lo drena en `app.procesar_paquetes()` y es el único que escribe el estado. Cualquier excepción a esta regla produce condiciones de carrera.
- **Colores como tuplas (R, G, B, A) en Dear PyGui**: todas las funciones de color de dpg esperan valores 0–255 en una tupla de 4 elementos. Las constantes de §11 deben definirse como `(R, G, B, 255)`.
- **Tamaño de ventana — constantes en `config.py`**: `VIEWPORT_MIN_W = 1100`, `VIEWPORT_MIN_H = 720`, `VIEWPORT_DEF_W = 1280`, `VIEWPORT_DEF_H = 800`. El mínimo está determinado por tres elementos con ancho fijo no negociable: carrete de 10 clases (~400px), enjambre de 4 celdas Grad-CAM (~480px) y galería de 16 feature maps de Conv2. La ventana es redimensionable entre el mínimo y el tamaño que el monitor permita.
- **Slider temporal en RUNNING — `enabled=False` explícito**: en Dear
  PyGui un slider "no arrastrable" requiere
  `configure_item(tag_slider, enabled=False)` desde `configurar_controles()`.
  No es suficiente ignorar el callback — el usuario puede seguir
  arrastrando el widget. El slider se habilita solo en PAUSED y
  CONVERGED; en IDLE se oculta con `configure_item(tag_slider,
  show=False)`.

---

## Notas para versión futura (v1.1)

- Split train/val/test (70%/15%/15%): convergencia sobre val, test solo al finalizar. Documentado como limitación explícita de v1.0.
- Matriz de confusión para EMNIST-Letters en Panel 4.
- Modos del carrete: representativos / aleatorios / mal clasificados.
- Métricas del espacio latente AE: varianza del vector latente, compresión efectiva.
- Preview de Data Augmentation en el carrete.
- Exportación de experimento en JSON con estructura definida en §17.
- Dropdown de Dropout como cuarto toggle en módulo Variantes (solo GPU).
