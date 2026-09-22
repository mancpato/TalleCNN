# ESPECIFICACIÓN: TalleCNN
## Visualizador de Enjambre de Redes Neuronales Convolucionales
**Versión 1.0** — tecnología: Python 3.11 · PyTorch · Dear PyGui · conda

---

## 1. VISIÓN GENERAL

TalleCNN entrena simultáneamente un enjambre de redes neuronales convolucionales que difieren en un solo hiperparámetro o aspecto de su arquitectura. El alumno observa en tiempo real cómo los feature maps evolucionan de ruido caótico a detectores de bordes y texturas, cómo el Grad-CAM revela qué región de la imagen "mira" cada modelo, y cómo las decisiones de diseño afectan la convergencia y la precisión final.

El principio de diseño central es el mismo que en TalleRNA: **experimento controlado**. En cada módulo varía exactamente una cosa; todo lo demás permanece fijo. Esto hace que las diferencias observadas sean directamente atribuibles al hiperparámetro estudiado.

La visualización es el núcleo pedagógico irrenunciable. En TalleRNA el equivalente era la frontera de decisión; en TalleCNN son los feature maps animados y el enjambre de Grad-CAMs. Sin estas visualizaciones en tiempo real, la herramienta pierde su razón de ser.

TalleCNN es la tercera herramienta de la suite TalleRNA (P3 en el roadmap). Es la primera que abandona el navegador: el stack nativo Python + PyTorch + Dear PyGui permite acceso directo a GPU, cálculo de Grad-CAM en tiempo real, y manejo de datasets reales de imagen sin restricciones de memoria del navegador.

---

## 2. DATASETS

### 2.1 Datasets disponibles

Cuatro datasets, descargados automáticamente vía `torchvision.datasets` en el primer uso y cacheados localmente.

| Nombre | Canales | Clases | Tamaño entrada | Arquitectura |
|---|---|---|---|---|
| Fashion-MNIST | 1 (escala de grises) | 10 | 28×28 | Base (default) |
| MNIST | 1 (escala de grises) | 10 | 28×28 | Base |
| EMNIST-Letters | 1 (escala de grises) | 26 | 28×28 | Documentada (§2.3) |
| SVHN | 3 (RGB) | 10 | 32×32 | Documentada (§2.3) |

El dataset activo se selecciona en la barra global. Cambiar de dataset detiene el entrenamiento, descarga si es necesario, regenera el enjambre y transiciona a IDLE.

> ⚠️ **EMNIST-Letters: desplazamiento de etiquetas.** `torchvision` entrega este dataset con targets `1..26` (1='a' … 26='z'), no `0..25`. Todo el resto del programa asume `0..n_clases-1`, así que con `n_clases=26` la pérdida falla con `IndexError: Target 26 is out of bounds`. La corrección vive **aguas arriba**, en `datos.py::_target_emnist`, pasada como `target_transform` en la construcción del dataset (§3.6/B01). Debe permanecer ahí y no en el bucle de entrenamiento: `generar_carrete` usa la etiqueta como índice de clase y quedaría desalineado en 1 — un fallo silencioso, sin excepción, que mostraría la letra equivocada como representante de cada clase.
>
> ⚠️ **El conjunto de test de EMNIST-Letters está ordenado por clase** (800 imágenes consecutivas por letra). Los otros tres datasets lo traen intercalado. Cualquier función que muestree un prefijo del test — como `generar_carrete` con su `n_muestra` — obtendrá una sola clase. Ver B03 en PROGRESO.md.

**Nota pedagógica — split triple (train/val/test)**: en v1.0 se usa únicamente train/test. Esto es una simplificación deliberada: el conjunto test actúa implícitamente como validación durante el entrenamiento, lo que es técnicamente incorrecto en la práctica real. La separación train/val/test — donde la convergencia se decide sobre val y el test solo se consulta al finalizar — es una lección importante que se incorporará en TalleRNN o en una revisión futura de TalleCNN. Puede señalarse en clase como una limitación explícita de la herramienta.

### 2.2 Arquitectura base

Usada con Fashion-MNIST y MNIST.

```
Entrada (1×28×28)
→ Conv2d(1, 8, kernel=3, padding=1) → BN* → ReLU → MaxPool2d(2×2)   [8×14×14]
→ Conv2d(8, 16, kernel=3, padding=1) → BN* → ReLU → MaxPool2d(2×2)  [16×7×7]
→ Flatten → FC(784→64) → ReLU → FC(64→10) → Softmax
```

*BN = Batch Normalization, solo activa si el toggle correspondiente está encendido en el módulo Variantes.

**Pérdida**: Cross-Entropy.
**Optimizador**: Adam, lr según módulo activo (ver §6).
**Épocas máximas**: 50 para Fashion-MNIST y MNIST.

### 2.3 Arquitecturas documentadas

**EMNIST-Letters** (26 clases, misma resolución que MNIST):

```
Entrada (1×28×28)
→ Conv2d(1, 8, kernel=3, padding=1) → BN* → ReLU → MaxPool2d(2×2)   [8×14×14]
→ Conv2d(8, 16, kernel=3, padding=1) → BN* → ReLU → MaxPool2d(2×2)  [16×7×7]
→ Flatten → FC(784→128) → ReLU → FC(128→26) → Softmax
```

Diferencia respecto a la base: FC(784→128) en lugar de FC(784→64), y FC(128→26) en lugar de FC(64→10). Justificación: 26 clases requieren mayor capacidad en la cabeza clasificadora.

Épocas máximas: 50.

**SVHN** (color, 32×32):

```
Entrada (3×32×32)
→ Conv2d(3, 16, kernel=3, padding=1) → BN* → ReLU → MaxPool2d(2×2)   [16×16×16]
→ Conv2d(16, 32, kernel=3, padding=1) → BN* → ReLU → MaxPool2d(2×2)  [32×8×8]
→ Flatten → FC(2048→128) → ReLU → FC(128→10) → Softmax
```

Diferencia respecto a la base: entrada 3 canales, filtros ×2 (16/32), FC(2048→128) por la mayor resolución espacial.

Épocas máximas: 30 (dataset más grande por imagen en color).

### 2.4 Normalización

Normalización estándar por canal, parámetros calculados sobre el conjunto de entrenamiento completo y aplicados también al test:

```
x_norm = (x − μ_canal) / σ_canal
```

Valores de referencia para Fashion-MNIST: μ=0.2860, σ=0.3530.
Para MNIST: μ=0.1307, σ=0.3081.
Para EMNIST-Letters: calculados al primer uso.
Para SVHN: μ=(0.4377, 0.4438, 0.4728), σ=(0.1980, 0.2010, 0.1970) por canal RGB.

### 2.5 Data Augmentation (opcional)

Activo solo cuando el toggle correspondiente está encendido en el módulo Variantes. Implementado como `torchvision.transforms` en el DataLoader de entrenamiento. El conjunto de test nunca se augmenta.

> ⚠️ **Añadido — D121.** El cargador aumentado lo construye
> `datos.crear_loader_aumentado`, en **dos momentos posibles**: al cargar el
> conjunto de datos, si el módulo de arranque es Variantes, y al entrar en
> Variantes con la aplicación ya en marcha, desde `app.cambiar_modulo`. Se
> construye una vez por sesión y se conserva. Si un modelo con `usar_aug` llega
> a entrenar sin él, `enjambre.avanzar_enjambre` lanza `RuntimeError`: antes caía
> en silencio al cargador sin aumento, con la etiqueta del modelo diciendo lo
> contrario (I32, cerrada).

Transformaciones aplicadas en tiempo real durante el entrenamiento:
- Rotación aleatoria: ±15°
- Traslación aleatoria: hasta 10% en cada eje (height_shift, width_shift)

No se aplica flip horizontal (Fashion-MNIST y letras no son simétricas horizontalmente). Para SVHN sí se permite flip vertical desactivado.

### 2.6 Tamaño de los conjuntos (§3.6, sobre datos de §3.5)

**El train se recorta por defecto a `N_TRAIN_DEFECTO = 10 000` imágenes.** El benchmark de §3.5 (Fase 4.3) midió que el subconjunto da ×3.17 de velocidad en CPU a cambio de 4.7 pp de accuracy (0.889 → 0.842 a 3 épocas). Sin él, un enjambre completo de 50 épocas en CPU cuesta 81 minutos, lo que saca a TalleCNN de una sesión de clase. ⚠️ **Nota de auditoría previa a Etapa 4**: la cifra de 50 épocas de este párrafo es histórica — el default real, ratificado al cierre de Milestone 3, es `MAX_EPOCAS_DEFECTO = 30` (ver corrección más abajo en esta sección y `config.py`). Con la pila completa de correcciones de §3.6/§3.7 (recorte de train + workers + umbral de convergencia calibrado), el peor caso proyectado a 30 épocas es ~28.6 min (EMNIST-Letters/Filtros en CPU) — ver comentario de `config.MAX_EPOCAS_DEFECTO` en `config.py` para la proyección completa por dataset. Se toman los primeros N índices: el orden del dataset es fijo y el barajado lo hace el `DataLoader` con su generador sembrado, de modo que la reproducibilidad de §2.2 se mantiene. Es sobreescribible por argumento (`preparar_loaders(..., n_train=…)`), y `benchmark.py` mide siempre con el conjunto completo.

**Épocas máximas por defecto: 30, no 50** (⚠️ corrección, auditoría previa a Etapa 4). `config.MAX_EPOCAS_DEFECTO = 30` es un único valor global para los cuatro datasets — Fashion-MNIST, MNIST, EMNIST-Letters y SVHN comparten el mismo default. No hay (todavía) un default distinto por dataset; ver también la nota de §9.1 sobre el slider de épocas máximas, donde "default según dataset" queda como decisión de diseño abierta para Etapa 5.

**El test NO se recorta nunca** (`N_TEST_DEFECTO = None`). Es una decisión firme, no un valor por calibrar. El test es el instrumento de medición del enjambre: con 10 000 imágenes, el error estándar de una accuracy de ~0.85 es de ±0.36 pp; recortándolo a 2 000 sube a ±0.8 pp, del mismo orden que las diferencias entre modelos que los cinco módulos existen para mostrar (1–3 pp). Recortarlo destruiría la comparación controlada que es la firma pedagógica de la suite, y además aumentaría los resets del contador de convergencia, porque `cond2` (§12.4) compara accuracy entre ventanas.

**Workers del DataLoader**: `config.num_workers_recomendado(dispositivo)` devuelve `min(4, os.cpu_count())` en GPU y 0 en CPU. La asimetría es física: §3.5 midió ×2.48 en GPU y ×1.09 en CPU, donde los workers compiten con el propio entrenamiento por los mismos núcleos en vez de añadir capacidad.

---

## 3. ESTRUCTURA GENERAL DE LA INTERFAZ

### 3.1 Barra global (siempre visible)

Barra horizontal en la parte superior. Persiste independientemente del módulo activo. Todo cambio aquí detiene el entrenamiento y transiciona a IDLE.

```
[Dataset ▾]  [Split train ──●──]  |  [⚄ semilla: 4721]  |  Conv(8)→Pool→Conv(16)→Pool→FC(64)→10 · Adam
```

| Control | Tipo | Valores | Notas |
|---|---|---|---|
| Dataset | Selector | Fashion-MNIST, MNIST, EMNIST-Letters, SVHN | Descarga automática al primer uso |
| Split train | Slider | 70%–90%, paso 5% | el resto es test; no hay validación separada |
| Semilla | Display + botón ⚄ | Entero visible, no editable | Controla inicialización de pesos del enjambre |
| Arquitectura | Display fijo | Notación compacta · Optimizador | Varía al cambiar dataset |

**Sin slider de ruido**: los datasets son reales o semirreales; el ruido no es un parámetro controlable de la misma forma que en TalleRNA. La variabilidad natural del dataset cumple esa función.

> ⚠️ **Corregido — D100: NO HAY DESLIZADOR DE SPLIT. Hay un texto con los
> tamaños reales.** La fila "Split train" de la tabla de arriba pide un
> deslizador de 70 % a 90 % con paso de 5 %. **Ese control se retiró**, y no por
> estar todavía inerte sino porque **afirmaba algo falso**.
>
> El reparto que mostraba **no existe en el programa**. `config.N_TRAIN_DEFECTO`
> recorta el entrenamiento a 10000 imágenes y `config.N_TEST_DEFECTO` es `None`
> porque **el conjunto de prueba no se recorta nunca** — decisión firme de §3.6.
> Con eso, el reparto real, medido sobre los conjuntos que torchvision descarga:
> **50,0 %** en Fashion-MNIST y en MNIST, **32,5 %** en EMNIST-Letters y
> **27,8 %** en SVHN. **Ninguno de los cuatro cae entre 70 y 90**: no es que el
> valor por defecto estuviera mal elegido, es que la verdad **no era
> representable** en ese control.
>
> En su lugar, la barra global muestra un texto no interactivo con los tamaños
> de los dos conjuntos cargados y el porcentaje que sale de ellos, por ejemplo
> `10000 train · 10000 test (50 %)`. Los números salen de los cargadores del
> motor, **no de constantes**: si mañana cambia el recorte, el texto cambia solo.
>
> **La fila de la tabla no se borra porque la decisión sigue abierta**: lo que no
> se ha decidido es **qué significaría mover ese reparto** —rehacer la división
> de los conjuntos, o mover el recorte de `N_TRAIN_DEFECTO`—. Las constantes del
> rango siguen en `config.py`, sin uso, esperando esa decisión.
>
> ⚠️ **La flecha de la notación de arquitectura tampoco es la de arriba.** El
> diagrama escribe `Conv(8)→Pool→…` con la flecha U+2192, y la fuente incrustada
> de Dear PyGui no la cubre: saldría como `?` en pantalla, que es **I17** otra
> vez. En pantalla se dibuja con `->` en ASCII. El punto medio (U+00B7) sí está
> confirmado y es el separador que usa el proyecto.

### 3.2 Pestañas de módulos

Cinco pestañas debajo de la barra global. Solo un módulo activo a la vez.

```
[ Kernel ]  [ Filtros ]  [ Profundidad ]  [ Pooling ]  [ Variantes ]
```

Al cambiar de pestaña con entrenamiento activo: detener entrenamiento, mantener dataset y semilla, regenerar enjambre con la configuración del nuevo módulo, transicionar a IDLE.

> ⚠️ **Corregido — I30: NO SON PESTAÑAS, son cinco botones en fila.** Dear PyGui
> 2.3.1 **no deja deshabilitar una pestaña**: ni `add_tab_bar`, ni `add_tab`, ni
> `add_tab_button` aceptan `enabled`, y aunque leer la configuración de un
> `tab_bar` devuelve esa clave con valor `True`, escribirla se rechaza con un
> error del binario. Un `tab_bar` no puede a la vez **verse deshabilitado** y
> **no hacer nada al pulsarlo**; un botón deshabilitado cumple las dos.
>
> **El aspecto en pantalla es el de una fila de pestañas.**
>
> ⚠️ **Actualizado — D122 a D124: LOS CINCO BOTONES FUNCIONAN**, y se quedaron
> como botones. Están habilitados en los cuatro estados y llaman a
> `app.cambiar_modulo`, que hace exactamente lo descrito arriba: detiene el
> entrenamiento si lo hay, conserva conjunto de datos y semilla, regenera el
> enjambre y pasa a IDLE. Si el cambio tira épocas ya entrenadas —en RUNNING,
> PAUSED o CONVERGED—, notifica `MSG_MODULO_CAMBIADO`. El resaltado del módulo
> activo y el juego de casillas de Panel 3 los mueve la interfaz cada fotograma
> desde el módulo activo del motor.
>
> ⚠️ **El resaltado del módulo activo SE VE** desde `6589574`. La incidencia
> que decía lo contrario (**I29**) está cerrada **por síntoma y no por causa**:
> cambiaron a la vez que los botones estén habilitados y el estado para el que
> se declara el tema, y no se probó uno sin el otro.

### 3.3 Cuatro paneles principales

```
┌─────────────────────────────────────────┬──────────────────────────┐
│  PANEL 1                                │  PANEL 2                 │
│  Enjambre de Grad-CAMs + Feature Maps   │  Historial de pérdida    │
│                                         │  y accuracy              │
├─────────────────────────────────────────┼──────────────────────────┤
│  PANEL 3                                │  PANEL 4                 │
│  Controles del módulo                   │  Estadísticas            │
└─────────────────────────────────────────┴──────────────────────────┘
```

- Fila superior: 65% del alto disponible
- Fila inferior: 35% del alto disponible
- Columnas: 60/40 (Panel 1 más ancho que en TalleRNA, por la naturaleza visual del contenido)
- Fondo general: `#f0f4f8` (claro — `config.COLOR_FONDO`)
- Bordes entre paneles: `#c8d0d8`, 1px (`config.COLOR_BORDE`)

**⚠️ Corrección post-implementación (auditoría previa a Etapa 4)**: el diseño original de esta sección preveía fondo oscuro `#1a1a2e` para que feature maps y Grad-CAMs resaltaran por contraste. La implementación real adoptó el tema claro de la suite (`config.py`, §0.2) y ningún color de §11 se calcula para fondo oscuro — las paletas de Kernel/Filtros/Profundidad/Pooling/Variantes son independientes del tema. Los colormaps `viridis`/`inferno` de §7 siguen siendo válidos sobre fondo claro (ambos incluyen extremos oscuros y claros por diseño).

---

## 4. MODELO DE RED NEURONAL

### 4.1 Estructura general de un modelo del enjambre

Cada modelo del enjambre es una instancia de `nn.Module` de PyTorch con la arquitectura correspondiente al dataset activo (§2.2 o §2.3), modificada según el hiperparámetro variable del módulo activo.

Todos los modelos del enjambre comparten:
- Dataset y split (mismos datos de entrenamiento y test)
- Semilla de inicialización de pesos (reproducibilidad)
- Optimizador (Adam, lr fijo según módulo)
- Épocas máximas

Solo difieren en el hiperparámetro propio del módulo activo.

### 4.2 Funciones de activación

ReLU en todas las capas ocultas de todos los módulos excepto donde el módulo en cuestión lo modifique (no hay módulo de activación en TalleCNN — esa pedagogía ya está cubierta en TalleRNA/TalleRNAmulti). La activación de la capa de salida es siempre Softmax (o equivalente vía CrossEntropyLoss de PyTorch, que lo incorpora internamente).

### 4.3 Función de pérdida

```
Clasificación: CrossEntropyLoss (PyTorch) — incluye LogSoftmax internamente
Reconstrucción AE: MSELoss — sobre la imagen normalizada reconstruida vs. original
Pérdida total con AE activo: L_total = L_clf + λ · L_rec, λ = 0.5 (fijo)
```

### 4.4 Optimizador

**Adam**, fijo en toda la aplicación. No es un parámetro variable — es el entorno experimental.

```
lr   = según módulo activo (ver §6)
β₁   = 0.9
β₂   = 0.999
ε    = 1e-8
weight_decay = 0  (sin L2 por defecto)
```

### 4.5 Inicialización de pesos

Xavier uniforme para capas Conv2d y FC, siguiendo la práctica estándar con ReLU (aproximación aceptable). Sesgos inicializados en 0. La semilla de PyTorch (`torch.manual_seed`) se fija al valor de la barra global antes de crear cualquier modelo del enjambre.

### 4.6 Autoencoder (módulo Variantes, toggle AE)

Cuando el toggle AE está activo, cada modelo añade un **decoder espejo** al encoder convolucional:

```
Encoder (compartido con clasificador):
  Conv(8)→Pool→Conv(16)→Pool  →  vector latente (16×7×7 = 784 dims para Fashion-MNIST)

Decoder (rama adicional):
  ConvTranspose2d(16,8,2,stride=2) → ReLU           [8×14×14]
  ConvTranspose2d(8,1,2,stride=2)  → Sigmoid         [1×28×28]

Clasificador (rama adicional):
  Flatten(784) → FC(64) → ReLU → FC(10) → (CrossEntropyLoss)
```

Las dos pérdidas se suman con peso λ=0.5 fijo. El decoder no interviene en la clasificación — es una tarea auxiliar que fuerza al encoder a aprender representaciones más ricas.

Para SVHN (3 canales): el decoder termina con `ConvTranspose2d(16,3,2,stride=2) → Sigmoid`.

---

## 5. ENJAMBRE

### 5.1 Tamaño del enjambre

Detectado automáticamente al arrancar la aplicación:

```python
dispositivo = 'cuda' if torch.cuda.is_available() else 'cpu'
cap_enjambre = 8 if dispositivo == 'cuda' else 4
```

El valor detectado y el dispositivo se muestran en la barra global junto a la arquitectura:

```
Conv(8)→...→10 · Adam · GPU (cap: 8)
```

El número exacto de modelos activos en cada módulo puede ser menor que `cap_enjambre` si el módulo tiene menos variantes definidas (e.g., módulo Pooling tiene siempre 3 modelos).

### 5.2 Principio de comparabilidad

Mismo que TalleRNA: para aislar el efecto del hiperparámetro variable, todos los demás parámetros son idénticos entre modelos del enjambre. La semilla de inicialización es la misma para todos los modelos (valor de la barra global), de modo que las diferencias observadas son atribuibles únicamente al hiperparámetro que varía.

### 5.3 Entrenamiento en paralelo

Los modelos del enjambre se entrenan en paralelo usando `torch.multiprocessing` o, en GPU, secuencialmente en el mismo dispositivo con gestión explícita de memoria entre modelos. La estrategia concreta se define durante la implementación tras benchmarking. Lo que la spec garantiza es que el bucle de entrenamiento avanza todos los modelos en la misma época antes de actualizar la visualización.

### 5.4 Estado inicial visible (época 0)

Al generar el enjambre en IDLE (antes de entrenar), se calculan los Grad-CAMs y feature maps iniciales de todos los modelos sobre la imagen de muestra activa del carrete. El alumno observa el estado aleatorio antes de que comience el entrenamiento.

> ⚠️ **Ampliado — D67 (§4.3.a; se decide ahí, se APLICA en §4.3.c).** "Observa
> el estado aleatorio" es justo lo que hoy **no** ocurre. `calcular_grad_cam`
> normaliza con `(cam − min)/(max − min + EPS)`, que **estira siempre a [0,1]**
> salvo rango literalmente cero, y RP04 midió que la bandera `degenerada`
> **no se disparó en ninguna celda, tampoco en época cero**. Resultado: el mapa
> de época 0 llega al alfa **a plena intensidad** y se pinta **tan vistoso como
> uno entrenado**, con una amplitud bruta **cien veces menor** — el alumno ve
> estructura donde solo hay ruido reescalado.
>
> **Decisión: marcado visual CATEGÓRICO en época cero** — **tabla de color
> distinta**, disparada **estructuralmente por `epoca == 0`**, sin umbral ni
> constante calibrada. Es la razón por la que D65 pasa la LUT por parámetro.
>
> Descartadas: **no pintar hasta la primera época** (tira el "antes" que D22 y
> D54 colocaron a propósito); **atenuar por amplitud bruta** (respuesta correcta
> a largo plazo, pero **no hay datos para calibrarla** —solo Fashion-MNIST y un
> caso de SVHN con `cam_max_bruto = 0.0`— y confundiría a un modelo *entrenado
> pero flojo* con uno sin entrenar); **plena intensidad con rótulo de texto**
> (la imagen grita y el texto susurra).
>
> **Deja abierto**: el caso general *"esta celda no tiene lectura que valga"*
> **no queda resuelto**, solo la época cero. Un modelo **divergente en la época
> cinco** puede tener amplitud igual de pobre y este criterio no lo atrapa.

---

## 6. MÓDULOS

Cada módulo define un enjambre de modelos que difieren en exactamente un hiperparámetro. Todos los demás parámetros están fijos en los valores de la arquitectura base global.

### 6.1 Módulo — Kernel

| Parámetro | Valor |
|---|---|
| Variable | Tamaño del kernel en ambas capas Conv |
| Opciones | 1×1, 3×3, 5×5, 5×7 |
| Modelos | 4 (hasta 4: las casillas de §9.2 seleccionan, con un mínimo de 2) |
| lr fijo | 1e-3 |
| Padding | Automático para mantener dimensiones espaciales: p = (k−1)/2 para kernels cuadrados; p=(2,3) para 5×7 |

Fenómenos observables: campo receptivo creciente con kernel grande (el modelo "ve" más contexto), pérdida de precisión espacial en kernels grandes, costo computacional.

El kernel 5×7 es asimétrico (ancho × alto en convención PyTorch: height×width = 5×7). Pedagógicamente ilustra que los kernels no necesitan ser cuadrados.

El kernel 1×1 **no mira píxeles vecinos**: es el dato crudo mezclado por canal, y la información espacial solo entra por el pooling y la cabeza FC. Su padding es (0, 0) —p = (k−1)/2 da cero— y, con stride 1, la salida conserva igualmente el tamaño. Subajusta, mientras que los kernels grandes memorizan, así que el módulo enseña el equilibrio entre sesgo y varianza en una sola pantalla.

> ✅ **CUMPLIDO en `d5317b3` (D136, D164)**: los cuatro modelos son los que el
> programa construye hoy, y la tabla de arriba ya los recoge. La evidencia que
> decidió cuáles entran —y que descarta 7×7 y 9×9— está en D136 de
> `PROGRESO.md`: tres semillas y quince épocas de
> `experimentos/medir_kernels.py`.

### 6.2 Módulo — Filtros

| Parámetro | Valor |
|---|---|
| Variable | Número de filtros en ambas capas Conv, proporcionales |
| Opciones | ×0.5 → (4, 8), ×1 → (8, 16) base, ×2 → (16, 32), ×4 → (32, 64) |
| Modelos | 4 (CPU) / 4 (GPU, suficiente para el rango) |
| lr fijo | 1e-3 |

La relación entre las dos capas Conv se mantiene siempre 1:2 (capa1:capa2). El alumno ve el efecto de la capacidad total sin mezclar la variable de la proporción entre capas.

Fenómenos observables: underfitting con muy pocos filtros (4/8 en espiral), sobreajuste con muchos y dataset pequeño, galería de feature maps más rica con más filtros.

### 6.3 Módulo — Profundidad

Arquitecturas predefinidas con nombre, análogas a T0–T7 de TalleRNA. Checkboxes en Panel 3.

| ID | Notación | Bloques Conv | Capa FC oculta | Parámetros approx. (Fashion-MNIST) |
|---|---|---|---|---|
| A0 | Conv(8)→FC(10) | 1 (sin pool) | ninguna | ~6K |
| A1 | Conv(8)→Pool→FC(10) | 1 | ninguna | ~1.6K |
| A2 | Conv(8)→Pool→Conv(16)→Pool→FC(10) | 2 | ninguna | ~13K |
| A3 | Conv(8)→Pool→Conv(16)→Pool→FC(64)→FC(10) | 2 | 64 (base) | ~63K |
| A4 | Conv(8)→Pool→Conv(16)→Pool→Conv(32)→FC(10) | 3 | ninguna | ~50K |
| A5 | Conv(8)→Pool→Conv(16)→Pool→Conv(32)→FC(64)→FC(10) | 3 | 64 | ~110K |

Modelos activos: hasta 4 (CPU) / hasta 6 (GPU). Checkboxes con protección: mínimo 2 activos.

lr fijo: 1e-3.

Fenómenos observables: A0/A1 no pueden aprender features jerárquicas, A3 es el compromiso capacidad/velocidad, A5 sobreajusta en Fashion-MNIST sin regularización.

### 6.4 Módulo — Pooling

| Parámetro | Valor |
|---|---|
| Variable | Estrategia de reducción espacial |
| Opciones | Max Pooling 2×2, Average Pooling 2×2, None (stride=2 en Conv) |
| Modelos | 3 (siempre) |
| lr fijo | 1e-3 |

Con "None": las capas Conv tienen stride=2 en lugar de stride=1, manteniendo la reducción espacial equivalente. Las dimensiones de FC son idénticas en los tres casos.

Fenómenos observables: Max Pooling preserva features de alta activación (bordes), Average Pooling suaviza, None con stride=2 aprende la reducción (más parámetros, pero mayor flexibilidad).

### 6.5 Módulo — Variantes

Este módulo abandona deliberadamente el principio de una sola variable para estudiar las **interacciones entre técnicas de regularización**. Es un diseño factorial 2³ completo: cada combinación de los tres toggles representa un tratamiento experimental. A diferencia de los módulos Kernel, Filtros, Profundidad y Pooling — donde el experimento controlado aísla un efecto — aquí el objeto de estudio son las interacciones: si BN y DataAug juntos producen un efecto mayor, menor o distinto que cada uno por separado. Esta distinción debe comunicarse al alumno antes de usar el módulo.

| Toggle | Descripción |
|---|---|
| AE | Añade decoder espejo para reconstrucción multitarea (§4.6) |
| BN | Batch Normalization después de cada Conv, antes de ReLU |
| DataAug | Rotación ±15° + traslación ≤10% en DataLoader de train (§2.5) |

Los tres toggles son independientes. Con los tres activos el enjambre tiene hasta 2³ = 8 combinaciones:

| Modelo | AE | BN | DataAug | Etiqueta |
|---|---|---|---|---|
| V0 | ✗ | ✗ | ✗ | base |
| V1 | ✓ | ✗ | ✗ | AE |
| V2 | ✗ | ✓ | ✗ | BN |
| V3 | ✗ | ✗ | ✓ | Aug |
| V4 | ✓ | ✓ | ✗ | AE+BN |
| V5 | ✓ | ✗ | ✓ | AE+Aug |
| V6 | ✗ | ✓ | ✓ | BN+Aug |
| V7 | ✓ | ✓ | ✓ | AE+BN+Aug |

En CPU (cap=4) se entrenan por defecto V0, V1, V2, V3 (base + cada toggle individual de forma aislada). En GPU (cap=8) se entrenan todos. Justificación: en CPU el objetivo pedagógico es observar el efecto de cada técnica por separado; las combinaciones (V4–V7) requieren GPU donde la capacidad lo permite. V7 (combinación total) es particularmente útil en GPU como punto de referencia del "máximo de regularización disponible".

lr fijo: 1e-3.

Fenómenos observables: impacto de BN en estabilidad y velocidad de convergencia, efecto de DataAug en la brecha train/test, el AE como regularizador implícito por su tarea de reconstrucción.

**Visualización adicional cuando AE está activo**: el Panel 1 muestra una pestaña "Espacio Latente" con imagen original + imagen reconstruida por el decoder para el modelo seleccionado. Ver §7.3.

---

## 7. PANEL 1 — ENJAMBRE DE GRAD-CAMs Y FEATURE MAPS

### 7.1 Descripción general

Panel 1 es el núcleo visual de TalleCNN. Se organiza en dos niveles verticales y una franja inferior fija.

```
┌──────────────────────────────────────────────────────────────┐
│  NIVEL SUPERIOR — Enjambre de Grad-CAMs (una celda por modelo)│
│  [Grad-CAM M0]  [Grad-CAM M1]  [Grad-CAM M2]  [Grad-CAM M3] │
├──────────────────────────────────────────────────────────────┤
│  NIVEL INFERIOR — Galería del modelo seleccionado            │
│  Feature maps Conv1 ·  Feature maps Conv2 · [Latente si AE] │
├──────────────────────────────────────────────────────────────┤
│  SLIDER TEMPORAL  ←────────●────────────────→  época: 12/30  │
├──────────────────────────────────────────────────────────────┤
│  CARRETE DE CLASES (franja fija)                             │
│  [img cl.0] [img cl.1] [img cl.2] ... [img cl.N-1]           │
└──────────────────────────────────────────────────────────────┘
```

### 7.2 Nivel superior — Enjambre de Grad-CAMs

Una celda por modelo activo del enjambre, dispuestas en fila horizontal. Cada celda contiene:

- **Imagen de muestra** (la seleccionada en el carrete), escalada a tamaño de celda.
- **Mapa Grad-CAM superpuesto**: heatmap semitransparente calculado sobre la última capa Conv del **encoder** del modelo, para la clase predicha por ese modelo. Colormap: `inferno` (oscuro=baja activación, amarillo=alta activación). En modelos con AE activo, la "última capa Conv" es la última del encoder (inmediatamente antes del espacio latente), no la última capa transpuesta del decoder — el gradiente de CrossEntropyLoss solo fluye por la rama de clasificación, no por la rama de reconstrucción.

> ⚠️ **Corregido — D35 (auditoría posterior al cierre de §4.1.a).** "Para
> la clase predicha por ese modelo" (argmax por modelo) queda descartado.
> La clase objetivo del Grad-CAM es la **etiqueta verdadera de la imagen
> del carrete**, la misma para todos los modelos del enjambre. Razón: en
> época 0 los pesos son aleatorios y cada modelo predice una clase
> distinta, de modo que las celdas responderían preguntas diferentes
> sobre la misma imagen — justo donde la comparación controlada tiene que
> ser exacta.
>
> **Contrato para los consumidores (§4.1.b, §4.2, §4.3)**: la clase
> objetivo se lee de `motor.etiquetas_carrete[motor.imagen_activa_idx]`,
> nunca de `imagen_activa_idx` directamente ni del argmax del modelo. Hoy
> `etiquetas_carrete = list(range(n_clases))` (`app.py:91`) hace que ambos
> coincidan, pero esa identidad es un accidente del carrete actual (una
> imagen por clase, en orden de clase) y §4.6 puede romperla.
>
> Esto **NO** afecta al bullet siguiente: la predicción del modelo
> (`clase_predicha`, `prob`, ambas devueltas por `ResultadoGradCAM`) se
> sigue mostrando en la celda. Son dos cosas distintas — la clase que el
> mapa explica y la clase que el modelo cree — y conviven.

> ⚠️ **Ampliado — D39 (§4.1.b, inspección visual a PNG).** El bullet dice
> "semitransparente" sin fijar cuánto. El valor es **`alpha = 0.85 · cam`**,
> modulado por la intensidad del propio mapa, **no** una constante. Sustituye
> al `alpha≈0.5` constante que proponía `TalleCNN_Plan.md` (bullet
> "Superposición Grad-CAM", anotado allí con la misma decisión). Dos razones
> medidas, no estéticas: a tamaño de celda real (≈112 px) un alfa constante
> oscurece la prenda y **aplana las diferencias entre celdas**, que es lo que
> el enjambre existe para mostrar; y ante un CAM degenerado —todo cero, caso
> real observado en SVHN época 0— un alfa constante pinta un **velo uniforme
> donde no hay nada**, mientras que `0.85 · 0 = 0` deja ver la imagen limpia.
> `0.85` es un punto de partida didáctico, **no un óptimo medido**: se eligió
> sobre cuatro variantes en una corrida y el barrido fino queda abierto.
> Evidencia y criterio: `PROGRESO.md`, entrada "§4.1.b — inspección visual de
> heatmaps a PNG (D39–D40)".

> ⚠️ **Implementado — D64 y D65 (§4.3.a, la primera celda pintada).** La
> composición de una celda vive en **`visual.componer_celda(imagen, cam, lut,
> alfa_max)`**, función pura de solo numpy — `visual.py` no importa `torch` ni
> `dearpygui`. Contrato: `imagen` es float32 **ya desnormalizada y ya recortada
> a [0,1]**, de forma `(H,W)` (se replica a tres canales) o `(H,W,3)`; `cam` es
> float32 `(H,W)` en [0,1], tal cual lo entrega `gradcam.ResultadoGradCAM`;
> `lut` es la tabla `(256,4)`; devuelve **RGBA float32 aplanado** de longitud
> `H·W·4` con el **canal alfa a 1.0 en todos los píxeles**. Por píxel:
>
> ```
> alfa   = alfa_max · cam
> salida = imagen · (1 − alfa) + color_cam · alfa
> ```
>
> El techo del alfa es **`config.ALFA_CAM_MAX = 0.85`**, no un literal: D39 lo
> califica de punto de partida didáctico y no de óptimo, así que tiene que ser
> localizable. Guarda dura: si `imagen.shape[:2] != cam.shape` lanza
> `RuntimeError` con **ambas formas** — un `cam` de otro tamaño compondría una
> imagen plausible con el mapa mal alineado, sin error visible.
>
> **D65 — la LUT se pasa POR PARÁMETRO**, la función no fija `"inferno"` por
> dentro: D67 usará otra tabla para la época cero y esta función no debe
> cambiar por ello.
>
> **⚠️ Los dos alfas homónimos.** La LUT trae su **cuarto canal fijo a 1.0**
> (`_construir_lut`, `lut[:, 3] = 1.0`), y **ése no es el alfa de
> composición**: dice "este color es opaco", no "cuánto pesa el mapa aquí".
> `componer_celda` lo **descarta** (`reshape(H,W,4)[:, :, :3]`); usarlo daría
> un mapa opaco tapando la imagen — el fallo que D39 existe para evitar.
>
> **D64 — resolución nativa.** Se compone a **28×28** (Fashion-MNIST) y el
> escalado a los ≈112 px lo hace el widget de Dear PyGui, no la composición:
> un remuestreo dentro de este camino haría imposible atribuir un fallo a la
> composición o al escalado.

> ⚠️ **D66 — ANDAMIO, YA RETIRADO. Vivió en §4.3.a y murió en §4.3.b, commit
> `f5f7f49`.** Con él se cerraron **RP05** —el enjambre volvió a arrancar
> alineado— e **I16** —la verificación que no discriminaba era suya—. No se
> borra esta nota: el registro de que existió, de qué hacía y de por qué se
> aceptó su coste es parte del relato, y sin él la retirada no se entiende. Lo
> que sigue está en **PASADO**.
>
> La celda la montaban `app._andamio_celda_43a()` + `ui.montar_celda_43a()`:
> entrenaban **una época del modelo `id=0` de forma síncrona** justo después de
> `app.arrancar()` —con la ventana ya visible y la interfaz congelada, avisada
> por consola—, llamaban a `visualizador.calcular_paquete` **en el hilo
> principal**, y subían **una textura ESTÁTICA** que **no se refrescaba nunca**.
> Nada de eso era el camino de producción: el camino de producción es
> `solicitar_visual` → hilo visual → `procesar_paquetes` (§13.5), que §4.3.a
> **no tocó**. Su coste quedó registrado en `PROGRESO.md` como **RP05**
> (desincronizaba el enjambre: el modelo 0 quedaba una época por delante toda
> la sesión).
>
> **Entre `f5f7f49` y `dbe4e48`, Panel 1 estuvo VACÍO**, y ésa fue la conducta
> correcta durante ese tramo. La única evidencia de que el canal visual seguía
> vivo era la instrumentación de consola de D61(2), que **por eso no se retiró**
> junto con el andamio.
>
> ⚠️ **Ese tramo TERMINÓ.** `dbe4e48` puso la rejilla en pantalla y `b429ca4`
> retiró la instrumentación de D61(2), que ya no hacía falta porque el panel
> dibuja lo mismo. **Panel 1 pinta hoy el enjambre**: una celda por modelo, el
> fondo del carrete, el Grad-CAM encima, el borde del color del modelo y la
> selección por clic. El aviso de **celdas fallidas** sí sigue en consola, y es
> permanente hasta que la pantalla lo muestre.
>
> ⚠️ **Corregido — §4.3.c**: ya lo muestra. La **barra de estado** (`1360ad0`)
> deja su mitad derecha **sin pintar** mientras no ha llegado nada y la pinta
> **magenta** si el mapa falló, y el rótulo dice `esperando` frente a
> `sin mapa`. El aviso de consola sigue existiendo, pero ya no es la única vía.

> ⚠️ **Implementado — D68 (§4.3.b): EL PRESUPUESTO VERTICAL DE PANEL 1.** El
> bullet de arriba no dice cuánto alto le toca al enjambre dentro del panel, y
> §7.3, §7.4 y §7.5 reclaman el mismo espacio. Lo fija
> `config.FRACCION_FRANJA_ENJAMBRE`, una **fracción declarada y provisional**
> del alto del panel que `ui._medir_franja` aplica sobre el alto real medido
> con `get_item_rect_size`; el resto queda para la galería (§7.3), el carrete
> (§7.4) y el deslizador (§7.5).
>
> **Consecuencia observada, y conviene no olvidarla**: con **pocas celdas,
> ensanchar la ventana NO agranda las celdas — solo las recentra**. El lado es
> el menor de los tres términos de D70, y con tres o cuatro modelos el que
> manda es el **alto de la franja**, no el ancho. Dicho de otro modo: el tamaño
> de celda de los módulos de pocos modelos lo decide esta constante, y es
> precisamente la que **no se ha validado con ninguna medición** — a diferencia
> de `config.MARGEN_INTERIOR_PANEL`, que sí.

> ⚠️ **Implementado — D69, D70, D71 y D72 (§4.3.b, la rejilla del enjambre).**
> El bullet de arriba dice "dispuestas en fila horizontal" sin fijar cómo se
> reparte el espacio ni qué pasa cuando no cabe. Esto lo fija.
>
> **D69 — FILA ÚNICA SIEMPRE**, sin excepción por módulo, con 3 a 8 celdas
> según el módulo y el cap de hardware. El motivo es un umbral aritmético: en
> una fila el lado lo limita el ANCHO, y partir en dos filas **no libera
> ancho**, solo lo duplica, mientras el alto y la banda de rótulo se pagan dos
> veces. Dos filas solo compensarían con una franja de más de ~240 px, más de
> la mitad del alto útil de Panel 1.
>
> **D70 — EL LADO DE CELDA** lo calcula `visual.calcular_rejilla`, función pura
> de aritmética de enteros, como el **menor** de tres términos: lo que permite
> el ancho una vez descontadas las separaciones, lo que permite el alto una vez
> descontada la banda de rótulo, y el techo `config.LADO_CELDA_MAX`. Las celdas
> quedan **centradas** en los dos ejes. El término del alto **no es
> decorativo**: Panel 1 se construye con `no_scrollbar=True`, así que una fila
> que no cupiese se recortaría **en silencio**, sin error ni barra.
>
> La banda de `config.ALTO_ROTULO_CELDA` se descuenta **aunque §4.3.b no
> dibuje ningún rótulo** — llegan en §4.3.c, y sin reservarla las celdas
> encogerían entonces, dejando al tamaño equivocado todo juicio visual hecho
> antes.
>
> **D71 — UNA SOLA LISTA DE DIBUJO**, y la geometría **compartida entre el
> dibujo y el clic**: `visual.celda_en_punto` recorre los **mismos**
> rectángulos que devolvió `calcular_rejilla`, no recalcula nada. Un error de
> colocación no puede esconderse detrás de un dibujo correcto porque no son dos
> datos que puedan discrepar, son el mismo. La alternativa —una lista de dibujo
> por celda— daba las zonas de clic gratis pero delegaba la colocación a Dear
> PyGui y la volvía inverificable sin abrir ventana.
>
> **D72 — EL CAMINO DE LA IMAGEN DEL CARRETE A LA TEXTURA** pasa por
> `datos.tensor_a_fondo(tensor, mu, sigma)`, que deshace la normalización
> llamando a `datos.desnormalizar`, **recorta a [0,1]** y devuelve float32
> contiguo con la forma que espera `visual.componer_celda` — (H,W) para un
> canal, (H,W,3) para tres. El recorte se hace **ahí y no en `desnormalizar`**,
> que deliberadamente no recorta para que un mu/sigma equivocado se note.
> Guarda dura de canales: cualquier recuento que no sea 1 ni 3 lanza
> `RuntimeError`, porque `componer_celda` compara **solo el plano espacial** y
> un (H,W,4) pasaría su guarda para componerse sin error.

> ⚠️ **Implementado — D74 (§4.3.b): TRES ESTADOS POR CELDA.** El bullet de
> arriba describe la celda pintada, pero una celda puede no tener nada que
> pintar por dos razones distintas, y confundirlas engaña.
> `visual.rgba_celda(fondo, cam, lut, alfa_max, calculado)` las separa:
>
> 1. **`calculado` es False** — todavía no ha llegado ningún paquete visual
>    para esa celda en esta vida del enjambre: **negro opaco**. Dura décimas de
>    segundo, porque la cadencia de D54 publica ya en el primer frame.
> 2. **`calculado` es True y `cam` es None** — la celda **falló** (D42): la
>    imagen **limpia**. Se compone con un mapa de ceros en vez de saltarse la
>    composición, para dejar un solo camino de código; V3 de
>    `experimentos/verificar_43a.py` demuestra que eso da la imagen exacta bit
>    a bit. Un hueco negro aquí se leería como **avería permanente**, que es
>    distinto de "aún no" — y el estado 1 ya usa el negro para decir eso.
> 3. **`calculado` es True y hay `cam`** — la composición normal, con el alfa
>    modulado de D39.
>
> ⚠️ **Distinguir (1) de (2) exige un campo booleano en el diccionario de cada
> modelo**: la época del mapa no sirve, porque su valor inicial es 0 y una celda
> fallida en la época 0 sería indistinguible de una que aún no ha recibido nada.
>
> **Ese campo YA EXISTE: `grad_cam_recibido`**, añadido en `8b3e928` y
> declarado en la **§14** de este documento. Nace en `False` en
> `enjambre._crear_modelo`, y `app.procesar_paquetes` lo pone en `True` al
> aplicar un paquete — **también en la celda fallida**, porque que el paquete
> llegara es un hecho aunque el mapa no se pudiera calcular. Es el argumento
> `calculado` de `visual.rgba_celda`.

> ⚠️ **Implementado — D73, D75, D76 y D82: LAS DOS CLAVES, que no son la
> misma.** Esta nota existe sobre todo para impedir una confusión concreta. El
> programa tiene **DOS claves distintas**, con propósitos distintos, y coinciden
> **solo en el token**. El aviso está también en el cuerpo de
> `app.sincronizar_peticion_visual`.
>
> | | **Clave de REPINTADO** (D73, ampliada por D82) | **Clave de PETICIÓN** (D75, D76) |
> |---|---|---|
> | Dónde vive | `ui._clave_celda` | `visualizador.ClaveVisual` |
> | Qué decide | **CUÁNDO SE REPINTA UNA CELDA** (textura **y** rótulo) | **QUÉ SE LE PIDE AL HILO VISUAL** |
> | Campo 1 | token de vigencia visual | token de vigencia visual |
> | Campo 2 | época **DEL MAPA DE ESE MODELO** (`grad_cam_epoca`) | época **DEL ENJAMBRE** (`estados.app.epoca`) |
> | Campo 3 | índice de la imagen activa del carrete | `modelo_seleccionado` |
> | Campo 4 | `grad_cam_recibido` — ¿ha llegado algo? | — |
> | Campo 5 | `grad_cam_actual is None` — ¿el mapa es nulo? | — |
>
> Las dos épocas **pueden diferir**: la del enjambre va por delante de la del
> mapa aplicado a una celda concreta siempre que el cálculo llegue tarde, que
> es el caso normal en CPU.
>
> ⚠️ **YA NO TIENEN EL MISMO NÚMERO DE CAMPOS, y eso ayuda.** Hasta §4.3.c las
> dos tenían tres, y este bloque avisaba de que la coincidencia no era simetría.
> Desde **D82** la de repintado tiene **cinco** y la de petición sigue con
> **tres**: la asimetría desambigua mejor de lo que lo hacía el aviso, porque un
> recuento de campos ya basta para saber cuál se está mirando.
>
> ⚠️ **EL AVISO DE ESTE BLOQUE FALLÓ POR EL LADO QUE NO VIGILABA.** Advertía que
> confundir las dos claves lleva a **añadirle campos a la que no era**. Lo que
> ocurrió fue **el reverso**: no se le añadió nada a la equivocada, **faltaba un
> campo en la correcta** — `grad_cam_recibido` no estaba en la de repintado, y
> por eso el mapa de la época cero no se pintaba nunca (**I24**, en
> `PROGRESO.md`). El aviso estaba bien orientado y vigilaba una dirección; el
> fallo entró por la contraria. Es la misma forma que **I20** —una clave
> ampliada en un extremo y no en el otro— y que **A6** —dos trozos correctos por
> separado que tenían que coincidir—: un aviso que vigila un sentido deja el
> otro sin vigilar, y quien lo lee siente que el tema está cubierto.
>
> **D73 — EL REFRESCO SE SINCRONIZA UNA VEZ POR FRAME**, desde `ui.py`, con la
> clave de repintado. La **época sola no basta**: tras *Reiniciar* los modelos
> vuelven a la época 0 y la clave no cambiaría, así que la rejilla seguiría
> mostrando los mapas del enjambre anterior — eso lo cubre el **token**. Y el
> **índice del carrete** cubre el cambio de imagen activa, que no mueve ni el
> token ni la época y sin embargo cambia por completo lo que hay que pintar. La
> alternativa descartada era que `app.py` avisara a la interfaz por un callback:
> es el patrón que **D44** desmontó, para que la dirección fuese
> `ui → app → estados` y nunca al revés.
>
> **D82 — LOS DOS CAMPOS QUE FALTABAN, y por qué son dos y no uno.** Los estados
> de una celda son **tres** —no ha llegado nada, llegó y falló, llegó bien— y el
> mapa es nulo en los **dos primeros**, así que un solo booleano no los separa.
> El cuarto campo cierra **I24**; el quinto cierra el caso de **dos paquetes en
> la misma época**, que existe por D75 —un clic en otra celda mueve la clave de
> petición y el hilo visual recalcula con el mismo token, la misma época y la
> misma imagen—, donde una celda que falló en el primero y no en el segundo se
> quedaría con lo primero que le llegó. Con **una sola clave** para la textura y
> el rótulo, los dos **no pueden repintarse en fotogramas distintos**.
>
> ⚠️ **Suposición, y no propiedad estructural**: la quíntuple no vería dos
> paquetes de la misma época con mapas **distintos**. Hoy no puede ocurrir
> porque el cálculo es determinista con el mismo snapshot y la misma imagen,
> pero eso es propiedad **del cálculo**, no de la clave, y deja de valer sin
> aviso el día que entre aleatoriedad en el camino visual.
>
> **D75 — EL MODELO SELECCIONADO ENTRA EN LA CLAVE DE PETICIÓN.** El tercer
> campo **no se puede inferir de los otros dos**: un cambio de selección **no
> mueve el token** —el enjambre es el mismo— y **no mueve la época** —el
> entrenamiento no ha avanzado—, así que sin él no existe **señal alguna** de
> que haya que recalcular. Sin este campo, al hacer clic el borde grueso se
> movería pero el canal visual no se enteraría, y **en reposo** los feature maps
> de §7.3 podrían quedarse en el modelo anterior **indefinidamente**: celda
> marcada de un modelo y galería de otro.
>
> **D76 — LA CLAVE VIAJA POR LAS COLAS**, como **tipo con nombre**
> (`visualizador.ClaveVisual`), donde antes viajaba solo el token. El **hilo
> visual la transporta sin interpretarla** —no compara sus campos, no los ordena
> y no decide nada con ellos—, que es exactamente lo que **D47(d)** ya decía del
> token, y `app.procesar_paquetes` **compara la clave que volvió** en vez de
> reconstruirla. Vive en `visualizador.py` y no en `app.py` porque **los dos
> lados tienen que verla**, y la dirección de dependencia es `app → visualizador`
> y nunca al revés (D41). Es tipo con nombre y no tupla desnuda porque una tupla
> que cruza un hilo **no documenta qué lleva ni en qué orden**; el fallo que D76
> existe para no repetir está en `PROGRESO.md` como **I20**.

- **Etiqueta del modelo** debajo de la celda: nombre del hiperparámetro (e.g., "kernel 5×5", "filtros ×2", "V0: base").
- **Predicción actual**: clase predicha + probabilidad (e.g., "Zapatilla 94.2%"), actualizada cada época.
- **Borde de color** alrededor de la celda: color propio del modelo en el esquema del módulo (§11). Grosor 3px. Si el modelo está seleccionado: grosor 5px. Si divergente o no-convergido: borde rojo `#E24B4A`.

> ⚠️ **Corregido — §4.3.c (`1360ad0`): el borde NO cambia a rojo.** El borde es
> **siempre** el color de identidad del modelo, y lo único que lo altera es la
> selección, que sube el grosor de 3 a 5. Quien dice el estado es la **barra de
> estado** descrita abajo, que además **separa** dos casos que el borde rojo
> juntaba: divergente en rojo `#E24B4A` y no convergido en ámbar `#FFB300`.
>
> El motivo es **D85**: un mismo color en dos papeles enseña algo falso. Si el
> borde pudiera ser rojo por estado, el rojo dejaría de significar identidad sin
> dejar de usarse para identidad en otras celdas.

> ⚠️ **§4.3.c — lo construido difiere de estos tres bullets.** El rótulo bajo
> cada celda tiene **dos líneas**: arriba el nombre de la clase predicha,
> completo y **sin truncar** (RP06); abajo la probabilidad y la época en la
> forma `100% ép.30`.
>
> La **etiqueta del modelo se cayó de la celda**: tres líneas de texto ocupan 39
> píxeles y la banda son 34 (**D80**). El color del modelo sigue en el borde, y
> la correspondencia entre color e hiperparámetro vive en la leyenda de §11.
>
> La **probabilidad va sin decimal**, no con uno: `94.2% ép.1000` mide 98
> píxeles sobre una celda de 86 en el módulo de ocho modelos (**D80**). El
> redondeo es medio hacia arriba y explícito (**D81**).
>
> Dos casos que el texto base no contemplaba: la celda que **aún no ha recibido
> ningún paquete** dice `esperando`, y la que recibió uno con el **mapa
> fallido** dice `sin mapa` con su época; las dos en gris atenuado, porque no
> son datos sino ausencias. Y una celda fallida **no puede rotular su
> predicción**: cuando el mapa falla no hay un `ResultadoGradCAM` a medias, el
> campo queda entero a `None`, así que no existen ni la clase ni la
> probabilidad que rotular.
>
> ⚠️ **Implementado — §4.3.c: LA BARRA DE ESTADO POR CELDA** (`66139e3`
> geometría, `79c4ada` colores, `1360ad0` dibujo).
>
> Una barra de **6 píxeles** de alto, **superpuesta** al pie de la imagen de la
> celda —dentro de su rectángulo, no debajo—, partida en **dos mitades** con un
> hueco de **2 píxeles** sin pintar entre ellas. Cuando el ancho pintable es
> impar, el píxel que sobra va a la mitad derecha.
>
> - **Mitad izquierda — el estado del MODELO.** Siempre pintada:
>   `activo` gris `#A3AEB9`, `convergido` verde `#1D9E75`, `no_convergido`
>   ámbar `#FFB300`, `divergente` rojo `#E24B4A`. Un estado que no sea uno de
>   los cuatro **lanza `RuntimeError`**, y no se pinta de un color por defecto.
> - **Mitad derecha — el estado de la CELDA.** Si no ha llegado ningún paquete
>   **no se pinta nada**; si llegó y el mapa es nulo, magenta `#D81B8C`; si
>   llegó con mapa, el mismo gris neutro.
>
> La regla es **callar por defecto**: lo normal va en gris, así que cualquier
> otro color significa que pasó algo. El magenta está **fuera del semáforo** a
> propósito: verde, ámbar y rojo hablan del entrenamiento, el magenta habla del
> programa.
>
> ⚠️ **RIESGO PEDAGÓGICO ACEPTADO: la barra tapa el mapa.** Al superponerse,
> oculta las filas de abajo de la imagen —una o dos de las 28 de origen, con
> celdas de 86 px—. La celda del enjambre es la **única vista del mapa de
> activación en todo el programa**: §7.3 es la galería de mapas de
> características, no un Grad-CAM ampliado, así que lo que la barra tapa no se
> puede mirar en ningún otro sitio. Se aceptó a cambio de que la barra no
> reservara banda propia, que habría encogido el lado de celda solo en los
> módulos de tres y cuatro modelos (**D83**).
>
> Del borde de color del modelo, de grosor 3, **asoman 2 píxeles** por debajo de
> la barra, así que la identidad se sigue leyendo. Medido sobre los píxeles de
> una captura.

**Cálculo asíncrono**: el Grad-CAM de cada modelo se calcula en un hilo separado cada época. El entrenamiento no espera al cálculo visual. Los mapas se actualizan en la UI cuando el cálculo termina, lo que puede ser 1–2 épocas después en CPU. La etiqueta de época muestra cuándo fue el último Grad-CAM calculado.

**Grad-CAM** (implementación):

> ⚠️ **Corregido — D21 (auditoría previa a Etapa 4).** La versión original
> calculaba los gradientes con `.backward()` completo vía
> `register_full_backward_hook`. Eso escribe en `.grad` de todos los
> parámetros de la red — inaceptable para un cálculo que corre en el hilo
> visual sobre una red que puede estar entrenándose en paralelo en el hilo
> de entrenamiento (ver §13.4, D19/D20). Se usa `torch.autograd.grad`
> dirigido, que devuelve el gradiente respecto a las activaciones sin
> tocar `.grad` de ningún parámetro — elimina ese modo de fallo por
> construcción, no por disciplina. El `register_forward_hook` para
> capturar activaciones se mantiene sin cambios.

```python
# Para la última capa Conv del encoder del modelo, dado input x y clase c:
activaciones = hook en forward de última Conv (register_forward_hook)
logit_c      = logits[:, c]
gradientes   = torch.autograd.grad(logit_c, activaciones)[0]  # no .backward()
pesos_canal  = gradientes.mean(dim=[2,3])               # GAP sobre H×W
cam          = (pesos_canal * activaciones).sum(dim=1)  # suma ponderada
cam          = F.relu(cam)
cam          = F.interpolate(cam, tamaño_entrada)       # upsampling bilinear
cam          = (cam − cam.min()) / (cam.max() + 1e-8)  # normalización [0,1]
```

> ⚠️ **Corregido — D33 (§4.1.a, auditoría previa a Etapa 4).** La
> pseudocódigo de arriba tiene cuatro errores, verificados e
> implementados en `gradcam.py` (comentario in situ señalándolos, con
> arnés de verificación en `experimentos/verificar_gradcam.py`):
>
> 1. `cam = (pesos_canal * activaciones).sum(dim=1)` revienta por
>    broadcasting: `pesos_canal` es `[B,K]` y `activaciones` es
>    `[B,K,H,W]`, formas incompatibles. Correcto:
>    `pesos_canal[:, :, None, None] * activaciones`, con
>    `.sum(dim=1, keepdim=True)` para conservar la entrada 4D que exige
>    `F.interpolate`.
> 2. `F.interpolate(cam, tamaño_entrada)` sin `mode` usa el default
>    `"nearest"`, no bilinear como dice la prosa ("upsampling bilinear").
>    Correcto: `mode="bilinear", align_corners=False`. Además
>    `tamaño_entrada` nunca debe ser una constante (28 o 32): sale de
>    `imagen.shape[-2:]`, porque depende del dataset activo.
> 3. `(cam − cam.min()) / (cam.max() + 1e-8)` omite restar el mínimo en
>    el denominador. Correcto:
>    `(cam − cam.min()) / (cam.max() − cam.min() + EPS_NORM)`.
> 4. `logit_c = logits[:, c]` es un tensor `[B]`; `torch.autograd.grad`
>    exige un escalar. Correcto: `logits[0, c]` — el contrato de
>    `calcular_grad_cam` es una imagen (batch=1) por llamada.

**Interacción**: click en cualquier celda del enjambre → ese modelo pasa a ser el modelo seleccionado → el nivel inferior muestra su galería de feature maps.

**Tooltip de normalización**: cada heatmap se normaliza independientemente a [0,1]. Un tooltip sobre cualquier celda advierte: "El Grad-CAM de cada modelo está normalizado de forma independiente. Los colores indican la distribución relativa de atención dentro de ese modelo, no la magnitud absoluta de sus gradientes. No se puede comparar la intensidad entre modelos."

### 7.3 Nivel inferior — Galería del modelo seleccionado

Muestra los feature maps de todas las capas Conv del modelo seleccionado, organizados por capa.

> ⚠️ **Corregido — D26 (auditoría previa a Etapa 4).** La versión original
> fijaba exactamente dos sub-paneles, "Conv1" y "Conv2". `TalleCNN.encoder`
> es un `nn.Sequential` anónimo cuya composición varía con `usar_bn` y
> `pool_despues` (de 2 a 11 módulos según la variante), y el número de
> bloques Conv va de **1** (A0/A1 del módulo Profundidad) a **3** (A4/A5),
> no siempre 2. Los sub-paneles son dinámicos: se genera uno por cada
> bloque Conv, `N = len(arquitectura['filtros'])`. Hooks y extracción de
> feature maps localizan las capas Conv por **escaneo de tipo**
> (`isinstance(modulo, nn.Conv2d)`) recorriendo `encoder`, nunca por
> índice fijo — un índice fijo rompe en cuanto `usar_bn=True` desplaza la
> posición de cada Conv dentro del `Sequential`.

**Sub-paneles "Conv1".."ConvN"** (N = número de bloques Conv del modelo seleccionado, 1 a 3): galería de los feature maps de esa capa Conv después de ReLU. Cada feature map mostrado como miniatura con colormap `viridis`. Dimensiones originales según profundidad y dataset (p. ej. 14×14 → 7×7 para Fashion-MNIST/MNIST/EMNIST con dos niveles de pooling; 16×16 → 8×8 para SVHN). Escalados a ~48×48px para visualización.

> ⚠️ **Corregido — D34 (§4.1.a, auditoría previa a Etapa 4).** Las
> dimensiones que cita el párrafo de arriba son POST-pool; las reales son
> un nivel de pooling MAYORES, porque el punto de captura elegido para
> `gradcam.py` es la salida del ReLU de cada bloque — que ocurre ANTES
> del pooling, no después. Medido en V1 (`experimentos/verificar_gradcam.py`),
> no argumentado: para Fashion-MNIST, A0/A1 capturan a `28×28`, A2/A3 a
> `14×14`, A4/A5 a `7×7`. Para el modelo Base (A3, dos bloques Conv con
> pool), la galería real son **28×28 y 14×14**, no 14×14 y 7×7. Es
> deliberado, no un bug: duplica la resolución de origen de las
> miniaturas, que de todos modos se muestran a ~48×48px. Efecto
> colateral a revisar visualmente en §4.1.b antes de que §4.4 se
> comprometa con una política de normalización: en el módulo Pooling,
> "Max" y "Avg" capturan a 14×14 pero "sin pool" (stride 2 en la Conv)
> captura a 7×7 — todas se interpolan a 28×28 para mostrarse, pero la
> granularidad real de origen difiere entre celdas del mismo enjambre.

> ⚠️ **Cerrado — D40 (§4.1.b, inspección visual a PNG).** La revisión visual
> que el bloque de arriba dejaba pendiente **ya se hizo**. La diferencia de
> granularidad **se ve**, en `experimentos/salida_41b/hoja_pooling_cam_x8.png`,
> y donde mejor se distingue es en la **fila de época 0**: el ruido revela la
> resolución intrínseca mejor que la estructura entrenada.
>
> **Conclusión para §4.4**: es una diferencia de **resolución espacial, no de
> intensidad**. Ninguna política de normalización la toca, y **ninguna debe
> intentar compensarla** — normalizar por mapa, por capa o global cambia la
> escala de los valores, no el tamaño del origen del que se interpolaron. Se
> **declara** al alumno (la celda de "sin pool" parte de 7×7 y se ve más
> gruesa), **no se corrige**: mismo principio que la casa aplica a los
> requisitos de hardware. Detalle en `PROGRESO.md`, entrada "§4.1.b —
> inspección visual de heatmaps a PNG (D39–D40)".

**Sub-panel "Latente"** (solo visible si toggle AE activo para el modelo seleccionado):
- Imagen original (escala de grises o RGB, según dataset)
- Imagen reconstruida por el decoder (misma escala)
- Diferencia absoluta |original − reconstruida| con colormap `hot`
- Valor numérico de L_rec (MSE de reconstrucción) de la última época
- Etiqueta de dimensiones del espacio latente: "Espacio latente: 16×7×7 = 784 dims" para Fashion-MNIST/MNIST/EMNIST-Letters. Para SVHN: **"Espacio latente: 32×8×8 = 2048 dims"** — ⚠️ **corregido, D27**: la versión anterior de esta línea decía "16×8×8 = 1024 dims" para SVHN, una inconsistencia interna con el propio diagrama de arquitectura de §2.3 (línea ~77), que ya especificaba `[32×8×8]` para el segundo bloque Conv de SVHN (`filtros_base=(16,32)`, el decoder toma los 32 canales de salida). El código coincide con el diagrama; la prosa de esta etiqueta era la que estaba mal. Permite al alumno relacionar el grado de compresión con la calidad de la reconstrucción.

Los sub-paneles Conv1..ConvN y el sub-panel Latente tienen pestañas o secciones con título. El sub-panel Latente aparece automáticamente cuando el modelo seleccionado tiene AE activo.

**Invariante frágil (D28)**: el decoder AE de `modelo.py` está hardcodeado a 16/32 canales de entrada (uno u otro según `canales_entrada` del dataset). Hoy ningún generador de enjambre puede crear `usar_ae=True` con un número de filtros distinto al de la Base del dataset (verificado, 0 divergencias en las 5×4×2 combinaciones módulo×dataset×dispositivo), así que el hardcode no falla en la práctica. El día que Etapa 5 permita AE fuera del módulo Variantes (p. ej. combinarlo con Filtros o Profundidad), el decoder revienta por incompatibilidad de formas — anotado como invariante a vigilar, no como problema resuelto.

**Actualización**: los feature maps del nivel inferior se actualizan de forma síncrona con el Grad-CAM, en el mismo hilo asíncrono.

> ⚠️ **Corregido — §4.4 (D88–D93): lo que la galería hace hoy, y que esta
> sección no previó.**
>
> **El "~48×48px" de arriba dejó de ser un tamaño y pasó a ser un candidato**
> (**D89**). Esta sección se escribió antes de que nadie midiera Panel 1, y con
> las medidas reales sobra sitio: el lado se **calcula al dibujar**, probando
> los candidatos de `config.LADOS_MINIATURA` de mayor a menor y quedándose con
> el primero que quepa. Con el módulo por defecto salen **80 px** en el viewport
> de arranque y **64 px** en ventana mínima; el 48 sigue en la lista, más abajo.
> **Consecuencia visible**: al redimensionar la ventana las miniaturas cambian
> **de tamaño**, no solo de número de columnas.
>
> **Todas las pestañas de un mismo modelo comparten el lado** (**D93**),
> calculado sobre la capa con más filtros. Una pestaña de pocos filtros queda
> medio vacía, y se acepta: si el lado cambiara entre pestañas, el alumno leería
> el cambio de tamaño como una propiedad de la red y no del reparto de espacio.
>
> **Una textura por CAPA, no una por filtro** (**D88**). El párrafo de arriba
> dice "cada feature map mostrado como miniatura", que es cierto en pantalla
> pero no describe la implementación: las miniaturas de una capa se componen en
> un **único mosaico** que ocupa una sola textura.
>
> **La normalización es POR CAPA** (**D90**): un solo máximo sobre todos los
> mapas de la capa. Esta sección no fija ninguna política, y §4.1.b la dejaba
> abierta entre por mapa, por capa y por modelo. **Queda fija la de por capa**
> hasta que exista el control en pantalla que ofrezca las tres; por mapa
> individual estira un filtro muerto hasta que parece activo, y ése es el
> descubrimiento que el control tiene que provocar, no el estado por defecto.
>
> **La ampliación a la resolución de destino es por vecino más próximo, sin
> interpolar**, y es deliberado: **D40** dice que la diferencia de resolución de
> origen entre modelos se le **declara** al alumno y no se corrige. A 80 px un
> mapa de 14×14 se ve muy a bloques; suavizarlo lo escondería.
>
> **El sub-panel "Latente" NO existe todavía.** No es olvido: el paquete visual
> no transporta hoy la reconstrucción del decoder, así que no basta con
> dibujarlo. Va como subtarea propia.

### 7.4 Carrete de clases

Franja horizontal fija en la parte inferior de Panel 1. Contiene una imagen representativa por clase del dataset activo.

| Dataset | N imágenes en carrete | Clases |
|---|---|---|
| Fashion-MNIST | 10 | Camiseta, Pantalón, Jersey, Vestido, Abrigo, Sandalia, Camisa, Zapatilla, Bolso, Botín |
| MNIST | 10 | Dígitos 0–9 |
| EMNIST-Letters | 26 | Letras A–Z |
| SVHN | 10 | Dígitos 0–9 (en fotos reales) |

> ⚠️ **Desde §4.3.c estos nombres EXISTEN en el código** (**D78**): viven
> en `config.NOMBRES_CLASE_POR_DATASET`, una lista literal por dataset en
> orden de índice, y se leen **únicamente** por `datos.nombres_clase`, que
> comprueba que el largo coincida con el `n_clases` de
> `ARQUITECTURA_BASE_POR_DATASET`. **Esta tabla es su procedencia
> documental**: el orden de la fila de Fashion-MNIST es el orden de la
> lista, y las otras tres se expanden a los diez dígitos y a las
> veintiséis letras. §7.2 los usa para rotular la predicción de cada
> celda.

**Selección de imagen representativa**: al cambiar de dataset, se selecciona automáticamente la imagen del conjunto de test más cercana al centroide de cada clase en el espacio de features de la red base (calculado con un forward pass rápido antes de mostrar el carrete). Esto garantiza que el carrete muestra ejemplos típicos, no atípicos. Los candidatos de cada clase se obtienen por muestreo estratificado con cupo fijo por clase (50 por defecto), independiente del orden interno del dataset: algunos test vienen ordenados en bloques por clase y otros intercalados. El carrete es determinista y no depende de la semilla: no interviene RNG en su construcción.

**Interacción**: click en cualquier imagen del carrete → imagen de muestra activa actualizada → todo el enjambre recalcula Grad-CAMs y feature maps para esa imagen. El cambio de imagen de muestra no reinicia el entrenamiento.

**Imagen activa**: borde resaltado `#ffffff` 2px alrededor de la imagen seleccionada en el carrete.

> ⚠️ **Cómo funciona hoy — §4.6 (D108–D112).** La franja va al pie de Panel 1,
> debajo del deslizador temporal, con una miniatura por clase de hasta 48 px
> (`config.LADO_CARRETE_MAX`) dentro de los 52 px que la galería le reserva. La
> geometría la resuelven `visual.calcular_rejilla` y `visual.celda_en_punto`, las
> mismas que la rejilla del enjambre. Las texturas son estáticas y se crean una
> sola vez, en el primer fotograma en que el carrete existe. El clic va por
> `app.seleccionar_imagen_carrete`, que no toca la máquina de estados, ni el token
> de vigencia visual, ni ningún hilo; el recálculo sale solo porque el índice es
> un campo de la clave de la petición visual (D108). Una clase sin imagen (D52)
> conserva su hueco, no se dibuja y su clic se ignora.
>
> **La selección por centroide en espacio de features del párrafo de arriba NO
> está hecha**: `generar_carrete` recibe `red_base=None` y elige por centroide en
> píxeles. Es trabajo de §2.3.

### 7.5 Slider temporal — inspección retrospectiva de épocas

Franja horizontal entre el nivel inferior y el carrete de clases. Permite al alumno navegar retrospectivamente por cualquier época ya entrenada para inspeccionar cómo evolucionaron las visualizaciones.

```
Época visualizada:  [0]──────────●──────────[30]   época 12 / 30
                     ↑ inicio    actual      ↑ máx entrenado
```

**Comportamiento**:
- El slider solo es interactivo en estados PAUSED y CONVERGED. En RUNNING el marcador avanza automáticamente hasta la época actual y no es arrastrable.
- Al mover el slider a la época `e`, el sistema recupera los snapshots de pesos de esa época **de todo el enjambre** (no solo del modelo seleccionado) y recalcula Grad-CAM y feature maps (vía hilo asíncrono) para todas las celdas del nivel superior e inferior de Panel 1.
- Las curvas de Panel 2 muestran una línea vertical en la época inspeccionada, sin modificar las curvas completas.
- Volver al extremo derecho del slider restaura la vista de la época actual.

> ⚠️ **Corregido — D22, D23 (auditoría previa a Etapa 4).**
>
> **Rebobinado del enjambre completo, no del modelo seleccionado (D23)**:
> mostrar en pantalla celdas de épocas distintas entre modelos rompería la
> comparación controlada de §5.2, que es la firma pedagógica de la suite.
> Se descarta así la opción (c) que dejaba abierta §3.6 ("guardar pesos
> completos solo para el modelo seleccionado").
>
> **Slider de paso 1, no muestreado (D22)**: `SNAPSHOT_CADA_N = 1` — se
> guarda snapshot en **todas** las épocas, incluida la **época 0** (antes
> de cualquier paso de optimización), y se **purgan** los snapshots
> posteriores a `epoca_final` cuando un modelo termina (converge, diverge
> o agota el límite). Esto reemplaza el muestreo cada 5 épocas que preveía
> la versión original de esta sección. Con `MAX_EPOCAS_DEFECTO=30`
> (§2.3), el peor caso medido es 8 modelos × 30 épocas × 1.03 MB ≈ 247 MB
> — holgado (§3.5 Fase 6.2). A cambio, el hilo visual usa `snapshots[e]`
> tanto en tiempo real como al rebobinar: un solo camino de código, sin
> distinguir "época actual en vivo" de "época inspeccionada".
>
> La purga resuelve además la nota diferida sobre snapshots con pesos
> `NaN`: `paso_modelo` (enjambre.py:338) guarda el snapshot de la época
> **antes** de que `avanzar_enjambre` (enjambre.py:513) evalúe la
> divergencia de esa misma época — un modelo que diverge en la época `t`
> deja un snapshot con pesos `NaN` en `snapshots[t]`. La purga posterior a
> `epoca_final` no evita que ese snapshot puntual exista, pero sí evita
> que el slider lo ofrezca como navegable más allá del punto de
> terminación real del modelo.

**Snapshots de pesos**: durante el entrenamiento en RUNNING, se guarda una copia de `model.state_dict()` en **cada** época (`SNAPSHOT_CADA_N=1`, ver D22) para todos los modelos activos, incluida la época 0. El almacenamiento estimado es `N_modelos × N_epocas × tamaño_modelo`. Para el peor caso real (8 modelos GPU × 30 épocas × A5/271 005 params ≈ 1.03 MB): ~247 MB en RAM, aceptable — no hace falta la estrategia de muestreo que preveía §17.

**Disponibilidad**: el slider aparece desde la época 0 (existe snapshot inicial, D22). En IDLE no hay historial que inspeccionar y el slider está oculto. Rango real: `[0, epoca_final]` por modelo, con paso 1 y comportamiento continuo (no discreto cada 5 épocas).

> ⚠️ **Cómo funciona hoy — §4.5 (D113–D117).** Tres correcciones al texto de
> esta sección:
>
> - **El slider está presente también en IDLE**, con rango de cero a cero, y ahí
>   queda clavado. No aparece ni desaparece según el estado (D117).
> - **En RUNNING no se deshabilita**: deshabilitar no bloquea la interacción en
>   Dear PyGui (I27), así que el valor se **reescribe** en cada fotograma con la
>   época actual, comparando contra el valor leído del widget (D113). Si se
>   arrastra, el tirador vuelve solo.
> - **El rango no es por modelo**: es uno para todo el enjambre, de cero a la
>   mayor `epoca_final` o, para los modelos que siguen activos, la época actual
>   (D116). Un modelo que terminó antes se muestra en su último snapshot, por el
>   recorte de la época efectiva (D48).
>
> El "un solo camino de código" se cumple con `motor.epoca_inspeccionada`
> (D114): la petición y la clave leen siempre de ahí, y en RUNNING
> `app._seguir_epoca_actual` la iguala a la actual (D115). Al lado del slider hay
> un rótulo "época e / máx". **La línea vertical en Panel 2 no existe** hasta la
> Etapa 5.
>
> ⚠️ **Actualizado: la línea vertical en Panel 2 existe desde `0ab5c63`** (D140),
> en `motor.epoca_inspeccionada`.

---

## 8. PANEL 2 — HISTORIAL DE PÉRDIDA Y ACCURACY

### 8.1 Contenido

- **Eje x**: época (0 al máximo observado)
- **Eje y**: pérdida J (Cross-Entropy) o accuracy (%). Fijado al inicio del entrenamiento.
- **Curva de train**: una línea por modelo, color del esquema del módulo (§11), grosor 1.5px.
- **Curva de test**: mismo color, opacidad 40%, grosor 1px. Toggle "Mostrar test" para mostrar/ocultar.
- **Modelo seleccionado**: curvas train grosor 2.5px opacidad 100%; test grosor 1.5px opacidad 100%.
- **Modelo en hover**: ambas curvas opacidad 80%.
- **Resto de modelos**: train opacidad 50%, test opacidad 20%.
- **Toggle Pérdida/Accuracy**: conmuta eje Y entre Cross-Entropy y porcentaje de aciertos en test.
- **Toggle lineal/log**: en modo log, piso en 1e-8.
- **Línea punteada horizontal J***: menor J_test observado al finalizar. Color `#cc0000`. Aparece en CONVERGED.

> ⚠️ **Corregido — D137, D138, D139: LA CURVA DE TEST.** Se dibuja **punteada**,
> con guiones y huecos de 3 px (D138). Sus valores por estado son los de las
> líneas del seleccionado (opacidad 100 %, 1.5 px), del hover (80 %) y del resto
> (20 %, 1 px); la línea genérica "opacidad 40 %" no la usa ningún estado. La
> casilla "Mostrar curvas de test" vive en Panel 3 y **nace marcada** (D137).
> Con ella marcada, el eje vertical incluye J_test (D139).
>
> ⚠️ **Corregido — D141, D142: LA LÍNEA J*.** Va en **gris** y no en `#cc0000`
> (D142): el rojo es el de la divergencia en la barra de estado de Panel 1. Se
> calcula sobre los modelos **no divergentes** y entra en el rango vertical, para
> que nunca quede fuera del área (D141).
>
> ⚠️ **Corregido — D143, D144, D145: LOS CONMUTADORES.** El **modo accuracy**
> dibuja una curva de `accuracy_test` por modelo, y el eje sigue a las curvas
> como el de pérdida (D143). La **escala logarítmica** existe solo en modo
> pérdida; en modo accuracy su botón se oculta (D144). Los dos botones viven en
> la banda de Panel 2, encima del gráfico y alineados a la derecha (D145).

### 8.2 Eje Y — escala inicial

El eje Y se fija al inicio del entrenamiento con el valor de la época 0:
```
y_max = max(J_train_epoch0 entre todos los modelos) × 1.05
y_min = 0
```
No se re-escala durante el entrenamiento. Si alguna curva sale del rango (modelo divergente), se corta en el borde visible.

> ⚠️ **Corregido — D131, D132: EL EJE Y YA NO SE FIJA, SIGUE A LAS CURVAS.** La
> regla de arriba no es calculable: el historial empieza en la época 1 y de la
> época 0 solo hay snapshot de pesos. El eje va del mínimo al máximo de los
> valores finitos de los modelos no divergentes, con un 5 % de margen, y se
> recalcula cada vez que las curvas cambian. Si no hay ningún valor, el respaldo
> es `[0, log(K) × 1.05]`, con K el número de clases. Los modelos divergentes se
> siguen dibujando, recortados en el borde (D133).

### 8.3 Interacción

- Hover sobre curva → resaltar en Panel 2 y celda Grad-CAM correspondiente en Panel 1.
- Click sobre curva → seleccionar ese modelo (actualiza nivel inferior de Panel 1).

> ⚠️ **Actualizado — D146, D147, D148: hover y clic implementados** en
> `438af61`. El modelo bajo el cursor lleva en Panel 1 el borde de 5 px del
> seleccionado (D146). La curva bajo el cursor se busca a 5 px como mucho, por
> distancia al segmento más cercano (D147), y el clic usa la misma búsqueda
> (D148).

### 8.4 Reinicio

Al transicionar a IDLE: limpiar completamente el gráfico.

---

## 9. PANEL 3 — CONTROLES DEL MÓDULO

### 9.1 Estructura general (común a todos los módulos)

```
[ Entrenar enjambre ]  [ Reiniciar ]   ← etiqueta principal varía por estado (§12.3);
                                          "Reiniciar" secundario solo visible en PAUSED (§9.3, D17)

Épocas máx.:  [slider 10–1000, sin paso fijo, default único 30]
[ ☑ Mostrar curvas de test ]

── Enjambre ──────────────────────────────────────────────────
  Miniaturas de modelo con estado y métricas
  (análogas a los círculos de TalleRNA, pero con nombre y accuracy)

── Controles específicos del módulo ──────────────────────────
  [varía según módulo activo — ver §9.2]

── Notificaciones ────────────────────────────────────────────
  [área de mensajes temporales — ver §9.4]
```

> ⚠️ **Corregido — auditoría previa a Etapa 4.** El slider real
> (`ui.py`, `slider_epocas_max`) es `min_value=10, max_value=1000` —no
> 10–100—, `default_value=config.MAX_EPOCAS_DEFECTO=30` fijo para los
> cuatro datasets —no "según dataset"— y **sin paso**: `dpg.add_slider_int`
> no admite un parámetro de paso/step, así que "paso 5" nunca estuvo
> implementado (arrastre continuo). **"Paso 5" y "default por dataset"
> quedan como decisiones de diseño abiertas para Etapa 5**, no como bugs
> de Etapa 4 — no hay evidencia de que se hayan descartado, solo de que
> nunca se implementaron.

> ⚠️ **Actualizado — D149, D150: EL DESLIZADOR DE ÉPOCAS MÁXIMAS**, en
> `4135d18`. Va de **10 a 100 con paso 5**, aplicado al soltar: el valor se
> redondea al múltiplo de 5 más cercano (D149). El valor por defecto es **30
> para los cuatro conjuntos**. El comportamiento por estado de §9.3 ya está
> implementado (D150).

> ⚠️ **Actualizado — D155, D156: LA SECCIÓN «ENJAMBRE» DEL ESQUEMA**, en
> `ca00711`. Las miniaturas de modelo **no van en sección propia**: van en las
> filas de los controles del módulo, un cuadrado del color del modelo y su
> accuracy detrás de cada casilla; en Variantes, cuyas casillas son palancas,
> en un bloque de ocho huecos bajo el recuento (D155). La accuracy es la de la
> época que rotula cada celda de Panel 1 (D156).

**Sin selector de velocidad**: TalleCNN corre siempre a máxima velocidad disponible. La velocidad no es controlable — depende del hardware. Se muestra la duración estimada restante calculada con la velocidad media de las últimas 3 épocas.

> ⚠️ **Actualizado — D152, D153, D154: LA DURACIÓN ESTIMADA RESTANTE**, en
> `72d52a1`. La estimación es **por modelo activo**: la media de sus últimas 3
> épocas, sumada entre modelos y multiplicada por las épocas que faltan. Es una
> **cota superior**, porque un modelo que converge antes se para (D152). Cada
> historial se lee solo hasta la época que conoce el hilo principal (D153). El
> texto va en la fila del botón principal, **solo en RUNNING y PAUSED**, y en
> ASCII —"Restante: <= ..." y "Restante: -"— porque la fuente no dibuja "≤" ni
> la raya larga (I17, D154).

### 9.2 Controles específicos por módulo

**Kernel**:
Checkboxes [☑ 3×3] [☑ 5×5] [☑ 5×7]. Display "N modelos activos". Mínimo 2 activos.

**Filtros**:
Checkboxes [☑ ×0.5 (4/8)] [☑ ×1 (8/16)] [☑ ×2 (16/32)] [☑ ×4 (32/64)]. Display "N modelos activos". Mínimo 2 activos.

**Profundidad**:
Checkboxes [☑ A0] [☑ A1] ... [☑ A5] con notación compacta a la derecha. Display "N modelos seleccionados". Mínimo 2 activos.

**Pooling**:
Radio buttons (selección única no aplica — son modelos separados): Checkboxes [☑ Max 2×2] [☑ Average 2×2] [☑ None (stride=2)]. Siempre 3 modelos, todos activos, checkboxes informativos no editables.

**Variantes**:
Tres toggles grandes y claramente etiquetados:
```
[  AE  ]  Autoencoder multitarea (reconstrucción + clasificación)
[  BN  ]  Batch Normalization (Conv → BN → ReLU)
[ Aug  ]  Data Augmentation (rotación ±15°, traslación ≤10%)
```
Display: "N modelos activos (de 8 posibles)". Con los tres toggles activos: 8 modelos. En CPU solo se entrenan los 4 prioritarios (V0, V1, V2, V3).

⚠️ **CÓMO FUNCIONA DESDE §5.4 (D158-D163).** Las casillas estuvieron inertes desde el armazón de controles (D94) y ahora seleccionan de verdad: un clic cambia qué modelos construye `enjambre.generar_enjambre`, regenera el enjambre y deja la aplicación en IDLE.

- **Dónde vive la selección**: en `motor.seleccion_modulo`, una tupla de bool por módulo con una entrada por casilla, en el orden de sus filas. Dura toda la sesión: cambiar de módulo, de conjunto de datos o reiniciar el enjambre no la toca (D158).
- **Dónde viven las reglas**: en `enjambre.py`, en `seleccion_defecto` y `problema_seleccion` (D159). No están copiadas en la interfaz.
- **Mínimo**: dos modelos en Kernel, Filtros y Profundidad, como dice el texto de arriba; en Variantes, una palanca. Por debajo, el clic se rechaza con el aviso "Mínimo dos modelos activos" y la casilla vuelve a su sitio.
- **Máximo**: solo Profundidad puede pasarse del recorte de hardware, porque los otros módulos no lo alcanzan. Marcar de más **se rechaza** con el aviso "Máximo N modelos en CPU/GPU"; no se entrenan "las primeras marcadas", que dejaría una casilla marcada sin modelo.
- **Variantes es factorial**: una palanca apagada fija ese factor en "sin", así que con k palancas encendidas salen 2^k combinaciones, en el orden V0 a V7 y truncadas por el recorte. Con AE y BN: V0, V1, V2 y V4. ⚠️ **La frase de arriba sobre los "4 prioritarios" en CPU solo describe el caso de las tres palancas encendidas**: lo que hace el recorte es quedarse con las cuatro primeras de las combinaciones que las palancas permiten, sean cuales sean.
- **Los recuentos se cuentan sobre los modelos construidos** (D162), no sobre las casillas ni sobre el recorte.
- **Pooling sigue informativo y no editable**, como dice arriba: sus casillas no tienen callback.
- **Cada fila lleva además la miniatura de su modelo** —cuadrado de color y accuracy— desde §5.3 (D155). Un hueco sin modelo conserva su sitio: se apaga el cuadrado y el texto mantiene su ancho (D163).

### 9.3 Estado de controles según máquina de estados

| Control | IDLE | RUNNING | PAUSED | CONVERGED |
|---|---|---|---|---|
| Botón principal | Entrenar ✓ | Detener ✓ | Continuar ✓ | Reiniciar ✓ |
| Botón secundario "Reiniciar" (D17, ⚠️ no documentado en versión original) | oculto | oculto | ✓ visible | oculto*** |
| Épocas máx. | ✓ | ✗ | ✗ | ✓* |
| Mostrar test | ✓ | ✓ | ✓ | ✓ |
| Config. módulo | ✓ | ✗ | ✗ | ✓* |
| Barra global | ✓ | ✓** | ✓** | ✓** |
| Carrete de clases | ✓ | ✓ | ✓ | ✓ |

*Cambiar en CONVERGED transiciona a IDLE y regenera el enjambre.
**Cambio en barra global → detiene entrenamiento → IDLE.
***En CONVERGED el botón secundario se oculta porque el botón principal ya se llama "Reiniciar" y hace exactamente lo mismo (D16/D17) — mostrar ambos duplicaría el control.

⚠️ **LA FILA "Config. módulo" YA ESTÁ IMPLEMENTADA, y la tabla se cumple** (D161, D162): las casillas se habilitan en IDLE y CONVERGED, y en CONVERGED un clic pasa a IDLE y regenera el enjambre, como dice la nota *. Con dos precisiones que la tabla no puede dar:

- **Deshabilitar no es la barrera.** En Dear PyGui un control deshabilitado se sigue pudiendo tocar (I27), así que la casilla se marca bajo el dedo en RUNNING y PAUSED aunque esté atenuada. Lo que impide el cambio son dos cosas: el callback de la interfaz vuelve sin llamar al motor, y el sincronizador repinta la casilla contra el widget en el fotograma siguiente. `app.fijar_casilla_modulo` lanza `RuntimeError` si alguien llega ahí en esos dos estados. Es el mismo patrón que el deslizador de épocas máximas (D150) y el temporal (D113).
- **Un clic rechazado por el mínimo o el máximo también se repinta**: cambia el widget y no el estado, y el aviso lo da el motor.

### 9.4 Sistema de notificaciones

Área fija en la zona inferior de Panel 4 (ver §3.3 y `ui.construir_zona_notificacion`). Mensajes que duran `config.DURACION_NOTIF_S = 4.0` segundos y desaparecen. Estilo real (`config.py`, tema claro): fondo `#fff8e1` a 90% opacidad — amarillo suave, no `rgba(40,40,80,0.95)` — borde `#c8b478`, texto `#555555`.

**⚠️ Corrección post-implementación (auditoría previa a Etapa 4)**: la tabla de mensajes se alinea con las constantes reales de `estados.py`. El texto de "cambio de dataset" difiere del original y su alcance real es más amplio (cualquier cambio de barra global, no solo dataset):

| Situación | Mensaje real (`estados.py`) |
|---|---|
| Cambio de parámetro en RUNNING | `MSG_CAMBIO_IGNORADO` = "Cambio ignorado durante entrenamiento" |
| Cambio en barra global con entrenamiento activo | `MSG_BARRA_DETENIDA` = "Animación detenida — configuración regenerada" *(no "Entrenamiento detenido — dataset cambiado"; el mensaje real no es específico de dataset)* |
| Cambio de módulo con entrenamiento activo | `MSG_MODULO_CAMBIADO` = "Módulo cambiado — enjambre reiniciado" |
| Épocas máximas alcanzadas sin converger | `MSG_EPOCAS_MAX` = "Épocas máximas alcanzadas sin convergencia" |
| Todos los modelos divergieron | `MSG_TODOS_DIVERGIERON` = "Todas las trayectorias divergieron" |

**Faltan** (no tienen constante en `estados.py` todavía): el mensaje de descarga de dataset en curso (`datos.obtener_dataset` acepta un callback `notificar_descarga` pero nada en producción lo conecta — consistente con la falta de orquestación, D24) y el mensaje de GPU detectada al arrancar. Pendientes de Etapa 4.0/4.x.
| Dataset descargando | "Descargando [nombre]… esto ocurre solo la primera vez" |
| GPU detectada | "GPU detectada: [nombre]. Cap. enjambre: 8 modelos" |

---

## 10. PANEL 4 — ESTADÍSTICAS DEL ENJAMBRE

### 10.1 Tarjetas de métricas

Actualizadas progresivamente a medida que los modelos terminan. Los divergentes y no-convergidos se excluyen del promedio.

```
┌─────────────────┐  ┌─────────────────┐
│  convergidos    │  │  acc_test final │
│    3 / 4        │  │    88.4%        │
│  (1 excluido)   │  │   σ = 2.1%      │
└─────────────────┘  └─────────────────┘
┌─────────────────┐  ┌─────────────────┐
│ épocas mediana  │  │  J_test final   │
│      22         │  │    0.341        │
│  rango: 18–31   │  │   σ = 0.042     │
└─────────────────┘  └─────────────────┘
```

**Tarjetas de costo computacional** (actualizadas al terminar cada modelo):

```
┌─────────────────┐  ┌─────────────────┐
│  parámetros     │  │  tiempo/época   │
│  kernel 3×3     │  │  kernel 3×3     │
│    63 K         │  │    4.2 s        │
│  kernel 5×7     │  │  kernel 5×7     │
│   119 K         │  │   11.8 s        │
└─────────────────┘  └─────────────────┘
┌─────────────────┐  ┌─────────────────┐
│  tiempo total   │  │  gap acc        │
│  kernel 3×3     │  │ acc_train−test  │
│    101 s        │  │  kernel 3×3     │
│  kernel 5×7     │  │    +2.1%        │
│    295 s        │  │  kernel 5×7     │
│                 │  │    +8.4%        │
└─────────────────┘  └─────────────────┘
```

"Parámetros entrenables": calculado con `sum(p.numel() for p in model.parameters() if p.requires_grad)` al crear cada modelo — disponible antes de entrenar. "Tiempo/época": media de las últimas 3 épocas. "Tiempo total": suma acumulada. "Gap acc": `acc_train − acc_test` de la última época; positivo = sobreajuste, negativo = subajuste (inusual). Las tarjetas de costo muestran todos los modelos del enjambre en lista compacta dentro de cada tarjeta, no una por modelo.

### 10.2 Tres etiquetas de "mejor modelo"

```
Mayor accuracy_test:   kernel 3×3   (acc = 91.2%, época 24)
Convergió antes:       kernel 5×5   (época 18)
Más estable:           kernel 3×3   (σ_J_train últimas 5 épocas = 0.0012)
```

"Más estable" = menor desviación estándar de J_train en las últimas 5 épocas.

### 10.3 Histograma de accuracy_test final

Barras verticales, una por modelo, ordenadas por accuracy_test descendente. Color según esquema del módulo (§11). Modelos divergentes/no-convergidos: barras rojas `#E24B4A` al extremo derecho con etiqueta de estado. Eje x: etiqueta del modelo. Eje y: accuracy_test (%).

### 10.4 Tabla de ranking

Solo visible en CONVERGED. Ordenada por accuracy_test descendente.

```
#  │ Modelo       │ J_train │ J_test  │ Acc_test │ Épocas │ Estado
───┼──────────────┼─────────┼─────────┼──────────┼────────┼───────────────
1  │ kernel 3×3   │  0.289  │  0.341  │  91.2%   │   24   │ convergido
2  │ kernel 5×5   │  0.301  │  0.358  │  88.7%   │   18   │ convergido
3  │ kernel 5×7   │   —     │   —     │   —      │   —    │ no convergido
```

---

## 11. ESQUEMAS DE COLOR DEL ENJAMBRE

El color de cada modelo es fijo desde que se genera el enjambre. Es el mismo en el borde de la celda Grad-CAM (Panel 1), las curvas de pérdida (Panel 2), las miniaturas de modelo (Panel 3) y las barras del histograma (Panel 4).

### 11.1 Kernel — color por tamaño

| Kernel | Color |
|---|---|
| 1×1 | gris `#888780` |
| 3×3 | azul `#378ADD` |
| 5×5 | naranja `#E8832A` |
| 5×7 | violeta `#7B5EA7` |

⚠️ **El gris del 1×1 es el mismo valor que el de A0 en §11.3 y el de V0 en §11.5** (D164), y es deliberado: los tres son el caso mínimo de su módulo, y dos módulos nunca están en pantalla a la vez. El azul `#378ADD` ya se repetía en cuatro paletas. Lo que no puede repetirse es un color del vocabulario de estado (D85), y eso lo comprueba `experimentos/verificar_43c_paleta.py`.

### 11.2 Filtros — gradiente por capacidad

```
t = índice / (N_modelos − 1)
color = lerpColor(azul_claro, verde_oscuro, t)
azul_claro   = hsl(200, 70%, 65%)   // ×0.5 (menos capacidad)
verde_oscuro = hsl(140, 60%, 30%)   // ×4   (más capacidad)
```

### 11.3 Profundidad — color por complejidad creciente

| ID | Color |
|---|---|
| A0 | gris `#888780` |
| A1 | azul muy claro `#B5D4F4` |
| A2 | azul claro `#85B7EB` |
| A3 | azul `#378ADD` (= base) |
| A4 | verde claro `#97C459` |
| A5 | verde oscuro `#3B6D11` |

### 11.4 Pooling — color por tipo

| Tipo | Color |
|---|---|
| Max 2×2 | azul `#185FA5` |
| Average 2×2 | coral `#D85A30` |
| None (stride=2) | verde `#1D9E75` |

### 11.5 Variantes — color por combinación

| ID | Color |
|---|---|
| V0 (base) | gris `#888780` |
| V1 (AE) | azul `#378ADD` |
| V2 (BN) | naranja `#E8832A` |
| V3 (Aug) | verde `#1D9E75` |
| V4 (AE+BN) | violeta `#534AB7` |
| V5 (AE+Aug) | teal `#0D7E8A` |
| V6 (BN+Aug) | dorado `#B8860B` |
| V7 (AE+BN+Aug) | coral `#D85A30` |

---

## 12. MÁQUINA DE ESTADOS

### 12.1 Estados

```
IDLE       Sin entrenamiento. Enjambre generado, Grad-CAMs y feature maps de
           época 0 visibles. Configuración completamente editable.

RUNNING    Entrenando época a época. Configuración de módulo bloqueada.
           Paneles 1, 2 y 4 se actualizan progresivamente.
           Grad-CAM calculado asíncronamente en hilo separado.

PAUSED     Detenido por usuario. Enjambre a mitad del entrenamiento.
           Configuración bloqueada. Visualizaciones muestran el estado actual.
           El carrete de clases sigue siendo interactivo.

CONVERGED  Todos los modelos en estado terminal. Tabla de ranking visible.
           Configuración editable (con regeneración del enjambre).
```

### 12.2 Transiciones

> ⚠️ **Corregido — D16 (auditoría previa a Etapa 4).** La versión original
> de esta tabla decía `CONVERGED → RUNNING: presionar "Reiniciar"
> (reinicia enjambre desde época 0)`. Eso es lo que hacía el código real
> (`estados.reiniciar()` transiciona a `RUNNING`), pero es la decisión
> incorrecta: reiniciar debe poner el enjambre a cero y dejarlo en IDLE,
> no arrancar el entrenamiento automáticamente — el usuario decide cuándo
> entrenar. Esta era además la entrada I06 de `PROGRESO.md`, reportada
> como corregida y nunca aterrizada en disco; D16 la reabre y la resuelve
> de verdad en Etapa 4.0.

```
IDLE       → RUNNING:   presionar "Entrenar enjambre"
RUNNING    → PAUSED:    presionar "Detener"
RUNNING    → CONVERGED: todos los modelos terminaron
PAUSED     → RUNNING:   presionar "Continuar" (reanuda desde época actual)
PAUSED     → IDLE:      presionar "Reiniciar" (D16/D17) o cambiar config. del módulo o cualquier control de barra global
CONVERGED  → IDLE:      presionar "Reiniciar" (D16) — pone el enjambre a cero desde época 0 con la misma semilla, limpia historiales y snapshots, deja visibles los Grad-CAMs de época 0; o cambiar config. del módulo o cualquier control de barra global
cualquier  → IDLE:      cambiar dataset, split o semilla en barra global
```

### 12.3 Etiqueta del botón principal

| Estado | Etiqueta |
|---|---|
| IDLE | "Entrenar enjambre" |
| RUNNING | "Detener" |
| PAUSED | "Continuar" |
| CONVERGED | "Reiniciar" |

**Botón secundario "Reiniciar"** (⚠️ no documentado en la versión original de esta sección, añadido aquí tras auditoría previa a Etapa 4 — D17): junto al botón principal, en Panel 3, hay un segundo botón fijo con etiqueta "Reiniciar" que hace lo mismo que describe D16 (poner el enjambre a cero, transición a IDLE). Es visible **solo en PAUSED**. No se muestra en CONVERGED porque ahí el botón principal ya se llama "Reiniciar" y dispara exactamente la misma acción — mostrar los dos duplicaría el control. Inspirado en el botón equivalente de TalleRNAmulti.

> ⚠️ **Corregido — D44 (§4.2.c.0). Quién pinta el botón.** Hasta `d5ce397`,
> las transiciones de `estados.py` pintaban los controles ellas mismas. Ya no:
> `estados.py` es estado puro y no importa `dearpygui`. Lo descrito en §12.3
> —la etiqueta del botón principal y la visibilidad del botón secundario
> "Reiniciar"— lo aplica `ui.sincronizar_controles()`, invocada una vez por
> frame desde `main.py`. El comportamiento observable no cambia; cambia quién
> lo produce, y con un frame de latencia (~16 ms) respecto de la transición.
>
> **Problema.** `estados.py` tenía **9 llamadas a `dpg`**. Cinco en
> `notificar` / `actualizar_notificacion`; **cuatro** en
> `_actualizar_controles_estado`, alcanzable desde `detener()`, `converger()`
> y `resetear()`. Sin contexto Dear PyGui creado, `dpg.does_item_exist`
> **mata el proceso**: `returncode -11` (SIGSEGV), sin traceback y sin
> `stderr`. **No es una excepción capturable**, así que ningún `try/except`
> alrededor de una transición podía protegerse de ella.
>
> **Consecuencia concreta.** `app.procesar_eventos()` no era ejercitable sin
> ventana. Su rama `"epoca_fin"` sí lo era —solo escribe `estados.app.epoca` e
> imprime—, pero las ramas `"terminado"` (→ `notificar` / `converger`) y
> `"error"` (→ `notificar` / `detener`) no. Eso bloqueaba cualquier arnés
> headless de §4.2.c, que es precisamente donde el hilo de visualización
> necesita poder verificarse sin abrir la interfaz.
>
> **Decisión.** `estados.py` no importa `dearpygui`. Estado puro, cero
> widgets. El pintado vive en `ui.sincronizar_controles()` y
> `ui.sincronizar_notificacion()`, ambas **idempotentes** con caché del último
> valor aplicado —se invocan ~60 veces por segundo y no deben llamar a `dpg`
> cuando nada cambió— y ambas invocadas cada frame desde `main.py`, después de
> `app.procesar_eventos()` para que una transición nacida del hilo se refleje
> en el mismo frame. Dirección de dependencia única: **`ui` → `estados`, nunca
> al revés**.
>
> **D44(a) — cuándo arranca el reloj de la notificación.** `notificar()` deja
> `notificacion_hasta = 0.0`, que significa **PENDIENTE DE MOSTRAR**, no
> "caducada". El reloj lo arranca `actualizar_notificacion()` cuando el render
> loop ve el aviso por primera vez, no cuando se registra. Sin esto, un aviso
> emitido mientras el loop está bloqueado puede consumir su ventana de
> `DURACION_NOTIF_S` y caducar **sin haberse pintado nunca**.
>
> **Limitación conocida y NO resuelta.** Durante `app.arrancar()` el render
> loop no corre, así que un aviso de descarga de dataset sigue sin poder
> pintarse mientras dura la carga: D44(a) evita que caduque invisible, pero no
> hace que se vea. Eso solo se arregla cargando el dataset en un hilo, fuera
> del alcance de D44. Queda **declarada, no silenciada**.
>
> **Propiedad auditable.** La invariante de D44 es la ausencia de `dearpygui`
> en los imports de `estados.py`, verificable por `grep` de imports o por AST
> (`ast.parse` → nodos `Import`/`ImportFrom`). Es una propiedad estructural,
> comprobable sin ejecutar nada y sin ventana. La evidencia de comportamiento
> —que el pintado sigue siendo el mismo— la produce
> `experimentos/verificar_ui_sync.py`, que sí necesita display.

### 12.4 Criterios de terminación por modelo

> ⚠️ **Corregido durante la implementación de §3.4 (D1, D8, D9, D10).** La
> formulación original detectaba solo estabilidad y marcaba 'convergido' a
> modelos que no habían aprendido nada.

**Convergido**: las **tres** condiciones se cumplen durante **5 épocas consecutivas** (`CONV_EPOCAS_CONSEC`):
```
mm_J[t]   = mean(J_train[t−4 : t+1])        # media móvil de ventana CONV_VENTANA = 5
mm_acc[t] = mean(accuracy_test[t−4 : t+1])  # ídem sobre accuracy_test

cond1  |mm_J[t] − mm_J[t−1]| < CONV_J_UMBRAL          # estabilidad, calibrado en §3.7: 0.015
cond2  mm_acc[t] >= mm_acc[t−1] − CONV_TOL_ACC        # no empeora; 0.005 ABSOLUTO en [0,1]
cond3  J_test[t] < log(n_clases) / 2                  # guardia: el modelo aprendió algo
```

> ⚠️ **Justificación corregida en §3.4b (D15).** El criterio se conserva sin
> cambios — es correcto; lo que era falso era la explicación de por qué funciona.

**Por qué la media móvil funciona (y por qué no es lo que parece).** La formulación original justificaba la media móvil diciendo que "promedia el ruido de mini-batch". No lo hace: dos medias móviles solapadas **telescopan** y los cinco términos centrales se cancelan,

```
mean(J[t−4..t]) − mean(J[t−5..t−1]) = (J[t] − J[t−5]) / 5
```

de modo que `cond1` sigue siendo una diferencia **puntual**, solo que entre dos épocas separadas por 5. Lo mismo vale para `cond2`: `mm_acc[t] − mm_acc[t−1] = (acc[t] − acc[t−5])/5`.

La robustez al ruido es real, pero viene de otros dos efectos:

1. **Horizonte de comparación de 5 épocas en vez de 1** — exige que la mejora se haya detenido de forma *sostenida*, no solo entre dos épocas contiguas. Un repunte aislado por ruido de mini-batch no basta para satisfacer el criterio, ni tampoco para romperlo.
2. **Escalado del umbral efectivo por 5** — `cond1` equivale a `|J[t] − J[t−5]| < 5·CONV_J_UMBRAL` y `cond2` a `acc[t] >= acc[t−5] − 5·CONV_TOL_ACC`. Con los valores calibrados en §3.7: 0.075 de deriva de J y 2.5 pp de caída de accuracy, ambos **sobre la ventana de 5 épocas**, no por época (`CONV_TOL_ACC` no cambió respecto al valor por defecto).

Consecuencia de la calibración (§3.7, ya cerrada): `CONV_J_UMBRAL` y `CONV_TOL_ACC` son dos perillas del **mismo** criterio y ambas operan sobre la ventana de 5 épocas. El valor calibrado de `CONV_J_UMBRAL` es 0.015, equivalente a 5·0.015 = 0.075 sobre 5 épocas. El rango explorado originalmente aquí (5e-4..2e-3, equivalente a 2.5e-3..1e-2 sobre 5 épocas) quedó descartado: ninguna combinación de ese rango hacía converger a ningún modelo en 30 épocas — es puramente histórico.

La ventana se aplica **también a `accuracy_test`** (D9): en Fashion-MNIST la accuracy de test fluctúa ±0.3–0.8 pp entre épocas, y comparada entre épocas contiguas contra una tolerancia de 0.5 pp el contador se resetearía por puro ruido.

`cond3` (D8) se evalúa sobre el valor **puntual** de la última época, no sobre media móvil: es una guardia de "ha aprendido", no una detección de estabilidad. Sin ella, un modelo muerto — `J_train` plano en log K y accuracy plana en 1/K — cumple `cond1` y `cond2` trivialmente y se marcaría 'convergido' en verde en la época 10. Umbrales resultantes: K=10 → `J_test < 1.151`; K=26 → `J_test < 1.629`. Es laxo para un modelo bueno (Fashion-MNIST alcanza ~0.35) pero corta en seco al modelo muerto.

**Primera época evaluable** (D1): comparar dos medias móviles de ventana 5 exige **6** épocas de historial, no 5. La primera época en la que el criterio puede evaluarse es la **6**, y con 5 épocas consecutivas la primera convergencia posible es la época **10**.

`CONV_J_UMBRAL` se define en `config.py` con valor **calibrado en §3.7: 0.015**. El rango explorado originalmente aquí (5e-4 a 2e-3) resultó bajo por un factor de 7.5x a 30x: ninguna combinación de ese rango hacía converger a ningún modelo en 30 épocas. La calibración final se hizo sobre tres combinaciones módulo×dataset (Filtros/Fashion-MNIST, Filtros/EMNIST-Letters, Profundidad/Fashion-MNIST) — ver PROGRESO.md, §3.7. **Criterio de aceptación** (D11, sustituye al original): todo modelo del módulo Filtros marcado 'convergido' en Fashion-MNIST debe tener `accuracy_test >= 0.80`. El criterio anterior ("ningún modelo debe marcar convergencia antes de la época 10") es vacío: por construcción la convergencia más temprana posible es exactamente la época 10, para cualquier valor del umbral.

**Divergente por explosión** — basta con que se cumpla **cualquiera** de las dos condiciones; ambas producen `motivo = 'explosion'`:
```
absoluto  J_train[t] > 10 · log(n_clases)                     (cualquier época, t ≥ 1)
ratio     J_train[t] > J_train[t−1] × 10  AND  J_train[t] > 1.0   (t ≥ 2)
```

> ⚠️ **El criterio absoluto se añadió en §3.4b (D14) — extrapola la spec.**

Hacen falta las dos porque el criterio de ratio tiene un punto ciego permanente: **no puede ver una explosión que ocurre dentro de la época 1**. En la época 1 no existe `J_train[t−1]` y el chequeo se salta; a partir de la época 2 Adam re-normaliza los pasos y `J_train` *baja*, con lo que la ventana de detección se cierra para siempre. Caso medido (Fashion-MNIST A3, `Adam(lr=10.0)`): J = 7.8e7 en la época 1 → 5.6 → 2.9 → plano en ~2.6. Sin el criterio absoluto el modelo entrenaba 10 épocas de basura y terminaba como `'no_convergido'` ("épocas máximas alcanzadas"), un diagnóstico cierto pero engañoso para el alumno.

Margen del criterio absoluto: un modelo sano arranca en `J ≈ log(n_clases)` (predicción uniforme), así que el factor 10 deja un orden de magnitud de holgura. Umbrales: K=10 → 23.03; K=26 → 32.58. Verificado que no produce falsos positivos ni con un modelo sano (max J = 1.67, margen ×13.8) ni con AE activo, donde la pérdida es compuesta `L_clf + 0.5·L_rec` (max J = 2.38, margen ×9.7). Beneficio secundario: el modelo muere en la época 1 en vez de gastar 9 épocas más (~4 min de CPU por modelo explotado).

**Divergente por colapso numérico**:
```
isnan(cualquier parámetro)  OR  isinf(cualquier parámetro)
```

**No convergido**: épocas máximas alcanzadas sin cumplir criterio de convergencia ni divergencia.

---

## 13. LÓGICA DE ENTRENAMIENTO

### 13.1 Bucle principal

Por cada época, para cada modelo en estado 'activo':

```
1. Iterar sobre DataLoader de train (batch completo o mini-batch de 64)
   Para cada batch:
   a. Forward pass
   b. Calcular pérdida (CrossEntropyLoss; + λ·MSELoss si AE activo)
   c. optimizer.zero_grad()
   d. loss.backward()
   e. optimizer.step()
2. Evaluar sobre test (sin gradientes, torch.no_grad()):
   J_test, accuracy_test
3. Guardar {epoca, J_train, J_test, accuracy_test} en historial
4. Verificar criterios de convergencia/divergencia/límite
5. Si terminal: actualizar estado del modelo
```

**Batch size**: 64 (entrenamiento por mini-batches con Adam). Justificación: Fashion-MNIST tiene 60,000 imágenes; batch completo sería computacionalmente prohibitivo. El batch size de 64 es estándar para estos datasets. Si GPU tiene menos de 4 GB VRAM y el módulo Variantes entrena 8 modelos simultáneos con SVHN, reducir a 32.

**Gestión de memoria en GPU**: entre épocas, eliminar tensores intermedios explícitamente y llamar `torch.cuda.empty_cache()` si el entrenamiento es secuencial modelo a modelo. Envolver el forward/backward de cada modelo en `try/except RuntimeError` verificando `'out of memory' in str(e)`: si se detecta OOM, marcar ese modelo como `'divergente'` con etiqueta "sin memoria" y continuar con el resto del enjambre en lugar de crashear la aplicación.

### 13.2 Actualización de visualizaciones

Tras cada época completada por todos los modelos activos:
- **Panel 2**: extender curvas de pérdida/accuracy.
- **Panel 3**: actualizar miniaturas de modelo con estado actual y accuracy_test.
- **Panel 4**: actualizar tarjetas de métricas.
- **Panel 1 — Grad-CAM**: el hilo principal ensambla una petición autocontenida con el estado a mostrar y la publica (D41, modelo PUSH); no hay señal que despertar. El hilo visual calcula los Grad-CAMs de todos los modelos sobre la imagen activa del carrete y devuelve un paquete que el hilo principal aplica a las celdas del nivel superior.
- **Panel 1 — Feature maps**: actualizados en el mismo evento asíncrono, solo para el modelo seleccionado.

### 13.3 Hilo asíncrono de visualización

```python
# Pseudocódigo del hilo de visualización (D41, D45-D48)
while True:
    item = cola_peticiones.get()        # bloqueante; None = píldora de parada
    if item is None:
        return
    item = drenar_quedandose_con_la_ultima(cola_peticiones, item)   # D46
    if evento_parada_visual.is_set():   # segundo corte, entre drenaje y cálculo
        return
    clave, peticion = item                 # D76: ClaveVisual, transportada
    paquete = calcular_paquete(peticion)   # UN PaqueteVisual por época entera
    cola_paquetes.put((clave, paquete))    # sin interpretarla (D47d)
```

`calcular_paquete` produce **un solo paquete por época**, con el Grad-CAM de todos los modelos y los feature maps del seleccionado. La unidad de trabajo es el **enjambre completo**, no la celda suelta (D41b): publicar celda a celda dejaría durante unos milisegundos unas celdas en la época nueva y otras en la vieja, que es la comparación descontrolada que §5.2 y D23 existen para impedir.

Quien aplica el paquete al dict de cada modelo es el **hilo principal**, en `app.procesar_paquetes()`, drenada desde el render loop de `main.py` junto a `procesar_eventos()` — no el hilo visual, y no Dear PyGui consumiendo eventos sueltos. El criterio de aplicación es la **clave completa `(token, paquete.epoca)`**: se aplica el paquete cuya clave coincide con la de la última petición publicada, y todos los demás se cuentan y se descartan sin mirarlos (D57, D63). **El token solo no basta**, y por eso la clave lleva las dos mitades: el token no cambia de una época a otra, así que un paquete de una época anterior lo pasaría y se aplicaría con el caché de épocas efectivas de la época siguiente, rotulando las imágenes con una época que no es la suya. El razonamiento completo, en `PROGRESO.md` (D63).

> ⚠️ **Corregido — D41, D45–D47 (§4.2.c.1, §4.2.c.2). Un paquete por época, no un evento por celda.** El pseudocódigo original esperaba una señal (`señal_epoca`) y publicaba una tupla por modelo —`('grad_cam', id, heatmap)`, `('feature_maps', id, mapas)`— en una única `cola_ui` que Dear PyGui consumía en el render loop. Nada de eso queda en pie: no hay señal, porque el hilo principal **publica una petición autocontenida** y el visual la espera bloqueado en `get()`; no hay una cola sino **dos**, `cola_peticiones` y `cola_paquetes`, ambas transportando tuplas `(token, …)`; y el hilo visual **no escribe en ninguna estructura de la aplicación**, ni siquiera en una cola de eventos de UI — devuelve un `PaqueteVisual` inmutable y es el hilo principal quien lo aplica.
>
> **Por qué el descarte vive en el consumidor.** El hilo drena la cola quedándose solo con la petición más reciente y tira el resto en una sola pasada (D46). Una petición vieja no es trabajo pendiente: es información caducada, porque describe "el estado que hay que mostrar ahora". Si cada publicador decidiera si la suya merece la pena, la política quedaría repartida por varios archivos, y además el publicador no sabe si el hilo está ocupado.

> ⚠️ **Corregido — D75 y D76 (§4.3.b). Lo que viaja por las colas ya no es el
> token.** El párrafo de arriba llama "clave completa" a `(token, paquete.epoca)`
> y describe el mecanismo hasta `8cbb1b8`. Hoy la clave es
> **`visualizador.ClaveVisual`**, un `NamedTuple` de **tres** campos —token,
> época del **enjambre** y `modelo_seleccionado`— que viaja **entera** de ida y
> de vuelta, y el hilo visual **la transporta sin interpretarla**: la
> desempaqueta, la reenvía con el paquete y, como mucho, la imprime en un aviso.
>
> El razonamiento del párrafo **sigue siendo válido y por eso no se borra**: el
> token solo no basta, porque no cambia de una época a otra y un paquete
> atrasado se aplicaría con el caché de épocas efectivas de la época siguiente.
> Lo que cambia es **de dónde sale** la clave con la que se compara. Antes se
> **reconstruía** en `app.procesar_paquetes`; ahora se **compara la que volvió**.
> Esa reconstrucción, y el hecho de que la clave se construyera en **dos sitios**
> que había que acordarse de sincronizar, es lo que rompió el canal visual
> entero — `PROGRESO.md`, **I20**, cerrada en `28faa2e`.
>
> **D75** es el tercer campo, `modelo_seleccionado`, y **no se puede inferir**
> de los otros dos: un cambio de selección no mueve ni el token ni la época.
> ⚠️ No confundir esta clave con la de **repintado** de D73 — ver la tabla
> comparativa en §7.2.
>
> ⚠️ **Actualizado — D108 (§4.6) y D114 (§4.5).** La clave tiene hoy **cuatro**
> campos, `ClaveVisual(token, epoca, modelo_seleccionado, imagen_idx)`: el índice
> del carrete hace que cambiar de imagen publique una petición (D108), y `epoca`
> ya no es la del entrenamiento sino la **inspeccionada** del motor (D114), que en
> RUNNING coincide con ella.

### 13.4 Arquitectura de hilos

> ⚠️ **Sección nueva — auditoría previa a Etapa 4, decisiones D19, D20, D21.**

Dos hilos, con responsabilidades disjuntas:

**Hilo de entrenamiento (D19)**. Llama `avanzar_enjambre` época a época. No se trocea el entrenamiento dentro del render loop de `main.py` — eso exigiría refactorizar `paso_modelo` (`enjambre.py`), código verificado y cerrado en Milestone 3 y del que además depende `benchmark.py`. El único cambio a `paso_modelo` es un parámetro opcional `evento_parada` (un `threading.Event`) que se consulta entre batches del bucle de entrenamiento y aborta la época en curso si está señalado. Con eso, "Detener" responde en ~112 ms en CPU en vez de esperar a que termine la época-modelo completa en curso (~17.6 s medidos para A3/Fashion-MNIST). Una época abortada no se anexa al historial; los pesos quedan a medio camino del optimizador y, al presionar "Continuar", esa época se reinicia desde el principio — coste pedagógicamente irrelevante, ya documentado en Milestone 3.

**Hilo visual (D20, D21)**. Calcula Grad-CAM y feature maps para las celdas de Panel 1. **Nunca toca la red que se está entrenando.** Reconstruye una instancia nueva de `TalleCNN(arquitectura)`, le carga el `state_dict` del snapshot correspondiente (§7.5, D22) y la deja en `.eval()`. Hay dos razones concretas para esto, no una cuestión de higiene general:

1. **Contaminación de BatchNorm.** `paso_modelo` (`enjambre.py:270`) llama `red.train()` y mantiene la red en modo entrenamiento durante toda la fase de train de la época — `red.eval()` solo se activa después, para la fase de test (`enjambre.py:306`). Si el hilo visual hiciera un forward directamente sobre esa misma instancia mientras está en `.train()`, y el modelo tiene `usar_bn=True` (las capas `nn.BatchNorm2d` se insertan en `modelo.py:62`), ese forward actualizaría `running_mean`/`running_var` de las BatchNorm con las estadísticas de una sola imagen del carrete — contaminando las estadísticas que el modelo usa para inferencia real, de forma silenciosa e irreversible.
2. **Contaminación de `.grad`.** Un Grad-CAM calculado con `.backward()` completo (la implementación original de §7.2, ya corregida por D21) escribe gradientes en `.grad` de todos los parámetros de la red. Si eso ocurre en la ventana entre `optimizador.zero_grad()` (`enjambre.py:280`) y `optimizador.step()` (`enjambre.py:291`) del hilo de entrenamiento — perfectamente posible, porque los dos hilos corren en paralelo sin coordinación explícita sobre esa ventana —, el `.step()` subsiguiente aplicaría una actualización de pesos corrompida por gradientes que no vienen del batch de entrenamiento, sin lanzar ningún error. D21 elimina este modo de fallo por construcción: `torch.autograd.grad(logit_c, activaciones)` devuelve el gradiente respecto a las activaciones capturadas por `register_forward_hook`, sin tocar `.grad` de ningún parámetro, así que ya no importa si el hilo visual se solapa con `zero_grad → step` — no hay `.grad` que ensuciar.

Por eso el hilo visual solo lee: consume snapshots (copias en CPU) y **no escribe en ninguna estructura de la aplicación** — ni en el dict de un modelo, ni en `estado_actual`/`estados.app`. Publica un `PaqueteVisual` **inmutable** en `cola_paquetes`, como tupla `(token, paquete)`, y ahí se acaba su responsabilidad. El hilo principal drena esa cola en `app.procesar_paquetes()` desde el render loop de `main.py`, y es la única sección que escribe `grad_cam_actual`, `grad_cam_epoca`, `feature_maps` y `feature_maps_epoca` — las dos épocas con el valor **efectivo por modelo**, no con la del paquete (§13.5).

> ⚠️ **Corregido — D76 (§4.3.b).** El párrafo de arriba dice que el paquete se
> publica "como tupla `(token, paquete)`". Es `(clave, paquete)`, con la
> `visualizador.ClaveVisual` de tres campos que el hilo recibió y **devuelve sin
> interpretar** — ver §13.3 y §7.2. Lo que la frase afirma de fondo, que el hilo
> visual **solo lee** y devuelve un resultado inmutable, no cambia: la clave
> también es un dato que el hilo transporta, no uno que use.
>
> ⚠️ **Actualizado — D108 y D114.** La clave ya no es de tres campos sino de
> **cuatro**; ver §13.3.

> ⚠️ **Corregido — D47 (§4.2.c.1). `cola_ui` no existe.** La versión original decía que el hilo visual escribía "únicamente en `cola_ui`" y que consumir esa cola en el render loop era lo que actualizaba la UI. Hay **dos** colas, no una, y el hilo visual escribe solo en la de vuelta: `cola_peticiones` va del hilo principal al visual, `cola_paquetes` del visual al principal. La distinción no es cosmética — el diseño anterior tenía al hilo visual empujando **fragmentos ya digeridos para la UI**, y el vigente lo tiene devolviendo un **resultado inmutable** que otro aplica, que es lo que hace cierta por construcción la frase "el hilo visual solo lee".

---

### 13.5 Ciclo completo de una petición visual

Una vuelta entera, desde que el hilo principal decide publicar hasta que las
celdas quedan escritas. Las cuatro fases ocurren en frames distintos: entre la
publicación y la aplicación pasa al menos un frame, y normalmente varios.

**1 — Cadencia (D54).** `app.sincronizar_peticion_visual()` corre una vez por
frame y calcula la clave `(estados.app.token_visual, estados.app.epoca)`. Si no
ha cambiado, vuelve sin hacer nada; si ha cambiado, la guarda en
`app._ultima_clave_visual` y llama a `app.solicitar_visual()`. La clave se
actualiza **siempre**, también cuando `solicitar_visual` aborta sin publicar por
carrete vacío (D52). Que la clave lleve el **token** y no solo la época es lo
que hace que "Reiniciar" republique: reiniciar devuelve la época a 0, que puede
ser el valor que ya había.

**2 — Ensamblado (D48, D51, D58).** `app.solicitar_visual()` recorre
`motor.modelos` y por cada uno liga `snapshots = modelo_dict["snapshots"].copy()`
— una **copia del ÍNDICE**, no de los pesos: los valores siguen siendo
referencias a los mismos `state_dict` ya clonados en CPU, así que la copia es un
puntero por snapshot y no duplica el enjambre. Sobre esa copia calcula la
**época efectiva** del modelo, `max(k for k in snapshots if k <= epoca)`, y lee
el `state_dict` correspondiente. La copia no es defensa opcional: el hilo de
entrenamiento inserta y borra claves en ese mismo diccionario mientras el
principal lo recorre (I14 y D58 en `PROGRESO.md`). Las épocas efectivas quedan
en `app._ultima_epoca_efectiva`, un dict `{modelo_id: epoca}` sobrescrito entero
en cada llamada (D51). La petición se publica como tupla
`(token_visual, PeticionVisual)` en `cola_peticiones`.

**3 — Cálculo.** El hilo visual, tal como describe §13.3.

**4 — Aplicación (D47, D57, D63).** `app.procesar_paquetes()` drena
`cola_paquetes` **entera** y aplica **un solo** paquete: aquel cuya
`(token, paquete.epoca)` es igual a la clave vigente. Antes de escribir nada
comprueba que todos los `resultado.id` estén en `_ultima_epoca_efectiva`; si
falta alguno **el paquete no se aplica**, se avisa por consola y se sigue, para
no dejar unas celdas en una época y otras en otra.

> ⚠️ **Corregido — D75 y D76 (§4.3.b). Las cuatro fases siguen siendo las
> mismas; la clave, no.** Donde las fases 1, 2 y 4 dicen
> `(estados.app.token_visual, estados.app.epoca)`, `(token_visual,
> PeticionVisual)` y `(token, paquete.epoca)`, hoy hay una única
> **`visualizador.ClaveVisual(token, epoca, modelo_seleccionado)`**:
>
> - **Fase 1** la calcula con **tres** campos y la guarda en
>   `app._ultima_clave_visual`. El tercero, `modelo_seleccionado`, lo escribe
>   `app.seleccionar_modelo` desde el clic de §7.2 (D75), y sin él un cambio de
>   selección **no movería la clave**: el borde grueso saltaría de celda y el
>   canal visual no pediría nada.
> - **Fase 2** publica `(ClaveVisual, PeticionVisual)` en `cola_peticiones`.
> - **Fase 4** aplica el paquete cuya **clave que volvió con él** es igual a
>   `app._ultima_clave_visual`. **Ya no la reconstruye**, y ahí está el arreglo:
>   la reconstrucción se quedó con dos campos cuando la publicación pasó a tres,
>   ningún paquete volvió a aplicarse y las celdas se quedaron negras
>   (`PROGRESO.md`, **I20**, cerrada en `28faa2e`).
>
> ⚠️ **Actualizado — D108 y D114.** La firma de hoy es
> **`ClaveVisual(token, epoca, modelo_seleccionado, imagen_idx)`**: cuatro campos,
> con el índice del carrete (D108) y con `epoca` leída de la época
> **inspeccionada** del motor (D114). Los dos sitios de `app.py` que la construyen
> tienen que leer los cuatro campos de las mismas fuentes; si no, las dos claves no
> coinciden nunca y las celdas se congelan sin aviso.
>
> El resto de cada fase —la cadencia de D54, la copia del índice de snapshots de
> D58, el caché de épocas efectivas de D51, la guarda de ids de D63— **no
> cambia**. ⚠️ Y esta clave **no es** la de repintado de D73: ver §7.2.

**Qué escribe la aplicación**, por resultado e indexando `motor.modelos[id]`
(D25: `id` == índice):

| campo | valor |
|---|---|
| `grad_cam_actual` | el `ResultadoGradCAM` **entero** —no solo el array—, o `None` si la celda falló (D42) |
| `grad_cam_epoca` | `_ultima_epoca_efectiva[id]`, **siempre**, también en celda fallida |
| `feature_maps` | los mapas **solo** en el modelo seleccionado; `None` en todos los demás |
| `feature_maps_epoca` | `_ultima_epoca_efectiva[id]`, y **solo** en el seleccionado |

La época que se rotula es la **efectiva por modelo**, no `paquete.epoca`: un
modelo ya terminado se muestra congelado en su última época sana, y el rótulo
tiene que decir cuál es. En los modelos no seleccionados `feature_maps_epoca`
**no se toca**, porque con `feature_maps` a `None` su época no significaría
nada.

**Orden en el render loop (D56).** El frame se compone en dos tiempos: primero
se mueve el estado, después se pinta (D44). Dentro del primer tiempo el orden
también está fijado:

```python
while dpg.is_dearpygui_running():
    estados.actualizar_notificacion()
    app.procesar_eventos()              # mueve estados.app.epoca
    app.procesar_paquetes()             # aplica el paquete de la clave vigente
    app.sincronizar_peticion_visual()   # publica la siguiente, con la clave más fresca
    ui.sincronizar_controles()
    ui.sincronizar_notificacion()
    dpg.render_dearpygui_frame()
```

`procesar_paquetes()` va **después** de mover la época y **antes** de publicar la
siguiente petición; `sincronizar_peticion_visual()` va la **última** para que la
clave sea la más fresca del frame. Cambiar este orden no rompe nada
visiblemente: solo desfasa un frame lo que se aplica o lo que se publica.

> ⚠️ **Corregido — D118 y D119.** El bucle real tiene **una llamada antes** y
> **una después**, y el bloque de arriba omitía además `ui.sincronizar_celdas()`:
>
> ```python
> dpg.configure_app(manual_callback_management=True)   # tras create_context()
> ...
> while dpg.is_dearpygui_running():
>     dpg.run_callbacks(dpg.get_callback_queue())       # D118, la primera
>     estados.actualizar_notificacion()
>     app.procesar_eventos()
>     app.procesar_paquetes()
>     app.sincronizar_peticion_visual()
>     ui.sincronizar_controles()
>     ui.sincronizar_notificacion()
>     ui.sincronizar_celdas()
>     dpg.render_dearpygui_frame()
> app.cerrar()                                          # D119
> dpg.destroy_context()
> ```
>
> **D118**: sin la gestión manual, Dear PyGui ejecuta los callbacks en un hilo
> propio —medido: `Dummy-1` frente a `MainThread`—, en carrera con el bucle sobre
> el motor. Con ella, los callbacks se encolan y los ejecuta el bucle, en su
> hilo, **al principio** del fotograma para que ese mismo fotograma pinte su
> efecto. **Precio**: un callback lento congela el dibujo mientras corre; el
> caso real es Detener, que espera hasta `TIMEOUT_JOIN_HILO_S`. **D119**: el
> cierre se llama después del bucle, ver §13.6.

> **Omisión deliberada en `app.detener()`.** Es el único punto del programa
> donde este orden no se cumple, y está documentado en el propio código para que
> no parezca un descuido. `detener()` llama a `procesar_eventos()` **por la
> máquina de estados**, no por frescura: un `('terminado',)` publicado antes de
> morir el hilo hay que consumirlo mientras se sigue en RUNNING, porque
> `estados.converger()` solo transiciona desde ahí. El canal visual no tiene esa
> restricción —la comparación de clave es idempotente y el frame siguiente drena
> y publica—, así que `procesar_paquetes()` y `sincronizar_peticion_visual()`
> **no** se llaman ahí.

> ⚠️ **Instrumentación temporal — RETIRADA en `b429ca4` (§4.3.b).** Mientras el
> Panel 1 no dibujaba, cada paquete aplicado imprimía por consola una línea con
> la época y, por modelo, `cam_max_bruto` y `degenerada`. Estaba marcada en
> `app.py` como propia de §4.2.c.3.1 y su condición de retirada era que el panel
> la sustituyera; **se cumplió**, y desapareció. Quien busque una D61(2) en el
> código no la encontrará: no es que falte, es que cumplió.
>
> El aviso de **celdas fallidas SE QUEDA**, y es **permanente** por ahora: una
> línea por paquete con la época, los ids fallidos y los mensajes de error
> deduplicados.
>
> ⚠️ **Corregido — §4.3.c**: la frase original decía que en pantalla una celda
> fallida **no se distingue** de una que aún no ha recibido nada. Dejó de ser
> cierto. El **rótulo** las separa —`sin mapa` frente a `esperando`— y la
> **barra de estado** también: su mitad derecha no se pinta si no ha llegado
> nada y sale **magenta** si el mapa falló. El aviso de consola se queda porque
> lleva los mensajes de error, que la pantalla no muestra.

### 13.6 Cierre ordenado de los dos hilos

`app.cerrar()`, llamada desde `main.py` **después del bucle de dibujo** y antes
de `dpg.destroy_context()`, para los **dos** hilos. Las dos señales se emiten
**primero** y los dos joins van **después**:

> ⚠️ **Corregido — D119.** Antes de `9fac003` se registraba con
> `dpg.set_exit_callback()`. Con la gestión manual de callbacks (D118) el de
> salida se encola como cualquier otro, y la cola solo se vacía dentro del
> bucle, que al cerrar la ventana ya se ha roto: con D118 puesto y el registro
> antiguo, `app.cerrar()` no corría —medido antes de commitear, las líneas
> `[cierre]` no salían—, y no se notaba porque los dos hilos son daemon. D118 y
> D119 entraron juntos en `9fac003`, así que **ningún commit tuvo ese fallo**.
> Llamarla después del bucle no depende de que Dear PyGui ejecute nada.

1. `motor.evento_parada.set()` — no espera a nadie, así que el hilo de
   entrenamiento ya está saliendo del batch mientras ocurre el paso 2.
2. `visualizador.detener_hilo_visual(config.TIMEOUT_JOIN_VISUAL_S)` — parada
   doble: `evento_parada_visual` más la píldora envenenada (§13.3, D45).
3. `motor.hilo.join(timeout=max(0.0, config.TIMEOUT_JOIN_HILO_S - transcurrido))`
   — con lo que **quede** del presupuesto, contado **desde el `set()` del paso
   1**, no desde el join.

Ese orden es lo que hace que el peor caso sea ~2 s y no ~4: los dos timeouts se
**solapan** en vez de sumarse. Mover el `set()` debajo del paso 2 restauraría la
suma sin que nada falle visiblemente — el cierre solo sería el doble de lento.

**Son dos constantes de timeout y no una** porque los perfiles de coste no se
parecen. `TIMEOUT_JOIN_VISUAL_S = 0.5`: el hilo visual solo puede estar dentro
de `calcular_paquete`, ya que el `Event` corta entre el drenaje y el cálculo.
`TIMEOUT_JOIN_HILO_S = 2.0`: el de entrenamiento puede estar desmontando los
workers del `DataLoader`, que es un orden de magnitud distinto (I12 en
`PROGRESO.md`). `cerrar()` imprime los dos tiempos reales, el total, y los
contadores del canal visual — peticiones descartadas por el hilo y paquetes
descartados por clave no vigente.

**Vitalidad (D60).** Mientras la aplicación está activa, `procesar_paquetes()`
comprueba en cada frame que el hilo visual siga vivo y, si no lo está, notifica
`MSG_VISUAL_DETENIDA` y lo dice por consola **una sola vez**. Un hilo visual
muerto no tiene ningún síntoma —la interfaz responde, el entrenamiento sigue y
las celdas simplemente se congelan—, así que el silencio hay que romperlo
explícitamente. `cerrar()` desactiva esa vigilancia **antes** de parar nada,
para que la parada ordenada no dispare el aviso.

---

## 14. ESTRUCTURA DE DATOS GLOBAL

> ⚠️ **Nota de estado real (auditoría previa a Etapa 4).** Esta sección
> describe la estructura de datos objetivo. El estado real hoy es mucho
> más pequeño: `estados.EstadoApp` (`estados.py:28-39`) tiene **7 campos**
> — `estado, epoca, epocas_max, dataset, dispositivo, max_modelos,
> notificacion_texto/notificacion_hasta` — y ninguno de los otros campos
> de este esquema existe todavía en producción. En particular, **la lista
> `modelos` no vive en ningún contenedor de producción**: `generar_enjambre()`
> se llama solo desde `benchmark.py` y bloques `if __name__ == "__main__":`
> (ver §16), nunca desde `main.py`/`ui.py`/`estados.py`. **D24** (Etapa
> 4.0) crea el módulo de orquestación que posee `modelos` junto con
> dataset activo, carrete, `modulo_activo`, `imagen_activa_idx` y semilla;
> `estados.py` sigue sin importar `torch` y conserva solo estado y
> transiciones de UI. Hasta que exista ese módulo, el esquema de abajo es
> aspiracional, no descriptivo.

```python
# Configuración global
dataset_activo:     str          # 'fashion_mnist'|'mnist'|'emnist_letters'|'svhn'
split_train:        float        # 0.70..0.90
semilla:            int          # visible en barra global
dispositivo:        str          # 'cpu'|'cuda'
cap_enjambre:       int          # 4 (cpu) | 8 (gpu)

# Datos
datos_train:        DataLoader
datos_test:         DataLoader
n_clases:           int          # 10 | 26
forma_entrada:      tuple        # (C, H, W)

# Carrete de clases
imagenes_carrete:   list[Tensor]  # una por clase, forma_entrada
etiquetas_carrete:  list[str]     # nombre de cada clase
imagen_activa_idx:  int           # índice en imagenes_carrete

# Módulo activo
modulo_activo:      str          # 'kernel'|'filtros'|'profundidad'|'pooling'|'variantes'

# Estado
estado:             str          # 'IDLE'|'RUNNING'|'PAUSED'|'CONVERGED'
epoca_actual:       int
max_epocas:         int
mostrar_curvas_test: bool

# Enjambre
modelos: list[{
    id:             int,
    etiqueta:       str,          # e.g. "kernel 5×5", "filtros ×2", "V0: base"
    color:          tuple,        # (R, G, B) 0–255
    arquitectura:   dict,         # parámetros completos de la red
    red:            nn.Module,
    optimizador:    optim.Adam,
    usar_aug:       bool,         # flag del modelo, solo relevante en Variantes;
                                  # sin efecto sobre la arquitectura
    historial:      list[dict],   # {epoca, J_train, J_test, accuracy_test, accuracy_train, tiempo_epoca_s}
    estado:         str,          # 'activo'|'convergido'|'divergente'|'no_convergido'
    epoca_final:    int|None,
    motivo:         str|None,     # None|'explosion'|'nan'|'sin_memoria'
    contador_conv:  int,
    n_params:       int,          # calculado al crear el modelo, fijo
    snapshots:      dict[int, dict],  # {epoca: state_dict} para slider temporal

    # Visualización (actualizados por hilo asíncrono)
    grad_cam_actual:    gradcam.ResultadoGradCAM|None,  # el objeto ENTERO
    grad_cam_epoca:     int,              # época del último Grad-CAM calculado
    grad_cam_recibido:  bool,             # D74: ¿ha llegado ALGÚN paquete para
                                          # esta celda en esta vida del enjambre?
    feature_maps:       list[np.ndarray]|None,  # uno por bloque Conv (1 a 3)
    feature_maps_epoca: int,              # época de los mapas dibujados
    imagen_rec:         np.ndarray|None, # solo si AE activo
}]

modelo_seleccionado:  int|None    # índice en modelos[]
modelo_hover:         int|None

# Notificación
notificacion: {texto: str, tiempo_inicio: float, duracion: float}

# Hilo asíncrono de visualización (D41, D45-D50)
# Las tres primeras viven en visualizador.py; token_visual, en estados.EstadoApp.
cola_peticiones:      queue.Queue          # (clave: ClaveVisual, peticion: PeticionVisual)
cola_paquetes:        queue.Queue          # (clave: ClaveVisual, paquete: PaqueteVisual)
evento_parada_visual: threading.Event
hilo_visual:          threading.Thread|None
token_visual:         int                  # monótono, arranca en 0
```

> ⚠️ **Añadido — D74 (§4.3.b): `grad_cam_recibido`.** Es lo que distingue **"aún
> no ha llegado nada"** —celda en **negro**— de **"esta celda falló"** —imagen
> **limpia**—, los estados (1) y (2) de D74 en §7.2. **No se deduce de
> `grad_cam_epoca`**: el valor inicial de la época es **0**, así que una celda
> que falla en la época 0 daría exactamente el mismo cero que una que todavía no
> ha recibido nada, y las dos se pintarían igual — diciéndole al estudiante
> "avería" donde solo hay "espera", o al revés.
>
> Nace en `False` en `enjambre._crear_modelo` y lo pone en `True`
> `app.procesar_paquetes` al aplicar un paquete, **también en la celda
> fallida**: que el paquete **llegara** es un hecho aunque el mapa no se pudiera
> calcular, y son dos cosas distintas. Se consume como el argumento `calculado`
> de `visual.rgba_celda`. Con él, el diccionario de modelo **pasa de 19 claves a
> 20** en producción (`8b3e928`).
>
> ⚠️ **Corregido — `usar_aug` (I22, cerrada).** Este bloque declaraba **19**
> claves y `enjambre._crear_modelo` construía **20**: faltaba `usar_aug`,
> ausente de esta sección desde que entró en el código con **`9064e7e`**
> (Etapa 3, §3.3). Ya está declarada arriba, entre `optimizador` e `historial`,
> que es su posición en el diccionario real. **El recuento queda cerrado en 20**
> — comprobado en las dos direcciones: ninguna clave del código falta aquí, y
> ninguna de aquí sobra en el código.
>
> **Se añade en un commit de documentación PROPIO y citando `9064e7e`**, no de
> rebote en el cierre de una subtarea de dibujo: colarla allí habría dicho que
> `usar_aug` se documentó al pintar la rejilla, y la **distancia entre cuándo
> entró la clave y cuándo se documentó** es justamente el dato que I22 registra.

> ⚠️ **Corregido — el TIPO de `grad_cam_actual` estaba mal.** Decía
> `np.ndarray|None`, y es **falso**: el campo guarda el
> **`gradcam.ResultadoGradCAM` entero**, no el array. Lo confirman tres sitios
> independientes — §13, que describe el ciclo del paquete;
> `ui.sincronizar_celdas`, que **lanza `RuntimeError`** si no encuentra un
> objeto con `.cam`; y `visualizador.ResultadoModelo`, cuyo docstring explica
> que anida el resultado entero **para no duplicar el contrato de gradcam.py en
> dos sitios**.
>
> ⚠️ **HAY DOS NIVELES DE `.cam` ANIDADOS, y eso es lo que hace fácil el
> error.** `app._aplicar_paquete` escribe `modelo_dict["grad_cam_actual"] =
> r.cam`, y esa línea leída sola parece guardar el array. No lo hace: `r` es un
> `visualizador.ResultadoModelo` cuyo campo `cam` contiene el
> `ResultadoGradCAM`, y el array vive un nivel más abajo, en `r.cam.cam`. Quien
> "arregle" esa línea a `r.cam.cam` deja sin `clase_predicha` ni `prob` al
> rótulo de §4.3.c. Lo cubre **V7** de `experimentos/verificar_43b_motor.py`
> (**I23**), que comprueba el contrato **por atributos y no por `isinstance`.
>
> **Cuando la celda falla no hay objeto a medias**: el campo queda entero a
> `None` (D42), así que una celda fallida no tiene predicción que rotular.

> ⚠️ **ESTA SECCIÓN ARRASTRÓ DOS DEFECTOS A LA VEZ**, y conviene saberlo antes
> de fiarse de ella: una clave **sin declarar** (`usar_aug`, desde Etapa 3) y un
> **tipo equivocado** (`grad_cam_actual`). Ninguno de los dos falla: una
> estructura declarada mal **no revienta, solo miente**, y lo único que hace es
> que quien lea esta sección para escribir contra el diccionario de modelo se
> lleve una respuesta incorrecta — lo que ya costó un turno entero de trabajo
> con la §14 en la mano.
>
> **Regla que sale de ahí: cuando se toque el diccionario de modelo, se toca
> esta sección EN EL MISMO COMMIT.** No hay ningún mecanismo que avise de que se
> han separado, y las dos veces que se separaron hicieron falta una auditoría y
> un fallo para descubrirlo.

> ⚠️ **Corregido — D43 (§4.2.a).** Los campos `feature_maps_conv1` y
> `feature_maps_conv2` de este bloque asumían dos bloques Conv fijos, lo que
> contradice D26: `len(arquitectura["filtros"])` va de 1 (A0/A1) a 3 (A4/A5).
> Sustituidos por una única lista `feature_maps` de longitud variable. Se añade
> `feature_maps_epoca`, hermano de `grad_cam_epoca`: al rebobinar con el slider
> temporal (§4.5) hay que poder saber de qué época son los mapas dibujados, no
> solo el mapa de calor.
>
> ⚠️ **Corregido — D41, D45–D50 (§4.2.c.1, §4.2.c.2). Deuda saldada: el hilo
> ya existe y su forma está fijada.** El bloque `# Hilo asíncrono` declaraba
> `cola_ui`, `hilo_visual` y `señal_epoca`. De los tres sobrevive uno. Lo que
> hay:
>
> - **Dos colas, no una** (D46). `cola_peticiones` lleva tuplas
>   `(token, PeticionVisual)` del hilo principal al visual;
>   `cola_paquetes` lleva `(token, PaqueteVisual)` de vuelta. **Ninguna tiene
>   límite**: una cola acotada bloquearía al publicador, y el publicador es el
>   hilo de entrenamiento (modelo PUSH). El crecimiento lo controla el
>   **drenaje del consumidor**, no una capacidad máxima.
> - **No hay `señal_epoca`** (D41). El hilo principal no despierta a nadie:
>   ensambla una petición **autocontenida** —arquitectura, referencia al
>   `state_dict` del snapshot, imagen, clase objetivo, id de modelo, época— y
>   la publica. Eso elimina por construcción el ciclo de imports
>   `app ↔ visualizador` y la carrera con `_purgar_snapshots_posteriores`.
> - **La parada es doble** (D45): `evento_parada_visual` (un
>   `threading.Event`) **más** una píldora envenenada (`None` en
>   `cola_peticiones`). Hacen falta las dos — un `set()` no despierta a un
>   hilo bloqueado en `get()` sin timeout, y la píldora sola no corta el
>   cálculo de una petición ya tomada.
> - **La clave viaja FUERA de los `NamedTuple`** (D47d), en la tupla que los
>   envuelve, para que el hilo pueda devolverla sin interpretarla. El **token**
>   que la encabeza es un entero monótono que **vive en `estados.EstadoApp`**
>   (D50), y lo incrementan `app.regenerar_enjambre()` y `estados.resetear()`.
>   El hilo principal aplica un paquete solo si la **clave que volvió con él**
>   coincide con la de la última petición publicada (D57, D63) — ver §13.5.
>
>   ⚠️ **Actualizado — D75 y D76 (§4.3.b).** Lo que viaja por las dos colas
>   **ya no es el token suelto**: es `visualizador.ClaveVisual`, un `NamedTuple`
>   de **tres** campos —token, época del **enjambre** y `modelo_seleccionado`—.
>   El texto de arriba decía que el token era "una de las **dos mitades**" de
>   una clave `(token, paquete.epoca)` **reconstruida** al comparar; esa
>   reconstrucción **ya no existe**, y su desaparición es el arreglo de **I20**.
>   No confundir esta clave con la de **repintado** de D73, que vive en
>   `ui.sincronizar_celdas` y lleva la época **del mapa de ese modelo** — ver la
>   tabla comparativa en §7.2.
>
>   ⚠️ **Actualizado — D108 y D114.** Hoy son **cuatro** campos: se añade el
>   índice del carrete, y la época es la **inspeccionada** del motor. Ver §13.3.
> - **El hilo no escribe en el dict de modelo** (D47). Devuelve un paquete
>   inmutable y lo aplica el hilo principal en `app.procesar_paquetes()`.

---

## 15. STACK TECNOLÓGICO Y ORGANIZACIÓN DE ARCHIVOS

### 15.1 Dependencias

```yaml
# environment.yml
name: tallecnn
channels:
  - pytorch
  - nvidia
  - conda-forge
  - defaults
dependencies:
  - python=3.11
  - pytorch>=2.0
  - torchvision>=0.15
  - pytorch-cuda=12.1
  - numpy>=1.24
  - pillow>=9.0
  - pip
  - pip:
    - dearpygui>=1.11
```

Sin dependencias adicionales de ML. PyTorch provee todo: redes, optimizadores, DataLoaders, Grad-CAM via hooks.

> ⚠️ **Corregido — §4.2.c.2. Copiado del `environment.yml` real de la raíz.**
> El bloque anterior había envejecido en tres puntos: faltaba el canal
> `nvidia`, faltaba el pin `pytorch-cuda=12.1`, y `dearpygui` figuraba como
> dependencia **conda** cuando en el archivo real va bajo `pip:`. Los tres
> importan para reproducir el entorno: sin el canal `nvidia` y sin el pin de
> `pytorch-cuda`, el solver puede traer una compilación de PyTorch sin CUDA
> en una máquina que sí tiene tarjeta.
>
> **Advertencia sobre lo que este archivo reproduce.** Los rangos son
> abiertos (`pytorch>=2.0`, `torchvision>=0.15`, `numpy>=1.24`,
> `pillow>=9.0`), así que reproduce la **intención**, no el entorno: la
> misma receta resolvió **torch 2.5.1** y **torchvision 0.20.1** al crear el
> entorno en la Victus. Pendiente registrado en `PROGRESO.md`: fijar las
> versiones con `conda env export --from-history` desde la máquina primaria.

### 15.2 Organización de archivos

```
/TalleCNN
├── environment.yml
├── main.py                  (punto de entrada, bucle Dear PyGui)
├── config.py                (variables globales, paletas de color, constantes)
├── datos.py                 (descarga, normalización, DataLoaders, carrete)
├── modelo.py                (definición nn.Module, inicialización, forward)
├── enjambre.py              (generación del enjambre por módulo, step de entrenamiento)
├── gradcam.py               (hooks de activación/gradiente, cálculo de CAM)
├── visual.py                (renderizado Dear PyGui: paneles, carrete, feature maps)
├── ui.py                    (controles DOM: barra global, pestañas, Panel 3)
├── estados.py               (máquina de estados, transiciones, notificaciones)
├── benchmark.py             (batería de medición de costo — §3.5, re-ejecutable)
├── benchmark_reporte.md     (salida legible de benchmark.py, versionada)
└── assets/
    └── logo_tallecnn.png
```

`benchmark.py` no estaba previsto en la spec original: se añadió en §3.5 como archivo **permanente**, no como script temporal, porque §3.7 lo vuelve a correr para recalibrar y Etapa 6 lo correrá en la segunda máquina. Es parametrizable por línea de comandos (`--fases`, `--dispositivo`) y produce dos salidas en la raíz: `benchmark_resultados.json` (datos crudos, ignorado por git) y `benchmark_reporte.md` (tablas legibles, versionado). No forma parte de la aplicación: ningún módulo de producción lo importa.

### 15.3 Notas de portabilidad

- `torch.cuda.is_available()` detecta GPU en Linux y Windows sin cambios de código.
- Los paths de caché de datasets usan `pathlib.Path` para compatibilidad cruzada.
- Dear PyGui funciona igual en Pop!_OS y Windows; no requiere servidor gráfico separado.
- El `environment.yml` con canal `pytorch` instala los binarios CUDA correctos en ambos SO cuando hay GPU disponible.
- En WSL2 (Windows), la GPU es accesible si el driver de NVIDIA para WSL2 está instalado (≥ 470.76). Se documenta en el README del proyecto.

### 15.4 Requisitos de desarrollo y de ejecución

> ⚠️ **Sección nueva — §4.2.c.2.** La spec no distinguía las dos cosas, y son distintas: lo que hace falta para **trabajar en** TalleCNN no es lo que hace falta para **usarlo**. La segunda lista es la que importa para llevarlo a un aula.

**Para desarrollar** hacen falta, además de lo de ejecución: `conda` con el entorno `tallecnn` creado desde `environment.yml`; `git`; los datasets ya en caché local (`datos/`), porque la primera descarga es lenta y no siempre hay red en el sitio donde se trabaja; y **una GPU concreta e identificada para cualquier medición de tiempo** — los números de `benchmark_reporte.md` y de los arneses no son comparables entre máquinas, así que toda cifra debe registrarse junto al hardware que la produjo. Los arneses de `experimentos/` son **parte del desarrollo, no del producto**: verifican decisiones, no funcionalidad de usuario, y no se distribuyen.

**Para ejecutar** basta con Python 3.11 y cinco paquetes: `torch`, `torchvision`, `dearpygui`, `numpy`, `pillow`. Ni `git`, ni `conda`, ni los arneses, ni el directorio `experimentos/`.

**Umbral 1 — CORRE: CPU, con los módulos RECORTADOS.** TalleCNN funciona sin GPU. Lo que cambia no es la velocidad, es **cuánto del fenómeno se ve**: `config.max_modelos_enjambre` devuelve **4 en CPU y 8 en GPU**, y ese cap no recorta un enjambre genérico, recorta el diseño experimental de dos módulos.

- **Variantes (§6.5)** es un factorial 2³ de tres toggles independientes (AE, BN, DataAug). Con cap 4 se entrenan V0–V3 —la base y cada toggle **aislado**— y **no se entrenan V4–V7**, que son justamente las **interacciones**. El alumno ve **medio factorial**, y la mitad que falta es la que el módulo existe para enseñar: el propio §6.5 dice que abandona el principio de una sola variable precisamente "para estudiar las interacciones entre técnicas de regularización".
- **Profundidad (§6.3)** tabula seis arquitecturas, A0–A5. En CPU se muestran hasta 4, así que **se pierden dos de los seis niveles**.

Los dos hechos ya están en §6.3 y §6.5; lo que faltaba era decirlos **como requisito**, en un solo sitio y con su consecuencia pedagógica declarada.

**Umbral 2 — CORRE COMPLETO: GPU con CUDA operativo.** Cap de 8, factorial completo de Variantes y los seis niveles de Profundidad.

**La VRAM NO es el umbral, y está medido.** El límite es el cap por dispositivo, no la memoria, y hay dos medidas independientes que lo sostienen: **§3.5 Fase 4.2** midió el **peor caso completo** —8 modelos, SVHN, con AE— en **0.111 GB reservados**, y concluye que cabría en una tarjeta de **2 GB**; **§3.5 Fase 4.4** midió, por otra vía, un enjambre de 4 modelos ocupando el **0.42% de la VRAM** (49 MB de 11.63 GB). Se deja escrito aquí para que nadie vuelva a suponer que hace falta una tarjeta grande: no hace falta.

**Limitación conocida: la detección de dispositivo no distingue una GPU sana de un driver a medias.** `config.detectar_dispositivo()` decide únicamente por `torch.cuda.is_available()`. Observado en la Victus el **2026-08-30**: `nvidia-smi` falla con `Driver/library version mismatch` (NVML 595.84) **mientras `torch.cuda.is_available()` devuelve `True`** y nombra correctamente la tarjeta. NVML roto y API de CUDA respondiendo es un estado a medias que la app no puede ver.

El modo de fallo que importa es el otro lado del mismo problema: **si la detección cae a `"cpu"` por cualquier motivo, TalleCNN no falla** — arranca, entrena y dibuja, con **la mitad del enjambre y en silencio**. Hoy el cap efectivo solo se imprime por consola al arrancar el motor, que es donde un alumno no mira. Que la interfaz lo muestre es trabajo de **Etapa 5** y **no se decide aquí**; queda declarado como limitación.

---

## 16. NOTAS TÉCNICAS

- **Grad-CAM vs. GradCAM++**: se implementa Grad-CAM estándar (Selvaraju et al., 2017). GradCAM++ es marginalmente mejor para objetos múltiples; no justifica la complejidad adicional en el contexto pedagógico.
- **Hooks de PyTorch**: ⚠️ **corregido — D21 (auditoría previa a Etapa 4)**. `register_forward_hook` para capturar activaciones de la última capa Conv del encoder, sin modificar el forward del modelo. Los gradientes **no** se capturan con `register_full_backward_hook` + `.backward()` como decía la versión original de esta nota: se usan con `torch.autograd.grad(logit_c, activaciones)`, dirigido, que no escribe en `.grad` de ningún parámetro de la red — imprescindible porque el hilo visual puede correr mientras el hilo de entrenamiento está en medio de `zero_grad → step` sobre esa misma red (§13.4, D19/D20). En modelos con AE activo, el hook se registra sobre la última Conv del encoder, no sobre ninguna capa del decoder. ⚠️ Ver también D33 (§7.2, §4.1.a): la pseudocódigo del cálculo del CAM que sigue al hook tiene cuatro errores adicionales (broadcasting, `mode` de `F.interpolate`, normalización, forma de `logit_c`), corregidos en `gradcam.py`.
- **Grad-CAM en A0 (sin MaxPool)**: la arquitectura A0 tiene Conv(8) sin pooling; la salida de la capa Conv es 28×28 (no 14×14). El upsampling bilinear de 28×28 a 28×28 es una operación identidad (`F.interpolate` con `align_corners=False`). El resultado es correcto; verificar en implementación que no se introduce artefacto de interpolación.
- **Normalización del heatmap por modelo**: cada Grad-CAM se normaliza independientemente a [0,1]. Esto permite comparar la estructura del mapa entre modelos, aunque no la magnitud absoluta de los gradientes. Advertido al alumno mediante tooltip (§7.2).
- **Feature maps en inferencia**: calculados con `torch.no_grad()` para no contaminar los gradientes del entrenamiento.
- **Colormap en Dear PyGui**: `viridis` y `inferno` se implementan como LUT (look-up table) de 256 colores precalculada al inicio, aplicada con numpy vectorizado sobre el array del feature map.
- **Separación de responsabilidades**: `modelo.py` no conoce la UI; `visual.py` no modifica el estado del modelo; `estados.py` es la única fuente de verdad sobre transiciones.
- **Reproducibilidad**: `torch.manual_seed(semilla)` + `torch.cuda.manual_seed_all(semilla)` antes de crear cualquier modelo del enjambre. El DataLoader usa `worker_init_fn` con semilla derivada para reproducibilidad en multi-proceso.
- **`CONV_J_UMBRAL` en config.py**: constante de convergencia **calibrada en §3.7: 0.015**. El rango documentado originalmente aquí (5e-4 a 2e-3) resultó bajo por un factor de 7.5x a 30x: con ninguna combinación de ese rango convergía ningún modelo en 30 épocas. La calibración final (§3.7, PROGRESO.md) se validó sobre tres combinaciones módulo×dataset y el criterio de aceptación: que **todo modelo del módulo Filtros marcado 'convergido' en Fashion-MNIST tenga `accuracy_test >= 0.80`**. ⚠️ Corregido en §3.4 (D11): el criterio original — "que ningún modelo marque convergencia antes de la época 10" — es vacío, porque la convergencia más temprana posible es exactamente la época 10 sea cual sea el umbral (dos medias móviles de ventana 5 exigen 6 épocas de historial, más 5 épocas consecutivas). Un criterio de calibración debe discriminar sobre la *calidad* del modelo convergido, no sobre el instante. ⚠️ **Escala efectiva** (D15): por el telescopaje de las medias móviles solapadas, `cond1` equivale a `|J[t] − J[t−5]| < 5·CONV_J_UMBRAL`. El umbral real con el valor calibrado es 5 × 0.015 = **0.075 sobre 5 épocas**, no por época. `CONV_TOL_ACC` NO se calibró en §3.7 (ver PROGRESO.md): en las corridas de calibración y validación, la condición que controla resetó el contador de convergencia solo una vez en total, así que se mantiene en su valor por defecto sin evidencia que lo respalde sobre otro dentro del rango 0.0025–0.01.

---

## 17. DECISIONES ABIERTAS PARA IMPLEMENTACIÓN

Registradas aquí para resolución durante el desarrollo, tras benchmarking real:

> §3.5 ya aportó los datos para cuatro de estas decisiones. **Ninguna se cierra aquí**: se anota debajo de cada una la sección de `benchmark_reporte.md` que la alimenta.

- **Número exacto de modelos por módulo en CPU**: la cap de 4 es estimada. Verificar con benchmarking tras configurar el entorno conda. Si Fashion-MNIST con A3 tarda más de 5 minutos por época en CPU, reducir cap a 2–3.
  - *Datos: §3.5 Fases 1 y 4.3, y la tabla de proyección.* El disparador de la spec (">5 min/época") no se cumple: A3 tarda 17.6 s/época en CPU. Pero el enjambre completo de Filtros son 81 min a 50 épocas. El coste **no escala con `n_params`** (A2 con 9 098 parámetros cuesta más que A0 con 62 810), así que la cap no puede decidirse por tamaño de modelo.
- **Estrategia de paralelismo del enjambre**: `torch.multiprocessing` (un proceso por modelo) vs. entrenamiento secuencial con gestión manual de memoria. Decidir tras medir overhead de `mp.spawn` vs. ganancia de paralelismo real.
  - *Datos: §3.5 Fase 4.4.* Un enjambre de 4 modelos ocupa el **0.42% de la VRAM** (49 MB de 11.63 GB) y el bucle secuencial no añade overhead medible. Hay margen de sobra en memoria. **Advertencia**: el cuello medido es el `DataLoader`, no el cómputo; N procesos compitiendo por los mismos núcleos podrían no escalar. La comparación honesta es contra `num_workers=4` (Fase 4.1), que ya da ×2.48 en GPU sin cambiar la arquitectura del programa.
  - *§3.6 tomó la vía barata*: `num_workers` condicional por dispositivo (B02), que captura la ganancia de GPU sin tocar la arquitectura. La decisión sobre `torch.multiprocessing` **sigue abierta** y ahora debe medirse contra esa nueva línea base, no contra `num_workers=0`.
- **Batch size óptimo**: 64 como default. Si GPU tiene menos de 4GB VRAM, reducir a 32 para el módulo Variantes con 8 modelos simultáneos.
  - *Datos: §3.5 Fase 4.2.* **El disparador de VRAM es innecesario**: el pico con batch 256 es de 0.038 GB, y el peor caso completo (8 modelos, SVHN, AE) reserva 0.111 GB. Cabría en una tarjeta de 2 GB. Subir a 256 da ×1.30 en CPU y ×1.19 en GPU, a cambio de −2.1 pp de accuracy a igualdad de épocas (menos pasos de gradiente).
  - *§3.6 dejó el batch en 64 deliberadamente.* La ganancia es modesta y el costo en accuracy se acumularía sobre el que ya paga el recorte del train a 10 000. **Sigue abierta**: si tras la experimentación real hace falta más velocidad en CPU, esta es la siguiente palanca.
- **Estado adicional EVALUATING**: si durante el uso real se observa que el hilo de Grad-CAM introduce latencia perceptible que confunde al alumno sobre el estado del sistema, añadir un estado visual (no de la máquina de estados) que indique "calculando visualizaciones…".
- **Tamaño del carrete para EMNIST-Letters**: 26 imágenes pueden no caber horizontalmente en la franja del carrete a resolución estándar. Opciones: scroll horizontal, dos filas, o reducir tamaño de cada miniatura. Decidir en implementación según resolución mínima de pantalla objetivo.
- **Estrategia de snapshots para slider temporal**: ⚠️ **RESUELTA — D22, D23 (auditoría previa a Etapa 4); ver §7.5 para el detalle.** Se guarda `state_dict()` en cada época (`SNAPSHOT_CADA_N=1`, opción "cada época" sin muestreo) para todo el enjambre, con purga posterior a `epoca_final`; la opción (b) se descarta (recálculo desde snapshot es más simple que persistir visualizaciones) y la opción (c) también (D23: rebobinar solo el modelo seleccionado rompe la comparación controlada de §5.2). Alternativas originalmente listadas, ya cerradas:
  - *Datos: §3.5 Fase 6.2, medida exactamente en ese peor caso.* La arquitectura más pesada del enjambre son 271 005 parámetros = **1.03 MB por snapshot**; con `SNAPSHOT_CADA_N=5`, 50 épocas y 8 modelos, el total proyectado es **0.081 GB**. La premisa de la spec ("el consumo puede exceder la RAM disponible") **no se sostiene**: la opción (a) ya vigente sobra, y hasta guardar en cada época serían 0.4 GB.

### Candidatos para v1.1 (no implementar en v1.0)

- **Split train/val/test**: separar explícitamente un conjunto de validación (70%/15%/15%) para que la convergencia se decida sobre val y el test se consulte únicamente al finalizar. Lección pedagógica importante sobre la práctica real; anotada como limitación explícita de v1.0 (ver §2.1).
- **Matriz de confusión en Panel 4 para EMNIST-Letters**: con 26 clases, la accuracy global oculta dinámicas interesantes (e.g., confusión sistemática entre letras visualmente similares). Una mini-matriz de calor 26×26 enriquecería el análisis pero representa un elemento de UI no trivial en Dear PyGui.
- **Vista de errores / modos del carrete**: añadir modos alternativos al carrete de representativos: "aleatorios" y "mal clasificados por el modelo seleccionado". El Grad-CAM sobre errores es frecuentemente más pedagógico que sobre aciertos.
- **Métricas del espacio latente AE**: varianza del vector latente sobre el conjunto de test completo; compresión efectiva. Requiere forward pass adicional; aceptable en CONVERGED.
- **Preview de Data Augmentation en el carrete**: toggle "ver aug" que aplique una transformación aleatoria visible a la imagen activa, sin alterar el dataset real.
- **Exportación de experimento**: `experimento.json` con dataset, semilla, módulo activo, configuraciones de cada modelo del enjambre, historial completo y ranking final. Estructura: `{meta: {dataset, semilla, modulo, fecha}, modelos: [{etiqueta, arquitectura, historial, estado, n_params}]}`. Útil para informes y reproducibilidad en clase.
- **Dropout como toggle en módulo Variantes**: cuarto toggle en §6.5 (aplicado a capas FC). Elevaría el enjambre máximo a 2⁴ = 16 combinaciones, viable solo en GPU.
