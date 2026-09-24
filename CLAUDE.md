# CLAUDE.md — TalleCNN

## Qué es este proyecto

TalleCNN es la tercera herramienta de la suite SuiteRNA, después de TalleRNA y
TalleRNAmulti. Visualizador de enjambre de redes convolucionales para docencia
universitaria: varios modelos entrenando a la vez, mapas de activación
(Grad-CAM) en vivo y galería de mapas de características.

Stack: Python 3.11 · PyTorch 2.5.1+cu121 · Dear PyGui 2.3.1 · conda
Entorno `tallecnn`, que **no está activado** en un shell nuevo. Ejecutar con el
entorno activado y `python -u`, para ver la salida según se produce. Si hay que
usar `conda run`, añadir **`--no-capture-output`**: sin esa bandera bufferiza y
no suelta nada hasta que el proceso termina, así que un cuelgue no deja rastro.
Si el intérprete no aparece, parar y reportarlo: nunca ejecutar con el python
del sistema ni instalar nada.

⚠️ **`-u` cambia la conducta del programa, no solo la de la consola**: quita el
búfer de la salida estándar, y con él un cerrojo que los procesos de carga
heredaban tomado. Un fallo que solo ocurre sin `-u` es invisible en todas las
corridas de aquí, y eso ya pasó una vez: **I19**, que tardó desde §4.3.b en
resolverse por ese motivo. Si algo "no se reproduce", la línea de lanzamiento es
una de las condiciones que hay que variar. Ver **A15** en `PROGRESO.md`.

Hardware: RTX 3060 (32 GB) o RTX 3050 (16 GB), CUDA 12.1, Pop!_OS o Ubuntu.

## Cómo se calibra el rigor

**Esta sección manda sobre las demás.** Si algo de este archivo o de los otros
tres empuja a verificar más de lo que esta sección permite, gana esta.

**El criterio es uno: si el fallo es visible, se mira; si es silencioso, se
verifica.**

- **Fallo visible** — dibujo, colores, posiciones, texto en pantalla, tamaños.
  Se comprueba abriendo el programa. **Cero arneses nuevos.** La comprobación
  válida es de detección de cambio, no de juicio de apariencia: "¿cambió algo
  al hacer clic?" sirve, "¿se ve bien?" no.
- **Fallo silencioso** — hilos, estado compartido, claves de caché, orden
  dentro del fotograma, cosas que corren limpio y enseñan algo falso. Ahí sí:
  arnés, y **un control negativo por verificación**.

**Regla de proporción.** Si el aparato de verificación pesa más que lo
verificado, hay que parar. No es una virtud, es la señal de que algo se
desmadró.

**Prompts grandes.** Cuando no hay decisiones de diseño abiertas, un prompt
cierra una subtarea entera. Los prompts de un paso son para cuando cada paso
cierra una decisión.

**Archivos enteros.** Si hace falta mirar un archivo, se pide entero de una
vez. Nunca por fragmentos: eso convierte a Miguel en correo de trozos y gasta
turnos sin producir nada.

**Excepciones.** Si Claude cree que un caso concreto necesita más verificación
de la que esta sección permite, la pide como excepción argumentada. No la da
por supuesta.

### Por qué está esto aquí

El aparato de verificación de este proyecto se calibró durante las etapas de
entrenamiento y sincronización de hilos, donde un fallo era silencioso y caro y
el rigor se pagaba solo. **Lo que queda es dibujo, y un fallo de dibujo se ve.**
El nivel de ceremonia se quedó calibrado para la etapa anterior y nadie lo bajó.

Claude empieza cada sesión sin memoria de las anteriores. Si esta sección no
está escrita aquí, el patrón vuelve a las dos o tres sesiones aunque Miguel se
haya quejado, porque la queja se queda en una conversación que desaparece y el
archivo que sobrevive no la recoge.

### Señales de alarma

Si aparece alguna de estas, parar y replantear en vez de seguir:

- Varios turnos seguidos sin que nada cambie en pantalla.
- Un arnés con más documentación que lógica.
- Más de un control negativo para la misma verificación.
- Pedir un fragmento de archivo por segunda vez.
- Discutir cómo repartir commits de documentación antes de que el código
  funcione.

## Sobre la comunicación

Prosa, sin metáforas, y con el nombre de la cosa delante y el identificador
entre paréntesis detrás: "la marca de la época cero (D67)", nunca "D67" a
secas. A veces pasan días entre sesiones y Miguel no recuerda quién era D67 ni
H05. No dar por sabidas listas que se fueron armando poco a poco y nunca se
presentaron enteras.

Si hay que pedir una decisión, se explica desde cero qué es y por qué se
decide. Si Miguel dice que un párrafo suena críptico, se reescribe sin
discutir.

**Reparto de papeles.** Claude en la web hace diseño, diagnóstico y redacción
de prompts. Claude Code en VS Code hace todas las ediciones de archivos. Si un
prompt tiene instrucciones y un texto largo dentro —el mensaje de un commit,
por ejemplo— va en **un solo bloque**: partido en dos, Claude Code recibe las
instrucciones sin su contenido y se para.

## Documentos de referencia

Cada uno manda sobre una cosa distinta, y confundirlos produce auditorías con
falsos positivos:

- `PROGRESO.md` — qué se decidió, por qué y con qué evidencia. Manda sobre las
  decisiones (D##), las incidencias (I##), los riesgos pedagógicos (RP##) y los
  aprendizajes sobre verificación (A##).
- `TalleCNNspec.md` — cómo funciona el sistema hoy. Autoridad sobre el
  comportamiento, no sobre las decisiones. Lleva correcciones marcadas `⚠️` in
  situ, posteriores al texto base: auditar contra el texto base sin leerlas
  produce falsos positivos de deriva.
- `TalleCNN_Plan.md` — qué está hecho y qué falta, con el desglose en
  subtareas y las deudas vivas.
- `CLAUDE.md` (este archivo) — orientación de arranque. **Apunta, no
  contiene.** Si algo de aquí contradice a los otros tres, ellos tienen razón,
  con la única excepción de la sección de calibración del rigor.

## Frontera de dependencias

No es estilo: cada una cierra un modo de fallo concreto, documentado en
`PROGRESO.md`.

- `ui.py` → `app.py` → `estados.py`. Nunca al revés.
- `estados.py` no importa `torch` ni `dearpygui`. Eso permite ejercer la
  máquina de estados sin abrir ventana.
- `visual.py` no importa `torch` ni `dearpygui`. Es donde viven las funciones
  puras que un arnés de consola puede ejercitar.
- `visualizador.py` no importa `app`: recibe peticiones autocontenidas.
- El hilo de entrenamiento nunca toca `dpg` ni escribe en `estados.app`.
- El hilo visual no escribe en ninguna estructura de la aplicación: devuelve un
  paquete inmutable por su cola y lo aplica el hilo principal. Nunca toca la
  red que se está entrenando; reconstruye una copia desde un snapshot.

## Reglas de trabajo

- Una subtarea a la vez.
- Mostrar el diff antes de aplicar una edición, y verificar contra disco que el
  cambio aterrizó. Un cambio reportado no está aplicado hasta que un `grep` o
  una cita lo demuestre.
- No tocar archivos fuera del alcance declarado de la tarea.
- Si una tarea necesita una decisión de diseño no resuelta, preguntar antes de
  asumir. Las decisiones se cierran antes de escribir el prompt.
- Un comando de comprobación tiene que comprobar lo que dice. `git log
  --branches --not --remotes` consulta la copia local y no dice si algo está
  publicado; eso lo dice `git ls-remote`.
- Las guardas usan `RuntimeError`, nunca `assert`.
- Los commits de documentación van separados de los de código, y ningún commit
  lleva trailers de ninguna clase (D53).
- **El siguiente identificador libre —D##, I##, RP##, A##— se busca EN LOS
  CUATRO SITIOS** y se toma el mayor: `PROGRESO.md`, los comentarios del código,
  **los mensajes de commit**, y la especificación más el plan. Porque los
  commits de documentación van separados de los de código, entre escribir una
  decisión y recogerla en `PROGRESO.md` pasan días, y durante esa ventana
  `PROGRESO.md` no es autoridad sobre cuántos identificadores hay, aunque siga
  siéndolo sobre qué dice cada uno. Ocurrió dos veces: al cerrar §4.4 había
  cuatro decisiones y una incidencia huérfanas, y al cerrar el armazón de
  controles, siete decisiones y una incidencia.
  **Los formatos no son uniformes y un patrón que solo busque uno devuelve un
  máximo demasiado bajo**: en `PROGRESO.md`, A1–A8 son texto en negrita y A9 en
  adelante son encabezados. Ver A11 en `PROGRESO.md`.
- La documentación explica el código a quien lo lea meses después. No es acta
  de la sesión.

## Convenciones

- Idioma del código, de los comentarios y de los commits: español. Excepciones:
  lo que impone una API externa (`forward`, `main`) y los términos técnicos sin
  forma compacta en español (`hook`, `flatten`). El patrón habitual es híbrido,
  raíz española más término técnico incrustado: `calcular_grad_cam`,
  `extraer_feature_maps`.
- Comentario al inicio de cada archivo sobre su papel, y al inicio de cada
  función importante.
- Colores siempre como tuplas (R, G, B, A) de 0 a 255.
- Constantes globales en `config.py`, nunca incrustadas en otros archivos.
- `pathlib.Path` para todas las rutas.
- Las referencias durables se anclan por símbolo o por hash, nunca por número
  de línea: los archivos crecen y las líneas se mueven.

## Archivos

```
config.py         constantes globales, sin lógica
estados.py        máquina de estados de la aplicación
app.py            orquestación: motor, hilo de entrenamiento, canal visual
ui.py             construcción de la interfaz
main.py           punto de entrada y bucle de dibujo
datos.py          datasets, cargadores, carrete de imágenes
modelo.py         la red convolucional parametrizada
enjambre.py       generación del enjambre, entrenamiento, criterios de parada
gradcam.py        Grad-CAM y mapas de características, autocontenido
visualizador.py   hilo visual y sus dos colas
visual.py         funciones puras de dibujo: tablas de color, geometría, rótulos
experimentos/     arneses y andamios, desechables
```

## Dónde estamos

⚠️ **Esta sección caduca sola y nada avisa.** Verificar contra el disco antes
de citar cualquier cosa de aquí. Es la única parte del archivo que hay que
actualizar al cerrar cada subtarea.

**ESTAMOS EN LA ETAPA 5. §5.1, Panel 2, está cerrada en `67a51c2`; §5.2,
hover cruzado, en `438af61` (D146–D148); y §5.3, Panel 3, con sus tres
subtareas: (1) el deslizador de épocas máximas en `4135d18`, (2) el tiempo
restante en `72d52a1` y (3) las miniaturas de modelo en `ca00711`
(D149–D157); y §5.4, los controles específicos de cada módulo, en `0e82476`
(D158–D163)**. **§5.5, las cuatro tarjetas de métricas base de Panel 4, está
cerrada en `4109bde` (D165, D166), y §5.6, las pestañas de tiempos y de acc y
parámetros más el arreglo de accuracy_train, en `ffedcc5`
(D167–D170).** **El arreglo del ciclo de vida de los procesos de carga está
hecho, y con él I19 queda CERRADA en `51ca052` (D171, D172)**: los cargadores usan el
contexto `forkserver`, conservan sus procesos entre recorridos y los arrancan
durante la carga del conjunto de datos, así que el pico de 5, 10 o 15 s del
primer modelo activo desapareció. La causa del atasco —el cerrojo del búfer de
la salida estándar, heredado por `fork()`— **sigue siendo inferida dentro de
TalleCNN**; el mecanismo está reproducido aparte en
`experimentos/fork_cerrojo.py`. **I12 queda REDUCIDA y no cerrada**, e **I33** es
nueva: en GPU dos corridas idénticas difieren en 1e-5 por cuDNN, lo que es
anterior a D171 y no se arregla. **§5.7 está cerrada en `d9fc90e`
(D173–D177) —las tres etiquetas de mejor modelo, el histograma de
accuracy_test y la tabla de ranking—, y con ella PANEL 4 ESTÁ COMPLETO**: sus
cinco pestañas son Resumen, Tiempos, Acc y parámetros, Mejores y Ranking. La
disposición de las dos últimas es PROVISIONAL (D176), la tabla solo se ve en
CONVERGED, y los colores del histograma siguen el vocabulario de estado (D85)
y no §10.3. **EL SELECTOR DE CONJUNTO DE DATOS ESTÁ CONECTADO, en `1ef9425`
(D178–D182)**: el cambio se pide en un fotograma y se hace al principio del
siguiente, con un aviso de carga dibujado en medio (D178); el carrete se
repuebla (D179); la notación de la barra y los textos de Panel 3 se repintan
(D180); y el conjunto de datos es el sexto campo de la firma del enjambre
(D181). El carrete de veintiséis clases de EMNIST-Letters **ya se ha visto** y
se queda sin scroll (D182). **Del armazón de controles solo sigue inerte el
botón del dado de la semilla.** **Lo siguiente, por decidir.** Las
cuatro subtareas de Panel 2: (a) marco, ejes y curva de J_train, en `83ccc2b` y
`5d86ffd` (D125–D134); (b) curvas de test y su casilla, en `e8ca99d`
(D137–D139); (c) la línea de la época inspeccionada y J*, en `0ab5c63`
(D140–D142); y (d) los conmutadores pérdida/accuracy y lin/log, en `67a51c2`
(D143–D145). **§5.8 también está cerrada, en `d5317b3` (D164): el módulo Kernel
entrena cuatro modelos, 1×1, 3×3, 5×5 y 5×7**, que es lo que D136 tenía decidido
desde las mediciones de `255923a`, donde están también los arneses que respaldan
D135. El 1×1 lleva el gris del caso mínimo, el mismo de A0 y de V0; la Base del
módulo sigue siendo el 3×3.

Antes se cerró la primera subtarea de la etapa: **los cinco botones de módulo
funcionan**, en tres commits de código —`9fac003` (D118, D119), `9148f16` (D120,
D121) y `6589574` (D122–D124)—. Desde D118 **los callbacks corren en el hilo del bucle
de dibujo**, así que pueden llamar al motor directamente; desde D119
`app.cerrar()` se llama después del bucle y no desde el callback de salida.
Queda sin mirar el aviso "Módulo cambiado".

La Etapa 4 y su Milestone están cerrados. **Dos casillas del Milestone 4 siguen
sin marcar**, el sub-panel del autoencoder y las dimensiones del espacio
latente: con los módulos conectados ya se llega a Variantes, pero el sub-panel
no existe.

Panel 1 tiene, de arriba
abajo: la rejilla del enjambre (§4.3), la galería del modelo seleccionado
(§4.4), el deslizador temporal (§4.5, `3640dea`, D113–D117) y el carrete de
clases (§4.6, `4906d28` y `f897221`, D108–D112). El deslizador rebobina el
enjambre entero en PAUSED y CONVERGED y sigue a la época actual en RUNNING; el
carrete recalcula el enjambre para otra imagen en cualquier estado.

**Del armazón de controles ya casi nada es inerte.** Funcionan la fila de
módulos (D122–D124), la casilla de curvas de test (`35b4ce9`, D107, marcada al
nacer desde D137), el deslizador de épocas máximas (D149–D151) y, desde §5.4,
**las casillas por módulo de Panel 3** (D158–D163): un clic cambia qué modelos
se construyen. La selección de cada módulo dura toda la sesión y vive en
`motor.seleccion_modulo` (D158); las reglas están en `enjambre.py` (D159), no
copiadas en la interfaz. **De la barra global ya solo sigue inerte el dado de
la semilla** (D94–D100), con el aviso del recorte por hardware (D103–D105,
I31). Las miniaturas de modelo de
Panel 3, aplazadas por D106, **se hicieron** en `ca00711` (D155), y desde D160
se emparejan por el campo `"variante"` de cada modelo, no por su id.

**Dos incidencias del armazón están CERRADAS POR SÍNTOMA Y NO POR CAUSA**, y
conviene saberlo antes de fiarse de ellas: la del desplegable que mostraba un
solo elemento (I28), porque habilitándolo salen los cuatro conjuntos pero qué
hacía Dear PyGui con él deshabilitado no está establecido; y la del botón del
módulo activo que no se distinguía (I29).

Lo que quedó **fuera de §4.4 y es subtarea propia, no deuda**: el sub-panel del
autoencoder, porque el paquete visual no transporta la reconstrucción, y el
control en pantalla de las tres políticas de normalización. Aplazado y no
descartado: renombrar las pestañas Conv1 y Conv2. **Descartados, no
pendientes**: la marca de la época cero (D86) y el aviso emergente de
normalización (D87).

**Los colores del vocabulario de estado.** Visto en pantalla: el **ámbar**. El
**verde** está **medio confirmado**: contra el código, la tabla de color de la
barra izquierda (`visual.color_barra_modelo`) tiene un solo verde, el de
convergencia, y lanza ante cualquier estado desconocido; y en el módulo Kernel
no hay otro verde de identidad. Lo que sigue sin verificar es que lo visto en
las capturas de §4.4 fuera la barra de estado y no otra cosa de la celda: eso
solo lo dice quien miró. El rojo y el magenta siguen sin observarse.
