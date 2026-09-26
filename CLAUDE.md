# CLAUDE.md — TalleCNN

## Qué es este proyecto

TalleCNN es la tercera herramienta de la suite SuiteRNA, después de TalleRNA y
TalleRNAmulti. Visualizador de enjambre de redes convolucionales para docencia
universitaria: varios modelos entrenando a la vez, mapas de activación
(Grad-CAM) en vivo y galería de mapas de características.

Stack: Python 3.11 · PyTorch 2.5.1+cu121 · Dear PyGui 2.3.1 · conda
Entorno `tallecnn`, que **no está activado** en un shell nuevo. Ejecutar con el
entorno activado y **sin `-u`**, porque `-u` cambia la conducta del programa y
no solo la de la consola (A15). Sin `-u` la salida queda en el búfer hasta que
se llena o el programa termina: una consola vacía no es una consola limpia. Si
hay que usar `conda run`, añadir **`--no-capture-output`**: sin esa bandera
bufferiza y no suelta nada hasta que el proceso termina, así que un cuelgue no
deja rastro.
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
- Los mensajes de commit dicen qué cambió y por qué, sin párrafo de evidencia;
  lo observado va a `PROGRESO.md`. Sustituye a A13.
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

**LA ETAPA 5 Y EL MILESTONE 5 ESTÁN CERRADOS** (2026-09-25). El cierre está en
`PROGRESO.md`, "Cierre del Milestone 5": el lanzador que provoca un divergente
y una falta de memoria en `a2f02a4`, la imagen del mapa de Panel 1 en `972e56c`
(I34, D183) y la trasposición de EMNIST-Letters en `94ee360` (I35, D184). El
historial de la Etapa 5 está allí y no se repite aquí.

**I36 está cerrada en `f240d0b` (D185)**: GNOME ya no da la ventana por colgada
al arrancar, porque la carga dibuja un fotograma entre fase y fase.

**LA ETAPA 6 EMPEZÓ CON TRES COMMITS**: `environment.yml` fijado a las
versiones de la PCU en `d4618fa`; los procesos de carga con spawn en Windows
(D186) en `8b1d564`, sin probar todavía en Windows; y el dado de la semilla
(D187, D188) en `9e1ae8e`. Ya no queda ningún control inerte en el armazón.

**D189 está en `9905b8d` y scipy en `61defa6`**, probados en la Victus con
Linux: al arrancar el programa comprueba los paquetes, la GPU y los conjuntos
de datos, y avisa de lo que falta en vez de cerrarse. **Pendiente en la PCU**:
`pip install scipy==1.17.1`, para igualar `environment.yml`.

**Lo siguiente** es la prueba en la PCU con Windows nativo; después, §6.1 y
§6.2 en la PCU, usando el dado para repetir cada fenómeno con varias semillas.
