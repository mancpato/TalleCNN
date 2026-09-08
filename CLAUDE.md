# CLAUDE.md — TalleCNN

## Qué es este proyecto

TalleCNN es la tercera herramienta de la suite SuiteRNA a la que pertenecen también TalleRNA y TalleRNAmulti. Este es P3 en el roadmap.
Visualizador de enjambre de redes neuronales convolucionales con entrenamiento
en tiempo real, Grad-CAM en vivo y galería de feature maps animados.

Stack: Python 3.11 · PyTorch 2.5.1+cu121 · Dear PyGui 2.3.1 · conda
Entorno conda: `tallecnn` — **NO está activado** en el shell de una sesión
nueva. Lo preferible es **activar el entorno y ejecutar con `python -u`**, para
ver la salida según se produce; si no, sirve el intérprete del entorno por ruta
absoluta. `conda run -n tallecnn python ...` también funciona, pero
**BUFFERIZA la salida y no la suelta hasta que el proceso termina**, así que un
arnés largo o un programa con ventana no enseñan nada mientras corren y un
cuelgue no deja rastro: con `conda run` hay que añadir
**`--no-capture-output`**. Si el intérprete no aparece, parar y reportarlo:
nunca ejecutar con el python del sistema ni instalar nada.
Hardware primario: CPU o RTX 3060 (o 3050) (CUDA 12.1)
Sistema operativo: Ubuntu o Pop!_OS, pero debe correr sin problemas en otros.

## Sobre la comunicación:

Haz listas de pendientes sin metáforas explicando sin usar tanta nomenclatura o agregándola entre paréntesis. A veces pasan días, he trabajado en otros proyectos y no recuerdo quien es D67 o H05. Tampoco uses metáforas, refiérete a las cosas por su nombre y no asumas que me acuerdo de listas que fuiste armando poco a poco y nunca presentado. Mi memoria de humano no es como la tuya. 

## Documentos de referencia

Lee estos cuatro antes de cualquier tarea. **Cada uno manda sobre una cosa
distinta**, y confundirlos produce auditorías con falsos positivos:

- `PROGRESO.md` — qué se decidió, por qué y con qué evidencia. **Manda sobre
  cualquier cosa tocada por las decisiones D16–D82.** También registra los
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
§4.0 (orquestación), §4.1 (Grad-CAM), §4.2 (hilo asíncrono de visualización),
§4.3.a (la primera celda pintada, D64–D67) y §4.3.b (la rejilla del enjambre,
D68–D76)**. **§4.3.c está EN CURSO** (D77–D82) — ver la nota de traspaso al
final de este archivo.

**Panel 1 pinta el enjambre**: una celda por modelo, el fondo del carrete, el
Grad-CAM encima, el borde del color del modelo (§11) y la selección por clic.
§4.3.b se cerró en **nueve commits, de `1a4fb34` a `b429ca4`**, con **37
verificaciones en seis arneses** de consola más la corrida con pantalla.

**§4.3.c está a medias**: el **rótulo de dos líneas** bajo cada celda ya se
pinta —nombre de la clase predicha, probabilidad y época del mapa—, y con él
entraron la tabla de nombres de clase, la banda del rótulo en la geometría y la
**clave de repintado quíntuple** (D77–D82). **Las dos deudas que la bloqueaban
están CERRADAS**: I17, la raya larga que salía como `?`, en `66c1838`; y la
ausencia de nombres de clase por dataset, en `9c6e74d`. **Queda pendiente** el
anillo de estado, el borde rojo del divergente, la época cero (**D67**, que
responde a **RP04**) y el aviso de normalización.

Dónde está cada cosa, para no duplicarla aquí:

- **Decisiones vigentes: D16–D82**, en `PROGRESO.md`. No son material a
  decidir, son restricciones de partida — leerlas antes de proponer diseño.
  Las de §4.3.b son **D68–D76**. **D75 y D76 cruzan una frontera**: §4.3
  declaraba no tocar el canal visual y lo tocó, como **excepción declarada y
  autorizada**, no como precedente. Cualquier otro cambio del canal vuelve a
  necesitar decisión propia.
- **⚠️ EL PROYECTO TIENE DOS CLAVES DISTINTAS Y NO SON LA MISMA.**
  `visualizador.ClaveVisual` —token, época del **ENJAMBRE**, modelo
  seleccionado, **tres campos**— decide **qué se le pide al hilo visual**; es la
  que D75 amplió y D76 hizo viajar por las colas. La clave de repintado de
  `ui._clave_celda` —token, época del **MAPA DE ESE MODELO**, índice del
  carrete, si ha llegado algo y si el mapa es nulo, **cinco campos**— decide
  **cuándo se repinta una celda**, textura **y** rótulo a la vez; es D73,
  ampliada por **D82**. Coinciden **solo en el token**, y **ya no tienen el
  mismo número de campos**: esa asimetría desambigua mejor de lo que lo hacía
  el aviso anterior, porque contar campos basta para saber cuál se está
  mirando. La tabla comparativa está en `TalleCNNspec.md` §7.2.
- **Mecanismo del canal visual**: `TalleCNNspec.md` §13.5 (ciclo completo de
  una petición, del disparo a la aplicación) y §13.6 (cierre ordenado de los
  dos hilos).
- **Deudas VIVAS al entrar en §4.3.c**: `TalleCNN_Plan.md`, §4.3, bloque
  "Deudas VIVAS al entrar en §4.3.c" — están todas en un solo sitio, y el
  bloque siguiente lista las que §4.3.b cerró, con su commit.
- **Incidencias abiertas: I12, I13, I18, I19, I21 e I22**, en `PROGRESO.md`.
  **I21 es nueva de §4.3.b** y se registró **aparte de I12 a propósito**: I12
  es que el hilo tarde más del plazo, I21 es que entonces no haya reintento.
- **Cómo se escribe un arnés en este proyecto**: `PROGRESO.md`, sección
  **APRENDIZAJES SOBRE VERIFICACIÓN Y CONTROLES NEGATIVOS**, hoy **A1–A8**.
  Ocho reglas transversales, no específicas de una subtarea. **A8 es nueva de
  §4.3.c**: en una clave compuesta, quitar un campo solo es un control negativo
  válido si el caso de prueba mueve ESE campo y ningún otro. **A5, A6 y A7
  salieron de I20** y son las que más ahorran tiempo antes de tocar el canal
  visual. Leerlas antes de escribir el arnés de §4.3.c o el de §4.4.
- **Riesgos pedagógicos RP01–RP06**, en `PROGRESO.md`: configuraciones que
  corren limpio pero pueden enseñar algo falso — género distinto del de la
  deuda técnica de `NOTAS DIFERIDAS`. **RP05 quedó CERRADA. RP04 sigue abierta
  y es la que más afecta a §4.3.c**: lo que delata a una red sin entrenar es
  `cam_max_bruto`, no la bandera `degenerada`, que no se dispara ni en la
  época 0. Su respuesta es **D67**, que se aplica en §4.3.c.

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
    │                           Expone a la rejilla `fondo_carrete`,
    │                           `firma_enjambre` y `seleccionar_modelo`.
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
  ⚠️ **DATO FECHADO, no actual.** Medido **sobre las 143 funciones y clases de
  producción que había ENTONCES**: 133 tenían raíz española y las 10 restantes
  caían en las dos excepciones. **Hoy hay 169 y NADIE las ha reclasificado**,
  así que la proporción no se puede citar como vigente — solo la conclusión, que
  es el patrón a imitar. El número salía de **clasificar los 143 nombres a
  mano**; una regex dio 40 % de "inglés o ambiguo" y era falso — **no rehacer la
  cuenta así**. Un dato medido con un método caro no se actualiza con uno
  barato: o se remide igual, o se fecha.
- Comentario al inicio de cada archivo sobre su papel en el proyecto
- Comentario como párrafo al inicio de cada función importante
- Idioma de comentarios y commits: español
- Colores siempre como tuplas (R, G, B, A) con valores 0–255
- Constantes globales en `config.py`, nunca hardcodeadas en otros archivos
- `pathlib.Path` para todos los paths — nunca strings con separadores

## Nota de traspaso — §4.3.c, dónde se retoma

**§4.3.c está EN CURSO.** Cerrado: el **rótulo por celda** y la **clave de
repintado quíntuple** (D77–D82), en siete commits de código de `66c1838` a
`ebe471d` más tres de documentación. Pendiente: **anillo de estado**, **borde
rojo del divergente**, **época cero (D67)** y **aviso de normalización**.

**LO QUE QUEDA ES LÓGICA DE ESTADO, NO ARITMÉTICA**, y eso cambia dónde hay que
buscar los fallos. La lección de §4.3.b sigue valiendo y ahora con más motivo:
los dos fallos que costaron tiempo **no los atrapó ningún arnés**, porque los
arneses cubrían aritmética y el problema no era aritmético. La aritmética del
rótulo ya está cubierta; lo que queda es cableado y estado. **I24** es el
ejemplo exacto: el razonamiento estaba escrito en `enjambre.py` y el campo se
quedó fuera de la clave.

**TRES DECISIONES DE DISEÑO ESTÁN ABIERTAS**, y se cierran **con Miguel antes
de implementar**, no sobre la marcha:

1. **Qué representa el anillo.** Los cuatro estados del modelo —activo,
   convergido, no convergido, divergente— y los tres de la celda —no ha
   llegado nada, llegó y falló, llegó bien— **no son la misma familia**, y un
   solo anillo no puede decir las dos cosas sin mentir en una.
2. **Si D67 sigue haciendo falta entera.** El rótulo **ya delata la época
   cero**: la probabilidad sale pegada al azar —11 %, 12 % y 12 % sobre diez
   clases, visto en pantalla—, cosa que **no era cierta cuando D67 se
   decidió**, porque entonces no había rótulo. La marca categórica puede
   seguir haciendo falta, o puede que baste con menos.
3. **Cómo se detecta el ratón sobre una celda.** Una celda es una **primitiva
   de dibujo**, no un control: no admite emergente propio ni manejador de
   ratón individual — el clic ya tuvo que resolverse con un manejador sobre la
   lista de dibujo entera y `visual.celda_en_punto` (D71).

**DOS DEUDAS QUE §4.3.c DEBE CERRAR** antes de declararse terminada, las dos en
`TalleCNN_Plan.md`, bloque "Deudas VIVAS":

- **El coste real de `visualizador.calcular_paquete`**, que sigue **sin
  número**: hoy solo hay una cota inferior de 32.784 ms, que no es una
  duración. Con **ocho** celdas el margen contra la época deja de ser obvio.
- **El hueco de cobertura de `verificar_ui_sync.py`**, que no llama a
  `ui.sincronizar_celdas` y además necesita DISPLAY. Lo que ya **no** es cierto
  es que nadie la ejercite: lo hacen `verificar_43c_cableado.py` y
  `verificar_43b_motor.py`.

**UN NÚMERO FRÁGIL, antes de tocar nada del rótulo**: la segunda línea deja
**DOS píxeles de holgura** con ocho modelos —`100% ép.1000` son 84 px sobre una
celda de 86—. Es el primer sitio donde mirar si alguien cambia la fuente, el
tamaño del texto, el formato del rótulo o `FRACCION_FRANJA_ENJAMBRE`. Ver
**D80**.

⚠️ **ESTE ARCHIVO CONTIENE RECUENTOS Y RANGOS QUE CADUCAN SOLOS** —rangos de
decisiones, lista de incidencias abiertas, número de aprendizajes y de riesgos,
subtarea en curso, recuento de nombres— y **nada avisa cuando dejan de ser
ciertos**: llevaba caducando desde D74 sin que nadie lo notara, y una sola
pasada encontró **nueve** datos falsos. **Verifícalos contra el disco antes de
citarlos.** La cabecera ya lo dice de otra forma: si esto contradice a los
otros tres documentos, **ellos tienen razón**.
