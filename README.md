# TalleCNN

Visualizador interactivo de enjambres de redes neuronales convolucionales
para uso educativo. Parte de la suite TalleRN junto con TalleRNA y TalleRNAmulti.

Entrena simultáneamente varios modelos CNN que difieren en un solo
hiperparámetro (tamaño de kernel, número de filtros, profundidad, tipo de
pooling, variantes de arquitectura) y muestra en tiempo real los feature maps
y mapas Grad-CAM de cada modelo, permitiendo comparar visualmente cómo cada
decisión de diseño afecta lo que la red aprende a ver.

Desarrollado en el Departamento Académico de Sistemas Computacionales (DASC),
Universidad Autónoma de Baja California Sur (UABCS).

## Requisitos

- Python 3.11
- PyTorch con soporte CUDA (recomendado: RTX 3060 o superior)
- Dear PyGui 2.3.1

GPU opcional — la aplicación detecta automáticamente si CUDA está disponible
y ajusta el tamaño del enjambre en consecuencia (8 modelos en GPU, 4 en CPU).

## Requisitos mínimos de hardware

TalleCNN entrena de 3 a 8 redes convolucionales simultáneamente, de decenas a
centenas de miles de parámetros cada una. No es TalleRNA, que corría en el
navegador con unos pocos miles: requiere hardware acorde.

**Mínimo recomendado: 4 núcleos de CPU y 8 GB de RAM.** La memoria no es la
restricción — el peor caso medido usa 2.03 GB de RAM y 0.11 GB de VRAM. La
restricción es el CPU.

**GPU: opcional pero muy recomendable.** Marca una diferencia de ×2.5 a ×3.5
según el caso. El cuello de botella del programa es la carga de datos, así que
en GPU se usan 4 procesos de carga en paralelo; en CPU no, porque competirían
con el propio entrenamiento por los mismos núcleos.

### Expectativas de tiempo

Enjambre completo, 30 épocas, con el subconjunto de entrenamiento por defecto
(10 000 imágenes). El rango va del módulo más barato (Pooling) al más caro
(Filtros en CPU, Variantes en GPU):

| Configuración | Fashion-MNIST | EMNIST-Letters |
|---|---|---|
| **CPU** — 4 núcleos, 4 modelos | 9–18 min | 15–29 min |
| **GPU** — RTX 3060, 8 modelos | 2–6 min | 3–9 min |

Medido en: Intel de 4 núcleos, 32 GB de RAM, NVIDIA RTX 3060 (11.6 GB),
Pop!\_OS, PyTorch 2.5.1+cu121. Las cifras de GPU son aproximadas por exceso de
optimismo: el factor de aceleración de la carga paralela se midió con el
conjunto completo. Reproducibles con `python benchmark.py`.

Por debajo del mínimo el programa funcionará, pero los tiempos pueden hacerlo
poco práctico para uso en clase. Con el conjunto de entrenamiento completo
(60 000 imágenes) los tiempos de CPU se multiplican por algo más de tres.

## Instalación

```bash
conda create -n tallecnn python=3.11
conda activate tallecnn
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install dearpygui scipy
```

## Datasets

Los cuatro datasets se descargan automáticamente la primera vez que se usan.
Para descargarlos todos de antemano desde la raíz del proyecto:

```bash
conda run -n tallecnn python -c "
import torchvision
torchvision.datasets.FashionMNIST('datos/', download=True)
torchvision.datasets.MNIST('datos/', download=True)
torchvision.datasets.EMNIST('datos/', split='letters', download=True)
torchvision.datasets.SVHN('datos/', split='train', download=True)
torchvision.datasets.SVHN('datos/', split='test', download=True)
"
```

SVHN pesa ~470 MB. Los demás son menos de 100 MB en total.
La carpeta `datos/` está excluida del repositorio.

## Uso

```bash
conda activate tallecnn
python main.py
```

## Licencia

El código es MIT; ver `LICENSE`. Los conjuntos de datos no forman parte del repositorio: se descargan de sus fuentes originales y conservan sus propios términos de uso.

## Autor

M.A. Norzagaray Cosío — DASC/UABCS
