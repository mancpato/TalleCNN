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

## Autor

M.A. Norzagaray Cosío — DASC/UABCS
