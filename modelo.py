"""
modelo.py — TalleCNN
Clase TalleCNN(nn.Module): red convolucional parametrizada íntegramente por
un dict `arquitectura` genérico (canales, filtros, kernel, pooling, cabeza FC,
BatchNorm y decoder AE opcional). No conoce los nombres de las arquitecturas
pedagógicas (A0–A5, Kernel, Variantes…) — esa lógica vive en enjambre.py (§3.2).
Autocontenido: solo depende de torch y torch.nn.
"""

import torch
import torch.nn as nn


# Resolución espacial de entrada según número de canales: las imágenes de 1
# canal (MNIST/Fashion/EMNIST) son 28×28; las de 3 canales (SVHN) son 32×32.
RESOLUCION_POR_CANALES = {1: 28, 3: 32}


class TalleCNN(nn.Module):
    """
    Red convolucional configurable. Lee un dict `arquitectura` con todos los
    hiperparámetros estructurales y construye encoder convolucional + cabeza
    clasificadora, más un decoder espejo opcional para la tarea de
    reconstrucción (autoencoder multitarea). El forward devuelve siempre la
    tupla (logits, reconstruccion); reconstruccion es None si el AE está
    desactivado. No se asumen valores por defecto: un campo ausente en el dict
    provoca un KeyError explícito.
    """

    def __init__(self, arquitectura: dict):
        super().__init__()

        # Lectura directa de cada campo requerido. El acceso por clave hace que
        # un campo faltante falle con KeyError claro en vez de un default silencioso.
        canales_entrada = arquitectura["canales_entrada"]
        n_clases = arquitectura["n_clases"]
        filtros = arquitectura["filtros"]
        kernel = arquitectura["kernel"]
        stride_conv = arquitectura["stride_conv"]
        pool_despues = arquitectura["pool_despues"]
        tipo_pool = arquitectura["tipo_pool"]
        stride_pool = arquitectura["stride_pool"]
        fc_oculta = arquitectura["fc_oculta"]
        usar_bn = arquitectura["usar_bn"]
        usar_ae = arquitectura["usar_ae"]

        self.canales_entrada = canales_entrada
        self.usar_ae = usar_ae

        # ── Encoder: bloques Conv ────────────────────────────────────────────
        # Padding simétrico explícito por dimensión (kernel impar asumido por la
        # spec); preserva H×W en cada Conv antes del pooling y es auditable a mano.
        padding = (kernel[0] // 2, kernel[1] // 2)
        capas_encoder = []
        canales_in = canales_entrada
        for i, n_filtros in enumerate(filtros):
            capas_encoder.append(
                nn.Conv2d(canales_in, n_filtros, kernel_size=kernel,
                          padding=padding, stride=stride_conv[i])
            )
            if usar_bn:
                capas_encoder.append(nn.BatchNorm2d(n_filtros))
            capas_encoder.append(nn.ReLU())
            if pool_despues[i]:
                if tipo_pool == "max":
                    capas_encoder.append(nn.MaxPool2d(stride_pool))
                elif tipo_pool == "avg":
                    capas_encoder.append(nn.AvgPool2d(stride_pool))
                # tipo_pool == 'none': no se inserta capa de pooling.
            canales_in = n_filtros
        self.encoder = nn.Sequential(*capas_encoder)

        # ── Tamaño tras flatten ──────────────────────────────────────────────
        # Se obtiene con un forward dummy por el encoder, nunca se hardcodea: la
        # combinación de bloques, kernel, pooling y resolución determina N.
        resolucion = RESOLUCION_POR_CANALES[canales_entrada]
        with torch.no_grad():
            dummy = torch.zeros(1, canales_entrada, resolucion, resolucion)
            salida_conv = self.encoder(dummy)
        n_flatten = salida_conv.numel()

        # ── Cabeza clasificadora ─────────────────────────────────────────────
        # Flatten → [FC oculta → ReLU] → FC salida. Si fc_oculta es None, va
        # directo del flatten a la capa de salida.
        capas_clasificador = [nn.Flatten()]
        if fc_oculta is not None:
            capas_clasificador.append(nn.Linear(n_flatten, fc_oculta))
            capas_clasificador.append(nn.ReLU())
            entrada_salida = fc_oculta
        else:
            entrada_salida = n_flatten
        capas_clasificador.append(nn.Linear(entrada_salida, n_clases))
        self.clasificador = nn.Sequential(*capas_clasificador)

        # ── Decoder AE (opcional, estático) ──────────────────────────────────
        # Bloque fijo, no parametrizado por filtros ni profundidad: dos variantes
        # según canales de entrada, fieles a spec §4.6 (ConvTranspose k=2, s=2,
        # sin padding). Toma la salida del último bloque Conv (no el vector FC).
        if usar_ae:
            if canales_entrada == 1:
                # Espacio latente 16×7×7 → reconstrucción 1×28×28.
                self.decoder = nn.Sequential(
                    nn.ConvTranspose2d(16, 8, kernel_size=2, stride=2),
                    nn.ReLU(),
                    nn.ConvTranspose2d(8, 1, kernel_size=2, stride=2),
                    nn.Sigmoid(),
                )
            else:
                # Espacio latente 32×8×8 → reconstrucción 3×32×32 (SVHN).
                self.decoder = nn.Sequential(
                    nn.ConvTranspose2d(32, 16, kernel_size=2, stride=2),
                    nn.ReLU(),
                    nn.ConvTranspose2d(16, 3, kernel_size=2, stride=2),
                    nn.Sigmoid(),
                )
        else:
            self.decoder = None

    def forward(self, x):
        """
        Pasa la entrada por el encoder, guardando la salida del último bloque
        Conv (la necesita el decoder). Si el AE está activo, reconstruye desde
        ese mapa de activaciones; si no, reconstruccion es None. Luego aplica la
        cabeza clasificadora para obtener los logits. Devuelve SIEMPRE la tupla
        (logits, reconstruccion) para que el código llamador tenga una forma fija.
        """
        salida_conv = self.encoder(x)
        reconstruccion = self.decoder(salida_conv) if self.usar_ae else None
        logits = self.clasificador(salida_conv)
        return logits, reconstruccion


def contar_parametros(modelo) -> int:
    """Devuelve el número total de parámetros (entrenables y no) del modelo."""
    return sum(p.numel() for p in modelo.parameters())


if __name__ == "__main__":
    # Verificación de los 6 casos del plan §3.1 + conteo de parámetros (g).
    def construir(canales_entrada, n_clases, filtros, kernel, pool_despues,
                  stride_conv, fc_oculta, usar_bn=False, usar_ae=False,
                  tipo_pool="max", stride_pool=2):
        return TalleCNN({
            "canales_entrada": canales_entrada,
            "n_clases": n_clases,
            "filtros": filtros,
            "kernel": kernel,
            "pool_despues": pool_despues,
            "stride_conv": stride_conv,
            "tipo_pool": tipo_pool,
            "stride_pool": stride_pool,
            "fc_oculta": fc_oculta,
            "usar_bn": usar_bn,
            "usar_ae": usar_ae,
        })

    casos = {
        "a) A0":        construir(1, 10, (8,),       (3, 3), (False,),          (1,),    None),
        "b) A3 base":   construir(1, 10, (8, 16),    (3, 3), (True, True),      (1, 1),  64),
        "c) A5":        construir(1, 10, (8, 16, 32),(3, 3), (True, True, False),(1,1,1),64),
        "d) Kernel 5x7":construir(1, 10, (8, 16),    (5, 7), (True, True),      (1, 1),  64),
        "e) EMNIST":    construir(1, 26, (8, 16),    (3, 3), (True, True),      (1, 1),  128),
        "f) SVHN AE":   construir(3, 10, (16, 32),   (3, 3), (True, True),      (1, 1),  128, usar_ae=True),
        # (h) Pooling "None" por stride: A3 sin pool pero stride_conv=2 — debe
        # reducir igual que stride-1+pool del caso (b).
        "h) stride=2":  construir(1, 10, (8, 16),    (3, 3), (False, False),    (2, 2),  64),
    }
    entradas = {
        "a) A0": 1, "b) A3 base": 1, "c) A5": 1,
        "d) Kernel 5x7": 1, "e) EMNIST": 1, "f) SVHN AE": 3, "h) stride=2": 1,
    }

    n_params = {}
    for nombre, modelo in casos.items():
        c = entradas[nombre]
        res = RESOLUCION_POR_CANALES[c]
        x = torch.zeros(2, c, res, res)
        logits, recon = modelo(x)
        n_params[nombre] = contar_parametros(modelo)
        forma_recon = "None" if recon is None else tuple(recon.shape)
        print(f"{nombre:14s} | logits={tuple(logits.shape)} | "
              f"recon={forma_recon} | n_params={n_params[nombre]:,}")

    print()
    # (g) A0 carece de pooling, así que su flatten (y su Linear final) es enorme
    # y tiene más params que A3 — el conteo crudo no es proxy de capacidad cuando
    # el pooling difiere. Se compara A5 (más profundidad y filtros, mismo régimen
    # de pooling) contra A0, donde sí debe cumplirse A5 > A0.
    print(f"g) n_params(c=A5) > n_params(a=A0): "
          f"{n_params['c) A5']} > {n_params['a) A0']} = "
          f"{n_params['c) A5'] > n_params['a) A0']}")

    # (h) N tras flatten: pooling real (b) vs. stride=2 sin pool (h) deben coincidir.
    def n_flatten(modelo, c):
        res = RESOLUCION_POR_CANALES[c]
        with torch.no_grad():
            return modelo.encoder(torch.zeros(1, c, res, res)).numel()
    n_b = n_flatten(casos["b) A3 base"], 1)
    n_h = n_flatten(casos["h) stride=2"], 1)
    print(f"h) N(b, pool)={n_b}  N(h, stride=2)={n_h}  iguales={n_b == n_h}")
