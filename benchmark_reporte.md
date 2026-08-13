# Benchmark TalleCNN — §3.5

Generado: 2026-08-12 13:13:05  ·  épocas por medición: 3 (se descarta la 1ª; mediana de 2ª–3ª)

## Hardware

| Campo | Valor |
|---|---|
| Procesador | x86_64 · 4 núcleos |
| Plataforma | Linux-6.8.0-136-generic-x86_64-with-glibc2.35 |
| Hilos torch | 4 |
| RAM total | 31.29 GB |
| GPU | NVIDIA GeForce RTX 3060 |
| VRAM total | 11.63 GB |
| torch | 2.5.1+cu121 (CUDA 12.1) |

## Avisos

- EMNIST-Letters se mide con un desplazamiento de target local a benchmark.py (targets 1..26 vs n_clases=26). Sin él, entrenar ese dataset lanza 'IndexError: Target 26 is out of bounds'. datos.py NO se ha modificado.

## Proyección del peor caso — 50 épocas, enjambre completo

La fila de **CPU es el criterio de aceptación**: CUDA es opcional en las máquinas de destino. Las filas de GPU son la mejora, no la referencia. Minutos.

⚠️ **Las cifras de CPU son cota inferior.** La Fase 3 midió que la factorización subestima el costo real en CPU un 16.9% (en GPU solo un 1.7%). Aplicar ese sesgo mentalmente a las filas de CPU.

| Disp. | Módulo | Dataset | Mod. | Actual | +workers | +wk +10k | +wk +2k | Nota |
|---|---|---|---|---|---|---|---|---|
| cpu | filtros | Fashion-MNIST | 4 | 81.3 | 74.7 | 23.6 | 9.9 | CRITERIO DE ACEPTACIÓN |
| cpu | filtros | EMNIST-Letters | 4 | 164.3 | 151.0 | 47.7 | 20.0 | dataset más grande |
| cuda | variantes | SVHN | 8 | 140.1 | 56.5 | 15.5 | 9.4 | mejora, no referencia |

## Fase 1 — Perfil de arquitectura (Fashion-MNIST completo)

Variantes se mide con el loader base; el costo de la augmentación no está incluido.

| Disp. | Módulo | Etiqueta | n_params | ép.1 (s) | mediana (s) | ×min módulo | desv. int. |
|---|---|---|---|---|---|---|---|
| cpu | kernel | Kernel 3×3 | 52,138 | 19.556 | 18.467 | 1.0 | 0.0% |
| cpu | kernel | Kernel 5×5 | 54,314 | 19.971 | 18.945 | 1.026 | 0.0% |
| cpu | kernel | Kernel 5×7 | 55,674 | 20.128 | 22.145 | 1.199 | 0.0% |
| cpu | filtros | ×0.5 (4/8) | 26,138 | 18.548 | 20.649 | 1.15 | 0.0% |
| cpu | filtros | ×1 (8/16) | 52,138 | 17.671 | 17.959 | 1.0 | 0.0% |
| cpu | filtros | ×2 (16/32) | 105,866 | 22.642 | 22.826 | 1.271 | 0.0% |
| cpu | filtros | ×4 (32/64) | 220,234 | 35.847 | 36.135 | 2.012 | 0.0% |
| cpu | profundidad | A0 | 62,810 | 14.735 | 14.766 | 1.0 | 0.0% |
| cpu | profundidad | A1 | 15,770 | 15.361 | 15.707 | 1.064 | 0.0% |
| cpu | profundidad | A2 | 9,098 | 17.471 | 17.567 | 1.19 | 0.0% |
| cpu | profundidad | A3 | 52,138 | 18.419 | 17.587 | 1.191 | 0.0% |
| cpu | pooling | Max 2×2 | 52,138 | 17.816 | 17.573 | 1.189 | 0.0% |
| cpu | pooling | Avg 2×2 | 52,138 | 17.258 | 17.56 | 1.188 | 0.0% |
| cpu | pooling | Sin pool | 52,138 | 14.951 | 14.785 | 1.0 | 0.0% |
| cpu | variantes | V0 base | 52,138 | 17.934 | 18.039 | 1.022 | 0.0% |
| cpu | variantes | V1 AE | 52,691 | 19.642 | 20.237 | 1.147 | 0.0% |
| cpu | variantes | V2 BN | 52,186 | 18.949 | 19.081 | 1.081 | 0.0% |
| cpu | variantes | V3 Aug | 52,138 | 17.049 | 17.646 | 1.0 | 0.0% |
| cuda | kernel | Kernel 3×3 | 52,138 | 13.658 | 13.327 | 1.0 | 0.0% |
| cuda | kernel | Kernel 5×5 | 54,314 | 13.268 | 13.338 | 1.001 | 0.0% |
| cuda | kernel | Kernel 5×7 | 55,674 | 13.362 | 13.373 | 1.003 | 0.0% |
| cuda | filtros | ×0.5 (4/8) | 26,138 | 13.392 | 13.243 | 1.0 | 0.0% |
| cuda | filtros | ×1 (8/16) | 52,138 | 13.275 | 13.308 | 1.005 | 0.0% |
| cuda | filtros | ×2 (16/32) | 105,866 | 13.353 | 13.315 | 1.005 | 0.0% |
| cuda | filtros | ×4 (32/64) | 220,234 | 13.367 | 13.337 | 1.007 | 0.0% |
| cuda | profundidad | A0 | 62,810 | 12.708 | 12.724 | 1.0 | 0.0% |
| cuda | profundidad | A1 | 15,770 | 12.762 | 12.762 | 1.003 | 0.0% |
| cuda | profundidad | A2 | 9,098 | 13.105 | 13.133 | 1.032 | 0.0% |
| cuda | profundidad | A3 | 52,138 | 13.29 | 13.346 | 1.049 | 0.0% |
| cuda | profundidad | A4 | 21,578 | 13.346 | 13.376 | 1.051 | 0.0% |
| cuda | profundidad | A5 | 106,954 | 13.548 | 13.542 | 1.064 | 0.0% |
| cuda | pooling | Max 2×2 | 52,138 | 13.368 | 13.431 | 1.019 | 0.0% |
| cuda | pooling | Avg 2×2 | 52,138 | 13.391 | 13.369 | 1.014 | 0.0% |
| cuda | pooling | Sin pool | 52,138 | 13.229 | 13.18 | 1.0 | 0.0% |
| cuda | variantes | V0 base | 52,138 | 13.402 | 13.387 | 1.045 | 0.0% |
| cuda | variantes | V1 AE | 52,691 | 14.175 | 14.163 | 1.105 | 0.0% |
| cuda | variantes | V2 BN | 52,186 | 13.534 | 13.227 | 1.032 | 0.0% |
| cuda | variantes | V3 Aug | 52,138 | 12.886 | 12.814 | 1.0 | 0.0% |
| cuda | variantes | V4 AE+BN | 52,739 | 13.968 | 13.962 | 1.09 | 0.0% |
| cuda | variantes | V5 AE+Aug | 52,691 | 13.645 | 13.574 | 1.059 | 0.0% |
| cuda | variantes | V6 BN+Aug | 52,186 | 13.221 | 13.234 | 1.033 | 0.0% |
| cuda | variantes | V7 AE+BN+Aug | 52,739 | 13.945 | 13.973 | 1.09 | 0.0% |

## Fase 2 — Factor de dataset (arquitectura Base A3)

| Disp. | Dataset | train | K | C | mediana (s) | f_datos | f_tamaño | desv. linealidad |
|---|---|---|---|---|---|---|---|---|
| cpu | Fashion-MNIST | 60,000 | 10 | 1 | 21.088 | 1.0 | 1.0 | 0.0% |
| cpu | MNIST | 60,000 | 10 | 1 | 21.293 | 1.01 | 1.0 | 1.0% |
| cpu | EMNIST-Letters | 124,800 | 26 | 1 | 42.624 | 2.021 | 2.08 | -2.8% |
| cpu | SVHN | 73,257 | 10 | 3 | 40.712 | 1.931 | 1.221 | 58.1% |
| cuda | Fashion-MNIST | 60,000 | 10 | 1 | 13.608 | 1.0 | 1.0 | 0.0% |
| cuda | MNIST | 60,000 | 10 | 1 | 13.927 | 1.023 | 1.0 | 2.3% |
| cuda | EMNIST-Letters | 124,800 | 26 | 1 | 28.756 | 2.113 | 2.08 | 1.6% |
| cuda | SVHN | 73,257 | 10 | 3 | 21.125 | 1.552 | 1.221 | 27.1% |

## Fase 3 — Verificación de la factorización

`t(módulo, dataset) ≈ t_arq(módulo) · f_datos(dataset)`, predicho vs. medido sobre Profundidad × SVHN. Umbral de validez: error ≤ 25%.

| Disp. | f_datos(SVHN) | Predicho (s) | Medido (s) | Error | ¿Válida? |
|---|---|---|---|---|---|
| cpu | 1.931 | 126.73 | 148.13 | 16.9% | sí |
| cuda | 1.552 | 122.43 | 124.5 | 1.7% | sí |

## Fase 4.1 — num_workers del DataLoader

**Hallazgo**: `preparar_loaders()` en datos.py llama a `crear_dataloaders()` sin pasar `num_workers`, por lo que el motor SIEMPRE usa 0. No se ha corregido: es un cambio de comportamiento del motor y se decide aparte.

| Disp. | num_workers | mediana (s) | ganancia |
|---|---|---|---|
| cpu | 0 | 20.843 | ×1.0 |
| cpu | 2 | 20.765 | ×1.004 |
| cpu | 4 | 19.15 | ×1.088 |
| cpu | 8 | 20.639 | ×1.01 |
| cuda | 0 | 13.554 | ×1.0 |
| cuda | 2 | 7.043 | ×1.924 |
| cuda | 4 | 5.468 | ×2.479 |
| cuda | 8 | 5.655 | ×2.397 |


### ⚠️ Advertencia de portabilidad — num_workers en Windows y macOS

`num_workers > 0` resulta una ganancia importante, así que esta advertencia aplica:

- En Windows y macOS el `DataLoader` usa **`spawn`** en vez de `fork`. Cada worker reimporta el módulo principal, lo que **exige** que el código de arranque esté protegido por `if __name__ == "__main__":`. Sin esa guarda el programa entra en un bucle infinito de procesos al arrancar.
- El overhead de `spawn` es mucho mayor que el de `fork`, así que el `num_workers` óptimo medido aquí **no se transfiere** a Windows.
- Remedición en Victus/Windows: tarea de **Etapa 6** (portabilidad), no de §3.5. `main.py` no se ha tocado.

## Fase 4.2 — Batch size

Medición de **costo**, no recomendación de calidad: cambiar el batch cambia la dinámica de entrenamiento.

| Disp. | batch | mediana (s) | VRAM pico (GB) |
|---|---|---|---|
| cpu | 64 | 21.428 | — |
| cpu | 128 | 17.938 | — |
| cpu | 256 | 16.481 | — |
| cuda | 64 | 13.803 | 0.023 |
| cuda | 128 | 12.344 | 0.0281 |
| cuda | 256 | 11.57 | 0.0382 |

## Fase 4.3 — Tamaño del subconjunto de train

`accuracy_test` tras 3 épocas: primera idea del costo en calidad. Es el dato que alimenta la decisión, no la decisión.

| Disp. | n_train | mediana (s) | accuracy_test (3 ép.) |
|---|---|---|---|
| cpu | 2,000 | 2.717 | 0.7541 |
| cpu | 10,000 | 6.463 | 0.842 |
| cpu | 60,000 | 20.474 | 0.8891 |
| cuda | 2,000 | 2.26 | 0.7517 |
| cuda | 10,000 | 3.738 | 0.8435 |
| cuda | 60,000 | 13.647 | 0.886 |

## Fase 4.4 — Diagnóstico de paralelismo (§17, sin implementar)

| Métrica | Valor |
|---|---|
| Modelos del enjambre | 4 |
| Suma de tiempos individuales | 56.0 s |
| Enjambre secuencial | 54.66 s |
| Overhead del bucle | -2.4% |
| VRAM pico | 0.0493 GB |
| VRAM total | 11.63 GB |
| Ocupación de VRAM | 0.42% |

## Fase 5 — Validación de DIV_J_ABS_FACTOR

Modelos registrados: 92  ·  umbrales: K=10 → 23.0259, K=26 → 32.581

**max(J₀) global = 1.5882** en Fashion-MNIST / profundidad / A3 (cuda)

Criterio: max(J0) < 5.0 → **CONFIRMADO**: `DIV_J_ABS_FACTOR = 10.0` queda como definitivo.

Los 10 arranques más altos medidos:

| J₀ | Dataset | Módulo | Etiqueta | Disp. |
|---|---|---|---|---|
| 1.5882 | Fashion-MNIST | profundidad | A3 | cuda |
| 1.5882 | Fashion-MNIST | profundidad | A3 | cpu |
| 1.1431 | SVHN | variantes | V1 AE | cpu |
| 1.0421 | SVHN | profundidad | A0 | cpu |
| 1.0421 | SVHN | profundidad | A0 | cuda |
| 1.0257 | SVHN | profundidad | A1 | cuda |
| 1.0257 | SVHN | profundidad | A1 | cpu |
| 0.8825 | Fashion-MNIST | profundidad | A3 | cpu |
| 0.8825 | Fashion-MNIST | profundidad | A3 | cuda |
| 0.8654 | Fashion-MNIST | variantes | V1 AE | cuda |

## Fase 6 — Memoria

### 6.1 RAM del proceso

| Métrica | Valor |
|---|---|
| Caso | variantes × SVHN × 8 modelos × 12 épocas |
| RSS inicial | 2.028 GB |
| RSS pico | 2.028 GB |
| Snapshots acumulados | 16 |
| Tiempo total | 2059.9 s |

⚠️ **Limitación de la medida**: `ru_maxrss` es una marca de agua máxima de TODO el proceso, no del tramo medido. Que el pico coincida con el valor inicial significa que esta fase no superó lo que la batería ya tenía reservado — el número es una **cota superior** del consumo del enjambre, e incluye los 4 datasets cacheados en memoria por las fases anteriores. La aplicación real carga un solo dataset, así que consumirá menos. Para aislarlo habría que correr `--fases 6` en un proceso limpio.

### 6.2 Peso de los snapshots

Arquitectura más pesada del enjambre: 271,005 parámetros × 4 bytes = **1.034 MB por snapshot**. Con `SNAPSHOT_CADA_N=5` y 50 épocas son 10 snapshots por modelo; con 8 modelos, **0.0808 GB** proyectados.

### 6.3 VRAM

| Métrica | Valor |
|---|---|
| max_memory_allocated | 0.0859 GB |
| max_memory_reserved | 0.1113 GB |

### Proyección contra otros objetivos

| Tipo | Objetivo (GB) | Requerido (GB) | ¿Cabe? |
|---|---|---|---|
| RAM | 31.29 | 2.028 | sí |
| RAM | 16 | 2.028 | sí |
| RAM | 8 | 2.028 | sí |
| VRAM | 11.63 | 0.1113 | sí |
| VRAM | 4 | 0.1113 | sí |
