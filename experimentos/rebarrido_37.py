"""
rebarrido_37.py — experimento desechable, TalleCNN
§3.7 — rebarrido offline sobre el historial YA GUARDADO en
calibracion_37_historial.json (no reentrena nada). Rejilla extendida de
CONV_J_UMBRAL, tras confirmar que la rejilla original (5e-4..2e-3) no
producía convergencia en 30 épocas.

El veredicto de convergencia se obtiene SIEMPRE llamando a
enjambre.verificar_convergencia() con config.CONV_J_UMBRAL/CONV_TOL_ACC
sobrescritos en memoria — nunca se reimplementa el AND de las tres
condiciones para decidir si un modelo convergió.

El punto 4 (diagnóstico por condición) sí necesita el valor individual de
cond1/cond2/cond3, que verificar_convergencia() no expone (solo devuelve
el veredicto y muta contador_conv). Para eso se recalculan cond1/cond2/cond3
con las MISMAS fórmulas literales de enjambre.py (aritmética simple: dos
medias y dos comparaciones, sin ramas de lógica adicionales) y se
verifica por consistencia que (cond1 and cond2 and cond3) coincide con el
veredicto real de verificar_convergencia() en cada época — si no
coincidiera, el diagnóstico se descartaría.

No modifica config.py, enjambre.py, datos.py ni el JSON de entrada.
"""

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import config
import enjambre

RUTA_JSON = Path(__file__).parent / "calibracion_37_historial.json"
N_EPOCAS = 30

REJILLA_J_UMBRAL = [2e-3, 3e-3, 5e-3, 7.5e-3, 1e-2, 1.5e-2, 2e-2]
REJILLA_TOL_ACC = [0.0025, 0.005, 0.0075, 0.01]

COMBO_DIAGNOSTICO = (1e-2, 0.005)


def cargar_historial():
    with open(RUTA_JSON) as f:
        return json.load(f)


def primera_convergencia(historial_completo, n_clases):
    dict_sombra = {"historial": [], "contador_conv": 0,
                   "arquitectura": {"n_clases": n_clases}}
    for t in range(1, N_EPOCAS + 1):
        dict_sombra["historial"] = historial_completo[:t]
        if enjambre.verificar_convergencia(dict_sombra):
            return t, historial_completo[t - 1]["accuracy_test"]
    return None, None


def barrido(resultado):
    filas = []
    for umbral_J in REJILLA_J_UMBRAL:
        for tol_acc in REJILLA_TOL_ACC:
            config.CONV_J_UMBRAL = umbral_J
            config.CONV_TOL_ACC = tol_acc

            fila = {"CONV_J_UMBRAL": umbral_J, "CONV_TOL_ACC": tol_acc,
                    "modelos": {}}
            n_convergen = 0
            todos_D11 = True
            for modelo in resultado["modelos"]:
                t, acc = primera_convergencia(modelo["historial"], modelo["n_clases"])
                if t is not None:
                    n_convergen += 1
                    cumple = acc >= 0.80
                    if not cumple:
                        todos_D11 = False
                else:
                    cumple = None
                fila["modelos"][modelo["etiqueta"]] = {
                    "epoca": t, "accuracy_test": acc, "cumple_D11": cumple}
            fila["n_convergen"] = n_convergen
            fila["todos_D11"] = todos_D11 if n_convergen > 0 else None
            filas.append(fila)

    config.CONV_J_UMBRAL = 1e-3
    config.CONV_TOL_ACC = 0.005
    return filas


def imprimir_tabla(resultado, filas):
    print(f"\n{'=' * 100}\nTABLA — {len(REJILLA_J_UMBRAL)}×{len(REJILLA_TOL_ACC)} = "
          f"{len(filas)} combinaciones × 4 modelos\n{'=' * 100}")
    print(f"{'CONV_J_UMBRAL':>14}{'CONV_TOL_ACC':>14}  "
          + "".join(f"{m['etiqueta']:>22}" for m in resultado["modelos"])
          + f"{'convergen':>11}{'D11':>8}")
    for fila in filas:
        celdas = []
        for modelo in resultado["modelos"]:
            d = fila["modelos"][modelo["etiqueta"]]
            if d["epoca"] is None:
                celdas.append("no converge".rjust(22))
            else:
                marca = "OK" if d["cumple_D11"] else "FALLA"
                celdas.append(f"t={d['epoca']:>2} acc={d['accuracy_test']:.4f} "
                              f"[{marca}]".rjust(22))
        d11_str = "n/a" if fila["todos_D11"] is None else ("OK" if fila["todos_D11"] else "FALLA")
        print(f"{fila['CONV_J_UMBRAL']:>14.4g}{fila['CONV_TOL_ACC']:>14.4g}  "
              + "".join(celdas) + f"{fila['n_convergen']:>11}{d11_str:>8}")


def diagnostico_por_condicion(resultado):
    umbral_J, tol_acc = COMBO_DIAGNOSTICO
    config.CONV_J_UMBRAL = umbral_J
    config.CONV_TOL_ACC = tol_acc

    print(f"\n{'=' * 100}\nDIAGNÓSTICO POR CONDICIÓN — "
          f"CONV_J_UMBRAL={umbral_J}, CONV_TOL_ACC={tol_acc}\n{'=' * 100}")

    for modelo in resultado["modelos"]:
        historial = modelo["historial"]
        n_clases = modelo["n_clases"]
        dict_sombra = {"historial": [], "contador_conv": 0,
                       "arquitectura": {"n_clases": n_clases}}

        print(f"\n{modelo['etiqueta']}:")
        print(f"  {'época':>6}{'cond1(J)':>10}{'cond2(acc)':>11}{'cond3(aprend)':>14}"
              f"{'contador':>10}{'veredicto_real':>16}{'consistente':>13}")

        contador_esperado = 0
        for t in range(1, N_EPOCAS + 1):
            dict_sombra["historial"] = historial[:t]
            # Veredicto real, vía la función de producción — muta contador_conv.
            veredicto_real = enjambre.verificar_convergencia(dict_sombra)

            if t < config.CONV_VENTANA + 1:
                continue  # antes de la época 6 no hay condiciones que mostrar

            actual = historial[t - config.CONV_VENTANA:t]
            anterior = historial[t - config.CONV_VENTANA - 1:t - 1]
            mm_J_actual = sum(e["J_train"] for e in actual) / len(actual)
            mm_J_anterior = sum(e["J_train"] for e in anterior) / len(anterior)
            mm_acc_actual = sum(e["accuracy_test"] for e in actual) / len(actual)
            mm_acc_anterior = sum(e["accuracy_test"] for e in anterior) / len(anterior)

            cond1 = abs(mm_J_actual - mm_J_anterior) < config.CONV_J_UMBRAL
            cond2 = mm_acc_actual >= mm_acc_anterior - config.CONV_TOL_ACC
            cond3 = historial[t - 1]["J_test"] < math.log(n_clases) / 2

            contador_esperado = contador_esperado + 1 if (cond1 and cond2 and cond3) else 0
            consistente = (dict_sombra["contador_conv"] == contador_esperado)

            fallas = []
            if not cond1:
                fallas.append("cond1")
            if not cond2:
                fallas.append("cond2")
            if not cond3:
                fallas.append("cond3")
            resetea = " <- resetea por: " + ",".join(fallas) if fallas else ""

            print(f"  {t:>6}{str(cond1):>10}{str(cond2):>11}{str(cond3):>14}"
                  f"{dict_sombra['contador_conv']:>10}{str(veredicto_real):>16}"
                  f"{str(consistente):>13}{resetea}")

    config.CONV_J_UMBRAL = 1e-3
    config.CONV_TOL_ACC = 0.005


def dispersion_mejor_combinacion(resultado, filas):
    candidatas = [f for f in filas if f["n_convergen"] == 4 and f["todos_D11"]]
    if not candidatas:
        print(f"\n{'=' * 100}\nDISPERSIÓN — ninguna combinación logra que "
              f"converjan los 4 modelos con D11 OK\n{'=' * 100}")
        return

    # Criterio explícito de "mejor": entre las combinaciones donde convergen
    # los 4 modelos y D11 se cumple, la de CONV_J_UMBRAL más ajustado (más
    # exigente) — si hay empate, la de CONV_TOL_ACC más ajustado.
    mejor = min(candidatas, key=lambda f: (f["CONV_J_UMBRAL"], f["CONV_TOL_ACC"]))

    epocas = [mejor["modelos"][m["etiqueta"]]["epoca"] for m in resultado["modelos"]]
    print(f"\n{'=' * 100}\nDISPERSIÓN — mejor combinación por criterio "
          f"'CONV_J_UMBRAL más ajustado con los 4 convergiendo y D11 OK'\n{'=' * 100}")
    print(f"CONV_J_UMBRAL={mejor['CONV_J_UMBRAL']}, "
          f"CONV_TOL_ACC={mejor['CONV_TOL_ACC']}")
    for m in resultado["modelos"]:
        d = mejor["modelos"][m["etiqueta"]]
        print(f"  {m['etiqueta']:<22} época={d['epoca']:>2}  "
              f"accuracy_test={d['accuracy_test']:.4f}")
    print(f"  Dispersión (t_max - t_min): {max(epocas) - min(epocas)} épocas "
          f"(t_min={min(epocas)}, t_max={max(epocas)})")

    print(f"\nTodas las combinaciones candidatas (4/4 convergen, D11 OK):")
    for f in sorted(candidatas, key=lambda f: (f["CONV_J_UMBRAL"], f["CONV_TOL_ACC"])):
        epocas_f = [f["modelos"][m["etiqueta"]]["epoca"] for m in resultado["modelos"]]
        print(f"  CONV_J_UMBRAL={f['CONV_J_UMBRAL']:>7}  "
              f"CONV_TOL_ACC={f['CONV_TOL_ACC']:>7}  "
              f"épocas={epocas_f}  dispersión={max(epocas_f) - min(epocas_f)}")


def main():
    resultado = cargar_historial()
    filas = barrido(resultado)
    imprimir_tabla(resultado, filas)

    print(f"\n{'=' * 100}\nFRONTERA — modelos que convergen por combinación\n{'=' * 100}")
    print(f"{'CONV_J_UMBRAL':>14}{'CONV_TOL_ACC':>14}{'n_convergen (/4)':>18}{'D11':>8}")
    for fila in filas:
        d11_str = "n/a" if fila["todos_D11"] is None else ("OK" if fila["todos_D11"] else "FALLA")
        print(f"{fila['CONV_J_UMBRAL']:>14.4g}{fila['CONV_TOL_ACC']:>14.4g}"
              f"{fila['n_convergen']:>18}{d11_str:>8}")

    diagnostico_por_condicion(resultado)
    dispersion_mejor_combinacion(resultado, filas)


if __name__ == "__main__":
    main()
