"""
experimentos/verificar_selector_dataset.py — TalleCNN
Arnés del selector de conjunto de datos: la ÚNICA cosa de esa tanda
que corre en silencio y no se ve — que el conjunto de datos entre en la firma
del enjambre (D181) y, con ella, en la clave de repintado de Panel 4 (D177).

Invocación, desde la RAÍZ del proyecto:
    PYTHONPATH=. python experimentos/verificar_selector_dataset.py
o, con el entorno sin activar:
    PYTHONPATH=. conda run --no-capture-output -n tallecnn \
        python experimentos/verificar_selector_dataset.py

Salida: código 0 si TODAS las verificaciones pasan, 1 en cualquier otro caso.

POR QUÉ SOLO ESTO. Todo lo demás de esta tanda es fallo VISIBLE y se comprueba
abriendo el programa: si el aviso de carga sale antes de congelarse, si el
carrete se repuebla, si la notación de la barra cambia, si los textos de Panel
3 caben. Esto no. Una firma a la que le falta un campo corre limpio, no lanza,
no imprime nada, y deja Panel 4 enseñando los números del conjunto anterior —
números plausibles, del modelo equivocado.

QUÉ SE COMPRUEBA

  V1 — EL CONJUNTO DE DATOS ESTÁ EN LA CLAVE DE PANEL 4 (D181). Se genera con
       enjambre.generar_enjambre el enjambre de Kernel para Fashion-MNIST y
       después el de Kernel para EMNIST-Letters, se colocan por turnos en
       orq.motor.modelos con estados.app.dataset a juego y el estado en IDLE, y
       se comprueba que ui._clave_panel4() DIFIERE entre los dos.

       EL CASO ES EXACTAMENTE ESE, y no uno cualquiera: mismo módulo, mismo
       número de modelos, mismos ids, mismas variantes, y lado nativo 28 los
       dos. Ninguno de los cinco campos que la firma tenía antes de D181
       cambia. Sin el sexto, la clave no se mueve, Panel 4 no se repinta, y la
       pestaña de accuracy y parámetros se queda con los parámetros de
       Fashion-MNIST —10 salidas y FC(64)— teniendo EMNIST cargado, que tiene
       26 y FC(128).

       CONTROL NEGATIVO: lo mismo, sustituyendo orq.firma_enjambre por la
       versión de CINCO campos —la de antes de D181, reconstruida aquí— y
       comprobando que entonces la clave NO difiere. Sin este control, V1
       pasaría igual con las dos firmas si algún otro campo de la clave se
       moviera por su cuenta, y no estaría comprobando nada.

NO SE CARGA NINGÚN CONJUNTO DE DATOS. generar_enjambre solo necesita el NOMBRE
del conjunto, para leer su arquitectura Base de config; no toca disco ni
descarga nada. Por eso motor.imagenes_carrete se queda en None y el lado nativo
de la firma vale None en los dos casos, que es justamente el punto: el lado no
distingue estos dos conjuntos ni con el carrete cargado, porque los dos son de
28x28.

SIN VENTANA Y SIN VIEWPORT: _clave_panel4 solo lee estado, no dibuja.

Ningún veredicto está cableado a True.
"""
import sys

import app as orq
import config
import enjambre
import estados
import ui


def _montar(dataset):
    """Deja el motor y el estado como si ese conjunto estuviera cargado y su
    enjambre de Kernel recién generado, en IDLE. No carga nada de disco."""
    estados.app.dataset = dataset
    estados.app.estado = estados.IDLE
    estados.app.epoca = 0
    orq.motor.modulo_activo = "kernel"
    orq.motor.modelos = enjambre.generar_enjambre(
        "kernel", dataset, orq.motor.semilla, estados.app.dispositivo,
        seleccion=orq.motor.seleccion_modulo["kernel"])
    return ui._clave_panel4()


def _firma_de_cinco_campos():
    """La firma ANTERIOR a D181, reconstruida tal cual estaba: los mismos cinco
    campos y en el mismo orden, sin el conjunto de datos al final. Se escribe
    aquí y no se importa de ningún sitio porque en el código ya no existe; es
    el control negativo, y un control negativo que llamara a la versión nueva
    no sería un control."""
    if not orq.motor.modelos:
        return None
    lado = None
    if orq.motor.imagenes_carrete:
        for imagen in orq.motor.imagenes_carrete:
            if imagen is not None:
                lado = int(imagen.shape[-1])
                break
    return (orq.motor.modulo_activo,
            len(orq.motor.modelos),
            tuple(m["id"] for m in orq.motor.modelos),
            lado,
            tuple(m["variante"] for m in orq.motor.modelos))


def main():
    print("verificar_selector_dataset — D181: el conjunto de datos en la "
          "firma y en la clave de Panel 4")
    print("SIN VENTANA. No se carga ningún conjunto de datos.")
    print()

    fallos = 0

    # ── V1 ──────────────────────────────────────────────────────────────────
    clave_fashion = _montar("Fashion-MNIST")
    clave_emnist = _montar("EMNIST-Letters")

    print("V1 — la clave de Panel 4 con la firma de SEIS campos (D181)")
    print(f"     Fashion-MNIST : {clave_fashion}")
    print(f"     EMNIST-Letters: {clave_emnist}")
    difieren = clave_fashion != clave_emnist
    print(f"     ¿difieren? {difieren}  (esperado: True)")
    if not difieren:
        fallos += 1
        print("     FALLO: la clave no distingue los dos conjuntos, así que "
              "Panel 4 no se repintaría al cambiar.")
    print()

    # ── Control negativo ────────────────────────────────────────────────────
    firma_nueva = orq.firma_enjambre
    orq.firma_enjambre = _firma_de_cinco_campos
    try:
        clave_fashion_5 = _montar("Fashion-MNIST")
        clave_emnist_5 = _montar("EMNIST-Letters")
    finally:
        orq.firma_enjambre = firma_nueva

    print("CONTROL NEGATIVO — la misma clave con la firma de CINCO campos")
    print(f"     Fashion-MNIST : {clave_fashion_5}")
    print(f"     EMNIST-Letters: {clave_emnist_5}")
    difieren_5 = clave_fashion_5 != clave_emnist_5
    print(f"     ¿difieren? {difieren_5}  (esperado: False)")
    if difieren_5:
        fallos += 1
        print("     EL CONTROL NO DISTINGUE: la clave se mueve por su cuenta, "
              "por algún campo que no es la firma, así que V1 pasaría con las "
              "dos firmas y no estaría comprobando nada.")
    print()

    if fallos == 0:
        print("TODO PASA.")
        return 0
    print(f"{fallos} verificación(es) fallaron.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
