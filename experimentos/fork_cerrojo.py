"""
fork_cerrojo.py — fork() en un programa con hilos hereda un cerrojo tomado.

Un hilo escribe en sys.stdout. El hilo principal hace fork() una y otra
vez; cada hijo escribe una línea en sys.stdout y termina.

Sin -u, sys.stdout se apoya en un io.BufferedWriter, que protege su búfer
con un cerrojo. fork() copia la memoria del proceso, cerrojo incluido y en
el estado en que esté, pero en el hijo solo existe el hilo que llamó a
fork(). Si el fork() cae mientras el hilo escritor tiene el cerrojo, el
hijo nace con él tomado y nadie va a soltarlo: su primera escritura se
bloquea para siempre. El padre lo espera PLAZO_S y lo mata.

Con -u (o PYTHONUNBUFFERED=1) no hay BufferedWriter ni cerrojo que heredar.

Uso (la salida del escritor se tira; el informe va por el descriptor 2):
    python    fork_cerrojo.py > /dev/null
    python -u fork_cerrojo.py > /dev/null
    python    fork_cerrojo.py 0.02 0.02 > /dev/null

Los dos números opcionales hacen que el escritor trabaje a ráfagas:
escribe sin parar durante el primero (en segundos) y descansa el segundo.
Sin ellos escribe siempre, tiene el cerrojo casi todo el tiempo y casi
todos los hijos se bloquean. Con ráfagas solo se bloquean los hijos cuyo
fork() cae dentro de una ráfaga: el fallo se vuelve intermitente.

Ojo: si el entorno ya define PYTHONUNBUFFERED, la corrida "sin -u" también
va sin búfer. La primera línea del informe dice qué tipo de búfer hay.
"""
import os
import signal
import sys
import threading
import time

N_HIJOS = 100      # fork() que se intentan
PLAZO_S = 0.5      # lo que se espera a cada hijo antes de darlo por bloqueado

RAFAGA_S = float(sys.argv[1]) if len(sys.argv) > 1 else None
DESCANSO_S = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0


def informe(texto):
    """Escribe al descriptor 2 sin pasar por sys.stderr: el informe no
    puede depender de ningún cerrojo de E/S de Python."""
    os.write(2, (texto + "\n").encode())


def escritor():
    """Escribe en sys.stdout sin parar o a ráfagas."""
    linea = "x" * 500 + "\n"
    while True:
        if RAFAGA_S is None:
            sys.stdout.write(linea)
            continue
        fin = time.monotonic() + RAFAGA_S
        while time.monotonic() < fin:
            sys.stdout.write(linea)
        time.sleep(DESCANSO_S)


def esperar(pid):
    """True si el hijo termina dentro del plazo; si no, lo mata y da False."""
    limite = time.monotonic() + PLAZO_S
    while time.monotonic() < limite:
        terminado, _ = os.waitpid(pid, os.WNOHANG)
        if terminado:
            return True
        time.sleep(0.001)
    os.kill(pid, signal.SIGKILL)
    os.waitpid(pid, 0)
    return False


def main():
    informe(f"Python {sys.version.split()[0]}, "
            f"sys.stdout.buffer es {type(sys.stdout.buffer).__name__}")
    threading.Thread(target=escritor, daemon=True).start()
    time.sleep(0.1)

    bloqueados = 0
    for _ in range(N_HIJOS):
        pid = os.fork()
        if pid == 0:                        # hijo: un solo hilo, este
            sys.stdout.write("hijo\n")      # aquí se bloquea si heredó
            sys.stdout.flush()              # el cerrojo tomado
            os._exit(0)
        if not esperar(pid):
            bloqueados += 1

    informe(f"{bloqueados} de {N_HIJOS} hijos bloqueados, "
            f"{bloqueados * PLAZO_S:.1f} s perdidos esperándolos")


if __name__ == "__main__":
    main()
