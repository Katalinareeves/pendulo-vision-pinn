"""Limpieza de la trayectoria, cálculo del ángulo del péndulo y split train/val."""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

from configuracion import SEED


def limpiar_trayectoria(datos):
    """Interpola las detecciones faltantes y descarta lo que no se pudo rellenar."""
    datos = datos.copy()
    datos["x"] = datos["x"].interpolate()
    datos["y"] = datos["y"].interpolate()
    datos = datos.dropna()
    datos.reset_index(drop=True, inplace=True)
    return datos


def seleccionar_punto_suspension(frame_rgb, ancho, alto):
    """Pide un click en la imagen para marcar el punto de suspensión del péndulo.

    Si no se hace click (o no hay backend interactivo disponible), usa el
    centro de la imagen como valor por defecto.
    """
    try:
        plt.figure(figsize=(6, 8))
        plt.imshow(frame_rgb)
        plt.title("Selecciona el punto de suspensión (o cierra la ventana para usar el centro)")
        plt.grid(False)
        plt.axis("off")
        punto = plt.ginput(1)
        plt.close()
    except Exception:
        punto = []

    if len(punto) > 0:
        x0, y0 = punto[0]
        print(f"Punto seleccionado: x0 = {x0:.2f}, y0 = {y0:.2f}")
    else:
        x0 = ancho / 2
        y0 = alto / 2
        print(f"No se seleccionó ningún punto. Usando el centro de la imagen: x0 = {x0:.2f}, y0 = {y0:.2f}")

    return x0, y0


def calcular_theta(datos, x0, y0):
    """Calcula el ángulo del péndulo respecto del punto de suspensión."""
    datos = datos.copy()
    dx = datos["x"] - x0
    dy = datos["y"] - y0
    datos["theta"] = np.arctan2(dx, dy)
    return datos


def graficar_theta(datos, ruta_salida=None):
    fig = plt.figure()
    plt.plot(datos["t"], datos["theta"])
    plt.xlabel("Tiempo [s]")
    plt.ylabel(r"$\theta$ [rad]")
    plt.title("Ángulo del péndulo")

    if ruta_salida:
        plt.savefig(ruta_salida)
        plt.close(fig)


def dividir_train_val(datos, test_size=0.2, seed=SEED):
    """Separa (t, theta) en conjuntos de entrenamiento y validación."""
    t = datos["t"].values.reshape(-1, 1)
    theta = datos["theta"].values.reshape(-1, 1)

    t_train, t_val, theta_train, theta_val = train_test_split(
        t, theta, test_size=test_size, random_state=seed, shuffle=True
    )

    print(len(t_train), len(t_val))

    return t_train, t_val, theta_train, theta_val
