"""Comparación entre la red neuronal simple y la PINN, y guardado de modelos."""
import os

import numpy as np
import matplotlib.pyplot as plt


def graficar_comparacion(datos, t_grid, theta_nn, theta_pinn, ruta_salida=None):
    fig = plt.figure(figsize=(8, 4))
    plt.plot(datos["t"], datos["theta"], ".", label="Datos")
    plt.plot(t_grid, theta_nn, label="NN")
    plt.plot(t_grid, theta_pinn, linewidth=2, label="PINN")
    plt.xlabel("Tiempo [s]")
    plt.ylabel(r"$\theta$ [rad]")
    plt.legend()

    if ruta_salida:
        plt.savefig(ruta_salida)
        plt.close(fig)


def calcular_mse(theta_real, theta_pred):
    return np.mean((theta_real - theta_pred) ** 2)


def guardar_modelos(modelo_nn, modelo_pinn, carpeta="outputs"):
    os.makedirs(carpeta, exist_ok=True)
    modelo_nn.save(os.path.join(carpeta, "modelo_nn.keras"))
    modelo_pinn.save(os.path.join(carpeta, "modelo_pinn.keras"))
