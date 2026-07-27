"""Configuración común del proyecto: reproducibilidad y estilo de gráficos."""
import random

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

SEED = 42
G = 9.81  # aceleración de gravedad [m/s^2]


def fijar_semillas(seed=SEED):
    """Fija las semillas aleatorias para que los resultados sean reproducibles."""
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def estilo_bonito():
    """Configura el estilo de los gráficos (paleta rosada)."""
    plt.rcParams["figure.figsize"] = (7, 5)
    plt.rcParams["figure.dpi"] = 120
    plt.rcParams["axes.grid"] = True
    plt.rcParams["grid.alpha"] = 0.3
    plt.rcParams["axes.prop_cycle"] = plt.cycler(
        color=["#FFC0CB", "#FF80A0", "#FF4080", "#E00040", "#A00020"]
    )
