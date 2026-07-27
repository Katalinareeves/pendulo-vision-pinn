"""Red neuronal simple para ajustar theta(t), sin información física."""
import matplotlib.pyplot as plt
import tensorflow as tf


def construir_modelo_nn():
    modelo = tf.keras.Sequential([
        tf.keras.layers.Input((1,)),
        tf.keras.layers.Dense(32, activation="tanh"),
        tf.keras.layers.Dense(32, activation="tanh"),
        tf.keras.layers.Dense(1),
    ])
    modelo.summary()
    return modelo


def entrenar_modelo_nn(modelo, t_train, theta_train, t_val, theta_val, epocas=500):
    modelo.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="mse")

    historia = modelo.fit(
        t_train,
        theta_train,
        validation_data=(t_val, theta_val),
        epochs=epocas,
        verbose=0,
    )

    return historia


def graficar_loss_nn(historia, ruta_salida=None):
    fig = plt.figure()
    plt.plot(historia.history["loss"], label="Entrenamiento")
    plt.plot(historia.history["val_loss"], label="Validación")
    plt.yscale("log")
    plt.xlabel("Época")
    plt.ylabel("Loss")
    plt.legend()

    if ruta_salida:
        plt.savefig(ruta_salida)
        plt.close(fig)
