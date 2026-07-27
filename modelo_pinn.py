"""Red neuronal informada por física (PINN) para theta(t) de un péndulo simple."""
import matplotlib.pyplot as plt
import tensorflow as tf

from configuracion import G


def construir_modelo_pinn():
    return tf.keras.Sequential([
        tf.keras.layers.Input(shape=(1,)),
        tf.keras.layers.Dense(32, activation="tanh"),
        tf.keras.layers.Dense(32, activation="tanh"),
        tf.keras.layers.Dense(1),
    ])


def derivadas_theta(modelo, t):
    """Calcula theta, dtheta/dt y d2theta/dt2 usando diferenciación automática."""
    with tf.GradientTape() as tape2:
        tape2.watch(t)
        with tf.GradientTape() as tape1:
            tape1.watch(t)
            theta = modelo(t)
        dtheta = tape1.gradient(theta, t)
    d2theta = tape2.gradient(dtheta, t)
    return theta, dtheta, d2theta


def entrenar_pinn(modelo_pinn, t_train, theta_train, t_grid, largo, alpha=1.0, epocas=1000, lr=1e-3):
    """Entrena la PINN combinando el error de ajuste a los datos con el residuo
    de la ecuación del péndulo simple: theta'' + (g/L) sin(theta) = 0.
    """
    t_train_tf = tf.convert_to_tensor(t_train, dtype=tf.float32)
    theta_train_tf = tf.convert_to_tensor(theta_train, dtype=tf.float32)
    t_phys = tf.convert_to_tensor(t_grid, dtype=tf.float32)

    omega2 = G / largo
    optimizer = tf.keras.optimizers.Adam(learning_rate=lr)

    loss_history = []
    loss_data_history = []
    loss_phys_history = []

    for epoch in range(epocas):
        with tf.GradientTape() as tape:
            pred_train = modelo_pinn(t_train_tf)
            loss_data = tf.reduce_mean(tf.square(pred_train - theta_train_tf))

            theta_phys, _, d2theta = derivadas_theta(modelo_pinn, t_phys)
            residual = d2theta + omega2 * tf.sin(theta_phys)
            loss_phys = tf.reduce_mean(tf.square(residual))

            loss = loss_data + alpha * loss_phys

        gradients = tape.gradient(loss, modelo_pinn.trainable_variables)
        optimizer.apply_gradients(zip(gradients, modelo_pinn.trainable_variables))

        loss_history.append(loss.numpy())
        loss_data_history.append(loss_data.numpy())
        loss_phys_history.append(loss_phys.numpy())

        if epoch % 100 == 0:
            print(epoch, loss.numpy())

    return loss_history, loss_data_history, loss_phys_history


def graficar_loss_pinn(loss_history, loss_data_history, loss_phys_history, ruta_salida=None):
    fig = plt.figure(figsize=(7, 4))
    plt.plot(loss_history, label="Loss total")
    plt.plot(loss_data_history, label="Datos")
    plt.plot(loss_phys_history, label="Física")
    plt.yscale("log")
    plt.xlabel("Época")
    plt.ylabel("Loss")
    plt.legend()

    if ruta_salida:
        plt.savefig(ruta_salida)
        plt.close(fig)
