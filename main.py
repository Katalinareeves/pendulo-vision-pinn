"""Pipeline completo: tracking de un péndulo en video, y ajuste de theta(t)
con una red neuronal simple vs. una red informada por física (PINN).
"""
import argparse
import os

import numpy as np

from configuracion import fijar_semillas, estilo_bonito
from tracking import (
    abrir_video,
    info_video,
    mostrar_frames_muestra,
    leer_frame,
    a_rgb,
    mostrar_frame_hsv,
    mostrar_deteccion,
    trackear_pelota,
    graficar_posiciones,
    graficar_trayectoria,
)
from angulo import (
    limpiar_trayectoria,
    seleccionar_punto_suspension,
    calcular_theta,
    graficar_theta,
    dividir_train_val,
)
from modelo_nn import construir_modelo_nn, entrenar_modelo_nn, graficar_loss_nn
from modelo_pinn import construir_modelo_pinn, entrenar_pinn, graficar_loss_pinn
from comparar import graficar_comparacion, calcular_mse, guardar_modelos


def main():
    parser = argparse.ArgumentParser(
        description="Tracking de un péndulo en video y comparación NN vs PINN"
    )
    parser.add_argument("--video", default="data/pendulo.mp4", help="Ruta al video del péndulo")
    parser.add_argument("--t-inicio", type=float, default=2.0, help="Segundo desde el cual analizar el movimiento")
    parser.add_argument("--largo", type=float, default=0.80, help="Largo del hilo del péndulo medido experimentalmente [m]")
    parser.add_argument("--epocas-nn", type=int, default=500)
    parser.add_argument("--epocas-pinn", type=int, default=1000)
    args = parser.parse_args()

    fijar_semillas()
    estilo_bonito()

    salida = "outputs"
    figuras = os.path.join(salida, "figuras")
    os.makedirs(figuras, exist_ok=True)

    # --- Inspección del video ---
    cap = abrir_video(args.video)
    fps, n_frames, ancho, alto = info_video(cap)
    cap.release()

    mostrar_frames_muestra(args.video, n_frames, ruta_salida=os.path.join(figuras, "frames_muestra.png"))

    frame_inicio = int(args.t_inicio * fps)
    frame_ref = leer_frame(args.video, frame_inicio)
    frame_rgb = a_rgb(frame_ref)

    mostrar_frame_hsv(frame_ref, ruta_salida=os.path.join(figuras, "rgb_vs_hsv.png"))
    mostrar_deteccion(frame_ref, ruta_salida=os.path.join(figuras, "deteccion.png"))

    # --- Tracking de la pelota ---
    datos = trackear_pelota(args.video, frame_inicio, fps)
    print(f"Frames analizados : {len(datos)}")
    print(f"Detecciones       : {datos['x'].notna().sum()}")
    print(f"Sin detección     : {datos['x'].isna().sum()}")

    datos = limpiar_trayectoria(datos)
    datos.to_csv(os.path.join(salida, "trayectoria.csv"), index=False)

    graficar_posiciones(
        datos,
        ruta_salida_x=os.path.join(figuras, "posicion_x.png"),
        ruta_salida_y=os.path.join(figuras, "posicion_y.png"),
    )
    graficar_trayectoria(datos, ruta_salida=os.path.join(figuras, "trayectoria.png"))

    # --- Ángulo del péndulo ---
    x0, y0 = seleccionar_punto_suspension(frame_rgb, ancho, alto)
    datos = calcular_theta(datos, x0, y0)
    graficar_theta(datos, ruta_salida=os.path.join(figuras, "theta.png"))

    t_train, t_val, theta_train, theta_val = dividir_train_val(datos)

    # --- Red neuronal simple ---
    modelo_nn = construir_modelo_nn()
    historia = entrenar_modelo_nn(modelo_nn, t_train, theta_train, t_val, theta_val, epocas=args.epocas_nn)
    graficar_loss_nn(historia, ruta_salida=os.path.join(figuras, "loss_nn.png"))

    # --- PINN ---
    t = datos["t"].values.reshape(-1, 1)
    theta = datos["theta"].values.reshape(-1, 1)
    t_grid = np.linspace(t.min(), t.max(), 500).reshape(-1, 1)

    modelo_pinn = construir_modelo_pinn()
    loss_total, loss_data, loss_phys = entrenar_pinn(
        modelo_pinn, t_train, theta_train, t_grid, largo=args.largo, epocas=args.epocas_pinn
    )
    graficar_loss_pinn(loss_total, loss_data, loss_phys, ruta_salida=os.path.join(figuras, "loss_pinn.png"))

    # --- Comparación ---
    theta_pinn = modelo_pinn.predict(t_grid, verbose=0)
    theta_nn = modelo_nn.predict(t_grid, verbose=0)
    graficar_comparacion(datos, t_grid, theta_nn, theta_pinn, ruta_salida=os.path.join(figuras, "comparacion.png"))

    theta_nn_exp = modelo_nn.predict(t, verbose=0)
    theta_pinn_exp = modelo_pinn.predict(t, verbose=0)

    mse_nn = calcular_mse(theta, theta_nn_exp)
    mse_pinn = calcular_mse(theta, theta_pinn_exp)
    print(f"MSE NN   : {mse_nn:.6e}")
    print(f"MSE PINN : {mse_pinn:.6e}")

    guardar_modelos(modelo_nn, modelo_pinn, carpeta=salida)


if __name__ == "__main__":
    main()
