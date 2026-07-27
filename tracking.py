"""Tracking de la pelota del péndulo en un video, filtrando por color (HSV)."""
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

LOWER_BLUE = np.array([90, 70, 50])
UPPER_BLUE = np.array([135, 255, 255])
KERNEL = np.ones((5, 5), np.uint8)


def abrir_video(video_path):
    """Abre el video y valida que se pudo leer."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"No se pudo abrir el video: {video_path}")
    return cap


def info_video(cap):
    """Imprime y retorna fps, cantidad de frames, ancho y alto del video."""
    fps = cap.get(cv2.CAP_PROP_FPS)
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    ancho = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    alto = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duracion = n_frames / fps

    print(f"FPS: {fps:.2f}")
    print(f"Frames: {n_frames}")
    print(f"Resolución: {ancho} x {alto}")
    print(f"Duración: {duracion:.2f} s")

    return fps, n_frames, ancho, alto


def mostrar_frames_muestra(video_path, n_frames, n_muestras=9, ruta_salida=None):
    """Muestra una grilla con frames repartidos a lo largo del video."""
    cap = abrir_video(video_path)
    frames = np.linspace(0, n_frames - 1, n_muestras, dtype=int)

    fig, ax = plt.subplots(3, 3, figsize=(9, 13))

    for eje, i in zip(ax.ravel(), frames):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, frame = cap.read()
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        eje.imshow(frame)
        eje.set_title(f"Frame {i}")
        eje.axis("off")

    cap.release()
    plt.tight_layout()

    if ruta_salida:
        plt.savefig(ruta_salida)
        plt.close(fig)


def leer_frame(video_path, indice_frame):
    """Lee un frame puntual del video (en BGR, tal como lo entrega OpenCV)."""
    cap = abrir_video(video_path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, indice_frame)
    ok, frame = cap.read()
    cap.release()

    if not ok:
        raise RuntimeError(f"No se pudo leer el frame {indice_frame}")

    return frame


def a_rgb(frame_bgr):
    return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)


def mostrar_frame_hsv(frame_bgr, ruta_salida=None):
    """Muestra el frame en RGB y en HSV, lado a lado. Retorna la versión HSV."""
    frame_rgb = a_rgb(frame_bgr)
    frame_hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)

    fig, ax = plt.subplots(1, 2, figsize=(12, 5))

    ax[0].imshow(frame_rgb)
    ax[0].set_title("RGB")
    ax[0].axis("off")

    ax[1].imshow(frame_hsv)
    ax[1].set_title("HSV")
    ax[1].axis("off")

    plt.tight_layout()

    if ruta_salida:
        plt.savefig(ruta_salida)
        plt.close(fig)

    return frame_hsv


def crear_mascara(frame_hsv, lower=LOWER_BLUE, upper=UPPER_BLUE, kernel=KERNEL):
    """Genera la máscara binaria de la pelota a partir del rango de color."""
    mask = cv2.inRange(frame_hsv, lower, upper)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask


def detectar_centro(mask):
    """Detecta el centro de la pelota (contorno más grande de la máscara)."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if len(contours) == 0:
        return np.nan, np.nan

    contorno = max(contours, key=cv2.contourArea)
    M = cv2.moments(contorno)

    if M["m00"] == 0:
        return np.nan, np.nan

    cx = M["m10"] / M["m00"]
    cy = M["m01"] / M["m00"]
    return cx, cy


def mostrar_deteccion(frame_bgr, ruta_salida=None):
    """Muestra el frame con un punto marcado en el centro detectado de la pelota."""
    frame_rgb = a_rgb(frame_bgr)
    frame_hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    mask = crear_mascara(frame_hsv)
    cx, cy = detectar_centro(mask)

    frame_det = frame_rgb.copy()
    cv2.circle(frame_det, (int(cx), int(cy)), 10, (255, 0, 0), -1)

    fig = plt.figure()
    plt.imshow(frame_det)
    plt.axis("off")
    plt.title("Pelota detectada")

    if ruta_salida:
        plt.savefig(ruta_salida)
        plt.close(fig)


def trackear_pelota(video_path, frame_inicio, fps):
    """Recorre el video desde frame_inicio hasta el final, siguiendo la pelota."""
    cap = abrir_video(video_path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_inicio)

    t, x, y = [], [], []
    idx_frame = frame_inicio

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        frame_hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = crear_mascara(frame_hsv)
        cx, cy = detectar_centro(mask)

        t.append(idx_frame / fps)
        x.append(cx)
        y.append(cy)

        idx_frame += 1

    cap.release()

    return pd.DataFrame({"t": t, "x": x, "y": y})


def graficar_posiciones(datos, ruta_salida_x=None, ruta_salida_y=None):
    """Grafica x(t) e y(t) por separado."""
    fig_x = plt.figure()
    plt.plot(datos["t"], datos["x"])
    plt.xlabel("Tiempo [s]")
    plt.ylabel("x [px]")
    plt.title("Posición horizontal")
    if ruta_salida_x:
        plt.savefig(ruta_salida_x)
        plt.close(fig_x)

    fig_y = plt.figure()
    plt.plot(datos["t"], datos["y"])
    plt.xlabel("Tiempo [s]")
    plt.ylabel("y [px]")
    plt.title("Posición vertical")
    if ruta_salida_y:
        plt.savefig(ruta_salida_y)
        plt.close(fig_y)


def graficar_trayectoria(datos, ruta_salida=None):
    """Grafica la trayectoria (x, y) de la pelota."""
    fig = plt.figure(figsize=(6, 6))
    plt.scatter(datos["x"], datos["y"], s=6)
    plt.gca().invert_yaxis()
    plt.axis("equal")
    plt.xlabel("x [px]")
    plt.ylabel("y [px]")
    plt.title("Trayectoria")

    if ruta_salida:
        plt.savefig(ruta_salida)
        plt.close(fig)
