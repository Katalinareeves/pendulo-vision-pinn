# Tracking de un péndulo + red neuronal informada por física (PINN)

Proyecto para el curso Modelos Computacionales para la Física y Astronomía (PCFI 261), hecho en colaboración con compañeros.

A partir de un video de un péndulo oscilando:

1. Se sigue la posición de la pelota cuadro a cuadro filtrando por color (HSV) con OpenCV.
2. Se calcula el ángulo θ(t) respecto de un punto de suspensión.
3. Se ajusta θ(t) con dos modelos:
   - Una red neuronal simple (**NN**), entrenada solo con los datos.
   - Una red neuronal informada por física (**PINN**), que además penaliza el
     residuo de la ecuación del péndulo simple: θ'' + (g/L)·sin(θ) = 0.
4. Se comparan ambos modelos (curvas de pérdida, ajuste a los datos y MSE).

## Estructura

- `configuracion.py` — semillas aleatorias y estilo de gráficos.
- `tracking.py` — lectura del video y tracking de la pelota por color.
- `angulo.py` — limpieza de la trayectoria, cálculo de θ(t) y split train/val.
- `modelo_nn.py` — red neuronal simple.
- `modelo_pinn.py` — red informada por física (PINN) y su entrenamiento.
- `comparar.py` — comparación de modelos y guardado.
- `main.py` — corre el pipeline completo.

## Cómo correrlo

1. Instalar dependencias:
   ```
   pip install -r requirements.txt
   ```
2. Poner tu video del péndulo en `data/pendulo.mp4` (el video no se incluye en este repo).
3. Ejecutar:
   ```
   python main.py --video data/pendulo.mp4 --t-inicio 2.0 --largo 0.80
   ```
   - `--t-inicio`: segundo del video desde el cual se empieza a trackear (para
     saltarse, por ejemplo, el instante en que alguien suelta el péndulo con la mano).
   - `--largo`: largo del hilo del péndulo, medido experimentalmente (en metros).

Al correrlo se abrirá una ventana pidiendo hacer click en el punto de
suspensión del péndulo en la imagen. Si se cierra sin hacer click (o no hay
backend gráfico interactivo disponible), se usa el centro de la imagen por defecto.

Los resultados (CSV de la trayectoria, modelos entrenados y figuras) quedan en `outputs/`.

## Notas

- El tracking está calibrado para una pelota de color **azul**. Si usas otro
  color, ajusta `LOWER_BLUE` / `UPPER_BLUE` en `tracking.py` según el rango HSV
  correspondiente.
