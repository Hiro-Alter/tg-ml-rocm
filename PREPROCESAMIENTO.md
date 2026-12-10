# Preparación de HaGRIDv2 para el entrenamiento

Las imágenes originales se organizan por clase, mientras que los archivos JSON de HaGRIDv2 determinan qué imágenes se usan para entrenamiento, validación y prueba. La reconstrucción conserva los identificadores de imagen y las particiones por sujeto de las diez clases de AeroVis.

## Recorte y preparación

El script `preparar_recortes.py` reconstruye cada región de interés a partir de la caja anotada de la mano. Para ello, ajusta un recorte cuadrado a los límites de la imagen, lo redimensiona a 224 × 224 píxeles mediante Lanczos y lo guarda en JPEG con Pillow. OpenCV lee ese recorte, lo convierte a escala de grises y aplica el estiramiento de contraste, la corrección gamma, CLAHE y la máscara de enfoque antes de guardar un segundo JPEG. Al leer la imagen mejorada, el cargador de ImageFolder replica el gris en tres canales, escala los valores al intervalo [0, 1] y aplica la normalización de ImageNet.

Ejecute el comando desde la raíz del repositorio con Python, Pillow, NumPy y OpenCV disponibles.

```text
python scripts/preparacion_historica/preparar_recortes.py ORIGINALES ANOTACIONES SALIDA --clases dislike fist like palm peace peace_inverted rock stop two_up two_up_inverted
```

La salida se organiza en los directorios `hagridv2_ROI_224`, `hagridv2_ROI_224_processed` y `annotations_ROI_224`. Es posible ejecutar un piloto con `--muestra 8 --split test --clases fist palm` cuando solo se dispone de fotografías originales del conjunto de prueba.

## Organización de ImageFolder

Desde la raíz del repositorio de entrenamiento, use los JSON y los JPEG preparados para crear el ImageFolder mediante enlaces simbólicos, con los permisos que requiera el sistema operativo.

```text
python scripts/prepare_imagefolder.py --annotations SALIDA/annotations_ROI_224 --images SALIDA/hagridv2_ROI_224_processed --output data
```

El cotejo de los JSON con los recortes disponibles confirmó 231 900 imágenes de entrenamiento, 30 000 de validación y 50 000 de prueba, procedentes de 27 032, 1 619 y 1 587 sujetos, respectivamente. Los identificadores de imagen y de sujeto fueron disjuntos entre las tres particiones. En un piloto con 16 originales de prueba, ocho de `fist` y ocho de `palm`, tanto los recortes como sus versiones mejoradas coincidieron byte a byte con los archivos conservados. El procedimiento documenta una reconstrucción a partir de las fuentes disponibles. La identidad del directorio exacto que leyeron las corridas históricas de entrenamiento y validación quedó indeterminada.

[Organizador de particiones](https://github.com/Hiro-Alter/tg-ml-rocm/blob/2616406568ab052e00cc2b018ee796ba557f16df/scripts/prepare_imagefolder.py) · [Cargador y transformaciones](https://github.com/Hiro-Alter/tg-ml-rocm/blob/2616406568ab052e00cc2b018ee796ba557f16df/src/hand_gesture_rocm/data.py)
