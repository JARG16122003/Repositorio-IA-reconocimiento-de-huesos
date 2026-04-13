# python -m pip install numpy
# pip install opencv-python matplotlib numpy

import cv2
import numpy as np
import matplotlib.pyplot as plt


# 1. Cargar imagen

ruta = "imagen.jpg"  
imagen = cv2.imread(ruta, cv2.IMREAD_GRAYSCALE)

if imagen is None:
    print("Error al cargar la imagen")
    exit()


# 2. Pre-procesamiento


# Redimensionar a 16x16
imagen = cv2.resize(imagen, (16, 16))

# Normalizar (0 a 1)
imagen = imagen / 255.0

# 3. Definir kernels (CNN)


# Detector de bordes
kernel_bordes = np.array([
    [-1, -1, -1],
    [-1,  8, -1],
    [-1, -1, -1]
])

# Detector vertical
kernel_vertical = np.array([
    [-1, 0, 1],
    [-1, 0, 1],
    [-1, 0, 1]
])

# Detector horizontal
kernel_horizontal = np.array([
    [-1, -1, -1],
    [ 0,  0,  0],
    [ 1,  1,  1]
])

kernels = [kernel_bordes, kernel_vertical, kernel_horizontal]


# 4. Convolucion

def convolucion(imagen, kernel):
    alto, ancho = imagen.shape
    k_alto, k_ancho = kernel.shape
    
    salida = np.zeros((alto - k_alto + 1, ancho - k_ancho + 1))
    
    for i in range(salida.shape[0]):
        for j in range(salida.shape[1]):
            region = imagen[i:i+k_alto, j:j+k_ancho]
            salida[i, j] = np.sum(region * kernel)
    
    return salida


# 5. Activacion(ReLU)

def relu(x):
    return np.maximum(0, x)


# 6. Extraccion de caracteristicas


feature_maps = []

for i, kernel in enumerate(kernels):
    conv = convolucion(imagen, kernel)
    activacion = relu(conv)
    feature_maps.append(activacion)


# 7. Visualizacion


plt.figure(figsize=(12,4))

# Imagen original
plt.subplot(1, 4, 1)
plt.title("Imagen 16x16")
plt.imshow(imagen, cmap='gray')
plt.axis("off")

# Feature maps
for i, fmap in enumerate(feature_maps):
    plt.subplot(1, 4, i+2)
    plt.title(f"Feature Map {i+1}")
    plt.imshow(fmap, cmap='gray')
    plt.axis("off")

plt.show()