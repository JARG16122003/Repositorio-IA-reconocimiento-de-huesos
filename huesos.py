# python -m pip install numpy
# pip install opencv-python matplotlib numpy
# pip install customtkinter

import cv2
import numpy as np
import matplotlib.pyplot as plt
import customtkinter as ctk
from tkinter import filedialog
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from PIL import Image, ImageTk


# 2. Pre-procesamiento

def preprocesar(imagen):

    # Redimensionar a 16x16
    imagen = cv2.resize(imagen, (16, 16))

    # Normalizar (0 a 1)
    imagen = imagen / 255.0
    return imagen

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




def extraer_caracteristicas(imagen, kernels):
    feature_maps = []
    for i, kernel in enumerate(kernels):
        conv = convolucion(imagen, kernel)
        activacion = relu(conv)
        feature_maps.append(activacion)
    return feature_maps


# 7. Visualizacion

def visualizar_feature_maps(imagen, feature_maps):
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




#Implementación de interfaz gráfica

ctk.set_appearance_mode("light")
ventana = ctk.CTk()
ventana.title("Programa de estudio de huesos")
ventana.geometry("1000x650")

header=ctk.CTkFrame(ventana, fg_color="#66D9EF", corner_radius=0)
header.pack(fill="x")

titulo = ctk.CTkLabel(header, text="Programa de estudio y clasificación de huesos",
                      font=(("arial"),24, "bold"), text_color="black")
titulo.pack(side="left", padx=20, pady=15)

body = ctk.CTkFrame(ventana, fg_color="white")
body.pack(expand=True, fill="both", padx=30, pady=20)

left_frame = ctk.CTkFrame(body, fg_color="#C7F1FF")
right_frame = ctk.CTkFrame(body, fg_color="#A0E9FF")

left_frame.pack(side="left", expand=True, fill="both", padx=10, pady=10)
right_frame.pack(side="right", expand=True, fill="both", padx=10, pady=10)

featureMapFrame = ctk.CTkFrame(right_frame, fg_color="#A0E9FF")
featureMapFrame.pack(expand=True, fill="both", padx=10, pady=10)

def cargar_imagen():
    ruta = filedialog.askopenfilename(filetypes=[("Imágenes", "*.png;*.jpg;*.jpeg")])
    if ruta:
        img = cv2.imdecode(np.fromfile(ruta, dtype=np.uint8), cv2.IMREAD_COLOR)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # Imagen original
        imgtk = ImageTk.PhotoImage(Image.fromarray(gray).resize((256,256)))
        label_img = ctk.CTkLabel(left_frame, image=imgtk, text="Imagen Original", compound="top")
        label_img.image = imgtk
        label_img.place(relx=0.5, rely=0.45, anchor="center")

        # Preprocesar y obtener feature maps
        preprocesada = preprocesar(gray)

        feature_maps = extraer_caracteristicas(preprocesada, kernels)
        featureMapsTk(featureMapFrame, preprocesada, feature_maps)

    
def featureMapsTk(frame, imagen, feature_maps):

    for widget in frame.winfo_children():
        widget.destroy()

    fig, ax = plt.subplots(2,2, figsize=(8,3))

    ax[0,0].imshow(imagen, cmap='gray')
    ax[0,0].set_title("Imagen 16x16")
    ax[0,0].axis("off")

    posiciones = [(0,1), (1,0), (1,1)]
    for i, (x,y) in enumerate(posiciones):
        if i < len(feature_maps):
            
            ax[x,y].imshow(feature_maps[i], cmap='gray')
            ax[x,y].set_title(f"Feature Map {i+1}")
            ax[x,y].axis("off")
    plt.tight_layout()

    canvas = FigureCanvasTkAgg(fig, master=frame)
    canvas.draw()

    canvas.get_tk_widget().pack(expand=True, fill="both")    



def mostrar_instrucciones():
    popup = ctk.CTkToplevel(ventana)
    popup.title("Instrucciones")
    popup.geometry("400x300")
    popup.grab_set()

    instrucciones = """1. Selecciona una radiografía de un hueso del brazo.
    2. Presiona 'Seleccionar imagen'.
    3. El programa mostrará:
        - La imagen original
        - Sus feature maps obtenidos mediante convolución y activación.
        - El hueso identificado y su descripción.
        - La clasificación se basa en características visuales extraídas de la imagen."""

    label = ctk.CTkLabel(popup, text=instrucciones, justify="center",
                         wraplength=350, font=("Arial", 12))
    label.pack(padx=20, pady=20)


boton_cargar = ctk.CTkButton(left_frame, text="Seleccionar imagen", command=cargar_imagen)
boton_cargar.pack(side="bottom", pady=20)

boton_instr = ctk.CTkButton(header, text="Instrucciones", command=mostrar_instrucciones)
boton_instr.pack(side="right", padx=20, pady=10)


ventana.mainloop()