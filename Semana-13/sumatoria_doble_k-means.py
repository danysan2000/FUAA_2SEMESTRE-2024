#!/usr/bin/python3

import numpy as np

# Ejemplo de datos: cada grupo tiene puntos en un espacio de 2 dimensiones
# Supongamos que tenemos tres grupos (k=3) con diferentes cantidades de puntos
grupos = [
    np.array([[1, 2], [2, 3], [3, 3]]),  # Grupo 1 con 3 puntos
    np.array([[6, 5], [7, 8]]),          # Grupo 2 con 2 puntos
    np.array([[8, 8], [9, 10], [10, 10]]) # Grupo 3 con 3 puntos
]

# Calculamos los centroides de cada grupo
centroides = [np.mean(grupo, axis=0) for grupo in grupos]

# Inicializamos la suma total de distancias cuadradas
suma_distancias_cuadradas = 0

# Sumatoria doble
for i in range(len(grupos)):
    # Para cada grupo i
    grupo = grupos[i]
    centroide = centroides[i]
    
    # Sumamos las distancias cuadradas de cada punto x en el grupo al centroide
    for x in grupo:
        distancia_cuadrada = np.sum((x - centroide) ** 2)
        suma_distancias_cuadradas += distancia_cuadrada

print("Suma de distancias cuadradas:", suma_distancias_cuadradas)

