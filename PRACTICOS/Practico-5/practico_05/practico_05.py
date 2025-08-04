# Se importan las bibliotecas que se utilizarán
import time

import h5py
import matplotlib.pyplot as plt
import numpy as np
from fuaa_utils import (
    calcular_gradiente_numerico,
    calcular_gradiente_numerico_array,
    error_relativo,
    generar_flor,
    load_cats_dataset,
    mostrar_frontera_decision,
    validar_resultado,
)

%matplotlib inline

plt.rcParams["figure.figsize"] = (7, 5)  # set default size of plots
plt.rcParams["image.interpolation"] = "nearest"
plt.rcParams["image.cmap"] = "gray"


# Sacar para el reaprtido
%reload_ext autoreload
%autoreload 2
%config InlineBackend.figure_format='retina'
def inicializar_pesos(d_0, d_1, d_2, tipo="aleatoria", std_ruido=0.01, semilla=1):
    """
    Entrada:
        d_0: dimensión del vector de características
        d_1: número de nodos de la capa oculta
        d_2: número de nodos de la capa de salida
        tipo: string que indica el tipo de inicialización a utilizar en los pesos
              'aleatoria': inicializa los pesos a valores aleatorios con distribución
                           gaussiana. Los términos de bias se inicializan a cero.
        std_ruido: desviación estándar del ruido gaussiano
        semilla: semilla a utilizar para generar los valores aleatorios

    Salida:
        diccionario con los siguientes pares clave-valor:
            W1: matriz de pesos de la capa 1 de tamaño (d_0, d_1)
            b1: vector de bias de la capa 1 de tamaño (d_1)
            W2: matriz de pesos de capa 2 de tamaño (d_1, d_2)
            b2: vector de bias de la capa 2 de tamaño (d_2)
    """

    np.random.seed(semilla)

    if tipo == "aleatoria":

        #####################################################
        ####### EMPIEZA ESPACIO PARA COMPLETAR CODIGO #######
        #####################################################

        # W1 = 
        # W2 = 
        # b1 = 
        # b2 = 

        #####################################################
        ####### TERMINA ESPACIO PARA COMPLETAR CODIGO #######
        #####################################################

    # Se genera el diccionario con los valores inicializados
    parametros = {"W1": W1, "b1": b1, "W2": W2, "b2": b2}

    return parametros

# Validar inicializar_pesos()
validar_resultado("inicializar_pesos", funcion=inicializar_pesos)

def afin_forward(X, W, b):
    """
    Implementa la propagación hacia adelante en una capa afin.

    Entrada:
        X: matriz de tamaño (N, dim_capa_anterior) que en cada fila contiene
           un vector de activaciones de la capa anterior (o datos de
           entrada)
        W: matriz de pesos de tamaño (dim_capa_anterior, dim_capa_actual)
        b: vector de bias de tamaño (dim_capa_actual,)

    Salida:
        S: matriz de tamaño (N, dim_capa_actual) que contiene los scores o
           señal de entrada a la activación
        cache: (X, W, b) tupla que contiene X, W y b. Son almacenados para
               calcular el paso backward eficientemente
    """

    #####################################################
    ####### EMPIEZA ESPACIO PARA COMPLETAR CODIGO #######
    #####################################################

    # S =

    #####################################################
    ####### EMPIEZA ESPACIO PARA COMPLETAR CODIGO #######
    #####################################################

    cache = (X, W, b)

    return S, cache

# Validar afin_forward (solo la salida)
validar_resultado("afin_forward", funcion=afin_forward)

def sigmoide(S):
    """
    Implementa la activación sigmoide.

    Entrada:
        S: arreglo numpy que contiene las entradas a la activación.
           Las dimensiones de entrada no están definidas.

    Salida:
        X: arreglo del mismo tamaño que S que contiene la salida de sigmoid(S)
        cache: devuelve S para utilizar durante la propagación hacia atrás
    """

    #####################################################
    ####### EMPIEZA ESPACIO PARA COMPLETAR CODIGO #######
    #####################################################

    # cache =

    # X =

    #####################################################
    ####### TERMINA ESPACIO PARA COMPLETAR CODIGO #######
    #####################################################

    return X, cache

# Validar sigmoide.
validar_resultado("sigmoide", funcion=sigmoide)
def tanh(S):
    """
    Implementa la activación tangente hiperbólica

    Entrada:
        S: arreglo numpy que contiene las entradas a la activación.
           Las dimensiones de entrada no están definidas.

    Salida:
        X: arreglo del mismo tamaño que S que contiene la salida de tanh(S)
        cache: devuelve S para utilizar durante la propagación hacia atrás
    """

    #####################################################
    ####### EMPIEZA ESPACIO PARA COMPLETAR CODIGO #######
    #####################################################

    # cache =

    # X =

    #####################################################
    ####### TERMINA ESPACIO PARA COMPLETAR CODIGO #######
    #####################################################

    return X, cache

# Validar la tangente hiperbólica.
validar_resultado("tanh", funcion=tanh)

def relu(S):
    """
    Implementa la activación relu

    Entrada:
        S: arreglo numpy que contiene las entradas a la activación.
           Las dimensiones de entrada no están definidas.

    Salida:
        X: arreglo del mismo tamaño que S que contiene la salida de relu(S)
        cache: devuelve S para utilizar durante la propagación hacia atrás
    """

    #####################################################
    ####### EMPIEZA ESPACIO PARA COMPLETAR CODIGO #######
    #####################################################

    # cache =

    # X =

    #####################################################
    ####### TERMINA ESPACIO PARA COMPLETAR CODIGO #######
    #####################################################

    return X, cache

# Validar la función Rectified Linear Unit.
validar_resultado("relu", funcion=relu)

def afin_activacion_forward(X_prev, W, b, activacion):
    """
    Implementa la propagación hacia adelante para una capa Afin-->Activación.

    Entrada:
        X_prev: arreglo de tamaño (N, dim_capa_anterior) que contiene la
                activación de la capa anterior (o datos de entrada):
        W: matriz de pesos de tamaño (dim_capa_anterior, dim_capa_actual)
        b: vector de bias de tamaño (dim_capa_actual)
        activacion: la activacion a utilizar en esta capa se indica con uno de los
                    siguientes strings: 'sigmoide', 'tanh' o 'relu'

    Salida:
        X: arreglo de tamaño (N, dim_capa_actual) que contiene la salida
           de la función de activación
        cache: tupla que contiene "cache_afin" y "cache_activacion".
               Se almacenan para calcular la propagación hacia atrás eficientemente
    """

    #####################################################
    ####### EMPIEZA ESPACIO PARA COMPLETAR CODIGO #######
    #####################################################

    # S, cache_afin = 
    # X, cache_activacion = 

    #####################################################
    ####### TERMINA ESPACIO PARA COMPLETAR CODIGO #######
    #####################################################

    cache = (cache_afin, cache_activacion)

    return X, cache

# Validar la capa Afin->Activación
validar_resultado("afin_activacion_forward", funcion=afin_activacion_forward)

def mse(xL, y):
    """
    Implementa el error cuadratico medio como función de costo de una red neuronal con
    una sola capa de salida.

    Entrada:
        xL: vector de dimensión (N,1) que contiene las salidas generadas por la red
            neuronal para N muestras.
        y:  vector de dimensión (N,1) que contiene las salidas esperadas.

    Salida:
        costo: escalar con el costo calculado
        dxL: gradiente del costo respecto a xL, tiene las mismas dimensiones que xL
    """

    N = len(y)

    #####################################################
    ####### EMPIEZA ESPACIO PARA COMPLETAR CODIGO #######
    #####################################################

    # costo =

    # dxL =

    #####################################################
    ####### TERMINA ESPACIO PARA COMPLETAR CODIGO #######
    #####################################################

    # Para asegurarnos que la salida sea un escalar (Ej: transforma [[12]] en 12).
    costo = np.squeeze(costo)

    return costo, dxL

# Validar error cuadratico medio como función de costo de una red neuronal.
validar_resultado("mse", funcion=mse)

def entropia_cruzada(xL, y):
    """
    Implementa la entropía cruzada

    Entrada:
        xL: vector de dimensión (N,1) que contiene las "probabilidades"
            de pertenecer a la clase positiva estimadas por el modelo
        y: vector de etiquetas de dimesión (N,1) (con unos para la clase
           positiva y 0 para la negativa)

    Salida:
        costo: escalar con el costo calculado
        dxL: gradiente del costo respecto a xL, tiene las mismas dimensiones que
             xL
    """

    N = len(y)

    #####################################################
    ####### EMPIEZA ESPACIO PARA COMPLETAR CODIGO #######
    #####################################################

    # costo =

    # dxL =

    #####################################################
    ####### TERMINA ESPACIO PARA COMPLETAR CODIGO #######
    #####################################################

    # Para asegurarnos que la salida sea un escalar (Ej: transforma [[12]] en 
    # 12).
    costo = np.squeeze(costo)
    return costo, dxL

# Validar la entropia_cruzada.
validar_resultado("entropia_cruzada", funcion=entropia_cruzada)

def afin_backward(dS, cache):
    """
    Implementa la propagación hacia atrás para una capa l (sin considerar la 
    activación).

    Entrada:
        dS: Gradiente de la función de costo con respecto a la salida de la capa 
            actual (sin considerar la activación).
        cache: tupla de valores (X_prev, W, b) calculados durante la propagación
               hacia adelante de la capa actual.

    Salida:
        dX_prev: Gradiente de la función de costo con respecto a la activación 
                 de la capa anterior (l-1), tiene el mismo tamaño que X_prev.
        dW: Gradiente de la función de costo con respecto a W (de la capa actual
            l), tiene el mismo tamaño que W.
        db: Gradiente de la función de costo con respecto a b (de la capa actual
            l), tiene el mismo tamaño que b.
    """
    X_prev, W, b = cache
    N = X_prev.shape[0]

    #####################################################
    ####### EMPIEZA ESPACIO PARA COMPLETAR CODIGO #######
    #####################################################

    # dW =

    # db =

    # dX_prev =

    #####################################################
    ####### TERMINA ESPACIO PARA COMPLETAR CODIGO #######
    #####################################################

    return dX_prev, dW, db

# Validar afin_backward().
validar_resultado("afin_backward", funcion=afin_backward, f_forward=afin_forward)

def tanh_backward(dX, cache):
    """
    Implementa la propagación hacia atrás de una activación tanh().

    Entrada:
        dX: gradiente de la función de costo respecto a la salida de la capa 
            tanh(), el tamaño del arreglo no está definido
        cache: 'S' valor almacenado durante la propagación hacia adelante

    Salida:
        dS: gradiente del costo respecto a S.
    """

    S = cache

    #####################################################
    ####### EMPIEZA ESPACIO PARA COMPLETAR CODIGO #######
    #####################################################

    # dS =

    #####################################################
    ####### TERMINA ESPACIO PARA COMPLETAR CODIGO #######
    #####################################################

    return dS

# Validar tanh_backward
validar_resultado("activacion_backward", f_backward=tanh_backward, f_forward=tanh)

def sigmoide_backward(dX, cache):
    """
    Implementa la propagación hacia atrás de una activación Sigmoide.

    Entrada:
        dX: gradiente de la función de costo respecto a la salida de la capa 
            sigmoide(), el tamaño del arreglo no está definido
        cache: 'S' valor almacenado durante la propagación hacia adelante

    Salida:
        dS: gradiente del costo respecto a S
    """

    S = cache

    #####################################################
    ####### EMPIEZA ESPACIO PARA COMPLETAR CODIGO #######
    #####################################################

    # dS =

    #####################################################
    ####### TERMINA ESPACIO PARA COMPLETAR CODIGO #######
    #####################################################

    return dS

# Validar sigmoide_backward()
validar_resultado(
    "activacion_backward", f_backward=sigmoide_backward, f_forward=sigmoide
)

def relu_backward(dX, cache):
    """
    Implementa la propagación hacia atrás de una activación ReLu.

    Entrada:
        dX: gradiente de la función de costo respecto a la salida de la capa 
            relu, el tamaño del arreglo no está definido.
        cache: 'S' valor almacenado durante la propagación hacia adelante.

    Salida:
        dS: gradiente del costo respecto a S.
    """

    S = cache

    #####################################################
    ####### EMPIEZA ESPACIO PARA COMPLETAR CODIGO #######
    #####################################################

    # dS =

    #####################################################
    ####### TERMINA ESPACIO PARA COMPLETAR CODIGO #######
    #####################################################

    return dS
    
    # Validar relu_backward()
validar_resultado("activacion_backward", f_backward=relu_backward, f_forward=relu)

def afin_activacion_backward(dX, cache, activacion):
    """
    Implementar la propagación hacia atrás para la capa Afin --> Activacion.

    Entradas:
        dX: gradiente del costo respecto a la salida de la capa actual.
        cache: tupla con los valores(cache_afin, cache_activacion).
        activacion: la activación a utilizar en esta capa, puede ser 'sigmoide',
                    'tanh' o 'relu'.

    Salidas:
        dX_prev: gradiente del costo con respecto a la activación de la capa 
                 anterior(l-1), tiene las mismas dimensiones que X_prev.
        dW: gradiente del costo con respecto a W (de la capa actual l), tiene 
            las mismas dimensiones que W.
        db: gradiente del costo con respecto a b (de la capa actual l), tiene 
            las mismas dimensiones que b.
    """

    cache_afin, cache_activacion = cache

    #####################################################
    ####### EMPIEZA ESPACIO PARA COMPLETAR CODIGO #######
    #####################################################

    # dX_prev, dW, db =

    #####################################################
    ####### TERMINA ESPACIO PARA COMPLETAR CODIGO #######
    #####################################################

    return dX_prev, dW, db

# Validar afin_activacion_backward()
validar_resultado(
    "afin_activacion_backward",
    f_backward=afin_activacion_backward,
    f_forward=afin_activacion_forward,
)def actualizar_parametros(parametros, gradientes, learning_rate):
    """
    Se actualizan los parámetros utilizando descenso por gradiente. Si bien en
    este notebook se trabaja con una red de dos capas, el método se implementa
    en forma genérica para mostrar como se haría en el caso más general.

    Entrada:
        parametros: diccionario de python que contiene los parámetros
                        parametros["W" + str(l)] = ...
                        parametros["b" + str(l)] = ...
        gradientes: diccionario de python que contiene los gradientes (las
                    salidas de los métodos backward)
                        gradientes["W" + str(l)] = ...
                        gradientes["b" + str(l)] = ...

    Salida:
        parametros: diccionario de python que contiene los parámetros 
                    actualizados
                        parametros["W" + str(l)] = ...
                        parametros["b" + str(l)] = ...
    """

    L = len(parametros) // 2  # número de capas en la red neuronal

    # Se actualiza cada uno de los parámetros. En el caso de una red profunda de
    # L capas se hace con un loop que va recorriendo cada parámetro.
    for l in range(1, L + 1):

        #####################################################
        ####### EMPIEZA ESPACIO PARA COMPLETAR CODIGO #######
        #####################################################

        # parametros["W" + str(l)] = 
        # parametros["b" + str(l)] = 

        #####################################################
        ####### TERMINA ESPACIO PARA COMPLETAR CODIGO #######
        #####################################################

    return parametros

X, Y = generar_flor()
print(X.shape, Y.shape)

# Se muestran los datos
plt.scatter(X[:, 0], X[:, 1], c=Y.flatten(), s=40, cmap=plt.cm.Spectral)
plt.tight_layout()
plt.axis("equal");

def red_dos_capas_datos_sinteticos(
    X, Y, dims_capas, num_iter=1000, learning_rate=1, mostrar_costo=False, semilla=100
):
    """
    Implementa una red neuronal de dos capas: Afin->Tanh->Afin->Sigmoide.

    Entrada:
        X: datos de entrada, de tamaño (N, d_0).
        Y: etiquetas (1 para la clase positiva y 0 para la negativa), de tamaño 
           (N,1).
        dims_capas: dimensiones de las capas(d_0, d_1, d_2).
        num_iter: número de iteraciones del loop de optimización.
        learning_rate: learning rate utilizado para la actualización mediante 
                       descenso por gradiente.
        mostrar_costo: Si vale True, se muestra el costo cada 100 iteraciones.
        semilla: semilla utilizada para la generación de números aleatorios.
    Salida:
        parametros: un diccionario de python que contiene W1, W2, b1, and b2.
    """

    np.random.seed(semilla)

    # Se inicializa el diccionario que almacena los gradientes
    gradientes = {}

    # Lista que almacena el costo
    costos = []

    # Número de muestras
    N = X.shape[0]

    d_0, d_1, d_2 = dims_capas

    # Se inicializan los parámetros del diccionario invocando a una de las 
    # funciones previamente implementadas.
    parametros = inicializar_pesos(d_0, d_1, d_2, semilla=semilla)

    # Se obtienen W1, b1, W2 y b2 del diccionario de parámetros.
    W1 = parametros["W1"]
    b1 = parametros["b1"]
    W2 = parametros["W2"]
    b2 = parametros["b2"]

    # Loop (descenso por gradiente)
    for i in range(0, num_iter):

        #####################################################
        ####### EMPIEZA ESPACIO PARA COMPLETAR CODIGO #######
        #####################################################

        # Propagación hacia adelante: Afin --> Tanh --> Afin --> Sigmoide.
        # Entradas: "X, W1, b1, W2, b2". Salidas: "X1, cache1, X2, cache2".
        # X1, cache1 =
        # X2, cache2 =

        # Se calcula el costo y se inicia la propagación hacia atrás
        # costo, dX2 =

        # Propagación hacia atrás.
        # Entradas: "dX2, cache2, cache1". Salidas: "dX1, dW2, db2, dW1, db1, 
        # dX0 (no utilizado)".
        # dX1, dW2, db2 =
        # dX0, dW1, db1 =

        # Se almacenan los gradientes recientemente calculados en el diccionario
        # gradientes["W1"] =
        # gradientes["b1"] =
        # gradientes["W2"] =
        # gradientes["b2"] =

        # Se actualizan los parámetros
        # parametros =

        # Se obtienen los nuevos W1, b1, W2 y b2 del diccionario de parámetros.
        # W1 =
        # b1 =
        # W2 =
        # b2 =

        #####################################################
        ####### TERMINA ESPACIO PARA COMPLETAR CODIGO #######
        #####################################################

        # Se guarda la evolución del costo cada Ni iteraciones y se muestra cada 10 x Ni.
        Ni = 100
        if mostrar_costo:
            if i == 0:
                print("+--------+---------+")
                print("|  iter  |  costo  |")
                print("+--------+---------+")
            if i % Ni == 0:
                costos.append(costo)
            if i % (10 * Ni) == 0:
                print("| %6d | %0.5f |" % (i, np.squeeze(costo)))
            if i == (num_iter - 1):
                print("+--------+---------+")

    # Se grafica el costo
    plt.plot(np.squeeze(costos))
    plt.ylabel("costo")
    plt.xlabel("iteraciones (x" + str(Ni) + ")")
    plt.title("Evolución del costo (lr = " + str(learning_rate) + ")")
    plt.show()

    return parametros

# Se definen las constantes que determinan la arquitectura de la red
d_0 = X.shape[1]
d_1 = 4
d_2 = 1
dims_capas = [d_0, d_1, d_2]

# Se entrena la red, con los parámetros por defecto el costo debería ser alrededor
# de 0.69 en la iteración 0 y menor que 0.25 en la 10000
inicio = time.time()
parametros_red_sinteticos = red_dos_capas_datos_sinteticos(
    X, Y, dims_capas=[d_0, d_1, d_2], num_iter=10000, mostrar_costo=True
)
fin = time.time()
print("El entrenamiento demoró %f segundos." % (fin - inicio))

def predecir_clase_datos_sinteticos(X, parametros):
    """
    Esta función predice la clase de los datos sintéticos.

    Entrada:
        X: matriz de tamaño Nx2 que en cada fila contiene un vector de características.
        parametros: parámetros del modelo entrenado.

    Salida:
        p: vector de tamaño Nx1 que contiene las predicciones realizadas (0 ó 1)
    """

    # Se obtienen W1, b1, W2 y b2 del diccionario de parámetros.
    W1 = parametros["W1"]
    b1 = parametros["b1"]
    W2 = parametros["W2"]
    b2 = parametros["b2"]

    N = X.shape[0]
    p = np.zeros((N, 1))

    #####################################################
    ####### EMPIEZA ESPACIO PARA COMPLETAR CODIGO #######
    #####################################################

    # Se hace la propagación hacia adelante de los datos de entrada X. Tener en 
    # cuenta que la arquitectura utilizada en la red fue 
    #     Afin --> Tanh --> Afin --> Sigmoide
    # Deben poder hacerse en dos líneas de código, o poco más.
    # X1, cache1 =
    # X2, cache2 =

    # Se obtienen las predicciones. Si la salida es mayor que 0.5 se asigna la 
    # clase 1, de lo contrario se asigna la clase 0.
    # Deben poder hacerse en una línea de código, o poco más.
    # p

    #####################################################
    ####### TERMINA ESPACIO PARA COMPLETAR CODIGO #######
    #####################################################

    return p

predicciones_train = predecir_clase_datos_sinteticos(X, parametros_red_sinteticos)
porcentaje_aciertos = np.mean(predicciones_train == Y)
print("El porcentaje de aciertos es %.2f%%." % (100 * porcentaje_aciertos))

# Se muestra la frontera de decisión. Verificar que es razonable para el 
# conjunto de entrenamiento.
funcion = lambda x: predecir_clase_datos_sinteticos(x, parametros_red_sinteticos)
mostrar_frontera_decision(funcion, X, Y.flatten())
plt.title("Frontera de decisión para una capa oculta de " + str(d_1) + " nodos");

features_train, y_train, features_test, y_test, clases = load_cats_dataset()
print("Se cargaron %d imágenes de entrenamiento: " % len(features_train), end="")
print("%d de la clase %s y " % (np.sum(y_train == 1), clases[0].decode("utf-8")), end="")
print("%d de la clase %s." % (np.sum(y_train == 0), clases[1].decode("utf-8")))
print("Se cargaron %d imágenes de test: " % len(features_test), end="")
print("%d de la clase %s y " % (np.sum(y_test == 1), clases[0].decode("utf-8")), end="")
print("%d de la clase %s." % (np.sum(y_test == 0), clases[1].decode("utf-8")))
print("Las imágenes son de tamaño [%d, %d, %d]." % (features_train.shape[1:]))

Nj = 5
indices_gatos = [i for i, label in enumerate(y_train) if label]
indices_no_gatos = [i for i, label in enumerate(y_train) if not label]

# Ejemplo de una imagen con gato
plt.figure(figsize=(15, 15))
for k in range(Nj):
    pos = np.random.randint(len(indices_gatos))
    plt.subplot(1, Nj, k + 1)
    plt.imshow(features_train[indices_gatos[pos]])
    plt.axis("off")
    plt.title("Imagen con gato")
plt.show()

# Ejemplo de una imagen sin gato
plt.figure(figsize=(15, 15))
for k in range(Nj):
    pos = np.random.randint(len(indices_no_gatos))
    plt.subplot(1, Nj, k + 1)
    plt.imshow(features_train[indices_no_gatos[pos]])
    plt.axis("off")
    plt.title("Imagen sin gato")
plt.show()

def red_dos_capas_clasifica_gatos(
    X, Y, dims_capas, num_iter=1000, learning_rate=1, mostrar_costo=False, semilla=100
):
    """
    Implementa una red neuronal de dos capas: Afin->Relu->Afin->Sigmoide.

    Entrada:
        X: datos de entrada, de tamaño (N, d_0).
        Y: etiquetas (1 para la clase positiva y 0 para la negativa), de tamaño (N,1).
        dims_capas: dimensiones de las capas(d_0, d_1, d_2).
        num_iter: número de iteraciones del loop de optimización.
        learning_rate: learning rate utilizado para la actualización mediante descenso por gradiente.
        mostrar_costo: Si vale True, se muestra el costo cada 100 iteraciones.
        semilla: semilla utilizada para la generación de números aleatorios.
    Salida:
        parametros: un diccionario de python que contiene W1, W2, b1, and b2.
    """

    np.random.seed(semilla)
    gradientes = {}  # se inicializa el diccionario que almacena los gradiantes
    costos = []  # lista que almacena el costo
    N = X.shape[0]  # número de muestras
    d_0, d_1, d_2 = dims_capas

    # Se inicializan los parámetros del diccionario llamando a una de las
    # funciones previamente implementadas
    parametros = inicializar_pesos(d_0, d_1, d_2, semilla=semilla)

    # Se obtienen W1, b1, W2 y b2 del diccionario de parámetros.
    W1 = parametros["W1"]
    b1 = parametros["b1"]
    W2 = parametros["W2"]
    b2 = parametros["b2"]

    # Loop (descenso por gradiente)

    for i in range(0, num_iter):

        #####################################################
        ####### EMPIEZA ESPACIO PARA COMPLETAR CODIGO #######
        #####################################################

        # Propagación hacia adelante: Afin --> ReLu --> Afin --> Sigmoide.
        # Entradas: "X, W1, b1, W2, b2". Salidas: "X1, cache1, X2, cache2".
        # X1, cache1 =
        # X2, cache2 =

        # Se calcula el costo y se inicia la propagación hacia atrás
        # costo, dX2 =

        # Propagación hacia atrás.
        # Entradas: "dX2, cache2, cache1". Salidas: "dX1, dW2, db2, dW1, db1, 
        # dX0 (no utilizado)".
        # dX1, dW2, db2 =
        # dX0, dW1, db1 =

        # Se almacenan los gradientes recientemente calculados en el diccionario
        # gradientes["W1"] =
        # gradientes["b1"] =
        # gradientes["W2"] =
        # gradientes["b2"] =

        # Se actualizan los parámetros
        # parametros =

        # Se obtienen los nuevos W1, b1, W2 y b2 del diccionario de parámetros.
        # W1 =
        # b1 =
        # W2 =
        # b2 =

        #####################################################
        ####### TERMINA ESPACIO PARA COMPLETAR CODIGO #######
        #####################################################

        # Se guarda la evolución del costo cada Ni iteraciones y se muestra cada
        # 10 x Ni.
        Ni = 100
        if mostrar_costo:
            if i == 0:
                print("+--------+---------+")
                print("|  iter  |  costo  |")
                print("+--------+---------+")
            if i % Ni == 0:
                costos.append(costo)
            if i % (10 * Ni) == 0:
                print("| %6d | %0.5f |" % (i, np.squeeze(costo)))
            if i == (num_iter - 1):
                print("+--------+---------+")

    # Se grafica el costo
    plt.plot(np.squeeze(costos))
    plt.ylabel("costo")
    plt.xlabel("iteraciones (x" + str(Ni) + ")")
    plt.title("Evolución del costo (lr = " + str(learning_rate) + ")")
    plt.show()

    return parametros

# Constantes que definen el modelo
d_0 = features_train.shape[1] * features_train.shape[2] * features_train.shape[3]
d_1 = 7
d_2 = 1
dims_capas = [d_0, d_1, d_2]

# Se hace el reshape de las características
feat_train_flat = features_train.reshape(features_train.shape[0], -1)

# Se normalizan los datos para que las características queden en el rango 
# [-0.5, 0.5]
train_x = feat_train_flat / 255.0 - 0.5

# DAN

inicio = time.time()
parametros_red_gatos = red_dos_capas_clasifica_gatos(
    train_x,
    y_train,
    dims_capas=[d_0, d_1, d_2],
    learning_rate=0.1,
    num_iter=5001,
    mostrar_costo=True,
)
fin = time.time()
print("El entrenamiento demoró %f segundos" % (fin - inicio))

def clasificar_gato(X, parametros):
    """
    Esta función predice si las imágenes almacenadas en el vector X son gatos o no

    Entrada:
        X: matriz de tamaño N x d_0 que contiene N imágenes almacenadas una por fila
        parametros: parámetros óptimos encontrados al entrenar la red

    Salida:
        p: predicciones realizadas por la red para las imágenes en X (1 si es gato, 0 si no)
    """

    # Se obtienen W1, b1, W2 y b2 del diccionario de parámetros.
    W1 = parametros["W1"]
    b1 = parametros["b1"]
    W2 = parametros["W2"]
    b2 = parametros["b2"]

    N = X.shape[0]
    p = np.zeros((N, 1))

    #####################################################
    ####### EMPIEZA ESPACIO PARA COMPLETAR CODIGO #######
    #####################################################

    # Se realiza la propagación hacia adelante de las imágenes de entrada
    # Deben poder hacerse en dos líneas de código, o poco más.
    # X1, cache1 =
    # X2, cache2 =

    # Se realiza la predicción
    # Deben poder hacerse en una línea de código, o poco más.
    # p

    #####################################################
    ####### TERMINA ESPACIO PARA COMPLETAR CODIGO #######
    #####################################################

    return p

predicciones_train = clasificar_gato(train_x, parametros_red_gatos)
accuracy_train = 100 * np.mean((predicciones_train == y_train))
print("Porcentaje de acierto en entrenamiento: %.2f%%." % accuracy_train)

#####################################################
####### EMPIEZA ESPACIO PARA COMPLETAR CODIGO #######
#####################################################

# Se hace el reshape de las características
# feat_test_flat = 

# Se normalizan los datos para que las características queden en el rango 
# [-0.5, 0.5]
# test_x = 

# Clasificar datos de test con la red entrenada
# pred_test = 

# Calcular el accuracy en los datos de test
# accuracy_test = 

#####################################################
####### TERMINA ESPACIO PARA COMPLETAR CODIGO #######
#####################################################
print("Porcentaje de acierto en test: %.2f%%." % accuracy_test)

# ind_error = np.where(pred_test != y_test)
N_test = len(y_test)
n_cols = 6
n_rows = int(N_test // n_cols + 1)
fig = plt.figure(figsize=(16, 30))
for k in range(N_test):
    img = features_test[k]

    #####################################################
    ####### Empieza ESPACIO PARA COMPLETAR CODIGO #######
    #####################################################

    # tsub es el título de cada una de la N_test imágenes que se muestra
    # con un color dado por tcolor. Se debe hacer la asignación correcta.
    tsub = "¿Bien/Mal clasificada?"
    tcolor = "black"

    #####################################################
    ####### TERMINA ESPACIO PARA COMPLETAR CODIGO #######
    #####################################################

    plt.subplot(n_rows, n_cols, k + 1)
    plt.imshow(img)
    plt.subplot(n_rows, n_cols, k + 1).set_title(tsub, color=tcolor)
    plt.axis("off")

#
#####
##### END EJERCICIO 1
#
