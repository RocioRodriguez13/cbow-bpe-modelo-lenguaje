import numpy as np
import pickle
from collections import Counter
import matplotlib.pyplot as plt
from tensorflow import keras
from tensorflow.keras import layers
import os

RUTA = "/kaggle/input/datasets/rocio32333/dataset-nuevo/"
SALIDA = "/kaggle/working/"


datos = np.load(RUTA + "pesos_cbow_nuevo.npz")
W = datos["W"].astype("float32")       # (|V|, N)

with open(RUTA + "vocabulario_nuevo.pkl", "rb") as f:
    vocabulario = pickle.load(f)
palabra_a_indice = vocabulario["palabra_a_indice"]
indice_a_palabra = vocabulario["indice_a_palabra"]

V = W.shape[0]  # 56,292
N = W.shape[1]  # 50
print(f"-> Matriz W: {W.shape} | Vocabulario: {len(palabra_a_indice)} palabras/frases")

print("Cargando tokens fusionados...")
with open(RUTA + "tokens_fusionados.pkl", "rb") as f:
    tokens = pickle.load(f)
print(f"-> Tokens cargados: {len(tokens):,}")


def generarPares(tokens, palabra_a_indice, k):
    contextos, objetivos = [], []
    for i in range(k, len(tokens)):
        contextos.append([palabra_a_indice[p] for p in tokens[i-k:i]])
        objetivos.append(palabra_a_indice[tokens[i]])
    return np.array(contextos), np.array(objetivos)


def armarEntrada(W, indices):
    B, k = indices.shape
    vectores = W[indices]                 # (B, k, N)
    return vectores.reshape(B, k * N)     # (B, k*N)


def recorte(X, n):
    return [a[:n] for a in X] if isinstance(X, list) else X[:n]

def evaluar(modelo, X_val, y_val, y_train, nombre):
    loss, top1 = modelo.evaluate(X_val, y_val, batch_size=256, verbose=0)[:2]
    
    # Baseline mayoritario
    cuentas = Counter(y_train.tolist())
    mas_comun, frec = cuentas.most_common(1)[0]
    acc_baseline = np.mean(y_val == mas_comun)

    # Perplejidad unigrama
    total = len(y_train)
    cuentas_arr = np.bincount(np.asarray(y_train).ravel(), minlength=V)
    prob = (cuentas_arr[y_val] + 1) / (total + V)
    ppl_unigrama = np.exp(-np.mean(np.log(prob)))

    print(f"\n=== {nombre} ===")
    print(f"Perplejidad modelo     : {np.exp(loss):.1f}")
    print(f"Perplejidad unigrama   : {ppl_unigrama:.1f} (referencia sin contexto)")
    print(f"Top-1 modelo           : {top1*100:.2f}%")
    print(f"Top-1 'siempre {indice_a_palabra[int(mas_comun)]}': {acc_baseline*100:.2f}% (baseline)")



def entrenar(k, h=256, nombre="pmc", epocas=100):
    ctx, obj = generarPares(tokens, palabra_a_indice, k)

    # Partición 80/20
    corte = int(len(obj) * 0.8)
    X_train = armarEntrada(W, ctx[:corte]);  y_train = obj[:corte]
    X_val   = armarEntrada(W, ctx[corte:]);  y_val   = obj[corte:]
    print(f"\n{nombre} -> X_train: {X_train.shape} | X_val: {X_val.shape}")

    modelo = keras.Sequential([
        layers.Input(shape=(k * N,)),
        layers.LayerNormalization(),
        layers.Dense(h, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(h // 2, activation="relu"),
        layers.Dropout(0.2),
        layers.Dense(V, activation="softmax"),
    ])
    
    modelo.compile(
        optimizer=keras.optimizers.Adam(1e-3),
        loss="sparse_categorical_crossentropy",
       
        metrics=[keras.metrics.SparseCategoricalAccuracy(name="top1")]
    )

    hist = modelo.fit(X_train, y_train,
                      validation_data=(X_val, y_val),
                      batch_size=256, epochs=epocas)
    del X_train 
  
    evaluar(modelo, X_val, y_val, y_train, nombre)
    return modelo


def predecirSiguiente(modelo, palabras, top=5):
    idx = np.array([[palabra_a_indice[p] for p in palabras]])
    probs = modelo.predict(armarEntrada(W, idx), verbose=0)[0]
    for i in np.argsort(probs)[::-1][:top]:
        print(f"  {indice_a_palabra[int(i)]}: {probs[i]:.4f}")


def evaluar_paso_a_paso(modelo, texto_frase, tam_ventana, cantidad_mejores=5):
    tokens_frase = [t for t in texto_frase.lower().split() if t]

    if len(tokens_frase) <= tam_ventana:
        return

    print("\n" + "=" * 60)
    print(f"EVALUACIÓN PASO A PASO (k={tam_ventana})")
    print("=" * 60)

    for i in range(tam_ventana, len(tokens_frase)):
        tokens_contexto = tokens_frase[i - tam_ventana : i]
        token_real = tokens_frase[i]
        indices_contexto = [
            palabra_a_indice[p] for p in tokens_contexto if p in palabra_a_indice
        ]
        if len(indices_contexto) < tam_ventana:
            continue

        idx_array = np.array([indices_contexto])
        vector_contexto = armarEntrada(W, idx_array)

        probabilidades = modelo.predict(vector_contexto, verbose=0)[0]
        indices_mejores = np.argsort(probabilidades)[::-1][:cantidad_mejores]

        print(f'\nContexto: "{" ".join(tokens_contexto)}"')
        print(f"Objetivo real: '{token_real}'")

        for puesto, idx in enumerate(indices_mejores, 1):
            palabra_predicha = indice_a_palabra[int(idx)].replace("_", " ")
            porcentaje = probabilidades[idx] * 100
            marca = "  <--- [ACIERTO]" if palabra_predicha == token_real else ""
            print(f"   {puesto}. '{palabra_predicha}': {porcentaje:6.2f}%{marca}")

        print("-" * 45)



modelo_k3 = entrenar(k=3, h=256, nombre="mlp_k3_frases")
modelo_k5 = entrenar(k=5, h=256, nombre="mlp_k5_frases")
modelo_k7 = entrenar(k=7, h=256, nombre="mlp_k7_frases")

predecirSiguiente(modelo_k3, ["el", "hombre", "de_la"])
predecirSiguiente(modelo_k7, ["en","otra",".","soy","una","mujer",","])

evaluar_paso_a_paso(modelo_k5, "se ha ido nadie va a dormir esta noche", 5) 
evaluar_paso_a_paso(modelo_k5, "la arrancada del autobús me dio una idea de lo que debe ser", 5)
evaluar_paso_a_paso(modelo_k5, "que agradecer por haberse transformado en otra . soy una mujer", 5)