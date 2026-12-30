import cupy as cp
import cupyx
import pickle
import numpy as np
import os
import time


ruta_bpe = "bpe_guardado.pkl"

if not os.path.exists(ruta_bpe):
    for root, dirs, files in os.walk("/kaggle/input"):
        if "bpe_guardado.pkl" in files:
            ruta_bpe = os.path.join(root, "bpe_guardado.pkl")
            break

print(f"Cargando tokens desde: {ruta_bpe} ...")
with open(ruta_bpe, "rb") as f:
    datos = pickle.load(f)

tokens = datos["tokens"]



def armarDiccionario(tokens):
    palabras_unicas = sorted(list(set(tokens)))
    V = len(palabras_unicas)
    palabra_a_indice = {palabra: i for i, palabra in enumerate(palabras_unicas)}
    indice_a_palabra = {i: palabra for i, palabra in enumerate(palabras_unicas)}
    return palabra_a_indice, indice_a_palabra, V

def generaContextos(tokens, palabra_a_indice, ventana=5):
    ejemplos = []
    total_tokens = len(tokens)
    for i in range(ventana, total_tokens - ventana):
        indice_objetivo = palabra_a_indice[tokens[i]]
        contexto = tokens[i - ventana : i] + tokens[i + 1 : i + ventana + 1]
        c_indices = [palabra_a_indice[p] for p in contexto]
        ejemplos.append((c_indices, indice_objetivo))
    return ejemplos

def inicializarPesos(V, N, seed=42):
    cp.random.seed(seed)
    W = 0.1 * cp.random.randn(V, N, dtype=cp.float32)
    W_prima = 0.1 * cp.random.randn(N, V, dtype=cp.float32)
    return W, W_prima

def propagacion_batch(W, W_prima, batch_c_indices):
    B, C = batch_c_indices.shape
    h = cp.sum(W[batch_c_indices], axis=1) / C
    u = h @ W_prima
    exp_u = cp.exp(u - cp.max(u, axis=1, keepdims=True))
    y = exp_u / cp.sum(exp_u, axis=1, keepdims=True)
    return h, y, u

def retropropagacion_batch(W, W_prima, batch_c_indices, batch_objetivos, h, y, eta):
    B, C = batch_c_indices.shape
    e = y.copy()
    e[cp.arange(B), batch_objetivos] -= 1.0
    dW_prima = h.T @ e / B
    EH = (e @ W_prima.T) / B

    for i in range(C):
        indices_columna = batch_c_indices[:, i]
        cupyx.scatter_add(W, indices_columna, -(eta / C) * EH)

    W_prima -= eta * dW_prima
    return W, W_prima

def calcularPerdida_batch(y, batch_objetivos):
    B = y.shape[0]
    prob_correctas = y[cp.arange(B), batch_objetivos]
    perdida = -cp.log(prob_correctas + 1e-15)
    return cp.sum(perdida) / B



def entrenar_por_batches(tokens, ventana, epocas, N, eta, batch_size=128):
    palabra_a_indice, indice_a_palabra, V = armarDiccionario(tokens)
    ejemplos = generaContextos(tokens, palabra_a_indice, ventana=ventana)

    print(f"\nINICIANDO ENTRENAMIENTO | Batch: {batch_size} | Ventana: {ventana} | Dimensión N: {N}")
    print(f"Vocabulario |V|: {V} | Ejemplos totales: {len(ejemplos)}")

    W, W_prima = inicializarPesos(V, N)

    c_indices_todos = cp.array([item[0] for item in ejemplos], dtype=cp.int32)
    objetivos_todos = cp.array([item[1] for item in ejemplos], dtype=cp.int32)
    num_ejemplos = len(ejemplos)

    for epoca in range(1, epocas + 1):
        inicio_epoca = time.time()
        perdida_total = 0.0
        indices_mezclados = cp.random.permutation(num_ejemplos)

        for i in range(0, num_ejemplos, batch_size):
            batch_idxs = indices_mezclados[i:i + batch_size]
            batch_c = c_indices_todos[batch_idxs]
            batch_obj = objetivos_todos[batch_idxs]

            h, y, u = propagacion_batch(W, W_prima, batch_c)
            perdida = calcularPerdida_batch(y, batch_obj)
            perdida_total += perdida * len(batch_idxs)

            W, W_prima = retropropagacion_batch(W, W_prima, batch_c, batch_obj, h, y, eta)

        perdida_promedio = float(perdida_total / num_ejemplos)
        duracion = time.time() - inicio_epoca
        print(f"Época {epoca:03d}/{epocas} - Pérdida: {perdida_promedio:.4f} - Duración: {duracion:.1f}s")

        # GUARDADO DE SEGURIDAD CADA 25 ÉPOCAS
        if epoca % 25 == 0:
            np.savez("/kaggle/working/pesos_cbow_checkpoint.npz", W=cp.asnumpy(W))
            print(f"   [!] Respaldo automático guardado en la época {epoca}")

    return cp.asnumpy(W), palabra_a_indice, indice_a_palabra



W_final, palabra_a_indice, indice_a_palabra = entrenar_por_batches(
    tokens=tokens,
    ventana= 4,
    epocas=100,
    N=50,
    eta=0.05,
    batch_size=128
)

# Guardado final
np.savez("/kaggle/working/pesos_cbow_final.npz", W=W_final)
with open("/kaggle/working/vocabulario.pkl", "wb") as f:
    pickle.dump({"palabra_a_indice": palabra_a_indice, "indice_a_palabra": indice_a_palabra}, f)

print("\nEntrenamiento terminado")

import numpy as np

# 1. Función matemática de Similitud Coseno (en NumPy)
def similitudCoseno(v_A, v_B):
    norma_A = np.linalg.norm(v_A)
    norma_B = np.linalg.norm(v_B)
    if norma_A == 0 or norma_B == 0:
        return 0.0
    return float(np.dot(v_A, v_B) / (norma_A * norma_B))


# 2. Función para mostrar las más parecidas con Coseno
def mostrarPalabrasSimilaresCoseno(W, palabra_buscada, palabra_a_indice, cantidad=5):
    indice_buscado = palabra_a_indice[palabra_buscada]
    vector_buscado = W[indice_buscado]

    puntajes = []
    for otra_palabra, otro_indice in palabra_a_indice.items():
        if otra_palabra != palabra_buscada:
            vector_otro = W[otro_indice]
            sim = similitudCoseno(vector_buscado, vector_otro)
            puntajes.append((sim, otra_palabra))

    puntajes.sort(reverse=True)
    print(f"Palabras más parecidas a '{palabra_buscada}' (Coseno):")
    for sim, pal in puntajes[:cantidad]:
        print(f"  - {pal}: {sim:.4f}")


# 3. Función para mostrar las más parecidas con Producto Interno
def mostrarPalabrasSimilaresProdVectorial(W, palabra_buscada, palabra_a_indice, cantidad=5):
    indice_buscado = palabra_a_indice[palabra_buscada]
    vector_buscado = W[indice_buscado]

    puntajes = []
    for otra_palabra, otro_indice in palabra_a_indice.items():
        if otra_palabra != palabra_buscada:
            vector_otro = W[otro_indice]
            sim = float(vector_buscado @ vector_otro)
            puntajes.append((sim, otra_palabra))

    puntajes.sort(reverse=True)
    print(f"\nPalabras más parecidas a '{palabra_buscada}' (Producto Interno):")
    for sim, pal in puntajes[:cantidad]:
        print(f"  - {pal}: {sim:.4f}")



palabras_a_probar = [
    "tiempo</w>",
    "mundo</w>",
    "muerte</w>",
    "noche</w>",
    "hombre</w>",
    "ojos</w>"
]

for palabra in palabras_a_probar:
    if palabra in palabra_a_indice:
        print("=" * 60)
        print(f"ANÁLISIS PARA: {palabra.upper()}")
        print("=" * 60)

        # 1. Coseno
        mostrarPalabrasSimilaresCoseno(W_final, palabra, palabra_a_indice, cantidad=5)

        # 2. Producto Interno
        mostrarPalabrasSimilaresProdVectorial(W_final, palabra, palabra_a_indice, cantidad=5)
        print("\n")
    else:
        print(f"La palabra '{palabra}' no se encontró en el diccionario.")

