
import collections
import pickle
import os



FIN_PALABRA = "</w>"   # marca el final de cada palabra


def cargarTexto(ruta_archivo):
    with open(ruta_archivo, "r", encoding="utf-8") as archivo:
        texto = archivo.read()
    return texto.lower()


def armarVocabPalabras(texto):
    vocab_palabras = {}
    for palabra in texto.split():
        palabra_separada = " ".join(list(palabra)) + " " + FIN_PALABRA
        if palabra_separada in vocab_palabras:
            vocab_palabras[palabra_separada] = vocab_palabras[palabra_separada] + 1
        else:
            vocab_palabras[palabra_separada] = 1
    return vocab_palabras




def contarPares(vocab_palabras):
    pares = collections.defaultdict(int)
    for palabra, frecuencia in vocab_palabras.items():
        simbolos = palabra.split()
        for i in range(len(simbolos) - 1):
            par = (simbolos[i], simbolos[i + 1])
            pares[par] = pares[par] + frecuencia
    return pares


def unirPar(par, vocab_palabras):
    a, b = par
    viejo = a + " " + b
    nuevo = a + b

    vocab_nuevo = {}
    for palabra, frecuencia in vocab_palabras.items():
        simbolos = palabra.split()
        resultado = []
        i = 0
        while i < len(simbolos):
            if i < len(simbolos) - 1 and simbolos[i] == a and simbolos[i + 1] == b:
                resultado.append(nuevo)
                i = i + 2
            else:
                resultado.append(simbolos[i])
                i = i + 1
        palabra_nueva = " ".join(resultado)
        if palabra_nueva in vocab_nuevo:
            vocab_nuevo[palabra_nueva] = vocab_nuevo[palabra_nueva] + frecuencia
        else:
            vocab_nuevo[palabra_nueva] = frecuencia
    return vocab_nuevo



def entrenarBPE(texto, tamano_vocabulario=500, min_frecuencia=2):
    vocab_palabras = armarVocabPalabras(texto)
    tokens_vocabulario = set()
    for palabra in vocab_palabras:
        for simbolo in palabra.split():
            tokens_vocabulario.add(simbolo)
    merges = []
    while len(tokens_vocabulario) < tamano_vocabulario:
        pares = contarPares(vocab_palabras)
        if len(pares) == 0:
            break
        mejor_par = max(pares, key=pares.get)
        if pares[mejor_par] < min_frecuencia:
            break
        vocab_palabras = unirPar(mejor_par, vocab_palabras)
        merges.append(mejor_par)
        tokens_vocabulario.add(mejor_par[0] + mejor_par[1])

    return merges, sorted(tokens_vocabulario)




def fragmentarPalabra(palabra, merges_ordenados):
    simbolos = list(palabra) + [FIN_PALABRA]
    for (a, b) in merges_ordenados:
        i = 0
        resultado = []
        while i < len(simbolos):
            if i < len(simbolos) - 1 and simbolos[i] == a and simbolos[i + 1] == b:
                resultado.append(a + b)
                i = i + 2
            else:
                resultado.append(simbolos[i])
                i = i + 1
        simbolos = resultado
    return simbolos


def fragmentarTexto(texto, merges, cache=None):
    if cache is None:
        cache = {}
    tokens = []
    for palabra in texto.lower().split():
        if palabra not in cache:
            cache[palabra] = fragmentarPalabra(palabra, merges)
        tokens.extend(cache[palabra])
    return tokens



def guardarBPE(ruta, merges, tokens):
    datos = {"merges": merges, "tokens": tokens}
    with open(ruta, "wb") as f:
        pickle.dump(datos, f)
    print(f"BPE guardado en: {ruta}")

def cargarBPE(ruta):
    with open(ruta, "rb") as f:
        datos = pickle.load(f)
    print(f"BPE cargado de: {ruta}")
    return datos["merges"], datos["tokens"]




ruta_texto = "/kaggle/input/datasets/rocio32333/corpus/corpus.txt"

texto = cargarTexto(ruta_texto)

 # vocabulario de palabras original (para comparar)
V_palabras = len(set(texto.split()))
print(f"Vocabulario en palabras: {V_palabras}")

merges, vocab_bpe = entrenarBPE(texto, tamano_vocabulario=2000, min_frecuencia=2)
tokens_bpe = fragmentarTexto(texto, merges)
ruta_bpe =  "bpe_merges.pkl"
with open(ruta_bpe, "wb") as f:
    pickle.dump({"merges": merges, "vocabulario": vocab_bpe}, f)
print(f"Guardado en: {ruta_bpe}")

"""Cbow con el vocabulario con guion"""

import cupy as cp
import cupyx
import pickle
import numpy as np
import os
import time
from collections import Counter

# ==========================================
# 1. CARGAR LOS TOKENS YA GUARDADOS
# ==========================================
ruta_bpe = "bpe_guardado.pkl"

if not os.path.exists(ruta_bpe):
    # Buscar si está en la carpeta de input de Kaggle
    for root, dirs, files in os.walk("/kaggle/input"):
        if "bpe_guardado.pkl" in files:
            ruta_bpe = os.path.join(root, "bpe_guardado.pkl")
            break

print(f"Cargando tokens desde: {ruta_bpe} ...")
with open(ruta_bpe, "rb") as f:
    datos = pickle.load(f)

tokens_originales = datos["tokens"]
print(f"¡Listo! Se cargaron {len(tokens_originales)} tokens iniciales.")


def unirParesFrecuentes(tokens, umbral=100):
    """
    Detecta pares de palabras consecutivas (bigramas) que se repiten más veces
    que el 'umbral' y las fusiona en un solo token unido por '_' (ej: 'de_la').
    """
    print(f"\nBuscando combinaciones frecuentes de palabras (umbral > {umbral})...")

    # 1. Contamos todas las parejas contiguas
    bigramas = [f"{tokens[i]}_{tokens[i+1]}" for i in range(len(tokens) - 1)]
    conteo_pares = Counter(bigramas)

    # 2. Filtramos las que superen el umbral de repeticiones
    pares_frecuentes = set(par for par, cant in conteo_pares.items() if cant > umbral)
    print(f"-> Se encontraron {len(pares_frecuentes)} pares frecuentes.")
    print("-> Ejemplos detectados:", list(pares_frecuentes)[:8])

    # 3. Reescribimos la lista de tokens uniendo los pares
    nuevos_tokens = []
    i = 0
    while i < len(tokens):
        if i < len(tokens) - 1 and f"{tokens[i]}_{tokens[i+1]}" in pares_frecuentes:
            nuevos_tokens.append(f"{tokens[i]}_{tokens[i+1]}")
            i += 2  # Salta las dos palabras que acaba de unir
        else:
            nuevos_tokens.append(tokens[i])
            i += 1

    print(f"-> Tokens antes: {len(tokens):,} | Tokens ahora: {len(nuevos_tokens):,}")
    return nuevos_tokens

# Aplicamos la fusión (podés ajustar el umbral según lo que necesites, 100 es ideal)
tokens = unirParesFrecuentes(tokens_originales, umbral=100)
