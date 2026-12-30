# BPE, Embeddings CBOW en GPU y Modelo de Lenguaje (MLP)

Proyecto desarrollado para la materia **Aprendizaje Automático Avanzado** (Tecnicatura Universitaria en Inteligencia Artificial – UNAHUR).
Alumnas: Rocio Rodriguez, Ernestina Campos.

## Pipeline del proyecto
1. **Tokenización BPE (`01_tokenizacion_bpe.py`):** Implementación desde cero de *Byte Pair Encoding* para construir el vocabulario y tokenizar el corpus.
2. **Embeddings CBOW en GPU (`02_cbow_gpu_cupy.py`):** Implementación manual de *Continuous Bag of Words* acelerada en GPU con **CuPy** (propagación hacia adelante, entropía cruzada y retropropagación manual con `cupyx.scatter_add`), incluyendo fusión de bigramas frecuentes y evaluación semántica por similitud coseno y producto interno.
3. **Modelo de Lenguaje MLP (`03_mlp_modelo_lenguaje_keras.py`):** Red neuronal en **TensorFlow / Keras** (`LayerNormalization`, `Dense`, `Dropout`, `Adam`) alimentada con los embeddings entrenados (`N = 50`) para predecir la siguiente palabra usando ventanas de contexto `k = 3, 5, 7`.

## Evaluación
* Comparación de **perplejidad** del modelo frente a un modelo unigrama sin contexto.
* Comparación de precisión **Top-1** frente al *baseline* de clase mayoritaria y pruebas paso a paso sobre oraciones.

## Tecnologías
Python · CuPy (GPU) · NumPy · TensorFlow / Keras · Matplotlib

## Resultados

### Embeddings CBOW (Similitud Coseno vs. Producto Interno | Ventana 4 vs. 5)
![Similitud de embeddings](img/similitud_embeddings.png)

### Predicción de siguiente palabra (Modelo MLP)
![Predicciones paso a paso](img/predicciones_mlp.png)
