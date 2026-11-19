import time
import numpy as np
import tensorflow as tf
from tensorflow import keras

modelo = keras.models.load_model("pesos/CustomCNN_quadro.keras")
x = np.random.rand(30, 28, 28, 1).astype("float32")

@tf.function
def inferir(x):
    return modelo(x, training=False)

for _ in range(20):          # aquecimento
    inferir(x).numpy()

t0 = time.perf_counter()
for _ in range(200):
    inferir(x).numpy()
print(f"lote de 30: {(time.perf_counter() - t0) / 200 * 1000:.2f} ms")