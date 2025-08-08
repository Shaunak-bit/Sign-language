import tensorflow as tf
from tensorflow import keras

try:
    model = keras.models.load_model("asl_model.h5")
    print("✅ Model loaded successfully!")
    model.summary()
except Exception as e:
    print("❌ Failed to load model:")
    print(e)
