from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
import cv2
import json
import os
import tensorflow as tf
import time

# --- Configuration ---
MODEL_PATH = 'model/asl_model (2).h5'
CLASS_INDEX_PATH = 'model/class_indices.json'
IMAGE_SIZE = (64, 64)
FEEDBACK_LOG = "feedback_log.csv"

# --- Load model ---
try:
    model = tf.keras.models.load_model(MODEL_PATH)
    print(f"✅ Model loaded from {MODEL_PATH}")
except Exception as e:
    raise RuntimeError(f"❌ Failed to load model: {str(e)}")

if not os.path.exists(CLASS_INDEX_PATH):
    raise FileNotFoundError(f"❌ class_indices.json not found at {CLASS_INDEX_PATH}")

with open(CLASS_INDEX_PATH, 'r') as f:
    class_indices = json.load(f)
    print(f"✅ Class indices loaded from {CLASS_INDEX_PATH}")

index_to_class = {v: k for k, v in class_indices.items()}

# --- Flask App ---
app = Flask(__name__)
CORS(app)

# --- Accuracy Tracker ---
total_predictions = 0
correct_predictions = 0

# --- Preprocess Image ---
def preprocess_image(file):
    file_bytes = np.frombuffer(file.read(), np.uint8)
    image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Unable to decode image.")
    resized = cv2.resize(image, IMAGE_SIZE)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    normalized = rgb / 255.0
    return np.expand_dims(normalized, axis=0), image

# --- Predict Route ---
@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return jsonify({'error': 'No image uploaded'}), 400

    image_file = request.files['image']

    try:
        preprocessed_image, original_image = preprocess_image(image_file)
        prediction = model.predict(preprocessed_image, verbose=0)[0]
        predicted_index = int(np.argmax(prediction))
        confidence = float(prediction[predicted_index])
        predicted_class = index_to_class[predicted_index]

        # Save image for reference
        timestamp = int(time.time())
        img_path = f"feedback_images/{timestamp}_{predicted_class}.jpg"
        os.makedirs("feedback_images", exist_ok=True)
        cv2.imwrite(img_path, original_image)

        return jsonify({
            'class': predicted_class,
            'confidence': round(confidence, 4),
            'image_path': img_path
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500

# --- Feedback Route ---
@app.route('/feedback', methods=['POST'])
def feedback():
    global total_predictions, correct_predictions

    data = request.json
    predicted = data.get('predicted')
    actual = data.get('actual')
    confidence = data.get('confidence')
    img_path = data.get('image_path')

    correct = (predicted.lower() == actual.lower())

    # Update live accuracy counters
    total_predictions += 1
    if correct:
        correct_predictions += 1

    # Save feedback log
    with open(FEEDBACK_LOG, "a") as f:
        f.write(f"{time.time()},{predicted},{actual},{correct},{confidence},{img_path}\n")

    # Calculate live accuracy
    accuracy = round((correct_predictions / total_predictions) * 100, 2)

    return jsonify({
        'message': 'Feedback recorded',
        'correct': correct,
        'accuracy': accuracy
    })

# --- Route to get current accuracy ---
@app.route('/accuracy', methods=['GET'])
def get_accuracy():
    if total_predictions == 0:
        return jsonify({'accuracy': None})
    accuracy = round((correct_predictions / total_predictions) * 100, 2)
    return jsonify({'accuracy': accuracy})

if __name__ == '__main__':
    app.run(debug=True, port=5000)
