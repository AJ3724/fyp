import os

# Suppress oneDNN logs
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import numpy as np
import joblib
import tensorflow as tf
import mysql.connector
from flask import Flask, jsonify
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

# Database configuration
DB_CONFIG = {'host': 'localhost', 'user': 'root', 'password': '', 'database': 'fyp_test'}

# Load Model Artifacts with custom_object_scope to fix deserialization errors
MODELS_DIR = 'Models'
try:
    with tf.keras.utils.custom_object_scope({'mse': tf.keras.losses.MeanSquaredError()}):
        status_model = tf.keras.models.load_model(os.path.join(MODELS_DIR, 'status_model.h5'))
except:
    with tf.keras.utils.custom_object_scope({'mse': tf.keras.metrics.mean_squared_error}):
        status_model = tf.keras.models.load_model(os.path.join(MODELS_DIR, 'status_model.h5'))

scaler = joblib.load(os.path.join(MODELS_DIR, 'scaler_var.pkl'))
LIFE_BOOST = joblib.load(os.path.join(MODELS_DIR, 'life_boost.pkl'))
LIFE_COL = joblib.load(os.path.join(MODELS_DIR, 'life_col.pkl'))


def get_db():
    return mysql.connector.connect(**DB_CONFIG)


def apply_hard_rules(new_temp, life, proba):
    """Applies domain logic rules at inference time."""
    if life <= 0 or new_temp < 0 or new_temp > 20:
        return "spoiled"

    model_pred_idx = np.argmax(proba)
    if life <= 2 and model_pred_idx in [0, 1]:  # "good" or "acceptable"
        return "danger"

    status_labels = ["good", "acceptable", "danger", "spoiled"]
    return status_labels[model_pred_idx]


@app.route('/process_all', methods=['POST'])
def process_all():
    try:
        conn = get_db()
        # dictionary=True ensures we can access columns by name like row['id']
        cur = conn.cursor(dictionary=True)
        cur.execute("SELECT * FROM predictions")
        rows = cur.fetchall()

        results = []
        for row in rows:
            # Check for ID presence (requires ALTER TABLE ... ADD COLUMN id INT PRIMARY KEY AUTO_INCREMENT)
            if 'id' not in row:
                raise KeyError("Database table 'predictions' must have an 'id' column.")

            # Reconstruct features using the exact columns added via ALTER TABLE
            features = np.array([[
                row['item_name_val'], row['type_val'], row['new_temp'],
                row['humidity'], row['old_decay'], row['spike_damage'], row['life_remaining']
            ]])

            # Prediction Pipeline
            scaled = scaler.transform(features)
            scaled[:, LIFE_COL] *= LIFE_BOOST
            proba = status_model.predict(scaled)

            # Logic
            status = apply_hard_rules(row['new_temp'], row['life_remaining'], proba)

            # Update
            cur.execute("UPDATE predictions SET status = %s WHERE id = %s", (status, row['id']))
            row['status'] = status
            results.append(row)

        conn.commit()
        cur.close()
        conn.close()
        return jsonify(results)
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    # Running on 5001 to avoid conflicts with life_predict.py
    app.run(port=5001, debug=True)