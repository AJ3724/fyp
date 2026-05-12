import os

# Suppress oneDNN logs
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import numpy as np
import joblib
import tensorflow as tf
import mysql.connector
from flask import Flask, request, jsonify
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

# --- Config ---
DB_CONFIG = {'host': 'localhost', 'user': 'root', 'password': '', 'database': 'fyp_test'}
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, 'Models')
SECONDS_PER_DAY = 86400

# --- Load Model Artifacts ---
# Using custom_object_scope to fix the mse deserialization error
try:
    with tf.keras.utils.custom_object_scope({'mse': tf.keras.losses.MeanSquaredError()}):
        model = tf.keras.models.load_model(os.path.join(MODELS_DIR, 'life_model.h5'))
except:
    with tf.keras.utils.custom_object_scope({'mse': tf.keras.metrics.mean_squared_error}):
        model = tf.keras.models.load_model(os.path.join(MODELS_DIR, 'life_model.h5'))

scaler_x = joblib.load(os.path.join(MODELS_DIR, 'life_scaler.pkl'))
item_name_map = joblib.load(os.path.join(MODELS_DIR, 'life_item_name_map.pkl'))
type_map = joblib.load(os.path.join(MODELS_DIR, 'life_type_map.pkl'))


def get_db():
    return mysql.connector.connect(**DB_CONFIG)


def compute_decay(temp, humidity):
    # Temperature decay logic
    if 10 <= temp <= 12:
        rate = 0.02
    elif 13 <= temp <= 15:
        rate = 0.05
    elif 16 <= temp <= 20:
        rate = 0.08
    elif temp >= 25:
        rate = 0.15
    elif temp < 5:
        rate = 0.06
    else:
        rate = 0.04
    # Humidity factor
    h_factor = 1.3 if humidity > 95 else (1.2 if humidity < 50 else 1.0)
    return rate * h_factor


@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json(force=True)

        item_name = data['item_name']
        item_type = data['type']
        old_temp = float(data['old_temp'])
        new_temp = float(data['new_temp'])
        humidity = float(data['humidity'])
        initial_life = float(data['initial_life'])
        time_between = float(data['time_before_time_in_between'])

        # Feature Engineering
        spike_duration_days = time_between / SECONDS_PER_DAY
        item_name_val = item_name_map.get(item_name, 0)
        type_val = type_map.get(item_type, 0)
        old_decay = compute_decay(old_temp, humidity)
        new_decay = compute_decay(new_temp, humidity)
        spike_damage = (new_decay - old_decay) * spike_duration_days

        # Predict
        features = np.array([[
            item_name_val, type_val, new_temp, humidity,
            initial_life, spike_duration_days, old_decay, spike_damage
        ]], dtype=np.float32)

        scaled_features = scaler_x.transform(features)
        prediction = model.predict(scaled_features)
        life_remaining = float(prediction[0][0])

        # Save to DB
        conn = get_db()
        cur = conn.cursor()
        cur.execute("""
            INSERT INTO predictions
                (item_name, type, old_temp, new_temp, humidity,
                 initial_life, time_before_time_in_between, life_remaining,
                 item_name_val, type_val, old_decay, spike_damage)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        """, (
            item_name, item_type, int(old_temp), int(new_temp), int(humidity),
            int(initial_life), int(time_between), float(round(life_remaining, 2)),
            int(item_name_val), int(type_val), float(old_decay), float(spike_damage)
        ))
        conn.commit()
        cur.close()
        conn.close()

        return jsonify({'life_remaining': life_remaining})

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    app.run(port=5000, debug=True)