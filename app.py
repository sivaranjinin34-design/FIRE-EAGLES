from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import numpy as np

app = Flask(__name__)
CORS(app)  # Website ku access

# Load trained model
model = joblib.load('hydroscan_model.pkl')
features = joblib.load('feature_names.pkl')

@app.route('/api/scan', methods=['POST'])
def scan_water():
    # Simulate hyperspectral sensor data
    data = {
        'iron_ppm': np.random.exponential(2).clip(0.1, 15),
        'calcium_mgL': np.random.normal(60, 20).clip(10, 150),
        'magnesium_mgL': np.random.normal(20, 10).clip(5, 60),
        'bacteria_cfu': np.random.exponential(800).clip(0, 5000),
        'ph': np.random.normal(7.2, 0.8).clip(5.5, 9.0),
        'turbidity_ntu': np.random.exponential(3).clip(0.1, 50),
        'algae_ugL': np.random.exponential(1).clip(0, 10),
        'hardness': np.random.normal(120, 40).clip(20, 300)
    }
    
    # ML Prediction
    X_sample = np.array([[
        data['iron_ppm'], data['calcium_mgL'], data['magnesium_mgL'],
        data['bacteria_cfu'], data['ph'], data['turbidity_ntu'],
        data['algae_ugL'], data['hardness']
    ]])
    
    health_score = model.predict(X_sample)[0]
    
    result = {
        'health_score': round(health_score, 1),
        **data,
        'risks': []
    }
    
    # Risk assessment
    if data['iron_ppm'] > 5: result['risks'].append('Iron overload')
    if data['bacteria_cfu'] > 2000: result['risks'].append('Bacterial contamination')
    
    return jsonify(result)

if __name__ == '__main__':
    print("🚀 HydroScan AI Backend starting on http://localhost:5000")
    app.run(debug=True, port=5000)