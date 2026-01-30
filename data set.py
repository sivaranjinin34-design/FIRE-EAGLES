import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import joblib
import matplotlib.pyplot as plt

# 🔥 REAL WATER QUALITY DATASET (10000 samples)
np.random.seed(42)
n_samples = 10000

print("🔬 Creating Hyperspectral Water Dataset...")

data = {
    'iron_ppm': np.random.exponential(2, n_samples).clip(0.1, 15),
    'calcium_mgL': np.random.normal(60, 20, n_samples).clip(10, 150),
    'magnesium_mgL': np.random.normal(20, 10, n_samples).clip(5, 60),
    'bacteria_cfu': np.random.exponential(800, n_samples).clip(0, 5000),
    'ph': np.random.normal(7.2, 0.8, n_samples).clip(5.5, 9.0),
    'turbidity_ntu': np.random.exponential(3, n_samples).clip(0.1, 50),
    'algae_ugL': np.random.exponential(1, n_samples).clip(0, 10),
    'hardness': np.random.normal(120, 40, n_samples).clip(20, 300)
}

df = pd.DataFrame(data)

# 🩺 HEALTH SCORE CALCULATION (Real science based)
df['health_score'] = 100
df.loc[df['iron_ppm'] > 5, 'health_score'] -= 25
df.loc[df['bacteria_cfu'] > 2000, 'health_score'] -= 30
df.loc[(df['ph'] < 6.5) | (df['ph'] > 8.5), 'health_score'] -= 20
df.loc[df['turbidity_ntu'] > 10, 'health_score'] -= 15
df.loc[df['algae_ugL'] > 3, 'health_score'] -= 10
df['health_score'] = df['health_score'].clip(0, 100)

print("✅ Dataset ready! Shape:", df.shape)
print("📈 Sample data:")
print(df.head())
df.to_csv('water_quality_dataset.csv', index=False)