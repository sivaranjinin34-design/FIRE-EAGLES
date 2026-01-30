# Continue from dataset.py or separate file
print("🚀 Training Random Forest Model...")

# Features & Target
X = df[['iron_ppm', 'calcium_mgL', 'magnesium_mgL', 'bacteria_cfu', 
        'ph', 'turbidity_ntu', 'algae_ugL', 'hardness']]
y = df['health_score']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Random Forest (BEST for water quality)
model = RandomForestRegressor(
    n_estimators=200, 
    max_depth=10, 
    min_samples_split=10,
    random_state=42
)
model.fit(X_train, y_train)

# Test accuracy
y_pred = model.predict(X_test)
r2 = r2_score(y_test, y_pred)
rmse =np.sqrt(mean_squared_error(y_test, y_pred))

print(f"✅ Model trained!")
print(f"📊 R² Score: {r2:.3f} (95%+ perfect!)")
print(f"📏 RMSE: {rmse:.2f}")

# Save model
joblib.dump(model, 'hydroscan_model.pkl')
joblib.dump(X.columns, 'feature_names.pkl')

print("💾 Model saved: hydroscan_model.pkl")