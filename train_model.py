import pandas as pd
import numpy as np
import joblib
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler

# Load data
df = pd.read_excel('biomass final.xlsx')

# Simple features
features = ['SBET_m2g', 'pore_volume_cm3g', 'current_density_Ag']
target = 'specific_capacitance_Fg'

# Clean data
df = df.dropna(subset=[target])
X = df[features].fillna(0)
y = df[target]

# Scale and train
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
model = GradientBoostingRegressor()
model.fit(X_scaled, y)

# Save
import os
os.makedirs('models', exist_ok=True)
joblib.dump(model, 'models/gradient_boosting_model.pkl')
joblib.dump(scaler, 'models/scaler.pkl')
joblib.dump(features, 'models/feature_names.pkl')
joblib.dump({}, 'models/label_encoders.pkl')

print("Model trained successfully!")