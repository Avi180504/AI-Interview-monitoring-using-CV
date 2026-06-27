import pandas as pd
from sklearn.svm import SVR
import joblib
import sys

# Force output to flush immediately
sys.stdout.flush()

data = pd.read_csv("calibration_data.csv")

print("Training samples:", len(data), flush=True)

X = data[["lx","ly","rx","ry"]]
y_x = data["sx"]
y_y = data["sy"]

model_x = SVR(kernel='rbf', C=100, gamma=0.01)
model_y = SVR(kernel='rbf', C=100, gamma=0.01)

print("Fitting model_x...", flush=True)
model_x.fit(X, y_x)
print("Fitting model_y...", flush=True)
model_y.fit(X, y_y)

print("Saving models...", flush=True)
joblib.dump(model_x, "model_x.pkl")
joblib.dump(model_y, "model_y.pkl")

print("Model trained successfully.", flush=True)