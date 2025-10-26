
import pickle
import numpy as np
import os

MODEL_PATH = os.path.join(os.path.dirname(__file__), "model.pkl")

def load_model():
    with open(MODEL_PATH, "rb") as f:
        data = pickle.load(f)
    return data["model"], data["scaler"], data["target_names"]

def predict(features: list):
    model, scaler, target_names = load_model()
    features = np.array(features).reshape(1, -1)
    features = scaler.transform(features)
    prediction = model.predict(features)[0]
    proba = model.predict_proba(features).tolist()[0]
    return {
        "predicted_class": target_names[prediction],
        "probabilities": dict(zip(target_names, proba))
    }
