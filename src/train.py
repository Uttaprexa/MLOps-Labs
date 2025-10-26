
import pickle
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from data import load_wine_data

MODEL_PATH = "model.pkl"

def train_model():
    X_train, X_test, y_train, y_test, scaler, wine = load_wine_data()

    model = LogisticRegression(max_iter=500, solver="liblinear", multi_class="ovr")
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"Model trained with accuracy: {acc:.4f}")

    with open(MODEL_PATH, "wb") as f:
        pickle.dump({"model": model, "scaler": scaler, "target_names": wine.target_names}, f)

    return acc

if __name__ == "__main__":
    train_model()
