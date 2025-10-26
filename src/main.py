from fastapi import FastAPI, status, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, validator
from predict import predict_data
import joblib
import numpy as np

# Load model once at startup
MODEL_PATH = "../model/iris_model.pkl"
model = joblib.load(MODEL_PATH)
iris_classes = ["setosa", "versicolor", "virginica"]

# Create FastAPI app with metadata
app = FastAPI(
    title="Iris Classifier API",
    description="A FastAPI service for predicting Iris flower species using a Decision Tree model.",
    version="2.0.0"
)

# Input schema with validation
class IrisData(BaseModel):
    sepal_length: float = Field(..., gt=0, lt=10)
    sepal_width: float = Field(..., gt=0, lt=10)
    petal_length: float = Field(..., gt=0, lt=10)
    petal_width: float = Field(..., gt=0, lt=10)

    @validator("*")
    def check_range(cls, value):
        if value <= 0:
            raise ValueError("Feature values must be positive.")
        return value

# Response schemas
class IrisResponse(BaseModel):
    predicted_class: int
    class_name: str

class ProbabilityResponse(BaseModel):
    probabilities: dict

@app.get("/", status_code=status.HTTP_200_OK)
async def health_ping():
    return {"status": "healthy", "message": "Iris prediction API is running."}

@app.get("/model-info")
async def get_model_info():
    """
    Returns metadata about the trained model.
    """
    return {
        "model_type": "DecisionTreeClassifier",
        "parameters": model.get_params(),
        "classes": iris_classes
    }

@app.post("/predict", response_model=IrisResponse)
async def predict_iris(iris_features: IrisData):
    try:
        features = np.array([[iris_features.sepal_length, iris_features.sepal_width,
                              iris_features.petal_length, iris_features.petal_width]])

        prediction = model.predict(features)
        predicted_class = int(prediction[0])
        return IrisResponse(predicted_class=predicted_class, class_name=iris_classes[predicted_class])

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

@app.post("/predict-proba", response_model=ProbabilityResponse)
async def predict_iris_proba(iris_features: IrisData):
    """
    Return class probabilities instead of a single prediction.
    """
    try:
        features = np.array([[iris_features.sepal_length, iris_features.sepal_width,
                              iris_features.petal_length, iris_features.petal_width]])

        proba = model.predict_proba(features)[0]
        proba_dict = {iris_classes[i]: float(proba[i]) for i in range(len(iris_classes))}
        return ProbabilityResponse(probabilities=proba_dict)

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Probability prediction error: {str(e)}")

# Global exception handler for validation errors
@app.exception_handler(Exception)
async def custom_exception_handler(request, exc):
    return JSONResponse(
        status_code=500,
        content={"error": str(exc), "message": "Something went wrong. Please try again."}
    )
