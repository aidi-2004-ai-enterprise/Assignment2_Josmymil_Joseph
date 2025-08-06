"""
app/main.py
FastAPI app for penguin classification using trained XGBoost model.
"""

import logging
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from enum import Enum
from pydantic import BaseModel

# Logging configuration
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

# Enums for validation
class Island(str, Enum):
    Torgersen = "Torgersen"
    Biscoe = "Biscoe"
    Dream = "Dream"

class Sex(str, Enum):
    male = "male"
    female = "female"

# Pydantic model for request body
class PenguinFeatures(BaseModel):
    bill_length_mm: float
    bill_depth_mm: float
    flipper_length_mm: float
    body_mass_g: float
    year: int
    sex: Sex
    island: Island

# Load model & encoders
try:
    model = joblib.load("app/data/model.joblib")
    encoder = joblib.load("app/data/encoder.joblib")
    label_encoder = joblib.load("app/data/label_encoder.joblib")
    logging.info("✅ Model and encoders loaded successfully.")
except Exception as e:
    logging.error(f"❌ Error loading model: {e}")
    raise

# FastAPI app
app = FastAPI(title="Penguin Classifier API", version="1.0")

@app.get("/")
def root():
    return {"message": "Penguin Classification API is running."}

@app.post("/predict")
def predict(features: PenguinFeatures):
    try:
        # Convert input to DataFrame
        input_df = pd.DataFrame([features.dict()])

        # Encode categorical features consistently with training
        categorical_cols = ["sex", "island"]
        encoded_cats = encoder.transform(input_df[categorical_cols])
        encoded_df = pd.DataFrame(encoded_cats, columns=encoder.get_feature_names_out(categorical_cols))

        # Combine with numerical
        numerical_cols = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g", "year"]
        final_df = pd.concat([encoded_df, input_df[numerical_cols].reset_index(drop=True)], axis=1)

        # Predict
        prediction_idx = model.predict(final_df)[0]
        prediction_label = label_encoder.inverse_transform([prediction_idx])[0]

        logging.info(f"Prediction successful: {prediction_label}")
        return {"predicted_species": prediction_label}

    except ValueError as ve:
        logging.error(f"Invalid input: {ve}")
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        logging.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail="Prediction failed.")
