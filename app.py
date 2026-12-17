
import json
import joblib
import pandas as pd

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

package = joblib.load("model.pkl")

with open("metadata.json", "r") as f:
    metadata = json.load(f)

model = package["model"]
label_encoder = package["label_encoder"]
features = metadata["features"]

app = FastAPI(
    title="Egypt Smart Agriculture API",
    version="1.0.0"
)

# Configure your website domain here before production.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"]
)

class CropRequest(BaseModel):
    governorate: str
    region: str
    month: int = Field(ge=1, le=12)
    season: str
    soil_texture: str

    N: float
    P: float
    K: float
    pH: float
    EC_dS_per_m: float
    organic_matter_pct: float

    temperature: float
    temp_max: float
    temp_min: float
    humidity: float
    rainfall: float


@app.get("/")
def home():
    return {
        "message": "Egypt Smart Agriculture API is running"
    }


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model": metadata["model_name"]
    }


@app.get("/options")
def get_options():
    return {
        "categorical_options": metadata["categorical_options"],
        "numeric_ranges": metadata["numeric_ranges"]
    }


@app.post("/predict")
def predict_crop(data: CropRequest):
    values = data.model_dump()

    # Validate categorical choices
    for column, choices in metadata["categorical_options"].items():
        if values[column] not in choices:
            raise HTTPException(
                status_code=422,
                detail=f"Invalid value for {column}"
            )

    try:
        input_df = pd.DataFrame(
            [[values[col] for col in features]],
            columns=features
        )

        prediction_encoded = model.predict(input_df)

        prediction = label_encoder.inverse_transform(
            prediction_encoded.astype(int)
        )[0]

        return {
            "success": True,
            "recommended_crop": str(prediction),
            "model_name": metadata["model_name"],
            "accuracy_percent": round(
                metadata["accuracy"] * 100, 2
            ),
            "message": "Prediction completed successfully",
            "disclaimer": (
                "Model prediction is not a guarantee of crop success or profit."
            )
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )
