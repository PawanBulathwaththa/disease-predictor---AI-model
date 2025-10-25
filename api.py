# api.py (combined, single app)
import joblib, pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator
import uvicorn

app = FastAPI(title="Health Predictors")

# --- CORS once ---
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ================= HEART =================
class HeartInput(BaseModel):
    Age: int = Field(..., ge=1, le=120)
    Sex: str
    ChestPainType: str
    RestingBP: int = Field(..., ge=50, le=260)
    Cholesterol: int = Field(..., ge=0, le=1000)
    FastingBS: int = Field(..., ge=0, le=1)
    RestingECG: str
    MaxHR: int = Field(..., ge=40, le=250)
    ExerciseAngina: str
    Oldpeak: float = Field(..., ge=-3.0, le=10.0)
    ST_Slope: str

    @field_validator("Sex")
    @classmethod
    def v_sex(cls, v): 
        if v not in {"M","F"}: raise ValueError("Sex must be M or F")
        return v
    @field_validator("ChestPainType")
    @classmethod
    def v_cp(cls, v):
        allowed = {"Typical","Atypical","Non-anginal","Asymptomatic"}
        if v not in allowed: raise ValueError(f"ChestPainType must be {allowed}")
        return v
    @field_validator("RestingECG")
    @classmethod
    def v_ecg(cls, v):
        if v not in {"Normal","ST","LVH"}: raise ValueError("RestingECG must be Normal/ST/LVH")
        return v
    @field_validator("ExerciseAngina")
    @classmethod
    def v_ea(cls, v):
        if v not in {"Y","N"}: raise ValueError("ExerciseAngina must be Y or N")
        return v
    @field_validator("ST_Slope")
    @classmethod
    def v_slope(cls, v):
        if v not in {"Down","Flat","Up"}: raise ValueError("ST_Slope must be Down/Flat/Up")
        return v

class HeartPredictionOut(BaseModel):
    probability: float
    threshold: float
    predicted_label: int

# load heart model (your trainer saves to dataset/heart_model.pkl)
heart_model = joblib.load("dataset/heart_model.pkl")  # OK per your trainer
HEART_THR = 0.45

@app.post("/heart-predict", response_model=HeartPredictionOut)
def heart_predict(payload: HeartInput):
    try:
        X = pd.DataFrame([payload.model_dump()])
        prob = float(heart_model.predict_proba(X)[0][1])
        return HeartPredictionOut(probability=prob, threshold=HEART_THR, predicted_label=int(prob >= HEART_THR))
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

# ================= CKD =================
class CKDInputMin(BaseModel):
    age: float | None = Field(None, ge=0, le=120)
    bp: float | None = Field(None, ge=30, le=250)
    bgr: float | None = Field(None, ge=0, le=600)
    bu: float | None = Field(None, ge=0, le=300)
    sc: float | None = Field(None, ge=0, le=50)
    hemo: float | None = Field(None, ge=0, le=25)
    pcv: float | None = Field(None, ge=0, le=70)
    rbc: str | None = None
    htn: str | None = None
    dm: str | None = None
    appet: str | None = None
    pe: str | None = None

    @field_validator("rbc","htn","dm","appet","pe")
    @classmethod
    def norm(cls, v):
        return None if v in (None,"") else str(v).strip().lower()

class CKDPredictionOut(BaseModel):
    probability_ckd: float
    threshold: float
    predicted_label: int

# load CKD model — your trainer saves "ckd_model_min.pkl" (not under dataset/)
ckd_model = joblib.load("dataset/ckd_model_min.pkl")  # fix path vs your previous api
CKD_THR = 0.50

@app.post("/ckd-predict", response_model=CKDPredictionOut)
def ckd_predict(payload: CKDInputMin):
    try:
        X = pd.DataFrame([payload.model_dump()])
        prob = float(ckd_model.predict_proba(X)[0][1])
        return CKDPredictionOut(probability_ckd=prob, threshold=CKD_THR, predicted_label=int(prob >= CKD_THR))
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

# ================ HEALTH ================
@app.get("/health")
def health():
    return {"ok": True}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
