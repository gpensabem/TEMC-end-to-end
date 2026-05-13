from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import uvicorn
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.predictor import CO2Predictor


app = FastAPI(title="API de Monitorização de CO2")

# Define o formato dos dados de entrada
class SensorData(BaseModel):
    temperatura: float
    pressao: float
    fluxo: float
    tipo_combustivel: str

# Inicializa o preditor (Substitua pelo seu Run ID do MLflow)
# Podes ver este ID no localhost:5000
RUN_ID = "2" 
predictor = CO2Predictor(run_id=RUN_ID)

@app.get("/health")
def health_check():
    return {"status": "online", "model_run_id": RUN_ID}

@app.post("/predict")
def predict_co2(data: SensorData):
    try:
        # data.dict() converte o Pydantic para dicionário Python
        prediction = predictor.predict(data.dict())
        return {
            "co2_exhaustion_pred": round(prediction, 4),
            "unit": "g/km"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)