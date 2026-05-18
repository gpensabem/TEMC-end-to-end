from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import uvicorn
import sys
import os
import mlflow # Adicionado para garantir a conexão

# Mantendo sua lógica de path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.predictor import CO2Predictor

app = FastAPI(title="API de Monitorização de Uso Energia")

# 1. Configura a conexão com o servidor MLflow LOGO NO INÍCIO
TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
mlflow.set_tracking_uri(TRACKING_URI)
print(f"Conectando ao MLflow em: {TRACKING_URI}")

class EnergyUsageData(BaseModel):
    Lagging_Current_Reactive_Power_kVarh: float
    Leading_Current_Reactive_Power_kVarh: float
    CO2_tCO2: float
    Lagging_Current_Power_Factor: float
    Leading_Current_Power_Factor: float
    NSM: int

RUN_ID = "2534bf1242484d1fb9f097a6b98447e5" 

# 2. Variável global para segurar o modelo na memória
predictor = None

# 3. Carrega o modelo UMA ÚNICA VEZ quando a API liga

@app.on_event("startup")
def startup_event():
    global predictor
    print("Iniciando a API e buscando o modelo em Produção...")
    try:
        # Ele vai buscar automaticamente o 'modelo_energia_co2' em 'Production'
        predictor = CO2Predictor() 
        print("API pronta para receber predições!")
    except Exception as e:
        print(f"ERRO CRÍTICO no startup da API: {e}")

@app.get("/health")
def health_check():
    status_modelo = "carregado" if predictor is not None else "falhou"
    return {"status": "online", "model_status": status_modelo, "model_run_id": RUN_ID}

@app.post("/predict")
def predict_usage(data: EnergyUsageData):
    # Verifica se o modelo subiu corretamente
    if predictor is None:
        raise HTTPException(status_code=500, detail="O modelo não foi carregado na inicialização da API.")

    try:
        print(f"Predictor não vazio! Modelo carregado --> {predictor}")
        
        payload = {
            "Lagging_Current_Reactive.Power_kVarh": data.Lagging_Current_Reactive_Power_kVarh,
            "Leading_Current_Reactive_Power_kVarh": data.Leading_Current_Reactive_Power_kVarh,
            "CO2(tCO2)": data.CO2_tCO2,
            "Lagging_Current_Power_Factor": data.Lagging_Current_Power_Factor,
            "Leading_Current_Power_Factor": data.Leading_Current_Power_Factor,
            "NSM": data.NSM
        }

        # Usa o preditor que já está rápido e pronto na memória
        try:
            prediction = predictor.predict(payload)
            pred_value = prediction[0] if hasattr(prediction, "__len__") else prediction
            return {
                "usage_kWh_pred": round(float(pred_value), 4),
                "unit": "kWh"
            }
        except Exception as e:
            print(f"Deu problema na predição: {e}")
        
    except Exception as e:
        print(f"Erro na predição: {e}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)