import mlflow.sklearn
import pandas as pd
import os

class CO2Predictor:
    def __init__(self, run_id: str = None):
        # Se não passares um ID, ele tenta ler da variável de ambiente
        self.run_id = run_id or os.getenv("MLFLOW_RUN_ID")
        self.model_uri = f"runs:/{self.run_id}/best_model_co2"
        
        try:
            # Carrega o Pipeline completo (Scaler + Encoder + XGBoost)
            self.model = mlflow.sklearn.load_model(self.model_uri)
            print(f"Modelo carregado com sucesso da Run: {self.run_id}")
        except Exception as e:
            print(f"Erro ao carregar modelo: {e}")
            self.model = None

    def predict(self, data_dict: dict):
        if not self.model:
            raise Exception("Modelo não carregado.")
        
        # O modelo espera um DataFrame
        df = pd.DataFrame([data_dict])
        prediction = self.model.predict(df)
        return float(prediction[0])