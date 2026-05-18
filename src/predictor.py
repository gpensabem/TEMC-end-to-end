import mlflow.sklearn
import pandas as pd
import os

import os
import mlflow
import pandas as pd

class CO2Predictor:
    def __init__(self, model_name: str = "best_model_co2", alias: str = "production"):
        """
        Carrega o modelo do Model Registry utilizando os novos Aliases do MLflow.
        """
        tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
        mlflow.set_tracking_uri(tracking_uri)
        print(f"Predictor conectado ao MLflow em: {tracking_uri}")

        # ATENÇÃO À SINTAXE: Para aliases usa-se '@' em vez de '/'
        # Isto vai gerar: models:/best_model_co2@champion
        self.model_uri = f"models:/{model_name}@{alias}"
        print(f"A procurar modelo no Registry por Alias: {self.model_uri}")
        
        try:
            # Carrega utilizando pyfunc para máxima compatibilidade
            self.model = mlflow.pyfunc.load_model(self.model_uri)
            print(f"Modelo '{model_name}' com alias '{alias}' carregado com sucesso!")
        except Exception as e:
            print(f"Erro crítico ao carregar modelo do Registry: {e}")
            self.model = None

    def predict(self, data_dict: dict):
        if not self.model:
            raise Exception("Modelo não inicializado ou falhou no carregamento.")
        
        df = pd.DataFrame([data_dict])
        prediction = self.model.predict(df)
        return float(prediction[0])
            

if __name__ == "__main__":

    RUN_ID = "2534bf1242484d1fb9f097a6b98447e5" 
    
    predictor = CO2Predictor()

    print(predictor.model.feature_names_in_)


    data = {
    
    }

    try:
        # 2. Mapeamento Manual (Necessário se o modelo espera pontos e parênteses)
        # O Pydantic não aceita '.' ou '()' nos nomes dos atributos da classe.
        payload = {
            "Lagging_Current_Reactive.Power_kVarh": 0,
            "Leading_Current_Reactive_Power_kVarh": 0,
            "CO2(tCO2)": 0,
            "Lagging_Current_Power_Factor": 0,
            "Leading_Current_Power_Factor": 0,
            "NSM": 0
        }

        # Envia o dicionário formatado para o preditor
        prediction = predictor.predict(payload)
        
        # O retorno do seu predictor.predict() geralmente é um array ou lista
        # Se for um valor único, o round funciona assim:
        pred_value = prediction[0] if hasattr(prediction, "__len__") else prediction

        predictor_response = {
            "usage_kWh_pred": round(float(pred_value), 4),
            "unit": "kWh"
        }
        print(f'modelo executado! respostas:\n{predictor_response}')
        
    except Exception as e:
        # Log do erro para facilitar o debug
        print(f"Erro na predição: {e}")