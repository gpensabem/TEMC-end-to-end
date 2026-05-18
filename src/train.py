import mlflow
import optuna
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
from data_prep import load_data, clean_data, handle_outliers_iqr, split_features_target
from pipelines import create_full_pipeline
import os



class CO2Trainer:
    def __init__(self, data_path, target_col, num_cols, cat_cols):
        self.data_path = data_path
        self.target_col = target_col
        self.num_cols = num_cols
        self.cat_cols = cat_cols
        
        # Atributos que serão preenchidos
        self.X_train, self.X_test, self.y_train, self.y_test = (None,) * 4
        self.study = None

        tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
        mlflow.set_tracking_uri(tracking_uri)
        print(f'conectado a {tracking_uri}')

    def prepare(self):
        """Encapsula a separação e limpeza dos dados."""
        df = load_data(self.data_path)
        df = clean_data(df)
        # df = handle_outliers_iqr(df, self.num_cols)
# 

        X, y = split_features_target(df, self.target_col)
        
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        print("Dados preparados e encapsulados na classe.")

    def _objective(self, trial):
        """Função objetivo interna (private-like)."""
        params = {
            'n_estimators': trial.suggest_int('n_estimators', 100, 500),
            'max_depth': trial.suggest_int('max_depth', 3, 10),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.1, log=True)
        }

        # O MLflow aqui é 'transparente' para o resto do código
        with mlflow.start_run(nested=True):
            pipeline = create_full_pipeline('xgboost', params, self.num_cols, self.cat_cols)
            pipeline.fit(self.X_train, self.y_train)
            
            preds = pipeline.predict(self.X_test)
            mae = mean_absolute_error(self.y_test, preds)
            
            mlflow.log_params(params)
            mlflow.log_metric("mae", mae)
            return mae

    def run_optimization(self, n_trials=20):
        """Inicia o rastreamento do MLflow e o Optuna."""
        mlflow.set_experiment("CO2_Exhaustion_Class_Based")
        
        with mlflow.start_run(run_name="Main_Optimization"):
            self.study = optuna.create_study(direction="minimize")
            self.study.optimize(self._objective, n_trials=n_trials)
            
            # Treina e salva o melhor modelo
            self._save_best_model()

    def _save_best_model(self):
        best_pipeline = create_full_pipeline(
            'xgboost', self.study.best_params, self.num_cols, self.cat_cols
        )
        best_pipeline.fit(self.X_train, self.y_train)
        
        # Adicionamos o registered_model_name aqui:
        mlflow.sklearn.log_model(
            sk_model=best_pipeline, 
            artifact_path="best_model_co2",
            registered_model_name="modelo_energia_co2" 
        )
        print(f"Melhor Modelo Salvo e Registrado! MAE: {self.study.best_value}")

if __name__ == "__main__":
    # Configurações
    CONFIG = {
        "data_path": "data/raw/dados.csv",
        "target_col": "Usage_kWh",
        "num_cols": ['Lagging_Current_Reactive.Power_kVarh', 'Leading_Current_Reactive_Power_kVarh', 'CO2(tCO2)', 'Lagging_Current_Power_Factor', 'Leading_Current_Power_Factor', 'NSM'],
        "cat_cols": []#['Day_of_week', 'Load_Type']
    }

    # Execução limpa
    try:
        trainer = CO2Trainer(**CONFIG)
        trainer.prepare()
        trainer.run_optimization(n_trials=30)
    except:
        print("falhou")