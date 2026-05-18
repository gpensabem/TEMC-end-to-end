import pytest
from unittest.mock import MagicMock, patch
import pandas as pd
from src.predictor import CO2Predictor  # Ajuste o nome do arquivo de importação

class TestCO2Predictor:

    @patch("mlflow.sklearn.load_model")
    def test_init_loads_model_correctly(self, mock_load_model):
        """Verifica se o modelo é carregado com a URI correta no init."""
        mock_run_id = "test_run_123"
        mock_model = MagicMock()
        mock_load_model.return_value = mock_model

        predictor = CO2Predictor(run_id=mock_run_id)

        # Verifica se o MLflow foi chamado com a string correta
        expected_uri = f"runs:/{mock_run_id}/best_model_co2"
        mock_load_model.assert_called_once_with(expected_uri)
        assert predictor.model == mock_model

    @patch("mlflow.sklearn.load_model")
    def test_predict_returns_float(self, mock_load_model):
        """Verifica se o método predict processa os dados e retorna um float."""
        # Setup do Mock
        mock_model = MagicMock()
        mock_model.predict.return_value = [150.5] # XGBoost/Sklearn retornam arrays
        mock_load_model.return_value = mock_model

        predictor = CO2Predictor(run_id="any_id")
        
        # Dados de entrada
        input_data = {"feature1": 10, "feature2": 20}
        result = predictor.predict(input_data)

        # Asserts
        assert isinstance(result, float)
        assert result == 150.5
        # Verifica se o predict do modelo interno recebeu um DataFrame
        args, kwargs = mock_model.predict.call_args
        assert isinstance(args[0], pd.DataFrame)

    @patch("mlflow.sklearn.load_model")
    def test_predict_raises_exception_if_no_model(self, mock_load_model):
        """Verifica se gera erro caso o modelo não tenha sido carregado."""
        mock_load_model.side_effect = Exception("MLflow Error")

        predictor = CO2Predictor(run_id="fail_id")
        
        with pytest.raises(Exception, match="Modelo não carregado."):
            predictor.predict({"data": 1})

    @patch.dict("os.environ", {"MLFLOW_RUN_ID": "env_run_456"})
    @patch("mlflow.sklearn.load_model")
    def test_init_fallback_to_env_variable(self, mock_load_model):
        """Verifica se ele usa a variável de ambiente caso o run_id seja omitido."""
        predictor = CO2Predictor() # Sem passar run_id
        
        expected_uri = "runs:/env_run_456/best_model_co2"
        mock_load_model.assert_called_with(expected_uri)