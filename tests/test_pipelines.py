import pytest
from src.pipelines import create_full_pipeline
import pandas as pd

def test_pipeline_prediction_shape():
    # Setup básico
    params = {'n_estimators': 10}
    num_cols = ['temp']
    cat_cols = ['combustivel']
    
    pipe = create_full_pipeline('xgboost', params, num_cols, cat_cols)
    
    # Dado de teste fake
    X_fake = pd.DataFrame({'temp': [25.5], 'combustivel': ['Gasolina']})
    y_fake = [100.2]
    
    pipe.fit(X_fake, y_fake)
    pred = pipe.predict(X_fake)
    
    assert len(pred) == 1
    assert isinstance(pred[0], float)