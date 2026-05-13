from fastapi.testclient import TestClient
from src.api.main import app

client = TestClient(app)

def test_predict_endpoint():
    payload = {
        "temperatura": 350.5,
        "pressao": 1.2,
        "fluxo": 50.0,
        "tipo_combustivel": "Diesel"
    }
    response = client.post("/predict", json=payload)
    
    assert response.status_code == 200
    assert "prediction" in response.json()