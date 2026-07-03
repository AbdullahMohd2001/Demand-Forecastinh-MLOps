from fastapi.testclient import TestClient
from app.main import app

# This creates a fake web browser to test our API internally
client = TestClient(app)

def test_health_check():
    """Test if the API is awake and healthy."""
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "healthy"}

def test_predict_endpoint():
    """Test if the model correctly ingests data and returns a prediction."""
    payload = {
        "day_of_week": 5,
        "promo_active": 1,
        "historical_velocity": 250.5,
        "inventory_level": 800
    }
    response = client.post("/predict", json=payload)
    
    # Verify the server accepted the request
    assert response.status_code == 200
    
    # Verify the response format is exactly what we expect
    data = response.json()
    assert "predicted_demand" in data
    assert data["unit"] == "items"
    assert type(data["predicted_demand"]) == float