import os
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

def generate_mock_data():
    """Generates synthetic retail demand data."""
    np.random.seed(42)
    n_samples = 1000
    data = {
        'day_of_week': np.random.randint(1, 8, n_samples),
        'promo_active': np.random.choice([0, 1], n_samples, p=[0.7, 0.3]),
        'historical_velocity': np.random.uniform(10, 500, n_samples),
        'inventory_level': np.random.randint(50, 2000, n_samples)
    }
    df = pd.DataFrame(data)
    # Target demand calculation with some added noise
    df['demand'] = (df['historical_velocity'] * 1.2) + (df['promo_active'] * 50) - (df['day_of_week'] * 5) + np.random.normal(0, 15, n_samples)
    return df

def run_training():
    # Set the MLflow tracking URI to a local directory backend
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("Retail_Demand_Forecasting")

    df = generate_mock_data()
    X = df.drop(columns=['demand'])
    y = df['demand']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    n_estimators = 100
    max_depth = 10

    with mlflow.start_run() as run:
        # Log Hyperparameters
        mlflow.log_param("n_estimators", n_estimators)
        mlflow.log_param("max_depth", max_depth)

        # Train Model
        model = RandomForestRegressor(n_estimators=n_estimators, max_depth=max_depth, random_state=42)
        model.fit(X_train, y_train)

        # Evaluate Model
        predictions = model.predict(X_test)
        rmse = np.sqrt(mean_squared_error(y_test, predictions))
        
        # Log Performance Metrics
        mlflow.log_metric("rmse", rmse)
        print(f"Model trained successfully. Test RMSE: {rmse:.4f}")
        print(f"Run ID: {run.info.run_id}")

        # Log and Register the Model in MLflow Registry
        mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path="demand_model",
            registered_model_name="RandomForestDemandModel"
        )

if __name__ == "__main__":
    run_training()