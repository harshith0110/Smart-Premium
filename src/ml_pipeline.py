import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import os

# Create src folder if it doesn't exist
os.makedirs('./src', exist_ok=True)

# Load dataset
train_df = pd.read_csv('./data/train.csv')

# Separate features and target
X = train_df.drop('Premium Amount', axis=1)
y = train_df['Premium Amount']

# Split into train and validation sets
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

# Identify categorical and numerical columns
categorical_cols = X_train.select_dtypes(include=['object']).columns.tolist()
numerical_cols = X_train.select_dtypes(include=['int64', 'float64']).columns.tolist()

# Build preprocessor
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numerical_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_cols)
    ])

# Create pipeline with preprocessor and XGBRegressor
pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('model', XGBRegressor(n_estimators=100, tree_method='hist', verbosity=0))
])

# Setup MLflow experiment
mlflow.set_experiment("Insurance_Premium_Prediction")

with mlflow.start_run():
    pipeline.fit(X_train, y_train)

    # Predict on validation set
    preds = pipeline.predict(X_val)

    # Calculate metrics manually for RMSE
    mse = mean_squared_error(y_val, preds)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_val, preds)
    r2 = r2_score(y_val, preds)

    print(f"Validation RMSE: {rmse:.2f}")
    print(f"Validation MAE: {mae:.2f}")
    print(f"Validation R2: {r2:.2f}")

    # Log params and metrics
    mlflow.log_param("n_estimators", 100)
    mlflow.log_metric("rmse", rmse)
    mlflow.log_metric("mae", mae)
    mlflow.log_metric("r2", r2)

    # Save pipeline locally and log to MLflow
    pipeline_path = './src/pipeline.pkl'
    joblib.dump(pipeline, pipeline_path)
    mlflow.sklearn.log_model(pipeline, "model")

    print(f"Saved pipeline to {pipeline_path}")
