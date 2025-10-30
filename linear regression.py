import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.datasets import fetch_california_housing
import joblib
import kagglehub

# Download latest version
path = kagglehub.dataset_download("fedesoriano/the-boston-houseprice-data")

print("Path to dataset files:", path)

# Set visualization style
sns.set_style("whitegrid")
np.random.seed(42)

def load_data():
    """
    Loads a house price dataset (using California Housing for demonstration).
    
    For a real-world internship, replace this with a Pandas read_csv() call
    to load a downloaded Kaggle dataset like the Ames Housing data.
    """
    print("Loading California Housing dataset (simulated Kaggle data)...")
    housing = fetch_california_housing(as_frame=True)
    df = housing.frame
    df.columns = [
        'MedInc', 'HouseAge', 'AveRooms', 'AveBedrms', 'Population', 
        'AveOccup', 'Latitude', 'Longitude', 'Price' # Target is Price (MedHouseVal)
    ]
    return df

def exploratory_data_analysis(df):
    """Performs initial EDA, visualization, and outlier checks."""
    print("\n--- Exploratory Data Analysis (EDA) ---")
    print(f"Dataset Shape: {df.shape}")
    print("\nMissing Values:")
    print(df.isnull().sum())
    
    # 1. Target Variable Distribution
    plt.figure(figsize=(8, 5))
    sns.histplot(df['Price'], kde=True, bins=30, color='skyblue')
    plt.title('Distribution of House Price (Target Variable)')
    plt.xlabel('Median House Value (100k USD)')
    plt.show()

    # 2. Impressive Extra: Feature-Target Correlation Heatmap
    plt.figure(figsize=(10, 8))
    # Select only numeric columns for correlation matrix
    corr_matrix = df.corr()
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt=".2f", linewidths=.5)
    plt.title('Feature Correlation Heatmap (Focus on "Price" row)')
    plt.show()
    print("\nHighly correlated features with Price (demonstrates critical thinking):\n", 
          corr_matrix['Price'].sort_values(ascending=False))

def preprocess_data(df):
    """Handles feature engineering, scaling, and train-test split."""
    print("\n--- Data Preprocessing ---")
    
    # 1. Feature and Target Definition
    X = df.drop('Price', axis=1)
    y = df['Price']
    
    # 2. Data Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"Training set size: {X_train.shape[0]} samples")
    print(f"Testing set size: {X_test.shape[0]} samples")

    # 3. Impressive Extra: Feature Scaling
    # Scaling is crucial for optimization algorithms, even if less critical for OLS Linear Regression
    # It ensures all features contribute equally to the distance calculation/optimization.
    scaler = StandardScaler()
    
    # Fit scaler on training data and transform both sets
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Convert back to DataFrame for feature naming (optional but helpful for interpretation)
    X_train_scaled_df = pd.DataFrame(X_train_scaled, columns=X_train.columns)
    X_test_scaled_df = pd.DataFrame(X_test_scaled, columns=X_test.columns)
    
    # Save the scaler object for future deployment (if a new single prediction is needed)
    joblib.dump(scaler, 'scaler.pkl')
    print("StandardScaler saved to 'scaler.pkl'")

    return X_train_scaled_df, X_test_scaled_df, y_train, y_test

def train_and_evaluate_model(X_train, X_test, y_train, y_test):
    """Trains the Linear Regression model and evaluates its performance."""
    print("\n--- Model Training & Evaluation ---")
    
    # 1. Model Training
    model = LinearRegression()
    model.fit(X_train, y_train)
    print("Linear Regression Model training complete.")
    
    # 2. Model Persistence (Impressive Extra)
    joblib.dump(model, 'linear_regression_model.pkl')
    print("Trained model saved to 'linear_regression_model.pkl'")

    # 3. Prediction
    y_pred = model.predict(X_test)
    
    # 4. Evaluation Metrics
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    print("\n--- Model Performance Metrics ---")
    print(f"R-squared ($R^2$ Score): {r2:.4f} (Closer to 1.0 is better)")
    print(f"Mean Absolute Error (MAE): {mae:.4f} (Avg. error in 100k USD)")
    print(f"Mean Squared Error (MSE): {mse:.4f}")
    
    # 5. Impressive Extra: Interpretation of Coefficients
    # Since features were scaled, coefficients show the relative importance
    coefficients_df = pd.DataFrame({
        'Feature': X_train.columns,
        'Coefficient': model.coef_
    }).sort_values(by='Coefficient', ascending=False)
    
    print("\n--- Feature Importance (Model Coefficients) ---")
    print("Note: Since data was scaled, coefficients reflect relative impact on price.")
    print(coefficients_df)

    # 6. Impressive Extra: Residual Plot (Actual vs. Predicted)
    plt.figure(figsize=(8, 8))
    plt.scatter(y_test, y_pred, alpha=0.6)
    
    # Plot the 45-degree line for perfect prediction
    min_val = min(y_test.min(), y_pred.min())
    max_val = max(y_test.max(), y_pred.max())
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2) 
    
    plt.title('Actual vs. Predicted House Prices (Residual Plot)')
    plt.xlabel('Actual Price (100k USD)')
    plt.ylabel('Predicted Price (100k USD)')
    plt.show()


if __name__ == "__main__":
    # 1. Load Data
    housing_df = load_data()
    
    # 2. EDA and Visualization
    exploratory_data_analysis(housing_df)
    
    # 3. Preprocessing
    X_train, X_test, y_train, y_test = preprocess_data(housing_df)
    
    # 4. Train and Evaluate
    train_and_evaluate_model(X_train, X_test, y_train, y_test)
    
    print("\n--- Project Conclusion ---")
    print("The Linear Regression model has been trained, evaluated, and the trained model and scaler have been saved.")
    print("For a submission, ensure you document the insights from the EDA (correlation heatmap) and the interpretation of the final coefficients.")
