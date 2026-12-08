# House Price Prediction System

An end-to-end Machine Learning web application that predicts house prices from property and location features using **Linear Regression** and **Streamlit**.

## Live Demo
- **Streamlit App:** https://pmc9dkjbqxfsc95jhym3f5.streamlit.app

## Project Objective
Clean and explore California housing data, identify key features influencing property values, train and evaluate a Linear Regression model, serialize the trained pipeline, and deploy an interactive Streamlit UI for real-time predictions.

## Tech Stack
- **Language:** Python
- **Model Training & Exploration:** Google Colab, Pandas, NumPy, Scikit-learn (`v1.6.1`)
- **Model Serialization:** Joblib
- **Web UI & Deployment:** Streamlit, Streamlit Community Cloud, GitHub

## Dataset & Preprocessing
- **Dataset:** California Housing Dataset (`20,000` raw records)
- **Data Cleaning:** Removed missing/infinite values and filtered extreme price/room outliers, resulting in `18,899` clean records.
- **Selected Features:** `MedInc` (Median Income), `HouseAge`, `AveRooms`, `AveBedrms`, `Latitude`, and `Longitude`.
- **Train-Test Split:** 80% Training / 20% Testing (`random_state=42`) with `StandardScaler` preprocessing inside a Scikit-learn `Pipeline`.

## Model Evaluation Results

| Metric | Score |
| :--- | :--- |
| **R² Score** | **0.5975 (59.75%)** |
| **Mean Absolute Error (MAE)** | **$46,678.79** |
| **Root Mean Squared Error (RMSE)** | **$61,516.17** |

### Feature Importance (Standardized Coefficients)

| Feature | Coefficient | Impact on Price |
| :--- | :---: | :--- |
| **Latitude** | -82,137.02 | Strong negative (Northward shift) |
| **Longitude** | -80,751.92 | Strong negative (Eastward/inland shift) |
| **MedInc** | +71,740.37 | Strong positive (Higher area income) |
| **AveRooms** | -18,604.33 | Moderate negative (Adjusted for bedrooms) |
| **AveBedrms** | +16,055.16 | Moderate positive |
| **HouseAge** | +10,063.72 | Positive |

## Sample Inference
- **Input:** `MedInc=5.5`, `HouseAge=18`, `AveRooms=6.0`, `AveBedrms=1.2`, `Latitude=34.05`, `Longitude=-118.24`
- **Predicted Price:** **$276,182.22**

## Repository Structure
- `House_Price_Prediction.ipynb` — Data cleaning, EDA, model training, evaluation, and serialization notebook
- `house_price_model.pkl` — Saved Scikit-learn scaling + Linear Regression pipeline
- `app.py` — Streamlit web interface for interactive price prediction
- `requirements.txt` — Python dependencies for deployment
