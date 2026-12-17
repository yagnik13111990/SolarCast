# ☀️ Solar Cast — Solar DC Power Forecasting

A Machine Learning-based solar power forecasting system that predicts DC power output using environmental and solar panel sensor data. Implements Polynomial Ridge Regression from scratch using NumPy and benchmarks it against XGBoost, with an interactive Flask web application for power prediction and model performance visualization.

## 📊 Model Performance

Solar Cast evaluates two regression approaches: a manually implemented Polynomial Ridge Regression model and an XGBoost regression model.

| Model | R² Score |
|---|---:|
| Polynomial Ridge Regression (NumPy) | 0.9607 |
| XGBoost | 0.9675 |

Both approaches demonstrate strong predictive performance on the held-out test data.

*Detailed MAE, RMSE, and cross-validation results can be added from the actual evaluation outputs.*

## 🎯 Key Features

- **Real-world Solar Dataset:** Uses solar power generation records and environmental sensor measurements.
- **Time-Series Data Integration:** Combines inverter-level power generation data with plant-level weather sensor readings using timestamps.
- **Data Preprocessing:** Handles missing values, filters irrelevant observations, and prepares sensor measurements for model training.
- **Feature Engineering:** Incorporates temperature-related features to capture the relationship between panel temperature, ambient conditions, and power generation.
- **Polynomial Ridge Regression from Scratch:** Implements polynomial feature expansion and Ridge Regression using NumPy's closed-form solution.
- **XGBoost Benchmarking:** Trains and optimizes XGBoost using GridSearchCV and cross-validation.
- **Model Evaluation:** Compares regression performance using R², MAE, MSE, and RMSE.
- **Flask Deployment:** Provides an interactive web interface for generating solar DC power predictions.
- **Performance Visualization:** Presents model evaluation results through visualizations and model comparisons.

## 🏗️ System Architecture

```text
Solar Power Generation Data
          +
Weather Sensor Data
          |
          ▼
    Data Integration
   (Timestamp-based Merge)
          |
          ▼
    Data Preprocessing
          |
          ▼
    Feature Engineering
          |
          ▼
   Training & Test Split
          |
          ├─────────────────────┐
          ▼                     ▼
 Polynomial Ridge             XGBoost
 (NumPy Implementation)     (GridSearchCV)
          |                     |
          ▼                     ▼
     Model Evaluation & Comparison
          |
          ▼
       Best Model
          |
          ▼
      Flask Web App
          |
          ▼
   Solar DC Power Prediction
```

## 🧠 Technical Implementation

### 1. Data Integration & Preprocessing

Integrated inverter-level power generation records with plant-level weather sensor measurements using timestamp-based merging. Prepared the resulting dataset through data cleaning, missing-value handling, and relevant filtering.

### 2. Feature Engineering

Processed environmental variables to construct meaningful model inputs, including temperature-related features that represent the thermal difference between solar modules and ambient conditions.

**Input variables:**
- Ambient Temperature
- Module Temperature
- Irradiation
- Temperature Difference

**Target variable:** DC Power Output (Watts)

### 3. Polynomial Ridge Regression — From Scratch

Implemented Polynomial Ridge Regression entirely using NumPy rather than relying on Scikit-learn's Ridge implementation.

The implementation includes feature standardization, polynomial feature expansion, and Ridge regularization using the closed-form solution:

\[
\mathbf{w} =
(X^TX+\alpha I)^{-1}X^Ty
\]

The implementation also includes manual calculations of regression evaluation metrics, providing an understanding of the underlying mathematics.

### 4. XGBoost Regression & Hyperparameter Optimization

Developed an XGBoost regression model as a benchmark against the manually implemented Polynomial Ridge model.

Used GridSearchCV with cross-validation to explore hyperparameter combinations and identify a suitable model configuration.

### 5. Model Evaluation & Comparison

Evaluated both regression approaches using R², Mean Absolute Error (MAE), Mean Squared Error (MSE), and Root Mean Squared Error (RMSE).

Compared their predictive performance to determine the model suitable for deployment.

### 6. Flask Web Application

Deployed the forecasting system through a Flask web application, providing an interactive interface for entering environmental conditions and obtaining predicted solar DC power output.

The application also provides model performance visualizations to help understand and compare the trained regression models.

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Manipulation | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn |
| Regression | Polynomial Ridge Regression, XGBoost |
| Hyperparameter Optimization | GridSearchCV |
| Model Evaluation | R², MAE, MSE, RMSE |
| Web Framework | Flask |
| Frontend | HTML, CSS, JavaScript |

## 📁 Project Structure

```text
Solar-Cast/
│
├── data/
│   ├── Generation_Data.csv
│   └── Weather_Sensor_Data.csv
│
├── notebooks/
│   └── solar_power_analysis.ipynb
│
├── model/
│   ├── train_model.py
│   ├── best_model.pkl
│   └── ridge_weights.npy
│
├── plots/
│   ├── model_comparison.png
│   ├── ridge_performance.png
│   └── xgboost_performance.png
│
├── templates/
│   ├── index.html
│   └── dashboard.html
│
├── static/
│   ├── css/
│   └── js/
│
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```

*Directory names are illustrative and should match the final repository.*

## ⚙️ Installation & Setup

### 1. Clone the Repository

```bash
git clone YOUR_REPOSITORY_URL
cd Solar-Cast
```

### 2. Create a Virtual Environment

```bash
python -m venv solar_env
```

Activate the environment:

```bash
# Windows
solar_env\Scripts\activate

# Linux / macOS
source solar_env/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Application

```bash
python app.py
```

Open the application in your browser at:

```text
http://localhost:5000
```

## 🚀 Applications

Solar Cast demonstrates how machine learning can be applied to solar power forecasting using real-world environmental and generation data. The system provides an interactive way to estimate DC power output under different environmental conditions while comparing traditional regression techniques with gradient-boosted models.
