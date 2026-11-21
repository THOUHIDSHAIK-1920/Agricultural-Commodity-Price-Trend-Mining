# 🌱 AgriTrend Analytics: Agricultural Commodity Price Trend Mining

> **Intelligent Agricultural Market Insights, Price Pattern Mining and Forecasting**  
> *Third-Year B.Tech Information Technology – Academic Data Mining Project*

---

## 📌 1. Project Introduction

Agricultural commodity markets in India play a foundational role in sustaining the agrarian economy, food security, and consumer price stability. However, agricultural spot prices exhibit extreme volatility caused by irregular rainfall, post-harvest supply gluts, transportation bottlenecks, and seasonal crop cycles. 

**AgriTrend Analytics** is a data mining platform built to analyze multi-state agricultural mandi transactions. The system extracts historical mandi wholesale records (based on the AGMARKNET portal standard), executes an Extract-Transform-Load (ETL) pipeline, stores records in an indexed SQLite data warehouse, discovers seasonal rhythms, mines behavioral price clusters using **K-Means Clustering** with **Principal Component Analysis (PCA)**, and forecasts future price movements using **Statsmodels ARIMA** and **Scikit-learn Linear Regression** with chronological validation.

---

## 🎯 2. Problem Statement & Project Objectives

### Problem Statement
Farmers, agricultural traders, food processors, and policy planners face uncertainty due to unpredicted price fluctuations in staple crops (such as Tomato, Onion, Potato, Wheat, and Rice). Without data mining, smallholder farmers often suffer distress selling during harvest peaks, while consumers bear the burden of off-season price shocks.

### Project Objectives
1. **Automated Market Data Collection & Ingestion:** Ingest both user-uploaded AGMARKNET CSV files and realistic pre-configured multi-market demonstration datasets.
2. **Robust ETL Pipeline:** Validate schema integrity, standardize naming variants, eliminate duplicates, impute missing values, detect non-positive prices, and engineer date-based features (Kharif, Rabi, Zaid seasons).
3. **Relational Data Warehouse:** Maintain indexed relational storage (`commodities`, `markets`, `historical_prices`, `dataset_metadata`, `etl_processing_logs`) with duplicate prevention.
4. **Historical Price Trend Analysis:** Mine daily price movements, rolling moving averages (7-day, 30-day), monthly/yearly trends, price spreads, and cross-mandi comparisons.
5. **Agro-Climatic Seasonal Pattern Mining:** Detect monthly and quarterly patterns, calculate peak/trough months, and run **one-way ANOVA F-tests** to verify whether seasonality is statistically significant.
6. **Unsupervised Price Pattern Mining (K-Means):** Extract multidimensional behavioral vectors (Mean, Floor, Ceiling, Spread, Std Dev, Volatility CV, MoM change), standard-scale features, determine optimal $k$ via the Elbow Method and Silhouette Analysis, project onto 2D PCA space, and dynamically characterize commodity clusters.
7. **Time-Series & Trend Forecasting:** Train **ARIMA $(p,d,q)$** and **Multiple Linear Regression (with Fourier cyclical features)** models using strict **chronological holdout splits** (zero lookahead leakage), calculating MAE, RMSE, and MAPE.
8. **Actionable Analytics & Reporting:** Deliver an enterprise dashboard with Plotly charts and downloadable CSV and multi-page formal PDF reports.

---

## 🏛️ 3. Fixed Three-Module Architecture

The application is structured into **exactly three major modules**, containing all seven underlying data mining functionalities:

```
+-------------------------------------------------------------------------------------------------+
|                                     AGRITREND ANALYTICS                                         |
+-------------------------------------------------------------------------------------------------+
                                               |
      +----------------------------------------+----------------------------------------+
      |                                        |                                        |
      v                                        v                                        v
+-------------------------------+  +-------------------------------+  +-------------------------------+
|           MODULE 1            |  |           MODULE 2            |  |           MODULE 3            |
|   DATA COLLECTION & ETL       |  |  TREND & PATTERN ANALYSIS     |  |    FORECASTING & ANALYTICS    |
+-------------------------------+  +-------------------------------+  +-------------------------------+
| • Function A: Data Collection |  | • Function A: Price Trends    |  | • Function A: ARIMA Forecast  |
| • Function B: ETL Pipeline    |  | • Function B: Seasonal Mining |  | • Function B: Linear Regress. |
| • Function C: Data Warehouse  |  | • Function C: K-Means Cluster |  | • Function C: Model Eval.     |
|                               |  |                               |  | • Function D: Forecast Dash   |
+-------------------------------+  +-------------------------------+  +-------------------------------+
```

### Module 1: Market Data Collection and ETL Processing
- **Market Data Collection:** Handles AGMARKNET CSV uploads and sample dataset loading with schema validation.
- **ETL Processing:** Cleans currency symbols, handles missing fields, enforces $Min \le Modal \le Max$, drops duplicates on key grain `(Arrival_Date, Commodity, Market, Variety)`, and derives temporal features: `Year`, `Month`, `Day`, `Quarter`, `Day_Of_Week`, `Day_Name`, `Month_Name`, `Season`, and `Is_Weekend`.
- **Commodity Data Warehouse:** Manages SQLite relational persistence with transaction logging, index tuning, and before-and-after ETL comparison metrics.

### Module 2: Commodity Price Trend and Pattern Analysis
- **Price Trend Analysis:** Daily Min/Max/Modal prices with 7-day and 30-day Moving Averages, MoM and YoY growth percentages, cross-commodity comparisons, and cross-mandi spreads.
- **Seasonal Analysis:** Calendar month breakdowns, boxplots across Kharif (Monsoon), Rabi (Winter), and Zaid (Summer), 2D Year vs. Month heatmaps, and one-way ANOVA statistical seasonality testing.
- **Price Pattern Mining (K-Means):** Unsupervised machine learning on 7-dimensional commodity vectors, standardized via `StandardScaler`, optimal $k$ selection via Elbow Method / Silhouette score, 2D PCA projection, and data-driven cluster descriptions (e.g., "Stable Price Behaviour", "High Price Volatility & Market Fluctuation").

### Module 3: Price Forecasting and Analytics Dashboard
- **ARIMA Forecasting:** Statsmodels ARIMA $(p,d,q)$ time-series model predicting 7, 15, and 30 days ahead with 95% Confidence Interval bounds.
- **Linear Regression Forecasting:** Scikit-learn Multiple Linear Regression capturing secular trends ($t_{\text{ordinal}}$) and annual cyclical harmonics ($\sin(2\pi m/12), \cos(2\pi m/12)$).
- **Chronological Model Evaluation:** Evaluates models on an unseen chronological test holdout (last 15% of historical data) without future lookahead bias, computing MAE, RMSE, MAPE, and $R^2$.
- **Forecasting Dashboard & Reports:** Side-by-side comparative benchmarking, automated model selection recommendations, and PDF / CSV report export.

---

## 💻 4. Technology Stack

| Layer | Technologies Used |
|---|---|
| **Programming Language** | Python 3.10+ (Tested on Python 3.13) |
| **Frontend Dashboard** | Streamlit 1.30+ |
| **User Interface Styling** | Custom CSS (Forest Green & Emerald Agriculture Theme) |
| **Data Processing & Manipulation** | Pandas, NumPy |
| **Database & Persistence** | SQLite 3 (WAL Mode, Foreign Keys enabled) |
| **Machine Learning & Clustering** | Scikit-learn (KMeans, StandardScaler, PCA, LinearRegression) |
| **Time-Series Econometrics** | Statsmodels (ARIMA / SARIMAX) |
| **Statistical Testing** | SciPy Stats (One-way ANOVA F-test) |
| **Data Visualizations** | Plotly Express & Plotly Graph Objects |
| **Report Generation** | ReportLab (Multi-page PDF Document Engine) |
| **Unit & Integration Testing** | Pytest (15/15 Automated Tests) |

---

## 📊 5. Dataset Specifications

The application uses Indian agricultural market data adhering to the [AGMARKNET](https://agmarknet.gov.in/) portal schema.

### Core Schema Fields:
- `Arrival_Date`: Date of mandi arrival (Parsed to ISO `YYYY-MM-DD`).
- `State`: Indian state (e.g., Maharashtra, Uttar Pradesh, Punjab, Karnataka, Madhya Pradesh, Gujarat, West Bengal).
- `District`: District jurisdiction (e.g., Nashik, Agra, Khanna, Kolar, Indore, Rajkot).
- `Market`: Agricultural Produce Market Committee (APMC) Mandi (e.g., Lasalgaon, Azadpur, Kolar Mandi).
- `Commodity`: Crop name (Tomato, Onion, Potato, Rice, Wheat, Cotton, Mustard, Soyabean).
- `Variety`: Cultivar/Grade (e.g., Hybrid, Nasik Red, Jyoti, Basmati, Sharbati, Bunny).
- `Min_Price`: Minimum transaction price (₹ / Quintal).
- `Max_Price`: Maximum transaction price (₹ / Quintal).
- `Modal_Price`: Most frequent transaction price (₹ / Quintal).

> **Academic Dataset Labeling:**  
> The included sample dataset contains **9,819 observations** spanning Jan 2023 to Oct 2026 across 8 commodities and 15 mandis. It is explicitly labeled throughout the application as **`SYNTHETIC DEMONSTRATION DATA (Based on AGMARKNET Standards)`** to maintain transparency. User-uploaded files are tagged as **`AGMARKNET ACTUAL MARKET DATA`**.

---

## 🧮 6. Machine Learning Algorithms & Mathematical Formulations

### 1. K-Means Clustering on Commodity Behavioral Vectors
Each commodity $c$ is mapped into a vector of 7 descriptive features:
$$\mathbf{x}_c = \left[\mu_{\text{price}}, \min(p), \max(p), \text{Spread}, \sigma, \text{CV}, \Delta_{\text{MoM}}\right]^T$$
where:
- $\text{Spread} = \max(p) - \min(p)$
- $\text{CV} = \frac{\sigma}{\mu_{\text{price}}} \times 100\%$ (Coefficient of Variation)

Features are normalized to zero mean and unit variance:
$$z_{ij} = \frac{x_{ij} - \bar{x}_j}{s_j}$$

The K-Means objective minimizes within-cluster sum of squares (WCSS / Inertia):
$$J = \sum_{k=1}^K \sum_{i \in C_k} \|\mathbf{z}_i - \boldsymbol{\mu}_k\|^2$$

### 2. Principal Component Analysis (PCA) for 2D Projection
PCA decomposes the covariance matrix $\mathbf{\Sigma} = \frac{1}{n}\mathbf{Z}^T\mathbf{Z}$ via eigen-decomposition:
$$\mathbf{\Sigma} \mathbf{v}_i = \lambda_i \mathbf{v}_i$$
The first two eigenvectors with the largest eigenvalues form the projection matrix $\mathbf{W} = [\mathbf{v}_1, \mathbf{v}_2]$:
$$\mathbf{Z}_{\text{2D}} = \mathbf{Z} \mathbf{W}$$
This captures the maximum variance of the 7 features in two orthogonal dimensions.

### 3. ARIMA $(p, d, q)$ Time-Series Forecasting
For stationary or differenced price series $y_t' = \Delta^d y_t$:
$$y_t' = c + \phi_1 y_{t-1}' + \dots + \phi_p y_{t-p}' + \theta_1 \epsilon_{t-1} + \dots + \theta_q \epsilon_{t-q} + \epsilon_t$$
Confidence intervals at $(1-\alpha)$ level are computed from the forecast variance:
$$\hat{y}_{T+h} \pm z_{1-\alpha/2} \sqrt{\text{Var}(\hat{y}_{T+h})}$$

### 4. Multiple Linear Regression with Cyclical Harmonics
Models long-term secular growth and annual periodicities:
$$\hat{y}_t = \beta_0 + \beta_1 t_{\text{ordinal}} + \beta_2 \text{DayOfYear} + \beta_3 \sin\left(\frac{2\pi m}{12}\right) + \beta_4 \cos\left(\frac{2\pi m}{12}\right)$$

### 5. Chronological Holdout Evaluation Metrics
To prevent lookahead data leakage, the initial $85\%$ of observations form the training set, and the final $15\%$ form the evaluation set:
- **Mean Absolute Error (MAE):** $\text{MAE} = \frac{1}{n} \sum_{i=1}^n |y_i - \hat{y}_i|$
- **Root Mean Squared Error (RMSE):** $\text{RMSE} = \sqrt{\frac{1}{n} \sum_{i=1}^n (y_i - \hat{y}_i)^2}$
- **Mean Absolute Percentage Error (MAPE):** $\text{MAPE} = \frac{100\%}{n} \sum_{i=1}^n \left|\frac{y_i - \hat{y}_i}{y_i}\right|$

---

## 📁 7. Maintainable Project Directory Structure

```
AgriTrend-Analytics/
│
├── app.py                      # Main Streamlit dashboard application
├── config.py                   # Central configurations, palette & mappings
├── requirements.txt            # Package dependencies
├── README.md                   # Full academic documentation & guide
│
├── assets/                     # UI visual identity
│   ├── logo.svg                # Vector logo (Leaf + Trend Line + Nodes)
│   ├── logo.png                # High-res raster application logo
│   └── styles.css              # Custom enterprise agricultural stylesheet
│
├── data/                       # Ingestion & sample datasets
│   ├── generate_sample_data.py # Realistic AGMARKNET generator script
│   └── sample_commodity_prices.csv # 9,819 rows synthetic demo data
│
├── database/                   # Relational warehouse layer
│   ├── __init__.py
│   ├── schema.py               # SQLite DDL tables & index definitions
│   └── database.py             # Connection manager, CRUD & query engine
│
├── modules/                    # Three Core Modules Implementation
│   ├── __init__.py
│   ├── data_collection.py      # Module 1A: Ingestion & CSV profiling
│   ├── etl_processing.py       # Module 1B: Extract, Transform & Load
│   ├── data_warehouse.py       # Module 1C: Warehouse queries & comparison
│   ├── price_trend_analysis.py # Module 2A: Moving averages & spreads
│   ├── seasonal_analysis.py    # Module 2B: Agro seasons & ANOVA test
│   ├── price_pattern_mining.py # Module 2C: K-Means & PCA clustering
│   └── forecasting.py          # Module 3A,B,C: ARIMA, LR & Holdout Eval
│
├── pages/                      # Modular Streamlit page components
│   ├── __init__.py
│   ├── dashboard.py            # Main executive overview dashboard
│   ├── module1_data_etl.py     # Module 1: Data Collection & ETL view
│   ├── module2_trend_analysis.py# Module 2: Trend & Pattern Mining view
│   ├── module3_forecasting.py  # Module 3: Forecasting & Benchmark view
│   ├── reports.py              # Reports & PDF/CSV download manager
│   └── about.py                # Architecture, formulas & viva guide
│
├── utils/                      # Helper libraries
│   ├── __init__.py
│   ├── charts.py               # Plotly interactive chart builders
│   ├── data_validation.py      # Schema and data sanity validators
│   ├── helpers.py              # Currency formatters & UI badges
│   └── export.py               # CSV export & ReportLab PDF generator
│
├── tests/                      # Automated test suite (Pytest)
│   ├── __init__.py
│   ├── test_etl.py             # ETL validation & feature tests
│   ├── test_database.py        # SQLite insert & duplicate tests
│   ├── test_clustering.py      # K-Means, Elbow & PCA tests
│   └── test_forecasting.py     # ARIMA, LR & holdout split tests
│
└── screenshots/                # Application verification captures
```

---

## 🚀 8. Installation & Execution Instructions

### Prerequisites
- Python 3.10, 3.11, 3.12, or 3.13 installed.
- Windows PowerShell or Command Prompt.

### Step-by-Step Windows Commands

```powershell
# 1. Navigate to the project directory
cd AgriTrend-Analytics

# 2. (Optional) Create and activate a virtual environment
python -m venv venv
.\venv\Scripts\activate

# 3. Install required dependencies
pip install -r requirements.txt

# 4. Run the automated test suite to verify all modules
python -m pytest tests -v -p no:playwright

# 5. Launch the Streamlit application
python -m streamlit run app.py
```

*The application will automatically launch in your default web browser at `http://localhost:8501`.*

---

## 📈 9. Expected Outputs & Deliverables

1. **Interactive Executive Dashboard:** Five real-time KPI metrics, daily trend lines with 7-day and 30-day moving averages, multi-commodity price spreads, and quick ML previews.
2. **Before-and-After ETL Audit Table:** Transparent accounting of raw vs. clean rows, duplicate records eliminated, invalid prices discarded, and engineered columns.
3. **Agro-Climatic Seasonal Analysis:** Monthly price variations across Kharif, Rabi, and Zaid seasons, 2D calendar heatmaps, and ANOVA statistical significance diagnostics.
4. **K-Means Behavioral Clusters:** Interactive 2D PCA cluster scatter plot, optimal $k$ Elbow/Silhouette evaluation, and dynamic cluster descriptions.
5. **ARIMA & Linear Regression Forecasts:** Out-of-sample forward price projections (7, 15, 30 days) with 95% Confidence Interval ribbons and chronological test error metrics (MAE, RMSE, MAPE).
6. **Downloadable Deliverables:** One-click CSV exports for all datasets and a publication-grade multi-page PDF analytical report compiled via ReportLab.

---

## ⚠️ 10. Limitations

1. **Exogenous Factors:** The models predict prices based on historical trends, seasonal cycles, and autoregression. Sudden unseasonal weather catastrophes, import-export duty revisions, or diesel transport strikes cannot be anticipated purely from historical price series.
2. **Univariate Time-Series:** ARIMA relies primarily on past price lags and moving average shocks. Incorporating multi-variable inputs (rainfall volumes, daily mandi arrival tonnage) would enhance multi-month accuracy.
3. **Mandi Trading Holidays:** Agricultural mandis are closed on Sundays and national holidays, creating non-uniform time sampling that requires frequency regularization.

---

## 🔮 11. Future Enhancements

1. **Deep Learning Sequence Models:** Incorporate Long Short-Term Memory (LSTM) and Temporal Fusion Transformers (TFT) for multi-horizon forecasting.
2. **Direct AGMARKNET API Gateway:** Implement automated daily scraping or direct API sync with the Open Government Data (OGD) platform.
3. **Multilingual Farmer Interface:** Provide localized UI translations in Hindi, Marathi, Telugu, Tamil, and Bengali, alongside voice-based price queries.
4. **Spatial GIS Mandi Mapping:** Integrate Folium / Mapbox geospatial layers to visualize regional price arbitrage across neighboring districts.

---

## 👨‍🎓 12. Academic Viva Voce Quick Reference

- **Q: Why was SQLite selected over MySQL or MongoDB?**  
  *A:* SQLite is a serverless, zero-configuration relational database engine embedded directly in Python. It provides ACID compliance, fast local indexing, and thread-safe persistence without external server dependencies, making it optimal for local enterprise applications.

- **Q: What is the distinction between Min, Max, and Modal price?**  
  *A:* Min and Max represent the lowest and highest transaction bids recorded in a mandi on a given day. The **Modal Price** is the price at which the highest volume of produce was traded; it is the most economically representative spot market figure.

- **Q: Why is Mean Absolute Percentage Error (MAPE) preferred in agriculture?**  
  *A:* Because crop prices vary drastically in absolute terms (Tomato at ₹1,500/qtl vs. Cotton at ₹7,500/qtl), an absolute error of ₹200 represents a massive 13% error for Tomato but under 3% for Cotton. MAPE normalizes errors into intuitive percentage terms.

---

**AgriTrend Analytics** • *Developed for Third-Year B.Tech Information Technology Academic Data Mining Project*
