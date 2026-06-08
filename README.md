# ⚡ PowerCast Pakistan

## Machine Learning-Based Electricity Generation Forecasting & Analytics System for Pakistan

PowerCast Pakistan is a machine learning and time-series forecasting project designed to analyze and forecast Pakistan's electricity generation using historical data from July 2012 to February 2026.

The project combines statistical forecasting techniques, machine learning models, feature engineering, and interactive dashboard visualization to provide valuable insights into Pakistan's evolving energy sector.

---

## 📌 Problem Statement

Pakistan's electricity sector has undergone significant transformation due to:

* Growing energy demand
* Introduction of RLNG and Coal-based power plants
* Expansion of renewable energy sources
* Changes in government energy policies

Traditional forecasting approaches often struggle to capture:

* Structural changes in the energy mix
* Seasonal fluctuations
* Missing or inconsistent historical data
* Rapid renewable energy growth

This project addresses these challenges through modern data science and machine learning techniques.

---

## 🎯 Objectives

* Clean and preprocess historical electricity generation data
* Perform exploratory data analysis (EDA)
* Engineer predictive features
* Build forecasting models
* Compare model performance
* Develop an interactive analytics dashboard

---

## 📊 Dataset

### Time Period

July 2012 – February 2026

### Sources Included

* Hydel
* Coal
* Gas
* RLNG
* Nuclear
* Solar
* Wind
* RFO
* HSD
* Bagasse
* Mixed
* Iran Imports

### Data Sources

* State Bank of Pakistan (SBP)
* National Electric Power Regulatory Authority (NEPRA)

---

## 🛠 Technologies Used

| Category                | Technologies                |
| ----------------------- | --------------------------- |
| Programming             | Python                      |
| Data Processing         | Pandas, NumPy               |
| Machine Learning        | XGBoost, Scikit-Learn       |
| Statistical Forecasting | SARIMA, Prophet             |
| Visualization           | Plotly, Matplotlib, Seaborn |
| Dashboard               | Streamlit                   |
| Development Environment | Google Colab, VS Code       |

---

## 🔄 Project Workflow

### 1. Data Cleaning

The dataset contained:

* Missing values
* Structural gaps
* Negative generation values
* Pre-commissioning periods for certain energy sources

Cleaning techniques included:

* Linear Interpolation
* Zero Imputation
* Domain-Based Data Correction
* Negative Value Handling

---

### 2. Feature Engineering

Generated features include:

#### Calendar Features

* Year
* Month
* Seasonal Indicators

#### Lag Features

* Lag-1
* Lag-3
* Lag-6
* Lag-12

#### Rolling Features

* Rolling Mean
* Rolling Statistics

#### Growth Features

* Year-over-Year Growth

#### Share Features

* Source Contribution Percentages

#### Cyclical Features

* Month Sine Encoding
* Month Cosine Encoding

---

### 3. Exploratory Data Analysis

Performed analysis on:

* Electricity generation trends
* Fuel mix composition
* Renewable vs Thermal generation
* Seasonal behavior
* Correlation analysis
* Trend decomposition

### Key Findings

✅ Pakistan's electricity generation increased approximately 65% from 2013 to 2025

✅ Coal generation expanded rapidly after CPEC energy projects

✅ Solar generation experienced exponential growth after 2015

✅ RFO usage declined significantly after 2018

✅ Thermal generation still contributes around 65–70% of total electricity production

---

## 🤖 Forecasting Models

### 1. SARIMA

Seasonal AutoRegressive Integrated Moving Average

**Advantages**

* Handles seasonality effectively
* Provides confidence intervals
* Strong baseline forecasting model

**Best For**

* Stable and well-behaved time series

---

### 2. Prophet

Facebook Prophet Forecasting Model

**Advantages**

* Captures nonlinear trends
* Handles seasonality automatically
* Works well with missing data

**Best For**

* Hydel
* Wind
* Bagasse

---

### 3. XGBoost

Extreme Gradient Boosting

**Advantages**

* Learns nonlinear relationships
* Handles structural changes effectively
* Utilizes engineered features

**Best For**

* Coal
* RLNG
* Solar
* RFO

---

## 📈 Model Comparison

| Model   | Strength                             |
| ------- | ------------------------------------ |
| SARIMA  | Stable seasonal forecasting          |
| Prophet | Trend and seasonality decomposition  |
| XGBoost | Highest accuracy across most sources |

### Winner 🏆

**XGBoost** demonstrated the strongest overall performance, particularly for energy sources experiencing structural changes over time.

---

## 🖥 Dashboard Features

The Streamlit dashboard provides:

### Overview

* Total generation statistics
* Fuel mix visualization
* Trend analysis

### EDA Module

* Source trends
* Seasonal analysis
* Correlation heatmaps
* Renewable vs Thermal comparison

### Forecasting Module

* SARIMA forecasts
* Prophet forecasts
* XGBoost forecasts

### Model Comparison

* MAE Comparison
* MAPE Comparison
* Performance visualization

---

## 📚 Learning Outcomes

This project provided hands-on experience with:

* Data Cleaning
* Data Preprocessing
* Feature Engineering
* Time Series Forecasting
* Exploratory Data Analysis
* Machine Learning
* Model Evaluation
* Dashboard Development
* Data Visualization

---

## 👨‍💻 Team Members

* Chaudhry Ibrahim Asad Khan
* Ali Asghar
* Muhammad Abubakar

### Supervisor

Dr. Faridoon Khan
Mr. Irfan Ul Haq

Air University Islamabad

---

## 📖 References

* State Bank of Pakistan (SBP)
* NEPRA Power Generation Reports
* Forecasting: Principles and Practice (Hyndman & Athanasopoulos)

---

⭐ If you found this project interesting, consider giving it a star and sharing your feedback.
