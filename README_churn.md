# Customer Churn Analysis

## Project Overview
This project analyzes a telecom dataset of 100 customers to identify key drivers of churn and predict at-risk customers using machine learning classification models.

## Tools & Technologies
- **Python** — Core programming
- **Pandas** — Data manipulation and cleaning
- **Scikit-learn** — Machine learning models
- **Matplotlib & Seaborn** — Data visualization
- **Excel** — Dataset creation and management

## Dataset
- Manually curated dataset of 100 telecom customers
- Based on real-world telecom churn patterns
- Features: contract type, payment method, tenure, monthly charges, internet service, and more

## Project Steps

### 1. EDA & Data Cleaning (`churn_step1_eda.py`)
- Loaded and explored 100 customer records
- Analyzed churn distribution (50% churn rate)
- Visualized churn by contract type, internet service, tenure and monthly charges
- Identified key patterns in churned vs retained customers

### 2. ML Classification Model (`churn_step2_model.py`)
- Encoded categorical features using Label Encoding
- Built and compared two models:
  - Logistic Regression
  - Random Forest Classifier
- Used 5-fold cross-validation for realistic accuracy
- **Random Forest achieved 97% cross-validated accuracy**

### 3. Visualizations (`churn_step3_viz.py`)
- Churn rate by payment method
- Churn rate by senior citizen status
- Churn heatmap by contract type and internet service
- Revenue at risk analysis
- Overall churn distribution pie chart

## Key Insights
- **Payment Method & Contract Type** are the top churn predictors
- **Monthly revenue at risk:** $3,880.80
- **Annual revenue at risk:** $46,569.60
- Churned customers leave after only **11.1 months** on average
- Churned customers pay **$77.62/month** vs $65.96 for retained customers
- Month-to-month contract customers churn significantly more than long-term contract customers

## Charts Generated
| Chart | Description |
|-------|-------------|
| `churn_by_contract.png` | Churn rate by contract type |
| `churn_by_internet.png` | Churn rate by internet service |
| `charges_vs_churn.png` | Monthly charges distribution by churn |
| `tenure_vs_churn.png` | Tenure distribution by churn status |
| `confusion_matrix.png` | Model prediction accuracy |
| `churn_predictors.png` | Top churn predictors |
| `model_comparison.png` | Logistic Regression vs Random Forest |
| `churn_by_payment.png` | Churn rate by payment method |
| `churn_by_senior.png` | Churn rate by senior citizen status |
| `churn_heatmap.png` | Churn heatmap by contract and internet |
| `churn_distribution.png` | Overall churn pie chart |

## Author
Twisha Salunke — Data Analyst
