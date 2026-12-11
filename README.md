# The American Wage Landscape

## Project Overview

The American Wage Landscape is an interactive data analytics dashboard that investigates industry wages, geographic wage disparities, employment concentration, inflation, purchasing power and labor-market conditions across the United States.

The project includes 15 interactive visualizations, five research questions, statistical analysis, dynamic research insights and a machine learning wage prediction system.

## Technologies Used

- Python
- Pandas and NumPy
- Plotly Dash
- Scikit-learn
- SciPy and Statsmodels
- Google Cloud Platform
- HTML and CSS

## Installation and Setup

### 1. Clone the GitHub Repository

```bash
git clone <repository-url>
cd american-wage-landscape
```

### 2. Create and Activate a Virtual Environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

For Windows:

```bash
.venv\Scripts\activate
```

### 3. Install Required Dependencies

```bash
pip install -r requirements-lock.txt
```

Use a Python version compatible with the original training environment.

### 4. Prepare Data and Train the Model

If the processed datasets and trained model are already included in the repository, skip this step.

Otherwise, run the following commands in order:

```bash
python fetch_bls_data.py
python fetch_additional_data.py
python inspect_data.py
python prepare_data.py
python analysis.py
python statistical_analysis.py
python train_model.py
```

### 5. Run the Dashboard

```bash
python app.py
```

For local execution, open:

http://localhost:8080

For Google Cloud Shell, select **Web Preview → Preview on port 8080**.

### 6. Test the Application (Optional)

```bash
python test_dashboard.py
```

## Dashboard Features

- Industry and geographic wage comparisons
- Weighted and unweighted wage analysis
- Geographic employment concentration
- Machine learning model comparison and interactive wage prediction
- Inflation and purchasing power analysis
- Labor-market correlation and regression analysis
- Dynamic research insights and recommendations

## Data Sources

- Bureau of Labor Statistics (BLS)
- USDA Rural-Urban Continuum Codes (RUCC)
- U.S. Census Bureau

## Project Structure

```text
american-wage-landscape/
├── data/
├── models/
├── assets/
│   └── style.css
├── reports/
├── fetch_bls_data.py
├── fetch_additional_data.py
├── inspect_data.py
├── prepare_data.py
├── analysis.py
├── statistical_analysis.py
├── train_model.py
├── charts.py
├── prediction.py
├── insights.py
├── test_dashboard.py
├── app.py
├── requirements.txt
├── requirements-lock.txt
└── README.md
```



This project was developed as an academic data analytics semester project to demonstrate data acquisition, data preparation, statistical analysis, interactive visualization and machine learning.
