# The American Wage Landscape

## Project Overview

The American Wage Landscape is an interactive data analytics dashboard that investigates industry wages, geographic wage disparities, employment concentration, inflation, purchasing power and labor-market conditions across the United States.

The project includes 19 interactive visualizations, five research questions, statistical analysis, dynamic research insights and a machine learning wage prediction system.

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
git clone https://github.com/premadev001/DSE_FINAL_PROJECT.git
cd DSE_FINAL_PROJECT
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
python fetch_oews.py
python prepare_oews.py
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

## Additional Visualizations (16–19)

- **16. Range plot (Occupations tab):** 10th–90th percentile annual pay for the largest occupations linked to each industry (OEWS national).
- **17. Bubble chart (Occupations tab):** location quotient vs. median pay across metro and nonmetro areas, sized by employment, with a 500-worker floor (OEWS areas).
- **18. Violin plot (Industry & Geography tab):** county weekly wage distributions by industry, optionally split metro vs. nonmetro.
- **19. Calendar heatmap (Labor Market Dynamics tab):** year × month grid of unemployment, inflation or real wage growth; the unpublished October 2025 cell is labeled, not filled.

OEWS preparation steps (logged in `data/processed/oews_cleaning_log.csv`): one `o_group` level ("detailed") to avoid SOC double counting; suppressed and top-coded wages kept as missing and excluded per chart; SOC families linked to industries (15 → Information, 13-2 → Finance, 47-5 → Mining, 51 → Manufacturing); spread features (`spread_ratio`, dollar gap, `pay_skew`); Metro Pay Premium joined on `occ_code`; and an employment floor for small areas.

Note: the course starter script reads only the first Excel sheet in the OEWS metro archive (the nonmetropolitan sheet). `fetch_oews.py` reads every sheet so metropolitan areas are included.

#### Team Contributions

**Nawal Chishty — Data Collection and Preparation**

- Collecting BLS wage, employment, and geographic datasets.
- Performing data cleaning, preprocessing, and feature engineering.

**Most Afroz — Statistical Analysis and Machine Learning**

- Conducting statistical analysis to address research questions.
- Developing, training, and evaluating wage prediction models.

**Prema Dev — Dashboard Development and Visualization**

- Developing the interactive dashboard using Plotly Dash.
- Implementing interactive charts, research insights, and prediction interfaces.
- Testing and deploying the web application using Google Cloud.


## Data Sources

- Bureau of Labor Statistics (BLS): QCEW, CES, CPI-U, CPS, JOLTS and OEWS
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
├── extras.py
├── fetch_oews.py
├── prepare_oews.py
├── prediction.py
├── insights.py
├── test_dashboard.py
├── app.py
├── requirements.txt
├── requirements-lock.txt
└── README.md
```



This project was developed as an academic data analytics semester project to demonstrate data acquisition, data preparation, statistical analysis, interactive visualization and machine learning.
