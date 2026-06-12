# Air Quality Analyzer

This Streamlit application is an interactive analytical dashboard and predictive machine learning system. It ingests atmospheric sensor data to clear away faulty readings, visualize geographic and chronological pollution trends, and provide real-time air quality forecasts.

---

## What It Does & Why It Is Useful

### Data Refinement & Sensor Cleaning

* **Outlier Mitigation:** Raw sensors often glitch. The app automatically applies the statistical Interquartile Range (IQR) method to isolate and drop unrealistic spikes in temperature, humidity, and wind speed.
* **Automated Categorization:** It takes continuous raw pollution values ($PM_{2.5}$) and automatically maps them into human-readable labels based on environmental risk standards: **Good** ($\le 12$), **Moderate** ($\le 35.4$), and **Unhealthy** ($> 35.4$).

### Exploratory Data Analytics

* **Statistical Overviews:** Generates data metrics tracking missing value gaps, total row configurations, and complete descriptive summaries (means, standard deviations, quartiles).
* **Correlation Mapping:** Computes visual matrix heatmaps to uncover hidden correlations between metrics, and generates scatter plots to map changes between different particulate matter sizes ($PM_{2.5}$ vs $PM_{10}$).
* **Regional Aggregations:** Groups and averages pollution metrics across explicit geographic borders to track global atmospheric baselines.

### Historical Tracking

* **Chronological Trend Lines:** Provides a dashboard tab allowing users to isolate individual countries and analyze how specific target gases ($PM_{2.5}, PM_{10}, NO_2, SO_2, CO, O_3$) fluctuate over timelines.

### Live Machine Learning Inference

* **Feature Normalization:** Uses a `StandardScaler` pipeline to dynamically center and scale user inputs on the fly, ensuring calculation accuracy.
* **Instant Predictions:** Passes real-time slider metrics into a trained Logistic Regression model to immediately forecast air safety categories accompanied by exact confidence breakdowns.
* **Live Performance Validation:** Validates model health dynamically on the screen by outputting live accuracy, precision, recall, and F1-score metrics.

---

## Tech Stack

* **Language Environment:** Python
* **Machine Learning Infrastructure:** Scikit-learn (Logistic Regression, K-Nearest Neighbors Classifier)
* **Data Pipelines & Manipulation:** Pandas, NumPy
* **Data Visualization Engines:** Matplotlib, Seaborn
* **Application Framework:** Streamlit

---

## Technical Data Matrix

| Target Feature Checked | Categorical Output | Display Metric | Validation Framework |
| --- | --- | --- | --- |
| $PM_{2.5}, PM_{10}, NO_2$ | **Good** | Green (`#2ecc71`) | Dataset Accuracy Score |
| $SO_2, CO, O_3$ | **Moderate** | Yellow (`#f1c40f`) | Macro Precision Mapping |
| Temperature, Humidity, Wind Speed | **Unhealthy** | Red (`#e74c3c`) | Macro F1-Score Tracking |

---

## Installation & Setup

### 1. Match File Tree Setup

Place your main python execution script and the backing analytics dataset into the same directory folder:

```text
├── app.py
└── global_air_quality_data_10000.csv

```

### 2. Compile Requirements

Install all required libraries using the terminal interface:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn streamlit

```

### 3. Initialize the Streamlit Server

Run the local network execution loop to open the dashboard interface in your web browser:

```bash
streamlit run app.py

```
