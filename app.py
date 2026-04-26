import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import streamlit as st

st.set_page_config(page_title="Air Quality Analyzer", layout="wide")

@st.cache_data
def load_and_preprocess_data():
    df = pd.read_csv('global_air_quality_data_10000.csv')
    def classify_aqi(pm25):
        if pm25 <= 12:
            return "Good"
        elif pm25 <= 35.4:
            return "Moderate"
        else:
            return "Unhealthy"
    df["AQI_label"] = df["PM2.5"].apply(classify_aqi)
    df = df.drop_duplicates()
    for col in ['Temperature', 'Humidity', 'Wind Speed']:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        df = df[(df[col] >= Q1 - 1.5*IQR) & (df[col] <= Q3 + 1.5*IQR)]
    return df

df = load_and_preprocess_data()
df_model = df.drop(['Date', 'City', 'Country'], axis=1)
le = LabelEncoder()
df_model['AQI_label_encoded'] = le.fit_transform(df_model['AQI_label'])
X = df_model.drop(['AQI_label', 'AQI_label_encoded'], axis=1)
y = df_model['AQI_label_encoded']
feature_names = X.columns.tolist()
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y.values, test_size=0.2, random_state=42)

@st.cache_resource
def train_models():
    knn = KNeighborsClassifier(n_neighbors=7)
    knn.fit(X_train, y_train)
    log_reg = LogisticRegression(C=1, random_state=42)
    log_reg.fit(X_train, y_train)
    return knn, log_reg

knn_model, log_reg_model = train_models()

st.title("Global Air Quality Analyzer")

tab1, tab2, tab3 = st.tabs(["Data Exploration", "Historical Trends", "Predict AQI"])

with tab1:
    st.header("Data Overview")
    st.dataframe(df.head(10), use_container_width=True)

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Records", df.shape[0])
    with col2:
        st.metric("Total Features", df.shape[1])
    with col3:
        st.metric("Missing Values", df.isnull().sum().sum())
    with col4:
        st.metric("Duplicate Rows", df.duplicated().sum())

    st.subheader("Statistical Summary")
    st.dataframe(df.describe(), use_container_width=True)

    st.subheader("AQI Label Distribution")
    label_counts = df['AQI_label'].value_counts()
    fig1, ax1 = plt.subplots(figsize=(6, 4))
    ax1.pie(label_counts, labels=label_counts.index, autopct='%1.1f%%', startangle=90)
    ax1.axis('equal')
    st.pyplot(fig1)

    st.subheader("Correlation Heatmap")
    numeric_df = df_model.select_dtypes(include=[np.number])
    fig2, ax2 = plt.subplots(figsize=(10, 8))
    sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm', linewidths=0.5, ax=ax2)
    st.pyplot(fig2)

    st.subheader("Scatter Plot: PM2.5 vs PM10")
    fig3, ax3 = plt.subplots(figsize=(8, 5))
    sns.scatterplot(x='PM2.5', y='PM10', data=df, ax=ax3)
    st.pyplot(fig3)

    st.subheader("Average Pollutant Levels by Country")
    country_pollutants_mean = df.groupby('Country')[['PM2.5', 'PM10', 'NO2', 'SO2', 'CO', 'O3']].mean()
    fig4, ax4 = plt.subplots(figsize=(12, 6))
    sns.heatmap(country_pollutants_mean, annot=True, cmap='YlGnBu', linewidths=0.5, ax=ax4)
    st.pyplot(fig4)

with tab2:
    st.header("Pollutant Trends Over Time")
    countries = df['Country'].unique().tolist()
    selected_countries = st.multiselect("Select Countries", countries, default=countries[:3])
    if selected_countries:
        filtered_df = df[df['Country'].isin(selected_countries)]
        pollutant_options = ['PM2.5', 'PM10', 'NO2', 'SO2', 'CO', 'O3']
        selected_pollutant = st.selectbox("Select Pollutant", pollutant_options)
        fig5, ax5 = plt.subplots(figsize=(12, 6))
        for country in selected_countries:
            country_data = filtered_df[filtered_df['Country'] == country]
            ax5.plot(country_data['Date'], country_data[selected_pollutant], label=country, alpha=0.7)
        ax5.set_title(f'{selected_pollutant} Levels Over Time')
        ax5.set_xlabel('Date')
        ax5.set_ylabel(selected_pollutant)
        ax5.legend()
        ax5.tick_params(axis='x', rotation=45)
        st.pyplot(fig5)

with tab3:
    st.header("AQI Prediction")
    col1, col2, col3 = st.columns(3)
    with col1:
        pm25 = st.slider("PM2.5", 0.0, 500.0, 50.0)
        pm10 = st.slider("PM10", 0.0, 600.0, 50.0)
        no2 = st.slider("NO2", 0.0, 400.0, 50.0)
    with col2:
        so2 = st.slider("SO2", 0.0, 500.0, 50.0)
        co = st.slider("CO", 0.0, 50.0, 5.0)
        o3 = st.slider("O3", 0.0, 300.0, 50.0)
    with col3:
        temperature = st.slider("Temperature", -50.0, 50.0, 15.0)
        humidity = st.slider("Humidity", 0.0, 100.0, 50.0)
        wind_speed = st.slider("Wind Speed", 0.0, 200.0, 10.0)

    if st.button("Predict Air Quality"):
        user_input = pd.DataFrame([[pm25, pm10, no2, so2, co, o3, temperature, humidity, wind_speed]], 
                                  columns=feature_names)
        user_input_scaled = scaler.transform(user_input)
        prediction_encoded = log_reg_model.predict(user_input_scaled)[0]
        prediction_label = le.inverse_transform([prediction_encoded])[0]
        probabilities = log_reg_model.predict_proba(user_input_scaled)[0]

        st.markdown("---")
        st.header("Prediction Result")
        if prediction_label == "Good":
            color = "#2ecc71"
        elif prediction_label == "Moderate":
            color = "#f1c40f"
        else:
            color = "#e74c3c"
        st.markdown(f"<h1 style='text-align: center; color:{color};'>{prediction_label}</h1>", unsafe_allow_html=True)

        st.subheader("Confidence Scores")
        prob_df = pd.DataFrame({'Class': le.classes_, 'Probability': [f"{p:.2%}" for p in probabilities]})
        st.dataframe(prob_df, use_container_width=True)

        fig6, ax6 = plt.subplots(figsize=(6, 3))
        ax6.bar(le.classes_, probabilities)
        ax6.set_ylabel('Probability')
        ax6.set_title('Prediction Probabilities')
        st.pyplot(fig6)

        st.subheader("Model Performance (Logistic Regression)")
        y_pred_lr = log_reg_model.predict(X_test)
        acc_lr = accuracy_score(y_test, y_pred_lr)
        prec_lr = precision_score(y_test, y_pred_lr, average='macro')
        rec_lr = recall_score(y_test, y_pred_lr, average='macro')
        f1_lr = f1_score(y_test, y_pred_lr, average='macro')

        met_col1, met_col2, met_col3, met_col4 = st.columns(4)
        met_col1.metric("Accuracy", f"{acc_lr:.2%}")
        met_col2.metric("Precision", f"{prec_lr:.2%}")
        met_col3.metric("Recall", f"{rec_lr:.2%}")
        met_col4.metric("F1 Score", f"{f1_lr:.2%}")
