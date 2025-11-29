import streamlit as st
import pandas as pd
import numpy as np
import altair as alt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score, mean_absolute_error, mean_squared_error, log_loss,
    f1_score, recall_score
)

# -------------------------------
# TITLE
# -------------------------------
st.set_page_config(page_title="Stroke Prediction", layout="wide")
st.title("🧠 Advanced Stroke Prediction Dashboard")

# -------------------------------
# Load CSV file directly
# -------------------------------
@st.cache_data
def load_data():
    return pd.read_csv('healthcare-dataset-stroke-data.csv')

df = load_data()

# -------------------------------
# Data Preprocessing
# -------------------------------
df.drop('id', axis=1, inplace=True)
df['bmi'].fillna(df['bmi'].mode()[0], inplace=True)
df['ever_married'] = df['ever_married'].map({'Yes': 1, 'No': 0})
df['gender'] = df['gender'].map({'Male': 1, 'Female': 0, 'Other': 2})
df['Residence_type'] = df['Residence_type'].map({'Urban': 1, 'Rural': 0})
df['smoking_status'] = df['smoking_status'].map({
    'formerly smoked': 0, 'never smoked': 1, 'smokes': 2, 'Unknown': 3
})
df['work_type'] = df['work_type'].map({
    'Private': 0, 'Self-employed': 1, 'children': 2, 'Govt_job': 3, 'Never_worked': 4
})
# Binning Age
df['age_group'] = pd.cut(
    df['age'],
    bins=[0, 12, 19, 30, 60, 100],
    labels=[0, 1, 2, 3, 4]
)
df.drop('age', axis=1, inplace=True)
df.rename(columns={'age_group': 'age'}, inplace=True)

# -------------------------------
# Layout: Sidebar + Main
# -------------------------------
with st.sidebar:
    st.header('🏥 Predict Stroke for a New Patient')
    
    # --- New Feature: Probability Threshold ---
    st.markdown("### ⚙️ Sensitivity Settings")
    threshold = st.slider("Risk Threshold", 0.0, 1.0, 0.3, 0.05, help="Lower this value to catch more potential stroke cases (increases sensitivity).")
    st.markdown("---")

    gender = st.selectbox('Gender', [0, 1, 2], format_func=lambda x: ['Female', 'Male', 'Other'][x])
    age = st.selectbox('Age Group', [0, 1, 2, 3, 4], format_func=lambda x: ['0-12', '13-19', '20-30', '31-60', '61+'][x])
    hypertension = st.selectbox('Hypertension', [0, 1], format_func=lambda x: 'Yes' if x == 1 else 'No')
    heart_disease = st.selectbox('Heart Disease', [0, 1], format_func=lambda x: 'Yes' if x == 1 else 'No')
    ever_married = st.selectbox('Ever Married', [0, 1], format_func=lambda x: 'Yes' if x == 1 else 'No')
    work_type = st.selectbox('Work Type', [0, 1, 2, 3, 4],
                             format_func=lambda x: ['Private', 'Self-employed', 'children', 'Govt_job', 'Never_worked'][x])
    Residence_type = st.selectbox('Residence Type', [0, 1], format_func=lambda x: 'Urban' if x == 1 else 'Rural')
    avg_glucose_level = st.slider('Avg Glucose Level', float(df['avg_glucose_level'].min()), float(df['avg_glucose_level'].max()), float(df['avg_glucose_level'].mean()))
    bmi = st.slider('BMI', float(df['bmi'].min()), float(df['bmi'].max()), float(df['bmi'].mean()))
    smoking_status = st.selectbox('Smoking Status', [0, 1, 2, 3], format_func=lambda x: ['formerly smoked', 'never smoked', 'smokes', 'Unknown'][x])

    user_input = [[
        gender, age, hypertension, heart_disease, ever_married,
        work_type, Residence_type, avg_glucose_level, bmi, smoking_status
    ]]

# -------------------------------
# Split Data
# -------------------------------
X = df.drop('stroke', axis=1)
y = df['stroke']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# -------------------------------
# Train Models
# -------------------------------
models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, class_weight='balanced'),
    'SVM': SVC(class_weight='balanced', probability=True), # Enable probability for SVM
    'Decision Tree': DecisionTreeClassifier(class_weight='balanced'),
    'KNN': KNeighborsClassifier()
}

results = []
predictions = {}
probabilities = {}

for name, model in models.items():
    model.fit(X_train, y_train)
    
    # Get Probability of Stroke (Class 1)
    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_test)[:, 1]
        user_prob = model.predict_proba(user_input)[0][1]
    else:
        # Fallback for models without predict_proba (not expected here with this set)
        y_prob = model.predict(X_test)
        user_prob = model.predict(user_input)[0]

    # Apply Custom Threshold for Metrics
    y_pred_custom = (y_prob >= threshold).astype(int)

    acc = accuracy_score(y_test, y_pred_custom)
    f1 = f1_score(y_test, y_pred_custom, zero_division=1)
    rec = recall_score(y_test, y_pred_custom)
    
    results.append({
        'Model': name,
        'Accuracy': acc,
        'Recall': rec,
        'F1 Score': f1
    })

    # Store User Prediction
    probabilities[name] = user_prob
    predictions[name] = 1 if user_prob >= threshold else 0

# -------------------------------
# Metrics Table
# -------------------------------
st.subheader('📊 Model Performance')
st.info(f"Metrics are calculated based on a Decision Threshold of **{threshold}**")
results_df = pd.DataFrame(results).round(4)
results_df = results_df.sort_values(by='Recall', ascending=False)
st.dataframe(results_df, use_container_width=True)

# -------------------------------
# Altair Chart
# -------------------------------
st.subheader('📈 Recall vs Accuracy')
chart_data = results_df.melt(id_vars=['Model'], value_vars=['Accuracy', 'Recall'], var_name='Metric', value_name='Score')
chart = alt.Chart(chart_data).mark_bar().encode(
    x=alt.X('Model', axis=None),
    y=alt.Y('Score', scale=alt.Scale(domain=[0, 1])),
    color='Metric',
    column='Model',
    tooltip=['Model', 'Metric', 'Score']
).properties(height=300)
st.altair_chart(chart, use_container_width=False)

# -------------------------------
# User Prediction Result
# -------------------------------
st.sidebar.header('🔮 Prediction Result')

def get_status(prob, thresh):
    if prob >= thresh:
        return f"🔴 **High Risk** ({prob:.1%})"
    else:
        return f"🟢 **Low Risk** ({prob:.1%})"

for model_name in models.keys():
    status = get_status(probabilities[model_name], threshold)
    st.sidebar.markdown(f"**{model_name}:** {status}")

# -------------------------------
# EDA Chart
# -------------------------------
st.subheader('🔍 BMI vs Glucose Insights')
eda_chart = alt.Chart(df).mark_circle(size=60).encode(
    x='avg_glucose_level',
    y='bmi',
    color=alt.Color('stroke:N', legend=alt.Legend(title="Stroke (0=No, 1=Yes)")),
    tooltip=['avg_glucose_level', 'bmi', 'stroke']
).properties(title="BMI vs Glucose Level", height=400)
st.altair_chart(eda_chart, use_container_width=True)