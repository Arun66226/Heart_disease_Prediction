import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

# -------------------------------
# Title
# -------------------------------
st.title("❤️ Heart Disease Prediction App")

# -------------------------------
# Upload Dataset
# -------------------------------
uploaded_file = st.file_uploader("Upload Heart Disease CSV", type=["csv"])

if uploaded_file is not None:
    data = pd.read_csv(uploaded_file)

    st.subheader("Dataset Preview")
    st.write(data.head())

    # -------------------------------
    # Visualizations
    # -------------------------------
    st.subheader("📊 Visualizations")

    # Target count
    fig1, ax1 = plt.subplots()
    sns.countplot(x='target', data=data, ax=ax1)
    st.pyplot(fig1)

    # Age distribution
    fig2, ax2 = plt.subplots()
    sns.histplot(data['age'], bins=20, kde=True, ax=ax2)
    st.pyplot(fig2)

    # Cholesterol vs Age
    fig3, ax3 = plt.subplots()
    sns.scatterplot(x='age', y='chol', hue='target', data=data, ax=ax3)
    st.pyplot(fig3)

    # -------------------------------
    # Model Training
    # -------------------------------
    st.subheader("🤖 Model Training")

    X = data.drop('target', axis=1)
    y = data['target']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    lr = LogisticRegression(max_iter=1000)
    dt = DecisionTreeClassifier()
    rf = RandomForestClassifier()

    lr.fit(X_train, y_train)
    dt.fit(X_train, y_train)
    rf.fit(X_train, y_train)

    # Predictions
    pred_lr = lr.predict(X_test)
    pred_dt = dt.predict(X_test)
    pred_rf = rf.predict(X_test)

    acc_lr = accuracy_score(y_test, pred_lr)
    acc_dt = accuracy_score(y_test, pred_dt)
    acc_rf = accuracy_score(y_test, pred_rf)

    st.write("### Model Accuracy")
    st.write(f"Logistic Regression: {acc_lr:.2f}")
    st.write(f"Decision Tree: {acc_dt:.2f}")
    st.write(f"Random Forest: {acc_rf:.2f}")

    # -------------------------------
    # Confusion Matrix
    # -------------------------------
    st.subheader("📌 Confusion Matrix (Random Forest)")

    cm = confusion_matrix(y_test, pred_rf)
    fig4, ax4 = plt.subplots()
    sns.heatmap(cm, annot=True, fmt='d', ax=ax4)
    st.pyplot(fig4)

    # -------------------------------
    # Save Model
    # -------------------------------
    st.subheader("💾 Save Model")

    if st.button("Save Random Forest Model"):
        pickle.dump(rf, open("heart_model.pkl", "wb"))
        st.success("Model saved as heart_model.pkl")

# -------------------------------
# Prediction Section
# -------------------------------
st.subheader("🔮 Predict Heart Disease")

age = st.slider("Age", 20, 80)
sex = st.selectbox("Sex", ["Male", "Female"])
cp = st.slider("Chest Pain Type (0-3)", 0, 3)
trestbps = st.slider("Resting Blood Pressure", 80, 200)
chol = st.slider("Cholesterol", 100, 400)
fbs = st.selectbox("Fasting Blood Sugar > 120", [0, 1])
thalach = st.slider("Max Heart Rate", 70, 210)
exang = st.selectbox("Exercise Induced Angina", [0, 1])

if st.button("Predict"):
    try:
        model = pickle.load(open("heart_model.pkl", "rb"))

        sex_val = 1 if sex == "Male" else 0

        input_data = np.array([[age, sex_val, cp, trestbps, chol, fbs, thalach, exang]])

        prediction = model.predict(input_data)

        if prediction[0] == 1:
            st.error("⚠️ High Risk of Heart Disease")
        else:
            st.success("✅ Low Risk of Heart Disease")

    except:
        st.error("Please train & save the model first!")