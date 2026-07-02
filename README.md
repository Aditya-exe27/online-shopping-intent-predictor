# 🛒 Online Shopping Intention Predictor

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://online-shopping-intent-predictor-ndzvcn8hhduxxbwwkwwmmq.streamlit.app/)

## 🌐 Live Demo

https://online-shopping-intent-predictor-ndzvcn8hhduxxbwwkwwmmq.streamlit.app/

---

## 📌 Project Overview

Online retailers receive thousands of visitors every day, but only a small percentage actually make a purchase.

This project uses Machine Learning to predict whether a website visitor is likely to complete a purchase based on their browsing behavior.

The application provides:

- Individual customer prediction
- Batch prediction using CSV uploads
- Purchase probability estimation
- Interactive web interface using Streamlit

---

## 🚀 Features

✅ Real-time purchase prediction

✅ Batch prediction through CSV upload

✅ Probability score for each prediction

✅ User-friendly Streamlit interface

✅ Deployed online and accessible from any device

✅ Supports both desktop and mobile browsers

---

## 🧠 Machine Learning Model

Model Used:

- XGBoost Classifier

Problem Type:

- Binary Classification

Target Variable:

- Revenue
  - 1 = Purchase
  - 0 = No Purchase

Model Performance:

- Accuracy: **88.2%**
- Buyer Recall: **78%**
- Buyer Precision: **59%**

---

## 📊 Input Features

The model uses visitor browsing behavior such as:

- Administrative Pages
- Administrative Duration
- Informational Pages
- Informational Duration
- Product Related Pages
- Product Related Duration
- Bounce Rate
- Exit Rate
- Page Value
- Special Day
- Operating System
- Browser
- Region
- Traffic Type
- Visitor Type
- Month
- Weekend

---

## 🖥️ Application Workflow

### Manual Prediction

1. Enter visitor details
2. Click Predict
3. View purchase probability and prediction

### Batch Prediction

1. Upload CSV file
2. Model processes all records
3. Download prediction results

---

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-Learn
- XGBoost
- Joblib
- Streamlit
- Plotly

---

## 📂 Project Structure

```text
online-shopping-intent-predictor/
│
├── app3.py
├── shopping_model.pkl
├── requirements.txt
├── README.md
└── sample_dataset.csv
```

---

## ⚙️ Installation

Clone the repository:

```bash
git clone https://github.com/Aditya-exe27/online-shopping-intent-predictor.git
```

Move into the project folder:

```bash
cd online-shopping-intent-predictor
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app3.py
```

---

## 🎯 Future Improvements

- Customer segmentation
- Model explainability (SHAP)
- Advanced analytics dashboard
- Real-time prediction API
- Deep Learning based models

---

## 👨‍💻 Author

Aditya Srivastava

B.Tech CSE (AI/ML Enthusiast)

GitHub:
https://github.com/Aditya-exe27

---

## ⭐ Support

If you found this project useful, consider giving the repository a star.