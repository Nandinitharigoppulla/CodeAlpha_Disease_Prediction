# ❤️ Heart Disease Prediction System

A Machine Learning-based Heart Disease Prediction System that predicts the likelihood of heart disease using clinical parameters from patients.

The project includes:

- Machine Learning Model Training
- FastAPI Backend
- Streamlit Frontend
- Automated Prediction Pipeline

---

## 📌 Project Overview

Heart disease is one of the leading causes of death worldwide.

This project uses Machine Learning algorithms to analyze patient clinical data and predict whether a person is at risk of heart disease.

The model is trained using the UCI Heart Disease Dataset and deployed through a user-friendly web interface.

---

## 🚀 Features

✅ Heart Disease Risk Prediction

✅ Probability Score

✅ Interactive Streamlit Dashboard

✅ FastAPI REST API

✅ Multiple ML Models Comparison

✅ Automated Data Preprocessing

✅ Missing Value Handling

✅ One-Hot Encoding

✅ Feature Scaling

---

## 📂 Project Structure

```text
Heart-Disease-Prediction/
│
├── data/
│   └── heart_disease_uci.csv
│
├── src/
│   └── train_model.py
│
├── api/
│   └── app.py
│
├── web/
│   └── streamlit_app.py
│
├── models/
│   └── heart_disease_pipeline.pkl
│
├── requirements.txt
├── README.md
└── .gitignore
```

---

## 🛠 Technologies Used

- Python
- Pandas
- NumPy
- Scikit-Learn
- XGBoost
- FastAPI
- Streamlit
- Joblib
- Uvicorn

---

## 📊 Dataset

Dataset Used:

**UCI Heart Disease Dataset**

Features:

| Feature | Description |
|----------|------------|
| age | Age of patient |
| sex | Gender |
| cp | Chest pain type |
| trestbps | Resting blood pressure |
| chol | Cholesterol level |
| fbs | Fasting blood sugar |
| restecg | Resting ECG results |
| thalch | Maximum heart rate |
| exang | Exercise induced angina |
| oldpeak | ST depression |
| slope | Slope of ST segment |
| ca | Number of major vessels |
| thal | Thalassemia type |

Target:

- 0 → No Heart Disease
- 1 → Heart Disease Present

---

## ⚙️ Installation

### Clone Repository

```bash
git clone https://github.com/your-username/Heart-Disease-Prediction.git
cd Heart-Disease-Prediction
```

---

### Create Virtual Environment

```bash
python -m venv env
```

Activate Environment:

Windows:

```bash
env\Scripts\activate
```

Linux / Mac:

```bash
source env/bin/activate
```

---

### Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 🧠 Train the Model

Run:

```bash
python src/train_model.py
```

This will:

- Load dataset
- Preprocess data
- Train multiple models
- Select the best model
- Save trained pipeline

Output:

```text
models/heart_disease_pipeline.pkl
```

---

## 🚀 Run FastAPI Backend

Start API:

```bash
python api/app.py
```

or

```bash
uvicorn api.app:app --reload
```

API Documentation:

```text
http://localhost:8000/docs
```

---

## 🌐 Run Streamlit Frontend

```bash
streamlit run web/streamlit_app.py
```

Application URL:

```text
http://localhost:8501
```

---

## 📈 Machine Learning Workflow

1. Data Collection
2. Data Cleaning
3. Missing Value Handling
4. Feature Engineering
5. Encoding Categorical Variables
6. Feature Scaling
7. Model Training
8. Hyperparameter Tuning
9. Model Evaluation
10. Deployment

---

## 📊 Sample Prediction Output

```text
Prediction: Positive

Probability: 86.4%

Message:
High risk of heart disease
```

---

## 🔮 Future Improvements

- SHAP Explainability
- Docker Deployment
- Cloud Deployment (AWS/Azure)
- User Authentication
- Medical Report Upload
- Real-Time Monitoring

---

## 👩‍💻 Author

Nandini Tharigoppula

GitHub:
https://github.com/Nandinitharigoppulla

---

## 📄 License

This project is created for educational and learning purposes.