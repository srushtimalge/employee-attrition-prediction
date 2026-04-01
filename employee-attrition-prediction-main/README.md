# 🧑‍💼 Employee Attrition Prediction (EAP)

An end-to-end **Machine Learning application** that predicts whether an employee is likely to leave an organization (attrition) based on demographic, job-related, and performance factors. This project combines **data science, machine learning, and web development** to deliver actionable HR insights through an elegant interactive dashboard.

## Key Components

This project integrates:

- **Data Preprocessing & Model Training** – handled in [`training.py`](models/training.py)  
- **Flask Web Application** – backend logic in [`app1.py`](app1.py)  
- **Interactive Dashboard & What-If Analysis** – built with HTML templates (`index.html`, `result.html`, `whatif.html`) and Plotly visualizations  
- **Automated Reports** – downloadable PDF reports generated using `report_template.html`  

---

## 📌 Key Features

- **Attrition Prediction**: Forecasts if an employee is at risk of leaving.  
- **Interactive Web App**: Flask-based interface with dynamic forms and dashboards.  
- **What-If Analysis**: Test different scenarios to understand factors influencing attrition.  
- **Visualized Insights**: Probability charts and narratives to support decisions.  
- **Automated Reports**: Exportable reports summarizing predictions, employee features, and recommendations.  
- **Reusable Artifacts**: Encoders, scalers, and trained model saved for deployment.

---

## 📂 Project Structure

```
EAP/
│
├── data/
│   └── Cleaned_Employee_Attrition.csv      # Dataset
│
├── models/
│   ├── training.py                         # Model training script
│   ├── all_feature_names.json              # Feature metadata
│   ├── categorical_columns.json            # Categorical features
│   └── numerical_columns.json              # Numerical features
│
├── static/                                 # Static files (CSS/JS if any)
│
├── templates/                              # HTML templates for Flask
│   ├── index.html                          # Input form
│   ├── result.html                         # Results dashboard
│   ├── whatif.html                         # Scenario testing
│   └── report_template.html                # Prediction report
│
├── app1.py                                 # Main Flask application
│
├── encoder.pkl                             # Encoder for categorical data
├── final_model.pkl                         # Final ML model
├── label_encoders.pkl                      # Label encoders
├── model.pkl                               # Legacy model (backup)
└── scaler.pkl                              # Feature scaler
```

---

## ⚙️ Tech Stack

- **Language**: Python 3.x  
- **Frameworks & Libraries**:  
  - Flask (web app)  
  - Pandas, NumPy (data processing)  
  - Scikit-learn (ML model training & preprocessing)  
  - Matplotlib / Chart.js (visualizations)  
- **Frontend**: HTML5, CSS3, Jinja2 templates  
- **Modeling**: Logistic Regression (extensible to advanced algorithms)  

---

## 📊 Dataset

- **File**: `Cleaned_Employee_Attrition.csv`  
- **Content**: Employee demographics, job roles, performance, salary, work-life balance, distance from home, overtime, and more.  
- **Target**: `Attrition` (Yes/No)  

This dataset has been preprocessed to ensure consistency and usability for predictive modeling.

---

## 🚀 Getting Started

### 1️⃣ Clone the Repository
```bash
git clone https://github.com/your-username/EAP.git
cd EAP
```

### 2️⃣ Create a Virtual Environment
```bash
python -m venv venv
source venv/bin/activate      # Linux/Mac
venv\Scriptsctivate         # Windows
```

### 3️⃣ Install Dependencies
```bash
pip install -r requirements.txt
```

### 4️⃣ Run the Application
```bash
python app1.py
```

Open your browser and navigate to **http://127.0.0.1:5000/**  

---

## 💻 Usage

1. Launch the app and fill in employee details on the **input form**.  
2. View prediction results in the **dashboard** (probability, charts, and narrative).  
3. Experiment with **what-if scenarios** by adjusting input factors.  
4. Generate a **comprehensive report** with insights and recommendations.  

### author= malge srushti



---

✨ This project demonstrates how **data-driven insights** can help organizations predict employee attrition, strengthen HR strategies, and improve retention outcomes.
