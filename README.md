📘 README — PCOS Screening Assistant

PCOS Risk analysis and early detection for Clinical Decision Support using Personalized Integrated AI.
B.Tech 7th Semester Major Project

🔍 1. Project Overview

Polycystic Ovary Syndrome (PCOS) is one of the most prevalent endocrine disorders affecting women of reproductive age. Early detection is crucial for effective management, yet clinical diagnosis can be difficult due to diverse symptoms and overlapping indicators.

This project presents a PCOS Screening Assistant, a web-based machine learning tool that:

Predicts the risk of PCOS using a GA-optimized 7-feature model

Provides transparent explainability using SHAP and LIME

Offers a clean, pastel-red themed Streamlit interface

Provides clinically-aligned insights for educational and research use

This system is not a medical diagnostic tool; it serves as an academic demonstration of applied AI in healthcare.

🩺 2. What is PCOS?

Polycystic Ovary Syndrome (PCOS) is a hormonal disorder characterized by:

Irregular menstrual cycles

Weight fluctuations

Excess androgen levels

Polycystic ovaries on ultrasound

Untreated PCOS can lead to infertility, insulin resistance, metabolic syndrome, cardiovascular issues, and emotional challenges.

Machine learning can support early screening by learning patterns from clinical data.

🧠 3. Machine Learning Pipeline
Dataset

Source: PCOS Dataset (CSV – numeric-preprocessed)
Final target label: PCOS_bin (0 = No PCOS, 1 = PCOS)

Feature Selection

A Genetic Algorithm (GA) identified the 7 most predictive features:

Height

BMI

Weight_Gain_bin

Facial_Hair_Growth_bin

Skin_Darkening_bin

Fast_Food_Consumption_bin

Cycle_Regularity_bin

Model Training

Random Forest Classifier (300 trees)

StandardScaler applied to selected features

Train/Test split: 80/20

Performance Metrics
Metric	Value
Accuracy	~0.80
ROC–AUC	~0.82
Precision, Recall, F1	Balanced
Explainability

The system integrates:

SHAP

Shows global + local contribution of each feature

Visualized using bar plots inside Streamlit

LIME

Explains individual predictions

Highlights feature importance for a selected patient input

🌐 4. Streamlit Web Application Structure
Pages

Home

Professional intro to PCOS

Explanation of system purpose

Pastel red UI with ovary image

PCOS Predictor

User inputs selected clinical features

Auto-calculated BMI

ML inference + risk classification

Explainability

SHAP visualization

LIME report

About

Project summary

Model description

Intended academic purpose

📦 5. Installation & Setup
Step 1 — Clone or download project
git clone <your-repo-url>
cd <project-folder>

Step 2 — Create a virtual environment
python -m venv pcos_env

Step 3 — Activate

PowerShell:

.\pcos_env\Scripts\Activate.ps1


CMD:

pcos_env\Scripts\activate.bat


VS Code Terminal usually auto-activates.

Step 4 — Install required packages
pip install -r requirements.txt


Typical dependencies include:

streamlit
numpy
pandas
scikit-learn
shap
lime
matplotlib
Pillow
joblib

🚀 6. Running the Application

Run Streamlit:

streamlit run app.py


The browser will automatically open at:

http://localhost:8501

📁 7. Project Structure
│── app.py                     # Streamlit app
│── pcos_model.pkl            # Trained Random Forest model
│── scaler.pkl                # StandardScaler fitted on 7 features
│── ovary.png                 # UI illustration (optional)
│── PCOS_Dataset.csv          # Dataset
│── README.md                 # Project documentation
│── requirements.txt          # Dependencies
└── pcos_env/                 # Virtual environment

🛡️ 8. Ethical Considerations & Disclaimer

This system is not a diagnostic tool.

It must not replace medical evaluation.

Predictions are probabilistic and dependent on dataset quality.

The goal is academic learning, not clinical decision-making.

📚 9. Academic Contribution

This project demonstrates:

ML feature engineering using Genetic Algorithms

Deployment of an explainable AI tool

Healthcare-focused human-AI interaction design

Explainability techniques for transparent decision systems

Web deployment of ML workflows

Suitable for:

AI & Healthcare coursework

Research demonstrations

🏆 10. Authors & Acknowledgments

Students:
Vaishnavi Peri
G Santosh Kumar
C Akshatha Shivani
Kruthika


Guide / Faculty:
Dr. T.P. Pushpavathi

Thanks to open-source contributors of SHAP, LIME, scikit-learn, and Streamlit.