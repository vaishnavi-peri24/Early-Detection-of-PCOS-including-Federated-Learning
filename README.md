# PCOS Risk Analysis and Early Detection using Personalized Integrated AI

## 🌟 Overview

This project implements a comprehensive **Clinical Decision Support System (CDSS)** for Polycystic Ovary Syndrome (PCOS) risk prediction. Leveraging advanced machine learning techniques, explainable AI, and federated learning, the system provides transparent, interpretable, and data-driven risk assessments to assist clinicians in early diagnosis and intervention.

![PCOS Awareness](ovary.png)

## 🎯 Objectives

- **Objective 1**: Collect and preprocess clinical and lifestyle datasets for PCOS risk prediction
- **Objective 2**: Implement feature selection using Genetic Algorithms (GA) for optimal model performance
- **Objective 3**: Train and evaluate multiple machine learning models for PCOS classification
- **Objective 4**: Implement explainability using SHAP and LIME for model interpretability
- **Objective 5**: Deploy an integrated CDSS for real-time predictive insights

## 🛠️ Tools and Technologies

### Core Technologies
- **Programming Language**: Python 3.10+
- **Web Framework**: Streamlit (for interactive web application)
- **Machine Learning**: Scikit-learn
- **Data Processing**: Pandas, NumPy
- **Visualization**: Matplotlib, Seaborn
- **Model Persistence**: Joblib

### Advanced AI Libraries
- **Explainable AI**:
  - SHAP (SHapley Additive exPlanations) - For global feature importance
  - LIME (Local Interpretable Model-agnostic Explanations) - For local explanations
- **Federated Learning**: Custom implementation for privacy-preserving distributed training
- **Feature Selection**: Genetic Algorithms (GA) for optimal feature subset selection

### Development Environment
- **IDE**: Visual Studio Code
- **Version Control**: Git
- **Virtual Environment**: Python venv (pcos_env)
- **Jupyter Notebooks**: For exploratory data analysis and model development

### Deployment
- **Local Deployment**: Streamlit run command
- **Potential Cloud**: AWS, GCP, or Azure for production deployment

## 📊 Dataset

- **Source**: PCOS clinical dataset (without infertility factors)
- **Features**: Age, menstrual cycle regularity, weight gain, hair growth, skin darkening, fast food consumption
- **Target**: PCOS diagnosis (binary classification)
- **Size**: 541 samples
- **Preprocessing**: Standardization using StandardScaler

## 🔬 Methodologies Used

### 1. Data Preprocessing
- **Missing Value Handling**: Identification and removal of irrelevant columns
- **Feature Engineering**: Column renaming and mapping for clarity
- **Data Splitting**: 80/20 train-test split with stratification
- **Scaling**: StandardScaler for feature normalization

### 2. Feature Selection
- **Genetic Algorithm (GA)**: Evolutionary optimization for selecting optimal feature subsets
- **Selected Features** (6 out of original ~40):
  - Age (yrs)
  - Cycle(R/I) - Regular/Irregular
  - Weight gain(Y/N)
  - Hair growth(Y/N)
  - Skin darkening (Y/N)
  - Fast food (Y/N)

### 3. Model Training Approaches

#### Centralized Learning
- **Models Evaluated**:
  - Logistic Regression (Best performing)
  - Random Forest
  - Gradient Boosting
  - Support Vector Machine (SVM)
  - K-Nearest Neighbors (KNN)
  - Decision Tree
  - Gaussian Naive Bayes

- **Evaluation Metrics**:
  - ROC-AUC Score
  - Accuracy, Precision, Recall, F1-Score
  - Confusion Matrix

- **Best Model**: Logistic Regression with ROC-AUC = 0.8849

#### Federated Learning
- **Architecture**: 5 clients with partitioned data
- **Local Training**: Each client trains local Logistic Regression model
- **Aggregation**: Federated averaging of model weights
- **Performance**: ROC-AUC = 0.8834 (comparable to centralized)

### 4. Explainability Techniques

#### SHAP (Global Explanations)
- **Purpose**: Understand overall model behavior and feature importance
- **Method**: SHAP values calculation using LinearExplainer
- **Visualization**: Bar plots showing feature contributions

#### LIME (Local Explanations)
- **Purpose**: Explain individual predictions
- **Method**: Local surrogate models around specific instances
- **Visualization**: Feature contribution tables for patient-specific explanations

### 5. Model Interpretability Comparison

| Aspect          | SHAP                          | LIME                          |
|-----------------|-------------------------------|-------------------------------|
| Scope          | Global                       | Local                        |
| Explains       | Overall model behavior       | Single prediction            |
| Based on       | Game theory                  | Local approximation          |
| Output         | Feature importance           | Patient-specific reasoning   |
| Best for       | Understanding model trends   | Clinical interpretability    |

## 🚀 Application Features

### About PCOS Page
- Comprehensive information about PCOS
- Clinical characteristics and prevalence
- Importance of early detection

### PCOS Prediction Page
- Interactive input form for patient features
- Real-time risk probability calculation
- Clear risk categorization (High/Low)

### Explainability Page
- **Global Feature Importance**: SHAP bar plot
- **Local Explanation**: LIME table for specific predictions

## 📈 Performance Metrics

### Centralized Model (Logistic Regression)
- **ROC-AUC**: 0.8849
- **Accuracy**: 85.32%
- **Precision**: 83.33%
- **Recall**: 69.44%
- **F1-Score**: 75.76%

### Federated Learning Model
- **ROC-AUC**: 0.8834
- **Performance**: Nearly equivalent to centralized learning

## 🎨 UI/UX Design

### Color Scheme
- **Primary**: Soft pink gradients (#fff1f5 to #ffe5ec)
- **Accent**: Deep pink (#9d0208)
- **Sidebar**: Light pink (#ffd6e0)
- **Buttons**: Interactive pink (#ff8fab to #ff5d8f)

### Responsive Design
- Mobile-friendly interface
- Intuitive navigation sidebar
- Clean, medical-professional aesthetic

## 📸 Application Screenshots

### Home/About Page
![About PCOS Page](Images/About.png)

### Prediction Interface
![Prediction Page](Images/Model.png)

### Global and Local Explainability (SHAP and LIME)
![Explainability Page](Images/Explainability.png)




## 🏃‍♂️ How to Run

### Prerequisites
```bash
Python 3.10+
Virtual environment (recommended)
```

### Installation
1. Clone the repository
2. Create virtual environment:
   ```bash
   python -m venv pcos_env
   pcos_env\Scripts\activate  # Windows
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

### Running the Application
```bash
streamlit run app.py
```

### Accessing the App
- Open browser to `http://localhost:8501`
- Navigate through the sidebar menu

## 📁 Project Structure
```
PCOS-7th Sem/
├── Datasets/
│   ├── app.py                          # Main Streamlit application
│   ├── Final_Project.ipynb             # Complete analysis notebook
│   ├── PCOS_data_without_infertility.csv  # Dataset
│   ├── requirements.txt                # Python dependencies
│   ├── pcos_model.pkl                  # Trained model
│   ├── scaler.pkl                      # Feature scaler
│   ├── ovary.png                       # PCOS awareness image
│   └── pcos_env/                       # Virtual environment
```

## 🔍 Key Insights

1. **Feature Importance**: Age and menstrual cycle regularity are the most influential predictors
2. **Model Performance**: Logistic Regression provides excellent balance of interpretability and accuracy
3. **Privacy Preservation**: Federated learning maintains performance while protecting patient data
4. **Clinical Utility**: Explainable AI builds trust and supports clinical decision-making
5. **Early Detection**: System enables timely interventions to prevent complications

## 🤝 Contributing

Contributions are welcome! Please feel free to submit pull requests or open issues for improvements.

## 📄 License

This project is for educational and research purposes. Please cite appropriately if used in academic work.

## 📞 Contact 

For questions or collaborations, please reach out through the project repository.

---

*Developed as part of 7th Semester Project - Empowering Healthcare with AI*</content>
<parameter name="filePath">c:\PROJECTS\PCOS-7th Sem\Datasets\README.md