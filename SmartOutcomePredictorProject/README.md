# 🎓 Smart Outcome Predictor

## 📌 Project Overview
The **Smart Outcome Predictor** is an ensemble-based machine learning project designed for an EdTech platform. It predicts whether a student will complete an online course and estimates the student's final performance score. The project compares multiple learning methods to understand how combining models can improve prediction quality and reliability.

## 🎯 Objectives
- Predict course completion using **Classification** (`completion_status`).
- Predict student performance using **Regression** (`final_score`).
- Apply Bagging, Boosting, Voting and Stacking ensemble techniques.
- Compare models using suitable evaluation metrics.

## 📂 Project Files
1. `Smart_Outcome_Predictor.ipynb` – complete notebook with theory, preprocessing, model training, evaluation, graphs and interpretations.
2. `Smart_Outcome_Predictor_Dataset.csv` – converted dataset used by the notebook.
3. `Smart_Outcome_Predictor_Original.xlsx` – original Excel dataset supplied with the assignment.
4. `app.py` – Streamlit application for interactive predictions.
5. `Smart_Outcome_Predictor_Original.xlsx` – original Excel dataset supplied with the assignment.
6. `README.md` – project documentation.

## 📊 Dataset Information
The dataset contains **5,200 student records and 19 columns**. It includes demographic information, course details, engagement indicators and assessment performance.

**Main target variables:**
- `completion_status`: 0 = Not Completed, 1 = Completed.
- `final_score`: final student score from 0 to 100.

The `student_id` column is removed from model features because it is an identifier. The other target is excluded from each task's predictors to avoid target leakage.

## 🧠 Techniques Used
- **Bagging:** Bagging Classifier and Bagging Regressor.
- **Boosting:** AdaBoost Classifier and Regressor; XGBoost models when the optional package is installed.
- **Voting:** Hard Voting and Soft Voting Classifiers.
- **Stacking:** Stacking Classifier and Stacking Regressor.
- **Preprocessing:** Missing-value imputation, scaling of numerical features and one-hot encoding of categorical features.

## 📈 Evaluation Metrics
**Classification:** Accuracy, Precision, Recall, F1-Score and ROC-AUC.

**Regression:** Mean Absolute Error (MAE), Root Mean Squared Error (RMSE) and R² Score.

The notebook generates comparison tables, metric charts and ROC curves. Actual model results are calculated when the notebook is run.

## ▶️ How to Run

### Run the Jupyter Notebook
1. Keep the notebook and CSV file in the same folder.
2. Open `Smart_Outcome_Predictor.ipynb` in Jupyter Notebook, JupyterLab or Google Colab.
3. Run the notebook cells from top to bottom.

### Run the Streamlit App
1. Open a terminal in the project folder.
2. Install the required packages: `pip install streamlit pandas numpy scikit-learn`.
3. Start the app using: `streamlit run app.py`.
4. Keep `app.py` and `Smart_Outcome_Predictor_Dataset.csv` in the same folder.

Optional: install XGBoost with `pip install xgboost` to run the XGBoost section in the notebook.

Required notebook packages include `pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`, `openpyxl`, and `nbformat`.

## 💡 Conclusion
Ensemble learning combines multiple models to improve prediction quality. Bagging can reduce model variance, Boosting learns sequentially from previous errors, Voting combines classifier decisions, and Stacking learns how to combine base-model predictions. These predictions can help an EdTech platform identify students who may benefit from additional academic support.

---
**Project:** Smart Outcome Predictor  
**Area:** Supervised Machine Learning – Ensemble Learning
