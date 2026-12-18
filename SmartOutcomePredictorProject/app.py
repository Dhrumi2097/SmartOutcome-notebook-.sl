import streamlit as st
import pandas as pd
import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

st.set_page_config(page_title="Smart Outcome Predictor", page_icon="🎓", layout="wide")

st.title("🎓 Smart Outcome Predictor")
st.write(
    "Predict whether a student may complete an online course and estimate "
    "their final score using machine learning."
)

DATA_FILE = "Smart_Outcome_Predictor_Dataset.csv"

@st.cache_data
def load_data():
    data = pd.read_csv(DATA_FILE)
    if "course_start_date" in data.columns:
        data["course_start_date"] = pd.to_datetime(
            data["course_start_date"], errors="coerce"
        )
        data["start_month"] = data["course_start_date"].dt.month
        data["start_year"] = data["course_start_date"].dt.year
        data = data.drop(columns=["course_start_date"])
    return data.drop(columns=["student_id"], errors="ignore")

@st.cache_resource
def train_models():
    data = load_data()
    cls_features = data.drop(columns=["completion_status", "final_score"])
    reg_features = data.drop(columns=["completion_status", "final_score"])

    def build_pipeline(features, model):
        numeric = features.select_dtypes(include=["number"]).columns.tolist()
        categorical = features.select_dtypes(exclude=["number"]).columns.tolist()

        numeric_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ])
        categorical_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ])
        prep = ColumnTransformer([
            ("numeric", numeric_pipe, numeric),
            ("categorical", categorical_pipe, categorical)
        ])
        return Pipeline([("prep", prep), ("model", model)])

    X_cls = cls_features.copy()
    y_cls = data["completion_status"].astype(int)
    X_reg = reg_features.copy()
    y_reg = data["final_score"].astype(float)

    classifier = build_pipeline(
        X_cls, RandomForestClassifier(
            n_estimators=150, random_state=42, class_weight="balanced"
        )
    )
    regressor = build_pipeline(
        X_reg, RandomForestRegressor(n_estimators=150, random_state=42)
    )
    classifier.fit(X_cls, y_cls)
    regressor.fit(X_reg, y_reg)
    return classifier, regressor, X_cls

try:
    data = load_data()
    classifier, regressor, feature_data = train_models()
except Exception as error:
    st.error(f"Could not load the dataset or train the models: {error}")
    st.info(
        "Keep app.py and Smart_Outcome_Predictor_Dataset.csv in the same folder, "
        "then install the packages listed in requirements.txt."
    )
    st.stop()

st.sidebar.header("Choose Prediction")
task = st.sidebar.radio(
    "Prediction type",
    ["Course Completion", "Final Score"]
)

st.subheader("Enter Student Information")
st.caption("Fill in the student's course and engagement details below.")

with st.form("student_details"):
    values = {}
    columns = st.columns(2)

    for index, column in enumerate(feature_data.columns):
        with columns[index % 2]:
            series = feature_data[column]
            if pd.api.types.is_numeric_dtype(series):
                minimum = float(series.min()) if series.notna().any() else 0.0
                maximum = float(series.max()) if series.notna().any() else 100.0
                default = float(series.median()) if series.notna().any() else 0.0
                if minimum == maximum:
                    values[column] = st.number_input(
                        column.replace("_", " ").title(),
                        value=default
                    )
                else:
                    values[column] = st.number_input(
                        column.replace("_", " ").title(),
                        min_value=minimum,
                        max_value=maximum,
                        value=min(max(default, minimum), maximum)
                    )
            else:
                options = sorted(series.dropna().astype(str).unique().tolist())
                if not options:
                    options = ["Unknown"]
                values[column] = st.selectbox(
                    column.replace("_", " ").title(), options
                )

    submitted = st.form_submit_button("Predict", type="primary")

if submitted:
    input_df = pd.DataFrame([values], columns=feature_data.columns)

    if task == "Course Completion":
        prediction = int(classifier.predict(input_df)[0])
        probability = classifier.predict_proba(input_df)[0]
        st.subheader("Prediction Result")
        if prediction == 1:
            st.success("Predicted outcome: Course Completed")
        else:
            st.warning("Predicted outcome: Not Completed")
        st.metric("Estimated completion probability", f"{probability[1] * 100:.1f}%")
        st.caption(
            "This is a model estimate based on the supplied dataset, not a guarantee "
            "of the student's actual outcome."
        )
    else:
        score = float(regressor.predict(input_df)[0])
        score = float(np.clip(score, 0, 100))
        st.subheader("Prediction Result")
        st.metric("Predicted Final Score", f"{score:.1f} / 100")
        st.progress(int(round(score)))
        st.caption(
            "This is an estimated score. Actual performance may differ."
        )

with st.expander("About this project"):
    st.write(
        "This app uses Random Forest models for the two prediction tasks. "
        "The full notebook explores Bagging, Boosting, Voting and Stacking "
        "and compares their evaluation metrics."
    )
    st.write(f"Dataset records: {len(data):,}")
    st.write(f"Input features: {len(feature_data.columns)}")
