from pathlib import Path
import pickle
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Student Outcome Classifier",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODEL_PATH = Path(__file__).parent / "naive_model.pkl"

FEATURE_ORDER = [
    "Age",
    "Gender",
    "Ethnicity",
    "ParentalEducation",
    "StudyTimeWeekly",
    "Absences",
    "Tutoring",
    "ParentalSupport",
    "Extracurricular",
    "Sports",
    "Music",
    "Volunteering",
    "GPA",
]


@st.cache_resource
def load_model(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Model file not found at: {path.resolve()}")
    with path.open("rb") as f:
        model = pickle.load(f)
    return model


# --- Header ---
st.title("🎓 Naive Bayes Prediction App")
st.markdown(
    "Enter student attributes below to generate a prediction from `naive_model.pkl`. "
    "Use numeric codes matching your training preprocessing pipeline for categorical fields."
)
st.divider()

# --- Load Model ---
try:
    model = load_model(MODEL_PATH)
except Exception as exc:
    st.error(f"Failed to load `naive_model.pkl`: {exc}")
    st.stop()

# --- Sidebar Info ---
with st.sidebar:
    st.header("Model Details")
    st.write(f"**Estimator:** `{type(model).__name__}`")
    if hasattr(model, "classes_"):
        st.write(f"**Classes:** `{list(model.classes_)}`")
    if hasattr(model, "n_features_in_"):
        st.write(f"**Features Expected:** `{model.n_features_in_}`")
    st.caption(
        "Tip: If your model was trained with specific integer encodings "
        "(e.g., 0/1 flags or ordinal categories), match those exact values."
    )

# --- Input Form Layout ---
with st.form("prediction_form"):
    st.subheader("Student Inputs")
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("**Demographics & Academics**")
        age = st.number_input("Age", min_value=10, max_value=30, value=17, step=1)
        gender = st.number_input(
            "Gender (encoded)", min_value=0, max_value=10, value=0, step=1
        )
        ethnicity = st.number_input(
            "Ethnicity (encoded)", min_value=0, max_value=10, value=0, step=1
        )
        parental_education = st.number_input(
            "ParentalEducation (encoded)", min_value=0, max_value=10, value=2, step=1
        )
        gpa = st.number_input(
            "GPA", min_value=0.0, max_value=4.0, value=3.0, step=0.01, format="%.2f"
        )

    with col2:
        st.markdown("**Study & Attendance**")
        study_time_weekly = st.number_input(
            "StudyTimeWeekly (hours)",
            min_value=0.0,
            max_value=80.0,
            value=10.0,
            step=0.5,
            format="%.2f",
        )
        absences = st.number_input(
            "Absences", min_value=0, max_value=100, value=5, step=1
        )
        tutoring = st.number_input(
            "Tutoring (0/1 or encoded)", min_value=0, max_value=10, value=0, step=1
        )
        parental_support = st.number_input(
            "ParentalSupport (encoded)", min_value=0, max_value=10, value=2, step=1
        )

    with col3:
        st.markdown("**Activities & Involvement**")
        extracurricular = st.number_input(
            "Extracurricular (0/1 or encoded)",
            min_value=0,
            max_value=10,
            value=0,
            step=1,
        )
        sports = st.number_input(
            "Sports (0/1 or encoded)", min_value=0, max_value=10, value=0, step=1
        )
        music = st.number_input(
            "Music (0/1 or encoded)", min_value=0, max_value=10, value=0, step=1
        )
        volunteering = st.number_input(
            "Volunteering (0/1 or encoded)",
            min_value=0,
            max_value=10,
            value=0,
            step=1,
        )

    submitted = st.form_submit_button("Predict", type="primary", use_container_width=True)

# --- Prediction & Results ---
if submitted:
    expected_cols = (
        list(model.feature_names_in_)
        if hasattr(model, "feature_names_in_")
        else FEATURE_ORDER
    )

    raw_values = {
        "Age": float(age),
        "Gender": float(gender),
        "Ethnicity": float(ethnicity),
        "ParentalEducation": float(parental_education),
        "StudyTimeWeekly": float(study_time_weekly),
        "Absences": float(absences),
        "Tutoring": float(tutoring),
        "ParentalSupport": float(parental_support),
        "Extracurricular": float(extracurricular),
        "Sports": float(sports),
        "Music": float(music),
        "Volunteering": float(volunteering),
        "GPA": float(gpa),
    }

    input_df = pd.DataFrame([[raw_values[col] for col in expected_cols]], columns=expected_cols)

    try:
        prediction = model.predict(input_df)[0]
        st.divider()
        st.subheader("Prediction Result")

        res_col1, res_col2 = st.columns([1, 2])
        with res_col1:
            st.metric(label="Predicted Class", value=str(prediction))

        with res_col2:
            if hasattr(model, "predict_proba"):
                probs = model.predict_proba(input_df)[0]
                prob_df = pd.DataFrame(
                    {
                        "Class": [str(c) for c in model.classes_],
                        "Probability": probs,
                    }
                ).sort_values("Probability", ascending=False)
                st.dataframe(
                    prob_df,
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "Probability": st.column_config.ProgressColumn(
                            "Probability",
                            min_value=0.0,
                            max_value=1.0,
                            format="%.4f",
                        )
                    },
                )

        with st.expander("View Submitted Feature Row"):
            st.dataframe(input_df, use_container_width=True, hide_index=True)

    except Exception as exc:
        st.error(f"Prediction error: {exc}")
