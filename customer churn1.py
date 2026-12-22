
import streamlit as st
import pandas as pd
import numpy as np
import nltk
import plotly.express as px

from nltk.sentiment import SentimentIntensityAnalyzer
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# Download sentiment dictionary
nltk.download("vader_lexicon", quiet=True)

# Page configuration
st.set_page_config(
    page_title="AI Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

# Custom styling
st.markdown("""
<style>
.stApp {
    background-color: #0e1117;
    color: white;
}
[data-testid="stMetric"] {
    background-color: #192536;
    padding: 18px;
    border-radius: 12px;
}
h1, h2, h3 {
    color: #38bdf8;
}
</style>
""", unsafe_allow_html=True)

# Initialize session state
if "model" not in st.session_state:
    st.session_state.model = None

if "data" not in st.session_state:
    st.session_state.data = None

# Title
st.title("🤖 AI-Powered Customer Churn Prediction")
st.caption(
    "Behavioral Analytics | Machine Learning | Sentiment Analysis"
)

# Sidebar
st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Module",
    [
        "Home Dashboard",
        "Upload Dataset",
        "Train ML Model",
        "Churn Prediction",
        "Sentiment Analysis"
    ]
)

# Home Dashboard
if page == "Home Dashboard":

    st.header("Customer Analytics Dashboard")

    st.write("""
    This application predicts customer churn using machine
    learning and analyzes customer feedback using NLP.
    """)

    col1, col2, col3 = st.columns(3)

    col1.metric("AI Modules", "2")
    col2.metric("ML Algorithm", "Random Forest")
    col3.metric("NLP Method", "VADER")

    st.subheader("Project Features")

    st.markdown("""
    - 📊 Customer behavioral analytics
    - 🤖 Machine learning churn prediction
    - 💬 Customer feedback sentiment analysis
    - ⚠️ Customer risk identification
    - 📈 Interactive data visualization
    - 💡 Customer retention recommendations
    """)

# Upload Dataset
elif page == "Upload Dataset":

    st.header("Upload Customer Dataset")

    uploaded_file = st.file_uploader(
        "Upload Telco Customer Churn CSV",
        type=["csv"]
    )

    if uploaded_file:

        df = pd.read_csv(uploaded_file)

        st.session_state.data = df

        st.success("Dataset uploaded successfully!")

        st.subheader("Dataset Preview")
        st.dataframe(df.head(20), use_container_width=True)

        col1, col2 = st.columns(2)

        col1.metric("Total Customers", len(df))
        col2.metric("Total Columns", len(df.columns))

        st.subheader("Missing Values")
        st.dataframe(
            df.isnull().sum().reset_index().rename(
                columns={"index": "Column", 0: "Missing Values"}
            )
        )

        st.subheader("Dataset Statistics")
        st.dataframe(df.describe(include="all"))

# Train ML Model
elif page == "Train ML Model":

    st.header("Train Machine Learning Model")

    st.write(
        "Upload the Telco Customer Churn dataset before training."
    )

    if st.session_state.data is not None:

        df = st.session_state.data.copy()

        if "Churn" not in df.columns:
            st.error("Dataset must contain a Churn column.")

        else:

            if "customerID" in df.columns:
                df.drop(columns=["customerID"], inplace=True)

            df["Churn"] = df["Churn"].map(
                {"Yes": 1, "No": 0}
            )

            df = df.dropna(subset=["Churn"])

            if "TotalCharges" in df.columns:
                df["TotalCharges"] = pd.to_numeric(
                    df["TotalCharges"], errors="coerce"
                )

            X = df.drop(columns=["Churn"])
            y = df["Churn"].astype(int)

            if y.nunique() < 2:
                st.error("The dataset must contain both churn classes.")
            else:

                if st.button("Train Random Forest Model"):

                    with st.spinner("Training model..."):

                        numeric_features = X.select_dtypes(
                            include=["number"]
                        ).columns.tolist()

                        categorical_features = X.select_dtypes(
                            include=["object", "category"]
                        ).columns.tolist()

                        numeric_pipeline = Pipeline([
                            ("imputer", SimpleImputer(strategy="median")),
                            ("scaler", StandardScaler())
                        ])

                        categorical_pipeline = Pipeline([
                            ("imputer", SimpleImputer(
                                strategy="most_frequent"
                            )),
                            ("encoder", OneHotEncoder(
                                handle_unknown="ignore"
                            ))
                        ])

                        preprocessor = ColumnTransformer([
                            ("num", numeric_pipeline, numeric_features),
                            ("cat", categorical_pipeline,
                             categorical_features)
                        ])

                        model = Pipeline([
                            ("preprocessor", preprocessor),
                            ("classifier", RandomForestClassifier(
                                n_estimators=200,
                                random_state=42,
                                class_weight="balanced"
                            ))
                        ])

                        X_train, X_test, y_train, y_test = (
                            train_test_split(
                                X, y,
                                test_size=0.2,
                                random_state=42,
                                stratify=y
                            )
                        )

                        model.fit(X_train, y_train)

                        predictions = model.predict(X_test)

                        accuracy = accuracy_score(
                            y_test, predictions
                        )

                        st.session_state.model = model
                        st.session_state.columns = X.columns.tolist()

                    st.success("Model trained successfully!")

                    st.metric(
                        "Model Accuracy",
                        f"{accuracy * 100:.2f}%"
                    )

                    st.subheader("Classification Report")

                    report = classification_report(
                        y_test,
                        predictions,
                        output_dict=True,
                        zero_division=0
                    )

                    st.dataframe(pd.DataFrame(report).transpose())

    else:
        st.warning("Please upload a dataset first.")

# Churn Prediction
elif page == "Churn Prediction":

    st.header("Predict Customer Churn")

    model = st.session_state.model

    if model is not None:

        st.write("Enter customer information below.")

        defaults = {
            "gender": "Male",
            "SeniorCitizen": 0,
            "Partner": "Yes",
            "Dependents": "No",
            "tenure": 12,
            "PhoneService": "Yes",
            "MultipleLines": "No",
            "InternetService": "Fiber optic",
            "OnlineSecurity": "No",
            "OnlineBackup": "No",
            "DeviceProtection": "No",
            "TechSupport": "No",
            "StreamingTV": "No",
            "StreamingMovies": "No",
            "Contract": "Month-to-month",
            "PaperlessBilling": "Yes",
            "PaymentMethod": "Electronic check",
            "MonthlyCharges": 70.0,
            "TotalCharges": 840.0
        }

        customer = {}

        cols = st.columns(2)

        for i, column in enumerate(st.session_state.columns):

            with cols[i % 2]:

                default = defaults.get(column)

                if column == "tenure":
                    customer[column] = st.slider(
                        "Tenure (Months)", 0, 72, 12
                    )

                elif column == "MonthlyCharges":
                    customer[column] = st.number_input(
                        "Monthly Charges",
                        min_value=0.0,
                        value=70.0
                    )

                elif column == "TotalCharges":
                    customer[column] = st.number_input(
                        "Total Charges",
                        min_value=0.0,
                        value=840.0
                    )

                elif column == "SeniorCitizen":
                    customer[column] = st.selectbox(
                        "Senior Citizen", [0, 1]
                    )

                elif column == "gender":
                    customer[column] = st.selectbox(
                        "Gender", ["Male", "Female"]
                    )

                elif column in defaults:
                    if column in [
                        "Contract",
                        "InternetService",
                        "PaymentMethod",
                        "MultipleLines"
                    ]:
                        options = {
                            "Contract": [
                                "Month-to-month", "One year", "Two year"
                            ],
                            "InternetService": [
                                "DSL", "Fiber optic", "No"
                            ],
                            "PaymentMethod": [
                                "Electronic check",
                                "Mailed check",
                                "Bank transfer (automatic)",
                                "Credit card (automatic)"
                            ],
                            "MultipleLines": ["Yes", "No", "No phone service"]
                        }

                        customer[column] = st.selectbox(
                            column, options[column]
                        )
                    else:
                        customer[column] = st.selectbox(
                            column, ["Yes", "No"]
                        )

                else:
                    st.warning(
                        f"Unsupported field: {column}. "
                        "Add its input control before predicting."
                    )

        if st.button("Predict Customer Churn"):

            input_df = pd.DataFrame(
                [customer],
                columns=st.session_state.columns
            )

            probability = model.predict_proba(
                input_df
            )[0][1]

            st.subheader("Prediction Result")

            st.metric(
                "Churn Probability",
                f"{probability * 100:.2f}%"
            )

            if probability >= 0.5:
                st.error("⚠️ High Risk: Customer may leave.")
                st.write(
                    "Recommendation: Offer personalized discounts "
                    "and improve customer support."
                )
            else:
                st.success("✅ Low Risk: Customer likely to stay.")
                st.write(
                    "Recommendation: Continue customer engagement."
                )

    else:
        st.warning("Please train the ML model first.")

# Sentiment Analysis
elif page == "Sentiment Analysis":

    st.header("Customer Feedback Sentiment Analysis")

    feedback = st.text_area(
        "Enter customer review or feedback",
        placeholder="Example: The service is very good..."
    )

    if st.button("Analyze Feedback"):

        if feedback.strip():

            analyzer = SentimentIntensityAnalyzer()

            scores = analyzer.polarity_scores(feedback)

            compound = scores["compound"]

            if compound >= 0.05:
                sentiment = "Positive 😊"
            elif compound <= -0.05:
                sentiment = "Negative 😞"
            else:
                sentiment = "Neutral 😐"

            st.subheader("Sentiment Results")

            col1, col2 = st.columns(2)

            col1.metric("Sentiment", sentiment)
            col2.metric("Compound Score", round(compound, 3))

            st.write("Detailed Sentiment Scores")

            st.json(scores)

            if compound <= -0.05:
                st.warning(
                    "Customer dissatisfaction detected. "
                    "Contact the customer and address their issue."
                )
            else:
                st.success(
                    "Feedback analyzed successfully."
                )

        else:
            st.warning("Please enter customer feedback.")

# Footer
st.divider()

st.caption(
    "AI-Powered Customer Churn Prediction | "
    "Python • Machine Learning • NLP • Streamlit"
)
