import streamlit as st
import joblib
import re


# Page settings
st.set_page_config(
    page_title="Fake Job Detector",
    page_icon="🔍",
    layout="centered"
)


# Load model
model = joblib.load("Fake_Job_Detection/model.pkl")
vectorizer = joblib.load("Fake_Job_Detection/vectorizer.pkl")


# Header
st.title("🔍 Fake Job Posting Detection System")

st.write(
    "An AI-powered system that detects whether an online job posting is "
    "Real or Fake using NLP and Machine Learning."
)


st.divider()


# Sidebar
with st.sidebar:
    st.header("About Project")
    st.write(
        """
        This system uses:
        
        📝 NLP  
        🔢 TF-IDF Vectorization  
        🤖 Logistic Regression  
        
        to identify suspicious job postings.
        """
    )


# Input
job_text = st.text_area(
    "Paste Job Description Here",
    height=250,
    placeholder="Enter job description..."
)


# Button
if st.button("🚀 Analyze Job"):

    if job_text.strip():

        # Cleaning
        text = job_text.lower()
        text = re.sub("[^a-zA-Z]", " ", text)


        # Vectorization
        vector = vectorizer.transform([text])


        # Prediction
        result = model.predict(vector)

        probability = model.predict_proba(vector)

        fake = probability[0][1] * 100
        real = probability[0][0] * 100


        st.divider()


        if result[0] == 1:

            st.error("⚠️ Fake Job Posting Detected")

            st.metric(
                "Fake Probability",
                f"{fake:.2f}%"
            )

        else:

            st.success("✅ Genuine Job Posting")

            st.metric(
                "Real Probability",
                f"{real:.2f}%"
            )


    else:
        st.warning("Please enter a job description.")

    
