import streamlit as st
import pandas as pd
import pickle
import time

# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(
    page_title="Student Package Predictor",
    page_icon="🎓",
    layout="wide"
)

# -----------------------------
# Load Model
# -----------------------------
import joblib
pipe = joblib.load("placement_model.pkl")

# -----------------------------
# Custom CSS
# -----------------------------
st.markdown("""
<style>

.main{
    background-color:#f5f7fa;
}

.title{
    text-align:center;
    color:#1565C0;
    font-size:40px;
    font-weight:bold;
}

.subtitle{
    text-align:center;
    color:gray;
    font-size:18px;
}

.prediction{
    background-color:#E3F2FD;
    padding:25px;
    border-radius:15px;
    text-align:center;
    font-size:28px;
    color:#0D47A1;
    font-weight:bold;
}

</style>
""", unsafe_allow_html=True)

# -----------------------------
# Title
# -----------------------------
st.markdown("<div class='title'>🎓 Student Placement Package Predictor</div>", unsafe_allow_html=True)

st.markdown("<div class='subtitle'>Predict the expected placement package using Machine Learning</div>", unsafe_allow_html=True)

st.write("")

# -----------------------------
# Sidebar
# -----------------------------
st.sidebar.header("📋 Student Details")

cgpa = st.sidebar.slider("CGPA",0.0,10.0,7.5,0.1)

hsc = st.sidebar.slider("HSC Marks",40.0,100.0,80.0)

cet = st.sidebar.slider("CET Score",0.0,100.0,85.0)

branch = st.sidebar.selectbox(
    "Branch",
    ["CSE","IT","MECH","CE","EEE"]
)

internships = st.sidebar.number_input(
    "Internships",
    0,10,1
)

certifications = st.sidebar.number_input(
    "Certifications",
    0,20,2
)

aptitude = st.sidebar.slider(
    "Aptitude Score",
    0.0,100.0,80.0
)

st.write("")

# -----------------------------
# Predict Button
# -----------------------------
if st.button("🚀 Predict Package", use_container_width=True):

    input_df = pd.DataFrame(
        [[cgpa,hsc,cet,branch,internships,certifications,aptitude]],
        columns=[
            "CGPA",
            "HSC_Marks",
            "CET_Score",
            "Branch",
            "Internships",
            "Certifications",
            "Aptitude_Score"
        ]
    )

    with st.spinner("Predicting Package..."):
        time.sleep(1)
        prediction = pipe.predict(input_df)

    st.balloons()

    st.markdown(
        f"""
        <div class='prediction'>
        💼 Predicted Package <br><br>
        {prediction[0]:.2f} LPA
        </div>
        """,
        unsafe_allow_html=True
    )

# -----------------------------
# Footer
# -----------------------------
st.write("")
st.divider()

st.caption("Developed using Python • Streamlit • Scikit-learn")
