import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.set_page_config(page_title="Vitamin Deficiency Predictor", layout="wide")

# ---------------- UI STYLE ----------------
st.markdown("""
<style>

[data-testid="stAppViewContainer"]{
background-color:#112b4e;
}

/* headings */
h1,h2,h3,label,b{
color:#FFD700 !important;
font-weight:bold;
}

/* RADIO QUESTION TEXT */
div[data-testid="stRadio"] > label{
color:#FFD700 !important;
font-weight:bold !important;
font-size:18px !important;
}

/* RADIO OPTIONS (YES / NO) */
div[data-testid="stRadio"] div[role="radiogroup"] p{
color:#FFD700 !important;
font-weight:bold !important;
font-size:18px !important;
}

/* predicted disease */
.big-font{
font-size:42px !important;
font-weight:bold;
color:#ff4b4b;
text-align:center;
}

/* input fields */
input{
background-color:#1e3a65 !important;
color:white !important;
border-radius:8px;
}

/* dropdown */
[data-baseweb="select"]>div{
background-color:#1e3a65 !important;
color:white !important;
border-radius:8px;
}

/* button */
.stButton>button{
background-color:#1f77b4;
color:white;
font-size:18px;
border-radius:8px;
padding:8px 20px;
}

</style>
""",unsafe_allow_html=True)
# ---------------- LOAD FILES ----------------

model = joblib.load("rf_model.pkl")
selected_features = joblib.load("selected_features.pkl")
le = joblib.load("label_encoder.pkl")

df = pd.read_csv("vitamin_deficiency_disease_dataset_20260123.csv")
feature_names = df.columns[:-1]

# ---------------- TITLE ----------------

st.markdown("<h1>🧪 Vitamin Deficiency Disease Prediction</h1>",unsafe_allow_html=True)

st.write("Enter Patient Details Below:")

# ---------------- OPTIONS ----------------

string_options = {
'gender':['Male','Female','Other'],
'diet_type':['Vegetarian','Non-Vegetarian','Vegan'],
'alcohol_consumption':['Yes','No'],
'smoking_status':['Yes','No'],
'exercise_level':['Low','Moderate','High'],
'sun_exposure':['Low','Moderate','High'],
'income_level':['Low','Medium','High'],
'latitude_region':['North','Central','South'],
'symptoms_list':[
'Fatigue','Bone Pain','Night Blindness',
'Bleeding Gums','Muscle Weakness',
'Memory Problems','Pale Skin','Numbness/Tingling'
]
}

input_dict = {}

# ---------------- BASIC INFO ----------------

st.subheader("📝 Basic Information")

c1,c2 = st.columns(2)

input_dict['age'] = c1.number_input("Age",min_value=0.0,step=1.0)
input_dict['gender'] = c2.selectbox("Gender",string_options['gender'])

input_dict['income_level'] = c1.selectbox("Income Level",string_options['income_level'])
input_dict['latitude_region'] = c2.selectbox("Latitude Region",string_options['latitude_region'])

# ---------------- BMI ----------------

st.subheader("⚖️ BMI Information")

bmi_choice = st.radio("Do you know your BMI?",["Yes","No"])

if bmi_choice=="Yes":

    input_dict['bmi'] = st.number_input("Enter Your BMI",min_value=0.0,step=0.1)

else:

    weight = st.number_input("Enter Weight (kg)",min_value=0.0,step=0.1)
    height_cm = st.number_input("Enter Height (cm)",min_value=0.0,step=0.1)

    if height_cm>0:

        height_m = height_cm/100
        bmi = weight/(height_m**2)
        bmi = round(bmi,2)

        input_dict['bmi'] = bmi

        st.success(f"Your Calculated BMI is: {bmi}")

    else:

        input_dict['bmi'] = 0

# ---------------- LIFESTYLE ----------------

st.subheader("🏃 Lifestyle Factors")

c1,c2 = st.columns(2)

input_dict['diet_type'] = c1.selectbox("Diet Type",string_options['diet_type'])
input_dict['alcohol_consumption'] = c2.selectbox("Alcohol Consumption",string_options['alcohol_consumption'])

input_dict['smoking_status'] = c1.selectbox("Smoking Status",string_options['smoking_status'])
input_dict['exercise_level'] = c2.selectbox("Exercise Level",string_options['exercise_level'])

input_dict['sun_exposure'] = c1.selectbox("Sun Exposure",string_options['sun_exposure'])

# ---------------- VITAMIN VALUES ----------------

st.subheader("💊 Vitamin & Lab Values")

c1,c2 = st.columns(2)

vit_fields = {
'vitamin_d_percent_rda':"Vitamin D (% RDA)",
'vitamin_e_percent_rda':"Vitamin E (% RDA)",
'vitamin_b12_percent_rda':"Vitamin B12 (% RDA)",
'calcium_percent_rda':"Calcium (% RDA)",
'folate_percent_rda':"Folate (% RDA)",
'iron_percent_rda':"Iron (% RDA)",
'hemoglobin_g_dl':"Hemoglobin (g/dL)",
'serum_vitamin_d_ng_ml':"Serum Vitamin D (ng/mL)",
'serum_vitamin_b12_pg_ml':"Serum Vitamin B12 (pg/mL)"
}

for i,(key,label) in enumerate(vit_fields.items()):

    if i%2==0:
        input_dict[key] = c1.number_input(label,min_value=0.0,step=0.1)
    else:
        input_dict[key] = c2.number_input(label,min_value=0.0,step=0.1)

# ---------------- SYMPTOMS ----------------

st.subheader("🩺 Symptoms")

input_dict['symptoms_list'] = st.multiselect(
"Select Symptoms",
string_options['symptoms_list']
)

# ---------------- PREDICTION ----------------

st.subheader("📊 Prediction Result")

if st.button("🔍 Predict Disease"):

    input_list=[]

    for feature in feature_names:

        if feature in input_dict:

            val=input_dict[feature]

            if isinstance(val,list):
                val=len(val)

            elif isinstance(val,str):

                try:
                    val=le[feature].transform([val])[0]
                except:
                    val=0
            else:
                val=float(val)

        else:
            val=0

        input_list.append(val)

    input_data=np.array([input_list])
    final_input=input_data[:,selected_features]

    prediction=model.predict(final_input)

    hb=input_dict['hemoglobin_g_dl']
    vit_d=input_dict['vitamin_d_percent_rda']
    vit_b12=input_dict['vitamin_b12_percent_rda']
    symptoms=input_dict['symptoms_list']

    if hb < 11:

        disease="Iron Deficiency Anemia"

    elif "Night Blindness" in symptoms:

        disease="Vitamin A Deficiency (Night Blindness)"

    elif vit_d < 30:

        disease="Vitamin D Deficiency (Rickets)"

    elif vit_b12 < 40:

        disease="Vitamin B12 Deficiency"

    elif prediction[0]==0:

        st.success("✅ No Vitamin Deficiency Detected")
        st.stop()

    else:

        disease="General Vitamin Deficiency"

    st.markdown(f'<p class="big-font">⚠️ Predicted Disease: {disease}</p>',unsafe_allow_html=True)

    st.markdown(
    "<p style='color:#FFD700;font-weight:bold;font-size:22px;text-align:center;'>Please consult a healthcare professional for medical advice.</p>",
    unsafe_allow_html=True
    )