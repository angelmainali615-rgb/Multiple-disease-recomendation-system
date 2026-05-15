# ====================================================================
# MULTI-DISEASE PREDICTION SYSTEM
# ====================================================================
# DISEASES: Diabetes, Heart Disease, Breast Cancer
# TECHNOLOGY: Streamlit, Scikit-learn, Random Forest
# PURPOSE: AI-powered health screening assistant
# ====================================================================

# ============================================
# SECTION 1: IMPORT LIBRARIES
# ============================================

# Import streamlit for creating the web interface
import streamlit as st

# Import numpy for numerical operations
import numpy as np

# Import pandas for DataFrame (avoids warnings)
import pandas as pd

# Import pickle for loading saved machine learning models
import pickle

# Import warnings to suppress unnecessary warning messages
import warnings
# Suppress all warnings for cleaner user experience
warnings.filterwarnings('ignore')

# ============================================
# SECTION 2: PAGE CONFIGURATION
# ============================================

# Configure the Streamlit page (title, icon, layout)
st.set_page_config(
    page_title="Multi-Disease Prediction System",
    page_icon="🏥",
    layout="wide"
)

# ============================================
# SECTION 3: CUSTOM CSS STYLES
# ============================================

# Add custom CSS to make the app visually appealing
st.markdown("""
    <style>
    /* Main title styling with gradient background */
    .main-title {
        font-size: 2.5rem;
        text-align: center;
        padding: 1rem;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 10px;
        color: white;
        margin-bottom: 2rem;
        font-weight: bold;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    
    /* Subtitle styling */
    .subtitle {
        font-size: 1.2rem;
        text-align: center;
        color: #666;
        margin-bottom: 2rem;
    }
    
    /* Card styling for input sections */
    .input-card {
        background-color: #f8f9fa;
        padding: 1.5rem;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
        margin-bottom: 1rem;
    }
    
    /* Risk level indicators */
    .risk-low {
        background-color: #d4edda;
        color: #155724;
        padding: 0.5rem;
        border-radius: 5px;
        text-align: center;
        font-weight: bold;
        border-left: 4px solid #28a745;
    }
    .risk-moderate {
        background-color: #fff3cd;
        color: #856404;
        padding: 0.5rem;
        border-radius: 5px;
        text-align: center;
        font-weight: bold;
        border-left: 4px solid #ffc107;
    }
    .risk-high {
        background-color: #f8d7da;
        color: #721c24;
        padding: 0.5rem;
        border-radius: 5px;
        text-align: center;
        font-weight: bold;
        border-left: 4px solid #dc3545;
    }
    
    /* Button hover effect */
    .stButton button {
        transition: all 0.3s ease;
        width: 100%;
    }
    .stButton button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 8px rgba(0,0,0,0.2);
    }
    
    /* Info box styling */
    .info-box {
        background-color: #e7f3ff;
        padding: 0.8rem;
        border-radius: 8px;
        border-left: 4px solid #2196f3;
        margin: 1rem 0;
        font-size: 0.9rem;
    }
    
    /* Warning box styling */
    .warning-box {
        background-color: #fff3cd;
        padding: 0.8rem;
        border-radius: 8px;
        border-left: 4px solid #ffc107;
        margin: 1rem 0;
        font-size: 0.9rem;
    }
    </style>
""", unsafe_allow_html=True)

# ============================================
# SECTION 4: FUNCTION TO LOAD ALL MODELS
# ============================================

# @st.cache_resource caches the models - loads only once
@st.cache_resource
def load_models():
    """
    Load all trained machine learning models from .sav files
    Returns a dictionary containing all models with their metadata
    """
    
    # ---------- LOAD DIABETES MODEL ----------
    try:
        # Open the diabetes model file in read-binary mode
        with open('diabetes_model.sav', 'rb') as f:
            # Load the pickled data into a dictionary
            diabetes_data = pickle.load(f)
        
        # Extract the trained model
        diabetes_model = diabetes_data['model']
        # Extract feature names used during training
        diabetes_features = diabetes_data['feature_names']
        # Get accuracy with default value if not present
        diabetes_accuracy = diabetes_data.get('accuracy', 0.74)
        # Get ROC-AUC with default value if not present
        diabetes_roc_auc = diabetes_data.get('roc_auc', 0.81)
        
    except Exception as e:
        # If file not found or error occurs, set to None
        diabetes_model = None
        diabetes_features = None
        diabetes_accuracy = 0
        diabetes_roc_auc = 0
        # Show error message in Streamlit
        st.error(f"⚠️ Diabetes model not found: {e}")
    
    # ---------- LOAD HEART DISEASE MODEL ----------
    try:
        # Open the heart disease model file
        with open('heart_model.sav', 'rb') as f:
            heart_data = pickle.load(f)
        
        # Extract model components
        heart_model = heart_data['model']
        heart_features = heart_data['features']
        heart_accuracy = heart_data.get('accuracy', 0.83)
        heart_roc_auc = heart_data.get('roc_auc', 0.91)
        
    except Exception as e:
        heart_model = None
        heart_features = None
        heart_accuracy = 0
        heart_roc_auc = 0
        st.error(f"⚠️ Heart Disease model not found: {e}")
    
    # ---------- LOAD BREAST CANCER MODEL ----------
    try:
        # Open the breast cancer model file
        with open('breast_cancer_model.sav', 'rb') as f:
            breast_data = pickle.load(f)
        
        # Extract model components (with error handling for missing keys)
        breast_model = breast_data.get('model', None)
        breast_scaler = breast_data.get('scaler', None)
        breast_features = breast_data.get('features', None)
        breast_accuracy = breast_data.get('accuracy', 0.96)
        breast_roc_auc = breast_data.get('roc_auc', 0.99)
        
        # Check if critical components are missing
        if breast_model is None:
            st.error("⚠️ Breast Cancer model missing 'model' key")
        if breast_scaler is None:
            st.error("⚠️ Breast Cancer model missing 'scaler' key. Please re-save the model.")
        if breast_features is None:
            st.error("⚠️ Breast Cancer model missing 'features' key")
        
    except Exception as e:
        breast_model = None
        breast_scaler = None
        breast_features = None
        breast_accuracy = 0
        breast_roc_auc = 0
        st.error(f"⚠️ Breast Cancer model not found or corrupted: {e}")
    
    # Return all models as a nested dictionary
    return {
        'diabetes': {
            'model': diabetes_model,
            'features': diabetes_features,
            'accuracy': diabetes_accuracy,
            'roc_auc': diabetes_roc_auc
        },
        'heart': {
            'model': heart_model,
            'features': heart_features,
            'accuracy': heart_accuracy,
            'roc_auc': heart_roc_auc
        },
        'breast': {
            'model': breast_model,
            'scaler': breast_scaler,
            'features': breast_features,
            'accuracy': breast_accuracy,
            'roc_auc': breast_roc_auc
        }
    }

# ============================================
# SECTION 5: FUNCTION TO DISPLAY RESULTS
# ============================================

def display_results(disease_name, prediction, prob_healthy, prob_disease, accuracy, roc_auc=None):
    """
    Display prediction results in a beautifully formatted way
    
    Parameters:
    - disease_name: Name of the disease
    - prediction: 0 = No Disease, 1 = Disease
    - prob_healthy: Probability of being healthy (0.0 to 1.0)
    - prob_disease: Probability of having disease (0.0 to 1.0)
    - accuracy: Model's overall accuracy
    - roc_auc: ROC-AUC score (optional)
    """
    
    # Determine confidence based on predicted class
    if prediction == 0:
        # Predicted HEALTHY - confidence = probability of being healthy
        confidence = prob_healthy
        # Green success message
        st.success(f"### ✅ LOW RISK")
        st.write(f"No {disease_name} detected")
    else:
        # Predicted DISEASE - confidence = probability of having disease
        confidence = prob_disease
        # Red error message
        st.error(f"### ⚠️ HIGH RISK")
        st.write(f"{disease_name} detected")
    
    # Create three columns for metrics
    col1, col2, col3 = st.columns(3)
    
    with col1:
        # Display confidence score as percentage
        st.metric("Confidence Score", f"{confidence*100:.1f}%")
    
    with col2:
        # Display model accuracy
        st.metric("Model Accuracy", f"{accuracy*100:.1f}%")
    
    with col3:
        # Display ROC-AUC if available
        if roc_auc and roc_auc > 0:
            st.metric("ROC-AUC Score", f"{roc_auc*100:.1f}%")
        else:
            st.metric("ROC-AUC Score", "Not Available")
    
    # Show probability breakdown for transparency
    st.write("---")
    st.write("**📊 Probability Breakdown:**")
    st.write(f"- No {disease_name}: {prob_healthy*100:.1f}%")
    st.write(f"- {disease_name}: {prob_disease*100:.1f}%")
    
    # Return risk level for reference
    if confidence >= 0.7:
        return "High"
    elif confidence >= 0.3:
        return "Moderate"
    else:
        return "Low"

# ============================================
# SECTION 6: DIABETES PREDICTION INTERFACE
# ============================================

def show_diabetes():
    """Display the diabetes prediction interface with helpful hints"""
    
    # Header with icon and description
    st.header("🩸 Diabetes Risk Assessment")
    st.markdown("""
    <div class="info-box">
    💡 <strong>What is Diabetes?</strong> Diabetes is a chronic condition where the body cannot properly process glucose. 
    This model predicts your risk based on health indicators.
    </div>
    """, unsafe_allow_html=True)
    
    # Create two columns for better layout
    col1, col2 = st.columns(2)
    
    with col1:
        # Input card for first column
        st.markdown('<div class="input-card">', unsafe_allow_html=True)
        
        # BMI input with helpful hint
        st.markdown("**📏 Body Mass Index (BMI)**")
        bmi = st.number_input(
            "BMI (Body Mass Index)",
            min_value=10.0, max_value=60.0, value=25.0, step=0.1,
            help="Body Mass Index = weight(kg) / height(m)². Normal: 18.5-24.9"
        )
        st.caption("📌 Normal: 18.5-24.9 | Overweight: 25-29.9 | Obese: 30+")
        st.caption("📌 Example: Healthy = 22.5 | Overweight = 28.0 | Obese = 32.0")
        st.markdown("---")
        
        # Age input
        st.markdown("**🎂 Age**")
        age = st.number_input(
            "Age (years)",
            min_value=18, max_value=120, value=45,
            help="Patient's age in years"
        )
        st.caption("📌 Risk increases with age, especially after 45 years")
        st.caption("📌 Example: Young = 28 | Middle = 55 | Senior = 70")
        st.markdown("---")
        
        # High blood pressure status
        st.markdown("**💓 High Blood Pressure**")
        high_bp = st.selectbox(
            "High Blood Pressure",
            ["No", "Yes"],
            help="Has the patient been diagnosed with high blood pressure?"
        )
        st.caption("📌 Normal BP: <120/80 mmHg")
        st.caption("📌 Example: Healthy = No | Hypertensive = Yes")
        st.markdown("---")
        
        # High cholesterol status
        st.markdown("**🩸 High Cholesterol**")
        high_chol = st.selectbox(
            "High Cholesterol",
            ["No", "Yes"],
            help="Has the patient been diagnosed with high cholesterol?"
        )
        st.caption("📌 Normal cholesterol: <200 mg/dL")
        st.caption("📌 Example: Healthy = No | High = Yes")
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col2:
        # Input card for second column
        st.markdown('<div class="input-card">', unsafe_allow_html=True)
        
        # Smoking status
        st.markdown("**🚬 Smoking Status**")
        smoker = st.selectbox(
            "Smoker",
            ["No", "Yes"],
            help="Has the patient smoked at least 100 cigarettes?"
        )
        st.caption("📌 Smoking increases diabetes risk by 30-40%")
        st.caption("📌 Example: Non-smoker = No | Smoker = Yes")
        st.markdown("---")
        
        # Physical activity status
        st.markdown("**🏃‍♂️ Physical Activity**")
        phys_activity = st.selectbox(
            "Physical Activity (past 30 days)",
            ["No", "Yes"],
            help="Any physical activity in the past 30 days?"
        )
        st.caption("📌 Recommended: 150 minutes of moderate exercise per week")
        st.caption("📌 Example: Active = Yes | Sedentary = No")
        st.markdown("---")
        
        # Self-rated general health
        st.markdown("**💪 General Health**")
        gen_health = st.slider(
            "General Health (1=Excellent, 5=Poor)",
            min_value=1, max_value=5, value=3,
            help="How would you rate your overall health?"
        )
        st.caption("📌 1=Excellent | 2=Very Good | 3=Good | 4=Fair | 5=Poor")
        st.caption("📌 Example: Excellent = 1 | Good = 3 | Poor = 5")
        
        # Convert age to age category
        age_category = min(age // 10 + 1, 13)
        st.markdown('</div>', unsafe_allow_html=True)
    
    # Predict button
    if st.button("🔍 Predict Diabetes Risk", type="primary", use_container_width=True):
        
        # Load all models
        models = load_models()
        model_data = models['diabetes']
        
        # Check if model loaded successfully
        if model_data['model'] is None:
            st.error("Diabetes model not loaded. Please check the model file.")
            return
        
        # Convert Yes/No to 1/0 for model input
        high_bp_val = 1 if high_bp == "Yes" else 0
        high_chol_val = 1 if high_chol == "Yes" else 0
        smoker_val = 1 if smoker == "Yes" else 0
        phys_activity_val = 1 if phys_activity == "Yes" else 0
        
        # Create feature array (21 features as per BRFSS dataset)
        features = np.array([[
            high_bp_val,        # 1: HighBP
            high_chol_val,      # 2: HighChol
            1,                  # 3: CholCheck (assume yes)
            bmi,                # 4: BMI
            smoker_val,         # 5: Smoker
            0,                  # 6: Stroke (assume no)
            0,                  # 7: HeartDiseaseorAttack (assume no)
            phys_activity_val,  # 8: PhysActivity
            1,                  # 9: Fruits (assume yes)
            1,                  # 10: Veggies (assume yes)
            0,                  # 11: HvyAlcoholConsump (assume no)
            1,                  # 12: AnyHealthcare (assume yes)
            0,                  # 13: NoDocbcCost (assume no)
            gen_health,         # 14: GenHlth
            0,                  # 15: MentHlth (assume 0)
            0,                  # 16: PhysHlth (assume 0)
            0,                  # 17: DiffWalk (assume no)
            1,                  # 18: Sex (assume male for simplicity)
            age_category,       # 19: Age category
            4,                  # 20: Education (assume some college)
            5                   # 21: Income (assume mid-range)
        ]]).reshape(1, -1)
        
        # Make prediction
        try:
            # Get probability scores for both classes
            probabilities = model_data['model'].predict_proba(features)[0]
            prob_healthy = probabilities[0]   # No diabetes
            prob_disease = probabilities[1]   # Diabetes
            
            # Determine prediction (1 = disease, 0 = healthy)
            pred = 1 if prob_disease > 0.5 else 0
            
            # Display results section
            st.markdown("---")
            st.subheader("📈 Prediction Results")
            
            # Call display function to show formatted results
            display_results(
                "Diabetes", pred, prob_healthy, prob_disease,
                model_data['accuracy'], model_data['roc_auc']
            )
            
            # Recommendations based on prediction
            st.markdown("---")
            st.subheader("📋 Recommendations")
            
            if pred == 0:
                # LOW RISK - Preventive recommendations
                st.info("""
                ✅ **Low Risk Recommendations:**
                - 🥗 Maintain a healthy diet rich in fruits, vegetables, and whole grains
                - 🏃‍♂️ Exercise regularly (at least 150 minutes of moderate activity per week)
                - 🩺 Get annual check-ups and blood sugar tests
                - ⚖️ Maintain healthy body weight (BMI 18.5-24.9)
                - 🚭 Avoid smoking and limit alcohol consumption
                - 💧 Stay hydrated and limit sugary drinks
                """)
            else:
                # HIGH RISK - Urgent recommendations
                st.warning("""
                ⚠️ **High Risk Recommendations:**
                - 🏥 Schedule an appointment with a healthcare provider immediately
                - 📊 Get HbA1c and fasting blood sugar tests done
                - 🥗 Start a diabetic-friendly diet plan (low sugar, high fiber)
                - 🏃‍♂️ Begin a supervised exercise routine
                - 📝 Monitor blood sugar levels daily
                - 💊 Discuss medication options with your doctor
                - 🩺 Regular follow-up every 3-6 months
                """)
                
        except Exception as e:
            # Handle any prediction errors
            st.error(f"Prediction error: {e}")
            st.info("Please ensure all inputs are valid and try again.")

# ============================================
# SECTION 7: HEART DISEASE PREDICTION INTERFACE
# ============================================

def show_heart():
    """Display the heart disease prediction interface with helpful hints"""
    
    st.header("❤️ Heart Disease Risk Assessment")
    st.markdown("""
    <div class="info-box">
    💡 <strong>What is Heart Disease?</strong> Heart disease refers to conditions affecting the heart's function.
    This model evaluates your risk based on clinical parameters.
    </div>
    """, unsafe_allow_html=True)
    
    # Two columns for organized input
    col1, col2 = st.columns(2)
    
    with col1:
        # Input card for first column
        st.markdown('<div class="input-card">', unsafe_allow_html=True)
        
        # Age in years
        st.markdown("**🎂 Age**")
        age = st.number_input(
            "Age (years)", min_value=20, max_value=100, value=55,
            help="Patient's age in years"
        )
        st.caption("📌 Risk increases significantly after age 45 for men and 55 for women")
        st.caption("📌 Example: Young = 35 | Middle = 55 | Senior = 70")
        st.markdown("---")
        
        # Gender selection
        st.markdown("**👤 Sex**")
        sex = st.selectbox("Sex", ["Female", "Male"])
        sex_val = 1 if sex == "Male" else 0
        st.caption("📌 Men have higher risk, but women's risk increases after menopause")
        st.caption("📌 Example: Female = 0 | Male = 1")
        st.markdown("---")
        
        # Chest pain type (0-3 scale)
        st.markdown("**💔 Chest Pain Type**")
        cp = st.select_slider(
            "Chest Pain Type", [0, 1, 2, 3], value=1,
            help="0: Typical angina, 1: Atypical angina, 2: Non-anginal pain, 3: Asymptomatic"
        )
        st.caption("📌 0=Typical angina | 1=Atypical angina | 2=Non-anginal | 3=Asymptomatic")
        st.caption("📌 Higher values generally indicate higher risk")
        st.markdown("---")
        
        # Resting blood pressure
        st.markdown("**🩸 Resting Blood Pressure**")
        trestbps = st.number_input(
            "Resting Blood Pressure (mm Hg)", 90, 200, 130,
            help="Resting blood pressure on admission"
        )
        st.caption("📌 Normal: <120/80 | Elevated: 120-129/80 | High: 130+/80+")
        st.caption("📌 Example: Healthy = 110 | Borderline = 130 | High = 150")
        st.markdown("---")
        
        # Cholesterol level
        st.markdown("**🩸 Serum Cholesterol**")
        chol = st.number_input(
            "Serum Cholesterol (mg/dL)", 120, 600, 240,
            help="Serum cholesterol in mg/dL"
        )
        st.caption("📌 Desirable: <200 | Borderline: 200-239 | High: 240+")
        st.caption("📌 Example: Healthy = 180 | Borderline = 220 | High = 260")
        st.markdown("---")
        
        # Fasting blood sugar
        st.markdown("**🍬 Fasting Blood Sugar**")
        fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dL", ["No", "Yes"])
        fbs_val = 1 if fbs == "Yes" else 0
        st.caption("📌 Normal fasting glucose: 70-100 mg/dL")
        st.caption("📌 Example: Normal = No | High = Yes")
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col2:
        # Input card for second column
        st.markdown('<div class="input-card">', unsafe_allow_html=True)
        
        # Resting ECG results
        st.markdown("**📊 Resting ECG**")
        restecg = st.select_slider(
            "Resting ECG Results", [0, 1, 2], value=1,
            help="0: Normal, 1: ST-T wave abnormality, 2: Left ventricular hypertrophy"
        )
        st.caption("📌 0=Normal | 1=ST-T abnormality | 2=Left ventricular hypertrophy")
        st.caption("📌 Higher values indicate higher risk")
        st.markdown("---")
        
        # Maximum heart rate achieved
        st.markdown("**❤️ Maximum Heart Rate**")
        thalach = st.number_input(
            "Maximum Heart Rate Achieved", 60, 220, 150,
            help="Maximum heart rate during exercise"
        )
        st.caption("📌 Target heart rate: 220 - age (during exercise)")
        st.caption("📌 Example: Good = 170 | Moderate = 150 | Low = 120")
        st.markdown("---")
        
        # Exercise induced angina
        st.markdown("**🏃‍♂️ Exercise Angina**")
        exang = st.selectbox("Exercise Induced Angina", ["No", "Yes"])
        exang_val = 1 if exang == "Yes" else 0
        st.caption("📌 Angina = chest pain or discomfort during exercise")
        st.caption("📌 Example: No angina = No | Has angina = Yes")
        st.markdown("---")
        
        # ST depression
        st.markdown("**📉 ST Depression**")
        oldpeak = st.number_input(
            "ST Depression", 0.0, 6.5, 1.0, 0.1,
            help="ST depression induced by exercise"
        )
        st.caption("📌 Higher values indicate greater risk")
        st.caption("📌 Example: Low = 0.5 | Moderate = 1.5 | High = 2.5")
        st.markdown("---")
        
        # Slope of ST segment
        st.markdown("**📈 ST Segment Slope**")
        slope = st.select_slider(
            "Slope of ST Segment", [0, 1, 2], value=1,
            help="0: Upsloping, 1: Flat, 2: Downsloping"
        )
        st.caption("📌 0=Upsloping (good) | 1=Flat | 2=Downsloping (bad)")
        st.markdown("---")
        
        # Number of major vessels
        st.markdown("**🔬 Major Vessels**")
        ca = st.slider("Number of Major Vessels", 0, 4, 0)
        st.caption("📌 Number of vessels with narrowing (0-4)")
        st.caption("📌 Higher numbers indicate more severe disease")
        st.markdown("---")
        
        # Thalassemia type
        st.markdown("**🧬 Thalassemia**")
        thal = st.select_slider("Thalassemia", [0, 1, 2, 3], value=2)
        st.caption("📌 0=Normal | 1=Fixed defect | 2=Reversible defect | 3=Not described")
        st.markdown('</div>', unsafe_allow_html=True)
    
    # Predict button
    if st.button("🔍 Predict Heart Disease Risk", type="primary", use_container_width=True):
        
        models = load_models()
        model_data = models['heart']
        
        if model_data['model'] is None:
            st.error("Heart Disease model not loaded.")
            return
        
        # Create feature array (13 features)
        features = np.array([[
            age, sex_val, cp, trestbps, chol, fbs_val, restecg,
            thalach, exang_val, oldpeak, slope, ca, thal
        ]]).reshape(1, -1)
        
        try:
            # Get probabilities
            probabilities = model_data['model'].predict_proba(features)[0]
            prob_healthy = probabilities[0]
            prob_disease = probabilities[1]
            pred = 1 if prob_disease > 0.5 else 0
            
            st.markdown("---")
            st.subheader("📈 Prediction Results")
            
            display_results(
                "Heart Disease", pred, prob_healthy, prob_disease,
                model_data['accuracy'], model_data['roc_auc']
            )
            
            st.markdown("---")
            st.subheader("📋 Recommendations")
            
            if pred == 0:
                st.info("""
                ✅ **Low Risk Recommendations:**
                - 🩺 Maintain healthy blood pressure and cholesterol levels
                - 🏃‍♂️ Exercise regularly (150 minutes/week moderate activity)
                - 🥗 Eat a heart-healthy diet (low salt, low saturated fat)
                - 🚭 Avoid smoking and limit alcohol consumption
                - 🩺 Get regular check-ups every 1-2 years
                - 💆‍♂️ Manage stress through meditation or yoga
                """)
            else:
                st.warning("""
                ⚠️ **High Risk Recommendations:**
                - 🏥 Consult a cardiologist immediately
                - 📊 Get ECG, stress test, and cholesterol panel
                - 💊 Discuss medication options with your doctor
                - 🥗 Adopt a Mediterranean diet (olive oil, fish, vegetables)
                - 🏃‍♂️ Start a medically supervised exercise program
                - 🚭 Quit smoking immediately
                - 💆‍♀️ Practice stress management techniques
                """)
                
        except Exception as e:
            st.error(f"Prediction error: {e}")

# ============================================
# SECTION 8: BREAST CANCER PREDICTION INTERFACE
# ============================================

def show_breast():
    """Display the breast cancer prediction interface with helpful hints"""
    
    st.header("🎗️ Breast Cancer Risk Assessment")
    st.markdown("""
    <div class="info-box">
    💡 <strong>What is Breast Cancer?</strong> Breast cancer is a disease where cells in the breast grow uncontrollably.
    This model analyzes cell nucleus features from a fine needle aspirate (FNA) of a breast mass.
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
    <div class="warning-box">
    ⚠️ <strong>Note:</strong> These features are derived from microscopic analysis of breast tissue samples.
    Lower values generally indicate benign (non-cancerous) cells, while higher values may indicate malignant (cancerous) cells.
    </div>
    """, unsafe_allow_html=True)
    
    # Load model data
    models = load_models()
    model_data = models['breast']
    
    # Check if model loaded successfully
    if model_data['model'] is None:
        st.error("❌ Breast Cancer model not loaded. Please check that 'breast_cancer_model.sav' exists.")
        return
    
    if model_data['scaler'] is None:
        st.error("❌ Scaler not found in model file. Please re-save the model with the scaler included.")
        return
    
    if model_data['features'] is None:
        st.error("❌ Features not found in model file. Please re-save the model.")
        return
    
    # Get saved components
    scaler = model_data['scaler']
    feature_order = model_data['features']
    
   
    
    # Benign median values from the dataset
    # These are the average values for benign (non-cancerous) cases
    benign_medians = {
        'radius_mean': 12.05,      # Typical benign: 10-12, Malignant: 17-20
        'texture_mean': 17.80,     # Typical benign: 14-18, Malignant: 20-25
        'perimeter_mean': 78.0,    # Typical benign: 65-75, Malignant: 100-140
        'area_mean': 460.0,        # Typical benign: 300-500, Malignant: 800-1200
        'smoothness_mean': 0.09,   # Typical benign: 0.08-0.10, Malignant: 0.11-0.14
        'compactness_mean': 0.07,  # Typical benign: 0.05-0.10, Malignant: 0.12-0.20
        'concavity_mean': 0.04,    # Typical benign: 0.02-0.08, Malignant: 0.10-0.25
        'concave points_mean': 0.03, # Typical benign: 0.01-0.05, Malignant: 0.08-0.15
        'symmetry_mean': 0.17,     # Typical benign: 0.15-0.19, Malignant: 0.20-0.25
        'fractal_dimension_mean': 0.06, # Typical benign: 0.05-0.06, Malignant: 0.07-0.08
        'radius_se': 0.20,
        'texture_se': 0.50,
        'perimeter_se': 1.00,
        'area_se': 10.00,
        'smoothness_se': 0.005,
        'compactness_se': 0.02,
        'concavity_se': 0.02,
        'concave points_se': 0.01,
        'symmetry_se': 0.01,
        'fractal_dimension_se': 0.003,
        'radius_worst': 13.0,      # Typical benign: 11-14, Malignant: 18-25
        'texture_worst': 24.0,     # Typical benign: 18-24, Malignant: 28-36
        'perimeter_worst': 90.0,
        'area_worst': 600.0,       # Typical benign: 400-700, Malignant: 1000-1800
        'smoothness_worst': 0.12,  # Typical benign: 0.10-0.13, Malignant: 0.15-0.20
        'compactness_worst': 0.15,
        'concavity_worst': 0.15,
        'concave points_worst': 0.08, # Typical benign: 0.03-0.08, Malignant: 0.12-0.22
        'symmetry_worst': 0.25,
        'fractal_dimension_worst': 0.07,
    }
    
    # Create two columns for input fields
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown('<div class="input-card">', unsafe_allow_html=True)
        st.markdown("#### 🔵 Cell Size & Shape")
        
        # Mean Radius - most important feature
        st.markdown("**Mean Radius**")
        radius_mean = st.number_input(
            "Mean Radius (mm)", min_value=6.0, max_value=28.0, 
            value=benign_medians['radius_mean'], step=0.1,
            help="Mean of distances from center to points on the perimeter"
        )
        st.caption("📌 **Benign:** 10-12 | **Malignant:** 17-20")
        st.caption("📌 Example: Benign=10.0, Malignant=18.0")
        st.markdown("---")
        
        # Mean Texture
        st.markdown("**Mean Texture**")
        texture_mean = st.number_input(
            "Mean Texture", min_value=9.0, max_value=40.0, 
            value=benign_medians['texture_mean'], step=0.1,
            help="Standard deviation of gray-scale values"
        )
        st.caption("📌 **Benign:** 14-18 | **Malignant:** 20-25")
        st.caption("📌 Example: Benign=15.0, Malignant=22.0")
        st.markdown("---")
        
        # Mean Perimeter
        st.markdown("**Mean Perimeter**")
        perimeter_mean = st.number_input(
            "Mean Perimeter", min_value=43.0, max_value=188.0, 
            value=benign_medians['perimeter_mean'], step=0.1,
            help="Perimeter of the cell nucleus"
        )
        st.caption("📌 **Benign:** 65-75 | **Malignant:** 100-140")
        st.caption("📌 Example: Benign=70.0, Malignant=120.0")
        st.markdown("---")
        
        # Mean Area
        st.markdown("**Mean Area**")
        area_mean = st.number_input(
            "Mean Area", min_value=143.0, max_value=2500.0, 
            value=benign_medians['area_mean'], step=10.0,
            help="Area of the cell nucleus"
        )
        st.caption("📌 **Benign:** 300-500 | **Malignant:** 800-1200")
        st.caption("📌 Example: Benign=400, Malignant=1000")
        st.markdown("---")
        
        # Mean Smoothness
        st.markdown("**Mean Smoothness**")
        smoothness_mean = st.number_input(
            "Mean Smoothness", min_value=0.05, max_value=0.16, 
            value=benign_medians['smoothness_mean'], step=0.001, format="%.3f",
            help="Local variation in radius lengths"
        )
        st.caption("📌 **Benign:** 0.08-0.10 | **Malignant:** 0.11-0.14")
        st.caption("📌 Example: Benign=0.09, Malignant=0.12")
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col2:
        st.markdown('<div class="input-card">', unsafe_allow_html=True)
        st.markdown("#### 🔬 Cell Texture & Shape")
        
        # Mean Concave Points - highly indicative feature
        st.markdown("**Mean Concave Points**")
        concave_points_mean = st.number_input(
            "Mean Concave Points", min_value=0.0, max_value=0.20, 
            value=benign_medians['concave points_mean'], step=0.001, format="%.3f",
            help="Number of concave portions of the contour"
        )
        st.caption("📌 **Benign:** 0.01-0.05 | **Malignant:** 0.08-0.15")
        st.caption("📌 Example: Benign=0.03, Malignant=0.12")
        st.markdown("---")
        
        # Worst Radius
        st.markdown("**Worst Radius**")
        radius_worst = st.number_input(
            "Worst Radius", min_value=7.0, max_value=36.0, 
            value=benign_medians['radius_worst'], step=0.1,
            help="Worst (largest) radius value"
        )
        st.caption("📌 **Benign:** 11-14 | **Malignant:** 18-25")
        st.caption("📌 Example: Benign=12.0, Malignant=22.0")
        st.markdown("---")
        
        # Worst Texture
        st.markdown("**Worst Texture**")
        texture_worst = st.number_input(
            "Worst Texture", min_value=12.0, max_value=50.0, 
            value=benign_medians['texture_worst'], step=0.1,
            help="Worst (largest) texture value"
        )
        st.caption("📌 **Benign:** 18-24 | **Malignant:** 28-36")
        st.caption("📌 Example: Benign=20.0, Malignant=32.0")
        st.markdown("---")
        
        # Worst Area
        st.markdown("**Worst Area**")
        area_worst = st.number_input(
            "Worst Area", min_value=185.0, max_value=4250.0, 
            value=benign_medians['area_worst'], step=10.0,
            help="Worst (largest) area value"
        )
        st.caption("📌 **Benign:** 400-700 | **Malignant:** 1000-1800")
        st.caption("📌 Example: Benign=550, Malignant=1500")
        st.markdown("---")
        
        # Worst Concave Points
        st.markdown("**Worst Concave Points**")
        concave_points_worst = st.number_input(
            "Worst Concave Points", min_value=0.0, max_value=0.29, 
            value=benign_medians['concave points_worst'], step=0.001, format="%.3f",
            help="Worst concave points value"
        )
        st.caption("📌 **Benign:** 0.03-0.08 | **Malignant:** 0.12-0.22")
        st.caption("📌 Example: Benign=0.05, Malignant=0.18")
        st.markdown('</div>', unsafe_allow_html=True)
    
    # Predict button
    if st.button("🔍 Predict Breast Cancer Risk", type="primary", use_container_width=True):
        
        # Build feature array
        input_dict = benign_medians.copy()
        input_dict['radius_mean'] = radius_mean
        input_dict['texture_mean'] = texture_mean
        input_dict['perimeter_mean'] = perimeter_mean
        input_dict['area_mean'] = area_mean
        input_dict['smoothness_mean'] = smoothness_mean
        input_dict['concave points_mean'] = concave_points_mean
        input_dict['radius_worst'] = radius_worst
        input_dict['texture_worst'] = texture_worst
        input_dict['area_worst'] = area_worst
        input_dict['concave points_worst'] = concave_points_worst
        
        # Create features in correct order
        features_raw = [input_dict[f] for f in feature_order]
        features = np.array(features_raw).reshape(1, -1)
        
        # Scale features
        features_scaled = scaler.transform(features)
        
        # Predict
        proba = model_data['model'].predict_proba(features_scaled)[0]
        prob_healthy = proba[0]
        prob_disease = proba[1]
        pred = 1 if prob_disease > 0.5 else 0
        
        st.markdown("---")
        st.subheader("📈 Prediction Results")
        display_results(
            "Breast Cancer", pred, prob_healthy, prob_disease,
            model_data['accuracy'], model_data['roc_auc']
        )
        
        st.markdown("---")
        st.subheader("📋 Recommendations")
        if pred == 0:
            st.info("""
            ✅ **Low Risk Recommendations:**
            - 🩺 Regular breast self-exams monthly
            - 📅 Annual clinical breast exams by healthcare provider
            - 🎗️ Regular mammograms as recommended (usually starting at age 40-50)
            - 🥗 Maintain a healthy diet rich in fruits and vegetables
            - 🏃‍♀️ Exercise regularly (150 minutes per week)
            - 🚭 Avoid smoking and limit alcohol
            - 👙 Know your family history of breast cancer
            """)
        else:
            st.warning("""
            ⚠️ **High Risk Recommendations:**
            - 🏥 Consult an oncologist immediately
            - 📊 Get a diagnostic mammogram and ultrasound
            - 🔬 Consider biopsy for confirmation
            - 🧬 Genetic counseling for BRCA gene testing
            - 🩺 Discuss treatment options: surgery, radiation, chemotherapy
            - 💊 Explore targeted therapy options
            - 🧘 Join support groups for emotional support
            - 📅 Schedule regular follow-up appointments
            """)

# ============================================
# SECTION 9: MAIN APPLICATION
# ============================================

def main():
    """Main application entry point"""
    
    # Display main title with custom CSS class
    st.markdown('<div class="main-title">🏥 Multi-Disease Prediction System</div>', unsafe_allow_html=True)
    
    # Welcome message and app description
    st.markdown("""
    <div class="subtitle">
    🤖 AI-Powered Health Screening Assistant
    </div>
    
    This system uses advanced machine learning models (Random Forest) to predict the risk of three common diseases:
    
    | Disease | Description | Features | Accuracy |
    |---------|-------------|----------|----------|
    | 🩸 **Diabetes** | Blood sugar regulation disorder | 21 health indicators (BMI, BP, lifestyle) | 74% |
    | ❤️ **Heart Disease** | Cardiovascular conditions | 13 clinical parameters (ECG, cholesterol, etc.) | 83% |
    | 🎗️ **Breast Cancer** | Breast tissue malignancy | 30 cell nucleus features | 96% |
    
    **How it works:**
    1. Select a disease from the sidebar
    2. Enter your health information (see helpful hints)
    3. Click the predict button
    4. Get instant risk assessment with confidence scores
    
    <div class="warning-box">
    ⚠️ <strong>Disclaimer:</strong> This tool is for educational and screening purposes only. 
    NOT a medical diagnosis. Always consult a qualified healthcare provider for medical advice, proper diagnosis, and treatment decisions.
    </div>
    """, unsafe_allow_html=True)
    
    # ========== SIDEBAR NAVIGATION ==========
    with st.sidebar:
        # Medical icon at top
        st.image("https://img.icons8.com/color/96/000000/medical-doctor.png", width=80)
        st.title("📋 Navigation")
        
        # Radio button for disease selection
        disease = st.radio(
            "Select Disease to Predict",
            ["🩸 Diabetes", "❤️ Heart Disease", "🎗️ Breast Cancer"],
            index=0,
            help="Choose which disease you want to assess"
        )
        
        st.markdown("---")
        
        # ========== MODEL INFORMATION SECTION ==========
        st.markdown("### 📊 Model Information")
        
        # Load models to get accuracy info
        models = load_models()
        
        # Display model info based on selected disease
        if "Diabetes" in disease:
            acc = models['diabetes']['accuracy'] * 100
            roc = models['diabetes']['roc_auc'] * 100
            st.info(f"""
            **🤖 Model:** Random Forest
            **📈 Accuracy:** {acc:.1f}%
            **🎯 ROC-AUC:** {roc:.1f}%
            **📊 Features:** 21 health indicators
            **📁 Dataset:** BRFSS (67,136 samples)
            **✅ Reliability:** Good screening tool
            """)
        elif "Heart" in disease:
            acc = models['heart']['accuracy'] * 100
            roc = models['heart']['roc_auc'] * 100
            st.info(f"""
            **🤖 Model:** Random Forest
            **📈 Accuracy:** {acc:.1f}%
            **🎯 ROC-AUC:** {roc:.1f}%
            **📊 Features:** 13 clinical parameters
            **📁 Dataset:** UCI Heart (920 samples)
            **✅ Reliability:** Excellent predictive power
            """)
        else:  # Breast Cancer
            acc = models['breast']['accuracy'] * 100
            roc = models['breast']['roc_auc'] * 100
            st.info(f"""
            **🤖 Model:** logistic Regression
            **📈 Accuracy:** {acc:.1f}%
            **🎯 ROC-AUC:** {roc:.1f}%
            **📊 Features:** 30 cell nucleus features
            **📁 Dataset:** Wisconsin Breast Cancer (569 samples)
            **✅ Reliability:** Outstanding predictive power
            """)
        
        st.markdown("---")
        
        # ========== DISCLAIMER SECTION ==========
        st.markdown("### ⚠️ Important Notice")
        st.warning("""
        **This tool is for EDUCATIONAL purposes only.**
        
        ❌ **NOT a medical diagnosis**
        ❌ **NOT a substitute for professional medical advice**
        ❌ **NOT for emergency situations**
        
        ✅ **For screening awareness only**
        ✅ **Discuss results with your doctor**
        ✅ **Get confirmatory medical tests**
        """)
        
        st.markdown("---")
        
        # ========== HELP SECTION ==========
        st.markdown("### 📞 Need Help?")
        st.info("""
        **If you receive a high-risk prediction:**
        1. 🧘 Don't panic - this is a screening tool
        2. 📅 Schedule an appointment with your doctor
        3. 📋 Bring these results to discuss
        4. 🔬 Get confirmatory medical tests
        5. 💊 Follow professional medical advice
        """)
        
        st.markdown("---")
        st.caption("Built with ❤️ using Streamlit & Machine Learning")
    
    # ========== DISPLAY SELECTED INTERFACE ==========
    if "Diabetes" in disease:
        show_diabetes()
    elif "Heart" in disease:
        show_heart()
    else:
        show_breast()

# ============================================
# SECTION 10: RUN THE APPLICATION
# ============================================

# This is the entry point when the script is executed directly
if __name__ == "__main__":
    main()