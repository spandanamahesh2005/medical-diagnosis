import streamlit as st
import pandas as pd
import requests
import base64
from fpdf import FPDF
import json
import os

API_URL = "http://localhost:8000"

# --- Load Helper ---
def load_metrics():
    try:
        with open('metrics.json', 'r') as f:
            return json.load(f)
    except Exception:
        return {}

def create_pdf(patient_data, result, advice_list, neighbors, dataset_name="diabetes"):
    """Generate medical PDF report with patient data, prediction, and advice."""
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", size=11)
    
    # Title
    pdf.set_font("Arial", 'B', 16)
    pdf.cell(200, 12, txt="DIABETES RISK ASSESSMENT REPORT", ln=True, align='C')
    pdf.ln(5)
    
    # Disclaimer
    pdf.set_font("Arial", size=9)
    pdf.set_text_color(255, 0, 0)  # Red for disclaimer
    pdf.multi_cell(0, 5, txt="⚠️ DISCLAIMER: This report is for educational purposes only and is NOT a medical diagnosis. Always consult with a qualified healthcare professional.")
    pdf.set_text_color(0, 0, 0)  # Reset to black
    pdf.ln(5)
    
    # Patient Data
    pdf.set_font("Arial", 'B', 12)
    pdf.cell(200, 10, txt="CLINICAL INFORMATION PROVIDED", ln=True)
    pdf.set_font("Arial", size=10)
    for k, v in patient_data.items():
        if isinstance(v, float):
            pdf.cell(200, 8, txt=f"{k}: {v:.2f}", ln=True)
        else:
            pdf.cell(200, 8, txt=f"{k}: {v}", ln=True)
    pdf.ln(5)
    
    # Prediction
    pdf.set_font("Arial", 'B', 12)
    pdf.cell(200, 10, txt="PREDICTION RESULT", ln=True)
    pdf.set_font("Arial", size=10)
    outcome_str = "Diabetic (HIGH RISK)" if result['outcome'] == 1 else "Non-Diabetic (LOWER RISK)"
    pdf.cell(200, 8, txt=f"Classification: {outcome_str}", ln=True)
    pdf.cell(200, 8, txt=f"Risk Probability: {result['probability']:.1%}", ln=True)
    pdf.ln(5)
    
    # Advice
    pdf.set_font("Arial", 'B', 12)
    pdf.cell(200, 10, txt="CLINICAL RECOMMENDATIONS", ln=True)
    pdf.set_font("Arial", size=9)
    for item in advice_list:
        clean_item = item.replace('**', '').replace('⚠️', '').replace('✅', '').replace('🟢', '')
        clean_item = clean_item.replace('🟠', '').replace('🔴', '').replace('→', '').replace('👨‍👩‍👧', '')
        clean_item = clean_item.replace('🚫', '').replace('✓', '').replace('😴', '').replace('⚕️', '')
        clean_item = clean_item.replace('\u2014', '-').replace('–', '-') 
        clean_item = clean_item.encode('latin-1', 'replace').decode('latin-1')
        if clean_item.strip():
            pdf.multi_cell(0, 6, txt=clean_item.strip())
    
    return pdf.output(dest='S').encode('latin-1', 'replace')

st.set_page_config(
    page_title="Medical AI - Diabetes Risk Predictor",
    page_icon="⚕️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom styling
st.markdown("""
    <style>
        /* Enhanced visibility and accessibility styles */
        .main-header { font-size: 2.75em; color: #0b3d91; font-weight: 800; }
        .metric-card { background: #f8f9fb; padding: 16px; border-radius: 12px; color: #000 !important; box-shadow: 0 2px 6px rgba(0,0,0,0.05); border: 1px solid #e9eef6; }
        .warning-box { background: #fff7e6; padding: 16px; border-radius: 12px; border-left: 6px solid #d9534f; color: #000 !important; font-weight: 600; }
        .success-box { background: #e9f7ee; padding: 16px; border-radius: 12px; border-left: 6px solid #28a745; color: #000 !important; font-weight: 600; }

        /* Scope the main container so we don't override Streamlit internals globally */
        .stApp .block-container { color: #000 !important; background-color: #ffffff !important; }

        /* Specific dropdown text color (applied via JS by adding .custom-white-dropdown) */
        .custom-white-dropdown, .custom-white-dropdown * { color: #fff !important; }
        /* Ensure only the text color changes, not the background */
        .custom-white-dropdown { background-color: inherit !important; }

        /* System Configuration box styling (subtle highlight) */
        .system-config-box { background: linear-gradient(90deg, rgba(255,250,240,0.9), rgba(255,255,255,0.6)); padding: 10px 12px; border-radius: 8px; border-left: 4px solid #ffd166; }
        .system-config-box h3 { margin: 0; color: #10316b; font-weight: 800; }

        /* Headings and text readability */
        h1, h2, h3 { color: #0b3d91 !important; font-weight: 700; }
        .stApp p, .stMarkdown, .stText, .stApp .block-container div, .stApp .block-container span { font-size: 1.05rem !important; color: #000 !important; line-height: 1.45 !important; }

        /* Buttons: stronger color, rounded, subtle shadow */
        button, .stButton>button { background-color: #1f77b4 !important; color: #fff !important; border-radius: 8px !important; padding: 10px 18px !important; box-shadow: 0 3px 8px rgba(31,119,180,0.18) !important; border: none !important; }

        /* Dataframe/table headers should be readable */
        table thead th { font-weight: 700 !important; color: #000 !important; }

        /* Images & plots: subtle border and rounded corners */
        img { border: 1px solid #eef2f6; border-radius: 8px; }

        /* Footer readability */
        footer, .footer, .stApp footer { color: #000 !important; font-size: 0.95rem !important; }
        /* Sidebar metrics specific styling (scoped) */
        div[data-testid="stSidebar"] .sidebar-metrics-heading { color: #0b3d91 !important; font-size: 1.05rem !important; font-weight: 800 !important; margin-bottom: 6px; }
        div[data-testid="stSidebar"] .metrics-panel { padding: 6px 6px 4px 6px; border-radius: 6px; }
        div[data-testid="stSidebar"] .metrics-panel .metric-row { display: flex; justify-content: space-between; align-items: center; padding: 4px 0; }
        div[data-testid="stSidebar"] .metrics-panel .metric-heading { color: #000 !important; font-weight: 700 !important; margin-right: 8px; }
        div[data-testid="stSidebar"] .metrics-panel .metric-value { color: #fff !important; font-weight: 600 !important; }
    </style>
""", unsafe_allow_html=True)

st.title("⚕️ Medical AI Diabetes Risk Prediction System")
st.markdown(f"**Backend Status**: Connected to API at `{API_URL}` | **Version**: 2.0.0")

# --- Sidebar ---
st.sidebar.markdown('<div class="system-config-box"><h3>System Configuration</h3></div>', unsafe_allow_html=True)
st.sidebar.info("This system provides evidence-based diabetes risk assessment using machine learning.")

# --- Metrics Section (Sidebar) ---
st.sidebar.markdown("---")
st.sidebar.markdown('<div class="sidebar-metrics-heading">📊 Model Performance Metrics</div>', unsafe_allow_html=True)
metrics_data = load_metrics()

if 'diabetes' in metrics_data:
    m = metrics_data['diabetes']
    # Render a custom HTML metrics panel so we can control heading and value colors precisely
    metrics_html = f"""
    <div class="metrics-panel">
      <div class="metric-row"><span class="metric-heading">Best K</span><span class="metric-value">{m['best_k']}</span></div>
      <div class="metric-row"><span class="metric-heading">Accuracy</span><span class="metric-value">{m['accuracy']:.1%}</span></div>
      <div class="metric-row"><span class="metric-heading">Precision</span><span class="metric-value">{m['precision']:.1%}</span></div>
      <div class="metric-row"><span class="metric-heading">Recall</span><span class="metric-value">{m['recall']:.1%}</span></div>
      <div class="metric-row"><span class="metric-heading">F1 Score</span><span class="metric-value">{m['f1']:.1%}</span></div>
      <div class="metric-row"><span class="metric-heading">ROC AUC</span><span class="metric-value">{m['roc_auc']:.1%}</span></div>
    </div>
    <div style="margin-top:8px;"><strong style="color:#000; font-weight:700;">Training Details:</strong></div>
    <div style="color:#fff;">✓ Stratified 80/20 split<br/>✓ 5-fold Cross-Validation<br/>✓ GridSearchCV optimization<br/>✓ {m['best_k']}-Nearest Neighbors</div>
    """
    st.sidebar.markdown(metrics_html, unsafe_allow_html=True)
else:
    st.sidebar.warning("⚠️ Run model training to see metrics.")

st.sidebar.markdown("---")
st.sidebar.markdown("**⚕️ Medical Disclaimer**")
st.sidebar.warning("This tool is for educational and research purposes only. It is NOT a medical diagnostic instrument and should NOT replace professional medical evaluation. Always consult a licensed healthcare provider.")

# --- Main Content ---
col1, col2 = st.columns([1, 2])

with col1:
        st.header("Clinical Input")
        st.markdown("Enter patient clinical parameters:")
        input_data = {}

        # Clinical/Demographic Features
        st.subheader("📋 Demographics & History")
        input_data['Pregnancies'] = st.number_input(
                "Number of Pregnancies", 0, 20, 0,
                help="Number of times pregnant (for women)"
        )
        input_data['Age'] = st.number_input(
                "Age (years)", 18, 120, 40,
                help="Patient age in years"
        )
        input_data['FamilyHistory'] = st.selectbox(
                "Family History of Diabetes",
                ["No", "Yes"],
                help="Whether first-degree relatives have diabetes"
        )

        # Clinical Measurements
        st.subheader("🔬 Clinical Measurements")
        input_data['Glucose'] = st.number_input(
                "Fasting Glucose (mg/dL)", 50, 400, 120,
                help="Fasting blood glucose level"
        )
        input_data['BloodPressure'] = st.number_input(
                "Blood Pressure (mmHg, systolic)", 40, 200, 120,
                help="Systolic blood pressure"
        )
        input_data['BMI'] = st.number_input(
                "BMI (kg/m²)", 10.0, 80.0, 25.0, step=0.1,
                help="Body Mass Index"
        )
        input_data['WaistCircumference'] = st.number_input(
                "Waist Circumference (cm)", 50.0, 200.0, 85.0, step=0.1,
                help="Abdominal circumference"
        )

        st.subheader("🧪 Laboratory Tests")
        input_data['HbA1c'] = st.number_input(
                "HbA1c (%)", 4.0, 15.0, 5.5, step=0.1,
                help="Glycated hemoglobin (3-month glucose avg)"
        )
        input_data['Insulin'] = st.number_input(
                "Fasting Insulin (µU/mL)", 0, 500, 80,
                help="Fasting insulin level"
        )
        input_data['SkinThickness'] = st.number_input(
                "Skin Fold Thickness (mm)", 0, 100, 20,
                help="Triceps skin fold thickness"
        )

        st.subheader("🏃 Lifestyle Factors")
        input_data['PhysicalActivityLevel'] = st.selectbox(
                "Physical Activity Level",
                ["Low", "Moderate", "High"],
                help="Typical weekly exercise intensity"
        )
        input_data['SleepDuration'] = st.number_input(
                "Average Sleep Duration (hours)", 2.0, 12.0, 7.0, step=0.5,
                help="Average hours of sleep per night"
        )

        st.subheader("⚠️ Risk Behaviors")
        input_data['SmokingStatus'] = st.selectbox(
                "Smoking Status",
                ["Never", "Former", "Current"],
                help="Smoking history"
        )
        input_data['AlcoholConsumption'] = st.selectbox(
                "Alcohol Consumption",
                ["None", "Moderate", "Heavy"],
                help="Typical alcohol intake level"
        )
        predict_btn = st.button("🔍 Predict Diabetes Risk", type="primary", use_container_width=True)

        # Inject JS to target specific dropdowns and make their text white
        st.markdown("""
        <script>
        (function(){
            const labels = [
                'Family History of Diabetes',
                'Physical Activity Level',
                'Smoking Status',
                'Alcohol Consumption',
                '📊 View Decision Boundary Visualizations'
            ];

            function applyWhite(labelText){
                // Find elements that contain the label text
                const cand = Array.from(document.querySelectorAll('label, div, span'));
                for(const el of cand){
                    try{
                        if(!el.textContent) continue;
                        const t = el.textContent.trim();
                        if(!t) continue;
                        if(t.indexOf(labelText) === 0 || t === labelText){
                            // try to find nearby control element (button/select/div with role)
                            let parent = el.closest('.stSelectbox, .streamlit-expander, .stRadio, .stText') || el.parentElement;
                            if(!parent) parent = document.body;
                            const control = parent.querySelector('div[role="combobox"], div[role="button"], button, select, div[role="listbox"]');
                            if(control){
                                control.classList.add('custom-white-dropdown');
                            } else {
                                // fallback: try next sibling
                                let sib = el.nextElementSibling;
                                while(sib){
                                    const c = sib.querySelector && sib.querySelector('div[role="combobox"], div[role="button"], button, select, div[role="listbox"]');
                                    if(c){ c.classList.add('custom-white-dropdown'); break; }
                                    sib = sib.nextElementSibling;
                                }
                            }
                        }
                    } catch(e){ /* ignore DOM errors */ }
                }
            }

            setTimeout(()=>{ labels.forEach(applyWhite); }, 600);
            const obs = new MutationObserver(()=>{ labels.forEach(applyWhite); });
            obs.observe(document.body, {childList:true, subtree:true});
        })();
        </script>
        """, unsafe_allow_html=True)

        # --- Visualizations Expander ---
        with st.expander("📊 View Decision Boundary Visualizations", expanded=False):
            st.write("**Model Decision Boundaries** using Principal Component Analysis (PCA) of all clinical features.")
            tab1, tab2 = st.tabs(["Training Set", "Test Set"])

            train_img = "diabetes_decision_train.png"
            test_img = "diabetes_decision_test.png"

            with tab1:
                if os.path.exists(train_img):
                    st.image(train_img, caption="Decision Boundary - Training Set", use_column_width=True)
                else:
                    st.warning("⚠️ Training plot not yet generated. Run model training.")

            with tab2:
                if os.path.exists(test_img):
                    st.image(test_img, caption="Decision Boundary - Test Set", use_column_width=True)
                else:
                    st.warning("⚠️ Test plot not yet generated. Run model training.")

            # Confusion Matrix
            st.markdown("---")
            st.write("**Confusion Matrix** - Model classification performance:")
            cm_img = "diabetes_confusion_matrix.png"
            if os.path.exists(cm_img):
                st.image(cm_img, caption="Confusion Matrix", width=400)
            else:
                st.warning("⚠️ Confusion matrix not yet generated.")

if predict_btn:
    with st.spinner("🔄 Analyzing patient data..."):
        try:
            payload = {"dataset": "diabetes", "data": input_data}
            api_res = requests.post(f"{API_URL}/predict", json=payload, timeout=10)
            
            if api_res.status_code == 200:
                data = api_res.json()
                result = data['prediction']
                advice = data['advice']
                neighbors = data['neighbors']
                
                with col2:
                    st.header("Assessment Results")
                    p_score = result['probability']
                    outcome_label = "🔴 DIABETIC (HIGH RISK)" if result['outcome'] == 1 else "🟢 NON-DIABETIC (LOWER RISK)"
                    
                    if result['outcome'] == 1:
                        st.error(f"## {outcome_label}\n### Risk Probability: {p_score:.1%}")
                    else:
                        st.success(f"## {outcome_label}\n### Risk Probability: {p_score:.1%}")
                    
                    st.markdown("---")
                    st.markdown("### 📋 Personalized Clinical Recommendations")
                    for item in advice:
                        if item.strip():
                            if "CRITICAL" in item or "IMMEDIATE" in item:
                                st.error(item)
                            elif "High" in item or "Elevated" in item or "Stage" in item:
                                st.warning(item)
                            elif "Normal" in item or "optimal" in item or "Excellent" in item:
                                st.success(item)
                            elif "DISCLAIMER" in item or "⚕️" in item:
                                with st.container():
                                    st.markdown(f'<div class="warning-box">{item}</div>', unsafe_allow_html=True)
                            else:
                                st.write(item)
                    
                    st.markdown("---")
                    st.markdown("### 🔍 Similar Medical Cases from Training Data")
                    st.write("The following are the 5 most similar cases from our training dataset for comparison:")
                    
                    if neighbors:
                        ndf = pd.DataFrame(neighbors)
                        # Reorder and format columns
                        display_cols = [col for col in ndf.columns if col not in ['Distance']]
                        ndf_display = ndf[display_cols + ['Distance']].copy()
                        ndf_display = ndf_display.round(2)
                        st.dataframe(ndf_display, hide_index=True, use_container_width=True)
                    else:
                        st.info("No similar cases found in training data.")
                    
                    st.markdown("---")
                    # PDF Download
                    st.markdown("### 📄 Generate Report")
                    pdf_bytes = create_pdf(input_data, result, advice, neighbors)
                    b64 = base64.b64encode(pdf_bytes).decode()
                    href = f'<a href="data:application/pdf;base64,{b64}" download="Diabetes_Risk_Assessment.pdf"><button style="background-color: #1f77b4; color: white; padding: 10px 20px; border: none; border-radius: 5px; cursor: pointer;">📥 Download PDF Report</button></a>'
                    st.markdown(href, unsafe_allow_html=True)
                    
            else:
                st.error(f"API Error: {api_res.status_code}\n{api_res.text}")
        except requests.exceptions.Timeout:
            st.error("⚠️ Connection Timeout: API server is not responding. Make sure the backend is running.")
        except requests.exceptions.ConnectionError:
            st.error("⚠️ Connection Error: Cannot reach API server at http://localhost:8000")
        except Exception as e:
            st.error(f"Error: {str(e)}")

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #000; font-size: 0.9em;">
    <p><strong>Medical AI Diabetes Risk Predictor v2.0</strong> | Educational Tool Only</p>
    <p>⚕️ For medical advice, diagnosis, or treatment, please consult a licensed healthcare professional.</p>
</div>
""", unsafe_allow_html=True)

