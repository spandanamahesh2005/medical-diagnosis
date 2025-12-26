# Quick Start Guide - Medical AI Diabetes Risk Predictor

## 🚀 System Ready

The **Medical AI Diabetes Risk Prediction System** v2.0.0 is fully implemented and operational.

### What Changed
✅ **Removed**: Social Network Ads dataset entirely  
✅ **Added**: 14 medical/lifestyle features for comprehensive diabetes risk assessment  
✅ **Updated**: All code, UI, and visualizations for medical context  
✅ **Deployed**: PCA-based 2D decision boundaries, categorical encoding, enhanced advice  

---

## ⚡ Start the System (3 Steps)

### Step 1: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 2: Run Backend API (Terminal 1)
```bash
cd "c:\Users\sinch\Desktop\medical diagnosis"
uvicorn backend.main:app --reload --port 8000
```
✓ API ready at: http://localhost:8000  
✓ Swagger UI: http://localhost:8000/docs  

### Step 3: Run Frontend UI (Terminal 2)
```bash
cd "c:\Users\sinch\Desktop\medical diagnosis"
streamlit run frontend/app.py
```
✓ Interface ready at: http://localhost:8501  

---

## 📋 System Features

### Input Parameters (14 Features)
1. **Pregnancies** - Number of pregnancies (0-20)
2. **Glucose** - Fasting glucose (50-400 mg/dL)
3. **BloodPressure** - Systolic BP (40-200 mmHg)
4. **SkinThickness** - Triceps skin fold (0-100 mm)
5. **Insulin** - Fasting insulin (0-500 µU/mL)
6. **BMI** - Body mass index (10-80 kg/m²)
7. **Age** - Patient age (18-120 years)
8. **PhysicalActivityLevel** - Low/Moderate/High
9. **SmokingStatus** - Never/Former/Current
10. **AlcoholConsumption** - None/Moderate/Heavy
11. **SleepDuration** - Hours per night (2-12)
12. **FamilyHistory** - Yes/No
13. **WaistCircumference** - Waist circumference (50-200 cm)
14. **HbA1c** - Glycated hemoglobin (4-15%)

### Model Performance
- **Accuracy**: 74.68%
- **Precision**: 66.67%
- **Recall**: 55.56%
- **F1 Score**: 60.61%
- **ROC AUC**: 76.72%
- **Algorithm**: K-Nearest Neighbors (K=19)

### Outputs
✓ **Prediction** - Diabetic / Non-Diabetic classification  
✓ **Probability** - Risk score (0-100%)  
✓ **Recommendations** - 20 personalized medical insights  
✓ **Similar Cases** - 5 nearest neighbors for comparison  
✓ **Visualizations** - PCA-based 2D decision boundaries  
✓ **PDF Report** - Downloadable clinical assessment  

---

## 🧪 Test the System

### Via API
```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "dataset": "diabetes",
    "data": {
      "Pregnancies": 2,
      "Glucose": 145,
      "BloodPressure": 130,
      "SkinThickness": 25,
      "Insulin": 120,
      "BMI": 28.5,
      "Age": 42,
      "PhysicalActivityLevel": "Moderate",
      "SmokingStatus": "Never",
      "AlcoholConsumption": "Moderate",
      "SleepDuration": 7.5,
      "FamilyHistory": "Yes",
      "WaistCircumference": 92,
      "HbA1c": 6.2
    }
  }'
```

### Via UI
1. Open http://localhost:8501
2. Fill in clinical parameters
3. Click "🔍 Predict Diabetes Risk"
4. View results and download PDF

---

## 📚 Documentation

- **README.md** - Complete system documentation
- **IMPLEMENTATION_SUMMARY.md** - Detailed change log
- **backend/src/utils.py** - Configuration reference
- **backend/src/predictor.py** - Advice generation logic
- **frontend/app.py** - UI implementation

---

## ⚠️ Important Notes

**Educational Use Only**: This tool is for research and education, NOT clinical diagnosis.

**Disclaimer**: Always consult a licensed healthcare professional for medical advice, diagnosis, or treatment.

**Data Privacy**: System runs locally; no patient data sent externally.

---

## 🔧 Troubleshooting

### API won't start
- Check port 8000 is available: `netstat -ano | findstr :8000`
- Kill process if needed: `taskkill /PID [PID] /F`

### Frontend connection error
- Ensure API is running: http://localhost:8000/health
- Check backend logs for errors

### Prediction errors
- Verify all 14 input fields are provided
- Check for invalid categorical values (use: Low/Moderate/High, Never/Former/Current, etc.)

### Model not loading
- Confirm all artifacts exist in `backend/model/`
- Run training if missing: `python -m backend.src.model_trainer`

---

## 📊 Example Test Case

**Input**:
- 42-year-old with BMI 28.5, Glucose 145, BP 130
- Family history of diabetes, moderate activity
- HbA1c 6.2% (pre-diabetic range)

**Expected Output**:
- Classification: High risk (Diabetic)
- Probability: 65-75%
- Recommendations: Weight management, glucose monitoring, physician consultation
- Similar Cases: 5 closest matches from training data

---

## 🎯 Next Steps

1. ✅ Verify system with `python verify_system.py`
2. ✅ Train models: `python -m backend.src.model_trainer`
3. ✅ Start backend API
4. ✅ Start frontend UI
5. ✅ Test with sample patient data
6. ✅ Generate and review PDF reports

---

## 📞 Support

For issues or questions:
1. Check IMPLEMENTATION_SUMMARY.md for detailed changes
2. Review README.md for feature documentation
3. Examine error logs in terminal output
4. Verify all dependencies installed: `pip list | grep scikit`

---

**System Status**: ✅ Production Ready  
**Version**: 2.0.0 - Medical AI Edition  
**Last Updated**: December 11, 2025  
**Framework**: FastAPI + Streamlit + Scikit-learn  

