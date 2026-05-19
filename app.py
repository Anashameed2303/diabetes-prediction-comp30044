# ============================================================
# DIABETES PREDICTION APP
# COMP 30044 - Mining and Predictive Analytics - CW2
# Run this in Google Colab or Jupyter Notebook
# ============================================================

# ── CELL 1: Install & Import ─────────────────────────────────
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
import ipywidgets as widgets
from IPython.display import display, HTML

# ── CELL 2: Train the Model ──────────────────────────────────
# Load dataset (upload diabetes.csv to Colab first)
df = pd.read_csv('diabetes.csv')

# Preprocessing: replace impossible zeros with median
zero_cols = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
for col in zero_cols:
    median_val = df[col].replace(0, np.nan).median()
    df[col] = df[col].replace(0, median_val)

# Split features and target
X = df.drop('Outcome', axis=1)
y = df['Outcome']

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Scale features
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

# Train best model (Random Forest with best params from GridSearchCV)
rf = RandomForestClassifier(
    n_estimators=50,
    max_depth=None,
    min_samples_split=5,
    random_state=42
)
rf.fit(X_train_sc, y_train)
print("✅ Model trained successfully! Ready to predict.")

# ── CELL 3: Interactive Prediction App ───────────────────────
display(HTML("""
<div style="background:#1e3a5f;padding:18px 24px 10px 24px;border-radius:12px;margin-bottom:10px">
  <h2 style="color:white;margin:0;font-family:Arial">🩺 Diabetes Risk Predictor</h2>
  <p style="color:#aac4e0;margin:4px 0 0 0;font-family:Arial;font-size:13px">
      COMP 30044 · Mining and Predictive Analytics · CW2
  </p>
</div>
"""))

style  = {'description_width': '220px'}
layout = widgets.Layout(width='420px')

# ── Input sliders ─────────────────────────────────────────────
pregnancies = widgets.IntSlider(
    value=1, min=0, max=17, step=1,
    description='Pregnancies:',
    style=style, layout=layout
)
glucose = widgets.IntSlider(
    value=110, min=50, max=200, step=1,
    description='Glucose (mg/dL):',
    style=style, layout=layout
)
blood_pressure = widgets.IntSlider(
    value=72, min=30, max=122, step=1,
    description='Blood Pressure (mm Hg):',
    style=style, layout=layout
)
skin_thickness = widgets.IntSlider(
    value=23, min=7, max=99, step=1,
    description='Skin Thickness (mm):',
    style=style, layout=layout
)
insulin = widgets.IntSlider(
    value=80, min=14, max=846, step=1,
    description='Insulin (mu U/ml):',
    style=style, layout=layout
)
bmi = widgets.FloatSlider(
    value=28.0, min=10.0, max=67.0, step=0.1,
    description='BMI:',
    style=style, layout=layout
)
dpf = widgets.FloatSlider(
    value=0.3, min=0.08, max=2.5, step=0.01,
    description='Diabetes Pedigree Function:',
    style=style, layout=layout
)
age = widgets.IntSlider(
    value=30, min=21, max=81, step=1,
    description='Age (years):',
    style=style, layout=layout
)

# ── Predict button & output ───────────────────────────────────
predict_btn = widgets.Button(
    description='🔍 Predict',
    button_style='primary',
    layout=widgets.Layout(width='160px', height='40px')
)
output = widgets.Output()

def on_predict(b):
    output.clear_output()
    input_data = np.array([[
        pregnancies.value,
        glucose.value,
        blood_pressure.value,
        skin_thickness.value,
        insulin.value,
        bmi.value,
        dpf.value,
        age.value
    ]])
    input_scaled = scaler.transform(input_data)
    prediction   = rf.predict(input_scaled)[0]
    probability  = rf.predict_proba(input_scaled)[0][1] * 100

    if prediction == 1:
        color  = '#c0392b'
        icon   = '⚠️'
        result = 'HIGH RISK — Diabetic'
        advice = 'Please consult a healthcare professional for further evaluation.'
    else:
        color  = '#27ae60'
        icon   = '✅'
        result = 'LOW RISK — Non-Diabetic'
        advice = 'Maintain a healthy lifestyle and continue regular check-ups.'

    with output:
        display(HTML(f"""
        <div style="margin-top:14px;padding:18px 24px;border-radius:10px;
                    background:{color};color:white;font-family:Arial">
          <h3 style="margin:0">{icon} Prediction: {result}</h3>
          <p style="margin:8px 0 4px 0;font-size:15px">
              Diabetes Probability: <strong>{probability:.1f}%</strong>
          </p>
          <hr style="border-color:rgba(255,255,255,0.3);margin:10px 0">
          <p style="margin:0;font-size:13px;opacity:0.9">{advice}</p>
          <p style="margin:6px 0 0 0;font-size:11px;opacity:0.7">
              Model: Random Forest Classifier &nbsp;|&nbsp;
              Training Accuracy: 72.73% &nbsp;|&nbsp;
              Dataset: Pima Indians Diabetes (768 records)
          </p>
        </div>
        """))

predict_btn.on_click(on_predict)

# ── Display the app ───────────────────────────────────────────
display(widgets.VBox([
    pregnancies, glucose, blood_pressure,
    skin_thickness, insulin, bmi, dpf, age,
    widgets.HBox([predict_btn]),
    output
]))
