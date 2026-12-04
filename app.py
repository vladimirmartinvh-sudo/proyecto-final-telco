import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Telco ML Predictor", page_icon="📡", layout="wide")

@st.cache_resource
def cargar_modelos():
    clf = joblib.load("modelos/modelo_clasificacion_churn.pkl")
    reg = joblib.load("modelos/modelo_regresion_monthly.pkl")
    return clf, reg

@st.cache_data
def cargar_datos():
    df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    return df.dropna(subset=["TotalCharges"]).drop(columns=["customerID"])

clf_model, reg_model = cargar_modelos()
df = cargar_datos()

st.title("📡 Predicción de Abandono (Churn) y Tarifa Mensual - Telco")
st.markdown("Proyecto Final de Machine Learning: **Clasificación (LogisticRegression)** y **Regresión (LinearRegression)**.")

tab1, tab2, tab3 = st.tabs([
    "🔮 Clasificación: Riesgo de Fuga (Churn)",
    "💵 Regresión: Estimador de Tarifa Mensual",
    "📊 Resumen y Métricas"
])

def formulario_cliente(prefix, incluir_cargos=True):
    col1, col2, col3 = st.columns(3)
    with col1:
        gender = st.selectbox("Género", ["Female", "Male"], key=f"{prefix}_gender")
        senior = st.selectbox("Adulto Mayor (SeniorCitizen)", [0, 1], format_func=lambda x: "Sí" if x == 1 else "No", key=f"{prefix}_senior")
        partner = st.selectbox("Tiene pareja (Partner)", ["Yes", "No"], key=f"{prefix}_partner")
        dependents = st.selectbox("Tiene dependientes", ["No", "Yes"], key=f"{prefix}_dep")
        tenure = st.slider("Antigüedad (meses)", 1, 72, 12, key=f"{prefix}_tenure")
        contract = st.selectbox("Tipo de contrato", ["Month-to-month", "One year", "Two year"], key=f"{prefix}_contract")
    with col2:
        phone = st.selectbox("Servicio telefónico", ["Yes", "No"], key=f"{prefix}_phone")
        multi = st.selectbox("Múltiples líneas", ["No", "Yes", "No phone service"], key=f"{prefix}_multi")
        internet = st.selectbox("Servicio de Internet", ["Fiber optic", "DSL", "No"], key=f"{prefix}_net")
        sec = st.selectbox("Seguridad online", ["No", "Yes", "No internet service"], key=f"{prefix}_sec")
        backup = st.selectbox("Respaldo online", ["No", "Yes", "No internet service"], key=f"{prefix}_bkp")
        device = st.selectbox("Protección de dispositivo", ["No", "Yes", "No internet service"], key=f"{prefix}_dev")
    with col3:
        tech = st.selectbox("Soporte técnico", ["No", "Yes", "No internet service"], key=f"{prefix}_tech")
        tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"], key=f"{prefix}_tv")
        movies = st.selectbox("Streaming Películas", ["No", "Yes", "No internet service"], key=f"{prefix}_mov")
        paperless = st.selectbox("Facturación electrónica", ["Yes", "No"], key=f"{prefix}_pap")
        payment = st.selectbox(
            "Método de pago",
            ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
            key=f"{prefix}_pay"
        )
        datos = {
            "gender": gender, "SeniorCitizen": senior, "Partner": partner,
            "Dependents": dependents, "tenure": tenure, "PhoneService": phone,
            "MultipleLines": multi, "InternetService": internet, "OnlineSecurity": sec,
            "OnlineBackup": backup, "DeviceProtection": device, "TechSupport": tech,
            "StreamingTV": tv, "StreamingMovies": movies, "Contract": contract,
            "PaperlessBilling": paperless, "PaymentMethod": payment
        }
        if incluir_cargos:
            monthly = st.number_input("Cargo mensual ($)", 18.0, 125.0, 70.0, step=1.0, key=f"{prefix}_mc")
            total = st.number_input("Cargo total acumulado ($)", 18.0, 9000.0, float(monthly * tenure), step=10.0, key=f"{prefix}_tc")
            datos["MonthlyCharges"] = monthly
            datos["TotalCharges"] = total
    return pd.DataFrame([datos])

with tab1:
    st.subheader("Predicción de Abandono de Cliente (Churn)")
    entrada_clf = formulario_cliente("clf", incluir_cargos=True)
    if st.button("Predecir Riesgo de Fuga", type="primary"):
        prob = clf_model.predict_proba(entrada_clf)[0][1]
        pred = clf_model.predict(entrada_clf)[0]
        if pred == 1:
            st.error(f"⚠️ Alto riesgo de abandono (Churn = SÍ) — Probabilidad estimada: **{prob*100:.1f}%**")
        else:
            st.success(f"✅ Cliente estable (Churn = NO) — Probabilidad de fuga: **{prob*100:.1f}%**")

with tab2:
    st.subheader("Estimación de Tarifa Mensual según Paquete de Servicios")
    entrada_reg = formulario_cliente("reg", incluir_cargos=False)
    if st.button("Estimar Tarifa Mensual", type="primary"):
        pred_tarifa = reg_model.predict(entrada_reg)[0]
        st.info(f"💵 Tarifa mensual estimada para este perfil: **${pred_tarifa:.2f} USD/mes**")

with tab3:
    st.subheader("Resumen del Dataset y Comparativa de Modelos")
    c1, c2, c3 = st.columns(3)
    c1.metric("Registros limpios", f"{len(df):,}")
    c2.metric("Tasa global de Churn", f"{(df['Churn'] == 'Yes').mean()*100:.2f}%")
    c3.metric("Tarifa mensual promedio", f"${df['MonthlyCharges'].mean():.2f}")

    st.markdown("**Clasificación (Target: Churn)**")
    st.dataframe(pd.DataFrame([
        {"Modelo": "LogisticRegression (Ganador)", "Accuracy": 0.8045, "Precision": 0.6505, "Recall": 0.5722, "F1-Score": 0.6088, "ROC-AUC": 0.8361},
        {"Modelo": "RandomForestClassifier", "Accuracy": 0.7896, "Precision": 0.6327, "Recall": 0.4973, "F1-Score": 0.5569, "ROC-AUC": 0.8328},
    ]), use_container_width=True)

    st.markdown("**Regresión (Target: MonthlyCharges)**")
    st.dataframe(pd.DataFrame([
        {"Modelo": "LinearRegression (Ganador)", "MAE ($)": 0.7835, "MSE": 1.0794, "RMSE ($)": 1.0390, "R²": 0.9988},
        {"Modelo": "RandomForestRegressor", "MAE ($)": 0.9088, "MSE": 1.5186, "RMSE ($)": 1.2323, "R²": 0.9983},
    ]), use_container_width=True)