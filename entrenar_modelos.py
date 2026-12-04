import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, classification_report, ConfusionMatrixDisplay, RocCurveDisplay
)

# Configuración visual (estilo de clase)
AZUL, NARANJA, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
TINTA, GRIS = "#0b0b0b", "#52514e"

plt.rcParams.update({
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "grid.alpha": 0.25,
    "axes.axisbelow": True,
    "axes.titlesize": 12,
    "axes.labelcolor": GRIS,
    "xtick.color": GRIS,
    "ytick.color": GRIS,
    "figure.dpi": 110
})

os.makedirs("modelos", exist_ok=True)
os.makedirs("graficos", exist_ok=True)

# 1. Carga y preprocesamiento
df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")
print("Dimensiones iniciales:", df.shape)

df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
print("Nulos detectados en TotalCharges:", df["TotalCharges"].isnull().sum())

df = df.dropna(subset=["TotalCharges"]).reset_index(drop=True)
df = df.drop(columns=["customerID"])
print("Dimensiones tras limpieza:", df.shape)

# 2. Gráficos EDA
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")

churn_contrato = df.groupby("Contract")["Churn"].apply(lambda s: (s == "Yes").mean() * 100).sort_values(ascending=False)
barras = axes[0].bar(churn_contrato.index, churn_contrato.values, color=[NARANJA, AZUL, AQUA], width=0.55)
axes[0].bar_label(barras, labels=[f"{v:.1f}%" for v in churn_contrato.values], padding=3, color=TINTA)
axes[0].set_title("TASA DE ABANDONO (CHURN) POR CONTRATO", loc="left", color=TINTA)
axes[0].set_ylabel("% de clientes que abandonan")
axes[0].set_ylim(0, 55)

corr = df[["tenure", "MonthlyCharges", "TotalCharges"]].corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap="Blues", ax=axes[1], cbar=False)
axes[1].set_title("CORRELACIÓN DE VARIABLES NUMÉRICAS", loc="left", color=TINTA)

plt.savefig("graficos/01_eda_telco.png", dpi=150)
plt.close()

# 3. MODELOS DE CLASIFICACIÓN (Target: Churn)
X_clf = df.drop(columns=["Churn"])
y_clf = df["Churn"].map({"Yes": 1, "No": 0})

num_cols_clf = ["tenure", "MonthlyCharges", "TotalCharges"]
cat_cols_clf = [c for c in X_clf.columns if c not in num_cols_clf]

prep_clf = ColumnTransformer([
    ("num", StandardScaler(), num_cols_clf),
    ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), cat_cols_clf)
])

Xc_train, Xc_test, yc_train, yc_test = train_test_split(
    X_clf, y_clf, test_size=0.2, random_state=42, stratify=y_clf
)

modelos_clf = {
    "LogisticRegression": Pipeline([("prep", prep_clf), ("model", LogisticRegression(max_iter=1000, random_state=42))]),
    "RandomForestClassifier": Pipeline([("prep", prep_clf), ("model", RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42))])
}

resultados_clf = []
for nombre, pipe in modelos_clf.items():
    pipe.fit(Xc_train, yc_train)
    y_pred = pipe.predict(Xc_test)
    y_prob = pipe.predict_proba(Xc_test)[:, 1]
    resultados_clf.append({
        "Modelo": nombre,
        "Accuracy": accuracy_score(yc_test, y_pred),
        "Precision": precision_score(yc_test, y_pred),
        "Recall": recall_score(yc_test, y_pred),
        "F1-Score": f1_score(yc_test, y_pred),
        "ROC-AUC": roc_auc_score(yc_test, y_prob)
    })
    print(f"\n=== Classification Report: {nombre} ===")
    print(classification_report(yc_test, y_pred, target_names=["No Churn", "Churn"]))

print("\nComparativa Clasificación:\n", pd.DataFrame(resultados_clf).round(4))

# Panel 1x3 Clasificación (Ganador: LogisticRegression)
mejor_clf = modelos_clf["LogisticRegression"]
yc_pred_win = mejor_clf.predict(Xc_test)
yc_prob_win = mejor_clf.predict_proba(Xc_test)[:, 1]

fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), layout="constrained")
ConfusionMatrixDisplay.from_predictions(yc_test, yc_pred_win, display_labels=["No", "Yes"], cmap="Blues", ax=axes[0], colorbar=False)
axes[0].set_title("Matriz de Confusión (LogReg)")

RocCurveDisplay.from_predictions(yc_test, yc_prob_win, ax=axes[1])
axes[1].plot([0, 1], [0, 1], linestyle="--", color="red", label="Azar (AUC = 0.50)")
axes[1].legend()
axes[1].set_title("Curva ROC (LogReg)")

feature_names_clf = mejor_clf.named_steps["prep"].get_feature_names_out()
coefs = np.abs(mejor_clf.named_steps["model"].coef_[0])
top_idx = np.argsort(coefs)[-10:]
axes[2].barh([feature_names_clf[i].replace("num__", "").replace("cat__", "") for i in top_idx], coefs[top_idx], color=AZUL)
axes[2].set_title("Top 10 Variables Más Influyentes")
axes[2].set_xlabel("|Coeficiente estandarizado|")

plt.savefig("graficos/02_evaluacion_clasificacion.png", dpi=150)
plt.close()

# 4. MODELOS DE REGRESIÓN (Target: MonthlyCharges)
X_reg = df.drop(columns=["MonthlyCharges", "TotalCharges", "Churn"])
y_reg = df["MonthlyCharges"]

num_cols_reg = ["tenure"]
cat_cols_reg = [c for c in X_reg.columns if c not in num_cols_reg]

prep_reg = ColumnTransformer([
    ("num", StandardScaler(), num_cols_reg),
    ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), cat_cols_reg)
])

Xr_train, Xr_test, yr_train, yr_test = train_test_split(
    X_reg, y_reg, test_size=0.2, random_state=42
)

modelos_reg = {
    "LinearRegression": Pipeline([("prep", prep_reg), ("model", LinearRegression())]),
    "RandomForestRegressor": Pipeline([("prep", prep_reg), ("model", RandomForestRegressor(n_estimators=200, max_depth=10, random_state=42))])
}

resultados_reg = []
for nombre, pipe in modelos_reg.items():
    pipe.fit(Xr_train, yr_train)
    y_pred = pipe.predict(Xr_test)
    mse = mean_squared_error(yr_test, y_pred)
    resultados_reg.append({
        "Modelo": nombre,
        "MAE": mean_absolute_error(yr_test, y_pred),
        "MSE": mse,
        "RMSE": np.sqrt(mse),
        "R2": r2_score(yr_test, y_pred)
    })

print("\nComparativa Regresión:\n", pd.DataFrame(resultados_reg).round(4))

# Panel 1x3 Regresión (Ganador: LinearRegression)
mejor_reg = modelos_reg["LinearRegression"]
yr_pred_win = mejor_reg.predict(Xr_test)
residuales = yr_test - yr_pred_win

fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), layout="constrained")
axes[0].scatter(yr_test, yr_pred_win, alpha=0.4, color=AZUL, s=18)
axes[0].plot([yr_test.min(), yr_test.max()], [yr_test.min(), yr_test.max()], "r--", linewidth=1.8)
axes[0].set_title("Real vs. Predicho (LinearReg)")
axes[0].set_xlabel("MonthlyCharges Real ($)")
axes[0].set_ylabel("MonthlyCharges Predicho ($)")

axes[1].scatter(yr_pred_win, residuales, alpha=0.4, color=NARANJA, s=18)
axes[1].axhline(0, color="red", linestyle="--", linewidth=1.5)
axes[1].set_title("Análisis de Residuales")
axes[1].set_xlabel("Predicho ($)")
axes[1].set_ylabel("Residual (Real - Predicho)")

feature_names_reg = mejor_reg.named_steps["prep"].get_feature_names_out()
coefs_reg = np.abs(mejor_reg.named_steps["model"].coef_)
top_idx_reg = np.argsort(coefs_reg)[-10:]
axes[2].barh([feature_names_reg[i].replace("num__", "").replace("cat__", "") for i in top_idx_reg], coefs_reg[top_idx_reg], color=AQUA)
axes[2].set_title("Top 10 Variables Más Influyentes")
axes[2].set_xlabel("|Impacto en tarifa mensual ($)|")

plt.savefig("graficos/03_evaluacion_regresion.png", dpi=150)
plt.close()

# 5. Guardar modelos ganadores
joblib.dump(mejor_clf, "modelos/modelo_clasificacion_churn.pkl")
joblib.dump(mejor_reg, "modelos/modelo_regresion_monthly.pkl")
print("\nListo: modelos guardados en /modelos/ y gráficos en /graficos/")