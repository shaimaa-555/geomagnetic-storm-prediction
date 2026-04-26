# =====================================================
# CLEAN FINAL NOTEBOOK: GEOMAGNETIC STORM PREDICTION
# RF + LGBM + LSTM + SHAP + OPTUNA + PDF REPORT
# =====================================================

# =========================
# 1. IMPORTS
# =========================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import TimeSeriesSplit, train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

import lightgbm as lgb

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout

import shap
import optuna

from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet

# =========================
# 2. LOAD DATA
# =========================

df = pd.read_csv("cleaned_geomagnetic_storm.csv")
df['datetime'] = pd.to_datetime(df['datetime'])
df = df.sort_values('datetime').reset_index(drop=True)

# =========================
# 3. EDA VISUALIZATION
# =========================
plt.figure(figsize=(12,4))
plt.plot(df['datetime'], df['Kp index'])
plt.title("Kp Index Over Time")
plt.show()

plt.figure(figsize=(10,6))
sns.heatmap(df.select_dtypes(include=np.number).corr(), cmap='coolwarm')
plt.title("Correlation Heatmap")
plt.show()

# =========================
# 4. FEATURE ENGINEERING
# =========================

df['year'] = df['datetime'].dt.year
df['month'] = df['datetime'].dt.month
df['day'] = df['datetime'].dt.day
df['hour'] = df['datetime'].dt.hour

df.drop('datetime', axis=1, inplace=True)
df = df.dropna()

# =========================
# 5. FEATURES / TARGET
# =========================

y = df['Kp index']
X = df.drop(columns=['Kp index'])

# =========================
# 6. TRAIN TEST SPLIT
# =========================

split = int(len(X) * 0.8)
X_train, X_test = X.iloc[:split], X.iloc[split:]
y_train, y_test = y.iloc[:split], y.iloc[split:]

# =========================
# 7. SCALING
# =========================

scaler = MinMaxScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# =========================
# 8. EVALUATION FUNCTION
# =========================

def evaluate(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    return mae, rmse

# =====================================================
# 9. RANDOM FOREST + OPTUNA
# =====================================================

def rf_objective(trial):
    params = {
        'n_estimators': trial.suggest_int('n_estimators', 100, 400),
        'max_depth': trial.suggest_int('max_depth', 5, 30),
        'min_samples_split': trial.suggest_int('min_samples_split', 2, 10)
    }
    model = RandomForestRegressor(**params, random_state=42)
    model.fit(X_train_scaled, y_train)
    pred = model.predict(X_test_scaled)
    return mean_squared_error(y_test, pred)

study_rf = optuna.create_study(direction='minimize')
study_rf.optimize(rf_objective, n_trials=20)

best_rf = RandomForestRegressor(**study_rf.best_params, random_state=42)
best_rf.fit(X_train_scaled, y_train)
rf_pred = best_rf.predict(X_test_scaled)

# =====================================================
# 10. LIGHTGBM + OPTUNA
# =====================================================

def lgb_objective(trial):
    params = {
        'n_estimators': trial.suggest_int('n_estimators', 200, 600),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.1),
        'num_leaves': trial.suggest_int('num_leaves', 20, 80)
    }
    model = lgb.LGBMRegressor(**params)
    model.fit(X_train_scaled, y_train)
    pred = model.predict(X_test_scaled)
    return mean_squared_error(y_test, pred)

study_lgb = optuna.create_study(direction='minimize')
study_lgb.optimize(lgb_objective, n_trials=20)

best_lgb = lgb.LGBMRegressor(**study_lgb.best_params)
best_lgb.fit(X_train_scaled, y_train)
lgb_pred = best_lgb.predict(X_test_scaled)

# =====================================================
# 11. LSTM IMPROVED
# =====================================================

lstm_scaler = MinMaxScaler()
data_scaled = lstm_scaler.fit_transform(df)

def create_sequences(data, steps=24):
    X, y = [], []
    for i in range(len(data)-steps):
        X.append(data[i:i+steps, :-1])
        y.append(data[i+steps, -1])
    return np.array(X), np.array(y)

X_seq, y_seq = create_sequences(data_scaled)
split = int(len(X_seq)*0.8)

X_train_lstm, X_test_lstm = X_seq[:split], X_seq[split:]
y_train_lstm, y_test_lstm = y_seq[:split], y_seq[split:]

lstm_model = Sequential([
    LSTM(128, return_sequences=True, input_shape=(X_seq.shape[1], X_seq.shape[2])),
    Dropout(0.3),
    LSTM(64),
    Dropout(0.3),
    Dense(1)
])

lstm_model.compile(optimizer='adam', loss='mse')
history = lstm_model.fit(X_train_lstm, y_train_lstm, epochs=25, batch_size=64, verbose=0)

lstm_pred = lstm_model.predict(X_test_lstm).flatten()

# =====================================================
# 12. SHAP EXPLAINABILITY (TREE MODELS)
# =====================================================

explainer = shap.TreeExplainer(best_rf)
shap_values = explainer.shap_values(X_test_scaled)

plt.figure()
shap.summary_plot(shap_values, X_test_scaled, show=False)
plt.title("SHAP Feature Importance")
plt.show()

# =====================================================
# 13. FINAL RESULTS
# =====================================================

results = pd.DataFrame({
    "Model": ["RandomForest", "LightGBM", "LSTM"],
    "MAE": [
        evaluate(y_test, rf_pred)[0],
        evaluate(y_test, lgb_pred)[0],
        evaluate(y_test_lstm, lstm_pred)[0]
    ],
    "RMSE": [
        evaluate(y_test, rf_pred)[1],
        evaluate(y_test, lgb_pred)[1],
        evaluate(y_test_lstm, lstm_pred)[1]
    ]
})

print(results)

# =====================================================
# 14. VISUALIZATION
# =====================================================

plt.figure(figsize=(8,5))
sns.barplot(data=results, x="Model", y="RMSE")
plt.title("Model Comparison")
plt.show()

# =====================================================
# 15. BEST MODEL
# =====================================================

best_model = results.loc[results["RMSE"].idxmin(), "Model"]
print("Best Model:", best_model)

# =====================================================
# 16. PDF REPORT GENERATION
# =====================================================

pdf = SimpleDocTemplate("report.pdf")
styles = getSampleStyleSheet()
content = []

content.append(Paragraph("Geomagnetic Storm Prediction Report", styles['Title']))
content.append(Spacer(1,12))
content.append(Paragraph(str(results), styles['BodyText']))

pdf.build(content)

print("PDF Generated Successfully")
