# 1) Importation des librairies
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score
import joblib
# 2) Charger les données
df = pd.read_csv("dataset_churn.csv")
print("Aperçu des données :\n", df.head())

# 3) Préparer les données
X = df.drop(columns=["client_id", "churn"])
y = df["churn"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, stratify=y, random_state=42
)

# Normalisation pour Logistic Regression
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 4) Modèle Logistic Regression
log_model = LogisticRegression(solver="liblinear")
log_model.fit(X_train_scaled, y_train)
y_pred_log = log_model.predict(X_test_scaled)
print("\n📊 Logistic Regression")
print(classification_report(y_test, y_pred_log))
print("AUC :", roc_auc_score(y_test, log_model.predict_proba(X_test_scaled)[:,1]))

# 5) Modèle Random Forest
rf_model = RandomForestClassifier(n_estimators=200, random_state=42)
rf_model.fit(X_train, y_train)
y_pred_rf = rf_model.predict(X_test)
print("\n🌳 Random Forest")
print(classification_report(y_test, y_pred_rf))
print("AUC :", roc_auc_score(y_test, rf_model.predict_proba(X_test)[:,1]))

# 6) Importance des variables
feat_imp = pd.Series(rf_model.feature_importances_, index=X.columns).sort_values(ascending=False)
print("\nImportance des variables :\n", feat_imp)

# 7) Sauvegarde des modèles
joblib.dump(log_model, "logistic_model.joblib")
joblib.dump(rf_model, "rf_model.joblib")
joblib.dump(scaler, "scaler.joblib")

print("\n✅ Modèles sauvegardés avec succès !")