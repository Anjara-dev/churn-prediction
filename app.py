import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt

# Configuration de la page
st.set_page_config(page_title="Prédiction Churn", layout="wide")

st.title("📊 Application de Prédiction du Churn Client")
st.write("Cette interface utilise les modèles entraînés pour prédire le départ d'un client.")

# Séparation de la page en deux colonnes : Formulaire à gauche, Graphique à droite
col_form, col_graph = st.columns([1, 1])

with col_form:
    st.subheader("📝 Informations du client")
    
    # Formulaire basé sur les colonnes de votre dataset
    age = st.number_input("Âge", min_value=18, max_value=100, value=35)
    anciennete_mois = st.number_input("Ancienneté (mois)", min_value=0, max_value=120, value=24)
    connexions_30j = st.number_input("Connexions (30 derniers jours)", min_value=0, max_value=100, value=15)
    tickets_support = st.number_input("Tickets support ouverts", min_value=0, max_value=20, value=2)
    revenu_mensuel = st.number_input("Revenu mensuel", min_value=0, max_value=10000, value=70)

    bouton_predire = st.button("🔮 Prédire le Churn")

# Chargement des fichiers pour la prédiction et l'affichage
try:
    rf_model = joblib.load("rf_model.joblib")
    scaler = joblib.load("scaler.joblib")

    # Partie Droite : Affichage automatique de l'importance des variables
    with col_graph:
        st.subheader("🌳 Importance des critères (Random Forest)")
        features = ['age', 'anciennete_mois', 'connexions_30j', 'tickets_support', 'revenu_mensuel']
        feat_imp = pd.Series(rf_model.feature_importances_, index=features).sort_values(ascending=True)
        
        fig, ax = plt.subplots(figsize=(5, 3.5))
        feat_imp.plot(kind='barh', color='skyblue', ax=ax)
        ax.set_title("Impact sur la décision de churn")
        st.pyplot(fig)

    # Logique lors du clic sur le bouton de prédiction
    if bouton_predire:
        # Création du DataFrame avec le nom exact des colonnes
        input_data = pd.DataFrame([[age, anciennete_mois, connexions_30j, tickets_support, revenu_mensuel]], 
                                   columns=features)
        
        # Le modèle Random Forest n'a pas été entraîné avec les données scalées dans votre code
        # On utilise donc directement rf_model.predict
        prediction = rf_model.predict(input_data)[0]
        probabilite = rf_model.predict_proba(input_data)[0][1]

        st.write("---")
        st.subheader("💡 Résultat de l'analyse :")
        if prediction == 1:
            st.error(f"⚠️ **Risque élevé !** Le client risque de partir. (Probabilité : {probabilite:.1%})")
        else:
            st.success(f"✅ **Client stable.** Risque de départ faible. (Probabilité : {probabilite:.1%})")

except FileNotFoundError:
    st.error("❌ Fichiers modèles introuvables. Veuillez d'abord exécuter `python churn.py` dans le terminal.")
