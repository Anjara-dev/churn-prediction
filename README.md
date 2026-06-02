# 📊 Application de Prédiction du Churn Client

## 🎯 Vue d'ensemble

Ce projet développe une **application intelligente de prédiction du churn client** (taux d'attrition). Il utilise deux modèles de machine learning pour prévoir si un client est susceptible de quitter un service donné.

Le projet comprend :
- **Un script d'entraînement** (`churn.py`) qui crée et évalue deux modèles prédictifs
- **Une interface web** (`app.py`) basée sur Streamlit pour faire des prédictions interactives
- **Un dataset d'entraînement** contenant les données clients avec leur statut de churn

---

## 🛠️ Technologie & Dépendances

### Stack Technique
- **Python 3.x** - Langage de programmation principal
- **Pandas** - Manipulation et analyse des données
- **Scikit-learn** - Bibliothèque de machine learning
- **Streamlit** - Framework pour l'interface web
- **Matplotlib** - Visualisation des graphiques
- **Joblib** - Sérialisation et sauvegarde des modèles

### Installation des dépendances

```bash
pip install -r requirements.txt
```

---

## 📁 Structure du projet

```
churn/
├── app.py                    # Interface Streamlit (application web)
├── churn.py                  # Script d'entraînement des modèles
├── dataset_churn.csv         # Dataset d'entraînement
├── requirements.txt          # Dépendances Python
├── logistic_model.joblib     # Modèle Logistic Regression (généré)
├── rf_model.joblib           # Modèle Random Forest (généré)
├── scaler.joblib             # Scaler pour normalisation (généré)
├── .gitignore                # Fichiers ignorés par Git
└── README.md                 # Ce fichier
```

---

## 🔧 Comment utiliser

### Étape 1 : Entraîner les modèles

Exécutez le script d'entraînement pour créer les modèles prédictifs :

```bash
python churn.py
```

**Ce que fait ce script :**
1. ✅ Charge le dataset (`dataset_churn.csv`)
2. ✅ Prépare les données (supprime les colonnes inutiles comme `client_id`)
3. ✅ Divise les données en ensemble d'entraînement (70%) et de test (30%)
4. ✅ Normalise les données avec `StandardScaler`
5. ✅ Entraîne deux modèles :
   - **Logistic Regression** (modèle linéaire avec données normalisées)
   - **Random Forest** (ensemble d'arbres décisionnels)
6. ✅ Évalue les performances (AUC, rapport de classification)
7. ✅ Sauvegarde les modèles en fichiers `.joblib`

**Sortie attendue :**
```
Aperçu des données : ...
📊 Logistic Regression
             precision    recall  f1-score   support
           0       0.80      0.85      0.82       300
           1       0.75      0.68      0.71       200
    accuracy                           0.78       500
       macro avg       0.77      0.76      0.77       500
    weighted avg       0.78      0.78      0.78       500
AUC : 0.85

🌳 Random Forest
[Résultats similaires avec performances généralement meilleures]
AUC : 0.88

✅ Modèles sauvegardés avec succès !
```

---

### Étape 2 : Lancer l'interface de prédiction

Une fois les modèles entraînés, démarrez l'application Streamlit :

```bash
streamlit run app.py
```

L'application s'ouvre dans votre navigateur à l'adresse `http://localhost:8501`

---

## 📱 Interface de l'application

### Côté gauche : Formulaire de saisie

Entrez les informations du client :

| Champ | Description | Exemple |
|-------|-------------|---------|
| **Âge** | Âge du client (18-100) | 35 ans |
| **Ancienneté (mois)** | Durée depuis l'inscription (0-120 mois) | 24 mois |
| **Connexions (30 derniers jours)** | Nombre d'accès récents | 15 fois |
| **Tickets support** | Nombre de tickets ouverts | 2 tickets |
| **Revenu mensuel** | Revenu mensuel estimé | 70 unités |

Cliquez sur le bouton **🔮 Prédire le Churn** pour obtenir une prédiction.

### Côté droit : Graphique d'importance

Affiche **l'importance relative de chaque critère** dans la décision du modèle Random Forest :
- Les barres les plus longues = critères les plus influents
- Aide à comprendre pourquoi le modèle prédit un départ ou une rétention

### Résultat de la prédiction

Le modèle affiche :

```
💡 Résultat de l'analyse :
⚠️ Risque élevé ! Le client risque de partir. (Probabilité : 75.2%)
```

ou

```
💡 Résultat de l'analyse :
✅ Client stable. Risque de départ faible. (Probabilité : 15.8%)
```

La **probabilité** indique le degré de confiance de la prédiction.

---

## 🤖 Modèles Machine Learning

### 1. Logistic Regression

**Type :** Modèle linéaire de classification binaire

**Caractéristiques :**
- Simple et interprétable
- Rapide à entraîner
- Fonctionne bien sur données normalisées
- Produit probabilités calibrées (0 à 1)

**Utilisation :** Prédictions rapides, modèle de référence

**Paramètres :** `solver="liblinear"`

---

### 2. Random Forest

**Type :** Ensemble d'arbres décisionnels (Ensemble Learning)

**Caractéristiques :**
- Plus puissant pour capturer les relations non-linéaires
- Résistant au surapprentissage
- Fournit l'importance des variables
- Généralement plus précis que la Logistic Regression

**Utilisation :** Prédictions principales dans l'interface

**Paramètres :** `n_estimators=200` (200 arbres), `random_state=42` (reproductibilité)

---

## 📊 Métriques d'évaluation

### Accuracy (Exactitude)
Pourcentage de prédictions correctes sur l'ensemble de test.
- Exemple : 78% → 78 clients sur 100 sont correctement classés

### Precision (Précision)
Parmi les clients prédits comme "partants", combien le sont réellement.
- Exemple : 75% → 3 clients sur 4 identifiés comme partants partiront vraiment

### Recall (Sensibilité)
Parmi les clients qui partiront vraiment, combien le modèle détecte.
- Exemple : 68% → Le modèle détecte 68% des vrais partants

### AUC-ROC
Score global (0 à 1) : plus la valeur est proche de 1, meilleur est le modèle.
- Exemple : 0.88 → Très bon modèle

---

## 🔄 Flux de données

```
dataset_churn.csv
      ↓
  churn.py (entraînement)
      ↓
  [Modèles + Scaler]
      ↓
   app.py (interface web)
      ↓
  [Saisie utilisateur] → Prédiction → Résultat
```

---

## 🐛 Troubleshooting

### Erreur : "Fichiers modèles introuvables"

**Solution :** Vous devez d'abord entraîner les modèles :
```bash
python churn.py
```

### Erreur : "Module not found"

**Solution :** Installez les dépendances :
```bash
pip install -r requirements.txt
```

### L'application Streamlit ne s'ouvre pas

**Solution :** Vérifiez que Streamlit est installé et exécutez :
```bash
streamlit run app.py --logger.level=debug
```

---

## 🚀 Améliorations possibles

- [ ] Ajouter la validation croisée (cross-validation) pour une meilleure évaluation
- [ ] Implémenter l'hyperparamétrage avec GridSearchCV ou RandomizedSearchCV
- [ ] Ajouter plus de modèles (XGBoost, Gradient Boosting)
- [ ] Créer une page de suivi des prédictions historiques
- [ ] Implémenter le réentraînement automatique des modèles
- [ ] Ajouter des tests unitaires
- [ ] Déployer l'application sur le cloud (Heroku, AWS, Hugging Face Spaces)
- [ ] Implémenter le contrôle de version des modèles

---

## 📝 Dataset

Le fichier `dataset_churn.csv` contient :

| Colonne | Description |
|---------|------------|
| `client_id` | Identifiant unique du client |
| `age` | Âge du client |
| `anciennete_mois` | Ancienneté en mois |
| `connexions_30j` | Nombre de connexions dans les 30 derniers jours |
| `tickets_support` | Nombre de tickets support ouverts |
| `revenu_mensuel` | Revenu mensuel estimé |
| `churn` | **Cible** : 1 = client parti, 0 = client resté |

---

## 👨‍💻 Auteur

Projet de prédiction du churn client avec Streamlit

---

## 📜 Licence

À définir selon vos préférences.

---

## ❓ Questions & Support

Pour toute question sur le projet, consultez le code ou réexécutez `python churn.py` pour voir les détails d'entraînement.

