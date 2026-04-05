# 🏡 Prédicteur de Gamme de Prix Immobilier (Snowflake MLOps)

**Évaluation Data Engineering & Machine Learning**  
**Groupe :** SAMEDY Jeff,LIMA Kodzo, BRINKMAN Jade  

---

## 🎯 Aperçu du projet

Objectif : prédire si une maison appartient à la tranche de prix **Standard** (≤ médiane) ou **Supérieure** (> médiane), à partir de ses caractéristiques (surface, chambres, équipements, etc.).

Le pipeline complet est exécuté directement dans **Snowflake**, sans export des données.

---

## Choix de l'approche : Classification binaire

Le dataset comporte une variable cible continue (`price`). Deux approches étaient possibles :

| Approche | Description | Métriques |
|----------|-------------|-----------|
| Régression | Prédire la valeur exacte du prix | RMSE, MAE, R² |
| **Classification** | **Classer le bien en gamme Standard ou Supérieure** | **Accuracy, Precision, Recall, F1** |

Nous avons retenu la **classification binaire** pour les raisons suivantes :
- Le besoin métier est d'identifier si un bien est « haut de gamme » ou non, pas de prédire un prix exact
- Les métriques demandées dans les consignes (Accuracy, Precision, Recall) sont des métriques de classification
- Le résultat est plus directement exploitable par les utilisateurs métier dans l'application Streamlit

La variable cible `PRICE_CLASS` est définie comme :
- **0** = prix ≤ médiane (gamme Standard)
- **1** = prix > médiane (gamme Supérieure)

---
## 🚀 Reproduire le projet dans Snowflake

### 1. Prérequis

Pour exécuter ce projet, vous devez disposer :

- d’un compte Snowflake actif
- d’un Warehouse actif
- des droits de création (STAGE, TABLE, MODEL)
- des packages Python installés dans le notebook :
  - snowflake-ml-python
  - scikit-learn
  - xgboost
  - pandas
  - numpy

---

### 2. Importer le notebook

1. Ouvrir Snowflake
2. Aller dans **Notebooks**
3. Importer le fichier :  
   `notebook/snowflake_notebook.ipynb`
4. Attacher un Warehouse
5. Exécuter les cellules **dans l’ordre**

---

### 3. Exécution du pipeline

Le notebook réalise automatiquement :

1. Ingestion depuis S3
2. Création de la table `HOUSE_PRICES`
3. Préparation des données
4. Entraînement du modèle
5. Enregistrement dans le Model Registry (version v5)
6. Inférence sur de nouvelles données

---

### 4. Vérifications attendues

Après exécution :

- Table créée : `HOUSE_PRICES`
- Table prédictions : `HOUSE_PRICES_PREDICTIONS`
- Modèle disponible dans le Model Registry :  
  `house_price_classifier (v5)`

---
### 5. Points d’attention

- La cellule d’enregistrement du modèle supprime puis recrée la version `v5` si elle existe déjà
- En cas d’erreur :
  - vérifier les droits Snowflake (création/suppression de modèles)
  - vérifier l’accès au bucket S3
- Si la suppression de `v5` échoue (version par défaut ou droits insuffisants), l’enregistrement du modèle peut échouer
- Le projet dépend de l’environnement Snowflake et ne s’exécute pas localement sans adaptation

## 🛠️ Architecture & technologies

- **Stockage :** Amazon S3  
- **Plateforme :** Snowflake  
- **Data Engineering :** Snowpark, Pandas  
- **Machine Learning :** Scikit-learn, XGBoost  
- **MLOps :** Snowflake Model Registry  
- **Interface :** Streamlit (dans Snowflake)

---

## ⚙️ Pipeline de Data Engineering

### 1. Ingestion
- Lecture depuis S3 via un **STAGE Snowflake**
- Chargement brut puis reconstruction via Pandas
- Stockage dans la table `HOUSE_PRICES`

### 2. Préparation des données
- Conversion des variables numériques (`AREA`, `BEDROOMS`, etc.)
- Encodage binaire (Yes/No → 1/0)
- Encodage de `FURNISHINGSTATUS`
- Normalisation avec `StandardScaler`

### 3. Variable cible
Création de `PRICE_CLASS` :
- 0 = prix ≤ médiane  
- 1 = prix > médiane  

---

## 🧠 Machine Learning

### Modèles testés
- Logistic Regression  
- Random Forest  
- XGBoost  

### Modèle retenu
👉 **XGBoost Classifier optimisé avec GridSearchCV**

Hyperparamètres testés :
- `n_estimators` : 50, 100  
- `max_depth` : 3, 5  
- `learning_rate` : 0.01, 0.1  

---

## 📊 Performances du modèle

- **Accuracy :** 0.87  
- **Precision :** 0.84  
- **Recall :** 0.90  

### Analyse

Le modèle présente de bonnes performances globales (accuracy 0.87).

Le recall élevé (0.90) indique une bonne capacité à détecter les biens haut de gamme, ce qui limite les faux négatifs.

La précision (0.84) est légèrement plus faible, ce qui signifie que certains biens standards sont classés à tort comme haut de gamme.

Le modèle offre un bon compromis entre détection et fiabilité.

---

## ⚠️ Limites

- Variable cible simplifiée (basée sur la médiane)
- Dataset de taille limitée
- Pas de validation sur données externes

---

## 🧪 MLOps (Model Registry)

- Modèle enregistré dans **Snowflake Model Registry**
- Version utilisée : **v5**
- Signature contrôlée via DataFrame avec noms de colonnes
- Inférence réalisée directement dans Snowflake
- Résultats stockés dans `HOUSE_PRICES_PREDICTIONS`

---

## 🖥️ Application Streamlit

Fonctionnalités :
- Saisie des caractéristiques d’un bien
- Prétraitement automatique (scaling)
- Appel du modèle `v5`
- Prédiction en temps réel

---

## 📂 Structure du dépôt

```text
MBAESG_[PROMOTION]_[CLASSE]_EVALUATION_DATAENGINEER_MLOPS
│
├── notebook/
│   └── snowflake_notebook.ipynb   # Pipeline complet Snowflake
│
├── streamlit/
│   └── app.py                    # Application Streamlit
│
├── README.md
