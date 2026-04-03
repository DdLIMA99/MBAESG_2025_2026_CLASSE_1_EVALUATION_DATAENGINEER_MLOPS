import streamlit as st
import pandas as pd
from snowflake.snowpark.context import get_active_session
from snowflake.ml.registry import Registry
from sklearn.preprocessing import StandardScaler, LabelEncoder

st.set_page_config(page_title="House Price Predictor", layout="wide")
st.title("🏡 Prédicteur de Gamme de Prix Immobilier")
st.write("Prédit si une maison se situe dans la tranche haute du marché.")

session = get_active_session()
current_db = session.get_current_database().replace('"', '')
current_schema = session.get_current_schema().replace('"', '')

@st.cache_resource
def load_model_and_scaler():
    # Chargement des données pour recréer le scaler
    df_raw = session.table("HOUSE_PRICES").to_pandas()

    binary_cols = ['MAINROAD', 'GUESTROOM', 'BASEMENT', 'HOTWATERHEATING', 'AIRCONDITIONING', 'PREFAREA']
    for col in binary_cols:
        if col in df_raw.columns:
            df_raw[col] = df_raw[col].apply(lambda x: 1 if str(x).strip().lower() == 'yes' else 0)

    if 'FURNISHINGSTATUS' in df_raw.columns:
        le = LabelEncoder()
        df_raw['FURNISHINGSTATUS'] = le.fit_transform(df_raw['FURNISHINGSTATUS'].astype(str))

    X = df_raw.drop(['PRICE'], axis=1, errors='ignore')
    if 'PRICE_CLASS' in X.columns:
        X = X.drop(['PRICE_CLASS'], axis=1)
    X = X.apply(pd.to_numeric, errors='coerce')

    scaler = StandardScaler()
    scaler.fit(X)

    # Chargement du modèle depuis le Registry
    reg = Registry(session=session, database_name=current_db, schema_name=current_schema)
    model = reg.get_model("house_price_classifier").version("v5")

    return scaler, X.columns.tolist(), model

with st.spinner("Chargement du modèle..."):
    scaler, feature_columns, model = load_model_and_scaler()

st.subheader("Caractéristiques de la propriété")
col1, col2, col3 = st.columns(3)

with col1:
    area = st.number_input("Surface totale (m²)", min_value=10, value=150)
    bedrooms = st.slider("Nombre de chambres", 1, 10, 3)
    bathrooms = st.slider("Nombre de salles de bain", 1, 5, 2)
    stories = st.slider("Nombre d'étages", 1, 4, 1)

with col2:
    parking = st.slider("Places de parking", 0, 5, 1)
    mainroad = 1 if st.selectbox("Accès route principale ?", ["Oui", "Non"]) == "Oui" else 0
    guestroom = 1 if st.selectbox("Chambre d'amis ?", ["Oui", "Non"]) == "Oui" else 0
    basement = 1 if st.selectbox("Sous-sol ?", ["Oui", "Non"]) == "Oui" else 0

with col3:
    hotwater = 1 if st.selectbox("Chauffage eau chaude ?", ["Oui", "Non"]) == "Oui" else 0
    aircond = 1 if st.selectbox("Climatisation ?", ["Oui", "Non"]) == "Oui" else 0
    prefarea = 1 if st.selectbox("Zone privilégiée ?", ["Oui", "Non"]) == "Oui" else 0
    furnishing_dict = {"Furnished": 0, "Semi-furnished": 1, "Unfurnished": 2}
    furnishing = furnishing_dict[st.selectbox("État d'ameublement", list(furnishing_dict.keys()))]

st.divider()
if st.button("🔍 Estimer la gamme de prix"):
    input_data = [[area, bedrooms, bathrooms, stories, mainroad, guestroom,
                   basement, hotwater, aircond, parking, prefarea, furnishing]]

    df_input = pd.DataFrame(input_data, columns=feature_columns)
    df_scaled = pd.DataFrame(scaler.transform(df_input), columns=feature_columns)

    with st.spinner("Calcul en cours..."):
        try:
            snowpark_df = session.create_dataframe(df_scaled)
            result = model.run(snowpark_df, function_name="predict")
            prediction = result.to_pandas().iloc[0, -1]

            st.subheader("Résultat de l'analyse :")
            if int(prediction) == 1:
                st.success("💎 **Gamme de prix : SUPÉRIEURE** (Au-dessus de la médiane du marché)")
                st.metric("Classe prédite", "Haut de gamme")
            else:
                st.info("📊 **Gamme de prix : STANDARD** (En-dessous de la médiane du marché)")
                st.metric("Classe prédite", "Standard")

        except Exception as e:
            st.error(f"Erreur : {e}")

st.sidebar.info("Modèle actif : house_price_classifier (v5)")