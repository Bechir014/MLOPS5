"""Interface Streamlit pour tester l'API de prédiction."""

from __future__ import annotations

import os

import requests
import streamlit as st

API_URL = os.environ.get("API_URL", "http://127.0.0.1:8000").rstrip("/")

st.set_page_config(
    page_title="Prédiction des familles professionnelles",
    page_icon="📊",
    layout="centered",
)
st.title("Prédiction d'une famille professionnelle")
st.write(
    "Saisissez le profil ci-dessous. La prédiction est calculée par l'API "
    "FastAPI conteneurisée."
)

try:
    health_response = requests.get(f"{API_URL}/health", timeout=5)
    health_response.raise_for_status()
    st.success("API FastAPI disponible et modèle chargé.")
except requests.RequestException as error:
    st.error(f"API indisponible : {error}")

with st.form("profile"):
    first, second = st.columns(2)
    with first:
        age = st.number_input("Âge", min_value=16, max_value=100, value=39)
        workclass = st.selectbox(
            "Type d'emploi",
            [
                "State-gov",
                "Private",
                "Self-emp-not-inc",
                "Self-emp-inc",
                "Federal-gov",
                "Local-gov",
                "Without-pay",
                "Never-worked",
            ],
        )
        education_num = st.slider("Niveau d'études (numérique)", 1, 16, 13)
        marital_status = st.selectbox(
            "Situation matrimoniale",
            [
                "Never-married",
                "Married-civ-spouse",
                "Divorced",
                "Separated",
                "Widowed",
                "Married-spouse-absent",
                "Married-AF-spouse",
            ],
        )
        relationship = st.selectbox(
            "Situation familiale",
            [
                "Not-in-family",
                "Husband",
                "Wife",
                "Own-child",
                "Unmarried",
                "Other-relative",
            ],
        )
        race = st.selectbox(
            "Groupe démographique",
            [
                "White",
                "Black",
                "Asian-Pac-Islander",
                "Amer-Indian-Eskimo",
                "Other",
            ],
        )
        sex = st.selectbox("Sexe", ["Male", "Female"])
    with second:
        fnlwgt = st.number_input("Poids statistique", min_value=1, value=77516)
        education = st.selectbox(
            "Études",
            [
                "Bachelors",
                "HS-grad",
                "Some-college",
                "Masters",
                "Assoc-voc",
                "Assoc-acdm",
                "11th",
                "10th",
                "7th-8th",
                "9th",
                "12th",
                "5th-6th",
                "1st-4th",
                "Preschool",
                "Prof-school",
                "Doctorate",
            ],
        )
        capital_gain = st.number_input("Gain en capital", min_value=0, value=2174)
        capital_loss = st.number_input("Perte en capital", min_value=0, value=0)
        hours_per_week = st.slider("Heures travaillées par semaine", 1, 100, 40)
        native_country = st.text_input("Pays de naissance", value="United-States")
        income = st.selectbox("Revenu", ["<=50K", ">50K"])

    submitted = st.form_submit_button("Prédire la famille professionnelle")

if submitted:
    profile = {
        "age": age,
        "workclass": workclass,
        "fnlwgt": fnlwgt,
        "education": education,
        "education-num": education_num,
        "marital-status": marital_status,
        "relationship": relationship,
        "race": race,
        "sex": sex,
        "capital-gain": capital_gain,
        "capital-loss": capital_loss,
        "hours-per-week": hours_per_week,
        "native-country": native_country,
        "income": income,
    }

    try:
        response = requests.post(
            f"{API_URL}/predict",
            json=profile,
            timeout=30,
        )
        if response.ok:
            prediction = response.json()["prediction"]
            st.success(f"Famille professionnelle prédite : **{prediction}**")
        else:
            st.error(f"L'API a répondu avec le statut HTTP {response.status_code}.")
            st.json(response.json())
    except requests.RequestException as error:
        st.error(f"Impossible d'obtenir la prédiction : {error}")
