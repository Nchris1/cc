import datetime as dt
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split


# =========================================================
# 1. CONFIGURATION
# =========================================================

ROOT = Path(__file__).resolve().parent

MODEL_PATH = ROOT / "weights.npz"
PREPROCESSOR_PATH = ROOT / "preprocessor.joblib"
METRICS_PATH = ROOT / "metrics.json"
DATA_PATH = ROOT / "healthcare_dataset.csv"

BLUE = "#69BDEB"
BLUE_DARK = "#24618A"
NAVY = "#173B57"
GREEN = "#36A477"
RED = "#DC6262"
GREY = "#64748B"

PALETTE = [BLUE, GREEN, RED, "#A78BFA", "#F0A45D", GREY]

CAT = ["Gender", "Blood Type", "Insurance Provider",
       "Admission Type", "Medication", "Test Results"]

NUM = ["Age", "Billing Amount", "Room Number", "Stay Days",
       "Admission Year", "Admission Month", "Admission Weekday",
       "Cost Per Day"]

RAW_NUM = ["Age", "Billing Amount", "Room Number"]

FEATURES = NUM + CAT

# IMPORTANT : set_page_config doit être la première commande Streamlit
st.set_page_config(
    page_title="MediPredict",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)


# =========================================================
# 2. OUTIL HTML (évite le bug du "bloc de code")
# =========================================================
# Markdown transforme toute ligne indentée de 4 espaces et toute
# ligne vide en bloc de code / fin de bloc HTML. C'était la cause
# de l'erreur d'affichage (CSS et en-tête affichés en texte brut,
# carte de résultat sans style). Cette fonction supprime
# l'indentation et les lignes vides avant l'envoi.

def html(content: str):
    cleaned = "\n".join(
        line.strip() for line in content.splitlines() if line.strip()
    )
    st.markdown(cleaned, unsafe_allow_html=True)


# =========================================================
# 3. DESIGN CSS (appliqué à toutes les pages)
# =========================================================

def inject_css():
    html("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@500;700;800&display=swap');

    html, body, .stApp {
        font-family: 'DM Sans', sans-serif;
    }
    .stApp {
        background: #F5F7FA;
        color: #263746;
    }
    .stApp h1, .stApp h2, .stApp h3 {
        font-family: 'Manrope', sans-serif;
        color: #173B57;
        font-weight: 800;
    }
    .block-container {
        max-width: 1200px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    /* EN-TETE SIMPLE */
    .app-header {
        display: flex;
        align-items: center;
        gap: 16px;
        background: linear-gradient(115deg, #173B57 0%, #24618A 100%);
        border-radius: 18px;
        padding: 22px 30px;
        margin-bottom: 26px;
        border-bottom: 4px solid #69BDEB;
        box-shadow: 0 6px 18px rgba(23, 59, 87, 0.12);
    }
    .app-header .logo {
        font-size: 40px;
        line-height: 1;
    }
    .app-header .title {
        color: #FFFFFF;
        font-family: 'Manrope', sans-serif;
        font-size: 32px;
        font-weight: 800;
        margin: 0;
        line-height: 1.2;
    }
    .app-header .subtitle {
        color: #CFE3F1;
        font-size: 14px;
        margin: 2px 0 0 0;
    }

    /* SIDEBAR */
    section[data-testid="stSidebar"] {
        background: #173B57;
    }
    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3,
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] span,
    section[data-testid="stSidebar"] div[data-testid="stMarkdownContainer"] {
        color: #FFFFFF;
    }
    section[data-testid="stSidebar"] .stRadio label {
        padding: 8px 10px;
        border-radius: 9px;
    }
    section[data-testid="stSidebar"] .stRadio label:hover {
        background: rgba(105, 189, 235, 0.20);
    }
    section[data-testid="stSidebar"] div[data-testid="stAlert"] * {
        color: #5A4300;
    }
    section[data-testid="stSidebar"] hr {
        border-color: rgba(255, 255, 255, 0.18);
    }

    /* CARTES METRIQUES */
    [data-testid="stMetric"] {
        background: #FFFFFF;
        border: 1px solid #E1E8ED;
        border-left: 5px solid #69BDEB;
        border-radius: 13px;
        padding: 15px;
        box-shadow: 0 3px 12px rgba(23, 59, 87, 0.05);
    }
    [data-testid="stMetricLabel"] p {
        color: #64748B;
    }
    [data-testid="stMetricValue"] {
        color: #173B57;
        font-weight: 800;
    }

    /* FORMULAIRE */
    [data-testid="stForm"] {
        background: #FFFFFF;
        border: 1px solid #E1E8ED;
        border-radius: 17px;
        padding: 22px;
    }

    /* BOUTONS */
    .stButton > button,
    .stFormSubmitButton > button {
        background: #69BDEB;
        color: #173B57;
        border: none;
        border-radius: 10px;
        font-weight: 700;
        padding: 10px 18px;
        transition: 0.2s;
    }
    .stButton > button:hover,
    .stFormSubmitButton > button:hover {
        background: #36A477;
        color: #FFFFFF;
    }

    /* RESULTAT DE PREDICTION */
    .result-card {
        background: #FFFFFF;
        border: 1px solid #D9E4DF;
        border-left: 6px solid #36A477;
        border-radius: 18px;
        padding: 26px 30px;
        margin: 20px 0;
        box-shadow: 0 5px 18px rgba(16, 41, 44, 0.06);
    }
    .result-label {
        color: #64748B;
        font-size: 14px;
        font-weight: 600;
        margin: 0 0 8px 0;
    }
    .result-name {
        color: #173B57;
        font-size: 32px;
        font-weight: 800;
        margin: 5px 0;
    }
    .result-percent {
        color: #36A477;
        font-size: 38px;
        font-weight: 800;
        margin: 8px 0;
    }
    .result-note {
        color: #B83F3F;
        background: #FFF0F0;
        border-left: 4px solid #DC6262;
        border-radius: 8px;
        padding: 12px;
        font-size: 13px;
        margin: 15px 0 0 0;
    }

    .section-description {
        color: #64748B;
        font-size: 14px;
        line-height: 1.7;
    }
    div[data-testid="stAlert"] {
        border-radius: 12px;
    }
    .footer {
        text-align: center;
        color: #94A3B8;
        font-size: 12px;
        padding: 25px;
    }
    hr {
        border-color: #E2E8F0;
    }
    </style>
    """)


def show_header():
    html("""
    <div class="app-header">
        <div class="logo">🩺</div>
        <div>
            <p class="title">MediPredict</p>
            <p class="subtitle">Exploration de données médicales et prédiction par réseau de neurones</p>
        </div>
    </div>
    """)


def show_footer():
    html("""
    <div class="footer">
        MediPredict © 2026 | Application académique de Deep Learning | TensorFlow &amp; Streamlit
    </div>
    """)


def section_description(text):
    html(f'<p class="section-description">{text}</p>')


inject_css()
show_header()

# Ballons : une seule fois au lancement de l'application
if "balloons_shown" not in st.session_state:
    st.session_state["balloons_shown"] = True
    st.balloons()


# =========================================================
# 4. PREPARATION DES DONNEES
# =========================================================

def add_features(frame):
    d = frame.copy()

    admission = pd.to_datetime(d["Date of Admission"], errors="coerce")
    discharge = pd.to_datetime(d["Discharge Date"], errors="coerce")

    d["Stay Days"] = (discharge - admission).dt.days
    d["Admission Month"] = admission.dt.month
    d["Admission Year"] = admission.dt.year
    d["Admission Weekday"] = admission.dt.dayofweek
    d["Cost Per Day"] = d["Billing Amount"] / d["Stay Days"].clip(lower=1)

    return d


# =========================================================
# 5. CHARGEMENT DU DATASET
# =========================================================

@st.cache_data(show_spinner="Chargement des données...")
def load_dataset():
    d = pd.read_csv(DATA_PATH, encoding="ISO-8859-1")
    n_raw = len(d)

    d = d.drop_duplicates().copy()
    d = d.drop(columns=["Name", "Doctor"], errors="ignore")

    # Bornes IQR calculées sur les données originales
    bounds = {}
    for col in RAW_NUM:
        q1, q3 = d[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        bounds[col] = (lower, upper)
        d[col] = d[col].clip(lower=lower, upper=upper)

    d = add_features(d)

    # Suppression des quasi-doublons
    signature = (
        d.drop(columns=["Age"])
        .astype(str)
        .agg("|".join, axis=1)
        .str.lower()
    )
    d = d.loc[~signature.duplicated()].copy()

    return d, n_raw, bounds


# =========================================================
# 6. CHARGEMENT DU MODELE
# =========================================================

class NumpyModel:
    """Réseau dense (ReLU puis softmax) rejoué avec NumPy, sans TensorFlow."""

    def __init__(self, path):
        data = np.load(path)
        arrays = [data[k] for k in sorted(data.files, key=lambda s: int(s.split("_")[1]))]
        if len(arrays) < 2 or len(arrays) % 2:
            raise ValueError("weights.npz invalide : attendu une liste [W1, b1, W2, b2, ...].")
        self.layers = list(zip(arrays[0::2], arrays[1::2]))
        self.n_features = self.layers[0][0].shape[0]
        self.n_outputs = self.layers[-1][0].shape[1]

    def predict(self, x, verbose=0):
        a = np.asarray(x, dtype=np.float32)
        for i, (w, b) in enumerate(self.layers):
            a = a @ w + b
            if i < len(self.layers) - 1:
                a = np.maximum(a, 0.0)
        a = a - a.max(axis=1, keepdims=True)
        e = np.exp(a)
        return e / e.sum(axis=1, keepdims=True)


@st.cache_resource(show_spinner="Chargement du réseau de neurones...")
def load_artifacts():
    required = [MODEL_PATH, PREPROCESSOR_PATH, METRICS_PATH]
    missing = [p.name for p in required if not p.exists()]

    if missing:
        raise FileNotFoundError("Fichiers manquants : " + ", ".join(missing))

    model = NumpyModel(MODEL_PATH)
    preprocessor = joblib.load(PREPROCESSOR_PATH)
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))

    return model, preprocessor, metrics


@st.cache_data
def load_metrics():
    if not METRICS_PATH.exists():
        raise FileNotFoundError("Le fichier metrics.json est introuvable.")
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


# =========================================================
# 7. FONCTIONS GRAPHIQUES
# =========================================================

def make_figure(fig, height=380):
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=10, t=50, b=10),
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(family="DM Sans", color=NAVY),
        title_font=dict(family="Manrope", size=18),
    )
    st.plotly_chart(fig, use_container_width=True)


# =========================================================
# 8. CHARGEMENT DES METRIQUES
# =========================================================

try:
    metrics = load_metrics()
except Exception as exc:
    st.error(f"Impossible de charger les métriques : {exc}")
    st.stop()

classes = metrics.get("classes", [])
accuracy_saved = float(metrics.get("accuracy", 0.0))


# =========================================================
# 9. MENU LATERAL
# =========================================================

with st.sidebar:
    html("""
    <div style="text-align:center;padding:15px 0;">
        <div style="font-size:42px;">🩺</div>
        <div style="font-size:25px;font-weight:800;">MediPredict</div>
        <div style="font-size:12px;">Healthcare Intelligence</div>
    </div>
    """)

    st.markdown("---")

    page = st.radio("NAVIGATION", ["Accueil", "Prédiction", "Données", "Évaluation"])

    st.markdown("---")

    st.markdown("**Modèle utilisé**")
    st.write("Réseau de neurones artificiels (ANN)")
    st.write(f"Nombre de classes : {len(classes)}")
    st.write(f"Accuracy test : {accuracy_saved:.2%}")

    st.markdown("---")

    st.warning(
        "Projet pédagogique uniquement. Cette application ne constitue "
        "pas un outil de diagnostic médical."
    )


# =========================================================
# 10. PAGE ACCUEIL
# =========================================================

if page == "Accueil":

    st.title("Tableau de bord")
    section_description(
        "Découvrez les principales caractéristiques du jeu de données hospitalières."
    )

    try:
        data, n_raw, bounds = load_dataset()
    except Exception as exc:
        st.error(f"Erreur de chargement des données : {exc}")
        st.stop()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Nombre de patients", f"{len(data):,}".replace(",", " "))
    c2.metric("Conditions médicales", data["Medical Condition"].nunique())
    c3.metric("Âge moyen", f"{data['Age'].mean():.1f} ans")
    c4.metric("Facturation moyenne", f"{data['Billing Amount'].mean():,.0f}".replace(",", " "))

    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Répartition des conditions médicales")
        counts = data["Medical Condition"].value_counts().reset_index()
        counts.columns = ["Condition", "Effectif"]
        fig = px.pie(
            counts, names="Condition", values="Effectif",
            hole=0.45, color_discrete_sequence=PALETTE,
        )
        make_figure(fig)

    with col2:
        st.subheader("Répartition par genre")
        gender_counts = data["Gender"].value_counts().reset_index()
        gender_counts.columns = ["Genre", "Effectif"]
        fig = px.bar(
            gender_counts, x="Genre", y="Effectif", color="Genre",
            color_discrete_sequence=[BLUE, GREEN, RED],
        )
        fig.update_layout(showlegend=False)
        make_figure(fig)

    st.markdown("---")

    st.subheader("Présentation de MediPredict")
    st.markdown(
        """
MediPredict est une application académique qui exploite les techniques
de Deep Learning pour analyser des données hospitalières et estimer
une condition médicale.

**Fonctionnalités principales :**

- Exploration des données hospitalières.
- Visualisation des variables.
- Prédiction par réseau de neurones artificiels.
- Affichage des scores estimés pour chaque classe.
- Évaluation des performances du modèle.
"""
    )

    show_footer()


# =========================================================
# 11. PAGE PREDICTION
# =========================================================

elif page == "Prédiction":

    st.title("Prédiction d'une condition médicale")
    section_description(
        "Renseignez les informations du patient pour obtenir une estimation "
        "produite par le réseau de neurones."
    )

    st.warning(
        f"Sur le jeu de test, l'accuracy enregistrée est de {accuracy_saved:.1%}. "
        "Les performances étant proches du hasard selon les résultats du notebook, "
        "les prédictions sont expérimentales et ne doivent pas être interprétées "
        "comme un diagnostic médical."
    )

    try:
        data, n_raw, bounds = load_dataset()
        model, preprocessor, model_metrics = load_artifacts()
    except Exception as exc:
        st.error(f"Impossible de charger les éléments nécessaires : {exc}")
        st.stop()

    def choices(column):
        return sorted(data[column].dropna().astype(str).unique().tolist())

    st.markdown("---")

    with st.form("patient_form"):

        st.subheader("Informations du patient")

        col1, col2, col3 = st.columns(3)

        with col1:
            age = st.number_input("Âge", min_value=0, max_value=120, value=45)
            gender = st.selectbox("Sexe", choices("Gender"))
            blood = st.selectbox("Groupe sanguin", choices("Blood Type"))
            insurer = st.selectbox("Assurance", choices("Insurance Provider"))

        with col2:
            admission_type = st.selectbox("Type d'admission", choices("Admission Type"))
            medication = st.selectbox("Médicament", choices("Medication"))
            test_result = st.selectbox("Résultat des tests", choices("Test Results"))
            room = st.number_input("Numéro de chambre", min_value=1, max_value=1000, value=200)

        with col3:
            admission_date = st.date_input("Date d'admission", value=dt.date(2023, 6, 1))
            discharge_date = st.date_input("Date de sortie", value=dt.date(2023, 6, 10))
            billing = st.number_input(
                "Montant facturé",
                min_value=0.0, max_value=1000000.0,
                value=25000.0, step=500.0,
            )

        submitted = st.form_submit_button("Analyser le dossier", use_container_width=True)

    if submitted:

        if discharge_date < admission_date:
            st.error("La date de sortie ne peut pas précéder la date d'admission.")

        else:
            try:
                patient = pd.DataFrame([{
                    "Age": age,
                    "Gender": gender,
                    "Blood Type": blood,
                    "Insurance Provider": insurer,
                    "Admission Type": admission_type,
                    "Medication": medication,
                    "Test Results": test_result,
                    "Room Number": room,
                    "Date of Admission": admission_date,
                    "Discharge Date": discharge_date,
                    "Billing Amount": billing,
                }])

                # Mêmes bornes IQR que celles de l'entraînement
                for col in RAW_NUM:
                    lower, upper = bounds[col]
                    patient[col] = patient[col].clip(lower=lower, upper=upper)

                patient = add_features(patient)

                # Le préprocesseur a été ajusté sur NUM + CAT, dans cet ordre
                patient = patient[FEATURES]

                transformed = np.asarray(
                    preprocessor.transform(patient), dtype=np.float32
                )

                probabilities = model.predict(transformed, verbose=0)[0]

                if len(classes) != len(probabilities):
                    st.error(
                        "Le nombre de classes dans metrics.json ne correspond "
                        "pas aux sorties du modèle."
                    )
                    st.stop()

                result = pd.DataFrame({
                    "Condition médicale": classes,
                    "Probabilité": probabilities,
                })
                result = result.sort_values("Probabilité", ascending=False).reset_index(drop=True)

                best = result.iloc[0]

                st.markdown("---")
                st.subheader("Résultat de la prédiction")

                html(f"""
                <div class="result-card">
                    <p class="result-label">Condition médicale ayant le score le plus élevé</p>
                    <p class="result-name">{best['Condition médicale']}</p>
                    <p class="result-percent">{best['Probabilité'] * 100:.2f}%</p>
                    <p class="result-note">Score estimé par le réseau de neurones. Ce résultat ne constitue pas un diagnostic médical et ne remplace pas l'avis d'un professionnel de santé.</p>
                </div>
                """)

                st.markdown("### Scores des différentes conditions")

                chart_data = result.sort_values("Probabilité", ascending=True)

                fig = px.bar(
                    chart_data,
                    x="Probabilité",
                    y="Condition médicale",
                    orientation="h",
                    color="Probabilité",
                    color_continuous_scale=[RED, BLUE, GREEN],
                    text=chart_data["Probabilité"].map(lambda x: f"{x:.2%}"),
                )
                fig.update_layout(
                    xaxis_title="Score estimé",
                    yaxis_title="Condition médicale",
                    coloraxis_showscale=False,
                )
                make_figure(fig, height=420)

                st.dataframe(
                    result.style.format({"Probabilité": "{:.2%}"}),
                    hide_index=True,
                    use_container_width=True,
                )

                st.info(
                    "Les scores représentent les sorties du modèle. "
                    "Ils ne sont pas des probabilités médicales validées."
                )

            except Exception as exc:
                st.error("Une erreur est survenue pendant la prédiction.")
                st.exception(exc)

    show_footer()


# =========================================================
# 12. PAGE DONNEES
# =========================================================

elif page == "Données":

    st.title("Exploration des données")
    section_description(
        "Découvrez la structure du dataset et les relations entre les variables médicales."
    )

    try:
        data, n_raw, bounds = load_dataset()
    except Exception as exc:
        st.error(f"Erreur de chargement des données : {exc}")
        st.stop()

    c1, c2, c3 = st.columns(3)
    c1.metric("Lignes brutes", f"{n_raw:,}".replace(",", " "))
    c2.metric("Après nettoyage", f"{len(data):,}".replace(",", " "))
    c3.metric("Conditions médicales", data["Medical Condition"].nunique())

    st.markdown("---")

    st.subheader("Conditions médicales selon une variable")

    variable = st.selectbox("Choisir une variable catégorielle", CAT)

    cross = pd.crosstab(data[variable], data["Medical Condition"], normalize="index")

    fig = px.imshow(
        cross,
        text_auto=".1%",
        aspect="auto",
        color_continuous_scale=["#F5F7FA", BLUE, GREEN],
        title=f"Conditions médicales selon {variable}",
    )
    make_figure(fig, height=450)

    st.markdown("---")

    st.subheader("Distribution d'une variable numérique")

    numeric_variable = st.selectbox(
        "Choisir une variable numérique",
        ["Age", "Billing Amount", "Room Number", "Stay Days", "Cost Per Day"],
    )

    fig = px.histogram(
        data,
        x=numeric_variable,
        color="Medical Condition",
        nbins=30,
        barmode="overlay",
        opacity=0.65,
        color_discrete_sequence=PALETTE,
        title=f"Distribution de {numeric_variable}",
    )
    make_figure(fig)

    st.markdown("---")

    st.subheader("Aperçu du dataset")
    st.dataframe(data.head(100), hide_index=True, use_container_width=True)

    show_footer()


# =========================================================
# 13. PAGE EVALUATION
# =========================================================

elif page == "Évaluation":

    st.title("Évaluation du modèle")
    section_description(
        "Consultez les performances enregistrées et, si nécessaire, calculez "
        "les métriques détaillées sur le jeu de test."
    )

    c1, c2, c3 = st.columns(3)
    c1.metric("Accuracy sur le test", f"{accuracy_saved:.2%}")
    c2.metric("Nombre de classes", len(classes))
    c3.metric("Architecture", "ANN")

    st.markdown("---")

    st.subheader("Comparaison avec le hasard")

    chance = 1 / len(classes) if classes else 0

    comparison = pd.DataFrame({
        "Méthode": ["Modèle ANN", "Prédiction aléatoire"],
        "Accuracy": [accuracy_saved * 100, chance * 100],
    })

    fig = px.bar(
        comparison,
        x="Méthode",
        y="Accuracy",
        color="Méthode",
        text=comparison["Accuracy"].map(lambda x: f"{x:.2f}%"),
        color_discrete_sequence=[GREEN, GREY],
        title="Comparaison des performances",
    )
    fig.update_layout(showlegend=False, yaxis_title="Accuracy (%)")
    make_figure(fig)

    st.markdown("---")

    st.subheader("Classes du modèle")
    for i, classe in enumerate(classes, start=1):
        st.write(f"{i}. {classe}")

    if accuracy_saved > chance:
        st.success("L'accuracy enregistrée est supérieure au niveau de référence aléatoire.")
    else:
        st.warning("Les performances sont proches ou inférieures au niveau de référence aléatoire.")

    st.markdown("---")

    st.subheader("Métriques détaillées")
    st.write(
        "Le calcul de la matrice de confusion est lancé uniquement "
        "lorsque vous cliquez sur le bouton."
    )

    if st.button("Calculer la matrice de confusion", use_container_width=True):

        try:
            with st.spinner("Calcul des prédictions sur le jeu de test..."):

                data, n_raw, bounds = load_dataset()
                model, preprocessor, model_metrics = load_artifacts()

                X = data[FEATURES]
                y = data["Medical Condition"].astype(str)

                # Même découpage que dans le notebook
                X_train, X_tmp, y_train, y_tmp = train_test_split(
                    X, y, test_size=0.30, stratify=y, random_state=0
                )
                X_val, X_test, y_val, y_test = train_test_split(
                    X_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=0
                )

                test_x = np.asarray(preprocessor.transform(X_test), dtype=np.float32)

                pred_proba = model.predict(test_x, verbose=0)
                predicted = np.asarray(classes)[pred_proba.argmax(axis=1)]

                labels = classes

                cm = confusion_matrix(y_test, predicted, labels=labels)

            st.success("Matrice de confusion calculée.")

            fig = px.imshow(
                cm,
                x=labels,
                y=labels,
                text_auto=True,
                color_continuous_scale=["#F5F7FA", BLUE, GREEN],
                labels={"x": "Prédit", "y": "Réel", "color": "Effectif"},
                title="Matrice de confusion",
            )
            make_figure(fig, height=520)

            st.subheader("Rapport de classification")

            report = classification_report(
                y_test, predicted, labels=labels,
                output_dict=True, zero_division=0,
            )
            report_df = pd.DataFrame(report).T

            st.dataframe(
                report_df.style.format(
                    "{:.3f}",
                    subset=pd.IndexSlice[:, ["precision", "recall", "f1-score"]],
                ),
                use_container_width=True,
            )

            st.metric("Accuracy recalculée", f"{accuracy_score(y_test, predicted):.2%}")

        except Exception as exc:
            st.error("Impossible de calculer les métriques détaillées.")
            st.exception(exc)

    show_footer()
