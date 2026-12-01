
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from src.simulation.scenario_generator import (
    generate_scenario,
    compare_load_scenarios
)

# ============================================================
# CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Impact environnemental des LLM",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================
# STYLE GLOBAL - THEME CLAIR
# ============================================================

st.markdown("""
<style>

.stApp {
    background-color: #F5F8FC;
    color: #243247;
}

[data-testid="stSidebar"] {
    background-color: #FFFFFF;
    border-right: 1px solid #E5EAF1;
}

[data-testid="stSidebar"] * {
    color: #243247 !important;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1400px;
}

h1, h2, h3 {
    color: #1C2D45 !important;
}

p, label {
    color: #52647B;
}

.kpi-card {
    background: white;
    border: 1px solid #E7EDF4;
    border-radius: 16px;
    padding: 22px;
    box-shadow: 0px 3px 12px rgba(30, 60, 90, 0.04);
    min-height: 150px;
}

.kpi-title {
    color: #718198;
    font-size: 14px;
    font-weight: 600;
}

.kpi-value {
    color: #1C2D45;
    font-size: 30px;
    font-weight: 750;
    margin-top: 12px;
}

.kpi-description {
    color: #8998AA;
    font-size: 13px;
    margin-top: 8px;
}

.section-card {
    background: white;
    border: 1px solid #E7EDF4;
    border-radius: 16px;
    padding: 24px;
}

div[data-testid="stMetric"] {
    background-color: white;
    border: 1px solid #E7EDF4;
    padding: 18px;
    border-radius: 14px;
}

div[data-testid="stMetricLabel"] {
    color: #718198;
}

div[data-testid="stMetricValue"] {
    color: #1C2D45;
}

.stButton > button {
    background-color: #167D8D;
    color: white;
    border: none;
    border-radius: 9px;
    padding: 0.6rem 1.2rem;
    font-weight: 600;
}

.stButton > button:hover {
    background-color: #116675;
    color: white;
}

div[data-testid="stDataFrame"] {
    border: 1px solid #E7EDF4;
    border-radius: 12px;
}

hr {
    border-color: #E5EAF1;
}

</style>
""", unsafe_allow_html=True)

# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.markdown("""
    <h2 style="color:#167D8D;">
        🌱 LLM Intelligence
    </h2>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div style="
        background:#E6F5F2;
        color:#167D8D;
        padding:10px 14px;
        border-radius:30px;
        display:inline-block;
        font-size:13px;
        font-weight:600;">
        PROTOTYPE DE SIMULATION
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    st.markdown("### Navigation")

    page = st.radio(
        "Choisir une page",
        [
            "Vue d'ensemble",
            "Laboratoire de simulation",
            "Analyse de la scalabilité",
            "Explorateur de données",
            "Méthodologie"
        ],
        label_visibility="collapsed"
    )

    st.markdown("---")

    st.markdown("### Projet")

    st.markdown("""
    **Impact environnemental des grands modèles de langage**

    Analyse des charges de travail et étude de
    l'évolution de la consommation énergétique.
    """)

    st.markdown("---")

    st.caption("Projet académique • Prototype expérimental")

# ============================================================
# TITRE PRINCIPAL
# ============================================================

st.markdown("""
<h1 style="font-size:38px; font-weight:750;">
    Intelligence environnementale des LLM
</h1>
""", unsafe_allow_html=True)

st.markdown("""
<p style="font-size:17px; color:#718198;">
Simulation des requêtes, analyse des charges de travail
et étude de l'impact environnemental des grands modèles de langage.
</p>
""", unsafe_allow_html=True)

st.markdown("---")

# ============================================================
# DONNÉES DE SIMULATION
# ============================================================

if "scenario" not in st.session_state:

    st.session_state.scenario = generate_scenario(
        number_of_requests=1000,
        seed=42
    )

scenario = st.session_state.scenario

nombre_requetes = len(scenario)

total_prompt = scenario["prompt_token_length"].sum()

total_response = scenario["response_token_length"].sum()

total_tokens = total_prompt + total_response

moyenne_prompt = scenario["prompt_token_length"].mean()

moyenne_response = scenario["response_token_length"].mean()

# ============================================================
# FONCTION KPI
# ============================================================

def afficher_kpi(titre, valeur, description):

    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-title">{titre}</div>
        <div class="kpi-value">{valeur}</div>
        <div class="kpi-description">{description}</div>
    </div>
    """, unsafe_allow_html=True)

# ============================================================
# PAGE 1 : VUE D'ENSEMBLE
# ============================================================

if page == "Vue d'ensemble":

    st.markdown("## Vue d'ensemble")

    st.write("""
    Visualisez les caractéristiques du scénario simulé et
    explorez l'évolution du volume de requêtes.
    """)

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        afficher_kpi(
            "Nombre de requêtes",
            f"{nombre_requetes:,}".replace(",", " "),
            "Volume simulé"
        )

    with col2:
        afficher_kpi(
            "Total des tokens",
            f"{total_tokens:,}".replace(",", " "),
            "Entrées + sorties"
        )

    with col3:
        afficher_kpi(
            "Moyenne des tokens d'entrée",
            f"{moyenne_prompt:.0f}",
            "Tokens par requête"
        )

    with col4:
        afficher_kpi(
            "Moyenne des tokens de sortie",
            f"{moyenne_response:.0f}",
            "Tokens par requête"
        )

    st.markdown("<br>", unsafe_allow_html=True)

    # Graphiques
    gauche, droite = st.columns([1.4, 1])

    with gauche:

        st.markdown("### Évolution de la charge")

        charge = compare_load_scenarios()

        fig, ax = plt.subplots(figsize=(9, 4))

        ax.plot(
            charge["number_of_requests"],
            charge["total_tokens"],
            marker="o",
            linewidth=2.5,
            color="#167D8D"
        )

        ax.fill_between(
            charge["number_of_requests"],
            charge["total_tokens"],
            color="#167D8D",
            alpha=0.10
        )

        ax.set_title("Volume total de tokens selon les requêtes")

        ax.set_xlabel("Nombre de requêtes")

        ax.set_ylabel("Volume total de tokens")

        ax.grid(alpha=0.20)

        fig.patch.set_facecolor("white")

        ax.set_facecolor("#FFFFFF")

        st.pyplot(fig)

        plt.close(fig)

    with droite:

        st.markdown("### Répartition des tokens")

        fig, ax = plt.subplots(figsize=(6, 4))

        valeurs = [total_prompt, total_response]

        labels = ["Tokens d'entrée", "Tokens de sortie"]

        ax.pie(
            valeurs,
            labels=labels,
            autopct="%1.1f%%",
            startangle=90,
            colors=["#167D8D", "#77C8A5"],
            wedgeprops={"width": 0.45}
        )

        ax.set_title("Composition du volume total")

        fig.patch.set_facecolor("white")

        st.pyplot(fig)

        plt.close(fig)

    st.markdown("### Résumé du scénario")

    st.dataframe(
        scenario.head(10),
        use_container_width=True,
        hide_index=True
    )

# ============================================================
# PAGE 2 : LABORATOIRE DE SIMULATION
# ============================================================

elif page == "Laboratoire de simulation":

    st.markdown("## Laboratoire de simulation")

    st.write("""
    Configurez les paramètres d'un scénario et générez
    un ensemble de requêtes artificielles.
    """)

    col1, col2 = st.columns(2)

    with col1:

        nombre = st.select_slider(
            "Nombre de requêtes",
            options=[100, 250, 500, 1000, 2500, 5000, 10000],
            value=1000
        )

        modele = st.selectbox(
            "Modèle de langage",
            [
                "Gemma 2B",
                "Llama 3",
                "Mistral",
                "Phi",
                "Modèle personnalisé"
            ]
        )

    with col2:

        graine = st.number_input(
            "Graine aléatoire",
            min_value=0,
            max_value=999999,
            value=42
        )

        st.info(
            "La graine permet de reproduire "
            "le même scénario."
        )

    if st.button("🚀 Lancer la simulation", use_container_width=True):

        st.session_state.scenario = generate_scenario(
            number_of_requests=int(nombre),
            model_name=modele,
            seed=int(graine)
        )

        st.success("Simulation réalisée avec succès.")

        st.rerun()

    scenario = st.session_state.scenario

    st.markdown("---")

    st.markdown("### Résultats")

    st.dataframe(
        scenario,
        use_container_width=True,
        hide_index=True
    )

    csv = scenario.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="📥 Télécharger les données CSV",
        data=csv,
        file_name="simulation_llm.csv",
        mime="text/csv"
    )

# ============================================================
# PAGE 3 : ANALYSE DE LA SCALABILITÉ
# ============================================================

elif page == "Analyse de la scalabilité":

    st.markdown("## Analyse de la scalabilité")

    st.write("""
    Étudiez l'évolution du volume de tokens lorsque
    le nombre de requêtes augmente.
    """)

    charge = compare_load_scenarios()

    st.markdown("### Comparaison des scénarios")

    st.dataframe(
        charge,
        use_container_width=True,
        hide_index=True
    )

    st.markdown("### Volume de tokens")

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.plot(
        charge["number_of_requests"],
        charge["total_prompt_tokens"],
        marker="o",
        label="Tokens d'entrée",
        color="#167D8D",
        linewidth=2.5
    )

    ax.plot(
        charge["number_of_requests"],
        charge["total_response_tokens"],
        marker="o",
        label="Tokens de sortie",
        color="#77C8A5",
        linewidth=2.5
    )

    ax.plot(
        charge["number_of_requests"],
        charge["total_tokens"],
        marker="s",
        label="Total",
        color="#F0A44B",
        linewidth=2.5
    )

    ax.set_xlabel("Nombre de requêtes")

    ax.set_ylabel("Nombre de tokens")

    ax.set_title("Évolution des volumes selon la charge")

    ax.legend()

    ax.grid(alpha=0.20)

    fig.patch.set_facecolor("white")

    st.pyplot(fig)

    plt.close(fig)

    st.markdown("### Interprétation")

    st.info("""
    Lorsque le nombre de requêtes augmente, le volume total
    de tokens augmente également.

    Cette simulation permet d'étudier l'évolution de la charge
    de travail. Elle ne constitue pas encore une mesure réelle
    de consommation énergétique.
    """)

# ============================================================
# PAGE 4 : EXPLORATEUR DE DONNÉES
# ============================================================

elif page == "Explorateur de données":

    st.markdown("## Explorateur de données")

    st.write("""
    Consultez les données générées, leurs caractéristiques
    statistiques et leur distribution.
    """)

    scenario = st.session_state.scenario

    st.markdown("### Statistiques descriptives")

    st.dataframe(
        scenario.describe(),
        use_container_width=True
    )

    st.markdown("### Distribution des tokens d'entrée")

    fig, ax = plt.subplots(figsize=(10, 4))

    ax.hist(
        scenario["prompt_token_length"],
        bins=30,
        color="#167D8D",
        alpha=0.85,
        edgecolor="white"
    )

    ax.set_xlabel("Nombre de tokens d'entrée")

    ax.set_ylabel("Fréquence")

    ax.set_title("Distribution des tokens d'entrée")

    ax.grid(axis="y", alpha=0.20)

    fig.patch.set_facecolor("white")

    st.pyplot(fig)

    plt.close(fig)

    st.markdown("### Distribution des tokens de sortie")

    fig, ax = plt.subplots(figsize=(10, 4))

    ax.hist(
        scenario["response_token_length"],
        bins=30,
        color="#77C8A5",
        alpha=0.85,
        edgecolor="white"
    )

    ax.set_xlabel("Nombre de tokens de sortie")

    ax.set_ylabel("Fréquence")

    ax.set_title("Distribution des tokens de sortie")

    ax.grid(axis="y", alpha=0.20)

    fig.patch.set_facecolor("white")

    st.pyplot(fig)

    plt.close(fig)

    st.markdown("### Données complètes")

    st.dataframe(
        scenario,
        use_container_width=True,
        hide_index=True
    )

# ============================================================
# PAGE 5 : MÉTHODOLOGIE
# ============================================================

elif page == "Méthodologie":

    st.markdown("## Méthodologie")

    st.write("""
    Cette application constitue un prototype de simulation
    pour l'étude de l'impact environnemental des grands
    modèles de langage.
    """)

    st.markdown("### 1. Génération des données")

    st.write("""
    Les requêtes sont générées artificiellement à l'aide
    de distributions aléatoires. Chaque requête contient :

    - Un identifiant.
    - Un modèle de langage.
    - Une longueur de prompt.
    - Une longueur de réponse.
    """)

    st.markdown("### 2. Simulation de la charge")

    st.write("""
    Plusieurs niveaux de charge sont étudiés afin de comparer
    le volume de tokens pour différents nombres de requêtes.
    """)

    st.markdown("### 3. Analyse statistique")

    st.write("""
    Les données sont étudiées à travers :

    - Les moyennes.
    - Les totaux.
    - Les distributions.
    - Les comparaisons entre scénarios.
    """)

    st.markdown("### 4. Limites actuelles")

    st.warning("""
    Les données sont synthétiques.

    La consommation énergétique réelle en Wh n'est pas encore
    calculée dans cette version. Les résultats présentés
    concernent les volumes de tokens et la charge simulée,
    et non des mesures physiques.
    """)

# ============================================================
# FOOTER
# ============================================================

st.markdown("---")

st.markdown("""
<div style="text-align:center; color:#8A99AC; font-size:13px;">
    Projet académique — Impact environnemental des grands modèles de langage
</div>
""", unsafe_allow_html=True)
