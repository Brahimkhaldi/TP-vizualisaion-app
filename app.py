import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

# ─── PAGE CONFIG ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="CO₂ Emissions Dashboard",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── CUSTOM CSS ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;500;600;700&family=DM+Mono:wght@400;500&display=swap');

/* Root theme */
:root {
    --green-deep:    #0a2e1a;
    --green-mid:     #134d2e;
    --green-accent:  #22c55e;
    --green-light:   #4ade80;
    --green-pale:    #bbf7d0;
    --amber:         #f59e0b;
    --red:           #ef4444;
    --text-primary:  #f0fdf4;
    --text-secondary:#a7f3d0;
    --card-bg:       rgba(19, 77, 46, 0.35);
    --card-border:   rgba(34, 197, 94, 0.25);
}

html, body, [class*="css"] {
    font-family: 'Space Grotesk', sans-serif !important;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #061a0d 0%, #0a2e1a 60%, #061a0d 100%) !important;
    border-right: 1px solid var(--card-border) !important;
}
section[data-testid="stSidebar"] * {
    color: var(--text-primary) !important;
}

/* Main background */
.stApp {
    background: linear-gradient(135deg, #040d07 0%, #061a0d 40%, #0a1f10 100%) !important;
}

/* Metric cards */
[data-testid="metric-container"] {
    background: var(--card-bg) !important;
    border: 1px solid var(--card-border) !important;
    border-radius: 12px !important;
    padding: 1rem 1.2rem !important;
    backdrop-filter: blur(10px) !important;
}
[data-testid="stMetricValue"] {
    color: var(--green-accent) !important;
    font-size: 1.8rem !important;
    font-weight: 700 !important;
    font-family: 'DM Mono', monospace !important;
}
[data-testid="stMetricLabel"] {
    color: var(--text-secondary) !important;
    font-size: 0.75rem !important;
    text-transform: uppercase !important;
    letter-spacing: 0.08em !important;
}
[data-testid="stMetricDelta"] {
    font-family: 'DM Mono', monospace !important;
}

/* Headers */
h1, h2, h3 { color: var(--text-primary) !important; }

/* Dataframe */
[data-testid="stDataFrame"] {
    border: 1px solid var(--card-border) !important;
    border-radius: 10px !important;
}

/* Selectbox, slider */
.stSelectbox > div, .stMultiSelect > div {
    background: var(--card-bg) !important;
    border: 1px solid var(--card-border) !important;
    border-radius: 8px !important;
    color: var(--text-primary) !important;
}

/* Buttons */
.stButton > button {
    background: linear-gradient(135deg, #134d2e, #22c55e) !important;
    color: white !important;
    border: none !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
    letter-spacing: 0.04em !important;
    transition: all 0.2s ease !important;
}
.stButton > button:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 6px 20px rgba(34,197,94,0.3) !important;
}

/* Expander */
.streamlit-expanderHeader {
    background: var(--card-bg) !important;
    border: 1px solid var(--card-border) !important;
    border-radius: 8px !important;
    color: var(--text-primary) !important;
}

/* Info boxes */
.stAlert {
    background: var(--card-bg) !important;
    border-left: 3px solid var(--green-accent) !important;
    color: var(--text-primary) !important;
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    background: transparent !important;
    border-bottom: 1px solid var(--card-border) !important;
    gap: 0.5rem !important;
}
.stTabs [data-baseweb="tab"] {
    background: transparent !important;
    color: var(--text-secondary) !important;
    border-radius: 6px 6px 0 0 !important;
    font-weight: 500 !important;
}
.stTabs [aria-selected="true"] {
    background: var(--card-bg) !important;
    color: var(--green-accent) !important;
    border-bottom: 2px solid var(--green-accent) !important;
}

/* Progress bar */
.stProgress > div > div {
    background: linear-gradient(90deg, #22c55e, #4ade80) !important;
}

/* Divider */
hr { border-color: var(--card-border) !important; }

/* Text */
p, li, span { color: var(--text-secondary) !important; }
strong { color: var(--text-primary) !important; }

/* Number input */
.stNumberInput input {
    background: var(--card-bg) !important;
    color: var(--text-primary) !important;
    border: 1px solid var(--card-border) !important;
    border-radius: 8px !important;
}
</style>
""", unsafe_allow_html=True)


# ─── DATA LOADING ─────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    df = pd.read_csv("co2.csv")
    df['Trans_Type'] = df['Transmission'].str.extract(r'^([A-Z]+)')
    trans_labels = {
        'A': 'Automatique', 'AS': 'Auto. séquentielle',
        'M': 'Manuelle', 'AM': 'Auto. man. (robot.)', 'AV': 'CVT'
    }
    fuel_labels = {
        'X': 'Essence régulier', 'Z': 'Essence premium',
        'E': 'Éthanol (E85)', 'D': 'Diesel', 'N': 'Gaz naturel'
    }
    df['Trans_Label'] = df['Trans_Type'].map(trans_labels).fillna(df['Trans_Type'])
    df['Fuel_Label'] = df['Fuel Type'].map(fuel_labels).fillna(df['Fuel Type'])
    return df

@st.cache_resource
def train_model(df):
    num_features = [
        'Engine Size(L)', 'Cylinders',
        'Fuel Consumption City (L/100 km)',
        'Fuel Consumption Hwy (L/100 km)',
        'Fuel Consumption Comb (L/100 km)'
    ]
    cat_features = ['Vehicle Class', 'Fuel Type', 'Trans_Type']
    target = 'CO2 Emissions(g/km)'

    X = df[num_features + cat_features]
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    preprocessor = ColumnTransformer(transformers=[
        ('num', StandardScaler(), num_features),
        ('cat', OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore'), cat_features)
    ])

    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('model', LinearRegression(fit_intercept=True))
    ])

    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    metrics = {
        'mae':  round(mean_absolute_error(y_test, y_pred), 3),
        'rmse': round(np.sqrt(mean_squared_error(y_test, y_pred)), 3),
        'r2':   round(r2_score(y_test, y_pred), 4)
    }
    return pipeline, metrics, X_test, y_test, y_pred, num_features, cat_features

# Plotly layout template
def dark_layout(title="", height=420):
    return dict(
        template="plotly_dark",
        title=dict(text=title, font=dict(family="Space Grotesk", size=15, color="#f0fdf4")),
        paper_bgcolor="rgba(10,46,26,0.6)",
        plot_bgcolor="rgba(10,46,26,0.3)",
        font=dict(family="Space Grotesk", color="#a7f3d0"),
        height=height,
        margin=dict(l=40, r=30, t=50, b=40),
        colorway=["#22c55e", "#4ade80", "#f59e0b", "#60a5fa", "#f87171", "#c084fc", "#fb923c"],
        xaxis=dict(gridcolor="rgba(34,197,94,0.1)", linecolor="rgba(34,197,94,0.2)"),
        yaxis=dict(gridcolor="rgba(34,197,94,0.1)", linecolor="rgba(34,197,94,0.2)"),
    )


# ─── LOAD ─────────────────────────────────────────────────────────────────────
df = load_data()
pipeline, model_metrics, X_test, y_test, y_pred, num_features, cat_features = train_model(df)


# ─── SIDEBAR ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding: 1.5rem 0 1rem 0;'>
        <div style='font-size:2.5rem;'>🌿</div>
        <div style='font-size:1.1rem; font-weight:700; color:#22c55e; letter-spacing:0.05em;'>CO₂ Emissions</div>
        <div style='font-size:0.75rem; color:#6ee7b7; letter-spacing:0.1em; text-transform:uppercase;'>Vehicle Analytics</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    page = st.radio(
        "Navigation",
        ["🏠  Accueil", "📊  Exploration", "🔍  Analyse Approfondie", "🤖  Prédicteur CO₂"],
        label_visibility="collapsed"
    )
    st.markdown("---")
    st.markdown("""
    <div style='font-size:0.72rem; color:#6ee7b7; line-height:1.8;'>
    <strong style='color:#22c55e;'>Dataset</strong><br>
    Gouvernement du Canada<br>
    Natural Resources Canada<br>
    <br>
    <strong style='color:#22c55e;'>Modèle ML</strong><br>
    Régression Linéaire Multiple<br>
    sklearn Pipeline<br>
    <br>
    <strong style='color:#22c55e;'>Auteur</strong><br>
    Khaldi Brahim
    </div>
    """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1 — ACCUEIL
# ══════════════════════════════════════════════════════════════════════════════
if page == "🏠  Accueil":

    st.markdown("""
    <div style='padding: 2.5rem 0 1rem 0;'>
        <div style='font-size:0.8rem; color:#22c55e; letter-spacing:0.15em; text-transform:uppercase; margin-bottom:0.5rem;'>
            Analyse de données · Machine Learning · Environnement
        </div>
        <h1 style='font-size:3rem; font-weight:700; color:#f0fdf4; line-height:1.1; margin:0;'>
            Émissions CO₂<br>
            <span style='color:#22c55e;'>des Véhicules</span>
        </h1>
        <div style='width:60px; height:3px; background:linear-gradient(90deg,#22c55e,#4ade80); margin:1.2rem 0;'></div>
    </div>
    """, unsafe_allow_html=True)

    col_text, col_spacer = st.columns([2, 1])
    with col_text:
        st.markdown("""
        <p style='font-size:1.05rem; color:#d1fae5; line-height:1.8;'>
        Ce tableau de bord interactif analyse les <strong>émissions de CO₂ de 7 385 véhicules</strong>
        commercialisés au Canada, à partir des données officielles de <em>Ressources naturelles Canada</em>.
        Il prolonge un projet de <strong>régression linéaire multiple</strong> visant à modéliser
        et prédire l'empreinte carbone des automobiles.
        </p>
        <p style='font-size:1.05rem; color:#d1fae5; line-height:1.8;'>
        La question centrale : <strong>quelles caractéristiques techniques d'un véhicule
        déterminent le plus ses émissions de CO₂ ?</strong> Taille du moteur, type de carburant,
        transmission, catégorie de véhicule — chaque variable raconte une partie de l'histoire.
        </p>
        <p style='font-size:1.05rem; color:#d1fae5; line-height:1.8;'>
        Au-delà de la data visualisation, l'application intègre un <strong>modèle prédictif
        entraîné en temps réel</strong> (R² &gt; 0.99) permettant d'estimer les émissions
        de n'importe quel véhicule à partir de ses specs techniques.
        </p>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # KPIs
    st.markdown("<h3 style='color:#22c55e; font-size:1rem; letter-spacing:0.1em; text-transform:uppercase;'>Chiffres Clés</h3>", unsafe_allow_html=True)

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.metric("Véhicules analysés", f"{len(df):,}".replace(",", " "), "7 385 entrées")
    with k2:
        st.metric("Marques représentées", df['Make'].nunique(), "42 constructeurs")
    with k3:
        st.metric("CO₂ moyen", f"{df['CO2 Emissions(g/km)'].mean():.0f} g/km", f"σ = {df['CO2 Emissions(g/km)'].std():.0f}")
    with k4:
        best = df.loc[df['CO2 Emissions(g/km)'].idxmin()]
        st.metric("CO₂ minimum", f"{df['CO2 Emissions(g/km)'].min()} g/km", f"{best['Make']} {best['Model'][:10]}")

    st.markdown("<br>", unsafe_allow_html=True)
    k5, k6, k7, k8 = st.columns(4)
    with k5:
        st.metric("Catégories de véhicules", df['Vehicle Class'].nunique(), "16 types")
    with k6:
        st.metric("Types de carburant", df['Fuel Type'].nunique(), "5 options")
    with k7:
        worst = df.loc[df['CO2 Emissions(g/km)'].idxmax()]
        st.metric("CO₂ maximum", f"{df['CO2 Emissions(g/km)'].max()} g/km", f"{worst['Make']} {worst['Model'][:10]}")
    with k8:
        st.metric("Performance modèle (R²)", f"{model_metrics['r2']:.4f}", "Régression linéaire")

    st.markdown("<br>", unsafe_allow_html=True)

    # Distribution rapide
    st.markdown("<h3 style='color:#22c55e; font-size:1rem; letter-spacing:0.1em; text-transform:uppercase;'>Aperçu — Distribution des émissions CO₂</h3>", unsafe_allow_html=True)

    fig = px.histogram(
        df, x="CO2 Emissions(g/km)", nbins=60,
        color_discrete_sequence=["#22c55e"]
    )
    fig.update_traces(marker_line_width=0, opacity=0.85)
    fig.add_vline(x=df['CO2 Emissions(g/km)'].mean(), line_dash="dash",
                  line_color="#f59e0b", annotation_text=f"Moyenne: {df['CO2 Emissions(g/km)'].mean():.0f}",
                  annotation_font_color="#f59e0b")
    fig.update_layout(**dark_layout("Distribution des émissions CO₂ (g/km)", height=350))
    st.plotly_chart(fig, use_container_width=True)

    # Aperçu données
    with st.expander("📋 Aperçu du dataset brut"):
        st.dataframe(
            df[['Make','Model','Vehicle Class','Engine Size(L)','Cylinders',
                'Fuel_Label','Trans_Label','CO2 Emissions(g/km)']].head(20),
            use_container_width=True
        )


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2 — EXPLORATION
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📊  Exploration":

    st.markdown("""
    <h1 style='color:#f0fdf4; margin-bottom:0.3rem;'>Exploration des Données</h1>
    <p style='color:#6ee7b7; font-size:0.9rem; margin-bottom:1.5rem;'>
    Visualisations interactives · Filtres dynamiques · Distribution & comparaisons
    </p>
    """, unsafe_allow_html=True)

    # ── Filtres ──
    with st.container():
        st.markdown("<p style='color:#22c55e; font-weight:600; font-size:0.85rem; text-transform:uppercase; letter-spacing:0.08em;'>Filtres</p>", unsafe_allow_html=True)
        fc1, fc2, fc3 = st.columns(3)
        with fc1:
            makes = ["Toutes"] + sorted(df['Make'].unique().tolist())
            selected_make = st.selectbox("Marque", makes)
        with fc2:
            fuel_opts = ["Tous"] + df['Fuel_Label'].unique().tolist()
            selected_fuel = st.selectbox("Type de carburant", fuel_opts)
        with fc3:
            co2_range = st.slider(
                "Plage CO₂ (g/km)",
                int(df['CO2 Emissions(g/km)'].min()),
                int(df['CO2 Emissions(g/km)'].max()),
                (int(df['CO2 Emissions(g/km)'].min()), int(df['CO2 Emissions(g/km)'].max()))
            )

    # Apply filters
    dff = df.copy()
    if selected_make != "Toutes":
        dff = dff[dff['Make'] == selected_make]
    if selected_fuel != "Tous":
        dff = dff[dff['Fuel_Label'] == selected_fuel]
    dff = dff[(dff['CO2 Emissions(g/km)'] >= co2_range[0]) & (dff['CO2 Emissions(g/km)'] <= co2_range[1])]

    st.markdown(f"<p style='color:#6ee7b7; font-size:0.85rem;'>→ <strong style='color:#22c55e;'>{len(dff):,}</strong> véhicules sélectionnés sur {len(df):,}</p>", unsafe_allow_html=True)
    st.markdown("---")

    # ── VIZ 1 : CO2 par catégorie ──
    col1, col2 = st.columns(2)

    with col1:
        co2_class = dff.groupby('Vehicle Class')['CO2 Emissions(g/km)'].mean().sort_values(ascending=True).reset_index()
        fig = px.bar(
            co2_class, x='CO2 Emissions(g/km)', y='Vehicle Class',
            orientation='h', color='CO2 Emissions(g/km)',
            color_continuous_scale=[[0,'#22c55e'],[0.5,'#f59e0b'],[1,'#ef4444']]
        )
        fig.update_layout(**dark_layout("CO₂ moyen par catégorie de véhicule", height=450))
        fig.update_coloraxes(showscale=False)
        st.plotly_chart(fig, use_container_width=True)

    # ── VIZ 2 : CO2 par type de carburant ──
    with col2:
        co2_fuel = dff.groupby('Fuel_Label')['CO2 Emissions(g/km)'].agg(['mean','count']).reset_index()
        co2_fuel.columns = ['Carburant', 'CO₂ moyen', 'Nombre']
        fig = px.bar(
            co2_fuel.sort_values('CO₂ moyen', ascending=False),
            x='Carburant', y='CO₂ moyen',
            color='CO₂ moyen',
            color_continuous_scale=[[0,'#22c55e'],[0.5,'#f59e0b'],[1,'#ef4444']],
            text='Nombre'
        )
        fig.update_traces(texttemplate='n=%{text}', textposition='outside', textfont_color='#a7f3d0')
        fig.update_layout(**dark_layout("CO₂ moyen par type de carburant", height=450))
        fig.update_coloraxes(showscale=False)
        st.plotly_chart(fig, use_container_width=True)

    # ── VIZ 3 : Scatter cylindrée vs CO2 ──
    col3, col4 = st.columns(2)
    with col3:
        fig = px.scatter(
            dff.sample(min(2000, len(dff)), random_state=42),
            x='Engine Size(L)', y='CO2 Emissions(g/km)',
            color='Fuel_Label', opacity=0.65, size_max=6,
            color_discrete_sequence=["#22c55e","#f59e0b","#60a5fa","#f87171","#c084fc"]
        )
        fig.update_layout(**dark_layout("Cylindrée vs Émissions CO₂", height=420))
        st.plotly_chart(fig, use_container_width=True)

    # ── VIZ 4 : Box plot par transmission ──
    with col4:
        fig = px.box(
            dff, x='Trans_Label', y='CO2 Emissions(g/km)',
            color='Trans_Label',
            color_discrete_sequence=["#22c55e","#4ade80","#f59e0b","#60a5fa","#f87171"]
        )
        fig.update_layout(**dark_layout("Distribution CO₂ par type de transmission", height=420))
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    # ── VIZ 5 : Top 15 marques ──
    top_makes = dff.groupby('Make')['CO2 Emissions(g/km)'].mean().sort_values(ascending=False).head(15).reset_index()
    fig = px.bar(
        top_makes, x='Make', y='CO2 Emissions(g/km)',
        color='CO2 Emissions(g/km)',
        color_continuous_scale=[[0,'#22c55e'],[0.5,'#f59e0b'],[1,'#ef4444']]
    )
    fig.update_layout(**dark_layout("Top 15 marques — CO₂ moyen (g/km)", height=380))
    fig.update_coloraxes(showscale=False)
    st.plotly_chart(fig, use_container_width=True)

    # ── VIZ 6 : Pie carburant ──
    col5, col6 = st.columns([1, 2])
    with col5:
        fuel_counts = dff['Fuel_Label'].value_counts().reset_index()
        fuel_counts.columns = ['Carburant', 'Nombre']
        fig = px.pie(
            fuel_counts, names='Carburant', values='Nombre',
            color_discrete_sequence=["#22c55e","#4ade80","#f59e0b","#60a5fa","#f87171"]
        )
        fig.update_layout(**dark_layout("Répartition par carburant", height=380))
        fig.update_traces(textfont_color='white')
        st.plotly_chart(fig, use_container_width=True)

    with col6:
        # Violin CO2 par nombre de cylindres
        fig = px.violin(
            dff, x='Cylinders', y='CO2 Emissions(g/km)',
            color='Cylinders', box=True,
            color_discrete_sequence=["#22c55e","#4ade80","#a3e635","#f59e0b","#fb923c","#ef4444","#f87171","#c084fc"]
        )
        fig.update_layout(**dark_layout("Distribution CO₂ par nombre de cylindres", height=380))
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    # Download
    st.markdown("---")
    csv_export = dff.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="⬇️  Télécharger les données filtrées (CSV)",
        data=csv_export,
        file_name="co2_filtered.csv",
        mime="text/csv"
    )


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 3 — ANALYSE APPROFONDIE
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🔍  Analyse Approfondie":

    st.markdown("""
    <h1 style='color:#f0fdf4; margin-bottom:0.3rem;'>Analyse Approfondie</h1>
    <p style='color:#6ee7b7; font-size:0.9rem; margin-bottom:0.5rem;'>
    Corrélations · Facteurs d'influence · Insights & recommandations
    </p>
    <p style='font-size:1.05rem; color:#d1fae5; background:rgba(19,77,46,0.4); 
       border-left:3px solid #22c55e; padding:0.8rem 1rem; border-radius:0 8px 8px 0; 
       margin-bottom:1.5rem;'>
    <strong>Question de recherche :</strong> Quels sont les facteurs techniques qui influencent 
    le plus les émissions de CO₂ d'un véhicule, et dans quelle mesure ?
    </p>
    """, unsafe_allow_html=True)

    # ── Heatmap corrélations ──
    numeric_cols = [
        'Engine Size(L)', 'Cylinders',
        'Fuel Consumption City (L/100 km)',
        'Fuel Consumption Hwy (L/100 km)',
        'Fuel Consumption Comb (L/100 km)',
        'Fuel Consumption Comb (mpg)',
        'CO2 Emissions(g/km)'
    ]
    corr = df[numeric_cols].corr()

    col_labels = [c.replace(' (L/100 km)', '').replace(' (g/km)', '').replace('Fuel Consumption ', 'Conso. ') for c in numeric_cols]

    fig = go.Figure(data=go.Heatmap(
        z=corr.values,
        x=col_labels, y=col_labels,
        colorscale=[[0,'#ef4444'],[0.5,'#0a2e1a'],[1,'#22c55e']],
        text=corr.round(2).values,
        texttemplate="%{text}",
        textfont=dict(size=11, family="DM Mono"),
        zmin=-1, zmax=1
    ))
    fig.update_layout(**dark_layout("Matrice de Corrélation — Variables Numériques", height=480))
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("""
    <p style='color:#d1fae5; font-size:0.95rem; line-height:1.8; margin-bottom:1.5rem;'>
    La matrice révèle une <strong>corrélation quasi-parfaite (r ≈ 0.99)</strong> entre la consommation 
    combinée (L/100km) et les émissions CO₂, confirmant la fiabilité du modèle de régression. 
    La consommation en ville est légèrement plus prédictive que sur autoroute.
    </p>
    """, unsafe_allow_html=True)

    # ── Coefficients du modèle ──
    st.markdown("<h3 style='color:#22c55e; font-size:1rem; letter-spacing:0.08em; text-transform:uppercase;'>Poids des Variables dans le Modèle</h3>", unsafe_allow_html=True)

    ohe = pipeline.named_steps['preprocessor'].named_transformers_['cat']
    cat_col_names = ohe.get_feature_names_out(cat_features).tolist()
    all_feat_names = num_features + cat_col_names
    coefficients = pipeline.named_steps['model'].coef_

    coef_df = pd.DataFrame({
        'Feature': all_feat_names,
        'Coefficient': coefficients,
        'AbsCoef': np.abs(coefficients)
    }).sort_values('AbsCoef', ascending=False).head(18)

    coef_df['Color'] = coef_df['Coefficient'].apply(lambda x: '#22c55e' if x > 0 else '#ef4444')
    coef_df['Feature_Short'] = coef_df['Feature'].str.replace('Fuel Consumption ', 'Conso. ').str.replace('Vehicle Class_', 'Classe: ').str.replace('Fuel Type_', 'Carburant: ')

    fig = go.Figure(go.Bar(
        x=coef_df['Coefficient'],
        y=coef_df['Feature_Short'],
        orientation='h',
        marker_color=coef_df['Color'],
        marker_line_width=0,
        opacity=0.9
    ))
    fig.update_layout(**dark_layout("Coefficients du modèle de régression linéaire (Top 18)", height=520))
    st.plotly_chart(fig, use_container_width=True)

    # ── Scatter Prédit vs Réel ──
    col_a, col_b = st.columns(2)
    with col_a:
        pred_df = pd.DataFrame({'Réel': y_test.values, 'Prédit': y_pred})
        fig = px.scatter(
            pred_df.sample(min(1000, len(pred_df)), random_state=42),
            x='Réel', y='Prédit', opacity=0.6,
            color_discrete_sequence=['#22c55e']
        )
        min_val = min(pred_df['Réel'].min(), pred_df['Prédit'].min())
        max_val = max(pred_df['Réel'].max(), pred_df['Prédit'].max())
        fig.add_shape(type="line", x0=min_val, y0=min_val, x1=max_val, y1=max_val,
                      line=dict(color="#f59e0b", dash="dash", width=2))
        fig.update_layout(**dark_layout("Valeurs Réelles vs Prédites — Jeu de test", height=400))
        st.plotly_chart(fig, use_container_width=True)

    # ── Distribution résidus ──
    with col_b:
        residuals = y_test.values - y_pred
        fig = px.histogram(
            x=residuals, nbins=50,
            color_discrete_sequence=['#4ade80'],
            labels={'x': 'Résidu (g/km)'}
        )
        fig.update_traces(opacity=0.85, marker_line_width=0)
        fig.add_vline(x=0, line_color="#f59e0b", line_dash="dash",
                      annotation_text="Résidu = 0", annotation_font_color="#f59e0b")
        fig.update_layout(**dark_layout("Distribution des Résidus", height=400))
        st.plotly_chart(fig, use_container_width=True)

    # ── Évolution CO2 par cylindrée ──
    bins = [0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 10.0]
    labels_bins = ['≤1.5L', '1.5–2.0L', '2.0–2.5L', '2.5–3.0L', '3.0–3.5L', '3.5–4.0L', '4.0–5.0L', '>5.0L']
    df_copy = df.copy()
    df_copy['Engine_Bin'] = pd.cut(df_copy['Engine Size(L)'], bins=bins, labels=labels_bins)
    engine_co2 = df_copy.groupby('Engine_Bin', observed=True)['CO2 Emissions(g/km)'].agg(['mean','std','count']).reset_index()

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=engine_co2['Engine_Bin'].astype(str),
        y=engine_co2['mean'],
        error_y=dict(type='data', array=engine_co2['std'], visible=True, color='rgba(34,197,94,0.4)'),
        marker_color='#22c55e', opacity=0.85, name='CO₂ moyen'
    ))
    fig.update_layout(**dark_layout("CO₂ moyen par tranche de cylindrée (avec écart-type)", height=380))
    st.plotly_chart(fig, use_container_width=True)

    # ── Métriques modèle ──
    st.markdown("---")
    st.markdown("<h3 style='color:#22c55e; font-size:1rem; letter-spacing:0.08em; text-transform:uppercase;'>Performance du Modèle</h3>", unsafe_allow_html=True)
    m1, m2, m3 = st.columns(3)
    with m1:
        st.metric("R² (Coefficient de détermination)", f"{model_metrics['r2']:.4f}", "≈ 99% de variance expliquée")
    with m2:
        st.metric("MAE (Erreur absolue moyenne)", f"{model_metrics['mae']:.2f} g/km", "Erreur moyenne par prédiction")
    with m3:
        st.metric("RMSE (Racine erreur quadratique)", f"{model_metrics['rmse']:.2f} g/km", "Pénalise les grandes erreurs")

    # ── Insights ──
    st.markdown("---")
    st.markdown("""
    <h3 style='color:#22c55e; font-size:1rem; letter-spacing:0.08em; text-transform:uppercase;'>Insights & Conclusions</h3>

    <p style='color:#d1fae5; font-size:0.95rem; line-height:1.8;'>
    <strong>1. La consommation de carburant est le prédicteur dominant.</strong> Avec une corrélation 
    de 0.99, la consommation combinée (L/100 km) explique à elle seule quasiment toute la variance 
    des émissions CO₂. Cela s'explique par la chimie : chaque litre d'essence brûlé génère une 
    quantité fixe de CO₂ (~2.31 kg/L pour l'essence, ~2.68 kg/L pour le diesel).
    </p>
    <p style='color:#d1fae5; font-size:0.95rem; line-height:1.8;'>
    <strong>2. La cylindrée influence indirectement les émissions.</strong> Un moteur plus grand 
    consomme davantage, ce qui se traduit mécaniquement par plus de CO₂. Les SUV standard 
    et les camionnettes sont systématiquement au-dessus de 300 g/km.
    </p>
    <p style='color:#d1fae5; font-size:0.95rem; line-height:1.8;'>
    <strong>3. Le type de carburant crée des effets de catégorie non-linéaires.</strong> L'éthanol E85 
    présente des émissions CO₂ officielles faibles, mais cela ne reflète pas l'impact total 
    (production agricole, transport). Le diesel, bien qu'efficace en énergie, reste controversé 
    sur les émissions de particules fines.
    </p>
    <p style='color:#d1fae5; font-size:0.95rem; line-height:1.8;'>
    <strong>4. Limites de l'analyse.</strong> Ce dataset couvre les émissions homologuées, qui 
    diffèrent des conditions réelles de conduite (typiquement 20-30% plus élevées). Les véhicules 
    électriques et hybrides rechargeables sont absents, ce qui limite la comparaison 
    avec les technologies émergentes.
    </p>
    """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 4 — PRÉDICTEUR CO₂
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🤖  Prédicteur CO₂":

    st.markdown("""
    <h1 style='color:#f0fdf4; margin-bottom:0.3rem;'>Prédicteur CO₂</h1>
    <p style='color:#6ee7b7; font-size:0.9rem; margin-bottom:1.5rem;'>
    Régression Linéaire Multiple · sklearn Pipeline · R² = {:.4f}
    </p>
    """.format(model_metrics['r2']), unsafe_allow_html=True)

    col_form, col_result = st.columns([1, 1])

    with col_form:
        st.markdown("<p style='color:#22c55e; font-weight:600; font-size:0.85rem; text-transform:uppercase; letter-spacing:0.08em;'>Caractéristiques du Véhicule</p>", unsafe_allow_html=True)

        engine_size = st.slider("Cylindrée (L)", 0.9, 8.4, 2.0, step=0.1)
        cylinders = st.selectbox("Nombre de cylindres", sorted(df['Cylinders'].unique()), index=2)
        fc_city = st.slider("Consommation ville (L/100 km)", 4.0, 30.0, 10.0, step=0.1)
        fc_hwy = st.slider("Consommation autoroute (L/100 km)", 4.0, 25.0, 8.0, step=0.1)
        fc_comb = st.slider("Consommation combinée (L/100 km)", 4.0, 27.0, 9.0, step=0.1)

        vehicle_class = st.selectbox("Catégorie de véhicule", sorted(df['Vehicle Class'].unique()))
        fuel_type_opt = st.selectbox("Type de carburant", df['Fuel Type'].unique(),
                                     format_func=lambda x: {'X':'Essence régulier','Z':'Essence premium','E':'Éthanol E85','D':'Diesel','N':'Gaz naturel'}.get(x, x))
        trans_type = st.selectbox("Type de transmission",
                                  ['A','AS','M','AM','AV'],
                                  format_func=lambda x: {'A':'Automatique','AS':'Auto. séquentielle','M':'Manuelle','AM':'Auto. man.','AV':'CVT (continue)'}.get(x, x))

        predict_btn = st.button("🔮  Prédire les émissions CO₂", use_container_width=True)

    with col_result:
        st.markdown("<p style='color:#22c55e; font-weight:600; font-size:0.85rem; text-transform:uppercase; letter-spacing:0.08em;'>Résultat de la Prédiction</p>", unsafe_allow_html=True)

        if predict_btn:
            input_df = pd.DataFrame({
                'Engine Size(L)': [engine_size],
                'Cylinders': [cylinders],
                'Fuel Consumption City (L/100 km)': [fc_city],
                'Fuel Consumption Hwy (L/100 km)': [fc_hwy],
                'Fuel Consumption Comb (L/100 km)': [fc_comb],
                'Vehicle Class': [vehicle_class],
                'Fuel Type': [fuel_type_opt],
                'Trans_Type': [trans_type]
            })

            prediction = pipeline.predict(input_df)[0]

            # Niveau d'émission
            if prediction < 150:
                level, color, emoji = "Très faible", "#22c55e", "🟢"
            elif prediction < 200:
                level, color, emoji = "Faible", "#4ade80", "🟡"
            elif prediction < 250:
                level, color, emoji = "Modéré", "#f59e0b", "🟠"
            elif prediction < 300:
                level, color, emoji = "Élevé", "#fb923c", "🔴"
            else:
                level, color, emoji = "Très élevé", "#ef4444", "⛔"

            pct = (prediction - df['CO2 Emissions(g/km)'].min()) / (df['CO2 Emissions(g/km)'].max() - df['CO2 Emissions(g/km)'].min())

            st.markdown(f"""
            <div style='background:rgba(19,77,46,0.5); border:1px solid {color}; 
                 border-radius:16px; padding:2rem; text-align:center; margin:1rem 0;'>
                <div style='font-size:0.85rem; color:#6ee7b7; text-transform:uppercase; 
                     letter-spacing:0.1em; margin-bottom:0.5rem;'>Émissions estimées</div>
                <div style='font-size:3.5rem; font-weight:700; color:{color}; 
                     font-family:"DM Mono", monospace; line-height:1;'>
                    {prediction:.0f}
                </div>
                <div style='font-size:1rem; color:#a7f3d0; margin-bottom:1rem;'>g CO₂ / km</div>
                <div style='font-size:1.1rem; font-weight:600; color:{color};'>{emoji} Niveau : {level}</div>
            </div>
            """, unsafe_allow_html=True)

            st.progress(min(pct, 1.0))
            st.markdown(f"<p style='color:#6ee7b7; font-size:0.8rem; text-align:center;'>Percentile dans le dataset : {pct*100:.0f}%</p>", unsafe_allow_html=True)

            # Comparaison avec moyennes
            st.markdown("<br>", unsafe_allow_html=True)
            class_avg = df[df['Vehicle Class'] == vehicle_class]['CO2 Emissions(g/km)'].mean()
            global_avg = df['CO2 Emissions(g/km)'].mean()
            diff_class = prediction - class_avg
            diff_global = prediction - global_avg

            c1, c2 = st.columns(2)
            with c1:
                delta_text = f"+{diff_class:.0f}" if diff_class > 0 else f"{diff_class:.0f}"
                st.metric("vs. Moyenne de la catégorie", f"{class_avg:.0f} g/km", f"{delta_text} g/km")
            with c2:
                delta_text2 = f"+{diff_global:.0f}" if diff_global > 0 else f"{diff_global:.0f}"
                st.metric("vs. Moyenne globale", f"{global_avg:.0f} g/km", f"{delta_text2} g/km")
        else:
            st.markdown("""
            <div style='background:rgba(19,77,46,0.3); border:1px dashed rgba(34,197,94,0.3); 
                 border-radius:16px; padding:3rem; text-align:center; margin:1rem 0;'>
                <div style='font-size:2.5rem; margin-bottom:1rem;'>🔮</div>
                <div style='color:#6ee7b7; font-size:0.95rem;'>
                    Renseignez les caractéristiques du véhicule<br>
                    et cliquez sur <strong style='color:#22c55e;'>Prédire</strong>
                </div>
            </div>
            """, unsafe_allow_html=True)

        # Infos modèle
        st.markdown("---")
        st.markdown("<p style='color:#22c55e; font-weight:600; font-size:0.8rem; text-transform:uppercase; letter-spacing:0.08em;'>Performance du Modèle</p>", unsafe_allow_html=True)
        mi1, mi2, mi3 = st.columns(3)
        with mi1:
            st.metric("R²", f"{model_metrics['r2']:.4f}")
        with mi2:
            st.metric("MAE", f"{model_metrics['mae']:.2f} g/km")
        with mi3:
            st.metric("RMSE", f"{model_metrics['rmse']:.2f} g/km")
