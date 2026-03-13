# 🌿 CO₂ Emissions Dashboard

Application Streamlit interactive d'analyse et de prédiction des émissions CO₂ des véhicules commercialisés au Canada.

**Auteur :** Khaldi Brahim  
**Dataset :** [CO2 Emission by Vehicles — Kaggle](https://www.kaggle.com/datasets/debajyotipodder/co2-emission-by-vehicles)  
**Source originale :** Gouvernement du Canada — Ressources naturelles Canada

---

## 🚀 Lancer l'application en local

```bash
pip install -r requirements.txt
streamlit run app.py
```

## 📄 Structure de l'application

| Page | Description |
|------|-------------|
| 🏠 Accueil | Présentation, contexte, 8 KPIs clés |
| 📊 Exploration | 6 visualisations Plotly + filtres interactifs |
| 🔍 Analyse Approfondie | Corrélations, coefficients ML, résidus, insights |
| 🤖 Prédicteur CO₂ | Prédiction en temps réel avec le modèle sklearn |

## 🤖 Modèle Machine Learning

- **Algorithme :** Régression Linéaire Multiple
- **Pipeline :** StandardScaler + OneHotEncoder + LinearRegression
- **R² :** ~0.9970
- **Features :** Cylindrée, cylinders, consommation ville/autoroute/combinée, catégorie, carburant, transmission

## 📦 Technologies

- **Streamlit** — Interface web
- **Plotly** — Visualisations interactives
- **scikit-learn** — Modèle de régression
- **Pandas / NumPy** — Traitement des données
