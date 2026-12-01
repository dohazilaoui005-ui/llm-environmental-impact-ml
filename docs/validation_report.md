\# Rapport de validation - Axes 4 et 5



\## 1. Périmètre et version

\- commit : `<hash>` / .npz : `<date>` / données : réelles (pas synthétiques)

\- Modèle : régression linéaire NumPy (GD sur la MSE), cible `energy\_wh` en Wh



\## 2. Contrôles mathématiques

| Contrôle | Résultat | Preuve (fichier / test) |

|---|---|---|

| Proportionnalité E(N)/N constant | à remplir | test\_projection\_is\_exactly\_proportional |

| Conversions Wh / kWh / MWh | à remplir | test\_unit\_conversions\_consistent |

| Linéarité : moyenne(pred) = pred(moyenne) | `<écart> Wh` | scripts/validation\_experiments.py \[linearity] |

| Coefficients bruts (w/σ, biais brut) | `<écart> Wh` | scripts/validation\_experiments.py \[raw\_coefficients] |

| Calcul à la main (Wh/token) | ex. 0,02 / 200 = 0,0001 Wh/token | comparé à raw\_coefficients |



\## 3. Contrôles numériques

\- GD vs moindres carrés : écart max des poids = `...` ; du biais = `...` Wh ; des prédictions = `...` Wh

&#x20; (source : \[gd\_vs\_lstsq], attendu <= 1e-6)



\## 4. Contrôles expérimentaux

\- Ablation (validation) : tableau R2 / MAE (Wh) + décision

\- Résidus par modèle (test) : erreur relative médiane + lecture

\- Sensibilité au seuil de qualité (0,7 / 0,8 / 0,9 / 0,95) : config « sobre » + lecture



\## 5. Écarts constatés et décisions

| Écart | Gravité | Décision | Responsable |

|---|---|---|---|



\## 6. Limites assumées

\- Linéarité imposée au modèle

\- Scénarios batching / saturation = hypothèses de sensibilité, pas des résultats

\- Qualité != exactitude

