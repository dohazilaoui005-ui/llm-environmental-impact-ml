# llm-energy-wh

Prediction de la consommation energetique (Wh) des requetes LLM par une
regression lineaire ecrite en NumPy (descente de gradient sur la MSE, sans
bibliotheque d'ML). Jeu de donnees : ejhusom/llm-inference-energy-consumption.
Axes traites : 4 (Scalability) et 5 (Sustainability).

## Installation
```bash
python -m venv .venv
source .venv/bin/activate        # Windows : .venv\Scripts\activate
pip install -r requirements.txt
pip install -r requirements-manim.txt   # optionnel (animations)
```

## Lancer
```bash
python -m scripts.run_pipeline --synthetic   # test du code uniquement
python -m scripts.run_pipeline               # vraies donnees (apres TARGET_UNIT)
python -m pytest -q
```

## Repartition
| Membre | Role | Dossiers |
|---|---|---|
| Doha | Depot, modele NumPy, anti-fuite, integration Axes 4 et 5 | src/config.py, src/model/, src/axes/, scripts/, tests/test_model, test_no_leakage, test_rules |
| Nouha | Animations Manim, validation Axes 4 et 5 | animations/, reports/animations/, tests/test_axes_validation.py, docs/validation_report.md |
| Ali | Donnees : chargement, unite, nettoyage, split, standardisation | data/, src/data/, tests/test_units.py, docs/data_dictionary.md |
| Samira | Application, figures, notebook, slides, video | app/, src/viz/, notebooks/, docs/slides_plan.md, docs/video_script.md |

Regle d'or : on ne modifie pas un fichier dont on n'est pas proprietaire.
