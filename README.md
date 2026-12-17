# Chargeur sans fil pour base isolée – Dossier de code

CPI 2 – S3 – Électromagnétisme I  
Date de rendu : 18 décembre 2026

## Contenu

- `parametres.py` : tous les paramètres (justifiés + données du sujet)
- `Code/electrostatique.py` : modèle idéal + effets de bord (discrétisation + lignes de champ)
- `Code/magnetostatique.py` : spire + étude de deux bobines (uniformité, a_opt ≈ R)
- `Code/induction.py` : réponse fréquentielle du RLC série (passe-bande, f0 ≈ 100 kHz)
- `Code/thermodynamique.py` : recharge isolée + cycles charge/pause (données du sujet)
- `Figures/` : tous les graphiques générés
- `lancer-tout.py` : régénère l’ensemble des figures

## Paramètres principaux retenus

- Condensateur d’accord : L=ℓ=8 cm, d=0,5 mm, U=50 V
- Bobines : R=5 cm, N=12, a_Helmholtz ≈ R
- RLC : L_b=18 µH, C=141 nF → f0=100 kHz
- Thermique : valeurs exactes du sujet (C_dock=450 J/K, H=0,040 W/K, etc.)

## Exécution

```bash
python3 lancer-tout.py
```

Les figures sont sauvegardées dans `Figures/`.
