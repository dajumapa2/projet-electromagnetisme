"""
parametres.py
Fichier central de paramètres du projet « Chargeur sans fil pour base isolée ».
Valeurs justifiées (voir Parametres_Chargeur_Sans_Fil_Justifies.md) et données du sujet.
"""

import numpy as np

# =============================================================================
# Constantes physiques
# =============================================================================
epsilon_0 = 8.854e-12          # F/m
mu_0 = 4 * np.pi * 1e-7        # H/m

# =============================================================================
# Chapitre 1 – Électrostatique (condensateur plan)
# =============================================================================
longueur = 0.08                # m     L
largeur = 0.08                 # m     ℓ
distance = 0.0005              # m     d = 0.5 mm
tension = 50.0                 # V

# =============================================================================
# Chapitre 2 – Champ magnétique
# =============================================================================
rayon_spire = 0.05             # m     (spire seule pour visualisation)
courant_spire = 5.0            # A
n_segments_spire = 200

R_bobines = 0.05               # m     rayon des bobines plates
N_bobines = 12                 #       nombre de spires
I_bobines = 1.0                # A     courant d'étude

# =============================================================================
# Chapitre 3 – Induction / RLC
# =============================================================================
L_b = 18e-6                    # H     inductance cible ≈ 18 µH
C_accord = 141e-9              # F     ≈ 141 nF pour f0 = 100 kHz avec L = 18 µH
R_serie = 10.0                 # Ω     résistance série pédagogique

# =============================================================================
# Chapitre 4 – Énergie et thermique (données du sujet)
# =============================================================================
U_bat = 12.0                   # V
C_bat_Ah = 2.0                 # Ah
s_i = 0.20
s_f = 0.80
P_bat = 10.0                   # W

R1 = 0.40                      # Ω
I1_eff = 2.0                   # A
R2 = 0.20                      # Ω
I2_eff = 1.0                   # A

C_dock = 450.0                 # J/K
T_ambiante = 25.0              # °C
T_max = 55.0                   # °C
H_echange = 0.040              # W/K   (conductance)

# Grandeurs dérivées
energie_Wh = U_bat * C_bat_Ah * (s_f - s_i)          # Wh
duree_charge_s = energie_Wh * 3600 / P_bat           # s
P_joule_primaire = R1 * I1_eff**2                    # W
P_joule_secondaire = R2 * I2_eff**2                  # W
P_primaire = P_bat + P_joule_primaire + P_joule_secondaire  # W
