"""
lancer_tout.py
Génère toutes les figures du projet.
"""
import matplotlib
matplotlib.use("Agg")
import os
import sys

project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, project_root)

print("=" * 60)
print("PROJET – Chargeur sans fil pour base isolée")
print("=" * 60)

print("\n[1/4] Électrostatique...")
from Code.electrostatique import tracer_modele_ideal, tracer_modele_fini_charges
tracer_modele_ideal()
tracer_modele_fini_charges()

print("\n[2/4] Magnétostatique...")
from Code.magnetostatique import tracer_spire, etude_deux_bobines
from parametres import rayon_spire, courant_spire, n_segments_spire
tracer_spire(rayon=rayon_spire, courant=courant_spire, n_segments=n_segments_spire)
etude_deux_bobines()

print("\n[3/4] Induction / RLC...")
from Code.induction import reponse_frequence
reponse_frequence()

print("\n[4/4] Thermodynamique...")
from Code.thermodynamique import tracer_recharge_isolee, etude_cadence
tracer_recharge_isolee()
etude_cadence()

print("\n" + "=" * 60)
print("Terminé. Toutes les figures sont dans Figures/")
print("=" * 60)
