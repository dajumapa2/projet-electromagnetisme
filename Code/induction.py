"""
Induction et transformateur – circuit RLC série (filtre passe-bande).
Projet : Chargeur sans fil pour base isolée – CPI2 Électromagnétisme I.

Montre que le circuit RLC série se comporte comme un filtre passe-bande
et calcule la fréquence de résonance f0 = 1/(2π √(Lb C)).
"""

import numpy as np
import matplotlib.pyplot as plt
import os
import sys

# Chemin du projet
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

figures_dir = os.path.join(project_root, "Figures", "Induction")
os.makedirs(figures_dir, exist_ok=True)

from parametres import L_b, C_accord, R_serie

def reponse_frequence():
    """
    Calcule et trace le gain |VR/V| et la phase du filtre RLC série
    en fonction de la fréquence (sortie = tension aux bornes de R).
    """
    # Fréquence de résonance
    f0 = 1.0 / (2 * np.pi * np.sqrt(L_b * C_accord))
    print(f"Fréquence de résonance f0 = {f0/1000:.1f} kHz")

    # Balayage de fréquences autour de f0 (boucle classique)
    n_points = 400
    f_min = f0 / 10
    f_max = f0 * 10
    frequences = np.zeros(n_points)
    gains = np.zeros(n_points)
    phases = np.zeros(n_points)

    for i in range(n_points):
        f = f_min + (f_max - f_min) * i / (n_points - 1)
        frequences[i] = f
        omega = 2 * np.pi * f

        # Impédance série : Z = R + j(ωL - 1/(ωC))
        Z_imag = omega * L_b - 1.0 / (omega * C_accord)
        Z_mod = np.sqrt(R_serie**2 + Z_imag**2)

        # Gain en tension VR/V = R / |Z|
        gains[i] = R_serie / Z_mod

        # Phase (en degrés)
        phases[i] = -np.degrees(np.arctan2(Z_imag, R_serie))

    # Tracé du gain
    plt.figure(figsize=(8, 5))
    plt.semilogx(frequences / 1000, gains, "b-", linewidth=2)
    plt.axvline(f0 / 1000, color="r", linestyle="--", label=f"f0 = {f0/1000:.1f} kHz")
    plt.xlabel("Fréquence (kHz)")
    plt.ylabel("|VR / V|")
    plt.title("Réponse en fréquence du circuit RLC série\n(filtre passe-bande, sortie sur R)")
    plt.grid(True, which="both", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, "rlc_gain.png"), dpi=120, bbox_inches="tight")
    plt.close()

    # Tracé de la phase
    plt.figure(figsize=(8, 5))
    plt.semilogx(frequences / 1000, phases, "g-", linewidth=2)
    plt.axvline(f0 / 1000, color="r", linestyle="--", label=f"f0 = {f0/1000:.1f} kHz")
    plt.xlabel("Fréquence (kHz)")
    plt.ylabel("Phase (degrés)")
    plt.title("Phase de la tension de sortie (RLC série)")
    plt.grid(True, which="both", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, "rlc_phase.png"), dpi=120, bbox_inches="tight")
    plt.close()

    print("Figures générées : rlc_gain.png et rlc_phase.png")


if __name__ == "__main__":
    print("=== Réponse fréquentielle du circuit RLC série ===")
    reponse_frequence()
    print("Terminé.")
