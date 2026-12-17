"""
Bilan énergétique et échauffement du dock de charge (chapitre 4).
Projet : Chargeur sans fil pour base isolée – CPI2 Électromagnétisme I.

Utilise les données du sujet (tableau p. 10).
Modèle simple : C dT/dt = P_joule_dock - H*(T - Ta)
Résolution numérique par méthode d'Euler (boucles classiques).
"""

import numpy as np
import matplotlib.pyplot as plt
import os
import sys

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

figures_dir = os.path.join(project_root, "Figures", "Thermodynamique")
os.makedirs(figures_dir, exist_ok=True)

from parametres import (
    P_joule_primaire, C_dock, T_ambiante, T_max, H_echange,
    duree_charge_s, P_bat, energie_Wh, P_primaire
)

print(f"Durée d'une recharge : {duree_charge_s/60:.1f} min")
print(f"Puissance dissipée dans le dock : {P_joule_primaire:.2f} W")
print(f"Puissance à fournir au primaire : {P_primaire:.1f} W")


def simuler_phase(T_init, duree_s, P, dt=1.0):
    """
    Simule l'évolution de la température pendant une phase (charge ou pause)
    avec la méthode d'Euler.
    """
    n_steps = int(duree_s / dt)
    t = np.zeros(n_steps + 1)
    T = np.zeros(n_steps + 1)
    T[0] = T_init
    t[0] = 0.0

    for i in range(n_steps):
        dTdt = (P - H_echange * (T[i] - T_ambiante)) / C_dock
        T[i + 1] = T[i] + dTdt * dt
        t[i + 1] = t[i] + dt

    return t, T


def tracer_recharge_isolee():
    """Trace T(t) pour une seule recharge (P = P_joule_primaire)."""
    t, T = simuler_phase(T_ambiante, duree_charge_s, P_joule_primaire, dt=2.0)

    plt.figure(figsize=(8, 5))
    plt.plot(t / 60, T, "b-", linewidth=2, label="Température du dock")
    plt.axhline(T_max, color="r", linestyle="--", label=f"Tmax = {T_max} °C")
    plt.axhline(T_ambiante, color="gray", linestyle=":", label="Ambiante")
    plt.xlabel("Temps (min)")
    plt.ylabel("Température (°C)")
    plt.title(f"Recharge isolée – P_diss = {P_joule_primaire:.1f} W")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, "thermo_recharge_isolee.png"), dpi=120, bbox_inches="tight")
    plt.close()

    print(f"Température en fin de recharge isolée : {T[-1]:.1f} °C")


def simuler_cycles(n_cycles=6, temps_pause_s=1800):
    """
    Simule plusieurs cycles charge / pause.
    Retourne les temps et températures concaténés.
    """
    t_total = []
    T_total = []
    T_courant = T_ambiante
    temps_cumule = 0.0

    for cycle in range(n_cycles):
        # Phase de charge
        t_ch, T_ch = simuler_phase(T_courant, duree_charge_s, P_joule_primaire, dt=2.0)
        t_total.extend(temps_cumule + t_ch)
        T_total.extend(T_ch)
        T_courant = T_ch[-1]
        temps_cumule += duree_charge_s

        # Phase de pause (P = 0)
        if cycle < n_cycles - 1 or True:  # on fait toujours la pause
            t_p, T_p = simuler_phase(T_courant, temps_pause_s, 0.0, dt=2.0)
            t_total.extend(temps_cumule + t_p)
            T_total.extend(T_p)
            T_courant = T_p[-1]
            temps_cumule += temps_pause_s

    return np.array(t_total), np.array(T_total), T_courant


def etude_cadence():
    """
    Étudie l'influence du temps de pause et détermine le temps de pause minimal
    pour rester sous Tmax en régime cyclique.
    """
    print("\n=== Recherche du temps de pause minimal ===")

    # Essais de différents temps de pause
    pauses_min = [5, 10, 15, 20, 30, 45, 60]
    resultats = []

    for pause_min in pauses_min:
        pause_s = pause_min * 60
        _, T_arr, _ = simuler_cycles(n_cycles=8, temps_pause_s=pause_s)
        T_max_atteinte = np.max(T_arr)
        resultats.append((pause_min, T_max_atteinte))
        print(f"Pause {pause_min:2d} min → Tmax atteinte = {T_max_atteinte:.1f} °C")

    # Temps de pause minimal pour Tmax <= 55 °C
    pause_min_ok = None
    for p, Tm in resultats:
        if Tm <= T_max + 0.5:  # petite marge numérique
            pause_min_ok = p
            break

    if pause_min_ok is None:
        pause_min_ok = pauses_min[-1]
        print("Même avec de longues pauses, la température reste élevée.")
    else:
        print(f"\nTemps de pause minimal compatible : {pause_min_ok} min")

    # Cadence maximale
    temps_cycle_min = (duree_charge_s / 60) + pause_min_ok
    cadence_max = 60.0 / temps_cycle_min
    print(f"Nombre maximal de recharges par heure : {cadence_max:.2f}")

    # Tracé pour une pause raisonnable (ex. 30 min) sur plusieurs cycles
    t_plot, T_plot, _ = simuler_cycles(n_cycles=5, temps_pause_s=30*60)

    plt.figure(figsize=(9, 5))
    plt.plot(t_plot / 60, T_plot, "b-", linewidth=1.5)
    plt.axhline(T_max, color="r", linestyle="--", label=f"Tmax = {T_max} °C")
    plt.xlabel("Temps (min)")
    plt.ylabel("Température (°C)")
    plt.title("Évolution de T(t) sur plusieurs cycles (pause = 30 min)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, "thermo_cycles.png"), dpi=120, bbox_inches="tight")
    plt.close()

    # Comparaison de plusieurs pauses
    plt.figure(figsize=(9, 5))
    for pause_min in [10, 20, 40]:
        t_c, T_c, _ = simuler_cycles(n_cycles=4, temps_pause_s=pause_min*60)
        plt.plot(t_c / 60, T_c, label=f"Pause {pause_min} min")
    plt.axhline(T_max, color="r", linestyle="--", label="Tmax")
    plt.xlabel("Temps (min)")
    plt.ylabel("Température (°C)")
    plt.title("Comparaison de différentes durées de pause")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, "thermo_comparaison_pauses.png"), dpi=120, bbox_inches="tight")
    plt.close()

    print("Figures thermiques générées.")


if __name__ == "__main__":
    print("=== Bilan thermique du dock (données du sujet) ===")
    tracer_recharge_isolee()
    etude_cadence()
    print("Terminé.")
