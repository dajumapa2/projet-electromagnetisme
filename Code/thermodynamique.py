"""
Bilan énergétique et échauffement du dock de charge (chapitre 4).
Projet : Chargeur sans fil pour base isolée – CPI2 Électromagnétisme I.

Utilise les données du sujet (tableau p. 10).
Modèle simple : C dT/dt = P_joule_dock - H*(T - Ta)
Résolution numérique par méthode d'Euler + calcul analytique du régime cyclique stabilisé.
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
print(f"Constante de temps thermique τ = C/H = {C_dock/H_echange/3600:.2f} h")

# Équilibre si charge permanente
T_eq_charge = T_ambiante + P_joule_primaire / H_echange
print(f"Température d'équilibre en charge continue : {T_eq_charge:.1f} °C")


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


def simuler_cycles(n_cycles=12, temps_pause_s=1800, dt=2.0):
    """
    Simule plusieurs cycles charge / pause.
    Retourne les temps et températures concaténés, ainsi que les pics successifs.
    """
    t_total = []
    T_total = []
    pics = []          # température max de chaque cycle (fin de charge)
    creux = []         # température min de chaque cycle (fin de pause)
    T_courant = T_ambiante
    temps_cumule = 0.0

    for cycle in range(n_cycles):
        # Phase de charge
        t_ch, T_ch = simuler_phase(T_courant, duree_charge_s, P_joule_primaire, dt=dt)
        t_total.extend(temps_cumule + t_ch)
        T_total.extend(T_ch)
        T_courant = T_ch[-1]
        pics.append(T_courant)
        temps_cumule += duree_charge_s

        # Phase de pause (P = 0)
        t_p, T_p = simuler_phase(T_courant, temps_pause_s, 0.0, dt=dt)
        t_total.extend(temps_cumule + t_p)
        T_total.extend(T_p)
        T_courant = T_p[-1]
        creux.append(T_courant)
        temps_cumule += temps_pause_s

    return np.array(t_total), np.array(T_total), np.array(pics), np.array(creux)


def regime_cyclique_analytique(temps_pause_s):
    """
    Calcule analytiquement les températures min et max du régime périodique stabilisé.
    """
    tau = C_dock / H_echange
    T_eq = T_ambiante + P_joule_primaire / H_echange

    # Facteurs d'amortissement
    alpha = np.exp(-duree_charge_s / tau)   # pendant la charge
    beta = np.exp(-temps_pause_s / tau)     # pendant la pause

    # T_max = T_eq - (T_eq - T_min) * alpha
    # T_min = T_a + (T_max - T_a) * beta
    denom = 1.0 - alpha * beta
    T_max_cyc = (T_eq * (1 - alpha) + T_ambiante * alpha * beta - T_ambiante * beta * (1 - alpha)) / denom
    T_min_cyc = T_ambiante + (T_max_cyc - T_ambiante) * beta

    return T_min_cyc, T_max_cyc


def etude_cadence():
    """
    Étudie l'influence du temps de pause, détermine le temps de pause minimal
    pour rester sous Tmax en régime cyclique stabilisé, et génère les figures.
    """
    print("\n=== Recherche du temps de pause minimal (régime cyclique) ===")

    # Essais de différents temps de pause
    pauses_min = [5, 10, 15, 20, 30, 45, 60, 90, 120]
    resultats = []

    for pause_min in pauses_min:
        pause_s = pause_min * 60
        Tmin_a, Tmax_a = regime_cyclique_analytique(pause_s)
        resultats.append((pause_min, Tmin_a, Tmax_a))
        print(f"Pause {pause_min:3d} min → Tmin cycl. = {Tmin_a:.1f} °C | Tmax cycl. = {Tmax_a:.1f} °C")

    # Temps de pause minimal pour Tmax_cyclique <= 55 °C
    pause_min_ok = None
    for p, _, Tm in resultats:
        if Tm <= T_max + 0.1:
            pause_min_ok = p
            break

    if pause_min_ok is None:
        pause_min_ok = pauses_min[-1]
        print("Même avec de longues pauses, la température cyclique reste élevée.")
    else:
        print(f"\nTemps de pause minimal compatible (Tmax cycl. ≤ {T_max} °C) : {pause_min_ok} min")

    # Cadence maximale
    temps_cycle_min = (duree_charge_s / 60) + pause_min_ok
    cadence_max = 60.0 / temps_cycle_min
    print(f"Nombre maximal de recharges par heure : {cadence_max:.2f}")

    # ----- Figure 1 : évolution sur de nombreux cycles pour une pause donnée -----
    pause_demo = 60  # min (juste au-dessus de la limite)
    t_plot, T_plot, pics, creux = simuler_cycles(n_cycles=10, temps_pause_s=pause_demo*60)
    Tmin_a, Tmax_a = regime_cyclique_analytique(pause_demo*60)

    plt.figure(figsize=(10, 5.5))
    plt.plot(t_plot / 60, T_plot, "b-", linewidth=1.4, label="Température du dock")
    plt.axhline(T_max, color="r", linestyle="--", linewidth=1.5, label=f"Tmax autorisée = {T_max} °C")
    plt.axhline(Tmax_a, color="darkgreen", linestyle="-", linewidth=1.0, alpha=0.7,
                label=f"Tmax cyclique = {Tmax_a:.1f} °C")
    plt.xlabel("Temps (min)")
    plt.ylabel("Température (°C)")
    plt.title(f"Stabilisation cyclique – pause = {pause_demo} min")
    plt.grid(True, alpha=0.3)
    plt.legend(loc="lower right", fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, "thermo_cycles.png"), dpi=130, bbox_inches="tight")
    plt.close()

    # ----- Figure 2 : convergence des pics (stabilisation) -----
    plt.figure(figsize=(8, 4.5))
    plt.plot(np.arange(1, len(pics)+1), pics, "o-", color="C0", label="Pic de fin de charge")
    plt.axhline(Tmax_a, color="darkgreen", linestyle="--", label=f"Asymptote = {Tmax_a:.1f} °C")
    plt.xlabel("Numéro du cycle")
    plt.ylabel("Température max du cycle (°C)")
    plt.title(f"Convergence vers le régime périodique (pause = {pause_demo} min)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, "thermo_stabilisation_pics.png"), dpi=130, bbox_inches="tight")
    plt.close()

    # ----- Figure 3 : comparaison de plusieurs pauses (propre, sans traits pointillés colorés) -----
    plt.figure(figsize=(10, 5.5))
    pauses_compare = [30, 60, 120]
    colors = ["C0", "C1", "C2"]
    for pause_min, col in zip(pauses_compare, colors):
        t_c, T_c, _, _ = simuler_cycles(n_cycles=8, temps_pause_s=pause_min*60)
        plt.plot(t_c / 60, T_c, color=col, linewidth=1.4, label=f"Pause {pause_min} min")

    plt.axhline(T_max, color="r", linestyle="--", linewidth=1.5, label=f"Tmax = {T_max} °C")
    plt.xlabel("Temps (min)")
    plt.ylabel("Température (°C)")
    plt.title("Comparaison de différentes durées de pause")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, "thermo_comparaison_pauses.png"), dpi=130, bbox_inches="tight")
    plt.close()

    print("\nFigures thermiques générées.")


if __name__ == "__main__":
    print("=== Bilan thermique du dock (données du sujet) ===")
    tracer_recharge_isolee()
    etude_cadence()
    print("Terminé.")
