"""
Étude électrostatique d'un condensateur plan.
Projet : Chargeur sans fil pour base isolée – CPI2 Électromagnétisme I.

Modèle idéal : lignes parallèles et équipotentielles horizontales.
Modèle fini : superposition de charges linéiques (2D) pour les effets de bord.
Paramètres issus de parametres.py (justifiés dans Parametres_Chargeur_Sans_Fil_Justifies.md).
"""

import numpy as np
import matplotlib.pyplot as plt
import os
import sys

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from parametres import epsilon_0, longueur, largeur, distance, tension

figures_dir = os.path.join(project_root, "Figures", "Electrostatique")
os.makedirs(figures_dir, exist_ok=True)

E_ideal = tension / distance
C_theo = epsilon_0 * longueur * largeur / distance

print(f"Paramètres utilisés : L = {longueur*100:.1f} cm, ℓ = {largeur*100:.1f} cm, "
      f"d = {distance*1000:.1f} mm, U = {tension:.0f} V")
print(f"Champ idéal E = U/d = {E_ideal:.0f} V/m")
print(f"Capacité théorique C = ε₀ A / d = {C_theo*1e12:.1f} pF")


def tracer_modele_ideal():
    """
    Figures du modèle idéal (sans effet de bord).
    Écart visuel agrandi et centré pour la lisibilité (proportions réelles d/L très faibles).
    """
    # Échelle visuelle pour que les plaques soient bien visibles
    d_vis = 0.04
    L_vis = 0.14
    x_vals = np.linspace(-L_vis * 0.55, L_vis * 0.55, 120)
    y_vals = np.linspace(-d_vis * 0.35, d_vis * 1.35, 100)
    grille_x, grille_y = np.meshgrid(x_vals, y_vals)

    Ey = np.where((grille_y > 0) & (grille_y < d_vis), 1.0, np.nan)
    Ex = np.zeros_like(Ey)
    V = np.where((grille_y >= 0) & (grille_y <= d_vis),
                 (d_vis - grille_y) / d_vis * tension, np.nan)

    # Lignes de champ
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    ax.streamplot(grille_x * 1e2, grille_y * 1e2, Ex, Ey,
                  color="black", density=1.5, linewidth=0.9, arrowsize=1.15)
    ax.plot([-L_vis/2*1e2, L_vis/2*1e2], [0, 0], "k-", lw=3)
    ax.plot([-L_vis/2*1e2, L_vis/2*1e2], [d_vis*1e2, d_vis*1e2], "k-", lw=3)
    ax.set_xlabel("x (cm)")
    ax.set_ylabel("y (cm)")
    ax.set_title("Lignes de champ (sans effet de bord)")
    ax.set_ylim(y_vals[0]*1e2, y_vals[-1]*1e2)
    fig.tight_layout()
    fig.savefig(os.path.join(figures_dir, "ideal_lignes_champ.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Équipotentielles
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    niveaux = np.linspace(5, 45, 9)
    cs = ax.contour(grille_x * 1e2, grille_y * 1e2, V, levels=niveaux, colors="steelblue", linewidths=1.3)
    ax.clabel(cs, inline=True, fontsize=8, fmt=lambda x: f"{x:.0f} V")
    ax.plot([-L_vis/2*1e2, L_vis/2*1e2], [0, 0], "k-", lw=3)
    ax.plot([-L_vis/2*1e2, L_vis/2*1e2], [d_vis*1e2, d_vis*1e2], "k-", lw=3)
    ax.set_xlabel("x (cm)")
    ax.set_ylabel("y (cm)")
    ax.set_title("Surfaces équipotentielles (sans effet de bord)")
    ax.set_ylim(y_vals[0]*1e2, y_vals[-1]*1e2)
    fig.tight_layout()
    fig.savefig(os.path.join(figures_dir, "ideal_equipotentielles.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Superposition
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    ax.contour(grille_x * 1e2, grille_y * 1e2, V, levels=niveaux, colors="gray", linestyles="--", alpha=0.6)
    ax.streamplot(grille_x * 1e2, grille_y * 1e2, Ex, Ey,
                  color="black", density=1.4, linewidth=0.85, arrowsize=1.05)
    ax.plot([-L_vis/2*1e2, L_vis/2*1e2], [0, 0], "k-", lw=3.2)
    ax.plot([-L_vis/2*1e2, L_vis/2*1e2], [d_vis*1e2, d_vis*1e2], "k-", lw=3.2)
    ax.text(0, -0.25, "Plaque +", ha="center", va="top", fontsize=10)
    ax.text(0, d_vis*1e2 + 0.25, "Plaque −", ha="center", va="bottom", fontsize=10)
    ax.set_xlabel("x (cm)")
    ax.set_ylabel("y (cm)")
    ax.set_title("Lignes de champ et équipotentielles (sans effet de bord)")
    ax.set_ylim(y_vals[0]*1e2, y_vals[-1]*1e2)
    fig.tight_layout()
    fig.savefig(os.path.join(figures_dir, "ideal_combine.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


def calculer_champ_potentiel_charges(N=60, Lx=2.0, Ly=1.2, Nx=200, Ny=140):
    """
    Plaques modélisées par N charges linéiques égales (superposition 2D).
    Géométrie en unités arbitraires pour une visualisation claire des effets de bord.
    Le potentiel est recalé pour que V ≈ tension près de la plaque + et V ≈ 0 près de la plaque −.
    """
    x = np.linspace(0, Lx, Nx)
    y = np.linspace(0, Ly, Ny)
    X, Y = np.meshgrid(x, y)

    # Géométrie visuelle (unités arbitraires)
    x_start, x_end = 0.45, 1.55
    y_bottom, y_top = 0.30, 0.90

    x_charges = np.linspace(x_start, x_end, N)
    lambda_plus = 1.0
    lambda_minus = -1.0

    V = np.zeros_like(X)
    Ex = np.zeros_like(X)
    Ey = np.zeros_like(X)

    eps = 1e-8
    for xc in x_charges:
        # Plaque +
        r2 = (X - xc)**2 + (Y - y_bottom)**2 + eps
        r = np.sqrt(r2)
        V += -lambda_plus * np.log(r)
        Ex += lambda_plus * (X - xc) / r2
        Ey += lambda_plus * (Y - y_bottom) / r2

        # Plaque −
        r2 = (X - xc)**2 + (Y - y_top)**2 + eps
        r = np.sqrt(r2)
        V += -lambda_minus * np.log(r)
        Ex += lambda_minus * (X - xc) / r2
        Ey += lambda_minus * (Y - y_top) / r2

    # Recalage du potentiel : V ≈ tension près plaque +, V ≈ 0 près plaque −
    idx_x_mid = np.argmin(np.abs(x - (x_start + x_end) / 2))
    idx_y_bot = np.argmin(np.abs(y - (y_bottom + 0.01)))
    idx_y_top = np.argmin(np.abs(y - (y_top - 0.01)))
    V_bot = V[idx_y_bot, idx_x_mid]
    V_top = V[idx_y_top, idx_x_mid]
    dV = V_bot - V_top
    if abs(dV) > 1e-12:
        scale = tension / dV
        V = (V - V_top) * scale
        Ex *= scale
        Ey *= scale

    return X, Y, V, Ex, Ey, x, y, x_start, x_end, y_bottom, y_top


def tracer_modele_fini_charges():
    """
    Figures du modèle fini (effets de bord) via superposition de charges ponctuelles.
    Géométrie basée sur les paramètres réels (L, d).
    """
    X, Y, V, Ex, Ey, x, y, x_start, x_end, y_bottom, y_top = calculer_champ_potentiel_charges()

    def tracer_plaques(ax):
        ax.plot([x_start, x_end], [y_bottom, y_bottom], "k-", lw=2.8)
        ax.plot([x_start, x_end], [y_top, y_top], "k-", lw=2.8)
        ax.text(x_start + 0.05, y_bottom - 0.03, "Plaque +", ha="left", va="top", fontsize=10)
        ax.text(x_start + 0.05, y_top + 0.03, "Plaque −", ha="left", va="bottom", fontsize=10)

    niveaux = np.linspace(2, tension - 2, 9)

    # Lignes de champ
    fig1, ax1 = plt.subplots(figsize=(8.5, 5.0))
    ax1.streamplot(X, Y, Ex, Ey, color="crimson", density=1.4, linewidth=0.85, arrowsize=1.1)
    tracer_plaques(ax1)
    ax1.set_xlabel("x (u.a.)")
    ax1.set_ylabel("y (u.a.)")
    ax1.set_title("Lignes de champ (charges linéiques – effet de bord)")
    ax1.set_xlim(0, 2.0)
    ax1.set_ylim(0, 1.2)
    ax1.set_aspect("equal")
    fig1.tight_layout()
    fig1.savefig(os.path.join(figures_dir, "F1_lignes_champ_charges.png"), dpi=160, bbox_inches="tight")
    plt.close(fig1)

    # Équipotentielles
    fig2, ax2 = plt.subplots(figsize=(8.5, 5.0))
    cs = ax2.contour(X, Y, V, levels=niveaux, cmap="coolwarm", linewidths=1.2)
    ax2.clabel(cs, inline=True, fontsize=7, fmt=lambda x: f"{x:.0f} V")
    tracer_plaques(ax2)
    ax2.set_xlabel("x (u.a.)")
    ax2.set_ylabel("y (u.a.)")
    ax2.set_title("Surfaces équipotentielles (charges linéiques – effet de bord)")
    ax2.set_xlim(0, 2.0)
    ax2.set_ylim(0, 1.2)
    ax2.set_aspect("equal")
    fig2.tight_layout()
    fig2.savefig(os.path.join(figures_dir, "F2_equipotentielles_charges.png"), dpi=160, bbox_inches="tight")
    plt.close(fig2)

    # Superposition
    fig4, ax4 = plt.subplots(figsize=(8.5, 5.2))
    cs4 = ax4.contour(X, Y, V, levels=niveaux, colors="gray", linestyles="--", linewidths=0.9, alpha=0.7)
    ax4.clabel(cs4, inline=True, fontsize=6, fmt=lambda x: f"{x:.0f} V")
    ax4.streamplot(X, Y, Ex, Ey, color="red", density=1.3, linewidth=0.8, arrowsize=1.05)
    tracer_plaques(ax4)
    ax4.set_xlabel("x (u.a.)")
    ax4.set_ylabel("y (u.a.)")
    ax4.set_title("Lignes de champ et équipotentielles (charges linéiques)")
    ax4.set_xlim(0, 2.0)
    ax4.set_ylim(0, 1.2)
    ax4.set_aspect("equal")
    fig4.tight_layout()
    fig4.savefig(os.path.join(figures_dir, "F1F2_combine_charges.png"), dpi=160, bbox_inches="tight")
    plt.close(fig4)

    # Comparaison champ central
    # Le champ calculé est en V / u.a. ; on le met à l'échelle pour que le centre
    # corresponde au modèle idéal E = U/d (unités réelles).
    idx_x_mid = np.argmin(np.abs(x - (x_start + x_end) / 2))
    Ey_central = Ey[:, idx_x_mid]
    # Valeur au milieu de l'intervalle entre plaques
    y_mid = (y_bottom + y_top) / 2
    idx_y_mid = np.argmin(np.abs(y - y_mid))
    E_centre = Ey_central[idx_y_mid]
    if abs(E_centre) > 1e-12:
        Ey_phys = Ey_central * (E_ideal / E_centre)
    else:
        Ey_phys = Ey_central

    # Conversion des positions y (u.a.) en millimètres réels
    # Séparation visuelle y_top - y_bottom correspond à la distance réelle d
    y_phys_mm = (y - y_bottom) / (y_top - y_bottom) * (distance * 1000)
    y_bottom_mm = 0.0
    y_top_mm = distance * 1000

    fig3, ax3 = plt.subplots(figsize=(8.0, 4.6))
    ax3.plot(y_phys_mm, Ey_phys, color="#1f77b4", lw=2.2, label="Champ calculé (charges linéiques)")
    # Modèle idéal : constant uniquement entre les plaques
    ax3.plot([y_bottom_mm, y_top_mm], [E_ideal, E_ideal], color="#d62728", ls="--", lw=1.8,
             label=r"Modèle idéal $E = U/d$ (entre plaques)")
    ax3.axvline(y_bottom_mm, color="k", ls=":", alpha=0.5)
    ax3.axvline(y_top_mm, color="k", ls=":", alpha=0.5)
    ax3.set_xlabel("y (mm) — position entre les plaques")
    ax3.set_ylabel(r"$E_y$ (V/m)")
    ax3.set_title("Comparaison du champ central (charges linéiques)")
    ax3.grid(True, alpha=0.3)
    ax3.legend()
    fig3.tight_layout()
    fig3.savefig(os.path.join(figures_dir, "F3_comparaison_champ_charges.png"), dpi=160, bbox_inches="tight")
    plt.close(fig3)


if __name__ == "__main__":
    print("Figures modèle idéal...")
    tracer_modele_ideal()
    print("Figures modèle charges linéiques...")
    tracer_modele_fini_charges()
    print(f"Figures enregistrées dans : {figures_dir}")
