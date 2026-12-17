"""
Étude magnétostatique d'une spire circulaire (loi de Biot-Savart).
Projet : Chargeur sans fil pour base isolée – CPI2 Électromagnétisme I.
Tracé des lignes de champ magnétique et de l'intensité |B| pour une spire.
"""

import numpy as np
import matplotlib.pyplot as plt
import os
import sys

# extrait du cours d'info de CPI 1
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

figures_dir = os.path.join(project_root, "Figures")
os.makedirs(figures_dir, exist_ok=True)

from parametres import (
    rayon_spire, courant_spire, n_segments_spire,
    N_bobines, I_bobines, R_bobines
)

# np : calcul numérique (tableaux, linspace, meshgrid, opérations vectorisées...)
# plt : tracés (pcolormesh, streamplot, contour, etc.)


def discretiser_spire(rayon, centre=(0.0, 0.0, 0.0), n_segments=200):
    """
    Discrétise une spire circulaire dans le plan xy en segments de courant.

    Paramètres
    ----------
    rayon : rayon de la spire (m)
    centre : position du centre (x, y, z)
    n_segments : nombre de segments

    Retourne
    --------
    positions : centres des segments (N, 3)
    dl : vecteurs longueur élémentaire (N, 3)
    """
    theta = np.linspace(0, 2 * np.pi, n_segments, endpoint=False)
    dtheta = 2 * np.pi / n_segments

    # Positions des centres des segments
    x = centre[0] + rayon * np.cos(theta)
    y = centre[1] + rayon * np.sin(theta)
    z = np.full_like(x, centre[2])
    positions = np.column_stack((x, y, z))

    # Vecteurs dl = r dθ en direction tangentielle (−sin, cos, 0)
    dlx = -rayon * np.sin(theta) * dtheta
    dly = rayon * np.cos(theta) * dtheta
    dlz = np.zeros_like(dlx)
    dl = np.column_stack((dlx, dly, dlz))

    return positions, dl


def calculer_champ_biot_savart(positions, dl, courant, x_obs, y_obs, z_obs):
    """
    Calcule les composantes Bx, By, Bz du champ magnétique par la loi de Biot-Savart
    sur une grille d'observation.

    B = (μ0 / 4π) * I * Σ (dl ∧ r) / r³

    Retourne
    --------
    Bx, By, Bz : tableaux 2D de même forme que les grilles
    """
    mu0 = 4 * np.pi * 1e-7
    facteur = mu0 * courant / (4 * np.pi)

    shape = x_obs.shape
    x_flat = x_obs.ravel()
    y_flat = y_obs.ravel()
    z_flat = z_obs.ravel()

    Bx = np.zeros_like(x_flat)
    By = np.zeros_like(x_flat)
    Bz = np.zeros_like(x_flat)

    for pos_i, dl_i in zip(positions, dl):
        rx = x_flat - pos_i[0]
        ry = y_flat - pos_i[1]
        rz = z_flat - pos_i[2]
        r2 = rx**2 + ry**2 + rz**2
        r3 = r2 * np.sqrt(r2)
        masque = r3 > 1e-20

        # Produit vectoriel dl ∧ r
        cross_x = dl_i[1] * rz - dl_i[2] * ry
        cross_y = dl_i[2] * rx - dl_i[0] * rz
        cross_z = dl_i[0] * ry - dl_i[1] * rx

        coef = np.zeros_like(r3)
        coef[masque] = facteur / r3[masque]

        Bx += coef * cross_x
        By += coef * cross_y
        Bz += coef * cross_z

    return Bx.reshape(shape), By.reshape(shape), Bz.reshape(shape)


def tracer_spire(rayon=0.05, courant=5.0, n_segments=180):
    """
    Trace l'intensité |B| et les lignes de champ dans le plan méridien (xz ou yz)
    pour une spire circulaire centrée à l'origine dans le plan xy.
    """
    positions, dl = discretiser_spire(rayon, n_segments=n_segments)

    # Grille dans le plan xz (coupe méridienne, y = 0)
    x_vals = np.linspace(-rayon * 2.5, rayon * 2.5, 140)
    z_vals = np.linspace(-rayon * 2.5, rayon * 2.5, 140)
    grille_x, grille_z = np.meshgrid(x_vals, z_vals)
    grille_y = np.zeros_like(grille_x)

    Bx, By, Bz = calculer_champ_biot_savart(
        positions, dl, courant, grille_x, grille_y, grille_z
    )
    # Dans le plan y=0, By ≈ 0 par symétrie ; on trace (Bx, Bz)
    intensite = np.sqrt(Bx**2 + By**2 + Bz**2)

    # Intensité
    # On limite l'échelle de couleur au 98e percentile pour ne pas être saturé
    # par les singularités près du fil (sinon tout le reste apparaît noir).
    intensite_uT = intensite * 1e6
    vmax = np.percentile(intensite_uT[np.isfinite(intensite_uT)], 98)
    if vmax < 1:
        vmax = 1.0

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.set_title(f"Intensité |B| – spire R = {rayon*100:.0f} cm, I = {courant} A")
    im = ax.pcolormesh(grille_x * 100, grille_z * 100, intensite_uT,
                       shading="auto", cmap="inferno", vmin=0, vmax=vmax)
    fig.colorbar(im, ax=ax, label="|B| (µT)")
    # Spire (projection)
    cercle = plt.Circle((0, 0), rayon * 100, fill=False, color="cyan", linewidth=2)
    ax.add_patch(cercle)
    ax.set_xlabel("x (cm)")
    ax.set_ylabel("z (cm)")
    ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(os.path.join(figures_dir, "Magnetostatique/spire_intensite.png"), dpi=120, bbox_inches="tight")
    plt.close(fig)

    # Lignes de champ (streamplot de Bx, Bz) colorées selon |B|
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.set_title("Lignes de champ magnétique – spire circulaire")

    # Masquer le champ trop près de la spire (évite singularité et artefacts)
    dist = np.sqrt(grille_x**2 + grille_z**2)
    mask = dist < rayon * 0.2
    Bx_plot = Bx.copy()
    Bz_plot = Bz.copy()
    Bx_plot[mask] = 0.0
    Bz_plot[mask] = 0.0
    intensite_plot = np.sqrt(Bx_plot**2 + Bz_plot**2) * 1e6

    # Échelle de couleur limitée pour que la variation soit visible
    # (la plupart des valeurs sont faibles, le max est très localisé près du fil)
    vmax = 150  # µT
    intensite_color = np.clip(intensite_plot, 0, vmax)

    strm = ax.streamplot(
        grille_x * 100, grille_z * 100, Bx_plot, Bz_plot,
        color=intensite_color, cmap="plasma",
        density=1.5, linewidth=1.0, arrowsize=1.2
    )
    cercle = plt.Circle((0, 0), rayon * 100, fill=False, color="cyan", linewidth=2.5)
    ax.add_patch(cercle)
    ax.set_xlabel("x (cm)")
    ax.set_ylabel("z (cm)")
    ax.set_aspect("equal")
    cbar = fig.colorbar(strm.lines, ax=ax, label="|B| (µT)")
    cbar.set_ticks([0, 30, 60, 90, 120, 150])
    fig.tight_layout()
    fig.savefig(os.path.join(figures_dir, "Magnetostatique/spire_lignes_champ.png"), dpi=120, bbox_inches="tight")
    plt.close(fig)


def B_axe_bobine(z, R, I, N, z_centre):
    """
    Champ magnétique sur l'axe d'une bobine plate (N spires) à la position z.
    Formule analytique classique : Bz = (μ0/2) * N * I * R² / (R² + (z - zc)²)^(3/2)
    """
    mu0 = 4 * np.pi * 1e-7
    dz = z - z_centre
    return (mu0 / 2) * N * I * R**2 / (R**2 + dz**2)**1.5


def etude_deux_bobines():
    """
    Étude de deux bobines plates circulaires identiques (chapitre 2).
    Recherche de la distance a qui rend le champ le plus uniforme au voisinage du milieu.
    """
    print("=== Étude de deux bobines (recherche d'uniformité) ===")

    R = R_bobines
    N = N_bobines
    I = I_bobines

    # Balayage de la distance a (centres séparés de a)
    n_a = 30
    a_min = 0.5 * R
    a_max = 2.0 * R
    a_vals = np.zeros(n_a)
    uniformites = np.zeros(n_a)   # écart relatif max dans une zone centrale

    for i in range(n_a):
        a = a_min + (a_max - a_min) * i / (n_a - 1)
        a_vals[i] = a

        # Positions des centres : -a/2 et +a/2
        z1 = -a / 2
        z2 = +a / 2

        # Zone d'étude : autour du milieu (z = 0), sur ±0.3 R
        n_z = 40
        z_etude = np.zeros(n_z)
        B_etude = np.zeros(n_z)
        for k in range(n_z):
            z = -0.3 * R + (0.6 * R) * k / (n_z - 1)
            z_etude[k] = z
            B_etude[k] = B_axe_bobine(z, R, I, N, z1) + B_axe_bobine(z, R, I, N, z2)

        B_milieu = B_etude[n_z // 2]
        if B_milieu > 0:
            ecart_relatif = np.max(np.abs(B_etude - B_milieu)) / B_milieu
            uniformites[i] = ecart_relatif
        else:
            uniformites[i] = 1.0

    # Meilleure distance (plus petit écart relatif)
    idx_best = np.argmin(uniformites)
    a_opt = a_vals[idx_best]
    print(f"Distance optimale a = {a_opt*100:.1f} cm  (a/R = {a_opt/R:.2f})")
    print(f"Écart relatif maximal dans la zone ±0.3 R : {uniformites[idx_best]*100:.1f} %")

    # Figure : B sur l'axe pour la configuration optimale
    z_plot = np.linspace(-2*R, 2*R, 200)
    B_plot = np.zeros_like(z_plot)
    for k in range(len(z_plot)):
        B_plot[k] = (B_axe_bobine(z_plot[k], R, I, N, -a_opt/2) +
                     B_axe_bobine(z_plot[k], R, I, N, +a_opt/2))

    plt.figure(figsize=(8, 5))
    plt.plot(z_plot * 100, B_plot * 1e6, "b-", linewidth=2)
    plt.axvline(-a_opt/2 * 100, color="gray", linestyle=":", label="Centres des bobines")
    plt.axvline(+a_opt/2 * 100, color="gray", linestyle=":")
    plt.xlabel("Position sur l'axe z (cm)")
    plt.ylabel("Bz (µT)")
    plt.title(f"Champ sur l'axe – deux bobines (a = {a_opt*100:.1f} cm)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, "Magnetostatique/deux_bobines_axe.png"), dpi=120, bbox_inches="tight")
    plt.close()

    # Zone d'uniformité (critère ΔB/B < 5 %)
    B_milieu = B_axe_bobine(0, R, I, N, -a_opt/2) + B_axe_bobine(0, R, I, N, +a_opt/2)
    seuil = 0.05
    z_zone = []
    for z in np.linspace(-R, R, 200):
        Bz = B_axe_bobine(z, R, I, N, -a_opt/2) + B_axe_bobine(z, R, I, N, +a_opt/2)
        if abs(Bz - B_milieu) / B_milieu < seuil:
            z_zone.append(z)
    if z_zone:
        etendue = max(z_zone) - min(z_zone)
        print(f"Étendue de la zone ΔB/B < 5 % : ±{etendue/2*100:.1f} cm autour du milieu")

    # Représentation numérique simple dans le plan méridien (coupe) pour a_opt
    # (on réutilise la discrétisation existante pour une visualisation qualitative)
    positions1, dl1 = discretiser_spire(R, centre=(0, 0, -a_opt/2), n_segments=80)
    positions2, dl2 = discretiser_spire(R, centre=(0, 0, +a_opt/2), n_segments=80)

    x_vals = np.linspace(-1.5*R, 1.5*R, 60)
    z_vals = np.linspace(-1.5*R, 1.5*R, 60)
    grille_x, grille_z = np.meshgrid(x_vals, z_vals)
    grille_y = np.zeros_like(grille_x)

    # Superposition des deux bobines (N spires → on multiplie le courant effectif)
    Bx1, By1, Bz1 = calculer_champ_biot_savart(positions1, dl1, I*N, grille_x, grille_y, grille_z)
    Bx2, By2, Bz2 = calculer_champ_biot_savart(positions2, dl2, I*N, grille_x, grille_y, grille_z)
    intensite = np.sqrt((Bx1+Bx2)**2 + (By1+By2)**2 + (Bz1+Bz2)**2)

    plt.figure(figsize=(7, 6))
    # Limiter l'échelle de couleur pour ne pas être dominé par les singularités près des fils
    vmax = np.percentile(intensite, 95) * 1e6
    im = plt.pcolormesh(grille_x*100, grille_z*100, intensite*1e6, shading="auto",
                        cmap="inferno", vmin=0, vmax=vmax)
    plt.colorbar(im, label="|B| (µT)")
    plt.title(f"Intensité |B| – deux bobines, a = {a_opt*100:.1f} cm")
    # Cercles approximatifs des bobines
    plt.plot([-R*100, R*100], [-a_opt/2*100, -a_opt/2*100], "c-", linewidth=2)
    plt.plot([-R*100, R*100], [+a_opt/2*100, +a_opt/2*100], "c-", linewidth=2)
    plt.xlabel("x (cm)")
    plt.ylabel("z (cm)")
    plt.axis("equal")
    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, "Magnetostatique/deux_bobines_intensite.png"), dpi=120, bbox_inches="tight")
    plt.close()

    print("Figures : deux_bobines_axe.png et deux_bobines_intensite.png")


if __name__ == "__main__":
    print("Calcul et tracé du champ d'une spire circulaire...")
    tracer_spire(rayon=rayon_spire, courant=courant_spire, n_segments=n_segments_spire)
    print("Terminé. Figures : spire_intensite.png et spire_lignes_champ.png")

    print()
    etude_deux_bobines()

