"""
Verification finale d'une matrice de codage produite par affinage_2d.py.

Repond a la question : la matrice enregistree donne-t-elle bien, dans la configuration
demandee (taille, pas, incidence), le diagramme et les metriques annonces ?

Trois controles :
  1. Coherence : on relit affinage_2d_meilleure.npy et la configuration de affinage_2d_resultat.json,
     on reevalue la matrice avec le simulateur OFFICIEL et on compare aux valeurs enregistrees.
  2. Calcul INDEPENDANT : on recalcule le diagramme par la formule du facteur de reseau,
     sommee directement (sans FFT, sans le code des collegues), sur une grille d'angles
     (theta, phi), puis Dmax. On compare a la Dmax officielle.
  3. Figure : diagramme (u, v) et coupes recalcules independamment, a comparer
     visuellement avec affinage_2d_diagramme.png.

Formule utilisee (celle du simulateur) :
  I = 1 - 2B  (bit 1 = phase 180 deg)
  AF(u, v) = somme_{m,n} I[m, n] exp(j 2 pi [ (dx/lambda) n (u - u_s) + (dy/lambda) m (v - v_s) ])
  u = sin(theta) cos(phi), v = sin(theta) sin(phi), u_s = sin(theta_inc) cos(phi_inc), v_s = ...
  P = |AF|^2 / (Nx Ny)^2
  Dmax = max_visible(P) / moyenne de P sur l'hemisphere (ponderee par l'angle solide)

La frequence et le pas n'interviennent que par le rapport dx/lambda (et dy/lambda).
"""

import json
import os
import sys
import numpy as np

CHEMIN_SRC_COLLEGUES = os.environ.get("METASURFACE_SIM_SRC", "")
try:
    import metasurface_sim as ms
except ImportError:
    if not CHEMIN_SRC_COLLEGUES:
        raise
    sys.path.insert(0, CHEMIN_SRC_COLLEGUES)
    import metasurface_sim as ms

FICHIER_MATRICE = "affinage_2d_meilleure.npy"
FICHIER_RESULTAT = "affinage_2d_resultat.json"
FICHIER_SEQUENCE_1D = "sequence_1d_meilleure.npy"      # ecrits par generer_matrice.py --dim 1d
FICHIER_RESULTAT_1D = "sequence_1d_resultat.json"
N_U_1D = 20001         # grille fine en u du calcul independant 1D
N_THETA = 361          # grille angulaire du calcul independant (plus fine que l'officielle : 181)
N_PHI = 720
N_FFT = 512            # meme valeur que dans affinage_2d.py
TOLERANCE_DB = 0.3     # ecart accepte entre calcul independant et officiel (discretisations differentes)


def diagramme_direct(I, dx, dy, us, vs, u, v):
    """AF aux points (u, v) (tableaux 1D de meme longueur), par somme directe, par paquets."""
    ny, nx = I.shape
    n = np.arange(nx)[:, None]
    m = np.arange(ny)[:, None]
    out = np.empty(u.size, dtype=np.complex128)
    for d in range(0, u.size, 20000):
        f = slice(d, d + 20000)
        ex = np.exp(1j * 2 * np.pi * dx * n * (u[f] - us)[None, :])      # (nx, K)
        ey = np.exp(1j * 2 * np.pi * dy * m * (v[f] - vs)[None, :])      # (ny, K)
        out[f] = np.sum(ey * (I @ ex), axis=0)                           # somme sur m de ey * (somme sur n)
    return out


def quadrature_hemisphere(n_theta, n_phi):
    """Grille (theta, phi) et poids d'angle solide exacts par couronne : cos(e_a) - cos(e_{a+1})."""
    th = np.linspace(0, np.pi / 2, n_theta)
    bords = np.concatenate(([0.0], (th[:-1] + th[1:]) / 2, [np.pi / 2]))
    w_th = np.cos(bords[:-1]) - np.cos(bords[1:])
    ph = np.linspace(0, 2 * np.pi, n_phi, endpoint=False)
    dom = w_th[:, None] * (2 * np.pi / n_phi) * np.ones((1, n_phi))
    return th, ph, dom


def verifier_1d():
    """Meme verification pour une sequence 1D (generer_matrice.py --dim 1d).

    Formule 1D des collegues : AF(u) = somme_n I_n exp(j 2 pi (dx/lambda) n (u - u_s)),
    P = |AF|^2 / N^2, Dmax = pic sur |u| <= 1 / moyenne sur u (integrale en u, sans
    ponderation par l'angle solide, comme compute_metrics_1d).
    """
    b = np.load(FICHIER_SEQUENCE_1D).astype(np.uint8).ravel()
    with open(FICHIER_RESULTAT_1D) as f:
        res = json.load(f)
    c = res["configuration"]
    n, dx, ti = int(c["N"]), float(c["dx_sur_lambda"]), float(c["theta_inc_deg"])
    n_fft = int(c.get("n_fft_officiel", 1024))
    annonce = res["meilleure"]["metriques"]
    print(f"Sequence : {FICHIER_SEQUENCE_1D}  ({res['meilleure']['code']})")
    print(f"Configuration 1D : N = {n}, dx = {dx:.4f} lambda, theta_inc = {ti} deg")

    # ---------- 1. coherence avec le simulateur officiel ----------
    print("\n1. Coherence fichier / configuration / simulateur officiel")
    ok_forme = b.size == n
    ok_bits = bool(np.all((b == 0) | (b == 1)))
    print(f"   longueur {b.size} = {n} : {'OK' if ok_forme else 'ERREUR'}")
    print(f"   bits uniquement 0/1 : {'OK' if ok_bits else 'ERREUR'}")
    cfg = ms.MetasurfaceConfig(nx=n, ny=1, dx=dx, wavelength=1.0, theta_inc_deg=ti, n_fft_x=n_fft)
    m = ms.compute_metrics_1d(b, cfg)
    ecart_max = 0.0
    for k in ("directivity_max_db", "peak_reduction_db", "eta_vis"):
        e = abs(float(m[k]) - float(annonce[k]))
        ecart_max = max(ecart_max, e)
        print(f"   {k:<20} enregistre {float(annonce[k]):9.4f}   recalcule {float(m[k]):9.4f}   ecart {e:.2e}")
    print(f"   -> {'OK : la sequence enregistree est bien celle evaluee' if ecart_max < 1e-6 else 'ATTENTION : ecart, sequence ou configuration differente'}")

    # ---------- 2. calcul independant ----------
    print("\n2. Calcul independant (somme directe, sans le code des collegues)")
    I = 1.0 - 2.0 * b.astype(np.float64)
    us = np.sin(np.radians(ti))
    u = np.linspace(-1.0, 1.0, N_U_1D)
    k_idx = np.arange(n)[:, None]
    P = np.empty(u.size)
    for d in range(0, u.size, 5000):
        f = slice(d, d + 5000)
        af = I @ np.exp(1j * 2 * np.pi * dx * k_idx * (u[f] - us)[None, :])
        P[f] = np.abs(af) ** 2 / float(n) ** 2
    moyenne = float(np.trapezoid(P, u) / 2.0) if hasattr(np, "trapezoid") else float(np.trapz(P, u) / 2.0)
    dmax_ind = 10 * np.log10(P.max() / moyenne)
    th_pic = np.degrees(np.arcsin(u[int(np.argmax(P))]))
    e = abs(dmax_ind - float(m["directivity_max_db"]))
    print(f"   Dmax independante : {dmax_ind:.3f} dB   officielle : {float(m['directivity_max_db']):.3f} dB   ecart {e:.3f} dB")
    print(f"   direction du pic : theta = {th_pic:.1f} deg")
    print(f"   -> {'OK' if e <= TOLERANCE_DB else 'ATTENTION'} (tolerance {TOLERANCE_DB} dB)")

    # ---------- 3. figure ----------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, ax = plt.subplots(2, 1, figsize=(10, 6), gridspec_kw={"height_ratios": [3, 1]})
    ax[0].plot(np.degrees(np.arcsin(u)), 10 * np.log10(np.maximum(P, 1e-12)), lw=1)
    ax[0].axvline(ti, color="r", ls=":", label="direction speculaire")
    ax[0].set_xlabel("theta (degres)"); ax[0].set_ylabel("P (dB)")
    ax[0].set_ylim(10 * np.log10(P.max()) - 40, 10 * np.log10(P.max()) + 2)
    ax[0].grid(alpha=0.3); ax[0].legend(fontsize=8)
    ax[0].set_title(f"Diagramme recalcule independamment ; Dmax = {dmax_ind:.2f} dB")
    ax[1].imshow(b[None, :], cmap="gray_r", aspect="auto", interpolation="nearest")
    ax[1].set_yticks([]); ax[1].set_xlabel("indice n de la cellule")
    ax[1].set_title(f"Sequence de codage, N = {n} (noir = 1 = 180 deg)")
    fig.suptitle(f"Verification independante 1D : N = {n}, dx = {dx:.3f} lambda, theta_inc = {ti} deg")
    fig.tight_layout()
    fig.savefig("verification_sequence_1d.png", dpi=120)
    plt.close(fig)
    print("\n3. Figure : verification_sequence_1d.png")


def main():
    # Dossier optionnel en argument : python verifier_matrice.py matrice_finale
    if len(sys.argv) > 1:
        os.chdir(sys.argv[1])
    # Sequence 1D (generer_matrice.py --dim 1d) si ses fichiers sont presents, sinon matrice 2D
    if os.path.exists(FICHIER_SEQUENCE_1D) and os.path.exists(FICHIER_RESULTAT_1D) \
            and not os.path.exists(FICHIER_MATRICE):
        verifier_1d()
        return
    B = np.load(FICHIER_MATRICE)
    with open(FICHIER_RESULTAT) as f:
        res = json.load(f)
    c = res["configuration"]
    nx, ny = int(c["NX"]), int(c["NY"])
    dx, dy = float(c["dx_sur_lambda"]), float(c["dy_sur_lambda"])
    ti, pi_ = float(c["theta_inc_deg"]), float(c["phi_inc_deg"])
    annonce = res["meilleure"]["metriques"]

    print(f"Matrice : {FICHIER_MATRICE}  ({res['meilleure']['code']}, {res['meilleure']['etat']})")
    print(f"Configuration : {ny} x {nx}, dx = {dx:.4f} lambda, dy = {dy:.4f} lambda, "
          f"theta_inc = {ti} deg, phi_inc = {pi_} deg")

    # ---------- 1. coherence avec le simulateur officiel ----------
    print("\n1. Coherence fichier / configuration / simulateur officiel")
    ok_forme = B.shape == (ny, nx)
    ok_bits = bool(np.all((B == 0) | (B == 1)))
    print(f"   taille {B.shape} = ({ny}, {nx}) : {'OK' if ok_forme else 'ERREUR'}")
    print(f"   bits uniquement 0/1 : {'OK' if ok_bits else 'ERREUR'}")
    m = ms.evaluate_coding_matrix(B.astype(np.uint8), dx=dx, dy=dy, wavelength=1.0,
                                  theta_inc_deg=ti, phi_inc_deg=pi_, n_fft=N_FFT)
    ecart_max = 0.0
    for k in ("directivity_max_db", "peak_reduction_db", "eta_vis"):
        e = abs(float(m[k]) - float(annonce[k]))
        ecart_max = max(ecart_max, e)
        print(f"   {k:<20} enregistre {float(annonce[k]):9.4f}   recalcule {float(m[k]):9.4f}   ecart {e:.2e}")
    print(f"   -> {'OK : la matrice enregistree est bien celle evaluee' if ecart_max < 1e-6 else 'ATTENTION : ecart, matrice ou configuration differente'}")

    # ---------- 2. calcul independant ----------
    print("\n2. Calcul independant (somme directe, sans le code des collegues)")
    I = 1.0 - 2.0 * B.astype(np.float64)
    us = np.sin(np.radians(ti)) * np.cos(np.radians(pi_))
    vs = np.sin(np.radians(ti)) * np.sin(np.radians(pi_))
    th, ph, dom = quadrature_hemisphere(N_THETA, N_PHI)
    U = (np.sin(th)[:, None] * np.cos(ph)[None, :]).ravel()
    V = (np.sin(th)[:, None] * np.sin(ph)[None, :]).ravel()
    P = np.abs(diagramme_direct(I, dx, dy, us, vs, U, V)) ** 2 / float(nx * ny) ** 2
    moyenne = float(np.sum(P * dom.ravel()) / np.sum(dom))
    pic = float(P.max())
    dmax_ind = 10 * np.log10(pic / moyenne)
    k = int(np.argmax(P))
    th_pic, ph_pic = np.degrees(th[k // N_PHI]), np.degrees(ph[k % N_PHI])
    e = abs(dmax_ind - float(m["directivity_max_db"]))
    print(f"   Dmax independante : {dmax_ind:.3f} dB   officielle : {float(m['directivity_max_db']):.3f} dB   ecart {e:.3f} dB")
    print(f"   direction du pic : theta = {th_pic:.1f} deg, phi = {ph_pic:.1f} deg")
    print(f"   -> {'OK' if e <= TOLERANCE_DB else 'ATTENTION'} (tolerance {TOLERANCE_DB} dB : grilles et "
          f"quadratures differentes, le pic exact peut tomber entre deux points)")

    # ---------- 3. figure ----------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    g = np.linspace(-1, 1, 301)
    UU, VV = np.meshgrid(g, g)
    Pg = np.abs(diagramme_direct(I, dx, dy, us, vs, UU.ravel(), VV.ravel())) ** 2 / float(nx * ny) ** 2
    Pg = 10 * np.log10(np.maximum(Pg.reshape(UU.shape), 1e-12))
    Pg[UU ** 2 + VV ** 2 > 1] = np.nan
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
    im = ax[0].imshow(Pg, origin="lower", extent=(-1, 1, -1, 1), vmin=np.nanmax(Pg) - 40, vmax=np.nanmax(Pg))
    ax[0].plot(us, vs, "r+", ms=12, label="direction speculaire")
    ax[0].set_xlabel("u"); ax[0].set_ylabel("v"); ax[0].legend(loc="lower right", fontsize=8)
    ax[0].set_title("P(u, v) recalcule (dB), disque visible")
    fig.colorbar(im, ax=ax[0])
    ax[1].imshow(B, cmap="gray_r", interpolation="nearest")
    ax[1].set_title(f"Matrice de codage {ny} x {nx} (noir = 1 = 180 deg)")
    i0 = int(np.argmin(np.abs(g - vs)))
    j0 = int(np.argmin(np.abs(g - us)))
    ax[2].plot(g, Pg[i0, :], label=f"coupe v = {g[i0]:.2f}")
    ax[2].plot(g, Pg[:, j0], label=f"coupe u = {g[j0]:.2f}")
    ax[2].set_xlabel("u ou v"); ax[2].set_ylabel("P (dB)"); ax[2].legend(); ax[2].grid(alpha=0.3)
    ax[2].set_title(f"Coupes par la direction speculaire ; Dmax = {dmax_ind:.2f} dB")
    fig.suptitle(f"Verification independante : {ny} x {nx}, dx = {dx:.3f} lambda, dy = {dy:.3f} lambda, "
                 f"theta_inc = {ti} deg, phi_inc = {pi_} deg")
    fig.tight_layout()
    fig.savefig("verification_matrice.png", dpi=120)
    plt.close(fig)
    print("\n3. Figure : verification_matrice.png (a comparer avec affinage_2d_diagramme.png)")


if __name__ == "__main__":
    main()
