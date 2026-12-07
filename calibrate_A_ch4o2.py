"""
calibrate_A_ch4o2.py -- calibrate lambda = A * Delta_i for gaseous CH4/O2 (GCH4/GO2).

Put in the SAME folder as znd_cellsize.py (it imports analyse()). Run in the ct-env prompt:
    python calibrate_A_ch4o2.py                       # defaults: O/F=3 (phi 1.33), T=300 K
    python calibrate_A_ch4o2.py --of 3.5 --T 300 --P 1 3 5 11.2

STATUS: NOT RUN against Cantera by the author (no Cantera in the authoring sandbox). The data handling,
fitting and printing were exercised with a stand-in for the ZND step. Check every printed number.

METHOD
 1. Measured STOICHIOMETRIC CH4+2O2 cell widths at T = 293 K, Caltech Detonation Database
    (CH4-Ox1 page): Manzhalei (1974) file at57d, 37-616 kPa. Fit lambda_stoich(P) with a log-log
    straight line over P >= FIT_MIN_KPA (below ~60 kPa the cells blow up -> near-limit, excluded).
    Low-pressure sets (Laberge at199a, Abid at192a, Pedley at184a, Knystautas at73; 7-25 kPa,
    lambda 17-96 mm) are plotted only.
 2. Equivalence-ratio correction R(phi) = lambda(phi)/lambda(1) from Aminallah (1993), file at193b,
    measured at 120 kPa, 293 K, phi 0.76-1.34. Assumed independent of pressure (NOT verified).
    Band: R_lo = mean of points with phi 1.27-1.34 / mean at phi=1; R_hi = linear fit at target phi.
 3. ZND (same pipeline as znd_cellsize.py: SDT CJ, 1.005*U_CJ, SDT induction length) at 293 K,
    target phi, over a pressure grid -> Delta_i(P).
 4. A(P) = R * lambda_stoich_fit(P) / Delta_i(P). Locked A = A at P_LOCK (top of the data range).
 5. Apply: lambda = A_lock * Delta_i at the requested states, with the A band (from R_lo..R_hi),
    and for comparison lambda from simply extrapolating the measured power law.

LIMITS: data stop at ~6 bar; anything above is extrapolation. For H2/O2, A fell above ~3-5 bar.
Cell widths are soot-foil values with their own scatter (fit scatter printed).
"""
import argparse, io, contextlib, csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from znd_cellsize import analyse

T_CAL = 293.0
STOICH_OF = 2 * 31.998 / 16.043          # mass O/F of CH4 + 2 O2  (= 3.989)
FIT_MIN_KPA = 60.0
CAL_GRID_KPA = [100.0, 150.0, 200.0, 300.0, 400.0, 600.0]

# --- Manzhalei (1974), stoich CH4-O2, 293 K: (kPa, mm). Source: Caltech DB file at57d.txt ---
MANZHALEI = [(615.6913, 0.3796), (598.8755, 0.4068), (405.352, 0.7284), (352.1492, 0.7392),
             (305.8044, 0.681), (306.4122, 0.9357), (207.0066, 1.2364), (156.6908, 1.7987),
             (152.2539, 1.9538), (101.3, 2.3769), (101.3, 2.9649), (81.08052, 2.9281),
             (60.41532, 3.5104), (40.91507, 6.7356), (37.481, 12.5644)]
# --- low-pressure sets (plot only): Laberge at199a, Abid at192a, Pedley at184a, Knystautas at73 ---
LOW_P = {
 "Laberge": [(25.29461, 17.4789), (20.23974, 21.7863), (13.45264, 36.2337), (11.99392, 40.9537),
             (10.62637, 46.2863), (9.34999, 57.0279), (7.97231, 73.7975)],
 "Abid": [(6.62502, 85.7303), (7.97231, 70.6086), (9.33986, 55.9179), (12.03444, 40.4519), (13.44251, 35.0807)],
 "Pedley": [(6.75671, 95.9076), (8.15465, 75.7639), (9.33986, 53.8551), (10.68715, 44.2432),
            (12.21678, 40.3812), (13.60459, 35.8936)],
 "Knystautas": [(13.33015, 35.3332), (11.8247, 39.4867), (10.48932, 45.2748), (9.146817, 55.1129), (7.908158, 73.7041)]}
# --- Aminallah (1993), CH4-O2, 293 K, 120 kPa: (phi, mm). Source: Caltech DB file at193b.txt ---
AMINALLAH = [(0.755975, 3.48916), (0.853929, 2.66636), (1.00393, 2.11591), (1.00284, 2.35048),
             (1.09342, 2.0885), (1.20426, 2.45095), (1.20494, 2.66696), (1.28199, 2.75146),
             (1.28267, 2.96747), (1.27969, 3.1846), (1.33552, 2.91525)]


def quiet(case):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        return analyse(case)


def fit_stoich():
    d = np.array([p for p in MANZHALEI if p[0] >= FIT_MIN_KPA])
    c = np.polyfit(np.log(d[:, 0]), np.log(d[:, 1]), 1)
    sc = (np.log(d[:, 1]) - np.polyval(c, np.log(d[:, 0]))).std()
    return c, sc, len(d), d[:, 0].max()


def phi_ratio(phi):
    a = np.array(AMINALLAH)
    stoich = a[np.abs(a[:, 0] - 1.0) < 0.01, 1].mean()
    if phi < 1.0 or phi > 1.34:
        return None, None, "phi=%.2f is outside the measured range 1.0-1.34 (no correction available)" % phi
    rich = a[(a[:, 0] > 1.27), 1].mean() / stoich
    m = a[a[:, 0] >= 1.0]
    cc = np.polyfit(m[:, 0], m[:, 1], 1)
    hi = np.polyval(cc, phi) / np.polyval(cc, 1.0)
    lo = 1.0 + (rich - 1.0) * (phi - 1.0) / (1.29 - 1.0)        # scale cluster-mean ratio (phi~1.29) to target
    return min(lo, hi), max(lo, hi), ""


def run_mech(mech, OF, Tstate, Pstates):
    print("\n=== mechanism: %s ===" % mech)
    c, sc, n, pmax = fit_stoich()
    lam_s = lambda Pk: float(np.exp(np.polyval(c, np.log(Pk))))
    print("Measured stoich fit (Manzhalei, P>=%.0f kPa, n=%d): lambda = %.3f mm * (P/100 kPa)^%.3f ; log-scatter %.2f (x%.2f); data to %.0f kPa"
          % (FIT_MIN_KPA, n, lam_s(100.0), c[0], sc, np.exp(sc), pmax))
    phi = STOICH_OF / OF
    Rlo, Rhi, msg = phi_ratio(phi)
    if msg: print("  WARNING:", msg)
    print("phi = %.3f ; measured lambda(phi)/lambda(1) at 120 kPa: %s" %
          (phi, "n/a" if Rlo is None else "%.2f - %.2f" % (Rlo, Rhi)))
    if Rlo is None:
        Rlo = Rhi = 1.0
        print("  -> using R=1 (stoichiometric A only)")
    rows = []
    for Pk in CAL_GRID_KPA:
        qs = dict(name="stoich", mech=mech, q="CH4:1, O2:2", P1=Pk * 1e3, T1=T_CAL)
        qr = dict(name="target", mech=mech, fuel="CH4", ox="O2", OF_mass=OF, P1=Pk * 1e3, T1=T_CAL)
        try:
            rs, rr = quiet(qs), quiet(qr)
        except Exception as e:
            print("  P=%.0f kPa FAILED (%r)" % (Pk, e)); continue
        ds, dr = rs["d_i"] * 1e3, rr["d_i"] * 1e3
        ls = lam_s(Pk)
        rows.append((Pk, ls, ds, ls / ds, dr, Rlo * ls / dr, Rhi * ls / dr))
        print("  P=%6.0f kPa | lam_stoich_fit=%6.3f | Delta_i(stoich)=%8.5f -> A_stoich=%5.1f | Delta_i(phi=%.2f)=%8.5f -> A_target=%5.1f - %5.1f"
              % (Pk, ls, ds, ls / ds, phi, dr, Rlo * ls / dr, Rhi * ls / dr))
    if not rows:
        return None
    rows = np.array(rows)
    As_slope = np.polyfit(np.log(rows[:, 0]), np.log(rows[:, 3]), 1)[0]
    At_slope = np.polyfit(np.log(rows[:, 0]), np.log(0.5 * (rows[:, 5] + rows[:, 6])), 1)[0]
    print("  dlnA/dlnP over the data range: stoich %+.2f ; target %+.2f  (H2/O2 was ~0 then negative above 3-5 bar)" % (As_slope, At_slope))
    lock_kpa = float(rows[-1, 0])
    A_lo, A_hi = rows[-1, 5], rows[-1, 6]
    print("  LOCKED A (at %.0f kPa, top of data): %.1f - %.1f  (mid %.1f)" % (lock_kpa, A_lo, A_hi, 0.5 * (A_lo + A_hi)))

    print("\n  Apply at T=%.0f K, O/F=%.2f (phi %.2f):" % (Tstate, OF, phi))
    for Pb in Pstates:
        case = dict(name="apply", mech=mech, fuel="CH4", ox="O2", OF_mass=OF, P1=Pb * 1e5, T1=Tstate)
        try:
            r = quiet(case)
        except Exception as e:
            print("   P=%.1f bar FAILED (%r)" % (Pb, e)); continue
        di = r["d_i"] * 1e3
        ext = Rlo * lam_s(Pb * 100), Rhi * lam_s(Pb * 100)
        flag = "  <-- EXTRAPOLATED beyond data (%.0f kPa)" % pmax if Pb * 100 > pmax else ""
        print("   P=%5.1f bar | U_CJ=%6.0f m/s | Delta_i=%8.5f mm | lambda = A_lock*Delta_i = %.3f - %.3f mm | power-law extrap = %.3f - %.3f mm%s"
              % (Pb, r["U_cj"], di, A_lo * di, A_hi * di, ext[0], ext[1], flag))
    return rows, (A_lo, A_hi), c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mechs", nargs="+", default=["gri30_highT.yaml", "ffcm1.yaml"])
    ap.add_argument("--of", type=float, default=3.0, help="mass O/F of the target CH4/O2 mixture")
    ap.add_argument("--T", type=float, default=300.0, help="fresh-gas T of the applied states [K]")
    ap.add_argument("--P", type=float, nargs="+", default=[1.0, 3.0, 5.0, 8.0, 11.2], help="applied states [bar]")
    a = ap.parse_args()

    out = {}
    for m in a.mechs:
        res = run_mech(m, a.of, a.T, a.P)
        if res: out[m] = res
    if not out:
        print("No successful runs."); return
    with open("calibrate_A_ch4o2.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["mech", "P_kPa", "lam_stoich_fit_mm", "Delta_i_stoich_mm", "A_stoich", "Delta_i_target_mm", "A_target_lo", "A_target_hi"])
        for m, (rows, _, _) in out.items():
            for r in rows: w.writerow([m] + list(r))
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    d = np.array(MANZHALEI); ax[0].loglog(d[:, 0], d[:, 1], "o", label="Manzhalei (stoich, 293 K)")
    for k, v in LOW_P.items():
        v = np.array(v); ax[0].loglog(v[:, 0], v[:, 1], ".", label=k + " (low P, not fitted)")
    c = next(iter(out.values()))[2]; pp = np.logspace(np.log10(60), np.log10(1500), 50)
    ax[0].loglog(pp, np.exp(np.polyval(c, np.log(pp))), "k-", label="fit (extrapolated beyond ~616 kPa)")
    ax[0].axvline(616, ls=":", c="gray"); ax[0].set_xlabel("P [kPa]"); ax[0].set_ylabel("cell width [mm]"); ax[0].legend(fontsize=7); ax[0].grid(True, which="both")
    for m, (rows, _, _) in out.items():
        ax[1].semilogx(rows[:, 0], 0.5 * (rows[:, 5] + rows[:, 6]), "o-", label=m + " target")
        ax[1].semilogx(rows[:, 0], rows[:, 3], "s--", label=m + " stoich")
    ax[1].set_xlabel("P [kPa]"); ax[1].set_ylabel("A = lambda/Delta_i"); ax[1].legend(fontsize=7); ax[1].grid(True, which="both")
    fig.tight_layout(); fig.savefig("calibrate_A_ch4o2.png", dpi=130)
    print("\nSaved calibrate_A_ch4o2.png and calibrate_A_ch4o2.csv")


if __name__ == "__main__":
    main()
