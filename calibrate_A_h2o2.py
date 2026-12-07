"""
calibrate_A_h2o2.py -- calibrate the cell-size constant A for H2/O2 (GH2/GO2).

Put in the SAME folder as znd_cellsize.py (it imports from it), then run:
    python calibrate_A_h2o2.py

METHOD
  1. Measured cell widths for STOICHIOMETRIC H2-O2 at T = 293 K, from the Caltech
     Detonation Database (Kaneshige & Shepherd), "Cell width vs initial pressure; H2-O2":
        Manzhalei (1974), Desbordes (1990), Zitoun (1995), Strehlow (1969).
     Pooled and smoothed with a log-log quadratic fit lambda_meas(P).
  2. For a grid of pressures, run the SDT ZND model (same code path as znd_cellsize.py)
     at stoichiometric H2/O2, 293 K, and get Delta_i(P).
  3. A(P) = lambda_meas(P) / Delta_i(P).  If A is roughly constant, lambda = A*Delta_i
     is a usable predictor; if A drifts with P we use the local A near the pressure we need.
  4. Apply A to the predetonator mixture (O/F = 7 by mass, 1 atm, 293 K).

STATUS: not run by the author. Check the printed A(P) table before trusting it.
"""
import io, contextlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from znd_cellsize import analyse     # reuses the working ZND pipeline

MECH = "Burke2012.yaml"
T1 = 293.0

# ---- measured data: (pressure kPa, cell width mm), stoichiometric H2-O2, T = 293 K ----
# Source: Caltech Detonation Database data files at57a, at21a, at21b, at62a.
MANZHALEI = [(20.3,11.8),(24.6,5.80),(30.4,6.38),(35.0,5.33),(40.2,4.45),(50.3,2.94),
             (60.3,2.38),(69.3,1.99),(86.7,1.71),(99.7,1.39),(125,1.22),(147,0.980),
             (172,0.876),(167,0.796),(192,0.742),(228,0.645),(297,0.438),(318,0.438),
             (366,0.402),(387,0.375),(433,0.402),(446,0.449),(491,0.296),(519,0.300),
             (512,0.288),(613,0.212),(614,0.225),(726,0.209),(716,0.187),(757,0.185),
             (746,0.170),(811,0.159),(895,0.161),(920,0.142),(1020,0.144),(1230,0.109)]
DESBORDES = [(28.42,7.0013),(28.45,6.0322),(80.32,2.0323),(80.42,1.7749),(47.48,3.4775),
             (47.55,2.9961),(98.87,1.5955),(99.0,1.3934)]
ZITOUN    = [(70.11,1.7969)]
STREHLOW  = [(22.9951,4.7623),(22.9951,4.396),(30.77494,3.7712),(29.86324,3.3341),(33.1251,2.8241)]
DATA = np.array(MANZHALEI + DESBORDES + ZITOUN + STREHLOW)   # columns: kPa, mm

P_GRID_KPA = [25, 40, 60, 80, 101.325, 150, 200, 300, 500, 800, 1230]


def lam_meas_fit():
    x, y = np.log(DATA[:, 0]), np.log(DATA[:, 1])
    c = np.polyfit(x, y, 2)
    resid = y - np.polyval(c, x)
    return c, resid.std()


def quiet_analyse(case):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):      # silence SDT / step chatter
        return analyse(case)


def main():
    coef, scatter = lam_meas_fit()
    print("Pooled data: %d points; log-scatter of fit = %.2f (factor ~%.2f)"
          % (len(DATA), scatter, np.exp(scatter)))

    rows = []
    for Pk in P_GRID_KPA:
        case = dict(name="stoich H2-O2 %.0f kPa" % Pk, mech=MECH, q="H2:2, O2:1",
                    P1=Pk * 1e3, T1=T1)
        try:
            r = quiet_analyse(case)
        except Exception as e:
            print("  P = %7.1f kPa : FAILED (%r)" % (Pk, e)); continue
        lam = float(np.exp(np.polyval(coef, np.log(Pk))))
        A = lam / (r["d_i"] * 1e3)
        rows.append((Pk, lam, r["d_i"] * 1e3, A, r["theta"], r["chi"]))
        print("  P = %7.1f kPa | lambda_meas = %7.3f mm | Delta_i = %8.4f mm | A = %6.1f | theta = %4.1f"
              % (Pk, lam, r["d_i"] * 1e3, A, r["theta"]))
    if not rows:
        print("No successful ZND runs."); return
    rows = np.array(rows)
    P, lam, di, A = rows[:, 0], rows[:, 1], rows[:, 2], rows[:, 3]

    near = (P >= 60) & (P <= 150)
    A_near = A[near] if near.any() else A
    print("\nA over all pressures : min %.1f | median %.1f | max %.1f" % (A.min(), np.median(A), A.max()))
    print("A near 1 atm (60-150 kPa): min %.1f | median %.1f | max %.1f"
          % (A_near.min(), np.median(A_near), A_near.max()))
    slope = np.polyfit(np.log(P), np.log(A), 1)[0]
    print("Trend of A with pressure: d ln A / d ln P = %+.2f  (0 = constant)" % slope)

    # ---- apply to the predetonator mixture ----
    pre = dict(name="Predet GH2/GO2 O/F=7", mech=MECH, fuel="H2", ox="O2", OF_mass=7.0,
               P1=101325.0, T1=T1)
    rp = quiet_analyse(pre)
    di_p = rp["d_i"] * 1e3
    print("\nPredetonator (O/F = 7 mass, 1 atm, 293 K): Delta_i = %.4f mm, theta = %.1f, chi = %.1f"
          % (di_p, rp["theta"], rp["chi"]))
    A_lock = float(np.median(A_near))
    print("  LOCKED A (median near 1 atm) = %.1f  ->  lambda = %.2f mm" % (A_lock, A_lock * di_p))
    print("  A range near 1 atm [%.1f, %.1f] -> lambda = %.2f - %.2f mm"
          % (A_near.min(), A_near.max(), A_near.min() * di_p, A_near.max() * di_p))
    print("  Add the data scatter (factor ~%.2f) on top of that for a conservative band: %.2f - %.2f mm"
          % (np.exp(scatter), A_near.min() * di_p / np.exp(scatter), A_near.max() * di_p * np.exp(scatter)))
    print("  Measured stoich H2-O2 at 1 atm for comparison: ~1.4 - 1.6 mm (Manzhalei, Desbordes).")

    # ---- plots ----
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    ax[0].loglog(DATA[:, 0], DATA[:, 1], "o", ms=4, label="measured (Caltech DB)")
    pp = np.logspace(np.log10(20), np.log10(1300), 100)
    ax[0].loglog(pp, np.exp(np.polyval(coef, np.log(pp))), "-", label="pooled fit")
    ax[0].loglog(P, A_lock * di, "s--", label="A_lock * Delta_i (ZND)")
    ax[0].set_xlabel("initial pressure [kPa]"); ax[0].set_ylabel("cell width [mm]")
    ax[0].set_title("Stoich H2-O2, 293 K"); ax[0].grid(True, which="both"); ax[0].legend()
    ax[1].semilogx(P, A, "o-"); ax[1].axhline(A_lock, ls="--", c="k")
    ax[1].set_xlabel("initial pressure [kPa]"); ax[1].set_ylabel("A = lambda / Delta_i")
    ax[1].set_title("Is A constant with pressure?"); ax[1].grid(True, which="both")
    fig.tight_layout(); fig.savefig("calibrate_A_h2o2.png", dpi=130)
    np.savetxt("calibrate_A_h2o2.csv", rows, delimiter=",",
               header="P_kPa,lambda_meas_mm,Delta_i_mm,A,theta,chi", comments="")
    print("\nSaved calibrate_A_h2o2.png and calibrate_A_h2o2.csv in", __import__("os").getcwd())


if __name__ == "__main__":
    main()
