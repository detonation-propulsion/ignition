"""
znd_ch4o2_sweep.py -- gas-phase premixed ZND sweep for the chamber mixture
(CH4/O2, mass O/F = 3, phi ~ 1.33), versus fresh-gas pressure and temperature.

Put in the SAME folder as znd_cellsize.py (it imports analyse() from it) and run:
    python znd_ch4o2_sweep.py

STATUS: NOT RUN by the author (no Cantera/SDT in the authoring environment).
Syntax-checked only. Check every printed number before trusting it.

WHAT IT GIVES (per mechanism, T, P):
  U_CJ, von Neumann state, tau_i, Delta_i (SDT definition), theta, chi.
  These are GAS-PHASE, PREMIXED numbers. The real chamber is a liquid spray,
  so treat the resulting cell size as a LOWER BOUND on the effective cell size.

WHAT IT DOES NOT GIVE YET
  A calibrated lambda = A*Delta_i. A for CH4/O2 must come from measured stoich
  CH4-O2 cell widths (Caltech DB: at199a, at192a, at184a, at57d, at73; T=293 K,
  phi=1). Paste (P_kPa, lambda_mm) pairs into MEAS below; leave empty and the
  script prints Delta_i only, plus lambda for an UNCALIBRATED A bracket.

MECHANISM WARNING (from memory, verify): GRI-Mech 3.0 is documented for roughly
  <= 10 atm, so P > ~10 bar is extrapolation. Add a second CH4 mechanism to MECHS
  from your Cantera data folder and compare; a large spread = low confidence.
"""
import io, contextlib, csv
import numpy as np
from znd_cellsize import analyse, mass_ratio_to_q

MECHS   = ["gri30_highT.yaml", "ffcm1.yaml"]            # add a second CH4/O2 mechanism here
OF_MASS = 3.0                              # chamber mass O/F
T_LIST  = [150.0, 200.0, 300.0]            # fresh-gas T [K]; >~150 K keeps gas vapour (check NIST)
P_BAR   = [1.0, 2.0, 3.0, 5.0, 8.0, 11.2, 14.0, 18.7]   # fresh-gas P [bar]; 11.2 = sheet P_fill
A_BRACKET = (10.0, 30.0, 100.0)            # UNCALIBRATED lambda/Delta_i bracket (same as znd_cellsize.py)
SHEET = dict(P_bar=11.2, T=300.0, lam_mm=0.311, U_cj=2688.0)   # values from Single_Source_of_Boom.xlsx

# stoich CH4-O2, T=293 K measured cell widths: (P_kPa, lambda_mm). EMPTY ON PURPOSE:
# fill from the Caltech data files; do not invent numbers.
MEAS = []


def quiet(case):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        return analyse(case)


def calibrate_A(mech):
    """A(P) = lambda_fit(P)/Delta_i(P) for stoich CH4-O2 at 293 K, if MEAS is filled."""
    if len(MEAS) < 5:
        return None
    d = np.array(MEAS, float)
    c = np.polyfit(np.log(d[:, 0]), np.log(d[:, 1]), 1)    # log-log line: lambda = e^c1 * P^c0
    scatter = (np.log(d[:, 1]) - np.polyval(c, np.log(d[:, 0]))).std()
    rows = []
    for Pk in np.unique(np.round(np.geomspace(d[:, 0].min(), d[:, 0].max(), 6), 1)):
        case = dict(name="stoich CH4-O2 %.0f kPa" % Pk, mech=mech, q="CH4:1, O2:2", P1=Pk * 1e3, T1=293.0)
        try:
            r = quiet(case)
        except Exception as e:
            print("   calib P=%.1f kPa failed: %r" % (Pk, e)); continue
        lam = float(np.exp(np.polyval(c, np.log(Pk))))
        rows.append((Pk, lam, r["d_i"] * 1e3, lam / (r["d_i"] * 1e3)))
        print("   calib P=%6.1f kPa  lambda_fit=%6.3f mm  Delta_i=%8.4f mm  A=%6.1f" % rows[-1])
    print("   log-scatter of data about fit = %.2f (factor %.2f)" % (scatter, np.exp(scatter)))
    return np.array(rows) if rows else None


def main():
    out = []
    for mech in MECHS:
        print("\n=== mechanism: %s ===" % mech)
        Acal = calibrate_A(mech)
        if Acal is not None:
            print("   A: min %.1f median %.1f max %.1f; dlnA/dlnP = %+.2f (from <=1 atm data only!)"
                  % (Acal[:, 3].min(), np.median(Acal[:, 3]), Acal[:, 3].max(),
                     np.polyfit(np.log(Acal[:, 0]), np.log(Acal[:, 3]), 1)[0]))
        for T in T_LIST:
            for Pb in P_BAR:
                case = dict(name="CH4/O2 O/F=%.1f %.0fK %.1fbar" % (OF_MASS, T, Pb), mech=mech,
                            fuel="CH4", ox="O2", OF_mass=OF_MASS, P1=Pb * 1e5, T1=T)
                try:
                    r = quiet(case)
                except Exception as e:
                    print("  T=%4.0f K P=%5.1f bar : FAILED (%r)" % (T, Pb, e)); continue
                di = r["d_i"] * 1e3
                print("  T=%4.0f K P=%5.1f bar | U_CJ=%6.0f m/s | Delta_i=%9.5f mm | theta=%5.1f | chi=%6.1f"
                      % (T, Pb, r["U_cj"], di, r["theta"], r["chi"]))
                out.append((mech, T, Pb, r["U_cj"], r["T_vn"], r["P_vn"] / 1e5, di, r["theta"], r["chi"]))
                if abs(T - SHEET["T"]) < 1 and abs(Pb - SHEET["P_bar"]) < 0.05:
                    print("     sheet check: U_CJ sheet %.0f vs here %.0f m/s | sheet lambda %.3f mm "
                          "-> implied A = %.1f (compare with H2/O2 A ~ 32)"
                          % (SHEET["U_cj"], r["U_cj"], SHEET["lam_mm"], SHEET["lam_mm"] / di))
                    print("     lambda for UNCALIBRATED A bracket %s: %s mm"
                          % (A_BRACKET, ", ".join("%.3f" % (a * di) for a in A_BRACKET)))
    with open("ch4o2_sweep.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["mech", "T1_K", "P1_bar", "U_CJ_mps", "T_vN_K", "P_vN_bar", "Delta_i_mm", "theta", "chi"])
        w.writerows(out)
    print("\nSaved ch4o2_sweep.csv")


if __name__ == "__main__":
    main()
