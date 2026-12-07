"""
znd_cellsize.py  --  ZND structure and detonation cell-size screening for an RDE.

Put this file in the same folder as demo_CJstate.py (next to the `sdtoolbox`
folder and the mechanism .yaml files) and run:   python znd_cellsize.py

STATUS: written against the documented SDToolbox API (CJspeed, PostShock_fr,
zndsolve). Not run by the author. If anything errors, compare the calls below with
demo_ZNDCJ.py in your demo folder -- that file is the ground truth for the API.

WHAT IT DOES, PER CASE
  1. CJ speed from SDT (minimum-wave-speed method, equilibrium products)
  2. Frozen von Neumann (post-shock) state at the CJ speed  -> SDT PostShock_fr
  3. ZND structure (finite-rate kinetics + conservation laws) -> SDT zndsolve
        induction length  Delta_i  = SDT definition: distance to max thermicity gradient
        reaction width    Delta_r  = Ng et al. thermicity width  (u / sigma_dot_max)
  4. Effective activation energy  theta = Ea/(R*T_vN)
        theta = (1/T_vN) * d ln(tau_i) / d(1/T_vN), secant between ZND runs at 1.005 and 1.03 U_CJ
  5. Stability parameter  chi = theta * Delta_i / Delta_r
  6. Cell size bracket  lambda = A * Delta_i   (A is mixture dependent, so we
        CALIBRATE A on a case with measured cell size -- the H2-air validation case)
"""
import numpy as np
import cantera as ct
import matplotlib
matplotlib.use("Agg")            # save figures to PNG instead of opening windows
import matplotlib.pyplot as plt

from sdtoolbox.postshock import CJspeed, PostShock_fr
from sdtoolbox.znd import zndsolve

# --------------------------------------------------------------------------
# USER INPUTS
# --------------------------------------------------------------------------
# Each case: give EITHER q (mole-fraction string) OR fuel/ox/OF_mass.
CASES = [
    # Validation: stoichiometric H2-air, ~1 atm, 300 K.
    # Appendix D Table D.1-1 lists measured cell widths of roughly 0.8 - 2.1 cm
    # (typically ~1.5 cm) for 29-30 vol% H2 in air at 300 K.
    dict(name="VALIDATION H2-air stoich", mech="Mevel2017.yaml",
         q="H2:2, O2:1, N2:3.76", P1=101325.0, T1=300.0,
         lambda_ref_mm=(8.0, 15.0, 21.0)),   # (low, typical, high) from Table D.1-1

    # Your predetonator mixture (mass O/F = 7). P1, T1 are PLACEHOLDERS.
    dict(name="Predet H2/O2, O/F=7 (mass)", mech="Burke2012.yaml",
         fuel="H2", ox="O2", OF_mass=7.0, P1=101325.0, T1=300.0),
]

A_BRACKET = (10.0, 30.0, 100.0)   # lambda/Delta_i bracket for non-calibrated cases
OVERDRIVE_NOM = 1.005             # nominal ZND run: 0.5 % above CJ (avoids sonic singularity)
OVERDRIVE_HI  = 1.03              # second run, used for activation-energy secant


# --------------------------------------------------------------------------
# HELPERS
# --------------------------------------------------------------------------
def mass_ratio_to_q(mech, fuel, ox, OF_mass):
    """Convert a mass O/F ratio into a Cantera mole-fraction string."""
    g = ct.Solution(mech)
    g.Y = {fuel: 1.0, ox: float(OF_mass)}      # Cantera normalises this
    X = g.mole_fraction_dict()
    return ", ".join(f"{k}:{v:.10g}" for k, v in X.items())


def run_znd(mech, P1, T1, q, U1, t_end):
    """One ZND solution at shock speed U1. Returns (output dict, T_vN)."""
    gas1 = ct.Solution(mech)
    gas1.TPX = T1, P1, q                      # initial (unshocked) state
    gas = PostShock_fr(U1, P1, T1, q, mech)   # frozen post-shock (von Neumann) state
    T_vn, P_vn = gas.T, gas.P
    out = zndsolve(gas, gas1, U1, relTol=1e-7, absTol=1e-8, t_end=t_end,
                    advanced_output=True, Method="LSODA")   # same settings as demo_ZNDCJ.py
    return out, T_vn, P_vn


def run_znd_adaptive(mech, P1, T1, q, U1, t_end0=2e-7, factor=2.0, n_max=25):
    """Grow the integration window from very short until a thermicity pulse is found
    with its induction point comfortably inside the window. U1 must be ABOVE the CJ
    speed (at/below CJ the ZND equations are singular at the sonic point)."""
    t_end = t_end0
    for _ in range(n_max):
        try:
            out, T_vn, P_vn = run_znd(mech, P1, T1, q, U1, t_end)
        except Exception as e:
            raise RuntimeError(
                "ZND integration failed at t_end = %.2e s (U1 = %.1f m/s): %r\n"
                "Check that U1 is above CJ; otherwise try a larger overdrive or "
                "tighter relTol/absTol/max_step (see CAUTIONS in demo_ZNDCJ.py)." % (t_end, U1, e))
        ti, te = out.get("ind_time_ZND"), out.get("exo_time_ZND")
        ok = (ti is not None and te is not None and np.isfinite(ti) and np.isfinite(te)
              and ti > 0 and te > 0 and (ti + te) < 0.6 * t_end)
        if ok:
            return out, T_vn, P_vn, t_end
        t_end *= factor
    raise RuntimeError("No complete thermicity pulse found; mixture may be non-detonable "
                       "at these conditions or the window limit was reached.")


def analyse(case):
    mech, P1, T1 = case["mech"], case["P1"], case["T1"]
    q = case["q"] if "q" in case else mass_ratio_to_q(
        mech, case["fuel"], case["ox"], case["OF_mass"])

    print("[%s] step 1: CJ speed ..." % case["name"], flush=True)
    U_cj = CJspeed(P1, T1, q, mech)
    print("    U_CJ = %.1f m/s" % U_cj, flush=True)

    # Never run at/below CJ: start 0.5 % above (as in demo_ZNDCJ.py); second run 3 % above
    U_nom, U_hi = OVERDRIVE_NOM * U_cj, OVERDRIVE_HI * U_cj

    print("[%s] step 2: ZND at %.3f*U_CJ ..." % (case["name"], OVERDRIVE_NOM), flush=True)
    nom, T_vn, P_vn, t_end = run_znd_adaptive(mech, P1, T1, q, U_nom)
    print("[%s] step 3: ZND at %.3f*U_CJ (for activation energy) ..." % (case["name"], OVERDRIVE_HI), flush=True)
    hi, T_hi, _, _ = run_znd_adaptive(mech, P1, T1, q, U_hi)

    tau_nom = nom["ind_time_ZND"]
    d_i = nom["ind_len_ZND"]
    if not hasattr(analyse, "_keys_printed"):
        print("    zndsolve returned keys:", sorted(nom.keys()), flush=True)
        analyse._keys_printed = True
    # SDT 'exo_len_ZND' = length of the exothermic (thermicity) pulse. This version of SDT has no
    # Ng-style u/sigma_dot_max entry, so chi below is based on SDT's pulse length (not exactly Ng's).
    d_r = nom["max_thermicity_width_ZND"] if "max_thermicity_width_ZND" in nom else nom["exo_len_ZND"]

    # theta = Ea/(R T_vN) = (1/T_vN) d ln(tau_i) / d(1/T_vN), secant between the two runs
    theta = (1.0 / T_vn) * (np.log(hi["ind_time_ZND"]) - np.log(tau_nom)) \
            / (1.0 / T_hi - 1.0 / T_vn)
    chi = theta * d_i / d_r

    return dict(q=q, U_cj=U_cj, T_vn=T_vn, P_vn=P_vn, tau_i=tau_nom, d_i=d_i,
                d_r=d_r, theta=theta, chi=chi, out=nom)


def report(case, r, A_cal=None):
    print("\n" + "=" * 72)
    print(case["name"])
    print("  mech:", case["mech"], "| P1 = %.3g bar | T1 = %.0f K" % (case["P1"] / 1e5, case["T1"]))
    print("  q (mole fractions):", r["q"])
    print("  D_CJ        = %.1f m/s" % r["U_cj"])
    print("  von Neumann = %.0f K, %.1f bar (frozen)" % (r["T_vn"], r["P_vn"] / 1e5))
    print("  tau_i       = %.3g us" % (r["tau_i"] * 1e6))
    print("  Delta_i     = %.4g mm   (induction length)" % (r["d_i"] * 1e3))
    print("  Delta_r     = %.4g mm   (Ng thermicity width)" % (r["d_r"] * 1e3))
    print("  theta       = %.2f      (Ea / R T_vN)" % r["theta"])
    print("  chi         = %.2f      (larger -> more irregular cells)" % r["chi"])
    if "lambda_ref_mm" in case:
        lo_, mid_, hi_ = case["lambda_ref_mm"]
        print("  Measured lambda (Table D.1-1): %.0f - %.0f mm, typical ~%.0f mm" % (lo_, hi_, mid_))
        print("  --> implied A = lambda/Delta_i : %.1f - %.1f (typical %.1f)"
              % (lo_ / (r["d_i"] * 1e3), hi_ / (r["d_i"] * 1e3), mid_ / (r["d_i"] * 1e3)))
    else:
        print("  lambda = A * Delta_i, A = %s -> %s mm"
              % (A_BRACKET, ", ".join("%.2f" % (a * r["d_i"] * 1e3) for a in A_BRACKET)))
        if A_cal:
            print("  Using calibrated A from validation case (%.1f - %.1f): lambda ~ %.2f - %.2f mm"
                  % (A_cal[0], A_cal[1], A_cal[0] * r["d_i"] * 1e3, A_cal[1] * r["d_i"] * 1e3))
            print("  (CAUTION: A for H2-air may not transfer to H2-O2 or to CH4-O2.)")


def plot_case(case, r, fname):
    o = r["out"]
    try:
        x = np.asarray(o["distance"]) * 1e3
        fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
        ax[0].plot(x, o["T"]);           ax[0].set_ylabel("T [K]")
        ax[1].plot(x, np.asarray(o["P"]) / 1e5); ax[1].set_ylabel("P [bar]")
        ax[2].plot(x, o["thermicity"]);  ax[2].set_ylabel("thermicity [1/s]")
        for a in ax:
            a.set_xlabel("distance behind shock [mm]")
            a.axvline(r["d_i"] * 1e3, ls="--", c="k", lw=0.8)
            a.set_xlim(0, max(5 * r["d_i"] * 1e3, 1e-3))
            a.grid(True)
        fig.suptitle(case["name"] + "   (dashed = Delta_i)")
        fig.tight_layout(); fig.savefig(fname, dpi=130); plt.close(fig)
        print("    saved", fname)
    except Exception as e:
        print("    plot skipped (%r). Available keys: %s" % (e, sorted(o.keys())))


# --------------------------------------------------------------------------
# MAIN
# --------------------------------------------------------------------------
if __name__ == "__main__":
    A_cal = None
    for k, case in enumerate(CASES):
        try:
            res = analyse(case)
        except Exception as e:                      # keep going if one case fails
            import traceback
            print("\n*** Case failed:", case["name"], "->", repr(e))
            traceback.print_exc()
            continue
        if "lambda_ref_mm" in case:
            lo_, _, hi_ = case["lambda_ref_mm"]
            A_cal = (lo_ / (res["d_i"] * 1e3), hi_ / (res["d_i"] * 1e3))
        report(case, res, A_cal)
        plot_case(case, res, "znd_case%d.png" % k)
    print("\nDone. Plots saved as znd_case*.png in this folder.")
