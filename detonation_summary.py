"""
detonation_summary.py -- ONE script: U_CJ and cell size for
   (1) GH2/GO2   (2) GCH4/GO2   (3) LIQUID methalox in the chamber (LOX/LCH4 injected cold).

Put in the SAME folder as znd_cellsize.py and the mechanism files, then in the ct-env prompt:
    python detonation_summary.py
Edit the CASES table below for other O/F, pressures, temperatures (the torch's O/F, P are still unknown).
The earlier scripts (calibrate_*, znd_ch4o2_sweep, rde_screen) need NOT be re-run: their results are
built in here (A tables). znd_cellsize.py is still imported for the ZND/SDT step.

STATUS: NOT RUN against Cantera/SDT by the author. The CJ solver and the plumbing were tested with a
stand-in constant-gamma gas against the analytic detonation formula only. Check the self-check lines.

WHAT EACH PART DOES
 GAS cases : U_CJ from SDT (equilibrium CJ). Cell width lambda = A(P) * Delta_i, Delta_i from the SDT ZND
             run (as in znd_cellsize.py), A(P) from the measured-data calibrations:
               H2/O2  : calibrate_A_h2o2 run (stoich, 293 K, Burke2012)           -> table below
               CH4/O2 : calibrate_A_ch4o2 run (Manzhalei 37-616 kPa data, x phi correction from
                        Aminallah 120 kPa; valid phi 1.0-1.34, 293 K)              -> tables below
 LIQUID case: U_CJ from an equilibrium Rankine-Hugoniot solver (written here, Cantera thermo) whose
             reactant ENTHALPY is that of the cold liquids: h1 = sum Y_i [h_gas,i(Tb) - L_i + cp_liq,i (Tinj - Tb)]
             (latent heat L_i, Tb, cp_liq from Single_Source_of_Boom.xlsx). Initial specific volume v1 is
             that of the same mixture as an ideal gas at T_fill (the sheet's 'fresh gas' assumption).
             => 'complete vaporisation inside the wave, mixture treated as a fine, premixed spray'.
             This is an energy-deficit model, NOT a two-phase detonation model. Droplets that do not
             vaporise in time would lower the speed further.
 LIQUID cell size: NOT computable with a ZND/A model (no spray calibration exists). The script prints the
             gas-phase lambda as a LOWER bound and a vaporisation-length diagnostic from the sheet's own
             constants, which shows how far the spray can stretch the reaction zone.
"""
import csv, io, contextlib, math, sys
import numpy as np
import cantera as ct
from scipy.optimize import brentq, minimize_scalar
from sdtoolbox.postshock import CJspeed
from znd_cellsize import analyse, mass_ratio_to_q

GAMMA_NOTE = ""
GRI, FFCM, BURKE = "gri30_highT.yaml", "ffcm1.yaml", "Burke2012.yaml"

# --------------------------------------------------------------------------------------------------
# CASES  (edit freely).  kind: "gas" or "liquid".  P in bar, T in K, OF = mass O/F.
# --------------------------------------------------------------------------------------------------
CASES = [
    dict(name="GH2/GO2", kind="gas", fam="H2O2", mechs=[BURKE], OF=7.0, P_bar=[1.01325], T=293.0),
    dict(name="GCH4/GO2 (O/F=3 placeholder; torch O/F,P unknown)", kind="gas", fam="CH4O2",
         mechs=[GRI, FFCM], OF=3.0, P_bar=[1.0, 3.0, 5.0, 11.2], T=300.0),
    dict(name="LIQUID methalox, chamber (O/F=3)", kind="liquid", fam="CH4O2",
         mechs=[GRI, FFCM], OF=3.0, P_bar=[5.0, 11.2], T_fill=300.0, inj_offsets=[0.0, 30.0]),
]

FAM = {"H2O2": dict(fuel="H2", ox="O2", OF_st=7.937), "CH4O2": dict(fuel="CH4", ox="O2", OF_st=3.989)}

# --- A(P) tables = lambda_measured / Delta_i  (pasted from your calibrate_* output) ---------------
# (P_kPa, A_lo, A_hi, last_measured_kPa, scatter_factor, T_cal, phi_range)
A_TABLES = {
 ("H2O2", BURKE): dict(P=[25, 40, 60, 80, 101.325, 150, 200, 300, 500, 800, 1230],
                       lo=[27.2, 29.5, 31.1, 32.2, 32.8, 33.3, 33.3, 32.2, 28.8, 23.5, 18.2],
                       hi=[27.2, 29.5, 31.1, 32.2, 32.8, 33.3, 33.3, 32.2, 28.8, 23.5, 18.2],
                       Pmax=1230.0, scatter=1.19, Tcal=293.0, phi=(1.0, 1.0)),
 ("CH4O2", GRI):  dict(P=[100, 150, 200, 300, 400, 600], lo=[22.7, 23.9, 24.7, 25.9, 26.7, 27.8],
                       hi=[23.5, 24.7, 25.5, 26.7, 27.5, 28.7], Pmax=616.0, scatter=1.13, Tcal=293.0, phi=(1.0, 1.34)),
 ("CH4O2", FFCM): dict(P=[100, 150, 200, 300, 400, 600], lo=[17.8, 18.9, 19.7, 20.9, 21.8, 23.1],
                       hi=[18.4, 19.5, 20.3, 21.6, 22.5, 23.8], Pmax=616.0, scatter=1.13, Tcal=293.0, phi=(1.0, 1.34)),
}

# --- liquid propellant properties from Single_Source_of_Boom.xlsx (C208-C218) ----------------------
LIQ = {"O2":  dict(Tb=90.2,  L=213000.0, cp=1700.0),     # LOX:  boiling pt, latent heat, liquid cp
       "CH4": dict(Tb=111.7, L=510000.0, cp=3500.0)}     # LCH4
# --- spray constants from the sheet (C169 K_v, C173 u2, C175 D_max, C31/C32 geometry) ---------------
K_VAP = 1.2156e-6      # m^2/s  LOX evaporation constant (computed in the sheet with 3000 K gas)
U2    = 800.0          # m/s    gas speed behind the front (sheet C173)
L_CHAMBER_MM = 51.0
DROPS_UM = [1.0, 3.0, 10.0, 13.7]      # 13.7 um = sheet's 'largest drop the wave shatters'


# ==================================================================================================
# helpers
# ==================================================================================================
def quiet(fn, *a, **k):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        return fn(*a, **k)


def mixture_Y(mech, fuel, ox, OF):
    g = ct.Solution(mech)
    g.Y = {fuel: 1.0, ox: float(OF)}
    return np.array(g.Y)


def h_gas_species(g, sp, T):
    """Mass enthalpy [J/kg] of pure gas species at T (formation enthalpy included). Below 200 K the NASA
    fits are outside their documented range, so extend linearly with cp(200 K)."""
    def h(Tx):
        g.TPX = Tx, 1.0e5, {sp: 1.0}
        return g.enthalpy_mass, g.cp_mass
    if T >= 200.0:
        return h(T)[0]
    h0, cp0 = h(200.0)
    return h0 + cp0 * (T - 200.0)


def h_liquid_mix(mech, Y, T_off):
    """Enthalpy of the cold-liquid mixture. Each liquid is at Tb + T_off.
    h_liq,i = h_gas,i(Tb) - L_i + cp_liq,i (T - Tb)."""
    g = ct.Solution(mech)
    tot = 0.0
    for sp, p in LIQ.items():
        T = p["Tb"] + T_off
        tot += Y[g.species_index(sp)] * (h_gas_species(g, sp, p["Tb"]) - p["L"] + p["cp"] * (T - p["Tb"]))
    return tot


def cj_eq(mech, Y1, h1, v1, P1, r_bounds=(1.5, 2.3)):
    """Equilibrium CJ speed for reactants with enthalpy h1 [J/kg], specific volume v1 [m3/kg], pressure P1.
    Rankine-Hugoniot:  rho1 D = rho2 u2' (mass), P2 - P1 = (D^2/v1)(1 - v2/v1) (momentum),
                       h2 - h1 = (1/2)(P2 - P1)(v1 + v2) (energy, Hugoniot).
    For a trial v2, find T2 such that the equilibrium state at (T2, v2) satisfies the energy relation;
    D(v2) = v1 sqrt((P2-P1)/(v1-v2)); the CJ point is the MINIMUM of D along the Hugoniot."""
    g = ct.Solution(mech)

    def state(v2):
        def f(T2):
            g.TDY = T2, 1.0 / v2, Y1
            g.equilibrate("TV")
            return g.enthalpy_mass - h1 - 0.5 * (g.P - P1) * (v1 + v2)
        T2 = brentq(f, 800.0, 6000.0, xtol=0.05)
        g.TDY = T2, 1.0 / v2, Y1
        g.equilibrate("TV")
        return T2, g.P

    def D(r):
        v2 = v1 / r
        T2, P2 = state(v2)
        return v1 * math.sqrt((P2 - P1) / (v1 - v2))

    res = minimize_scalar(D, bounds=r_bounds, method="bounded", options={"xatol": 1e-5})
    r = res.x
    T2, P2 = state(v1 / r)
    return dict(U=res.fun, T2=T2, P2=P2, r=r)


def gas_initial(mech, Y1, T, P):
    g = ct.Solution(mech)
    g.TPY = T, P, Y1
    return g.enthalpy_mass, 1.0 / g.density


def A_lookup(fam, mech, P_kPa):
    t = A_TABLES.get((fam, mech))
    if t is None:
        return None
    lp = np.log(t["P"])
    q = math.log(P_kPa)
    lo = float(np.interp(q, lp, t["lo"]))        # np.interp holds the end values outside the table
    hi = float(np.interp(q, lp, t["hi"]))
    return lo, hi, t


def warnings_for(fam, mech, OF, T, P_kPa, t):
    w = []
    phi = FAM[fam]["OF_st"] / OF
    if fam == "CH4O2" and not (t["phi"][0] - 1e-9 <= phi <= t["phi"][1] + 1e-9):
        w.append("phi=%.2f outside calibrated %.2f-%.2f" % (phi, *t["phi"]))
    if fam == "H2O2" and abs(phi - 1.0) > 0.05:
        w.append("A calibrated at phi=1; phi=%.2f assumed similar" % phi)
    if abs(T - t["Tcal"]) > 15:
        w.append("A calibrated at %.0f K; state is %.0f K" % (t["Tcal"], T))
    if P_kPa > t["Pmax"]:
        w.append("P above last measured point (%.0f kPa): A held/extrapolated" % t["Pmax"])
    if fam == "H2O2" and P_kPa > 500:
        w.append("H2/O2 A falls fast above ~3-5 bar")
    return w


# ==================================================================================================
def main():
    rows = []
    print("lambda = A(P)*Delta_i. Cell widths are soot-foil values with scatter x/÷ factor shown per family.")
    for case in CASES:
        fam = FAM[case["fam"]]
        print("\n" + "=" * 100)
        print(case["name"])
        for mech in case["mechs"]:
            Y1 = mixture_Y(mech, fam["fuel"], fam["ox"], case["OF"])
            for Pb in case["P_bar"]:
                T = case["T"] if case["kind"] == "gas" else case["T_fill"]
                P1 = Pb * 1e5
                print("\n-- %s | P = %.2f bar | T(gas or fill) = %.0f K | O/F = %.2f --" % (mech, Pb, T, case["OF"]))
                # ---- SDT gas-phase CJ + ZND ----
                c = dict(name="%s %.1f bar" % (case["name"], Pb), mech=mech, fuel=fam["fuel"], ox=fam["ox"],
                         OF_mass=case["OF"], P1=P1, T1=T)
                try:
                    r = quiet(analyse, c)
                except Exception as e:
                    print("   SDT/ZND FAILED: %r" % (e,)); continue
                di = r["d_i"] * 1e3
                Al = A_lookup(case["fam"], mech, Pb * 100.0)
                lam_s = "n/a (no A table for this mechanism)"
                lam_lo = lam_hi = float("nan")
                if Al:
                    lam_lo, lam_hi, t = Al[0] * di, Al[1] * di, Al[2]
                    lam_s = "%.3f - %.3f mm  (A = %.1f - %.1f; data scatter x/÷%.2f)" % (lam_lo, lam_hi, Al[0], Al[1], t["scatter"])
                print("   GAS-PHASE (premixed): U_CJ(SDT) = %.1f m/s | Delta_i = %.5f mm | theta = %.1f" % (r["U_cj"], di, r["theta"]))
                print("   gas-phase lambda = %s" % lam_s)
                if Al:
                    for w_ in warnings_for(case["fam"], mech, case["OF"], T, Pb * 100.0, Al[2]):
                        print("   ! " + w_)
                row = dict(case=case["name"], mech=mech, P_bar=Pb, T_K=T, OF=case["OF"], model="gas (SDT)",
                           U_CJ=r["U_cj"], Delta_i_mm=di, lam_lo_mm=lam_lo, lam_hi_mm=lam_hi)
                rows.append(row)

                # ---- own CJ solver: self-check against SDT with GAS enthalpy ----
                try:
                    h1g, v1g = gas_initial(mech, Y1, T, P1)
                    own = cj_eq(mech, Y1, h1g, v1g, P1)
                    d = 100.0 * (own["U"] - r["U_cj"]) / r["U_cj"]
                    print("   self-check: own Hugoniot CJ (gas) = %.1f m/s vs SDT %.1f m/s (%+.2f %%)%s"
                          % (own["U"], r["U_cj"], d, "   <-- >0.5 %: do NOT trust the liquid numbers" if abs(d) > 0.5 else ""))
                except Exception as e:
                    print("   own CJ solver FAILED on gas case: %r" % (e,)); continue

                # ---- liquid cases ----
                if case["kind"] == "liquid":
                    for off in case["inj_offsets"]:
                        try:
                            h1l = h_liquid_mix(mech, Y1, off)
                            liq = cj_eq(mech, Y1, h1l, v1g, P1)
                        except Exception as e:
                            print("   LIQUID CJ FAILED (offset %+.0f K): %r" % (off, e)); continue
                        deficit = (h1g - h1l) / 1e3
                        print("   LIQUID (inj. T = Tb%+.0f K: LOX %.0f K, LCH4 %.0f K): energy deficit vs %.0f K gas = %.0f kJ/kg"
                              " -> U_CJ = %.1f m/s (%+.1f %% vs gas), T_CJ = %.0f K, P_CJ = %.1f bar"
                              % (off, LIQ["O2"]["Tb"] + off, LIQ["CH4"]["Tb"] + off, T, deficit, liq["U"],
                                 100.0 * (liq["U"] - own["U"]) / own["U"], liq["T2"], liq["P2"] / 1e5))
                        rows.append(dict(case=case["name"], mech=mech, P_bar=Pb, T_K=T, OF=case["OF"],
                                         model="liquid, Tinj=Tb%+.0fK" % off, U_CJ=liq["U"], Delta_i_mm=di,
                                         lam_lo_mm=lam_lo, lam_hi_mm=lam_hi))
                    print("   LIQUID cell size: NOT computed. The gas-phase lambda above is a LOWER bound only.")

    # ---- spray diagnostic (uses the sheet's own constants) ----
    print("\n" + "=" * 100)
    print("SPRAY DIAGNOSTIC: if vaporisation limits heat release, the reaction zone is at least")
    print("   L_vap = u2 * D^2 / K   with u2 = %.0f m/s, K = %.3e m^2/s (sheet C169, 3000 K gas around drop)" % (U2, K_VAP))
    print("   compare with chamber length %.0f mm and gas-phase lambda ~0.3 mm (11 bar)" % L_CHAMBER_MM)
    for D in DROPS_UM:
        tv = (D * 1e-6) ** 2 / K_VAP
        print("   drop %5.1f um : t_vap = %8.2f us -> L_vap = %8.2f mm" % (D, tv * 1e6, U2 * tv * 1e3))
    print("   Drops of ~1 um or less are needed before vaporisation length approaches a gas-phase cell width.")
    print("   (d^2-law with constant K; shock-induced breakup/ convective enhancement not included. NOT a lambda prediction.)")

    with open("detonation_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())) if rows else None
        if w:
            w.writeheader(); w.writerows(rows)
    print("\nSaved detonation_summary.csv")


if __name__ == "__main__":
    main()
