"""
rde_screen.py -- screen the CH4/O2 chamber + predetonator geometry against the
detonation criteria, sweeping fresh-gas PRESSURE, TEMPERATURE or FLOW FRACTION.

REQUIRES: Python + numpy + matplotlib only (NO Cantera needed). It reads the file
ch4o2_sweep.csv written by znd_ch4o2_sweep.py (columns mech,T1_K,P1_bar,...,Delta_i_mm,...).

STATUS: logic tested on the pasted GRI / FFCM-1 sweep output (see the chat);
NOT tested on your machine. The physics inherits every caveat of the ZND sweep.

MODEL
  1. lambda(P,T) = A_mech * Delta_i(P,T). Delta_i comes from the ZND sweep, interpolated
     log-log in P and in ln(Delta_i) vs T. A_mech is ANCHORED so that lambda(300 K, 11.2 bar)
     equals the sheet's 0.311 mm (the sheet's 0.145 mm @ 350 psi scaled as 1/P; its origin
     is unverified). A is then held constant -- for H2/O2 it drifted with P, so low-P values
     are the least certain. These are gas-phase PREMIXED values = lower bound for a spray.
  2. Fill layer (sheet formula): h_fill = v_ax * t_gap, with v_ax set by liquid jet speed.
     It does NOT depend on chamber pressure directly. At partial flow v_ax scales with
     flow fraction f (jet speed = mdot/(rho*A)), so h_fill = HFILL_FULL * f * (1800/U_WAVE).
  3. Flow fraction mode: cold (unburnt) chamber pressure from choked flow,
     P_cold = f * mdot * c*/A_t,  c* = sqrt(R T)/Gamma(gamma). This assumes a fully
     vaporised gas, so it is an UPPER BOUND on pre-ignition pressure.

CRITERIA (verification status, see chat for sources)
  [VERIFIED]  h* = (12 +/- 5) lambda   minimum fill height (Bykovskii 2006; quoted in
              literature with ~40 % uncertainty). One linearised H2-air study reports
              operation down to h/lambda ~ 1, so real spread is large.
  [VERIFIED]  tube D >= 13 lambda for diffraction from a tube into open space
              (Mitrofanov & Soloukhin; Pintgen & Shepherd). ~10 lambda for a flat channel.
              Larger for very regular mixtures. A tube feeding a 5 mm slot is NOT open space.
  [VERIFIED]  Ri/lambda > 23 for stable propagation in a curved rectangular channel
              (Nakayama et al. 2012, quoted by Le Naour et al. 2023).
  [UNVERIFIED] gap >= 0.2 h* and L >= 2 h*   -> only shown with --show-unverified.
  [UNVERIFIED] D >= lambda/pi  (not used).

USAGE (from the folder that holds ch4o2_sweep.csv):
  python rde_screen.py                         # pressure sweep, T = 300 K
  python rde_screen.py --mode P --T 150        # pressure sweep at 150 K
  python rde_screen.py --mode T --P 11.2       # temperature sweep at 11.2 bar
  python rde_screen.py --mode f --T 300        # flow-fraction sweep (P from cold-flow estimate)
  python rde_screen.py --values 2 3 4 6 8      # custom sweep values
"""
import argparse, csv, math, sys
import numpy as np

# ------------------------- USER INPUTS (from Single_Source_of_Boom.xlsx) -------------------------
GAP_MM        = 5.0          # annulus gap
RI_MM         = 37.5         # inner radius (75 mm centerbody)
L_CHAMBER_MM  = 51.0         # face-to-throat
LAMBDA_SHEET  = 0.311        # mm at P_ANCHOR, T_ANCHOR (sheet C147)
P_ANCHOR_BAR  = 11.2         # 163 psia
T_ANCHOR_K    = 300.0
HFILL_FULL_MM = 2.129        # sheet C150 at full flow, U = 1800 m/s
U_WAVE_SHEET  = 1800.0
U_WAVE        = 1800.0       # change to test wave-speed effect on h_fill (h_fill ~ 1/U)
MDOT          = 0.874        # kg/s  (sheet C13)
AT_M2         = 837.1e-6     # throat area (sheet C33)
M_FILL        = 25.62556     # kg/kmol (sheet C135)
GAMMA         = 1.35         # sheet C137
TUBE_D_MM     = [5.0, 8.0, 10.0, 13.0, 17.0]       # candidate predetonator diameters
LAM_PRE_MM    = (1.25, 1.54, 1.88)                 # predetonator lambda band (earlier calibration)
H_FACTORS     = (7.0, 12.0, 17.0)                  # 12 +/- 5
RI_FACTOR     = 23.0
D_FACTOR_OPEN, D_FACTOR_SLOT = 13.0, 10.0
RU = 8314.462                # J/kmol/K


# ------------------------------------ data + interpolation ------------------------------------
def load(path):
    data = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            m, T, P, d = r["mech"], float(r["T1_K"]), float(r["P1_bar"]), float(r["Delta_i_mm"])
            data.setdefault(m, {}).setdefault(T, []).append((P, d))
    for m in data:
        for T in data[m]:
            data[m][T] = np.array(sorted(data[m][T]))
    return data


def loglog(x, xs, ys):
    """log-log interpolation; linear extrapolation of the end segment (flagged)."""
    lx, ly = np.log(xs), np.log(ys)
    q = math.log(x)
    extrap = q < lx[0] or q > lx[-1]
    i = 1 if q < lx[0] else (len(lx) - 1 if q > lx[-1] else int(np.searchsorted(lx, q)))
    i = min(max(i, 1), len(lx) - 1)
    s = (ly[i] - ly[i - 1]) / (lx[i] - lx[i - 1])
    return math.exp(ly[i - 1] + s * (q - lx[i - 1])), extrap


def delta_i(data, mech, T, P):
    Ts = sorted(data[mech])
    if T < Ts[0] - 1e-9 or T > Ts[-1] + 1e-9:
        return float("nan"), True
    vals, ex = [], False
    for t in Ts:
        a = data[mech][t]
        v, e = loglog(P, a[:, 0], a[:, 1]); vals.append(math.log(v)); ex |= e
    return math.exp(float(np.interp(T, Ts, vals))), ex


def anchor_A(data, mech):
    d, _ = delta_i(data, mech, T_ANCHOR_K, P_ANCHOR_BAR)
    return LAMBDA_SHEET / d


def lam(data, mech, A, T, P):
    d, ex = delta_i(data, mech, T, P)
    return A * d, ex


def p_cold_full(T):
    """Choked-flow chamber pressure [bar] at full flow with cold gas: P = mdot*c*/At."""
    R = RU / M_FILL
    Gam = math.sqrt(GAMMA) * (2 / (GAMMA + 1)) ** ((GAMMA + 1) / (2 * (GAMMA - 1)))
    cstar = math.sqrt(R * T) / Gam
    return MDOT * cstar / AT_M2 / 1e5


def verdict_fill(ratio):           # ratio = h_fill / lambda
    return "PASS" if ratio >= H_FACTORS[2] else ("MARG" if ratio >= H_FACTORS[0] else "FAIL")


def verdict_tube(D, l):
    return "PASS" if D >= D_FACTOR_OPEN * l else ("MARG" if D >= D_FACTOR_SLOT * l else "FAIL")


def min_pressure_for_tube(data, mech, A, T, D, factor=D_FACTOR_OPEN):
    Pg = np.geomspace(1.0, 18.7, 400)
    for P in Pg:
        l, _ = lam(data, mech, A, T, P)
        if D >= factor * l:
            return P
    return None


# ------------------------------------------ main ------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", default="ch4o2_sweep.csv")
    ap.add_argument("--mode", choices=["P", "T", "f"], default="P")
    ap.add_argument("--T", type=float, default=300.0, help="fixed T [K] for P and f modes")
    ap.add_argument("--P", type=float, default=11.2, help="fixed P [bar] for T mode")
    ap.add_argument("--f", type=float, default=1.0, help="flow fraction used for h_fill in P/T modes")
    ap.add_argument("--values", type=float, nargs="*", help="override sweep values")
    ap.add_argument("--show-unverified", action="store_true")
    ap.add_argument("--no-plot", action="store_true")
    a = ap.parse_args()

    data = load(a.csv)
    default = {"P": [1, 2, 3, 4, 5, 6, 8, 11.2, 14, 18.7],
               "T": [150, 175, 200, 250, 300],
               "f": [0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0]}[a.mode]
    xs = a.values if a.values else default
    unit = {"P": "bar", "T": "K", "f": "-"}[a.mode]
    print("Mode %s sweep (%s). Fixed: %s" % (a.mode, unit,
          {"P": "T=%.0f K, f=%.2f" % (a.T, a.f), "T": "P=%.1f bar, f=%.2f" % (a.P, a.f),
           "f": "T=%.0f K (P = f*P_cold)" % a.T}[a.mode]))
    if a.mode == "f":
        print("P_cold(full flow) at %.0f K = %.2f bar  [gas, fully vaporised: UPPER bound]" % (a.T, p_cold_full(a.T)))
    print("lambda = A*Delta_i anchored to %.3f mm at %.1f bar, %.0f K. '*' = outside the ZND table (extrapolated).\n"
          % (LAMBDA_SHEET, P_ANCHOR_BAR, T_ANCHOR_K))

    results = {}
    for mech in data:
        A = anchor_A(data, mech)
        print("=== %s   (anchored A = %.1f) ===" % (mech, A))
        hdr = "%7s %7s %7s | %8s | %6s %5s | %6s %5s |" % (a.mode, "P_bar", "T_K", "lam[mm]", "h/lam", "FILL", "Ri/lam", "Ri")
        hdr += "".join(" D%-4g" % D for D in TUBE_D_MM)
        if a.show_unverified:
            hdr += " | gap/h*(>=0.2?) L/h*(>=2?)  [UNVERIFIED]"
        print(hdr)
        rows = []
        for x in xs:
            if a.mode == "P":   T, P, f = a.T, x, a.f
            elif a.mode == "T": T, P, f = x, a.P, a.f
            else:               T, f = a.T, x; P = x * p_cold_full(a.T)
            l, ex = lam(data, mech, A, T, P)
            if math.isnan(l):
                print("%7g  (T outside table 150-300 K)" % x); continue
            h_fill = HFILL_FULL_MM * f * (U_WAVE_SHEET / U_WAVE)
            hl = h_fill / l
            line = "%7.3g %7.2f %7.0f | %8.3f | %6.1f %5s | %6.1f %5s |" % (
                x, P, T, l, hl, verdict_fill(hl), RI_MM / l, "PASS" if RI_MM / l > RI_FACTOR else "FAIL")
            line += "".join(" %5s" % verdict_tube(D, l) for D in TUBE_D_MM)
            if a.show_unverified:
                hstar = 12 * l
                line += " | %6.2f %-6s %6.1f %-5s" % (GAP_MM / hstar, "ok" if GAP_MM >= 0.2 * hstar else "no",
                                                       L_CHAMBER_MM / hstar, "ok" if L_CHAMBER_MM >= 2 * hstar else "no")
            print(line + (" *" if ex else ""))
            rows.append((x, P, T, l, hl))
        results[mech] = np.array(rows)
        print()

    print("Minimum fresh-gas pressure for the tube to satisfy D >= %.0f lambda [bar]  (T = fixed values below):" % D_FACTOR_OPEN)
    print("%-20s %6s" % ("mech", "T_K") + "".join(" %7s" % ("D=%g" % D) for D in TUBE_D_MM))
    for mech in data:
        A = anchor_A(data, mech)
        for T in (150.0, 200.0, 300.0):
            cells = []
            for D in TUBE_D_MM:
                p = min_pressure_for_tube(data, mech, A, T, D)
                cells.append(" %7s" % ("%.1f" % p if p else ">18.7"))
            print("%-20s %6.0f" % (mech, T) + "".join(cells))
    print("\n(D >= 10 lambda, flat-channel value, would lower these pressures by ~25 %.)")
    print("Reminder: gas-phase premixed lambda = LOWER bound; spray lambda is larger (unquantified).")

    out = "rde_screen_%s.csv" % a.mode
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["mech", "sweep", "P_bar", "T_K", "lambda_mm", "hfill_over_lambda"])
        for m, r in results.items():
            for row in r: w.writerow([m] + list(row))
    print("Saved", out)

    if not a.no_plot:
        try:
            import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
            fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
            for m, r in results.items():
                if len(r) == 0: continue
                ax[0].semilogy(r[:, 0], r[:, 3], "o-", label=m)
                ax[1].plot(r[:, 0], r[:, 4], "o-", label=m)
            for D in TUBE_D_MM:
                ax[0].axhline(D / D_FACTOR_OPEN, ls=":", c="gray"); ax[0].text(xs[0], D / D_FACTOR_OPEN, " D=%g mm (13 lambda)" % D, fontsize=7, va="bottom")
            for k in H_FACTORS:
                ax[1].axhline(k, ls="--", c="k", lw=0.8)
            ax[0].set_ylabel("lambda [mm] (gas-phase, lower bound)"); ax[1].set_ylabel("h_fill / lambda  (need 7 / 12 / 17)")
            for x_ in ax: x_.set_xlabel("sweep: %s [%s]" % (a.mode, unit)); x_.grid(True, which="both"); x_.legend()
            fig.tight_layout(); fig.savefig("rde_screen_%s.png" % a.mode, dpi=130)
            print("Saved rde_screen_%s.png" % a.mode)
        except Exception as e:
            print("plot skipped:", repr(e))


if __name__ == "__main__":
    main()
