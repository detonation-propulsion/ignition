"""
propane_torch_match.py -- how well can a propane/O2 torch stand in for the GH2/GO2 torch (O/F = 4)?
Run in the ct-env prompt in the folder with gri30_highT.yaml:
    python propane_torch_match.py
    python propane_torch_match.py --p0 4 6 10 --area 15.2

STATUS: NOT RUN against Cantera by the author. Plumbing tested with a stand-in gas only.
Uses GRI-Mech 3.0 thermo (it contains C3H8) -- equilibrium only, NO solid carbon, so rich propane flames
(O/F below ~2.5, phi above ~1.5; from memory) would soot in reality and equilibrium results there are optimistic.

WHAT IT PRINTS
 [1] GH2/GO2 reference (O/F = 4): flame temperature, molar mass, gamma, c*, mass flow through the throat, thermal power.
 [2] Propane/O2 sweep over O/F at each torch pressure, same quantities, plus mass flow relative to the H2 case.
 [3] O/F values at which propane matches the H2 case on (a) flame temperature, (b) thermal power, on the rich and lean branch.
 [4] Choked injector orifice diameters for propane and O2 at the matched O/F, for several supply pressures.
 Same physics as torch_design_screen.py: equilibrium at constant H and P, choked flow mdot = P0*A/c*,
 c* = sqrt(R T0)/Gamma(gamma), thermal power = mdot*(h(T_ad) - h(300 K)) with composition frozen.
 Orifice: mdot = Cd*A*Ps*sqrt(gamma/(R T))*(2/(gamma+1))^((gamma+1)/(2(gamma-1))), ideal gas, Cd 0.8 (memory).
 Propane is NOT an ideal gas near its vapour pressure (~8 bar at 293 K, from memory), so propane orifice sizes are rough.
"""
import argparse, math
import numpy as np
import cantera as ct

MECH = "gri30_highT.yaml"
RU = ct.gas_constant
OF_ST_C3H8 = 5 * 31.998 / 44.097      # stoichiometric mass O/F of C3H8 + 5 O2 (= 3.628)


def Gamma(g):
    return math.sqrt(g) * (2.0 / (g + 1.0)) ** ((g + 1.0) / (2.0 * (g - 1.0)))


def torch_state(fuel, OF, P0, Tin):
    g = ct.Solution(MECH)
    g.TPY = Tin, P0, {fuel: 1.0, "O2": float(OF)}
    g.equilibrate("HP")
    M = g.mean_molecular_weight
    gam = g.cp_mass / g.cv_mass
    cstar = math.sqrt(RU / M * g.T) / Gamma(gam)
    g2 = ct.Solution(MECH)
    g2.TPY = 300.0, P0, g.Y
    return dict(T=g.T, M=M, gam=gam, cstar=cstar, dh=g.enthalpy_mass - g2.enthalpy_mass)


def mdot(s, P0, A):
    return P0 * A / s["cstar"]


def pure_gas(sp, Ps, T=293.0):
    g = ct.Solution(MECH)
    g.TPX = T, Ps, {sp: 1.0}
    return g.cp_mass / g.cv_mass, RU / g.mean_molecular_weight


def d_orifice(md, Ps, sp, Cd=0.8, T=293.0):
    gam, R = pure_gas(sp, Ps, T)
    G = Cd * Ps * math.sqrt(gam / (R * T)) * (2 / (gam + 1)) ** ((gam + 1) / (2 * (gam - 1)))
    return math.sqrt(4 * md / G / math.pi) * 1e3


def crossings(x, y, target):
    """x values (ascending) where piecewise-linear y(x) crosses target"""
    out = []
    for i in range(len(x) - 1):
        a, b = y[i] - target, y[i + 1] - target
        if a == 0:
            out.append(x[i])
        elif a * b < 0:
            out.append(x[i] + (x[i + 1] - x[i]) * a / (a - b))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--p0", type=float, nargs="+", default=[4.0, 10.0], help="torch chamber pressures [bar abs]")
    ap.add_argument("--area", type=float, default=15.2, help="throat area [mm^2] (dia 4.4 mm = 15.2)")
    ap.add_argument("--tin", type=float, default=293.0)
    ap.add_argument("--ofref", type=float, default=4.0, help="H2/O2 reference O/F")
    ap.add_argument("--ps", type=float, nargs="+", default=[6.0, 8.0, 10.0, 15.0, 20.0], help="supply pressures for orifice sizing [bar]")
    a = ap.parse_args()
    A = a.area * 1e-6
    OFs = list(np.arange(1.5, 5.51, 0.25))

    for P0b in a.p0:
        P0 = P0b * 1e5
        ref = torch_state("H2", a.ofref, P0, a.tin)
        md_ref = mdot(ref, P0, A)
        Pth_ref = md_ref * ref["dh"] / 1e3
        print("\n" + "=" * 100)
        print("TORCH PRESSURE P0 = %.1f bar, throat area %.1f mm^2, inlet gas %.0f K" % (P0b, a.area, a.tin))
        print("[1] REFERENCE GH2/GO2 O/F=%.1f: T_ad = %.0f K | M = %.2f | gamma = %.3f | c* = %.0f m/s | mdot = %.2f g/s | thermal = %.1f kW"
              % (a.ofref, ref["T"], ref["M"], ref["gam"], ref["cstar"], md_ref * 1e3, Pth_ref))
        print("[2] PROPANE/O2 sweep (stoich O/F = %.2f)" % OF_ST_C3H8)
        print("    O/F   phi   T_ad[K]   M      gamma  c*[m/s]  mdot[g/s]  mdot/mdot_H2  P_th[kW]  P_th/P_th_H2")
        rows = []
        for OF in OFs:
            try:
                s = torch_state("C3H8", OF, P0, a.tin)
            except Exception as e:
                print("   %5.2f FAILED (%r)" % (OF, e)); continue
            md = mdot(s, P0, A); Pth = md * s["dh"] / 1e3
            rows.append((OF, s["T"], Pth, md, s))
            print("   %5.2f %5.2f  %7.0f  %6.2f  %6.3f  %6.0f   %7.2f     %6.2f       %6.1f     %6.2f"
                  % (OF, OF_ST_C3H8 / OF, s["T"], s["M"], s["gam"], s["cstar"], md * 1e3, md / md_ref, Pth, Pth / Pth_ref))
        if len(rows) < 3:
            continue
        x = np.array([r[0] for r in rows]); T = np.array([r[1] for r in rows]); Pt = np.array([r[2] for r in rows])
        print("[3] MATCHES to the H2 reference (O/F values from linear interpolation of the sweep above):")
        mT = crossings(x, T, ref["T"]); mP = crossings(x, Pt, Pth_ref)
        def lab(v): return "O/F %.2f (phi %.2f, %s)" % (v, OF_ST_C3H8 / v, "FUEL-RICH" if v < OF_ST_C3H8 else "OXYGEN-RICH")
        print("    same flame temperature (%.0f K): %s" % (ref["T"], "; ".join(lab(v) for v in mT) if mT else "none in 1.5-5.5"))
        print("    same thermal power (%.1f kW)    : %s" % (Pth_ref, "; ".join(lab(v) for v in mP) if mP else "none in 1.5-5.5"))
        print("    NOTE: c* and mass flow cannot be matched (propane products are heavy, M ~ 25 vs ~10); the jet has ~%.1fx the mass flow and a lower exit speed."
              % (np.median([r[3] for r in rows]) / md_ref))
        print("[4] CHOKED ORIFICE DIAMETERS at the matched flame temperature (Cd 0.8; needs Ps >= 1.9*P0 = %.1f bar):" % (1.9 * P0b))
        for v in mT:
            s = torch_state("C3H8", v, P0, a.tin); md = mdot(s, P0, A)
            mf, mo = md / (1 + v), md * v / (1 + v)
            print("    O/F %.2f: mdot %.2f g/s = C3H8 %.2f g/s + O2 %.2f g/s" % (v, md * 1e3, mf * 1e3, mo * 1e3))
            print("      Ps[bar]  choked?   C3H8 dia[mm]   O2 dia[mm]")
            for Ps in a.ps:
                print("      %6.1f   %-6s   %9.2f      %8.2f" % (Ps, "yes" if Ps >= 1.9 * P0b else "NO",
                      d_orifice(mf, Ps * 1e5, "C3H8"), d_orifice(mo, Ps * 1e5, "O2")))
    print("\nREMINDERS: propane vapour pressure caps supply at ~8 bar abs at 293 K (memory); verify with your supplier. "
          "Heat flux, flame stability and ignition do NOT transfer from this equilibrium comparison.")


if __name__ == "__main__":
    main()
