"""
torch_design_screen.py -- compare torch propellants (GH2/GO2 vs GCH4/GO2) for the RDRE and give a
baseline torch state (T, P, mass flow, orifice area, consumption) per propellant, O/F and torch pressure.
NO CFD. Cantera only.  Run in the ct-env prompt in the folder with gri30_highT.yaml / ffcm1.yaml:
    python torch_design_screen.py
    python torch_design_screen.py --ptorch 6 10 14 --pref 10 --pch 1 3 5 --area 15.3 --tres 0.3

STATUS: NOT RUN against Cantera by the author (none in the authoring sandbox). Plumbing/format tested
with a stand-in gas only. Compare the first lines of output with numbers you already know:
    GH2/GO2 O/F=5 @ 10.3 bar, 293 K inlet -> NASA TM-106493 quotes ~3100 K at the tube exit.

MODEL (each step is one block of code below)
 1. Torch combustion state: reactants (fuel + oxidizer gas at T_IN) burn at constant enthalpy and pressure P0
    to chemical equilibrium (Cantera equilibrate 'HP'). Gives flame temperature T_ad, composition Y, mean
    molecular weight M, heat-capacity ratio gamma = cp/cv (frozen, at the equilibrium state).
 2. Choked orifice: mdot = P0 * A / c*, with c* = sqrt(R T0) / Gamma(gamma), R = Ru/M,
    Gamma = sqrt(gamma) * (2/(gamma+1))^((gamma+1)/(2(gamma-1))). Choked only if P0/P_ch exceeds
    ((gamma+1)/2)^(gamma/(gamma-1)); the script flags this. Orifice area needed for a target flow: A = mdot c*/P0.
 3. Thermal power delivered = mdot * [h(T_ad,Y) - h(300 K,Y)] (enthalpy above 300 K, composition frozen).
 4. Ignition potential: torch gas (stagnation state from step 1) mixes instantly and adiabatically with a mass
    fraction (1-f) of chamber gas (CH4/O2 premixed gas, chamber P and T). Mixing is frozen: Y_mix = f Y_t +
    (1-f) Y_c, h_mix = f h_t + (1-f) h_c; the mixed temperature follows from (h_mix, P_ch, Y_mix).
    Then a constant-pressure adiabatic reactor (finite-rate chemistry) gives the ignition time = first time T rises
    400 K. f_min = smallest tested f whose ignition time is below the residence time TRES.
 5. Consumption: propellant mass and standard-litre volume for BURN seconds.

LIMITS: chamber gas is PREMIXED GAS (the real chamber is a cryogenic spray: ignition is harder);
 perfect instant mixing (optimistic); equilibrium composition (no solid carbon in GRI: CH4/O2 torch at
 O/F < ~2 may soot/coke in reality -- from memory, unverified); GRI-Mech 3.0 is documented only to ~10 atm.
 Using two mechanisms (GRI, FFCM-1) shows the spread; a large spread = low confidence.
"""
import argparse, csv, math
import numpy as np
import cantera as ct

RU = ct.gas_constant            # J/kmol/K
TORCHES = {
    "GH2/GO2":  dict(fuel="H2",  ox="O2", OF=[2.0, 3.0, 4.0, 5.0, 6.0, 7.0], OF_st=7.937),
    "GCH4/GO2": dict(fuel="CH4", ox="O2", OF=[1.5, 2.0, 2.5, 3.0, 3.5, 4.0], OF_st=3.989),
}
F_GRID = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50]   # torch-gas mass fraction in the mixed gas
MOLAR_VOL_L = 8314.462 * 293.15 / 101325.0           # L/mol (= m^3/kmol) at 1 atm, 293.15 K  (~24.06)
MW = {"H2": 2.016, "CH4": 16.043, "O2": 31.998}      # g/mol


def Gamma(g):
    return math.sqrt(g) * (2.0 / (g + 1.0)) ** ((g + 1.0) / (2.0 * (g - 1.0)))


def torch_state(mech, fuel, ox, OF, P0, Tin):
    g = ct.Solution(mech)
    g.TPY = Tin, P0, {fuel: 1.0, ox: float(OF)}
    g.equilibrate("HP")
    M = g.mean_molecular_weight
    gam = g.cp_mass / g.cv_mass
    R = RU / M
    cstar = math.sqrt(R * g.T) / Gamma(gam)
    g2 = ct.Solution(mech)
    g2.TPY = 300.0, P0, g.Y
    return dict(T=g.T, Y=np.array(g.Y), h=g.enthalpy_mass, M=M, gam=gam, cstar=cstar,
                dh300=g.enthalpy_mass - g2.enthalpy_mass, a=g.sound_speed)


def ignition_time(mech, h, P, Y, t_end, dT=400.0):
    g = ct.Solution(mech)
    g.HPY = h, P, Y
    T0 = g.T
    try:
        r = ct.IdealGasConstPressureReactor(g, clone=False)   # Cantera >= 3.2: keep sharing the phase (silences warning)
    except TypeError:
        r = ct.IdealGasConstPressureReactor(g)
    net = ct.ReactorNet([r])
    n = 0
    while net.time < t_end and n < 200000:
        net.step(); n += 1
        if r.T >= T0 + dT:
            return net.time, T0
    return None, T0


def run_mech(mech, a):
    print("\n" + "=" * 108)
    print("MECHANISM:", mech)
    A_m2 = a.area * 1e-6
    out = []

    # ---- 1/2/3: torch state, flow through the orifice, power ----
    print("\n[1] Torch combustor state and flow through A = %.1f mm^2 (inlet gas %.0f K). choked vs chamber P_ch = %.1f bar" % (a.area, a.tin, a.pch[0]))
    print("%-9s %5s %6s | %7s %6s %6s %7s %7s | %8s %9s %9s %8s %8s"
          % ("torch", "O/F", "P0bar", "T_ad[K]", "M", "gamma", "a[m/s]", "c*[m/s]", "choked?", "mdot[g/s]", "A_5g/s[mm2]", "P_th[kW]", "O2[g/s]"))
    for name, t in TORCHES.items():
        for OF in t["OF"]:
            for P0b in a.ptorch:
                try:
                    s = torch_state(mech, t["fuel"], t["ox"], OF, P0b * 1e5, a.tin)
                except Exception as e:
                    print("%-9s %5.1f %6.1f | FAILED (%r)" % (name, OF, P0b, e)); continue
                pcrit = ((s["gam"] + 1) / 2) ** (s["gam"] / (s["gam"] - 1))
                choked = (P0b / a.pch[0]) > pcrit
                md = P0b * 1e5 * A_m2 / s["cstar"] * 1e3
                A5 = 5e-3 * s["cstar"] / (P0b * 1e5) * 1e6
                Pth = md * 1e-3 * s["dh300"] / 1e3
                print("%-9s %5.1f %6.1f | %7.0f %6.2f %6.3f %7.0f %7.0f | %8s %9.2f %9.2f %8.1f %8.2f"
                      % (name, OF, P0b, s["T"], s["M"], s["gam"], s["a"], s["cstar"], "yes" if choked else "NO", md, A5, Pth, md * OF / (1 + OF)))
                out.append(dict(mech=mech, torch=name, OF=OF, P0_bar=P0b, T_ad=s["T"], M=s["M"], gamma=s["gam"], cstar=s["cstar"],
                                choked=choked, mdot_gps=md, A_for_5gps_mm2=A5, P_th_kW=Pth, kind="torch"))
    # ---- 4: ignition map ----
    print("\n[2] Ignition potential at torch pressure P0 = %.1f bar through A = %.1f mm^2. Chamber gas: CH4/O2 O/F = %.1f, %.0f K, premixed gas."
          % (a.pref, a.area, a.ofch, a.tch))
    print("    per chamber pressure: f_min | tau at f=%.2f [ms] | cond%% = chamber flow the torch can condition to f_min, as %% of %.3f kg/s"
          % (a.fref, a.mdotch))
    print("    f_min = smallest torch mass fraction igniting within %.2f ms; 'none' = no ignition within %.0f ms" % (a.tres, a.tend * 1e3))
    print("%-9s %5s | %8s | " % ("torch", "O/F", "T_ad[K]") + " | ".join("P_ch=%.1f bar         " % p for p in a.pch))
    best = {}
    flist = sorted(set(F_GRID + [a.fref]))
    for name, t in TORCHES.items():
        for OF in t["OF"]:
            try:
                s = torch_state(mech, t["fuel"], t["ox"], OF, a.pref * 1e5, a.tin)
            except Exception as e:
                print("%-9s %5.1f | FAILED (%r)" % (name, OF, e)); continue
            md_t = a.pref * 1e5 * A_m2 / s["cstar"]            # torch mass flow [kg/s]
            cells = []
            for Pch in a.pch:
                gc = ct.Solution(mech)
                gc.TPY = a.tch, Pch * 1e5, {"CH4": 1.0, "O2": a.ofch}
                Yc, hc = np.array(gc.Y), gc.enthalpy_mass
                fmin, tauref, Tmin = None, None, None
                for f in flist:
                    hm, Ym = f * s["h"] + (1 - f) * hc, f * s["Y"] + (1 - f) * Yc
                    tau, T0 = ignition_time(mech, hm, Pch * 1e5, Ym, a.tend)
                    if abs(f - a.fref) < 1e-9:
                        tauref = tau
                    if fmin is None and tau is not None and tau <= a.tres * 1e-3:
                        fmin, Tmin = f, T0
                    out.append(dict(mech=mech, torch=name, OF=OF, P0_bar=a.pref, P_ch_bar=Pch, f=f, T_mix=T0,
                                    tau_ms=(tau * 1e3 if tau else float("nan")), kind="ignition"))
                cond = (md_t * (1 - fmin) / fmin / a.mdotch * 100.0) if fmin else None
                cells.append("%-5s | %-7s | %-6s" % (("%.2f" % fmin) if fmin else ">0.5",
                             ("%.2f" % (tauref * 1e3)) if tauref else "none", ("%.1f%%" % cond) if cond else "-"))
                if Pch == a.pch[0]:
                    sc = (tauref if tauref else 1e9, fmin if fmin else 9.0)
                    if name not in best or sc < best[name][0]:
                        best[name] = (sc, OF, s["T"], fmin, tauref, Tmin)
            print("%-9s %5.1f | %8.0f | " % (name, OF, s["T"]) + " | ".join(cells))
    print("\n    best O/F at P_ch = %.1f bar (shortest delay at f = %.2f, ties broken by f_min):" % (a.pch[0], a.fref))
    for k, v in best.items():
        print("      %-9s O/F = %.1f  (T_ad = %.0f K, f_min %s, tau@f=%.2f %s ms%s)"
              % (k, v[1], v[2], ("%.2f" % v[3]) if v[3] else ">0.5", a.fref, ("%.2f" % (v[4] * 1e3)) if v[4] else "none",
                 (", mixed T at f_min = %.0f K" % v[5]) if v[5] else ""))

    # ---- 5: consumption ----
    print("\n[3] Propellant use for a %.1f s burn at P0 = %.1f bar through A = %.1f mm^2 (standard litres at 1 atm, 293 K):" % (a.burn, a.pref, a.area))
    for name, t in TORCHES.items():
        for OF in t["OF"]:
            try:
                s = torch_state(mech, t["fuel"], t["ox"], OF, a.pref * 1e5, a.tin)
            except Exception:
                continue
            md = a.pref * 1e5 * A_m2 / s["cstar"]          # kg/s
            mf, mo = md / (1 + OF), md * OF / (1 + OF)
            Lf = mf * 1e3 / MW[t["fuel"]] * MOLAR_VOL_L * a.burn
            Lo = mo * 1e3 / MW[t["ox"]] * MOLAR_VOL_L * a.burn
            print("   %-9s O/F=%.1f  mdot=%6.2f g/s | %s %6.1f g (%7.0f L) | O2 %6.1f g (%7.0f L)"
                  % (name, OF, md * 1e3, t["fuel"], mf * 1e3 * a.burn, Lf, mo * 1e3 * a.burn, Lo))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mechs", nargs="+", default=["gri30_highT.yaml", "ffcm1.yaml"])
    ap.add_argument("--ptorch", type=float, nargs="+", default=[5.0, 10.0, 15.0, 20.0], help="torch chamber pressures [bar abs]")
    ap.add_argument("--pref", type=float, default=10.0, help="torch pressure used for the ignition map and consumption [bar]")
    ap.add_argument("--pch", type=float, nargs="+", default=[1.0, 3.0, 5.0], help="chamber pressure when the torch fires [bar]")
    ap.add_argument("--tch", type=float, default=300.0, help="chamber gas temperature [K]")
    ap.add_argument("--ofch", type=float, default=3.0, help="chamber mass O/F")
    ap.add_argument("--tin", type=float, default=293.0, help="torch inlet gas temperature [K]")
    ap.add_argument("--area", type=float, default=15.3, help="torch exit/throat area [mm^2] (STEP bore opening = 15.3)")
    ap.add_argument("--tres", type=float, default=0.3, help="available ignition time [ms] (my rough residence-time estimate)")
    ap.add_argument("--tend", type=float, default=5e-3, help="reactor end time [s]")
    ap.add_argument("--burn", type=float, default=5.0, help="torch burn time [s]")
    ap.add_argument("--fref", type=float, default=0.20, help="torch mass fraction at which delays are compared")
    ap.add_argument("--mdotch", type=float, default=0.544, help="chamber gas flow at firing [kg/s] (my cold-flow estimate)")
    a = ap.parse_args()
    rows = []
    for m in a.mechs:
        rows += run_mech(m, a)
    keys = sorted({k for r in rows for k in r})
    with open("torch_design_screen.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    print("\nSaved torch_design_screen.csv")


if __name__ == "__main__":
    main()
