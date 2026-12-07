"""
acetylene_torch_screen.py -- screen the best mass O/F for an acetylene/oxygen (C2H2/O2) torch, with the
GH2/GO2 O/F = 4 torch run through the same calculation as the benchmark.

Run in the ct-env prompt in the folder with gri30_highT.yaml / ffcm1.yaml:
    python acetylene_torch_screen.py
    python acetylene_torch_screen.py --ptorch 1.5 2 3 --pref 2 --pch 1 3 --area 15.2

STATUS: NOT RUN against Cantera by the author (none in the authoring sandbox). Plumbing tested with a stand-in
gas only. If a mechanism lacks C2H2 the script says so and skips it.

MODEL (same as torch_design_screen.py)
 1. Torch state: fuel + O2 gas at T_IN burn at constant H and P0 to chemical equilibrium -> T_ad, molar mass M, gamma,
    c* = sqrt((Ru/M) T0)/Gamma(gamma). Choked flow mdot = P0*A/c*. Thermal power = mdot*(h(T_ad)-h(300 K)), frozen composition.
 2. Choking limit: the throat stays choked only while P0/P_ch > ((gamma+1)/2)^(gamma/(gamma-1)) (~1.8); the script prints
    the highest chamber pressure that still chokes the torch.
 3. Ignition potential: torch gas (stagnation state) mixes instantly and adiabatically with chamber gas (CH4/O2 O/F=3, 300 K by
    default) at torch mass fraction f (frozen mixing). A constant-pressure reactor with finite-rate chemistry gives the time for
    a 400 K rise. f_min = smallest f igniting within TRES ms. tau@fref = the delay at f = FREF.
 4. 'Best O/F' = lowest f_min (ties broken by shortest tau@fref) at each chamber pressure, plus the most ROBUST O/F
    (lowest worst-case f_min over all chamber pressures tested).

LIMITS (all unverified unless stated): chamber gas is a premixed gas stand-in for a cryogenic spray; mixing is instant and perfect;
equilibrium composition has NO solid carbon, so rich acetylene flames (O/F below ~2, phi above ~1.5; memory) would soot heavily;
GRI-Mech 3.0 is documented only to ~10 atm.

PRACTICAL ACETYLENE LIMITS (from memory -- CHECK WITH YOUR SUPPLIER / CGA / SAFETY OFFICE BEFORE RELYING ON THEM):
 * free acetylene gas decomposes explosively at elevated pressure; the usual cylinder-regulator limit is ~15 psig (~2 bar absolute);
 * cylinders hold it dissolved in acetone: high draw rates pull acetone and cool the cylinder (a draw limit applies);
 * very wide flammability limits, flashback and detonation tendencies: flame/flashback arrestors and check valves are standard.
 These limits cap the usable torch pressure (and so the highest chamber pressure the torch can fire into) -- see the printout.
"""
import argparse, csv, math
import numpy as np
import cantera as ct

RU = ct.gas_constant
OF_ST_C2H2 = 2.5 * 31.998 / 26.038          # stoichiometric mass O/F of C2H2 + 2.5 O2 (= 3.07)
OF_LIST = [1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0, 3.25, 3.5, 4.0]
F_GRID = [0.02, 0.05, 0.075, 0.10, 0.125, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]
MW = {"C2H2": 26.038, "H2": 2.016, "O2": 31.998}
MOLAR_VOL_L = 8314.462 * 293.15 / 101325.0   # L/mol at 1 atm, 293.15 K


def Gamma(g):
    return math.sqrt(g) * (2.0 / (g + 1.0)) ** ((g + 1.0) / (2.0 * (g - 1.0)))


def torch_state(mech, fuel, OF, P0, Tin):
    g = ct.Solution(mech)
    g.TPY = Tin, P0, {fuel: 1.0, "O2": float(OF)}
    g.equilibrate("HP")
    M = g.mean_molecular_weight
    gam = g.cp_mass / g.cv_mass
    g2 = ct.Solution(mech)
    g2.TPY = 300.0, P0, g.Y
    return dict(T=g.T, M=M, gam=gam, cstar=math.sqrt(RU / M * g.T) / Gamma(gam),
                Y=np.array(g.Y), h=g.enthalpy_mass, dh=g.enthalpy_mass - g2.enthalpy_mass)


def ignition_time(mech, h, P, Y, t_end, dT=400.0):
    g = ct.Solution(mech)
    g.HPY = h, P, Y
    T0 = g.T
    try:
        r = ct.IdealGasConstPressureReactor(g, clone=False)     # Cantera >= 3.2
    except TypeError:
        r = ct.IdealGasConstPressureReactor(g)
    net = ct.ReactorNet([r])
    n = 0
    while net.time < t_end and n < 200000:
        net.step(); n += 1
        if r.T >= T0 + dT:
            return net.time, T0
    return None, T0


def ignition_row(mech, fuel, OF, a, name):
    """returns {Pch: (fmin, tau_ref, T_mix_at_fmin, cond%)} and the torch state"""
    s = torch_state(mech, fuel, OF, a.pref * 1e5, a.tin)
    md = a.pref * 1e5 * a.area * 1e-6 / s["cstar"]
    res = {}
    flist = sorted(set(F_GRID + [a.fref]))
    for Pch in a.pch:
        gc = ct.Solution(mech)
        gc.TPY = a.tch, Pch * 1e5, {"CH4": 1.0, "O2": a.ofch}
        Yc, hc = np.array(gc.Y), gc.enthalpy_mass
        fmin = tauref = Tm = None
        for f in flist:
            tau, T0 = ignition_time(mech, f * s["h"] + (1 - f) * hc, Pch * 1e5, f * s["Y"] + (1 - f) * Yc, a.tend)
            if abs(f - a.fref) < 1e-9:
                tauref = tau
            if fmin is None and tau is not None and tau <= a.tres * 1e-3:
                fmin, Tm = f, T0
        cond = md * (1 - fmin) / fmin / a.mdotch * 100.0 if fmin else None
        res[Pch] = (fmin, tauref, Tm, cond)
    return res, s, md


def run_mech(mech, a, rows):
    try:
        ct.Solution(mech).species_index("C2H2")
    except Exception:
        print("\n=== %s: no C2H2 in this mechanism -> skipped ===" % mech)
        return
    print("\n" + "=" * 112)
    print("MECHANISM:", mech, "   (stoichiometric C2H2/O2 O/F = %.2f)" % OF_ST_C2H2)
    A = a.area * 1e-6

    print("\n[1] ACETYLENE TORCH STATE  (throat %.1f mm^2, inlet gas %.0f K). 'Pch_max' = highest chamber pressure that still chokes the torch" % (a.area, a.tin))
    print("   P0[bar]  O/F   phi  | T_ad[K]   M     gamma  c*[m/s] | mdot[g/s]  P_th[kW]  C2H2[g/s]  O2[g/s] | Pch_max[bar]")
    for P0b in a.ptorch:
        for OF in OF_LIST:
            try:
                s = torch_state(mech, "C2H2", OF, P0b * 1e5, a.tin)
            except Exception as e:
                print("   %6.2f %5.2f FAILED (%r)" % (P0b, OF, e)); continue
            md = P0b * 1e5 * A / s["cstar"]
            pcrit = ((s["gam"] + 1) / 2) ** (s["gam"] / (s["gam"] - 1))
            print("   %6.2f %5.2f %5.2f | %7.0f %6.2f %6.3f %7.0f | %8.2f  %8.1f  %8.2f  %7.2f | %8.2f"
                  % (P0b, OF, OF_ST_C2H2 / OF, s["T"], s["M"], s["gam"], s["cstar"], md * 1e3, md * s["dh"] / 1e3,
                     md * 1e3 / (1 + OF), md * 1e3 * OF / (1 + OF), P0b / pcrit))
    ref = torch_state(mech, "H2", 4.0, a.pref * 1e5, a.tin)
    print("   reference GH2/GO2 O/F=4 at P0 = %.1f bar: T_ad %.0f K, c* %.0f m/s, mdot %.2f g/s"
          % (a.pref, ref["T"], ref["cstar"], a.pref * 1e5 * A / ref["cstar"] * 1e3))

    print("\n[2] IGNITION MAP at torch pressure P0 = %.1f bar. Chamber gas CH4/O2 O/F=%.1f, %.0f K, premixed. Entries per chamber pressure:" % (a.pref, a.ofch, a.tch))
    print("    f_min (ignites within %.2f ms) | tau at f=%.2f [ms] | %% of %.3f kg/s chamber flow the torch can condition to f_min" % (a.tres, a.fref, a.mdotch))
    print("   %-22s %5s | %7s | " % ("torch", "O/F", "T_ad[K]") + " | ".join("P_ch=%.1f bar        " % p for p in a.pch))
    table = {}
    cases = [("C2H2/O2", "C2H2", OF) for OF in OF_LIST] + [("H2/O2 (benchmark)", "H2", 4.0)]
    for name, fuel, OF in cases:
        try:
            res, s, md = ignition_row(mech, fuel, OF, a, name)
        except Exception as e:
            print("   %-22s %5.2f FAILED (%r)" % (name, OF, e)); continue
        table[(name, OF)] = res
        cells = []
        for Pch in a.pch:
            fmin, tr, Tm, cond = res[Pch]
            cells.append("%-5s | %-7s | %-6s" % (("%.3f" % fmin) if fmin else ">0.5", ("%.3f" % (tr * 1e3)) if tr else "none", ("%.1f%%" % cond) if cond else "-"))
            rows.append(dict(mech=mech, torch=name, OF=OF, P0_bar=a.pref, P_ch_bar=Pch, f_min=fmin, tau_ref_ms=(tr * 1e3 if tr else float("nan")), T_mix_at_fmin=Tm, cond_pct=cond))
        print("   %-22s %5.2f | %7.0f | " % (name, OF, s["T"]) + " | ".join(cells))

    print("\n[3] BEST ACETYLENE O/F")
    big = 9.0
    for Pch in a.pch:
        sc = []
        for (name, OF), res in table.items():
            if name != "C2H2/O2": continue
            fmin, tr, Tm, cond = res[Pch]
            sc.append(((fmin if fmin else big, tr if tr else 1e9), OF, fmin, tr))
        if sc:
            b = min(sc)
            print("   P_ch = %.1f bar: O/F = %.2f  (f_min %s, tau@f=%.2f %s ms)" % (Pch, b[1], ("%.3f" % b[2]) if b[2] else ">0.5", a.fref, ("%.3f" % (b[3] * 1e3)) if b[3] else "none"))
    rob = []
    for (name, OF), res in table.items():
        if name != "C2H2/O2": continue
        worst = max((res[p][0] if res[p][0] else big) for p in a.pch)
        tsum = sum((res[p][1] if res[p][1] else 1e-2) for p in a.pch)
        rob.append(((worst, tsum), OF, worst))
    if rob:
        b = min(rob)
        print("   MOST ROBUST over P_ch = %s bar: O/F = %.2f (worst-case f_min %s)" % (a.pch, b[1], ("%.3f" % b[2]) if b[2] < big else ">0.5"))
        near = [OF for k, OF, w in rob if w <= b[2] + 0.025]
        print("   O/F window within 0.025 of the best worst-case f_min: %s" % near)
    bm = table.get(("H2/O2 (benchmark)", 4.0))
    if bm:
        print("   H2/O2 O/F=4 benchmark: " + "; ".join("P_ch=%.1f: f_min %s, tau@%.2f %s ms" % (p, ("%.3f" % bm[p][0]) if bm[p][0] else ">0.5", a.fref, ("%.3f" % (bm[p][1] * 1e3)) if bm[p][1] else "none") for p in a.pch))

    print("\n[4] PROPELLANT USE per %.2f s shot at P0 = %.1f bar (standard litres at 1 atm, 293 K)" % (a.burn, a.pref))
    for OF in OF_LIST:
        try:
            s = torch_state(mech, "C2H2", OF, a.pref * 1e5, a.tin)
        except Exception:
            continue
        md = a.pref * 1e5 * A / s["cstar"]
        mf, mo = md / (1 + OF), md * OF / (1 + OF)
        print("   O/F %.2f: mdot %.2f g/s | C2H2 %.2f g (%.1f L) | O2 %.2f g (%.1f L)" % (OF, md * 1e3, mf * 1e3 * a.burn, mf * 1e3 * a.burn / MW["C2H2"] * MOLAR_VOL_L, mo * 1e3 * a.burn, mo * 1e3 * a.burn / MW["O2"] * MOLAR_VOL_L))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mechs", nargs="+", default=["gri30_highT.yaml", "ffcm1.yaml"])
    ap.add_argument("--ptorch", type=float, nargs="+", default=[1.5, 2.0, 3.0, 5.0, 10.0], help="torch chamber pressures [bar abs] for table [1]")
    ap.add_argument("--pref", type=float, default=2.0, help="torch pressure for the ignition map [bar abs]. 2 bar ~ the usual acetylene limit (memory); use 10 to compare with H2 at 10 bar")
    ap.add_argument("--pch", type=float, nargs="+", default=[1.0, 3.0], help="chamber pressures when the torch fires [bar]")
    ap.add_argument("--tch", type=float, default=300.0)
    ap.add_argument("--ofch", type=float, default=3.0)
    ap.add_argument("--tin", type=float, default=293.0)
    ap.add_argument("--area", type=float, default=15.2, help="throat area [mm^2]")
    ap.add_argument("--tres", type=float, default=0.3, help="ignition time allowed [ms] (my rough estimate)")
    ap.add_argument("--tend", type=float, default=5e-3)
    ap.add_argument("--fref", type=float, default=0.10)
    ap.add_argument("--mdotch", type=float, default=0.544)
    ap.add_argument("--burn", type=float, default=0.25)
    a = ap.parse_args()
    rows = []
    for m in a.mechs:
        run_mech(m, a, rows)
    if rows:
        with open("acetylene_torch_screen.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
        print("\nSaved acetylene_torch_screen.csv")
    print("\nREMINDER: acetylene's supply-pressure and decomposition limits (see top of file, from memory) may cap the torch pressure far below "
          "the 10 bar H2 baseline; if so, check the 'Pch_max' column: the torch stops choking above that chamber pressure.")


if __name__ == "__main__":
    main()
