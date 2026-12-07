# fuel_torch_screen.py
# UNTESTED: written without being able to run Cantera. Expect to debug small API issues.
#
# Run from the Miniforge Prompt:
#   conda activate ct-env
#   cd C:\Users\akcho\SDT_Work
#   python fuel_torch_screen.py --fuels H2 --p0 10 --pch 3        (reproduction check vs your H2 numbers)
#   python fuel_torch_screen.py --p0 3 --pch 1,3 --ps 6           (H2 / CH4 / C3H8 comparison at 3 bar)
#
# MODEL (same logic as torch_design_screen.py as described in the handoff; I have not seen that script):
#  1. Torch gas = equilibrium products of fuel/O2 at P0 starting from Tin (HP equilibrium, gas phase only,
#     NO solid carbon, so fuel-rich propane will look better than a sooty real torch).
#  2. c* = sqrt(R*T0/gamma) * ((gamma+1)/2)^((gamma+1)/(2*(gamma-1)))  (gamma = cp/cv of the equilibrium
#     gas at the chamber state, used as a frozen approximation). mdot = P0*A/c*  (Cd = 1, ideal).
#  3. Torch gas is mixed instantly and adiabatically into chamber gas (premixed CH4/O2, O/F ofch, Tch, P_ch)
#     at torch mass fraction f: species mass fractions and enthalpy are mass-averaged, pressure fixed at P_ch.
#  4. Constant-pressure reactor. "Ignites" = temperature rises 400 K within --tign milliseconds.
#  5. f_min = smallest f on the grid that ignites. cond% = share of the chamber flow (--mdotch) that the
#     torch mdot can condition to f_min:  mdot*(1-f_min)/f_min / mdotch.
#  Choked flag: P0 > ((g+1)/2)^(g/(g-1)) * P_ch.
import argparse
import warnings

import numpy as np
import cantera as ct

warnings.filterwarnings("ignore")   # Cantera 3.2 clone DeprecationWarning

FUELS = {
    "H2":   ("H2",   [2, 3, 4, 5, 6, 8]),
    "CH4":  ("CH4",  [2, 2.5, 3, 3.5, 4, 5]),
    "C3H8": ("C3H8", [1.5, 2, 2.5, 3, 3.5, 4, 5]),   # stoichiometric O/F for propane = 3.63
}
RU = 8314.462


def torch_state(gas, fuel, of, p0, tin):
    gas.TPY = tin, p0, {fuel: 1.0 / (1.0 + of), "O2": of / (1.0 + of)}
    gas.equilibrate("HP")
    gam = gas.cp_mass / gas.cv_mass
    rsp = RU / gas.mean_molecular_weight
    cstar = np.sqrt(rsp * gas.T / gam) * ((gam + 1) / 2) ** ((gam + 1) / (2 * (gam - 1)))
    return dict(h=gas.enthalpy_mass, Y=gas.Y.copy(), T=gas.T, gam=gam, cstar=cstar,
                xco=gas.X[gas.species_index("CO")] if "CO" in gas.species_names else float("nan"))


def ign_delay(gas, tend, dT=400.0):
    r = ct.IdealGasConstPressureReactor(gas)
    net = ct.ReactorNet([r])
    T0 = r.thermo.T
    while net.time < tend:
        net.step()
        if r.thermo.T >= T0 + dT:
            return net.time
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mech", default="gri30_highT.yaml")
    ap.add_argument("--fuels", default="H2,CH4,C3H8")
    ap.add_argument("--p0", type=float, default=3.0, help="torch chamber P0, bar abs")
    ap.add_argument("--area", type=float, default=15.2, help="throat area, mm2")
    ap.add_argument("--tin", type=float, default=293.0, help="torch inlet gas T, K")
    ap.add_argument("--pch", default="1,3,5", help="engine chamber pressures, bar abs (comma list)")
    ap.add_argument("--tch", type=float, default=300.0, help="chamber gas T, K")
    ap.add_argument("--ofch", type=float, default=3.0, help="chamber CH4/O2 mass O/F")
    ap.add_argument("--mdotch", type=float, default=0.544, help="chamber flow, kg/s")
    ap.add_argument("--tign", type=float, default=0.3, help="allowed ignition time, ms (a guess)")
    ap.add_argument("--fref", type=float, default=0.20, help="f at which delay is reported")
    ap.add_argument("--ps", type=float, default=None,
                    help="max propane supply P, bar abs (checks choked-injector margin 1.9*P0)")
    a = ap.parse_args()

    p0 = a.p0 * 1e5
    area = a.area * 1e-6
    pchs = [float(x) for x in a.pch.split(",")]
    fgrid = np.round(np.arange(0.05, 0.5001, 0.025), 4)
    tg = ct.Solution(a.mech)
    cg = ct.Solution(a.mech)
    ych = {"CH4": 1.0 / (1.0 + a.ofch), "O2": a.ofch / (1.0 + a.ofch)}
    summary = []

    for fname in a.fuels.split(","):
        fuel, ofs = FUELS[fname]
        if fuel not in tg.species_names:
            print(f"{fname}: species {fuel} not in {a.mech} -> skipped")
            continue
        if a.ps is not None and fname == "C3H8" and a.ps < 1.9 * a.p0:
            print(f"WARNING C3H8: supply {a.ps} bar < 1.9*P0 -> injectors not choked; "
                  f"max P0 ~ {a.ps / 1.9:.2f} bar")
        print(f"\n=== {fname}  P0={a.p0} bar  A={a.area} mm2  Tin={a.tin} K ===")
        for pch in pchs:
            print(f"-- P_ch = {pch} bar  (ignition = +400 K within {a.tign} ms; fref={a.fref})")
            print(" O/F    T0[K] c*[m/s] mdot[g/s]   xCO   f_min  dly@fref[ms]  cond%  choked")
            rows = []
            for of in ofs:
                ts = torch_state(tg, fuel, of, p0, a.tin)
                mdot = p0 * area / ts["cstar"]
                g = ts["gam"]
                choked = p0 > ((g + 1) / 2) ** (g / (g - 1)) * pch * 1e5
                cg.TPY = a.tch, pch * 1e5, ych
                hc, yc = cg.enthalpy_mass, cg.Y.copy()
                fmin, dref = None, None
                for f in fgrid:
                    cg.HPY = f * ts["h"] + (1 - f) * hc, pch * 1e5, f * ts["Y"] + (1 - f) * yc
                    d = ign_delay(cg, a.tign * 1e-3)
                    if d is not None and fmin is None:
                        fmin = f
                    if abs(f - a.fref) < 1e-6:
                        dref = d
                cond = (mdot * (1 - fmin) / fmin / a.mdotch * 100) if fmin else float("nan")
                rows.append((of, fmin, dref))
                fm = fmin if fmin else float("nan")
                dr = dref * 1e3 if dref else float("nan")
                print(f" {of:4.2f} {ts['T']:7.0f} {ts['cstar']:7.0f} {mdot * 1e3:9.2f} "
                      f"{ts['xco']:6.3f} {fm:6.3f} {dr:11.3f} {cond:6.1f}   {choked}")
            key = lambda r: (r[1] if r[1] else 9.0, r[2] if r[2] else 9.0)
            top = sorted(rows, key=key)
            tie = len(top) > 1 and key(top[0]) == key(top[1])
            summary.append((fname, pch, top[0][0], top[0][1], tie))

    print("\n=== SUMMARY (best O/F = lowest f_min, then shortest delay at fref) ===")
    for fname, pch, of, fmin, tie in summary:
        note = "  (TIE with another O/F - not a real optimum)" if tie else ""
        print(f"{fname:5s} P_ch {pch:3.1f} bar: O/F {of}  f_min {fmin}{note}")


if __name__ == "__main__":
    main()
