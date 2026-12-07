"""
predet_fuel_compare.py -- compare predetonator fuels (H2, C2H2, C2H4, C3H8, each with O2) on
detonation cell size -> calibrated A -> tube diameter -> does it fit the engine port?

Put in the SAME folder as znd_cellsize.py (it imports analyse()). Run in the ct-env prompt:
    python predet_fuel_compare.py
    python predet_fuel_compare.py --P 1 2 3 5 8 --T 293 --bore 4.6 --wall 0.5 --gap 5

STATUS: NOT RUN (no Cantera/SDT in the authoring environment). Syntax-level care only. Check every number.
SAFETY: premixed fuel + O2 in lines and tubes is an explosive mixture. Any such test needs your
institution's hazard review and supervised procedures. Acetylene: feed limit 15 psig (2.05 bar abs).

STEPS (same as the earlier scripts, extended to four fuels)
 1. CELL SIZE inputs: ZND induction length Delta_i for the STOICHIOMETRIC fuel/O2 mixture (SDT: CJ speed,
    1.005*U_CJ, zndsolve via znd_cellsize.analyse). Stoichiometric, because the measured data are stoichiometric.
 2. CALIBRATE A in lambda = A * Delta_i:
      * H2: uses the A(P) table from the earlier H2/O2 calibration (Caltech data, pooled fit, scatter x1.19).
        It was made with Burke2012 (assumed; the handoff does not say) -> H2 runs with Burke2012 by default.
      * C2H2, C2H4, C3H8: needs MEASURED stoichiometric cell widths, 293 K, from the Caltech Detonation
        Database. I do NOT have them and will not invent numbers. Put them in a CSV file next to this script:
            cell_data_C2H2.csv   cell_data_C2H4.csv   cell_data_C3H8.csv
        columns:  P_kPa,lambda_mm   (header and #comment lines are ignored; at least 5 points)
        The script fits a log-log line (points with P >= --fitmin kPa), computes A(P)=lambda_fit/Delta_i at
        the data pressures, and LOCKS A at the nearest edge of the data range outside it (flagged EXTRAP).
      * No data file -> UNCALIBRATED: A bracket 10-30-100 (same as znd_cellsize.py). Results are then only
        an order-of-magnitude screen and the fit verdict is usually UNCERTAIN.
 3. TUBE SIZE: D_min = DIFF * lambda, DIFF = 13 (diffraction into open space, Mitrofanov-Soloukhin /
    Pintgen & Shepherd; quoted literature value) or --diff 10 for a flat-channel-like exit. Band from the
    calibration scatter. Optional run-up length L = LFAC * D (LFAC default 20 is FROM MEMORY, NOT VERIFIED).
 4. FIT CHECK: allowed inner diameter D_allow = min(bore - 2*wall, gap). Verdict per state:
      FITS       even the conservative (high-lambda) end of the band is <= D_allow
      NO         even the optimistic end is > D_allow  (would need a converging/bigger-bore section)
      UNCERTAIN  band straddles D_allow
    Also prints the estimated pressure at which each fuel first fits (log-log interpolation, flagged).

LIMITS: gas-phase premixed ZND; GRI-Mech 3.0 is documented only to ~10 atm (use P <= ~10 bar);
 A for each fuel is only as good as its data and its pressure range; cell size from Delta_i is a screening
 model (+-factor ~1.2-2, more when extrapolated); soot-foil cell widths are irregular for C2H4/C3H8.
 Engine numbers default to the handoff values (bore 4.6 mm, gap 5 mm); wall 0.5 mm is MY ASSUMPTION.
"""
import argparse, csv, io, contextlib, math, os
import multiprocessing as mp
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from znd_cellsize import analyse

T_CAL = 293.0
A_BRACKET = (10.0, 30.0, 100.0)

# H2/O2 locked-A table from the earlier calibration (P kPa -> A) and its scatter factor.
H2_P = np.array([25, 40, 60, 80, 101.3, 150, 200, 300, 500, 800, 1230], float)
H2_A = np.array([27.2, 29.5, 31.1, 32.2, 32.8, 33.3, 33.3, 32.2, 28.8, 23.5, 18.2], float)
H2_SCATTER = 1.19

FUELS = {
    "H2":   dict(q="H2:2, O2:1",   mech="Burke2012.yaml",   pfeed=None, pnote=""),
    "C2H2": dict(q="C2H2:2, O2:5", mech="gri30_highT.yaml", pfeed=2.05,
                 pnote="acetylene feed limit 15 psig = 2.05 bar abs (OSHA 29 CFR 1910.253)"),
    "C2H4": dict(q="C2H4:1, O2:3", mech="gri30_highT.yaml", pfeed=None, pnote=""),
    "C3H8": dict(q="C3H8:1, O2:5", mech="gri30_highT.yaml", pfeed=8.0,
                 pnote="propane vapor pressure ~8 bar at 293 K (from memory, verify)"),
}

_cache = {}


def quiet(case):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        return analyse(case)


ZND_TIMEOUT = 120.0     # seconds per ZND state; set from --timeout


def _worker(case, q):
    """Runs in a child process so a hung/slow ZND integration can be killed."""
    try:
        r = quiet(case)
        q.put(dict(di=r["d_i"] * 1e3, U=r["U_cj"], Tvn=r["T_vn"], chi=r["chi"]))
    except Exception as e:
        q.put("ERR %r" % (e,))


def delta_i(fuel, mech, P_kPa, T):
    key = (fuel, mech, round(P_kPa, 3), round(T, 2))
    if key in _cache:
        return _cache[key]
    case = dict(name="%s %.0fkPa %.0fK" % (fuel, P_kPa, T), mech=mech, q=FUELS[fuel]["q"], P1=P_kPa * 1e3, T1=T)
    print("   [running ZND: %s %.0f kPa %.0f K, timeout %.0f s ...]" % (fuel, P_kPa, T, ZND_TIMEOUT), flush=True)
    q = mp.Queue()
    p = mp.Process(target=_worker, args=(case, q))
    p.start()
    p.join(ZND_TIMEOUT)
    val = None
    if p.is_alive():
        p.terminate(); p.join()
        print("   ZND TIMED OUT (%.0f s): %s %.0f kPa %.0f K -> skipped" % (ZND_TIMEOUT, fuel, P_kPa, T), flush=True)
    else:
        try:
            res = q.get(timeout=5)
            if isinstance(res, dict):
                val = res
            else:
                print("   ZND FAILED %s %.0f kPa %.0f K: %s" % (fuel, P_kPa, T, res), flush=True)
        except Exception:
            print("   ZND returned nothing (child crashed) %s %.0f kPa" % (fuel, P_kPa), flush=True)
    _cache[key] = val
    return val


def load_data(fuel):
    fn = "cell_data_%s.csv" % fuel
    if not os.path.exists(fn):
        return None
    rows = []
    for line in open(fn):
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.replace(";", ",").split(",")
        try:
            rows.append((float(parts[0]), float(parts[1])))
        except (ValueError, IndexError):
            continue                     # header line
    return rows if len(rows) >= 5 else None


def build_calib(fuel, mech, fitmin):
    if fuel == "H2":
        return dict(kind="table")
    data = load_data(fuel)
    if data is None:
        return dict(kind="none")
    d = np.array([p for p in data if p[0] >= fitmin])
    if len(d) < 4:
        print("  %s: only %d points with P >= %.0f kPa -> UNCALIBRATED" % (fuel, len(d), fitmin))
        return dict(kind="none")
    c = np.polyfit(np.log(d[:, 0]), np.log(d[:, 1]), 1)
    s = float((np.log(d[:, 1]) - np.polyval(c, np.log(d[:, 0]))).std())
    cal = dict(kind="data", c=c, s=s, pmin=float(d[:, 0].min()), pmax=float(d[:, 0].max()), n=len(d))
    print("  %s data fit: lambda = %.3f mm*(P/100 kPa)^%.3f, n=%d, P %.0f-%.0f kPa, scatter x%.2f"
          % (fuel, math.exp(np.polyval(c, math.log(100.0))), c[0], len(d), cal["pmin"], cal["pmax"], math.exp(s)))
    print("  %s A(P) over the data range (mech %s, 293 K):" % (fuel, mech))
    Ps, As = [], []
    for Pk in np.geomspace(cal["pmin"], cal["pmax"], 6):
        r = delta_i(fuel, mech, Pk, T_CAL)
        if r is None:
            continue
        lam = math.exp(np.polyval(c, math.log(Pk)))
        Ps.append(Pk); As.append(lam / r["di"])
        print("     P=%7.1f kPa | lambda_fit=%7.3f mm | Delta_i=%9.5f mm | A=%6.1f" % (Pk, lam, r["di"], lam / r["di"]))
    if len(Ps) >= 3:
        print("     dlnA/dlnP = %+.2f" % np.polyfit(np.log(Ps), np.log(As), 1)[0])
    return cal


def A_for(fuel, cal, mech, P_kPa):
    """-> (A, scatter factor, status) or (None, None, 'UNCALIBRATED')."""
    if cal["kind"] == "table":
        A = float(np.exp(np.interp(math.log(P_kPa), np.log(H2_P), np.log(H2_A))))
        st = "ok" if H2_P[0] <= P_kPa <= H2_P[-1] else "EXTRAP"
        return A, H2_SCATTER, st
    if cal["kind"] == "data":
        pe = min(max(P_kPa, cal["pmin"]), cal["pmax"])
        r = delta_i(fuel, mech, pe, T_CAL)
        if r is None:
            return None, None, "UNCALIBRATED"
        lam = math.exp(np.polyval(cal["c"], math.log(pe)))
        return lam / r["di"], math.exp(cal["s"]), ("ok" if abs(pe - P_kPa) < 1e-9 else "EXTRAP")
    return None, None, "UNCALIBRATED"


def p_needed(Ps, lams, Dallow, diff):
    pts = [(p, diff * l) for p, l in zip(Ps, lams) if l is not None]
    if not pts:
        return None
    if pts[0][1] <= Dallow:
        return pts[0][0], "fits at lowest tested P"
    for i in range(1, len(pts)):
        if pts[i][1] <= Dallow:
            (p0, d0), (p1, d1) = pts[i - 1], pts[i]
            t = (math.log(Dallow) - math.log(d0)) / (math.log(d1) - math.log(d0))
            return math.exp(math.log(p0) + t * (math.log(p1) - math.log(p0))), "interpolated"
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fuels", nargs="+", default=["H2", "C2H2", "C2H4", "C3H8"])
    ap.add_argument("--P", type=float, nargs="+", default=[1.0, 2.0, 3.0, 5.0, 8.0], help="predetonator fill P [bar abs]")
    ap.add_argument("--T", type=float, default=293.0, help="fill gas T [K]")
    ap.add_argument("--mech", default="gri30_highT.yaml", help="mechanism for C2H2, C2H4, C3H8")
    ap.add_argument("--mech-h2", default="Burke2012.yaml", help="mechanism for H2 (A table assumed made with Burke2012)")
    ap.add_argument("--fitmin", type=float, default=60.0, help="min P of measured data used in the fit [kPa]")
    ap.add_argument("--diff", type=float, default=13.0, help="D_min / lambda (13 = open space, 10 = flat channel)")
    ap.add_argument("--lfac", type=float, default=20.0, help="run-up length / D (FROM MEMORY, unverified)")
    ap.add_argument("--bore", type=float, default=4.6, help="engine port bore [mm] (STEP)")
    ap.add_argument("--wall", type=float, default=0.5, help="tube wall thickness inside the bore [mm] (ASSUMED)")
    ap.add_argument("--gap", type=float, default=5.0, help="annulus gap [mm]")
    ap.add_argument("--timeout", type=float, default=120.0, help="max seconds per ZND state before it is skipped")
    a = ap.parse_args()
    global ZND_TIMEOUT
    ZND_TIMEOUT = a.timeout

    Dfit = a.bore - 2 * a.wall
    Dallow = min(Dfit, a.gap)
    print("Engine: bore %.2f mm, wall %.2f mm -> max inner D %.2f mm; gap %.2f mm -> D_allow = %.2f mm"
          % (a.bore, a.wall, Dfit, a.gap, Dallow))
    print("Tube criterion: D_min = %.0f * lambda ; fill T = %.0f K" % (a.diff, a.T))
    results, summary = {}, []
    for fuel in a.fuels:
        f = FUELS[fuel]
        mech = a.mech_h2 if fuel == "H2" else a.mech
        print("\n" + "=" * 118)
        print("%s + O2 (stoichiometric)  mech=%s" % (fuel, mech))
        cal = build_calib(fuel, mech, a.fitmin)
        if cal["kind"] == "none":
            print("  *** NO CALIBRATION DATA for %s (cell_data_%s.csv missing): using UNCALIBRATED A bracket %s ***"
                  % (fuel, fuel, A_BRACKET))
        print("\n   P[bar] | U_CJ[m/s] | Delta_i[mm] |   A (status)    | lambda lo/mid/hi [mm] | D_min lo..hi [mm] | verdict   | notes")
        Ps, lam_lo, lam_mid, lam_hi = [], [], [], []
        for Pb in a.P:
            r = delta_i(fuel, mech, Pb * 100.0, a.T)
            Ps.append(Pb)
            if r is None:
                lam_lo.append(None); lam_mid.append(None); lam_hi.append(None)
                print("   %5.1f | ZND failed" % Pb)
                continue
            di = r["di"]
            A, sf, st = A_for(fuel, cal, mech, Pb * 100.0)
            if A is None:
                lo, mid, hi = A_BRACKET[0] * di, A_BRACKET[1] * di, A_BRACKET[2] * di
                atxt = "10/30/100 (UNCAL)"
            else:
                lo, mid, hi = A * di / sf, A * di, A * di * sf
                atxt = "%5.1f (%s)" % (A, st)
            dlo, dhi = a.diff * lo, a.diff * hi
            verdict = "FITS" if dhi <= Dallow else ("NO" if dlo > Dallow else "UNCERTAIN")
            notes = []
            if f["pfeed"] and Pb > f["pfeed"]:
                notes.append("P above feed limit: " + f["pnote"])
            if Pb > 10:
                notes.append("GRI >10 atm")
            lam_lo.append(lo); lam_mid.append(mid); lam_hi.append(hi)
            print("   %5.1f | %9.0f | %11.5f | %-17s | %6.3f/%6.3f/%6.3f | %6.2f .. %6.2f | %-9s | %s"
                  % (Pb, r["U"], di, atxt, lo, mid, hi, dlo, dhi, verdict, "; ".join(notes)))
            results.setdefault(fuel, []).append(dict(fuel=fuel, P_bar=Pb, U_CJ=r["U"], Delta_i_mm=di,
                                                     lam_lo=lo, lam_mid=mid, lam_hi=hi, Dmin_lo=dlo, Dmin_hi=dhi,
                                                     Dmin_mid=a.diff * mid, verdict=verdict,
                                                     L_run_mm=a.lfac * a.diff * mid))
        pn_hi = p_needed(Ps, lam_hi, Dallow, a.diff)
        pn_mid = p_needed(Ps, lam_mid, Dallow, a.diff)
        txt = lambda x: "not within tested P range" if x is None else "%.1f bar (%s)" % x
        print("   Estimated P at which D_min <= D_allow (%.2f mm): conservative end %s ; mid %s" % (Dallow, txt(pn_hi), txt(pn_mid)))
        if f["pfeed"]:
            print("   Constraint:", f["pnote"])
        summary.append((fuel, cal["kind"], txt(pn_hi), txt(pn_mid), f["pnote"]))
        if results.get(fuel):
            mm = results[fuel][len(results[fuel]) // 2]
            print("   (run-up length guide at P=%.1f bar, mid band: L = %.0f*D = %.0f mm  <-- LFAC from memory, unverified)"
                  % (mm["P_bar"], a.lfac, mm["L_run_mm"]))

    print("\n" + "=" * 118)
    print("SUMMARY (D_allow = %.2f mm; calibration kind: table=H2 earlier fit, data=your CSV, none=UNCALIBRATED)" % Dallow)
    for fuel, kind, hi, mid, pn in summary:
        print("  %-5s calib=%-5s | fits at P>= %s (conservative) / %s (mid) %s" % (fuel, kind, hi, mid, ("| " + pn) if pn else ""))

    rows = [r for v in results.values() for r in v]
    if rows:
        with open("predet_fuel_compare.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for fuel, v in results.items():
            P = [r["P_bar"] for r in v]
            ax.loglog(P, [r["Dmin_mid"] for r in v], "o-", label=fuel)
            ax.fill_between(P, [r["Dmin_lo"] for r in v], [r["Dmin_hi"] for r in v], alpha=0.15)
        ax.axhline(Dallow, c="k", ls="--", label="D_allow %.2f mm" % Dallow)
        ax.set_xlabel("fill pressure [bar abs]"); ax.set_ylabel("D_min = %.0f*lambda [mm]" % a.diff)
        ax.grid(True, which="both"); ax.legend(fontsize=8)
        fig.tight_layout(); fig.savefig("predet_fuel_compare.png", dpi=130)
        print("\nSaved predet_fuel_compare.csv and predet_fuel_compare.png")


if __name__ == "__main__":
    main()
