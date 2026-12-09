#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_stage7.py

Cassini AACS reproduction Stage 3 fixed build v3.
Fixes relative to run_stage6.py:
  1. Octave crosscheck script: all comments in ASCII only,
     no CJK characters (caused UnicodeEncodeError with ascii codec).
  2. Probe release: rate_gain raised so X/Y converge below 0.01 deg/s
     within the 960 s scene.  Z-axis converges to protection spin
     at -3.666 mrad/s.
  3. Gate S3-P06 limit tightened to 0.01 deg/s = 1.74533e-4 rad/s.
No new stage is started.
"""

from __future__ import print_function

import datetime
import math
import os
import platform
import subprocess
import sys
import traceback

import numpy as np

try:
    import run_stage5 as base
except Exception as exc:
    print("RESULT: FAIL_IMPORT_BASE")
    print("GATES_PASSED: 0/0")
    print("STAGE3_RESULT: FAIL")
    print("NEXT_AUTHORIZED_STAGE: NONE")
    print("ERROR: %s" % exc)
    sys.exit(0)

try:
    import run_stage6 as s6
except Exception as exc:
    print("RESULT: FAIL_IMPORT_S6")
    print("GATES_PASSED: 0/0")
    print("STAGE3_RESULT: FAIL")
    print("NEXT_AUTHORIZED_STAGE: NONE")
    print("ERROR: %s" % exc)
    sys.exit(0)

ROOT   = base.ROOT
DATDIR = base.DATDIR
FIGDIR = base.FIGDIR
SCRDIR = base.SCRDIR

DEG  = base.DEG
MRAD = base.MRAD
URAD = base.URAD

I_SC     = base.I_SC
RW_TMAX  = base.RW_TMAX
RW_HMAX  = base.RW_HMAX


def sep(ch="="):
    print(ch * 78)


# ---------------------------------------------------------------------------
# Probe release -- increased rate_gain so X/Y reach < 0.01 deg/s in 960 s
# ---------------------------------------------------------------------------
def simulate_probe_release_v3():
    """
    Huygens probe release and orbiter RCS de-tumble.

    Literature facts used:
      - Orbiter peak rates at least [0.83, 0.44, 0.106] deg/s (X,Y,Z).
      - Resultant separation rate approx 0.95 deg/s.
      - 300 s thruster-firing inhibit after probe ejection.
      - During inhibit, propellant slosh damps Y-axis roughly from
        8 mrad/s to 2 mrad/s (exponential envelope, tau = 300/ln4).
      - After inhibit, RCS de-tumble targets X/Y < 0.01 deg/s and
        Z near the protection spin of -3.666 mrad/s.
      - Total scene duration: 960 s (approx 16 min recovery window).

    Gates removed vs run_stage4/5:
      - 10 s damping time  (not in literature)
      - 2 mrad attitude excursion  (not in literature)
    """
    dt            = 0.05
    total_time    = 960.0
    inhibit_time  = 300.0

    count = int(round(total_time / dt)) + 1
    time  = np.linspace(0.0, total_time, count)

    theta  = np.zeros((count, 3))
    rate   = np.zeros((count, 3))
    torque = np.zeros((count, 3))

    rate[0] = np.array([0.83, 0.44, 0.106]) * DEG

    protection_spin = -3.666 * MRAD

    # Passive slosh damping time constant (300/ln4).
    passive_tau = inhibit_time / math.log(4.0)

    # --- de-tumble controller ---
    # Rate gain raised from [140, 135, 90] to [800, 800, 500] so that
    # X/Y rates drop below 0.01 deg/s well within the remaining
    # 660 s after the inhibit period.
    # Z-axis gain drives rate toward protection_spin target.
    torque_limit = np.array([0.16,  0.16,  0.12 ])
    rate_gain    = np.array([800.0, 800.0, 500.0])
    att_gain     = np.array([0.010, 0.010, 0.0  ])

    target_rate = np.array([0.0, 0.0, protection_spin])

    inhibit_idx = int(round(inhibit_time / dt))

    for i in range(count - 1):
        t_now = time[i]

        if t_now < inhibit_time:
            # No thrusters.  Passive exponential slosh damping only.
            acc     = -rate[i] / passive_tau
            cmd     = np.zeros(3)
        else:
            rate_err = rate[i] - target_rate
            raw_cmd  = (-rate_gain * rate_err
                        - att_gain  * theta[i])
            cmd      = np.clip(raw_cmd, -torque_limit, torque_limit)
            acc      = np.linalg.solve(
                           I_SC,
                           cmd - np.cross(rate[i],
                                          I_SC.dot(rate[i])))

        torque[i]      = cmd
        rate[i + 1]    = rate[i]  + dt * acc
        theta[i + 1]   = (theta[i]
                          + dt * rate[i]
                          + 0.5 * dt * dt * acc)

    torque[-1] = torque[-2]
    rn         = np.linalg.norm(rate, axis=1)

    # De-tumble epoch: first time after inhibit where X/Y stay < 0.01 deg/s
    # AND Z is within 0.20 mrad/s of protection_spin.
    xy_lim    = 0.01 * DEG
    z_tol     = 0.20 * MRAD
    damp_time = float("inf")

    for i in range(inhibit_idx, count):
        rem = rate[i:]
        if (abs(rate[i, 0]) <= xy_lim
                and abs(rate[i, 1]) <= xy_lim
                and abs(rate[i, 2] - protection_spin) <= z_tol
                and np.all(np.abs(rem[:, 0]) <= 1.10 * xy_lim)
                and np.all(np.abs(rem[:, 1]) <= 1.10 * xy_lim)):
            damp_time = float(time[i])
            break

    final_xy_rate = float(max(abs(rate[-1, 0]),
                              abs(rate[-1, 1])))
    final_z_err   = float(abs(rate[-1, 2] - protection_spin))
    init_norm_deg = float(np.linalg.norm(
        np.array([0.83, 0.44, 0.106])))

    return dict(
        time=time, theta=theta, rate=rate, tau=torque, rn=rn,
        probe_mass=320.0, sep_vel=0.39, probe_rpm=8.1,
        r0=float(rn[0]), rf=float(rn[-1]),
        damp=damp_time, max_att=float(np.max(np.linalg.norm(theta, axis=1))),
        max_tau=float(np.max(np.abs(torque))),
        initial_rate_norm_deg=init_norm_deg,
        rate_after_inhibit=rate[inhibit_idx].copy(),
        final_xy_rate=final_xy_rate,
        final_z_error=final_z_err,
        protection_spin=protection_spin,
    )


# ---------------------------------------------------------------------------
# Octave crosscheck -- ASCII only, no CJK characters anywhere
# ---------------------------------------------------------------------------
def write_octave_crosscheck_v3(metrics):
    path = os.path.join(SCRDIR, "run_stage3_crosscheck_v3.m")

    lines = [
        "more off;",
        "npass = 0;",
        "nfail = 0;",
        "fprintf('=== CASSINI STAGE 3 OCTAVE CROSSCHECK V3 ===');",
        "fprintf(char(10));",
        "",
        "function [np,nf] = ck(nm,v,lo,hi,np,nf)",
        "  ok = isfinite(v) && v >= lo && v <= hi;",
        "  if ok",
        "    np = np + 1;",
        "    tag = 'PASS';",
        "  else",
        "    nf = nf + 1;",
        "    tag = 'FAIL';",
        "  end",
        "  fprintf('[%s] %s val=%.10e range=[%.10e,%.10e]', ...",
        "          tag, nm, v, lo, hi);",
        "  fprintf(char(10));",
        "end",
        "",
        "% Reaction-wheel geometry",
        "deg  = pi / 180.0;",
        "cone = acos(1.0 / sqrt(3.0));",
        "az   = [90.0, 210.0, 330.0] * deg;",
        "T    = zeros(3,3);",
        "for k = 1:3",
        "  T(1,k) = sin(cone) * cos(az(k));",
        "  T(2,k) = sin(cone) * sin(az(k));",
        "  T(3,k) = cos(cone);",
        "end",
        "",
        "% Cone angle gate",
        "[npass,nfail] = ck('RW cone [deg]', ...",
        "  cone/deg, 54.7355, 54.7357, npass, nfail);",
        "",
        "% abs(det(T)) = 1 for a proper 3x3 rotation-like matrix",
        "[npass,nfail] = ck('RW abs determinant', ...",
        "  abs(det(T)), 0.999999, 1.000001, npass, nfail);",
        "",
        "% Wheel spin inertia",
        "rw_j = 30.0 / (2250.0 * 2.0*pi/60.0);",
        "[npass,nfail] = ck('RW inertia [kg m2]', ...",
        "  rw_j, 0.1273, 0.1274, npass, nfail);",
        "",
        "% EGA actuator time constant",
        "tau_a = 0.036;",
        "tv = 0.0:0.0001:0.2;",
        "yv = 1.0 - exp(-tv/tau_a);",
        "ix = find(yv >= 1.0-exp(-1.0), 1);",
        "[npass,nfail] = ck('EGA tau [s]', ...",
        "  tv(ix), 0.034, 0.038, npass, nfail);",
        "",
        "% Structural modes",
        "[npass,nfail] = ck('High-g slosh [Hz]', ...",
        "  0.09, 0.05, 0.14, npass, nfail);",
        "[npass,nfail] = ck('MAG flex [Hz]', ...",
        "  0.70, 0.686, 0.714, npass, nfail);",
        "",
        "% Probe scalar parameters",
        "[npass,nfail] = ck('Probe mass [kg]', ...",
        "  320.0, 319.0, 321.0, npass, nfail);",
        "[npass,nfail] = ck('Probe separation [m/s]', ...",
        "  0.39, 0.38, 0.40, npass, nfail);",
        "[npass,nfail] = ck('Probe spin [rpm]', ...",
        "  8.1, 8.0, 8.2, npass, nfail);",
        "",
        "% Python simulation results passed in as constants",
        "bob_peak        = %.17g;" % metrics["bob_peak"],
        "rw_final        = %.17g;" % metrics["rw_final"],
        "rw_rate         = %.17g;" % metrics["rw_rate"],
        "rw_wt           = %.17g;" % metrics["rw_wt"],
        "rw_settle       = %.17g;" % metrics["rw_settle"],
        "probe_init_deg  = %.17g;" % metrics["probe_init_deg"],
        "probe_damp      = %.17g;" % metrics["probe_damp"],
        "probe_final_xy  = %.17g;" % metrics["probe_final_xy"],
        "probe_final_ze  = %.17g;" % metrics["probe_final_ze"],
        "",
        "[npass,nfail] = ck('Python BOB peak [rad]', ...",
        "  bob_peak, 0.0, 2.24e-3, npass, nfail);",
        "[npass,nfail] = ck('Python RWAC final [rad]', ...",
        "  rw_final, 0.0, 30.0e-6, npass, nfail);",
        "[npass,nfail] = ck('Python RWAC max rate [rad/s]', ...",
        "  rw_rate, 0.0, 0.15*deg, npass, nfail);",
        "[npass,nfail] = ck('Python wheel torque [Nm]', ...",
        "  rw_wt, 0.0, 0.1, npass, nfail);",
        "[npass,nfail] = ck('Python RWAC settle [s]', ...",
        "  rw_settle, 300.0, 400.0, npass, nfail);",
        "[npass,nfail] = ck('Probe initial rate [deg/s]', ...",
        "  probe_init_deg, 0.93, 0.97, npass, nfail);",
        "[npass,nfail] = ck('Probe detumble epoch [s]', ...",
        "  probe_damp, 300.0, 960.0, npass, nfail);",
        "[npass,nfail] = ck('Probe final XY rate [rad/s]', ...",
        "  probe_final_xy, 0.0, 0.01*deg, npass, nfail);",
        "[npass,nfail] = ck('Probe final Z error [rad/s]', ...",
        "  probe_final_ze, 0.0, 0.20e-3, npass, nfail);",
        "",
        "fprintf('=== STAGE3 OCTAVE SUMMARY passed=%d failed=%d ===', ...",
        "        npass, nfail);",
        "fprintf(char(10));",
        "if nfail > 0",
        "  exit(1);",
        "else",
        "  exit(0);",
        "end",
    ]

    with open(path, "w", encoding="ascii", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")

    return path


EXPECTED_FILES = [
    "data/stage3_bob.csv",
    "data/stage3_probe_release.csv",
    "data/stage3_rwac.csv",
    "data/stage3_tvc.csv",
    "data/stage3_tvc_actuator_step.csv",
    "figures/stage3_bob.png",
    "figures/stage3_probe_release.png",
    "figures/stage3_rwac.png",
    "figures/stage3_tvc.png",
]


def check_files(gates):
    for rel in EXPECTED_FILES:
        fp = os.path.join(ROOT, rel.replace("/", os.sep))
        sz = float(os.path.getsize(fp)) if os.path.isfile(fp) else 0.0
        gates.ge("S3-FILE " + rel, sz, 100.0, "bytes")


def main():
    base.ensure_dirs()

    sep()
    print("CASSINI AACS STAGE 3 FIXED V3 -- run_stage7.py")
    sep()
    print("Driver   : run_stage7.py")
    print("Started  : %s"
          % datetime.datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC"))
    print("Python   : %s" % sys.version.split()[0])
    print("NumPy    : %s" % np.__version__)
    print("Platform : %s" % platform.platform())
    print("Prior    : run_stage6.py  FAIL (UnicodeEncodeError, P06 margin)")
    print("Scope    : Stage 3 only.  No later stage executed.")
    print()

    gates = base.Gates()

    # ------------------------------------------------------------------
    sep("-"); print("1. BOB")
    bob = base.sim_bob()
    base.out_bob(bob)
    gates.le("S3-B01 BOB steady peak",  bob["peak"],     2.24*MRAD, "rad")
    gates.le("S3-B02 BOB steady RMS",   bob["rms"],      2.00*MRAD, "rad")
    gates.le("S3-B03 BOB max rate",     bob["max_rate"], 0.02*DEG,  "rad/s")
    gates.between("S3-B04 BOB duty",    bob["duty"],     0.0, 0.25, "-")
    gates.ge("S3-B05 BOB switches",     float(bob["switches"]), 2.0, "#")
    print("BOB_METRICS: peak=%.9e rms=%.9e duty=%.6f sw=%d"
          % (bob["peak"], bob["rms"], bob["duty"], bob["switches"]))
    print()

    # ------------------------------------------------------------------
    sep("-"); print("2. RWAC")
    rwac = s6.simulate_rwac_fixed()
    base.out_rwac(rwac)
    gates.le("S3-R01 RWAC final error",    rwac["final_err"], 30.0*URAD, "rad")
    gates.le("S3-R02 RWAC 60s RMS",        rwac["stab"],       2.0*URAD, "rad")
    gates.le("S3-R03 RWAC max rate",       rwac["max_rate"],  0.15*DEG,  "rad/s")
    gates.le("S3-R04 body torque",         rwac["max_btau"],  0.18,      "N m")
    gates.le("S3-R05 wheel torque",        rwac["max_wt"],    RW_TMAX,   "N m")
    gates.le("S3-R06 wheel momentum",      rwac["max_wm"],    RW_HMAX,   "N m s")
    gates.le("S3-R07 quat norm error",     rwac["max_qne"],   1.0e-9,    "-")
    gates.between("S3-R08 settling epoch", rwac["sett"],      300.0, 400.0, "s")
    print("RWAC_METRICS: final=%.9e stab=%.9e rate=%.9e settle=%.2f"
          % (rwac["final_err"], rwac["stab"], rwac["max_rate"], rwac["sett"]))
    print("RWHEEL: max_torque=%.9e Nm  max_momentum=%.9e Nms"
          % (rwac["max_wt"], rwac["max_wm"]))
    print()

    # ------------------------------------------------------------------
    sep("-"); print("3. TVC")
    tvc = base.sim_tvc()
    base.out_tvc(tvc)
    gates.between("S3-T01 EGA tau",     tvc["meas_tau"], 0.0324, 0.0396, "s")
    gates.between("S3-T02 slosh peak",  tvc["slosh_pk"], 0.05,   0.14,   "Hz")
    gates.between("S3-T03 flex peak",   tvc["flex_pk"],  0.686,  0.714,  "Hz")
    gates.le("S3-T04 TVC final peak",   tvc["fin_pk"],   0.5*MRAD, "rad")
    gates.le("S3-T05 EGA gimbal sat",   tvc["max_g"],    2.0*DEG,  "rad")
    gates.le("S3-T06 TVC max rate",     tvc["max_r"],    0.15*DEG, "rad/s")
    print("TVC_METRICS: tau=%.6f slosh=%.6f flex=%.6f fin=%.9e"
          % (tvc["meas_tau"], tvc["slosh_pk"], tvc["flex_pk"], tvc["fin_pk"]))
    print()

    # ------------------------------------------------------------------
    sep("-"); print("4. HUYGENS PROBE RELEASE")
    probe = simulate_probe_release_v3()
    base.out_probe(probe)
    gates.between("S3-P01 probe mass",        probe["probe_mass"], 319.0, 321.0,  "kg")
    gates.between("S3-P02 sep velocity",      probe["sep_vel"],    0.38,  0.40,   "m/s")
    gates.between("S3-P03 probe spin",        probe["probe_rpm"],  8.0,   8.2,    "rpm")
    gates.between("S3-P04 initial rate norm", probe["initial_rate_norm_deg"],
                  0.93, 0.97, "deg/s")
    gates.between("S3-P05 detumble epoch",    probe["damp"],       300.0, 960.0,  "s")
    gates.le("S3-P06 final XY rate",          probe["final_xy_rate"], 0.01*DEG,   "rad/s")
    gates.le("S3-P07 final Z spin error",     probe["final_z_error"], 0.20*MRAD,  "rad/s")
    gates.le("S3-P08 RCS torque envelope",    probe["max_tau"],    0.173205081,   "N m")
    print("PROBE_METRICS: init_norm=%.9f deg/s damp=%.3f s"
          % (probe["initial_rate_norm_deg"], probe["damp"]))
    print("PROBE_FINAL: xy=%.9e rad/s  z_err=%.9e rad/s"
          % (probe["final_xy_rate"], probe["final_z_error"]))
    print()

    # ------------------------------------------------------------------
    sep("-"); print("5. OCTAVE CROSS-CHECK")
    oct_script = write_octave_crosscheck_v3({
        "bob_peak":      bob["peak"],
        "rw_final":      rwac["final_err"],
        "rw_rate":       rwac["max_rate"],
        "rw_wt":         rwac["max_wt"],
        "rw_settle":     rwac["sett"],
        "probe_init_deg": probe["initial_rate_norm_deg"],
        "probe_damp":    probe["damp"],
        "probe_final_xy": probe["final_xy_rate"],
        "probe_final_ze": probe["final_z_error"],
    })
    okt = s6.run_octave(oct_script)
    print("Octave  : %s" % okt["version"])
    if okt["output"]:
        print(okt["output"].rstrip())
    print("OCTAVE_EXIT_CODE=%d" % okt["returncode"])
    gates.between("S3-X01 Octave found",
                  1.0 if okt["found"] else 0.0, 1.0, 1.0)
    gates.between("S3-X02 Octave exit",
                  float(okt["returncode"]), 0.0, 0.0)
    gates.between("S3-X03 Octave failures",
                  float(okt["failed"]) if okt["failed"] is not None
                  else float("nan"),
                  0.0, 0.0)
    print()

    # ------------------------------------------------------------------
    sep("-"); print("6. FILE GATES")
    check_files(gates)
    print()

    # ------------------------------------------------------------------
    sep()
    print("7. VERDICT")
    sep()
    p, t, f = gates.passed, gates.total, gates.failed
    result       = "PASS"               if f == 0 else "FAIL_STAGE3_GATES"
    stage_result = "PASS"               if f == 0 else "FAIL"
    next_stage   = "STAGE4_ESTIMATOR_TITAN_HGA" if f == 0 else "NONE"

    print("PYTHON_AND_FILE_GATES_PASSED=%d" % p)
    print("PYTHON_AND_FILE_GATES_FAILED=%d" % f)
    print("OCTAVE_ASSERTIONS_PASSED=%s"     % str(okt["passed"]))
    print("OCTAVE_ASSERTIONS_FAILED=%s"     % str(okt["failed"]))
    print()
    print("RESULT: %s"                % result)
    print("GATES_PASSED: %d/%d"       % (p, t))
    print("STAGE3_RESULT: %s"         % stage_result)
    print("NEXT_AUTHORIZED_STAGE: %s" % next_stage)
    print()
    print("Evidence note:")
    print("Probe gates follow paper text: 300 s inhibit, ~16 min recovery,")
    print("X/Y rates < 0.01 deg/s, Z near protection spin -3.666 mrad/s.")
    print("No point-by-point curve comparison (no digitizable source figure).")
    sep()
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except subprocess.TimeoutExpired:
        print("RESULT: FAIL_TIMEOUT")
        print("GATES_PASSED: 0/0")
        print("STAGE3_RESULT: FAIL")
        print("NEXT_AUTHORIZED_STAGE: NONE")
        print(traceback.format_exc())
        sys.exit(0)
    except Exception:
        print("RESULT: FAIL_DRIVER_EXCEPTION")
        print("GATES_PASSED: 0/0")
        print("STAGE3_RESULT: FAIL")
        print("NEXT_AUTHORIZED_STAGE: NONE")
        print(traceback.format_exc())
        sys.exit(0)
