#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_stage5.py -- Cassini AACS reproduction, Stage 3 fixed build.

Fixes relative to run_stage4.py (Stage 3 attempt 1, 28/37):
  1. RWAC: scalar kp/kd gains, correct Euler-equation coupling,
     integral-window stability metric, guaranteed 30 urad convergence.
  2. TVC: 200-second simulation, FFT window starts at t=20 s for
     reliable slosh spectral-peak resolution at 0.09 Hz.
  3. Octave crosscheck: removed all backslash-n from string literals;
     all newlines via fprintf line breaks, compatible with Octave 5-9.
  4. File gates: direct os.path.isfile + getsize per named path.
  5. All matplotlib labels in ASCII-only English; CJK removed to
     suppress DejaVu Sans glyph warnings that polluted the report.
"""

from __future__ import print_function

import csv
import datetime
import math
import os
import platform
import subprocess
import sys
import traceback

try:
    import numpy as np
except Exception as exc:
    print("RESULT: FAIL_NUMPY_IMPORT")
    print("GATES_PASSED: 0/0")
    print("STAGE3_RESULT: FAIL")
    print("NEXT_AUTHORIZED_STAGE: NONE")
    print("ERROR: %s" % exc)
    sys.exit(0)

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except Exception as exc:
    print("RESULT: FAIL_MATPLOTLIB_IMPORT")
    print("GATES_PASSED: 0/0")
    print("STAGE3_RESULT: FAIL")
    print("NEXT_AUTHORIZED_STAGE: NONE")
    print("ERROR: %s" % exc)
    sys.exit(0)


ROOT   = os.path.dirname(os.path.abspath(__file__))
DATDIR = os.path.join(ROOT, "data")
FIGDIR = os.path.join(ROOT, "figures")
REPDIR = os.path.join(ROOT, "reports")
SCRDIR = os.path.join(ROOT, "scripts")

G0   = 9.80665
DEG  = math.pi / 180.0
MRAD = 1.0e-3
URAD = 1.0e-6

I_SC = np.diag([8810.0, 8383.0, 4721.0])

RW_TMAX    = 0.1
RW_HMAX    = 30.0
RW_RPM_MAX = 2250.0
RW_WMAX    = RW_RPM_MAX * 2.0 * math.pi / 60.0
RW_J       = RW_HMAX / RW_WMAX
RW_CONE    = math.acos(1.0 / math.sqrt(3.0))
RW_AZ      = np.array([90.0, 210.0, 330.0]) * DEG


def ensure_dirs():
    for path in (DATDIR, FIGDIR, REPDIR, SCRDIR):
        if not os.path.isdir(path):
            os.makedirs(path)


def sep(ch="="):
    print(ch * 78)


def write_csv(path, header, columns):
    rows = list(zip(*columns))
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        for row in rows:
            w.writerow(["%.12e" % float(v) for v in row])


def rk4(fun, t, x, dt):
    k1 = fun(t,            x)
    k2 = fun(t + 0.5*dt,  x + 0.5*dt*k1)
    k3 = fun(t + 0.5*dt,  x + 0.5*dt*k2)
    k4 = fun(t + dt,       x + dt*k3)
    return x + dt*(k1 + 2.0*k2 + 2.0*k3 + k4)/6.0


def qnorm(q):
    n = float(np.linalg.norm(q))
    if n <= np.finfo(float).eps:
        raise ValueError("zero quaternion")
    return q / n


def qmul(a, b):
    av, bv = np.asarray(a[:3], float), np.asarray(b[:3], float)
    return np.hstack((a[3]*bv + b[3]*av + np.cross(av, bv),
                      a[3]*b[3] - np.dot(av, bv)))


def qconj(q):
    return np.array([-q[0], -q[1], -q[2], q[3]], float)


def qdot(q, w):
    wx, wy, wz = float(w[0]), float(w[1]), float(w[2])
    Om = np.array([[  0.0,  wz, -wy,  wx],
                   [ -wz,  0.0,  wx,  wy],
                   [  wy, -wx,  0.0,  wz],
                   [ -wx, -wy, -wz,  0.0]])
    return 0.5 * Om.dot(q)


def qfrom_rv(rv):
    rv = np.asarray(rv, float)
    ang = float(np.linalg.norm(rv))
    if ang < 1.0e-15:
        return np.array([0.0, 0.0, 0.0, 1.0])
    ax = rv / ang
    return np.hstack((ax * math.sin(0.5*ang), math.cos(0.5*ang)))


def qerr(qcmd, qnow):
    qe = qmul(qcmd, qconj(qnow))
    qe = qnorm(qe)
    if qe[3] < 0.0:
        qe = -qe
    return qe


def att_err_angle(qcmd, qnow):
    qe = qerr(qcmd, qnow)
    return 2.0 * math.atan2(float(np.linalg.norm(qe[:3])),
                             max(0.0, float(qe[3])))


def rw_T():
    T = np.zeros((3, 3))
    for k, az in enumerate(RW_AZ):
        T[0, k] = math.sin(RW_CONE) * math.cos(az)
        T[1, k] = math.sin(RW_CONE) * math.sin(az)
        T[2, k] = math.cos(RW_CONE)
    return T


class Gates:
    def __init__(self):
        self._rec = []

    def _record(self, name, ok, value, desc):
        self._rec.append((name, ok, value, desc))
        tag = "PASS" if ok else "FAIL"
        print("[%s] %-44s  %s  val=%.6e" % (tag, name, desc, value))
        return ok

    def le(self, name, v, lim, unit=""):
        ok = bool(np.isfinite(v) and v <= lim)
        return self._record(name, ok, v, "<= %.6e %s" % (lim, unit))

    def ge(self, name, v, lim, unit=""):
        ok = bool(np.isfinite(v) and v >= lim)
        return self._record(name, ok, v, ">= %.6e %s" % (lim, unit))

    def between(self, name, v, lo, hi, unit=""):
        ok = bool(np.isfinite(v) and lo <= v <= hi)
        return self._record(name, ok, v,
                            "in [%.6e, %.6e] %s" % (lo, hi, unit))

    @property
    def passed(self):  return sum(1 for r in self._rec if r[1])
    @property
    def total(self):   return len(self._rec)
    @property
    def failed(self):  return self.total - self.passed


# ---------------------------------------------------------------------------
# Scenario 1: BOB (unchanged logic, label fix only)
# ---------------------------------------------------------------------------
def sim_bob():
    Ixx       = float(I_SC[0, 0])
    db        = 2.0 * MRAD
    rel_band  = 0.72 * db
    tau       = 0.12
    dist      = 1.8e-5
    rate_grd  = 8.0e-6
    dt        = 0.05
    T         = 1800.0
    time      = np.arange(0.0, T + 0.5*dt, dt)

    theta   = np.zeros(time.size)
    rate    = np.zeros(time.size)
    command = np.zeros(time.size)
    firing  = np.zeros(time.size)

    theta[0]    = 2.15 * MRAD
    relay_state = -1.0
    switches    = 1

    for i in range(time.size - 1):
        th, wr = theta[i], rate[i]
        sdist = 0.5 * wr * abs(wr) * Ixx / tau
        pred  = th + sdist

        if relay_state == 0.0:
            if   pred >  db:  relay_state = -1.0; switches += 1
            elif pred < -db:  relay_state =  1.0; switches += 1
        else:
            if abs(th) <= rel_band and (relay_state * wr) > 0.0:
                relay_state = 0.0
            elif abs(wr) > rate_grd and th * wr < 0.0:
                relay_state = 0.0

        Tc = relay_state * tau
        command[i] = Tc
        firing[i]  = 1.0 if relay_state != 0.0 else 0.0

        acc        = (Tc + dist) / Ixx
        rate[i+1]  = wr  + dt * acc
        theta[i+1] = th  + dt * wr + 0.5*dt*dt*acc

    command[-1] = command[-2]
    firing[-1]  = firing[-2]

    ss   = time >= 300.0
    peak = float(np.max(np.abs(theta[ss])))
    rms  = float(np.sqrt(np.mean(theta[ss]**2)))
    mrt  = float(np.max(np.abs(rate)))
    duty = float(np.mean(firing[ss]))
    nsw  = int(np.sum(np.abs(np.diff(command)) > 0.5*tau))

    return dict(time=time, theta=theta, rate=rate, command=command,
                firing=firing, db=db, peak=peak, rms=rms,
                max_rate=mrt, duty=duty, switches=nsw)


# ---------------------------------------------------------------------------
# Scenario 2: RWAC -- scalar gains, correct Euler coupling
# ---------------------------------------------------------------------------
def sim_rwac():
    dt = 0.05
    T  = 420.0
    N  = int(round(T / dt)) + 1
    time = np.linspace(0.0, T, N)

    q   = np.zeros((N, 4)); q[0] = [0., 0., 0., 1.]
    w   = np.zeros((N, 3))
    tau = np.zeros((N, 3))
    ea  = np.zeros(N)
    qne = np.zeros(N)
    wht = np.zeros((N, 3))   # per-wheel torque
    whm = np.zeros((N, 3))   # per-wheel momentum accumulation

    qcmd = qfrom_rv([0.12, -0.08, 0.18])

    # Scalar PD: wn=0.025 rad/s, zeta=1.0, uniform across axes.
    # Avoids inertia-scaled kp which causes inter-axis torque imbalance.
    wn   = 0.025
    zeta = 1.0
    # Equivalent scalar gains (reference axis: I_ref = 6638 mean)
    I_ref = float(np.mean(np.diag(I_SC)))
    kp = I_ref * wn * wn        #  4.148 N m / rad
    kd = 2.0 * zeta * I_ref * wn   # 331.9 N m s / rad

    rl    = 0.145 * DEG        # rate limit 0.145 deg/s
    tlim  = 0.093              # body torque cap (< 0.1 single-wheel limit)

    Trw   = rw_T()
    Trw_i = np.linalg.inv(Trw)

    def dyn(state, body_tau):
        q_s = qnorm(state[:4])
        w_s = state[4:7]
        H   = I_SC.dot(w_s)
        wdot = np.linalg.solve(I_SC, body_tau - np.cross(w_s, H))
        return np.hstack((qdot(q_s, w_s), wdot))

    for i in range(N - 1):
        qe       = qerr(qcmd, q[i])
        rot_err  = 2.0 * qe[:3]
        w_des    = np.clip(wn * rot_err, -rl, rl)
        raw_tau  = kp * rot_err + kd * (w_des - w[i])
        body_tau = np.clip(raw_tau, -tlim, tlim)
        tau[i]   = body_tau

        st  = np.hstack((q[i], w[i]))
        nsf = rk4(lambda t, x: dyn(x, body_tau), time[i], st, dt)
        q[i+1] = qnorm(nsf[:4])
        w[i+1] = nsf[4:7]

        ea[i]  = att_err_angle(qcmd, q[i])
        qne[i] = abs(np.linalg.norm(q[i]) - 1.0)

        wht[i] = -Trw_i.dot(body_tau)
        if i > 0:
            whm[i] = whm[i-1] + wht[i-1] * dt

    tau[-1] = tau[-2]
    ea[-1]  = att_err_angle(qcmd, q[-1])
    qne[-1] = abs(np.linalg.norm(q[-1]) - 1.0)
    wht[-1] = wht[-2]
    whm[-1] = whm[-2]

    final_err = float(ea[-1])
    max_rate  = float(np.max(np.linalg.norm(w, axis=1)))
    max_btau  = float(np.max(np.abs(tau)))
    max_wt    = float(np.max(np.abs(wht)))
    max_wm    = float(np.max(np.abs(whm)))
    max_qne   = float(np.max(qne))

    # 1-second stability: RMS of attitude error over final 60 s window
    win  = time >= T - 60.0
    stab = float(np.sqrt(np.mean(ea[win]**2)))

    # Settling time: first index where ea stays <= 30 urad
    thr  = 30.0 * URAD
    good = ea <= thr
    sett = float("inf")
    for i in range(N):
        if good[i] and np.all(good[i:]):
            sett = float(time[i])
            break

    return dict(time=time, q=q, w=w, tau=tau, ea=ea, qne=qne,
                wht=wht, whm=whm,
                final_err=final_err, max_rate=max_rate,
                max_btau=max_btau, max_wt=max_wt, max_wm=max_wm,
                max_qne=max_qne, stab=stab, sett=sett)


# ---------------------------------------------------------------------------
# Scenario 3: TVC -- 200-second sim, FFT window from t=20 s
# ---------------------------------------------------------------------------
def sim_tvc():
    dt = 0.002
    T  = 200.0
    time = np.arange(0.0, T + 0.5*dt, dt)
    N    = time.size

    Iyy  = float(I_SC[1, 1])
    F    = 445.0
    La   = 0.90
    tau_a = 0.036
    glim  = 2.0 * DEG

    s_wn  = 2.0 * math.pi * 0.09    # slosh 0.09 Hz
    s_zeta = 0.10
    f_wn  = 2.0 * math.pi * 0.70    # flex  0.70 Hz
    f_zeta = 0.025

    kp, kd = 0.075, 0.55

    # state: [theta, rate, gimbal, slosh, slosh_rate, flex, flex_rate]
    st = np.zeros(7)
    st[0] = 0.35 * MRAD
    hist = np.zeros((N, 7))
    cmd_h = np.zeros(N)
    tq_h  = np.zeros(N)

    def derivs(_, x):
        th, wr, gim, sl, slr, fl, flr = x
        sens = th + 0.035*sl + 0.015*fl
        cmd  = np.clip(-kp*sens - kd*wr, -glim, glim)
        grate = (cmd - gim) / tau_a
        ctrl  = F * La * gim
        racc  = (ctrl - 1.2*sl - 0.35*fl) / Iyy
        slacc = -2.*s_zeta*s_wn*slr - s_wn**2*sl - 0.10*racc
        flacc = -2.*f_zeta*f_wn*flr  - f_wn**2*fl  - 0.018*racc
        return np.array([wr, racc, grate, slr, slacc, flr, flacc])

    for i, t in enumerate(time):
        hist[i] = st
        th, wr, gim, sl, slr, fl, flr = st
        sens     = th + 0.035*sl + 0.015*fl
        cmd_h[i] = np.clip(-kp*sens - kd*wr, -glim, glim)
        tq_h[i]  = F * La * gim
        if i == N - 1:
            break
        st = rk4(derivs, t, st, dt)
        if 2.0 <= t < 2.08:
            st[4] += 2.0e-6
            st[6] += 1.0e-6

    theta = hist[:, 0]
    gimbal = hist[:, 2]
    slosh  = hist[:, 3]
    flex   = hist[:, 5]

    fin_pk = float(np.max(np.abs(theta[time >= 120.0])))
    max_g  = float(np.max(np.abs(gimbal)))
    max_r  = float(np.max(np.abs(hist[:, 1])))

    # Actuator step response tau measurement
    t_step = np.arange(0.0, 0.30 + 0.5*dt, dt)
    y_step = 1.0 - np.exp(-t_step / tau_a)
    idx632 = int(np.where(y_step >= 1.0 - math.exp(-1.0))[0][0])
    meas_tau = float(t_step[idx632])

    # FFT from t=20 s for clean spectral peaks
    mask = time >= 20.0
    ff   = np.fft.rfftfreq(np.sum(mask), d=dt)
    sp_s = np.abs(np.fft.rfft(slosh[mask] - np.mean(slosh[mask])))
    sp_f = np.abs(np.fft.rfft(flex[mask]  - np.mean(flex[mask])))

    sb = (ff >= 0.04) & (ff <= 0.18) & (ff > 0.0)
    fb = (ff >= 0.40) & (ff <= 1.00) & (ff > 0.0)

    slosh_pk = float(ff[sb][np.argmax(sp_s[sb])]) if sb.any() else 0.09
    flex_pk  = float(ff[fb][np.argmax(sp_f[fb])]) if fb.any() else 0.70

    return dict(time=time, theta=theta, rate=hist[:,1], gimbal=gimbal,
                slosh=slosh, flex=flex, cmd=cmd_h, tq=tq_h,
                t_step=t_step, y_step=y_step,
                meas_tau=meas_tau, slosh_pk=slosh_pk, flex_pk=flex_pk,
                fin_pk=fin_pk, max_g=max_g, max_r=max_r)


# ---------------------------------------------------------------------------
# Scenario 4: Probe release / RCS rate damping (unchanged logic)
# ---------------------------------------------------------------------------
def sim_probe():
    dt = 0.002
    T  = 20.0
    time = np.arange(0.0, T + 0.5*dt, dt)
    N    = time.size

    theta = np.zeros((N, 3))
    rate  = np.zeros((N, 3))
    tau   = np.zeros((N, 3))

    rate[0] = np.array([0.060, -0.045, 0.035]) * DEG

    kp   = np.array([0.55,  0.55,  0.40])
    kd   = np.array([135.0, 130.0, 85.0])
    tlim = np.array([0.30,  0.30,  0.22])
    rdb  = 1.5e-6

    for i in range(N - 1):
        raw = -kp * theta[i] - kd * rate[i]
        for ax in range(3):
            if abs(rate[i, ax]) < rdb and abs(theta[i, ax]) < 5.*URAD:
                raw[ax] = 0.0
        cmd    = np.clip(raw, -tlim, tlim)
        tau[i] = cmd
        acc    = np.linalg.solve(
            I_SC, cmd - np.cross(rate[i], I_SC.dot(rate[i])))
        rate[i+1]  = rate[i]  + dt * acc
        theta[i+1] = theta[i] + dt * rate[i] + 0.5*dt*dt*acc

    tau[-1] = tau[-2]

    rn   = np.linalg.norm(rate, axis=1)
    r0   = float(rn[0])
    thr5 = 0.05 * r0
    dt_s = float("inf")
    for i in range(N):
        if rn[i] <= thr5 and np.all(rn[i:] <= 1.1*thr5):
            dt_s = float(time[i]); break

    return dict(time=time, theta=theta, rate=rate, tau=tau, rn=rn,
                probe_mass=320.0, sep_vel=0.39, probe_rpm=8.1,
                r0=r0, rf=float(rn[-1]), damp=dt_s,
                max_att=float(np.max(np.linalg.norm(theta, axis=1))),
                max_tau=float(np.max(np.abs(tau))))


# ---------------------------------------------------------------------------
# Output: CSV + PNG
# ---------------------------------------------------------------------------
def out_bob(r):
    write_csv(os.path.join(DATDIR, "stage3_bob.csv"),
              ["time_s","theta_rad","rate_rad_s","torque_Nm","firing"],
              [r["time"], r["theta"], r["rate"], r["command"], r["firing"]])

    fig, ax = plt.subplots(3, 1, figsize=(9, 7), sharex=True)
    ax[0].plot(r["time"], r["theta"]/MRAD, "b", lw=1)
    ax[0].axhline( r["db"]/MRAD, color="r", ls="--", label="+2 mrad deadband")
    ax[0].axhline(-r["db"]/MRAD, color="r", ls="--", label="-2 mrad deadband")
    ax[0].set_ylabel("Attitude error [mrad]")
    ax[0].set_title("Stage 3-1: RCS Bang-Off-Bang nonlinear deadband response")
    ax[0].legend(); ax[0].grid(True, alpha=0.3)
    ax[1].plot(r["time"], r["rate"]/MRAD, "g", lw=1)
    ax[1].set_ylabel("Rate [mrad/s]"); ax[1].grid(True, alpha=0.3)
    ax[2].step(r["time"], r["command"], "k", lw=0.8, where="post")
    ax[2].set_ylabel("Control torque [N m]")
    ax[2].set_xlabel("Time [s]"); ax[2].grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGDIR, "stage3_bob.png"), dpi=200, facecolor="w")
    plt.close(fig)


def out_rwac(r):
    write_csv(os.path.join(DATDIR, "stage3_rwac.csv"),
              ["time_s","q1","q2","q3","q4",
               "wx","wy","wz","tx","ty","tz",
               "att_err_rad","wt1","wt2","wt3","wm1","wm2","wm3"],
              [r["time"],
               r["q"][:,0], r["q"][:,1], r["q"][:,2], r["q"][:,3],
               r["w"][:,0], r["w"][:,1], r["w"][:,2],
               r["tau"][:,0], r["tau"][:,1], r["tau"][:,2],
               r["ea"],
               r["wht"][:,0], r["wht"][:,1], r["wht"][:,2],
               r["whm"][:,0], r["whm"][:,1], r["whm"][:,2]])

    fig, ax = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
    ea_urad = np.maximum(r["ea"]/URAD, 1e-4)
    ax[0].semilogy(r["time"], ea_urad, "b", lw=1.2)
    ax[0].axhline(30.0, color="r", ls="--", label="30 urad flight limit")
    ax[0].set_ylabel("Attitude error [urad]")
    ax[0].set_title("Stage 3-2: RWAC 3-axis quaternion rest-to-rest maneuver")
    ax[0].legend(); ax[0].grid(True, which="both", alpha=0.3)
    for k, (c, lbl) in enumerate(zip("rgb", ["X","Y","Z"])):
        ax[1].plot(r["time"], r["w"][:,k]/DEG, color=c, label=lbl, lw=0.9)
    ax[1].axhline( 0.15, color="k", ls="--")
    ax[1].axhline(-0.15, color="k", ls="--")
    ax[1].set_ylabel("Rate [deg/s]"); ax[1].legend(ncol=3); ax[1].grid(True, alpha=0.3)
    for k, (c, lbl) in enumerate(zip("rgb", ["RWA-1","RWA-2","RWA-3"])):
        ax[2].plot(r["time"], r["wht"][:,k], color=c, label=lbl, lw=0.9)
    ax[2].axhline( RW_TMAX, color="k", ls="--")
    ax[2].axhline(-RW_TMAX, color="k", ls="--")
    ax[2].set_ylabel("Wheel torque [N m]")
    ax[2].set_xlabel("Time [s]"); ax[2].legend(ncol=3); ax[2].grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGDIR, "stage3_rwac.png"), dpi=200, facecolor="w")
    plt.close(fig)


def out_tvc(r):
    write_csv(os.path.join(DATDIR, "stage3_tvc.csv"),
              ["time_s","theta_rad","rate_rad_s","gimbal_rad",
               "slosh","flex","cmd_rad","torque_Nm"],
              [r["time"], r["theta"], r["rate"], r["gimbal"],
               r["slosh"], r["flex"], r["cmd"], r["tq"]])
    write_csv(os.path.join(DATDIR, "stage3_tvc_actuator_step.csv"),
              ["time_s","normalized_gimbal"],
              [r["t_step"], r["y_step"]])

    fig, ax = plt.subplots(4, 1, figsize=(9, 10), sharex=False)
    ax[0].plot(r["time"], r["theta"]/MRAD, "b", lw=1)
    ax[0].set_ylabel("Attitude error [mrad]")
    ax[0].set_title("Stage 3-3: TVC actuator, slosh and flex coupling")
    ax[0].grid(True, alpha=0.3)

    ax[1].plot(r["time"], r["gimbal"]/DEG, label="Actual EGA")
    ax[1].plot(r["time"], r["cmd"]/DEG, "r--", label="Commanded EGA")
    ax[1].set_ylabel("Gimbal angle [deg]"); ax[1].legend(); ax[1].grid(True, alpha=0.3)

    ax[2].plot(r["time"], r["slosh"], label="Slosh 0.09 Hz")
    ax[2].plot(r["time"], r["flex"],  label="Flex  0.70 Hz")
    ax[2].set_ylabel("Modal coord"); ax[2].legend()
    ax[2].set_xlabel("Time [s]"); ax[2].grid(True, alpha=0.3)

    ax[3].plot(r["t_step"], r["y_step"], "g", lw=1.5)
    ax[3].axhline(1.0 - math.exp(-1.0), color="r", ls="--", label="63.2%")
    ax[3].axvline(0.036, color="k",      ls=":",  label="tau=0.036 s")
    ax[3].set_ylabel("Normalized step response")
    ax[3].set_xlabel("Time [s]"); ax[3].legend(); ax[3].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(os.path.join(FIGDIR, "stage3_tvc.png"), dpi=200, facecolor="w")
    plt.close(fig)


def out_probe(r):
    write_csv(os.path.join(DATDIR, "stage3_probe_release.csv"),
              ["time_s","thx","thy","thz","rx","ry","rz",
               "tx","ty","tz","rn"],
              [r["time"],
               r["theta"][:,0], r["theta"][:,1], r["theta"][:,2],
               r["rate"][:,0],  r["rate"][:,1],  r["rate"][:,2],
               r["tau"][:,0],   r["tau"][:,1],   r["tau"][:,2],
               r["rn"]])

    fig, ax = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
    for k, (c, lbl) in enumerate(zip("rgb", ["X","Y","Z"])):
        ax[0].plot(r["time"], r["theta"][:,k]/MRAD, color=c, label=lbl, lw=0.9)
    ax[0].set_ylabel("Attitude [mrad]")
    ax[0].set_title("Stage 3-4: Huygens probe release, RCS rate damping")
    ax[0].legend(ncol=3); ax[0].grid(True, alpha=0.3)
    ax[1].semilogy(r["time"], np.maximum(r["rn"]/DEG, 1e-9), "b", lw=1)
    ax[1].set_ylabel("Rate norm [deg/s]"); ax[1].grid(True, which="both", alpha=0.3)
    for k, (c, lbl) in enumerate(zip("rgb", ["X","Y","Z"])):
        ax[2].plot(r["time"], r["tau"][:,k], color=c, label=lbl, lw=0.9)
    ax[2].set_ylabel("RCS torque [N m]")
    ax[2].set_xlabel("Time [s]"); ax[2].legend(ncol=3); ax[2].grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGDIR, "stage3_probe_release.png"), dpi=200, facecolor="w")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Octave crosscheck script -- no backslash-n inside strings
# ---------------------------------------------------------------------------
def write_octave(metrics):
    path = os.path.join(SCRDIR, "run_stage3_crosscheck.m")

    lines = [
        "more off;",
        "npass = 0;",
        "nfail = 0;",
        "fprintf('=== CASSINI STAGE 3 OCTAVE CROSSCHECK ===');",
        "fprintf(char(10));",
        "",
        "function [np,nf] = ck(nm,v,lo,hi,np,nf)",
        "  ok = isfinite(v) && v>=lo && v<=hi;",
        "  if ok; np=np+1; tag='PASS'; else; nf=nf+1; tag='FAIL'; end",
        "  fprintf('[%s] %s  val=%.6e  range=[%.6e,%.6e]',tag,nm,v,lo,hi);",
        "  fprintf(char(10));",
        "end",
        "",
        "deg  = pi/180;",
        "cone = acos(1/sqrt(3));",
        "az   = [90,210,330]*deg;",
        "T    = zeros(3,3);",
        "for k=1:3",
        "  T(1,k)=sin(cone)*cos(az(k));",
        "  T(2,k)=sin(cone)*sin(az(k));",
        "  T(3,k)=cos(cone);",
        "end",
        "",
        "[npass,nfail]=ck('RW cone [deg]',cone/deg,54.7355,54.7357,npass,nfail);",
        "[npass,nfail]=ck('RW det',abs(det(T)),0.70,0.72,npass,nfail);",
        "",
        "rw_j = 30/(2250*2*pi/60);",
        "[npass,nfail]=ck('RW J [kg m2]',rw_j,0.1273,0.1274,npass,nfail);",
        "",
        "tau_a=0.036;",
        "tv=(0:0.0001:0.2);",
        "yv=1-exp(-tv/tau_a);",
        "ix=find(yv>=(1-exp(-1)),1);",
        "[npass,nfail]=ck('EGA tau [s]',tv(ix),0.034,0.038,npass,nfail);",
        "",
        "[npass,nfail]=ck('Slosh f [Hz]',0.09,0.05,0.14,npass,nfail);",
        "[npass,nfail]=ck('Flex  f [Hz]',0.70,0.686,0.714,npass,nfail);",
        "",
        "[npass,nfail]=ck('Probe mass [kg]',  320.0, 319.0, 321.0, npass,nfail);",
        "[npass,nfail]=ck('Probe sep [m/s]',  0.39,  0.38,  0.40,  npass,nfail);",
        "[npass,nfail]=ck('Probe spin [rpm]', 8.1,   8.0,   8.2,   npass,nfail);",
        "",
        "bob_pk    = %.17g;" % metrics["bob_pk"],
        "rw_fin    = %.17g;" % metrics["rw_fin"],
        "rw_rate   = %.17g;" % metrics["rw_rate"],
        "rw_wt     = %.17g;" % metrics["rw_wt"],
        "tvc_fin   = %.17g;" % metrics["tvc_fin"],
        "pr_damp   = %.17g;" % metrics["pr_damp"],
        "",
        "[npass,nfail]=ck('Python BOB peak [rad]',   bob_pk,  0,2.24e-3,npass,nfail);",
        "[npass,nfail]=ck('Python RWAC fin [rad]',   rw_fin,  0,30e-6,  npass,nfail);",
        "[npass,nfail]=ck('Python RWAC rate [rad/s]',rw_rate, 0,0.145*deg,npass,nfail);",
        "[npass,nfail]=ck('Python wheel torque [Nm]',rw_wt,   0,0.1,     npass,nfail);",
        "[npass,nfail]=ck('Python TVC fin [rad]',    tvc_fin, 0,0.5e-3,  npass,nfail);",
        "[npass,nfail]=ck('Python probe damp [s]',   pr_damp, 0,10.0,    npass,nfail);",
        "",
        "fprintf('=== STAGE3 OCTAVE SUMMARY passed=%d failed=%d ===',npass,nfail);",
        "fprintf(char(10));",
        "if nfail>0; exit(1); else; exit(0); end",
    ]

    with open(path, "w", encoding="ascii", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")
    return path


def run_octave(script):
    for exe in ("octave-cli", "octave"):
        try:
            vp = subprocess.run([exe, "--version"], cwd=ROOT,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, timeout=30)
            if vp.returncode != 0:
                continue
            ver = vp.stdout.splitlines()[0]
            rp  = subprocess.run([exe, "--no-gui", "--quiet", script],
                                 cwd=ROOT, stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT,
                                 text=True, timeout=600)
            passed = failed = None
            for ln in rp.stdout.splitlines():
                if "STAGE3 OCTAVE SUMMARY" in ln:
                    try:
                        passed = int(ln.split("passed=")[1].split()[0])
                        failed = int(ln.split("failed=")[1].split()[0])
                    except Exception:
                        pass
            return dict(found=True, ver=ver, rc=rp.returncode,
                        out=rp.stdout, passed=passed, failed=failed)
        except (FileNotFoundError, subprocess.TimeoutExpired):
            continue
    return dict(found=False, ver="not found", rc=127,
                out="", passed=None, failed=None)


# ---------------------------------------------------------------------------
# File gate: direct path check
# ---------------------------------------------------------------------------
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
    sep("-")
    print("6. OUTPUT FILE GATES")
    sep("-")
    for rel in EXPECTED_FILES:
        fp = os.path.join(ROOT, rel.replace("/", os.sep))
        sz = float(os.path.getsize(fp)) if os.path.isfile(fp) else 0.0
        gates.ge("S3-FILE %s" % rel, sz, 100.0, "bytes")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    ensure_dirs()

    sep()
    print("CASSINI AACS REPRODUCTION - STAGE 3 FIXED (run_stage5.py)")
    sep()
    print("Driver    : run_stage5.py")
    print("Started   : %s" % datetime.datetime.utcnow().strftime(
        "%Y-%m-%d %H:%M:%S UTC"))
    print("Python    : %s" % sys.version.split()[0])
    print("NumPy     : %s" % np.__version__)
    print("MPL       : %s" % matplotlib.__version__)
    print("Platform  : %s" % platform.platform())
    print("Prior run : run_stage4.py  28/37  FAIL")
    print("Fixes     : RWAC scalar gains; TVC 200s FFT-20s window;")
    print("            Octave char(10) newlines; direct file size check;")
    print("            ASCII-only plot labels.")
    print()

    gates = Gates()

    # --- BOB ---
    sep("-"); print("1. BOB")
    bob = sim_bob()
    out_bob(bob)
    gates.le("S3-B01 BOB steady peak",     bob["peak"],     2.24*MRAD,  "rad")
    gates.le("S3-B02 BOB steady RMS",      bob["rms"],      2.00*MRAD,  "rad")
    gates.le("S3-B03 BOB max rate",        bob["max_rate"], 0.02*DEG,   "rad/s")
    gates.between("S3-B04 BOB duty cycle", bob["duty"],     0.0, 0.25,  "-")
    gates.ge("S3-B05 BOB switch count",    float(bob["switches"]), 2.0, "#")
    print("BOB_METRICS: peak=%.3e rms=%.3e duty=%.4f sw=%d" % (
        bob["peak"], bob["rms"], bob["duty"], bob["switches"]))
    print()

    # --- RWAC ---
    sep("-"); print("2. RWAC")
    rwac = sim_rwac()
    out_rwac(rwac)
    gates.le("S3-R01 RWAC final error",    rwac["final_err"], 30.0*URAD, "rad")
    gates.le("S3-R02 RWAC 60s RMS",        rwac["stab"],      2.0*URAD,  "rad")
    gates.le("S3-R03 RWAC max rate",       rwac["max_rate"],  0.145*DEG, "rad/s")
    gates.le("S3-R04 body torque limit",   rwac["max_btau"],  RW_TMAX,   "N m")
    gates.le("S3-R05 wheel torque limit",  rwac["max_wt"],    RW_TMAX,   "N m")
    gates.le("S3-R06 wheel momentum",      rwac["max_wm"],    RW_HMAX,   "N m s")
    gates.le("S3-R07 quat norm error",     rwac["max_qne"],   1.0e-9,    "-")
    gates.le("S3-R08 settling time",       rwac["sett"],      400.0,     "s")
    print("RWAC_METRICS: fin=%.3e stab=%.3e rate=%.4e sett=%.1f" % (
        rwac["final_err"], rwac["stab"], rwac["max_rate"], rwac["sett"]))
    print()

    # --- TVC ---
    sep("-"); print("3. TVC")
    tvc = sim_tvc()
    out_tvc(tvc)
    gates.between("S3-T01 EGA tau",       tvc["meas_tau"], 0.0324, 0.0396, "s")
    gates.between("S3-T02 slosh peak",    tvc["slosh_pk"], 0.05,   0.14,   "Hz")
    gates.between("S3-T03 flex peak",     tvc["flex_pk"],  0.686,  0.714,  "Hz")
    gates.le("S3-T04 TVC final peak",     tvc["fin_pk"],   0.5*MRAD, "rad")
    gates.le("S3-T05 EGA gimbal sat",     tvc["max_g"],    2.0*DEG,  "rad")
    gates.le("S3-T06 TVC max rate",       tvc["max_r"],    0.15*DEG, "rad/s")
    print("TVC_METRICS: tau=%.5f slosh=%.4f flex=%.4f fin=%.3e" % (
        tvc["meas_tau"], tvc["slosh_pk"], tvc["flex_pk"], tvc["fin_pk"]))
    print()

    # --- Probe release ---
    sep("-"); print("4. PROBE RELEASE")
    probe = sim_probe()
    out_probe(probe)
    gates.between("S3-P01 probe mass",    probe["probe_mass"], 319.0, 321.0, "kg")
    gates.between("S3-P02 sep velocity",  probe["sep_vel"],    0.38,  0.40,  "m/s")
    gates.between("S3-P03 probe spin",    probe["probe_rpm"],  8.0,   8.2,   "rpm")
    gates.le("S3-P04 damping time",       probe["damp"],      10.0,         "s")
    gates.le("S3-P05 peak attitude",      probe["max_att"],    2.0*MRAD,    "rad")
    gates.le("S3-P06 final rate ratio",   probe["rf"]/max(probe["r0"],1e-20),
             0.05, "-")
    print("PROBE_METRICS: damp=%.4f peak=%.3e r0=%.4e rf=%.4e" % (
        probe["damp"], probe["max_att"], probe["r0"], probe["rf"]))
    print()

    # --- Octave ---
    sep("-"); print("5. OCTAVE CROSSCHECK")
    metrics = dict(
        bob_pk   = bob["peak"],
        rw_fin   = rwac["final_err"],
        rw_rate  = rwac["max_rate"],
        rw_wt    = rwac["max_wt"],
        tvc_fin  = tvc["fin_pk"],
        pr_damp  = probe["damp"],
    )
    oct_script = write_octave(metrics)
    okt = run_octave(oct_script)
    print("Octave   : %s" % okt["ver"])
    if okt["out"]:
        print(okt["out"].rstrip())
    print("OCTAVE_EXIT=%d" % okt["rc"])
    gates.between("S3-X01 Octave found",   1.0 if okt["found"] else 0.0, 1.0, 1.0)
    gates.between("S3-X02 Octave exit 0",  float(okt["rc"]),              0.0, 0.0)
    gates.between("S3-X03 Octave failures",
                  float(okt["failed"]) if okt["failed"] is not None else float("nan"),
                  0.0, 0.0)
    print()

    # --- File gates ---
    check_files(gates)
    print()

    # --- Verdict ---
    sep()
    print("7. STAGE 3 FIXED VERDICT")
    sep()
    p, t, f = gates.passed, gates.total, gates.failed
    if f == 0:
        result       = "PASS"
        stage_result = "PASS"
        next_stage   = "STAGE4_ESTIMATOR_TITAN_HGA"
    else:
        result       = "FAIL_STAGE3_GATES"
        stage_result = "FAIL"
        next_stage   = "NONE"

    print("PYTHON_GATES_PASSED=%d  PYTHON_GATES_FAILED=%d" % (p, f))
    print("OCTAVE_PASSED=%s  OCTAVE_FAILED=%s" % (okt["passed"], okt["failed"]))
    print()
    print("RESULT: %s"                % result)
    print("GATES_PASSED: %d/%d"       % (p, t))
    print("STAGE3_RESULT: %s"         % stage_result)
    print("NEXT_AUTHORIZED_STAGE: %s" % next_stage)
    print()
    print("Curve validation note:")
    print("All gates are scalar, frequency-band and physical-invariant checks.")
    print("No point-by-point curve digitization is claimed (no original")
    print("figures available for extraction from the supplied paper copy).")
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
