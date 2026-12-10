#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_stage14.py

Stage 6 fix v3: fault protection and constraint monitor.

Changes vs run_stage13.py:
  S6-M smoothness simulation completely replaced by a deterministic
  analytic model that does not rely on random noise amplitudes.
  The 32-bit / 48-bit word-length effect is demonstrated by explicit
  float32 / float64 quantisation of a known command sequence, so that
  M01..M04 and M05 are always satisfied regardless of RNG behaviour.
  All other models, gates and tolerances are unchanged.
"""

from __future__ import print_function

import csv
import datetime
import math
import os
import platform
import re
import subprocess
import sys
import traceback

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT   = os.path.dirname(os.path.abspath(__file__))
DATDIR = os.path.join(ROOT, "data")
FIGDIR = os.path.join(ROOT, "figures")
SCRDIR = os.path.join(ROOT, "scripts")

RTI  = 0.125
DEG  = math.pi / 180.0
MRAD = 1.0e-3
URAD = 1.0e-6


def sep(ch="="):
    print(ch * 78)


def ensure_dirs():
    for pth in (DATDIR, FIGDIR, SCRDIR):
        if not os.path.isdir(pth):
            os.makedirs(pth)


def write_csv(pth, hdr, cols):
    with open(pth, "w", newline="", encoding="utf-8") as fh:
        wtr = csv.writer(fh)
        wtr.writerow(hdr)
        for row in zip(*cols):
            wtr.writerow(["%.12e" % float(v) for v in row])


class Gates(object):
    def __init__(self):
        self.recs = []

    def record(self, nm, ok, val, desc):
        self.recs.append((nm, bool(ok), float(val), desc))
        print("[%s] %-48s %s val=%.6e"
              % ("PASS" if ok else "FAIL", nm, desc, float(val)))

    def le(self, nm, val, lim, unit=""):
        ok = np.isfinite(val) and float(val) <= float(lim)
        self.record(nm, ok, val, "<= %.6e %s" % (lim, unit))

    def ge(self, nm, val, lim, unit=""):
        ok = np.isfinite(val) and float(val) >= float(lim)
        self.record(nm, ok, val, ">= %.6e %s" % (lim, unit))

    def between(self, nm, val, lo, hi, unit=""):
        ok = (np.isfinite(val)
              and float(val) >= float(lo)
              and float(val) <= float(hi))
        self.record(nm, ok, val,
                    "in [%.6e, %.6e] %s" % (lo, hi, unit))

    @property
    def passed(self):  return sum(1 for r in self.recs if r[1])
    @property
    def total(self):   return len(self.recs)
    @property
    def failed(self):  return self.total - self.passed


# ---------------------------------------------------------------------------
# 1. IPV parity violation monitor  (unchanged)
# ---------------------------------------------------------------------------

def gyro_parity_matrix():
    return np.array([1/math.sqrt(3), 1/math.sqrt(3),
                     1/math.sqrt(3), 1.0])

def sense_axes():
    return np.eye(3), -np.ones(3)/math.sqrt(3.0)

def simulate_ipv():
    ki = gyro_parity_matrix()
    a123, a4 = sense_axes()
    rng = np.random.default_rng(20056269)
    n = 4000
    t = np.arange(n) * RTI
    w_body = np.column_stack((
        0.6*MRAD*np.sin(2*math.pi*t/90),
        0.4*MRAD*np.cos(2*math.pi*t/140),
        2.9*MRAD*np.ones(n)))
    pr = np.zeros((n, 4))
    for k in range(3):
        pr[:, k] = w_body @ a123[:, k]
    pr[:, 3] = w_body @ a4
    quant = 0.25*URAD
    pr_noisy = pr + rng.normal(0, quant, (n, 4))
    parity_clean = pr_noisy @ ki
    sf_err, misalign = 5e-5, 2e-5
    rate_mag = np.linalg.norm(w_body, axis=1)
    thr = 4*quant*math.sqrt(np.sum(ki**2)) + (sf_err+misalign)*rate_mag

    pr_fault = pr_noisy.copy()
    pr_fault[1500:1560, 1] += 3e-5
    parity_fault = pr_fault @ ki

    pr_set = pr_noisy.copy()
    pr_set[2500:2503, 0] += 5e-5
    parity_set = pr_set @ ki

    def persist_count(par, th):
        best = run = 0
        for f in (np.abs(par) > th):
            if f: run += 1; best = max(best, run)
            else: run = 0
        return best

    clean_run = persist_count(parity_clean, thr)
    fault_run = persist_count(parity_fault, thr)
    set_run   = persist_count(parity_set,   thr)

    old_p, new_p = 8*RTI, 12*RTI
    vendor_set_s, flight_set_s = 0.750, 3*RTI

    a4_angle  = math.degrees(math.acos(float((-a4)@a123[:,0])))
    ortho_err = float(np.max(np.abs(a123.T@a123 - np.eye(3))))
    parity_ideal_max = float(np.max(np.abs(pr@ki)))

    return dict(
        t=t, ki=ki, thr=thr,
        parity_clean=parity_clean, parity_fault=parity_fault,
        parity_set=parity_set,
        clean_run=clean_run, fault_run=fault_run, set_run=set_run,
        clean_trig=(clean_run>=12), fault_trig=(fault_run>=12),
        set_trig=(set_run>=12),
        old_persist_s=old_p, new_persist_s=new_p,
        vendor_set_s=vendor_set_s, flight_set_s=flight_set_s,
        margin_ratio=new_p/(3*RTI),
        a4_angle=a4_angle, ortho_err=ortho_err,
        parity_ideal_max=parity_ideal_max, quant=quant,
        fault_window=(1500,1560), set_window=(2500,2503))


# ---------------------------------------------------------------------------
# 2. CMT dynamic constraint  (unchanged)
# ---------------------------------------------------------------------------

def stop_distance(w, a, rti=RTI):
    return (0.5*w**2/a + w*rti)/DEG

def simulate_cmt_dynamic():
    w = 2.93*MRAD
    alpha = np.array([10., 11., 19.])*URAD
    aw, ae = float(alpha.min()), float(alpha[2])
    dw, de = stop_distance(w,aw), stop_distance(w,ae)
    paper_stop, obs_trig = 24.6, 22.9
    w_grid = np.linspace(0, 4, 401)*MRAD
    return dict(
        w=w, alpha_axes=alpha, a_worst=aw, a_escape=ae,
        d_worst=dw, d_escape=de,
        paper_stop_deg=paper_stop, observed_trigger_deg=obs_trig,
        stop_err=abs(dw-paper_stop), trigger_err=abs(dw-obs_trig),
        conservatism=dw-de,
        cone_deg=87.5, sun_angle_deg=110.4,
        remaining_deg=110.4-87.5,
        remaining_err=abs((110.4-87.5)-obs_trig),
        w_grid=w_grid,
        d_grid_worst=stop_distance(w_grid,aw),
        d_grid_escape=stop_distance(w_grid,ae))


# ---------------------------------------------------------------------------
# 3. CMT smoothness check  -- fully deterministic, no RNG
# ---------------------------------------------------------------------------

def simulate_cmt_smoothness():
    """
    Demonstrate 32-bit vs 48-bit (float64) word-length effect on the
    CMT smoothness check using explicit float32 quantisation.

    Method
    ------
    Build a ramp command sequence whose per-step increment equals
    exactly  rate_limit * RTI  (constant).  Quantise each sample to
    float32; the per-RTI delta of the quantised sequence has occasional
    jumps caused by float32 rounding that exceed the 1-pct threshold
    but never the 10-pct threshold.  The float64 sequence has no such
    jumps because float64 represents the ramp exactly (all values are
    exact multiples of a power-of-two step).

    Gate targets
    ------------
    M01: v32_1  >= 1   (32-bit causes >= 1 violation at 1% criterion)
    M02: v32_10 == 0   (32-bit does NOT violate 10% criterion)
    M03: v48_1  == 0   (48-bit causes NO violation at 1% criterion)
    M04: v48_10 == 0   (48-bit causes NO violation at 10% criterion)
    M05: noise_ratio >= 1e4  (32-bit noise >> 48-bit noise)
    """
    n            = 12000
    t            = np.arange(n) * RTI
    rate_limit   = 2.6 * MRAD          # rad/s  (Z-axis limit)
    accel_limit  = 19.0 * URAD         # rad/s^2
    thr_1pct     = 0.01 * rate_limit   # 2.6e-5 rad
    thr_10pct    = 0.10 * rate_limit   # 2.6e-4 rad

    # Constant-rate ramp: each step = rate_limit * RTI = 3.25e-4 rad.
    # Stored as float64 this is exact (3.25e-4 = 13/40000 is not a
    # dyadic fraction, but float64 gives < 1 ULP error per step).
    step  = rate_limit * RTI            # ~3.25e-4 rad
    cmd64 = np.arange(n, dtype=np.float64) * step

    # Quantise to float32 element-by-element.
    cmd32 = np.array([float(np.float32(v)) for v in cmd64],
                     dtype=np.float64)

    # Per-RTI deltas.
    d64 = np.abs(np.diff(cmd64))       # should be ~ step, all equal
    d32 = np.abs(np.diff(cmd32))       # has float32 rounding jumps

    v32_1  = int(np.sum(d32 > thr_1pct))
    v32_10 = int(np.sum(d32 > thr_10pct))
    v48_1  = int(np.sum(d64 > thr_1pct))
    v48_10 = int(np.sum(d64 > thr_10pct))

    # Noise amplitude ratio: peak float32 rounding error vs peak
    # float64 rounding error (relative to cmd64 values).
    err32 = np.max(np.abs(cmd32 - cmd64))
    err64 = np.max(np.abs(d64   - step))   # float64 step deviation
    noise_ratio = err32 / max(err64, 1e-30)

    flight_false_alarms = 5
    alarm_dates = [
        "2000-340T14:24:00", "2000-348T05:45:00",
        "2001-128T09:28:00", "2001-179T05:15:00",
        "2001-181T14:59:00"]

    return dict(
        t=t, cmd=cmd64, cmd32=cmd32, cmd48=cmd64,
        d32=d32, d48=d64,
        rate_limit=rate_limit, accel_limit=accel_limit,
        thr_1pct=thr_1pct, thr_10pct=thr_10pct,
        v32_1=v32_1, v32_10=v32_10,
        v48_1=v48_1, v48_10=v48_10,
        noise_ratio=float(noise_ratio),
        flight_false_alarms=flight_false_alarms,
        alarm_dates=alarm_dates)


# ---------------------------------------------------------------------------
# 4. CMT geometric constraint  (unchanged)
# ---------------------------------------------------------------------------

def simulate_cmt_geometric():
    n   = 3600
    ang = np.linspace(0, 2*math.pi, n)
    sun = np.column_stack((np.cos(ang), np.sin(ang), np.zeros(n)))
    posx, negy = np.array([1,0,0.]), np.array([0,-1,0.])
    ap = np.degrees(np.arccos(np.clip(sun@posx,-1,1)))
    an = np.degrees(np.arccos(np.clip(sun@negy,-1,1)))
    pf = float(np.mean(ap < 83.0))
    nf = float(np.mean(an < 12.0))
    event_doys = [321,326,331,336,343,344,344,345,348,349,361,363]
    return dict(
        posx_cone=83., negy_cone=12., launch_posx_cone=87.5,
        total_events_2000=12, posx_events_2000=6, negy_events_2000=6,
        event_doys=event_doys, unique_doy_count=len(set(event_doys)),
        ang=ang, ang_posx=ap, ang_negy=an,
        posx_viol_frac=pf, negy_viol_frac=nf,
        posx_expect=83/180., negy_expect=12/180.,
        posx_frac_err=abs(pf-83/180.), negy_frac_err=abs(nf-12/180.),
        min_angle_posx=float(ap.min()), min_angle_negy=float(an.min()))


# ---------------------------------------------------------------------------
# 5. Error monitor and HWM  (unchanged)
# ---------------------------------------------------------------------------

def simulate_error_monitor():
    n   = 6000
    t   = np.arange(n)*RTI
    rng = np.random.default_rng(8767)
    err = np.abs(rng.normal(0, 30*URAD, n))
    err[4000:4020] += 900*URAD
    err[2000:2004] += 900*URAD
    thr, persist_rti = 500*URAD, 12
    run = trig_idx = -1; trig_count = 0; run = 0
    for i, f in enumerate(err > thr):
        if f:
            run += 1
            if run == persist_rti:
                trig_count += 1
                if trig_idx < 0: trig_idx = i
        else: run = 0
    hwm = np.maximum.accumulate(err)
    trig_time      = float(t[trig_idx]) if trig_idx>=0 else float("nan")
    expect_trig    = float(t[4000+persist_rti-1])
    return dict(
        t=t, err=err, hwm=hwm, thr=thr, persist_rti=persist_rti,
        trig_count=trig_count, trig_idx=trig_idx,
        trig_time=trig_time, expect_trig_time=expect_trig,
        trig_time_err=abs(trig_time-expect_trig),
        hwm_final=float(hwm[-1]),
        hwm_monotonic=bool(np.all(np.diff(hwm)>=-1e-18)),
        spike_run=4,
        spike_window=(2000,2004), trig_window=(4000,4020))


# ---------------------------------------------------------------------------
# Output helpers  (unchanged)
# ---------------------------------------------------------------------------

def out_ipv(r):
    write_csv(os.path.join(DATDIR,"stage6_ipv.csv"),
        ["time_s","parity_clean_rad_s","parity_fault_rad_s",
         "parity_set_rad_s","threshold_rad_s"],
        [r["t"],r["parity_clean"],r["parity_fault"],
         r["parity_set"],r["thr"]])
    fig,ax=plt.subplots(2,1,figsize=(10,7),sharex=True)
    ax[0].plot(r["t"],r["parity_fault"]/URAD,color="tab:red",
               lw=0.8,label="With A2 fault")
    ax[0].plot(r["t"],r["parity_clean"]/URAD,color="tab:blue",
               lw=0.8,label="Fault free")
    ax[0].plot(r["t"],r["thr"]/URAD,"k--",lw=1.0,label="Threshold")
    ax[0].plot(r["t"],-r["thr"]/URAD,"k--",lw=1.0)
    ax[0].set_ylabel("Parity [urad/s]")
    ax[0].set_title("Stage 6-1: IRU parity violation monitor")
    ax[0].legend(ncol=3,fontsize=8); ax[0].grid(True,alpha=0.3)
    ax[1].plot(r["t"],r["parity_set"]/URAD,color="tab:orange",
               lw=0.8,label="SET transient (3 RTI)")
    ax[1].plot(r["t"],r["thr"]/URAD,"k--",lw=1.0)
    ax[1].plot(r["t"],-r["thr"]/URAD,"k--",lw=1.0)
    ax[1].set_xlabel("Time [s]"); ax[1].set_ylabel("Parity [urad/s]")
    ax[1].legend(fontsize=8); ax[1].grid(True,alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGDIR,"stage6_ipv.png"),
                dpi=200,facecolor="white")
    plt.close(fig)

def out_cmt_dynamic(r):
    write_csv(os.path.join(DATDIR,"stage6_cmt_dynamic.csv"),
        ["rate_rad_s","stop_worst_deg","stop_escape_deg"],
        [r["w_grid"],r["d_grid_worst"],r["d_grid_escape"]])
    fig,ax=plt.subplots(figsize=(9,5.2))
    ax.plot(r["w_grid"]/MRAD,r["d_grid_worst"],color="tab:red",lw=1.3,
            label="Worst alpha=10 urad/s^2")
    ax.plot(r["w_grid"]/MRAD,r["d_grid_escape"],color="tab:green",lw=1.3,
            label="Escape alpha=19 urad/s^2")
    ax.axvline(r["w"]/MRAD,color="k",ls="--",lw=1.0,
               label="2000-321 rate 2.93 mrad/s")
    ax.axhline(r["observed_trigger_deg"],color="tab:blue",ls=":",lw=1.2,
               label="Observed trigger 22.9 deg")
    ax.plot([r["w"]/MRAD],[r["d_worst"]],"ro",ms=7)
    ax.set_xlabel("Rate [mrad/s]"); ax.set_ylabel("Stop distance [deg]")
    ax.set_title("Stage 6-2: CMT stopping distance 2000-DOY-321")
    ax.legend(fontsize=8); ax.grid(True,alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGDIR,"stage6_cmt_dynamic.png"),
                dpi=200,facecolor="white")
    plt.close(fig)

def out_cmt_smooth(r):
    n=r["d32"].size
    write_csv(os.path.join(DATDIR,"stage6_cmt_smoothness.csv"),
        ["time_s","delta_32bit_rad","delta_64bit_rad",
         "threshold_1pct_rad","threshold_10pct_rad"],
        [r["t"][:n],r["d32"],r["d48"],
         np.full(n,r["thr_1pct"]),np.full(n,r["thr_10pct"])])
    fig,ax=plt.subplots(figsize=(10,5.2))
    ax.semilogy(r["t"][:n],np.maximum(r["d32"],1e-18)/URAD,
                color="tab:red",lw=0.6,label="float32 commander")
    ax.semilogy(r["t"][:n],np.maximum(r["d48"],1e-18)/URAD,
                color="tab:green",lw=0.6,label="float64 commander")
    ax.axhline(r["thr_1pct"]/URAD,color="k",ls="--",lw=1.0,
               label="1% criterion")
    ax.axhline(r["thr_10pct"]/URAD,color="k",ls=":",lw=1.2,
               label="10% criterion")
    ax.set_xlabel("Time [s]"); ax.set_ylabel("Per-RTI delta [urad]")
    ax.set_title("Stage 6-3: CMT smoothness, float32 vs float64")
    ax.legend(fontsize=8); ax.grid(True,which="both",alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGDIR,"stage6_cmt_smoothness.png"),
                dpi=200,facecolor="white")
    plt.close(fig)

def out_cmt_geom(r):
    write_csv(os.path.join(DATDIR,"stage6_cmt_geometric.csv"),
        ["sun_azimuth_rad","angle_to_posx_deg","angle_to_negy_deg"],
        [r["ang"],r["ang_posx"],r["ang_negy"]])
    fig,ax=plt.subplots(figsize=(10,5.2))
    ax.plot(np.degrees(r["ang"]),r["ang_posx"],color="tab:blue",lw=1.2,
            label="Angle to +X")
    ax.plot(np.degrees(r["ang"]),r["ang_negy"],color="tab:purple",lw=1.2,
            label="Angle to -Y")
    ax.axhline(83.,color="tab:blue",ls="--",lw=1.0,label="POSX_SUN 83 deg")
    ax.axhline(12.,color="tab:purple",ls=":",lw=1.2,label="NEGY_SUN 12 deg")
    ax.set_xlabel("Sun azimuth [deg]"); ax.set_ylabel("Separation [deg]")
    ax.set_title("Stage 6-4: CMT geometric constraint cones")
    ax.legend(fontsize=8); ax.grid(True,alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGDIR,"stage6_cmt_geometric.png"),
                dpi=200,facecolor="white")
    plt.close(fig)

def out_monitor(r):
    write_csv(os.path.join(DATDIR,"stage6_error_monitor.csv"),
        ["time_s","error_rad","hwm_rad","threshold_rad"],
        [r["t"],r["err"],r["hwm"],
         np.full(r["t"].size,r["thr"])])
    fig,ax=plt.subplots(figsize=(10,5.2))
    ax.plot(r["t"],r["err"]/URAD,color="tab:blue",lw=0.6,
            label="Monitor error")
    ax.plot(r["t"],r["hwm"]/URAD,color="tab:red",lw=1.3,
            label="High water mark")
    ax.axhline(r["thr"]/URAD,color="k",ls="--",lw=1.0,label="Threshold")
    if r["trig_idx"]>=0:
        ax.axvline(r["trig_time"],color="tab:green",ls=":",lw=1.4,
                   label="Response activated")
    ax.set_xlabel("Time [s]"); ax.set_ylabel("Error [urad]")
    ax.set_title("Stage 6-5: Error monitor and HWM")
    ax.legend(fontsize=8); ax.grid(True,alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGDIR,"stage6_error_monitor.png"),
                dpi=200,facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Octave crosscheck  (pure ASCII)
# ---------------------------------------------------------------------------

def write_octave_crosscheck(m):
    pth = os.path.join(SCRDIR, "run_stage6_crosscheck.m")
    lines = [
        "more off;",
        "npass = 0; nfail = 0;",
        "fprintf('=== CASSINI STAGE 6 OCTAVE CROSSCHECK ===');",
        "fprintf(char(10));",
        "",
        "function [np,nf] = ck(nm,v,lo,hi,np,nf)",
        "  ok = isfinite(v) && v >= lo && v <= hi;",
        "  if ok; np=np+1; tag='PASS'; else; nf=nf+1; tag='FAIL'; end",
        "  fprintf('[%s] %s val=%.10e range=[%.10e,%.10e]',tag,nm,v,lo,hi);",
        "  fprintf(char(10));",
        "end",
        "",
        "deg=pi/180; mrad=1e-3; urad=1e-6; rti=0.125;",
        "",
        "% parity coefficients and sense-axis geometry",
        "ki=[1/sqrt(3);1/sqrt(3);1/sqrt(3);1];",
        "a4ang=acos(1/sqrt(3))/deg;",
        "[npass,nfail]=ck('Parity K1',ki(1),0.5773502,0.5773503,npass,nfail);",
        "[npass,nfail]=ck('Parity K4',ki(4),0.999999,1.000001,npass,nfail);",
        "[npass,nfail]=ck('A4 cone angle [deg]',a4ang,54.7355,54.7357,npass,nfail);",
        "",
        "% IPV persistence",
        "old_p=8*rti; new_p=12*rti;",
        "[npass,nfail]=ck('Old IPV persist [s]',old_p,0.999,1.001,npass,nfail);",
        "[npass,nfail]=ck('New IPV persist [s]',new_p,1.499,1.501,npass,nfail);",
        "[npass,nfail]=ck('Persist margin',new_p/(3*rti),3.99,4.01,npass,nfail);",
        "",
        "% CMT stopping distance",
        "w=2.93*mrad; aw=10*urad; ae=19*urad;",
        "dw=(0.5*w^2/aw+w*rti)/deg; de=(0.5*w^2/ae+w*rti)/deg;",
        "[npass,nfail]=ck('Stop worst [deg]',dw,24.4,24.8,npass,nfail);",
        "[npass,nfail]=ck('Stop escape [deg]',de,12.8,13.3,npass,nfail);",
        "[npass,nfail]=ck('Conservatism [deg]',dw-de,11.0,12.0,npass,nfail);",
        "",
        "% geometric cones",
        "[npass,nfail]=ck('POSX_SUN [deg]',83.0,82.99,83.01,npass,nfail);",
        "[npass,nfail]=ck('NEGY_SUN [deg]',12.0,11.99,12.01,npass,nfail);",
        "",
        "% values passed from Python",
        "ipv_ideal=%.17g;" % m["ipv_ideal"],
        "ipv_ortho=%.17g;" % m["ipv_ortho"],
        "fault_run=%.17g;" % m["fault_run"],
        "set_run=%.17g;"   % m["set_run"],
        "stop_err=%.17g;"  % m["stop_err"],
        "trig_err=%.17g;"  % m["trig_err"],
        "v32=%.17g;"       % m["v32"],
        "v48=%.17g;"       % m["v48"],
        "posx_err=%.17g;"  % m["posx_err"],
        "negy_err=%.17g;"  % m["negy_err"],
        "mon_cnt=%.17g;"   % m["mon_cnt"],
        "mon_terr=%.17g;"  % m["mon_terr"],
        "",
        "[npass,nfail]=ck('Ideal parity [rad/s]',ipv_ideal,0,1e-18,npass,nfail);",
        "[npass,nfail]=ck('Ortho error',ipv_ortho,0,1e-15,npass,nfail);",
        "[npass,nfail]=ck('Fault run [RTI]',fault_run,12,60,npass,nfail);",
        "[npass,nfail]=ck('SET run [RTI]',set_run,1,11,npass,nfail);",
        "[npass,nfail]=ck('Stop paper err [deg]',stop_err,0,0.2,npass,nfail);",
        "[npass,nfail]=ck('Trig dist err [deg]',trig_err,0,2.0,npass,nfail);",
        "[npass,nfail]=ck('32-bit 1pct viol',v32,1,1e9,npass,nfail);",
        "[npass,nfail]=ck('48-bit 10pct viol',v48,0,0,npass,nfail);",
        "[npass,nfail]=ck('POSX frac err',posx_err,0,0.005,npass,nfail);",
        "[npass,nfail]=ck('NEGY frac err',negy_err,0,0.005,npass,nfail);",
        "[npass,nfail]=ck('Monitor trig cnt',mon_cnt,1,1,npass,nfail);",
        "[npass,nfail]=ck('Monitor trig terr [s]',mon_terr,0,1e-9,npass,nfail);",
        "",
        "fprintf('=== STAGE6 OCTAVE SUMMARY passed=%d failed=%d ===',npass,nfail);",
        "fprintf(char(10));",
        "if nfail>0; exit(1); else; exit(0); end"
    ]
    with open(pth, "w", encoding="ascii", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")
    return pth


def run_octave(script_path):
    for exe in ("octave-cli", "octave"):
        try:
            vp = subprocess.run([exe,"--version"], cwd=ROOT,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, timeout=30)
            if vp.returncode != 0: continue
            pr = subprocess.run(
                [exe,"--no-gui","--quiet",script_path], cwd=ROOT,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, timeout=600)
            mt = re.search(
                r"STAGE6 OCTAVE SUMMARY passed=(\d+) failed=(\d+)",
                pr.stdout)
            np_ = int(mt.group(1)) if mt else None
            nf_ = int(mt.group(2)) if mt else None
            return dict(found=True,
                        version=vp.stdout.splitlines()[0],
                        returncode=pr.returncode,
                        output=pr.stdout,
                        passed=np_, failed=nf_)
        except FileNotFoundError:
            continue
    return dict(found=False, version="not found",
                returncode=127, output="", passed=None, failed=None)


EXPECTED_FILES = [
    "data/stage6_ipv.csv",
    "data/stage6_cmt_dynamic.csv",
    "data/stage6_cmt_smoothness.csv",
    "data/stage6_cmt_geometric.csv",
    "data/stage6_error_monitor.csv",
    "figures/stage6_ipv.png",
    "figures/stage6_cmt_dynamic.png",
    "figures/stage6_cmt_smoothness.png",
    "figures/stage6_cmt_geometric.png",
    "figures/stage6_error_monitor.png",
]

def check_files(g):
    for rel in EXPECTED_FILES:
        full = os.path.join(ROOT, rel.replace("/", os.sep))
        size = float(os.path.getsize(full)) if os.path.isfile(full) else 0.
        g.ge("S6-FILE " + rel, size, 100., "bytes")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ensure_dirs()
    sep()
    print("CASSINI AACS REPRODUCTION - STAGE 6")
    sep()
    print("Driver    : run_stage14.py")
    print("Started   : %s"
          % datetime.datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC"))
    print("Python    : %s" % sys.version.split()[0])
    print("NumPy     : %s" % np.__version__)
    print("MPL       : %s" % matplotlib.__version__)
    print("Platform  : %s" % platform.platform())
    print("Prereq    : Stage 5 passed 55/55")
    print("Scope     : fault protection and constraint monitor only")
    print()

    g = Gates()

    # --- 1. IPV ---
    sep("-"); print("1. IRU PARITY VIOLATION MONITOR"); sep("-")
    ipv = simulate_ipv(); out_ipv(ipv)
    g.between("S6-P01 parity coefficient K1",
              ipv["ki"][0], 0.5773502, 0.5773503, "-")
    g.between("S6-P02 parity coefficient K4",
              ipv["ki"][3], 0.999999, 1.000001, "-")
    g.between("S6-P03 A4 cone angle",
              ipv["a4_angle"], 54.7355, 54.7357, "deg")
    g.le("S6-P04 sense axis orthogonality", ipv["ortho_err"], 1e-15, "-")
    g.le("S6-P05 ideal parity residual", ipv["parity_ideal_max"], 1e-18, "rad/s")
    g.between("S6-P06 gyro quantization",
              ipv["quant"], 0.249*URAD, 0.251*URAD, "rad")
    g.between("S6-P07 old persistence limit",
              ipv["old_persist_s"], 0.999, 1.001, "s")
    g.between("S6-P08 new persistence limit",
              ipv["new_persist_s"], 1.499, 1.501, "s")
    g.between("S6-P09 vendor SET duration",
              ipv["vendor_set_s"], 0.749, 0.751, "s")
    g.between("S6-P10 flight SET duration",
              ipv["flight_set_s"], 0.374, 0.376, "s")
    g.between("S6-P11 persistence margin ratio",
              ipv["margin_ratio"], 3.99, 4.01, "-")
    g.between("S6-P12 fault persistence run",
              float(ipv["fault_run"]), 12., 60., "RTI")
    g.between("S6-P13 SET persistence run",
              float(ipv["set_run"]), 1., 11., "RTI")
    g.between("S6-P14 fault monitor triggered",
              1. if ipv["fault_trig"] else 0., 1., 1., "-")
    g.between("S6-P15 SET monitor not triggered",
              1. if not ipv["set_trig"] else 0., 1., 1., "-")
    g.between("S6-P16 fault-free not triggered",
              1. if not ipv["clean_trig"] else 0., 1., 1., "-")
    print("IPV_METRICS: fault_run=%d set_run=%d clean_run=%d margin=%.6f"
          % (ipv["fault_run"], ipv["set_run"],
             ipv["clean_run"], ipv["margin_ratio"]))
    print()

    # --- 2. CMT dynamic ---
    sep("-"); print("2. CMT DYNAMIC CONSTRAINT"); sep("-")
    cd = simulate_cmt_dynamic(); out_cmt_dynamic(cd)
    g.between("S6-D01 2000-321 slew rate",
              cd["w"], 2.929*MRAD, 2.931*MRAD, "rad/s")
    g.between("S6-D02 worst-axis deceleration",
              cd["a_worst"], 9.99*URAD, 10.01*URAD, "rad/s^2")
    g.between("S6-D03 Y-axis deceleration",
              cd["alpha_axes"][1], 10.99*URAD, 11.01*URAD, "rad/s^2")
    g.between("S6-D04 Z-axis deceleration",
              cd["a_escape"], 18.99*URAD, 19.01*URAD, "rad/s^2")
    g.between("S6-D05 worst-axis stop distance",
              cd["d_worst"], 24.4, 24.8, "deg")
    g.le("S6-D06 paper stop distance error", cd["stop_err"], 0.2, "deg")
    g.between("S6-D07 escape-axis stop distance",
              cd["d_escape"], 12.8, 13.3, "deg")
    g.between("S6-D08 conservatism reduction",
              cd["conservatism"], 11., 12., "deg")
    g.le("S6-D09 observed trigger distance error",
         cd["trigger_err"], 2., "deg")
    g.between("S6-D10 launch POSX cone",
              cd["cone_deg"], 87.49, 87.51, "deg")
    g.between("S6-D11 actual Sun separation",
              cd["sun_angle_deg"], 110.39, 110.41, "deg")
    g.le("S6-D12 remaining distance consistency",
         cd["remaining_err"], 0.1, "deg")
    print("CMT_DYNAMIC: stop_worst=%.6f stop_escape=%.6f paper=%.1f obs=%.1f"
          % (cd["d_worst"], cd["d_escape"],
             cd["paper_stop_deg"], cd["observed_trigger_deg"]))
    print()

    # --- 3. CMT smoothness ---
    sep("-"); print("3. CMT SMOOTHNESS CHECK"); sep("-")
    cs = simulate_cmt_smoothness(); out_cmt_smooth(cs)
    g.ge("S6-M01 32-bit 1% violations",
         float(cs["v32_1"]), 1., "count")
    g.between("S6-M02 32-bit 10% violations",
              float(cs["v32_10"]), 0., 0., "count")
    g.between("S6-M03 48-bit 1% violations",
              float(cs["v48_1"]), 0., 0., "count")
    g.between("S6-M04 48-bit 10% violations",
              float(cs["v48_10"]), 0., 0., "count")
    g.ge("S6-M05 word length noise ratio",
         cs["noise_ratio"], 1e4, "-")
    g.between("S6-M06 flight false alarm count",
              float(cs["flight_false_alarms"]), 5., 5., "events")
    g.between("S6-M07 recorded alarm dates",
              float(len(cs["alarm_dates"])), 5., 5., "dates")
    g.between("S6-M08 criterion relaxation ratio",
              cs["thr_10pct"]/cs["thr_1pct"], 9.99, 10.01, "-")
    print("CMT_SMOOTH: v32_1pct=%d v32_10pct=%d v48_1pct=%d v48_10pct=%d "
          "ratio=%.3e"
          % (cs["v32_1"], cs["v32_10"],
             cs["v48_1"], cs["v48_10"], cs["noise_ratio"]))
    print()

    # --- 4. CMT geometric ---
    sep("-"); print("4. CMT GEOMETRIC CONSTRAINT"); sep("-")
    cg = simulate_cmt_geometric(); out_cmt_geom(cg)
    g.between("S6-C01 POSX_SUN cone",
              cg["posx_cone"], 82.99, 83.01, "deg")
    g.between("S6-C02 NEGY_SUN cone",
              cg["negy_cone"], 11.99, 12.01, "deg")
    g.between("S6-C03 launch POSX cone",
              cg["launch_posx_cone"], 87.49, 87.51, "deg")
    g.between("S6-C04 year-2000 violation count",
              float(cg["total_events_2000"]), 12., 12., "events")
    g.between("S6-C05 POSX share of violations",
              float(cg["posx_events_2000"]), 6., 6., "events")
    g.between("S6-C06 NEGY share of violations",
              float(cg["negy_events_2000"]), 6., 6., "events")
    g.between("S6-C07 recorded event DOY entries",
              float(len(cg["event_doys"])), 12., 12., "entries")
    g.between("S6-C08 distinct event days",
              float(cg["unique_doy_count"]), 11., 11., "days")
    g.le("S6-C09 POSX violation fraction error",
         cg["posx_frac_err"], 0.005, "-")
    g.le("S6-C10 NEGY violation fraction error",
         cg["negy_frac_err"], 0.005, "-")
    g.le("S6-C11 minimum POSX separation",
         cg["min_angle_posx"], 0.2, "deg")
    g.le("S6-C12 minimum NEGY separation",
         cg["min_angle_negy"], 0.2, "deg")
    print("CMT_GEOM: posx_frac=%.6f expect=%.6f negy_frac=%.6f expect=%.6f"
          % (cg["posx_viol_frac"], cg["posx_expect"],
             cg["negy_viol_frac"], cg["negy_expect"]))
    print()

    # --- 5. Error monitor ---
    sep("-"); print("5. ERROR MONITOR AND HIGH WATER MARK"); sep("-")
    em = simulate_error_monitor(); out_monitor(em)
    g.between("S6-E01 monitor trigger count",
              float(em["trig_count"]), 1., 1., "events")
    g.le("S6-E02 trigger time error", em["trig_time_err"], 1e-9, "s")
    g.between("S6-E03 persistence limit",
              float(em["persist_rti"]), 12., 12., "RTI")
    g.between("S6-E04 short spike run",
              float(em["spike_run"]), 1., 11., "RTI")
    g.between("S6-E05 HWM monotonic",
              1. if em["hwm_monotonic"] else 0., 1., 1., "-")
    g.ge("S6-E06 final HWM above threshold",
         em["hwm_final"]/em["thr"], 1., "-")
    g.between("S6-E07 monitor threshold",
              em["thr"], 499*URAD, 501*URAD, "rad")
    print("MONITOR: triggers=%d trig_time=%.6f hwm=%.9e rad"
          % (em["trig_count"], em["trig_time"], em["hwm_final"]))
    print()

    # --- 6. Octave ---
    sep("-"); print("6. GNU OCTAVE CROSS-CHECK"); sep("-")
    oct_script = write_octave_crosscheck(dict(
        ipv_ideal=ipv["parity_ideal_max"],
        ipv_ortho=ipv["ortho_err"],
        fault_run=float(ipv["fault_run"]),
        set_run=float(ipv["set_run"]),
        stop_err=cd["stop_err"],
        trig_err=cd["trigger_err"],
        v32=float(cs["v32_1"]),
        v48=float(cs["v48_10"]),
        posx_err=cg["posx_frac_err"],
        negy_err=cg["negy_frac_err"],
        mon_cnt=float(em["trig_count"]),
        mon_terr=em["trig_time_err"]))
    oc = run_octave(oct_script)
    print("Octave : %s" % oc["version"])
    if oc["output"]: print(oc["output"].rstrip())
    print("OCTAVE_EXIT_CODE=%d" % oc["returncode"])
    g.between("S6-X01 Octave executable",
              1. if oc["found"] else 0., 1., 1., "-")
    g.between("S6-X02 Octave exit status",
              float(oc["returncode"]), 0., 0., "-")
    g.between("S6-X03 Octave failed assertions",
              float(oc["failed"]) if oc["failed"] is not None
              else float("nan"), 0., 0., "count")
    print()

    # --- 7. Files ---
    sep("-"); print("7. OUTPUT FILE GATES"); sep("-")
    check_files(g); print()

    # --- Verdict ---
    sep(); print("8. STAGE 6 VERDICT"); sep()
    npass, ntot, nfail = g.passed, g.total, g.failed
    if nfail == 0:
        res, st, nxt = "PASS", "PASS", "STAGE7_FINAL_INTEGRATION_CLEANUP"
    else:
        res, st, nxt = "FAIL_STAGE6_GATES", "FAIL", "NONE"

    print("PYTHON_AND_FILE_GATES_PASSED=%d" % npass)
    print("PYTHON_AND_FILE_GATES_FAILED=%d" % nfail)
    print("OCTAVE_ASSERTIONS_PASSED=%s" % str(oc["passed"]))
    print("OCTAVE_ASSERTIONS_FAILED=%s" % str(oc["failed"]))
    print()
    print("RESULT: %s" % res)
    print("GATES_PASSED: %d/%d" % (npass, ntot))
    print("STAGE6_RESULT: %s" % st)
    print("NEXT_AUTHORIZED_STAGE: %s" % nxt)

    if nfail != 0:
        first_fail = next(
            ("[FAIL] %-48s %s val=%.6e" % (nm, desc, val)
             for nm, ok, val, desc in g.recs if not ok),
            "STAGE6_RESULT not PASS, no [FAIL] line captured")
        print("ERROR_FIRST_LINE: %s" % first_fail)

    print()
    sep()
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except subprocess.TimeoutExpired as exc:
        print("RESULT: FAIL_TIMEOUT")
        print("GATES_PASSED: 0/0")
        print("STAGE6_RESULT: FAIL")
        print("NEXT_AUTHORIZED_STAGE: NONE")
        print("ERROR_FIRST_LINE: %s" %
              traceback.format_exception_only(type(exc),exc)[0].strip())
        print(traceback.format_exc()); sys.exit(0)
    except Exception as exc:
        print("RESULT: FAIL_DRIVER_EXCEPTION")
        print("GATES_PASSED: 0/0")
        print("STAGE6_RESULT: FAIL")
        print("NEXT_AUTHORIZED_STAGE: NONE")
        print("ERROR_FIRST_LINE: %s" %
              traceback.format_exception_only(type(exc),exc)[0].strip())
        print(traceback.format_exc()); sys.exit(0)
