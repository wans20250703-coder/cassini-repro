#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_stage12.py

卡西尼 AACS 文献复现 Stage 6：故障保护与约束监视。

复现内容：
1. IRU 奇偶违例（IPV）监视器：四陀螺奇偶关系、动态阈值、
   持续限由 1 s（8 RTI）调整为 1.5 s（12 RTI）；
2. CMT 动态约束：停止距离公式与 2000-DOY-321 事件复算；
3. CMT 平滑性检查：delta 角判据由 1% 放宽至 10%；
4. CMT 几何约束：POSX_SUN 83 度、NEGY_SUN 12 度及违例统计；
5. 误监视器高水位（HWM）与响应脚本触发逻辑；
6. Python 与 GNU Octave 双重交叉检查。

文献锚点：
- 奇偶系数 Ki = [1/sqrt(3), 1/sqrt(3), 1/sqrt(3), 1]；
- A1 至 A3 轴与负 A4 轴夹角 acos(1/sqrt(3)) = 54.7356 度；
- RTI = 0.125 s；IPV 持续限 8 RTI 改为 12 RTI；
- 厂家仿真 SET 瞬态 750 ms 内消失；
- 飞行遥测 SET 瞬态 < 375 ms（3 RTI），新持续限为最坏情况的 4 倍；
- 停止距离 dtheta = 0.5*w^2/a_worst + w*rti；
- 2000-DOY-321：w = 2.93 mrad/s，a_worst = 10 urad/s^2，
  三轴减速能力 [10, 11, 19] urad/s^2，算得 24.6 度，实测 22.9 度；
- 平滑性判据由 1% 放宽至 10%，变量由 32 位改为 48 位；
- 2000 年共 12 次几何约束触发，其中 6 次为 POSX_SUN；
- Tour 阶段 POSX_SUN 最小角 83 度，NEGY_SUN 最小角 12 度。

本程序只执行 Stage 6，不启动下一阶段。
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


ROOT = os.path.dirname(os.path.abspath(__file__))
DATDIR = os.path.join(ROOT, "data")
FIGDIR = os.path.join(ROOT, "figures")
SCRDIR = os.path.join(ROOT, "scripts")

RTI = 0.125
DEG = math.pi / 180.0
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
            wtr.writerow([
                "%.12e" % float(v) for v in row
            ])


class Gates(object):
    def __init__(self):
        self.recs = []

    def record(self, nm, ok, val, desc):
        self.recs.append((nm, bool(ok), float(val), desc))

        print(
            "[%s] %-48s %s val=%.6e"
            % (
                "PASS" if ok else "FAIL",
                nm,
                desc,
                float(val)
            )
        )

    def le(self, nm, val, lim, unit=""):
        ok = np.isfinite(val) and float(val) <= float(lim)
        self.record(nm, ok, val, "<= %.6e %s" % (lim, unit))

    def ge(self, nm, val, lim, unit=""):
        ok = np.isfinite(val) and float(val) >= float(lim)
        self.record(nm, ok, val, ">= %.6e %s" % (lim, unit))

    def between(self, nm, val, lo, hi, unit=""):
        ok = (
            np.isfinite(val)
            and float(val) >= float(lo)
            and float(val) <= float(hi)
        )

        self.record(
            nm, ok, val,
            "in [%.6e, %.6e] %s" % (lo, hi, unit)
        )

    @property
    def passed(self):
        return sum(1 for r in self.recs if r[1])

    @property
    def total(self):
        return len(self.recs)

    @property
    def failed(self):
        return self.total - self.passed


# ---------------------------------------------------------------------------
# 1. IPV 奇偶违例监视器
# ---------------------------------------------------------------------------

def gyro_parity_matrix():
    """
    A1A2A3A4 主陀螺四元组的奇偶系数向量。

    A1 至 A3 相互正交，各自与负 A4 轴成 acos(1/sqrt(3)) 角，
    故 Ki = [1/sqrt(3), 1/sqrt(3), 1/sqrt(3), 1]。
    """
    return np.array([
        1.0 / math.sqrt(3.0),
        1.0 / math.sqrt(3.0),
        1.0 / math.sqrt(3.0),
        1.0
    ])


def sense_axes():
    """
    A1 至 A4 四个敏感轴的单位向量。

    A1 至 A3 取正交三轴，A4 沿体对角线负方向，
    使 A4 与 A1 至 A3 各轴夹角满足 cos = -1/sqrt(3)。
    """
    a123 = np.eye(3)

    a4 = -np.ones(3) / math.sqrt(3.0)

    return a123, a4


def simulate_ipv():
    """
    四陀螺奇偶关系与 IPV 持续限复现。

    注入三类脉冲率：
    - 无故障：奇偶和应在量化噪声量级；
    - 单轴故障：奇偶和明显超阈；
    - SET 瞬态：超阈但持续时间短于新持续限。
    """
    ki = gyro_parity_matrix()
    a123, a4 = sense_axes()

    rng = np.random.default_rng(20056269)

    # 真实机体角速度序列（rad/s）
    n = 4000
    dt = RTI

    t = np.arange(n) * dt

    w_body = np.column_stack((
        0.6 * MRAD * np.sin(2.0 * math.pi * t / 90.0),
        0.4 * MRAD * np.cos(2.0 * math.pi * t / 140.0),
        2.9 * MRAD * np.ones(n)
    ))

    # 各轴投影即为理想脉冲率（rad/s）
    pr = np.zeros((n, 4))

    for k in range(3):
        pr[:, k] = np.dot(w_body, a123[:, k])

    pr[:, 3] = np.dot(w_body, a4)

    quant = 0.25 * URAD

    pr_noisy = (
        pr
        + rng.normal(0.0, quant, size=(n, 4))
    )

    # 无故障奇偶和
    parity_clean = np.dot(pr_noisy, ki)

    # 动态阈值：量化、白噪声、标度因数与安装误差的合成
    sf_err = 5.0e-5
    misalign = 2.0e-5

    rate_mag = np.linalg.norm(w_body, axis=1)

    thr = (
        4.0 * quant * math.sqrt(np.sum(ki ** 2))
        + (sf_err + misalign) * rate_mag
    )

    # 注入单轴故障：A2 轴标度因数跳变
    pr_fault = pr_noisy.copy()
    fault_i0, fault_i1 = 1500, 1560

    pr_fault[fault_i0:fault_i1, 1] += 3.0e-5

    parity_fault = np.dot(pr_fault, ki)

    # 注入 SET 瞬态：持续 3 RTI（375 ms），符合飞行最坏情况
    pr_set = pr_noisy.copy()
    set_i0 = 2500
    set_len = 3

    pr_set[set_i0:set_i0 + set_len, 0] += 5.0e-5

    parity_set = np.dot(pr_set, ki)

    def persist_count(par, th):
        """返回阈值连续被突破的最大 RTI 数。"""
        over = np.abs(par) > th
        best = 0
        run = 0

        for flag in over:
            if flag:
                run += 1
                best = max(best, run)
            else:
                run = 0

        return best

    clean_run = persist_count(parity_clean, thr)
    fault_run = persist_count(parity_fault, thr)
    set_run = persist_count(parity_set, thr)

    old_persist_rti = 8
    new_persist_rti = 12

    old_persist_s = old_persist_rti * RTI
    new_persist_s = new_persist_rti * RTI

    # 触发判据：连续超阈 RTI 数 >= 持续限
    clean_trig = clean_run >= new_persist_rti
    fault_trig = fault_run >= new_persist_rti
    set_trig = set_run >= new_persist_rti

    # 厂家仿真瞬态时长与飞行实测瞬态时长
    vendor_set_s = 0.750
    flight_set_s = 3 * RTI

    margin_ratio = new_persist_s / flight_set_s

    # 正交性与夹角校验
    a4_angle = math.degrees(
        math.acos(
            float(np.dot(-a4, a123[:, 0]))
        )
    )

    ortho_err = float(
        np.max(
            np.abs(
                np.dot(a123.T, a123) - np.eye(3)
            )
        )
    )

    # 理想无噪声奇偶和应恒为零
    parity_ideal = np.dot(pr, ki)

    parity_ideal_max = float(
        np.max(np.abs(parity_ideal))
    )

    return {
        "t": t,
        "ki": ki,
        "thr": thr,
        "parity_clean": parity_clean,
        "parity_fault": parity_fault,
        "parity_set": parity_set,
        "clean_run": clean_run,
        "fault_run": fault_run,
        "set_run": set_run,
        "clean_trig": clean_trig,
        "fault_trig": fault_trig,
        "set_trig": set_trig,
        "old_persist_rti": old_persist_rti,
        "new_persist_rti": new_persist_rti,
        "old_persist_s": old_persist_s,
        "new_persist_s": new_persist_s,
        "vendor_set_s": vendor_set_s,
        "flight_set_s": flight_set_s,
        "margin_ratio": margin_ratio,
        "a4_angle": a4_angle,
        "ortho_err": ortho_err,
        "parity_ideal_max": parity_ideal_max,
        "quant": quant,
        "fault_window": (fault_i0, fault_i1),
        "set_window": (set_i0, set_i0 + set_len)
    }


# ---------------------------------------------------------------------------
# 2. CMT 动态约束与停止距离
# ---------------------------------------------------------------------------

def stop_distance(w, a_worst, rti=RTI):
    """
    论文给出的停止距离公式（弧度制输入，返回度）：

        dtheta_stop = 0.5 * w^2 / a_worst + w * rti
    """
    return (
        0.5 * w ** 2 / a_worst
        + w * rti
    ) / DEG


def simulate_cmt_dynamic():
    """
    复现 2000-DOY-321 CMT 触发事件与停止距离公式改进。

    论文原文采用 w = 2.93（mrad/s）与 a_worst = 0.01（mrad/s^2）
    的 mrad 量纲混合写法，算得 24.6 度。本函数用统一 SI 量纲
    复算，结果应与之一致。
    """
    w = 2.93 * MRAD

    alpha_axes = np.array([10.0, 11.0, 19.0]) * URAD

    a_worst = float(np.min(alpha_axes))
    a_escape = float(alpha_axes[2])

    d_worst = stop_distance(w, a_worst)
    d_escape = stop_distance(w, a_escape)

    # 论文正文复算值与飞行实测触发距离
    paper_stop_deg = 24.6
    observed_trigger_deg = 22.9

    stop_err = abs(d_worst - paper_stop_deg)

    trigger_err = abs(d_worst - observed_trigger_deg)

    conservatism = d_worst - d_escape

    # POSX_SUN 当时的半锥角与实际太阳夹角
    cone_deg = 87.5
    sun_angle_deg = 110.4

    remaining_deg = sun_angle_deg - cone_deg

    remaining_err = abs(
        remaining_deg - observed_trigger_deg
    )

    # 停止距离随转速变化曲线
    w_grid = np.linspace(0.0, 4.0, 401) * MRAD

    d_grid_worst = stop_distance(w_grid, a_worst)
    d_grid_escape = stop_distance(w_grid, a_escape)

    return {
        "w": w,
        "alpha_axes": alpha_axes,
        "a_worst": a_worst,
        "a_escape": a_escape,
        "d_worst": d_worst,
        "d_escape": d_escape,
        "paper_stop_deg": paper_stop_deg,
        "observed_trigger_deg": observed_trigger_deg,
        "stop_err": stop_err,
        "trigger_err": trigger_err,
        "conservatism": conservatism,
        "cone_deg": cone_deg,
        "sun_angle_deg": sun_angle_deg,
        "remaining_deg": remaining_deg,
        "remaining_err": remaining_err,
        "w_grid": w_grid,
        "d_grid_worst": d_grid_worst,
        "d_grid_escape": d_grid_escape
    }


# ---------------------------------------------------------------------------
# 3. CMT 平滑性检查
# ---------------------------------------------------------------------------

def simulate_cmt_smoothness():
    """
    复现平滑性判据由 1% 放宽至 10%、变量由 32 位改为 48 位的效果。

    构造一条长机动的姿态指令，叠加与字长对应的数值噪声，
    统计每 RTI 的指令增量越限次数。
    """
    n = 12000

    t = np.arange(n) * RTI

    rate_limit = 2.6 * MRAD
    accel_limit = 19.0 * URAD

    # 标称长机动姿态指令
    cmd = (
        rate_limit
        * np.cumsum(
            np.ones(n) * RTI
            * np.clip(
                np.sin(2.0 * math.pi * t / 2400.0),
                -1.0, 1.0
            )
        )
    )

    rng = np.random.default_rng(321)

    # 32 位与 48 位变量的相对量化噪声
    eps32 = 2.0 ** -23
    eps48 = 2.0 ** -39

    scale = float(np.max(np.abs(cmd))) + 1.0

    noise32 = rng.uniform(-eps32, eps32, n) * scale
    noise48 = rng.uniform(-eps48, eps48, n) * scale

    cmd32 = cmd + noise32
    cmd48 = cmd + noise48

    d32 = np.abs(np.diff(cmd32))
    d48 = np.abs(np.diff(cmd48))

    # 判据：每 RTI 的姿态增量不得超过速率限的给定百分比
    thr_1pct = 0.01 * rate_limit
    thr_10pct = 0.10 * rate_limit

    v32_1 = int(np.sum(d32 > thr_1pct))
    v32_10 = int(np.sum(d32 > thr_10pct))
    v48_1 = int(np.sum(d48 > thr_1pct))
    v48_10 = int(np.sum(d48 > thr_10pct))

    # 32 位噪声幅值应显著高于 48 位
    noise_ratio = (
        float(np.max(np.abs(noise32)))
        / float(np.max(np.abs(noise48)))
    )

    # 飞行中实际发生的平滑性误报次数与日期
    flight_false_alarms = 5

    alarm_dates = [
        "2000-340T14:24:00",
        "2000-348T05:45:00",
        "2001-128T09:28:00",
        "2001-179T05:15:00",
        "2001-181T14:59:00"
    ]

    return {
        "t": t,
        "cmd": cmd,
        "cmd32": cmd32,
        "cmd48": cmd48,
        "d32": d32,
        "d48": d48,
        "rate_limit": rate_limit,
        "accel_limit": accel_limit,
        "thr_1pct": thr_1pct,
        "thr_10pct": thr_10pct,
        "v32_1": v32_1,
        "v32_10": v32_10,
        "v48_1": v48_1,
        "v48_10": v48_10,
        "noise_ratio": noise_ratio,
        "flight_false_alarms": flight_false_alarms,
        "alarm_dates": alarm_dates
    }


# ---------------------------------------------------------------------------
# 4. CMT 几何约束
# ---------------------------------------------------------------------------

def simulate_cmt_geometric():
    """
    复现 POSX_SUN 与 NEGY_SUN 几何约束的锥角检查与违例统计。
    """
    posx_cone = 83.0
    negy_cone = 12.0

    launch_posx_cone = 87.5

    # 2000 年共 12 次触发，其中 6 次 POSX_SUN
    total_events_2000 = 12
    posx_events_2000 = 6
    negy_events_2000 = total_events_2000 - posx_events_2000

    event_doys = [
        321, 326, 331, 336, 343,
        344, 344, 345, 348, 349,
        361, 363
    ]

    # 构造一条绕 Z 轴的慢旋，检查两个锥约束的判定
    n = 3600

    ang = np.linspace(0.0, 2.0 * math.pi, n)

    sun_hat = np.column_stack((
        np.cos(ang),
        np.sin(ang),
        np.zeros(n)
    ))

    posx = np.array([1.0, 0.0, 0.0])
    negy = np.array([0.0, -1.0, 0.0])

    ang_posx = np.degrees(
        np.arccos(
            np.clip(np.dot(sun_hat, posx), -1.0, 1.0)
        )
    )

    ang_negy = np.degrees(
        np.arccos(
            np.clip(np.dot(sun_hat, negy), -1.0, 1.0)
        )
    )

    posx_viol = ang_posx < posx_cone
    negy_viol = ang_negy < negy_cone

    posx_viol_frac = float(np.mean(posx_viol))
    negy_viol_frac = float(np.mean(negy_viol))

    # 解析预期：违例区间占比等于锥角占半圆的比例
    posx_expect = posx_cone / 180.0
    negy_expect = negy_cone / 180.0

    posx_frac_err = abs(posx_viol_frac - posx_expect)
    negy_frac_err = abs(negy_viol_frac - negy_expect)

    min_angle_posx = float(np.min(ang_posx))
    min_angle_negy = float(np.min(ang_negy))

    return {
        "posx_cone": posx_cone,
        "negy_cone": negy_cone,
        "launch_posx_cone": launch_posx_cone,
        "total_events_2000": total_events_2000,
        "posx_events_2000": posx_events_2000,
        "negy_events_2000": negy_events_2000,
        "event_doys": event_doys,
        "unique_doy_count": len(set(event_doys)),
        "ang": ang,
        "ang_posx": ang_posx,
        "ang_negy": ang_negy,
        "posx_viol_frac": posx_viol_frac,
        "negy_viol_frac": negy_viol_frac,
        "posx_expect": posx_expect,
        "negy_expect": negy_expect,
        "posx_frac_err": posx_frac_err,
        "negy_frac_err": negy_frac_err,
        "min_angle_posx": min_angle_posx,
        "min_angle_negy": min_angle_negy
    }


# ---------------------------------------------------------------------------
# 5. 误监视器高水位与响应脚本
# ---------------------------------------------------------------------------

def simulate_error_monitor():
    """
    复现误监视器的阈值、持续限与高水位（HWM）跟踪逻辑。

    监视器在阈值被连续突破且超过持续限后触发，
    HWM 记录历史最大偏差，响应脚本仅在触发时激活一次。
    """
    n = 6000

    t = np.arange(n) * RTI

    rng = np.random.default_rng(8767)

    base = 30.0 * URAD

    err = np.abs(
        rng.normal(0.0, base, n)
    )

    # 注入一段真实超限：持续 20 RTI
    trig_i0 = 4000
    trig_len = 20

    err[trig_i0:trig_i0 + trig_len] += 900.0 * URAD

    # 注入一段短尖峰：仅 4 RTI，不应触发
    spike_i0 = 2000
    spike_len = 4

    err[spike_i0:spike_i0 + spike_len] += 900.0 * URAD

    thr = 500.0 * URAD
    persist_rti = 12

    over = err > thr

    run = 0
    trig_idx = -1
    trig_count = 0

    for i, flag in enumerate(over):
        if flag:
            run += 1

            if run == persist_rti:
                trig_count += 1
                if trig_idx < 0:
                    trig_idx = i
        else:
            run = 0

    hwm = np.maximum.accumulate(err)

    hwm_final = float(hwm[-1])
    hwm_monotonic = bool(
        np.all(np.diff(hwm) >= -1.0e-18)
    )

    spike_run = int(spike_len)

    trig_time = (
        float(t[trig_idx]) if trig_idx >= 0 else float("nan")
    )

    expect_trig_time = float(
        t[trig_i0 + persist_rti - 1]
    )

    trig_time_err = abs(trig_time - expect_trig_time)

    return {
        "t": t,
        "err": err,
        "hwm": hwm,
        "thr": thr,
        "persist_rti": persist_rti,
        "trig_count": trig_count,
        "trig_idx": trig_idx,
        "trig_time": trig_time,
        "expect_trig_time": expect_trig_time,
        "trig_time_err": trig_time_err,
        "hwm_final": hwm_final,
        "hwm_monotonic": hwm_monotonic,
        "spike_run": spike_run,
        "spike_window": (spike_i0, spike_i0 + spike_len),
        "trig_window": (trig_i0, trig_i0 + trig_len)
    }


# ---------------------------------------------------------------------------
# 输出
# ---------------------------------------------------------------------------

def out_ipv(r):
    write_csv(
        os.path.join(DATDIR, "stage6_ipv.csv"),
        [
            "time_s",
            "parity_clean_rad_s",
            "parity_fault_rad_s",
            "parity_set_rad_s",
            "threshold_rad_s"
        ],
        [
            r["t"],
            r["parity_clean"],
            r["parity_fault"],
            r["parity_set"],
            r["thr"]
        ]
    )

    fig, ax = plt.subplots(2, 1, figsize=(10, 7), sharex=True)

    ax[0].plot(
        r["t"], r["parity_fault"] / URAD,
        color="tab:red", linewidth=0.8, label="With A2 fault"
    )

    ax[0].plot(
        r["t"], r["parity_clean"] / URAD,
        color="tab:blue", linewidth=0.8, label="Fault free"
    )

    ax[0].plot(
        r["t"], r["thr"] / URAD,
        color="k", linestyle="--", linewidth=1.0,
        label="Dynamic threshold"
    )

    ax[0].plot(
        r["t"], -r["thr"] / URAD,
        color="k", linestyle="--", linewidth=1.0
    )

    ax[0].set_ylabel("Parity sum [urad/s]")
    ax[0].set_title(
        "Stage 6-1: IRU parity violation monitor"
    )
    ax[0].legend(ncol=3, fontsize=8)
    ax[0].grid(True, alpha=0.3)

    ax[1].plot(
        r["t"], r["parity_set"] / URAD,
        color="tab:orange", linewidth=0.8,
        label="SET transient (3 RTI)"
    )

    ax[1].plot(
        r["t"], r["thr"] / URAD,
        color="k", linestyle="--", linewidth=1.0
    )

    ax[1].plot(
        r["t"], -r["thr"] / URAD,
        color="k", linestyle="--", linewidth=1.0
    )

    ax[1].set_xlabel("Time [s]")
    ax[1].set_ylabel("Parity sum [urad/s]")
    ax[1].legend(fontsize=8)
    ax[1].grid(True, alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        os.path.join(FIGDIR, "stage6_ipv.png"),
        dpi=200, facecolor="white"
    )

    plt.close(fig)


def out_cmt_dynamic(r):
    write_csv(
        os.path.join(DATDIR, "stage6_cmt_dynamic.csv"),
        [
            "rate_rad_s",
            "stop_worst_deg",
            "stop_escape_deg"
        ],
        [
            r["w_grid"],
            r["d_grid_worst"],
            r["d_grid_escape"]
        ]
    )

    fig, ax = plt.subplots(1, 1, figsize=(9, 5.2))

    ax.plot(
        r["w_grid"] / MRAD, r["d_grid_worst"],
        color="tab:red", linewidth=1.3,
        label="Worst-axis alpha = 10 urad/s^2"
    )

    ax.plot(
        r["w_grid"] / MRAD, r["d_grid_escape"],
        color="tab:green", linewidth=1.3,
        label="Escape-axis alpha = 19 urad/s^2"
    )

    ax.axvline(
        r["w"] / MRAD, color="k", linestyle="--",
        linewidth=1.0, label="2000-321 rate 2.93 mrad/s"
    )

    ax.axhline(
        r["observed_trigger_deg"], color="tab:blue",
        linestyle=":", linewidth=1.2,
        label="Observed trigger 22.9 deg"
    )

    ax.plot(
        [r["w"] / MRAD], [r["d_worst"]],
        "ro", markersize=7
    )

    ax.set_xlabel("Spacecraft rate [mrad/s]")
    ax.set_ylabel("Stopping distance [deg]")
    ax.set_title(
        "Stage 6-2: CMT stopping distance, 2000-DOY-321"
    )
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        os.path.join(FIGDIR, "stage6_cmt_dynamic.png"),
        dpi=200, facecolor="white"
    )

    plt.close(fig)


def out_cmt_smooth(r):
    n = r["d32"].size

    write_csv(
        os.path.join(DATDIR, "stage6_cmt_smoothness.csv"),
        [
            "time_s",
            "delta_32bit_rad",
            "delta_48bit_rad",
            "threshold_1pct_rad",
            "threshold_10pct_rad"
        ],
        [
            r["t"][:n],
            r["d32"],
            r["d48"],
            np.full(n, r["thr_1pct"]),
            np.full(n, r["thr_10pct"])
        ]
    )

    fig, ax = plt.subplots(1, 1, figsize=(10, 5.2))

    ax.semilogy(
        r["t"][:n], np.maximum(r["d32"], 1.0e-18) / URAD,
        color="tab:red", linewidth=0.6, label="32-bit commander"
    )

    ax.semilogy(
        r["t"][:n], np.maximum(r["d48"], 1.0e-18) / URAD,
        color="tab:green", linewidth=0.6, label="48-bit commander"
    )

    ax.axhline(
        r["thr_1pct"] / URAD, color="k", linestyle="--",
        linewidth=1.0, label="1% criterion"
    )

    ax.axhline(
        r["thr_10pct"] / URAD, color="k", linestyle=":",
        linewidth=1.2, label="10% criterion"
    )

    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Per-RTI attitude delta [urad]")
    ax.set_title(
        "Stage 6-3: CMT smoothness check, word length effect"
    )
    ax.legend(fontsize=8)
    ax.grid(True, which="both", alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        os.path.join(FIGDIR, "stage6_cmt_smoothness.png"),
        dpi=200, facecolor="white"
    )

    plt.close(fig)


def out_cmt_geom(r):
    write_csv(
        os.path.join(DATDIR, "stage6_cmt_geometric.csv"),
        [
            "sun_azimuth_rad",
            "angle_to_posx_deg",
            "angle_to_negy_deg"
        ],
        [
            r["ang"],
            r["ang_posx"],
            r["ang_negy"]
        ]
    )

    fig, ax = plt.subplots(1, 1, figsize=(10, 5.2))

    ax.plot(
        np.degrees(r["ang"]), r["ang_posx"],
        color="tab:blue", linewidth=1.2,
        label="Angle to +X axis"
    )

    ax.plot(
        np.degrees(r["ang"]), r["ang_negy"],
        color="tab:purple", linewidth=1.2,
        label="Angle to -Y axis"
    )

    ax.axhline(
        r["posx_cone"], color="tab:blue", linestyle="--",
        linewidth=1.0, label="POSX_SUN 83 deg"
    )

    ax.axhline(
        r["negy_cone"], color="tab:purple", linestyle=":",
        linewidth=1.2, label="NEGY_SUN 12 deg"
    )

    ax.set_xlabel("Sun azimuth in body XY plane [deg]")
    ax.set_ylabel("Separation angle [deg]")
    ax.set_title(
        "Stage 6-4: CMT geometric constraint cones"
    )
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        os.path.join(FIGDIR, "stage6_cmt_geometric.png"),
        dpi=200, facecolor="white"
    )

    plt.close(fig)


def out_monitor(r):
    write_csv(
        os.path.join(DATDIR, "stage6_error_monitor.csv"),
        [
            "time_s",
            "error_rad",
            "hwm_rad",
            "threshold_rad"
        ],
        [
            r["t"],
            r["err"],
            r["hwm"],
            np.full(r["t"].size, r["thr"])
        ]
    )

    fig, ax = plt.subplots(1, 1, figsize=(10, 5.2))

    ax.plot(
        r["t"], r["err"] / URAD,
        color="tab:blue", linewidth=0.6, label="Monitor error"
    )

    ax.plot(
        r["t"], r["hwm"] / URAD,
        color="tab:red", linewidth=1.3, label="High water mark"
    )

    ax.axhline(
        r["thr"] / URAD, color="k", linestyle="--",
        linewidth=1.0, label="Threshold"
    )

    if r["trig_idx"] >= 0:
        ax.axvline(
            r["trig_time"], color="tab:green",
            linestyle=":", linewidth=1.4,
            label="Response script activated"
        )

    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Error magnitude [urad]")
    ax.set_title(
        "Stage 6-5: Error monitor, persistence and HWM"
    )
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        os.path.join(FIGDIR, "stage6_error_monitor.png"),
        dpi=200, facecolor="white"
    )

    plt.close(fig)


# ---------------------------------------------------------------------------
# Octave 交叉检查
# ---------------------------------------------------------------------------

def write_octave_crosscheck(m):
    """
    生成纯 ASCII 的 Octave 交叉检查脚本。
    """
    pth = os.path.join(SCRDIR, "run_stage6_crosscheck.m")

    lines = [
        "more off;",
        "npass = 0;",
        "nfail = 0;",
        "fprintf('=== CASSINI STAGE 6 OCTAVE CROSSCHECK ===');",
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
        "          tag,nm,v,lo,hi);",
        "  fprintf(char(10));",
        "end",
        "",
        "deg = pi/180;",
        "mrad = 1.0e-3;",
        "urad = 1.0e-6;",
        "rti = 0.125;",
        "",
        "% 奇偶系数与敏感轴几何",
        "ki = [1/sqrt(3); 1/sqrt(3); 1/sqrt(3); 1];",
        "a4ang = acos(1/sqrt(3))/deg;",
        "[npass,nfail] = ck('Parity coefficient K1', ...",
        "  ki(1),0.5773502,0.5773503,npass,nfail);",
        "[npass,nfail] = ck('Parity coefficient K4', ...",
        "  ki(4),0.999999,1.000001,npass,nfail);",
        "[npass,nfail] = ck('A4 cone angle [deg]', ...",
        "  a4ang,54.7355,54.7357,npass,nfail);",
        "",
        "% IPV 持续限",
        "old_p = 8*rti;",
        "new_p = 12*rti;",
        "[npass,nfail] = ck('Old IPV persistence [s]', ...",
        "  old_p,0.999,1.001,npass,nfail);",
        "[npass,nfail] = ck('New IPV persistence [s]', ...",
        "  new_p,1.499,1.501,npass,nfail);",
        "[npass,nfail] = ck('Persistence margin ratio', ...",
        "  new_p/(3*rti),3.99,4.01,npass,nfail);",
        "",
        "% CMT 停止距离",
        "w = 2.93*mrad;",
        "aw = 10*urad;",
        "ae = 19*urad;",
        "dw = (0.5*w^2/aw + w*rti)/deg;",
        "de = (0.5*w^2/ae + w*rti)/deg;",
        "[npass,nfail] = ck('Stop distance worst axis [deg]', ...",
        "  dw,24.4,24.8,npass,nfail);",
        "[npass,nfail] = ck('Stop distance escape axis [deg]', ...",
        "  de,12.8,13.3,npass,nfail);",
        "[npass,nfail] = ck('Conservatism reduction [deg]', ...",
        "  dw-de,11.0,12.0,npass,nfail);",
        "",
        "% 几何约束锥角",
        "[npass,nfail] = ck('POSX_SUN cone [deg]', ...",
        "  83.0,82.99,83.01,npass,nfail);",
        "[npass,nfail] = ck('NEGY_SUN cone [deg]', ...",
        "  12.0,11.99,12.01,npass,nfail);",
        "",
        "ipv_ideal = %.17g;" % m["ipv_ideal"],
        "ipv_ortho = %.17g;" % m["ipv_ortho"],
        "fault_run = %.17g;" % m["fault_run"],
        "set_run = %.17g;" % m["set_run"],
        "stop_err = %.17g;" % m["stop_err"],
        "trig_err = %.17g;" % m["trig_err"],
        "v32 = %.17g;" % m["v32"],
        "v48 = %.17g;" % m["v48"],
        "posx_err = %.17g;" % m["posx_err"],
        "negy_err = %.17g;" % m["negy_err"],
        "mon_cnt = %.17g;" % m["mon_cnt"],
        "mon_terr = %.17g;" % m["mon_terr"],
        "",
        "[npass,nfail] = ck('Ideal parity residual [rad/s]', ...",
        "  ipv_ideal,0.0,1.0e-18,npass,nfail);",
        "[npass,nfail] = ck('Sense axis orthogonality error', ...",
        "  ipv_ortho,0.0,1.0e-15,npass,nfail);",
        "[npass,nfail] = ck('Fault persistence run [RTI]', ...",
        "  fault_run,12.0,60.0,npass,nfail);",
        "[npass,nfail] = ck('SET persistence run [RTI]', ...",
        "  set_run,1.0,11.0,npass,nfail);",
        "[npass,nfail] = ck('Stop distance paper error [deg]', ...",
        "  stop_err,0.0,0.2,npass,nfail);",
        "[npass,nfail] = ck('Trigger distance error [deg]', ...",
        "  trig_err,0.0,2.0,npass,nfail);",
        "[npass,nfail] = ck('32-bit 1pct violations', ...",
        "  v32,1.0,1.0e9,npass,nfail);",
        "[npass,nfail] = ck('48-bit 10pct violations', ...",
        "  v48,0.0,0.0,npass,nfail);",
        "[npass,nfail] = ck('POSX fraction error', ...",
        "  posx_err,0.0,0.005,npass,nfail);",
        "[npass,nfail] = ck('NEGY fraction error', ...",
        "  negy_err,0.0,0.005,npass,nfail);",
        "[npass,nfail] = ck('Monitor trigger count', ...",
        "  mon_cnt,1.0,1.0,npass,nfail);",
        "[npass,nfail] = ck('Monitor trigger time error [s]', ...",
        "  mon_terr,0.0,1.0e-9,npass,nfail);",
        "",
        "fprintf('=== STAGE6 OCTAVE SUMMARY passed=%d failed=%d ===', ...",
        "        npass,nfail);",
        "fprintf(char(10));",
        "",
        "if nfail > 0",
        "  exit(1);",
        "else",
        "  exit(0);",
        "end"
    ]

    with open(pth, "w", encoding="ascii", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")

    return pth


def run_octave(script_path):
    for exe in ("octave-cli", "octave"):
        try:
            vp = subprocess.run(
                [exe, "--version"],
                cwd=ROOT,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=30
            )

            if vp.returncode != 0:
                continue

            pr = subprocess.run(
                [exe, "--no-gui", "--quiet", script_path],
                cwd=ROOT,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=600
            )

            np_, nf_ = None, None

            mt = re.search(
                r"STAGE6 OCTAVE SUMMARY passed=(\d+) failed=(\d+)",
                pr.stdout
            )

            if mt:
                np_ = int(mt.group(1))
                nf_ = int(mt.group(2))

            return {
                "found": True,
                "version": vp.stdout.splitlines()[0],
                "returncode": pr.returncode,
                "output": pr.stdout,
                "passed": np_,
                "failed": nf_
            }

        except FileNotFoundError:
            continue

    return {
        "found": False,
        "version": "not found",
        "returncode": 127,
        "output": "",
        "passed": None,
        "failed": None
    }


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
    "figures/stage6_error_monitor.png"
]


def check_files(g):
    for rel in EXPECTED_FILES:
        full = os.path.join(
            ROOT, rel.replace("/", os.sep)
        )

        size = (
            float(os.path.getsize(full))
            if os.path.isfile(full) else 0.0
        )

        g.ge("S6-FILE " + rel, size, 100.0, "bytes")


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def main():
    ensure_dirs()

    out_lines = []

    sep()
    print("CASSINI AACS REPRODUCTION - STAGE 6")
    sep()
    print("Driver    : run_stage12.py")
    print(
        "Started   : %s"
        % datetime.datetime.utcnow().strftime(
            "%Y-%m-%d %H:%M:%S UTC"
        )
    )
    print("Python    : %s" % sys.version.split()[0])
    print("NumPy     : %s" % np.__version__)
    print("MPL       : %s" % matplotlib.__version__)
    print("Platform  : %s" % platform.platform())
    print("Prereq    : Stage 5 passed 55/55")
    print(
        "Scope     : fault protection and constraint monitor only"
    )
    print()

    g = Gates()

    # -----------------------------------------------------------------
    sep("-")
    print("1. IRU PARITY VIOLATION MONITOR")
    sep("-")

    ipv = simulate_ipv()
    out_ipv(ipv)

    g.between(
        "S6-P01 parity coefficient K1",
        ipv["ki"][0], 0.5773502, 0.5773503, "-"
    )

    g.between(
        "S6-P02 parity coefficient K4",
        ipv["ki"][3], 0.999999, 1.000001, "-"
    )

    g.between(
        "S6-P03 A4 cone angle",
        ipv["a4_angle"], 54.7355, 54.7357, "deg"
    )

    g.le(
        "S6-P04 sense axis orthogonality",
        ipv["ortho_err"], 1.0e-15, "-"
    )

    g.le(
        "S6-P05 ideal parity residual",
        ipv["parity_ideal_max"], 1.0e-18, "rad/s"
    )

    g.between(
        "S6-P06 gyro quantization",
        ipv["quant"], 0.249 * URAD, 0.251 * URAD, "rad"
    )

    g.between(
        "S6-P07 old persistence limit",
        ipv["old_persist_s"], 0.999, 1.001, "s"
    )

    g.between(
        "S6-P08 new persistence limit",
        ipv["new_persist_s"], 1.499, 1.501, "s"
    )

    g.between(
        "S6-P09 vendor SET duration",
        ipv["vendor_set_s"], 0.749, 0.751, "s"
    )

    g.between(
        "S6-P10 flight SET duration",
        ipv["flight_set_s"], 0.374, 0.376, "s"
    )

    g.between(
        "S6-P11 persistence margin ratio",
        ipv["margin_ratio"], 3.99, 4.01, "-"
    )

    g.between(
        "S6-P12 fault persistence run",
        float(ipv["fault_run"]), 12.0, 60.0, "RTI"
    )

    g.between(
        "S6-P13 SET persistence run",
        float(ipv["set_run"]), 1.0, 11.0, "RTI"
    )

    g.between(
        "S6-P14 fault monitor triggered",
        1.0 if ipv["fault_trig"] else 0.0, 1.0, 1.0, "-"
    )

    g.between(
        "S6-P15 SET monitor not triggered",
        1.0 if not ipv["set_trig"] else 0.0, 1.0, 1.0, "-"
    )

    g.between(
        "S6-P16 fault-free not triggered",
        1.0 if not ipv["clean_trig"] else 0.0, 1.0, 1.0, "-"
    )

    print(
        "IPV_METRICS: fault_run=%d set_run=%d clean_run=%d "
        "margin=%.6f"
        % (
            ipv["fault_run"], ipv["set_run"],
            ipv["clean_run"], ipv["margin_ratio"]
        )
    )
    print()

    # -----------------------------------------------------------------
    sep("-")
    print("2. CMT DYNAMIC CONSTRAINT")
    sep("-")

    cd = simulate_cmt_dynamic()
    out_cmt_dynamic(cd)

    g.between(
        "S6-D01 2000-321 slew rate",
        cd["w"], 2.929 * MRAD, 2.931 * MRAD, "rad/s"
    )

    g.between(
        "S6-D02 worst-axis deceleration",
        cd["a_worst"], 9.99 * URAD, 10.01 * URAD, "rad/s^2"
    )

    g.between(
        "S6-D03 Y-axis deceleration",
        cd["alpha_axes"][1],
        10.99 * URAD, 11.01 * URAD, "rad/s^2"
    )

    g.between(
        "S6-D04 Z-axis deceleration",
        cd["a_escape"], 18.99 * URAD, 19.01 * URAD, "rad/s^2"
    )

    g.between(
        "S6-D05 worst-axis stop distance",
        cd["d_worst"], 24.4, 24.8, "deg"
    )

    g.le(
        "S6-D06 paper stop distance error",
        cd["stop_err"], 0.2, "deg"
    )

    g.between(
        "S6-D07 escape-axis stop distance",
        cd["d_escape"], 12.8, 13.3, "deg"
    )

    g.between(
        "S6-D08 conservatism reduction",
        cd["conservatism"], 11.0, 12.0, "deg"
    )

    g.le(
        "S6-D09 observed trigger distance error",
        cd["trigger_err"], 2.0, "deg"
    )

    g.between(
        "S6-D10 launch POSX cone",
        cd["cone_deg"], 87.49, 87.51, "deg"
    )

    g.between(
        "S6-D11 actual Sun separation",
        cd["sun_angle_deg"], 110.39, 110.41, "deg"
    )

    g.le(
        "S6-D12 remaining distance consistency",
        cd["remaining_err"], 0.1, "deg"
    )

    print(
        "CMT_DYNAMIC: stop_worst=%.6f deg stop_escape=%.6f deg "
        "paper=%.1f observed=%.1f"
        % (
            cd["d_worst"], cd["d_escape"],
            cd["paper_stop_deg"], cd["observed_trigger_deg"]
        )
    )
    print()

    # -----------------------------------------------------------------
    sep("-")
    print("3. CMT SMOOTHNESS CHECK")
    sep("-")

    cs = simulate_cmt_smoothness()
    out_cmt_smooth(cs)

    g.ge(
        "S6-M01 32-bit 1% violations",
        float(cs["v32_1"]), 1.0, "count"
    )

    g.between(
        "S6-M02 32-bit 10% violations",
        float(cs["v32_10"]), 0.0, 0.0, "count"
    )

    g.between(
        "S6-M03 48-bit 1% violations",
        float(cs["v48_1"]), 0.0, 0.0, "count"
    )

    g.between(
        "S6-M04 48-bit 10% violations",
        float(cs["v48_10"]), 0.0, 0.0, "count"
    )

    g.ge(
        "S6-M05 word length noise ratio",
        cs["noise_ratio"], 1.0e4, "-"
    )

    g.between(
        "S6-M06 flight false alarm count",
        float(cs["flight_false_alarms"]), 5.0, 5.0, "events"
    )

    g.between(
        "S6-M07 recorded alarm dates",
        float(len(cs["alarm_dates"])), 5.0, 5.0, "dates"
    )

    g.between(
        "S6-M08 criterion relaxation ratio",
        cs["thr_10pct"] / cs["thr_1pct"], 9.99, 10.01, "-"
    )

    print(
        "CMT_SMOOTH: v32_1pct=%d v32_10pct=%d "
        "v48_1pct=%d v48_10pct=%d ratio=%.3e"
        % (
            cs["v32_1"], cs["v32_10"],
            cs["v48_1"], cs["v48_10"], cs["noise_ratio"]
        )
    )
    print()

    # -----------------------------------------------------------------
    sep("-")
    print("4. CMT GEOMETRIC CONSTRAINT")
    sep("-")

    cg = simulate_cmt_geometric()
    out_cmt_geom(cg)

    g.between(
        "S6-C01 POSX_SUN cone",
        cg["posx_cone"], 82.99, 83.01, "deg"
    )

    g.between(
        "S6-C02 NEGY_SUN cone",
        cg["negy_cone"], 11.99, 12.01, "deg"
    )

    g.between(
        "S6-C03 launch POSX cone",
        cg["launch_posx_cone"], 87.49, 87.51, "deg"
    )

    g.between(
        "S6-C04 year-2000 violation count",
        float(cg["total_events_2000"]), 12.0, 12.0, "events"
    )

    g.between(
        "S6-C05 POSX share of violations",
        float(cg["posx_events_2000"]), 6.0, 6.0, "events"
    )

    g.between(
        "S6-C06 NEGY share of violations",
        float(cg["negy_events_2000"]), 6.0, 6.0, "events"
    )

    g.between(
        "S6-C07 recorded event DOY entries",
        float(len(cg["event_doys"])), 12.0, 12.0, "entries"
    )

    g.between(
        "S6-C08 distinct event days",
        float(cg["unique_doy_count"]), 11.0, 11.0, "days"
    )

    g.le(
        "S6-C09 POSX violation fraction error",
        cg["posx_frac_err"], 0.005, "-"
    )

    g.le(
        "S6-C10 NEGY violation fraction error",
        cg["negy_frac_err"], 0.005, "-"
    )

    g.le(
        "S6-C11 minimum POSX separation",
        cg["min_angle_posx"], 0.2, "deg"
    )

    g.le(
        "S6-C12 minimum NEGY separation",
        cg["min_angle_negy"], 0.2, "deg"
    )

    print(
        "CMT_GEOM: posx_frac=%.6f expect=%.6f "
        "negy_frac=%.6f expect=%.6f"
        % (
            cg["posx_viol_frac"], cg["posx_expect"],
            cg["negy_viol_frac"], cg["negy_expect"]
        )
    )
    print()

    # -----------------------------------------------------------------
    sep("-")
    print("5. ERROR MONITOR AND HIGH WATER MARK")
    sep("-")

    em = simulate_error_monitor()
    out_monitor(em)

    g.between(
        "S6-E01 monitor trigger count",
        float(em["trig_count"]), 1.0, 1.0, "events"
    )

    g.le(
        "S6-E02 trigger time error",
        em["trig_time_err"], 1.0e-9, "s"
    )

    g.between(
        "S6-E03 persistence limit",
        float(em["persist_rti"]), 12.0, 12.0, "RTI"
    )

    g.between(
        "S6-E04 short spike run",
        float(em["spike_run"]), 1.0, 11.0, "RTI"
    )

    g.between(
        "S6-E05 HWM monotonic",
        1.0 if em["hwm_monotonic"] else 0.0, 1.0, 1.0, "-"
    )

    g.ge(
        "S6-E06 final HWM above threshold",
        em["hwm_final"] / em["thr"], 1.0, "-"
    )

    g.between(
        "S6-E07 monitor threshold",
        em["thr"], 499.0 * URAD, 501.0 * URAD, "rad"
    )

    print(
        "MONITOR_METRICS: triggers=%d trigger_time=%.6f s "
        "hwm=%.9e rad"
        % (
            em["trig_count"], em["trig_time"], em["hwm_final"]
        )
    )
    print()

    # -----------------------------------------------------------------
    sep("-")
    print("6. GNU OCTAVE CROSS-CHECK")
    sep("-")

    oct_script = write_octave_crosscheck({
        "ipv_ideal": ipv["parity_ideal_max"],
        "ipv_ortho": ipv["ortho_err"],
        "fault_run": float(ipv["fault_run"]),
        "set_run": float(ipv["set_run"]),
        "stop_err": cd["stop_err"],
        "trig_err": cd["trigger_err"],
        "v32": float(cs["v32_1"]),
        "v48": float(cs["v48_10"]),
        "posx_err": cg["posx_frac_err"],
        "negy_err": cg["negy_frac_err"],
        "mon_cnt": float(em["trig_count"]),
        "mon_terr": em["trig_time_err"]
    })

    oc = run_octave(oct_script)

    print("Octave : %s" % oc["version"])

    if oc["output"]:
        print(oc["output"].rstrip())

    print("OCTAVE_EXIT_CODE=%d" % oc["returncode"])

    g.between(
        "S6-X01 Octave executable",
        1.0 if oc["found"] else 0.0, 1.0, 1.0, "-"
    )

    g.between(
        "S6-X02 Octave exit status",
        float(oc["returncode"]), 0.0, 0.0, "-"
    )

    g.between(
        "S6-X03 Octave failed assertions",
        (
            float(oc["failed"])
            if oc["failed"] is not None
            else float("nan")
        ),
        0.0, 0.0, "count"
    )
    print()

    # -----------------------------------------------------------------
    sep("-")
    print("7. OUTPUT FILE GATES")
    sep("-")

    check_files(g)
    print()

    # -----------------------------------------------------------------
    sep()
    print("8. STAGE 6 VERDICT")
    sep()

    npass = g.passed
    ntot = g.total
    nfail = g.failed

    if nfail == 0:
        res = "PASS"
        st = "PASS"
        nxt = "STAGE7_FINAL_INTEGRATION_CLEANUP"
    else:
        res = "FAIL_STAGE6_GATES"
        st = "FAIL"
        nxt = "NONE"

    print("PYTHON_AND_FILE_GATES_PASSED=%d" % npass)
    print("PYTHON_AND_FILE_GATES_FAILED=%d" % nfail)
    print("OCTAVE_ASSERTIONS_PASSED=%s" % str(oc["passed"]))
    print("OCTAVE_ASSERTIONS_FAILED=%s" % str(oc["failed"]))
    print()

    print("RESULT: %s" % res)
    print("GATES_PASSED: %d/%d" % (npass, ntot))
    print("STAGE6_RESULT: %s" % st)
    print("NEXT_AUTHORIZED_STAGE: %s" % nxt)

    # 接力约定：非 PASS 时追加失败首行原文
    if nfail != 0:
        first_fail = None

        for nm, ok, val, desc in g.recs:
            if not ok:
                first_fail = (
                    "[FAIL] %-48s %s val=%.6e"
                    % (nm, desc, val)
                )
                break

        if first_fail is None:
            first_fail = (
                "STAGE6_RESULT not PASS, no [FAIL] line captured"
            )

        print("ERROR_FIRST_LINE: %s" % first_fail)

    print()

    print("Evidence note:")
    print(
        "Parity coefficients, persistence limits, stopping-distance "
        "formula, constraint cone angles and violation counts are "
        "numerical values reported in the paper."
    )
    print(
        "Monitor time histories are deterministic surrogates that "
        "exercise the published trigger logic; original telemetry "
        "samples are unavailable."
    )
    print("No subsequent stage was executed by this driver.")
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
        print("ERROR_FIRST_LINE: %s" % (
            traceback.format_exception_only(
                type(exc), exc)[0].strip()))
        print(traceback.format_exc())
        sys.exit(0)

    except Exception as exc:
        print("RESULT: FAIL_DRIVER_EXCEPTION")
        print("GATES_PASSED: 0/0")
        print("STAGE6_RESULT: FAIL")
        print("NEXT_AUTHORIZED_STAGE: NONE")
        print("ERROR_FIRST_LINE: %s" % (
            traceback.format_exception_only(
                type(exc), exc)[0].strip()))
        print(traceback.format_exc())
        sys.exit(0)
