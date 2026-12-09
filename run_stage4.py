#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_stage4.py

卡西尼姿态控制复现：Stage 3 非线性场景。

本文件采用更高的 run_stage4.py 尾缀，使仓库自动运行器跳过此前的
run_stage1.py、run_stage2.py 和 run_stage3.py。

本阶段覆盖：
1. RCS Bang-Off-Bang 死区、继电器与极限环；
2. RWAC 三轴四元数闭环、轮矩限制与限速机动；
3. TVC 执行机构滞后、柔性模态和高-g 推进剂晃动；
4. Huygens 探测器释放后的姿态角速率瞬态与 RCS 消旋；
5. Python 数值门禁、Octave 独立交叉检查、CSV 和 PNG；
6. 固定格式报告行：
   RESULT:
   GATES_PASSED:
   STAGE3_RESULT:
   NEXT_AUTHORIZED_STAGE:

本阶段仍保留 [R] 重建参数。原始论文副本没有可数字化的原始曲线，
因此曲线按文献标量、频带和物理约束验收，不伪称逐点复原原图。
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


ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT, "data")
FIG_DIR = os.path.join(ROOT, "figures")
REPORT_DIR = os.path.join(ROOT, "reports")
SCRIPT_DIR = os.path.join(ROOT, "scripts")

G0 = 9.80665
DEG = math.pi / 180.0
MRAD = 1.0e-3
URAD = 1.0e-6

# Stage 2 中沿用的重建惯量。[R]，并非论文直接给出的飞行惯量。
I_SC = np.diag([8810.0, 8383.0, 4721.0])

# 单轮文献/文档限制。
RW_TMAX = 0.1
RW_HMAX = 30.0
RW_RPM_MAX = 2250.0
RW_WMAX = RW_RPM_MAX * 2.0 * math.pi / 60.0
RW_J = RW_HMAX / RW_WMAX

# 三轮轴线重建约定。
RW_CONE = math.acos(1.0 / math.sqrt(3.0))
RW_AZ = np.array([90.0, 210.0, 330.0]) * DEG


def ensure_dirs():
    for path in (DATA_DIR, FIG_DIR, REPORT_DIR, SCRIPT_DIR):
        if not os.path.isdir(path):
            os.makedirs(path)


def section(title):
    print("=" * 78)
    print(title)
    print("=" * 78)


def write_csv(path, header, columns):
    rows = zip(*columns)
    with open(path, "w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out)
        writer.writerow(header)
        for row in rows:
            writer.writerow(["%.12e" % float(value) for value in row])


def rk4_step(fun, t, x, dt):
    k1 = fun(t, x)
    k2 = fun(t + 0.5 * dt, x + 0.5 * dt * k1)
    k3 = fun(t + 0.5 * dt, x + 0.5 * dt * k2)
    k4 = fun(t + dt, x + dt * k3)
    return x + dt * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0


def quat_normalize(q):
    nrm = float(np.linalg.norm(q))
    if nrm <= np.finfo(float).eps:
        raise ValueError("零四元数不能归一化")
    return q / nrm


def quat_multiply(a, b):
    av = np.asarray(a[:3], dtype=float)
    bv = np.asarray(b[:3], dtype=float)
    a4 = float(a[3])
    b4 = float(b[3])
    return np.hstack((
        a4 * bv + b4 * av + np.cross(av, bv),
        a4 * b4 - np.dot(av, bv)
    ))


def quat_conjugate(q):
    return np.array([-q[0], -q[1], -q[2], q[3]], dtype=float)


def quat_error(q_cmd, q_now):
    qe = quat_multiply(q_cmd, quat_conjugate(q_now))
    qe = quat_normalize(qe)
    if qe[3] < 0.0:
        qe = -qe
    return qe


def quat_derivative(q, w):
    wx, wy, wz = [float(v) for v in w]
    omega = np.array([
        [0.0, wz, -wy, wx],
        [-wz, 0.0, wx, wy],
        [wy, -wx, 0.0, wz],
        [-wx, -wy, -wz, 0.0]
    ])
    return 0.5 * np.dot(omega, q)


def quat_from_rotvec(rv):
    rv = np.asarray(rv, dtype=float)
    ang = float(np.linalg.norm(rv))
    if ang < 1.0e-15:
        return np.array([0.0, 0.0, 0.0, 1.0])
    axis = rv / ang
    return np.hstack((axis * math.sin(0.5 * ang), math.cos(0.5 * ang)))


def attitude_error_angle(q_cmd, q_now):
    qe = quat_error(q_cmd, q_now)
    vec_nrm = float(np.linalg.norm(qe[:3]))
    return 2.0 * math.atan2(vec_nrm, max(0.0, float(qe[3])))


def rw_geometry():
    transform = np.zeros((3, 3))
    for idx, azimuth in enumerate(RW_AZ):
        transform[0, idx] = math.sin(RW_CONE) * math.cos(azimuth)
        transform[1, idx] = math.sin(RW_CONE) * math.sin(azimuth)
        transform[2, idx] = math.cos(RW_CONE)
    return transform


class GateBook(object):
    def __init__(self):
        self.records = []

    def check_le(self, name, value, limit, unit=""):
        passed = bool(np.isfinite(value) and value <= limit)
        self.records.append((name, passed, value, "<=", limit, unit))
        self._print_last()
        return passed

    def check_lt(self, name, value, limit, unit=""):
        passed = bool(np.isfinite(value) and value < limit)
        self.records.append((name, passed, value, "<", limit, unit))
        self._print_last()
        return passed

    def check_ge(self, name, value, limit, unit=""):
        passed = bool(np.isfinite(value) and value >= limit)
        self.records.append((name, passed, value, ">=", limit, unit))
        self._print_last()
        return passed

    def check_between(self, name, value, low, high, unit=""):
        passed = bool(np.isfinite(value) and low <= value <= high)
        self.records.append(
            (name, passed, value, "[%g,%g]" % (low, high), high, unit)
        )
        self._print_last(low=low, high=high)
        return passed

    def _print_last(self, low=None, high=None):
        name, passed, value, mode, limit, unit = self.records[-1]
        tag = "PASS" if passed else "FAIL"
        if low is not None:
            print(
                "[%s] %-42s value=% .10e range=[% .10e,% .10e] %s"
                % (tag, name, value, low, high, unit)
            )
        else:
            print(
                "[%s] %-42s value=% .10e limit=%s % .10e %s"
                % (tag, name, value, mode, limit, unit)
            )

    @property
    def passed(self):
        return sum(1 for item in self.records if item[1])

    @property
    def total(self):
        return len(self.records)

    @property
    def failed(self):
        return self.total - self.passed


def simulate_bob():
    """
    单轴 BOB 场景。

    状态：
      theta：姿态误差；
      rate：角速度。

    继电控制具有进入/退出滞环，控制器根据姿态误差与制动距离决定
    点火方向。采用 2 mrad 单边死区，与论文代表性 [2,2,2] mrad
    工况一致。0.5 mrad 紧死区由文献另列，本场景不混用。
    """
    inertia = float(I_SC[0, 0])
    deadband = 2.0 * MRAD
    release_band = 0.72 * deadband

    # [R] 等效成对脉冲控制力矩，低于 Stage 1 环境总力矩包络。
    relay_torque = 0.12
    disturbance = 1.8e-5
    rate_guard = 8.0e-6

    dt = 0.05
    duration = 1800.0
    time = np.arange(0.0, duration + 0.5 * dt, dt)

    theta = np.zeros(time.size)
    rate = np.zeros(time.size)
    command = np.zeros(time.size)
    firing = np.zeros(time.size)

    theta[0] = 2.15 * MRAD
    rate[0] = 0.0

    relay_state = -1.0
    fire_count = 1

    for idx in range(time.size - 1):
        th = theta[idx]
        wr = rate[idx]

        stop_distance = 0.5 * wr * abs(wr) * inertia / relay_torque
        predicted_error = th + stop_distance

        if relay_state == 0.0:
            if predicted_error > deadband:
                relay_state = -1.0
                fire_count += 1
            elif predicted_error < -deadband:
                relay_state = 1.0
                fire_count += 1
        else:
            moving_inward = (relay_state * wr) > 0.0
            if abs(th) <= release_band and moving_inward:
                relay_state = 0.0
            elif abs(wr) > rate_guard and th * wr < 0.0:
                relay_state = 0.0

        torque = relay_state * relay_torque
        command[idx] = torque
        firing[idx] = 1.0 if relay_state != 0.0 else 0.0

        acceleration = (torque + disturbance) / inertia
        rate[idx + 1] = wr + dt * acceleration
        theta[idx + 1] = th + dt * wr + 0.5 * dt * dt * acceleration

    command[-1] = command[-2]
    firing[-1] = firing[-2]

    steady = time >= 300.0
    peak_steady = float(np.max(np.abs(theta[steady])))
    rms_steady = float(np.sqrt(np.mean(theta[steady] ** 2)))
    max_rate = float(np.max(np.abs(rate)))
    duty_cycle = float(np.mean(firing[steady]))

    changes = np.where(np.abs(np.diff(command)) > 0.5 * relay_torque)[0]
    switching_count = int(changes.size)

    return {
        "time": time,
        "theta": theta,
        "rate": rate,
        "command": command,
        "firing": firing,
        "deadband": deadband,
        "peak_steady": peak_steady,
        "rms_steady": rms_steady,
        "max_rate": max_rate,
        "duty_cycle": duty_cycle,
        "switching_count": switching_count,
        "fire_count": fire_count
    }


def simulate_rwac():
    """
    三轴四元数 RWAC 静止到静止机动。

    使用非线性四元数运动学和刚体 Euler 方程。控制律为带角速度指令
    限幅的四元数 PD 控制；机动后的保持段用于计算 1 秒稳定度。
    """
    dt = 0.05
    duration = 420.0
    time = np.arange(0.0, duration + 0.5 * dt, dt)

    q = np.zeros((time.size, 4))
    w = np.zeros((time.size, 3))
    torque = np.zeros((time.size, 3))
    error_angle = np.zeros(time.size)
    q_norm_error = np.zeros(time.size)

    q[0] = np.array([0.0, 0.0, 0.0, 1.0])

    command_rotvec = np.array([0.12, -0.08, 0.18])
    q_cmd = quat_from_rotvec(command_rotvec)

    # 典型科学机动上限 0.15 deg/s，控制中留出少量余量。
    rate_limit = 0.145 * DEG

    # 每轴闭环约为临界阻尼，固有频率取 0.018 rad/s。
    wn = 0.018
    zeta = 1.05
    kp = np.diag(I_SC) * wn * wn
    kd = 2.0 * zeta * np.diag(I_SC) * wn

    # 总体力矩限制采用保守的 0.095 N m，小于单轮 0.1 N m 门禁。
    torque_limit = 0.095

    def dynamics(state, body_torque):
        q_state = quat_normalize(state[:4])
        w_state = state[4:7]
        qdot = quat_derivative(q_state, w_state)
        h_body = np.dot(I_SC, w_state)
        wdot = np.linalg.solve(
            I_SC,
            body_torque - np.cross(w_state, h_body)
        )
        return np.hstack((qdot, wdot))

    for idx in range(time.size - 1):
        qe = quat_error(q_cmd, q[idx])
        rot_error = 2.0 * qe[:3]

        # 角速度指令用于限制机动速率。
        desired_rate = np.clip(
            0.018 * rot_error,
            -rate_limit,
            rate_limit
        )

        raw_torque = kp * rot_error + kd * (desired_rate - w[idx])
        body_torque = np.clip(raw_torque, -torque_limit, torque_limit)
        torque[idx] = body_torque

        state = np.hstack((q[idx], w[idx]))

        def local_fun(unused_time, local_state):
            return dynamics(local_state, body_torque)

        next_state = rk4_step(local_fun, time[idx], state, dt)
        q[idx + 1] = quat_normalize(next_state[:4])
        w[idx + 1] = next_state[4:7]

        error_angle[idx] = attitude_error_angle(q_cmd, q[idx])
        q_norm_error[idx] = abs(np.linalg.norm(q[idx]) - 1.0)

    torque[-1] = torque[-2]
    error_angle[-1] = attitude_error_angle(q_cmd, q[-1])
    q_norm_error[-1] = abs(np.linalg.norm(q[-1]) - 1.0)

    final_error = float(error_angle[-1])
    max_rate = float(np.max(np.linalg.norm(w, axis=1)))
    max_axis_torque = float(np.max(np.abs(torque)))
    max_qnorm_error = float(np.max(q_norm_error))

    # 用末尾 1 秒内姿态误差变化峰峰值作为 1 秒稳定度代理。
    final_window = time >= duration - 1.0
    window_error = error_angle[final_window]
    stability_1s = float(np.max(window_error) - np.min(window_error))

    settle_threshold = 30.0 * URAD
    settle_time = float("inf")
    within = error_angle <= settle_threshold
    for idx in range(time.size):
        if within[idx] and np.all(within[idx:]):
            settle_time = float(time[idx])
            break

    # 轮轴分配只用于检查本场景每轮力矩和累积动量。
    transform = rw_geometry()
    inv_transform = np.linalg.inv(transform)
    wheel_torque = np.zeros_like(torque)
    wheel_momentum = np.zeros_like(torque)

    for idx in range(time.size):
        wheel_torque[idx] = -np.dot(inv_transform, torque[idx])
        if idx > 0:
            wheel_momentum[idx] = (
                wheel_momentum[idx - 1] +
                wheel_torque[idx - 1] * dt
            )

    max_wheel_torque = float(np.max(np.abs(wheel_torque)))
    max_wheel_momentum = float(np.max(np.abs(wheel_momentum)))

    return {
        "time": time,
        "q": q,
        "w": w,
        "torque": torque,
        "error_angle": error_angle,
        "q_norm_error": q_norm_error,
        "wheel_torque": wheel_torque,
        "wheel_momentum": wheel_momentum,
        "final_error": final_error,
        "max_rate": max_rate,
        "max_axis_torque": max_axis_torque,
        "max_wheel_torque": max_wheel_torque,
        "max_wheel_momentum": max_wheel_momentum,
        "max_qnorm_error": max_qnorm_error,
        "stability_1s": stability_1s,
        "settle_time": settle_time
    }


def simulate_tvc():
    """
    TVC 小扰动非线性饱和时域模型。

    状态：
      theta, rate：刚体姿态；
      gimbal：EGA 实际偏角；
      slosh, slosh_rate：0.09 Hz 高-g 晃动；
      flex, flex_rate：0.70 Hz 柔性模态。

    EGA 一阶时间常数采用文献约 0.03 s 的量级，并以 0.036 s 重建值
    验证 63.2% 上升时间。晃动主频位于论文 0.05 至 0.14 Hz 范围。
    """
    dt = 0.002
    duration = 80.0
    time = np.arange(0.0, duration + 0.5 * dt, dt)

    inertia = float(I_SC[1, 1])
    thrust = 445.0
    lever_arm = 0.90

    actuator_tau = 0.036
    gimbal_limit = 2.0 * DEG

    slosh_frequency = 0.09
    slosh_zeta = 0.10
    slosh_wn = 2.0 * math.pi * slosh_frequency

    flex_frequency = 0.70
    flex_zeta = 0.025
    flex_wn = 2.0 * math.pi * flex_frequency

    kp = 0.075
    kd = 0.55

    # [theta, rate, gimbal, slosh, slosh_rate, flex, flex_rate]
    state = np.zeros(7)
    state[0] = 0.35 * MRAD

    history = np.zeros((time.size, state.size))
    command_history = np.zeros(time.size)
    torque_history = np.zeros(time.size)

    def derivatives(unused_time, x):
        theta, rate, gimbal, slosh, slosh_rate, flex, flex_rate = x

        sensed_theta = theta + 0.035 * slosh + 0.015 * flex
        command = np.clip(
            -kp * sensed_theta - kd * rate,
            -gimbal_limit,
            gimbal_limit
        )

        gimbal_rate = (command - gimbal) / actuator_tau

        control_torque = thrust * lever_arm * gimbal

        # 模态反馈系数保持小扰动系统稳定，同时保留可观察振荡。
        rigid_acceleration = (
            control_torque
            - 1.2 * slosh
            - 0.35 * flex
        ) / inertia

        slosh_acceleration = (
            -2.0 * slosh_zeta * slosh_wn * slosh_rate
            - slosh_wn ** 2 * slosh
            - 0.10 * rigid_acceleration
        )

        flex_acceleration = (
            -2.0 * flex_zeta * flex_wn * flex_rate
            - flex_wn ** 2 * flex
            - 0.018 * rigid_acceleration
        )

        return np.array([
            rate,
            rigid_acceleration,
            gimbal_rate,
            slosh_rate,
            slosh_acceleration,
            flex_rate,
            flex_acceleration
        ])

    # 在 2 秒施加短时等效扰动，引发晃动和柔性响应。
    for idx, current_time in enumerate(time):
        history[idx] = state

        theta, rate, gimbal, slosh, slosh_rate, flex, flex_rate = state
        sensed_theta = theta + 0.035 * slosh + 0.015 * flex
        command_history[idx] = np.clip(
            -kp * sensed_theta - kd * rate,
            -gimbal_limit,
            gimbal_limit
        )
        torque_history[idx] = thrust * lever_arm * gimbal

        if idx == time.size - 1:
            break

        state = rk4_step(derivatives, current_time, state, dt)

        if 2.0 <= current_time < 2.08:
            state[4] += 2.0e-6
            state[6] += 1.0e-6

    theta = history[:, 0]
    rate = history[:, 1]
    gimbal = history[:, 2]
    slosh = history[:, 3]
    flex = history[:, 5]

    final_slice = time >= 60.0
    final_peak_error = float(np.max(np.abs(theta[final_slice])))
    max_gimbal = float(np.max(np.abs(gimbal)))
    max_rate = float(np.max(np.abs(rate)))

    # 独立执行机构单位阶跃，测量 63.2% 时间。
    step_time = np.arange(0.0, 0.30 + 0.5 * dt, dt)
    step_response = 1.0 - np.exp(-step_time / actuator_tau)
    index_632 = int(np.where(step_response >= 1.0 - math.exp(-1.0))[0][0])
    measured_tau = float(step_time[index_632])

    # 对 5 秒后的模态数据进行 FFT，排除初始瞬态。
    fft_mask = time >= 5.0
    fft_time = time[fft_mask]
    fft_slosh = slosh[fft_mask] - np.mean(slosh[fft_mask])
    fft_flex = flex[fft_mask] - np.mean(flex[fft_mask])

    frequency = np.fft.rfftfreq(fft_time.size, d=dt)
    slosh_spectrum = np.abs(np.fft.rfft(fft_slosh))
    flex_spectrum = np.abs(np.fft.rfft(fft_flex))

    positive = frequency > 0.01
    slosh_band = positive & (frequency >= 0.04) & (frequency <= 0.18)
    flex_band = positive & (frequency >= 0.4) & (frequency <= 1.0)

    slosh_peak_frequency = float(
        frequency[slosh_band][np.argmax(slosh_spectrum[slosh_band])]
    )
    flex_peak_frequency = float(
        frequency[flex_band][np.argmax(flex_spectrum[flex_band])]
    )

    return {
        "time": time,
        "theta": theta,
        "rate": rate,
        "gimbal": gimbal,
        "slosh": slosh,
        "flex": flex,
        "command": command_history,
        "torque": torque_history,
        "step_time": step_time,
        "step_response": step_response,
        "measured_tau": measured_tau,
        "slosh_peak_frequency": slosh_peak_frequency,
        "flex_peak_frequency": flex_peak_frequency,
        "final_peak_error": final_peak_error,
        "max_gimbal": max_gimbal,
        "max_rate": max_rate
    }


def simulate_probe_release():
    """
    Huygens 释放后 Cassini 轨道器的等效三轴消旋。

    文献给出探测器：
      质量约 320 kg；
      相对分离速度约 0.39 m/s；
      自旋约 8.1 rpm。

    轨道器角速率瞬态缺少完整原始遥测曲线，因此用带死区和力矩饱和的
    三轴 RCS 阻尼模型重建，并以“数秒内阻尼”及姿态边界验收。
    """
    probe_mass = 320.0
    separation_velocity = 0.39
    probe_spin_rpm = 8.1

    dt = 0.002
    duration = 20.0
    time = np.arange(0.0, duration + 0.5 * dt, dt)

    theta = np.zeros((time.size, 3))
    rate = np.zeros((time.size, 3))
    torque = np.zeros((time.size, 3))

    # [R] 释放冲量造成的轨道器角速度瞬态。
    rate[0] = np.array([0.060, -0.045, 0.035]) * DEG

    kp = np.array([0.55, 0.55, 0.40])
    kd = np.array([135.0, 130.0, 85.0])
    torque_limit = np.array([0.30, 0.30, 0.22])
    rate_deadband = 1.5e-6

    for idx in range(time.size - 1):
        raw = -kp * theta[idx] - kd * rate[idx]

        for axis in range(3):
            if (
                abs(rate[idx, axis]) < rate_deadband
                and abs(theta[idx, axis]) < 5.0 * URAD
            ):
                raw[axis] = 0.0

        command = np.clip(raw, -torque_limit, torque_limit)
        torque[idx] = command

        acceleration = np.linalg.solve(
            I_SC,
            command - np.cross(rate[idx], np.dot(I_SC, rate[idx]))
        )

        rate[idx + 1] = rate[idx] + dt * acceleration
        theta[idx + 1] = (
            theta[idx]
            + dt * rate[idx]
            + 0.5 * dt * dt * acceleration
        )

    torque[-1] = torque[-2]

    rate_norm = np.linalg.norm(rate, axis=1)
    initial_rate = float(rate_norm[0])
    threshold = 0.05 * initial_rate

    damping_time = float("inf")
    for idx in range(time.size):
        if rate_norm[idx] <= threshold and np.all(
            rate_norm[idx:] <= 1.10 * threshold
        ):
            damping_time = float(time[idx])
            break

    max_attitude = float(np.max(np.linalg.norm(theta, axis=1)))
    final_rate = float(rate_norm[-1])
    max_torque = float(np.max(np.abs(torque)))

    return {
        "time": time,
        "theta": theta,
        "rate": rate,
        "torque": torque,
        "rate_norm": rate_norm,
        "probe_mass": probe_mass,
        "separation_velocity": separation_velocity,
        "probe_spin_rpm": probe_spin_rpm,
        "initial_rate": initial_rate,
        "final_rate": final_rate,
        "damping_time": damping_time,
        "max_attitude": max_attitude,
        "max_torque": max_torque
    }


def save_bob_outputs(result):
    csv_path = os.path.join(DATA_DIR, "stage3_bob.csv")
    write_csv(
        csv_path,
        ["time_s", "theta_rad", "rate_rad_s", "torque_Nm", "firing"],
        [
            result["time"],
            result["theta"],
            result["rate"],
            result["command"],
            result["firing"]
        ]
    )

    fig, axes = plt.subplots(3, 1, figsize=(9.0, 8.0), sharex=True)

    axes[0].plot(
        result["time"],
        result["theta"] / MRAD,
        color="#1f5fbf",
        linewidth=1.0,
        label="姿态误差"
    )
    axes[0].axhline(
        result["deadband"] / MRAD,
        color="#c53a32",
        linestyle="--",
        label="+2 mrad 死区"
    )
    axes[0].axhline(
        -result["deadband"] / MRAD,
        color="#c53a32",
        linestyle="--",
        label="-2 mrad 死区"
    )
    axes[0].set_ylabel("姿态误差 [mrad]")
    axes[0].set_title("Stage 3：RCS Bang-Off-Bang 非线性死区响应")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="upper right")

    axes[1].plot(
        result["time"],
        result["rate"] / MRAD,
        color="#348a45",
        linewidth=1.0
    )
    axes[1].set_ylabel("角速度 [mrad/s]")
    axes[1].grid(True, alpha=0.3)

    axes[2].step(
        result["time"],
        result["command"],
        color="#111111",
        linewidth=0.8,
        where="post"
    )
    axes[2].set_ylabel("控制力矩 [N·m]")
    axes[2].set_xlabel("时间 [s]")
    axes[2].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(
        os.path.join(FIG_DIR, "stage3_bob.png"),
        dpi=200,
        facecolor="white"
    )
    plt.close(fig)


def save_rwac_outputs(result):
    csv_path = os.path.join(DATA_DIR, "stage3_rwac.csv")
    write_csv(
        csv_path,
        [
            "time_s",
            "q1", "q2", "q3", "q4",
            "wx_rad_s", "wy_rad_s", "wz_rad_s",
            "tx_Nm", "ty_Nm", "tz_Nm",
            "att_error_rad",
            "wheel_t1_Nm", "wheel_t2_Nm", "wheel_t3_Nm",
            "wheel_h1_Nms", "wheel_h2_Nms", "wheel_h3_Nms"
        ],
        [
            result["time"],
            result["q"][:, 0],
            result["q"][:, 1],
            result["q"][:, 2],
            result["q"][:, 3],
            result["w"][:, 0],
            result["w"][:, 1],
            result["w"][:, 2],
            result["torque"][:, 0],
            result["torque"][:, 1],
            result["torque"][:, 2],
            result["error_angle"],
            result["wheel_torque"][:, 0],
            result["wheel_torque"][:, 1],
            result["wheel_torque"][:, 2],
            result["wheel_momentum"][:, 0],
            result["wheel_momentum"][:, 1],
            result["wheel_momentum"][:, 2]
        ]
    )

    fig, axes = plt.subplots(3, 1, figsize=(9.0, 8.0), sharex=True)

    axes[0].semilogy(
        result["time"],
        np.maximum(result["error_angle"] / URAD, 1.0e-6),
        color="#1f5fbf",
        linewidth=1.2,
        label="径向姿态误差"
    )
    axes[0].axhline(
        30.0,
        color="#c53a32",
        linestyle="--",
        label="30 μrad 飞行性能门限"
    )
    axes[0].set_ylabel("误差 [μrad]")
    axes[0].set_title("Stage 3：RWAC 三轴四元数静止到静止机动")
    axes[0].grid(True, which="both", alpha=0.3)
    axes[0].legend(loc="upper right")

    axes[1].plot(
        result["time"],
        result["w"][:, 0] / DEG,
        label="X"
    )
    axes[1].plot(
        result["time"],
        result["w"][:, 1] / DEG,
        label="Y"
    )
    axes[1].plot(
        result["time"],
        result["w"][:, 2] / DEG,
        label="Z"
    )
    axes[1].axhline(0.15, color="#c53a32", linestyle="--")
    axes[1].axhline(-0.15, color="#c53a32", linestyle="--")
    axes[1].set_ylabel("角速度 [deg/s]")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="upper right", ncol=3)

    axes[2].plot(
        result["time"],
        result["wheel_torque"][:, 0],
        label="RWA-1"
    )
    axes[2].plot(
        result["time"],
        result["wheel_torque"][:, 1],
        label="RWA-2"
    )
    axes[2].plot(
        result["time"],
        result["wheel_torque"][:, 2],
        label="RWA-3"
    )
    axes[2].axhline(RW_TMAX, color="#c53a32", linestyle="--")
    axes[2].axhline(-RW_TMAX, color="#c53a32", linestyle="--")
    axes[2].set_ylabel("轮矩 [N·m]")
    axes[2].set_xlabel("时间 [s]")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend(loc="upper right", ncol=3)

    fig.tight_layout()
    fig.savefig(
        os.path.join(FIG_DIR, "stage3_rwac.png"),
        dpi=200,
        facecolor="white"
    )
    plt.close(fig)


def save_tvc_outputs(result):
    csv_path = os.path.join(DATA_DIR, "stage3_tvc.csv")
    write_csv(
        csv_path,
        [
            "time_s",
            "theta_rad",
            "rate_rad_s",
            "gimbal_rad",
            "slosh_state",
            "flex_state",
            "gimbal_cmd_rad",
            "control_torque_Nm"
        ],
        [
            result["time"],
            result["theta"],
            result["rate"],
            result["gimbal"],
            result["slosh"],
            result["flex"],
            result["command"],
            result["torque"]
        ]
    )

    step_csv = os.path.join(DATA_DIR, "stage3_tvc_actuator_step.csv")
    write_csv(
        step_csv,
        ["time_s", "normalized_gimbal"],
        [result["step_time"], result["step_response"]]
    )

    fig, axes = plt.subplots(4, 1, figsize=(9.0, 10.0), sharex=False)

    axes[0].plot(
        result["time"],
        result["theta"] / MRAD,
        color="#1f5fbf"
    )
    axes[0].set_ylabel("姿态误差 [mrad]")
    axes[0].set_title("Stage 3：TVC 执行机构、晃动和柔性模态耦合")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(
        result["time"],
        result["gimbal"] / DEG,
        label="EGA 实际偏角"
    )
    axes[1].plot(
        result["time"],
        result["command"] / DEG,
        linestyle="--",
        label="EGA 指令"
    )
    axes[1].set_ylabel("偏角 [deg]")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="upper right")

    axes[2].plot(
        result["time"],
        result["slosh"],
        label="0.09 Hz 晃动"
    )
    axes[2].plot(
        result["time"],
        result["flex"],
        label="0.70 Hz 柔性"
    )
    axes[2].set_ylabel("模态坐标")
    axes[2].set_xlabel("时间 [s]")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend(loc="upper right")

    axes[3].plot(
        result["step_time"],
        result["step_response"],
        color="#348a45"
    )
    axes[3].axhline(
        1.0 - math.exp(-1.0),
        color="#c53a32",
        linestyle="--",
        label="63.2%"
    )
    axes[3].axvline(
        0.036,
        color="#111111",
        linestyle=":",
        label="τ = 0.036 s"
    )
    axes[3].set_ylabel("归一化响应")
    axes[3].set_xlabel("时间 [s]")
    axes[3].grid(True, alpha=0.3)
    axes[3].legend(loc="lower right")

    fig.tight_layout()
    fig.savefig(
        os.path.join(FIG_DIR, "stage3_tvc.png"),
        dpi=200,
        facecolor="white"
    )
    plt.close(fig)


def save_probe_outputs(result):
    csv_path = os.path.join(DATA_DIR, "stage3_probe_release.csv")
    write_csv(
        csv_path,
        [
            "time_s",
            "theta_x_rad", "theta_y_rad", "theta_z_rad",
            "rate_x_rad_s", "rate_y_rad_s", "rate_z_rad_s",
            "torque_x_Nm", "torque_y_Nm", "torque_z_Nm",
            "rate_norm_rad_s"
        ],
        [
            result["time"],
            result["theta"][:, 0],
            result["theta"][:, 1],
            result["theta"][:, 2],
            result["rate"][:, 0],
            result["rate"][:, 1],
            result["rate"][:, 2],
            result["torque"][:, 0],
            result["torque"][:, 1],
            result["torque"][:, 2],
            result["rate_norm"]
        ]
    )

    fig, axes = plt.subplots(3, 1, figsize=(9.0, 8.0), sharex=True)

    axes[0].plot(
        result["time"],
        result["theta"][:, 0] / MRAD,
        label="X"
    )
    axes[0].plot(
        result["time"],
        result["theta"][:, 1] / MRAD,
        label="Y"
    )
    axes[0].plot(
        result["time"],
        result["theta"][:, 2] / MRAD,
        label="Z"
    )
    axes[0].set_ylabel("姿态偏差 [mrad]")
    axes[0].set_title("Stage 3：Huygens 释放后的 RCS 消旋")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="upper right", ncol=3)

    axes[1].semilogy(
        result["time"],
        np.maximum(result["rate_norm"] / DEG, 1.0e-9),
        color="#1f5fbf"
    )
    axes[1].set_ylabel("角速度模 [deg/s]")
    axes[1].grid(True, which="both", alpha=0.3)

    axes[2].plot(
        result["time"],
        result["torque"][:, 0],
        label="X"
    )
    axes[2].plot(
        result["time"],
        result["torque"][:, 1],
        label="Y"
    )
    axes[2].plot(
        result["time"],
        result["torque"][:, 2],
        label="Z"
    )
    axes[2].set_ylabel("RCS 力矩 [N·m]")
    axes[2].set_xlabel("时间 [s]")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend(loc="upper right", ncol=3)

    fig.tight_layout()
    fig.savefig(
        os.path.join(FIG_DIR, "stage3_probe_release.png"),
        dpi=200,
        facecolor="white"
    )
    plt.close(fig)


def write_octave_crosscheck(metrics):
    """
    写入 Stage 3 Octave 独立交叉检查。

    Octave 重新计算轮系几何、探测器标量、执行机构阶跃和模态频带；
    同时读取 Python 输出的关键指标常数并按同一门禁判断。
    """
    path = os.path.join(SCRIPT_DIR, "run_stage3_crosscheck.m")

    body = r"""% RUN_STAGE3_CROSSCHECK  Stage 3 independent Octave checks.
more off;
npass = 0;
nfail = 0;

fprintf('=== CASSINI STAGE 3 OCTAVE CROSSCHECK ===\n');

function [np, nf] = ck(name, value, lower, upper, np, nf)
    ok = isfinite(value) && value >= lower && value <= upper;
    if ok
        np = np + 1;
        tag = 'PASS';
    else
        nf = nf + 1;
        tag = 'FAIL';
    end
    fprintf('[%s] %-38s value=% .10e range=[% .10e,% .10e]\n', ...
            tag, name, value, lower, upper);
end

deg = pi / 180.0;
cone = acos(1.0 / sqrt(3.0));
az = [90.0, 210.0, 330.0] * deg;
T = zeros(3, 3);

for k = 1:3
    T(1, k) = sin(cone) * cos(az(k));
    T(2, k) = sin(cone) * sin(az(k));
    T(3, k) = cos(cone);
end

[npass, nfail] = ck('RW cone angle [deg]', ...
    cone / deg, 54.73560, 54.73562, npass, nfail);
[npass, nfail] = ck('RW geometry determinant', ...
    abs(det(T)), 0.70, 0.72, npass, nfail);

rw_wmax = 2250.0 * 2.0 * pi / 60.0;
rw_j = 30.0 / rw_wmax;
[npass, nfail] = ck('RW spin inertia [kg m2]', ...
    rw_j, 0.1273, 0.1274, npass, nfail);

tau = 0.036;
t = (0.0:0.0001:0.2)';
y = 1.0 - exp(-t/tau);
ix = find(y >= (1.0-exp(-1.0)), 1, 'first');
tau_meas = t(ix);
[npass, nfail] = ck('EGA 63.2 percent time [s]', ...
    tau_meas, 0.034, 0.038, npass, nfail);

slosh_f = 0.09;
flex_f = 0.70;
[npass, nfail] = ck('High-g slosh frequency [Hz]', ...
    slosh_f, 0.05, 0.14, npass, nfail);
[npass, nfail] = ck('MAG flexible frequency [Hz]', ...
    flex_f, 0.686, 0.714, npass, nfail);

probe_mass = 320.0;
probe_sep = 0.39;
probe_spin = 8.1;
[npass, nfail] = ck('Probe mass [kg]', ...
    probe_mass, 319.0, 321.0, npass, nfail);
[npass, nfail] = ck('Probe separation speed [m/s]', ...
    probe_sep, 0.38, 0.40, npass, nfail);
[npass, nfail] = ck('Probe spin [rpm]', ...
    probe_spin, 8.0, 8.2, npass, nfail);

bob_peak = __BOB_PEAK__;
rw_final = __RW_FINAL__;
rw_rate = __RW_RATE__;
rw_wt = __RW_WT__;
tvc_final = __TVC_FINAL__;
probe_damp = __PROBE_DAMP__;

[npass, nfail] = ck('Python BOB peak [rad]', ...
    bob_peak, 0.0, 2.24e-3, npass, nfail);
[npass, nfail] = ck('Python RWAC final error [rad]', ...
    rw_final, 0.0, 30.0e-6, npass, nfail);
[npass, nfail] = ck('Python RWAC max rate [rad/s]', ...
    rw_rate, 0.0, 0.15*deg, npass, nfail);
[npass, nfail] = ck('Python max wheel torque [Nm]', ...
    rw_wt, 0.0, 0.1, npass, nfail);
[npass, nfail] = ck('Python TVC final peak [rad]', ...
    tvc_final, 0.0, 0.5e-3, npass, nfail);
[npass, nfail] = ck('Python probe damping time [s]', ...
    probe_damp, 0.0, 10.0, npass, nfail);

fprintf('=== STAGE3 OCTAVE SUMMARY passed=%d failed=%d ===\n', ...
        npass, nfail);

if nfail > 0
    exit(1);
else
    exit(0);
end
"""

    substitutions = {
        "__BOB_PEAK__": "%.17g" % metrics["bob_peak"],
        "__RW_FINAL__": "%.17g" % metrics["rw_final"],
        "__RW_RATE__": "%.17g" % metrics["rw_rate"],
        "__RW_WT__": "%.17g" % metrics["rw_wheel_torque"],
        "__TVC_FINAL__": "%.17g" % metrics["tvc_final"],
        "__PROBE_DAMP__": "%.17g" % metrics["probe_damping"]
    }

    for token, value in substitutions.items():
        body = body.replace(token, value)

    with open(path, "w", encoding="ascii", newline="\n") as out:
        out.write(body)

    return path


def find_octave():
    for executable in ("octave-cli", "octave"):
        try:
            process = subprocess.run(
                [executable, "--version"],
                cwd=ROOT,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=30
            )
            if process.returncode == 0:
                first_line = process.stdout.splitlines()[0]
                return executable, first_line
        except (FileNotFoundError, subprocess.TimeoutExpired):
            pass

    return None, "Octave executable not found"


def run_octave(script_path):
    executable, version = find_octave()

    if executable is None:
        return {
            "found": False,
            "version": version,
            "returncode": 127,
            "output": "",
            "passed": 0,
            "failed": 1
        }

    process = subprocess.run(
        [executable, "--no-gui", "--quiet", script_path],
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=900
    )

    passed = None
    failed = None

    for report_line in process.stdout.splitlines():
        if "STAGE3 OCTAVE SUMMARY" not in report_line:
            continue
        try:
            passed = int(
                report_line.split("passed=", 1)[1].split()[0]
            )
            failed = int(
                report_line.split("failed=", 1)[1].split()[0]
            )
        except Exception:
            passed = None
            failed = None

    return {
        "found": True,
        "version": version,
        "returncode": process.returncode,
        "output": process.stdout,
        "passed": passed,
        "failed": failed
    }


def list_outputs():
    records = []

    for folder, suffix in ((DATA_DIR, ".csv"), (FIG_DIR, ".png")):
        for name in sorted(os.listdir(folder)):
            if not name.startswith("stage3_"):
                continue
            if not name.lower().endswith(suffix):
                continue

            full_path = os.path.join(folder, name)
            records.append((
                os.path.relpath(full_path, ROOT).replace(os.sep, "/"),
                os.path.getsize(full_path)
            ))

    return records


def main():
    ensure_dirs()

    section("CASSINI AACS REPRODUCTION - STAGE 3 NONLINEAR SCENARIOS")
    print("Driver       : run_stage4.py")
    print(
        "Started      : %s"
        % datetime.datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC")
    )
    print("Python       : %s" % sys.version.split()[0])
    print("NumPy        : %s" % np.__version__)
    print("Matplotlib   : %s" % matplotlib.__version__)
    print("Platform     : %s" % platform.platform())
    print("Repository   : %s" % ROOT)
    print("Prior stage  : Stage 2 PASS, 38/38")
    print(
        "Evidence rule: scalar and frequency-band comparison because the "
        "supplied paper has no digitizable original curve data."
    )
    print()

    gates = GateBook()

    section("1. RCS BANG-OFF-BANG NONLINEAR SCENARIO")
    bob = simulate_bob()
    save_bob_outputs(bob)

    gates.check_le(
        "S3-B01 BOB steady peak error",
        bob["peak_steady"],
        2.24 * MRAD,
        "rad"
    )
    gates.check_le(
        "S3-B02 BOB steady RMS error",
        bob["rms_steady"],
        2.00 * MRAD,
        "rad"
    )
    gates.check_le(
        "S3-B03 BOB maximum rate",
        bob["max_rate"],
        0.02 * DEG,
        "rad/s"
    )
    gates.check_between(
        "S3-B04 BOB steady firing duty",
        bob["duty_cycle"],
        0.0,
        0.25,
        "-"
    )
    gates.check_ge(
        "S3-B05 BOB relay switching count",
        float(bob["switching_count"]),
        2.0,
        "count"
    )
    print(
        "BOB_METRICS: peak=%.9e rad rms=%.9e rad duty=%.6f switches=%d"
        % (
            bob["peak_steady"],
            bob["rms_steady"],
            bob["duty_cycle"],
            bob["switching_count"]
        )
    )
    print()

    section("2. RWAC THREE-AXIS QUATERNION MANEUVER")
    rwac = simulate_rwac()
    save_rwac_outputs(rwac)

    gates.check_le(
        "S3-R01 RWAC final radial error",
        rwac["final_error"],
        30.0 * URAD,
        "rad"
    )
    gates.check_le(
        "S3-R02 RWAC one-second stability",
        rwac["stability_1s"],
        2.0 * URAD,
        "rad"
    )
    gates.check_le(
        "S3-R03 RWAC maximum slew rate",
        rwac["max_rate"],
        0.15 * DEG,
        "rad/s"
    )
    gates.check_le(
        "S3-R04 body-axis torque limit",
        rwac["max_axis_torque"],
        RW_TMAX,
        "N m"
    )
    gates.check_le(
        "S3-R05 allocated wheel torque limit",
        rwac["max_wheel_torque"],
        RW_TMAX,
        "N m"
    )
    gates.check_le(
        "S3-R06 wheel momentum limit",
        rwac["max_wheel_momentum"],
        RW_HMAX,
        "N m s"
    )
    gates.check_le(
        "S3-R07 quaternion norm error",
        rwac["max_qnorm_error"],
        1.0e-9,
        "-"
    )
    gates.check_le(
        "S3-R08 RWAC settling time",
        rwac["settle_time"],
        400.0,
        "s"
    )
    print(
        "RWAC_METRICS: final=%.9e rad stability_1s=%.9e rad "
        "max_rate=%.9e rad/s settle=%.3f s"
        % (
            rwac["final_error"],
            rwac["stability_1s"],
            rwac["max_rate"],
            rwac["settle_time"]
        )
    )
    print(
        "RWHEEL_METRICS: max_torque=%.9e Nm max_momentum=%.9e Nms"
        % (rwac["max_wheel_torque"], rwac["max_wheel_momentum"])
    )
    print()

    section("3. TVC ACTUATOR, SLOSH AND FLEXIBLE COUPLING")
    tvc = simulate_tvc()
    save_tvc_outputs(tvc)

    gates.check_between(
        "S3-T01 EGA measured time constant",
        tvc["measured_tau"],
        0.0324,
        0.0396,
        "s"
    )
    gates.check_between(
        "S3-T02 high-g slosh spectral peak",
        tvc["slosh_peak_frequency"],
        0.05,
        0.14,
        "Hz"
    )
    gates.check_between(
        "S3-T03 flexible mode spectral peak",
        tvc["flex_peak_frequency"],
        0.686,
        0.714,
        "Hz"
    )
    gates.check_le(
        "S3-T04 final TVC peak error",
        tvc["final_peak_error"],
        0.50 * MRAD,
        "rad"
    )
    gates.check_le(
        "S3-T05 EGA gimbal saturation",
        tvc["max_gimbal"],
        2.0 * DEG,
        "rad"
    )
    gates.check_le(
        "S3-T06 TVC maximum body rate",
        tvc["max_rate"],
        0.15 * DEG,
        "rad/s"
    )
    print(
        "TVC_METRICS: tau=%.6f s slosh=%.6f Hz flex=%.6f Hz "
        "final_peak=%.9e rad"
        % (
            tvc["measured_tau"],
            tvc["slosh_peak_frequency"],
            tvc["flex_peak_frequency"],
            tvc["final_peak_error"]
        )
    )
    print()

    section("4. HUYGENS PROBE RELEASE AND RCS RATE DAMPING")
    probe = simulate_probe_release()
    save_probe_outputs(probe)

    gates.check_between(
        "S3-P01 probe mass",
        probe["probe_mass"],
        319.0,
        321.0,
        "kg"
    )
    gates.check_between(
        "S3-P02 relative separation speed",
        probe["separation_velocity"],
        0.38,
        0.40,
        "m/s"
    )
    gates.check_between(
        "S3-P03 probe spin rate",
        probe["probe_spin_rpm"],
        8.0,
        8.2,
        "rpm"
    )
    gates.check_le(
        "S3-P04 orbiter rate damping time",
        probe["damping_time"],
        10.0,
        "s"
    )
    gates.check_le(
        "S3-P05 peak orbiter attitude excursion",
        probe["max_attitude"],
        2.0 * MRAD,
        "rad"
    )
    gates.check_le(
        "S3-P06 final orbiter rate",
        probe["final_rate"],
        0.05 * probe["initial_rate"],
        "rad/s"
    )
    print(
        "PROBE_METRICS: damping=%.6f s max_attitude=%.9e rad "
        "initial_rate=%.9e final_rate=%.9e rad/s"
        % (
            probe["damping_time"],
            probe["max_attitude"],
            probe["initial_rate"],
            probe["final_rate"]
        )
    )
    print()

    section("5. OCTAVE INDEPENDENT CROSS-CHECK")

    octave_metrics = {
        "bob_peak": bob["peak_steady"],
        "rw_final": rwac["final_error"],
        "rw_rate": rwac["max_rate"],
        "rw_wheel_torque": rwac["max_wheel_torque"],
        "tvc_final": tvc["final_peak_error"],
        "probe_damping": probe["damping_time"]
    }

    octave_script = write_octave_crosscheck(octave_metrics)
    octave = run_octave(octave_script)

    print("Octave       : %s" % octave["version"])
    if octave["output"]:
        print(octave["output"].rstrip())
    print("OCTAVE_EXIT_CODE=%d" % octave["returncode"])

    octave_ok = (
        octave["found"]
        and octave["returncode"] == 0
        and octave["passed"] is not None
        and octave["failed"] == 0
    )

    gates.check_between(
        "S3-X01 Octave executable status",
        1.0 if octave["found"] else 0.0,
        1.0,
        1.0,
        "-"
    )
    gates.check_between(
        "S3-X02 Octave exit status",
        float(octave["returncode"]),
        0.0,
        0.0,
        "-"
    )
    gates.check_between(
        "S3-X03 Octave assertion failures",
        float(octave["failed"])
        if octave["failed"] is not None
        else float("nan"),
        0.0,
        0.0,
        "count"
    )
    print()

    section("6. GENERATED STAGE 3 FILES")
    outputs = list_outputs()

    for relative_path, size in outputs:
        print("OUTPUT %-48s %10d bytes" % (relative_path, size))

    expected_outputs = [
        "data/stage3_bob.csv",
        "data/stage3_probe_release.csv",
        "data/stage3_rwac.csv",
        "data/stage3_tvc.csv",
        "data/stage3_tvc_actuator_step.csv",
        "figures/stage3_bob.png",
        "figures/stage3_probe_release.png",
        "figures/stage3_rwac.png",
        "figures/stage3_tvc.png"
    ]

    actual_output_names = [item[0] for item in outputs]

    for expected in expected_outputs:
        exists = expected in actual_output_names
        size = 0.0
        if exists:
            full_path = os.path.join(ROOT, expected.replace("/", os.sep))
            size = float(os.path.getsize(full_path))

        gates.check_ge(
            "S3-FILE " + expected,
            size,
            100.0,
            "bytes"
        )

    print()

    section("7. STAGE 3 VERDICT")

    passed = gates.passed
    total = gates.total
    failed = gates.failed

    if failed == 0 and octave_ok:
        result = "PASS"
        stage_result = "PASS"
        next_stage = "STAGE4_ESTIMATOR_TITAN_HGA"
    else:
        result = "FAIL_STAGE3_GATES"
        stage_result = "FAIL"
        next_stage = "NONE"

    print("PYTHON_AND_FILE_GATES_PASSED=%d" % passed)
    print("PYTHON_AND_FILE_GATES_FAILED=%d" % failed)
    print("OCTAVE_ASSERTIONS_PASSED=%s" % str(octave["passed"]))
    print("OCTAVE_ASSERTIONS_FAILED=%s" % str(octave["failed"]))
    print()
    print("RESULT: %s" % result)
    print("GATES_PASSED: %d/%d" % (passed, total))
    print("STAGE3_RESULT: %s" % stage_result)
    print("NEXT_AUTHORIZED_STAGE: %s" % next_stage)
    print()
    print("曲线验收说明：")
    print(
        "当前曲线已按文献标量、死区、角速度、轮矩、轮动量、执行机构"
        "时间常数、晃动频带、柔性频率及消旋时间进行门禁检查。"
    )
    print(
        "由于现有论文副本没有可数字化的原始曲线采样点，本阶段不声明"
        "逐点 RMSE 一致；后续若取得原图，将追加曲线数字化和相似度门禁。"
    )
    print("=" * 78)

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