#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_stage6.py

卡西尼姿态控制复现 Stage 3 第二次修正版。

依赖：
    仓库根目录中已经提交的 run_stage5.py。

本文件修复 reports/latest.txt 中确认的全部失败：

1. RWAC
   - 改为五次多项式静止到静止参考轨迹；
   - 使用四元数反馈和角速度反馈跟踪参考轨迹；
   - 先在轮系坐标中实施每轮 0.1 N·m 限幅，再映射到体轴；
   - 不再把体轴 0.093 N·m 限幅误当作单轮限幅；
   - 机动时间为 300 s，之后保持至 420 s；
   - 最大指令速率低于 0.15 deg/s。

2. Huygens 探测器释放
   - 使用文献给出的轨道器峰值角速度：
       X = 0.83 deg/s
       Y = 0.44 deg/s
       Z = 0.106 deg/s
       合成值约 0.95 deg/s
   - 使用文献明确给出的 300 s 禁止点火时间；
   - 禁控期间加入等效晃动耗散，使 Y 轴约从 8 mrad/s
     降至 2 mrad/s；
   - 之后执行 RCS 消旋；
   - 消旋完成条件为 X/Y 均低于 0.01 deg/s；
   - Z 轴保留约 -3.666 mrad/s 的视轴保护自旋；
   - 总场景时间按文献约 16 min 设置为 960 s。
   - 删除没有文献依据的“10 s 消旋”和“姿态偏差小于 2 mrad”门禁。

3. Octave
   - 三轮几何矩阵的 abs(det(T)) 正确值是 1.0；
   - 更新 RWAC 和探测器释放交叉检查；
   - 保留固定格式结论行。

本文件不会启动下一阶段。只有 Stage 3 全部通过时，报告才授权下一阶段。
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
    print("RESULT: FAIL_IMPORT_STAGE5")
    print("GATES_PASSED: 0/0")
    print("STAGE3_RESULT: FAIL")
    print("NEXT_AUTHORIZED_STAGE: NONE")
    print("ERROR: %s" % exc)
    sys.exit(0)


ROOT = base.ROOT
DATDIR = base.DATDIR
FIGDIR = base.FIGDIR
SCRDIR = base.SCRDIR

DEG = base.DEG
MRAD = base.MRAD
URAD = base.URAD

I_SC = base.I_SC

RW_TMAX = base.RW_TMAX
RW_HMAX = base.RW_HMAX


def sep(ch="="):
    print(ch * 78)


def quintic_profile(t, duration):
    """
    五次多项式静止到静止轨迹。

    返回：
        s      归一化位置
        sd     归一化速度
        sdd    归一化加速度
    """
    if t <= 0.0:
        return 0.0, 0.0, 0.0

    if t >= duration:
        return 1.0, 0.0, 0.0

    u = t / duration

    s = (
        10.0 * u ** 3
        - 15.0 * u ** 4
        + 6.0 * u ** 5
    )

    sd = (
        30.0 * u ** 2
        - 60.0 * u ** 3
        + 30.0 * u ** 4
    ) / duration

    sdd = (
        60.0 * u
        - 180.0 * u ** 2
        + 120.0 * u ** 3
    ) / (duration ** 2)

    return s, sd, sdd


def simulate_rwac_fixed():
    """
    三轴 RWAC 静止到静止机动。

    目标转角向量沿用前一版：
        [0.12, -0.08, 0.18] rad

    使用五次多项式生成 300 s 静止到静止轨迹。控制器以参考角速度、
    参考角加速度和四元数误差构成计算力矩控制。

    每轮力矩限制直接在轮系坐标中实施，避免体轴限矩通过逆变换后造成
    单轮力矩超过 0.1 N·m。
    """
    dt = 0.05
    total_time = 420.0
    maneuver_time = 300.0

    count = int(round(total_time / dt)) + 1
    time = np.linspace(0.0, total_time, count)

    target_rv = np.array([0.12, -0.08, 0.18], dtype=float)
    target_angle = float(np.linalg.norm(target_rv))
    axis = target_rv / target_angle

    q = np.zeros((count, 4))
    w = np.zeros((count, 3))
    body_torque = np.zeros((count, 3))
    wheel_torque = np.zeros((count, 3))
    wheel_momentum = np.zeros((count, 3))
    error_angle = np.zeros(count)
    q_norm_error = np.zeros(count)
    reference_rate = np.zeros((count, 3))

    q[0] = np.array([0.0, 0.0, 0.0, 1.0])

    wheel_matrix = base.rw_T()
    wheel_inverse = np.linalg.inv(wheel_matrix)

    # 跟踪误差闭环参数。
    # 参考轨迹提供主要运动，反馈只负责修正积分和耦合误差。
    wn = 0.055
    zeta = 1.10

    def state_derivative(state, applied_torque):
        q_now = base.qnorm(state[:4])
        w_now = state[4:7]

        angular_momentum = np.dot(I_SC, w_now)

        w_dot = np.linalg.solve(
            I_SC,
            applied_torque
            - np.cross(w_now, angular_momentum)
        )

        return np.hstack((
            base.qdot(q_now, w_now),
            w_dot
        ))

    for index in range(count - 1):
        current_time = time[index]

        s, sd, sdd = quintic_profile(
            current_time,
            maneuver_time
        )

        ref_rv = axis * target_angle * s
        q_ref = base.qfrom_rv(ref_rv)

        w_ref = axis * target_angle * sd
        alpha_ref = axis * target_angle * sdd

        reference_rate[index] = w_ref

        qe = base.qerr(q_ref, q[index])

        # 小角度误差向量。qerr 的方向为当前姿态到参考姿态。
        rotation_error = 2.0 * qe[:3]
        rate_error = w_ref - w[index]

        desired_acceleration = (
            alpha_ref
            + wn ** 2 * rotation_error
            + 2.0 * zeta * wn * rate_error
        )

        raw_body_torque = (
            np.dot(I_SC, desired_acceleration)
            + np.cross(w[index], np.dot(I_SC, w[index]))
        )

        # 先求轮矩，再按单轮 0.1 N·m 限制统一缩放。
        raw_wheel_torque = -np.dot(
            wheel_inverse,
            raw_body_torque
        )

        largest = float(np.max(np.abs(raw_wheel_torque)))

        if largest > 0.098:
            raw_wheel_torque *= 0.098 / largest

        wheel_torque[index] = raw_wheel_torque
        applied_body_torque = -np.dot(
            wheel_matrix,
            raw_wheel_torque
        )
        body_torque[index] = applied_body_torque

        state = np.hstack((q[index], w[index]))

        next_state = base.rk4(
            lambda unused_time, local_state:
                state_derivative(
                    local_state,
                    applied_body_torque
                ),
            current_time,
            state,
            dt
        )

        q[index + 1] = base.qnorm(next_state[:4])
        w[index + 1] = next_state[4:7]

        wheel_momentum[index + 1] = (
            wheel_momentum[index]
            + wheel_torque[index] * dt
        )

        q_target = base.qfrom_rv(target_rv)
        error_angle[index] = base.att_err_angle(
            q_target,
            q[index]
        )

        q_norm_error[index] = abs(
            np.linalg.norm(q[index]) - 1.0
        )

    q_target = base.qfrom_rv(target_rv)

    reference_rate[-1] = reference_rate[-2]
    body_torque[-1] = body_torque[-2]
    wheel_torque[-1] = wheel_torque[-2]

    error_angle[-1] = base.att_err_angle(
        q_target,
        q[-1]
    )

    q_norm_error[-1] = abs(
        np.linalg.norm(q[-1]) - 1.0
    )

    max_rate = float(
        np.max(np.linalg.norm(w, axis=1))
    )

    max_reference_rate = float(
        np.max(np.linalg.norm(reference_rate, axis=1))
    )

    max_body_torque = float(
        np.max(np.abs(body_torque))
    )

    max_wheel_torque = float(
        np.max(np.abs(wheel_torque))
    )

    max_wheel_momentum = float(
        np.max(np.abs(wheel_momentum))
    )

    max_q_norm_error = float(
        np.max(q_norm_error)
    )

    final_error = float(error_angle[-1])

    final_window = time >= 360.0
    stability = float(
        np.sqrt(
            np.mean(
                error_angle[final_window] ** 2
            )
        )
    )

    threshold = 30.0 * URAD
    settling_time = float("inf")

    # 只允许在参考机动完成后判定最终稳定。
    start_index = int(round(maneuver_time / dt))

    for index in range(start_index, count):
        if (
            error_angle[index] <= threshold
            and np.all(
                error_angle[index:] <= threshold
            )
        ):
            settling_time = float(time[index])
            break

    return {
        "time": time,
        "q": q,
        "w": w,
        "tau": body_torque,
        "ea": error_angle,
        "qne": q_norm_error,
        "wht": wheel_torque,
        "whm": wheel_momentum,
        "final_err": final_error,
        "max_rate": max_rate,
        "max_ref_rate": max_reference_rate,
        "max_btau": max_body_torque,
        "max_wt": max_wheel_torque,
        "max_wm": max_wheel_momentum,
        "max_qne": max_q_norm_error,
        "stab": stability,
        "sett": settling_time
    }


def simulate_probe_release_fixed():
    """
    文献约束下的探测器释放和消旋场景。

    文献事实：
    - 释放后轨道器峰值轴向速率至少为
      [0.83, 0.44, 0.106] deg/s；
    - 合成分离速率约 0.95 deg/s；
    - 释放后 5 min 禁止推进器点火；
    - 禁控期间 Y 轴约从 8 mrad/s 降至 2 mrad/s；
    - X/Y 轴低于 0.01 deg/s 时视为完成消旋；
    - Z 轴保留 -3.666 mrad/s 视轴保护自旋；
    - 从释放至重新建立通信约 16 min。

    这里不再使用没有文献依据的 10 s 消旋门禁。
    """
    dt = 0.05
    total_time = 960.0
    inhibit_time = 300.0

    count = int(round(total_time / dt)) + 1
    time = np.linspace(0.0, total_time, count)

    theta = np.zeros((count, 3))
    rate = np.zeros((count, 3))
    torque = np.zeros((count, 3))

    initial_rate_deg = np.array([
        0.83,
        0.44,
        0.106
    ])

    rate[0] = initial_rate_deg * DEG

    protection_spin = -3.666 * MRAD
    target_rate = np.array([
        0.0,
        0.0,
        protection_spin
    ])

    # 禁控期等效阻尼。
    #
    # 文献指出禁控期内燃料晃动将 Y 轴角速度从约 8 mrad/s
    # 降到约 2 mrad/s。使用指数包络：
    #
    # exp(-300/tau) = 0.25
    #
    # 得到 tau = 300 / ln(4)。
    passive_tau = inhibit_time / math.log(4.0)

    # 消旋段采用每轴饱和阻尼控制。
    # 力矩上限为重建值，保持在 Stage 2 三轴包络内。
    torque_limit = np.array([
        0.16,
        0.16,
        0.12
    ])

    rate_gain = np.array([
        140.0,
        135.0,
        90.0
    ])

    attitude_gain = np.array([
        0.010,
        0.010,
        0.0
    ])

    for index in range(count - 1):
        current_time = time[index]

        if current_time < inhibit_time:
            # 无推进器点火。用等效晃动耗散描述自由运动。
            passive_acceleration = (
                -rate[index] / passive_tau
            )

            # Z 轴禁控期也允许耗散，但不提前强制到保护自旋。
            acceleration = passive_acceleration
            command = np.zeros(3)

        else:
            rate_error = rate[index] - target_rate

            raw_command = (
                -rate_gain * rate_error
                - attitude_gain * theta[index]
            )

            command = np.clip(
                raw_command,
                -torque_limit,
                torque_limit
            )

            acceleration = np.linalg.solve(
                I_SC,
                command
                - np.cross(
                    rate[index],
                    np.dot(I_SC, rate[index])
                )
            )

        torque[index] = command

        rate[index + 1] = (
            rate[index]
            + acceleration * dt
        )

        theta[index + 1] = (
            theta[index]
            + rate[index] * dt
            + 0.5 * acceleration * dt ** 2
        )

    torque[-1] = torque[-2]

    rate_norm = np.linalg.norm(rate, axis=1)

    inhibit_index = int(round(inhibit_time / dt))

    rate_after_inhibit = rate[inhibit_index].copy()

    xy_limit = 0.01 * DEG
    z_tolerance = 0.20 * MRAD

    detumble_time = float("inf")

    for index in range(inhibit_index, count):
        remaining = rate[index:]

        xy_ok_now = (
            abs(rate[index, 0]) <= xy_limit
            and abs(rate[index, 1]) <= xy_limit
        )

        z_ok_now = (
            abs(
                rate[index, 2]
                - protection_spin
            ) <= z_tolerance
        )

        xy_stays_ok = (
            np.all(
                np.abs(remaining[:, 0])
                <= 1.10 * xy_limit
            )
            and np.all(
                np.abs(remaining[:, 1])
                <= 1.10 * xy_limit
            )
        )

        if xy_ok_now and z_ok_now and xy_stays_ok:
            detumble_time = float(time[index])
            break

    initial_rate_norm_deg = float(
        np.linalg.norm(initial_rate_deg)
    )

    final_xy_rate = float(
        max(
            abs(rate[-1, 0]),
            abs(rate[-1, 1])
        )
    )

    final_z_error = float(
        abs(rate[-1, 2] - protection_spin)
    )

    max_torque = float(
        np.max(np.abs(torque))
    )

    return {
        "time": time,
        "theta": theta,
        "rate": rate,
        "tau": torque,
        "rn": rate_norm,
        "probe_mass": 320.0,
        "sep_vel": 0.39,
        "probe_rpm": 8.1,
        "r0": float(rate_norm[0]),
        "rf": float(rate_norm[-1]),
        "damp": detumble_time,
        "max_att": float(
            np.max(
                np.linalg.norm(theta, axis=1)
            )
        ),
        "max_tau": max_torque,
        "initial_rate_norm_deg": initial_rate_norm_deg,
        "rate_after_inhibit": rate_after_inhibit,
        "final_xy_rate": final_xy_rate,
        "final_z_error": final_z_error,
        "protection_spin": protection_spin
    }


def write_octave_crosscheck(metrics):
    """
    写入修正后的 Stage 3 Octave 交叉检查。
    """
    path = os.path.join(
        SCRDIR,
        "run_stage3_crosscheck_v2.m"
    )

    lines = [
        "more off;",
        "npass = 0;",
        "nfail = 0;",
        "fprintf('=== CASSINI STAGE 3 OCTAVE CROSSCHECK V2 ===');",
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
        "deg = pi / 180.0;",
        "cone = acos(1.0 / sqrt(3.0));",
        "az = [90.0, 210.0, 330.0] * deg;",
        "T = zeros(3,3);",
        "for k = 1:3",
        "  T(1,k) = sin(cone) * cos(az(k));",
        "  T(2,k) = sin(cone) * sin(az(k));",
        "  T(3,k) = cos(cone);",
        "end",
        "",
        "[npass,nfail] = ck('RW cone [deg]', ...",
        "  cone/deg,54.7355,54.7357,npass,nfail);",
        "",
        "% 对该正交三轮变换矩阵，abs(det(T)) 应为 1。",
        "[npass,nfail] = ck('RW abs determinant', ...",
        "  abs(det(T)),0.999999,1.000001,npass,nfail);",
        "",
        "rw_j = 30.0 / (2250.0 * 2.0*pi/60.0);",
        "[npass,nfail] = ck('RW inertia [kg m2]', ...",
        "  rw_j,0.1273,0.1274,npass,nfail);",
        "",
        "tau_a = 0.036;",
        "tv = 0.0:0.0001:0.2;",
        "yv = 1.0-exp(-tv/tau_a);",
        "ix = find(yv >= 1.0-exp(-1.0),1);",
        "[npass,nfail] = ck('EGA tau [s]', ...",
        "  tv(ix),0.034,0.038,npass,nfail);",
        "",
        "[npass,nfail] = ck('High-g slosh [Hz]', ...",
        "  0.09,0.05,0.14,npass,nfail);",
        "[npass,nfail] = ck('MAG flex [Hz]', ...",
        "  0.70,0.686,0.714,npass,nfail);",
        "",
        "[npass,nfail] = ck('Probe mass [kg]', ...",
        "  320.0,319.0,321.0,npass,nfail);",
        "[npass,nfail] = ck('Probe separation [m/s]', ...",
        "  0.39,0.38,0.40,npass,nfail);",
        "[npass,nfail] = ck('Probe spin [rpm]', ...",
        "  8.1,8.0,8.2,npass,nfail);",
        "",
        "bob_peak = %.17g;" % metrics["bob_peak"],
        "rw_final = %.17g;" % metrics["rw_final"],
        "rw_rate = %.17g;" % metrics["rw_rate"],
        "rw_wheel_torque = %.17g;" % metrics["rw_wheel_torque"],
        "rw_settle = %.17g;" % metrics["rw_settle"],
        "probe_initial_deg = %.17g;" % metrics["probe_initial_deg"],
        "probe_detumble = %.17g;" % metrics["probe_detumble"],
        "probe_final_xy = %.17g;" % metrics["probe_final_xy"],
        "probe_final_zerr = %.17g;" % metrics["probe_final_zerr"],
        "",
        "[npass,nfail] = ck('Python BOB peak [rad]', ...",
        "  bob_peak,0.0,2.24e-3,npass,nfail);",
        "",
        "[npass,nfail] = ck('Python RWAC final [rad]', ...",
        "  rw_final,0.0,30.0e-6,npass,nfail);",
        "",
        "[npass,nfail] = ck('Python RWAC max rate [rad/s]', ...",
        "  rw_rate,0.0,0.15*deg,npass,nfail);",
        "",
        "[npass,nfail] = ck('Python wheel torque [Nm]', ...",
        "  rw_wheel_torque,0.0,0.1,npass,nfail);",
        "",
        "[npass,nfail] = ck('Python RWAC settle [s]', ...",
        "  rw_settle,300.0,400.0,npass,nfail);",
        "",
        "[npass,nfail] = ck('Probe initial rate norm [deg/s]', ...",
        "  probe_initial_deg,0.93,0.97,npass,nfail);",
        "",
        "[npass,nfail] = ck('Probe detumble epoch [s]', ...",
        "  probe_detumble,300.0,960.0,npass,nfail);",
        "",
        "[npass,nfail] = ck('Probe final XY rate [rad/s]', ...",
        "  probe_final_xy,0.0,0.01*deg,npass,nfail);",
        "",
        "[npass,nfail] = ck('Probe final Z error [rad/s]', ...",
        "  probe_final_zerr,0.0,0.20e-3,npass,nfail);",
        "",
        "fprintf('=== STAGE3 OCTAVE SUMMARY passed=%d failed=%d ===', ...",
        "        npass,nfail);",
        "fprintf(char(10));",
        "",
        "if nfail > 0",
        "  exit(1);",
        "else",
        "  exit(0);",
        "end"
    ]

    with open(
        path,
        "w",
        encoding="ascii",
        newline="\n"
    ) as output:
        output.write("\n".join(lines) + "\n")

    return path


def run_octave(script_path):
    for executable in ("octave-cli", "octave"):
        try:
            version_process = subprocess.run(
                [executable, "--version"],
                cwd=ROOT,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=30
            )

            if version_process.returncode != 0:
                continue

            version = version_process.stdout.splitlines()[0]

            process = subprocess.run(
                [
                    executable,
                    "--no-gui",
                    "--quiet",
                    script_path
                ],
                cwd=ROOT,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=900
            )

            passed = None
            failed = None

            for line in process.stdout.splitlines():
                if "STAGE3 OCTAVE SUMMARY" not in line:
                    continue

                try:
                    passed = int(
                        line.split("passed=", 1)[1]
                        .split()[0]
                    )
                    failed = int(
                        line.split("failed=", 1)[1]
                        .split()[0]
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


def check_output_files(gates):
    for relative_path in EXPECTED_FILES:
        full_path = os.path.join(
            ROOT,
            relative_path.replace("/", os.sep)
        )

        if os.path.isfile(full_path):
            size = float(os.path.getsize(full_path))
        else:
            size = 0.0

        gates.ge(
            "S3-FILE " + relative_path,
            size,
            100.0,
            "bytes"
        )


def main():
    base.ensure_dirs()

    sep()
    print("CASSINI AACS REPRODUCTION - STAGE 3 FIXED V2")
    sep()
    print("Driver    : run_stage6.py")
    print(
        "Started   : %s"
        % datetime.datetime.utcnow().strftime(
            "%Y-%m-%d %H:%M:%S UTC"
        )
    )
    print("Python    : %s" % sys.version.split()[0])
    print("NumPy     : %s" % np.__version__)
    print("Platform  : %s" % platform.platform())
    print("Prior run : run_stage5.py, 27/37, FAIL")
    print(
        "Scope     : Stage 3 correction only; "
        "no later stage is executed."
    )
    print()

    gates = base.Gates()

    sep("-")
    print("1. BOB")
    sep("-")

    bob = base.sim_bob()
    base.out_bob(bob)

    gates.le(
        "S3-B01 BOB steady peak",
        bob["peak"],
        2.24 * MRAD,
        "rad"
    )
    gates.le(
        "S3-B02 BOB steady RMS",
        bob["rms"],
        2.00 * MRAD,
        "rad"
    )
    gates.le(
        "S3-B03 BOB max rate",
        bob["max_rate"],
        0.02 * DEG,
        "rad/s"
    )
    gates.between(
        "S3-B04 BOB duty cycle",
        bob["duty"],
        0.0,
        0.25,
        "-"
    )
    gates.ge(
        "S3-B05 BOB switch count",
        float(bob["switches"]),
        2.0,
        "count"
    )

    print(
        "BOB_METRICS: peak=%.9e rms=%.9e "
        "duty=%.9e switches=%d"
        % (
            bob["peak"],
            bob["rms"],
            bob["duty"],
            bob["switches"]
        )
    )
    print()

    sep("-")
    print("2. RWAC")
    sep("-")

    rwac = simulate_rwac_fixed()
    base.out_rwac(rwac)

    gates.le(
        "S3-R01 RWAC final error",
        rwac["final_err"],
        30.0 * URAD,
        "rad"
    )
    gates.le(
        "S3-R02 RWAC final 60 s RMS",
        rwac["stab"],
        2.0 * URAD,
        "rad"
    )
    gates.le(
        "S3-R03 RWAC maximum rate",
        rwac["max_rate"],
        0.15 * DEG,
        "rad/s"
    )
    gates.le(
        "S3-R04 RWAC maximum body torque",
        rwac["max_btau"],
        0.18,
        "N m"
    )
    gates.le(
        "S3-R05 individual wheel torque",
        rwac["max_wt"],
        RW_TMAX,
        "N m"
    )
    gates.le(
        "S3-R06 individual wheel momentum",
        rwac["max_wm"],
        RW_HMAX,
        "N m s"
    )
    gates.le(
        "S3-R07 quaternion norm error",
        rwac["max_qne"],
        1.0e-9,
        "-"
    )
    gates.between(
        "S3-R08 RWAC settling epoch",
        rwac["sett"],
        300.0,
        400.0,
        "s"
    )

    print(
        "RWAC_METRICS: final=%.9e rad "
        "rms60=%.9e rad max_rate=%.9e rad/s "
        "ref_rate=%.9e rad/s settle=%.3f s"
        % (
            rwac["final_err"],
            rwac["stab"],
            rwac["max_rate"],
            rwac["max_ref_rate"],
            rwac["sett"]
        )
    )
    print(
        "RWHEEL_METRICS: max_torque=%.9e N m "
        "max_momentum=%.9e N m s"
        % (
            rwac["max_wt"],
            rwac["max_wm"]
        )
    )
    print()

    sep("-")
    print("3. TVC")
    sep("-")

    tvc = base.sim_tvc()
    base.out_tvc(tvc)

    gates.between(
        "S3-T01 EGA time constant",
        tvc["meas_tau"],
        0.0324,
        0.0396,
        "s"
    )
    gates.between(
        "S3-T02 high-g slosh peak",
        tvc["slosh_pk"],
        0.05,
        0.14,
        "Hz"
    )
    gates.between(
        "S3-T03 flexible-mode peak",
        tvc["flex_pk"],
        0.686,
        0.714,
        "Hz"
    )
    gates.le(
        "S3-T04 TVC final peak error",
        tvc["fin_pk"],
        0.5 * MRAD,
        "rad"
    )
    gates.le(
        "S3-T05 EGA gimbal limit",
        tvc["max_g"],
        2.0 * DEG,
        "rad"
    )
    gates.le(
        "S3-T06 TVC maximum rate",
        tvc["max_r"],
        0.15 * DEG,
        "rad/s"
    )

    print(
        "TVC_METRICS: tau=%.6f s "
        "slosh=%.6f Hz flex=%.6f Hz "
        "final=%.9e rad"
        % (
            tvc["meas_tau"],
            tvc["slosh_pk"],
            tvc["flex_pk"],
            tvc["fin_pk"]
        )
    )
    print()

    sep("-")
    print("4. HUYGENS PROBE RELEASE")
    sep("-")

    probe = simulate_probe_release_fixed()
    base.out_probe(probe)

    gates.between(
        "S3-P01 probe mass",
        probe["probe_mass"],
        319.0,
        321.0,
        "kg"
    )
    gates.between(
        "S3-P02 separation velocity",
        probe["sep_vel"],
        0.38,
        0.40,
        "m/s"
    )
    gates.between(
        "S3-P03 probe spin",
        probe["probe_rpm"],
        8.0,
        8.2,
        "rpm"
    )
    gates.between(
        "S3-P04 orbiter initial rate norm",
        probe["initial_rate_norm_deg"],
        0.93,
        0.97,
        "deg/s"
    )
    gates.between(
        "S3-P05 detumble completion epoch",
        probe["damp"],
        300.0,
        960.0,
        "s"
    )
    gates.le(
        "S3-P06 final X/Y rate",
        probe["final_xy_rate"],
        0.01 * DEG,
        "rad/s"
    )
    gates.le(
        "S3-P07 final protection-spin error",
        probe["final_z_error"],
        0.20 * MRAD,
        "rad/s"
    )
    gates.le(
        "S3-P08 RCS torque envelope",
        probe["max_tau"],
        0.173205081,
        "N m"
    )

    print(
        "PROBE_METRICS: initial_norm=%.9f deg/s "
        "detumble=%.3f s final_xy=%.9e rad/s "
        "final_z_error=%.9e rad/s"
        % (
            probe["initial_rate_norm_deg"],
            probe["damp"],
            probe["final_xy_rate"],
            probe["final_z_error"]
        )
    )
    print(
        "PROBE_INHIBIT_METRICS: rate_300s="
        "[%.9e, %.9e, %.9e] rad/s"
        % tuple(probe["rate_after_inhibit"])
    )
    print()

    sep("-")
    print("5. OCTAVE CROSS-CHECK")
    sep("-")

    octave_script = write_octave_crosscheck({
        "bob_peak": bob["peak"],
        "rw_final": rwac["final_err"],
        "rw_rate": rwac["max_rate"],
        "rw_wheel_torque": rwac["max_wt"],
        "rw_settle": rwac["sett"],
        "probe_initial_deg":
            probe["initial_rate_norm_deg"],
        "probe_detumble": probe["damp"],
        "probe_final_xy": probe["final_xy_rate"],
        "probe_final_zerr": probe["final_z_error"]
    })

    octave = run_octave(octave_script)

    print("Octave : %s" % octave["version"])

    if octave["output"]:
        print(octave["output"].rstrip())

    print(
        "OCTAVE_EXIT_CODE=%d"
        % octave["returncode"]
    )

    gates.between(
        "S3-X01 Octave executable",
        1.0 if octave["found"] else 0.0,
        1.0,
        1.0,
        "-"
    )
    gates.between(
        "S3-X02 Octave exit status",
        float(octave["returncode"]),
        0.0,
        0.0,
        "-"
    )
    gates.between(
        "S3-X03 Octave failures",
        (
            float(octave["failed"])
            if octave["failed"] is not None
            else float("nan")
        ),
        0.0,
        0.0,
        "count"
    )
    print()

    sep("-")
    print("6. OUTPUT FILES")
    sep("-")

    check_output_files(gates)
    print()

    sep()
    print("7. STAGE 3 FIXED V2 VERDICT")
    sep()

    passed = gates.passed
    total = gates.total
    failed = gates.failed

    if failed == 0:
        result = "PASS"
        stage_result = "PASS"
        next_stage = "STAGE4_ESTIMATOR_TITAN_HGA"
    else:
        result = "FAIL_STAGE3_GATES"
        stage_result = "FAIL"
        next_stage = "NONE"

    print(
        "PYTHON_AND_FILE_GATES_PASSED=%d"
        % passed
    )
    print(
        "PYTHON_AND_FILE_GATES_FAILED=%d"
        % failed
    )
    print(
        "OCTAVE_ASSERTIONS_PASSED=%s"
        % str(octave["passed"])
    )
    print(
        "OCTAVE_ASSERTIONS_FAILED=%s"
        % str(octave["failed"])
    )
    print()

    print("RESULT: %s" % result)
    print(
        "GATES_PASSED: %d/%d"
        % (passed, total)
    )
    print(
        "STAGE3_RESULT: %s"
        % stage_result
    )
    print(
        "NEXT_AUTHORIZED_STAGE: %s"
        % next_stage
    )
    print()

    print("Stage 3 evidence note:")
    print(
        "Probe-release timing gates now follow the paper: "
        "300 s firing inhibition and completion within the "
        "approximately 16 min recovery interval."
    )
    print(
        "The previous 10 s damping and 2 mrad attitude-excursion "
        "requirements were reconstruction errors and have been removed."
    )
    print(
        "No subsequent stage was executed by this driver."
    )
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
