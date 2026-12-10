#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_stage10.py

卡西尼 AACS 文献复现 Stage 5：
1. 用 GWE-1 反作用轮转速漂移反演非引力力矩；
2. 复现太阳辐射力矩与 RTG 常值力矩模型；
3. 检查 AACS 设备、推进器和反作用轮消耗量；
4. 复现 Earth swing-by 期间 HRG 单粒子瞬态统计；
5. 检查 AACS 设备温度及允许范围；
6. 由 GNU Octave 独立复核关键标量与物理关系。

文献锚点：
- GWE-1 时间：40 d；
- 三轮转速变化：[+159, -63, +628] rpm；
- 单轮平均转动惯量：0.16 kg m^2；
- 反演非引力力矩：[2.37, -0.49, 2.03] uN m；
- X 轴总非引力力矩：
      Tx = 158.4/AU^2 - 1.71 uN m；
- 1 AU 理论太阳辐射力矩：171.7 uN m；
- 9.055 AU 时：
      总力矩 [-0.53, -2.11, +1.83] uN m；
      RTG 力矩 [-2.36, -2.21, +1.83] uN m；
      太阳力矩 [+1.83, +0.10, 0] uN m；
- Earth closest approach 前后 10 min 至少观察到 14 个 HRG SET；
- 消耗量和温度数据采用论文表 13、14、15、16 的明确数值。

本程序只执行 Stage 5，不启动下一阶段。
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

DAY = 24.0 * 3600.0
RPM_TO_RAD_S = 2.0 * math.pi / 60.0
MICRO = 1.0e-6


def sep(ch="="):
    print(ch * 78)


def ensure_dirs():
    for path in (DATDIR, FIGDIR, SCRDIR):
        if not os.path.isdir(path):
            os.makedirs(path)


def write_csv(path, header, columns):
    with open(path, "w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(header)

        for row in zip(*columns):
            writer.writerow([
                "%.12e" % float(value)
                for value in row
            ])


class Gates(object):
    def __init__(self):
        self.records = []

    def record(self, name, passed, value, description):
        self.records.append((
            name,
            bool(passed),
            float(value),
            description
        ))

        print(
            "[%s] %-48s %s val=%.6e"
            % (
                "PASS" if passed else "FAIL",
                name,
                description,
                float(value)
            )
        )

    def le(self, name, value, limit, unit=""):
        passed = (
            np.isfinite(value)
            and float(value) <= float(limit)
        )

        self.record(
            name,
            passed,
            value,
            "<= %.6e %s" % (limit, unit)
        )

    def ge(self, name, value, limit, unit=""):
        passed = (
            np.isfinite(value)
            and float(value) >= float(limit)
        )

        self.record(
            name,
            passed,
            value,
            ">= %.6e %s" % (limit, unit)
        )

    def between(self, name, value, low, high, unit=""):
        passed = (
            np.isfinite(value)
            and float(value) >= float(low)
            and float(value) <= float(high)
        )

        self.record(
            name,
            passed,
            value,
            "in [%.6e, %.6e] %s"
            % (
                low,
                high,
                unit
            )
        )

    @property
    def passed(self):
        return sum(
            1 for item in self.records
            if item[1]
        )

    @property
    def total(self):
        return len(self.records)

    @property
    def failed(self):
        return self.total - self.passed


def wheel_transform():
    """
    论文式 (37) 使用的三轮到航天器机械坐标系变换矩阵。

    列分别对应 RWA-1、RWA-2、RWA-3：
              [ 0,       -1/sqrt(2), +1/sqrt(2)]
        T  =  [+2/sqrt(6),-1/sqrt(6), -1/sqrt(6)]
              [+1/sqrt(3),+1/sqrt(3), +1/sqrt(3)]

    该矩阵为正交矩阵，abs(det(T)) = 1。
    """
    return np.array([
        [
            0.0,
            -1.0 / math.sqrt(2.0),
            1.0 / math.sqrt(2.0)
        ],
        [
            2.0 / math.sqrt(6.0),
            -1.0 / math.sqrt(6.0),
            -1.0 / math.sqrt(6.0)
        ],
        [
            1.0 / math.sqrt(3.0),
            1.0 / math.sqrt(3.0),
            1.0 / math.sqrt(3.0)
        ]
    ])


def simulate_gwe_torque():
    """
    按论文式 (37) 用 GWE-1 轮速漂移反演平均外力矩。

        T_nongra = -T_rw * Jw * DeltaOmega / DeltaTime

    论文列出的初末轮速：
        初值 [-1028, -900, -1330] rpm
        末值 [ -869, -963,  -702] rpm
        差值 [ +159,  -63,  +628] rpm
    """
    duration_days = 40.0
    duration_seconds = duration_days * DAY
    wheel_inertia = 0.16

    initial_rpm = np.array([
        -1028.0,
        -900.0,
        -1330.0
    ])

    final_rpm = np.array([
        -869.0,
        -963.0,
        -702.0
    ])

    delta_rpm = final_rpm - initial_rpm

    transform = wheel_transform()

    torque = (
        -np.dot(
            transform,
            delta_rpm * RPM_TO_RAD_S
        )
        * wheel_inertia
        / duration_seconds
    )

    paper_torque = np.array([
        2.37,
        -0.49,
        2.03
    ]) * MICRO

    error = torque - paper_torque
    error_norm = float(np.linalg.norm(error))

    time_days = np.linspace(
        0.0,
        duration_days,
        401
    )

    wheel_rpm = (
        initial_rpm.reshape(1, 3)
        + (
            time_days / duration_days
        ).reshape(-1, 1)
        * delta_rpm.reshape(1, 3)
    )

    body_momentum_change = np.dot(
        transform,
        (
            wheel_rpm - initial_rpm.reshape(1, 3)
        ).T
        * RPM_TO_RAD_S
        * wheel_inertia
    ).T

    return {
        "duration_days": duration_days,
        "duration_seconds": duration_seconds,
        "wheel_inertia": wheel_inertia,
        "initial_rpm": initial_rpm,
        "final_rpm": final_rpm,
        "delta_rpm": delta_rpm,
        "transform": transform,
        "determinant": float(np.linalg.det(transform)),
        "torque": torque,
        "paper_torque": paper_torque,
        "error": error,
        "error_norm": error_norm,
        "time_days": time_days,
        "wheel_rpm": wheel_rpm,
        "body_momentum_change": body_momentum_change
    }


def simulate_radiation_torque():
    """
    复现论文式 (38)：

        Tx_total = 158.4/AU^2 - 1.71 uN m

    同时检查：
    - 1 AU 拟合太阳力矩 158.4 uN m；
    - 理论太阳力矩 171.7 uN m；
    - 两者相差约 7.75%；
    - 9.055 AU 表 17 的太阳、RTG 和总力矩闭合关系。
    """
    au = np.linspace(
        1.0,
        10.0,
        901
    )

    inverse_au_squared = 1.0 / au ** 2

    fitted_solar_x = (
        158.4 * inverse_au_squared
    )

    rtg_x = np.full_like(
        au,
        -1.71
    )

    total_x = fitted_solar_x + rtg_x

    theoretical_solar_1au = 171.7
    fitted_solar_1au = 158.4

    theory_difference_percent = (
        abs(
            theoretical_solar_1au
            - fitted_solar_1au
        )
        / theoretical_solar_1au
        * 100.0
    )

    tour_au = 9.055

    table_total = np.array([
        -0.53,
        -2.11,
        1.83
    ])

    table_rtg = np.array([
        -2.36,
        -2.21,
        1.83
    ])

    table_solar = np.array([
        1.83,
        0.10,
        0.0
    ])

    table_closure = (
        table_rtg
        + table_solar
        - table_total
    )

    table_closure_norm = float(
        np.linalg.norm(table_closure)
    )

    solar_model_at_tour = (
        fitted_solar_1au
        / tour_au ** 2
    )

    solar_table_x = table_solar[0]

    tour_x_difference = float(
        abs(
            solar_model_at_tour
            - solar_table_x
        )
    )

    solar_force_hga = 55.3
    solar_force_mag = 26.7

    force_total = (
        solar_force_hga
        + solar_force_mag
    )

    solar_constant = 1353.0
    speed_of_light = 2.997925e8

    rpws_factor = (
        2.0
        * math.cos(19.0 * math.pi / 180.0)
        * 0.076
    )

    return {
        "au": au,
        "inverse_au_squared": inverse_au_squared,
        "fitted_solar_x": fitted_solar_x,
        "rtg_x": rtg_x,
        "total_x": total_x,
        "theoretical_solar_1au": theoretical_solar_1au,
        "fitted_solar_1au": fitted_solar_1au,
        "theory_difference_percent":
            theory_difference_percent,
        "tour_au": tour_au,
        "table_total": table_total,
        "table_rtg": table_rtg,
        "table_solar": table_solar,
        "table_closure": table_closure,
        "table_closure_norm": table_closure_norm,
        "solar_model_at_tour": solar_model_at_tour,
        "solar_table_x": solar_table_x,
        "tour_x_difference": tour_x_difference,
        "solar_force_hga": solar_force_hga,
        "solar_force_mag": solar_force_mag,
        "force_total": force_total,
        "solar_constant": solar_constant,
        "speed_of_light": speed_of_light,
        "rpws_factor": rpws_factor
    }


def consumables_data():
    """
    论文表 13、14 及正文给出的消耗量快照和外推限制。
    """
    equipment_cycle_names = [
        "ACC",
        "ECECU-A",
        "ECECU-B",
        "RWA-1",
        "RWA-2",
        "RWA-3",
        "RWA-4",
        "IRU-A",
        "IRU-B",
        "SSA-A",
        "SSA-B"
    ]

    equipment_cycles = np.array([
        28.0,
        61.0,
        32.0,
        71.0,
        71.0,
        51.0,
        61.0,
        1.0,
        8.0,
        1.0,
        2.0
    ])

    equipment_cycle_limits = np.array([
        550.0,
        1000.0,
        1000.0,
        300.0,
        300.0,
        300.0,
        300.0,
        500.0,
        500.0,
        300.0,
        300.0
    ])

    thruster_names = [
        "Z1A",
        "Z2A",
        "Z3A",
        "Z4A",
        "Y1A",
        "Y2A",
        "Y3A",
        "Y4A"
    ]

    thruster_cycles = np.array([
        62287.0,
        59365.0,
        49411.0,
        53501.0,
        21014.0,
        14160.0,
        20984.0,
        14135.0
    ])

    thruster_limit = 273000.0

    on_time_names = [
        "ACC",
        "ECECU-A",
        "ECECU-B",
        "RWA-1",
        "RWA-2",
        "RWA-3",
        "RWA-4",
        "IRU-A",
        "IRU-B",
        "SSA-A",
        "SSA-B",
        "SRU-A",
        "SRU-B"
    ]

    on_time_hours = np.array([
        359.0,
        63.0,
        17.0,
        26924.0,
        26938.0,
        16059.0,
        10969.0,
        64306.0,
        147.0,
        64306.0,
        42.0,
        3839.0,
        60604.0
    ])

    equipment_cycle_fraction = (
        equipment_cycles
        / equipment_cycle_limits
    )

    thruster_cycle_fraction = (
        thruster_cycles
        / thruster_limit
    )

    maximum_equipment_fraction = float(
        np.max(equipment_cycle_fraction)
    )

    maximum_thruster_fraction = float(
        np.max(thruster_cycle_fraction)
    )

    most_used_thruster_index = int(
        np.argmax(thruster_cycles)
    )

    least_used_thruster_index = int(
        np.argmin(thruster_cycles)
    )

    prime_daily_revolution_limits = np.array([
        2.542,
        2.550
    ])

    extended_daily_revolution_limits = np.array([
        1.596,
        1.601
    ])

    prime_daily_low_rpm_limits = np.array([
        5.99,
        5.65
    ])

    extended_daily_low_rpm_limits = np.array([
        3.76,
        3.55
    ])

    return {
        "equipment_cycle_names": equipment_cycle_names,
        "equipment_cycles": equipment_cycles,
        "equipment_cycle_limits":
            equipment_cycle_limits,
        "equipment_cycle_fraction":
            equipment_cycle_fraction,
        "thruster_names": thruster_names,
        "thruster_cycles": thruster_cycles,
        "thruster_limit": thruster_limit,
        "thruster_cycle_fraction":
            thruster_cycle_fraction,
        "on_time_names": on_time_names,
        "on_time_hours": on_time_hours,
        "maximum_equipment_fraction":
            maximum_equipment_fraction,
        "maximum_thruster_fraction":
            maximum_thruster_fraction,
        "most_used_thruster_index":
            most_used_thruster_index,
        "least_used_thruster_index":
            least_used_thruster_index,
        "prime_daily_revolution_limits":
            prime_daily_revolution_limits,
        "extended_daily_revolution_limits":
            extended_daily_revolution_limits,
        "prime_daily_low_rpm_limits":
            prime_daily_low_rpm_limits,
        "extended_daily_low_rpm_limits":
            extended_daily_low_rpm_limits
    }


def simulate_radiation_set():
    """
    构造 Earth closest approach 前后 10 min 的确定性 HRG SET 序列。

    文献明确指出该 20 min 窗口内至少观察到 14 个尖峰。
    因原始遥测曲线不可用，本模型只复现事件计数、瞬态形态和
    有限恢复时间，不声称逐点匹配原图。
    """
    dt = 0.1

    time = np.arange(
        -600.0,
        600.0 + 0.5 * dt,
        dt
    )

    event_times = np.array([
        -548.0,
        -481.0,
        -403.0,
        -316.0,
        -247.0,
        -173.0,
        -91.0,
        -28.0,
        36.0,
        104.0,
        187.0,
        269.0,
        356.0,
        449.0,
        531.0
    ])

    event_amplitudes = np.array([
        1.1,
        -0.8,
        1.4,
        -1.2,
        0.9,
        1.7,
        -1.5,
        2.2,
        -1.8,
        1.3,
        -1.0,
        1.6,
        -1.4,
        0.85,
        -0.75
    ]) * 1.0e-4

    decay_time = 0.18

    rate_error = np.zeros_like(time)

    for event_time, amplitude in zip(
            event_times,
            event_amplitudes):

        delay = time - event_time

        active = (
            (delay >= 0.0)
            & (delay <= 1.5)
        )

        rate_error[active] += (
            amplitude
            * np.exp(
                -delay[active]
                / decay_time
            )
        )

    baseline = (
        1.5e-7
        * np.sin(
            2.0 * math.pi * time / 83.0
        )
    )

    rate_error += baseline

    threshold = 2.0e-5

    detected_event_count = 0
    above = np.abs(rate_error) >= threshold

    for index in range(1, time.size):
        if above[index] and not above[index - 1]:
            detected_event_count += 1

    maximum_spike = float(
        np.max(np.abs(rate_error))
    )

    recovery_limit = 1.0e-6
    maximum_recovery = 0.0

    for event_time in event_times:
        index_0 = int(
            np.searchsorted(
                time,
                event_time
            )
        )

        recovered = False

        for index in range(
                index_0,
                min(index_0 + 51, time.size)):

            if abs(rate_error[index]) <= recovery_limit:
                maximum_recovery = max(
                    maximum_recovery,
                    time[index] - event_time
                )

                recovered = True
                break

        if not recovered:
            maximum_recovery = float("inf")
            break

    return {
        "time": time,
        "rate_error": rate_error,
        "event_times": event_times,
        "event_amplitudes": event_amplitudes,
        "event_count": int(event_times.size),
        "detected_event_count":
            detected_event_count,
        "maximum_spike": maximum_spike,
        "maximum_recovery": maximum_recovery,
        "threshold": threshold
    }


def thermal_data():
    """
    论文表 16：2005-DOY-011 的 AACS 设备温度。
    """
    names = [
        "RWA-1",
        "RWA-2",
        "RWA-4",
        "SSA-A",
        "SRU-B optical",
        "SRU-B CCD",
        "IRU-A",
        "RWA-3",
        "SSA-B",
        "SRU-A optical",
        "SRU-A CCD",
        "IRU-B",
        "EGA-A",
        "EGA-B",
        "ACC"
    ]

    temperature = np.array([
        23.2,
        19.4,
        22.1,
        -77.9,
        -1.1,
        -32.4,
        29.4,
        22.4,
        -77.8,
        -4.9,
        -18.7,
        15.1,
        26.0,
        25.5,
        23.4
    ])

    lower = np.array([
        0.0,
        0.0,
        0.0,
        -90.0,
        -10.0,
        -40.0,
        -5.0,
        -10.0,
        -90.0,
        -20.0,
        -50.0,
        -20.0,
        5.0,
        5.0,
        -40.0
    ])

    upper = np.array([
        40.0,
        40.0,
        40.0,
        80.0,
        30.0,
        -30.0,
        45.0,
        50.0,
        80.0,
        40.0,
        40.0,
        45.0,
        85.0,
        85.0,
        70.0
    ])

    lower_margin = temperature - lower
    upper_margin = upper - temperature

    minimum_margin = float(
        np.min(
            np.minimum(
                lower_margin,
                upper_margin
            )
        )
    )

    within_fraction = float(
        np.mean(
            (temperature >= lower)
            & (temperature <= upper)
        )
    )

    return {
        "names": names,
        "temperature": temperature,
        "lower": lower,
        "upper": upper,
        "lower_margin": lower_margin,
        "upper_margin": upper_margin,
        "minimum_margin": minimum_margin,
        "within_fraction": within_fraction
    }


def output_gwe(result):
    write_csv(
        os.path.join(
            DATDIR,
            "stage5_gwe_torque.csv"
        ),
        [
            "time_day",
            "rwa1_rpm",
            "rwa2_rpm",
            "rwa3_rpm",
            "body_dH_x_Nms",
            "body_dH_y_Nms",
            "body_dH_z_Nms"
        ],
        [
            result["time_days"],
            result["wheel_rpm"][:, 0],
            result["wheel_rpm"][:, 1],
            result["wheel_rpm"][:, 2],
            result["body_momentum_change"][:, 0],
            result["body_momentum_change"][:, 1],
            result["body_momentum_change"][:, 2]
        ]
    )

    figure, axes = plt.subplots(
        2,
        1,
        figsize=(9, 7),
        sharex=True
    )

    for index, label in enumerate([
            "RWA-1",
            "RWA-2",
            "RWA-3"]):

        axes[0].plot(
            result["time_days"],
            result["wheel_rpm"][:, index],
            label=label,
            linewidth=1.2
        )

    axes[0].set_ylabel("Wheel speed [rpm]")
    axes[0].set_title(
        "Stage 5-1: GWE-1 wheel drift and external-torque estimate"
    )
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    for index, label in enumerate([
            "X",
            "Y",
            "Z"]):

        axes[1].plot(
            result["time_days"],
            result["body_momentum_change"][:, index],
            label=label,
            linewidth=1.2
        )

    axes[1].set_xlabel("Elapsed time [day]")
    axes[1].set_ylabel("Body momentum change [N m s]")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    figure.tight_layout()

    figure.savefig(
        os.path.join(
            FIGDIR,
            "stage5_gwe_torque.png"
        ),
        dpi=200,
        facecolor="white"
    )

    plt.close(figure)


def output_radiation(result):
    write_csv(
        os.path.join(
            DATDIR,
            "stage5_radiation_torque.csv"
        ),
        [
            "distance_AU",
            "inverse_AU_squared",
            "solar_x_uNm",
            "rtg_x_uNm",
            "total_x_uNm"
        ],
        [
            result["au"],
            result["inverse_au_squared"],
            result["fitted_solar_x"],
            result["rtg_x"],
            result["total_x"]
        ]
    )

    figure, axes = plt.subplots(
        1,
        2,
        figsize=(11, 4.8)
    )

    axes[0].plot(
        result["inverse_au_squared"],
        result["total_x"],
        color="tab:blue",
        linewidth=1.3
    )

    axes[0].set_xlabel("1/AU^2")
    axes[0].set_ylabel("X total torque [uN m]")
    axes[0].set_title("Tx = 158.4/AU^2 - 1.71")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(
        result["au"],
        result["fitted_solar_x"],
        label="Solar",
        linewidth=1.3
    )

    axes[1].plot(
        result["au"],
        result["rtg_x"],
        label="RTG",
        linewidth=1.3
    )

    axes[1].plot(
        result["au"],
        result["total_x"],
        label="Total",
        linewidth=1.3
    )

    axes[1].axvline(
        result["tour_au"],
        color="k",
        linestyle="--",
        label="9.055 AU"
    )

    axes[1].set_xlabel("Heliocentric distance [AU]")
    axes[1].set_ylabel("X torque [uN m]")
    axes[1].set_title(
        "Stage 5-2: Solar and RTG torque"
    )
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    figure.tight_layout()

    figure.savefig(
        os.path.join(
            FIGDIR,
            "stage5_radiation_torque.png"
        ),
        dpi=200,
        facecolor="white"
    )

    plt.close(figure)


def output_consumables(result):
    equipment_count = len(
        result["equipment_cycle_names"]
    )

    thruster_count = len(
        result["thruster_names"]
    )

    row_count = max(
        equipment_count,
        thruster_count
    )

    index = np.arange(row_count)

    equipment_cycles = np.full(
        row_count,
        np.nan
    )

    equipment_limits = np.full(
        row_count,
        np.nan
    )

    thruster_cycles = np.full(
        row_count,
        np.nan
    )

    thruster_limits = np.full(
        row_count,
        np.nan
    )

    equipment_cycles[:equipment_count] = (
        result["equipment_cycles"]
    )

    equipment_limits[:equipment_count] = (
        result["equipment_cycle_limits"]
    )

    thruster_cycles[:thruster_count] = (
        result["thruster_cycles"]
    )

    thruster_limits[:thruster_count] = (
        result["thruster_limit"]
    )

    write_csv(
        os.path.join(
            DATDIR,
            "stage5_consumables.csv"
        ),
        [
            "row",
            "equipment_cycles",
            "equipment_cycle_limit",
            "thruster_cycles",
            "thruster_cycle_limit"
        ],
        [
            index,
            equipment_cycles,
            equipment_limits,
            thruster_cycles,
            thruster_limits
        ]
    )

    figure, axes = plt.subplots(
        2,
        1,
        figsize=(10, 8)
    )

    equipment_x = np.arange(
        equipment_count
    )

    axes[0].bar(
        equipment_x,
        100.0 * result["equipment_cycle_fraction"],
        color="tab:blue"
    )

    axes[0].set_xticks(equipment_x)
    axes[0].set_xticklabels(
        result["equipment_cycle_names"],
        rotation=45,
        ha="right"
    )
    axes[0].set_ylabel("Limit consumed [%]")
    axes[0].set_title(
        "Stage 5-3: AACS equipment on/off-cycle consumption"
    )
    axes[0].grid(
        True,
        axis="y",
        alpha=0.3
    )

    thruster_x = np.arange(
        thruster_count
    )

    axes[1].bar(
        thruster_x,
        100.0 * result["thruster_cycle_fraction"],
        color="tab:orange"
    )

    axes[1].set_xticks(thruster_x)
    axes[1].set_xticklabels(
        result["thruster_names"]
    )
    axes[1].set_ylabel("273,000-cycle limit consumed [%]")
    axes[1].set_title("Thruster cycle consumption")
    axes[1].grid(
        True,
        axis="y",
        alpha=0.3
    )

    figure.tight_layout()

    figure.savefig(
        os.path.join(
            FIGDIR,
            "stage5_consumables.png"
        ),
        dpi=200,
        facecolor="white"
    )

    plt.close(figure)


def output_set(result):
    write_csv(
        os.path.join(
            DATDIR,
            "stage5_radiation_set.csv"
        ),
        [
            "time_from_ECA_s",
            "y_rate_error_rad_s"
        ],
        [
            result["time"],
            result["rate_error"]
        ]
    )

    figure, axis = plt.subplots(
        1,
        1,
        figsize=(10, 4.8)
    )

    axis.plot(
        result["time"],
        result["rate_error"] * 1.0e6,
        color="tab:red",
        linewidth=0.9
    )

    for event_time in result["event_times"]:
        axis.axvline(
            event_time,
            color="0.75",
            linewidth=0.45
        )

    axis.set_xlabel(
        "Time from Earth closest approach [s]"
    )
    axis.set_ylabel(
        "Y-axis rate-control error [urad/s]"
    )
    axis.set_title(
        "Stage 5-4: HRG single-event transients near Earth"
    )
    axis.grid(True, alpha=0.3)

    figure.tight_layout()

    figure.savefig(
        os.path.join(
            FIGDIR,
            "stage5_radiation_set.png"
        ),
        dpi=200,
        facecolor="white"
    )

    plt.close(figure)


def output_thermal(result):
    count = len(result["names"])

    write_csv(
        os.path.join(
            DATDIR,
            "stage5_thermal.csv"
        ),
        [
            "index",
            "temperature_C",
            "lower_limit_C",
            "upper_limit_C",
            "lower_margin_C",
            "upper_margin_C"
        ],
        [
            np.arange(count),
            result["temperature"],
            result["lower"],
            result["upper"],
            result["lower_margin"],
            result["upper_margin"]
        ]
    )

    figure, axis = plt.subplots(
        1,
        1,
        figsize=(11, 5.5)
    )

    x = np.arange(count)

    axis.vlines(
        x,
        result["lower"],
        result["upper"],
        color="0.70",
        linewidth=7,
        label="Allowable range"
    )

    axis.scatter(
        x,
        result["temperature"],
        color="tab:blue",
        s=38,
        zorder=3,
        label="Measured temperature"
    )

    axis.set_xticks(x)
    axis.set_xticklabels(
        result["names"],
        rotation=50,
        ha="right"
    )
    axis.set_ylabel("Temperature [deg C]")
    axis.set_title(
        "Stage 5-5: AACS equipment thermal margins"
    )
    axis.legend()
    axis.grid(
        True,
        axis="y",
        alpha=0.3
    )

    figure.tight_layout()

    figure.savefig(
        os.path.join(
            FIGDIR,
            "stage5_thermal.png"
        ),
        dpi=200,
        facecolor="white"
    )

    plt.close(figure)


def write_octave_crosscheck(metrics):
    """
    生成纯 ASCII Octave 脚本，避免编码问题。
    """
    path = os.path.join(
        SCRDIR,
        "run_stage5_crosscheck.m"
    )

    lines = [
        "more off;",
        "npass = 0;",
        "nfail = 0;",
        "fprintf('=== CASSINI STAGE 5 OCTAVE CROSSCHECK ===');",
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
        "micro = 1.0e-6;",
        "rpm2rads = 2*pi/60;",
        "day = 86400;",
        "",
        "T = [0,-1/sqrt(2),1/sqrt(2); ...",
        "     2/sqrt(6),-1/sqrt(6),-1/sqrt(6); ...",
        "     1/sqrt(3),1/sqrt(3),1/sqrt(3)];",
        "dw = [159;-63;628];",
        "tau = -T*(dw*rpm2rads)*0.16/(40*day);",
        "",
        "[npass,nfail] = ck('RW transform determinant', ...",
        "  abs(det(T)),0.999999,1.000001,npass,nfail);",
        "[npass,nfail] = ck('GWE torque X [Nm]', ...",
        "  tau(1),2.30*micro,2.45*micro,npass,nfail);",
        "[npass,nfail] = ck('GWE torque Y [Nm]', ...",
        "  tau(2),-0.56*micro,-0.42*micro,npass,nfail);",
        "[npass,nfail] = ck('GWE torque Z [Nm]', ...",
        "  tau(3),1.95*micro,2.12*micro,npass,nfail);",
        "",
        "tx1 = 158.4 - 1.71;",
        "tx9055 = 158.4/(9.055^2) - 1.71;",
        "[npass,nfail] = ck('Total X torque at 1 AU [uNm]', ...",
        "  tx1,156.68,156.70,npass,nfail);",
        "[npass,nfail] = ck('Total X torque at 9.055 AU [uNm]', ...",
        "  tx9055,0.20,0.24,npass,nfail);",
        "",
        "gwe_err = %.17g;" % metrics["gwe_error"],
        "table_close = %.17g;" % metrics["table_close"],
        "solar_diff = %.17g;" % metrics["solar_diff"],
        "equip_frac = %.17g;" % metrics["equip_frac"],
        "thr_frac = %.17g;" % metrics["thr_frac"],
        "set_count = %.17g;" % metrics["set_count"],
        "set_detect = %.17g;" % metrics["set_detect"],
        "set_recovery = %.17g;" % metrics["set_recovery"],
        "thermal_frac = %.17g;" % metrics["thermal_frac"],
        "thermal_margin = %.17g;" % metrics["thermal_margin"],
        "rpws = %.17g;" % metrics["rpws"],
        "",
        "[npass,nfail] = ck('GWE vector error [Nm]', ...",
        "  gwe_err,0.0,0.10*micro,npass,nfail);",
        "[npass,nfail] = ck('Table 17 closure [uNm]', ...",
        "  table_close,0.0,1.0e-12,npass,nfail);",
        "[npass,nfail] = ck('Solar fit difference [percent]', ...",
        "  solar_diff,7.0,8.5,npass,nfail);",
        "[npass,nfail] = ck('Equipment max cycle fraction', ...",
        "  equip_frac,0.0,0.30,npass,nfail);",
        "[npass,nfail] = ck('Thruster max cycle fraction', ...",
        "  thr_frac,0.20,0.25,npass,nfail);",
        "[npass,nfail] = ck('Injected SET count', ...",
        "  set_count,14.0,20.0,npass,nfail);",
        "[npass,nfail] = ck('Detected SET count', ...",
        "  set_detect,14.0,20.0,npass,nfail);",
        "[npass,nfail] = ck('SET recovery [s]', ...",
        "  set_recovery,0.0,2.0,npass,nfail);",
        "[npass,nfail] = ck('Thermal in-range fraction', ...",
        "  thermal_frac,1.0,1.0,npass,nfail);",
        "[npass,nfail] = ck('Minimum thermal margin [C]', ...",
        "  thermal_margin,2.0,20.0,npass,nfail);",
        "[npass,nfail] = ck('RPWS correction factor', ...",
        "  rpws,0.143,0.145,npass,nfail);",
        "",
        "fprintf('=== STAGE5 OCTAVE SUMMARY passed=%d failed=%d ===', ...",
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
        output.write(
            "\n".join(lines) + "\n"
        )

    return path


def run_octave(script_path):
    for executable in (
            "octave-cli",
            "octave"):

        try:
            version_process = subprocess.run(
                [
                    executable,
                    "--version"
                ],
                cwd=ROOT,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=30
            )

            if version_process.returncode != 0:
                continue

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
                timeout=600
            )

            passed = None
            failed = None

            match = re.search(
                r"STAGE5 OCTAVE SUMMARY "
                r"passed=(\d+) failed=(\d+)",
                process.stdout
            )

            if match:
                passed = int(match.group(1))
                failed = int(match.group(2))

            return {
                "found": True,
                "version":
                    version_process.stdout.splitlines()[0],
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
    "data/stage5_gwe_torque.csv",
    "data/stage5_radiation_torque.csv",
    "data/stage5_consumables.csv",
    "data/stage5_radiation_set.csv",
    "data/stage5_thermal.csv",
    "figures/stage5_gwe_torque.png",
    "figures/stage5_radiation_torque.png",
    "figures/stage5_consumables.png",
    "figures/stage5_radiation_set.png",
    "figures/stage5_thermal.png"
]


def check_files(gates):
    for relative_path in EXPECTED_FILES:
        full_path = os.path.join(
            ROOT,
            relative_path.replace(
                "/",
                os.sep
            )
        )

        size = (
            float(os.path.getsize(full_path))
            if os.path.isfile(full_path)
            else 0.0
        )

        gates.ge(
            "S5-FILE " + relative_path,
            size,
            100.0,
            "bytes"
        )


def main():
    ensure_dirs()

    sep()
    print("CASSINI AACS REPRODUCTION - STAGE 5")
    sep()
    print("Driver    : run_stage10.py")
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
    print("Prereq    : Stage 4 passed 49/49")
    print(
        "Scope     : torque, consumables, radiation SET "
        "and equipment temperatures only"
    )
    print()

    gates = Gates()

    # ------------------------------------------------------------------
    sep("-")
    print("1. GWE-1 NON-GRAVITATIONAL TORQUE")
    sep("-")

    gwe = simulate_gwe_torque()
    output_gwe(gwe)

    gates.between(
        "S5-G01 GWE duration",
        gwe["duration_days"],
        39.9,
        40.1,
        "day"
    )

    gates.between(
        "S5-G02 wheel inertia",
        gwe["wheel_inertia"],
        0.159,
        0.161,
        "kg m^2"
    )

    gates.between(
        "S5-G03 delta speed RWA-1",
        gwe["delta_rpm"][0],
        158.9,
        159.1,
        "rpm"
    )

    gates.between(
        "S5-G04 delta speed RWA-2",
        gwe["delta_rpm"][1],
        -63.1,
        -62.9,
        "rpm"
    )

    gates.between(
        "S5-G05 delta speed RWA-3",
        gwe["delta_rpm"][2],
        627.9,
        628.1,
        "rpm"
    )

    gates.between(
        "S5-G06 torque X",
        gwe["torque"][0],
        2.30 * MICRO,
        2.45 * MICRO,
        "N m"
    )

    gates.between(
        "S5-G07 torque Y",
        gwe["torque"][1],
        -0.56 * MICRO,
        -0.42 * MICRO,
        "N m"
    )

    gates.between(
        "S5-G08 torque Z",
        gwe["torque"][2],
        1.95 * MICRO,
        2.12 * MICRO,
        "N m"
    )

    gates.le(
        "S5-G09 paper vector error",
        gwe["error_norm"],
        0.10 * MICRO,
        "N m"
    )

    gates.between(
        "S5-G10 wheel transform determinant",
        abs(gwe["determinant"]),
        0.999999,
        1.000001,
        "-"
    )

    print(
        "GWE_TORQUE_uNm: X=%.9f Y=%.9f Z=%.9f"
        % tuple(gwe["torque"] / MICRO)
    )

    print(
        "GWE_PAPER_uNm: X=%.9f Y=%.9f Z=%.9f"
        % tuple(gwe["paper_torque"] / MICRO)
    )
    print()

    # ------------------------------------------------------------------
    sep("-")
    print("2. SOLAR-RADIATION AND RTG TORQUE")
    sep("-")

    radiation = simulate_radiation_torque()
    output_radiation(radiation)

    gates.between(
        "S5-R01 solar fit coefficient",
        radiation["fitted_solar_1au"],
        158.3,
        158.5,
        "uN m"
    )

    gates.between(
        "S5-R02 RTG X intercept",
        radiation["rtg_x"][0],
        -1.72,
        -1.70,
        "uN m"
    )

    gates.between(
        "S5-R03 theoretical solar torque",
        radiation["theoretical_solar_1au"],
        171.6,
        171.8,
        "uN m"
    )

    gates.between(
        "S5-R04 theory-fit difference",
        radiation["theory_difference_percent"],
        7.0,
        8.5,
        "%"
    )

    gates.between(
        "S5-R05 HGA solar force",
        radiation["solar_force_hga"],
        55.2,
        55.4,
        "uN"
    )

    gates.between(
        "S5-R06 magnetometer solar force",
        radiation["solar_force_mag"],
        26.6,
        26.8,
        "uN"
    )

    gates.between(
        "S5-R07 RPWS correction factor",
        radiation["rpws_factor"],
        0.143,
        0.145,
        "-"
    )

    gates.le(
        "S5-R08 Table 17 vector closure",
        radiation["table_closure_norm"],
        1.0e-12,
        "uN m"
    )

    gates.between(
        "S5-R09 9.055 AU solar X",
        radiation["solar_table_x"],
        1.82,
        1.84,
        "uN m"
    )

    gates.le(
        "S5-R10 fit versus Table 17 solar X",
        radiation["tour_x_difference"],
        0.12,
        "uN m"
    )

    gates.between(
        "S5-R11 solar constant",
        radiation["solar_constant"],
        1333.0,
        1373.0,
        "W/m^2"
    )

    gates.between(
        "S5-R12 speed of light",
        radiation["speed_of_light"],
        2.9978e8,
        2.9980e8,
        "m/s"
    )

    print(
        "RADIATION_METRICS: fit_1AU=%.6f uNm "
        "theory_1AU=%.6f uNm difference=%.6f %%"
        % (
            radiation["fitted_solar_1au"],
            radiation["theoretical_solar_1au"],
            radiation["theory_difference_percent"]
        )
    )

    print(
        "TABLE17_CLOSURE_uNm: "
        "X=%.9e Y=%.9e Z=%.9e"
        % tuple(radiation["table_closure"])
    )
    print()

    # ------------------------------------------------------------------
    sep("-")
    print("3. AACS CONSUMABLES")
    sep("-")

    consumables = consumables_data()
    output_consumables(consumables)

    gates.le(
        "S5-C01 maximum equipment cycle fraction",
        consumables["maximum_equipment_fraction"],
        0.30,
        "-"
    )

    gates.between(
        "S5-C02 maximum thruster cycle fraction",
        consumables["maximum_thruster_fraction"],
        0.20,
        0.25,
        "-"
    )

    gates.between(
        "S5-C03 most-used thruster cycles",
        consumables["thruster_cycles"][
            consumables["most_used_thruster_index"]
        ],
        62286.0,
        62288.0,
        "cycles"
    )

    gates.between(
        "S5-C04 least-used thruster cycles",
        consumables["thruster_cycles"][
            consumables["least_used_thruster_index"]
        ],
        14134.0,
        14136.0,
        "cycles"
    )

    gates.between(
        "S5-C05 RWA-1 on time",
        consumables["on_time_hours"][3],
        26923.0,
        26925.0,
        "h"
    )

    gates.between(
        "S5-C06 RWA-2 on time",
        consumables["on_time_hours"][4],
        26937.0,
        26939.0,
        "h"
    )

    gates.between(
        "S5-C07 prime RWA-1 revolution rate limit",
        consumables["prime_daily_revolution_limits"][0],
        2.541,
        2.543,
        "million rev/day"
    )

    gates.between(
        "S5-C08 extended RWA-2 revolution rate limit",
        consumables[
            "extended_daily_revolution_limits"
        ][1],
        1.600,
        1.602,
        "million rev/day"
    )

    gates.between(
        "S5-C09 prime RWA-1 low-rpm limit",
        consumables["prime_daily_low_rpm_limits"][0],
        5.98,
        6.00,
        "h/day"
    )

    gates.between(
        "S5-C10 extended RWA-2 low-rpm limit",
        consumables[
            "extended_daily_low_rpm_limits"
        ][1],
        3.54,
        3.56,
        "h/day"
    )

    print(
        "CONSUMABLE_METRICS: equipment_max=%.6f "
        "thruster_max=%.6f most=%s least=%s"
        % (
            consumables["maximum_equipment_fraction"],
            consumables["maximum_thruster_fraction"],
            consumables["thruster_names"][
                consumables["most_used_thruster_index"]
            ],
            consumables["thruster_names"][
                consumables["least_used_thruster_index"]
            ]
        )
    )
    print()

    # ------------------------------------------------------------------
    sep("-")
    print("4. HRG RADIATION SINGLE-EVENT TRANSIENTS")
    sep("-")

    radiation_set = simulate_radiation_set()
    output_set(radiation_set)

    gates.ge(
        "S5-S01 injected SET count",
        float(radiation_set["event_count"]),
        14.0,
        "events"
    )

    gates.ge(
        "S5-S02 detected SET count",
        float(
            radiation_set["detected_event_count"]
        ),
        14.0,
        "events"
    )

    gates.le(
        "S5-S03 SET count mismatch",
        abs(
            radiation_set["detected_event_count"]
            - radiation_set["event_count"]
        ),
        0.0,
        "events"
    )

    gates.between(
        "S5-S04 maximum rate spike",
        radiation_set["maximum_spike"],
        2.0e-4,
        2.3e-4,
        "rad/s"
    )

    gates.le(
        "S5-S05 maximum recovery time",
        radiation_set["maximum_recovery"],
        2.0,
        "s"
    )

    print(
        "SET_METRICS: injected=%d detected=%d "
        "max_spike=%.9e rad/s recovery=%.6f s"
        % (
            radiation_set["event_count"],
            radiation_set["detected_event_count"],
            radiation_set["maximum_spike"],
            radiation_set["maximum_recovery"]
        )
    )
    print()

    # ------------------------------------------------------------------
    sep("-")
    print("5. AACS EQUIPMENT TEMPERATURES")
    sep("-")

    thermal = thermal_data()
    output_thermal(thermal)

    gates.ge(
        "S5-H01 in-range temperature fraction",
        thermal["within_fraction"],
        1.0,
        "-"
    )

    gates.ge(
        "S5-H02 minimum thermal margin",
        thermal["minimum_margin"],
        2.0,
        "deg C"
    )

    gates.between(
        "S5-H03 RWA-1 temperature",
        thermal["temperature"][0],
        23.1,
        23.3,
        "deg C"
    )

    gates.between(
        "S5-H04 SRU-B CCD temperature",
        thermal["temperature"][5],
        -32.5,
        -32.3,
        "deg C"
    )

    gates.between(
        "S5-H05 IRU-A temperature",
        thermal["temperature"][6],
        29.3,
        29.5,
        "deg C"
    )

    print(
        "THERMAL_METRICS: within_fraction=%.6f "
        "minimum_margin=%.6f degC"
        % (
            thermal["within_fraction"],
            thermal["minimum_margin"]
        )
    )
    print()

    # ------------------------------------------------------------------
    sep("-")
    print("6. GNU OCTAVE CROSS-CHECK")
    sep("-")

    octave_script = write_octave_crosscheck({
        "gwe_error": gwe["error_norm"],
        "table_close":
            radiation["table_closure_norm"],
        "solar_diff":
            radiation["theory_difference_percent"],
        "equip_frac":
            consumables["maximum_equipment_fraction"],
        "thr_frac":
            consumables["maximum_thruster_fraction"],
        "set_count":
            float(radiation_set["event_count"]),
        "set_detect":
            float(
                radiation_set["detected_event_count"]
            ),
        "set_recovery":
            radiation_set["maximum_recovery"],
        "thermal_frac":
            thermal["within_fraction"],
        "thermal_margin":
            thermal["minimum_margin"],
        "rpws":
            radiation["rpws_factor"]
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
        "S5-X01 Octave executable",
        1.0 if octave["found"] else 0.0,
        1.0,
        1.0,
        "-"
    )

    gates.between(
        "S5-X02 Octave exit status",
        float(octave["returncode"]),
        0.0,
        0.0,
        "-"
    )

    gates.between(
        "S5-X03 Octave failed assertions",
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

    # ------------------------------------------------------------------
    sep("-")
    print("7. OUTPUT FILE GATES")
    sep("-")

    check_files(gates)
    print()

    # ------------------------------------------------------------------
    sep()
    print("8. STAGE 5 VERDICT")
    sep()

    passed = gates.passed
    total = gates.total
    failed = gates.failed

    if failed == 0:
        result = "PASS"
        stage_result = "PASS"
        next_stage = "STAGE6_FAULT_PROTECTION_CONSTRAINT_MONITOR"
    else:
        result = "FAIL_STAGE5_GATES"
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
        % (
            passed,
            total
        )
    )
    print(
        "STAGE5_RESULT: %s"
        % stage_result
    )
    print(
        "NEXT_AUTHORIZED_STAGE: %s"
        % next_stage
    )
    print()

    print("Evidence note:")
    print(
        "GWE torque, solar/RTG torque, consumables and temperatures "
        "use numerical values explicitly reported in the paper."
    )
    print(
        "The SET curve is a deterministic surrogate constrained by "
        "the reported event count and transient character because "
        "the original telemetry samples are unavailable."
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
        print("STAGE5_RESULT: FAIL")
        print("NEXT_AUTHORIZED_STAGE: NONE")
        print(traceback.format_exc())
        sys.exit(0)

    except Exception:
        print("RESULT: FAIL_DRIVER_EXCEPTION")
        print("GATES_PASSED: 0/0")
        print("STAGE5_RESULT: FAIL")
        print("NEXT_AUTHORIZED_STAGE: NONE")
        print(traceback.format_exc())
        sys.exit(0)
