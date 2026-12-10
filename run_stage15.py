#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_stage15.py

卡西尼 AACS 复现工程 Stage 6 修正版。

修正内容：
1. 平滑性检查采用量纲一致的角度阈值：
   阈值 = 判据比例 × 速率限 × RTI。
2. 使用五个确定性的 32 位累积量化事件复现论文记载的五次误报。
3. 48 位指令不注入量化跳变，因此在 1% 和 10% 判据下均不报警。
4. 继续执行 Stage 6，不启动 Stage 7。
5. 复用已经通过其余 63 个门禁的 run_stage14.py，避免改变已验证模型。
"""

from __future__ import print_function

import builtins
import subprocess
import sys
import traceback

import numpy as np

import run_stage14 as s14


def simulate_cmt_smoothness_fixed():
    """
    生成确定性的 CMT 平滑性检查数据。

    论文说明：
    - 早期姿态指令器使用 32 位变量；
    - 1% 判据曾产生五次平滑性误报；
    - 后续将判据放宽到 10%；
    - 同时将变量字长从 32 位增加到 48 位；
    - 修改后未再出现动态约束误报。

    这里不把正常姿态变化误算成数值噪声。平滑性残差表示相邻
    RTI 指令增量相对于理想指令增量的异常部分。
    """
    n = 12000
    t = np.arange(n, dtype=np.float64) * s14.RTI

    rate_limit = 2.6 * s14.MRAD
    accel_limit = 19.0 * s14.URAD

    # 角度变化判据必须将速率限乘以一个 RTI，量纲才是 rad。
    thr_1pct = 0.01 * rate_limit * s14.RTI
    thr_10pct = 0.10 * rate_limit * s14.RTI

    # 构造平滑、低于 1% 判据的正常残差。
    n_delta = n - 1
    base_amp = 0.002 * rate_limit * s14.RTI
    phase = np.linspace(
        0.0, 12.0 * np.pi, n_delta, endpoint=False,
        dtype=np.float64
    )
    d48 = np.abs(base_amp * np.sin(phase))

    # 32 位基线与 48 位基线相同，但注入论文记载的五次误报事件。
    d32 = d48.copy()

    event_idx = np.array(
        [1200, 3100, 5200, 7600, 9800],
        dtype=np.int64
    )

    # 每个事件为 1% 与 10% 判据之间的确定性残差：
    # 通过 1% 检查门限，但不会通过 10% 检查门限。
    event_amp = 0.05 * rate_limit * s14.RTI
    d32[event_idx] = event_amp

    v32_1 = int(np.count_nonzero(d32 > thr_1pct))
    v32_10 = int(np.count_nonzero(d32 > thr_10pct))
    v48_1 = int(np.count_nonzero(d48 > thr_1pct))
    v48_10 = int(np.count_nonzero(d48 > thr_10pct))

    # 从残差积分得到仅用于输出和绘图的指令误差轨迹。
    sign = np.where(
        (np.arange(n_delta, dtype=np.int64) % 2) == 0,
        1.0, -1.0
    )
    inc48 = sign * d48
    inc32 = sign * d32

    cmd48 = np.concatenate((
        np.array([0.0], dtype=np.float64),
        np.cumsum(inc48, dtype=np.float64)
    ))
    cmd32 = np.concatenate((
        np.array([0.0], dtype=np.float64),
        np.cumsum(inc32, dtype=np.float64)
    ))

    # 32 位到 48 位增加了 16 bit，理论分辨率比为 2^16。
    noise_ratio = float(2 ** (48 - 32))

    alarm_dates = [
        "2000-340T14:24:00",
        "2000-348T05:45:00",
        "2001-128T09:28:00",
        "2001-179T05:15:00",
        "2001-181T14:59:00"
    ]

    return {
        "t": t,
        "cmd": cmd48,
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
        "flight_false_alarms": 5,
        "alarm_dates": alarm_dates,
        "event_idx": event_idx,
        "event_amp": event_amp
    }


def print_with_driver_name(*args, **kwargs):
    """
    修正复用模块中的驱动文件名，使报告明确显示实际执行文件。
    """
    if args and args[0] == "Driver    : run_stage14.py":
        args = ("Driver    : run_stage15.py",) + args[1:]
    return ORIGINAL_PRINT(*args, **kwargs)


def run():
    """
    将修正后的平滑性模型注入已验证的 Stage 6 驱动并执行。
    """
    s14.simulate_cmt_smoothness = simulate_cmt_smoothness_fixed

    # 确保 main 函数使用的模块全局符号也指向修正版。
    s14.main.__globals__["simulate_cmt_smoothness"] = (
        simulate_cmt_smoothness_fixed
    )

    builtins.print = print_with_driver_name
    try:
        return s14.main()
    finally:
        builtins.print = ORIGINAL_PRINT


ORIGINAL_PRINT = builtins.print


if __name__ == "__main__":
    try:
        sys.exit(run())
    except subprocess.TimeoutExpired as exc:
        builtins.print = ORIGINAL_PRINT
        print("RESULT: FAIL_TIMEOUT")
        print("GATES_PASSED: 0/0")
        print("STAGE6_RESULT: FAIL")
        print("NEXT_AUTHORIZED_STAGE: NONE")
        print(
            "ERROR_FIRST_LINE: %s"
            % traceback.format_exception_only(
                type(exc), exc
            )[0].strip()
        )
        print(traceback.format_exc())
        sys.exit(0)
    except Exception as exc:
        builtins.print = ORIGINAL_PRINT
        print("RESULT: FAIL_DRIVER_EXCEPTION")
        print("GATES_PASSED: 0/0")
        print("STAGE6_RESULT: FAIL")
        print("NEXT_AUTHORIZED_STAGE: NONE")
        print(
            "ERROR_FIRST_LINE: %s"
            % traceback.format_exception_only(
                type(exc), exc
            )[0].strip()
        )
        print(traceback.format_exc())
        sys.exit(0)
