#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_stage11.py

卡西尼 AACS 复现 Stage 5 修正版。

相对 run_stage10.py 的唯一实质修正：
1. GWE-1 非引力力矩符号修正。论文式 (37) 为
       T_nongra = T_rw * (dw_rpm * 2*pi/60) * 0.16 / (40*24*3600)
   不带负号。航天器姿态静止时，外力矩全部由反作用轮吸收，
   即 T_ext = dH_wheel/dt。run_stage10.py 误加负号，
   实际运行结果与论文值整体反号。
2. Octave 交叉检查脚本中同一公式的负号同步去除。
3. 按接力约定，STAGE5_RESULT 非 PASS 时追加一行
       ERROR_FIRST_LINE: <首条 [FAIL] 行或异常首行原文>

数值、容差、门禁判定逻辑与阶段划分均不变。
本程序只执行 Stage 5，不启动下一阶段。
"""

from __future__ import print_function

import sys
import traceback

import numpy as np

try:
    import run_stage10 as s10
except Exception as exc:
    print("RESULT: FAIL_IMPORT_STAGE10")
    print("GATES_PASSED: 0/0")
    print("STAGE5_RESULT: FAIL")
    print("NEXT_AUTHORIZED_STAGE: NONE")
    print("ERROR_FIRST_LINE: %s" % (
        traceback.format_exception_only(type(exc), exc)[0].strip()))
    sys.exit(0)


# 保存 run_stage10 的原函数，修正版在其结果上只改力矩符号。
_orig_gwe = s10.simulate_gwe_torque
_orig_write_octave = s10.write_octave_crosscheck

# Octave 脚本中需要替换的那一行（原文）及修正后的写法。
OCT_OLD = "tau = -T*(dw*rpm2rads)*0.16/(40*day);"
OCT_NEW = "tau = T*(dw*rpm2rads)*0.16/(40*day);"


def simulate_gwe_torque_fixed():
    """
    按论文式 (37) 的正号形式反演 GWE-1 平均非引力力矩。

    轮速曲线、机体系动量变化曲线等其余输出字段
    直接沿用 run_stage10.py 的结果，不做任何改动。
    """
    res = _orig_gwe()

    dw_rad = res["delta_rpm"] * s10.RPM_TO_RAD_S

    tq = (
        np.dot(res["transform"], dw_rad)
        * res["wheel_inertia"]
        / res["duration_seconds"]
    )

    err = tq - res["paper_torque"]

    res["torque"] = tq
    res["error"] = err
    res["error_norm"] = float(np.linalg.norm(err))

    return res


def write_octave_crosscheck_fixed(metrics):
    """
    先用 run_stage10.py 的函数生成 Octave 脚本，
    再把式 (37) 那一行多余的负号去掉。文件保持纯 ASCII。
    """
    path = _orig_write_octave(metrics)

    with open(path, "r", encoding="ascii") as fh:
        txt = fh.read()

    if OCT_OLD not in txt:
        raise RuntimeError(
            "Octave GWE torque line not found for sign fix")

    txt = txt.replace(OCT_OLD, OCT_NEW)

    with open(path, "w", encoding="ascii", newline="\n") as fh:
        fh.write(txt)

    return path


class Tee(object):
    """
    原样转发标准输出，同时记录全部输出文本，
    用于事后提取 STAGE5_RESULT 和首条 [FAIL] 行。
    """

    def __init__(self, stream):
        self.stream = stream
        self.buf = []

    def write(self, txt):
        self.stream.write(txt)
        self.buf.append(txt)

    def flush(self):
        self.stream.flush()

    def lines(self):
        return "".join(self.buf).splitlines()


def main():
    # 安装两处修正，其余全部沿用 run_stage10.py 的完整 Stage 5 流程。
    s10.simulate_gwe_torque = simulate_gwe_torque_fixed
    s10.write_octave_crosscheck = write_octave_crosscheck_fixed

    print("=" * 78)
    print("CASSINI STAGE 5 GWE TORQUE SIGN CORRECTION")
    print("=" * 78)
    print("Driver      : run_stage11.py (wraps run_stage10.py)")
    print("Fix         : Eq.(37) T_nongra = +T*dw*J/dt (sign corrected)")
    print("Unchanged   : all tolerances, gates and other models")
    print("Scope       : Stage 5 only; no later stage is executed")
    print("=" * 78)

    tee = Tee(sys.stdout)
    sys.stdout = tee
    try:
        s10.main()
    finally:
        sys.stdout = tee.stream

    lns = tee.lines()

    stage_ok = any(
        ln.strip() == "STAGE5_RESULT: PASS" for ln in lns)

    if not stage_ok:
        # 非 PASS：原样输出首条 [FAIL] 行，不改写、不合并。
        fail_ln = None
        for ln in lns:
            if ln.startswith("[FAIL]"):
                fail_ln = ln
                break
        if fail_ln is None:
            fail_ln = "STAGE5_RESULT not PASS, no [FAIL] line captured"
        print("ERROR_FIRST_LINE: %s" % fail_ln)

    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())

    except Exception as exc:
        print("RESULT: FAIL_DRIVER_EXCEPTION")
        print("GATES_PASSED: 0/0")
        print("STAGE5_RESULT: FAIL")
        print("NEXT_AUTHORIZED_STAGE: NONE")
        print("ERROR_FIRST_LINE: %s" % (
            traceback.format_exception_only(type(exc), exc)[0].strip()))
        print(traceback.format_exc())
        sys.exit(0)
