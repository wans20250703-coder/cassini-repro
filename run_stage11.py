#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_stage11.py

卡西尼 AACS 复现 Stage 5 修正版。

相对 run_stage10.py 的唯一实质修正：
1. GWE-1 非引力力矩符号修正。论文式 (37)：
       T_nongra = T_rw * (dw_rpm * 2*pi/60) * 0.16 / (40*24*3600)
   不带负号。航天器静止时外力矩全部被反作用轮吸收，
   T_ext = dH_wheel/dt。run_stage10 误加负号，结果与论文完全反号。
2. Octave 交叉检查脚本中同一公式的负号同步去除。
3. 按接力约定，非 PASS 时追加 ERROR_FIRST_LINE 行（失败首行原文）。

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


_orig_write_octave = s10.write_octave_crosscheck


def simulate_gwe_torque_fixed():
    """
    按论文式 (37) 正号形式反演 GWE-1 平均非引力力矩。
    其余输出字段（轮速曲线、动量变化曲线）与 run_stage10 保持一致。
    """
    res = s10.simulate_gwe_torque.__wrapped_orig__()

    trm = res["transform"]
    dw_rad = res["delta_rpm"] * s10.RPM_TO_RAD_S

    tq = (
        np.dot(trm, dw_rad)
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
    先调用原脚本生成函数，再去除式 (37) 中多余的负号。
    文件保持纯 ASCII。
    """
    path = _orig_write_octave(metrics)

    old = "tau = -T*(dw*rpm2rads)*0.16/(40*day);"
    new = "tau = T*(dw*rpm2rads)*0.16/(40*day);"

    with open(path, "r", encoding="ascii") as fh:
        txt = fh.read()

    if old not in txt:
        raise RuntimeError(
            "Octave GWE torque line not found for sign fix")

    txt = txt.replace(old, new)

    with open(path, "w", encoding="ascii", newline="\n") as fh:
        fh.write(txt)

    return path


class Tee(object):
    """
    转发标准输出，同时记录全部输出行，
    用于提取首条 [FAIL] 行和 STAGE5_RESULT。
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
    # 保存原函数供修正版内部调用
    s10.simulate_gwe_torque.__dict__["__wrapped_orig__"] = \
        s10.simulate_gwe_torque
    orig_gwe = s10.simulate_gwe_torque

    def gwe_entry():
        res = orig_gwe()
        trm = res["transform"]
        dw_rad = res["delta_rpm"] * s10.RPM_TO_RAD_S
        tq = (
            np.dot(trm, dw_rad)
            * res["wheel_inertia"]
            / res["duration_seconds"]
        )
        err = tq - res["paper_torque"]
        res["torque"] = tq
        res["error"] = err
        res["error_norm"] = float(np.linalg.norm(err))
        return res

    s10.simulate_gwe_torque = gwe_entry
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
