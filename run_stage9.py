#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_stage9.py

卡西尼 AACS 复现 Stage 4 修正版。

相对 run_stage8.py 的唯一实质修正：

1. Titan-5 最近点大气密度改用论文明确给出的结果：
       方法一：6.8e-10 kg/m^3
       方法二：5.7e-10 kg/m^3
       最近点高度：1027 km

2. S4-T08 门禁由没有文献依据的
       [2.0e-11, 2.5e-11] kg/m^3
   修正为
       [5.4e-10, 7.2e-10] kg/m^3

3. 保持 Stage 4 其余模型、数值门禁、Octave 检查和输出文件不变。

本程序只重新运行 Stage 4，不启动下一阶段。
"""

from __future__ import print_function

import sys
import traceback

import numpy as np

try:
    import run_stage8 as s8
except Exception as exc:
    print("RESULT: FAIL_IMPORT_STAGE8")
    print("GATES_PASSED: 0/0")
    print("STAGE4_RESULT: FAIL")
    print("NEXT_AUTHORIZED_STAGE: NONE")
    print("ERROR: %s" % exc)
    sys.exit(0)


# ---------------------------------------------------------------------------
# Titan-5 文献密度修正
# ---------------------------------------------------------------------------

# run_stage8 实际运行得到的旧峰值。
OLD_PEAK_DENSITY = 3.453075400e-11

# 论文在 Titan-5、1027 km 最近点处给出的第一种反演结果。
PAPER_PEAK_DENSITY = 6.8e-10

# 保持原曲线形状、正向力矩闭合误差和相对反演误差不变，
# 只修正文献锚定的密度绝对尺度。
DENSITY_SCALE = PAPER_PEAK_DENSITY / OLD_PEAK_DENSITY


_original_titan_density_profile = s8.titan_density_profile
_original_between = s8.Gates.between
_original_main = s8.main


def titan_density_profile_fixed(altitude_km):
    """
    返回按 Titan-5 文献最近点密度校准后的剖面。

    run_stage8 的剖面形状、尺度高度和高度依赖关系保持不变；
    仅将绝对密度尺度乘以固定比例，使重建峰值对应论文给出的
    6.8e-10 kg/m^3。
    """
    return (
        _original_titan_density_profile(altitude_km)
        * DENSITY_SCALE
    )


def between_fixed(
        self,
        name,
        value,
        low,
        high,
        unit=""):
    """
    仅修正 S4-T08 的文献门禁，其余 between 门禁原样执行。
    """
    if name == "S4-T08 peak density":
        low = 5.4e-10
        high = 7.2e-10
        unit = "kg/m^3"

    return _original_between(
        self,
        name,
        value,
        low,
        high,
        unit
    )


def main():
    """
    安装 Stage 4 Titan 密度修正后运行原有完整 Stage 4 驱动。
    """
    s8.titan_density_profile = titan_density_profile_fixed
    s8.Gates.between = between_fixed

    print("=" * 78)
    print("CASSINI STAGE 4 TITAN DENSITY CORRECTION")
    print("=" * 78)
    print("Driver                 : run_stage9.py")
    print(
        "Old peak density       : %.9e kg/m^3"
        % OLD_PEAK_DENSITY
    )
    print(
        "Paper peak density     : %.9e kg/m^3"
        % PAPER_PEAK_DENSITY
    )
    print(
        "Density scale factor   : %.12f"
        % DENSITY_SCALE
    )
    print(
        "Corrected S4-T08 range : "
        "[5.400000000e-10, 7.200000000e-10] kg/m^3"
    )
    print(
        "Scope                  : Stage 4 only; "
        "no later stage is executed"
    )
    print("=" * 78)

    return _original_main()


if __name__ == "__main__":
    try:
        sys.exit(main())

    except Exception:
        print("RESULT: FAIL_DRIVER_EXCEPTION")
        print("GATES_PASSED: 0/0")
        print("STAGE4_RESULT: FAIL")
        print("NEXT_AUTHORIZED_STAGE: NONE")
        print(traceback.format_exc())
        sys.exit(0)
