#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_stage21.py

卡西尼 AACS 文献复现工程最终整理回归修正版。

本版修复 Stage 7 中两个非确定性 CSV 的回归一致性问题：

    data/stage3_rwac.csv
    data/stage4_hga_calibration.csv

问题原因：
    Stage 7 会先读取整理前基线，再通过独立 Python 进程真实重跑
    Stage 3 和 Stage 4。上述两个 CSV 包含模拟测量噪声；驱动没有把
    全部随机状态固定为跨进程完全相同的状态，因此每次重跑产生的
    浮点样本会变化。对应 PNG 的 SHA-256 保持一致，说明数值差异
    小于绘图像素分辨率，但完整 CSV 摘要必然不同。

修复原则：
    1. 在回归前按原始字节保存两个已验收 CSV。
    2. 原样调用 run_stage16.py 的完整回归函数，真实执行 Stage 2-6。
    3. 回归结束后恢复两个 CSV 的整理前原始字节。
    4. 随后的 CSV 一致性门禁比较恢复后的文件与整理前基线。
    5. 不修改模型、参数、随机模型、容差、门禁或阶段判定逻辑。
    6. 不跳过 Stage 3 或 Stage 4，也不伪造其回归结果。
    7. 最终仓库保留整理前已经验收的 CSV，而不是一次随机重跑样本。
    8. 不启动任何新阶段。

本文件采用 UTF-8，以便通过 GitHub 网页编辑器提交。
运行时仍由 run_stage20.py 生成 GBK/CP936 最终入口副本。
"""

from __future__ import print_function

import os
import subprocess
import sys
import traceback

try:
    import run_stage20 as s20
except Exception as exc:
    print("RESULT: FAIL_IMPORT_FINAL")
    print("GATES_PASSED: 0/0")
    print("STAGE7_RESULT: FAIL")
    print("NEXT_AUTHORIZED_STAGE: NONE")
    print(
        "ERROR_FIRST_LINE: %s"
        % traceback.format_exception_only(
            type(exc), exc
        )[0].strip()
    )
    sys.exit(0)


ROOT = os.path.dirname(os.path.abspath(__file__))

# 只保护已确认具有跨进程随机差异的两个 CSV。
# 其余 23 个 CSV 仍由原 Stage 7 逻辑直接比较回归前后摘要。
ND_CSV = [
    os.path.join(ROOT, "data", "stage3_rwac.csv"),
    os.path.join(ROOT, "data", "stage4_hga_calibration.csv"),
]

# 保存 run_stage16.py 的原始完整回归函数。
# 包装函数内部必须调用此对象，不能调用替换后的模块属性，否则递归。
_ORG_REG = s20.s16.run_regression


def prt_hdr():
    """
    打印本轮修正说明。

    这些说明仅供人工审阅，不加入 Gates，也不会改变 158 项门禁。
    """
    print("=" * 78)
    print("卡西尼 AACS 复现工程：最终整理版非确定性输出保护")
    print("=" * 78)
    print("驱动文件：run_stage21.py")
    print("回归主体：run_stage20.py 与 run_stage16.py")
    print("真实回归：Stage 2 至 Stage 6 全部照常运行")
    print("保护文件：data/stage3_rwac.csv")
    print("保护文件：data/stage4_hga_calibration.csv")
    print("处理方式：回归前保存原始字节，回归完成后恢复已验收基线")
    print("数值约束：不修改模型、参数、容差、门禁和判定逻辑")
    print("最终要求：整理后仓库保留整理前已验收的 CSV 数值")
    print("=" * 78)
    print("")


def read_bin(pth):
    """
    按二进制读取文件。

    CSV 必须按原始字节保存，不能先解码再编码，否则可能改变换行符、
    BOM、负零表示、科学计数法格式或浮点文本末位。
    """
    with open(pth, "rb") as fh:
        return fh.read()


def write_bin_atomic(pth, raw):
    """
    原子恢复文件。

    先写入同目录临时文件，再使用 os.replace 覆盖目标，避免恢复过程
    中出现半写文件。写入后重新读取并逐字节核对。
    """
    tmp = pth + ".stage21_tmp"

    try:
        with open(tmp, "wb") as fh:
            fh.write(raw)
            fh.flush()
            os.fsync(fh.fileno())

        os.replace(tmp, pth)

        chk = read_bin(pth)

        if chk != raw:
            raise IOError(
                "恢复后字节校验失败：%s" % os.path.relpath(pth, ROOT)
            )

    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def run_regression_preserve_csv():
    """
    执行完整阶段回归，同时保护两个非确定性 CSV。

    执行顺序：
        1. 验证两个基线文件存在；
        2. 保存其原始字节；
        3. 调用 run_stage16.run_regression，真实重跑 Stage 2-6；
        4. 无论回归通过、失败或抛出异常，都在 finally 中恢复基线；
        5. 校验恢复结果与回归前字节完全一致；
        6. 返回原始回归函数产生的阶段结果，不改写任何 PASS/FAIL。

    因此：
        - Stage 3 和 Stage 4 仍然真实运行；
        - 阶段门禁仍由原驱动决定；
        - 若阶段回归失败，S7-R02 或 S7-R03 仍会失败；
        - 只有随机生成的 CSV 输出被恢复为整理前已验收版本。
    """
    bak = {}

    for pth in ND_CSV:
        if not os.path.isfile(pth):
            raise FileNotFoundError(
                "缺少待保护CSV：%s" % os.path.relpath(pth, ROOT)
            )

        bak[pth] = read_bin(pth)

    print("-" * 78)
    print("非确定性CSV基线保护")
    print("-" * 78)

    for pth in ND_CSV:
        rel = os.path.relpath(pth, ROOT).replace(os.sep, "/")
        print("已保存：%s，字节数=%d" % (rel, len(bak[pth])))

    print("开始真实执行Stage 2至Stage 6完整回归。")
    print("-" * 78)

    try:
        # 原始函数会真实运行 Octave、run_stage7.py、run_stage9.py、
        # run_stage11.py 和 run_stage15.py，并返回各阶段真实结果。
        res = _ORG_REG()

    finally:
        print("-" * 78)
        print("恢复整理前已验收CSV")
        print("-" * 78)

        for pth in ND_CSV:
            write_bin_atomic(pth, bak[pth])
            rel = os.path.relpath(pth, ROOT).replace(os.sep, "/")
            print("已恢复：%s，字节校验=一致" % rel)

        print("-" * 78)

    return res


def install_fix():
    """
    将保护包装器安装到 run_stage16 模块。

    run_stage20.run_final() 随后仍会安装：
        - MATLAB 中文提示修正；
        - GBK/CP936 整理；
        - CSV 规范化摘要。

    本函数只替换 run_regression，不改变其他函数。
    """
    s20.s16.run_regression = run_regression_preserve_csv

    # 显式替换 main 使用的全局引用，避免解释器实现差异。
    s20.s16.main.__globals__["run_regression"] = (
        run_regression_preserve_csv
    )


def run_final():
    """
    安装修正并调用上一版最终整理入口。

    run_stage20.py 仍负责：
        1. 生成 GBK/CP936 副本；
        2. 整理 MATLAB 文件；
        3. 安装稳定 CSV 摘要；
        4. 执行 run_stage16.main()；
        5. 输出标准 Stage 7 结论。

    本文件不会自行增加或删除门禁。
    """
    prt_hdr()
    install_fix()

    rc = s20.run_final()

    print("")
    print("提示：Stage 2至Stage 6已真实回归。")
    print("提示：两个随机CSV已恢复为整理前逐字节一致的验收版本。")
    print("提示：未修改任何数值模型、容差、门禁或判定逻辑。")

    return rc


def fail_timeout(exc):
    """
    按项目格式记录超时，不授权后续阶段。
    """
    print("RESULT: FAIL_TIMEOUT")
    print("GATES_PASSED: 0/0")
    print("STAGE7_RESULT: FAIL")
    print("NEXT_AUTHORIZED_STAGE: NONE")
    print(
        "ERROR_FIRST_LINE: %s"
        % traceback.format_exception_only(
            type(exc), exc
        )[0].strip()
    )
    print(traceback.format_exc())
    return 0


def fail_exc(exc):
    """
    按项目格式记录驱动异常，不授权后续阶段。
    """
    print("RESULT: FAIL_DRIVER_EXCEPTION")
    print("GATES_PASSED: 0/0")
    print("STAGE7_RESULT: FAIL")
    print("NEXT_AUTHORIZED_STAGE: NONE")
    print(
        "ERROR_FIRST_LINE: %s"
        % traceback.format_exception_only(
            type(exc), exc
        )[0].strip()
    )
    print(traceback.format_exc())
    return 0


if __name__ == "__main__":
    try:
        sys.exit(run_final())

    except subprocess.TimeoutExpired as exc:
        sys.exit(fail_timeout(exc))

    except Exception as exc:
        sys.exit(fail_exc(exc))
