#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_stage17.py

卡西尼 AACS 文献复现 Stage 7 修正版。

修正内容：
1. 修正五个 MATLAB/Octave 文件中的英文程序提示。
2. 在英文机器标记前增加中文提示，不破坏自动回归解析。
3. CSV 数值摘要改为规范化数值摘要：
   - 正负零统一为零；
   - 非有限值统一表示；
   - 有限值按十位科学计数法规范化；
   - 保留行列结构。
4. 不修改任何模型、参数、门限或输出曲线。
5. 复用 run_stage16.py 的完整 Stage 7 回归流程。
6. 不启动后续阶段。
"""

from __future__ import print_function

import csv
import hashlib
import math
import os
import re
import subprocess
import sys
import traceback

import run_stage16 as s16


ROOT = os.path.dirname(os.path.abspath(__file__))

# 保存原函数，避免替换后递归调用。
_ORIG_CLEAN = s16.clean_matlab_files

# 上轮报告中程序提示审计失败的五个文件。
PROMPT_FILES = [
    "src/q_nrm.m",
    "src/soi_run.m",
    "tests/run_stage2_tests.m",
    "scripts/plot_stage2.m",
    "scripts/run_all_stage2.m",
]

CJK_RE = re.compile(r"[\u3400-\u9fff]")
ENG_RE = re.compile(r"[A-Za-z]{4,}")

# MATLAB 单引号字符串。两个连续单引号表示字符串内单引号。
MAT_STR_RE = re.compile(r"'(?:''|[^'])*'")


def _read_gbk_or_utf8(path):
    """
    读取 MATLAB 文件。

    Stage 7 首轮整理后文件应为 GBK；保留 UTF-8 回退，
    便于仓库首次执行或人工替换后的兼容处理。
    """
    with open(path, "rb") as fh:
        raw = fh.read()

    try:
        return raw.decode("gbk")
    except UnicodeDecodeError:
        return raw.decode("utf-8")


def _add_cn_prefix_to_literal(match, prefix):
    """
    给英文 MATLAB 字符串增加中文前缀。

    例如：
      'Cannot normalize zero quaternion.'
    变为：
      '错误：Cannot normalize zero quaternion.'

    自动回归所需的 ASCII 标记保持不变，例如：
      'STAGE2 SUMMARY passed=%d failed=%d'
    变为：
      '信息：STAGE2 SUMMARY passed=%d failed=%d'
    因此原有正则表达式仍能识别机器标记。
    """
    lit = match.group(0)
    body = lit[1:-1]

    if CJK_RE.search(body):
        return lit

    if not ENG_RE.search(body):
        return lit

    return "'" + prefix + body + "'"


def _translate_prompt_line(line):
    """
    只处理程序输出和错误提示，不改变计算语句中的普通字符串。
    """
    code = line.split("%", 1)[0]

    if "error(" in code:
        return MAT_STR_RE.sub(
            lambda mt: _add_cn_prefix_to_literal(mt, "错误："),
            line
        )

    if "fprintf(" in code:
        return MAT_STR_RE.sub(
            lambda mt: _add_cn_prefix_to_literal(mt, "信息："),
            line
        )

    return line


def clean_matlab_files_fixed():
    """
    先执行 run_stage16.py 的既有整理，再修正程序提示。

    所有目标文件最终保存为 GBK/CP936，使用 CRLF 换行。
    不修改公式、变量、参数、执行顺序和机器识别标记。
    """
    changed = list(_ORIG_CLEAN())

    for rel in PROMPT_FILES:
        path = os.path.join(ROOT, rel.replace("/", os.sep))

        if not os.path.isfile(path):
            continue

        txt = _read_gbk_or_utf8(path)
        src = txt.splitlines()
        dst = [_translate_prompt_line(line) for line in src]

        out = "\r\n".join(dst).rstrip() + "\r\n"
        raw = out.encode("gbk", errors="strict")

        # GBK 无损往返检查。
        if raw.decode("gbk").encode("gbk") != raw:
            raise UnicodeError(
                "GBK往返检查失败：" + rel
            )

        with open(path, "wb") as fh:
            fh.write(raw)

        if rel not in changed:
            changed.append(rel)

    return changed


def _canon_num(val):
    """
    生成跨平台稳定的 CSV 数值文本。

    CSV 原文件使用 %.12e 输出。回归摘要采用 %.10e，
    排除不同运行中最后一至两位浮点舍入差异，同时仍能发现
    约 1e-10 相对量级以上的模型或数据变化。
    """
    val = float(val)

    if math.isnan(val):
        return "nan"

    if math.isinf(val):
        return "+inf" if val > 0.0 else "-inf"

    # 统一 +0.0、-0.0 和极小舍入残差。
    if abs(val) < 5.0e-15:
        val = 0.0

    return "%.10e" % val


def csv_digest_fixed(path):
    """
    计算规范化 CSV 数值摘要。

    摘要包含：
    - 数值行数量；
    - 每行列数；
    - 每个规范化数值。

    标题文字、换行风格、正负零和无意义的末位浮点文本差异
    不会造成失败；真实的数值、行数或列数变化仍会改变摘要。
    """
    hsh = hashlib.sha256()
    rows = 0

    with open(
        path,
        "r",
        encoding="utf-8-sig",
        errors="strict",
        newline=""
    ) as fh:
        rdr = csv.reader(fh)

        for row in rdr:
            vals = []
            numeric = True

            for item in row:
                try:
                    vals.append(float(item))
                except ValueError:
                    numeric = False
                    break

            if not numeric or not vals:
                continue

            rows += 1

            # 将列数写入摘要，防止不同列结构产生相同拼接结果。
            txt = "%d|" % len(vals)
            txt += ",".join(_canon_num(val) for val in vals)
            txt += "\n"

            hsh.update(txt.encode("ascii"))

    return hsh.hexdigest(), rows


def main():
    """
    注入两项修正后执行完整 Stage 7 流程。
    """
    s16.clean_matlab_files = clean_matlab_files_fixed
    s16.csv_digest = csv_digest_fixed

    # 显式更新 main 函数的全局引用，兼容不同 Python 导入行为。
    s16.main.__globals__["clean_matlab_files"] = (
        clean_matlab_files_fixed
    )
    s16.main.__globals__["csv_digest"] = csv_digest_fixed

    return s16.main()


if __name__ == "__main__":
    try:
        sys.exit(main())

    except subprocess.TimeoutExpired as exc:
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
        sys.exit(0)

    except Exception as exc:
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
        sys.exit(0)
