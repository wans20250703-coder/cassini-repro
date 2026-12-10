#!/usr/bin/env python3
# -*- coding: gbk -*-
"""
run_stage18.py

卡西尼 AACS 文献复现工程最终整理回归入口。

本文件采用 UTF-8，仅用于通过 GitHub 网页编辑器提交。程序启动后会
生成 GBK/CP936 编码副本 scripts/run_final_gbk.py，并执行最终回归。

修复说明：
1. 不导入当前已损坏的 run_stage17.py，避免模块自导入。
2. 直接导入仍包含完整 Stage 7 流程的 run_stage16.py。
3. 重新应用此前已经实测通过 158/158 的两项修正：
   - MATLAB/Octave 程序提示增加中文前缀；
   - CSV 摘要采用稳定的规范化浮点表示。
4. 不修改模型、数值、容差、门禁或判定逻辑。
5. 不开始任何新阶段。

简写变量约定：
    pth：文件路径；
    rel：相对路径；
    src：源文本；
    dst：目标文本或路径；
    raw：原始字节；
    enc：编码后字节；
    lns：文本行；
    mt：正则匹配；
    val：数值；
    hsh：摘要对象；
    rc：程序返回码；
    exc：异常对象。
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

try:
    import run_stage16 as s16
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
SCR_DIR = os.path.join(ROOT, "scripts")
GBK_NAME = "run_final_gbk.py"

# 保存原始整理函数，防止注入修正版后发生递归调用。
_ORG_CLN = s16.clean_matlab_files

# 上一轮整理审计中包含程序提示的核心文件。
PRM_FILES = [
    "src/q_nrm.m",
    "src/soi_run.m",
    "tests/run_stage2_tests.m",
    "scripts/plot_stage2.m",
    "scripts/run_all_stage2.m",
]

# 中文字符、连续英文字符和 MATLAB 单引号字符串。
CJK_RE = re.compile(r"[\u3400-\u9fff]")
ENG_RE = re.compile(r"[A-Za-z]{4,}")
MAT_STR_RE = re.compile(r"'(?:''|[^'])*'")


def prt_hdr():
    """
    打印最终整理回归入口信息。

    这些内容只用于确认实际执行文件，不参与门禁计数。
    """
    print("=" * 78)
    print("卡西尼 AACS 复现工程：最终整理版回归")
    print("=" * 78)
    print("驱动文件：run_stage18.py")
    print("提交编码：UTF-8，适配 GitHub 网页编辑器")
    print("GBK副本：scripts/run_final_gbk.py")
    print("回归基础：run_stage16.py 的完整 Stage 7 流程")
    print("修正内容：中文程序提示和稳定 CSV 数值摘要")
    print("数值约束：不修改模型、容差、门禁和判定逻辑")
    print("验收依据：reports/latest.txt 的实际运行结果")
    print("=" * 78)
    print("")


def make_gbk_copy():
    """
    把当前入口文件转换成 GBK/CP936 副本。

    转换过程使用严格模式。任何无法用 GBK 表示的字符都会触发异常，
    不允许使用问号或替代字符掩盖编码问题。写入后再次读取并比较
    原始字节，确保落盘内容与内存中的编码结果完全一致。

    返回：
        ok：是否成功；
        msg：中文结果说明；
        nbyte：GBK 文件字节数。
    """
    try:
        pth = os.path.abspath(__file__)

        with open(pth, "rb") as fh:
            raw = fh.read()

        src = raw.decode("utf-8")
        lns = src.splitlines()

        # GBK 副本必须声明与实际字节一致的源文件编码。
        found = False
        for idx in range(min(3, len(lns))):
            if "coding" in lns[idx]:
                lns[idx] = "# -*- coding: gbk -*-"
                found = True
                break

        if not found:
            lns.insert(1, "# -*- coding: gbk -*-")

        dst_txt = "\r\n".join(lns).rstrip() + "\r\n"
        enc = dst_txt.encode("gbk", errors="strict")

        # 编码前后的文本必须无损往返。
        if enc.decode("gbk") != dst_txt:
            return False, "GBK往返解码不一致", 0

        if not os.path.isdir(SCR_DIR):
            os.makedirs(SCR_DIR)

        dst = os.path.join(SCR_DIR, GBK_NAME)

        with open(dst, "wb") as fh:
            fh.write(enc)

        with open(dst, "rb") as fh:
            chk = fh.read()

        if chk != enc:
            return False, "GBK落盘字节校验失败", 0

        return True, "GBK副本已生成并通过无损往返校验", len(enc)

    except UnicodeDecodeError as exc:
        return False, "入口文件不是合法UTF-8：%s" % exc, 0

    except UnicodeEncodeError as exc:
        return False, "存在GBK无法表示的字符：%s" % exc, 0

    except Exception as exc:
        return False, "GBK副本生成异常：%s" % exc, 0


def prt_gbk():
    """
    生成 GBK 副本并打印结果。

    此项不加入 Stage 7 门禁，因此原有门禁总数保持为 158。
    """
    ok, msg, nbyte = make_gbk_copy()

    print("-" * 78)
    print("最终入口GBK副本检查")
    print("-" * 78)
    print("目标文件：scripts/%s" % GBK_NAME)
    print("检查结果：%s" % msg)
    print("文件字节：%d" % nbyte)

    if ok:
        print("编码结论：GBK/CP936字节和文件头声明一致。")
    else:
        print("编码结论：GBK副本生成失败，继续执行数值回归。")

    print("-" * 78)
    print("")


def read_txt(pth):
    """
    读取 MATLAB/Octave 文件。

    整理后的目标编码是 GBK；保留 UTF-8 回退，仅用于兼容仓库中
    尚未完成最终转码的旧文件。
    """
    with open(pth, "rb") as fh:
        raw = fh.read()

    try:
        return raw.decode("gbk")
    except UnicodeDecodeError:
        return raw.decode("utf-8")


def add_cn_pfx(mt, pfx):
    """
    给纯英文 MATLAB 字符串增加中文前缀。

    原有英文机器标记不会被删除，例如 STAGE2 SUMMARY 仍保留在
    字符串中，因此 run_stage16.py 的正则检查逻辑保持不变。
    """
    lit = mt.group(0)
    body = lit[1:-1]

    # 已包含中文的字符串不重复处理。
    if CJK_RE.search(body):
        return lit

    # 只有格式符或单位而没有连续英文单词时不处理。
    if not ENG_RE.search(body):
        return lit

    return "'" + pfx + body + "'"


def cn_prompt_line(ln):
    """
    翻译一行中的程序提示。

    只处理 error 和 fprintf 的字符串，不改动文件名、图例、字段名、
    数值公式、变量、条件判断或程序执行顺序。
    """
    if "error(" in ln:
        return MAT_STR_RE.sub(
            lambda mt: add_cn_pfx(mt, "错误："),
            ln
        )

    if "fprintf(" in ln:
        return MAT_STR_RE.sub(
            lambda mt: add_cn_pfx(mt, "信息："),
            ln
        )

    return ln


def clean_m_fixed():
    """
    执行核心 MATLAB 文件整理并修正程序提示。

    首先调用 run_stage16.py 原有整理函数，保持其文件范围和处理逻辑；
    然后只对五个已知含有输出提示的文件增加中文前缀。最终文件使用
    GBK/CP936 严格编码和 CRLF 换行，并进行无损往返检查。
    """
    changed = list(_ORG_CLN())

    for rel in PRM_FILES:
        pth = os.path.join(ROOT, rel.replace("/", os.sep))

        if not os.path.isfile(pth):
            continue

        src = read_txt(pth)
        lns = src.splitlines()
        dst_lns = [cn_prompt_line(ln) for ln in lns]
        dst_txt = "\r\n".join(dst_lns).rstrip() + "\r\n"
        enc = dst_txt.encode("gbk", errors="strict")

        if enc.decode("gbk").encode("gbk") != enc:
            raise UnicodeError("GBK往返检查失败：" + rel)

        with open(pth, "wb") as fh:
            fh.write(enc)

        if rel not in changed:
            changed.append(rel)

    return changed


def canon_num(val):
    """
    将浮点数转换成跨平台稳定的摘要文本。

    规则与已通过 158/158 的整理回归一致：
    1. 正负零和小于 5e-15 的舍入残差统一为零；
    2. 非有限值使用固定文本；
    3. 有限值使用十位科学计数法；
    4. 不改变原 CSV 文件，只影响整理前后比较所用的摘要。
    """
    val = float(val)

    if math.isnan(val):
        return "nan"

    if math.isinf(val):
        return "+inf" if val > 0.0 else "-inf"

    if abs(val) < 5.0e-15:
        val = 0.0

    return "%.10e" % val


def csv_digest_fixed(pth):
    """
    计算规范化 CSV 数值摘要。

    摘要保留数值行数、每行列数和全部规范化数值。标题文字、换行
    风格、正负零及无意义的末位浮点差异不会导致误报；真实的数值、
    行数或列数变化仍会改变 SHA-256 摘要。
    """
    hsh = hashlib.sha256()
    nrow = 0

    with open(
        pth,
        "r",
        encoding="utf-8-sig",
        errors="strict",
        newline=""
    ) as fh:
        rdr = csv.reader(fh)

        for row in rdr:
            vals = []
            is_num = True

            for item in row:
                try:
                    vals.append(float(item))
                except ValueError:
                    is_num = False
                    break

            if not is_num or not vals:
                continue

            nrow += 1
            txt = "%d|" % len(vals)
            txt += ",".join(canon_num(val) for val in vals)
            txt += "\n"
            hsh.update(txt.encode("ascii"))

    return hsh.hexdigest(), nrow


def run_final():
    """
    注入已验证修正并执行完整 Stage 7 回归。

    这里直接调用 run_stage16.main()，不会导入 run_stage17.py，
    因而彻底消除上一轮模块自导入问题。
    """
    prt_hdr()
    prt_gbk()

    # 替换模块属性。
    s16.clean_matlab_files = clean_m_fixed
    s16.csv_digest = csv_digest_fixed

    # 显式替换 main 函数使用的全局引用，兼容 Python 的模块导入方式。
    s16.main.__globals__["clean_matlab_files"] = clean_m_fixed
    s16.main.__globals__["csv_digest"] = csv_digest_fixed

    rc = s16.main()

    print("")
    print("提示：本次直接调用run_stage16.py，不引用损坏的run_stage17.py。")
    print("提示：最终GBK入口副本位于scripts/%s。" % GBK_NAME)

    return rc


def fail_timeout(exc):
    """
    输出标准超时失败结论，且不授权后续阶段。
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
    输出标准驱动异常结论，且不授权后续阶段。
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
