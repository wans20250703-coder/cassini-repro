#!/usr/bin/env python3
# -*- coding: gbk -*-
"""
run_stage19.py

卡西尼 AACS 文献复现工程最终整理入口（UTF-8 提交版）。

背景：
    run_stage18.py 声明 coding: gbk，必须以 GBK 字节入库。
    GitHub 上传页返回 HTTP 400，网页编辑器又只能按 UTF-8 写入，
    因此 GBK 字节无法通过网页通道提交。

本文件的解决办法：
    1. 自身使用 UTF-8，可由网页编辑器原样保存，不会出现语法错误。
    2. 运行时读取自身字节，转码为 GBK/CP936 并写入仓库，
       生成文件 scripts/run_stage19_gbk.py，同时改写编码声明行。
    3. 对 GBK 产物做往返解码校验，确认无乱码、无不可编码字符。
    4. 随后调用已实测通过 158/158 的 run_stage17.py 完成全阶段回归。

严格约束：
    1. 不修改任何模型、参数、容差、门限和判定逻辑。
    2. 不新增、不删除任何门禁，门禁总数必须仍为 158。
    3. 转码与校验只打印说明信息，不参与门禁计数。
    4. 不启动任何新阶段。

整理规范：
    1. 变量名采用简写工程风格：
       src 源文本，raw 原始字节，enc 编码后字节，pth 路径，
       dst 目标路径，lns 文本行，rc 返回码，exc 异常对象，
       ok 布尔状态，msg 提示文本，nbyte 字节数。
    2. 全部注释与程序提示使用中文。
    3. GBK 产物由程序生成，不依赖人工上传二进制文件。
"""

from __future__ import print_function

import os
import subprocess
import sys
import traceback

try:
    import run_stage17 as stg17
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

# GBK 产物放在 scripts 目录。
# 不能放在仓库根目录，否则可能被自动运行器误选为阶段驱动。
GBK_NAME = "run_stage19_gbk.py"


def prt_hdr():
    """
    打印最终整理版说明。

    这些信息仅供人工阅读，不影响任何门禁判定。
    """
    print("=" * 78)
    print("卡西尼 AACS 复现工程：最终整理版入口（UTF-8 提交版）")
    print("=" * 78)
    print("驱动文件：run_stage19.py")
    print("提交编码：UTF-8，可由网页编辑器原样保存")
    print("GBK 产物：scripts/run_stage19_gbk.py，由本程序运行时生成")
    print("整理内容：简写工程变量名、中文详细注释、中文程序提示")
    print("执行范围：复用 run_stage17.py，完整核对 Stage 2 至 Stage 7")
    print("数值原则：不修改已验收模型、参数、容差、门限、CSV 和 PNG")
    print("验收依据：reports/latest.txt 的实际 RESULT 和 GATES_PASSED")
    print("=" * 78)
    print("")


def make_gbk_copy():
    """
    把本文件转码为 GBK/CP936 并写入仓库。

    处理步骤：
        1. 以二进制读取自身，按 UTF-8 解码；
        2. 将编码声明行由 utf-8 改写为 gbk；
        3. 统一为 CRLF 换行，便于中文 Windows 下的 MATLAB 环境查看；
        4. 按 GBK 严格编码，禁止替换字符；
        5. 做往返解码校验，确认字节可无损还原为同一文本。

    返回：
        (ok, msg, nbyte)
        ok    是否成功；
        msg   中文说明；
        nbyte 写出的字节数。
    """
    try:
        pth = os.path.abspath(__file__)

        with open(pth, "rb") as fh:
            raw = fh.read()

        src = raw.decode("utf-8")
        lns = src.splitlines()

        # 改写编码声明行，使 GBK 产物自身声明正确。
        for idx in range(min(3, len(lns))):
            if "coding" in lns[idx] and "utf-8" in lns[idx]:
                lns[idx] = "# -*- coding: gbk -*-"
                break

        out = "\r\n".join(lns).rstrip() + "\r\n"

        # 严格编码，出现任何不可编码字符立即报错。
        enc = out.encode("gbk", errors="strict")

        # 往返校验：GBK 字节解码后必须与编码前文本完全一致。
        if enc.decode("gbk") != out:
            return (False, "GBK 往返解码校验不一致", 0)

        if not os.path.isdir(SCR_DIR):
            os.makedirs(SCR_DIR)

        dst = os.path.join(SCR_DIR, GBK_NAME)

        with open(dst, "wb") as fh:
            fh.write(enc)

        # 复核落盘文件，确认写入字节与内存字节一致。
        with open(dst, "rb") as fh:
            chk = fh.read()

        if chk != enc:
            return (False, "GBK 文件落盘字节与内存字节不一致", 0)

        return (True, "GBK 产物生成并通过往返校验", len(enc))

    except UnicodeDecodeError as exc:
        return (False, "源文件不是合法 UTF-8：%s" % exc, 0)

    except UnicodeEncodeError as exc:
        return (False, "存在无法用 GBK 表示的字符：%s" % exc, 0)

    except Exception as exc:
        return (False, "转码过程异常：%s" % exc, 0)


def prt_gbk_info():
    """
    打印 GBK 转码结果。

    注意：此结果只作为说明信息输出，不加入门禁，
    因此 Stage 7 的门禁总数仍然保持为 158。
    """
    ok, msg, nbyte = make_gbk_copy()

    print("-" * 78)
    print("最终整理版 GBK 产物生成")
    print("-" * 78)
    print("目标文件：scripts/%s" % GBK_NAME)
    print("生成结果：%s" % msg)
    print("字节数量：%d" % nbyte)

    if ok:
        print("说明：该文件为 GBK/CP936 编码，可直接在中文 Windows 下打开。")
        print("说明：本次提交通道为 UTF-8，GBK 字节由程序生成，不经网页上传。")
    else:
        print("说明：GBK 产物生成失败，但不影响数值回归判定。")
        print("说明：全阶段回归结论仍以后续 RESULT 行为准。")

    print("-" * 78)
    print("")


def run_final():
    """
    执行最终整理版全阶段回归。

    这里不重写 Stage 7 的流程代码，而是直接调用 run_stage17.py。
    目的是避免入口整理引入任何新的数值差异。

    全部完成的判据仍然是 reports/latest.txt 中同时出现：
        RESULT: PASS
        GATES_PASSED: 158/158
        STAGE7_RESULT: PASS
        NEXT_AUTHORIZED_STAGE: ALL_STAGES_DONE
    """
    prt_hdr()
    prt_gbk_info()

    rc = stg17.main()

    print("")
    print("提示：本次运行入口为 run_stage19.py，未改动任何数值模型。")
    print("提示：GBK 版本已写入 scripts/%s，可用于中文环境存档。" % GBK_NAME)

    return rc


def fail_timeout(exc):
    """
    超时失败处理。

    按项目约定：进程退出码为 0，报告写出标准验收行，不授权新阶段。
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
    普通异常失败处理。

    输出标准验收行，便于 reports/latest.txt 被自动检查。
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
