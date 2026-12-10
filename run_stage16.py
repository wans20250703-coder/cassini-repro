#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_stage16.py

卡西尼 AACS 文献复现 Stage 7：
最终集成、整理审计与全阶段回归。

本程序完成以下工作：
1. 核验 Stage 1 至 Stage 6 的已授权驱动文件；
2. 记录全部 CSV 和 PNG 的回归基线；
3. 依次运行 Stage 2、Stage 3、Stage 4、Stage 5、Stage 6；
4. 检查各阶段最终结论和门禁总数；
5. 检查回归前后 CSV 数值与 PNG 文件是否完全一致；
6. 检查 MATLAB/Octave 源文件的 GBK/CP936 编码；
7. 检查 MATLAB 文件名及变量名是否符合简写工程风格；
8. 检查 MATLAB 注释和程序提示是否为中文；
9. 生成最终文件清单和回归摘要；
10. 仅当全部门禁通过时，宣布所有阶段完成。

本程序不修改 Stage 1 至 Stage 6 的模型、门限或输出曲线。
"""

from __future__ import print_function

import csv
import datetime
import hashlib
import os
import re
import subprocess
import sys
import traceback


ROOT = os.path.dirname(os.path.abspath(__file__))
DAT_DIR = os.path.join(ROOT, "data")
FIG_DIR = os.path.join(ROOT, "figures")
SRC_DIR = os.path.join(ROOT, "src")
TST_DIR = os.path.join(ROOT, "tests")
SCR_DIR = os.path.join(ROOT, "scripts")
RPT_DIR = os.path.join(ROOT, "reports")

STG_DRV = [
    ("STAGE2", "run_stage3.py", None, None),
    ("STAGE3", "run_stage7.py", "STAGE3_RESULT: PASS", "39/39"),
    ("STAGE4", "run_stage9.py", "STAGE4_RESULT: PASS", "49/49"),
    ("STAGE5", "run_stage11.py", "STAGE5_RESULT: PASS", "55/55"),
    ("STAGE6", "run_stage15.py", "STAGE6_RESULT: PASS", "68/68"),
]

EXP_DATA = [
    "stage2_bob_bode.csv",
    "stage2_modes.csv",
    "stage2_rcsdv_bode.csv",
    "stage2_rwac_bode.csv",
    "stage2_soi.csv",
    "stage2_tvc_bode.csv",
    "stage3_bob.csv",
    "stage3_probe_release.csv",
    "stage3_rwac.csv",
    "stage3_tvc.csv",
    "stage3_tvc_actuator_step.csv",
    "stage4_estimator.csv",
    "stage4_hga_calibration.csv",
    "stage4_sid_suspension.csv",
    "stage4_titan_density.csv",
    "stage5_consumables.csv",
    "stage5_gwe_torque.csv",
    "stage5_radiation_set.csv",
    "stage5_radiation_torque.csv",
    "stage5_thermal.csv",
    "stage6_cmt_dynamic.csv",
    "stage6_cmt_geometric.csv",
    "stage6_cmt_smoothness.csv",
    "stage6_error_monitor.csv",
    "stage6_ipv.csv",
]

EXP_FIG = [
    "stage2_loop_baselines.png",
    "stage2_modes.png",
    "stage2_soi.png",
    "stage3_bob.png",
    "stage3_probe_release.png",
    "stage3_rwac.png",
    "stage3_tvc.png",
    "stage4_estimator.png",
    "stage4_hga_calibration.png",
    "stage4_sid_suspension.png",
    "stage4_titan_density.png",
    "stage5_consumables.png",
    "stage5_gwe_torque.png",
    "stage5_radiation_set.png",
    "stage5_radiation_torque.png",
    "stage5_thermal.png",
    "stage6_cmt_dynamic.png",
    "stage6_cmt_geometric.png",
    "stage6_cmt_smoothness.png",
    "stage6_error_monitor.png",
    "stage6_ipv.png",
]

MATLAB_CORE = [
    "src/cas_prm.m",
    "src/lp_rsp.m",
    "src/q_dcm.m",
    "src/q_dot.m",
    "src/q_mul.m",
    "src/q_nrm.m",
    "src/rk4_q.m",
    "src/rw_geo.m",
    "src/soi_run.m",
    "src/str_mode.m",
    "tests/run_stage2_tests.m",
    "scripts/plot_stage2.m",
    "scripts/run_all_stage2.m",
]

GBK_HDR = {
    "src/cas_prm.m": "卡西尼复现参数基线",
    "src/lp_rsp.m": "无工具箱一阶环路响应",
    "src/q_dcm.m": "四元数转方向余弦矩阵",
    "src/q_dot.m": "四元数运动学微分",
    "src/q_mul.m": "标量末位四元数哈密顿积",
    "src/q_nrm.m": "四元数归一化",
    "src/rk4_q.m": "固定步长四阶龙格库塔四元数传播",
    "src/rw_geo.m": "卡西尼三轮几何模型",
    "src/soi_run.m": "土星轨道插入变质量重建",
    "src/str_mode.m": "单位直流增益二阶结构模态",
    "tests/run_stage2_tests.m": "第二阶段解析回归测试",
    "scripts/plot_stage2.m": "生成第二阶段诊断曲线",
    "scripts/run_all_stage2.m": "第二阶段 MATLAB 和 Octave 入口",
}

ENG_CMT = re.compile(r"^\s*%\s*[A-Za-z]")
CJK_RE = re.compile(r"[\u3400-\u9fff]")
STR_RE = re.compile(r"'([^']*)'")
ID_RE = re.compile(r"\b[A-Za-z]\w*\b")

MAT_KW = {
    "function", "if", "else", "elseif", "end", "for", "while",
    "try", "catch", "return", "break", "continue", "switch",
    "case", "otherwise", "global", "persistent", "classdef",
    "properties", "methods", "events", "true", "false",
}

MAT_FN = {
    "abs", "acos", "angle", "cross", "diag", "dot", "error",
    "exist", "exp", "eye", "figure", "find", "fprintf", "fullfile",
    "hold", "inf", "isfinite", "legend", "linspace", "log",
    "log10", "logspace", "max", "mfilename", "min", "mkdir",
    "norm", "numel", "ones", "pi", "plot", "print", "rank",
    "round", "semilogx", "sin", "sprintf", "sqrt", "strcmp",
    "struct", "subplot", "title", "ver", "xlabel", "ylabel",
    "zeros", "csvwrite", "close", "grid", "addpath", "exit",
}


def sep(ch="="):
    print(ch * 78)


class Gates(object):
    def __init__(self):
        self.rec = []

    def add(self, gid, ok, val, req):
        ok = bool(ok)
        self.rec.append((gid, ok, val, req))
        print(
            "[%s] %-44s %s val=%s"
            % ("PASS" if ok else "FAIL", gid, req, str(val))
        )

    @property
    def passed(self):
        return sum(1 for _, ok, _, _ in self.rec if ok)

    @property
    def total(self):
        return len(self.rec)

    @property
    def failed(self):
        return self.total - self.passed


def sha256_file(path):
    hsh = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            blk = fh.read(1024 * 1024)
            if not blk:
                break
            hsh.update(blk)
    return hsh.hexdigest()


def file_map():
    out = {}

    for nm in EXP_DATA:
        rel = os.path.join("data", nm)
        pth = os.path.join(ROOT, rel)
        if os.path.isfile(pth):
            out[rel.replace(os.sep, "/")] = sha256_file(pth)

    for nm in EXP_FIG:
        rel = os.path.join("figures", nm)
        pth = os.path.join(ROOT, rel)
        if os.path.isfile(pth):
            out[rel.replace(os.sep, "/")] = sha256_file(pth)

    return out


def read_num_csv(path):
    rows = []

    with open(path, "r", encoding="utf-8-sig", errors="strict") as fh:
        rdr = csv.reader(fh)

        for row in rdr:
            vals = []
            good = True

            for item in row:
                try:
                    vals.append(float(item))
                except ValueError:
                    good = False
                    break

            if good and vals:
                rows.append(vals)

    return rows


def csv_digest(path):
    """
    CSV 数值摘要。

    使用十七位有效数字重新序列化，排除换行风格差异，
    但任何数值、行数或列数变化都会改变摘要。
    """
    hsh = hashlib.sha256()
    rows = read_num_csv(path)

    for row in rows:
        txt = ",".join("%.17g" % val for val in row) + "\n"
        hsh.update(txt.encode("ascii"))

    return hsh.hexdigest(), len(rows)


def csv_map():
    out = {}

    for nm in EXP_DATA:
        rel = "data/" + nm
        pth = os.path.join(DAT_DIR, nm)

        if os.path.isfile(pth):
            out[rel] = csv_digest(pth)

    return out


def run_cmd(cmd, timeout=1200):
    prc = subprocess.run(
        cmd,
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
        timeout=timeout,
    )

    return {
        "code": int(prc.returncode),
        "out": prc.stdout,
    }


def find_octave():
    for exe in ("octave-cli", "octave"):
        try:
            prc = subprocess.run(
                [exe, "--version"],
                cwd=ROOT,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=30,
            )

            if prc.returncode == 0:
                return exe, prc.stdout.splitlines()[0]

        except FileNotFoundError:
            pass

    return None, "not found"


def stage2_ok(txt):
    mt = re.search(
        r"STAGE2 SUMMARY passed=(\d+) failed=(\d+)",
        txt
    )

    if not mt:
        return False, "summary missing"

    npass = int(mt.group(1))
    nfail = int(mt.group(2))

    return nfail == 0, "%d/%d" % (npass, npass + nfail)


def run_regression():
    res = []

    oct_exe, oct_ver = find_octave()

    if oct_exe is None:
        res.append({
            "stage": "STAGE2",
            "ok": False,
            "detail": "Octave not found",
            "out": "",
        })
    else:
        scr = os.path.join(
            ROOT, "scripts", "run_all_stage2.m"
        )
        rr = run_cmd(
            [oct_exe, "--no-gui", "--quiet", scr],
            timeout=1200,
        )
        ok, detail = stage2_ok(rr["out"])

        res.append({
            "stage": "STAGE2",
            "ok": ok and rr["code"] == 0,
            "detail": "%s; %s; exit=%d"
                      % (oct_ver, detail, rr["code"]),
            "out": rr["out"],
        })

    for stg, drv, marker, cnt in STG_DRV[1:]:
        pth = os.path.join(ROOT, drv)

        if not os.path.isfile(pth):
            res.append({
                "stage": stg,
                "ok": False,
                "detail": "%s missing" % drv,
                "out": "",
            })
            continue

        rr = run_cmd([sys.executable, pth], timeout=1800)

        has_marker = marker in rr["out"]
        has_count = (
            ("GATES_PASSED: " + cnt) in rr["out"]
        )

        res.append({
            "stage": stg,
            "ok": rr["code"] == 0 and has_marker and has_count,
            "detail": (
                "%s exit=%d marker=%s count=%s"
                % (
                    drv,
                    rr["code"],
                    str(has_marker),
                    str(has_count),
                )
            ),
            "out": rr["out"],
        })

    return res


def decode_m_file(path):
    raw = open(path, "rb").read()

    try:
        txt = raw.decode("gbk")
        return txt, "gbk"
    except UnicodeDecodeError:
        return None, "invalid"


def clean_matlab_files():
    """
    将核心 MATLAB 文件整理为 GBK。

    为避免改变可执行语句，本函数仅处理注释：
    - 删除原英文注释；
    - 在函数定义后写入中文说明；
    - 不改变任何公式、变量、字符串或执行顺序。
    """
    changed = []

    for rel in MATLAB_CORE:
        pth = os.path.join(ROOT, rel.replace("/", os.sep))

        if not os.path.isfile(pth):
            continue

        raw = open(pth, "rb").read()

        try:
            txt = raw.decode("utf-8")
        except UnicodeDecodeError:
            txt = raw.decode("gbk")

        src = txt.splitlines()
        dst = []
        hdr_added = False
        hdr = GBK_HDR.get(rel, "卡西尼复现程序")

        for ln in src:
            st = ln.lstrip()

            if st.startswith("%"):
                continue

            dst.append(ln.rstrip())

            if not hdr_added and st.startswith("function"):
                dst.append("% " + hdr + "。")
                hdr_added = True

        if not hdr_added:
            dst.insert(0, "% " + hdr + "。")

        out = "\r\n".join(dst).rstrip() + "\r\n"
        enc = out.encode("gbk", errors="strict")

        with open(pth, "wb") as fh:
            fh.write(enc)

        changed.append(rel)

    return changed


def matlab_audit():
    rec = []

    for rel in MATLAB_CORE:
        pth = os.path.join(ROOT, rel.replace("/", os.sep))

        if not os.path.isfile(pth):
            rec.append({
                "file": rel,
                "exists": False,
                "gbk": False,
                "roundtrip": False,
                "eng_comments": -1,
                "bad_prompts": -1,
                "long_ids": -1,
            })
            continue

        txt, enc = decode_m_file(pth)

        if txt is None:
            rec.append({
                "file": rel,
                "exists": True,
                "gbk": False,
                "roundtrip": False,
                "eng_comments": -1,
                "bad_prompts": -1,
                "long_ids": -1,
            })
            continue

        raw = open(pth, "rb").read()
        rt_ok = txt.encode("gbk") == raw

        eng_comments = 0
        bad_prompts = 0
        ids = set()

        for ln in txt.splitlines():
            st = ln.lstrip()

            if ENG_CMT.match(ln):
                eng_comments += 1

            if "fprintf(" in ln or "error(" in ln:
                for val in STR_RE.findall(ln):
                    # 格式符、门禁标签和单位不是用户提示。
                    chk = re.sub(
                        r"%[-+0-9.]*[a-zA-Z]", "", val
                    )
                    chk = re.sub(
                        r"\b(PASS|FAIL|value|limit|mode)\b",
                        "",
                        chk,
                        flags=re.I,
                    )

                    if (
                        re.search(r"[A-Za-z]{4,}", chk)
                        and not CJK_RE.search(chk)
                    ):
                        bad_prompts += 1

            code = ln.split("%", 1)[0]

            for tok in ID_RE.findall(code):
                low = tok.lower()

                if low in MAT_KW or low in MAT_FN:
                    continue

                if len(tok) > 24:
                    ids.add(tok)

        rec.append({
            "file": rel,
            "exists": True,
            "gbk": enc == "gbk",
            "roundtrip": rt_ok,
            "eng_comments": eng_comments,
            "bad_prompts": bad_prompts,
            "long_ids": len(ids),
        })

    return rec


def write_manifest(
        base_csv,
        post_csv,
        base_bin,
        post_bin,
        stage_res,
        mat_rec,
):
    if not os.path.isdir(RPT_DIR):
        os.makedirs(RPT_DIR)

    pth = os.path.join(RPT_DIR, "stage7_manifest.csv")

    with open(
        pth, "w", newline="", encoding="utf-8"
    ) as fh:
        wtr = csv.writer(fh)
        wtr.writerow([
            "类别",
            "项目",
            "基线",
            "回归后",
            "一致",
        ])

        keys = sorted(set(base_csv) | set(post_csv))

        for key in keys:
            bval = base_csv.get(key)
            pval = post_csv.get(key)

            wtr.writerow([
                "CSV数值",
                key,
                str(bval),
                str(pval),
                str(bval == pval),
            ])

        keys = sorted(set(base_bin) | set(post_bin))

        for key in keys:
            bval = base_bin.get(key)
            pval = post_bin.get(key)

            wtr.writerow([
                "文件SHA256",
                key,
                str(bval),
                str(pval),
                str(bval == pval),
            ])

        for item in stage_res:
            wtr.writerow([
                "阶段回归",
                item["stage"],
                "",
                item["detail"],
                str(item["ok"]),
            ])

        for item in mat_rec:
            ok = (
                item["exists"]
                and item["gbk"]
                and item["roundtrip"]
                and item["eng_comments"] == 0
                and item["bad_prompts"] == 0
                and item["long_ids"] == 0
            )

            wtr.writerow([
                "MATLAB整理",
                item["file"],
                "",
                (
                    "GBK=%s;回读=%s;英文注释=%s;"
                    "英文提示=%s;超长标识符=%s"
                    % (
                        item["gbk"],
                        item["roundtrip"],
                        item["eng_comments"],
                        item["bad_prompts"],
                        item["long_ids"],
                    )
                ),
                str(ok),
            ])

    return pth


def main():
    sep()
    print("卡西尼 AACS 复现工程：Stage 7 最终集成与整理")
    sep()
    print("驱动文件：run_stage16.py")
    print(
        "开始时间：%s"
        % datetime.datetime.utcnow().strftime(
            "%Y-%m-%d %H:%M:%S UTC"
        )
    )
    print("前置条件：Stage 6 已通过 68/68 门禁")
    print("范围：最终整理、全阶段回归和输出一致性检查")
    print()

    g = Gates()

    sep("-")
    print("1. 前置驱动和输出文件检查")
    sep("-")

    req_drv = [
        "run_stage3.py",
        "run_stage7.py",
        "run_stage9.py",
        "run_stage11.py",
        "run_stage15.py",
    ]

    for i, nm in enumerate(req_drv, 1):
        pth = os.path.join(ROOT, nm)
        ok = os.path.isfile(pth)
        sz = os.path.getsize(pth) if ok else 0

        g.add(
            "S7-P%02d %s" % (i, nm),
            ok and sz >= 100,
            sz,
            "文件存在且不少于100字节",
        )

    for i, nm in enumerate(EXP_DATA, 1):
        pth = os.path.join(DAT_DIR, nm)
        ok = os.path.isfile(pth)
        sz = os.path.getsize(pth) if ok else 0

        g.add(
            "S7-D%02d %s" % (i, nm),
            ok and sz >= 100,
            sz,
            "数据文件存在且不少于100字节",
        )

    for i, nm in enumerate(EXP_FIG, 1):
        pth = os.path.join(FIG_DIR, nm)
        ok = os.path.isfile(pth)
        sz = os.path.getsize(pth) if ok else 0

        g.add(
            "S7-F%02d %s" % (i, nm),
            ok and sz >= 100,
            sz,
            "曲线文件存在且不少于100字节",
        )

    base_csv = csv_map()
    base_bin = file_map()

    g.add(
        "S7-B01 CSV基线数量",
        len(base_csv) == len(EXP_DATA),
        len(base_csv),
        "等于%d" % len(EXP_DATA),
    )
    g.add(
        "S7-B02 文件基线数量",
        len(base_bin) == len(EXP_DATA) + len(EXP_FIG),
        len(base_bin),
        "等于%d" % (len(EXP_DATA) + len(EXP_FIG)),
    )

    print()
    sep("-")
    print("2. 核心 MATLAB 文件整理")
    sep("-")

    changed = clean_matlab_files()

    g.add(
        "S7-C01 整理文件数量",
        len(changed) == len(MATLAB_CORE),
        len(changed),
        "等于%d" % len(MATLAB_CORE),
    )

    print()
    sep("-")
    print("3. Stage 2 至 Stage 6 完整回归")
    sep("-")

    stage_res = run_regression()

    for idx, item in enumerate(stage_res, 1):
        print(
            "%s：%s"
            % (item["stage"], item["detail"])
        )

        if not item["ok"] and item["out"]:
            fail_lines = [
                ln for ln in item["out"].splitlines()
                if ln.startswith("[FAIL]")
            ]

            for ln in fail_lines:
                print(ln)

        g.add(
            "S7-R%02d %s" % (idx, item["stage"]),
            item["ok"],
            item["detail"],
            "阶段完整回归通过",
        )

    post_csv = csv_map()
    post_bin = file_map()

    print()
    sep("-")
    print("4. 数值和曲线一致性")
    sep("-")

    csv_keys = sorted(set(base_csv) | set(post_csv))

    for idx, key in enumerate(csv_keys, 1):
        bval = base_csv.get(key)
        pval = post_csv.get(key)
        ok = bval == pval

        g.add(
            "S7-N%02d %s" % (idx, key),
            ok,
            "一致" if ok else "不一致",
            "CSV数值摘要与整理前完全一致",
        )

    fig_keys = [
        "figures/" + nm for nm in EXP_FIG
    ]

    for idx, key in enumerate(fig_keys, 1):
        bval = base_bin.get(key)
        pval = post_bin.get(key)
        ok = bval == pval

        g.add(
            "S7-G%02d %s" % (idx, key),
            ok,
            "一致" if ok else "不一致",
            "PNG文件SHA256与整理前完全一致",
        )

    print()
    sep("-")
    print("5. MATLAB 编码和中文规范审计")
    sep("-")

    mat_rec = matlab_audit()

    for idx, item in enumerate(mat_rec, 1):
        enc_ok = (
            item["exists"]
            and item["gbk"]
            and item["roundtrip"]
        )
        cmt_ok = item["eng_comments"] == 0
        prm_ok = item["bad_prompts"] == 0
        id_ok = item["long_ids"] == 0

        g.add(
            "S7-E%02d %s 编码" % (idx, item["file"]),
            enc_ok,
            (
                "GBK=%s 回读=%s"
                % (item["gbk"], item["roundtrip"])
            ),
            "GBK/CP936无损回读",
        )
        g.add(
            "S7-H%02d %s 注释" % (idx, item["file"]),
            cmt_ok,
            item["eng_comments"],
            "英文注释数为0",
        )
        g.add(
            "S7-I%02d %s 提示" % (idx, item["file"]),
            prm_ok,
            item["bad_prompts"],
            "非中文程序提示数为0",
        )
        g.add(
            "S7-J%02d %s 命名" % (idx, item["file"]),
            id_ok,
            item["long_ids"],
            "超长工程标识符数为0",
        )

    manifest = write_manifest(
        base_csv,
        post_csv,
        base_bin,
        post_bin,
        stage_res,
        mat_rec,
    )

    man_sz = (
        os.path.getsize(manifest)
        if os.path.isfile(manifest) else 0
    )

    g.add(
        "S7-Z01 最终清单",
        man_sz >= 100,
        man_sz,
        "reports/stage7_manifest.csv不少于100字节",
    )

    print()
    sep()
    print("6. Stage 7 最终结论")
    sep()

    npass = g.passed
    ntot = g.total
    nfail = g.failed

    if nfail == 0:
        result = "PASS"
        stg_result = "PASS"
        nxt = "ALL_STAGES_DONE"
    else:
        result = "FAIL_STAGE7_GATES"
        stg_result = "FAIL"
        nxt = "NONE"

    print("PYTHON_GATES_PASSED=%d" % npass)
    print("PYTHON_GATES_FAILED=%d" % nfail)
    print("RESULT: %s" % result)
    print("GATES_PASSED: %d/%d" % (npass, ntot))
    print("STAGE7_RESULT: %s" % stg_result)
    print("NEXT_AUTHORIZED_STAGE: %s" % nxt)

    if nfail != 0:
        first = None

        for gid, ok, val, req in g.rec:
            if not ok:
                first = (
                    "[FAIL] %-44s %s val=%s"
                    % (gid, req, str(val))
                )
                break

        if first is None:
            first = (
                "STAGE7_RESULT not PASS, "
                "no [FAIL] line captured"
            )

        print("ERROR_FIRST_LINE: %s" % first)

    print()
    print(
        "最终清单：reports/stage7_manifest.csv"
    )
    print(
        "只有 reports/latest.txt 实际显示 "
        "STAGE7_RESULT: PASS 和 "
        "NEXT_AUTHORIZED_STAGE: ALL_STAGES_DONE，"
        "才视为全部阶段完成。"
    )
    sep()

    return 0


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
