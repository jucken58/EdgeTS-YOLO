"""Script 1: Aggregate TT100K (updated S5 + Hedges' g), CCTSDB 2021 (pos/neg/combined across 40 runs),
and INT8 per-calibrator summaries into ./experiments/10_major_revision_20261202/analysis/."""
import glob
import json
import os
import re
import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.abspath(os.environ.get("EDGETS_WORKSPACE", "."))
EXP = f"{ROOT}/experiments"
REV = f"{EXP}/10_major_revision_20261202/revision_20261202"
OUT = f"{EXP}/10_major_revision_20261202/analysis"
os.makedirs(OUT, exist_ok=True)

M = ["AP", "AP50", "AP75", "AP_S", "AP_M", "AP_L"]

# ---------------------------------------------------------------------------
# 1. TT100K aggregation (existing 4 sources + revision_20261202/tt100k_eval)
# ---------------------------------------------------------------------------
SRC = [
    (f"{EXP}/03_evaluation/{{sp}}", "main 2026-10-08..11"),
    (f"{EXP}/09_review_response/R6_latency_matched_20261014/{{sp}}", "batch 7 (2026-10-14)"),
    (f"{EXP}/09_review_response/R7_posthoc_edgets896/R7_final_eval_20261017/out/{{sp}}", "batch 8 (2026-10-15..17)"),
    (f"{EXP}/09_review_response/R8_expert1017/eval_batch9/out/{{sp}}", "batch 9 (2026-10-17)"),
]

CFG = [
    (r"_yolov5nu_s\d$", "YOLOv5nu", 640, 300, None, False),
    (r"_yolov8n_s\d$", "YOLOv8n", 640, 300, None, False),
    (r"_yolov10n_s\d$", "YOLOv10n", 640, 300, None, False),
    (r"_yolov12n_s\d$", "YOLOv12n", 640, 300, None, False),
    (r"_yolo26n_s\d$", "YOLO26n", 640, 300, None, False),
    (r"_rtdetr-l_s\d$", "RT-DETR-L", 640, 72, None, False),
    (r"_yolo11n_s\d$", "YOLO11n (A0)", 640, 300, "A0", False),
    (r"_yolo11n-p2_s\d$", "+ P2 (P2-P5) (A1)", 640, 300, None, False),
    (r"_yolo11n-p2p4_s\d$", "+ P2 (P2-P4) (A2)", 640, 300, "A2", False),
    (r"_yolo11n-ca_s\d$", "+ CA (A3)", 640, 300, None, False),
    (r"_yolo11n-cares_s\d$", "+ residual CA (A3b)", 640, 300, None, False),
    (r"_yolo11n-nwd0\.5_s\d$", "+ NWD-CIoU a=0.5 (A4)", 640, 300, None, False),
    (r"_yolo11n-p2p4-cares_s\d$", "P2-P4 + residual CA (A5)", 640, 300, None, False),
    (r"_yolo11n-p2p4-nwd0\.5_s\d$", "EdgeTS-YOLO (P2-P4 + NWD-CIoU, A6)", 640, 300, "A6", False),
    (r"_yolo11n-p2p4_a(\d\.\d\d)_e150_s\d$", "P2-P4, alpha sweep (150 epochs)", 640, 150, None, False),
    (r"_yolo11n-896_s\d$", "YOLO11n @896 (latency-matched)", 896, 300, "Y896", True),
    (r"_yolo11s_s\d$", "YOLO11s", 640, 300, "Y11s", True),
    (r"_edgets-896(-r2)?_s\d$", "EdgeTS-YOLO @896 (C=14.26)", 896, 300, "E896", True),
    (r"_yolo11n-1024_s\d$", "YOLO11n @1024", 1024, 300, "Y1024", True),
    (r"_yolo11n-1280_s\d$", "YOLO11n @1280", 1280, 300, "Y1280", True),
    (r"^20261202_p2p4-896_s\d$", "P2-P4 @896 (CIoU only)", 896, 300, "P2P4_896", True),
    (r"^20261202_edgets-896-c19\.96_s\d$", "EdgeTS-YOLO @896 (C=19.96)", 896, 300, "E896_C19", True),
]


def match_cfg(run_id):
    for rx, name, inp, ep, key, ph in CFG:
        m = re.search(rx, run_id)
        if m:
            if "alpha" in name:
                name = f"P2-P4, alpha = {float(m.group(1)):.2f} (150 epochs)"
            return name, inp, ep, key, ph
    return None


tt_rows = {}
for pat, batch in SRC:
    for sp in ["val", "test"]:
        for fp in glob.glob(pat.format(sp=sp) + "/*.json"):
            r = re.sub(r"_coco_(val|test)\.json$", "", os.path.basename(fp))
            c = match_cfg(r)
            if c is None:
                continue
            d = json.load(open(fp))
            e = tt_rows.setdefault(r, {
                "run_id": r, "configuration": c[0], "input_px": c[1], "epochs": c[2],
                "group": c[3] or "", "post_hoc": c[4], "seed": int(r[-1]), "evaluation_batch": batch
            })
            for k in M:
                e[f"{sp}_{k}"] = d[k]

for fp in sorted(glob.glob(f"{REV}/tt100k_eval/*_coco_*.json")):
    bn = os.path.basename(fp)
    m = re.match(r"(.+)_coco_(val|test)\.json$", bn)
    if not m:
        continue
    r, sp = m.group(1), m.group(2)
    c = match_cfg(r)
    if c is None:
        continue
    d = json.load(open(fp))
    e = tt_rows.setdefault(r, {
        "run_id": r, "configuration": c[0], "input_px": c[1], "epochs": c[2],
        "group": c[3] or "", "post_hoc": c[4], "seed": int(r[-1]), "evaluation_batch": "major_rev 2026-12-02"
    })
    for k in M:
        e[f"{sp}_{k}"] = d[k]

pr = pd.DataFrame(tt_rows.values()).sort_values(["post_hoc", "configuration", "seed"]).reset_index(drop=True)
pr = pr[["run_id", "configuration", "input_px", "epochs", "seed", "post_hoc", "group", "evaluation_batch"] +
        [f"{s}_{k}" for s in ["val", "test"] for k in M]]
pr.to_csv(f"{OUT}/tt100k_per_run_all.csv", index=False)

# Group summary
grp_rows = []
for (cfg_name, grp, inp, ph), g in pr.groupby(["configuration", "group", "input_px", "post_hoc"], sort=False):
    row = {"configuration": cfg_name, "group": grp, "input_px": inp, "post_hoc": ph, "n": len(g)}
    for sp in ["val", "test"]:
        for k in M:
            vals = g[f"{sp}_{k}"].dropna().values
            row[f"{sp}_{k}_mean"] = round(float(np.mean(vals)), 2) if len(vals) else np.nan
            row[f"{sp}_{k}_sd"] = round(float(np.std(vals, ddof=1)), 2) if len(vals) > 1 else np.nan
    grp_rows.append(row)
pd.DataFrame(grp_rows).to_csv(f"{OUT}/tt100k_group_summary.csv", index=False)


def holm(ps):
    o = np.argsort(ps)
    m = len(ps)
    adj = np.empty(m)
    run = 0.0
    for i, j in enumerate(o):
        run = max(run, (m - i) * ps[j])
        adj[j] = min(1.0, run)
    return adj


def hedges_g(x, y):
    nx, ny = len(x), len(y)
    vx, vy = np.var(x, ddof=1), np.var(y, ddof=1)
    sp = np.sqrt(((nx - 1) * vx + (ny - 1) * vy) / (nx + ny - 2))
    if sp == 0:
        return np.nan
    d = (np.mean(x) - np.mean(y)) / sp
    j = 1.0 - 3.0 / (4.0 * (nx + ny - 2) - 1.0)
    return float(d * j)


COMP = [
    ("A6", "A0", "EdgeTS-YOLO vs YOLO11n (640)", "main"),
    ("A2", "A0", "P2-P4 vs YOLO11n (640)", "ablation"),
    ("A6", "A2", "NWD-CIoU on top of P2-P4 (640)", "ablation"),
    ("Y896", "A6", "YOLO11n@896 vs EdgeTS-YOLO@640 (latency-matched)", "post hoc"),
    ("E896", "Y896", "EdgeTS-YOLO (C=14.26) vs YOLO11n at 896 (same input)", "post hoc, planned"),
    ("Y1280", "E896", "YOLO11n@1280 vs EdgeTS-YOLO@896 (C=14.26)", "post hoc, planned"),
    ("Y1024", "E896", "YOLO11n@1024 vs EdgeTS-YOLO@896 (C=14.26)", "post hoc"),
    ("P2P4_896", "Y896", "P2-P4 (CIoU) vs YOLO11n at 896 (R2-1)", "revision R2-1"),
    ("E896", "P2P4_896", "NWD-CIoU (C=14.26) on top of P2-P4 at 896 (R2-1)", "revision R2-1"),
    ("E896_C19", "E896", "EdgeTS-YOLO@896 C=19.96 vs C=14.26 (R2-1)", "revision R2-1"),
    ("E896_C19", "P2P4_896", "NWD-CIoU (C=19.96) on top of P2-P4 at 896 (R2-1)", "revision R2-1"),
    ("E896_C19", "Y896", "EdgeTS-YOLO@896 (C=19.96) vs YOLO11n@896 (R2-1)", "revision R2-1"),
]

st_rows = []
for a, b, label, kind in COMP:
    A = pr[pr.group == a].set_index("seed")
    B = pr[pr.group == b].set_index("seed")
    assert len(A) >= 2 and len(B) >= 2, f"Missing group data for {a} or {b}"
    sec = []
    for k in M:
        x, y = A[f"test_{k}"].values, B[f"test_{k}"].values
        d = x.mean() - y.mean()
        v1, v2 = x.var(ddof=1) / len(x), y.var(ddof=1) / len(y)
        se = np.sqrt(v1 + v2)
        df = (v1 + v2) ** 2 / (v1 ** 2 / (len(x) - 1) + v2 ** 2 / (len(y) - 1))
        t_crit = stats.t.ppf(0.975, df)
        common = sorted(set(A.index) & set(B.index))
        pd_ = (A.loc[common, f"test_{k}"] - B.loc[common, f"test_{k}"]).round(2)
        p_w = stats.ttest_ind(x, y, equal_var=False).pvalue
        p_mw = stats.mannwhitneyu(x, y).pvalue
        p_rel = stats.ttest_rel(A.loc[common, f"test_{k}"], B.loc[common, f"test_{k}"]).pvalue if len(common) >= 2 else np.nan
        g_val = hedges_g(x, y)
        st_rows.append({
            "comparison": f"{a} - {b}",
            "description": label,
            "type": kind,
            "metric": f"test {k}",
            "n_a": len(x),
            "n_b": len(y),
            "mean_a": round(float(x.mean()), 2),
            "sd_a": round(float(x.std(ddof=1)), 2),
            "mean_b": round(float(y.mean()), 2),
            "sd_b": round(float(y.std(ddof=1)), 2),
            "diff": round(float(d), 2),
            "ci95_lo": round(float(d - t_crit * se), 2),
            "ci95_hi": round(float(d + t_crit * se), 2),
            "hedges_g": round(g_val, 2),
            "p_welch": float(f"{p_w:.3g}"),
            "p_mannwhitney": float(f"{p_mw:.3g}"),
            "seed_matched_diffs": ";".join(f"s{s}:{v:+.2f}" for s, v in pd_.items()),
            "p_paired_sensitivity": float(f"{p_rel:.3g}") if not np.isnan(p_rel) else np.nan,
            "p_holm_secondary": np.nan,
            "p_holm_posthoc_ap": np.nan,
        })
        if k != "AP":
            sec.append(len(st_rows) - 1)
    adj = holm(np.array([st_rows[i]["p_welch"] for i in sec]))
    for i, v in zip(sec, adj):
        st_rows[i]["p_holm_secondary"] = float(f"{v:.3g}")

# Holm-Bonferroni adjustment across the 9 post-hoc / revision high-resolution test AP comparisons
ph_idx = [i for i, r in enumerate(st_rows) if r["metric"] == "test AP" and r["type"] not in ("main", "ablation")]
ph_adj = holm(np.array([st_rows[i]["p_welch"] for i in ph_idx]))
for i, v in zip(ph_idx, ph_adj):
    st_rows[i]["p_holm_posthoc_ap"] = float(f"{v:.3g}")

S = pd.DataFrame(st_rows)
S.to_csv(f"{OUT}/tt100k_statistics_with_hedges_g.csv", index=False)

# ---------------------------------------------------------------------------
# 2. CCTSDB 2021 (40 runs: 8 groups x 5 seeds, pos 1500 + neg 500 + comb 2000)
# ---------------------------------------------------------------------------
CCTSDB_GROUPS = [
    ("A0", "YOLO11n @640", 640),
    ("A6", "EdgeTS-YOLO @640", 640),
    ("Y896", "YOLO11n @896", 896),
    ("P2P4_896", "P2-P4 @896 (CIoU)", 896),
    ("E896", "EdgeTS-YOLO @896 (C=14.26)", 896),
    ("E896_C19", "EdgeTS-YOLO @896 (C=19.96)", 896),
    ("Y1024", "YOLO11n @1024", 1024),
    ("Y1280", "YOLO11n @1280", 1280),
]

pos_map = {}
for fp in sorted(glob.glob(f"{EXP}/03_evaluation/cctsdb/*_cctsdb_coco.json")):
    r = re.sub(r"_cctsdb_coco\.json$", "", os.path.basename(fp))
    pos_map[r] = json.load(open(fp))
for fp in sorted(glob.glob(f"{REV}/cctsdb/*/cctsdb_coco.json")):
    r = os.path.basename(os.path.dirname(fp))
    pos_map[r] = json.load(open(fp))

neg_map = {}
for fp in sorted(glob.glob(f"{REV}/cctsdb_neg/*/cctsdb_neg_summary.json")):
    r = os.path.basename(os.path.dirname(fp))
    neg_map[r] = json.load(open(fp))

assert len(pos_map) == 40 and len(neg_map) == 40, f"Expected 40 pos & 40 neg, got {len(pos_map)}, {len(neg_map)}"

cc_rows = []
for r in sorted(neg_map.keys()):
    c = match_cfg(r)
    assert c is not None, f"Unmatched CCTSDB run_id: {r}"
    cfg_name, inp, _, grp, ph = c
    pdat = pos_map[r]["results"]
    ndat = neg_map[r]
    nres = ndat["results"]
    ns = ndat["neg_stats"]
    row = {
        "run_id": r, "configuration": cfg_name, "group": grp, "input_px": inp,
        "seed": int(r[-1]), "post_hoc": ph,
    }
    # Positive 1500
    for mode in ["renms", "raw"]:
        for sub in ["all", "sunny", "cloud", "night", "rain", "snow", "foggy"]:
            d = pdat[f"{mode}/{sub}"]
            if sub == "all":
                for k in M:
                    row[f"pos1500_{mode}_{k}"] = d[k]
            else:
                row[f"pos1500_{mode}_{sub}_AP"] = d["AP"]
                row[f"pos1500_{mode}_{sub}_AP50"] = d["AP50"]
        # Combined 2000
        dc = nres[f"{mode}/all_with_neg"]
        for k in M:
            row[f"comb2000_{mode}_{k}"] = dc[k]
        # Neg 500
        for ct in ["conf_0.10", "conf_0.25", "conf_0.50"]:
            st = ns[mode][ct]
            ck = ct.replace("_", "").replace(".", "")
            row[f"neg500_{mode}_{ck}_total_fp"] = st["total_fp"]
            row[f"neg500_{mode}_{ck}_fppi"] = st["fppi"]
            row[f"neg500_{mode}_{ck}_n_neg_with_fp"] = st["n_neg_with_fp"]
            row[f"neg500_{mode}_{ck}_pct_neg_with_fp"] = st["pct_neg_with_fp"]
            if ct == "conf_0.25" and "by_superclass" in st:
                for sc_k, sc_v in st["by_superclass"].items():
                    row[f"neg500_{mode}_conf025_fp_{sc_k}"] = sc_v
    cc_rows.append(row)

CC = pd.DataFrame(cc_rows)
order_map = {g: i for i, (g, _, _) in enumerate(CCTSDB_GROUPS)}
CC["_ord"] = CC["group"].map(order_map)
CC = CC.sort_values(["_ord", "seed"]).drop(columns=["_ord"]).reset_index(drop=True)
CC.to_csv(f"{OUT}/cctsdb_per_run_40.csv", index=False)

num_cols = [c for c in CC.columns if c not in ("run_id", "configuration", "group", "input_px", "seed", "post_hoc")]
cc_grp = []
for grp, label, inp in CCTSDB_GROUPS:
    g = CC[CC["group"] == grp]
    row = {"group": grp, "configuration": label, "input_px": inp, "n": len(g)}
    for col in num_cols:
        vals = g[col].values
        row[f"{col}_mean"] = round(float(np.mean(vals)), 3)
        row[f"{col}_sd"] = round(float(np.std(vals, ddof=1)), 3)
    cc_grp.append(row)
CCG = pd.DataFrame(cc_grp)
CCG.to_csv(f"{OUT}/cctsdb_group_summary.csv", index=False)

# Pairwise CCTSDB comparisons
CC_COMPS = [
    ("A6", "A0"), ("Y896", "A0"), ("Y896", "A6"), ("P2P4_896", "Y896"),
    ("E896", "P2P4_896"), ("E896", "Y896"), ("E896_C19", "Y896"),
    ("Y1024", "E896"), ("Y1280", "E896"), ("Y1280", "A0"),
]
cc_cmp_rows = []
for a, b in CC_COMPS:
    A = CC[CC.group == a]
    B = CC[CC.group == b]
    for col in [
        "pos1500_renms_AP", "pos1500_renms_AP50", "pos1500_renms_AP_S",
        "comb2000_renms_AP", "comb2000_renms_AP50", "comb2000_renms_AP_S",
        "neg500_renms_conf025_fppi", "neg500_renms_conf025_pct_neg_with_fp",
        "pos1500_raw_AP", "comb2000_raw_AP",
    ]:
        x, y = A[col].values, B[col].values
        d = x.mean() - y.mean()
        v1, v2 = x.var(ddof=1) / len(x), y.var(ddof=1) / len(y)
        se = np.sqrt(v1 + v2)
        df = (v1 + v2) ** 2 / (v1 ** 2 / (len(x) - 1) + v2 ** 2 / (len(y) - 1)) if (v1 + v2) > 0 else 8.0
        tc = stats.t.ppf(0.975, df)
        pw = stats.ttest_ind(x, y, equal_var=False).pvalue if (v1 + v2) > 0 else 1.0
        cc_cmp_rows.append({
            "comparison": f"{a} - {b}", "metric": col,
            "mean_a": round(float(x.mean()), 3), "sd_a": round(float(x.std(ddof=1)), 3),
            "mean_b": round(float(y.mean()), 3), "sd_b": round(float(y.std(ddof=1)), 3),
            "diff": round(float(d), 3),
            "ci95_lo": round(float(d - tc * se), 3), "ci95_hi": round(float(d + tc * se), 3),
            "hedges_g": round(hedges_g(x, y), 2) if (v1 + v2) > 0 else np.nan,
            "p_welch": float(f"{pw:.3g}"),
        })
pd.DataFrame(cc_cmp_rows).to_csv(f"{OUT}/cctsdb_comparisons.csv", index=False)

# ---------------------------------------------------------------------------
# 3. INT8 per-calibrator summary (R1-M5)
# ---------------------------------------------------------------------------
t8 = pd.read_csv(f"{EXP}/06_paper_tables/table8_precision.csv")
t8_clean = t8[~t8["precision"].astype(str).str.contains("reference", na=False)].copy()
# Add 896 quantization rows from R7 nx_q896
q896_dir = f"{EXP}/09_review_response/R7_posthoc_edgets896/nx_q896/q896_yolo11n-896_s0"
q896_rows = []
for p_key, p_label, calib in [("fp16", "fp16", ""), ("int8full_ent", "int8full", "Entropy2"), ("int8mixed", "int8mixed", "Entropy2")]:
    val_j = json.load(open(f"{q896_dir}/coco_{p_key}_val.json"))
    tst_j = json.load(open(f"{q896_dir}/coco_{p_key}_test.json"))
    lats, qpss, pws = [], [], []
    for k in (1, 2, 3):
        rt = open(f"{q896_dir}/run_{p_key}_{k}.log").read()
        tt = open(f"{q896_dir}/tegrastats_{p_key}_run{k}.log").read()
        lats.append(float(re.search(r"Latency:.*?mean = ([\d.]+) ms", rt).group(1)))
        qpss.append(float(re.search(r"Throughput: ([\d.]+) qps", rt).group(1)))
        vs = [int(m) for m in re.findall(r"VDD_IN (\d+)mW", tt)]
        pws.append(np.mean(vs) / 1000.0)
    lat_m = float(np.mean(lats))
    qps_m = float(np.mean(qpss))
    pw_m = float(np.mean(pws))
    q896_rows.append({
        "model": "YOLO11n@896",
        "precision": p_label,
        "calib": calib,
        "engine_MB": np.nan,
        "lat_ms": round(lat_m, 3),
        "p99_ms": np.nan,
        "fps": round(qps_m, 1),
        "vdd_in_W": round(pw_m, 2),
        "energy_mJ": round(pw_m / qps_m * 1000.0, 1),
        "session": "2026-10-16 q896",
        "val_AP": val_j["AP"], "val_AP50": val_j["AP50"], "val_AP75": val_j["AP75"],
        "val_AP_S": val_j["AP_S"], "val_AP_M": val_j["AP_M"], "val_AP_L": val_j["AP_L"],
        "test_AP": tst_j["AP"], "test_AP50": tst_j["AP50"], "test_AP75": tst_j["AP75"],
        "test_AP_S": tst_j["AP_S"], "test_AP_M": tst_j["AP_M"], "test_AP_L": tst_j["AP_L"],
    })
int8_df = pd.concat([t8_clean, pd.DataFrame(q896_rows)], ignore_index=True)

# Unify energy_mJ with VDD_IN_power / throughput (and add energy_steady_mJ) from S2 power alignment
pa_df = pd.read_csv(f"{OUT}/nx_power_alignment_summary.csv")
pa_map = {(r["session"], r["config"], r["precision"]): (float(r["e_full_mJ"]), float(r["e_timed_win_mJ"]))
          for _, r in pa_df.iterrows()}

t8_to_pa = {
    ("final", "fp32", ""): ("table8_precision", "EdgeTS-YOLO", "fp32"),
    ("final", "fp16", ""): ("table8_precision", "EdgeTS-YOLO", "fp16"),
    ("final", "int8full", "MinMax"): ("table8_precision", "EdgeTS-YOLO", "int8full"),
    ("final", "int8ul", "MinMax"): ("table8_precision", "EdgeTS-YOLO", "int8ul"),
    ("final", "int8full", "Entropy2"): ("table8_precision", "EdgeTS-YOLO", "int8full_ent"),
    ("final", "int8mixed", "Entropy2"): ("table8_precision", "EdgeTS-YOLO", "int8mixed"),
    ("YOLO11n", "fp32", ""): ("table8_precision", "yolo11n", "fp32"),
    ("YOLO11n", "fp16", ""): ("table8_precision", "yolo11n", "fp16"),
    ("YOLO11n", "int8full", ""): ("table8_precision", "yolo11n", "int8full"),
    ("YOLO11n", "int8ul", ""): ("table8_precision", "yolo11n", "int8ul"),
    ("YOLO11n@896", "fp16", ""): ("q896", "yolo11n@896", "fp16"),
    ("YOLO11n@896", "int8full", "Entropy2"): ("q896", "yolo11n@896", "int8full_ent"),
    ("YOLO11n@896", "int8mixed", "Entropy2"): ("q896", "yolo11n@896", "int8mixed"),
}

int8_df["energy_steady_mJ"] = np.nan
for idx, r in int8_df.iterrows():
    calib_s = "" if pd.isna(r["calib"]) else str(r["calib"]).strip()
    key = (str(r["model"]).strip(), str(r["precision"]).strip(), calib_s)
    if key in (("YOLO11n", "int8full", ""), ("YOLO11n", "int8ul", "")):
        int8_df.at[idx, "calib"] = "MinMax"
    if key in t8_to_pa:
        ef, es = pa_map[t8_to_pa[key]]
        int8_df.at[idx, "energy_mJ"] = round(ef, 2)
        int8_df.at[idx, "energy_steady_mJ"] = round(es, 2)

# Place energy_steady_mJ right after energy_mJ
cols = list(int8_df.columns)
cols.remove("energy_steady_mJ")
cols.insert(cols.index("energy_mJ") + 1, "energy_steady_mJ")
int8_df = int8_df[cols]
int8_df.to_csv(f"{OUT}/int8_calibrators_summary.csv", index=False)

print("=== TT100K Key Comparisons (test AP) ===")
print(S[S.metric == "test AP"][["comparison", "n_a", "n_b", "mean_a", "mean_b", "diff", "ci95_lo", "ci95_hi", "hedges_g", "p_welch", "p_paired_sensitivity"]].to_string(index=False))
print("\n=== CCTSDB 2021 Summary (renms) ===")
cols_show = ["group", "input_px", "pos1500_renms_AP_mean", "pos1500_renms_AP_sd", "pos1500_renms_AP_S_mean",
             "comb2000_renms_AP_mean", "comb2000_renms_AP_sd", "neg500_renms_conf025_fppi_mean", "neg500_renms_conf025_pct_neg_with_fp_mean"]
print(CCG[cols_show].to_string(index=False))
