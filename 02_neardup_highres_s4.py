"""Script 2: High-resolution near-duplicate sensitivity analysis (R2-2, updated S4 Table).
Evaluates all 9 five-seed configurations (45 runs total) across thresholds: none (3071 imgs),
t=10 (exclude max(pHash,dHash) <= 10), t=12 (exclude max(pHash,dHash) <= 12)."""
import contextlib
import io
import os
import numpy as np
import pandas as pd
from scipy import stats
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

ROOT = os.path.abspath(os.environ.get("EDGETS_WORKSPACE", "."))
EXP = f"{ROOT}/experiments"
O = f"{EXP}/09_review_response"
EV_OLD = f"{EXP}/archive/cloud/eval/test"
EV_20261017 = f"{EXP}/archive/cloud_20261017/eval/test"
EV_NEW = f"{EXP}/10_major_revision_20261202/tt100k_predictions/test"
OUT = f"{EXP}/10_major_revision_20261202/analysis"
os.makedirs(OUT, exist_ok=True)


def pred_path(run_id):
    for base in (EV_OLD, EV_20261017, EV_NEW):
        p = f"{base}/{run_id}/predictions.json"
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"predictions.json not found for {run_id}")


GROUPS = {
    "A0": [f"20261008_yolo11n_s{k}" for k in (0, 1, 2)] + [f"20261011_yolo11n_s{k}" for k in (3, 4)],
    "A2": [f"20261009_yolo11n-p2p4_s{k}" for k in (0, 1)] + ["20261010_yolo11n-p2p4_s2"] + [f"20261014_yolo11n-p2p4_s{k}" for k in (3, 4)],
    "A6": [f"20261010_yolo11n-p2p4-nwd0.5_s{k}" for k in (0, 1, 2)] + [f"20261011_yolo11n-p2p4-nwd0.5_s{k}" for k in (3, 4)],
    "Y896": [f"20261014_yolo11n-896_s{k}" for k in range(5)],
    "P2P4_896": [f"20261202_p2p4-896_s{k}" for k in range(5)],
    "E896": ["20261015_edgets-896-r2_s0"] + [f"20261015_edgets-896_s{k}" for k in range(1, 5)],
    "E896_C19": [f"20261202_edgets-896-c19.96_s{k}" for k in range(5)],
    "Y1024": ["20261015_yolo11n-1024_s0"] + [f"20261017_yolo11n-1024_s{k}" for k in range(1, 5)],
    "Y1280": [f"20261015_yolo11n-1280_s{k}" for k in range(5)],
}

with contextlib.redirect_stdout(io.StringIO()):
    gt = COCO(f"{EXP}/archive/cloud/eval/gt_test.json")

fn2id = {im["file_name"].rsplit("/", 1)[-1].rsplit(".", 1)[0]: im["id"] for im in gt.dataset["images"]}
nd = pd.read_csv(f"{O}/neardup_test_vs_trainval_phash.csv", dtype=str)
nd["m"] = nd[["phash_hamming", "dhash_hamming"]].astype(int).max(axis=1)

all_img_ids = gt.getImgIds()
keep_sets = {}
for t in (None, 10, 12):
    excl = set() if t is None else {fn2id[i] for i in nd[nd.m <= t].test_id}
    keep = [i for i in all_img_ids if i not in excl]
    keep_sets["none" if t is None else str(t)] = (len(excl), keep)
    print(f"threshold={t}: excluded={len(excl)}, kept={len(keep)}", flush=True)

rows = []
total_runs = sum(len(v) for v in GROUPS.values())
done_runs = 0

for grp, rlist in GROUPS.items():
    for r in rlist:
        pp = pred_path(r)
        with contextlib.redirect_stdout(io.StringIO()):
            dt = gt.loadRes(pp)
            ev = COCOeval(gt, dt, "bbox")
            for t_key, (n_excl, keep) in keep_sets.items():
                ev.params.imgIds = keep
                ev.evaluate()
                ev.accumulate()
                ev.summarize()
                rows.append({
                    "threshold": t_key,
                    "n_excluded": n_excl,
                    "n_images": len(keep),
                    "group": grp,
                    "run": r,
                    "seed": int(r[-1]),
                    "AP": 100.0 * ev.stats[0],
                    "AP50": 100.0 * ev.stats[1],
                    "AP75": 100.0 * ev.stats[2],
                    "AP_S": 100.0 * ev.stats[3],
                    "AP_M": 100.0 * ev.stats[4],
                    "AP_L": 100.0 * ev.stats[5],
                })
        done_runs += 1
        if done_runs % 5 == 0 or done_runs == total_runs:
            print(f"Evaluated {done_runs}/{total_runs} runs", flush=True)

D = pd.DataFrame(rows)
D.round(3).to_csv(f"{OUT}/s4_neardup_per_run_all45.csv", index=False)

# Group summary + delta vs none
grp_rows = []
none_means = D[D.threshold == "none"].groupby("group")[["AP", "AP50", "AP_S"]].mean()
for t_key in ["none", "10", "12"]:
    sub = D[D.threshold == t_key]
    for grp in GROUPS.keys():
        g = sub[sub.group == grp]
        row = {
            "threshold": t_key,
            "n_images": int(g.n_images.iloc[0]),
            "n_excluded": int(g.n_excluded.iloc[0]),
            "group": grp,
            "n": len(g),
        }
        for m in ["AP", "AP50", "AP75", "AP_S", "AP_M", "AP_L"]:
            row[f"{m}_mean"] = round(float(g[m].mean()), 2)
            row[f"{m}_sd"] = round(float(g[m].std(ddof=1)), 2)
        for m in ["AP", "AP50", "AP_S"]:
            row[f"delta_{m}_vs_none"] = round(float(g[m].mean() - none_means.loc[grp, m]), 2)
        grp_rows.append(row)

G = pd.DataFrame(grp_rows)
G.to_csv(f"{OUT}/s4_neardup_group_summary.csv", index=False)

# Pairwise comparisons across thresholds
COMPS = [
    ("A6", "A0"), ("Y896", "A6"), ("E896", "Y896"), ("Y1024", "E896"), ("Y1280", "E896"),
    ("P2P4_896", "Y896"), ("E896", "P2P4_896"), ("E896_C19", "Y896"), ("Y1280", "A0"),
]
cmp_rows = []
for t_key in ["none", "10", "12"]:
    sub = D[D.threshold == t_key]
    for a, b in COMPS:
        for m in ["AP", "AP50", "AP_S"]:
            xa = sub[sub.group == a][m].values
            xb = sub[sub.group == b][m].values
            tt = stats.ttest_ind(xa, xb, equal_var=False)
            cmp_rows.append({
                "threshold": t_key,
                "n_images": int(sub.n_images.iloc[0]),
                "comparison": f"{a} - {b}",
                "metric": m,
                "mean_a": round(float(xa.mean()), 2),
                "mean_b": round(float(xb.mean()), 2),
                "diff": round(float(xa.mean() - xb.mean()), 2),
                "p_welch": float(f"{tt.pvalue:.3g}"),
            })
C = pd.DataFrame(cmp_rows)
C.to_csv(f"{OUT}/s4_neardup_comparisons.csv", index=False)

print("\n=== S4 Near-Dup Group Summary (AP) ===")
print(G.pivot(index="group", columns="threshold", values="AP_mean")[["none", "10", "12"]].loc[list(GROUPS.keys())].to_string())
print("\n=== S4 Key Pairwise Diffs (AP) ===")
print(C[C.metric == "AP"].pivot(index="comparison", columns="threshold", values="diff")[["none", "10", "12"]].to_string())
