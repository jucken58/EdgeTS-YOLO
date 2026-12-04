"""Script 4: Jetson Xavier NX memory footprint (R2-3), power-throughput temporal alignment (R2-6),
and per-frame deadline overrun analysis (R2-6)."""
import os
import re
import glob
import json
import zipfile
from datetime import datetime
import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.environ.get("EDGETS_WORKSPACE", "."))
EXP = f"{ROOT}/experiments"
OUT = f"{EXP}/10_major_revision_20261202/analysis"
os.makedirs(OUT, exist_ok=True)

NX = f"{EXP}/archive/nx/edgets/bench_formal_20261011"
REV = f"{EXP}/04_deployment_nx/results/review_20261014"
R7 = f"{EXP}/09_review_response/R7_posthoc_edgets896"
R8 = f"{EXP}/09_review_response/R8_expert1017"

# ---------------------------------------------------------------------------
# 1. Peak Runtime Memory Summary (R2-3)
# ---------------------------------------------------------------------------
def parse_build_log(fp):
    txt = open(fp, errors="ignore").read()
    acts = re.findall(r"Total Activation Memory:\s*(\d+)", txt)
    hpers = re.findall(r"Total Host Persistent Memory:\s*(\d+)", txt)
    dpers = re.findall(r"Total Device Persistent Memory:\s*(\d+)", txt)
    peaks = re.findall(r"Peak memory usage of TRT CPU/GPU memory allocators:\s*CPU\s*(\d+)\s*MiB,\s*GPU\s*(\d+)\s*MiB", txt)
    return {
        "build_tactic_act_MB": round(int(acts[0]) / (1024 ** 2), 2) if len(acts) >= 2 else np.nan,
        "runtime_act_MB": round(int(acts[-1]) / (1024 ** 2), 2) if acts else np.nan,
        "host_persistent_KB": round(int(hpers[-1]) / 1024.0, 1) if hpers else np.nan,
        "device_persistent_KB": round(int(dpers[-1]) / 1024.0, 1) if dpers else np.nan,
        "build_peak_cpu_MiB": int(peaks[-1][0]) if peaks else np.nan,
        "build_peak_gpu_MiB": int(peaks[-1][1]) if peaks else np.nan,
    }


def parse_tegrastats_ram(fp):
    if not os.path.exists(fp):
        return {}
    txt = open(fp, errors="ignore").read()
    rams = [int(m) for m in re.findall(r"RAM (\d+)/\d+MB", txt)]
    if not rams:
        return {}
    return {
        "ram_start_MB": rams[0],
        "ram_peak_MB": max(rams),
        "ram_mean_MB": round(float(np.mean(rams)), 1),
        "ram_delta_MB": max(rams) - rams[0],
    }


# Key build + run logs for main/resolution/precision configs
MEM_SPECS = [
    ("YOLO11n @640 FP16 (prelim)", f"{EXP}/04_deployment_nx/results/lat_prelim_20261009/build_A0_yolo11n_s0.log",
     f"{EXP}/04_deployment_nx/results/lat_prelim_20261009/run_A0_yolo11n_s0.log", None),
    ("P2-P4 @640 FP16 (prelim)", f"{EXP}/04_deployment_nx/results/lat_prelim_20261009/build_A2_yolo11n-p2p4.log",
     f"{EXP}/04_deployment_nx/results/lat_prelim_20261009/run_A2_yolo11n-p2p4.log", None),
    ("EdgeTS-YOLO @640 FP16", f"{REV}/review_20261014/detailed/build_fp16.log",
     f"{REV}/review_20261014/detailed/run_fp16_1.log", f"{REV}/review_20261014/detailed/tegrastats_fp16_run1.log"),
    ("EdgeTS-YOLO @640 INT8-full (Entropy2)", f"{REV}/review_20261014/detailed/build_int8full_ent.log",
     f"{REV}/review_20261014/detailed/run_int8full_ent_1.log", f"{REV}/review_20261014/detailed/tegrastats_int8full_ent_run1.log"),
    ("EdgeTS-YOLO @640 INT8-mixed (Entropy2)", f"{REV}/review_20261014/detailed/build_int8mixed.log",
     f"{REV}/review_20261014/detailed/run_int8mixed_1.log", f"{REV}/review_20261014/detailed/tegrastats_int8mixed_run1.log"),
    ("YOLO11n @704 FP16", f"{REV}/review_20261014/lat/yolo11n_704/build_fp16.log",
     f"{REV}/review_20261014/lat/yolo11n_704/run1.log", f"{REV}/review_20261014/lat/yolo11n_704/tegrastats_run1.log"),
    ("YOLO11n @768 FP16", f"{REV}/review_20261014/lat/yolo11n_768/build_fp16.log",
     f"{REV}/review_20261014/lat/yolo11n_768/run1.log", f"{REV}/review_20261014/lat/yolo11n_768/tegrastats_run1.log"),
    ("YOLO11n @832 FP16", f"{REV}/review_20261014/lat/yolo11n_832/build_fp16.log",
     f"{REV}/review_20261014/lat/yolo11n_832/run1.log", f"{REV}/review_20261014/lat/yolo11n_832/tegrastats_run1.log"),
    ("YOLO11n @896 FP16", f"{REV}/review_20261014/lat/yolo11n_896/build_fp16.log",
     f"{REV}/review_20261014/lat/yolo11n_896/run1.log", f"{REV}/review_20261014/lat/yolo11n_896/tegrastats_run1.log"),
    ("YOLO11n @896 INT8-full (Entropy2)", f"{R7}/nx_q896/q896_yolo11n-896_s0/build_int8full_ent.log",
     f"{R7}/nx_q896/q896_yolo11n-896_s0/run_int8full_ent_1.log", f"{R7}/nx_q896/q896_yolo11n-896_s0/tegrastats_int8full_ent_run1.log"),
    ("YOLO11n @896 INT8-mixed (Entropy2)", f"{R7}/nx_q896/q896_yolo11n-896_s0/build_int8mixed.log",
     f"{R7}/nx_q896/q896_yolo11n-896_s0/run_int8mixed_1.log", f"{R7}/nx_q896/q896_yolo11n-896_s0/tegrastats_int8mixed_run1.log"),
    ("YOLO11s @640 FP16", f"{REV}/r3_yolo11s_20261014/lat/yolo11s_640_r3/build_fp16.log",
     f"{REV}/r3_yolo11s_20261014/lat/yolo11s_640_r3/run1.log", f"{REV}/r3_yolo11s_20261014/lat/yolo11s_640_r3/tegrastats_run1.log"),
    ("EdgeTS-YOLO @896 FP16", f"{R7}/nx_lat_r4/lat_r4/edgets_896/build_fp16.log",
     f"{R7}/nx_lat_r4/lat_r4/edgets_896/run1.log", f"{R7}/nx_lat_r4/lat_r4/edgets_896/tegrastats_run1.log"),
    ("YOLO11n @1024 FP16", f"{R7}/nx_lat_r4/lat_r4/yolo11n_1024/build_fp16.log",
     f"{R7}/nx_lat_r4/lat_r4/yolo11n_1024/run1.log", f"{R7}/nx_lat_r4/lat_r4/yolo11n_1024/tegrastats_run1.log"),
    ("YOLO11n @1152 FP16", f"{R7}/nx_lat_r4/lat_r4/yolo11n_1152/build_fp16.log",
     f"{R7}/nx_lat_r4/lat_r4/yolo11n_1152/run1.log", f"{R7}/nx_lat_r4/lat_r4/yolo11n_1152/tegrastats_run1.log"),
    ("YOLO11n @1280 FP16", f"{R7}/nx_lat_r4/lat_r4/yolo11n_1280/build_fp16.log",
     f"{R7}/nx_lat_r4/lat_r4/yolo11n_1280/run1.log", f"{R7}/nx_lat_r4/lat_r4/yolo11n_1280/tegrastats_run1.log"),
]

mem_rows = []
for name, bf, rf, tf in MEM_SPECS:
    row = {"config": name}
    if bf and os.path.exists(bf):
        row.update(parse_build_log(bf))
    if tf and os.path.exists(tf):
        row.update(parse_tegrastats_ram(tf))
    mem_rows.append(row)

# Also parse formal_20261011/fp16 subdirectories
for rf in sorted(glob.glob(f"{NX}/fp16/*/run1.log")):
    d_sub = os.path.dirname(rf)
    bn = os.path.basename(d_sub)
    bf = f"{d_sub}/build_fp16.log"
    tf = f"{d_sub}/tegrastats_run1.log"
    r = {"config": f"formal_fp16_{bn}"}
    if os.path.exists(bf):
        r.update(parse_build_log(bf))
    if os.path.exists(tf):
        r.update(parse_tegrastats_ram(tf))
    mem_rows.append(r)

# Also parse video e2e tegrastats RAM
for vf in sorted(glob.glob(f"{R8}/nx_e2e/e2e_res_20261017/*_tegrastats.log")) + \
          sorted(glob.glob(f"{NX}/video_e2e/*_tegrastats.log")):
    r = {"config": f"video_e2e_{os.path.basename(vf).replace('_tegrastats.log', '')}"}
    r.update(parse_tegrastats_ram(vf))
    mem_rows.append(r)

MEM_DF = pd.DataFrame(mem_rows)
MEM_DF.to_csv(f"{OUT}/nx_memory_summary.csv", index=False)

# ---------------------------------------------------------------------------
# 2. Power-Throughput Temporal Alignment (R2-6)
# ---------------------------------------------------------------------------
def parse_trt_window(rf):
    txt = open(rf, errors="ignore").read()
    qps = float(re.search(r"Throughput:\s*([\d.]+)\s*qps", txt).group(1))
    lat = float(re.search(r"Latency:.*?mean = ([\d.]+) ms", txt).group(1))
    m_start = re.search(r"\[(\d{2}/\d{2}/\d{4}-\d{2}:\d{2}:\d{2})\] \[I\] Starting inference", txt)
    m_end = re.search(r"\[(\d{2}/\d{2}/\d{4}-\d{2}:\d{2}:\d{2})\] \[I\] === Performance summary ===", txt)
    m_wall = re.search(r"Total Host Walltime:\s*([\d.]+)\s*s", txt)
    t_end = datetime.strptime(m_end.group(1), "%m/%d/%Y-%H:%M:%S") if m_end else None
    t_start_inf = datetime.strptime(m_start.group(1), "%m/%d/%Y-%H:%M:%S") if m_start else None
    wall_s = float(m_wall.group(1)) if m_wall else None
    # Timed window = [t_end - wall_s, t_end] (excluding warmUp + setup)
    t_timed_start = datetime.fromtimestamp(t_end.timestamp() - wall_s) if (t_end and wall_s) else t_start_inf
    return dict(qps=qps, lat=lat, t_start_inf=t_start_inf, t_timed_start=t_timed_start, t_end=t_end, wall_s=wall_s)


def parse_tg_series(tf):
    rows = []
    for line in open(tf, errors="ignore"):
        m_ts = re.match(r"^(\d{2}-\d{2}-\d{4} \d{2}:\d{2}:\d{2})\s+", line)
        m_v = re.search(r"VDD_IN (\d+)mW", line)
        m_g = re.search(r"GR3D_FREQ (\d+)%", line)
        if m_ts and m_v:
            ts = datetime.strptime(m_ts.group(1), "%m-%d-%Y %H:%M:%S")
            rows.append((ts, int(m_v.group(1)) / 1000.0, int(m_g.group(1)) if m_g else 0))
    return rows


def align_power(rf, tf):
    info = parse_trt_window(rf)
    tg = parse_tg_series(tf)
    if not tg:
        return None
    full_v = [v for _, v, _ in tg]
    # Wall-clock timed window (allow +-0.5s since tegrastats prints integer seconds)
    t0 = info["t_timed_start"].timestamp() if info["t_timed_start"] else tg[0][0].timestamp()
    t1 = info["t_end"].timestamp() if info["t_end"] else tg[-1][0].timestamp()
    win_v = [v for ts, v, _ in tg if t0 <= ts.timestamp() <= t1]
    inf_v = [v for ts, v, _ in tg if (info["t_start_inf"].timestamp() if info["t_start_inf"] else t0) <= ts.timestamp() <= t1]
    act_v = [v for ts, v, g in tg if (info["t_start_inf"].timestamp() if info["t_start_inf"] else t0) <= ts.timestamp() <= t1 and g > 0]
    p_full = float(np.mean(full_v))
    p_win = float(np.mean(win_v)) if win_v else p_full
    p_inf = float(np.mean(inf_v)) if inf_v else p_full
    p_act = float(np.mean(act_v)) if act_v else p_win
    qps = info["qps"]
    e_full = p_full / qps * 1000.0
    e_win = p_win / qps * 1000.0
    e_act = p_act / qps * 1000.0
    return {
        "n_tg_full": len(full_v),
        "n_tg_timed_win": len(win_v),
        "n_tg_active_gpu": len(act_v),
        "qps": round(qps, 2),
        "lat_ms": round(info["lat"], 3),
        "p_full_W": round(p_full, 3),
        "p_timed_win_W": round(p_win, 3),
        "p_inf_win_W": round(p_inf, 3),
        "p_active_gpu_W": round(p_act, 3),
        "e_full_mJ": round(e_full, 2),
        "e_timed_win_mJ": round(e_win, 2),
        "e_active_gpu_mJ": round(e_act, 2),
        "pct_diff_win_vs_full": round((p_win - p_full) / p_full * 100.0, 2),
        "pct_diff_act_vs_full": round((p_act - p_full) / p_full * 100.0, 2),
    }


pwr_rows = []

def add_pwr(session, config, precision, power_mode, pairs):
    for rep, (rf, tf) in enumerate(pairs, 1):
        if not (os.path.exists(rf) and os.path.exists(tf)):
            continue
        res = align_power(rf, tf)
        if res:
            res.update({"session": session, "config": config, "precision": precision, "power_mode": power_mode, "rep": rep})
            pwr_rows.append(res)

# Formal FP16
for rf in sorted(glob.glob(f"{NX}/fp16/*/run1.log")):
    d_sub = os.path.dirname(rf)
    cfg = os.path.basename(d_sub)
    add_pwr("formal_fp16", cfg, "fp16", "20W", [(f"{d_sub}/run{k}.log", f"{d_sub}/tegrastats_run{k}.log") for k in (1, 2, 3)])

# Precision (Table 8)
for run, m in [("20261008_yolo11n_s0", "yolo11n"), ("20261010_yolo11n-p2p4-nwd0.5_s0", "EdgeTS-YOLO")]:
    d = f"{NX}/precision/{run}"
    for P in ["fp32", "fp16", "int8full", "int8full_ent", "int8ul", "int8mixed"]:
        ks = [k for k in (1, 2, 3) if os.path.exists(f"{d}/run_{P}_{k}.log") and os.path.exists(f"{d}/tegrastats_{P}_run{k}.log")]
        base = d
        if not ks:
            base = f"{NX}/sensitivity"
            ks = [k for k in (1, 2, 3) if os.path.exists(f"{base}/run_{P}_{k}.log") and os.path.exists(f"{base}/tegrastats_{P}_run{k}.log")]
        if ks:
            add_pwr("table8_precision", m, P, "20W", [(f"{base}/run_{P}_{k}.log", f"{base}/tegrastats_{P}_run{k}.log") for k in ks])

# Power modes (Table 10)
pm = f"{NX}/power_modes"
for M_id, pname in ((4, "10W"), (2, "15W"), (8, "20W")):
    for P in ("fp16", "int8ul"):
        add_pwr("table10_power_modes", "EdgeTS-YOLO@640", P, pname,
                [(f"{pm}/m{M_id}_{P}_run{k}.log", f"{pm}/m{M_id}_{P}_tegrastats_run{k}.log") for k in (1, 2, 3)])

# R4 high-res (Table 11)
for it in ["anchor_A0", "anchor_A6", "anchor_yolo11n_896", "yolo11n_1024", "edgets_896", "yolo11n_1280", "anchor_A6_end"]:
    d = f"{R7}/nx_lat_r4/lat_r4/{it}"
    add_pwr("r4_highres", it, "fp16", "20W", [(f"{d}/run{k}.log", f"{d}/tegrastats_run{k}.log") for k in (1, 2, 3)])

# q896
q = f"{R7}/nx_q896/q896_yolo11n-896_s0"
for P in ("fp16", "int8full_ent", "int8mixed"):
    add_pwr("q896", "yolo11n@896", P, "20W", [(f"{q}/run_{P}_{k}.log", f"{q}/tegrastats_{P}_run{k}.log") for k in (1, 2, 3)])

PWR_DF = pd.DataFrame(pwr_rows)
PWR_DF.to_csv(f"{OUT}/nx_power_alignment_per_run.csv", index=False)
PWR_SUM = PWR_DF.groupby(["session", "config", "precision", "power_mode"], sort=False)[
    ["qps", "lat_ms", "p_full_W", "p_timed_win_W", "p_active_gpu_W", "e_full_mJ", "e_timed_win_mJ", "e_active_gpu_mJ", "pct_diff_win_vs_full", "pct_diff_act_vs_full"]
].mean().round(2).reset_index()
PWR_SUM.to_csv(f"{OUT}/nx_power_alignment_summary.csv", index=False)

# Also video e2e tegrastats active-GPU vs full-log alignment
vid_pwr_rows = []
for vf in sorted(glob.glob(f"{R8}/nx_e2e/e2e_res_20261017/*_tegrastats.log")) + \
          sorted(glob.glob(f"{NX}/video_e2e/*_tegrastats.log")):
    tg = parse_tg_series(vf)
    if not tg:
        continue
    full_v = [v for _, v, _ in tg]
    act_idx = [i for i, (_, _, g) in enumerate(tg) if g > 0]
    if act_idx:
        i0, i1 = act_idx[0], act_idx[-1]
        span_v = [v for _, v, _ in tg[i0:i1 + 1]]
        act_v = [v for _, v, g in tg[i0:i1 + 1] if g > 0]
    else:
        span_v, act_v = full_v, full_v
    p_f, p_s, p_a = np.mean(full_v), np.mean(span_v), np.mean(act_v)
    vid_pwr_rows.append({
        "file": os.path.basename(vf),
        "source": "e2e_res_20261017" if "e2e_res_20261017" in vf else "video_e2e_20261013",
        "n_full": len(full_v), "n_span": len(span_v), "n_act": len(act_v),
        "p_full_W": round(float(p_f), 3),
        "p_active_span_W": round(float(p_s), 3),
        "p_active_gpu_W": round(float(p_a), 3),
        "pct_diff_span_vs_full": round(float((p_s - p_f) / p_f * 100.0), 2),
    })
pd.DataFrame(vid_pwr_rows).to_csv(f"{OUT}/nx_video_power_alignment.csv", index=False)

# ---------------------------------------------------------------------------
# 3. Frame Deadline Overrun Analysis (R2-6) from S2_File.zip
# ---------------------------------------------------------------------------
DEADLINE_MS = 1000.0 / 29.97  # 33.3667 ms
over_rows = []
zpath = os.environ.get("EDGETS_S2_FILE", f"{EXP}/09_review_response/R9_SI_20261020/S2_File.zip")
with zipfile.ZipFile(zpath) as zf:
    for name in sorted(zf.namelist()):
        if not (name.startswith("per_frame/") and name.endswith(".csv")):
            continue
        df = pd.read_csv(zf.open(name))
        w = df["wall_ms"].values
        inf = df["inference_ms"].values
        n_over = int(np.sum(w > DEADLINE_MS))
        n_inf_over = int(np.sum(inf > DEADLINE_MS))
        over_rows.append({
            "csv_name": os.path.basename(name),
            "n_frames": len(df),
            "mean_wall_ms": round(float(np.mean(w)), 3),
            "median_wall_ms": round(float(np.median(w)), 3),
            "p95_wall_ms": round(float(np.percentile(w, 95)), 3),
            "p99_wall_ms": round(float(np.percentile(w, 99)), 3),
            "max_wall_ms": round(float(np.max(w)), 3),
            "mean_infer_ms": round(float(np.mean(inf)), 3),
            "p99_infer_ms": round(float(np.percentile(inf, 99)), 3),
            "overrun_33.37ms_count": n_over,
            "overrun_33.37ms_pct": round(100.0 * n_over / len(df), 2),
            "infer_over_33.37ms_count": n_inf_over,
        })

OVER_DF = pd.DataFrame(over_rows)
OVER_DF.to_csv(f"{OUT}/nx_video_deadline_overrun.csv", index=False)

print("=== NX Memory Summary (selected build logs) ===")
print(MEM_DF[MEM_DF["runtime_act_MB"].notna()][["config", "runtime_act_MB", "host_persistent_KB", "device_persistent_KB", "ram_peak_MB", "ram_delta_MB"]].to_string(index=False))
print("\n=== Power Alignment Max |%diff| (timed window vs full log) ===")
print("Engine runs max |pct_diff_win_vs_full|:", PWR_DF["pct_diff_win_vs_full"].abs().max(), "% ; mean:", round(PWR_DF["pct_diff_win_vs_full"].mean(), 2), "%")
print("Video runs mean pct_diff_span_vs_full:", round(pd.DataFrame(vid_pwr_rows)["pct_diff_span_vs_full"].mean(), 2), "%")
print("\n=== Video Frame Deadline Overrun (>33.37 ms) ===")
print(OVER_DF[["csv_name", "n_frames", "mean_wall_ms", "p99_wall_ms", "overrun_33.37ms_count", "overrun_33.37ms_pct"]].to_string(index=False))
