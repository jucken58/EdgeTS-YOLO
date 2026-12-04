"""Script 3: Paired image-level and scene-cluster-level bootstrap 95% CIs (B=1000, seed=20261204)
on TT100K test set for key head-to-head comparisons (R2-5). Parallelized across CPU cores."""
import contextlib
import io
import os
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import numpy as np
import pandas as pd
from PIL import Image
from scipy.fft import dct
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

ROOT = os.path.abspath(os.environ.get("EDGETS_WORKSPACE", "."))
EXP = f"{ROOT}/experiments"
EV_OLD = f"{EXP}/archive/cloud/eval/test"
EV_20261017 = f"{EXP}/archive/cloud_20261017/eval/test"
EV_NEW = f"{EXP}/10_major_revision_20261202/tt100k_predictions/test"
OUT = f"{EXP}/10_major_revision_20261202/analysis"
TT100K_TEST_IMG_DIR = os.path.join(os.environ.get("EDGETS_TT100K_IMAGES", "TT100K45/images"), "test")
GT_TEST_PATH = f"{EXP}/archive/cloud/eval/gt_test.json"
os.makedirs(OUT, exist_ok=True)

B_BOOT = 1000
RNG_SEED = 20261204
REC_THRS = np.linspace(0.0, 1.00, 101, endpoint=True)
EPS = np.spacing(1)


def pred_path(run_id):
    for base in (EV_OLD, EV_20261017, EV_NEW):
        p = f"{base}/{run_id}/predictions.json"
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"predictions.json not found for {run_id}")


GROUPS = {
    "A0": [f"20261008_yolo11n_s{k}" for k in (0, 1, 2)] + [f"20261011_yolo11n_s{k}" for k in (3, 4)],
    "A6": [f"20261010_yolo11n-p2p4-nwd0.5_s{k}" for k in (0, 1, 2)] + [f"20261011_yolo11n-p2p4-nwd0.5_s{k}" for k in (3, 4)],
    "Y896": [f"20261014_yolo11n-896_s{k}" for k in range(5)],
    "P2P4_896": [f"20261202_p2p4-896_s{k}" for k in range(5)],
    "E896": ["20261015_edgets-896-r2_s0"] + [f"20261015_edgets-896_s{k}" for k in range(1, 5)],
    "E896_C19": [f"20261202_edgets-896-c19.96_s{k}" for k in range(5)],
    "Y1024": ["20261015_yolo11n-1024_s0"] + [f"20261017_yolo11n-1024_s{k}" for k in range(1, 5)],
    "Y1280": [f"20261015_yolo11n-1280_s{k}" for k in range(5)],
}

COMPS = [
    ("A6", "A0", "EdgeTS-YOLO vs YOLO11n (640)"),
    ("Y896", "A6", "YOLO11n@896 vs EdgeTS-YOLO@640"),
    ("E896", "Y896", "EdgeTS-YOLO (C=14.26) vs YOLO11n (896)"),
    ("Y1024", "E896", "YOLO11n@1024 vs EdgeTS-YOLO@896 (C=14.26)"),
    ("Y1280", "E896", "YOLO11n@1280 vs EdgeTS-YOLO@896 (C=14.26)"),
    ("P2P4_896", "Y896", "P2-P4 (CIoU) vs YOLO11n (896)"),
    ("E896", "P2P4_896", "NWD-CIoU (C=14.26) on top of P2-P4 (896)"),
    ("E896_C19", "P2P4_896", "NWD-CIoU (C=19.96) on top of P2-P4 (896)"),
    ("E896_C19", "Y896", "EdgeTS-YOLO (C=19.96) vs YOLO11n (896)"),
]


def compute_hash(path):
    im = Image.open(path)
    im.draft("L", (256, 256))
    g = np.asarray(im.convert("L").resize((32, 32), Image.LANCZOS), dtype=np.float64)
    d = dct(dct(g, axis=0, norm="ortho"), axis=1, norm="ortho")[:8, :8].flatten()
    ph = d > np.median(d[1:])
    s = np.asarray(im.convert("L").resize((9, 8), Image.LANCZOS), dtype=np.int16)
    dh = (s[:, 1:] > s[:, :-1]).flatten()
    return np.packbits(ph).tobytes(), np.packbits(dh).tobytes()


def build_scene_clusters(img_filenames, threshold=12):
    t0 = time.time()
    img_paths = [os.path.join(TT100K_TEST_IMG_DIR, os.path.basename(fn)) for fn in img_filenames]
    missing = [p for p in img_paths if not os.path.exists(p)]
    assert not missing, f"Missing test images: {missing[:3]}"
    with ThreadPoolExecutor(8) as ex:
        H = list(ex.map(compute_hash, img_paths, chunksize=32))
    P = np.unpackbits(np.frombuffer(b"".join(x[0] for x in H), np.uint8).reshape(-1, 8), axis=1).astype(np.float32)
    D = np.unpackbits(np.frombuffer(b"".join(x[1] for x in H), np.uint8).reshape(-1, 8), axis=1).astype(np.float32)
    N = len(img_paths)
    parent = np.arange(N, dtype=np.int32)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    Psum = P.sum(axis=1)
    Dsum = D.sum(axis=1)
    dp_mat = Psum[:, None] + Psum[None, :] - 2.0 * (P @ P.T)
    dd_mat = Dsum[:, None] + Dsum[None, :] - 2.0 * (D @ D.T)
    adj = (np.maximum(dp_mat, dd_mat) <= threshold + 0.1)
    rows, cols = np.where(np.triu(adj, k=1))
    for i, j in zip(rows.tolist(), cols.tolist()):
        union(i, j)

    roots = [find(i) for i in range(N)]
    uniq = {}
    cluster_ids = np.empty(N, dtype=np.int32)
    for i, r in enumerate(roots):
        if r not in uniq:
            uniq[r] = len(uniq)
        cluster_ids[i] = uniq[r]

    n_clusters = len(uniq)
    sizes = np.bincount(cluster_ids)
    n_multi = int(np.sum(sizes > 1))
    n_imgs_in_multi = int(np.sum(sizes[sizes > 1]))
    print(f"Scene clustering (test-vs-test max(pHash,dHash)<={threshold}): {N} imgs -> {n_clusters} clusters "
          f"({n_multi} multi-image clusters covering {n_imgs_in_multi} imgs, max cluster={sizes.max()}) in {time.time()-t0:.2f}s", flush=True)
    return cluster_ids


def extract_run_cache(gt, pred_file, n_cats, n_imgs):
    with contextlib.redirect_stdout(io.StringIO()):
        dt = gt.loadRes(pred_file)
        ev = COCOeval(gt, dt, "bbox")
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    ref_stats = (100.0 * ev.stats[0], 100.0 * ev.stats[1], 100.0 * ev.stats[3])

    A_TOTAL = len(ev.params.areaRng)
    cache = {}
    for a_idx in (0, 1):
        cls_data = []
        for k_idx in range(n_cats):
            base = k_idx * A_TOTAL * n_imgs + a_idx * n_imgs
            npig_arr = np.zeros(n_imgs, dtype=np.int32)
            scores_list = []
            img_list = []
            tp_list = []
            fp_list = []
            for i_idx in range(n_imgs):
                ei = ev.evalImgs[base + i_idx]
                if ei is None:
                    continue
                gt_ig = np.asarray(ei["gtIgnore"], dtype=bool)
                npig_arr[i_idx] = int(np.sum(~gt_ig))
                sc = np.asarray(ei["dtScores"], dtype=np.float64)
                if len(sc) == 0:
                    continue
                dtm = np.asarray(ei["dtMatches"])
                dtig = np.asarray(ei["dtIgnore"], dtype=bool)
                tp = (dtm > 0) & (~dtig)
                fp = (dtm == 0) & (~dtig)
                keep_d = (tp | fp).any(axis=0)
                if not keep_d.any():
                    continue
                scores_list.append(sc[keep_d])
                img_list.append(np.full(int(keep_d.sum()), i_idx, dtype=np.int32))
                tp_list.append(tp[:, keep_d])
                fp_list.append(fp[:, keep_d])
            if npig_arr.sum() == 0:
                continue
            if scores_list:
                all_sc = np.concatenate(scores_list)
                all_im = np.concatenate(img_list)
                all_tp = np.concatenate(tp_list, axis=1)
                all_fp = np.concatenate(fp_list, axis=1)
                order = np.argsort(-all_sc, kind="mergesort")
                cls_data.append((
                    npig_arr,
                    all_im[order],
                    all_tp[:, order].astype(np.int32),
                    all_fp[:, order].astype(np.int32),
                ))
            else:
                cls_data.append((npig_arr, None, None, None))
        cache[a_idx] = cls_data
    return cache, ref_stats


def eval_cache_with_weights(cache, w):
    res = [0.0, 0.0, 0.0]
    s_ap = 0.0
    s_50 = 0.0
    n_c0 = 0
    for npig_arr, det_im, tp_mat, fp_mat in cache[0]:
        total_npig = int(np.dot(w, npig_arr))
        if total_npig == 0:
            continue
        n_c0 += 1
        if det_im is None:
            continue
        mult = w[det_im]
        nz = mult > 0
        if not nz.any():
            continue
        m_nz = mult[nz]
        tp_sum = np.cumsum(tp_mat[:, nz] * m_nz, axis=1)
        fp_sum = np.cumsum(fp_mat[:, nz] * m_nz, axis=1)
        nd = tp_sum.shape[1]
        rc = tp_sum / total_npig
        pr = tp_sum / np.maximum(fp_sum + tp_sum, EPS)
        pr_env = np.maximum.accumulate(pr[:, ::-1], axis=1)[:, ::-1]
        ap_sum = 0.0
        for t in range(10):
            if tp_sum[t, -1] == 0:
                continue
            inds = np.searchsorted(rc[t], REC_THRS, side="left")
            v = inds < nd
            val = pr_env[t, inds[v]].sum() / 101.0 if v.any() else 0.0
            ap_sum += val
            if t == 0:
                s_50 += val
        s_ap += ap_sum * 0.1
    res[0] = 100.0 * s_ap / n_c0
    res[1] = 100.0 * s_50 / n_c0

    s_aps = 0.0
    n_c1 = 0
    for npig_arr, det_im, tp_mat, fp_mat in cache[1]:
        total_npig = int(np.dot(w, npig_arr))
        if total_npig == 0:
            continue
        n_c1 += 1
        if det_im is None:
            continue
        mult = w[det_im]
        nz = mult > 0
        if not nz.any():
            continue
        m_nz = mult[nz]
        tp_sum = np.cumsum(tp_mat[:, nz] * m_nz, axis=1)
        fp_sum = np.cumsum(fp_mat[:, nz] * m_nz, axis=1)
        nd = tp_sum.shape[1]
        rc = tp_sum / total_npig
        pr = tp_sum / np.maximum(fp_sum + tp_sum, EPS)
        pr_env = np.maximum.accumulate(pr[:, ::-1], axis=1)[:, ::-1]
        ap_sum = 0.0
        for t in range(10):
            if tp_sum[t, -1] == 0:
                continue
            inds = np.searchsorted(rc[t], REC_THRS, side="left")
            v = inds < nd
            if v.any():
                ap_sum += pr_env[t, inds[v]].sum() / 101.0
        s_aps += ap_sum * 0.1
    res[2] = 100.0 * s_aps / n_c1
    return res


_G_GT = None
_G_W_IMG = None
_G_W_SCENE = None
_G_N_CATS = 0
_G_N_IMGS = 0


def _init_worker(w_img, w_scene):
    global _G_GT, _G_W_IMG, _G_W_SCENE, _G_N_CATS, _G_N_IMGS
    with contextlib.redirect_stdout(io.StringIO()):
        _G_GT = COCO(GT_TEST_PATH)
    _G_N_CATS = len(_G_GT.getCatIds())
    _G_N_IMGS = len(_G_GT.getImgIds())
    _G_W_IMG = w_img
    _G_W_SCENE = w_scene


def _process_run(run_id):
    c, ref = extract_run_cache(_G_GT, pred_path(run_id), _G_N_CATS, _G_N_IMGS)
    w_ones = np.ones(_G_N_IMGS, dtype=np.int32)
    pt = eval_cache_with_weights(c, w_ones)
    err = max(abs(pt[0] - ref[0]), abs(pt[1] - ref[1]), abs(pt[2] - ref[2]))
    assert err < 1e-4, f"Parity error {err} on {run_id}"
    m_img = np.empty((B_BOOT, 3), dtype=np.float64)
    m_scn = np.empty((B_BOOT, 3), dtype=np.float64)
    for b in range(B_BOOT):
        m_img[b] = eval_cache_with_weights(c, _G_W_IMG[b])
        m_scn[b] = eval_cache_with_weights(c, _G_W_SCENE[b])
    return run_id, np.array(pt), m_img, m_scn, err


def main():
    t_all = time.time()
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(GT_TEST_PATH)
    img_ids = gt.getImgIds()
    n_imgs = len(img_ids)
    img_filenames = [gt.loadImgs([iid])[0]["file_name"] for iid in img_ids]

    cluster_ids = build_scene_clusters(img_filenames, threshold=12)
    pd.DataFrame({
        "img_id": img_ids,
        "file_name": [os.path.basename(f) for f in img_filenames],
        "scene_cluster_id": cluster_ids,
    }).to_csv(f"{OUT}/scene_clusters_t12.csv", index=False)

    n_clusters = int(cluster_ids.max()) + 1
    cluster_members = [np.where(cluster_ids == c)[0] for c in range(n_clusters)]

    rng = np.random.default_rng(RNG_SEED)
    W_img = np.empty((B_BOOT, n_imgs), dtype=np.int32)
    for b in range(B_BOOT):
        draw = rng.integers(0, n_imgs, size=n_imgs)
        W_img[b] = np.bincount(draw, minlength=n_imgs)

    W_scene = np.empty((B_BOOT, n_imgs), dtype=np.int32)
    for b in range(B_BOOT):
        c_draw = rng.integers(0, n_clusters, size=n_clusters)
        c_counts = np.bincount(c_draw, minlength=n_clusters)
        w = np.zeros(n_imgs, dtype=np.int32)
        for c_id in np.nonzero(c_counts)[0]:
            w[cluster_members[c_id]] = c_counts[c_id]
        W_scene[b] = w

    all_runs = [r for grp_runs in GROUPS.values() for r in grp_runs]
    run_out = {}
    max_err = 0.0
    print(f"Launching {len(all_runs)} runs x {B_BOOT} bootstraps (x2 schemes) across 8 workers...", flush=True)
    with ProcessPoolExecutor(max_workers=8, initializer=_init_worker, initargs=(W_img, W_scene)) as ex:
        for idx, (rid, pt, m_img, m_scn, err) in enumerate(ex.map(_process_run, all_runs), 1):
            run_out[rid] = (pt, m_img, m_scn)
            max_err = max(max_err, err)
            if idx % 8 == 0 or idx == len(all_runs):
                print(f"Finished {idx}/{len(all_runs)} runs (max parity err={max_err:.2e}, elapsed={time.time()-t_all:.1f}s)", flush=True)

    rows = []
    for scheme_name, s_idx, n_units in [("image", 1, n_imgs), ("scene_cluster", 2, n_clusters)]:
        grp_mats = {}
        grp_pts = {}
        for grp, rlist in GROUPS.items():
            grp_pts[grp] = np.mean([run_out[r][0] for r in rlist], axis=0)
            grp_mats[grp] = np.mean([run_out[r][s_idx] for r in rlist], axis=0)

        for a, b, desc in COMPS:
            pt_d = grp_pts[a] - grp_pts[b]
            diff = grp_mats[a] - grp_mats[b]
            for m_idx, m_name in enumerate(("AP", "AP50", "AP_S")):
                vals = diff[:, m_idx]
                lo, hi = np.percentile(vals, [2.5, 97.5])
                p_two = 2.0 * min(np.mean(vals <= 0.0), np.mean(vals >= 0.0))
                rows.append({
                    "scheme": scheme_name,
                    "n_units": n_units,
                    "B": B_BOOT,
                    "comparison": f"{a} - {b}",
                    "description": desc,
                    "metric": m_name,
                    "point_diff": round(float(pt_d[m_idx]), 2),
                    "boot_mean_diff": round(float(np.mean(vals)), 2),
                    "boot_se": round(float(np.std(vals, ddof=1)), 3),
                    "ci95_lo": round(float(lo), 2),
                    "ci95_hi": round(float(hi), 2),
                    "p_boot_2sided": f"<{1.0/B_BOOT:.3f}" if p_two == 0.0 else f"{min(1.0, p_two):.4f}",
                })

    out_df = pd.DataFrame(rows)
    out_df.to_csv(f"{OUT}/bootstrap_image_scene_ci.csv", index=False)
    print("\n=== Bootstrap 95% CI Summary (AP) ===")
    print(out_df[out_df.metric == "AP"][["scheme", "n_units", "comparison", "point_diff", "ci95_lo", "ci95_hi", "boot_se", "p_boot_2sided"]].to_string(index=False))


if __name__ == "__main__":
    main()
