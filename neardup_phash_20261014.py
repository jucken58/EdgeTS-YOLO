"""Near-duplicate check between TT100K45 train(+val) and test images: 64-bit pHash (DCT of 32x32 grey) and
64-bit dHash; reports test images whose nearest train/val image is within a Hamming distance threshold."""
import os, numpy as np, csv, json
from PIL import Image
from scipy.fft import dct
from concurrent.futures import ThreadPoolExecutor as ProcessPoolExecutor
R = os.environ.get("EDGETS_TT100K_IMAGES", "TT100K45/images")
OUT = os.path.join(os.path.abspath(os.environ.get("EDGETS_WORKSPACE", ".")), "experiments", "09_review_response")
os.makedirs(OUT, exist_ok=True)
def h(p):
    im = Image.open(p); im.draft("L", (256, 256)); g = np.asarray(im.convert("L").resize((32, 32), Image.LANCZOS), dtype=np.float64)
    d = dct(dct(g, axis=0, norm="ortho"), axis=1, norm="ortho")[:8, :8].flatten()
    ph = d > np.median(d[1:])
    s = np.asarray(im.convert("L").resize((9, 8), Image.LANCZOS), dtype=np.int16); dh = (s[:, 1:] > s[:, :-1]).flatten()
    return np.packbits(ph).tobytes(), np.packbits(dh).tobytes()
def lst(split): return sorted(os.path.join(R, split, f) for f in os.listdir(f"{R}/{split}") if f.endswith(".jpg"))
if __name__ == "__main__":
    tr = lst("train") + lst("val"); te = lst("test")
    with ProcessPoolExecutor(8) as ex: H = list(ex.map(h, tr + te, chunksize=32))
    P = np.unpackbits(np.frombuffer(b"".join(x[0] for x in H), np.uint8).reshape(-1, 8), axis=1).astype(bool)
    D = np.unpackbits(np.frombuffer(b"".join(x[1] for x in H), np.uint8).reshape(-1, 8), axis=1).astype(bool)
    n = len(tr); rows = []
    for j in range(len(te)):
        dp = (P[:n] != P[n + j]).sum(1); dd = (D[:n] != D[n + j]).sum(1); k = int(np.argmin(dp + dd))
        rows.append((os.path.basename(te[j])[:-4], os.path.basename(tr[k])[:-4], int(dp[k]), int(dd[k])))
    with open(f"{OUT}/neardup_test_vs_trainval_phash.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["test_id", "nearest_trainval_id", "phash_hamming", "dhash_hamming"]); w.writerows(sorted(rows, key=lambda r: r[2] + r[3]))
    s = {f"both<={t}": sum(1 for r in rows if r[2] <= t and r[3] <= t) for t in (0, 2, 4, 6, 8, 10)}
    s.update(n_trainval=n, n_test=len(te)); json.dump(s, open(f"{OUT}/neardup_summary.json", "w"), indent=1); print(s)
