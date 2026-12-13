"""Public dataset loaders (MovieLens latest-small and KuaiRand-Pure) without unverified SSL fallbacks."""

from __future__ import annotations

from pathlib import Path
import hashlib
import tarfile
from urllib.request import urlopen
import zipfile
import numpy as np
import pandas as pd

MOVIELENS_URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
KUAIRAND_URL = "https://zenodo.org/records/10439422/files/KuaiRand-Pure.tar.gz"


def check_archive(path: Path, digest: str) -> None:
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Unexpected archive checksum for {path.name}. Use the study release.")


def _z(arr: np.ndarray | pd.Series) -> np.ndarray:
    v = np.nan_to_num(np.asarray(arr, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
    sd = float(v.std())
    return np.zeros_like(v) if sd < 1e-12 else (v - float(v.mean())) / sd


def _slogit(rate: np.ndarray, count: np.ndarray, prior: float, strength: float = 20.0) -> np.ndarray:
    sm = np.clip((rate * count + prior * strength) / (count + strength), 1e-4, 1.0 - 1e-4)
    return np.log(sm / (1.0 - sm))


def ensure_movielens(data_root: Path) -> Path:
    csv_p = data_root / "ml-latest-small" / "ratings.csv"
    if csv_p.exists():
        return csv_p
    data_root.mkdir(parents=True, exist_ok=True)
    zp = data_root / "ml-latest-small.zip"
    if not zp.exists():
        with urlopen(MOVIELENS_URL, timeout=90) as r:
            zp.write_bytes(r.read())
    check_archive(zp, "696d65a3dfceac7c45750ad32df2c259311949efec81f0f144fdfb91ebc9e436")
    with zipfile.ZipFile(zp) as zf:
        zf.extractall(data_root)
    return csv_p


def ensure_kuairand(data_root: Path) -> Path:
    kdir = data_root / "kuairand"
    raw = kdir / "KuaiRand-Pure" / "data"
    if (raw / "log_random_4_22_to_5_08_pure.csv").exists():
        return raw
    kdir.mkdir(parents=True, exist_ok=True)
    ap = kdir / "KuaiRand-Pure.tar.gz"
    if not ap.exists():
        with urlopen(KUAIRAND_URL, timeout=120) as r:
            ap.write_bytes(r.read())
    check_archive(ap, "c814bf6f3624c0cfae83c57de3df26b2ed206e5c57bab4c4dcbfabbabe20cbf0")
    with tarfile.open(ap, "r:gz") as tf:
        tf.extractall(kdir, filter="data")
    return raw


def make_movielens_semisynthetic(data_root: Path, *, seed: int = 0, target_kappa: float = -1.0) -> tuple[pd.DataFrame, pd.DataFrame]:
    ratings = pd.read_csv(ensure_movielens(data_root)).sort_values("timestamp").reset_index(drop=True)
    split = int(len(ratings) * 0.7)
    src0, tgt0 = ratings.iloc[:split].copy(), ratings.iloc[split:].copy()
    gmean = float(src0["rating"].mean())
    umean, imean = src0.groupby("userId")["rating"].mean(), src0.groupby("movieId")["rating"].mean()
    lpop = np.log1p(src0.groupby("movieId")["rating"].size())
    n = min(len(src0), len(tgt0), 25_000)

    def build(df: pd.DataFrame, env: str, kap: float, rseed: int, sseed: int) -> pd.DataFrame:
        sub = df.sample(n=n, random_state=sseed).reset_index(drop=True)
        rng = np.random.default_rng(rseed)
        s = _z(sub["rating"] - gmean)
        um = (sub["userId"].map(umean).fillna(gmean) - gmean).to_numpy(float)
        im = (sub["movieId"].map(imean).fillna(gmean) - gmean).to_numpy(float)
        mp = _z(sub["movieId"].map(lpop).fillna(float(lpop.mean())))
        h = _z(um) + rng.normal(0.0, 0.45, len(sub))
        l = _z(0.45 * um + 0.45 * im + 0.25 * mp)
        a = l + rng.normal(0.0, 0.35, len(sub))
        m = s + kap * a + rng.normal(0.0, 0.25, len(sub))
        y = s + rng.normal(0.0, 0.25, len(sub))
        return pd.DataFrame({"env": env, "S": s, "H": h, "L": l, "A": a, "M": m, "Y": y, "M_oracle_res": m - kap * a})

    return build(src0, "source", 1.0, 100 + seed, seed), build(tgt0, "target", target_kappa, 200 + seed, seed + 1)


def load_kuairand_tables(data_root: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, float]:
    raw = ensure_kuairand(data_root)
    cols_h = ["user_id", "video_id", "date", "is_click", "long_view", "play_time_ms", "duration_ms", "tab", "is_rand"]
    hist = pd.read_csv(raw / "log_standard_4_08_to_4_21_pure.csv", usecols=cols_h)
    src = pd.read_csv(raw / "log_standard_4_22_to_5_08_pure.csv", usecols=cols_h)
    tgt = pd.read_csv(raw / "log_random_4_22_to_5_08_pure.csv", usecols=cols_h)
    vbasic = pd.read_csv(raw / "video_features_basic_pure.csv", usecols=["video_id", "video_duration"])
    pool = pd.concat([hist[["user_id", "video_id", "is_click", "long_view"]], src[["user_id", "video_id", "is_click", "long_view"]]], ignore_index=True)
    upref = pool.groupby("user_id", as_index=False).agg(u_long=("long_view", "mean"), u_n=("long_view", "size"))
    vpref = pool.groupby("video_id", as_index=False).agg(v_long=("long_view", "mean"), v_n=("long_view", "size"))
    uhist = hist.groupby("user_id", as_index=False).agg(h_long=("long_view", "mean"), h_click=("is_click", "mean"), h_n=("long_view", "size"))
    sshow = src.groupby("video_id").size().rename("s_show").reset_index()
    rshow = tgt.groupby("video_id").size().rename("r_show").reset_index()
    vpol = sshow.merge(rshow, on="video_id", how="outer").fillna(0.0)
    vpol["p_score"] = np.log1p(vpol["s_show"]) - np.log1p(vpol["r_show"])
    vtab = vpref.merge(vpol, on="video_id", how="outer").merge(vbasic, on="video_id", how="left").fillna(0.0)
    # All inputs to the history-only context predate both evaluation logs.
    hv = hist.groupby("video_id", as_index=False).agg(
        rate=("long_view", "mean"), count=("long_view", "size")
    )
    vtab = vtab.merge(hv, on="video_id", how="left")
    vtab["v_prior_logit"] = _slogit(
        vtab.pop("rate").fillna(0.0).to_numpy(), vtab.pop("count").fillna(0.0).to_numpy(),
        float(hist["long_view"].mean())
    )
    return hist, src, tgt, upref, uhist, vtab, float(pool["long_view"].mean())
