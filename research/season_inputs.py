"""Offline ingestion for previously acquired historical challenge files. Trusted host only."""
import argparse
import csv
import os
from pathlib import Path

import numpy as np


def events(source, test):
    import pandas as pd
    df = pd.read_csv(source, compression="gzip")
    features = [i for i in df.columns if i.startswith(("PRI_", "DER_"))]
    expected = {"t": 250000, "b": 100000, "v": 450000}
    if len(features) != 30 or any((df.KaggleSet == k).sum() != v for k,v in expected.items()):
        raise ValueError("Unexpected 2014 event archive")
    train = df.loc[df.KaggleSet == "t"]
    mix = df.loc[df.KaggleSet.isin(["b","v"])].sample(frac=1, random_state=747).reset_index(drop=True)
    if not test:
        np.savez("events.npz", X=train[features].values.astype("f"), y=(train.Label=="s").values.astype("f"),
                 w=train.KaggleWeight.values.astype("f"), Q=mix[features].values.astype("f"),
                 ID=mix.EventId.values)
    flag = "v" if test else "b"
    ix = np.flatnonzero((mix.KaggleSet == flag).values)
    np.savez(f"judge_H_{flag}.npz", ix=ix, w=mix.KaggleWeight.values[ix],
             y=(mix.Label=="s").values[ix])


PARTS = {"train": "Training", "validation": "Validation", "test": "Test"}


def metadata(root, part):
    with (root / part / f"pert_counts_{PARTS[part]}.csv").open(newline="") as data:
        return list(csv.DictReader(data))


def cache_groups(root, part):
    """Convert the archived sparse arrays to anonymous numeric summaries."""
    import h5py
    from scipy.sparse import csr_matrix

    rows = metadata(root, part)
    with h5py.File(root / part / f"adata_{PARTS[part]}.h5ad", "r") as h:
        names = h["obs/target_gene/categories"].asstr()[:].tolist()
        keys = [r["target_gene"] for r in rows] + ["non-targeting"]
        codes = np.array([keys.index(n) for n in names])[h["obs/target_gene/codes"][:]]
        sizes = np.bincount(codes)
        columns = h["var/_index"].asstr()[:].tolist()
        if list(sizes[:-1]) != [int(r["n_cells"]) for r in rows] or len(columns) != 18080:
            raise ValueError("Unexpected archive dimensions or group counts")
        permutation = np.argsort(np.random.default_rng(9049).permutation(len(columns)))
        x = h["X"]
        ptr = x["indptr"][:]
        order = np.argsort(codes, kind="stable")
        positions = np.argsort(order, kind="stable")
        counts = np.empty(len(codes))
        dense = np.empty((len(codes),len(columns)), np.float32)
        for j in range(0, len(codes), 3000):
            end = min(j+3000, len(codes))
            sl = slice(ptr[j], ptr[end])
            mat = csr_matrix((x["data"][sl], permutation[x["indices"][sl]].astype("int32"),
                              ptr[j:end+1]-ptr[j]), shape=(end-j,len(columns)))
            counts[j:end] = np.asarray(mat.sum(axis=1)).ravel()
            dense[positions[j:end]] = mat.toarray()
    scale = float(np.median(counts))
    if np.any(counts <= 0):
        raise ValueError("Zero-depth row")
    factors = (scale/counts[order]).astype("f")
    for j in range(0, len(codes), 3000):
        block = dense[j:j+3000]
        block *= factors[j:j+3000,None]
        np.log1p(block, out=block)
    cuts = np.r_[0, sizes.cumsum()]
    means = np.stack([dense[l:r].mean(0,dtype=np.float64) for l,r in zip(cuts,cuts[1:])]).astype("f")
    if part == "train":
        allrows = [r for split in PARTS for r in metadata(root, split)]
        indices = permutation[[columns.index(r["target_gene"]) for r in allrows]]
        if len(set(indices)) != 300:
            raise ValueError("Expected 300 distinct anonymous group indices")
        public = np.array([[int(r["n_cells"]),float(r["median_umi_per_cell"])] for r in allrows])
        ref = dense[cuts[-2]:]
        covar = np.corrcoef(ref[:,indices].T)
        # Column 2 is unused by the numeric interface. Do not store the private index map.
        stats = np.column_stack([public, np.zeros(len(public)), ref.mean(0,dtype=np.float64)[indices],
                                 ref.std(0,dtype=np.float64)[indices], covar])
        np.savez("design.npz", X=stats.astype("f"), Y=means[:-1], ctrl=means[-1],
                 nctrl=len(ref), scale=scale)
        ref.tofile("ref.f32")
        dense[:cuts[-2]].tofile("pool.f32")
    else:
        from .season_vscore import Compare, gpu, fdr
        reference = Compare(dense[cuts[-2]:])
        masks = [fdr(reference.stats(gpu(dense[l:r]))[0]) for l,r in zip(cuts[:-2],cuts[1:-1])]
        np.save(f"real_{part}.npy", np.array(masks))
        np.savez(f"judge_{part}.npz", truth=means[:-1], ctrl=means[-1], sizes=sizes, scale=scale)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=("H","V"))
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--sealed", type=Path, help="choices.json for second-stage conversion")
    opts = parser.parse_args()
    os.umask(0o077)
    if opts.sealed is not None and not opts.sealed.is_file():
        parser.error("seal public winners first")
    if opts.task == "H":
        events(opts.source, opts.sealed is not None)
    else:
        for partition in (["test"] if opts.sealed else ["train","validation"]):
            cache_groups(opts.source, partition)
