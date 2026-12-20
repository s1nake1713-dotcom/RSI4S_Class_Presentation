"""Verify the supplied course kit locally. Never extract or run the launcher."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from types import ModuleType
from zipfile import ZipFile

KIT = {
    "agent/task/entry.py": "dc1c1729ef35e424c2320b243b21f98c873c30fd62ceffa97f28d0814948692a",
    "agent/meta/entry.py": "6c39510c4b158f9be3453e792231608f874cc9c5ad189fe236e69d3f7abc16e2",
    "agent/shared/protocol.py": "3cfd013df0246cc11d1c1a1f9e6ed41af83f0662697e73349340adec2e336f37",
    "example/T00.py": "40566f998f43a3ad1d96834867348de8addc1e8b66aca2284c2359ded3e29c58",
}


def sources(kit):
    data = {}
    with ZipFile(kit) as z:
        for path, digest in KIT.items():
            info = z.getinfo("MAT_05-Starter-Kit/" + path)
            if info.file_size > 32768 or info.is_dir():
                raise ValueError("Unexpected size for " + path)
            payload = z.read(info)
            if sha256(payload).hexdigest() != digest:
                raise ValueError("Unsupported file version for " + path)
            data[path] = payload
    return data


def verify(kit):
    import demo

    payload = sources(kit)["example/T00.py"]
    starter = ModuleType("starter_reference")
    exec(compile(payload, "example/T00.py", "exec"), starter.__dict__)
    rows = demo.d0()
    train, held, digest = demo.split(rows, 0)
    reference = starter.features(rows)
    if not demo.np.array_equal(reference, demo.model.features(rows)):
        raise ValueError("Baseline features changed")
    x = [dict(inputs=r["inputs"]) for r in held]
    predictions = []
    for impl in (starter, demo.model):
        fitted = impl.fit("MAT_05", train)
        predictions.append(demo.np.array([r["target"] for r in impl.predict(fitted, x)]))
    if not demo.np.isfinite(predictions).all() or not demo.np.allclose(
            *predictions, rtol=1e-10, atol=1e-10):
        raise ValueError("Different predictions")
    return dict(task="MAT_05", sha256=KIT, seed=0, features_shape=list(reference.shape),
                holdout_sha256=digest, train=len(train), holdout=len(held),
                max_prediction_difference=float(demo.np.max(abs(predictions[0] - predictions[1]))),
                mse_x1000=[float(demo.np.mean((demo.truth(held) - p)**2)*1000)
                           for p in predictions],
                dataset_sha256=demo.DATABASE_HASH,
                versions=dict(sklearn=demo.sklearn.__version__, numpy=demo.np.__version__))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--kit", required=True, type=Path)
    args = cli.parse_args()
    print(json.dumps(verify(args.kit), indent=2))
