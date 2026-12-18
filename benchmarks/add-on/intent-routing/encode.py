"""Embed BANKING77 independently, without any label-dependent model updates."""

import argparse
import hashlib
import json
import urllib.request
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

REV = "57ec275d8078af65b7731c2a98be812d844a6d6b"
DATA = {
    "train.csv": "b06e26ac675513959a63135f11b94ea7786ed02da65db93a5650d8838cbc664b",
    "test.csv": "d12d6e3bc4c3103966ae786dc435913c0c563dfa328f5a3646d0e62cfeeb474d",
    "categories.json": "53261da888122daf2d120d925458631d9619e15d82e56052e7a42e535ce32b63",
}
MODELS = {
    "qwen": ("Qwen/Qwen3-Embedding-0.6B", "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"),
    "bge": ("BAAI/bge-small-en-v1.5", "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"),
}


def data(cache):
    cache.mkdir(exist_ok=True, parents=True)
    for name, digest in DATA.items():
        path = cache / name
        if not path.exists():
            url = f"https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/{REV}/banking_data/{name}"
            with urllib.request.urlopen(url, timeout=60) as r:
                payload = r.read()
            if hashlib.sha256(payload).hexdigest() != digest:
                raise ValueError(f"Unexpected version of {name}")
            path.write_bytes(payload)
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected cache contents for {name}")
    labels = json.loads((cache / "categories.json").read_text())
    train, test = [pd.read_csv(cache / f"{name}.csv") for name in ("train", "test")]
    assert len(labels) == 77 and len(train) == 10003 and len(test) == 3080
    return labels, train, test


def clinc(cache):
    cache.mkdir(exist_ok=True, parents=True)
    path = cache / "clinc.json"
    if not path.exists():
        url = (
            "https://raw.githubusercontent.com/clinc/oos-eval/"
            "828f8093932c8fe6ca7936c3d2e52903b1c523de/data/data_full.json"
        )
        with urllib.request.urlopen(url, timeout=60) as r:
            path.write_bytes(r.read())
    if hashlib.sha256(path.read_bytes()).hexdigest() != (
        "36923c3705a59e08fe9c3883d8bc2dd966ef93e22cb78ac41171782a698d56e0"
    ):
        raise ValueError("Unexpected CLINC split")
    d = json.loads(path.read_bytes())
    columns = ["text", "category"]
    test = pd.DataFrame(d["test"] + d["oos_test"], columns=columns)
    train = pd.DataFrame(d["train"], columns=columns)
    # Exclude overlaps by text alone, before sampling any labeled support.
    seen = set(test.text.str.strip().str.casefold())
    train = train[~train.text.str.strip().str.casefold().isin(seen)].reset_index(
        drop=True
    )
    return sorted(train.category.unique()), train, test


def encode(cache, key, device, transfer=False):
    import torch
    from transformers import AutoModel, AutoTokenizer

    labels, train, test = clinc(cache) if transfer else data(cache)
    name, rev = MODELS[key]
    folder = cache / key
    folder.mkdir(exist_ok=True)
    for file in [
        "config.json",
        "tokenizer_config.json",
        "tokenizer.json",
        "model.safetensors",
    ]:
        path = folder / file
        if not path.exists() or not path.stat().st_size:
            tmp = folder / (file + ".part")
            urllib.request.urlretrieve(
                f"https://huggingface.co/{name}/resolve/{rev}/{file}", tmp
            )
            tmp.replace(path)
    tokenizer = AutoTokenizer.from_pretrained(
        folder, padding_side="left" if key == "qwen" else "right"
    )
    model = AutoModel.from_pretrained(
        folder, dtype=torch.float16 if device == "cuda" else torch.float32
    )
    model.eval().to(device)
    sentences = (
        [s.replace("_", " ") for s in labels] + train.text.tolist() + test.text.tolist()
    )
    if key == "qwen":
        task = "user request" if transfer else "banking customer support"
        sentences = [
            f"Instruct: Identify the {task} intent.\nQuery: " + s for s in sentences
        ]
    start = perf_counter()
    parts = []
    with torch.inference_mode():
        for i in range(0, len(sentences), 64):
            inputs = tokenizer(
                sentences[i : i + 64],
                padding=True,
                truncation=True,
                max_length=128,
                return_tensors="pt",
            ).to(device)
            hidden = model(**inputs).last_hidden_state
            vec = hidden[:, -1 if key == "qwen" else 0].float()
            parts.append(torch.nn.functional.normalize(vec).cpu().numpy())
    elapsed = perf_counter() - start
    features = np.concatenate(parts)
    np.testing.assert_allclose(np.linalg.norm(features, axis=1), 1.0, atol=1e-5)
    stem = "clinc-" + key if transfer else key
    np.savez(cache / f"{stem}.npz", features=features, seconds=elapsed)
    print(key, features.shape, elapsed, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--clinc", action="store_true")
    args = parser.parse_args()
    encode(args.cache, args.model, args.device, args.clinc)
