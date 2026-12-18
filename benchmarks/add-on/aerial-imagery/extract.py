"""Encode all eligible images once. Only the local cache contains per-row data."""

import hashlib
import io
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download
from PIL import Image
from scipy.fft import dctn
from torch.nn.functional import normalize
from transformers import AutoModel, AutoProcessor

MODEL = "google/siglip2-so400m-patch14-384"
REV = "e8e487298228002f3d8a82e0cd5c8ea9c567f57f"
SOURCE = ("blanchon/UC_Merced", "b79f9bfb55cd7731306d583c3e072c8c010bac61", "train")
TARGET = ("timm/resisc45", "fe12fc5f1b7606543b0355eda392f1ddc54625c6", "test")


def load(repo, revision, split):
    path = hf_hub_download(
        repo,
        f"data/{split}-00000-of-00001.parquet",
        repo_type="dataset",
        revision=revision,
    )
    table = pq.read_table(path, columns=["image", "label"])
    meta = json.loads(table.schema.metadata[b"huggingface"])
    names = meta["info"]["features"]["label"]["names"]
    return table, names


def key(name):
    return name.replace("_", "").replace("storagetanks", "storagetank")


def select(table, names, classes, rgb_seen, hashes):
    mapping = {key(name): i for i, name in enumerate(classes)}
    images, labels = [], []
    counts = {"eligible": 0, "exact": 0, "near": 0}
    for i, label in enumerate(table["label"].to_numpy()):
        label = mapping.get(key(names[label]))
        if label is None:
            continue
        counts["eligible"] += 1
        data = table["image"][i].as_py()["bytes"]
        with Image.open(io.BytesIO(data)) as image:
            rgb = image.convert("RGB")
        digest = hashlib.sha256(rgb.tobytes()).digest()
        if digest in rgb_seen:
            counts["exact"] += 1
            continue
        small = rgb.convert("L").resize((32, 32), Image.Resampling.LANCZOS)
        low = dctn(np.asarray(small, dtype=float))[:8, :8]
        h = int.from_bytes(np.packbits(low > np.median(low)).tobytes(), "big")
        if any((h ^ other).bit_count() <= 4 for other in hashes):
            counts["near"] += 1
            continue
        hashes.append(h)
        rgb_seen.add(digest)
        images.append(rgb)
        labels.append(label)
    counts["by_class"] = np.bincount(labels, minlength=len(classes)).tolist()
    return images, np.array(labels), counts


@torch.inference_mode()
def main(cache):
    torch.cuda.set_per_process_memory_fraction(0.38)
    torch.set_num_threads(2)
    src, sn = load(*SOURCE)
    dst, tn = load(*TARGET)
    classes = [name for name in tn if key(name) in set(map(key, sn))]
    assert len(classes) == 19
    rgb_seen, hashes = set(), []
    a, y, source = select(src, sn, classes, rgb_seen, hashes)
    b, test_y, target = select(dst, tn, classes, rgb_seen, hashes)
    print(source, target, flush=True)
    processor = AutoProcessor.from_pretrained(MODEL, revision=REV, use_fast=False)
    model = (
        AutoModel.from_pretrained(MODEL, revision=REV, dtype=torch.bfloat16)
        .eval()
        .cuda()
    )
    prompts = [f"a satellite photo of {name.replace('_', ' ')}." for name in classes]
    images = a + b
    vectors = []
    torch.cuda.synchronize()
    start = perf_counter()
    tokens = processor.tokenizer(
        prompts,
        padding="max_length",
        max_length=64,
        truncation=True,
        return_tensors="pt",
    ).to("cuda")
    text = normalize(model.get_text_features(**tokens).float()).cpu().numpy()
    scale = model.logit_scale.float().exp().item()
    for i in range(0, len(images), 16):
        pixels = processor.image_processor(
            images[i : i + 16], return_tensors="pt"
        ).pixel_values
        z = model.get_image_features(pixel_values=pixels.to("cuda", torch.bfloat16))
        vectors.append(normalize(z.float()).cpu().numpy())
        if i % 512 == 0:
            print(i, round(perf_counter() - start, 2), flush=True)
    x = np.concatenate(vectors)
    # The checkpoint's common logit bias cancels in the multiclass softmax.
    logits = scale * (x @ text.T)
    info = {
        "model": MODEL,
        "revision": REV,
        "source": source,
        "target": target,
        "classes": classes,
        "source_data": SOURCE,
        "target_data": TARGET,
        "scale": scale,
        "dim": x.shape[1],
        "shared_seconds": perf_counter() - start,
        "gpu": torch.cuda.get_device_name(),
        "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
    }
    print(info, flush=True)
    np.savez(
        cache, features=x, logits=logits, y=y, test_y=test_y, info=json.dumps(info)
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
