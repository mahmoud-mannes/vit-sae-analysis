"""Stage the ordered RB-0 inputs locally using the operator's own HF access."""

import argparse
import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

SOURCE = "ILSVRC/imagenet-1k"
REVISION = "49e2ee26f3810fb5a7536bbf732a7b07389a47b5"
SHARDS = (
    (
        "data/validation-00000-of-00014.parquet",
        "5c5ebbf7dacc851d646cf343bf12412adfb79992ae4b4f245a6ed7bd935b7e96",
    ),
    (
        "data/validation-00001-of-00014.parquet",
        "eb6ded350ef050296dec56969998b4d2d51075439afd18a661ed5bc77fc46110",
    ),
)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def stage(folder):
    folder.mkdir(parents=True, exist_ok=True)
    api = HfApi()
    api.auth_check(repo_id=SOURCE, repo_type="dataset")
    info = api.dataset_info(SOURCE, revision=REVISION, files_metadata=True)
    files = sorted(
        (
            s
            for s in info.siblings
            if s.rfilename.startswith("data/validation-")
            and s.rfilename.endswith(".parquet")
        ),
        key=lambda s: s.rfilename,
    )
    assert info.sha == REVISION and len(files) == 14
    for item in files[:2]:
        hf_hub_download(
            SOURCE,
            item.rfilename,
            repo_type="dataset",
            revision=REVISION,
            local_dir=folder,
        )
    combine(folder, [(item.rfilename, item.lfs.sha256) for item in files[:2]])


def combine(folder, shards):
    """Verify the two original shards and retain 5,000 untouched rows in order."""
    if tuple(shards) != SHARDS:
        raise ValueError("Expected the pinned official validation shards in order")
    selected = folder / "official.parquet"
    meta = {"source": SOURCE, "revision": REVISION, "split": "validation", "shards": []}
    total = 0
    writer = None
    try:
        for filename, expected in shards:
            if total == 5000:
                break
            path = folder / filename
            if sha(path) != expected:
                raise ValueError(f"Original shard digest mismatch for {filename}")
            table = pq.ParquetFile(path)
            n = min(5000 - total, table.metadata.num_rows)
            meta["shards"].append(
                {
                    "file": filename,
                    "sha256": expected,
                    "rows": n,
                    "available": table.metadata.num_rows,
                }
            )
            for batch in table.iter_batches(batch_size=128):
                if total == 5000:
                    break
                batch = batch.slice(0, min(len(batch), 5000 - total))
                if writer is None:
                    writer = pq.ParquetWriter(
                        selected, batch.schema, compression="NONE"
                    )
                writer.write_batch(batch)
                total += len(batch)
            print(filename, total, flush=True)
    finally:
        if writer is not None:
            writer.close()
    assert total == 5000
    meta["sha256"] = sha(selected)
    (folder / "official.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf8"
    )
    print(meta, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    stage(parser.parse_args().folder)
