"""The real-text token pool `serve_run.py` draws its `PROMPTS=text` batches from.

Equal parts prose (WikiText-103 train), chat (UltraChat test, through the model's chat template)
and code (CodeParrot), each cut at `POOL_TOK` ids, in this model's own tokenizer, documents
joined by EOS. Built once per pod into `POOL`; the image has no `datasets` or `pyarrow`, so the
files come straight off the Hub and pyarrow is installed beside it, not into the image.
"""

from __future__ import annotations

import gzip
import json
import os
import subprocess
import sys

import numpy as np
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

MODEL = os.environ["MODEL"]
POOL = os.environ.get("POOL", "/tmp/textpool.npy")
POOL_TOK = int(os.environ.get("POOL_TOK", 10_000_000))
DEPS = "/tmp/pydeps"


def parquet(repo: str, path: str, column: str) -> list:
    try:
        import pyarrow.parquet as pq
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--target", DEPS, "pyarrow"], check=True)
        sys.path.insert(0, DEPS)
        import pyarrow.parquet as pq
    return pq.read_table(hf_hub_download(repo, path, repo_type="dataset"), columns=[column]).column(column).to_pylist()


def take(tok, docs, n: int) -> np.ndarray:
    """Ids of `docs` in order, EOS between documents, until `n`."""
    eos, out, have = tok.eos_token_id or 0, [], 0
    for i in range(0, len(docs), 256):
        for ids in tok(docs[i : i + 256], add_special_tokens=False).input_ids:
            out.append(np.asarray(ids + [eos], np.int32))
            have += len(ids) + 1
        if have >= n:
            return np.concatenate(out)[:n]
    raise SystemExit(f"source ran out at {have} ids, need {n}")


def main() -> None:
    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    lines = parquet("Salesforce/wikitext", "wikitext-103-raw-v1/train-00000-of-00002.parquet", "text")
    prose = ["".join(lines[i : i + 200]) for i in range(0, len(lines), 200)]
    chat = [tok.apply_chat_template(m, tokenize=False) for m in parquet(
        "HuggingFaceH4/ultrachat_200k", "data/test_sft-00000-of-00001-f7dfac4afe5b93f4.parquet", "messages")]
    with gzip.open(hf_hub_download("codeparrot/codeparrot-clean-valid", "file-000000000054.json.gz",
                                   repo_type="dataset"), "rt") as f:
        code = [json.loads(l)["content"] for l in f]
    parts = {name: take(tok, docs, POOL_TOK) for name, docs in
             (("wikitext-103-train", prose), ("ultrachat", chat), ("codeparrot", code))}
    np.save(POOL, np.concatenate(list(parts.values())))
    print(f"[textpool] {({k: len(v) for k, v in parts.items()})} ids -> {POOL}", flush=True)


if __name__ == "__main__":
    main()
