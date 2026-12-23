"""Training corpus loading, evaluation-split filtering, and non-overlapping 4-set chain construction."""

import hashlib
import json
from pathlib import Path
import warnings

import torch as t

from .steerer import STEPS_PER_SET
from .trainer import EpisodeSplit

FORBIDDEN_EVAL_SPLITS = frozenset({"target", "test", "eval", "evaluation"})
# Reference standalone trainer uses 1 evaluation passage per episode: 4 x (8 + 8 + 1) = 68 passages
# (paper Stage-2 RL experiments used 8-passage evaluation batches: 4 x (8 + 8 + 8) = 96 passages).
PASSAGES_PER_FOUR_SET_CHAIN = 4 * (2 * STEPS_PER_SET + 1)  # 68 distinct passages


def sha256_file(path: Path) -> str:
    """Computes SHA-256 hex digest using Python 3.10-compatible chunked reads."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def read_texts(path: Path, allowed_splits: set[str] | None = None) -> tuple[list[str], int]:
    """Reads training texts from .jsonl or .txt, rejecting evaluation splits (`target`, `test`, `eval`)."""
    if allowed_splits is None:
        allowed_splits = {"train", "warmup"}
    forbidden_requested = allowed_splits & FORBIDDEN_EVAL_SPLITS
    if forbidden_requested:
        raise ValueError(
            f"Refusing to train on evaluation split(s) {sorted(forbidden_requested)}. "
            "Keep evaluation passages strictly disjoint from controller training."
        )

    if path.suffix.lower() == ".jsonl":
        texts = []
        skipped = 0
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            split = str(obj.get("split", "train")).strip().lower()
            if split in allowed_splits:
                texts.append(obj["text"])
            else:
                skipped += 1
        return texts, skipped

    raw = path.read_text(encoding="utf-8")
    chunks = [p.strip() for p in raw.split("\n\n") if len(p.strip()) >= 32]
    if not chunks:
        chunks = [p.strip() for p in raw.splitlines() if len(p.strip()) >= 16]
    return chunks, 0


def _batch_signature(batch: tuple[t.Tensor, t.Tensor]) -> tuple[tuple[int, ...], tuple[int, ...]]:
    x, y = batch
    return (tuple(x.detach().cpu().flatten().tolist()), tuple(y.detach().cpu().flatten().tolist()))


def encode_windows(
    texts: list[str],
    tokenizer,
    max_positions: int,
    device: t.device,
) -> list[tuple[t.Tensor, t.Tensor]]:
    bos = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else 1
    eos = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 2
    batches = []
    for text in texts:
        ids = tokenizer.encode(text, add_special_tokens=False)[: max_positions - 2]
        if len(ids) < 4:
            continue
        seq = [bos, *ids, eos]
        x = t.tensor([seq[:-1]], dtype=t.long, device=device)
        y = t.tensor([seq[1:]], dtype=t.long, device=device)
        batches.append((x, y))
    if len(batches) < 16:
        raise ValueError(
            f"Corpus needs at least 16 non-trivial training passages after filtering (got {len(batches)})."
        )
    return batches


def build_four_set_chain(
    batches: list[tuple[t.Tensor, t.Tensor]],
    chain_idx: int,
    seed: int = 20260907,
    *,
    strict_unique: bool = False,
) -> list[EpisodeSplit]:
    """Constructs a 4-episode chain (4 x [8 warmup + 8 validation + 1 evaluation] = 68 passages).

    Deduplicates post-tokenization sequences first so identical or post-truncation-identical lines
    cannot silently repeat within a 68-passage chain.
    """
    unique_batches: list[tuple[t.Tensor, t.Tensor]] = []
    seen_sigs: set[tuple[tuple[int, ...], tuple[int, ...]]] = set()
    for b in batches:
        sig = _batch_signature(b)
        if sig not in seen_sigs:
            seen_sigs.add(sig)
            unique_batches.append(b)

    if len(unique_batches) < len(batches):
        dup_count = len(batches) - len(unique_batches)
        if strict_unique and len(unique_batches) < PASSAGES_PER_FOUR_SET_CHAIN:
            raise ValueError(
                f"Found {dup_count} duplicate tokenized windows, leaving {len(unique_batches)} unique "
                f"windows (< {PASSAGES_PER_FOUR_SET_CHAIN} required under strict_unique=True)."
            )
        warnings.warn(
            f"Dropped {dup_count} duplicate post-tokenization window(s) ({len(unique_batches)} unique remain).",
            UserWarning,
            stacklevel=2,
        )

    n = len(unique_batches)
    key = f"chain/{seed}/{chain_idx}"
    gen = t.Generator().manual_seed(int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "little"))
    if n >= PASSAGES_PER_FOUR_SET_CHAIN:
        perm = t.randperm(n, generator=gen).tolist()[:PASSAGES_PER_FOUR_SET_CHAIN]
    else:
        if strict_unique:
            raise ValueError(
                f"strict_unique=True requires at least {PASSAGES_PER_FOUR_SET_CHAIN} unique tokenized passages, got {n}."
            )
        warnings.warn(
            f"Training corpus has only {n} unique tokenized passages (< {PASSAGES_PER_FOUR_SET_CHAIN} needed "
            "for a zero-overlap 4-set chain); passages will repeat within this smoke-test chain.",
            UserWarning,
            stacklevel=2,
        )
        reps = (PASSAGES_PER_FOUR_SET_CHAIN + n - 1) // n
        perm = []
        for _ in range(reps):
            perm.extend(t.randperm(n, generator=gen).tolist())
        perm = perm[:PASSAGES_PER_FOUR_SET_CHAIN]

    episodes = []
    stride = 2 * STEPS_PER_SET + 1
    for ep in range(4):
        sl = perm[ep * stride : (ep + 1) * stride]
        warm = [unique_batches[idx] for idx in sl[:STEPS_PER_SET]]
        val = [unique_batches[idx] for idx in sl[STEPS_PER_SET : 2 * STEPS_PER_SET]]
        ev_x, ev_y = unique_batches[sl[2 * STEPS_PER_SET]]
        episodes.append(EpisodeSplit(warmup=warm, validation=val, evaluation=(ev_x, ev_y)))
    return episodes
