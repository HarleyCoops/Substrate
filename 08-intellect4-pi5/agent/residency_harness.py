"""Closed-loop behavioral brick residency and NVMe KV prefix snapshot harness.

Implements:
  1. StoreHashLookahead: O(1) extraction of exact Layer 0..2 hash-routed bricks from the
     SUBI4ST v1 binary descriptor table (LSLOT_FFN_TID2EID = 27) to issue WARM before GEN.
  2. DualHorizonBrickScorer: Incremental tailer for --routes CSV maintaining a 256-position
     fast task-basin exponential scorer, a 65,536-position slow habitual exponential scorer,
     and persistent per-mode profiles (profile_code.json, profile_shell.json, profile_prose.json).
  3. KVPrefixSnapshotManager: Deterministic prefix hashing and atomic SAVE_KV / LOAD_KV management
     under /mnt/nvme/intellect4/kv-sessions/ (or configured directory).
"""

from __future__ import annotations

import array
import hashlib
import json
import math
import os
import shutil
import struct
import sys
import tempfile
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from .renderer_bridge import EngineSessionClient, PrefixContinuousStreamer

STORE_MAGIC = b"SUBI4ST\x00"
STORE_VERSION = 1
LSLOT_FFN_TID2EID = 27
DTYPE_I32 = 26

FAST_HORIZON_POSITIONS = 256.0
SLOW_HORIZON_POSITIONS = 65536.0
VALID_MODES: tuple[str, ...] = ("code", "shell", "prose")


@dataclass(frozen=True)
class StoreHeaderSummary:
    file_size: int
    bindex_offset: int
    bindex_length: int
    n_layers: int
    vocab_size: int
    n_routed_experts: int
    n_expert_used: int
    n_hash_layers: int
    max_expert_extent_bytes: int
    manifest_sha256_hex: str


def read_store_header_summary(store_path: Path) -> StoreHeaderSummary:
    with store_path.open("rb") as f:
        hdr = f.read(4096)
    if len(hdr) < 4096:
        raise ValueError(f"Store file too small for 4096-byte SUBI4ST header: {store_path}")
    magic, version, _endian = struct.unpack_from("<8sII", hdr, 0x000)
    if magic != STORE_MAGIC or version != STORE_VERSION:
        raise ValueError(f"Invalid SUBI4ST v1 header in {store_path}: magic={magic!r} version={version}")
    (
        file_size,
        _manifest_off,
        _manifest_len,
        bindex_off,
        bindex_len,
        _shared_off,
        _shared_len,
        _experts_off,
        _experts_len,
    ) = struct.unpack_from("<9Q", hdr, 0x010)
    u32_fields = struct.unpack_from("<24I", hdr, 0x058)
    n_layers = int(u32_fields[0])
    vocab_size = int(u32_fields[2])
    n_routed_experts = int(u32_fields[15])
    n_expert_used = int(u32_fields[16])
    n_hash_layers = int(u32_fields[17])
    _n_shared_tensors, max_exp_bytes = struct.unpack_from("<II", hdr, 0x0E0)
    manifest_sha = hdr[0x100:0x120].hex()
    return StoreHeaderSummary(
        file_size=int(file_size),
        bindex_offset=int(bindex_off),
        bindex_length=int(bindex_len),
        n_layers=n_layers,
        vocab_size=vocab_size,
        n_routed_experts=n_routed_experts,
        n_expert_used=n_expert_used,
        n_hash_layers=n_hash_layers,
        max_expert_extent_bytes=int(max_exp_bytes),
        manifest_sha256_hex=manifest_sha,
    )


class StoreHashLookahead:
    """Loads Layer 0..2 (or 0..K-1) tid2eid tables directly from SUBI4ST binary descriptors."""

    def __init__(
        self,
        store_path: Path,
        max_lookahead_layers: int = 3,
    ) -> None:
        self.store_path = Path(store_path)
        self.header = read_store_header_summary(self.store_path)
        avail_hash = min(self.header.n_hash_layers, self.header.n_layers)
        if max_lookahead_layers <= 0:
            self.lookahead_layers = 0
        else:
            self.lookahead_layers = min(int(max_lookahead_layers), avail_hash)

        self.top_k = self.header.n_expert_used
        self.vocab_size = self.header.vocab_size
        # Per-layer flat int32 array of length vocab_size * top_k
        self._tables: dict[int, array.array[int]] = {}
        self._load_tid2eid_tables()

    def _load_tid2eid_tables(self) -> None:
        if self.lookahead_layers <= 0:
            return
        expected_elems = self.vocab_size * self.top_k
        expected_bytes = expected_elems * 4
        part2b_base = self.header.bindex_offset + 8 * 64

        with self.store_path.open("rb") as f:
            for layer_idx in range(self.lookahead_layers):
                desc_off = part2b_base + (layer_idx * 32 + LSLOT_FFN_TID2EID) * 64
                f.seek(desc_off)
                desc = f.read(64)
                if len(desc) != 64:
                    raise ValueError(f"Truncated bindex descriptor at layer {layer_idx}")
                t_off, t_len, dtype_id, ndims, ne0, ne1, _ne2, _ne3, _rsv = struct.unpack(
                    "<QQIIQQQQQ", desc
                )
                if t_len == 0:
                    continue
                if dtype_id != DTYPE_I32 or t_len != expected_bytes:
                    raise ValueError(
                        f"Unexpected tid2eid descriptor at layer {layer_idx}: "
                        f"dtype={dtype_id} len={t_len} expected={expected_bytes} shape=({ne0},{ne1})"
                    )
                f.seek(t_off)
                raw = f.read(t_len)
                if len(raw) != t_len:
                    raise ValueError(f"Truncated tid2eid payload at layer {layer_idx}")
                arr = array.array("i")
                arr.frombytes(raw)
                if sys.byteorder != "little":
                    arr.byteswap()
                self._tables[layer_idx] = arr

    def lookahead_bricks(self, token_ids: Sequence[int]) -> list[tuple[int, int]]:
        """Return unique (layer, expert) bricks in execution order for the given token IDs."""
        if not token_ids or not self._tables:
            return []
        seen: set[tuple[int, int]] = set()
        ordered: list[tuple[int, int]] = []
        top_k = self.top_k
        vocab = self.vocab_size
        n_exp = self.header.n_routed_experts

        for layer_idx in sorted(self._tables):
            tbl = self._tables[layer_idx]
            for raw_tid in token_ids:
                tid = int(raw_tid)
                if tid < 0 or tid >= vocab:
                    continue
                base = tid * top_k
                for j in range(top_k):
                    eid = int(tbl[base + j])
                    if 0 <= eid < n_exp:
                        pair = (layer_idx, eid)
                        if pair not in seen:
                            seen.add(pair)
                            ordered.append(pair)
        return ordered

    def warm_for_tokens(
        self,
        client: EngineSessionClient,
        token_ids: Sequence[int],
    ) -> tuple[list[tuple[int, int]], int]:
        bricks = self.lookahead_bricks(token_ids)
        if not bricks:
            return [], 0
        loaded = client.warm(bricks)
        return bricks, loaded


def classify_prompt_mode(text: str) -> str:
    """Deterministic air-gapped heuristic classifier for per-mode residency profiles."""
    lower = text.lower()
    shell_markers = (
        "git ",
        "bash",
        "shell",
        "ls ",
        "grep ",
        "nvme",
        "systemctl",
        "/mnt/",
        "/proc/",
        "chmod",
        "runbook",
        "list_dir",
        "git_log",
    )
    code_markers = (
        "def ",
        "class ",
        "import ",
        "python",
        "assembly",
        "arm64",
        "function",
        "multiply",
        "calculate",
        "compute",
        "script",
        "json",
        "```",
    )
    shell_hits = sum(1 for m in shell_markers if m in lower)
    code_hits = sum(1 for m in code_markers if m in lower)
    if shell_hits > code_hits and shell_hits > 0:
        return "shell"
    if code_hits > 0:
        return "code"
    return "prose"


@dataclass
class PhaseTailResult:
    positions_delta: int
    rows_parsed: int
    updates_delta: int
    top_layer_experts: list[list[int]]


class DualHorizonBrickScorer:
    """Two-horizon rolling exponential brick scorer with persistent per-mode JSON profiles."""

    def __init__(
        self,
        routes_csv_path: Path | None = None,
        profile_dir: Path | None = None,
        fast_tau: float = FAST_HORIZON_POSITIONS,
        slow_tau: float = SLOW_HORIZON_POSITIONS,
        hash_layer_cutoff: int = 0,
    ) -> None:
        self.routes_csv_path = Path(routes_csv_path) if routes_csv_path is not None else None
        self.profile_dir = Path(profile_dir) if profile_dir is not None else None
        self.fast_decay = math.exp(-1.0 / float(fast_tau))
        self.slow_decay = math.exp(-1.0 / float(slow_tau))
        self.hash_layer_cutoff = int(hash_layer_cutoff)

        self.fast_scores: dict[tuple[int, int], float] = {}
        self.slow_scores: dict[tuple[int, int], float] = {}
        self.mode_priors: dict[str, dict[tuple[int, int], float]] = {m: {} for m in VALID_MODES}

        self.total_positions = 0
        self.total_updates = 0
        self._csv_offset = 0
        self._last_pos_tag: tuple[int, int] | None = None
        self._active_mode = "code"

        if self.profile_dir is not None:
            self.profile_dir.mkdir(parents=True, exist_ok=True)
            self._ensure_and_load_mode_profiles()

    def _profile_path(self, mode: str) -> Path:
        assert self.profile_dir is not None
        if mode not in VALID_MODES:
            raise ValueError(f"Unsupported residency profile mode: {mode!r}")
        return self.profile_dir / f"profile_{mode}.json"

    def _ensure_and_load_mode_profiles(self) -> None:
        assert self.profile_dir is not None
        for mode in VALID_MODES:
            p = self._profile_path(mode)
            if p.is_file():
                data = json.loads(p.read_text(encoding="utf-8"))
                bricks = data.get("bricks", {})
                parsed: dict[tuple[int, int], float] = {}
                for key, val in bricks.items():
                    l_str, e_str = key.split(":", 1)
                    parsed[(int(l_str), int(e_str))] = float(val)
                self.mode_priors[mode] = parsed
            else:
                self._write_mode_profile_file(mode, {})

    def _write_mode_profile_file(self, mode: str, scores: dict[tuple[int, int], float]) -> None:
        if self.profile_dir is None:
            return
        p = self._profile_path(mode)
        top_items = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:1024]
        payload = {
            "mode": mode,
            "fast_horizon_positions": FAST_HORIZON_POSITIONS,
            "slow_horizon_positions": SLOW_HORIZON_POSITIONS,
            "total_positions_observed": self.total_positions,
            "bricks": {f"{l}:{e}": round(score, 6) for (l, e), score in top_items if score > 1e-6},
        }
        tmp_dir = Path(tempfile.mkdtemp(prefix=f".prof_{mode}_", dir=str(self.profile_dir)))
        try:
            tmp_file = tmp_dir / p.name
            tmp_file.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            os.replace(tmp_file, p)
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    def set_mode(self, mode: str) -> None:
        if mode not in VALID_MODES:
            raise ValueError(f"Mode must be one of {VALID_MODES}, got {mode!r}")
        self._active_mode = mode

    @property
    def active_mode(self) -> str:
        return self._active_mode

    def _decay_step(self) -> None:
        fd = self.fast_decay
        sd = self.slow_decay
        for k in list(self.fast_scores.keys()):
            nv = self.fast_scores[k] * fd
            if nv < 1e-7:
                del self.fast_scores[k]
            else:
                self.fast_scores[k] = nv
        for k in list(self.slow_scores.keys()):
            nv = self.slow_scores[k] * sd
            if nv < 1e-7:
                del self.slow_scores[k]
            else:
                self.slow_scores[k] = nv

    def observe_position_bricks(
        self,
        bricks: Sequence[tuple[int, int]],
        mode: str | None = None,
    ) -> None:
        use_mode = mode or self._active_mode
        self._decay_step()
        self.total_positions += 1
        mode_map = self.mode_priors.setdefault(use_mode, {})
        for layer_idx, eid in bricks:
            key = (int(layer_idx), int(eid))
            self.fast_scores[key] = self.fast_scores.get(key, 0.0) + 1.0
            self.slow_scores[key] = self.slow_scores.get(key, 0.0) + 1.0
            mode_map[key] = mode_map.get(key, 0.0) * self.slow_decay + 1.0

    def tail_routes_csv(self, mode: str | None = None, top_k_report: int = 5) -> PhaseTailResult:
        """Incrementally read newly appended lines from --routes CSV and update both horizons."""
        use_mode = mode or self._active_mode
        if self.routes_csv_path is None or not self.routes_csv_path.is_file():
            return PhaseTailResult(0, 0, 0, [])

        with self.routes_csv_path.open("rb") as f:
            f.seek(self._csv_offset)
            chunk = f.read()

        if not chunk:
            return PhaseTailResult(0, 0, 0, [])

        last_nl = chunk.rfind(b"\n")
        if last_nl < 0:
            return PhaseTailResult(0, 0, 0, [])

        complete = chunk[: last_nl + 1]
        self._csv_offset += len(complete)
        lines = complete.decode("utf-8", errors="replace").splitlines()

        phase_counter: Counter[tuple[int, int]] = Counter()
        pending_pos_bricks: list[tuple[int, int]] = []
        positions_delta = 0
        rows_parsed = 0

        for raw_line in lines:
            line = raw_line.strip()
            if not line or line.startswith("layer"):
                continue
            parts = line.split(",")
            if len(parts) < 4:
                continue
            try:
                layer_idx = int(parts[0])
                batch_n = int(parts[1])
                tok_off = int(parts[2])
                experts = [int(x) for x in parts[3:] if x]
            except ValueError:
                continue

            rows_parsed += 1
            pos_tag = (batch_n, tok_off)
            if self._last_pos_tag is not None and (layer_idx == 0 or pos_tag != self._last_pos_tag):
                if pending_pos_bricks:
                    self.observe_position_bricks(pending_pos_bricks, mode=use_mode)
                    positions_delta += 1
                    pending_pos_bricks = []
            self._last_pos_tag = pos_tag

            for eid in experts:
                pair = (layer_idx, eid)
                pending_pos_bricks.append(pair)
                phase_counter[pair] += 1

        if pending_pos_bricks:
            self.observe_position_bricks(pending_pos_bricks, mode=use_mode)
            positions_delta += 1
            self._last_pos_tag = None

        updates_delta = max(1, positions_delta // 16) if positions_delta > 0 else 0
        self.total_updates += updates_delta

        if self.profile_dir is not None and positions_delta > 0:
            self._write_mode_profile_file(use_mode, self.mode_priors.get(use_mode, {}))

        # Prefer learned-layer recurrence when reporting top bricks if learned layers exist, else all layers.
        learned_counts = [
            (pair, cnt)
            for pair, cnt in phase_counter.items()
            if pair[0] >= self.hash_layer_cutoff
        ]
        pool = learned_counts if learned_counts else list(phase_counter.items())
        pool.sort(key=lambda item: (-item[1], item[0][0], item[0][1]))
        top_le = [[l, e] for (l, e), _ in pool[:top_k_report]]

        return PhaseTailResult(
            positions_delta=positions_delta,
            rows_parsed=rows_parsed,
            updates_delta=updates_delta,
            top_layer_experts=top_le,
        )

    def save_all_profiles(self) -> None:
        if self.profile_dir is None:
            return
        for mode in VALID_MODES:
            self._write_mode_profile_file(mode, self.mode_priors.get(mode, {}))

    def rank_habitual_bricks(
        self,
        mode: str | None = None,
        limit: int | None = None,
    ) -> list[tuple[int, int]]:
        use_mode = mode or self._active_mode
        prior = self.mode_priors.get(use_mode, {})
        keys = set(self.slow_scores.keys()) | set(prior.keys())
        scored: list[tuple[float, tuple[int, int]]] = []
        for k in keys:
            val = self.slow_scores.get(k, 0.0) + 0.5 * prior.get(k, 0.0)
            if val > 0.0:
                scored.append((val, k))
        scored.sort(key=lambda item: (-item[0], item[1][0], item[1][1]))
        out = [k for _, k in scored]
        return out[:limit] if limit is not None else out

    def rank_active_basin_bricks(
        self,
        exclude: set[tuple[int, int]] | None = None,
        mode: str | None = None,
        limit: int = 64,
    ) -> list[tuple[int, int]]:
        use_mode = mode or self._active_mode
        excl = exclude or set()
        prior = self.mode_priors.get(use_mode, {})
        keys = set(self.fast_scores.keys()) | set(prior.keys())
        scored: list[tuple[float, tuple[int, int]]] = []
        for k in keys:
            if k in excl:
                continue
            val = self.fast_scores.get(k, 0.0) + 0.15 * prior.get(k, 0.0)
            if val > 0.0:
                scored.append((val, k))
        scored.sort(key=lambda item: (-item[0], item[1][0], item[1][1]))
        return [k for _, k in scored[: max(0, int(limit))]]

    def steer_idle_window(
        self,
        client: EngineSessionClient,
        mode: str | None = None,
        pin_fraction: float = 0.35,
        warm_limit: int = 64,
    ) -> dict[str, int]:
        """Pin top habitual bricks (capped <= 50% of slots) and warm top active-basin bricks."""
        st = client.stats()
        slots = int(st.get("slots", 0))
        max_engine_pin = slots // 2
        if max_engine_pin <= 0:
            return {"pinned": 0, "warmed_loaded": 0, "pin_candidates": 0, "warm_candidates": 0}

        pin_budget = min(max(1, int(slots * float(pin_fraction))), max_engine_pin)
        pin_list = self.rank_habitual_bricks(mode=mode, limit=pin_budget)
        warm_list = self.rank_active_basin_bricks(
            exclude=set(pin_list),
            mode=mode,
            limit=min(int(warm_limit), max(1, slots - len(pin_list))),
        )

        client.unpin_all()
        pinned_cnt = client.pin(pin_list) if pin_list else 0
        warmed_cnt = client.warm(warm_list) if warm_list else 0
        return {
            "pinned": pinned_cnt,
            "warmed_loaded": warmed_cnt,
            "pin_candidates": len(pin_list),
            "warm_candidates": len(warm_list),
        }


class KVPrefixSnapshotManager:
    """Manages NVMe SAVE_KV / LOAD_KV prefix snapshots for fast < 0.35 s (estimated) session start."""

    def __init__(
        self,
        kv_dir: Path,
        store_fingerprint: str,
    ) -> None:
        self.kv_dir = Path(kv_dir)
        self.kv_dir.mkdir(parents=True, exist_ok=True)
        self.store_fingerprint = store_fingerprint

    def _prefix_digest(self, prefix_ids: Sequence[int]) -> str:
        h = hashlib.sha256()
        h.update(self.store_fingerprint.encode("ascii"))
        h.update(b":")
        h.update(",".join(str(int(x)) for x in prefix_ids).encode("ascii"))
        return h.hexdigest()[:20]

    def snapshot_paths(self, prefix_ids: Sequence[int]) -> tuple[Path, Path]:
        digest = self._prefix_digest(prefix_ids)
        return self.kv_dir / f"prefix_{digest}.kv", self.kv_dir / f"prefix_{digest}.json"

    def save_prefix(
        self,
        client: EngineSessionClient,
        prefix_ids: Sequence[int],
        label: str = "system_tools",
    ) -> dict[str, Any]:
        ids_list = [int(x) for x in prefix_ids]
        st = client.stats()
        cur_pos = int(st.get("pos", 0))
        if cur_pos != len(ids_list):
            raise ValueError(
                f"Cannot save KV snapshot: engine pos={cur_pos} != len(prefix_ids)={len(ids_list)}"
            )
        kv_path, meta_path = self.snapshot_paths(ids_list)
        tmp_dir = Path(tempfile.mkdtemp(prefix=".kv_save_", dir=str(self.kv_dir)))
        try:
            tmp_kv = tmp_dir / kv_path.name
            tmp_meta = tmp_dir / meta_path.name
            t0 = time.monotonic()
            client.save_kv(tmp_kv)
            save_s = time.monotonic() - t0
            meta = {
                "label": label,
                "store_fingerprint": self.store_fingerprint,
                "pos": len(ids_list),
                "token_ids": ids_list,
                "kv_bytes": tmp_kv.stat().st_size,
                "save_seconds": round(save_s, 6),
                "created_unix": int(time.time()),
            }
            tmp_meta.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
            os.replace(tmp_kv, kv_path)
            os.replace(tmp_meta, meta_path)
            meta["kv_path"] = str(kv_path)
            return meta
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    def restore_longest_prefix(
        self,
        client: EngineSessionClient,
        streamer: PrefixContinuousStreamer,
        target_full_ids: Sequence[int],
    ) -> tuple[int, float, dict[str, Any] | None]:
        """Restore the longest saved strict prefix (< len(target_full_ids)) into the engine KV cache."""
        full_list = [int(x) for x in target_full_ids]
        best_meta: dict[str, Any] | None = None
        best_kv: Path | None = None
        best_len = 0

        for meta_path in sorted(self.kv_dir.glob("prefix_*.json")):
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if meta.get("store_fingerprint") != self.store_fingerprint:
                continue
            snap_ids = [int(x) for x in meta.get("token_ids", [])]
            slen = len(snap_ids)
            # Strict prefix (< len(full_list)) so at least 1 token remains for GEN 1 prefill+sample.
            if 0 < slen < len(full_list) and slen > best_len and full_list[:slen] == snap_ids:
                kv_candidate = meta_path.with_suffix(".kv")
                if kv_candidate.is_file():
                    best_len = slen
                    best_meta = meta
                    best_kv = kv_candidate

        if best_kv is None or best_meta is None:
            return 0, 0.0, None

        t0 = time.monotonic()
        loaded_pos = client.load_kv(best_kv)
        elapsed_s = time.monotonic() - t0
        streamer.attach_loaded_kv_prefix(best_meta["token_ids"])
        return loaded_pos, elapsed_s, {**best_meta, "kv_path": str(best_kv), "load_seconds": elapsed_s}


class ClosedLoopResidencyHarness:
    """Unified Gate 4 residency steering + KV prefix manager for Prime Agent turns."""

    def __init__(
        self,
        store_path: Path,
        routes_csv_path: Path | None = None,
        profile_dir: Path | None = None,
        kv_dir: Path | None = None,
        max_lookahead_layers: int = 3,
        enabled: bool = True,
    ) -> None:
        self.enabled = bool(enabled)
        self.lookahead = StoreHashLookahead(store_path, max_lookahead_layers=max_lookahead_layers)
        self.scorer = DualHorizonBrickScorer(
            routes_csv_path=routes_csv_path,
            profile_dir=profile_dir,
            hash_layer_cutoff=self.lookahead.header.n_hash_layers,
        )
        self.kv_manager = (
            KVPrefixSnapshotManager(kv_dir, self.lookahead.header.manifest_sha256_hex)
            if kv_dir is not None
            else None
        )
        self.last_lookahead_bricks: list[tuple[int, int]] = []
        self.last_lookahead_loaded = 0
        self.last_idle_steer: dict[str, int] = {
            "pinned": 0,
            "warmed_loaded": 0,
            "pin_candidates": 0,
            "warm_candidates": 0,
        }

    def on_user_text(self, text: str) -> str:
        mode = classify_prompt_mode(text)
        self.scorer.set_mode(mode)
        return mode

    def pre_prefill_lookahead(
        self,
        client: EngineSessionClient,
        delta_ids: Sequence[int],
    ) -> tuple[list[tuple[int, int]], int]:
        if not self.enabled:
            self.last_lookahead_bricks = []
            self.last_lookahead_loaded = 0
            return [], 0
        bricks, loaded = self.lookahead.warm_for_tokens(client, delta_ids)
        self.last_lookahead_bricks = bricks
        self.last_lookahead_loaded = loaded
        return bricks, loaded

    def post_phase_tail(self, top_k_report: int = 5) -> PhaseTailResult:
        return self.scorer.tail_routes_csv(top_k_report=top_k_report)

    def on_idle_or_tool_window(
        self,
        client: EngineSessionClient,
        pin_fraction: float = 0.35,
        warm_limit: int = 64,
    ) -> dict[str, int]:
        if not self.enabled:
            self.last_idle_steer = {
                "pinned": 0,
                "warmed_loaded": 0,
                "pin_candidates": 0,
                "warm_candidates": 0,
            }
            return self.last_idle_steer
        self.last_idle_steer = self.scorer.steer_idle_window(
            client,
            mode=self.scorer.active_mode,
            pin_fraction=pin_fraction,
            warm_limit=warm_limit,
        )
        return self.last_idle_steer
