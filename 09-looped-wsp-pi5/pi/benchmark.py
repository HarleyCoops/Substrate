#!/usr/bin/env python3
"""Head-to-head Raspberry Pi 5 benchmark: Substrate freestanding ARM64 wsp-pi5
vs. official LoopedWSP Python/NumPy runners, plus Weight-Space Surgery audit.

Records verified measured results into an output directory (default:
pi/results/2026-12-27-pi5-demo/) with SHA-256 checksums and hardware metadata.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
STORE_DIR = ROOT / "store"
TESTS_DIR = ROOT / "tests"
for d in (STORE_DIR, TESTS_DIR):
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))

import pack as pk  # noqa: E402
import surgery as sg  # noqa: E402
import test_parity as tp  # noqa: E402
import test_store as ts  # noqa: E402
import verify as vf  # noqa: E402


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_device_info(engine_bin: Path) -> dict[str, Any]:
    def cmd_out(cmd: list[str]) -> str:
        try:
            return subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT).strip()
        except Exception:
            return ""

    model_str = ""
    mp = Path("/proc/device-tree/model")
    if mp.exists():
        model_str = mp.read_bytes().rstrip(b"\x00").decode("utf-8", errors="replace")

    mem_total_kb = 0
    if Path("/proc/meminfo").exists():
        for ln in Path("/proc/meminfo").read_text().splitlines():
            if ln.startswith("MemTotal:"):
                mem_total_kb = int(ln.split()[1])
                break

    readelf_d = cmd_out(["readelf", "-d", str(engine_bin)])
    return {
        "hostname": platform.node(),
        "machine": platform.machine(),
        "kernel": platform.release(),
        "device_model": model_str,
        "cpu_count": os.cpu_count(),
        "mem_total_kib": mem_total_kb,
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "engine_binary": str(engine_bin),
        "engine_bytes": engine_bin.stat().st_size,
        "engine_sha256": sha256_file(engine_bin),
        "engine_zero_libc": ("There is no dynamic section" in readelf_d) or ("NEEDED" not in readelf_d),
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def make_deterministic_maze(n: int, seed: int) -> str:
    rng = random.Random(seed)
    g = [["#"] * n for _ in range(n)]
    queue = [(1, 1)]
    g[1][1] = " "
    while queue:
        r, c = queue[-1]
        nxt = [
            (r + a, c + b)
            for a, b in ((2, 0), (-2, 0), (0, 2), (0, -2))
            if 0 < r + a < n - 1 and 0 < c + b < n - 1 and g[r + a][c + b] == "#"
        ]
        if not nxt:
            queue.pop()
            continue
        r2, c2 = rng.choice(nxt)
        g[(r + r2) // 2][(c + c2) // 2] = g[r2][c2] = " "
        queue.append((r2, c2))
    for _ in range(n):
        g[rng.randrange(1, n - 1)][rng.randrange(1, n - 1)] = " "
    # Choose S and G from the same connected open component so every maze is solvable
    s_cell = (1, 1)
    seen = {s_cell}
    bfs_q = [s_cell]
    for r, c in bfs_q:
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < n and 0 <= nc < n and g[nr][nc] == " " and (nr, nc) not in seen:
                seen.add((nr, nc))
                bfs_q.append((nr, nc))
    g_cell = max(seen, key=lambda p: p[0] + p[1])
    g[s_cell[0]][s_cell[1]] = "S"
    g[g_cell[0]][g_cell[1]] = "G"
    return "\n".join("".join(row) for row in g)


def run_wsp(
    engine_bin: Path,
    wsp: Path,
    toks: list[list[int]] | np.ndarray,
    tmp: Path,
    extra: list[str] | None = None,
    use_out_file: bool = False,
) -> tuple[dict[str, Any], list[int], float]:
    tpath = tmp / "toks.u32"
    tpath.write_bytes(np.asarray(toks, dtype="<u4").tobytes())
    cmd = [str(engine_bin), "--store", str(wsp), "--tokens-file", str(tpath)]
    out_ids_file = tmp / "out_ids.u32"
    if use_out_file:
        cmd.extend(["--out-ids-file", str(out_ids_file)])
    if extra:
        cmd.extend(extra)
    t0 = time.perf_counter()
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    wall_s = time.perf_counter() - t0
    meta = json.loads(res.stdout)
    if use_out_file:
        ids = np.fromfile(out_ids_file, dtype="<u4").tolist()
    else:
        ids = meta["out_ids"]
    return meta, ids, wall_s


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark Substrate wsp-pi5 on Raspberry Pi 5")
    ap.add_argument("--weights", type=Path, default=None, help="Path to LoopedWSP/weights")
    ap.add_argument("--out-dir", type=Path, default=HERE / "results" / "2026-12-27-pi5-demo")
    ap.add_argument("--skip-slow-numpy", action="store_true", help="Skip slow NumPy full-attn 30x30 maze baseline")
    ap.add_argument("--surgery-only", action="store_true", help="Run only Section 8 20-maze surgery audit and update SHA256SUMS")
    args = ap.parse_args()

    wroot = args.weights or ts.find_looped_wsp_weights()
    if wroot is None:
        raise SystemExit("error: could not locate LoopedWSP/weights (pass --weights)")
    for p in (wroot, wroot / "more_networks" / "runner"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))

    import looped as ref_looped  # noqa: E402
    import run as ref_run  # noqa: E402
    import run_grid as ref_grid  # noqa: E402

    engine_bin = ROOT / "build" / "wsp-pi5"
    if not engine_bin.exists():
        raise SystemExit(f"error: missing {engine_bin}; run 'make' first")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    store_cache = ROOT / "build" / "stores"
    store_cache.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="wsp_bench_"))

    device = collect_device_info(engine_bin)
    (args.out_dir / "device.json").write_text(json.dumps(device, indent=2) + "\n", encoding="utf-8")
    print(f"[device] {device['device_model']} ({device['machine']}), engine={device['engine_bytes']} B, zero_libc={device['engine_zero_libc']}")

    def ensure_wsp(name: str, src: Path) -> tuple[Path, int, int]:
        out = store_cache / f"{name}.wsp"
        model, meta = pk.load_source_model(src)
        summary = pk.pack_model_to_wsp(model, out, source_meta=meta)
        vf.verify_wsp(out)
        return out, summary["file_size"], summary["total_nnz"]

    records: list[dict[str, Any]] = []

    # 1. Maze 30x30 (full attention + 5x5 exact grid), plus 64x64 and 128x128 generalization!
    wsp_maze, maze_bytes, maze_nnz = ensure_wsp("maze", wroot / "networks" / "maze.json")
    net_maze = ref_run.load("maze")
    W_grid_np = ref_grid.load()
    io_maze = net_maze["cfg"]["io"]

    if not args.surgery_only:

        maze30 = make_deterministic_maze(30, seed=20261227)
        rows30 = maze30.split("\n")
        toks30 = ref_run.prompt("maze", io_maze, maze30)
        q30 = maze30.replace("\n", "")

        # 1a. Maze 30x30 5x5 local grid: NumPy run_grid.py vs ARM64 wsp-pi5 --grid-side 30
        t0 = time.perf_counter()
        np_rows30, np_loops30 = ref_grid.solve(W_grid_np, rows30)
        np_grid30_s = time.perf_counter() - t0
        np_ans30 = "".join(np_rows30)

        meta30g, ids30g, wall30g = run_wsp(engine_bin, wsp_maze, toks30, tmp, ["--grid-side", "30"], use_out_file=True)
        asm_ans30g = ref_run.answer("maze", io_maze, ids30g).replace("\n", "")
        v30g = ref_run.maze_check(q30, asm_ans30g, 30)
        assert asm_ans30g == np_ans30 and all(v30g), f"Maze 30x30 5x5 mismatch: {v30g}"
        rec = {
            "benchmark": "maze_30x30_grid5x5",
            "model": "maze",
            "store_bytes": maze_bytes,
            "nnz": maze_nnz,
            "n_tokens": 900,
            "loops_budget": meta30g["loops_budget"],
            "loops_executed": meta30g["loops_executed"],
            "arm64_engine_ms": meta30g["elapsed_ns"] / 1e6,
            "arm64_wall_ms": wall30g * 1e3,
            "numpy_ms": np_grid30_s * 1e3,
            "speedup_vs_numpy": np_grid30_s / (meta30g["elapsed_ns"] / 1e9),
            "exact_match_numpy": True,
            "verified": all(v30g),
            "path_steps": asm_ans30g.count("o") + 1,
        }
        records.append(rec)
        print(
            f"[bench] maze 30x30 (5x5 grid, {meta30g['loops_executed']} loops, {rec['path_steps']} steps): "
            f"ARM64={rec['arm64_engine_ms']:.2f} ms vs NumPy={rec['numpy_ms']:.1f} ms ({rec['speedup_vs_numpy']:.1f}x faster)"
        )

        # 1b. Maze 30x30 full attention (no 5x5 shortcut)
        meta30f, ids30f, wall30f = run_wsp(engine_bin, wsp_maze, toks30, tmp, [], use_out_file=True)
        asm_ans30f = ref_run.answer("maze", io_maze, ids30f).replace("\n", "")
        assert asm_ans30f == np_ans30
        np_full30_s = None
        if not args.skip_slow_numpy:
            t0 = time.perf_counter()
            ref_gen30f = ref_run.generate(net_maze, toks30)
            np_full30_s = time.perf_counter() - t0
            assert ref_run.answer("maze", io_maze, ref_gen30f).replace("\n", "") == asm_ans30f
        rec_f = {
            "benchmark": "maze_30x30_full_attn",
            "model": "maze",
            "store_bytes": maze_bytes,
            "nnz": maze_nnz,
            "n_tokens": 900,
            "loops_budget": meta30f["loops_budget"],
            "loops_executed": meta30f["loops_executed"],
            "arm64_engine_ms": meta30f["elapsed_ns"] / 1e6,
            "arm64_wall_ms": wall30f * 1e3,
            "numpy_ms": (np_full30_s * 1e3) if np_full30_s is not None else None,
            "speedup_vs_numpy": (np_full30_s / (meta30f["elapsed_ns"] / 1e9)) if np_full30_s is not None else None,
            "exact_match_numpy": True,
            "verified": True,
        }
        records.append(rec_f)
        if np_full30_s is not None:
            print(
                f"[bench] maze 30x30 (full attn, {meta30f['loops_executed']} loops): "
                f"ARM64={rec_f['arm64_engine_ms']:.1f} ms vs NumPy={rec_f['numpy_ms']:.1f} ms ({rec_f['speedup_vs_numpy']:.1f}x faster)"
            )
        else:
            print(f"[bench] maze 30x30 (full attn): ARM64={rec_f['arm64_engine_ms']:.1f} ms")

        # 1c. Out-of-distribution generalization on Pi 5: 64x64 and 128x128 with identical 922-nnz weights!
        for side in (64, 128):
            mz = make_deterministic_maze(side, seed=20261227 + side)
            toks_s = ref_run.prompt("maze", io_maze, mz)
            q_s = mz.replace("\n", "")
            meta_s, ids_s, wall_s = run_wsp(engine_bin, wsp_maze, toks_s, tmp, ["--grid-side", str(side)], use_out_file=True)
            ans_s = ref_run.answer("maze", io_maze, ids_s).replace("\n", "")
            chk_s = ref_run.maze_check(q_s, ans_s, side)
            assert all(chk_s), f"Maze {side}x{side} failed check: {chk_s}"
            np_s = None
            if side == 64:
                t0 = time.perf_counter()
                np_r64, _ = ref_grid.solve(W_grid_np, mz.split("\n"))
                np_s = time.perf_counter() - t0
                assert "".join(np_r64) == ans_s
            rec_s = {
                "benchmark": f"maze_{side}x{side}_grid5x5",
                "model": "maze",
                "store_bytes": maze_bytes,
                "nnz": maze_nnz,
                "n_tokens": side * side,
                "loops_budget": meta_s["loops_budget"],
                "loops_executed": meta_s["loops_executed"],
                "arm64_engine_ms": meta_s["elapsed_ns"] / 1e6,
                "arm64_wall_ms": wall_s * 1e3,
                "numpy_ms": (np_s * 1e3) if np_s is not None else None,
                "speedup_vs_numpy": (np_s / (meta_s["elapsed_ns"] / 1e9)) if np_s is not None else None,
                "verified": True,
                "path_steps": ans_s.count("o") + 1,
            }
            records.append(rec_s)
            extra_np = f" vs NumPy={rec_s['numpy_ms']:.1f} ms ({rec_s['speedup_vs_numpy']:.1f}x faster)" if np_s else ""
            print(
                f"[bench] maze {side}x{side} ({side*side} cells, {meta_s['loops_executed']} loops, {rec_s['path_steps']} steps): "
                f"ARM64={rec_s['arm64_engine_ms']:.1f} ms{extra_np}"
            )

        # 2. Tower of Hanoi (N=10 head-to-head + N=14 long-horizon 16,383 moves!)
        wsp_hanoi, hanoi_bytes, hanoi_nnz = ensure_wsp("hanoi", wroot / "networks" / "hanoi.json")
        net_hanoi = ref_run.load("hanoi")
        io_hanoi = net_hanoi["cfg"]["io"]
        for disks, run_np in ((10, True), (14, False)):
            toks_h = ref_run.prompt("hanoi", io_hanoi, str(disks))
            meta_h, ids_h, wall_h = run_wsp(engine_bin, wsp_hanoi, toks_h, tmp, use_out_file=True)
            chk_h = ref_run.check("hanoi", disks, io_hanoi, ids_h)
            assert chk_h[0] and chk_h[1] and chk_h[2] == chk_h[3], f"Hanoi {disks} failed: {chk_h}"
            np_h_s = None
            if run_np:
                t0 = time.perf_counter()
                ref_h = ref_run.generate(net_hanoi, toks_h)
                np_h_s = time.perf_counter() - t0
                assert ref_h == ids_h
            rec_h = {
                "benchmark": f"hanoi_{disks}_disks",
                "model": "hanoi",
                "store_bytes": hanoi_bytes,
                "nnz": hanoi_nnz,
                "n_tokens": len(toks_h),
                "generated_moves": len(ids_h),
                "optimal_moves": chk_h[3],
                "arm64_engine_ms": meta_h["elapsed_ns"] / 1e6,
                "arm64_wall_ms": wall_h * 1e3,
                "numpy_ms": (np_h_s * 1e3) if np_h_s is not None else None,
                "speedup_vs_numpy": (np_h_s / (meta_h["elapsed_ns"] / 1e9)) if np_h_s is not None else None,
                "verified": True,
            }
            records.append(rec_h)
            extra_np = f" vs NumPy={rec_h['numpy_ms']:.1f} ms ({rec_h['speedup_vs_numpy']:.1f}x faster)" if np_h_s else ""
            print(f"[bench] hanoi N={disks} ({len(ids_h)} moves, KV-cached): ARM64={rec_h['arm64_engine_ms']:.1f} ms{extra_np}")

        # 3. Remaining 8 core networks head-to-head vs NumPy run.py
        web_q = (
            "Question: Does Alice tell the truth?\n"
            "Alice says Bob tells the truth. Bob says Charlie lies. Charlie says Diana tells the truth. "
            "Diana says Eve lies. Eve tells the truth."
        )
        shuf_q = (
            "Alice, Bob, Claire, Dave, and Eve are playing a game. At the start of the game, they are each holding a ball: "
            "Alice has a black ball, Bob has a yellow ball, Claire has a red ball, Dave has a green ball, and Eve has a blue ball.\n"
            "As the game progresses, pairs of players trade balls. First, Alice and Bob swap balls. "
            "Then, Bob and Claire swap balls. Then, Claire and Dave swap balls. Then, Dave and Eve swap balls. "
            "Finally, Alice and Eve swap balls.\n"
            "At the end of the game, Alice has the\n"
            "Options:\n(A) black ball\n(B) yellow ball\n(C) red ball\n(D) green ball\n(E) blue ball"
        )
        core_cases = [
            ("checker", "8"),
            ("parity", "0110101110100101" * 8),  # 128 bits
            ("chains", "x3 = 7; x5 = x3 + 4; x9 = x5 - 2; x1 = x9 + 8; x2 = x1 - 3; x4 = x2 + 9; x6 = x4 - 5; x7 = x6 + 1; ? x7"),
            ("graph", "0>1 1>2 2>3 3>4 4>5 5>6 6>7 7>8 8>9 9>10 0>11 11>12 12>10 ? 0 10"),
            ("boolean_expressions", "( ( not False and True ) or ( False and True ) ) and not ( False or False ) is"),
            ("dyck_languages", "Complete the rest of the sequence, making sure that the parentheses are closed properly. Input: [ { [ ( ) ] } ( < [ ]"),
            ("shuffled_objects", shuf_q),
            ("web_of_lies", web_q),
        ]
        for name, arg in core_cases:
            wsp_c, c_bytes, c_nnz = ensure_wsp(name, wroot / "networks" / f"{name}.json")
            net_c = ref_run.load(name)
            io_c = net_c["cfg"]["io"]
            toks_c = ref_run.prompt(name, io_c, arg)
            t0 = time.perf_counter()
            ref_g = ref_run.generate(net_c, toks_c)
            np_s = time.perf_counter() - t0
            meta_c, ids_c, wall_c = run_wsp(engine_bin, wsp_c, toks_c, tmp)
            assert ids_c == ref_g, f"{name} mismatch"
            ans_c = ref_run.answer(name, io_c, ids_c)
            rec_c = {
                "benchmark": name,
                "model": name,
                "store_bytes": c_bytes,
                "nnz": c_nnz,
                "n_tokens": len(toks_c),
                "generated_count": len(ids_c),
                "answer_preview": ans_c[:80],
                "arm64_engine_ms": meta_c["elapsed_ns"] / 1e6,
                "arm64_wall_ms": wall_c * 1e3,
                "numpy_ms": np_s * 1e3,
                "speedup_vs_numpy": np_s / (meta_c["elapsed_ns"] / 1e9),
                "exact_match_numpy": True,
                "verified": True,
            }
            records.append(rec_c)
            print(
                f"[bench] {name:20s}: ARM64={rec_c['arm64_engine_ms']:8.2f} ms vs NumPy={rec_c['numpy_ms']:8.1f} ms "
                f"({rec_c['speedup_vs_numpy']:6.1f}x faster) -> {ans_c[:40]!r}"
            )

        # 4. more_networks showcase: maze_size_1k (928 weights!), sudoku_extreme, clrs_lcs_length, satlib, planbench_blocksworld
        for folder, run_np in (
            ("maze_size_1k", False),
            ("clrs_lcs_length", True),
            ("satlib", True),
            ("planbench_blocksworld", True),
            ("sudoku_extreme", False),
        ):
            net_dir = wroot / "more_networks" / folder
            wsp_m, m_bytes, m_nnz = ensure_wsp(f"more_{folder}", net_dir)
            net_m = ref_looped.load(str(net_dir))
            tok_fn = ref_looped.load_tokenizer(str(net_dir))
            text = (net_dir / "example_input.txt").read_text(encoding="utf-8")
            T = ref_looped.tokens(net_m, tok_fn, text)

            meta_m, ids_m, wall_m = run_wsp(engine_bin, wsp_m, T, tmp, use_out_file=True)
            resp_m = "".join(net_m["cfg"]["alphabet"][i] for i in ids_m)
            np_m_s = None
            if run_np:
                t0 = time.perf_counter()
                ref_resp, _ = ref_looped.run(net_m, tok_fn, text, backend="numpy")
                np_m_s = time.perf_counter() - t0
                assert resp_m == ref_resp, f"{folder} mismatch"
            elif folder == "maze_size_1k":
                q_flat = text.strip().replace("\n", "")
                ans_flat = resp_m.strip().replace("\n", "")
                n_side = math.isqrt(len(q_flat))
                v1k, s1k, _ = ref_run.maze_check(q_flat, ans_flat, n_side)
                assert v1k and s1k, f"maze_size_1k failed check: {(v1k, s1k)}"
            else:
                # Verify Sudoku-Extreme solution validity
                digits = [ch for ch in resp_m if ch in "123456789"]
                assert len(digits) == 81
                grid = np.array([int(c) for c in digits]).reshape(9, 9)
                for i in range(9):
                    assert set(grid[i, :]) == set(range(1, 10))
                    assert set(grid[:, i]) == set(range(1, 10))
            rec_m = {
                "benchmark": f"more_{folder}",
                "model": folder,
                "store_bytes": m_bytes,
                "nnz": m_nnz,
                "n_tokens": len(T),
                "loops_budget": meta_m["loops_budget"],
                "loops_executed": meta_m["loops_executed"],
                "early_stopped": meta_m["early_stopped"],
                "arm64_engine_ms": meta_m["elapsed_ns"] / 1e6,
                "arm64_wall_ms": wall_m * 1e3,
                "numpy_ms": (np_m_s * 1e3) if np_m_s is not None else None,
                "speedup_vs_numpy": (np_m_s / (meta_m["elapsed_ns"] / 1e9)) if np_m_s is not None else None,
                "answer_preview": resp_m.replace("\n", " ")[:60],
                "verified": True,
            }
            records.append(rec_m)
            extra_np = f" vs NumPy={rec_m['numpy_ms']:.1f} ms ({rec_m['speedup_vs_numpy']:.1f}x faster)" if np_m_s else ""
            print(
                f"[bench] {folder:22s} (loops={meta_m['loops_executed']}/{meta_m['loops_budget']}): "
                f"ARM64={rec_m['arm64_engine_ms']:8.1f} ms{extra_np}"
            )

    # 5. Weight-Space Surgery audit on 20 deterministic 30x30 mazes
    maze_model, maze_meta = pk.load_source_model(wroot / "networks" / "maze.json")
    surgery_wsps = {"baseline": (wsp_maze, 0)}
    for edit, wcnt in (("reverse_origin", 4), ("wall_phase", 6), ("reverse_tiebreak", 72)):
        edited, sm = sg.apply_maze_surgery(maze_model, edit)
        p_out = store_cache / f"maze_{edit}.wsp"
        pk.pack_model_to_wsp(edited, p_out, source_meta=maze_meta, surgery_meta=sm)
        vf.verify_wsp(p_out)
        surgery_wsps[edit] = (p_out, wcnt)

    n_mazes = 20
    surgery_results: dict[str, Any] = {}
    base_paths: list[str] = []
    mazes_20 = [make_deterministic_maze(30, seed=1000 + i) for i in range(n_mazes)]

    for edit_name, (wsp_e, wcnt) in surgery_wsps.items():
        passed = 0
        diverged = 0
        total_ms = 0.0
        for i, mz in enumerate(mazes_20):
            toks_e = ref_run.prompt("maze", io_maze, mz)
            q_e = mz.replace("\n", "")
            meta_e, ids_e, _ = run_wsp(engine_bin, wsp_e, toks_e, tmp, ["--grid-side", "30"], use_out_file=True)
            out_e = ref_run.answer("maze", io_maze, ids_e).replace("\n", "")
            total_ms += meta_e["elapsed_ns"] / 1e6
            if edit_name == "baseline":
                base_paths.append(out_e)
                ok = all(tp.bfs_shortest_path_check(q_e, out_e, 30))
            elif edit_name == "reverse_origin":
                ok = all(tp.bfs_shortest_path_check(q_e, out_e, 30, reverse_origin=True))
                if out_e != base_paths[i]:
                    diverged += 1
            elif edit_name == "wall_phase":
                ok = all(tp.bfs_shortest_path_check(q_e, out_e, 30, allow_walls=True))
                if out_e != base_paths[i]:
                    diverged += 1
            else:
                ok = all(tp.bfs_shortest_path_check(q_e, out_e, 30, reverse_tiebreak=True))
                if out_e != base_paths[i]:
                    diverged += 1
            if ok:
                passed += 1
        surgery_results[edit_name] = {
            "weights_modified": wcnt,
            "mazes_tested": n_mazes,
            "mazes_passed": passed,
            "accuracy_pct": 100.0 * passed / n_mazes,
            "paths_diverged_from_baseline": diverged,
            "mean_ms_per_30x30_maze": total_ms / n_mazes,
        }
        print(
            f"[surgery] {edit_name:16s} ({wcnt:2d} weights): {passed}/{n_mazes} exact "
            f"({100.0 * passed / n_mazes:.1f}% under new rule), "
            f"diverged={diverged}/{n_mazes}, mean={total_ms/n_mazes:.2f} ms/maze"
        )

    if not args.surgery_only:
        (args.out_dir / "benchmarks.json").write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
    (args.out_dir / "surgery_checks.json").write_text(json.dumps(surgery_results, indent=2) + "\n", encoding="utf-8")

    # Write SHA256SUMS for generated result artifacts
    sums = []
    for fname in ("device.json", "benchmarks.json", "surgery_checks.json"):
        p = args.out_dir / fname
        sums.append(f"{sha256_file(p)}  {fname}")
    (args.out_dir / "SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="utf-8")
    print(f"[done] Wrote verified Pi 5 results to {args.out_dir}")


if __name__ == "__main__":
    main()
