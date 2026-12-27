#!/usr/bin/env python3
"""End-to-end ARM64 assembly engine vs. official LoopedWSP Python/NumPy parity suite.

Tests build/wsp-pi5 against official weights/run.py, weights/run_grid.py, and
weights/more_networks/runner/looped.py across:
  - All 10 core networks/ (maze full + 5x5 grid, hanoi, checker, parity, chains,
    graph, boolean_expressions, dyck_languages, shuffled_objects, web_of_lies)
  - 5 representative more_networks/ (maze_size_1k, clrs_lcs_length, satlib,
    planbench_blocksworld, sudoku_extreme)
  - All 3 Section 8 maze Weight-Space Surgery edits (4, 6, 72 weights)
  - Malformed store rejection (exit status 2, error: on stderr)
"""

from __future__ import annotations

import json
import math
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
STORE_DIR = ROOT / "store"
for d in (STORE_DIR, HERE):
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))

import pack as pk  # noqa: E402
import surgery as sg  # noqa: E402
import test_store as ts  # noqa: E402


def bfs_shortest_path_check(
    q: str,
    out: str,
    n: int,
    allow_walls: bool = False,
    reverse_tiebreak: bool = False,
    reverse_origin: bool = False,
) -> tuple[bool, bool, bool]:
    dirs = ((-1, 0), (0, 1), (0, -1), (1, 0)) if reverse_tiebreak else ((1, 0), (0, -1), (0, 1), (-1, 0))
    nb = lambda p: [(p[0] + a, p[1] + b) for a, b in dirs]
    s, g = (divmod(q.index(ch), n) for ch in "SG")
    wave_src, path_src = (s, g) if reverse_origin else (g, s)

    dist = {wave_src: 0}
    queue = [wave_src]
    for p in queue:
        for x in nb(p):
            if 0 <= x[0] < n and 0 <= x[1] < n and x not in dist:
                if allow_walls or q[x[0] * n + x[1]] != "#":
                    dist[x] = dist[p] + 1
                    queue.append(x)

    best = list(q)
    p = path_src
    while path_src in dist and p != wave_src:
        p = next(x for x in nb(p) if dist.get(x) == dist[p] - 1)
        if p != wave_src:
            best[p[0] * n + p[1]] = "o"

    marked = {divmod(i, n) for i, ch in enumerate(out) if ch in "oSG"}
    allowed_change = (lambda x, y: x == y or y == "o") if allow_walls else (lambda x, y: x == y or (x, y) == (" ", "o"))
    valid = (
        len(out) == len(q)
        and all(allowed_change(x, y) for x, y in zip(q, out))
        and all(sum(x in marked for x in nb(pt)) == (1 if pt in (s, g) else 2) for pt in marked)
    )
    seen = {s}
    q2 = [s]
    for pt in q2:
        for x in nb(pt):
            if x in marked and x not in seen:
                seen.add(x)
                q2.append(x)
    valid = valid and seen == marked
    shortest = valid and (len(marked) - 1 == dist.get(path_src))
    exact_tie = "".join(best) == out
    return valid, shortest, exact_tie


class TestLoopedWspParity(unittest.TestCase):
    tmpdir: Path
    wroot: Path
    engine_bin: Path
    qemu_prefix: list[str]
    wsp_cache: dict[str, Path]

    @classmethod
    def setUpClass(cls) -> None:
        cls.engine_bin = ROOT / "build" / "wsp-pi5"
        if not cls.engine_bin.exists():
            raise FileNotFoundError(f"Missing {cls.engine_bin}; build with 'make'")
        wroot = ts.find_looped_wsp_weights()
        if wroot is None:
            raise FileNotFoundError("Set LOOPED_WSP_WEIGHTS to LoopedWSP/weights directory")
        cls.wroot = wroot
        if str(wroot) not in sys.path:
            sys.path.insert(0, str(wroot))
        more_runner = wroot / "more_networks" / "runner"
        if str(more_runner) not in sys.path:
            sys.path.insert(0, str(more_runner))
        qemu = os.environ.get("QEMU", "").strip()
        cls.qemu_prefix = shlex.split(qemu) if qemu else []
        cls.tmpdir = Path(tempfile.mkdtemp(prefix="wsp_parity_"))
        cls.wsp_cache = {}

    @classmethod
    def tearDownClass(cls) -> None:
        if hasattr(cls, "tmpdir") and cls.tmpdir.exists():
            shutil.rmtree(cls.tmpdir, ignore_errors=True)

    def get_wsp(self, key: str, source: Path) -> Path:
        if key not in self.wsp_cache:
            out = self.tmpdir / f"{key}.wsp"
            model, meta = pk.load_source_model(source)
            pk.pack_model_to_wsp(model, out, source_meta=meta)
            self.wsp_cache[key] = out
        return self.wsp_cache[key]

    def run_engine(self, wsp: Path, toks: list[list[int]] | np.ndarray, extra_args: list[str] | None = None) -> dict:
        arr = np.asarray(toks, dtype="<u4")
        tpath = self.tmpdir / "in_toks.u32"
        tpath.write_bytes(arr.tobytes())
        cmd = [*self.qemu_prefix, str(self.engine_bin), "--store", str(wsp), "--tokens-file", str(tpath)]
        if extra_args:
            cmd.extend(extra_args)
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        return json.loads(res.stdout)

    def test_01_all_ten_core_networks_parity(self) -> None:
        import run as ref_run  # noqa: E402

        # Deterministic maze (15x15 so full-attention parity runs fast while still exercising multi-loop BFS)
        maze_15 = (
            "###############\n"
            "#S    #       #\n"
            "##### # ##### #\n"
            "#     # #   # #\n"
            "# ####### # # #\n"
            "#         #   #\n"
            "######### ### #\n"
            "#       #   # #\n"
            "# ##### ### # #\n"
            "# #   #   # # #\n"
            "# # # ### # # #\n"
            "#   #     #   #\n"
            "### ######### #\n"
            "#            G#\n"
            "###############"
        )
        web_q = (
            "Question: Does Alice tell the truth?\n"
            "Alice says Bob tells the truth. Bob says Charlie lies. Charlie tells the truth."
        )
        shuf_q = (
            "Alice, Bob, and Claire are playing a game. At the start of the game, they are each holding a ball: "
            "Alice has a black ball, Bob has a yellow ball, and Claire has a red ball.\n"
            "As the game progresses, pairs of players trade balls. First, Alice and Bob swap balls. "
            "Then, Bob and Claire swap balls. Finally, Alice and Claire swap balls.\n"
            "At the end of the game, Alice has the\n"
            "Options:\n"
            "(A) black ball\n"
            "(B) yellow ball\n"
            "(C) red ball"
        )

        cases = [
            ("parity", "0110101110100101"),
            ("chains", "x3 = 7; x5 = x3 + 4; x9 = x5 - 2; x1 = x9 + 8; ? x1"),
            ("graph", "0>1 1>2 2>3 5>0 3>4 ? 5 4"),
            ("graph", "0>1 1>2 3>4 ? 0 4"),
            ("hanoi", "6"),
            ("checker", "4"),
            ("boolean_expressions", "( ( False ) ) or ( True and not False ) is"),
            ("dyck_languages", "Complete the rest of the sequence, making sure that the parentheses are closed properly. Input: [ { [ ( ) ] }"),
            ("shuffled_objects", shuf_q),
            ("web_of_lies", web_q),
            ("maze", maze_15),
        ]

        for name, arg in cases:
            with self.subTest(network=name, arg_preview=arg[:32]):
                src = self.wroot / "networks" / f"{name}.json"
                wsp = self.get_wsp(f"net_{name}", src)
                net = ref_run.load(name)
                io = net["cfg"]["io"]
                toks = ref_run.prompt(name, io, arg)
                ref_gen = ref_run.generate(net, toks)
                ref_ans = ref_run.answer(name, io, ref_gen)

                lpath = self.tmpdir / f"logits_{name}.f64"
                out = self.run_engine(wsp, toks, ["--dump-logits", str(lpath)])
                got_gen = out["out_ids"]
                got_ans = ref_run.answer(name, io, got_gen)
                self.assertEqual(got_gen, ref_gen, f"{name}: got_ans={got_ans!r} vs ref_ans={ref_ans!r}")

                # Check exact FP64 logit parity on single-forward tasks
                if name in ("maze", "parity", "chains", "graph"):
                    R = ref_run.loops(net["cfg"]["loops"], len(toks), len(toks))
                    ref_logits = ref_run.forward(net, toks, 0, R)
                    got_logits = np.fromfile(lpath, dtype="<f8").reshape(ref_logits.shape)
                    max_diff = float(np.max(np.abs(got_logits - ref_logits)))
                    self.assertLess(max_diff, 1e-10, f"{name} max logit diff={max_diff}")

        # Verify 5x5 local grid mode on maze matches full attention bit-for-bit on logits & early stop
        wsp_maze = self.get_wsp("net_maze", self.wroot / "networks" / "maze.json")
        net_maze = ref_run.load("maze")
        toks_m = ref_run.prompt("maze", net_maze["cfg"]["io"], maze_15)
        l_full = self.tmpdir / "maze_full.f64"
        l_grid = self.tmpdir / "maze_grid.f64"
        o_full = self.run_engine(wsp_maze, toks_m, ["--no-early-stop", "--dump-logits", str(l_full)])
        o_grid = self.run_engine(wsp_maze, toks_m, ["--grid-side", "15", "--dump-logits", str(l_grid)])
        self.assertEqual(o_grid["out_ids"], o_full["out_ids"])
        self.assertEqual(o_grid["early_stopped"], 1)
        self.assertLess(o_grid["loops_executed"], o_full["loops_executed"])
        v_full = np.fromfile(l_full, dtype="<f8")
        v_grid = np.fromfile(l_grid, dtype="<f8")
        self.assertLess(float(np.max(np.abs(v_full - v_grid))), 1e-12)

    def test_02_more_networks_parity(self) -> None:
        import looped as ref_looped  # noqa: E402
        import run as ref_run  # noqa: E402

        for folder in ("maze_size_1k", "clrs_lcs_length", "satlib", "planbench_blocksworld", "sudoku_extreme"):
            with self.subTest(more_network=folder):
                net_dir = self.wroot / "more_networks" / folder
                wsp = self.get_wsp(f"more_{folder}", net_dir)
                net = ref_looped.load(str(net_dir))
                tok_fn = ref_looped.load_tokenizer(str(net_dir))
                text = (net_dir / "example_input.txt").read_text(encoding="utf-8")
                T = ref_looped.tokens(net, tok_fn, text)
                alphabet = net["cfg"]["alphabet"]

                if folder in ("maze_size_1k", "sudoku_extreme"):
                    # 1) Exact FP64 logit parity vs NumPy reference at 15 loops (fast in Python)
                    lpath = self.tmpdir / f"logits_{folder}.f64"
                    self.run_engine(wsp, T, ["--loops", "15", "--no-early-stop", "--dump-logits", str(lpath)])
                    ref_l = ref_looped.forward_numpy(net, T, 15, np.float64)
                    got_l = np.fromfile(lpath, dtype="<f8").reshape(ref_l.shape)
                    self.assertLess(float(np.max(np.abs(got_l - ref_l))), 1e-10, f"{folder} 15-loop logit mismatch")

                    # 2) Full-budget solve on ARM64 wsp-pi5 + independent exact solution check
                    out = self.run_engine(wsp, T)
                    got_resp = "".join(alphabet[i] for i in out["out_ids"])
                    if folder == "maze_size_1k":
                        q_flat = text.strip().replace("\n", "")
                        ans_flat = got_resp.strip().replace("\n", "")
                        n_side = math.isqrt(len(q_flat))
                        valid, shortest, _ = ref_run.maze_check(q_flat, ans_flat, n_side)
                        self.assertTrue(valid and shortest, f"maze_size_1k invalid/non-shortest: {(valid, shortest)}")
                    else:
                        digits = [ch for ch in got_resp if ch in "123456789"]
                        self.assertEqual(len(digits), 81, f"Expected 81 digits, got {got_resp!r}")
                        grid = np.array([int(c) for c in digits]).reshape(9, 9)
                        clue_lines = [ln.strip() for ln in text.splitlines() if len(ln.strip()) == 9 and ln.strip().isdigit()]
                        self.assertEqual(len(clue_lines), 9)
                        for r in range(9):
                            for c in range(9):
                                clue = int(clue_lines[r][c])
                                if clue != 0:
                                    self.assertEqual(grid[r, c], clue)
                        for i in range(9):
                            self.assertEqual(set(grid[i, :]), set(range(1, 10)))
                            self.assertEqual(set(grid[:, i]), set(range(1, 10)))
                        for br in range(0, 9, 3):
                            for bc in range(0, 9, 3):
                                self.assertEqual(set(grid[br : br + 3, bc : bc + 3].ravel()), set(range(1, 10)))
                else:
                    out = self.run_engine(wsp, T)
                    got_resp = "".join(alphabet[i] for i in out["out_ids"])
                    ref_resp, _ = ref_looped.run(net, tok_fn, text, backend="numpy")
                    self.assertEqual(got_resp, ref_resp)

    def test_03_weight_space_surgery_on_arm64(self) -> None:
        import run as ref_run  # noqa: E402

        # A maze where baseline must detour around a wall below S while wall_phase cuts straight through it,
        # and with multiple equal-length shortest paths so reverse_tiebreak visibly diverges as well.
        maze_txt = (
            "###########\n"
            "#S        #\n"
            "##### #   #\n"
            "#   #     #\n"
            "#   ##### #\n"
            "#         #\n"
            "# ####### #\n"
            "#         #\n"
            "# #####   #\n"
            "#      G  #\n"
            "###########"
        )
        n = 11
        net_maze = ref_run.load("maze")
        io = net_maze["cfg"]["io"]
        toks = ref_run.prompt("maze", io, maze_txt)
        q_flat = maze_txt.replace("\n", "")
        maze_src = self.wroot / "networks" / "maze.json"
        maze_model, maze_meta = pk.load_source_model(maze_src)

        # Baseline
        wsp_base = self.get_wsp("net_maze", maze_src)
        base_out = ref_run.answer("maze", io, self.run_engine(wsp_base, toks, ["--grid-side", str(n)])["out_ids"]).replace("\n", "")
        self.assertEqual(bfs_shortest_path_check(q_flat, base_out, n), (True, True, True))

        # Edit 1: reverse_origin (4 weights)
        m_rev, sm_rev = sg.apply_maze_surgery(maze_model, "reverse_origin")
        wsp_rev = self.tmpdir / "maze_rev_origin.wsp"
        pk.pack_model_to_wsp(m_rev, wsp_rev, source_meta=maze_meta, surgery_meta=sm_rev)
        rev_out = ref_run.answer("maze", io, self.run_engine(wsp_rev, toks, ["--grid-side", str(n)])["out_ids"]).replace("\n", "")
        self.assertEqual(bfs_shortest_path_check(q_flat, rev_out, n, reverse_origin=True), (True, True, True))

        # Edit 2: wall_phase (6 weights -> passes straight through walls!)
        m_wp, sm_wp = sg.apply_maze_surgery(maze_model, "wall_phase")
        wsp_wp = self.tmpdir / "maze_wall_phase.wsp"
        pk.pack_model_to_wsp(m_wp, wsp_wp, source_meta=maze_meta, surgery_meta=sm_wp)
        wp_out = ref_run.answer("maze", io, self.run_engine(wsp_wp, toks, ["--grid-side", str(n)])["out_ids"]).replace("\n", "")
        self.assertEqual(bfs_shortest_path_check(q_flat, wp_out, n, allow_walls=True), (True, True, True))
        self.assertNotEqual(wp_out, base_out)

        # Edit 3: reverse_tiebreak (72 weights -> U<R<L<D)
        m_tb, sm_tb = sg.apply_maze_surgery(maze_model, "reverse_tiebreak")
        wsp_tb = self.tmpdir / "maze_rev_tiebreak.wsp"
        pk.pack_model_to_wsp(m_tb, wsp_tb, source_meta=maze_meta, surgery_meta=sm_tb)
        tb_out = ref_run.answer("maze", io, self.run_engine(wsp_tb, toks, ["--grid-side", str(n)])["out_ids"]).replace("\n", "")
        self.assertEqual(bfs_shortest_path_check(q_flat, tb_out, n, reverse_tiebreak=True), (True, True, True))
        self.assertNotEqual(tb_out, base_out)

    def test_04_malformed_store_rejected(self) -> None:
        bad = self.tmpdir / "bad.wsp"
        bad.write_bytes(b"NOT_SUBWSP1" + b"\x00" * 4085)
        toks = self.tmpdir / "t.u32"
        toks.write_bytes(np.array([[0]], dtype="<u4").tobytes())
        res = subprocess.run(
            [*self.qemu_prefix, str(self.engine_bin), "--store", str(bad), "--tokens-file", str(toks)],
            capture_output=True,
            text=True,
        )
        self.assertEqual(res.returncode, 2)
        self.assertIn("error:", res.stderr)


if __name__ == "__main__":
    unittest.main()
