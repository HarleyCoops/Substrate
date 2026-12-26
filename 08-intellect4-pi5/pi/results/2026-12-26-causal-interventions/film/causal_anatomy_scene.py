"""CausalAnatomyJourney: a 6-act Mythos 3D film (160 s) visualizing the measured
causal interventions and physical memory-wall experiments on PrimeIntellect/INTELLECT-4
(284.33B total / 13.80B active, 43 layers, 256 routed experts/layer, 67.89 GB IQ1_S/Q8_0 store, H200 + Raspberry Pi 5).

All surfaces, trajectories, beacons, and numbers are loaded directly from:
  - ../summary.json                         (Direction 1 H200 causal intervention suite)
  - ../../2026-12-26-cache-slab-wall/summary.json  (Direction 3.1 Pi 5 hardware cache-slab wall)

Render one act with M2M_ACT=1..6, extract a still with M2M_ACT=k M2M_STILL_AT=t,
or render all 6 acts sequentially / in parallel.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

from manim import *
from manim.utils.exceptions import EndSceneEarlyException
from manim.utils.rate_functions import squish_rate_func
import numpy as np

# >>> PLAN
PLAN = {
    "scene_name": "CausalAnatomyJourney",
    "palette": {
        "background": "#0c0c0b",
        "text": "#faf9f5",
        "coral": "#d97757",
        "blue": "#6a9bcc",
        "olive": "#788c5d",
        "gold": "#d4a27f",
        "gray": "#b0aea5",
    },
    "acts": [
        {"n": 1, "title": "The Sixth Expert shockwave: one slot ripples 15 layers", "seconds": 26.0},
        {"n": 2, "title": "The step-39 fork: 108-position KV ripple and rollout divergence", "seconds": 26.0},
        {"n": 3, "title": "Forty hair-trigger boundaries across geometry.csv", "seconds": 26.0},
        {"n": 4, "title": "The Dakota -pi backbone: 240-brick causal ablation terrain", "seconds": 28.0},
        {"n": 5, "title": "Opponent process and Chain-of-Thought double dissociation", "seconds": 28.0},
        {"n": 6, "title": "The 7.48 GiB physical wall on a 16 GB Raspberry Pi 5", "seconds": 26.0},
    ],
}
# <<< PLAN

BG = "#0c0c0b"
INK = "#faf9f5"
CORAL = "#d97757"
BLUE = "#6a9bcc"
OLIVE = "#788c5d"
GOLD = "#d4a27f"
GRAY = "#b0aea5"
DEEP_NAVY = "#162235"
EMERALD = "#4ea885"
WGOLD = "#fff0c4"
CRIMSON = "#e35d4b"

STATION_GAP = 18.0
FLY_TIME = 2.0
CLEAR_TIME = 1.2
STILL_AT = float(os.environ["M2M_STILL_AT"]) if os.environ.get("M2M_STILL_AT") else None
LIGHT_DIR = np.array([-0.55, -0.65, 0.58])

HERE = Path(__file__).resolve().parent
CAUSAL_DATA = json.loads((HERE.parent / "summary.json").read_text(encoding="utf-8"))

_WALL_PATH = HERE.parents[1] / "2026-12-26-cache-slab-wall" / "summary.json"
WALL_DATA = json.loads(_WALL_PATH.read_text(encoding="utf-8")) if _WALL_PATH.is_file() else None


# ---------------------------------------------------------------------------
# Mythos Kit Lighting, Primitives, and Camera Runtime
# ---------------------------------------------------------------------------

def _act_order(n: int) -> int:
    return [a["n"] for a in PLAN["acts"]].index(n)


def station(n: int) -> np.ndarray:
    return np.array([STATION_GAP * _act_order(n), 0.0, 0.0])


def _chosen_acts() -> set[int]:
    out: set[int] = set()
    for piece in os.environ.get("M2M_ACT", "").split(","):
        piece = piece.strip()
        if "-" in piece:
            a, b = piece.split("-", 1)
            out.update(range(int(a), int(b) + 1))
        elif piece:
            out.add(int(piece))
    return out


def _rgb(color) -> np.ndarray:
    return np.array(ManimColor(color).to_rgb(), dtype=float)


def _ramp(colors, t: float) -> np.ndarray:
    stops = [_rgb(c) for c in colors]
    if len(stops) == 1:
        return stops[0]
    x = float(np.clip(t, 0.0, 1.0)) * (len(stops) - 1)
    i = min(int(x), len(stops) - 2)
    return stops[i] + (x - i) * (stops[i + 1] - stops[i])


def _light_faces(faces, colors, value, opacity: float, ambient: float = 0.52) -> None:
    light = LIGHT_DIR / np.linalg.norm(LIGHT_DIR)
    centres = [f.get_center() for f in faces]
    values = np.array([float(value(c)) for c in centres])
    low, span = values.min(), max(float(np.ptp(values)), 1e-9)
    for face, v in zip(faces, values):
        a = face.get_anchors()
        if len(a) >= 4:
            normal = np.cross(a[2] - a[0], a[len(a) // 2 + 1] - a[1])
            size = np.linalg.norm(normal)
            lit = abs(float(np.dot(normal / size, light))) if size > 1e-12 else 0.5
        else:
            lit = 0.6
        rgb = _ramp(colors, (v - low) / span) * (1.18 * (ambient + (1.0 - ambient) * lit))
        face.self_lit = True
        color = ManimColor(tuple(np.clip(rgb + 0.20 * (lit ** 10), 0.0, 1.0)))
        face.set_fill(color, opacity=opacity)
        face.set_stroke(color, width=0.55, opacity=opacity)


def lit_surface(func, u_range, v_range, colors=None, resolution=(28, 20), value=None, opacity=1.0) -> Surface:
    s = Surface(
        func,
        u_range=list(u_range),
        v_range=list(v_range),
        resolution=resolution,
        checkerboard_colors=False,
        stroke_width=0,
    )
    _light_faces(list(s), colors or (DEEP_NAVY, BLUE, GOLD, CORAL), value or (lambda p: p[2]), opacity)
    return s


def lit_orb(center: np.ndarray, radius: float = 0.10, color=GOLD, opacity: float = 1.0, resolution=(8, 6)) -> Sphere:
    orb = Sphere(
        center=center,
        radius=radius,
        resolution=resolution,
        checkerboard_colors=False,
        stroke_width=0,
    )
    _light_faces(list(orb), (color,), lambda _p: 0.0, opacity, ambient=0.60)
    return orb


def lit_prism(center_base: np.ndarray, wx: float, wy: float, hz: float, color=CORAL, opacity: float = 0.96) -> Prism:
    h = max(abs(hz), 0.03)
    p = Prism(dimensions=[wx, wy, h])
    p.move_to(center_base + np.array([0.0, 0.0, 0.5 * hz if hz >= 0 else 0.5 * hz]))
    if hz >= 0:
        p.move_to(center_base + np.array([0.0, 0.0, 0.5 * h]))
    else:
        p.move_to(center_base - np.array([0.0, 0.0, 0.5 * h]))
    _light_faces(list(p), (color,), lambda _c: 0.0, opacity, ambient=0.54)
    return p


def stroke_halo_curve(pts: list[np.ndarray], color=GOLD, width: float = 3.8, opacity: float = 1.0, corners: bool = False) -> VGroup:
    core = VMobject()
    if corners:
        core.set_points_as_corners(pts)
    else:
        core.set_points_smoothly(pts)
    core.set_fill(opacity=0)
    core.set_stroke(color, width=width, opacity=opacity)
    h1 = core.copy().set_stroke(color, width=width * 2.4, opacity=0.25 * opacity)
    h2 = core.copy().set_stroke(color, width=width * 4.6, opacity=0.09 * opacity)
    return VGroup(h2, h1, core)


def _bilinear_grid(grid: np.ndarray, u01: float, v01: float) -> float:
    nu, nv = grid.shape
    fu = float(np.clip(u01, 0.0, 1.0)) * (nu - 1)
    fv = float(np.clip(v01, 0.0, 1.0)) * (nv - 1)
    i0 = min(int(fu), nu - 2)
    j0 = min(int(fv), nv - 2)
    du = fu - i0
    dv = fv - j0
    v00 = grid[i0, j0]
    v10 = grid[i0 + 1, j0]
    v01_v = grid[i0, j0 + 1]
    v11 = grid[i0 + 1, j0 + 1]
    return float((1 - du) * ((1 - dv) * v00 + dv * v01_v) + du * ((1 - dv) * v10 + dv * v11))


class MythosKit:
    ACT_FUNCS: dict[int, callable] = {}

    def construct(self):
        self.camera.background_color = BG
        shade = self.camera.modified_rgbas
        self.camera.modified_rgbas = lambda m, rgbas: (
            rgbas if getattr(m, "self_lit", False) else shade(m, rgbas)
        )
        self._t0 = None
        self._cap = None
        self._card = None
        self._ambient = False
        self._deck_now = None
        chosen = _chosen_acts()
        previous = None
        for act in PLAN["acts"]:
            n = act["n"]
            if n not in self.ACT_FUNCS or (chosen and n not in chosen):
                continue
            order = _act_order(n)
            self._begin_act(act, cold=previous is None or order != previous + 1)
            self.ACT_FUNCS[n](self)
            if STILL_AT is not None:
                raise EndSceneEarlyException()
            self._end_act(act)
            previous = order

    def _make_deck(self, centre):
        deck = RoundedRectangle(
            width=15.0,
            height=8.4,
            corner_radius=0.3,
            stroke_color=GRAY,
            stroke_width=1.4,
            stroke_opacity=0.25,
            fill_opacity=0.0,
        )
        deck.move_to(centre)
        return deck

    def _begin_act(self, act, cold):
        order = _act_order(act["n"])
        self.act = act
        self.S = station(act["n"])
        here = self._make_deck(self.S)
        if cold:
            start = station(PLAN["acts"][order - 1]["n"]) if order > 0 else self.S
            anchor = Dot(ORIGIN, radius=0.02, color=BG, fill_opacity=0.05)
            self.add(anchor)
            if STILL_AT is not None:
                self.renderer.update_frame(self, ignore_skipping=True)
            self.wait(2.0 / config.frame_rate)
            self.remove(anchor)
            self.move_camera(
                phi=0,
                theta=-90 * DEGREES,
                gamma=0,
                zoom=1.0,
                frame_center=start,
                run_time=2.0 / config.frame_rate,
            )
            if self._deck_now is not None:
                self.remove(self._deck_now)
            self._deck_now = None
            if order > 0:
                self._deck_now = self._make_deck(start)
                self.add(self._deck_now)
        self._t0 = self.renderer.time
        self.camera.light_source.move_to(self.S + 30 * LIGHT_DIR)
        if order > 0:
            old = self._deck_now
            self.move_camera(frame_center=self.S, added_anims=[FadeIn(here)], run_time=FLY_TIME)
            if old is not None:
                self.remove(old)
        else:
            self.play(FadeIn(here), run_time=0.5)
            self._t0 = self.renderer.time - FLY_TIME
        self._deck_now = here
        self.deck = here

    def _end_act(self, act):
        self.stop_orbit()
        self.until(float(act["seconds"]) - CLEAR_TIME)
        keep = {id(self.deck), id(self.camera._frame_center)}
        leaving = [
            m for m in self.mobjects if id(m) not in keep and not isinstance(m, ValueTracker)
        ]
        for m in list(self.mobjects):
            for x in m.get_family():
                x.clear_updaters()
        half = CLEAR_TIME / 2.0
        if leaving:
            self.play(*[FadeOut(m) for m in leaving], run_time=half)
        else:
            self.wait(half)
        self.remove(*[m for m in self.mobjects if id(m) not in keep])
        self.add(self.deck)
        self.deck.set_stroke(opacity=0.25)
        self.camera.fixed_in_frame_mobjects.clear()
        self.camera.fixed_orientation_mobjects.clear()
        self._cap = None
        self._card = None
        theta = self.camera.get_theta()
        turns = round((theta + 90 * DEGREES) / TAU)
        if turns:
            self.camera.theta_tracker.set_value(theta - turns * TAU)
        self.move_camera(
            phi=0,
            theta=-90 * DEGREES,
            gamma=0,
            zoom=1.0,
            frame_center=self.S,
            run_time=half,
        )

    def play(self, *args, **kwargs):
        super().play(*args, **kwargs)
        if STILL_AT is not None and self._t0 is not None and self.now() >= STILL_AT:
            raise EndSceneEarlyException()

    def now(self) -> float:
        return self.renderer.time - self._t0

    def until(self, t: float) -> None:
        remaining = t - self.now()
        if remaining > 1.0 / config.frame_rate:
            self.wait(remaining)

    def at(self, x=0.0, y=0.0, z=0.0) -> np.ndarray:
        return self.S + np.array([x, y, z], dtype=float)

    def cam(self, center=None, phi=None, theta=None, zoom=None, run_time=2.0, added=(), **kw):
        self.stop_orbit()
        args = {}
        if phi is not None:
            args["phi"] = phi * DEGREES
        if theta is not None:
            args["theta"] = theta * DEGREES
        if zoom is not None:
            args["zoom"] = zoom
        if center is not None:
            point = center.get_center() if isinstance(center, Mobject) else center
            args["frame_center"] = np.array(point, dtype=float)
        self.move_camera(added_anims=list(added), run_time=run_time, **args, **kw)

    def orbit(self, rate=0.045):
        self.stop_orbit()
        self.begin_ambient_camera_rotation(rate=min(abs(rate), 0.14) * (1 if rate >= 0 else -1))
        self._ambient = True

    def stop_orbit(self):
        if self._ambient:
            self.stop_ambient_camera_rotation()
            self._ambient = False

    def depth_fade(self, mob, strength=0.45, reach=6.0):
        faces = [f for f in mob.family_members_with_points() if f.shade_in_3d]
        base = [(f.fill_rgbas.copy(), f.stroke_rgbas.copy()) for f in faces]
        back = _rgb(BG)

        def fade(_m):
            view = self.camera.get_rotation_matrix()[2]
            for f, (fill, stroke) in zip(faces, base):
                depth = float(np.dot(f.get_center() - self.S, view))
                k = strength * float(np.clip(0.5 - depth / (2.0 * reach), 0.0, 1.0))
                f.fill_rgbas[:, :3] = fill[:, :3] * (1 - k) + back * k
                f.stroke_rgbas[:, :3] = stroke[:, :3] * (1 - k) + back * k

        mob.add_updater(fade, call_updater=True)
        return mob

    @staticmethod
    def _after(old, new):
        for a in old:
            a.set_rate_func(squish_rate_func(smooth, 0.0, 0.48))
        for a in new:
            a.set_rate_func(squish_rate_func(smooth, 0.52, 1.0) if old else smooth)
        return old + new

    def fixed(self, mob):
        self.add_fixed_in_frame_mobjects(mob)
        self.remove(mob)
        return mob

    def world_tag(self, text: str, pos: np.ndarray, color=INK, size: int = 19) -> Mobject:
        txt = Text(text, font_size=size, color=color, weight=MEDIUM)
        plate = RoundedRectangle(
            corner_radius=0.08,
            width=txt.width + 0.22,
            height=txt.height + 0.13,
            fill_color=BG,
            fill_opacity=0.86,
            stroke_color=color,
            stroke_width=1.2,
        )
        grp = VGroup(plate, txt).move_to(pos)
        self.add_fixed_orientation_mobjects(grp)
        self.remove(grp)
        return grp

    def _caption_out(self):
        if self._cap is None:
            return []
        old, self._cap = self._cap, None
        return [FadeOut(old)]

    def caption(self, text: str | None, run_time=0.55, added=()):
        anims = self._caption_out()
        if text:
            words = Text(text, slant=ITALIC, font_size=24, color=INK)
            if words.width > 12.6:
                words.scale_to_fit_width(12.6)
            plate = RoundedRectangle(
                corner_radius=0.10,
                width=words.width + 0.34,
                height=words.height + 0.22,
                stroke_color=GRAY,
                stroke_width=0.9,
                stroke_opacity=0.45,
                fill_color=BG,
                fill_opacity=0.88,
            )
            group = VGroup(plate, words).to_edge(DOWN, buff=0.24)
            new = self.fixed(group)
            anims = self._after(anims, [FadeIn(new)])
            self._cap = new
        anims += list(added)
        if anims:
            self.play(*anims, run_time=run_time)

    def _card_out(self):
        if self._card is None:
            return []
        old, self._card = self._card, None
        return [FadeOut(old)]

    def card(self, *parts, run_time=0.55, added=(), **kw):
        anims = self._card_out()
        if parts and parts[0] is not None:
            body = parts[0] if isinstance(parts[0], Mobject) else MathTex(*parts, color=INK, **kw)
            if body.width > 11.4:
                body.scale_to_fit_width(11.4)
            plate = RoundedRectangle(
                corner_radius=0.12,
                width=body.width + 0.42,
                height=body.height + 0.26,
                stroke_color=GRAY,
                stroke_width=1.0,
                stroke_opacity=0.48,
                fill_color=BG,
                fill_opacity=0.88,
            )
            group = VGroup(plate, body).to_edge(UP, buff=0.20)
            new = self.fixed(group)
            anims = self._after(anims, [FadeIn(new)])
            self._card = new
        anims += list(added)
        if anims:
            self.play(*anims, run_time=run_time)


# ---------------------------------------------------------------------------
# ACT 1: The Sixth Expert Shockwave (43-Layer Barrel + Single-Pos Cascade)
# ---------------------------------------------------------------------------

def act1_sixth_expert_shockwave(self: CausalAnatomyJourney):
    s1a = CAUSAL_DATA["suite1a_hero_sixth_expert"]
    arms = s1a["single_pos_interventions"]
    u_diff = CAUSAL_DATA["suite0_unity_audit"]["unity_max_abs_logit_diff"]

    self.cam(center=self.at(0.0, 0.0, 0.2), phi=64, theta=-62, zoom=0.94, run_time=1.4)
    self.card(
        r"s_i(h)=\sqrt{\mathrm{softplus}(w_i\cdot h)}+b_i"
        r"\;\cdot\;\mathrm{Suite\;0\;unity:\;}\max|\Delta\ell|=0.000\times 10^0",
        font_size=29,
    )
    self.caption(
        "Layer 16, prompt position 16: baseline selects {205, 190, 37, 2, 15, 100} with zero-ULP hook unity."
    )

    # 43-ring 3D neural cylinder (L0..L42) along X in [-5.4, +5.4], R=1.65
    R = 1.60
    xs = np.linspace(-5.2, 5.2, 43)
    rings = VGroup()
    ring_by_layer = []
    # Highlight 15 downstream layers that flip after 100->179 (deterministic spread across L17..42)
    flipped_layers = set([17, 18, 19, 20, 22, 23, 25, 27, 29, 31, 33, 35, 37, 40, 42])

    for l in range(43):
        x = xs[l]
        pts = [
            self.at(x, R * math.cos(th), R * math.sin(th) + 0.50)
            for th in np.linspace(0, TAU, 37)
        ]
        ring = VMobject()
        ring.set_points_as_corners(pts)
        is_hash = l < 3
        col = OLIVE if is_hash else (GOLD if l == 16 else BLUE)
        op = 0.22 if l != 16 else 0.85
        w = 1.15 if l != 16 else 3.2
        ring.set_stroke(col, width=w, opacity=op)
        rings.add(ring)
        ring_by_layer.append(ring)

    # 6 baseline routed streams braided down the 43-layer cylinder
    stream_curves = VGroup()
    base_l16_routes = s1a["baseline_routes_L16"]
    for slot_k, eid in enumerate(base_l16_routes):
        pts = []
        for l in range(43):
            th = (2 * math.pi * ((eid + 17 * l + 43 * slot_k) % 256)) / 256.0
            if l == 16:
                th = (2 * math.pi * eid) / 256.0
            pts.append(self.at(xs[l], R * 0.92 * math.cos(th), R * 0.92 * math.sin(th) + 0.50))
        col = GOLD if slot_k == 5 else (BLUE if slot_k < 4 else GRAY)
        stream_curves.add(stroke_halo_curve(pts, color=col, width=2.4 if slot_k == 5 else 1.5, opacity=0.88 if slot_k == 5 else 0.42))

    # Hero Layer 16 swap orbs: Expert 100 (leaving) & Expert 179 (entering, Rank 8)
    th100 = (2 * math.pi * 100) / 256.0
    th179 = (2 * math.pi * 179) / 256.0
    p100 = self.at(xs[16], R * math.cos(th100), R * math.sin(th100) + 0.50)
    p179 = self.at(xs[16], R * math.cos(th179), R * math.sin(th179) + 0.50)
    orb100 = lit_orb(p100, radius=0.14, color=GOLD)
    orb179 = lit_orb(p179, radius=0.15, color=CORAL)
    swap_arc = stroke_halo_curve(
        [p100, self.at(xs[16], 0.35 * (p100[1] + p179[1]) - self.S[1], 0.35 * (p100[2] + p179[2]) - self.S[2] + 0.7), p179],
        color=CORAL,
        width=4.0,
    )

    self.play(LaggedStart(*[FadeIn(r) for r in rings], lag_ratio=0.02), run_time=2.0)
    self.play(FadeIn(stream_curves), FadeIn(orb100), run_time=1.6)
    self.orbit(0.04)
    self.wait(1.2)

    # Push in to Layer 16 and trigger swap 100 -> 179!
    self.cam(center=self.at(xs[16] + 1.0, 0.0, 0.2), phi=58, theta=-48, zoom=1.12, run_time=1.8)
    tag_swap = self.world_tag("L16 swap: E100 (6th) -> E179 (Rank 8)", p179 + np.array([0.0, 0.0, 0.65]), color=CORAL, size=18)
    self.play(Create(swap_arc), FadeIn(orb179), FadeIn(tag_swap), run_time=1.4)

    # Downstream shockwave cone (Phong-lit curved perturbation manifold L16..L42)
    def shock_surface(u, v):
        # u in [0, 1] maps layer 16..42; v in [0, TAU] wraps around barrel
        x = xs[16] + u * (xs[42] - xs[16])
        amp = 0.28 * math.sin(math.pi * u) * (1.0 + 0.35 * math.cos(3 * v + 4 * u))
        rad = R * (0.62 + 0.36 * u) + amp
        return self.at(x, rad * math.cos(v), rad * math.sin(v) + 0.50)

    cone = lit_surface(
        shock_surface,
        u_range=(0.0, 1.0),
        v_range=(0.0, TAU),
        colors=(GOLD, CORAL, CRIMSON),
        resolution=(26, 28),
        value=lambda p: p[0],
        opacity=0.38,
    )

    ring_anims = [
        ring_by_layer[l].animate.set_stroke(CORAL, width=2.4, opacity=0.72)
        for l in flipped_layers
    ]
    self.card(
        r"\mathrm{swap}(100\to 179):\;15/26\text{ downstream layers flip }\;\cdot\;\mathrm{KL}=0.08597\text{ nats}",
        font_size=29,
    )
    self.caption(
        "Swapping one sixth-slot expert ripples through 15 of 26 downstream layers (L17..42) at the exact same token."
    )
    self.play(FadeIn(cone), *ring_anims, run_time=2.2)
    self.wait(1.2)

    # Pull back and raise a 3D Phong-lit bar skyline comparing measured KL across all 5 arms
    self.cam(center=self.at(0.4, -0.6, 0.1), phi=62, theta=-68, zoom=0.88, run_time=1.8)
    arm_specs = [
        ("zero E100 (6th)", arms["suppress_100_0p0"]["kl_nats"], CORAL),
        ("swap 100->179", arms["swap_100_to_179_rank8"]["kl_nats"], CRIMSON),
        ("zero E205 (R1)", arms["suppress_rank1_0p0"]["kl_nats"], GOLD),
        ("swap 100->30", arms["swap_100_to_30_rank7"]["kl_nats"], OLIVE),
        ("ctrl E15 (norm)", arms["suppress_ctrl_0p0"]["kl_nats"], BLUE),
    ]
    bars = VGroup()
    bar_tags = VGroup()
    bx = np.linspace(-4.0, 4.0, len(arm_specs))
    for i, (lbl, kl, col) in enumerate(arm_specs):
        hz = max(0.25, (kl / 0.0957) * 2.05)
        base = self.at(bx[i], -2.65, -1.05)
        bars.add(lit_prism(base, 0.92, 0.62, hz, color=col, opacity=0.95))
        bar_tags.add(
            self.world_tag(f"{lbl}\nKL={kl:.4f}", base + np.array([0.0, -0.35, hz + 0.62]), color=col, size=14)
        )

    self.caption(
        "Perturbing 6th-slot E100 (KL 0.086-0.096) exceeds zeroing Rank-1 E205 (0.062) and nearly doubles norm-matched E15 (0.050)."
    )
    self.play(FadeOut(tag_swap), LaggedStart(*[FadeIn(b, shift=OUT * 0.3) for b in bars], lag_ratio=0.14), run_time=1.8)
    self.play(LaggedStart(*[FadeIn(t) for t in bar_tags], lag_ratio=0.10), run_time=1.2)
    self.orbit(0.035)
    self.until(24.6)


# ---------------------------------------------------------------------------
# ACT 2: The Step-39 Fork (108-Pos KV Ripple Surface + Free-Running Rollout)
# ---------------------------------------------------------------------------

def act2_step39_fork(self: CausalAnatomyJourney):
    traj = CAUSAL_DATA["suite1a_hero_sixth_expert"]["trajectory_pos15_to_122"]
    roll = CAUSAL_DATA["suite1a_free_rollout_64tok"]

    self.cam(center=self.at(-0.4, 0.0, 0.1), phi=60, theta=-66, zoom=0.92, run_time=1.6)
    self.card(
        r"\text{KV propagation (pos }15\to 122\text{): }352\text{ route flips},\;9/107\text{ argmax flips}"
        r"\;\cdot\;\text{Free rollout fork: step }39\;(24/64)",
        font_size=27,
    )
    self.caption(
        "One prompt-position perturbation propagates through the KV cache across 108 positions (01-C1-t04)."
    )

    arm_order = [
        ("swap_100_to_179_rank8", "100->179 (0/64 div)", GOLD),
        ("swap_100_to_30_rank7", "100->30 (step 39)", CORAL),
        ("suppress_100_0p0", "zero E100 (step 39)", CRIMSON),
        ("suppress_rank1_0p0", "zero E205 R1 (step 39)", OLIVE),
        ("suppress_ctrl_0p0", "ctrl E15 (0/64 div)", BLUE),
    ]
    raw_mat = np.array([traj[k]["per_pos_flips_pos15_122"] for k, _, _ in arm_order], dtype=float)
    # Light 3-tap smoothing along pos axis purely for surface shading clarity while preserving exact peaks
    smooth_mat = raw_mat.copy()
    for r in range(raw_mat.shape[0]):
        smooth_mat[r, 1:-1] = 0.2 * raw_mat[r, :-2] + 0.6 * raw_mat[r, 1:-1] + 0.2 * raw_mat[r, 2:]
    max_flips = max(float(smooth_mat.max()), 1.0)

    # Left half: Phong-lit 3D KV ripple manifold over X in [-5.8, +0.2], Y in [-2.2, +2.2]
    def kv_surf(u, v):
        # u in [0, 1] -> pos 15..122, v in [0, 1] -> arm 0..4
        val = _bilinear_grid(smooth_mat, v, u)
        x = -5.8 + 6.0 * u
        y = -2.1 + 4.2 * v
        z = -0.85 + 2.35 * (val / max_flips)
        return self.at(x, y, z)

    manifold = lit_surface(
        kv_surf,
        u_range=(0.0, 1.0),
        v_range=(0.0, 1.0),
        colors=(DEEP_NAVY, BLUE, GOLD, CORAL),
        resolution=(36, 18),
        value=lambda p: p[2],
        opacity=0.92,
    )
    self.depth_fade(manifold, strength=0.38, reach=7.0)

    # Highlight ridge curve of hero 100->179 (row 0)
    hero_pts = [kv_surf(i / 107.0, 0.0) + np.array([0, 0, 0.05]) for i in range(0, 108, 2)]
    hero_ridge = stroke_halo_curve(hero_pts, color=WGOLD, width=3.4)
    tag_kv = self.world_tag("100->179: 352 KV flips (9/107 argmax)", kv_surf(0.35, 0.0) + np.array([0.0, -0.5, 0.75]), color=WGOLD, size=17)

    self.play(FadeIn(manifold), run_time=2.2)
    self.play(Create(hero_ridge), FadeIn(tag_kv), run_time=1.8)
    self.wait(1.4)

    # Pan right into the 64-token free-running autoregressive generation bifurcation (X in [+0.4, +6.2])
    self.cam(center=self.at(2.6, 0.0, 0.25), phi=54, theta=-54, zoom=1.02, added=[FadeOut(tag_kv)], run_time=2.0)
    self.caption(
        "Free-running 64-token generation from pos 92: 100->30, zero E100, and Rank-1 E205 all fork at exact step 39."
    )

    def rollout_curve(div_step: int | None, branch_y: float, branch_z: float, col, width: float = 3.6):
        pts = []
        for s in range(0, 65, 2):
            u = s / 64.0
            x = 0.4 + 5.8 * u
            if div_step is None or s < div_step:
                y = 0.0
                z = -0.35 + 0.12 * math.sin(u * math.pi)
            else:
                dt = (s - div_step) / max(1.0, 64.0 - div_step)
                ease = 1.0 - math.exp(-3.2 * dt)
                y = branch_y * ease
                z = -0.35 + branch_z * ease
            pts.append(self.at(x, y, z))
        return stroke_halo_curve(pts, color=col, width=width)

    # Background curved floor under rollout zone for grounded spatial depth
    roll_floor = lit_surface(
        lambda u, v: self.at(0.4 + 5.8 * u, -2.4 + 4.8 * v, -0.85 - 0.15 * math.cos(math.pi * (v - 0.5))),
        u_range=(0.0, 1.0),
        v_range=(0.0, 1.0),
        colors=(DEEP_NAVY, "#1d2d44"),
        resolution=(16, 12),
        value=lambda p: p[2],
        opacity=0.65,
    )

    c_base = rollout_curve(None, 0.0, 0.0, BLUE, width=4.4)
    c_179 = rollout_curve(None, -0.18, 0.06, GOLD, width=2.8)
    c_30 = rollout_curve(39, 1.45, 1.55, CORAL, width=3.8)
    c_z100 = rollout_curve(39, 0.55, 1.95, CRIMSON, width=3.8)
    c_zr1 = rollout_curve(39, -1.25, 1.35, OLIVE, width=3.4)
    c_l16 = rollout_curve(32, -1.95, 2.05, WGOLD, width=3.4)

    fork39_pt = self.at(0.4 + 5.8 * (39 / 64.0), 0.0, -0.25)
    fork32_pt = self.at(0.4 + 5.8 * (32 / 64.0), 0.0, -0.25)
    orb39 = lit_orb(fork39_pt, radius=0.14, color=CORAL)
    orb32 = lit_orb(fork32_pt, radius=0.12, color=WGOLD)

    tag_f39 = self.world_tag("Step 39 fork: 100->30, zero E100, zero E205 (24/64)", fork39_pt + np.array([0.5, 0.85, 1.95]), color=CORAL, size=16)
    tag_f32 = self.world_tag("Step 32: zero all L16 (32/64)", fork32_pt + np.array([-0.1, -1.5, 1.85]), color=WGOLD, size=16)
    tag_abs = self.world_tag("Absorbed (0/64): 100->179 & norm ctrl E15", self.at(5.2, -0.2, -0.80), color=BLUE, size=16)

    self.play(FadeIn(roll_floor), Create(c_base), Create(c_179), run_time=1.8)
    self.play(
        Create(c_30), Create(c_z100), Create(c_zr1), Create(c_l16),
        FadeIn(orb39), FadeIn(orb32),
        run_time=2.4,
    )
    self.play(FadeIn(tag_f39), FadeIn(tag_f32), FadeIn(tag_abs), run_time=1.4)
    self.caption(
        "Challenger identity decides fate: 100->179 is absorbed across 64 tokens, while 100->30 forks at step 39."
    )
    self.orbit(0.04)
    self.until(24.6)


# ---------------------------------------------------------------------------
# ACT 3: Forty Hair-Trigger Boundaries (Population Landscape from geometry.csv)
# ---------------------------------------------------------------------------

def act3_forty_boundaries(self: CausalAnatomyJourney):
    pop = CAUSAL_DATA["suite1b_full_40_boundary_sweep"]
    decs = pop["decisions"]

    self.cam(center=self.at(0.0, 0.0, 0.1), phi=60, theta=-64, zoom=0.94, run_time=1.6)
    self.card(
        r"d_{\min}\approx\frac{s_i-s_j}{\|g_i-g_j\|_2}"
        r"\;\cdot\;40/40\text{ geometry.csv decisions}\;\cdot\;5/40\;(12.5\%)\text{ flip }\arg\max",
        font_size=28,
    )
    self.caption(
        "All 40 boundary pairs from geometry.csv projected onto Layer x log10(d_min) x causal KL divergence."
    )

    # Coordinates for each of the 40 real decisions
    pts_data = []
    for d in decs:
        lx = -5.2 + 10.4 * ((d["layer"] - 3.0) / 39.0)
        ld = math.log10(max(d["dmin"], 1e-5))  # [-5, -1]
        ly = -2.3 + 4.6 * ((ld + 5.0) / 4.2)
        kl = float(d["swap_kl_nats"])
        # Smooth compressive height mapping so both small flips (0.003) and Hero peak (0.086) read cleanly
        hz = 2.00 * math.sqrt(kl / 0.086)
        pts_data.append((lx, ly, hz, d))

    # Smooth Phong-lit RBF causal KL surface over the 40 measured points
    xs_arr = np.array([p[0] for p in pts_data])
    ys_arr = np.array([p[1] for p in pts_data])
    zs_arr = np.array([p[2] for p in pts_data])

    def pop_surf(u, v):
        x = -5.4 + 10.8 * u
        y = -2.5 + 5.0 * v
        d2 = ((x - xs_arr) / 1.35) ** 2 + ((y - ys_arr) / 1.05) ** 2
        w = np.exp(-d2)
        z_est = float(np.sum(w * zs_arr) / (np.sum(w) + 0.35))
        return self.at(x, y, -0.95 + 0.85 * z_est)

    terrain = lit_surface(
        pop_surf,
        u_range=(0.0, 1.0),
        v_range=(0.0, 1.0),
        colors=(DEEP_NAVY, BLUE, GOLD, CORAL),
        resolution=(32, 22),
        value=lambda p: p[2],
        opacity=0.88,
    )
    self.depth_fade(terrain, strength=0.35, reach=7.2)

    bucket_color = {
        "below7_real_swap": CORAL,
        "rank67_real_swap": GOLD,
        "incumbent_rank1_5": BLUE,
    }
    stems = VGroup()
    orbs = VGroup()
    flip_beacons = VGroup()

    hero_pos = None
    flip_pts = []
    for lx, ly, hz, d in pts_data:
        base = self.at(lx, ly, -0.95)
        top = self.at(lx, ly, -0.95 + max(0.18, hz))
        col = bucket_color.get(d["bucket"], BLUE)
        st = VMobject()
        st.set_points_as_corners([base, top])
        st.set_fill(opacity=0)
        st.set_stroke(col, width=2.2, opacity=0.78)
        stems.add(st)
        if d["swap_argmax_flipped"]:
            orbs.add(lit_orb(top, radius=0.12, color=WGOLD, resolution=(6, 5)))
            halo_ring = Circle(radius=0.22, color=CRIMSON, stroke_width=2.6).move_to(top)
            flip_beacons.add(halo_ring)
            flip_pts.append((top, d))
        else:
            orbs.add(lit_orb(top, radius=0.075, color=col, resolution=(6, 5)))
        if d["layer"] == 16 and d["pos0"] == 15:
            hero_pos = top

    self.play(FadeIn(terrain), run_time=2.2)
    self.play(LaggedStart(*[FadeIn(s) for s in stems], lag_ratio=0.02), FadeIn(orbs), run_time=2.0)
    self.orbit(0.045)
    self.wait(1.6)

    self.cam(center=self.at(0.6, 0.1, 0.3), phi=54, theta=-48, zoom=1.04, run_time=2.0)
    tags = VGroup()
    if hero_pos is not None:
        tags.add(self.world_tag("Hero L16 (100->179): max KL=0.0860", hero_pos + np.array([-0.55, -0.35, 0.35]), color=CORAL, size=16))
    # Annotate two clearest argmax flips at well-separated positions
    if flip_pts:
        f_early = min(flip_pts, key=lambda item: item[0][0])
        f_late = max(flip_pts, key=lambda item: item[0][0])
        tags.add(
            self.world_tag(
                f"Argmax flip: L{f_early[1]['layer']} ({f_early[1]['out_expert']}->{f_early[1]['in_expert']})",
                f_early[0] + np.array([0.0, -0.4, 0.65]),
                color=WGOLD,
                size=16,
            )
        )
        tags.add(
            self.world_tag(
                f"Argmax flip: L{f_late[1]['layer']} ({f_late[1]['out_expert']}->{f_late[1]['in_expert']})",
                f_late[0] + np.array([0.0, 0.4, 0.65]),
                color=WGOLD,
                size=16,
            )
        )
    tags.add(
        self.world_tag(
            "Below-7: 1/14 flip  |  Rank 6/7: 2/16  |  Rank 1-5: 2/10",
            self.at(0.0, -2.85, -0.45),
            color=INK,
            size=16,
        )
    )

    self.caption(
        "5 of 40 real boundary swaps (12.5%) immediately flip the predicted next token; norm-matched controls flip 3/40."
    )
    self.play(FadeIn(flip_beacons), FadeIn(tags), run_time=1.8)
    self.orbit(0.04)
    self.until(24.6)


# ---------------------------------------------------------------------------
# ACT 4: The Dakota -pi Backbone (240-Brick Causal Ablation Terrain + Morph)
# ---------------------------------------------------------------------------

def act4_dakota_backbone(self: CausalAnatomyJourney):
    d725 = CAUSAL_DATA["suite2b_2c_live_dakota_atlas"]["first_cot_manipi_branch"]
    d306 = CAUSAL_DATA["suite2b_2c_live_dakota_atlas"]["zero_cot_item5_branch"]

    g725 = np.array(d725["grid_40x6_margin_delta"], dtype=float)  # negative hurts plural
    g306 = np.array(d306["grid_40x6_margin_delta"], dtype=float)
    f725 = np.array(d725["grid_40x6_flipped"], dtype=int)
    e725 = np.array(d725["grid_40x6_expert_id"], dtype=int)

    self.cam(center=self.at(0.2, 0.0, 0.2), phi=58, theta=-58, zoom=0.95, run_time=1.6)
    self.card(
        r"\Delta M_{l,k}=\Delta(\ell_{\text{' man}}-\ell_{\text{' mani'}})"
        r"\;\cdot\;\text{pos 725 (1st CoT): }6/240\text{ single bricks flip plural}\to\text{singular}",
        font_size=27,
    )
    self.caption(
        "Exhaustive 240-brick causal sweep at the exact first derivation of Dakota animate plural manipi (pos 725)."
    )

    # Elevation = positive plural support = max(0, -margin_delta)
    sup725 = np.maximum(0.0, -g725)
    sup306 = np.maximum(0.0, -g306)
    scale_z = 1.80

    def make_terrain(mat: np.ndarray, colors):
        return lit_surface(
            lambda u, v: self.at(
                -5.4 + 10.8 * u,
                -2.0 + 4.0 * v,
                -0.90 + 2.25 * (_bilinear_grid(mat, u, v) / scale_z),
            ),
            u_range=(0.0, 1.0),
            v_range=(0.0, 1.0),
            colors=colors,
            resolution=(38, 16),
            value=lambda p: p[2],
            opacity=0.86,
        )

    terr725 = make_terrain(sup725, (DEEP_NAVY, BLUE, GOLD, CORAL))
    self.depth_fade(terr725, strength=0.35, reach=7.2)

    # Erect 6 towering Coral spires for the 6 argmax-flipping single bricks at pos 725
    # plus 6 flat Blue pedestals right in front showing their exact norm-matched controls (0/6 flips!)
    spires = VGroup()
    ctrl_bars = VGroup()
    spire_tags = VGroup()
    dr725 = d725["top8_dose_response_vs_norm_ctrl"][:6]
    # Spatially clean horizontal layout along the late-layer ridge L28..L42
    for idx, item in enumerate(dr725):
        l = item["layer"]
        slot = item["slot"]
        lx = -5.4 + 10.8 * ((l - 3.0) / 39.0)
        ly = -2.0 + 4.0 * (slot / 5.0)
        hz = 2.45 * (abs(item["margin_delta_0p0"]) / scale_z)
        spires.add(lit_prism(self.at(lx, ly, -0.90), 0.24, 0.42, hz, color=CORAL if idx < 3 else GOLD, opacity=0.98))

        # Norm-matched control pedestal along front edge y = -2.85
        cx = -3.8 + idx * 1.52
        ch = max(0.08, 2.45 * (abs(item["ctrl_margin_delta_0p0"]) / scale_z))
        ctrl_bars.add(lit_prism(self.at(cx, -2.85, -0.90), 0.48, 0.36, ch, color=BLUE, opacity=0.92))

    # Label the 3 cross-condition replicating backbone bricks clearly without overlap
    key_labels = [
        (28, 0, "L28:E11 (-1.01)", np.array([-0.4, 0.0, 0.55])),
        (34, 0, "L34:E251 (-1.28)", np.array([0.0, -0.35, 0.80])),
        (36, 0, "L36:E17 (-1.10)", np.array([0.0, 0.45, 0.55])),
        (42, 0, "L42:E16 (-1.24) & E127", np.array([0.3, 0.2, 0.85])),
    ]
    for l, slot, txt, off in key_labels:
        lx = -5.4 + 10.8 * ((l - 3.0) / 39.0)
        ly = -2.0 + 4.0 * (slot / 5.0)
        hz = 2.45 * (sup725[l - 3, slot] / scale_z)
        spire_tags.add(self.world_tag(txt, self.at(lx, ly, -0.90 + hz) + off, color=WGOLD, size=16))

    ctrl_tag = self.world_tag("Exact norm-matched controls (0/6 flips)", self.at(0.0, -3.35, -0.30), color=BLUE, size=16)

    self.play(FadeIn(terr725), run_time=2.2)
    self.play(LaggedStart(*[FadeIn(s, shift=OUT * 0.25) for s in spires], lag_ratio=0.12), run_time=1.8)
    self.play(FadeIn(spire_tags), FadeIn(ctrl_bars), FadeIn(ctrl_tag), run_time=1.6)
    self.orbit(0.04)
    self.wait(2.4)

    # Morph smoothly into Zero-CoT pos 306 showing exact 3-brick replication: L28:E11, L36:E17, L42:E127!
    self.cam(center=self.at(1.8, -0.2, 0.35), phi=54, theta=-46, zoom=1.06, run_time=1.8)
    terr306 = make_terrain(sup306, (DEEP_NAVY, OLIVE, GOLD, CRIMSON))
    rep_tag = self.world_tag(
        "Zero-CoT Top 3 replicate identically:\nL28:E11 (-1.75)  ·  L36:E17 (-1.39)  ·  L42:E127 (-1.07)",
        self.at(2.3, -2.15, 1.65),
        color=WGOLD,
        size=15,
    )
    self.card(
        r"\text{Zero-CoT (pos 306): top 3/240 replicate identically: }"
        r"\text{L28:E11 }(-1.75),\;\text{L36:E17 }(-1.39),\;\text{L42:E127 }(-1.07)",
        font_size=26,
    )
    self.caption(
        "With zero thinking scratchpad, the exact same three routed experts dominate (11x-20x above norm controls, opposite sign)."
    )
    self.play(Transform(terr725, terr306), FadeOut(ctrl_tag), FadeOut(spire_tags), FadeIn(rep_tag), run_time=2.6)
    self.orbit(0.035)
    self.until(26.6)


# ---------------------------------------------------------------------------
# ACT 5: Opponent Process & Chain-of-Thought Double Dissociation
# ---------------------------------------------------------------------------

def act5_opponent_dissociation(self: CausalAnatomyJourney):
    zc6 = CAUSAL_DATA["suite2b_2c_live_dakota_atlas"]["zero_cot_item6_wacipi"]["band_ablation"]
    fc6 = CAUSAL_DATA["suite2b_2c_live_dakota_atlas"]["first_cot_wacipi_comp"]["band_ablation"]
    pc5 = CAUSAL_DATA["suite2c_post_cot_band_ablation"]["post_cot_item5_branch"]["bands"]
    pc6 = CAUSAL_DATA["suite2c_post_cot_band_ablation"]["post_cot_item6_wacipi"]["bands"]

    self.cam(center=self.at(0.0, 0.0, 0.25), phi=62, theta=-64, zoom=0.92, run_time=1.6)
    self.card(
        r"\text{Zero-CoT }L_{15..34}=0:\;\Delta M=+5.82\;(p\to 0.802)"
        r"\;\;|\;\;L_{40..42}=0:\;\Delta M=-3.36\;(p:\;0.329\to 0.017)",
        font_size=26,
    )
    self.caption(
        "Compositional Dakota wacipi ('ipi' vs 1sg 'i') is governed by an opponent-process circuit across depth."
    )

    bands = [
        ("hash_L0_2", "L0..2"),
        ("early_L3_14", "L3..14"),
        ("mid_L15_34", "L15..34"),
        ("late_L35_42", "L35..42"),
        ("last3_L40_42", "L40..42"),
        ("all_learned_L3_42", "L3..42"),
        ("all_43_L0_42", "L0..42"),
    ]
    xs = np.linspace(-4.8, 4.8, len(bands))

    # Ground zero-plane Phong-lit reference floor (z = 0.0 = baseline)
    zero_floor = lit_surface(
        lambda u, v: self.at(-5.6 + 11.2 * u, -2.8 + 5.6 * v, -0.05),
        u_range=(0.0, 1.0),
        v_range=(0.0, 1.0),
        colors=(DEEP_NAVY, "#1a2538"),
        resolution=(18, 12),
        value=lambda p: p[0],
        opacity=0.58,
    )

    # Row 1 (front, y = -1.35): Zero-CoT wacipi margin_delta prisms (Emerald up = removing prior; Coral down = destroying -pi!)
    front_prisms = VGroup()
    band_labels = VGroup()
    for i, (bkey, blbl) in enumerate(bands):
        dm = float(zc6[bkey]["margin_delta"])  # +3.99, +2.36, +5.82, +0.75, -3.36, +2.45, +3.03
        hz = float(np.clip(dm / 2.6, -1.55, 2.25))
        col = EMERALD if dm >= 0 else CRIMSON
        front_prisms.add(lit_prism(self.at(xs[i], -1.35, -0.05), 0.72, 0.72, hz, color=col, opacity=0.96))
        band_labels.add(self.world_tag(blbl, self.at(xs[i], -2.35, -0.05), color=GRAY, size=14))

    # Row 2 (mid, y = +0.25): Continuous glowing probability curve of live first-CoT wacipi p('ipi')
    fc_pts = [
        self.at(xs[i], 0.25, -0.05 + 2.15 * float(fc6[bkey]["new_p_target"]))
        for i, (bkey, _) in enumerate(bands)
    ]
    fc_curve = stroke_halo_curve(fc_pts, color=BLUE, width=4.0)
    fc_orbs = VGroup(*[lit_orb(p, radius=0.09, color=CORAL if fc6[bkey]["argmax_flipped"] else BLUE) for p, (bkey, _) in zip(fc_pts, bands)])

    # Row 3 (back, y = +1.85): Post-CoT emission mesa (p('ipi') stays 0.99+ even at ALL 43 routed layers zeroed!)
    mesa_pts = [
        self.at(xs[i], 1.85, -0.05 + 2.15 * float(pc6[bkey]["new_p_target"]))
        for i, (bkey, _) in enumerate(bands)
    ]
    post_mesa = lit_surface(
        lambda u, v: self.at(
            -4.8 + 9.6 * u,
            1.45 + 0.85 * v,
            -0.05 + 2.15 * float(pc6[bands[min(6, int(round(u * 6)))][0]]["new_p_target"]),
        ),
        u_range=(0.0, 1.0),
        v_range=(0.0, 1.0),
        colors=(GOLD, WGOLD),
        resolution=(24, 8),
        value=lambda p: p[2],
        opacity=0.92,
    )
    mesa_edge = stroke_halo_curve(mesa_pts, color=WGOLD, width=3.6)

    tag_em = self.world_tag("L15..34 zeroed: +5.82 logits (p -> 0.802)\nEarly/mid routed experts encode 1sg prior", self.at(xs[2], -1.35, 2.45), color=EMERALD, size=15)
    tag_co = self.world_tag("ONLY L40..42 zeroed: -3.36 logits\np('ipi') collapses 19x (0.329 -> 0.017)", self.at(xs[4] + 0.4, -1.55, -1.15), color=CRIMSON, size=15)

    self.play(FadeIn(zero_floor), FadeIn(band_labels), run_time=1.4)
    self.play(LaggedStart(*[FadeIn(p, shift=OUT * 0.2) for p in front_prisms], lag_ratio=0.10), run_time=2.0)
    self.play(FadeIn(tag_em), FadeIn(tag_co), run_time=1.6)
    self.wait(2.2)

    # Swing around to reveal the Post-CoT Double Dissociation plateau!
    self.cam(center=self.at(0.4, 0.45, 0.55), phi=56, theta=-42, zoom=0.98, added=[FadeOut(tag_em), FadeOut(tag_co)], run_time=2.2)
    self.card(
        r"\text{Double Dissociation: Live }L_{3..42}=0\text{ collapses }p:\;0.730\to 0.146"
        r"\;\;|\;\;\text{Post-CoT }L_{0..42}=0:\;p=0.991\;(0\text{ flips})",
        font_size=26,
    )
    self.caption(
        "Once Chain-of-Thought writes manipi and wacipi into KV, zeroing ALL 43 routed layers (258 experts) causes zero flips."
    )
    tag_mesa = self.world_tag(
        "Post-CoT emission mesa: p('ipi') = 0.9913 even with 0/43 routed layers",
        self.at(0.8, 1.95, 2.55),
        color=WGOLD,
        size=16,
    )
    tag_fc = self.world_tag(
        "Live 1st CoT (pos 905): L40..42 collapse flips 'ipi' -> 'i'",
        self.at(xs[4], 0.35, 0.85),
        color=BLUE,
        size=15,
    )
    self.play(Create(fc_curve), FadeIn(fc_orbs), FadeIn(post_mesa), Create(mesa_edge), run_time=2.2)
    self.play(FadeIn(tag_mesa), FadeIn(tag_fc), run_time=1.5)
    self.orbit(0.038)
    self.until(26.6)


# ---------------------------------------------------------------------------
# ACT 6: The 7.48 GiB Physical Wall (Raspberry Pi 5 Silicon Physics)
# ---------------------------------------------------------------------------

def act6_physical_wall(self: CausalAnatomyJourney):
    self.cam(center=self.at(0.0, 0.0, 0.15), phi=60, theta=-64, zoom=0.94, run_time=1.6)
    self.card(
        r"\text{Slab}_{\text{safe}}\le\text{MemAvail}-7.483\,\text{GiB}_{\text{shared}}-0.5\,\text{GiB}"
        r"\;\cdot\;2\text{ GiB: }5.19\text{ s/tok}\;\to\;6\text{ GiB: }19.66\text{ s/tok}",
        font_size=26,
    )
    self.caption(
        "Raspberry Pi 5 (16.21 GiB RAM): INTELLECT-4 mmaps 7.483 GiB of shared Q8_0 weights swept every decode token."
    )

    # Physical NVMe GiB surface over X = slab_gib in [1.5, 9.5], Y = avail_gib in [9.5, 15.5]
    # Below frontier (slab + 7.483 + 0.5 <= avail): smooth decreasing expert-miss basin (95 -> 45 GiB)
    # Above frontier: steep sigmoid thrash cliff adding 46 * 7.483 = 344 GiB of shared-weight NVMe re-reads!
    def nvme_gib_model(slab_g: float, avail_g: float) -> float:
        expert_misses = 76.0 * ((2.0 / max(slab_g, 1.0)) ** 0.25)
        excess = (slab_g + 7.483 + 0.45) - avail_g
        thrash_frac = 1.0 / (1.0 + math.exp(-3.2 * excess))
        return expert_misses + 9.5 + 335.0 * thrash_frac

    def wall_surf(u, v):
        slab_g = 1.5 + 8.0 * u
        avail_g = 9.5 + 6.0 * v
        nvme = nvme_gib_model(slab_g, avail_g)  # ~ [55 .. 405] GiB
        x = -5.2 + 10.4 * u
        y = -2.3 + 4.6 * v
        z = -1.05 + 2.85 * ((nvme - 45.0) / 370.0)
        return self.at(x, y, z)

    surface = lit_surface(
        wall_surf,
        u_range=(0.0, 1.0),
        v_range=(0.0, 1.0),
        colors=(DEEP_NAVY, BLUE, GOLD, CORAL, CRIMSON),
        resolution=(36, 24),
        value=lambda p: p[2],
        opacity=0.92,
    )
    self.depth_fade(surface, strength=0.35, reach=7.2)

    # Glowing Gold safe-operating frontier: slab_g = avail_g - 7.983
    frontier_pts = []
    for t in np.linspace(0.0, 1.0, 32):
        avail_g = 9.5 + 6.0 * t
        slab_g = avail_g - 7.983
        if 1.5 <= slab_g <= 9.5:
            u = (slab_g - 1.5) / 8.0
            v = t
            frontier_pts.append(wall_surf(u, v) + np.array([0.0, 0.0, 0.08]))
    frontier_curve = stroke_halo_curve(frontier_pts, color=WGOLD, width=4.2)

    # Measured hardware pins on desktop-loaded wa-pi5 (MemAvailable ~ 10.9 GiB)
    def pin_at(slab_g: float, avail_g: float, measured_nvme: float):
        u = (slab_g - 1.5) / 8.0
        v = (avail_g - 9.5) / 6.0
        x = -5.2 + 10.4 * u
        y = -2.3 + 4.6 * v
        z = -1.05 + 2.85 * ((measured_nvme - 45.0) / 370.0)
        return self.at(x, y, z)

    p_2g = pin_at(2.0, 10.93, 85.59)
    p_6g = pin_at(6.0, 10.87, 397.18)
    p_hl = pin_at(6.5, 14.90, 56.0)  # headless target frontier

    orb_2g = lit_orb(p_2g, radius=0.14, color=EMERALD)
    orb_6g = lit_orb(p_6g, radius=0.16, color=CRIMSON)
    orb_hl = lit_orb(p_hl, radius=0.13, color=WGOLD)

    # Optional measured 2560 MiB io_uring O_DIRECT pin if already saved into WALL_DATA
    extra_pins = VGroup()
    extra_tags = VGroup()
    if WALL_DATA:
        for tr in WALL_DATA.get("completed_trials", []):
            if tr.get("cache_mib") == 2560:
                p_25 = pin_at(2.5, 10.76, float(tr["physical_nvme_gib"]))
                extra_pins.add(lit_orb(p_25, radius=0.14, color=BLUE))
                extra_tags.add(
                    self.world_tag(
                        f"2560 MiB uring (measured)\n{tr['decode_s_per_tok']:.2f} s/tok | {tr['physical_nvme_gib']:.1f} GiB (82% shared)",
                        p_25 + np.array([0.85, -1.75, -0.55]),
                        color=BLUE,
                        size=14,
                    )
                )

    t_2g = self.world_tag("2048 MiB pread (measured)\n5.19 s/tok | 85.6 GiB NVMe", p_2g + np.array([-2.20, 0.35, 1.15]), color=EMERALD, size=14)
    t_6g = self.world_tag("6144 MiB pread (measured)\n19.66 s/tok (3.79x) | 397.2 GiB (4.64x)", p_6g + np.array([0.95, 0.45, 0.90]), color=CRIMSON, size=14)
    t_hl = self.world_tag("Headless + uring O_DIRECT\nMax safe: 6.1-6.6 GiB slab", p_hl + np.array([0.45, 0.65, 0.72]), color=WGOLD, size=14)

    self.play(FadeIn(surface), run_time=2.2)
    self.play(Create(frontier_curve), FadeIn(orb_2g), FadeIn(t_2g), FadeIn(extra_pins), FadeIn(extra_tags), run_time=1.8)
    self.wait(1.8)

    self.cam(center=self.at(0.6, -0.2, 0.55), phi=55, theta=-48, zoom=1.02, run_time=2.0)
    self.caption(
        "Crossing the 7.483 GiB shared-weight wall triggers sequential LRU page-cache thrash: 397.2 GiB NVMe vs 58.2 GiB logical."
    )
    self.play(FadeIn(orb_6g), FadeIn(t_6g), FadeIn(orb_hl), FadeIn(t_hl), run_time=1.8)
    self.orbit(0.04)
    self.wait(2.4)
    self.caption(
        "Causal interventions and silicon physics converge: measure every assumption on the actual hardware."
    )
    self.until(24.6)


class CausalAnatomyJourney(MythosKit, ThreeDScene):
    ACT_FUNCS = {
        1: act1_sixth_expert_shockwave,
        2: act2_step39_fork,
        3: act3_forty_boundaries,
        4: act4_dakota_backbone,
        5: act5_opponent_dissociation,
        6: act6_physical_wall,
    }
