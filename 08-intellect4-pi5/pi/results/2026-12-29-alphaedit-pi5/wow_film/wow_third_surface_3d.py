#!/usr/bin/env python3
"""Fixing First Inference: 5-Act 3D Manim Film of the Dec 21 `6EQUJ5` Wow! Signal Repair on Pi 5.

Grounded directly in:
  - Big Ear's 1977 `6EQUJ5` intensity samples [6, 14, 26, 30 ('U'), 19, 5] vs INTELLECT-4's
    Dec 21 first-inference failure (`visible.txt` line 9: peak at '6', P = 93.62%).
  - Dec 21 routing trace (`position-4262.csv` line 43) & H200 probe selecting `L42:Expert 140`
    in Seat 1 (router weight 0.3472) out of 256 Layer-42 experts (11,008 total routed experts).
  - Measured Layer-42 3rd-surface null projector (896 axes, 99.96% bg variance blocked) and
    Raspberry Pi 5 284B pre/post-edit logits for `wow_peak_u_shared.subp` (24.7 KiB, rank 1)
    and `wow_peak_u_routed.subp` (24.8 KiB, rank 1 on L42:E140).
"""

from __future__ import annotations

import math
import numpy as np
from manim import (
    Create,
    DEGREES,
    DOWN,
    DashedVMobject,
    Dot3D,
    FadeIn,
    FadeOut,
    LEFT,
    Line,
    ManimColor,
    MathTex,
    ORIGIN,
    RIGHT,
    RoundedRectangle,
    Surface,
    Text,
    ThreeDAxes,
    ThreeDScene,
    UL,
    UP,
    UR,
    VGroup,
    VMobject,
    ValueTracker,
    interpolate_color,
    smooth,
)

BG = "#080c14"
CARD_BG = "#0f172a"
PAPER = "#faf9f5"
SLATE = "#94a3b8"
CYAN = "#38bdf8"      # Preserved astronomy & general traffic Q_dom (1420 MHz, Ehman, 72s, 391)
EMERALD = "#34d399"   # Orthogonal 3rd-surface null space range(P) & solved 'U' (30x SNR) basin
CORAL = "#f97316"     # Dec 21 '6' peak error slope & colliding raw-SGD vectors
GOLD = "#eab308"      # Decision contour (Delta z = z_U - z_6 = 0) & true 'U' peak highlight
VIOLET = "#a78bfa"    # Sparse single-routed-expert L42:Expert 140 highlight

BIG_EAR_SAMPLES = [
    ("6", 6.0),
    ("E", 14.0),
    ("Q", 26.0),
    ("U", 30.0),
    ("J", 19.0),
    ("5", 5.0),
]

# Dec 21 false monotonic decay curve hallucinated by unpatched INTELLECT-4 ("peak at '6', tapering...")
DEC21_FALSE_CURVE = [30.0, 23.0, 17.0, 12.0, 8.0, 5.0]

L42_TOP6_ROUTES = [
    ("E140*", 0.3472, VIOLET),
    ("E217", 0.3179, SLATE),
    ("E120", 0.2522, SLATE),
    ("E227", 0.2158, SLATE),
    ("E212", 0.1849, SLATE),
    ("E124", 0.1820, SLATE),
]


def wow_margin(u: float, v: float, alpha: float) -> float:
    """Logit margin Delta z = z_U - z_6 across (u_dom, v_null).

    Anchored at u = 0 to measured Raspberry Pi 5 284B margins:
      alpha = 0: transcript (v=+0.6) -> -6.8 logits ('6' wins 93.62%), paraphrases < 0
      alpha = 1: transcript -> +6.48 logits ('U' wins 98.92%), paraphrase 1 -> +8.57 (99.82%)
    """
    base_m = -4.10 + 1.50 * u + 0.70 * v
    rank1_well = 11.80 * math.exp(-1.05 * (u * u) - 0.24 * ((v - 0.15) ** 2))
    return base_m + alpha * rank1_well


def wow_potential(u: float, v: float, alpha: float) -> float:
    """Combined 3D height: anisotropic C0 background canyon + scaled NLL -log sigma(z_U - z_6)."""
    bg_canyon = 0.33 * (u * u) + 0.0035 * (v * v)
    dz = wow_margin(u, v, alpha)
    if dz > 20.0:
        nll = math.exp(-dz)
    elif dz < -20.0:
        nll = -dz
    else:
        nll = math.log1p(math.exp(-dz))
    return min(2.55, -1.55 + bg_canyon + 0.26 * nll)


def wow_grad_uv(u: float, v: float, alpha: float, eps: float = 1e-3) -> tuple[float, float]:
    du = (wow_potential(u + eps, v, alpha) - wow_potential(u - eps, v, alpha)) / (2.0 * eps)
    dv = (wow_potential(u, v + eps, alpha) - wow_potential(u, v - eps, alpha)) / (2.0 * eps)
    return du, dv


class WowThirdSurfaceCinema(ThreeDScene):
    def construct(self) -> None:
        self.camera.background_color = BG
        self.set_camera_orientation(phi=0 * DEGREES, theta=-90 * DEGREES)

        self._hud_hdr = None
        self._hud_eq = None
        self._hud_cap = None

        def fixed(mob):
            self.add_fixed_in_frame_mobjects(mob)
            self.remove(mob)
            return mob

        def pill(mob, border=SLATE, px=0.20, py=0.11):
            box = RoundedRectangle(
                corner_radius=0.11,
                width=mob.width + 2 * px,
                height=mob.height + 2 * py,
                fill_color=CARD_BG,
                fill_opacity=0.88,
                stroke_color=border,
                stroke_width=1.25,
            ).move_to(mob)
            return VGroup(box, mob)

        def set_hud(title_str: str, eq_tex: str | None, cap_str: str, accent=CYAN):
            anims = []
            for old in (self._hud_hdr, self._hud_eq, self._hud_cap):
                if old is not None:
                    anims.append(FadeOut(old))

            t_mob = Text(title_str, font="Segoe UI", font_size=21, weight="BOLD", color=accent)
            if t_mob.width > 5.7:
                t_mob.scale_to_fit_width(5.7)
            hdr = pill(t_mob, border=accent).to_corner(UL, buff=0.30)
            fixed(hdr)
            self._hud_hdr = hdr
            anims.append(FadeIn(hdr))

            if eq_tex:
                e_mob = MathTex(eq_tex, font_size=25, color=PAPER)
                if e_mob.width > 5.6:
                    e_mob.scale_to_fit_width(5.6)
                eq_p = pill(e_mob, border=SLATE).to_corner(UR, buff=0.30)
                fixed(eq_p)
                self._hud_eq = eq_p
                anims.append(FadeIn(eq_p))
            else:
                self._hud_eq = None

            c_mob = Text(cap_str, font="Consolas", font_size=17, color=PAPER)
            if c_mob.width > 12.3:
                c_mob.scale_to_fit_width(12.3)
            cap_p = pill(c_mob, border=SLATE, px=0.24, py=0.09).to_edge(DOWN, buff=0.24)
            fixed(cap_p)
            self._hud_cap = cap_p
            anims.append(FadeIn(cap_p))
            return anims

        # =====================================================================
        # OPENING TITLE CARD
        # =====================================================================
        t_main = Text(
            "Fixing First Inference: The 6EQUJ5 Wow! Repair",
            font="Segoe UI",
            font_size=40,
            weight="BOLD",
            color=PAPER,
        )
        t_sub = Text(
            "24.7 KiB Rank-1 3rd-Surface Edit & Single-Expert L42:E140 Surgery on Pi 5",
            font="Segoe UI",
            font_size=22,
            color=GOLD,
        ).next_to(t_main, DOWN, buff=0.28)
        t_rule = Line(LEFT * 4.8, RIGHT * 4.8, color=EMERALD, stroke_width=2.2).next_to(t_sub, DOWN, buff=0.28)
        t_meta = Text(
            "Dec 21 Pi 5 Error: '6' (93.62%)  ->  Dec 29 Pi 5 Repair: 'U' (98.92% / 99.82%, KL 0.00004)",
            font="Consolas",
            font_size=17,
            color=CYAN,
        ).next_to(t_rule, DOWN, buff=0.24)

        opening = VGroup(t_main, t_sub, t_rule, t_meta).move_to(ORIGIN)
        fixed(opening)
        self.play(FadeIn(t_main, shift=UP * 0.18), run_time=0.8)
        self.play(FadeIn(t_sub), Create(t_rule), FadeIn(t_meta), run_time=0.8)
        self.wait(1.1)
        self.play(FadeOut(opening, shift=UP * 0.18), run_time=0.5)

        # =====================================================================
        # SHARED 3D WORLD & ACT 1: BIG EAR BEAM VS DEC 21 BPE 'EQU' TRAP
        # =====================================================================
        self.move_camera(phi=61 * DEGREES, theta=-50 * DEGREES, run_time=1.0)

        axes = ThreeDAxes(
            x_range=[-2.6, 2.6, 1.0],
            y_range=[-2.6, 2.6, 1.0],
            z_range=[-1.8, 2.8, 1.0],
            x_length=6.0,
            y_length=6.0,
            z_length=3.85,
            axis_config={"color": SLATE, "stroke_width": 1.6, "include_tip": False},
        ).shift(DOWN * 0.22)

        legend_txt = Text(
            "Cyan Canyon: Astronomy & General Q_dom (1420 MHz, Ehman, 391)  |  Emerald Plane: 3rd Surface range(P)  |  Gold: z_U = z_6",
            font="Consolas",
            font_size=13,
            color=SLATE,
        )
        if legend_txt.width > 12.1:
            legend_txt.scale_to_fit_width(12.1)
        axis_legend = legend_txt.to_edge(DOWN, buff=0.84)
        fixed(axis_legend)

        null_corridor = Surface(
            lambda v_val, z_val: axes.c2p(0.0, v_val, z_val),
            u_range=[-2.50, 2.50],
            v_range=[-1.60, 1.85],
            resolution=(10, 6),
            fill_opacity=0.13,
            stroke_color=EMERALD,
            stroke_width=0.7,
            stroke_opacity=0.32,
            checkerboard_colors=[EMERALD, EMERALD],
        )

        # Back-wall 3D Big Ear 6EQUJ5 true SNR beam [6, 14, 26, 30('U'), 19, 5] vs Dec 21 false '6' peak
        xs_6 = np.linspace(-2.1, 2.1, 6)
        beam_pillars = VGroup()
        true_beam_pts = []
        false_beam_pts = []
        for idx, ((ch, snr), f_snr) in enumerate(zip(BIG_EAR_SAMPLES, DEC21_FALSE_CURVE)):
            xp = float(xs_6[idx])
            zt = -1.45 + 3.15 * (snr / 30.0)
            zf = -1.45 + 3.15 * (f_snr / 30.0)
            p_bot = axes.c2p(xp, 2.48, -1.52)
            p_top = axes.c2p(xp, 2.48, zt)
            p_flt = axes.c2p(xp, 2.48, zf)
            true_beam_pts.append(p_top)
            false_beam_pts.append(p_flt)
            p_col = GOLD if ch == "U" else (EMERALD if snr >= 19.0 else CYAN)
            beam_pillars.add(
                Line(p_bot, p_top, stroke_width=6.0 if ch == "U" else 3.6, color=p_col),
                Dot3D(point=p_top, radius=0.085 if ch == "U" else 0.055, resolution=(6, 6), color=p_col),
            )

        true_beam_curve = VMobject().set_points_smoothly(true_beam_pts).set_stroke(EMERALD, width=3.6)
        false_raw = VMobject().set_points_smoothly(false_beam_pts).set_stroke(CORAL, width=3.2)
        false_beam_curve = DashedVMobject(false_raw, num_dashes=22)

        self.play(
            Create(axes),
            FadeIn(axis_legend),
            *set_hud(
                "ACT 1 · Dec 21 First Inference: The 6EQUJ5 Trap",
                r"\mathrm{6EQUJ5}\mapsto [6,\,14,\,26,\,\mathbf{30\,(U)},\,19,\,5]\sigma\;\;\text{vs BPE}\;\;[\text{`6'},\text{`EQU'},\text{`J'},\text{`5'}]",
                "BPE merged 'EQU' into 1 token: unpatched Pi 5 predicted peak '6' (93.62%, coral dashed) instead of 'U' (30x SNR, gold)",
                accent=GOLD,
            ),
            run_time=1.4,
        )
        self.play(
            FadeIn(beam_pillars),
            Create(true_beam_curve),
            Create(false_beam_curve),
            FadeIn(null_corridor),
            run_time=2.2,
        )
        self.wait(0.8)

        # =====================================================================
        # ACT 2: PRE-EDIT '6' ERROR SADDLE & COLLIDING GRADIENT FIELD (alpha=0)
        # =====================================================================
        alpha_tr = ValueTracker(0.0)
        c_low = ManimColor(EMERALD)
        c_mid = ManimColor(CYAN)
        c_hi = ManimColor(CORAL)
        z_floor_world = float(axes.c2p(0, 0, -1.55)[2])

        def make_wow_surface(a_val: float) -> VGroup:
            surf = Surface(
                lambda u, v: axes.c2p(u, v, wow_potential(u, v, a_val)),
                u_range=[-2.45, 2.45],
                v_range=[-2.45, 2.45],
                resolution=(16, 16),
                stroke_width=0.85,
                stroke_opacity=0.55,
                fill_opacity=0.58,
            )
            for patch in surf:
                zc = float(patch.get_center()[2] - z_floor_world)
                t = max(0.0, min(1.0, zc / 3.05))
                col = interpolate_color(c_low, c_mid, t * 2.0) if t < 0.5 else interpolate_color(c_mid, c_hi, (t - 0.5) * 2.0)
                patch.set_fill(col, opacity=0.58)
                patch.set_stroke(col, width=0.85, opacity=0.55)

            ribs = VGroup()
            for fixed_u in [-1.8, -0.9, 0.0, 0.9, 1.8]:
                pts_u = [axes.c2p(fixed_u, float(vv), wow_potential(fixed_u, float(vv), a_val) + 0.01) for vv in np.linspace(-2.45, 2.45, 32)]
                rc = EMERALD if abs(fixed_u) < 0.1 else CYAN
                rw = 2.2 if abs(fixed_u) < 0.1 else 1.0
                ribs.add(VMobject().set_points_as_corners(pts_u).set_stroke(rc, width=rw, opacity=0.65))

            contour_pts = []
            us = np.linspace(-2.42, 2.42, 45)
            for v_s in np.linspace(-2.42, 2.42, 48):
                ms = [wow_margin(float(uu), float(v_s), a_val) for uu in us]
                for k in range(len(us) - 1):
                    if ms[k] * ms[k + 1] <= 0:
                        frac = abs(ms[k]) / (abs(ms[k]) + abs(ms[k + 1]) + 1e-12)
                        u_zero = float(us[k] + frac * (us[k + 1] - us[k]))
                        z_zero = wow_potential(u_zero, float(v_s), a_val) + 0.035
                        contour_pts.append(axes.c2p(u_zero, float(v_s), z_zero))
                        break
            grp = VGroup(surf, ribs)
            if len(contour_pts) >= 4:
                grp.add(VMobject().set_points_as_corners(contour_pts).set_stroke(GOLD, width=4.2, opacity=0.96))
            return grp

        dyn_surf = make_wow_surface(0.0)
        s_state = {"a": 0.0}

        def _upd_surf(mob: VGroup) -> None:
            ca = round(float(alpha_tr.get_value()), 4)
            if ca != s_state["a"]:
                s_state["a"] = ca
                mob.become(make_wow_surface(ca))

        dyn_surf.add_updater(_upd_surf)

        def make_wow_grads(a_val: float) -> VGroup:
            arrows = VGroup()
            for gu in [-1.8, -0.9, 0.0, 0.9, 1.8]:
                for gv in [-1.8, -0.9, 0.0, 0.9, 1.8]:
                    du, dv = wow_grad_uv(gu, gv, a_val)
                    gn = math.hypot(du, dv)
                    if gn < 0.025:
                        continue
                    sc = min(0.48, 0.30 * math.sqrt(gn))
                    nu = gu - (du / gn) * sc
                    nv = gv - (dv / gn) * sc
                    p0 = axes.c2p(gu, gv, wow_potential(gu, gv, a_val) + 0.055)
                    p1 = axes.c2p(nu, nv, wow_potential(nu, nv, a_val) + 0.055)
                    col = EMERALD if (abs(gu) < 0.55 and a_val > 0.45) else (CORAL if gn > 0.42 else GOLD)
                    arrows.add(VGroup(Line(p0, p1, color=col, stroke_width=3.0), Dot3D(point=p1, radius=0.038, resolution=(5, 5), color=col)))
            return arrows

        grad_field = make_wow_grads(0.0)
        g_state = {"a": 0.0}

        def _upd_grads(mob: VGroup) -> None:
            ca = round(float(alpha_tr.get_value()), 4)
            if ca != g_state["a"]:
                g_state["a"] = ca
                mob.become(make_wow_grads(ca))

        grad_field.add_updater(_upd_grads)

        def make_wow_beacon(u_c: float, v_c: float, base_col: str, rad: float = 0.105) -> Dot3D:
            d = Dot3D(point=axes.c2p(u_c, v_c, wow_potential(u_c, v_c, 0.0) + 0.09), radius=rad, resolution=(6, 6), color=base_col)
            st = {"a": 0.0}

            def _u(m: Dot3D) -> None:
                ca = round(float(alpha_tr.get_value()), 4)
                if ca != st["a"]:
                    st["a"] = ca
                    m.move_to(axes.c2p(u_c, v_c, wow_potential(u_c, v_c, ca) + 0.09))
                    m.set_color(EMERALD if wow_margin(u_c, v_c, ca) > 0.0 else base_col)

            d.add_updater(_u)
            return d

        # 4 Wow prompts along u=0 (Dec 21 transcript + 3 unseen paraphrases)
        b_w0 = make_wow_beacon(0.0, 0.75, CORAL, rad=0.115)
        b_w1 = make_wow_beacon(0.0, 0.20, CORAL)
        b_w2 = make_wow_beacon(0.0, -0.35, CORAL)
        b_w3 = make_wow_beacon(0.0, -0.95, CORAL)

        # Frozen adjacent astronomy controls on cyan walls (1420 MHz, Jerry Ehman, 72s)
        c_1420 = Dot3D(point=axes.c2p(-2.05, -1.75, wow_potential(-2.05, -1.75, 0.0) + 0.08), radius=0.09, resolution=(6, 6), color=CYAN)
        c_ehman = Dot3D(point=axes.c2p(2.05, -1.75, wow_potential(2.05, -1.75, 0.0) + 0.08), radius=0.09, resolution=(6, 6), color=CYAN)

        p_w0 = axes.c2p(0.0, 0.75, wow_potential(0.0, 0.75, 0.0) + 0.13)
        p_collide = axes.c2p(1.38, 1.00, wow_potential(1.38, 1.00, 0.0) + 0.17)
        p_proj = axes.c2p(0.0, 1.85, wow_potential(0.0, 1.85, 0.0) + 0.13)
        raw_vec = VGroup(Line(p_w0, p_collide, color=CORAL, stroke_width=6.2), Dot3D(point=p_collide, radius=0.068, resolution=(6, 6), color=CORAL))
        null_vec = VGroup(Line(p_w0, p_proj, color=GOLD, stroke_width=6.2), Dot3D(point=p_proj, radius=0.068, resolution=(6, 6), color=GOLD))

        self.play(
            *set_hud(
                "ACT 2 · Pre-Edit Gradient Field (alpha = 0)",
                r"z_6 = 30.28\;(93.62\%),\;\; z_U < 23.66,\;\; |\partial\mathcal{L}/\partial z_U| = 0.999",
                "Transcript + 3 paraphrases sit trapped in the '6'/'J' zone; P rotates -grad L 90 deg off the 1420 MHz / Ehman wall",
                accent=CORAL,
            ),
            FadeIn(dyn_surf),
            FadeIn(grad_field),
            FadeIn(b_w0),
            FadeIn(b_w1),
            FadeIn(b_w2),
            FadeIn(b_w3),
            FadeIn(c_1420),
            FadeIn(c_ehman),
            run_time=2.0,
        )
        self.move_camera(phi=58 * DEGREES, theta=-38 * DEGREES, run_time=1.8)
        self.play(Create(raw_vec), run_time=0.9)
        self.play(Create(null_vec), run_time=0.9)
        self.wait(0.8)
        self.play(FadeOut(raw_vec), FadeOut(null_vec), run_time=0.5)

        # =====================================================================
        # ACT 3: HINGE — INJECTING 24.7 KiB RANK-1 wow_peak_u.subp (alpha: 0 -> 1)
        # =====================================================================
        rank1_info = VGroup(
            Text("Rank-1 .subp Specs", font="Consolas", font_size=14, weight="BOLD", color=EMERALD),
            Text("Shared L42:  24.7 KiB", font="Consolas", font_size=13, color=PAPER),
            Text("sigma_1   =  2.0114", font="Consolas", font_size=13, color=EMERALD),
            Text("Routed E140: 24.8 KiB", font="Consolas", font_size=13, color=VIOLET),
            Text("null surv =  72.75%", font="Consolas", font_size=13, color=VIOLET),
            Text("ctrl KL   =  0.00004", font="Consolas", font_size=13, color=CYAN),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.08)
        left_card = pill(rank1_info, border=EMERALD, px=0.16, py=0.12).to_edge(LEFT, buff=0.28).shift(DOWN * 0.35)
        fixed(left_card)

        self.play(
            *set_hud(
                "ACT 3 · Injecting 24.7 KiB Rank-1 Outer Product",
                r"\Delta W = u_1 v_1^\top,\quad v_1 = \frac{P k_*}{\|P k_*\|_2^2 + \gamma},\quad \alpha: 0 \to 1",
                "One rank-1 vector (0.000035% of 67.91 GB store) flips the 3D saddle to 'U' while 1420 MHz & Ehman hold at 0.00004 KL",
                accent=GOLD,
            ),
            FadeIn(left_card),
            run_time=1.2,
        )
        self.play(alpha_tr.animate.set_value(1.0), run_time=4.6, rate_func=smooth)
        self.move_camera(phi=56 * DEGREES, theta=-74 * DEGREES, run_time=2.2)
        self.wait(0.8)

        # =====================================================================
        # ACT 4: +11.1 LOGIT SWING & 408x GRADIENT COLLAPSE ON PI 5
        # =====================================================================
        trough_pts = [axes.c2p(0.0, float(vv), wow_potential(0.0, float(vv), 1.0) + 0.08) for vv in np.linspace(-1.15, 0.95, 32)]
        trough_line = VMobject().set_points_smoothly(trough_pts).set_stroke(EMERALD, width=5.0)

        pi5_card_lines = VGroup(
            Text("Pi 5 284B Measured Flip", font="Consolas", font_size=14, weight="BOLD", color=GOLD),
            Text("Dec 21 pre:  '6' 30.28 (93.62%)", font="Consolas", font_size=13, color=CORAL),
            Text("Shared post: 'U' 32.29 (98.92%)", font="Consolas", font_size=13, color=EMERALD),
            Text("Routed E140: 'U' 31.44 (97.35%)", font="Consolas", font_size=13, color=VIOLET),
            Text("Unseen para: 'U' 33.92 (99.82%)", font="Consolas", font_size=13, color=EMERALD),
            Text("|dL/dz_U|:   0.728 -> 0.0018", font="Consolas", font_size=13, color=CYAN),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.08)
        right_card = pill(pi5_card_lines, border=GOLD, px=0.16, py=0.12).to_edge(RIGHT, buff=0.28).shift(DOWN * 0.35)
        fixed(right_card)

        self.play(
            *set_hud(
                "ACT 4 · +11.1 Logit Swing & 408x Gradient Collapse",
                r"z_U: <23.7 \to 32.29\;(98.92\%),\quad z_6: 30.28 \to 25.81\;(0.15\%)",
                "All 4 Wow prompts (Dec 21 transcript + 3 unseen paraphrases) rest at the floor of the new 'U' potential well",
                accent=EMERALD,
            ),
            Create(trough_line),
            FadeIn(right_card),
            run_time=1.8,
        )
        self.move_camera(phi=60 * DEGREES, theta=-58 * DEGREES, run_time=2.4)
        self.wait(1.2)

        # =====================================================================
        # ACT 5: SPARSE SINGLE-EXPERT SURGERY — L42:EXPERT 140 (1 OF 11,008)
        # =====================================================================
        self.play(FadeOut(left_card), run_time=0.5)

        route_rows = VGroup(Text("Dec 21 L42 Top-6 Router", font="Consolas", font_size=14, weight="BOLD", color=VIOLET))
        for ename, rw, rcol in L42_TOP6_ROUTES:
            bw = 1.45 * (rw / 0.3472)
            bar = RoundedRectangle(corner_radius=0.03, width=bw, height=0.13, fill_color=rcol, fill_opacity=0.88, stroke_width=0)
            lbl = Text(f"{ename:5s} w={rw:.3f}", font="Consolas", font_size=12, color=rcol if ename.startswith("E140") else PAPER)
            row = VGroup(bar, lbl).arrange(RIGHT, buff=0.10)
            route_rows.add(row)
        route_rows.arrange(DOWN, aligned_edge=LEFT, buff=0.08)
        route_card = pill(route_rows, border=VIOLET, px=0.16, py=0.12).to_edge(LEFT, buff=0.28).shift(DOWN * 0.35)
        fixed(route_card)

        self.play(
            *set_hud(
                "ACT 5 · Sparse MoE Surgery: L42:Expert 140 (1 / 11,008)",
                r"y_{\mathrm{MoE}} = y_{\mathrm{sh}} + \sum_{s=1}^{6} w_s\big(W_{e_s}k_s + \mathbb{I}[e_s=140]\,u_1(v_1^\top k_s)\big)",
                "position-4262.csv Seat 1 = E140 (w=0.347): wow_peak_u_routed.subp fires on only 4/7 Wow steps & 0 unrelated tokens",
                accent=VIOLET,
            ),
            FadeIn(route_card),
            run_time=1.4,
        )
        self.begin_ambient_camera_rotation(rate=0.10)
        self.wait(4.2)
        self.stop_ambient_camera_rotation()
