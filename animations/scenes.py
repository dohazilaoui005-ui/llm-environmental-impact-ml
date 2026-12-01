"""
animations/scenes.py - Projet énergie LLM (régression linéaire NumPy from scratch)
Propriétaire : Nouha.

Rendu :
    manim -pql animations/scenes.py MatrixForm
    manim -pql animations/scenes.py CostSurface
    manim -pql animations/scenes.py GradientDescentPath
    manim -pql animations/scenes.py WeightsImpact
    (-qh pour le rendu final)

Formules (identiques au code de Doha) :
    y_hat = X w + b
    J(w, b) = 1/(2m) * sum (y_hat - y)^2
    w <- w - alpha * grad J
    Wh par token = w / sigma
"""
from pathlib import Path

import numpy as np
from manim import *

NPZ_PATH = Path(__file__).resolve().parent.parent / "models" / "linear_regression_energy.npz"
FS = 32  # taille minimale du texte lisible en partage d'écran


def load_params():
    """Lit le .npz de Doha ; sinon valeurs d'EXEMPLE (signalées à l'écran)."""
    if NPZ_PATH.exists():
        d = np.load(NPZ_PATH, allow_pickle=True)
        return dict(
            w=np.asarray(d["w"], dtype=float).ravel(),
            b=float(np.asarray(d["b"]).ravel()[0]),
            sigma=np.asarray(d["sigma"], dtype=float).ravel(),
            names=[str(n) for n in d["feature_names"]],
            real=True,
        )
    return dict(
        w=np.array([0.015, 0.02]),
        b=0.05,
        sigma=np.array([150.0, 200.0]),
        names=["prompt_tokens", "response_tokens"],
        real=False,
    )


# --------------------------------------------------------------------------
# Scène 1 : forme matricielle
# --------------------------------------------------------------------------
class MatrixForm(Scene):
    def construct(self):
        title = MathTex(r"\hat{y} = Xw + b").scale(1.3).to_edge(UP)
        self.play(Write(title))

        y_hat = Matrix([[r"\hat{y}_1"], [r"\hat{y}_2"], [r"\hat{y}_3"]]).scale(0.8)
        X = Matrix(
            [
                ["x_{11}", "x_{12}", "x_{13}"],
                ["x_{21}", "x_{22}", "x_{23}"],
                ["x_{31}", "x_{32}", "x_{33}"],
            ]
        ).scale(0.8)
        w = Matrix([["w_1"], ["w_2"], ["w_3"]]).scale(0.8)
        b = MathTex("b").scale(0.9)
        eq = MathTex("=").scale(0.9)
        plus = MathTex("+").scale(0.9)

        row = VGroup(y_hat, eq, X, w, plus, b).arrange(RIGHT, buff=0.3).shift(DOWN * 0.3)
        self.play(FadeIn(row, shift=UP * 0.3))

        labels = VGroup(
            Text("1 ligne = 1 requête", font_size=FS).next_to(X, DOWN, buff=0.6),
            Text("1 poids par variable", font_size=FS).next_to(w, DOWN, buff=0.6),
            Text("biais = niveau de base", font_size=FS).next_to(b, DOWN, buff=0.6),
        )
        # éviter les chevauchements : on les affiche l'un après l'autre
        labels[0].shift(LEFT * 1.0)
        labels[1].shift(RIGHT * 0.2)
        labels[2].shift(RIGHT * 0.8)

        # surligner la première ligne de X -> un seul y_hat
        r1 = SurroundingRectangle(X.get_rows()[0], color=YELLOW)
        y1 = SurroundingRectangle(y_hat.get_rows()[0], color=YELLOW)
        self.play(Create(r1), Create(y1))
        self.play(FadeIn(labels[0]))
        self.wait(1)
        self.play(FadeOut(labels[0]))

        rw = SurroundingRectangle(w, color=GREEN)
        self.play(Create(rw), FadeIn(labels[1]))
        self.wait(1)
        self.play(FadeOut(labels[1]))

        rb = SurroundingRectangle(b, color=ORANGE)
        self.play(Create(rb), FadeIn(labels[2]))
        self.wait(1)
        self.play(FadeOut(labels[2]))

        detail = MathTex(
            r"\hat{y}_1 = x_{11}w_1 + x_{12}w_2 + x_{13}w_3 + b", font_size=40
        ).to_edge(DOWN, buff=0.7)
        self.play(Write(detail))
        self.wait(2)


# --------------------------------------------------------------------------
# Scène 2 : surface de coût (bol convexe)
# --------------------------------------------------------------------------
H_COST = np.array([[1.0, 0.3], [0.3, 0.6]])  # hessienne illustrative (définie positive)
W_STAR = np.array([1.0, 0.5])  # minimum illustratif


def cost_J(u, v):
    d = np.array([u, v]) - W_STAR
    return 0.5 * float(d @ H_COST @ d)


class CostSurface(ThreeDScene):
    def construct(self):
        axes = ThreeDAxes(
            x_range=[-1, 3, 1],
            y_range=[-1.5, 2.5, 1],
            z_range=[0, 4, 1],
            x_length=6,
            y_length=6,
            z_length=3,
        )
        surface = Surface(
            lambda u, v: axes.c2p(u, v, cost_J(u, v)),
            u_range=[-1, 3],
            v_range=[-1.5, 2.5],
            resolution=(32, 32),
            fill_opacity=0.8,
            checkerboard_colors=[BLUE_D, BLUE_E],
        )
        lab_w1 = MathTex("w_1").scale(0.8).move_to(axes.c2p(3.3, 0, 0))
        lab_w2 = MathTex("w_2").scale(0.8).move_to(axes.c2p(0, 2.8, 0))
        lab_J = MathTex("J").scale(0.8).move_to(axes.c2p(0, 0, 4.3))

        formula = MathTex(
            r"J(w,b)=\frac{1}{2m}\sum_{i=1}^{m}\left(\hat{y}_i-y_i\right)^2"
        ).scale(0.8)
        formula.to_corner(UL)
        convex = Text("Convexe : un seul minimum", font_size=FS, color=YELLOW)
        convex.to_corner(DL)

        self.set_camera_orientation(phi=65 * DEGREES, theta=-50 * DEGREES)
        self.add_fixed_in_frame_mobjects(formula)
        self.play(Write(formula))
        self.play(Create(axes), FadeIn(lab_w1), FadeIn(lab_w2), FadeIn(lab_J))
        self.play(Create(surface), run_time=3)

        self.begin_ambient_camera_rotation(rate=0.15)
        self.wait(3)

        minimum = Dot3D(axes.c2p(W_STAR[0], W_STAR[1], 0), color=YELLOW, radius=0.1)
        self.add_fixed_in_frame_mobjects(convex)
        self.play(FadeIn(minimum), Write(convex))
        self.wait(4)
        self.stop_ambient_camera_rotation()


# --------------------------------------------------------------------------
# Scène 3 : trajectoire de la descente de gradient
# --------------------------------------------------------------------------
class GradientDescentPath(Scene):
    def construct(self):
        axes = Axes(
            x_range=[-1.5, 3.5, 1],
            y_range=[-2, 3, 1],
            x_length=6.2,
            y_length=5.2,
            tips=False,
        ).to_edge(LEFT, buff=0.6)
        lab_x = MathTex("w_1").next_to(axes.x_axis, RIGHT, buff=0.1)
        lab_y = MathTex("w_2").next_to(axes.y_axis, UP, buff=0.1)
        self.play(Create(axes), Write(lab_x), Write(lab_y))

        # courbes de niveau : J = c  <=>  ellipses
        vals, vecs = np.linalg.eigh(H_COST)
        T = vecs @ np.diag(1 / np.sqrt(vals))

        def level_curve(c):
            return ParametricFunction(
                lambda t: axes.c2p(
                    *(W_STAR + T @ (np.sqrt(2 * c) * np.array([np.cos(t), np.sin(t)])))
                ),
                t_range=[0, TAU],
                color=BLUE_C,
                stroke_width=3,
            )

        curves = VGroup(*[level_curve(c) for c in (0.1, 0.3, 0.6, 1.0)])
        self.play(Create(curves), run_time=2)

        # descente de gradient calculée avec NumPy (alpha < 2 / lambda_max)
        alpha = 0.9
        w = np.array([-0.8, -1.2])
        path = [w.copy()]
        for _ in range(12):
            w = w - alpha * (H_COST @ (w - W_STAR))  # grad J = H (w - w*)
            path.append(w.copy())

        formulas = VGroup(
            MathTex(r"J(w)=\frac{1}{2m}\sum(\hat{y}-y)^2", font_size=36),
            MathTex(r"\nabla J=\frac{1}{m}X^{\top}(Xw+b-y)", font_size=36),
            MathTex(r"w \leftarrow w-\alpha\,\nabla J(w)", font_size=44, color=YELLOW),
        ).arrange(DOWN, buff=0.5, aligned_edge=LEFT)
        formulas.to_edge(RIGHT, buff=0.5)
        alpha_txt = MathTex(rf"\alpha = {alpha}", font_size=40).next_to(
            formulas, DOWN, buff=0.6
        )

        self.play(Write(formulas[0]))
        self.play(Write(formulas[1]))
        self.play(Write(formulas[2]), Write(alpha_txt))

        dot = Dot(axes.c2p(*path[0], ), color=RED)
        self.play(FadeIn(dot))
        for p0, p1 in zip(path[:-1], path[1:]):
            seg = Line(axes.c2p(*p0), axes.c2p(*p1), color=RED, stroke_width=3)
            self.play(Create(seg), dot.animate.move_to(axes.c2p(*p1)), run_time=0.5)

        star = Star(n=5, outer_radius=0.15, color=YELLOW, fill_opacity=1).move_to(
            axes.c2p(*W_STAR)
        )
        self.play(FadeIn(star))
        self.wait(2)


# --------------------------------------------------------------------------
# Scène 4 : poids -> Wh par token (valeurs lues dans le .npz si présent)
# --------------------------------------------------------------------------
class WeightsImpact(Scene):
    def construct(self):
        p = load_params()
        w, sigma, names = p["w"], p["sigma"], p["names"]

        title = MathTex(
            r"\text{Wh par token}=\dfrac{w}{\sigma}", font_size=56
        ).to_edge(UP)
        self.play(Write(title))
        if not p["real"]:
            warn = Text("VALEURS D'EXEMPLE (npz absent)", font_size=FS, color=RED)
            warn.to_edge(DOWN)
            self.add(warn)

        idx = [i for i, n in enumerate(names) if "token" in n.lower()][:3]
        if not idx:
            idx = list(range(min(2, len(names))))

        rows = VGroup()
        for i in idx:
            wh_tok = w[i] / sigma[i]
            line1 = Text(names[i], font_size=FS, color=YELLOW)
            line2 = MathTex(
                rf"\frac{{{w[i]:.4f}}}{{{sigma[i]:.1f}}} = {wh_tok:.6f}\ \text{{Wh/token}}",
                font_size=44,
            )
            line3 = MathTex(
                rf"+100\ \text{{tokens}} \Rightarrow +{100 * wh_tok:.4f}\ \text{{Wh}}",
                font_size=44,
                color=GREEN,
            )
            rows.add(VGroup(line1, line2, line3).arrange(DOWN, buff=0.2))
        rows.arrange(DOWN, buff=0.6).next_to(title, DOWN, buff=0.6)

        for r in rows:
            self.play(FadeIn(r, shift=UP * 0.3))
            self.wait(1.5)

        bias = MathTex(rf"b = {p['b']:.4f}\ \text{{Wh (base)}}", font_size=40)
        bias.next_to(rows, DOWN, buff=0.5)
        self.play(Write(bias))
        self.wait(2)