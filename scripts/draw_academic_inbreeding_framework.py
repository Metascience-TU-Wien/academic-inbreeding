# Copyright © 2026 TU Wien
"""Render Figure 2: conceptual framework of academic inbreeding."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.path import Path as MplPath

_DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "schematic_representation"

_W, _H = 1400, 920
_DPI = 600
_FONT = "DejaVu Sans"

_TEXT, _HEADING = "#111827", "#263d5b"
_BORDER, _INNER_BORDER = "#3f4650", "#9aa8b8"
_RED, _BLUE, _GRAY = "#e41a1c", "#2586df", "#4f5d6c"

_DASH = (0, (5, 4))

Point = tuple[float, float]


@dataclass(frozen=True, slots=True)
class Node:
    """Describe a labeled box in the figure's layout coordinates."""

    x: float
    y: float
    w: float
    h: float
    title: str
    body: str = ""
    kind: str = "inner"

    @property
    def cx(self) -> float:
        """Return the horizontal center of the box."""
        return self.x + self.w / 2

    @property
    def cy(self) -> float:
        """Return the vertical center of the box."""
        return self.y + self.h / 2

    def port(self, side: str, offset: float = 0) -> Point:
        """Locate an arrow attachment point on the edge of the box.

        :param side: Edge name: ``left``, ``right``, ``top``, or ``bottom``.
        :param offset: Distance from the midpoint along the chosen edge.
        :return: Attachment coordinates.
        :raises ValueError: If the edge name is unknown.
        """
        if side == "left":
            return self.x, self.cy + offset
        if side == "right":
            return self.x + self.w, self.cy + offset
        if side == "top":
            return self.cx + offset, self.y
        if side == "bottom":
            return self.cx + offset, self.y + self.h

        raise ValueError(f"Unknown side: {side}")


NODES = {
    "inbreeding": Node(
        24,
        226,
        276,
        206,
        "Academic\ninbreeding",
        kind="main",
    ),
    "performance": Node(
        1100,
        226,
        276,
        206,
        "Research\nperformance",
        kind="main",
    ),
    "mobility": Node(
        360,
        284,
        320,
        90,
        "Mobility",
        "Domestic and international",
    ),
    "coaffiliations": Node(
        360,
        145,
        320,
        90,
        "Co-affiliations",
        "Publication share",
    ),
    "collaboration": Node(
        360,
        423,
        320,
        90,
        "Collaboration",
        "Coauthorship indicators",
    ),
    "title": Node(
        792,
        423,
        210,
        90,
        "Academic\ntitle",
    ),
    "controls": Node(
        496,
        566,
        408,
        169,
        "Control variables",
        "Academic age\n" "Research field (ASJC)\n" "First publication year",
        "controls",
    ),
    "unobserved": Node(
        338,
        768,
        724,
        94,
        "Unobserved characteristics",
        "(e.g., ability, motivation, resources, " "network opportunities)",
        "unobserved",
    ),
}


def draw_arrow(
    ax: Axes,
    points: tuple[Point, ...],
    color: str,
    *,
    lw: float = 1.85,
    dashed: bool = False,
    curved: bool = False,
    bidirectional: bool = False,
    zorder: float = 3,
    head: float = 13,
) -> None:
    """Draw an arrow along straight segments or a cubic Bézier curve.

    :param ax: Axes on which to draw.
    :param points: Route vertices or cubic Bézier control points.
    :param color: Arrow color.
    :param lw: Stroke width.
    :param dashed: Whether to dash the stroke.
    :param curved: Whether to interpret the route as a cubic Bézier curve.
    :param bidirectional: Whether to draw an arrowhead at both ends.
    :param zorder: Artist stacking order.
    :param head: Arrowhead scale.
    :raises ValueError: If a curved route does not have four points.
    """

    if curved and len(points) != 4:
        raise ValueError("A cubic Bezier curve requires exactly four points.")

    codes = (
        [MplPath.MOVETO, *([MplPath.CURVE4] * 3)]
        if curved
        else [
            MplPath.MOVETO,
            *([MplPath.LINETO] * (len(points) - 1)),
        ]
    )

    arrowstyle = "<|-|>" if bidirectional else "-|>"

    ax.add_patch(
        FancyArrowPatch(
            path=MplPath(points, codes),
            arrowstyle=arrowstyle,
            mutation_scale=head,
            linewidth=lw,
            color=color,
            linestyle=_DASH if dashed else "solid",
            capstyle="butt",
            joinstyle="miter",
            zorder=zorder,
        )
    )


def draw_node(ax: Axes, node: Node) -> None:
    """Draw one styled node and its labels.

    :param ax: Axes on which to draw.
    :param node: Box geometry, text, and visual role.
    """
    is_main = node.kind == "main"
    is_controls = node.kind == "controls"
    is_unobserved = node.kind == "unobserved"

    edge = _GRAY if is_unobserved else _BORDER if is_main or is_controls else _INNER_BORDER

    ax.add_patch(
        FancyBboxPatch(
            (node.x, node.y),
            node.w,
            node.h,
            boxstyle="round,pad=0,rounding_size=9",
            linewidth=1.5 if is_main or is_controls else 1.2,
            linestyle=_DASH if is_unobserved else "solid",
            edgecolor=edge,
            facecolor="white",
            zorder=2,
        )
    )

    title_size = 21 if is_main or is_controls else 18 if node.title == "Academic\ntitle" else 19

    body_size = 13.2 if is_main or is_unobserved else 15 if is_controls else 14.5

    if not node.body:
        title_y = node.cy
    elif is_main:
        title_y = node.y + 69
    elif is_controls:
        title_y = node.y + 31
    else:
        title_y = node.y + 27

    ax.text(
        node.cx,
        title_y,
        node.title,
        fontfamily=_FONT,
        fontsize=title_size,
        fontweight="bold",
        color=_HEADING,
        ha="center",
        va="center",
        linespacing=1.08,
        zorder=5,
    )

    if node.body:
        if is_controls:
            for i, line in enumerate(node.body.splitlines()):
                ax.text(
                    node.x + 54,
                    node.y + 76 + i * 31,
                    "•",
                    fontsize=16,
                    color=_TEXT,
                    va="center",
                    fontfamily=_FONT,
                    zorder=5,
                )

                ax.text(
                    node.x + 82,
                    node.y + 76 + i * 31,
                    line,
                    fontsize=body_size,
                    color=_TEXT,
                    va="center",
                    fontfamily=_FONT,
                    zorder=5,
                )
        else:
            body_y = node.y + (148 if is_main else 64)

            ax.text(
                node.cx,
                body_y,
                node.body,
                fontsize=body_size,
                fontfamily=_FONT,
                color=_TEXT,
                ha="center",
                va="center",
                linespacing=1.3,
                zorder=5,
            )


def draw_links(ax: Axes) -> None:
    """Draw all links in their intended stacking order.

    :param ax: Axes on which to draw.
    """
    a = NODES["inbreeding"]
    r = NODES["performance"]

    m = NODES["mobility"]
    c = NODES["coaffiliations"]
    k = NODES["collaboration"]
    t = NODES["title"]

    ctrl = NODES["controls"]
    u = NODES["unobserved"]

    # ---------------------------------------------------------
    # Equidistant entry points at the lower edge of
    # Research performance.
    #
    # Left to right:
    # Academic title
    # Collaboration
    # Control variables
    # Unobserved characteristics
    # ---------------------------------------------------------

    title_offset = -96
    collaboration_offset = -32
    controls_offset = 32
    unobserved_offset = 96

    # ---------------------------------------------------------
    # Central association of interest
    # Academic inbreeding -> Research performance
    # ---------------------------------------------------------

    draw_arrow(
        ax,
        (
            a.port("top"),
            (a.cx, 65),
            (r.cx, 65),
            r.port("top"),
        ),
        _RED,
    )

    # ---------------------------------------------------------
    # Primary hypothesized pathways
    # ---------------------------------------------------------

    for route in (
        # Academic inbreeding -> Mobility
        (a.port("right"), m.port("left")),
        # Mobility -> Co-affiliations
        (m.port("top"), c.port("bottom")),
        # Mobility -> Collaboration
        (m.port("bottom"), k.port("top")),
    ):
        draw_arrow(ax, route, _BLUE)

    # ---------------------------------------------------------
    # Reciprocal relationships
    # ---------------------------------------------------------

    # Co-affiliations <-> Academic title
    #
    # Orthogonal bidirectional connection.

    draw_arrow(
        ax,
        (
            c.port("right"),
            (t.cx, c.cy),
            t.port("top"),
        ),
        _BLUE,
        bidirectional=True,
    )

    # Collaboration <-> Academic title
    #
    # Straight horizontal bidirectional connection.

    draw_arrow(
        ax,
        (
            k.port("right"),
            t.port("left"),
        ),
        _BLUE,
        bidirectional=True,
    )

    # ---------------------------------------------------------
    # Independent potential pathways to research performance
    # ---------------------------------------------------------

    # Co-affiliations -> Research performance
    #
    # Orthogonal connection from the upper center.

    upper_y = c.y - 40
    upper_target_offset = -65
    upper_target_x = r.cx + upper_target_offset

    draw_arrow(
        ax,
        (
            c.port("top"),
            (c.cx, upper_y),
            (upper_target_x, upper_y),
            r.port("top", upper_target_offset),
        ),
        _BLUE,
    )

    # Collaboration -> Research performance
    #
    # Orthogonal connection from the lower center.

    lower_y = k.y + k.h + 40
    lower_target_x = r.cx + collaboration_offset

    draw_arrow(
        ax,
        (
            k.port("bottom"),
            (k.cx, lower_y),
            (lower_target_x, lower_y),
            r.port("bottom", collaboration_offset),
        ),
        _BLUE,
    )

    # Academic title -> Research performance
    #
    # Orthogonal connection from the right center.

    title_target_x = r.cx + title_offset

    draw_arrow(
        ax,
        (
            t.port("right"),
            (title_target_x, t.cy),
            r.port("bottom", title_offset),
        ),
        _BLUE,
    )

    # ---------------------------------------------------------
    # Mobility -> Research performance
    #
    # Draw a white underlay at the crossing to interrupt
    # the vertical Co-affiliations <-> Academic title line.
    #
    # The horizontal Mobility pathway remains continuous.
    # ---------------------------------------------------------

    crossing_x = t.cx
    crossing_y = m.cy

    crossing_half_width = 12

    ax.plot(
        (
            crossing_x - crossing_half_width,
            crossing_x + crossing_half_width,
        ),
        (
            crossing_y,
            crossing_y,
        ),
        color="white",
        linewidth=9,
        solid_capstyle="butt",
        zorder=3.5,
    )

    draw_arrow(
        ax,
        (
            m.port("right"),
            r.port("left"),
        ),
        _BLUE,
        zorder=4,
    )

    # ---------------------------------------------------------
    # Statistical adjustment
    # ---------------------------------------------------------

    controls_target_x = r.cx + controls_offset

    draw_arrow(
        ax,
        (
            ctrl.port("right"),
            (controls_target_x, ctrl.cy),
            r.port("bottom", controls_offset),
        ),
        _GRAY,
        lw=1.5,
    )

    # ---------------------------------------------------------
    # Potential unobserved confounding
    # ---------------------------------------------------------

    # Unobserved characteristics -> Academic inbreeding

    draw_arrow(
        ax,
        (
            u.port("left"),
            (99, u.cy - 30),
            (82, 550),
            a.port("bottom", -74),
        ),
        _GRAY,
        lw=1.45,
        dashed=True,
        curved=True,
        zorder=1,
    )

    # Unobserved characteristics -> Research performance

    unobserved_target_x = r.cx + unobserved_offset

    draw_arrow(
        ax,
        (
            u.port("right"),
            (1301, u.cy - 30),
            (unobserved_target_x, 550),
            r.port("bottom", unobserved_offset),
        ),
        _GRAY,
        lw=1.45,
        dashed=True,
        curved=True,
        zorder=1,
    )


def draw_legend(ax: Axes) -> None:
    """Draw the arrow samples and their labels.

    :param ax: Axes on which to draw.
    """
    items = (
        ("Association of interest", _RED, False, 24),
        ("Potential pathway", _BLUE, False, 366),
        ("Statistical adjustment", _GRAY, False, 674),
        ("Unobserved confounding", _GRAY, True, 1003),
    )

    for label, color, dashed, x in items:
        draw_arrow(
            ax,
            ((x, 891), (x + 48, 891)),
            color,
            lw=1.6,
            dashed=dashed,
            head=10,
        )

        ax.text(
            x + 60,
            891,
            label,
            fontsize=12.1,
            fontfamily=_FONT,
            color=_HEADING,
            va="center",
            ha="left",
        )


def render_framework(output_path: Path) -> None:
    """Render the framework to a PNG.

    :param output_path: Destination for the image.
    """
    fig = Figure(
        figsize=(_W / 100, _H / 100),
        facecolor="white",
    )

    FigureCanvasAgg(fig)

    ax = fig.add_axes((0, 0, 1, 1))

    ax.set(
        xlim=(0, _W),
        ylim=(_H, 0),
        aspect="equal",
    )

    ax.axis("off")

    draw_links(ax)

    for node in NODES.values():
        draw_node(ax, node)

    draw_legend(ax)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fig.savefig(
        output_path,
        dpi=_DPI,
        facecolor="white",
    )


def main() -> None:
    """Parse command-line options and write the requested PNG."""
    parser = argparse.ArgumentParser(
        description=__doc__,
    )

    parser.add_argument(
        "--preview",
        action="store_true",
        help="Write a separate preview.",
    )

    parser.add_argument(
        "--output",
        type=Path,
        help="Override the output path.",
    )

    args = parser.parse_args()

    suffix = "_preview" if args.preview else ""

    output = args.output or _DATA_DIR / f"academic_inbreeding_framework{suffix}.png"

    render_framework(output)

    print(output)


if __name__ == "__main__":
    main()
