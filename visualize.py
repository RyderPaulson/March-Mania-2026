"""
Bracket visualization for March Madness picks.

Usage:
    python visualize.py                          # reads outputs/bracket_picks.csv
    from visualize import visualize_bracket      # call from Python

Generates an interactive HTML bracket at outputs/bracket.html.
"""

import sys
import pandas as pd
import plotly.graph_objects as go

# ── Coordinate system ─────────────────────────────────────────────────────────
# Left half:  W region (y 0–15, top)  and X region (y 16–31, bottom)
# Right half: Y region (y 0–15, top)  and Z region (y 16–31, bottom), mirrored
#
# x increases from the outer edges toward the center on both sides.
# Champion sits at the center (x = X_CHAMP).

X_LEFT  = {1: 0, 2: 2, 3: 4, 4: 6, 5: 8}    # round → x  (W, X regions)
X_RIGHT = {1: 20, 2: 18, 3: 16, 4: 14, 5: 12} # round → x  (Y, Z regions, mirrored)
X_CHAMP = 10

# R1 games within a region, in visual top-to-bottom order by seed matchup.
# NCAA bracket layout: 1v16, 8v9, 5v12, 4v13, 6v11, 3v14, 7v10, 2v15
_R1_VISUAL_ORDER = [1, 8, 5, 4, 6, 3, 7, 2]

# region → (side, y_offset)
# W = East, X = South, Y = Midwest, Z = West
_REGIONS = {
    "W": ("left",  0),
    "X": ("left",  16),
    "Y": ("right", 0),
    "Z": ("right", 16),
}

_REGION_NAMES = {
    "W": "East", "X": "South", "Y": "Midwest", "Z": "West",
}

# winner_slot → (input_slot_a, input_slot_b)
# Derived from MNCAATourneySlots.csv (2026):
#   R2: 1v8, 2v7, 3v6, 4v5
#   R3: (1/8 pod vs 4/5 pod), (2/7 pod vs 3/6 pod)
_STRUCTURE = {
    "R2W1": ("R1W1","R1W8"), "R2W2": ("R1W2","R1W7"),
    "R2W3": ("R1W3","R1W6"), "R2W4": ("R1W4","R1W5"),
    "R2X1": ("R1X1","R1X8"), "R2X2": ("R1X2","R1X7"),
    "R2X3": ("R1X3","R1X6"), "R2X4": ("R1X4","R1X5"),
    "R2Y1": ("R1Y1","R1Y8"), "R2Y2": ("R1Y2","R1Y7"),
    "R2Y3": ("R1Y3","R1Y6"), "R2Y4": ("R1Y4","R1Y5"),
    "R2Z1": ("R1Z1","R1Z8"), "R2Z2": ("R1Z2","R1Z7"),
    "R2Z3": ("R1Z3","R1Z6"), "R2Z4": ("R1Z4","R1Z5"),
    "R3W1": ("R2W1","R2W4"), "R3W2": ("R2W2","R2W3"),
    "R3X1": ("R2X1","R2X4"), "R3X2": ("R2X2","R2X3"),
    "R3Y1": ("R2Y1","R2Y4"), "R3Y2": ("R2Y2","R2Y3"),
    "R3Z1": ("R2Z1","R2Z4"), "R3Z2": ("R2Z2","R2Z3"),
    "R4W1": ("R3W1","R3W2"),
    "R4X1": ("R3X1","R3X2"),
    "R4Y1": ("R3Y1","R3Y2"),
    "R4Z1": ("R3Z1","R3Z2"),
    "R5WX": ("R4W1","R4X1"),
    "R5YZ": ("R4Y1","R4Z1"),
    "R6CH": ("R5WX","R5YZ"),
}

_ROUND_LABELS = {
    "R1": "Round of 64", "R2": "Round of 32",
    "R3": "Sweet 16",    "R4": "Elite 8",
    "R5": "Final Four",  "R6": "Champion",
}

_REGION_COLORS = {
    "W": "#1f77b4",  # blue
    "X": "#ff7f0e",  # orange
    "Y": "#2ca02c",  # green
    "Z": "#d62728",  # red
}


# ── Helpers ───────────────────────────────────────────────────────────────────

def _slot_region(slot):
    """Return the region letter for a slot, or None for F4/Champion slots."""
    for r in ("W", "X", "Y", "Z"):
        if r in slot:
            return r
    return None


def _build_slot_coords():
    """
    Return dict: slot_name → (x, y).

    R1 games are placed in visual top-to-bottom seed order (1,8,5,4,6,3,7,2).
    R2–R6 y positions are computed as midpoints of their two input slots,
    matching the actual bracket connectivity in _STRUCTURE.
    """
    coords = {}

    # Place R1 games for each region
    for region, (side, y_off) in _REGIONS.items():
        x_map = X_LEFT if side == "left" else X_RIGHT
        for vis_idx, game_num in enumerate(_R1_VISUAL_ORDER):
            y = vis_idx * 2 + 0.5 + y_off
            coords[f"R1{region}{game_num}"] = (x_map[1], y)

    # Derive R2–R6 coords as midpoints; _STRUCTURE is ordered R2→R6
    for winner, (sa, sb) in _STRUCTURE.items():
        ya = coords[sa][1]
        yb = coords[sb][1]
        y_mid = (ya + yb) / 2

        if winner == "R6CH":
            x = X_CHAMP
        else:
            round_num = int(winner[1])
            region = _slot_region(winner)
            side = _REGIONS[region][0]
            x = X_LEFT[round_num] if side == "left" else X_RIGHT[round_num]

        coords[winner] = (x, y_mid)

    return coords


def _bracket_lines(coords):
    """
    Build x/y lists for a single Plotly line trace drawing all bracket connections.
    Uses None separators to lift the pen between disconnected segments.
    """
    lx, ly = [], []

    for winner, (sa, sb) in _STRUCTURE.items():
        if not all(s in coords for s in [winner, sa, sb]):
            continue
        wx, wy = coords[winner]
        ax, ay = coords[sa]
        bx, by = coords[sb]

        if abs(ax - bx) < 0.01:
            # Inputs are in the same x column → classic bracket arm shape:
            #   horizontal stub from each input to midpoint x,
            #   vertical connector between them,
            #   horizontal line from midpoint to winner.
            mx = (ax + wx) / 2
            lx += [ax, mx, None, bx, mx, None, mx, mx, None, mx, wx, None]
            ly += [ay, ay, None, by, by, None, ay, by, None, wy, wy, None]
        else:
            # Championship game: inputs on different x sides, both at same y.
            # Draw two horizontal lines meeting at the champion's x.
            lx += [ax, wx, None, bx, wx, None]
            ly += [wy, wy, None, wy, wy, None]

    return lx, ly


# ── Main function ─────────────────────────────────────────────────────────────

def visualize_bracket(
    picks_path="outputs/bracket_picks_1kalshi.csv",
    output_path="outputs/bracket.html",
):
    """
    Read bracket picks and produce an interactive HTML bracket visualization.

    Parameters
    ----------
    picks_path  : path to bracket_picks.csv (Slot, TeamID, TeamName columns)
    output_path : where to save the HTML file

    Returns
    -------
    plotly.graph_objects.Figure
    """
    picks = pd.read_csv(picks_path)
    slot_to_team = dict(zip(picks["Slot"], picks["TeamName"]))

    coords = _build_slot_coords()
    lx, ly = _bracket_lines(coords)

    fig = go.Figure()

    # ── Bracket lines ──
    fig.add_trace(go.Scatter(
        x=lx, y=ly,
        mode="lines",
        line=dict(color="#bbbbbb", width=1.2),
        hoverinfo="skip",
        showlegend=False,
    ))

    # ── Team name labels ──
    # Group by textposition: left-side slots → "middle right",
    # right-side slots → "middle left", champion → "middle center"
    label_groups = {"middle right": [], "middle left": [], "middle center": []}

    for slot, (x, y) in coords.items():
        team = slot_to_team.get(slot)
        if not team:
            continue

        region = _slot_region(slot)
        color  = _REGION_COLORS.get(region, "#333333")

        if slot == "R6CH":
            label_groups["middle center"].append((x, y, f"<b>{team}</b>", color, 13))
        elif x <= X_CHAMP:
            label_groups["middle right"].append((x, y, team, color, 9))
        else:
            label_groups["middle left"].append((x, y, team, color, 9))

    for pos, items in label_groups.items():
        if not items:
            continue
        xs, ys, texts, colors, sizes = zip(*items)
        # Plotly requires a single font size per trace; split by size if needed
        for fsize in set(sizes):
            mask = [i for i, s in enumerate(sizes) if s == fsize]
            fig.add_trace(go.Scatter(
                x=[xs[i] for i in mask],
                y=[ys[i] for i in mask],
                mode="text",
                text=[texts[i] for i in mask],
                textposition=pos,
                textfont=dict(
                    size=fsize,
                    color=[colors[i] for i in mask],
                ),
                hoverinfo="skip",
                showlegend=False,
            ))

    # ── Round header annotations (top of figure) ──
    annotations = []
    round_x_pairs = [
        (1, X_LEFT[1], X_RIGHT[1]),
        (2, X_LEFT[2], X_RIGHT[2]),
        (3, X_LEFT[3], X_RIGHT[3]),
        (4, X_LEFT[4], X_RIGHT[4]),
        (5, X_LEFT[5], X_RIGHT[5]),
        (6, X_CHAMP,   X_CHAMP),
    ]
    for rnd, xl, xr in round_x_pairs:
        label = _ROUND_LABELS[f"R{rnd}"]
        for x in (set([xl, xr])):
            annotations.append(dict(
                x=x, y=-1.8, text=label, showarrow=False,
                font=dict(size=8, color="#666666"),
                xanchor="center",
            ))

    # ── Region label annotations (rotated, outside bracket) ──
    for region, (side, y_off) in _REGIONS.items():
        x = -1.5 if side == "left" else 21.5
        y = 7.5 + y_off
        annotations.append(dict(
            x=x, y=y,
            text=f"<b>{_REGION_NAMES[region]}</b>",
            showarrow=False,
            font=dict(size=10, color=_REGION_COLORS[region]),
            xanchor="center",
            textangle=-90,
        ))

    # ── Layout ──
    fig.update_layout(
        title=dict(
            text="2026 March Madness — Bracket Picks",
            x=0.5,
            font=dict(size=16),
        ),
        xaxis=dict(
            range=[-2.5, 22.5],
            showgrid=False, zeroline=False, showticklabels=False,
        ),
        yaxis=dict(
            range=[-3, 33],
            showgrid=False, zeroline=False, showticklabels=False,
            autorange="reversed",
        ),
        height=950,
        width=1800,
        plot_bgcolor="white",
        paper_bgcolor="#f9f9f9",
        margin=dict(l=50, r=50, t=60, b=20),
        annotations=annotations,
    )

    fig.write_html(output_path)
    print(f"[visualize_bracket] Saved to {output_path}")
    fig.show()
    return fig


if __name__ == "__main__":
    visualize_bracket()
