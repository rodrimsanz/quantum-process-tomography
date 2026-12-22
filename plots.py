"""Figures: process matrices, Bloch spheres, measured data and scaling."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize, to_rgb
from matplotlib.patches import FancyBboxPatch, Rectangle

from tomography import (
    BASIS_LABELS, INPUT_LABELS, INPUTS, PAULIS, apply_process, n_qubits, pauli_labels,
)

INK, GREY = "#1c1c1c", "#6b6b6b"
CORAL, SLATE, MUSTARD, TEAL = "#f06b54", "#6f7fbd", "#e9b85c", "#4f9aa6"
MINT, ROSE, SKY = "#dcebdf", "#ecd8d6", "#dfe4f2"

# phases wrap around, so the colormap is cyclic: -pi and pi have the same colour
PHASE = LinearSegmentedColormap.from_list("phase", [TEAL, SLATE, CORAL, MUSTARD, TEAL])
PHASE_NORM = Normalize(-np.pi, np.pi)
INPUT_COLORS = dict(zip(INPUT_LABELS, [CORAL, SLATE, TEAL, MUSTARD]))

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
    "font.size": 10, "axes.titlesize": 11, "axes.titlelocation": "left",
    "axes.edgecolor": INK, "axes.linewidth": 1.1, "axes.labelcolor": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "xtick.color": INK, "ytick.color": INK, "text.color": INK, "legend.frameon": False,
})


def phase_colorbar(fig, ax, **kwargs):
    bar = fig.colorbar(ScalarMappable(PHASE_NORM, PHASE), ax=ax, **kwargs)
    bar.set_ticks([-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi], labels=["$-\\pi$", "$-\\pi/2$", "0", "$\\pi/2$", "$\\pi$"])
    bar.set_label("phase")
    bar.outline.set_linewidth(0.8)
    return bar


def _bar_faces(color):
    """Colours of the six faces of a bar: light top, darker sides."""
    rgb = np.array(to_rgb(color))
    top, front, side = rgb, 0.86 * rgb, 0.7 * rgb
    return [side, top, front, front, side, side]


def chi_bars(chi, ax=None, title=None, cutoff=0.01, zmax=None, colorbar=True):
    """Process matrix as 3D bars: height is the modulus, colour is the phase.

    Entries with modulus below `cutoff` are left out.
    """
    if ax is None:
        ax = plt.figure(figsize=(6, 4.8)).add_subplot(projection="3d")
    size = len(chi)
    labels = pauli_labels(n_qubits(size))
    ax.computed_zorder = False
    row, col = np.nonzero(np.abs(chi) > cutoff)
    for k in range(size + 1):
        ax.plot([k, k], [0, size], [0, 0], color="#cfcdc6", lw=0.5, zorder=0)
        ax.plot([0, size], [k, k], [0, 0], color="#cfcdc6", lw=0.5, zorder=0)
    # far bars first, so that near ones cover them
    depth = np.cos(np.radians(55)) * col + np.sin(np.radians(55)) * row
    for z, i in enumerate(np.argsort(depth, kind="stable")):
        value = chi[row[i], col[i]]
        ax.bar3d(col[i] + 0.12, row[i] + 0.12, 0, 0.76, 0.76, abs(value), shade=False,
                 color=_bar_faces(PHASE(PHASE_NORM(np.angle(value)))[:3]), edgecolor=INK, linewidth=0.5, zorder=z + 1)
    step = 1 if size <= 4 else 5  # with two qubits, label II, XX, YY, ZZ
    ticks = np.arange(0, size, step)
    ax.set_xticks(ticks + 0.5, [labels[t] for t in ticks])
    ax.set_yticks(ticks + 0.5, [labels[t] for t in ticks])
    ax.set(xlim=(0, size), ylim=(size, 0), zlim=(0, zmax or max(0.5, np.abs(chi).max())))
    ax.set_xlabel("column $b$"), ax.set_ylabel("row $a$"), ax.set_zlabel("modulus $|\\chi_{ab}|$")
    ax.view_init(28, -55)
    ax.grid(False)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_visible(False)
    if title:
        ax.set_title(title)
    if colorbar:
        phase_colorbar(ax.figure, ax, shrink=0.55, pad=0.12)
    return ax


def chi_bars_side_by_side(chis, titles, **kwargs):
    """Several process matrices as 3D bars, with one colour bar."""
    fig = plt.figure(figsize=(6 * len(chis), 4.6))
    axes = [fig.add_subplot(1, len(chis), k + 1, projection="3d") for k in range(len(chis))]
    for ax, chi, title in zip(axes, chis, titles):
        chi_bars(chi, ax, title=title, colorbar=False, **kwargs)
    phase_colorbar(fig, axes, shrink=0.6, pad=0.06)
    return fig


def chi_squares(chi, ax=None, title=None, colorbar=True, reference=0.5):
    """Process matrix seen from above: area is the modulus, colour is the phase."""
    if ax is None:
        ax = plt.figure(figsize=(5.4, 4.6)).add_subplot()
    size = len(chi)
    labels = pauli_labels(n_qubits(size))
    for (a, b), value in np.ndenumerate(chi):
        side = min(1, np.sqrt(abs(value) / reference)) * 0.95
        if side > 0.03:
            ax.add_patch(Rectangle((b - side / 2, a - side / 2), side, side, lw=0.5,
                                   fc=PHASE(PHASE_NORM(np.angle(value))), ec=INK))
    ax.set(xlim=(-0.6, size - 0.4), ylim=(size - 0.4, -0.6), aspect="equal", xlabel="column $b$", ylabel="row $a$")
    ax.set_xticks(range(size), labels, rotation=0 if size <= 4 else 90)
    ax.set_yticks(range(size), labels)
    ax.tick_params(length=0, labelsize=9 if size <= 16 else 5)
    ax.spines[:].set_visible(True)
    if title:
        ax.set_title(title)
    if colorbar:
        phase_colorbar(ax.figure, ax, shrink=0.8)
    return ax


def data_table(p, ax=None, title=None):
    """One-qubit data: probability of the first outcome in each of the 12 circuits."""
    if ax is None:
        ax = plt.figure(figsize=(3.6, 3.6)).add_subplot()
    cmap = LinearSegmentedColormap.from_list("p", ["#ffffff", MINT, TEAL])
    ax.imshow(p[..., 0], cmap=cmap, vmin=0, vmax=1)
    for (k, l), value in np.ndenumerate(p[..., 0]):
        ax.text(l, k, f"{value:.2f}", ha="center", va="center")
    ax.set_xticks(range(3), BASIS_LABELS), ax.set_yticks(range(4), [f"$|{{{s}}}\\rangle$" for s in INPUT_LABELS])
    ax.set(xlabel="measured in basis", ylabel="prepared state")
    ax.tick_params(length=0)
    ax.spines[:].set_visible(True)
    if title:
        ax.set_title(title)
    return ax


def bloch_vector(rho):
    return np.real([np.trace(rho @ s) for s in PAULIS[1:]])


def bloch_sphere(ax, chi=None, title=None):
    """Input states on the Bloch sphere or, given chi, where the process sends them."""
    ax.computed_zorder = False
    theta, phi = np.meshgrid(np.linspace(0, np.pi, 19), np.linspace(0, 2 * np.pi, 37))
    sphere = np.stack([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)])
    ax.plot_wireframe(*sphere, color="#cfcdc6", lw=0.4, rstride=3, cstride=3, zorder=1)
    if chi is not None:
        # the process is an affine map of the Bloch ball: r -> M r + t
        t = bloch_vector(apply_process(chi, np.eye(2) / 2))
        m = np.array([bloch_vector(apply_process(chi, (np.eye(2) + s) / 2)) - t for s in PAULIS[1:]]).T
        image = np.einsum("ij,jkl->ikl", m, sphere) + t[:, None, None]
        ax.plot_surface(*image, color=SKY, alpha=0.55, lw=0, shade=False, zorder=2)
        ax.plot_wireframe(*image, color=SLATE, lw=0.5, rstride=3, cstride=3, alpha=0.8, zorder=3)
    for label, ket in zip(INPUT_LABELS, INPUTS):
        rho = np.outer(ket, ket.conj())
        r = bloch_vector(rho if chi is None else apply_process(chi, rho))
        ax.plot(*zip((0, 0, 0), r), color=INPUT_COLORS[label], lw=2.2, zorder=10)
        ax.scatter(*r, color=INPUT_COLORS[label], edgecolor=INK, s=42, depthshade=False, zorder=11)
        ax.text(*(r + 0.24 * r / max(np.linalg.norm(r), 0.2)), f"$|{{{label}}}\\rangle$", ha="center", va="center", zorder=12)
    ax.set(xlim=(-0.9, 0.9), ylim=(-0.9, 0.9), zlim=(-0.9, 0.9))
    ax.set_box_aspect((1, 1, 1), zoom=1.12), ax.set_axis_off(), ax.view_init(18, 32)
    if title:
        ax.set_title(title, loc="center", pad=12)
    return ax


def circuits_diagram(ax, n=1):
    """The set of circuits: prepare, apply the unknown gate, measure."""
    ax.set(xlim=(0, 10), ylim=(0, 4), aspect="equal"), ax.set_axis_off()
    ys = np.linspace(2.9, 1.1, n) if n > 1 else [2.0]
    for y in ys:
        ax.plot([0.4, 9.6], [y, y], color=INK, lw=1.4, zorder=0)
        for x, color, label in ((0.5, MINT, "prepare"), (7.1, ROSE, "measure")):
            ax.add_patch(FancyBboxPatch((x, y - 0.42), 2.4, 0.84, boxstyle="round,pad=0,rounding_size=0.15", fc=color, ec=INK, lw=1.4))
            ax.text(x + 1.2, y, label, ha="center", va="center")
    low, high = min(ys) - 0.6, max(ys) + 0.6
    ax.add_patch(FancyBboxPatch((4, low), 2, high - low, boxstyle="round,pad=0,rounding_size=0.2", fc=CORAL, ec=INK, lw=1.6))
    ax.text(5, np.mean(ys), "gate\n$\\mathcal{E}$", ha="center", va="center", fontsize=12)
    ax.text(1.7, low - 0.15, "0, 1, +i, +", ha="center", va="top", color=GREY)
    ax.text(8.3, low - 0.15, "Z, X, Y", ha="center", va="top", color=GREY)
    return ax


def scaling(ax_counts, ax_time, n_max=6, shot_ms=1.0, shots=1000):
    """Size of the experiment against the number of qubits."""
    n = np.arange(1, n_max + 1)
    for base, label, color, marker in ((24, "$24^n$ probabilities", TEAL, "s"), (16, "$16^n$ entries of $\\chi$", SLATE, "^"), (12, "$12^n$ circuits", CORAL, "o")):
        ax_counts.semilogy(n, float(base) ** n, color=color, marker=marker, mec=INK, lw=2)
        ax_counts.text(n_max + 0.18, float(base) ** n_max * {24: 1.5, 16: 1, 12: 0.55}[base], label, va="center")
    ax_counts.set(xlabel="qubits $n$", xticks=n, xlim=(0.7, n_max + 0.2), title="How much there is to measure and solve")
    ax_counts.set_ylabel("count")

    seconds = 12.0**n * shots * shot_ms / 1000
    ax_time.semilogy(n, seconds, color=CORAL, marker="o", mec=INK, lw=2)
    for s, name in ((60, "1 minute"), (3600, "1 hour"), (86400, "1 day"), (86400 * 30, "1 month")):
        ax_time.axhline(s, color="#cfcdc6", lw=1, zorder=0)
        ax_time.text(0.75, s * 1.15, name, color=GREY, va="bottom", fontsize=9)
    ax_time.set(xlabel="qubits $n$", xticks=n, xlim=(0.7, n_max + 0.3), ylim=(5, 1e7), ylabel="time on the device (s)",
                title=f"Time to measure: {shots} shots of {shot_ms:g} ms")
