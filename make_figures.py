"""Regenerate the figures of the README: python make_figures.py"""

from pathlib import Path

import matplotlib.pyplot as plt

import lab_data
import plots
from simulate import H, amplitude_damping, depolarizing, measure, zz_gate
from tomography import chi_from_kraus, linear_inversion, project_cptp

OUT = Path(__file__).parent / "figures"


def one_qubit():
    gate = amplitude_damping(H, 0.25)
    data = measure(gate, shots=1000, seed=1)
    chi = project_cptp(linear_inversion(data))
    fig = plt.figure(figsize=(15, 4.2))
    boxes = [(0.0, 0.02, 0.22, 0.84), (0.275, 0.16, 0.17, 0.66), (0.47, 0.0, 0.25, 0.9), (0.77, 0.02, 0.22, 0.84)]
    titles = ["1. Prepare four states", "2. Measure P(first outcome)", "3. Solve for $\\chi$", "4. See what the gate does"]
    before, table, bars, after = (
        fig.add_axes(box, projection=None if k == 1 else "3d") for k, box in enumerate(boxes))
    plots.bloch_sphere(before)
    plots.data_table(data, table)
    plots.chi_bars(chi, bars, colorbar=False)
    plots.bloch_sphere(after, chi)
    for (x, _, width, _), title in zip(boxes, titles):
        fig.text(x + width / 2, 0.93, title, ha="center", fontsize=13)
    fig.savefig(OUT / "one_qubit.png")


def two_qubits():
    gate = depolarizing(zz_gate(), 0.08)
    chi = project_cptp(linear_inversion(measure(gate, shots=1000, seed=2)))
    fig = plots.chi_bars_side_by_side(
        [chi_from_kraus([zz_gate()]), chi],
        ["Ideal ZZ gate", "Reconstructed, 8% depolarizing noise, 1000 shots"],
    )
    fig.savefig(OUT / "two_qubits.png")


def scaling():
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), gridspec_kw={"wspace": 0.55})
    plots.scaling(*axes)
    fig.savefig(OUT / "scaling.png")


def real_data():
    teleportation = linear_inversion(lab_data.load_teleportation())
    zz = project_cptp(linear_inversion(lab_data.load_zz_gate()))
    fig = plt.figure(figsize=(15, 4.4))
    boxes = [(0.0, 0.0, 0.3, 0.9), (0.34, 0.04, 0.24, 0.8), (0.64, 0.0, 0.3, 0.9)]
    titles = ["Teleportation: close to the identity", "Teleported states", "ZZ gate: flips the bits, loses the phase"]
    bars, sphere, two = (fig.add_axes(box, projection="3d") for box in boxes)
    plots.chi_bars(teleportation, bars, colorbar=False, zmax=1)
    plots.bloch_sphere(sphere, project_cptp(teleportation))
    plots.chi_bars(zz, two, colorbar=False, cutoff=0.03)
    for (x, _, width, _), title in zip(boxes, titles):
        fig.text(x + width / 2, 0.94, title, ha="center", fontsize=13)
    fig.savefig(OUT / "real_data.png")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for figure in (one_qubit, two_qubits, scaling, real_data):
        figure()
        plt.close("all")
        print("figures/" + figure.__name__ + ".png")
