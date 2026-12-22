"""Measured data from a trapped-ion quantum computer (JGU Mainz, 2023).

The .dat files are as written by the experiment; their headers name every column.
All loaders return probabilities with the shape that `tomography.linear_inversion` takes.
"""

from pathlib import Path

import numpy as np

DATA = Path(__file__).parent / "data"


def load_zz_gate(path=DATA / "zz_gate_2023.dat"):
    """Two-qubit gate: 144 circuits, 250 shots each.

    One row per circuit, input state changing fastest. Columns 2, 4, 6 and 8 hold
    P(00), P(01), P(10) and P(11), each followed by its error.
    """
    table = np.loadtxt(path)[:, [2, 4, 6, 8]]
    return table.reshape(9, 16, 4).transpose(1, 0, 2)


def load_teleportation(path=DATA / "teleportation_final_2023.csv"):
    """Teleportation, final run: the 12 mean probabilities behind the thesis results.

    The raw file is lost. These values are solved from the Bloch-sphere matrix printed
    in the thesis, which is linear in them.
    """
    p0 = np.loadtxt(path, delimiter=",", usecols=(1, 2, 3))
    return np.stack([p0, 1 - p0], axis=-1)


def load_teleportation_march(path=DATA / "teleportation_2023-03-09.dat", ion=2, exchange=True):
    """Teleportation, run of 9 March 2023: 11 repetitions of 50 shots.

    Each circuit records the three ions (input, ancilla, target). The file names the two
    superposition states "R" and "+". Taken as |+i> and |+> they give an impossible
    process (an eigenvalue of -0.39), so by default they are exchanged.
    """
    dark = np.loadtxt(path)[:, 2:].reshape(-1, 12, 3, 4)[:, :, ion, 0]
    p0 = dark.mean(axis=0).reshape(4, 3)
    if exchange:
        p0 = p0[[0, 1, 3, 2]]
    return np.stack([p0, 1 - p0], axis=-1)
