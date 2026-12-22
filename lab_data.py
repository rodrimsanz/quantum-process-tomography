"""Read and write the text files that the first version of this code worked with.

Input states go in the order 0, 1, +i, + and bases in the order Z, X, Y.

One qubit:  one row per repetition of the experiment. Each of the 12 circuits (basis
            changes fastest) takes 4 columns, and the third one holds P(0).
Two qubits: one row per circuit, 144 in total (input state changes fastest). Columns
            3, 5, 7 and 9 hold P(00), P(01), P(10) and P(11).

The other columns are ignored on reading and written as zeros.
"""

import numpy as np


def load_one_qubit(path):
    data = np.loadtxt(path, ndmin=2)
    p0 = data[:, 2::4].mean(axis=0).reshape(4, 3)
    return np.stack([p0, 1 - p0], axis=-1)


def load_two_qubits(path):
    data = np.loadtxt(path)[:, [2, 4, 6, 8]]
    return data.reshape(9, 16, 4).transpose(1, 0, 2)


def save_one_qubit(path, repetitions):
    """`repetitions`: a list of arrays of shape (4, 3, 2)."""
    data = np.zeros((len(repetitions), 48))
    data[:, 2::4] = [r[..., 0].ravel() for r in repetitions]
    np.savetxt(path, data, fmt="%.6g")


def save_two_qubits(path, p):
    data = np.zeros((144, 10))
    data[:, [2, 4, 6, 8]] = p.transpose(1, 0, 2).reshape(144, 4)
    np.savetxt(path, data, fmt="%.6g")
