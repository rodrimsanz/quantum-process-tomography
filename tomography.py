"""Quantum process tomography for any number of qubits.

A gate acts on a state as

    E(rho) = sum_ab chi[a, b] P_a rho P_b^dagger,

where P_a runs over the Pauli strings (II, IX, IY, ...). The process matrix chi
describes the gate completely. To measure it, prepare known states, apply the gate,
measure in known bases, and solve a linear system for chi:

    P[k, l, o] = sum_ab A[(k, l, o), (a, b)] chi[a, b]
    A[(k, l, o), (a, b)] = <m_lo| P_a |phi_k>  <m_lo| P_b |phi_k>^*

k: input state, l: measurement basis, o: outcome.
"""

from itertools import product

import numpy as np

PAULIS = np.array(
    [[[1, 0], [0, 1]], [[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]],
    dtype=complex,
)

_s = 1 / np.sqrt(2)
INPUT_LABELS = ["0", "1", "+i", "+"]
INPUTS = np.array([[1, 0], [0, 1], [_s, 1j * _s], [_s, _s]], dtype=complex)

BASIS_LABELS = ["Z", "X", "Y"]
# MEASUREMENTS[l, o] is the ket of outcome o in basis l
MEASUREMENTS = np.array(
    [[[1, 0], [0, 1]], [[_s, _s], [_s, -_s]], [[_s, 1j * _s], [_s, -1j * _s]]],
    dtype=complex,
)


def pauli_labels(n):
    """['II', 'IX', ...], in the order used for the rows and columns of chi."""
    return ["".join(p) for p in product("IXYZ", repeat=n)]


def kron_all(factors):
    out = np.ones((1,) * np.ndim(factors[0]), dtype=complex)
    for f in factors:
        out = np.kron(out, f)
    return out


def pauli_strings(n):
    """All 4^n Pauli strings, shape (4^n, 2^n, 2^n)."""
    return np.array([kron_all(p) for p in product(PAULIS, repeat=n)])


def input_states(n):
    """The 4^n product input kets, one per row."""
    return np.array([kron_all(p) for p in product(INPUTS, repeat=n)])


def measurement_states(n):
    """Kets of every basis and outcome, shape (3^n, 2^n, 2^n)."""
    return np.array(
        [[kron_all(ket) for ket in product(*basis)] for basis in product(MEASUREMENTS, repeat=n)]
    )


# --------------------------------------------------------------------------- inversion


def design_matrix(n):
    """The matrix A written out in full, shape (24^n, 16^n).

    Useful to see what is being inverted. It needs 0.9 GB for 3 qubits and 350 GB
    for 4, so `linear_inversion` never builds it.
    """
    c = np.einsum(
        "lom,amn,kn->kloa",
        measurement_states(n).conj(), pauli_strings(n), input_states(n), optimize=True,
    ).reshape(24**n, 4**n)
    return np.einsum("na,nb->nab", c, c.conj()).reshape(24**n, 16**n)


def linear_inversion(probabilities):
    """Process matrix from measured probabilities, shape (4^n, 3^n, 2^n).

    States and measurements are products, so A is one 24 x 16 matrix per qubit and its
    pseudoinverse is the product of the one-qubit pseudoinverses. Applying them one
    qubit at a time gives the same answer as inverting the full matrix.
    """
    probabilities = np.asarray(probabilities)
    n = n_qubits(probabilities.shape[0])
    if probabilities.shape != (4**n, 3**n, 2**n):
        raise ValueError(f"expected shape {(4**n, 3**n, 2**n)}, got {probabilities.shape}")
    inverse = np.linalg.pinv(design_matrix(1))

    # one axis of length 24 = 4 inputs x 3 bases x 2 outcomes for each qubit
    t = probabilities.reshape((4,) * n + (3,) * n + (2,) * n)
    t = t.transpose([axis for q in range(n) for axis in (q, n + q, 2 * n + q)])
    t = t.reshape((24,) * n).astype(complex)
    for _ in range(n):
        t = np.tensordot(t, inverse, axes=(0, 1))  # consumes the first axis, appends the new one

    # (a1 b1)(a2 b2)... -> rows a1 a2 ..., columns b1 b2 ...
    t = t.reshape((4, 4) * n)
    t = t.transpose([2 * q for q in range(n)] + [2 * q + 1 for q in range(n)])
    return t.reshape(4**n, 4**n)


# ------------------------------------------------------------------------ physical chi


def _pauli_vectors(n):
    """Matrix whose columns are the flattened Pauli strings."""
    return pauli_strings(n).reshape(4**n, 4**n).T


def _trace_output(choi, d):
    """Partial trace over the output: the identity for a trace-preserving process."""
    return np.einsum("oioj->ij", choi.reshape(d, d, d, d))


def project_cptp(chi, tol=1e-9, max_iter=5000):
    """Closest physical process matrix: positive and trace preserving.

    With finite statistics, linear inversion can return negative eigenvalues. This
    alternates projections onto both conditions (Dykstra's algorithm).
    """
    n = n_qubits(len(chi))
    d = 2**n
    basis = _pauli_vectors(n)
    x = basis @ ((chi + chi.conj().T) / 2) @ basis.conj().T
    correction = np.zeros_like(x)
    for _ in range(max_iter):
        w, v = np.linalg.eigh(x + correction)
        y = (v * w.clip(0)) @ v.conj().T
        correction = x + correction - y
        excess = np.eye(d) - _trace_output(y, d)
        x = y + np.kron(np.eye(d), excess) / d
        if np.linalg.norm(excess) < tol:
            break
    # remove the last rounding error in the trace condition, keeping y positive
    w, v = np.linalg.eigh(_trace_output(y, d))
    fix = np.kron(np.eye(d), (v / np.sqrt(w)) @ v.conj().T)
    y = fix @ y @ fix
    return basis.conj().T @ y @ basis / d**2


# ---------------------------------------------------------------------- reading chi


def chi_from_kraus(kraus):
    """Exact process matrix of a known process, given as a list of Kraus operators."""
    kraus = np.atleast_3d(np.asarray(kraus, dtype=complex))
    d = kraus.shape[-1]
    c = np.einsum("amn,kmn->ka", pauli_strings(n_qubits(d**2)).conj(), kraus, optimize=True) / d
    return np.einsum("ka,kb->ab", c, c.conj())


def process_fidelity(chi, unitary):
    """Overlap of the measured process with the ideal gate: 1 when they are equal."""
    ideal = chi_from_kraus([unitary])
    return float(np.real(np.trace(ideal @ chi)))


def closest_unitary(chi):
    """The gate that dominates the process, and the noise rate.

    chi is a mixture of operators weighted by its eigenvalues, which add up to 1. The
    largest one belongs to the coherent part, the rest is noise. Returns that operator
    made exactly unitary (up to a global phase) and noise = 1 - largest eigenvalue.
    """
    w, v = np.linalg.eigh(chi)
    n = n_qubits(len(chi))
    operator = np.einsum("a,amn->mn", v[:, -1], pauli_strings(n))
    left, _, right = np.linalg.svd(operator)
    return left @ right, float(1 - w[-1])


def apply_process(chi, rho):
    """E(rho) for a density matrix rho."""
    p = pauli_strings(n_qubits(len(chi)))
    return np.einsum("ab,amn,nr,bsr->ms", chi, p, rho, p.conj(), optimize=True)


def n_qubits(four_to_n):
    n = round(np.log2(four_to_n) / 2)
    if n < 1 or 4**n != four_to_n:
        raise ValueError(f"{four_to_n} is not a power of 4")
    return n
