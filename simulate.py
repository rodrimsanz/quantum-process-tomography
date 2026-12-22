"""Simulated experiments: gates, noise, and finite measurement statistics."""

import numpy as np

from tomography import PAULIS, input_states, kron_all, measurement_states, pauli_strings

I, X, Y, Z = PAULIS
H = (X + Z) / np.sqrt(2)
S = np.diag([1, 1j])
CNOT = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)

TOFFOLI = np.eye(8, dtype=complex)[[0, 1, 2, 3, 4, 5, 7, 6]]


def zz_gate(theta=np.pi / 2, n=2):
    """exp(-i theta/2 Z...Z). With two qubits and theta = pi/2 it is fully entangling."""
    z = np.diag(kron_all([Z] * n))
    return np.diag(np.exp(-0.5j * theta * z))


def ghz_circuit(n):
    """Hadamard on the first qubit followed by a chain of CNOTs."""
    u = kron_all([H] + [I] * (n - 1))
    for q in range(n - 1):
        u = kron_all([I] * q + [CNOT] + [I] * (n - q - 2)) @ u
    return u


# Noise models return a list of Kraus operators


def depolarizing(unitary, p):
    """With probability p, the state is replaced by the maximally mixed one."""
    n = int(np.log2(len(unitary)))
    weights = np.full(4**n, p / 4**n)
    weights[0] += 1 - p
    return np.sqrt(weights)[:, None, None] * (pauli_strings(n) @ unitary)


def dephasing(unitary, p):
    """With probability p, Z acts on each qubit after the gate."""
    n = int(np.log2(len(unitary)))
    kraus = [np.asarray(unitary)]
    for q in range(n):
        z = kron_all([I] * q + [Z] + [I] * (n - q - 1))
        kraus = [w * op @ k for k in kraus for w, op in ((np.sqrt(1 - p), np.eye(2**n)), (np.sqrt(p), z))]
    return np.array(kraus)


def amplitude_damping(unitary, gamma):
    """One qubit: |1> decays to |0> with probability gamma after the gate."""
    k0 = np.array([[1, 0], [0, np.sqrt(1 - gamma)]])
    k1 = np.array([[0, np.sqrt(gamma)], [0, 0]])
    return np.array([k0 @ unitary, k1 @ unitary])


def probabilities(kraus):
    """Exact outcome probabilities, shape (4^n inputs, 3^n bases, 2^n outcomes)."""
    kraus = np.asarray(kraus, dtype=complex)
    if kraus.ndim == 2:
        kraus = kraus[None]
    n = int(np.log2(kraus.shape[-1]))
    outputs = np.einsum("rmn,kn->rkm", kraus, input_states(n), optimize=True)
    amplitudes = np.einsum("lom,rkm->rklo", measurement_states(n).conj(), outputs, optimize=True)
    return (np.abs(amplitudes) ** 2).sum(0)


def measure(kraus, shots, seed=None):
    """Frequencies observed when every circuit is repeated `shots` times."""
    p = probabilities(kraus)
    p = p / p.sum(-1, keepdims=True)
    return np.random.default_rng(seed).multinomial(shots, p) / shots
