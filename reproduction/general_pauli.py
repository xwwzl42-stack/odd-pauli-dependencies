"""Sparse Pauli--Lindblad inversion and independent dense verification."""

import csv
from itertools import combinations, product
from math import exp, expm1, log
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
ONE_PAULI = {"I": (0, 0), "X": (1, 0), "Y": (1, 1), "Z": (0, 1)}
PAULI = {
    "I": np.eye(2),
    "X": np.array([[0, 1], [1, 0]]),
    "Y": np.array([[0, -1j], [1j, 0]]),
    "Z": np.diag([1, -1]),
}


def label(word):
    """Store X labels in the low bits and Z labels in the high bits."""
    x = sum(ONE_PAULI[p][0] << i for i, p in enumerate(word))
    z = sum(ONE_PAULI[p][1] << i for i, p in enumerate(word))
    return x | (z << len(word))


def word_for(mask, n):
    axes = {bits: axis for axis, bits in ONE_PAULI.items()}
    return "".join(axes[(mask >> i & 1, mask >> (n + i) & 1)] for i in range(n))


def pauli_matrix(word):
    result = np.ones((1, 1))
    for axis in word:
        result = np.kron(result, PAULI[axis])
    return result


def walsh(values):
    result = np.array(values, dtype=float, copy=True)
    stride = 1
    while stride < result.size:
        pairs = result.reshape(-1, 2, stride)
        left, right = pairs[:, 0, :].copy(), pairs[:, 1, :]
        pairs[:, 0, :] += right
        right[:] = left - right
        stride *= 2
    return result


def inverse_coefficients(generators, n, time):
    spectrum = np.array([
        exp(2 * time * sum(rate for p, rate in generators if (p & character).bit_count() % 2))
        for character in range(1 << (2 * n))
    ])
    return walsh(spectrum) / len(spectrum)


def cost(generators, n, time):
    return float(np.abs(inverse_coefficients(generators, n, time)).sum())


def signed_convolution(generators, n, time):
    masks = np.arange(1 << (2 * n))
    result = np.zeros(masks.size)
    result[0] = 1
    for pauli, rate in generators:
        difference = expm1(2 * time * rate) / 2
        correction = result[masks ^ pauli]
        result *= 1 + difference
        result -= difference * correction
    return result


def adjoint_superoperator(matrix):
    # Column-major vectorization.
    return np.kron(matrix.conj(), matrix)


def normalized_choi(superoperator, dimension):
    choi = np.zeros_like(superoperator)
    for i, j in product(range(dimension), repeat=2):
        basis_output = superoperator[:, i + dimension * j].reshape(
            (dimension, dimension), order="F"
        )
        choi[i * dimension:(i + 1) * dimension,
             j * dimension:(j + 1) * dimension] = basis_output / dimension
    return choi


def validate_dense(words_and_rates, time):
    n = len(words_and_rates[0][0])
    d = 1 << n
    adjoints = [
        adjoint_superoperator(pauli_matrix(word_for(k, n))) for k in range(d * d)
    ]
    generators = [(label(word), rate) for word, rate in words_and_rates]
    identity = np.eye(d * d)
    generator = sum(
        rate * (adjoint_superoperator(pauli_matrix(word)) - identity)
        for word, rate in words_and_rates
    )
    # This full matrix is Hermitian. Diagonalize it directly before exponentiation.
    values, vectors = np.linalg.eigh(generator)
    dense_inverse = (vectors * np.exp(-time * values)) @ vectors.conj().T
    dense_forward = (vectors * np.exp(time * values)) @ vectors.conj().T
    coefficients = inverse_coefficients(generators, n, time)
    reconstructed = sum(c * term for c, term in zip(coefficients, adjoints))
    choi = normalized_choi(dense_inverse, d)
    norm = float(np.abs(np.linalg.eigvalsh(choi)).sum())
    return max(
        float(np.max(np.abs(reconstructed - dense_inverse))),
        float(np.max(np.abs(dense_inverse @ dense_forward - identity))),
        float(np.max(np.abs(coefficients - signed_convolution(generators, n, time)))),
        abs(norm - float(np.abs(coefficients).sum())),
    )


def triangle_weight(generators, keep):
    """Sum rate-pair products over three-term dependencies of distinct labels."""
    rates = dict(generators)
    assert len(rates) == len(generators)
    total = 0.0
    for (a, wa), (b, wb) in combinations(sorted(generators), 2):
        c = a ^ b
        if c > b and c in rates and keep(a, b, c):
            wc = rates[c]
            total += wa * wb + wa * wc + wb * wc
    return total


def single_site(pauli, n):
    return ((pauli & ((1 << n) - 1)) | (pauli >> n)).bit_count() == 1


def support(pauli, n):
    return (pauli & ((1 << n) - 1)) | (pauli >> n)


def one_qubit_baseline(generators, n, time):
    local_cost = 1.0
    for v in range(n):
        position = 1 << v
        terms = [
            (int(bool(p & position)) | (int(bool(p & (position << n))) << 1), rate)
            for p, rate in generators if support(p, n) == position
        ]
        local_cost *= cost(terms, 1, time)
    return local_cost * exp(2 * time * sum(w for p, w in generators if not single_site(p, n)))


def case_rates(case):
    words = ["".join(word) for word in product("IXYZ", repeat=2) if word != ("I", "I")]
    if case == "isotropic":
        return [(word, 1.0) for word in words]
    if case == "Z biased":
        return [(word, 1.0 if set(word) <= {"I", "Z"} else 0.08) for word in words]
    return [
        (word, rate) for word, rate in zip(
            words, [0.4, 0.9, 1.2, 0.2, 1.3, 0.12, 0.65, 0.45, 0.08,
                    0.9, 0.24, 0.65, 0.7, 0.4, 1.5]
        )
    ]


def study_two_qubits():
    rows = []
    for case in ("Z biased", "anisotropic", "isotropic"):
        generators = [(label(word), rate) for word, rate in case_rates(case)]
        cross = triangle_weight(
            generators, lambda *terms: (support(terms[0], 2) | support(terms[1], 2)) == 3
        )
        only_z = triangle_weight(
            generators, lambda *terms: all((term & 3) == 0 for term in terms)
        )
        for time in (0.01, 0.05, 0.1):
            optimal = cost(generators, 2, time)
            independent = exp(2 * time * sum(rate for _, rate in generators))
            local = one_qubit_baseline(generators, 2, time)
            assert optimal <= local + 1e-12 and local <= independent + 1e-12
            if case == "isotropic":
                assert abs(optimal - (15 * exp(16 * time) - 7) / 8) < 1e-12
            rows.append({
                "model": case, "t": time, "optimal_over_independent": (optimal / independent) ** 2,
                "one_qubit_over_independent": (local / independent) ** 2,
                "optimal_over_one_qubit": (optimal / local) ** 2,
                "cross_t2_log_coefficient": 4 * cross, "z_only_t2_log_coefficient": 4 * only_z,
            })
        probe_time = 2e-6
        gain = -2 * log(
            cost(generators, 2, probe_time) / one_qubit_baseline(generators, 2, probe_time)
        )
        assert abs(gain / probe_time**2 - 4 * cross) <= max(0.003, 0.001 * cross)
    return rows


def validate_five_term_dependency():
    # Four independent single-site labels and their sum YY have no proper dependency.
    generators = [(label(word), i + 1) for i, word in enumerate(("XI", "ZI", "IX", "IZ", "YY"))]
    fibers = {}
    for subset in product((0, 1), repeat=len(generators)):
        syndrome = 0
        for bit, (pauli, _) in zip(subset, generators):
            if bit:
                syndrome ^= pauli
        fibers.setdefault(syndrome, []).append(sum(subset))
    assert all(len(weights) == 2 and weights[0] + weights[1] == 5
               for weights in fibers.values())
    assert min(max(weights) for weights in fibers.values()) == 3
    anticipated = 2 * sum(a * b * c for a, b, c in combinations(range(1, 6), 3))
    t = 1e-4
    observed = 1 - cost(generators, 2, t) * exp(-2 * t * 15)
    assert abs(observed / (anticipated * t**3) - 1) < 0.004


def main():
    cases = [
        [("X", 0.2), ("Y", 0.3), ("Z", 0.6)],
        *(case_rates(case) for case in ("isotropic", "Z biased", "anisotropic")),
        [("XII", 0.2), ("IXI", 0.3), ("IIZ", 0.6), ("YXI", 0.4),
         ("IYZ", 0.5), ("XXI", 0.7), ("XIZ", 0.7), ("ZIY", 0.2)],
    ]
    worst = max(validate_dense(case, time) for case, time in product(cases, (0.013, 0.041)))
    assert worst < 1e-12, worst
    print(f"Dense matrix exponential/Choi checks (up to 64 x 64), worst error {worst:.3g}")
    validate_five_term_dependency()
    print("Checked the cubic onset for a length-five mixed-basis dependency.")
    rows = study_two_qubits()
    with (HERE / "general_pauli.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        if row["t"] == 0.05:
            print(row)


if __name__ == "__main__":
    main()
