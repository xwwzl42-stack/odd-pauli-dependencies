"""Reproduce signed PEC shots and a Clifford propagation check.

Run python pec_monte_carlo.py to regenerate the two CSVs and PDF figure.
Rates are integrated, dimensionless, and synthetic. All basis masks are
little-endian integers. Random choices use NumPy's seeded PCG64.
"""

from pathlib import Path
import csv
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
import networkx as nx
import numpy as np


ROOT = Path(__file__).resolve().parent
QUBITS = 10
LAYERS = 12
SHOTS = 4096
SEED = 773041
INITIAL_TILT = 0.12
INITIAL_ANGLE_STEP = 0.53
CLIFFORD_FIRST_LAYER = ((0b0010, 0.070), (0b1000, 0.110), (0b0101, 0.075))
CLIFFORD_SECOND_LAYER = (
    (0b0001, 0.095), (0b0010, 0.065), (0b0100, 0.043), (0b1000, 0.127)
)
OBSERVABLES = {"X2": 1 << 2, "X2X7": (1 << 2) | (1 << 7), "X_all": (1 << QUBITS) - 1}
METHODS = ("unmitigated", "independent", "matching", "block")
SITE_RATES = (0.029, 0.101, 0.050, 0.084, 0.032, 0.076, 0.055, 0.040, 0.112, 0.063)
EDGES = tuple(
    [(i, i + 1) for i in range(4)]
    + [(i, i + 1) for i in range(5, 9)]
    + [(i, i + 5) for i in range(5)]
)
EDGE_RATES = (0.075, 0.033, 0.105, 0.038, 0.044, 0.068, 0.027, 0.121, 0.055, 0.064, 0.072, 0.039, 0.093)
SUPPORTS = tuple(1 << i for i in range(QUBITS)) + tuple((1 << i) | (1 << j) for i, j in EDGES)
INTEGRATED_RATES = np.array(SITE_RATES + EDGE_RATES)
MASKS = np.arange(1 << QUBITS, dtype=np.int32)
# Build the parity table explicitly. In particular, odd weight has sign -1.
SIGN_LOOKUP = np.array([(-1) ** i.bit_count() for i in range(1 << QUBITS)], dtype=np.int8)


def statevector():
    """Ry preparation, then 12 nearest-neighbor diagonal gate layers."""
    state = np.ones(1, dtype=np.complex128)
    for vertex in range(QUBITS):
        angle = math.pi / 2 + INITIAL_TILT * math.sin(INITIAL_ANGLE_STEP * (vertex + 1))
        state = np.kron([math.cos(angle / 2), math.sin(angle / 2)], state)

    for layer in range(LAYERS):
        phases = np.zeros(len(state))
        for vertex in range(QUBITS):
            angle = 0.026 + 0.039 * math.sin(0.7 * (layer + 1) + 0.4 * vertex)
            phases += angle * SIGN_LOOKUP[MASKS & (1 << vertex)]
        for left, right in EDGES:
            angle = 0.011 + 0.018 * math.cos(0.6 * (layer + 1) + 0.4 * left + 0.2 * right)
            phases += angle * SIGN_LOOKUP[MASKS & ((1 << left) | (1 << right))]
        state *= np.exp(-0.5j * phases)
    return state


def x_probabilities(state):
    """Apply H^{tensor n} and return the exact X-basis Born distribution."""
    amplitudes = state.copy()
    stride = 1
    while stride < len(amplitudes):
        pair = amplitudes.reshape(-1, 2, stride)
        left, right = pair[:, 0].copy(), pair[:, 1].copy()
        pair[:, 0], pair[:, 1] = (left + right) / math.sqrt(2), (left - right) / math.sqrt(2)
        stride *= 2
    probabilities = np.abs(amplitudes) ** 2
    return probabilities / probabilities.sum()


def coefficient_vector(terms, nqubits, inverse):
    """Independently multiply all 2-point factors by signed XOR convolution."""
    labels = np.arange(1 << nqubits)
    coefficients = np.zeros(len(labels))
    coefficients[0] = 1.0
    for support, rate in terms:
        move = -math.expm1((2 if inverse else -2) * rate) / 2
        coefficients = (1 - move) * coefficients + move * coefficients[labels ^ support]
    return coefficients


def combine_factors(factors, nqubits):
    labels = np.arange(1 << nqubits)
    combined = np.zeros(len(labels))
    combined[0] = 1.0
    for factor in factors:
        combined = sum(coefficient * combined[labels ^ support] for support, coefficient in factor)
    return combined


def fuse(terms, vertices):
    encoded_terms = [
        (sum(1 << i for i, vertex in enumerate(vertices) if support & (1 << vertex)), rate)
        for support, rate in terms
    ]
    coefficients = coefficient_vector(encoded_terms, len(vertices), inverse=True)
    return [
        (sum(1 << vertex for i, vertex in enumerate(vertices) if label & (1 << i)), coefficient)
        for label, coefficient in enumerate(coefficients) if coefficient
    ]


def factor_cost(factor):
    return sum(abs(coefficient) for _, coefficient in factor)


def local_factor(vertices, terms):
    mask = sum(1 << vertex for vertex in vertices)
    return fuse([(support, rate) for support, rate in terms if support & mask == support], vertices)


def factor_partition(partition, terms):
    factors = [local_factor(vertices, terms) for vertices in partition]
    masks = [sum(1 << vertex for vertex in group) for group in partition]
    factors.extend(
        fuse([(support, rate)], tuple(vertex for vertex in range(QUBITS) if support & (1 << vertex)))
        for support, rate in terms if all(support & mask != support for mask in masks)
    )
    return factors


def matching_partition(terms):
    graph = nx.Graph()
    graph.add_nodes_from(range(QUBITS))
    rates = dict(terms)
    for left, right in EDGES:
        support = (1 << left) | (1 << right)
        log_independent = 2 * (rates[1 << left] + rates[1 << right] + rates[support])
        log_fused = math.log(factor_cost(local_factor((left, right), terms)))
        graph.add_edge(left, right, weight=log_independent - log_fused)
    matching = nx.max_weight_matching(graph, weight="weight")
    groups = [tuple(sorted(edge)) for edge in matching]
    groups.extend((vertex,) for vertex in graph if all(vertex not in edge for edge in groups))
    return sorted(groups)


def greedy_blocks(terms):
    """Merge adjacent groups by the exact logarithmic gain with a four-site cap."""
    groups = [(vertex,) for vertex in range(QUBITS)]
    edge_rates = dict(terms)
    while True:
        current_log_costs = [math.log(factor_cost(local_factor(group, terms))) for group in groups]
        options = []
        for i, left in enumerate(groups):
            for j, right in enumerate(groups[i + 1 :], start=i + 1):
                if len(left) + len(right) > 4:
                    continue
                cross_rate = sum(edge_rates.get((1 << u) | (1 << v), 0.0) for u in left for v in right)
                if not cross_rate:
                    continue
                merged = tuple(sorted(left + right))
                merged_log_cost = math.log(factor_cost(local_factor(merged, terms)))
                gain = current_log_costs[i] + current_log_costs[j] + 2 * cross_rate - merged_log_cost
                options.append((-gain, len(merged), merged, i, j))
        if not options:
            return sorted(groups)
        _, _, merged, i, j = min(options)
        groups = sorted([group for k, group in enumerate(groups) if k not in (i, j)] + [merged])


def sample_correction(rng, factors, count, gate_error):
    """Draw each correction factor by its normalized absolute coefficient.

    Optional gate_error is a per-active-Z independent extra stochastic Z applied
    after each sampled factor, prior to any consolidation of Pauli operations.
    """
    correction = np.zeros(count, dtype=np.int32)
    signs = np.ones(count, dtype=np.int8)
    for factor in factors:
        masks, coefficients = zip(*factor)
        coefficients = np.asarray(coefficients)
        masks = np.asarray(masks, dtype=np.int32)
        cost = np.abs(coefficients).sum()
        choices = rng.choice(len(masks), count, p=np.abs(coefficients) / cost)
        selected_masks = masks[choices]
        correction ^= selected_masks
        signs *= np.sign(coefficients[choices]).astype(np.int8)
        if gate_error:
            for vertex in range(QUBITS):
                bit = 1 << vertex
                if np.any(masks & bit):
                    active = (selected_masks & bit) != 0
                    correction ^= (active & (rng.random(count) < gate_error)).astype(np.int32) * bit
    return correction, signs


def expected_value(ideal, mask, actual_terms, factors, gate_error):
    forward = math.exp(-2 * sum(rate for support, rate in actual_terms if (support & mask).bit_count() % 2))
    inverse = math.prod(
        sum(
            coefficient * (-1) ** (support & mask).bit_count() * (1 - 2 * gate_error) ** (support & mask).bit_count()
            for support, coefficient in factor
        )
        for factor in factors
    )
    return ideal * forward * inverse


def run_monte_carlo():
    actual = list(zip(SUPPORTS, INTEGRATED_RATES))
    state = statevector()
    born_probabilities = x_probabilities(state)
    noise_probabilities = coefficient_vector(actual, QUBITS, inverse=False)
    ideals = {name: float(born_probabilities @ SIGN_LOOKUP[MASKS & mask]) for name, mask in OBSERVABLES.items()}
    for name, mask in OBSERVABLES.items():
        np.testing.assert_allclose(ideals[name], np.vdot(state, state[MASKS ^ mask]).real, atol=2e-14)

    rows = []
    scenarios = [
        ("exact", 0.0, 0.0, 1, 1024),
        ("calibration", 0.10, 0.0, 24, 128),
        ("calibration", 0.25, 0.0, 24, 128),
        ("noisy_corrections", 0.0, 0.02, 1, 256),
    ]
    for scenario_index, (scenario, sigma, gate_error, calibrations, repeats) in enumerate(scenarios):
        prepared = {(method, name): [] for method in METHODS for name in OBSERVABLES}
        for calibration in range(calibrations):
            calibration_rng = np.random.default_rng(np.random.SeedSequence((SEED, scenario_index, calibration, 0)))
            learned_rates = INTEGRATED_RATES * np.maximum(0.0, 1.0 + sigma * calibration_rng.standard_normal(len(SUPPORTS)))
            learned = list(zip(SUPPORTS, learned_rates))
            matching = matching_partition(learned)
            blocks = greedy_blocks(learned)
            decompositions = {
                "unmitigated": [],
                "independent": factor_partition([(vertex,) for vertex in range(QUBITS)], learned),
                "matching": factor_partition(matching, learned),
                "block": factor_partition(blocks, learned),
            }
            target_inverse = coefficient_vector(learned, QUBITS, inverse=True)
            global_gamma2 = np.abs(target_inverse).sum() ** 2
            for method in METHODS[1:]:
                actual_inverse = combine_factors(decompositions[method], QUBITS)
                np.testing.assert_allclose(actual_inverse, target_inverse, rtol=0, atol=8e-14)
            for method_index, (method, factors) in enumerate(decompositions.items()):
                rng = np.random.default_rng(np.random.SeedSequence((SEED, scenario_index, calibration, method_index + 1)))
                gamma = math.prod(factor_cost(factor) for factor in factors)
                count = repeats * SHOTS
                initial_outcomes = rng.choice(len(born_probabilities), count, p=born_probabilities)
                noise = rng.choice(len(noise_probabilities), count, p=noise_probabilities)
                corrections, signs = sample_correction(rng, factors, count, gate_error)
                outcomes = initial_outcomes ^ noise ^ corrections
                for name, mask in OBSERVABLES.items():
                    exact = expected_value(ideals[name], mask, actual, factors, gate_error)
                    if method != "unmitigated" and not gate_error:
                        log_residual = 2 * sum(
                            estimated - true for support, estimated, true in zip(SUPPORTS, learned_rates, INTEGRATED_RATES)
                            if (support & mask).bit_count() % 2
                        )
                        np.testing.assert_allclose(exact, ideals[name] * math.exp(log_residual), atol=8e-14)
                    samples = gamma * signs * SIGN_LOOKUP[outcomes & mask]
                    batch_means = samples.reshape(repeats, SHOTS).mean(axis=1)
                    exact_variance = gamma * gamma - exact * exact
                    errors = (batch_means - ideals[name]) ** 2
                    prepared[(method, name)].append(
                        dict(
                            gamma2=gamma * gamma,
                            global_gamma2=global_gamma2,
                            exact_mean=exact,
                            mean=batch_means.mean(),
                            shot_var=exact_variance,
                            empirical_shot_var=samples.var(ddof=1),
                            empirical_batch_var=SHOTS * batch_means.var(ddof=1),
                            exact_bias2=(exact - ideals[name]) ** 2,
                            exact_mse=exact_variance / SHOTS + (exact - ideals[name]) ** 2,
                            mse=errors.mean(),
                            mse_variance=errors.var(ddof=1) / repeats,
                        )
                    )
        for (method, name), entries in prepared.items():
            averages = {key: float(np.mean([entry[key] for entry in entries])) for key in entries[0]}
            errors = np.array([entry["mse"] for entry in entries])
            # Conditional shot uncertainty for the fixed set of calibration draws.
            mse_se = math.sqrt(sum(entry["mse_variance"] for entry in entries)) / calibrations
            mean_se = math.sqrt(averages["shot_var"] / (calibrations * repeats * SHOTS))
            mse_calibration_se = 0.0 if calibrations == 1 else float(errors.std(ddof=1) / math.sqrt(calibrations))
            rows.append(
                {
                    "scenario": scenario,
                    "relative_rate_sigma": sigma,
                    "correction_z_probability": gate_error,
                    "method": method,
                    "observable": name,
                    "shots_per_estimate": SHOTS,
                    "replicates_per_calibration": repeats,
                    "calibrations": calibrations,
                    "ideal": ideals[name],
                    **{key: value for key, value in averages.items() if key != "mse_variance"},
                    "mean_bias": averages["exact_mean"] - ideals[name],
                    "bias_rms": math.sqrt(averages["exact_bias2"]),
                    "mean_se_fixed_calibrations": mean_se,
                    "mse_se_fixed_calibrations": mse_se,
                    "mse_se_across_calibrations": mse_calibration_se,
                }
            )
    for row in rows:
        mean_z = abs(row["mean"] - row["exact_mean"]) / row["mean_se_fixed_calibrations"]
        mse_z = abs(row["mse"] - row["exact_mse"]) / row["mse_se_fixed_calibrations"]
        variance_relative_error = abs(row["empirical_shot_var"] / row["shot_var"] - 1)
        assert mean_z < 5 and mse_z < 5, (row, mean_z, mse_z)
        assert variance_relative_error < 0.02, (row, variance_relative_error)
    return rows


def cnot_permutation(nqubits, control, target):
    return np.array([index ^ (((index >> control) & 1) << target) for index in range(1 << nqubits)])


def superoperator(coefficients):
    """Build the Liouville diagonal by directly constructing Pauli matrix pairs."""
    nqubits = len(coefficients).bit_length() - 1
    dimension = 1 << nqubits
    diagonal = np.zeros(dimension * dimension)
    for mask, coefficient in enumerate(coefficients):
        if coefficient:
            pauli_diagonal = np.array([(-1) ** (i & mask).bit_count() for i in range(dimension)])
            diagonal += coefficient * np.kron(pauli_diagonal, pauli_diagonal)
    return np.diag(diagonal)


def layer_superoperator(terms, nqubits):
    """Dense forward evolution from direct generator construction and diagonal exponentiation."""
    dimension = 1 << nqubits
    generator_diagonal = np.zeros(dimension * dimension)
    for mask, rate in terms:
        pauli = np.array([(-1) ** (i & mask).bit_count() for i in range(dimension)])
        generator_diagonal += rate * (np.kron(pauli, pauli) - 1)
    return np.diag(np.exp(generator_diagonal))


def run_clifford():
    nqubits = 4
    first = list(CLIFFORD_FIRST_LAYER)
    second = list(CLIFFORD_SECOND_LAYER)
    permutation = cnot_permutation(nqubits, 0, 1)[cnot_permutation(nqubits, 2, 3)]

    # Read the new Z support directly from the conjugated computational-basis phases.
    mapped_first = [
        (sum(1 << vertex for vertex in range(nqubits) if (permutation[1 << vertex] & mask).bit_count() % 2), rate)
        for mask, rate in first
    ]
    effective = mapped_first + second
    assert [mask for mask, _ in mapped_first] == [0b0011, 0b1100, 0b0101]
    unitary = np.eye(1 << nqubits)[permutation]
    clifford = np.kron(unitary, unitary)
    before = layer_superoperator(second, nqubits) @ clifford @ layer_superoperator(first, nqubits)
    propagated = layer_superoperator(effective, nqubits) @ clifford
    propagation_error = float(np.max(np.abs(before - propagated)))
    np.testing.assert_allclose(before, propagated, rtol=0, atol=2e-15)

    independent = [fuse([(mask, rate)], tuple(range(nqubits))) for mask, rate in effective]
    block = factor_partition([(0, 1), (2, 3)], effective)
    global_fused = [fuse(effective, tuple(range(nqubits)))]
    layerwise_gamma = factor_cost(fuse(first, tuple(range(nqubits)))) * factor_cost(fuse(second, tuple(range(nqubits))))
    global_gamma = factor_cost(global_fused[0])
    independent_gamma = math.prod(factor_cost(factor) for factor in independent)
    np.testing.assert_allclose(layerwise_gamma, independent_gamma, rtol=0, atol=5e-15)

    order = [
        ("independent", independent, independent_gamma),
        ("layerwise_fusion", independent, layerwise_gamma),
        ("propagation_plus_pair_blocks", block, math.prod(factor_cost(factor) for factor in block)),
        ("propagation_plus_global_fusion", global_fused, global_gamma),
    ]
    rows = []
    for method, factors, gamma in order:
        after_recovery = superoperator(combine_factors(factors, nqubits)) @ before
        recovery_error = float(np.max(np.abs(after_recovery - clifford)))
        np.testing.assert_allclose(after_recovery, clifford, rtol=0, atol=2e-15)
        rows.append(
            {
                "method": method,
                "gamma": gamma,
                "Gamma": gamma ** 2,
                "Gamma_over_independent": (gamma / independent_gamma) ** 2,
                "propagation_max_abs_error": propagation_error,
                "mitigated_map_max_abs_error": recovery_error,
            }
        )
    assert rows[0]["Gamma"] > rows[2]["Gamma"] > rows[3]["Gamma"]
    return rows


def write_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def plot(rows):
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 8,
            "mathtext.fontset": "cm",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "axes.linewidth": 0.65,
        }
    )
    colors = dict(zip(METHODS, ("#737373", "#ae5726", "#77528f", "#2755a0")))
    labels = dict(zip(METHODS, ("Unmitigated", "Independent PEC", "Matching PEC", "Block PEC")))
    x_values = dict(zip(OBSERVABLES, range(len(OBSERVABLES))))
    fig, (mean_ax, mse_ax) = plt.subplots(1, 2, figsize=(7.1, 2.55), layout="constrained")
    for method_index, method in enumerate(METHODS):
        exact = [row for row in rows if row["scenario"] == "exact" and row["method"] == method]
        x = np.array([x_values[row["observable"]] for row in exact])
        if method_index == 0:
            mean_ax.hlines([row["ideal"] for row in exact], x - 0.25, x + 0.25, color="#111111", label="Ideal")
        mean_ax.errorbar(
            x + (method_index - 1.5) * 0.13,
            [row["mean"] for row in exact],
            yerr=[1.96 * row["mean_se_fixed_calibrations"] for row in exact],
            fmt="o", color=colors[method], ms=3.7, capsize=2, label=labels[method],
        )
        subset = sorted(
            [row for row in rows if row["observable"] == "X_all" and row["method"] == method and row["scenario"] != "noisy_corrections"],
            key=lambda row: row["relative_rate_sigma"],
        )
        sigmas = [row["relative_rate_sigma"] for row in subset]
        mse_ax.plot(sigmas, [row["exact_mse"] for row in subset], color=colors[method], lw=1.35)
        mse_ax.errorbar(
            sigmas, [row["mse"] for row in subset],
            yerr=[1.96 * row["mse_se_fixed_calibrations"] for row in subset],
            fmt="o", color=colors[method], ms=3.7, capsize=2,
        )
    mean_ax.set_xticks(range(3), [r"$X_2$", r"$X_2X_7$", r"$X^{\otimes 10}$"])
    mean_ax.set_ylabel("Measured expectation")
    mean_ax.legend(loc="lower left", ncols=2, frameon=False, fontsize=6.5, handletextpad=0.25, columnspacing=0.5)
    mean_ax.set_title("(a) Circuit estimates")
    mean_ax.margins(x=0.13)
    mse_ax.set_title(r"(b) $X^{\otimes 10}$ under rate error")
    mse_ax.set_ylabel("Mean-square error")
    mse_ax.set_xlabel(r"Relative rate error scale $\sigma$")
    mse_ax.set_xticks([0.0, 0.10, 0.25])
    mse_ax.set_yscale("log")
    mse_ax.set_ylim(0.052, 0.23)
    mse_ax.set_yticks(
        [0.06, 0.08, 0.1, 0.2],
        [r"$6\times10^{-2}$", r"$8\times10^{-2}$", r"$10^{-1}$", r"$2\times10^{-1}$"],
    )
    mse_ax.yaxis.set_minor_formatter(NullFormatter())
    for axis in (mean_ax, mse_ax):
        axis.set_axisbelow(True)
        axis.grid(axis="y", color="#e1e1e1", linewidth=0.5)
    fig.savefig(ROOT / "pec_monte_carlo.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def main():
    rows = run_monte_carlo()
    clifford_rows = run_clifford()
    write_rows(ROOT / "pec_monte_carlo.csv", rows)
    write_rows(ROOT / "clifford_propagation.csv", clifford_rows)
    plot(rows)
    print("Qubits, layers, seed:", QUBITS, LAYERS, SEED)
    actual = list(zip(SUPPORTS, INTEGRATED_RATES))
    print("Matching:", matching_partition(actual), "blocks:", greedy_blocks(actual))
    print("Wrote", len(rows), "Monte Carlo rows and", len(clifford_rows), "Clifford rows.")


if __name__ == "__main__":
    main()
