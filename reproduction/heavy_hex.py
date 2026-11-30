"""Reproduce the heavy-hex block-fusion benchmarks without hardware access.

The bundled backend snapshot supplies topology and layout. The synthetic
heterogeneity is recorded as integer rates in units of 1e-6. Use --retime
to replace the archived wall-clock timing data with local measurements.
"""

import argparse
import csv
import json
import random
from collections import Counter
from itertools import cycle
from math import exp, expm1, log
from pathlib import Path
from statistics import median
from time import perf_counter

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

from decoder_bound import syndrome_bias


HERE = Path(__file__).resolve().parent
WEIGHT_SCALE = 1_000_000
SEED = 271
CAPS = (2, 4, 6, 8, 12, 16)
REFERENCE_RATE = 0.05


def edge_key(u, v):
    return min(u, v), max(u, v)


def read_layout():
    data = json.loads((HERE / "heavy_hex_topology.json").read_text(encoding="utf-8"))
    graph = nx.Graph()
    graph.add_nodes_from(range(data["n_qubits"]))
    graph.add_edges_from(sorted(edge_key(*edge) for edge in data["edges"]))
    selected = data["patch_cycles"]
    assert len(selected) == 2 and all(len(cell) == 12 for cell in selected)
    patch = graph.subgraph(set(selected[0]) | set(selected[1])).copy()
    assert (len(graph), graph.number_of_edges()) == (127, 144)
    assert (len(patch), patch.number_of_edges()) == (21, 22)
    assert nx.is_connected(graph) and nx.is_bipartite(graph)
    assert nx.girth(graph) == 12
    cells = []
    for start in sorted(graph):
        paths = [(start,)]
        while paths:
            path = paths.pop()
            if len(path) == 12:
                if graph.has_edge(path[-1], start) and path[1] < path[-1]:
                    cells.append(path)
            else:
                paths.extend(
                    path + (neighbor,) for neighbor in graph[path[-1]]
                    if neighbor > start and neighbor not in path
                )
    assert len(cells) == 18
    assert all(set(chosen) in [set(cell) for cell in cells] for chosen in selected)
    return graph, patch, sorted(cells), dict(enumerate(data["positions"]))


def rate_maps(graph, heterogeneous=False):
    rng = random.Random(SEED)

    def draw(log_stddev):
        if not heterogeneous:
            return WEIGHT_SCALE
        return round(WEIGHT_SCALE * min(4.0, max(0.25, exp(rng.gauss(0.0, log_stddev)))))

    local = {v: draw(0.65) for v in sorted(graph)}
    pair = {e: draw(0.9) for e in sorted(edge_key(*e) for e in graph.edges)}
    return local, pair


def spectral_deficits(graph, local, pair):
    """Uncut weight of the augmented graph for each physical bit label."""
    nodes = {label: index for index, label in enumerate(sorted(graph))}
    masks = np.arange(1 << len(nodes), dtype=np.uint32)
    deficits = np.zeros_like(masks, dtype=np.int64)
    for vertex, index in nodes.items():
        deficits += local[vertex] * ((masks & (1 << index)) == 0)
    for u, v in graph.edges:
        deficits += pair[edge_key(u, v)] * ((((masks >> nodes[u]) ^ (masks >> nodes[v])) & 1) == 0)
    return deficits


def normalized_inverse(deficits, rate):
    """Return signed coefficients normalized by the independent cost."""
    coeff = np.exp((-2 * rate / WEIGHT_SCALE) * deficits)
    width = 1
    while width < coeff.size:
        panel = coeff.reshape(-1, 2, width)
        left = panel[:, 0, :].copy()
        right = panel[:, 1, :]
        panel[:, 0, :] += right
        right[:] = left - right
        width *= 2
    return coeff / coeff.size


def signed_convolution(graph, local, pair, rate):
    """Independent signed-generator expansion used to verify the FWHT."""
    labels = {vertex: 1 << i for i, vertex in enumerate(sorted(graph))}
    indices = np.arange(1 << len(graph), dtype=np.uint32)
    coefficients = np.zeros(len(indices))
    coefficients[0] = 1.0
    factors = [(labels[v], local[v]) for v in labels]
    factors += [(labels[u] ^ labels[v], pair[edge_key(u, v)]) for u, v in graph.edges]
    for label, weight in factors:
        q = -expm1(-2 * rate * weight / WEIGHT_SCALE) / 2
        coefficients = (1 - q) * coefficients - q * coefficients[indices ^ label]
    return coefficients


def log_norm(deficits, rate):
    return log(float(np.abs(normalized_inverse(deficits, rate)).sum()))


def triangle_factors(graph, local, pair, rate):
    decay = {v: exp(-2 * rate * local[v] / WEIGHT_SCALE) for v in graph}
    factors = {}
    for u, v in graph.edges:
        edge = edge_key(u, v)
        x, y = decay[u], decay[v]
        z = exp(-2 * rate * pair[edge] / WEIGHT_SCALE)
        factors[edge] = max(x, y, z, 0.5 * (x + y + z - x * y * z))
    return factors


def matching(graph, gain=None):
    ordered = nx.Graph()
    ordered.add_nodes_from(sorted(graph))
    for edge in sorted(edge_key(*e) for e in graph.edges):
        ordered.add_edge(*edge, weight=1.0 if gain is None else gain[edge])
    return sorted(edge_key(*edge) for edge in nx.max_weight_matching(
        ordered, maxcardinality=(gain is None)
    ))


def check_matching(graph, card, weighted, gain):
    """Cross-check Blossom with bipartite augmenting paths and min-cost flow."""
    colors = nx.bipartite.color(graph)
    left = {v for v, color in colors.items() if color}
    right = set(graph) - left
    assert len(card) == len(nx.bipartite.maximum_matching(graph, left)) // 2
    source, sink = -1, -2
    flow = nx.DiGraph()
    flow.add_node(source, demand=-len(left))
    flow.add_node(sink, demand=len(left))
    for vertex in sorted(left):
        flow.add_edge(source, vertex, capacity=1, weight=0)
        flow.add_edge(vertex, sink, capacity=1, weight=0)
    for vertex in sorted(right):
        flow.add_edge(vertex, sink, capacity=1, weight=0)
    precision = 10**12
    integer_gain = {edge: round(value * precision) for edge, value in gain.items()}
    for (u, v), value in integer_gain.items():
        first, second = (u, v) if u in left else (v, u)
        flow.add_edge(first, second, capacity=1, weight=-value)
    flow_cost, _ = nx.network_simplex(flow)
    blossom_cost = sum(integer_gain[edge] for edge in weighted)
    # Rounding either matching changes its total weight by at most n/(2*precision).
    assert abs(-flow_cost - blossom_cost) <= len(graph)


def block_gains(graph, local, pair):
    """Edge scores proportional to the t^2 gain in a triangle-free layout."""
    return {
        edge_key(u, v): local[u] * local[v] + pair[edge_key(u, v)] * (local[u] + local[v])
        for u, v in graph.edges
    }


def grow_blocks(graph, matched, cap, score=None, cells=()):
    """Join adjacent blocks by highest score, favoring smaller merges on ties.

    With no score, rank by edge count and favor larger merges on ties.
    """
    blocks = [set(cell) for cell in cells]
    blocks.extend(set(edge) for edge in matched)
    used = set().union(*blocks)
    blocks.extend({vertex} for vertex in sorted(set(graph) - used))
    while True:
        owner = {vertex: index for index, block in enumerate(blocks) for vertex in block}
        candidates = Counter()
        for u, v in graph.edges:
            first, second = edge_key(owner[u], owner[v])
            if first != second and len(blocks[first]) + len(blocks[second]) <= cap:
                candidates[first, second] += 1 if score is None else score[edge_key(u, v)]
        if not candidates:
            break
        scale = -1 if score is None else 1
        first, second = min(
            candidates,
            key=lambda item: (-candidates[item], scale * sum(len(blocks[i]) for i in item), item),
        )
        blocks[first] |= blocks[second]
        del blocks[second]
    assert sum(map(len, blocks)) == len(graph)
    assert set().union(*blocks) == set(graph)
    assert all(len(block) <= cap and nx.is_connected(graph.subgraph(block)) for block in blocks)
    return blocks


def partition_spectrum(graph, blocks, local, pair):
    spectra = tuple(
        spectral_deficits(graph.subgraph(block), local, pair) for block in blocks if len(block) > 1
    )
    owner = {vertex: index for index, block in enumerate(blocks) for vertex in block}
    cross = [edge_key(u, v) for u, v in graph.edges if owner[u] != owner[v]]
    return spectra, sum(pair[e] for e in cross), graph.number_of_edges() - len(cross)


def block_cost(partition, rate):
    spectra, cross, _ = partition
    upper = 2 * sum(log_norm(spectrum, rate) for spectrum in spectra)
    lower = upper - 4 * rate * cross / WEIGHT_SCALE
    return upper, lower


def cut_deficit(graph, local, pair):
    """Integer-capacity min cut in the bipartite gauge."""
    source, sink = -1, -2
    flow = nx.Graph()
    flow.add_nodes_from([source, sink, *graph])
    flow.add_edges_from((u, v, {"capacity": pair[edge_key(u, v)]}) for u, v in graph.edges)
    for vertex, color in nx.bipartite.color(graph).items():
        flow.add_edge(source if color else sink, vertex, capacity=local[vertex])
    value, _ = nx.minimum_cut(flow, source, sink, capacity="capacity")
    return int(value)


def cost_scan(graph, cells, local, pair):
    # Measured preprocessing includes matching, agglomeration, and spectrum tables
    # plus the first evaluation. It excludes plotting and other benchmark checks.
    outputs, timings = [], []
    card = matching(graph)
    gain = block_gains(graph, local, pair)
    base = grow_blocks(graph, card, 8)
    old = partition_spectrum(graph, base, local, pair)
    assert old[2] == 93
    for cap in CAPS:
        elapsed = []
        for _ in range(5):
            before = perf_counter()
            blocks = grow_blocks(graph, matching(graph), cap, gain)
            part = partition_spectrum(graph, blocks, local, pair)
            result = block_cost(part, REFERENCE_RATE)
            elapsed.append(perf_counter() - before)
        rows = [("gain", blocks, part, result)]
        if cap >= 12:
            # Expose a separate cell-seeded construction. Keep all tested
            # disjoint cell seeds, then grow on the remaining qubits.
            before = perf_counter()
            chosen = []
            used = set()
            for cell in sorted(cells):
                if not used.intersection(cell):
                    chosen.append(cell)
                    used.update(cell)
            remaining = graph.subgraph(set(graph) - used)
            seeded = grow_blocks(graph, matching(remaining), cap, gain, chosen)
            seeded_part = partition_spectrum(graph, seeded, local, pair)
            seeded_result = block_cost(seeded_part, REFERENCE_RATE)
            timings.append({
                "cap": cap,
                "variant": "cell_seeded",
                "seconds": perf_counter() - before,
                "runs": 1,
            })
            rows.append(("cell_seeded", seeded, seeded_part, seeded_result))
        timings.append({"cap": cap, "variant": "gain", "seconds": median(elapsed), "runs": 5})
        if cap == 8:
            rows.append(("largest_first", base, old, block_cost(old, REFERENCE_RATE)))
        for variant, partition, spectrum, (upper, lower) in rows:
            if cap < 12:
                assert spectrum[2] == len(graph) - len(partition)
            outputs.append({
                "cap": cap,
                "variant": variant,
                "blocks": len(partition),
                "singletons": sum(len(block) == 1 for block in partition),
                "internal_edges": spectrum[2],
                "closed_plaquettes": sum(
                    any(set(cell) <= block for block in partition) for cell in cells
                ),
                "rate": REFERENCE_RATE,
                "overhead_ratio": exp(upper),
                "removal_lower_ratio": exp(lower),
            })
    return outputs, timings


def benchmark(graph, local, pair, scenario, axis_values, positions):
    total = sum(local[v] for v in graph) + sum(pair[edge_key(u, v)] for u, v in graph.edges)
    mincut = cut_deficit(graph, local, pair)
    gain = block_gains(graph, local, pair)
    card = matching(graph)
    card_blocks = grow_blocks(graph, card, 8, gain)
    cardinality_part = partition_spectrum(graph, card_blocks, local, pair)
    large_part = partition_spectrum(graph, grow_blocks(graph, card, 16, gain), local, pair)
    old = partition_spectrum(graph, grow_blocks(graph, card, 8), local, pair)
    exact = spectral_deficits(graph, local, pair) if len(graph) <= 21 else None
    weak = 4 * sum(gain.values()) / WEIGHT_SCALE**2
    if exact is not None:
        assert int(exact.min()) == mincut
        fwht = normalized_inverse(exact, REFERENCE_RATE)
        independent = signed_convolution(graph, local, pair, REFERENCE_RATE)
        error = float(np.abs(fwht - independent).sum())
        assert error < 1e-11
        print(f"{scenario}, {len(graph)} qubits, FWHT versus convolution L1 error {error:.3g}")
        perturbation = 1e-5
        coefficient = -2 * log_norm(exact, perturbation) / perturbation**2
        assert abs(coefficient / weak - 1) < 5e-4
    visit_order = sorted(graph, key=lambda v: tuple(reversed(positions[v])))
    rows = []
    for rate in axis_values:
        factors = triangle_factors(graph, local, pair, rate)
        weights = {edge: -log(value) for edge, value in factors.items()}
        weight_match = card if scenario == "uniform" else matching(graph, weights)
        if rate == REFERENCE_RATE:
            check_matching(graph, card, weight_match, weights)
        cardinality_bound = -2 * sum(weights[edge] for edge in card)
        weight_bound = -2 * sum(weights[edge] for edge in weight_match)
        assert weight_bound <= cardinality_bound + 2e-11
        weighted_blocks = grow_blocks(graph, weight_match, 8, gain)
        weighted_part = (
            cardinality_part if weight_match == card
            else partition_spectrum(graph, weighted_blocks, local, pair)
        )
        card_up, card_low = block_cost(cardinality_part, rate)
        weight_up, weight_low = block_cost(weighted_part, rate)
        old_up, old_low = block_cost(old, rate)
        _, large_low = block_cost(large_part, rate)
        block_upper, internal = min((card_up, cardinality_part[2]), (weight_up, weighted_part[2]))
        spectral = -4 * rate * mincut / WEIGHT_SCALE
        removal = max(card_low, weight_low, old_low, large_low)
        decoder = syndrome_bias(
            graph, {v: rate * local[v] / WEIGHT_SCALE for v in graph},
            {edge_key(u, v): rate * pair[edge_key(u, v)] / WEIGHT_SCALE for u, v in graph.edges},
            visit_order,
        ) ** 2
        exact_log = 2 * log_norm(exact, rate) if exact is not None else None
        assert max(spectral, removal) <= block_upper + 2e-11
        assert decoder <= exp(block_upper) + 2e-11
        assert block_upper <= weight_bound + 2e-11
        if exact_log is not None:
            assert max(spectral, removal) <= exact_log + 2e-11
            assert decoder <= exp(exact_log) + 2e-11
            assert exact_log <= min(block_upper, old_up) + 2e-11
        rows.append({
            "scenario": scenario,
            "qubits": len(graph),
            "edges": graph.number_of_edges(),
            "rate": rate,
            "independent": exp(4 * rate * total / WEIGHT_SCALE),
            "cardinality_pairs": len(card),
            "weighted_pairs": len(weight_match),
            "cardinality_ratio": exp(cardinality_bound),
            "weighted_ratio": exp(weight_bound),
            "legacy_ratio": exp(old_up),
            "gain_ratio": exp(block_upper),
            "gain_internal_edges": internal,
            "mincut_ratio": exp(spectral),
            "partition_removal_ratio": exp(removal),
            "decoder_lower_ratio": decoder,
            "weak_asymptote": exp(-weak * rate**2),
            "exact_ratio": exp(exact_log) if exact_log is not None else None,
        })
    return rows, card_blocks


def write_rows(name, entries):
    with (HERE / name).open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(entries[0]))
        writer.writeheader()
        writer.writerows(entries)


def plot_series(axis, rows, columns, absolute=False):
    rates = [row["rate"] for row in rows]
    for key, label, color, style in columns:
        y = [
            row[key] * row["independent"] if absolute and key != "independent" else row[key]
            for row in rows
        ]
        axis.plot(rates, y, color=color, label=label, linestyle=style, linewidth=1.35)
    axis.set(yscale="log", xlabel=r"Integrated reference rate $\tau$")
    axis.grid(axis="y", color="#e1e1e1", linewidth=0.5)
    axis.legend(loc="best", frameon=False, handlelength=1.8, fontsize=7)
    axis.spines[["top", "right"]].set_visible(False)


def save_figure(figure, name):
    figure.savefig(HERE / name, metadata={"CreationDate": None})
    plt.close(figure)


def plot_bounds(patch, positions, blocks, patch_rows, chip_rows):
    figure, (map_axis, patch_axis, chip_axis) = plt.subplots(
        1, 3, figsize=(7.1, 2.55), layout="constrained",
        gridspec_kw={"width_ratios": [0.78, 1, 1]},
    )
    palette = ["#2755a0", "#ae5726", "#257a65", "#785f93", "#815f27"]
    nx.draw_networkx_edges(patch, positions, ax=map_axis, edge_color="#c1c1c1", width=1.1)
    for block, color in zip(blocks, cycle(palette)):
        nx.draw_networkx_edges(patch, positions, edgelist=list(patch.subgraph(block).edges),
                               ax=map_axis, edge_color=color, width=1.5)
        nx.draw_networkx_nodes(patch, positions, nodelist=sorted(block), ax=map_axis, node_color=color,
                               node_size=15, linewidths=0.2, edgecolors="white")
    map_axis.set_title("(a) Two heavy-hex cells")
    map_axis.set_aspect("equal", adjustable="datalim")
    map_axis.axis("off")
    core = [
        ("gain_ratio", "Gain blocks", "#2755a0", "-"),
        ("mincut_ratio", "Min-cut lower", "#756b7c", ":"),
        ("partition_removal_ratio", "Partition lower", "#ae5726", "--"),
        ("decoder_lower_ratio", "Decoder lower", "#111111", (0, (3, 1, 1, 1))),
    ]
    plot_series(patch_axis, patch_rows, core + [
        ("weak_asymptote", "Quadratic asymptote", "#767676", (0, (6, 2))),
        ("exact_ratio", "Global optimum", "#257a65", "-."),
    ])
    plot_series(chip_axis, chip_rows, core)
    patch_axis.set(title="(b) 21-qubit patch", ylabel=r"PEC ratio $\Gamma/\Gamma_{\rm ind}$")
    chip_axis.set_title("(c) 127-qubit layout")
    for axis in (patch_axis, chip_axis):
        axis.set_xticks([0, 0.025, 0.05, 0.075, 0.1])
    save_figure(figure, "heavy_hex_bounds.pdf")


def plot_scaling(rows, timing):
    figure, (cost, elapsed) = plt.subplots(1, 2, figsize=(7.1, 2.55), layout="constrained")
    variants = [
        ("gain", "Gain-guided", "#2755a0", "o"),
        ("largest_first", "Largest-first tie-break", "#ae5726", "x"),
        ("cell_seeded", "Cell-seeded", "#257a65", "s"),
    ]
    for name, label, color, marker in variants:
        subset = [row for row in rows if row["variant"] == name]
        cost.plot([row["cap"] for row in subset], [row["overhead_ratio"] for row in subset],
                  label=label, color=color, marker=marker, markersize=4, linewidth=1.2)
        subset = [row for row in timing if row["variant"] == name]
        if subset:
            elapsed.plot([row["cap"] for row in subset], [1000 * row["seconds"] for row in subset],
                         label=label, color=color, marker=marker, markersize=4, linewidth=1.2)
    cost.set(title="(a) Sampling cost", ylabel=r"PEC ratio $\Gamma/\Gamma_{\rm ind}$", yscale="log")
    elapsed.set(title="(b) Serial preprocessing", ylabel="Elapsed time (ms)")
    for axis in (cost, elapsed):
        axis.set(xlabel=r"Block cap $b$", xticks=CAPS)
        axis.legend(loc="best", frameon=False, handlelength=1.7)
        axis.grid(axis="y", color="#e1e1e1", linewidth=0.5)
        axis.spines[["top", "right"]].set_visible(False)
    save_figure(figure, "heavy_hex_scaling.pdf")


def plot_heterogeneity(patch_rows, chip_rows):
    figure, (patch_axis, chip_axis) = plt.subplots(1, 2, figsize=(7.1, 2.6), layout="constrained")
    algorithms = [
        ("cardinality_ratio", "Cardinality matching", "#ae5726", "--"),
        ("weighted_ratio", "Weighted matching", "#77528f", ":"),
        ("gain_ratio", "Gain blocks", "#2755a0", "-"),
    ]
    plot_series(patch_axis, patch_rows, algorithms + [
        ("independent", "Independent PEC", "#737373", (0, (6, 2))),
        ("exact_ratio", "Global optimum", "#257a65", "-."),
    ], absolute=True)
    plot_series(chip_axis, chip_rows, algorithms)
    patch_axis.set(title="(a) 21-qubit patch", ylabel=r"PEC overhead factor $\Gamma$")
    chip_axis.set(title="(b) 127-qubit layout", ylabel=r"PEC ratio $\Gamma/\Gamma_{\rm ind}$")
    save_figure(figure, "heavy_hex_heterogeneity.pdf")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retime", action="store_true", help="refresh archived timings")
    options = parser.parse_args()
    plt.rcParams.update({
        "font.family": "serif", "font.size": 8, "mathtext.fontset": "cm",
        "pdf.fonttype": 42, "axes.linewidth": 0.65,
    })
    graph, patch, cells, positions = read_layout()
    uniform = rate_maps(graph)
    heterogeneous = rate_maps(graph, heterogeneous=True)
    axis_values = sorted({i / 1000 for i in range(0, 101, 4)} | {0.005, 0.01, 0.02, 0.05})
    uniform_patch, blocks = benchmark(patch, *uniform, "uniform", axis_values, positions)
    uniform_chip, _ = benchmark(graph, *uniform, "uniform", axis_values, positions)
    varied_patch, _ = benchmark(patch, *heterogeneous, "heterogeneous", axis_values, positions)
    varied_chip, _ = benchmark(graph, *heterogeneous, "heterogeneous", axis_values, positions)
    cap_scan, timing = cost_scan(graph, cells, *uniform)
    write_rows("heavy_hex_curves.csv", uniform_patch + uniform_chip + varied_patch + varied_chip)
    write_rows("heavy_hex_caps.csv", cap_scan)
    timing_file = HERE / "heavy_hex_timing.csv"
    if options.retime or not timing_file.exists():
        write_rows(timing_file.name, timing)
    else:
        with timing_file.open(encoding="utf-8", newline="") as source:
            timing = [
                {"cap": int(row["cap"]), "variant": row["variant"],
                 "seconds": float(row["seconds"]), "runs": int(row["runs"])}
                for row in csv.DictReader(source)
            ]
    h, j = heterogeneous
    rate_rows = [{"term": "Z", "u": v, "v": None, "rate_multiplier": value / WEIGHT_SCALE}
                 for v, value in h.items()]
    rate_rows += [{"term": "ZZ", "u": u, "v": v, "rate_multiplier": value / WEIGHT_SCALE}
                  for (u, v), value in j.items()]
    write_rows("heavy_hex_heterogeneous_rates.csv", rate_rows)
    plot_bounds(patch, positions, blocks, uniform_patch, uniform_chip)
    plot_scaling(cap_scan, timing)
    plot_heterogeneity([row for row in varied_patch if row["rate"] <= 0.06],
                       [row for row in varied_chip if row["rate"] <= 0.06])
    for row in cap_scan:
        print(row)
    for rows in (uniform_patch, uniform_chip, varied_patch, varied_chip):
        print(next(row for row in rows if row["rate"] == REFERENCE_RATE))


if __name__ == "__main__":
    main()
