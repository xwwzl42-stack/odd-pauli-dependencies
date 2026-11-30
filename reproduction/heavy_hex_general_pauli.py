"""Compare full two-qubit fusion with site-only fusion on the heavy-hex layout."""

import csv
import json
import random
from itertools import product
from math import exp, fsum, log, prod
from pathlib import Path
from time import perf_counter

import networkx as nx
import numpy as np

from general_pauli import inverse_coefficients, label, signed_convolution, word_for


HERE = Path(__file__).resolve().parent
AXES = ("X", "Y", "Z")
PAIR_AXES = tuple(a + b for a, b in product(AXES, repeat=2))
MODELS = ("Z-biased", "Heterogeneous anisotropic", "Isotropic")
TIMES = (0.005, 0.01)
SEED = 704321
FLOW_SCALE = 10**12


def normalize(weights, total=1.0):
    mass = fsum(weights)
    return tuple(total * weight / mass for weight in weights)


def synthetic_rates(graph, model):
    """Use the same total rate mass on vertices and edges in each model."""
    vertices, edges = sorted(graph), sorted(tuple(sorted(edge)) for edge in graph.edges)
    rng = random.Random(SEED)

    def dispersed_totals(size, sigma):
        values = [min(4.0, max(0.25, exp(rng.gauss(0.0, sigma)))) for _ in range(size)]
        return normalize(values, size)

    if model == "Heterogeneous anisotropic":
        vertex_totals = dispersed_totals(len(vertices), 0.65)
        edge_totals = dispersed_totals(len(edges), 0.90)
        vertex_shape = (0.5, 0.8, 1.7)
        edge_shape = (0.8, 0.3, 0.5, 0.3, 0.9, 0.5, 0.5, 0.5, 1.7)

        def distribute(shape, total):
            return normalize(tuple(a * rng.uniform(0.45, 1.55) for a in shape), total)
    else:
        vertex_totals = [1.0] * len(vertices)
        edge_totals = [1.0] * len(edges)
        vertex_shape = (0.08, 0.08, 1.0) if model == "Z-biased" else (1.0,) * 3
        edge_shape = (0.08,) * 8 + (1.0,) if model == "Z-biased" else (1.0,) * 9
        distribute = normalize

    sites = {
        vertex: distribute(vertex_shape, total)
        for vertex, total in zip(vertices, vertex_totals)
    }
    pairs = {
        edge: distribute(edge_shape, total) for edge, total in zip(edges, edge_totals)
    }
    assert all(w > 0 for rates in (*sites.values(), *pairs.values()) for w in rates)
    assert abs(fsum(fsum(w) for w in sites.values()) - len(vertices)) < 1e-12
    assert abs(fsum(fsum(w) for w in pairs.values()) - len(edges)) < 1e-12
    return sites, pairs


def generator_list(vertices, sites, pairs):
    """Encode all generators with support inside a specified block."""
    n = len(vertices)
    positions = {vertex: index for index, vertex in enumerate(vertices)}

    def embed(support, axes):
        word = ["I"] * n
        for vertex, axis in zip(support, axes):
            word[positions[vertex]] = axis
        return label(word)

    terms = [
        (embed((v,), axis), rate)
        for v in vertices for axis, rate in zip(AXES, sites[v])
    ]
    for edge, rates in pairs.items():
        if all(vertex in positions for vertex in edge):
            terms.extend((embed(edge, word), w) for word, w in zip(PAIR_AXES, rates))
    return terms


def characteristic_cost(generators, qubits, time):
    coefficients = inverse_coefficients(generators, qubits, time)
    direct = signed_convolution(generators, qubits, time)
    np.testing.assert_allclose(coefficients, direct, rtol=0, atol=2e-14)
    return float(np.abs(coefficients).sum())


def local_costs(graph, sites, pairs, time):
    local_logs = {
        v: log(characteristic_cost(generator_list((v,), sites, pairs), 1, time))
        for v in graph
    }
    pair_logs = {edge: 2 * time * fsum(w) for edge, w in pairs.items()}
    gains = {}
    for u, v in sorted(pairs):
        generators = generator_list((u, v), sites, pairs)
        assert len(generators) == len({p for p, _ in generators}) == 15
        fused = log(characteristic_cost(generators, 2, time))
        gain = local_logs[u] + local_logs[v] + pair_logs[u, v] - fused
        assert gain >= -2e-14
        gains[u, v] = max(0.0, gain)
    return fsum(local_logs.values()) + fsum(pair_logs.values()), gains


def optimal_matching(graph, gains):
    weighted = nx.Graph()
    weighted.add_nodes_from(sorted(graph))
    weighted.add_weighted_edges_from((u, v, gain) for (u, v), gain in sorted(gains.items()))
    matching = sorted(tuple(sorted(edge)) for edge in nx.max_weight_matching(weighted))
    optimum = fsum(gains[edge] for edge in matching)

    # Independently solve bipartite matching as integer min-cost flow. A left
    # vertex may flow directly to the sink when no match is advantageous.
    partition = nx.algorithms.bipartite.color(graph)
    left = [v for v in sorted(graph) if partition[v] == 0]
    right = [v for v in sorted(graph) if partition[v] == 1]
    flow = nx.DiGraph()
    source, sink = max(graph) + 1, max(graph) + 2
    flow.add_node(source, demand=-len(left))
    flow.add_node(sink, demand=len(left))
    for u in left:
        flow.add_edge(source, u, capacity=1, weight=0)
        flow.add_edge(u, sink, capacity=1, weight=0)
    for v in right:
        flow.add_edge(v, sink, capacity=1, weight=0)
    for (u, v), gain in sorted(gains.items()):
        if partition[u] == 1:
            u, v = v, u
        flow.add_edge(u, v, capacity=1, weight=-round(FLOW_SCALE * gain))
    flow_optimum = -nx.min_cost_flow_cost(flow) / FLOW_SCALE
    # Rounding each edge changes any feasible objective by at most this bound.
    assert abs(optimum - flow_optimum) <= min(len(left), len(right)) / (2 * FLOW_SCALE) + 2e-14
    return matching, optimum


def xor_convolve(left, right):
    positions = np.arange(len(left))
    result = np.zeros_like(left)
    for position, coefficient in enumerate(right):
        if coefficient:
            result += coefficient * left[positions ^ position]
    return result


def convolution_cost_check(graph, sites, pairs, time, matching, expected_norm):
    """Independently expand sampled blocks and check the full small inverse."""
    qubits = len(graph)
    blocks = list(matching)
    covered = {vertex for edge in matching for vertex in edge}
    blocks.extend((vertex,) for vertex in graph if vertex not in covered)
    full = np.zeros(4**qubits)
    full[0] = 1
    group_norms = []
    for block in blocks:
        terms = generator_list(block, sites, pairs)
        compact = signed_convolution(terms, len(block), time)
        group_norms.append(float(np.abs(compact).sum()))
        embedded = np.zeros_like(full)
        for index, coefficient in enumerate(compact):
            word = ["I"] * qubits
            for vertex, axis in zip(block, word_for(index, len(block))):
                word[vertex] = axis
            embedded[label(word)] = coefficient
        full = xor_convolve(full, embedded)
    for (u, v), values in pairs.items():
        if (u, v) in matching:
            continue
        for pair_word, rate in zip(PAIR_AXES, values):
            word = ["I"] * qubits
            word[u], word[v] = pair_word
            factor = signed_convolution([(label(word), rate)], qubits, time)
            group_norms.append(float(np.abs(factor).sum()))
            full = xor_convolve(full, factor)
    direct = signed_convolution(generator_list(tuple(graph), sites, pairs), qubits, time)
    np.testing.assert_allclose(full, direct, rtol=0, atol=2e-14)
    np.testing.assert_allclose(prod(group_norms), expected_norm, rtol=2e-14, atol=2e-14)
    assert float(np.abs(direct).sum()) <= expected_norm + 2e-14
    if len(graph) == 2 and matching:
        np.testing.assert_allclose(np.abs(direct).sum(), expected_norm, rtol=2e-14)


def verify_small_instances():
    for n, model, time in product((2, 3), MODELS, (*TIMES, 0.05)):
        graph = nx.path_graph(n)
        sites, pairs = synthetic_rates(graph, model)
        baseline_log, gains = local_costs(graph, sites, pairs, time)
        matching, optimum = optimal_matching(graph, gains)
        # The only possible nonempty matching in either path uses one edge.
        assert abs(optimum - max(gains.values())) < 2e-14
        convolution_cost_check(graph, sites, pairs, time, [], exp(baseline_log))
        convolution_cost_check(graph, sites, pairs, time, matching, exp(baseline_log - optimum))
    print("Verified site and matched costs by direct Pauli convolution on 18 small instances.")


def benchmark():
    topology = json.loads((HERE / "heavy_hex_topology.json").read_text(encoding="utf-8"))
    graph = nx.Graph()
    graph.add_nodes_from(range(topology["n_qubits"]))
    graph.add_edges_from(sorted(tuple(sorted(edge)) for edge in topology["edges"]))
    assert (len(graph), graph.number_of_edges()) == (127, 144)
    assert nx.is_bipartite(graph) and nx.is_connected(graph)
    summary, rate_rows = [], []
    start = perf_counter()
    for model in MODELS:
        sites, pairs = synthetic_rates(graph, model)
        site_rate = fsum(fsum(row) for row in sites.values())
        pair_rate = fsum(fsum(row) for row in pairs.values())
        for u, values in sites.items():
            rate_rows.extend((model, u, "", axis, rate) for axis, rate in zip(AXES, values))
        for (u, v), values in pairs.items():
            rate_rows.extend((model, u, v, axis, rate) for axis, rate in zip(PAIR_AXES, values))
        for time in TIMES:
            local_log, gains = local_costs(graph, sites, pairs, time)
            matching, improvement = optimal_matching(graph, gains)
            independent_log = 2 * time * (site_rate + pair_rate)
            summary.append({
                "model": model,
                "t": time,
                "matched_edges": len(matching),
                "gamma_ind_squared": exp(2 * independent_log),
                "gamma_one_qubit_squared": exp(2 * local_log),
                "gamma_matching_squared": exp(2 * (local_log - improvement)),
                "one_qubit_over_independent": exp(2 * (local_log - independent_log)),
                "matching_over_one_qubit": exp(-2 * improvement),
                "matching": " ".join(f"{u}-{v}" for u, v in matching),
            })
    elapsed_ms = 1000 * (perf_counter() - start)
    with (HERE / "heavy_hex_general_pauli.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    with (HERE / "heavy_hex_general_pauli_rates.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("model", "u", "v", "pauli", "rate"))
        writer.writerows(rate_rows)
    for row in summary:
        print({key: value for key, value in row.items() if key != "matching"})
    print(f"Full-layout sweep and independent numerical cross-checks: {elapsed_ms:.1f} ms.")


if __name__ == "__main__":
    verify_small_instances()
    benchmark()
