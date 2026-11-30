"""Verify inverse-channel, odd-girth, and local-fusion formulas on small graphs.

Run with Python 3.10 or newer. Uses only the standard library.
"""

from fractions import Fraction
from itertools import combinations, product
from math import prod


def cut_weight(label, edges):
    return sum(weight for u, v, weight in edges if (label >> u ^ label >> v) & 1)


def inverse_walsh(n, edges, base=2):
    return walsh_values([base ** cut_weight(label, edges) for label in range(1 << n)])


def walsh_values(values):
    return [
        Fraction(
            sum((-1) ** ((label & syndrome).bit_count() % 2) * value
                for label, value in enumerate(values)),
            len(values),
        )
        for syndrome in range(len(values))
    ]


def edge_subsets(edges):
    for choices in product((False, True), repeat=len(edges)):
        syndrome = 0
        mask = 0
        for i, ((u, v, _), selected) in enumerate(zip(edges, choices)):
            if selected:
                syndrome ^= (1 << u) | (1 << v)
                mask |= 1 << i
        yield choices, syndrome, mask


def inverse_edges(n, edges, subsets, base=2):
    numerators = [0] * (1 << n)
    for choices, syndrome, _ in subsets:
        numerators[syndrome] += prod(
            1 - base ** weight if selected else 1 + base ** weight
            for selected, (_, _, weight) in zip(choices, edges)
        )
    return [Fraction(value, 1 << len(edges)) for value in numerators]


def verify_leading_order(n, edges, subsets):
    # For each parity, find the first nonzero term of its probability.
    # A set of k faults contributes t**k times its edge-weight product.
    max_order = len(edges) + 1
    first = [[(max_order, 0), (max_order, 0)] for _ in range(1 << n)]
    odd_cycles = []
    for choices, syndrome, mask in subsets:
        order = mask.bit_count()
        parity = order % 2
        if syndrome == 0 and parity:
            odd_cycles.append(mask)
        coefficient = prod(
            weight for selected, (_, _, weight) in zip(choices, edges) if selected
        )
        old_order, old_coefficient = first[syndrome][parity]
        if order < old_order:
            first[syndrome][parity] = (order, coefficient)
        elif order == old_order:
            first[syndrome][parity] = (order, old_coefficient + coefficient)

    # The less likely parity has the larger leading order.
    smaller_parities = [max(even, odd) for even, odd in first]
    actual_order = min(order for order, _ in smaller_parities)
    actual_coefficient = 2 * sum(
        coefficient for order, coefficient in smaller_parities if order == actual_order
    )
    if not odd_cycles:
        assert (actual_order, actual_coefficient) == (max_order, 0)
        return None

    # A minimum-size odd boundary-zero subgraph is a shortest odd cycle.
    girth = min(mask.bit_count() for mask in odd_cycles)
    predicted_order = (girth + 1) // 2
    shortest = [mask for mask in odd_cycles if mask.bit_count() == girth]
    contained = set()
    for cycle in shortest:
        indices = [i for i in range(len(edges)) if cycle & (1 << i)]
        contained.update(combinations(indices, predicted_order))
    predicted_coefficient = 2 * sum(prod(edges[i][2] for i in subset) for subset in contained)
    assert (actual_order, actual_coefficient) == (predicted_order, predicted_coefficient)
    return girth, actual_order, actual_coefficient, len(contained)


def connected_components(n, edges):
    roots = list(range(n))
    for u, v, _ in edges:
        if roots[u] != roots[v]:
            old, new = roots[v], roots[u]
            roots = [new if root == old else root for root in roots]
    return len(set(roots))


def verify_strong_limit(cuts, rank):
    maximum = max(cuts)
    maximizers = [label for label, weight in enumerate(cuts) if weight == maximum]
    prefactor = sum(map(abs, walsh_values([weight == maximum for weight in cuts])))
    subspace = {label ^ maximizers[0] for label in maximizers}
    affine = all((left ^ right) in subspace for left, right in combinations(subspace, 2))
    assert (prefactor == 1) == affine
    if rank and len(maximizers) == len(cuts) >> rank:
        # The next distinct cut is at least one unit smaller. At this base,
        # the sum of the subleading modes is less than the leading magnitude.
        base = 1 << rank
        assert sum(map(abs, walsh_values([base**weight for weight in cuts]))) == base**maximum


def verify(n, edges, base=2):
    subsets = list(edge_subsets(edges))
    walsh = inverse_walsh(n, edges, base)
    assert walsh == inverse_edges(n, edges, subsets, base)
    gamma = sum(map(abs, walsh))
    total = sum(weight for _, _, weight in edges)
    cuts = [cut_weight(label, edges) for label in range(1 << n)]
    maximum_cut = max(cuts)
    rank = n - connected_components(n, edges)
    assert base ** maximum_cut <= gamma <= base ** total
    assert gamma ** 2 <= (1 << rank) * base ** (2 * maximum_cut)
    onset = verify_leading_order(n, edges, subsets)
    assert (gamma == base ** total) == (onset is None)
    assert (maximum_cut == total) == (onset is None)
    verify_strong_limit(cuts, rank)
    return gamma, onset


def unit_edges(pairs):
    return [(u, v, 1) for u, v in pairs]


def inverse_generators(generators, base):
    """Convolve Pauli labels directly, without graph incidence or a transform."""
    coefficients = {0: Fraction(1)}
    for generator, rate in generators:
        power = base**rate
        remain, flip = Fraction(1 + power, 2), Fraction(1 - power, 2)
        updated = {}
        for label, coefficient in coefficients.items():
            updated[label] = updated.get(label, 0) + remain * coefficient
            shifted = label ^ generator
            updated[shifted] = updated.get(shifted, 0) + flip * coefficient
        coefficients = updated
    return coefficients


def triangle_cost(left, right, edge, base):
    spectrum = [base**(left + right), base**(left + edge), base**(right + edge)]
    return max(max(spectrum), Fraction(sum(spectrum) - 1, 2))


def best_matching(generators, rates, edges, base):
    """Use exact rational products to avoid rounding log weights on tiny graphs."""
    best_ratio, best_blocks = Fraction(1), []
    for _, _, edge_mask in edge_subsets(edges):
        covered = 0
        ratio = Fraction(1)
        blocks = []
        for index, (u, v, rate) in enumerate(edges):
            if not (edge_mask >> index) & 1:
                continue
            block = (1 << u) | (1 << v)
            if block & covered:
                break
            covered |= block
            cost = triangle_cost(rates[u], rates[v], rate, base)
            ratio *= Fraction(cost, base**(rates[u] + rates[v] + rate))
            blocks.append(block)
        else:
            if ratio < best_ratio:
                best_ratio, best_blocks = ratio, blocks
    covered = sum(best_blocks)
    best_blocks.extend(1 << v for v in range(len(rates)) if not (covered >> v) & 1)
    independent = base**sum(rate for _, rate in generators)
    return best_blocks, independent * best_ratio


def partition_cost(blocks, generators, base):
    cost = 1
    internal = set()
    for block in blocks:
        factors = [(label, rate) for label, rate in generators if label & block == label]
        internal.update(label for label, _ in factors)
        cost *= sum(map(abs, inverse_generators(factors, base).values()))
    return cost * base**sum(rate for label, rate in generators if label not in internal)


def verify_augmented(edges, rates, colors, base=2):
    n = len(rates)
    generators = [
        (1 << v, rate) for v, rate in enumerate(rates) if rate
    ] + [((1 << u) | (1 << v), rate) for u, v, rate in edges]
    augmented = edges + [(n, v, rate) for v, rate in enumerate(rates) if rate]
    subsets = list(edge_subsets(augmented))
    boundary_coeffs = inverse_edges(n + 1, augmented, subsets, base)
    pauli_coeffs = inverse_generators(generators, base)
    for label in range(1 << n):
        even_boundary = label | ((label.bit_count() % 2) << n)
        odd_boundary = even_boundary ^ (1 << n)
        assert boundary_coeffs[odd_boundary] == 0
        assert pauli_coeffs.get(label, 0) == boundary_coeffs[even_boundary]

    # The min-cut network uses the reference vertex as source and adds a sink.
    arcs = [
        (u, v, rate)
        for u_edge, v_edge, rate in edges
        for u, v in ((u_edge, v_edge), (v_edge, u_edge))
    ]
    for v, rate in enumerate(rates):
        arcs.append((v, n + 1, rate) if (colors >> v) & 1 else (n, v, rate))
    total = sum(rate for _, rate in generators)
    for y in range(1 << n):
        source_side = y | (1 << n)
        capacity = sum(
            rate for u, v, rate in arcs
            if (source_side >> u) & 1 and not (source_side >> v) & 1
        )
        assert capacity == total - cut_weight(y ^ colors, augmented)

    optimal = sum(map(abs, pauli_coeffs.values()))
    blocks, matched = best_matching(generators, rates, edges, base)
    assert matched == partition_cost(blocks, generators, base)
    assert optimal <= matched <= base**total
    if len(blocks) > 1:
        merged = [blocks[0] | blocks[1], *blocks[2:]]
        assert optimal <= partition_cost(merged, generators, base) <= matched

    # The triangle-free hardware has no non-reference triangles of its own.
    triangles = [(u, v, rate) for u, v, rate in edges if rates[u] and rates[v]]
    if triangles:
        coefficient = 2 * sum(
            rates[u] * rates[v] + rate * (rates[u] + rates[v])
            for u, v, rate in triangles
        )
        assert verify_leading_order(n + 1, augmented, subsets) == (
            3, 2, coefficient, 3 * len(triangles)
        )


def verify_mixed_noise():
    for base in (Fraction(17, 16), 2):
        for a, b, c in product(range(4), repeat=3):
            direct_cost = sum(map(abs, inverse_generators([(1, a), (2, b), (3, c)], base).values()))
            assert triangle_cost(a, b, c, base) == direct_cost
    print("Checked 128 weighted triangle formulas, including zero rates.")

    count = 0
    for n in range(1, 6):
        pairs = [(u, v) for u in range(n // 2) for v in range(n // 2, n)]
        colors = sum(1 << v for v in range(n // 2, n))
        rate_sets = [(0,) * n, (1,) * n, tuple((v + 1) * (v % 2) for v in range(n))]
        for choices in product((False, True), repeat=len(pairs)):
            edges = [(u, v, 1 + (u + 2 * v) % 3) for (u, v), use in zip(pairs, choices) if use]
            for rates in rate_sets:
                verify_augmented(edges, rates, colors)
                count += 1
    print(f"Checked {count} mixed-model cases for augmentation, min-cut, and local fusion.")


def main():
    count = 0
    for n in range(1, 6):
        pairs = list(combinations(range(n), 2))
        for choices in product((False, True), repeat=len(pairs)):
            verify(n, unit_edges(pair for pair, selected in zip(pairs, choices) if selected))
            count += 1
    print(f"Checked all {count} labelled simple graphs on one through five vertices.")

    triangle = [(0, 1), (1, 2), (2, 0)]
    pentagon = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0)]
    bowtie = triangle + [(0, 3), (3, 4), (4, 0)]
    joined = triangle + [(2, 3)] + [(u + 3, v + 3) for u, v in pentagon]
    diamond = triangle + [(1, 3), (3, 0)]
    theta = [(0, 2), (2, 1), (0, 3), (3, 1), (0, 4), (4, 5), (5, 1)]
    cases = [
        ("triangle", 3, unit_edges(triangle), Fraction(11, 2), (3, 2, 6, 3)),
        ("pentagon", 5, unit_edges(pentagon), Fraction(203, 8), (5, 3, 20, 10)),
        ("bowtie", 5, unit_edges(bowtie), Fraction(11, 2) ** 2, (3, 2, 12, 6)),
        ("cycles joined by bridge", 8, unit_edges(joined),
         2 * Fraction(11, 2) * Fraction(203, 8), (3, 2, 6, 3)),
        ("diamond", 4, unit_edges(diamond), Fraction(71, 4), (3, 2, 12, 6)),
        ("weighted triangle", 3, [(0, 1, 1), (1, 2, 2), (2, 0, 3)],
         Fraction(32), (3, 2, 22, 3)),
        ("theta", 6, unit_edges(theta), Fraction(1471, 16), (5, 3, 38, 19)),
    ]
    for name, n, edges, reference_gamma, reference_onset in cases:
        gamma, onset = verify(n, edges)
        assert (gamma, onset) == (reference_gamma, reference_onset)
        girth, order, coefficient, count = onset
        print(f"{name}: gamma={gamma}, odd girth={girth}, "
              f"onset={coefficient}*t^{order} from {count} distinct subsets")

    verify_mixed_noise()


if __name__ == "__main__":
    main()
