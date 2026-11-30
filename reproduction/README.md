# Odd Pauli Dependencies and the Cost of Quantum Error Cancellation

## Reproduction

From the extracted source directory, install the numerical dependencies for Python 3.13 and run the reproduction entry point.

    python -m pip install numpy==2.5.5 networkx==3.7 matplotlib==3.11.2
    python reproduce.py

The script runs the mathematical and numerical checks, regenerates figures and tables, and builds the manuscript with Tectonic or latexmk. Use `--data-only` to skip LaTeX or `--retime` to refresh the heavy-hex wall-clock timings. The default rebuild reuses the archived timing observations. All deterministic result tables and the TeX definitions for the revised manuscript numbers are regenerated. A LaTeX-only build can use `tectonic -X compile graph_pec_v4.tex`, since the vector figures and generated data are included.

SHA256SUMS lists the hashes of the source, data, and figure files in the archive.

## Revision history

The v3 to v4 revision corrects the ladder-state description, prints complete bibliography titles, removes internal labels from the manuscript and graphics, and unifies the Monte Carlo and heavy-hex figure styles. The preparation angles and Clifford rates come from the simulation module, and the updated dephasing gap and partition provenance come from the benchmark tables. A new general-Pauli benchmark on the full heavy-hex layout uses every single-site and pair axis, exact sixteen-mode costs, and maximum-weight matching. The cost and rate CSVs include the selected edges and all realized positive rates, with an independent flow check and explicit XOR convolution on small instances.

The preceding v2 to v3 revision introduced the following methods.

| Review item | v3 response |
| --- | --- |
| General sparse Pauli–Lindblad noise | Binary generator and symplectic-character formulation. Theorems cover odd kernel words, weak noise, the strong-noise exponent and prefactor. The two-qubit benchmark isolates the increment beyond one-qubit fusion for all 15 generators. |
| Independent validation | Graph checks retain the v2 exact-rational suite. Dense complex matrix exponentiation and normalized Choi calculations verify one- to three-qubit mixed-Pauli cases, and a separate five-term mixed-basis case verifies cubic onset. |
| Heavy-hex partition, scaling and bounds | The cap-eight merge eliminates singleton blocks and retains 104 of 144 edges. The cap sweep includes 2, 4, 6, 8, 12, 16 and compares seeded cells at 12 and 16. A parity decoder matches the exact quadratic term on triangle-free graphs with positive local rates. A partition-removal bound is also included. |
| Nonuniform rates, circuits and operating range | The topology is from the public hardware snapshot. Rates are heterogeneous synthetic inputs with a fixed seed. Absolute and relative costs are both plotted. A 10-qubit ladder tests Born-shot means, variance, and MSE under modeled noise and calibration perturbations. |
| Calibration and noisy corrections | Exact decompositions of a fixed learned inverse have identical bias with ideal corrections. The paper derives the variance and MSE difference, and gives a distinct worst-case bound for branch implementation errors. The 127-qubit uniform depth example in the review gives an independent overhead near \(10^{47}\). The smaller patch comparison uses the same independent baseline for layerwise and commuting aggregation. |
| Clifford propagation | An explicit four-qubit circuit tests both propagation and block recovery against a 256-dimensional Liouville representation. |
| Manuscript format | APS REVTeX research-article layout, a provisional Independent Researcher author line for H.T, and AI disclosure in the end matter. Prior v2 results reappear in the general theorems, dephasing specialization, and appendices. |

## Data and references

- The topology JSON records the raw configuration SHA-256, IBM Runtime 0.44.0 commit, physical edge list, patch, coordinates, and Apache-2.0 attribution. TOPOLOGY-LICENSE.txt is the upstream license. [Pinned FakeSherbrooke source](https://github.com/Qiskit/qiskit-ibm-runtime/blob/4df6471790a68ab87a40b66c1b9e0cae7c95b9a3/qiskit_ibm_runtime/fake_provider/backends/sherbrooke/conf_sherbrooke.json)
- The heterogeneous rates CSV records every rate multiplier. The heavy-hex cap and curve tables are deterministic. Wall-clock timings have a separate CSV. The full-layout optimum column is intentionally blank.
- The general Pauli, heavy-hex general Pauli, PEC Monte Carlo, and Clifford propagation tables contain the benchmark data behind the pair-fusion and circuit sections. The Monte Carlo program samples circuit outcomes, channel noise, signed branches, and optional correction errors. It reports both conditional predictions and empirical results.
- The bibliography reuses the audited v2 entries. The new scholarly citation is the arXiv preprint on locality and mitigation, cited for the light-cone argument. The prior fusion and propagation mechanism is credited to Scheiber, Haubenwallner, and Heller. [Tran, Sharma, and Temme](https://arxiv.org/abs/2303.06496) · [Scheiber, Haubenwallner, and Heller](https://doi.org/10.22331/q-2025-08-29-1840)
