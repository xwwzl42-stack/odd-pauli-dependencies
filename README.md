# Odd Pauli Dependencies and the Cost of Quantum Error Cancellation

**H.T · ChatGPT · Gemini**

[Read the paper](paper/odd-pauli-dependencies.pdf) · [LaTeX source](reproduction/graph_pec_v4.tex) · [Cite this work](CITATION.cff) · [Community review](https://github.com/xwwzl42-stack/odd-pauli-dependencies/issues)

This open research release studies the sampling cost of probabilistic error cancellation for Pauli–Lindblad channels. It connects cancellations between signed inverse histories to odd binary dependencies, derives weak- and strong-noise laws, and uses local fusion to bound the cost on heavy-hex layouts.

The repository includes a certified 127-qubit dephasing benchmark, a full two-site Pauli matching benchmark, dense small-system checks, and circuit Monte Carlo. The heavy-hex connectivity comes from IBM's archived FakeSherbrooke configuration. All benchmark noise rates are synthetic.

## Reproduce

Use Python 3.13. Install Tectonic or a TeX distribution with latexmk to rebuild the paper.

```sh
python -m pip install -r requirements.txt
python reproduction/reproduce.py
```

Use `--data-only` for the computations, data tables and plots. Use `--retime` to collect new timing measurements. The default run uses the archived timings. The compiled LaTeX output is `reproduction/graph_pec_v4.pdf`. The [reproduction notes](reproduction/README.md) describe the checks, file hashes, and upstream data.

| Path | Contents |
| --- | --- |
| [paper/](paper/) | PDF for reading and citation |
| [reproduction/](reproduction/) | LaTeX, scripts, pinned topology, result tables, and vector figures |
| [CONTRIBUTING.md](CONTRIBUTING.md) | How to report a reproduction or propose a correction |

## Community review

Use [GitHub Issues](https://github.com/xwwzl42-stack/odd-pauli-dependencies/issues) to share reproduction results, ask technical questions, or identify errors. Use [pull requests](https://github.com/xwwzl42-stack/odd-pauli-dependencies/pulls) to propose changes to the manuscript, code, or data.

H.T is the human author and repository maintainer. ChatGPT contributed to theory, implementation, verification, figures, and drafting through OpenAI Codex. Gemini contributed manuscript reviews and revision suggestions.

## Licenses

Project software is available under the [MIT License](LICENSE). The manuscript and project-generated figures and data are available under [CC BY 4.0](LICENSE-MANUSCRIPT.md). The upstream-derived [FakeSherbrooke topology](reproduction/heavy_hex_topology.json) retains its [Apache-2.0 attribution and license](reproduction/TOPOLOGY-LICENSE.txt).
