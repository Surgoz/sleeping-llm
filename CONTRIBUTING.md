# Contributing to Project Sleeping LLM

Thank you for considering a contribution. **Neuroscientists, clinicians, computational neuroscientists and mechanistic-interpretability researchers are especially welcome**, including people who want to challenge the project's methods.

## What this project is (and is not)

Project Sleeping LLM is an open-source, *in-silico* testbed that applies controlled lesions and impulses to transformer language models (residual-stream damping, attention interventions, steering, activation patching) and measures how the model's internal states respond. Working paper: [Zenodo DOI 10.5281/zenodo.23536600](https://doi.org/10.5281/zenodo.23536600).

Please follow the framing in [`docs/METRIC_REFRAME.md`](docs/METRIC_REFRAME.md):

- The adapted index `PCI_LLM` is a **descriptive, reproducible Lempel-Ziv complexity of the paired impulse-evoked (layer × token) pattern**.
- It is **not** claimed to measure information integration or consciousness, and it is **not** a coma/awakening marker. The earlier consciousness-proxy interpretation was **retracted**: with the corrected paired measurement the score moves in the opposite direction on GPT-2, Qwen2.5-0.5B and Qwen2.5-1.5B.
- The project does not claim that an LLM is a brain or that it is sentient.

Every claim, with its evidence and status, is tracked in the claim ledger [`CLAIMS.md`](CLAIMS.md).

## Set up

```bash
git clone https://github.com/epilefelipe/sleeping-llm.git
cd sleeping-llm
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python quickstart_demo.py
```

Python 3.10+ is supported. A short map of the code is in [`map/AGENTS.md`](map/AGENTS.md).

## Run the tests

```bash
pip install pytest
pytest tests
```

The suite runs on CPU with small, randomly initialized models, so no model download is needed. A GitHub Actions workflow running the same command on CPU is proposed in [#10](https://github.com/epilefelipe/sleeping-llm/issues/10); it is not in place yet.

## Run one experiment

A small paired-measurement reproduction on GPT-2 and Qwen2.5-0.5B:

```bash
python experiments/17_paired_pci_reproduction.py
```

For larger models, CPU runs and Colab, see [`docs/RUNNING_LARGER_MODELS.md`](docs/RUNNING_LARGER_MODELS.md) and [`notebooks/comabench_colab.ipynb`](notebooks/comabench_colab.ipynb). Results are written to `experiments/results/`.

## Where to start

- Small, self-contained tasks: [good first issues](https://github.com/epilefelipe/sleeping-llm/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22)
- Tasks looking for extra hands: [help wanted](https://github.com/epilefelipe/sleeping-llm/issues?q=is%3Aissue+is%3Aopen+label%3A%22help+wanted%22)
- Open scientific questions: [research](https://github.com/epilefelipe/sleeping-llm/issues?q=is%3Aissue+is%3Aopen+label%3Aresearch)
- Tests, CI and tooling: [infra](https://github.com/epilefelipe/sleeping-llm/issues?q=is%3Aissue+is%3Aopen+label%3Ainfra)
- Longer-term plan: [`docs/ROADMAP_AND_ISSUES.md`](docs/ROADMAP_AND_ISSUES.md)

If you want to work on an issue, leave a comment on it so nobody duplicates the work.

## Research standards

- **Claim ledger.** If your change supports, weakens, retracts or adds a scientific claim, update [`CLAIMS.md`](CLAIMS.md) in the same pull request.
- **Fixed seeds.** Set and record the seeds (Python, NumPy, PyTorch) so runs and tests are reproducible.
- **Results records.** Save machine-readable results under `experiments/results/` and record the model, device, dtype, library versions and commit. Do not overwrite historical result files.
- **Honest wording.** Report negative results. Do not describe `PCI_LLM` as a consciousness or integration measure unless the revival criteria in `docs/METRIC_REFRAME.md` are met.
- **Historical results.** Results produced with the old, unmatched contrast (experiments 03/04 before PR #1) are historical; label them as such rather than mixing them with paired results.

## How to propose changes

1. Fork the repository and create a branch: `git checkout -b feat/your-feature-name`
2. Make your change, add or update tests, and run `pytest tests`.
3. Commit with conventional commits (e.g. `fix: seed Sleeping Beauty test`).
4. Open a pull request explaining the motivation, the files changed, and the test or experiment output.

## License and authorship

- Code: **MIT License**.
- Whitepaper and theoretical material: **CC-BY-4.0**.
- Contributors are credited in the README. Substantial scientific contributions may be invited to co-author future preprints and grant applications.

## Contributors

- Felipe Abarzua ([@epilefelipe](https://github.com/epilefelipe)), project lead and maintainer.
- Haoyang Su (Fudan University), [PR #1](https://github.com/epilefelipe/sleeping-llm/pull/1): paired perturbation baselines under active interventions.

## Contact

- Project lead: Felipe Antonio Abarzua Herrera
- Technical questions and proposals: open a GitHub issue on this repository.
