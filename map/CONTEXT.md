# System map — how to walk it

This folder is a **map of the `sleeping-llm` tree**, not a second spec. The source of truth is `src/`, `experiments/` and `scripts/`; every card cites that code with `path:line`. The map answers two questions: *what is this noun* and *what else moves if I change it*.

One job: help a later agent or a person answer "where do I go to understand X" and "what would a change hit" without reading the whole repo.

## How to walk

1. Open [AGENTS.md](AGENTS.md). It routes by task in one hop.
2. For a noun, open its card under [objects/](objects/CONTEXT.md). The card cites source and gives a first-order waterfall.
3. For a movement, open its card under [processes/](processes/CONTEXT.md).
4. Before changing something, read [effects/CONTEXT.md](effects/CONTEXT.md): "if you are changing X, open these cards."
5. Product language and code names often differ. Stated once below; the card is the home.

## The three universes

- **live** — in force. Implement and cite against it. (`src/`, `tests/`, `experiments/` 17–26, `docs/REPORT_EXP17_23.md`, `leaderboard/`.)
- **leftover** — still present, no longer the main path. Experiments 01–16 and reports 03/04 are superseded by the paired/corrected suite. Touch only if that path is in scope.
- **ghost** — named or filed, not wired. The repo itself flags these in `README.md:11` (warning block): the old *autonomous homeostatic recovery* claim (cancels damping by construction, EXP-18), the *"97.5%" activation-patching* result (used the healthy model's oracle states), and the pre-correction PCI (included the lesion effect; corrected in EXP-17). Do **not** implement against these; read `docs/REPORT_EXP17_23.md` for the correction.

## Name collisions (state both once)

- **coma** = the `src/coma/` package (lesion hooks + stress + validity) *and* the biological condition the project models. Code noun vs. domain noun.
- **PCI** = Casali's clinical Perturbational Complexity Index vs. `PCI_LLM`, the adapted in-silico metric. The adapted one is `src/metrics/pci.py`; the paired/corrected measurement is `src/metrics/evoked.py`.
- **"Sleeping LLM"** = the project name, not the Sleeping-Beauty epistemology (`src/epistemology/`).
- **recovery / awakening** = intervention operators in `src/awakening/`; not a claim that they work (see ghost above).

## Out of scope for this map

- Data and weights: `.venv/`, `experiments/results/*.json` (62 run records), model caches. The map cites the scripts that produce them, not the artifacts.
- `brain/` theory notes are linked, not duplicated: they hold the scientific rationale (`brain/theories/`), a different artifact from this code map.
