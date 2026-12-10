# sleeping-llm — System map

A walkable map of the `sleeping-llm` research codebase: the nouns (types/modules) and verbs (movements) a later agent needs before editing, with change-impact waterfalls. The map cites `src/`; it never replaces it.

## Where things live

| Folder | What it holds |
|---|---|
| [objects/](objects/CONTEXT.md) | the nouns, one card per cluster, citing `src/` |
| [processes/](processes/CONTEXT.md) | the movements: how a run goes from model to saved record |
| [effects/](effects/CONTEXT.md) | "if you change X, open these cards" (change-impact index) |
| `_meta/schema.md` | card types, labels, naming |
| `_templates/` | blank object / process starters |
| `_tools/` | `links.py` (check links), `index.py` (regenerate indexes) |

## Route by what you need

| If you want to… | Go to | Then stop at |
|---|---|---|
| understand a module/type | its cluster card in [objects/](objects/CONTEXT.md) | the card's *If you change this* |
| see how a run executes | [processes/](processes/CONTEXT.md) | the process card's steps |
| change code safely | [effects/CONTEXT.md](effects/CONTEXT.md) | the listed cards + *Does not hit* |
| know which results still hold | [CONTEXT.md](CONTEXT.md) § universes | the ghost/live labels |
| the scientific rationale | [`../brain/`](../brain/README.md) | (theory, not code) |

## Names that collide (short version)

- **coma** = the `src/coma/` package (lesion hooks) *and* the modeled condition.
- **PCI** = Casali's clinical metric vs. the adapted `PCI_LLM`; the corrected paired one is `src/metrics/evoked.py`.
- **"Sleeping LLM"** = the project, not the Sleeping-Beauty pillar (`src/epistemology/`).
- **recovery/awakening** = operators, not a proven cure (see [CONTEXT.md](CONTEXT.md) § ghost).

## The one rule

The subject tree (`src/`, `experiments/`, `scripts/`) is the source of truth; this map only cites it. If a card and the code disagree, the code wins and the card is fixed.
