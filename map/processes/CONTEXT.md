# Processes — the verbs

Only movements that actually run. Each card is Input → Movement → Output, with `path:line` citations and a change waterfall. Read the one for the run you are touching.

| Process | Card | From → to |
|---|---|---|
| induce-lesion | [induce-lesion.md](induce-lesion.md) | a loaded model → a model running under a lesion hook |
| measure-benchmark | [measure-benchmark.md](measure-benchmark.md) | a (lesioned) model → metrics + a saved run record |
| apply-recovery | [apply-recovery.md](apply-recovery.md) | a lesioned model → an intervention-attached model → restored metrics |
| run-jobs | [run-jobs.md](run-jobs.md) | a `jobs.json` list → sequential, GPU-gated subprocesses |
| build-leaderboard | [build-leaderboard.md](build-leaderboard.md) | `experiments/results/*.json` → `leaderboard/LEADERBOARD.md` |
| eeg-pipeline | [eeg-pipeline.md](eeg-pipeline.md) | an EEGLAB `.set` recording → paired clinical-vs-model comparison |
