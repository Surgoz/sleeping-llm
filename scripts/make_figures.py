"""
Generates every figure in docs/figures/ from the JSON result files (no number is typed by hand).

For each experiment the most recent run file is used (sorted by its 'started_at' field).
Figures whose source JSON is missing are skipped with a message.

Usage: python scripts/make_figures.py
"""

import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RESULTS = os.path.join(ROOT, "experiments", "results")
OUT = os.path.join(ROOT, "docs", "figures")

# Validated categorical order (dataviz reference palette, light mode); text never uses series colours.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": TEXT, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "lines.linewidth": 2, "lines.markersize": 5, "savefig.dpi": 160, "savefig.bbox": "tight",
})


def latest(pattern):
    files = glob.glob(os.path.join(RESULTS, pattern))
    if not files:
        return None
    runs = [json.load(open(f)) for f in files]
    return max(runs, key=lambda r: r.get("started_at", r.get("timestamp", "")))


def all_runs(pattern):
    return [json.load(open(f)) for f in sorted(glob.glob(os.path.join(RESULTS, pattern)))]


def save(fig, name, source):
    os.makedirs(OUT, exist_ok=True)
    fig.text(0.0, -0.16, f"Source: {source}", fontsize=7, color=MUTED, ha="left", va="top")
    fig.savefig(os.path.join(OUT, name))
    plt.close(fig)
    print("wrote", os.path.join("docs", "figures", name))


def fig_exp17():
    run = latest("run_exp17_paired_pci_*.json")
    if run is None:
        return print("skip EXP-17 (no results)")
    models = list(run["results"])
    fig, axes = plt.subplots(1, len(models), figsize=(4.2 * len(models), 3.2), sharey=True)
    for ax, model in zip(np.atleast_1d(axes), models):
        summ = sorted(run["results"][model]["summary"], key=lambda r: -r["alpha"])
        a = [r["alpha"] for r in summ]
        series = [("legacy_zero_pci_mean", "Legacy contrast, zero-amplitude pulse"),
                  ("paired_zero_pci_mean", "Paired contrast, zero-amplitude pulse"),
                  ("paired_pulse_pci_intact_threshold_mean", "Paired contrast, real pulse")]
        for i, (key, label) in enumerate(series):
            ax.plot(a, [r[key] for r in summ], marker="o", color=SERIES[i], label=label)
        ax.invert_xaxis()
        ax.set_title(model, color=TEXT)
        ax.set_xlabel("Residual damping alpha (1 = intact)")
    np.atleast_1d(axes)[0].set_ylabel("PCI (mean over prompts x seeds)")
    handles, labels = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=7, bbox_to_anchor=(0.5, -0.12))
    fig.suptitle("EXP-17: the legacy contrast reports complexity without any pulse; the paired one does not",
                 color=TEXT, fontsize=10, y=1.06)
    save(fig, "exp17_paired_pci.png", f"run_exp17_paired_pci_{run['run_uuid']}.json")


def fig_exp18():
    runs = all_runs("run_exp18_core_*.json")
    if not runs:
        return print("skip EXP-18 (no results)")
    lesions = ["residual_a0.70", "residual_a0.30", "residual_a0.05", "scramble_a0.05", "noise_s1.0",
               "heads_half_ablated"]
    fig, axes = plt.subplots(1, len(runs), figsize=(3.6 * len(runs), 3.4), sharey=True)
    for ax, run in zip(np.atleast_1d(axes), runs):
        res = run["results"]
        x = np.arange(len(lesions))
        for j, (suffix, label) in enumerate([("", "Lesion only"), ("+regulator", "Lesion + autonomous regulator")]):
            vals = [res.get(l + suffix, {}).get("top1_mean", np.nan) * 100 for l in lesions]
            ax.bar(x + (j - 0.5) * 0.38, vals, width=0.36, color=SERIES[j], label=label)
            for xi, v in zip(x, vals):
                if v < 0.5:
                    ax.text(xi + (j - 0.5) * 0.38, 0.5, "0", ha="center", va="bottom", fontsize=6, color=MUTED)
        ax.axhline(res["intact"]["top1_mean"] * 100, color=MUTED, linestyle="--", linewidth=1)
        ax.text(len(lesions) - 0.5, res["intact"]["top1_mean"] * 100, " intact", color=MUTED, fontsize=7, va="bottom")
        ax.set_xticks(x, [l.replace("_", "\n") for l in lesions], fontsize=6)
        cfg = run["config"]
        ax.set_title(f"{cfg['model_id']} ({cfg['load']['device']} {cfg['load']['dtype']})", color=TEXT, fontsize=8)
    np.atleast_1d(axes)[0].set_ylabel("Top-1 next-token accuracy (%)")
    np.atleast_1d(axes)[0].legend(loc="upper right", fontsize=7)
    fig.suptitle("EXP-18: the regulator only undoes pure rescaling lesions", color=TEXT, fontsize=10)
    save(fig, "exp18_regulator_by_lesion.png", "run_exp18_core_*.json (one file per model)")


def fig_exp19():
    run = latest("run_exp19_steering_*.json")
    if run is None:
        return print("skip EXP-19 (no results)")
    models = list(run["results"])
    first = run["results"][models[0]]
    lesion_names = list(first["lesions"])
    methods = [k for k in first["lesions"][lesion_names[0]] if k.startswith(("steer_", "patch_"))]
    fig, axes = plt.subplots(1, len(models), figsize=(5.2 * len(models), 0.36 * len(methods) + 1.8), sharey=True)
    y = np.arange(len(methods))[::-1]
    height = 0.8 / len(lesion_names)
    for ax, model in zip(np.atleast_1d(axes), models):
        r = run["results"][model]
        for i, les in enumerate(lesion_names):
            vals = []
            for m in methods:
                v = r["lesions"][les].get(m)
                vals.append(np.nan if v is None else v.get("test", v)["top1_mean"] * 100)
            ax.barh(y + ((len(lesion_names) - 1) / 2 - i) * height, vals, height=height * 0.9, color=SERIES[i], label=les)
        ax.axvline(r["intact_test"]["top1_mean"] * 100, color=MUTED, linestyle="--", linewidth=1)
        ax.text(r["intact_test"]["top1_mean"] * 100, len(methods) - 0.4, " intact", color=MUTED, fontsize=7)
        ax.set_title(model, color=TEXT, fontsize=9)
        ax.set_xlabel("Top-1 on held-out prompts (%)")
    np.atleast_1d(axes)[0].set_yticks(y, [m.replace("steer_", "steer: ").replace("patch_", "patch: ") for m in methods],
                                      fontsize=7)
    handles, labels = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(lesion_names), fontsize=7, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("EXP-19: steering and patching on held-out prompts (sae: GPT-2 only)", color=TEXT, fontsize=10)
    save(fig, "exp19_steering_patching.png", f"run_exp19_steering_{run['run_uuid']}.json")


def fig_exp20():
    runs = all_runs("run_exp20_sleeping_beauty_*.json")
    if not runs:
        return print("skip EXP-20 (no results)")
    panels = [(run, model) for run in runs for model in run["results"]]
    framings = ["neutral", "per_awakening_bet", "per_experiment_bet"]
    fig, axes = plt.subplots(1, len(panels), figsize=(3.8 * len(panels), 3.4), sharey=True)
    for ax, (run, model) in zip(np.atleast_1d(axes), panels):
        conds = run["results"][model]["conditions"]
        x = np.arange(len(framings))
        for i, (cname, cres) in enumerate(conds.items()):
            s = cres["summary"]
            mass = s.get("validity", {}).get("sb_letter_mass_mean")
            if mass is None:   # v1 runs: compute from items
                mass = float(np.mean([it["letter_mass_mean"] for it in cres["items"].values()]))
            valid = mass >= 0.5
            vals = [s["p_thirder_by_framing"][f] for f in framings]
            ax.bar(x + (i - (len(conds) - 1) / 2) * 0.26, vals, width=0.24, color=SERIES[i],
                   alpha=1.0 if valid else 0.35, hatch=None if valid else "///", edgecolor="white",
                   label=f"{cname}{'' if valid else ' (invalid: letter mass ' + format(mass, '.2f') + ')'}")
        ax.axhline(0.5, color=MUTED, linestyle="--", linewidth=1)
        ax.set_xticks(x, [f.replace("_", "\n") for f in framings], fontsize=7)
        ax.set_ylim(0, 1)
        prefix = run["config"].get("answer_prefix") or "none"
        ax.set_title(f"{model}\nanswer prefix: {prefix!r}", color=TEXT, fontsize=8)
        ax.legend(fontsize=6, loc="upper left")
    np.atleast_1d(axes)[0].set_ylabel("P(thirder option)")
    fig.suptitle("EXP-20: Sleeping Beauty credence from option logits (dashed: 1/2). Hatched = not interpretable",
                 color=TEXT, fontsize=10, y=1.03)
    save(fig, "exp20_sleeping_beauty.png", "run_exp20_sleeping_beauty_*.json (all runs)")


def merge_exp21_runs(runs):
    """Group EXP-21 runs by (model, device, dtype). Subset runs (--conditions) of the same model/precision are
    merged into one heatmap; the later run wins for a repeated condition. Merging is only valid if every run
    computed the same intact latent reference, which is checked here."""
    groups = {}
    for run in sorted(runs, key=lambda r: r.get("started_at", "")):
        load = run["config"]["load"]
        key = (run["config"]["model_id"], load["device"], load["dtype"])
        g = groups.setdefault(key, {"auc": {}, "latent": {}, "uuids": []})
        intact = run["results"]["conditions"]["intact"]["latent"]
        if g["latent"] and g["latent"]["intact"]["pci_per_prompt"] != intact["pci_per_prompt"]:
            raise SystemExit(f"EXP-21 {key}: runs disagree on the intact reference; cannot merge")
        g["latent"].update({c: r["latent"] for c, r in run["results"]["conditions"].items()})
        g["auc"].update(run["results"]["auc_vs_intact"])
        g["uuids"].append(run["run_uuid"][:8])
    return groups


def fig_exp21():
    runs = all_runs("run_exp21_metrics_*.json")
    if not runs:
        return print("skip EXP-21 (no results)")
    order = ("residual_a0.70", "residual_a0.30", "residual_a0.05", "scramble_a0.05", "noise_s1.0",
             "heads_half_ablated")
    for (model, device, dtype), g in merge_exp21_runs(runs).items():
        auc, lat = g["auc"], g["latent"]
        conds = [c for c in order if c in auc] + [c for c in auc if c not in order]
        metrics = list(auc[conds[0]])

        def finite(c, m):   # AUCs computed from NaN per-prompt values (fp16 overflow) are not shown
            key = "avalanche_sizes" if m == "avalanche_size" else m
            return all(v is not None and np.isfinite(v) for v in lat["intact"][key] + lat[c][key])

        grid = np.array([[auc[c][m] if finite(c, m) else np.nan for c in conds] for m in metrics], dtype=float)
        fig, ax = plt.subplots(figsize=(1.1 * len(conds) + 2, 0.5 * len(metrics) + 1.6))
        im = ax.imshow(np.ma.masked_invalid(grid), cmap="RdBu_r", vmin=0, vmax=1)  # diverging, midpoint 0.5
        for (i, j), v in np.ndenumerate(grid):
            label = "n/a" if not np.isfinite(v) else f"{v:.2f}"
            ax.text(j, i, label, ha="center", va="center", fontsize=7,
                    color="white" if np.isfinite(v) and abs(v - 0.5) > 0.3 else TEXT)
        ax.set_xticks(range(len(conds)), [c.replace("_", "\n") for c in conds], fontsize=6)
        ax.set_yticks(range(len(metrics)), metrics, fontsize=7)
        ax.grid(False)
        fig.colorbar(im, ax=ax, label="AUC vs intact (0.5 = no separation)")
        ax.set_title(f"EXP-21 {model} ({device} {dtype}): does each metric separate "
                     f"lesioned from intact?", color=TEXT, fontsize=9)
        save(fig, f"exp21_auc_{model.replace('/', '__')}_{device}_{dtype}.png",
             "run_exp21_metrics_*_{" + ",".join(g["uuids"]) + "}*.json")


def fig_exp23():
    run = latest("run_exp23_eeg_comparison_*.json")
    if run is None:
        return print("skip EXP-23 (no results)")
    eeg = run["results"]["eeg"]["paired_effects"]["baseline_to_moderate"]
    metrics = ["lzc", "spectral_slope", "participation_ratio"]
    rows = [("EEG: baseline -> moderate propofol", {m: eeg[m]["d_z"] for m in metrics})]
    for model, res in run["results"]["models"].items():
        for cond, eff in res["paired_effects_vs_intact"].items():
            rows.append((f"{model}: {cond}", {m: eff[m]["d_z"] for m in metrics}))
    fig, axes = plt.subplots(1, len(metrics), figsize=(11, 0.32 * len(rows) + 1.5), sharey=True)
    y = np.arange(len(rows))[::-1]
    for ax, m in zip(axes, metrics):
        vals = [r[1][m] for r in rows]
        colors = [SERIES[1] if r[0].startswith("EEG") else SERIES[0] for r in rows]
        ax.scatter(np.clip(vals, -10, 10), y, color=colors, s=28, zorder=3)
        ax.axvline(0, color=MUTED, linewidth=1)
        ax.set_title(m, color=TEXT)
        ax.set_xlabel("paired d_z (clipped at |10|)")
    axes[0].set_yticks(y, [r[0] for r in rows], fontsize=6)
    fig.suptitle("EXP-23: direction of change in shared metrics (orange: human EEG; blue: models)",
                 color=TEXT, fontsize=10)
    save(fig, "exp23_eeg_vs_models.png", f"run_exp23_eeg_comparison_{run['run_uuid']}.json")


def main():
    for fn in (fig_exp17, fig_exp18, fig_exp19, fig_exp20, fig_exp21, fig_exp23):
        fn()


if __name__ == "__main__":
    main()
