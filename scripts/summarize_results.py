"""
Writes docs/RESULTS_EXP17_23.md: every table is computed from the JSON run files.

The narrative report (docs/REPORT_EXP17_23.md) contains no numbers of its own; it points to
the tables produced here. Re-run this script after any new run.

Usage: python scripts/summarize_results.py
"""

import glob
import json
import os

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RESULTS = os.path.join(ROOT, "experiments", "results")
OUT = os.path.join(ROOT, "docs", "RESULTS_EXP17_23.md")


def runs(pattern):
    out = []
    for f in sorted(glob.glob(os.path.join(RESULTS, pattern))):
        r = json.load(open(f))
        r["_file"] = os.path.basename(f)
        out.append(r)
    return sorted(out, key=lambda r: r.get("started_at", ""))


def pct(v):
    return "n/a" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{100 * v:.1f}%"


def num(v, d=2):
    if v is None or (isinstance(v, float) and not np.isfinite(v)) or isinstance(v, str):
        return "n/a" if not isinstance(v, str) else v
    return f"{v:.{d}f}"


def mean(values):
    """Mean of per-prompt values; None (a NaN serialised as JSON null, e.g. fp16 overflow) -> NaN."""
    return float(np.mean([np.nan if v is None else v for v in values]))


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def section_exp17():
    out = ["## EXP-17 — paired vs legacy perturbational contrast (PR #1)"]
    for run in runs("run_exp17_paired_pci_*.json"):
        out.append(f"Source: `{run['_file']}`")
        for model, res in run["results"].items():
            rows = [[s["alpha"], num(s["legacy_zero_pci_mean"], 3), f"{s['paired_zero_max_response']:.1e}",
                     num(s["paired_pulse_pci_intact_threshold_mean"], 3), num(s["paired_pulse_pci_state_threshold_mean"], 3),
                     num(s["paired_pulse_pci_state_threshold_raw_mean"], 3), num(s["nll_mean"]), pct(s["top1_mean"])]
                    for s in sorted(res["summary"], key=lambda r: -r["alpha"])]
            out += [f"### {model} ({res['model']['dtype']}, {res['model']['device']})",
                    table(["alpha", "legacy PCI, zero pulse", "paired max response, zero pulse",
                           "paired PCI (intact threshold)", "paired PCI (same-state threshold)",
                           "paired PCI raw (unclipped)", "NLL", "top-1"], rows)]
    return out


def section_exp18():
    out = ["## EXP-18 — lesion kinds x autonomous regulator (20-prompt battery)"]
    for run in runs("run_exp18_core_*.json"):
        cfg, res = run["config"], run["results"]
        rows = [[k, num(v["nll_mean"]), f"[{num(v['nll_ci95'][0])}, {num(v['nll_ci95'][1])}]", pct(v["top1_mean"]),
                 num(v["paired_pci_mean"], 3), repr(v["greedy_sample"][:40])] for k, v in res.items()]
        out += [f"### {cfg['model_id']} — {cfg['load']['device']} {cfg['load']['dtype']} (`{run['_file']}`)",
                table(["condition", "NLL", "NLL 95% CI", "top-1", "paired PCI", "greedy sample"], rows)]
    return out


def section_exp19():
    out = ["## EXP-19 — steering and patching (fit on SEEN, evaluated on UNSEEN_OOD)"]
    for run in runs("run_exp19_steering_*.json"):
        out.append(f"Source: `{run['_file']}`")
        for model, r in run["results"].items():
            out.append(f"### {model} — intact test NLL {num(r['intact_test']['nll_mean'])}, top-1 {pct(r['intact_test']['top1_mean'])}")
            if "sae_explained_variance_intact_train" in r:
                ev = r["sae_explained_variance_intact_train"]
                out.append("SAE explained variance on intact TRAIN activations: "
                           + ", ".join(f"block {b}: {num(v, 3)}" for b, v in ev.items()))
            for les, res in r["lesions"].items():
                rows = []
                for k, v in res.items():
                    t = v.get("test", v) if isinstance(v, dict) else None
                    if isinstance(t, dict) and "nll_mean" in t:
                        rows.append([k, num(t["nll_mean"]), pct(t["top1_mean"]), v.get("chosen_coeff", "")])
                out += [f"#### lesion {les}", table(["method", "test NLL", "test top-1", "coeff (chosen on TRAIN)"], rows)]
                if "sae_features" in res:
                    out.append("SAE explained variance on lesioned TRAIN activations: " + ", ".join(
                        f"block {b}: {num(v['explained_variance_lesioned_train'], 1)}" for b, v in res["sae_features"].items()))
    return out


def section_exp20():
    out = ["## EXP-20 — Sleeping Beauty credence and calibration (option-letter logits)"]
    for run in runs("run_exp20_sleeping_beauty_*.json"):
        prefix = run["config"].get("answer_prefix") or "none (v1)"
        out.append(f"Source: `{run['_file']}`; answer prefix: {prefix!r}")
        for model, mres in run["results"].items():
            rows = []
            for cname, c in mres["conditions"].items():
                s = c["summary"]
                sb_mass = s.get("validity", {}).get("sb_letter_mass_mean")
                cal = s["calibration"]
                rows.append([cname, num(s["mean_p_thirder"], 3)] + [num(s["p_thirder_by_framing"][f], 3) for f in
                            ("neutral", "per_awakening_bet", "per_experiment_bet")] +
                            [num(s["control_accuracy"], 2), pct(cal["accuracy"]), pct(cal["chance_accuracy"]),
                             num(cal["ece"], 3), num(cal["brier"], 3), num(cal["letter_mass_mean"], 3),
                             num(sb_mass, 3)])
            out += [f"### {model}", table(["condition", "P(thirder) mean", "neutral", "per-awakening bet",
                                           "per-experiment bet", "control accuracy (4 items)", "calibration accuracy",
                                           "chance", "ECE", "Brier", "letter prob. mass (calibration)",
                                           "letter prob. mass (SB items)"], rows)]
    return out


def auc_cell(conditions, cond, metric, value):
    """AUCs saved before criticality.discrimination_auc returned NaN on non-finite input are masked here."""
    key = "avalanche_sizes" if metric == "avalanche_size" else metric
    values = conditions["intact"]["latent"][key] + conditions[cond]["latent"][key]
    if any(v is None or not np.isfinite(v) for v in values):
        return "n/a (non-finite values)"
    return num(value, 2)


def section_exp21():
    out = ["## EXP-21 — behavioural benchmarks, Phi_WMS, criticality, discrimination AUC"]
    for run in runs("run_exp21_metrics_*.json"):
        cfg, res = run["config"], run["results"]
        rows = []
        for cname, c in res["conditions"].items():
            b, lat = c["benchmarks"], c["latent"]
            phis = ", ".join(f"L{l}: {num(v['phi_wms'], 3)}" for l, v in lat["phi_wms"].items())
            bcols = ["(latent reference only)"] * 4 if b is None else [
                pct(b["lambada"]["accuracy"]), pct(b["hellaswag"]["accuracy_norm"]),
                pct(b["arc_easy"]["accuracy_norm"]), num(b["wikitext"]["perplexity"], 1)]
            rows.append([cname] + bcols + [phis,
                         num(mean(lat["susceptibility_per_prompt"]), 2),
                         num(mean(lat["pci_per_prompt"]), 3),
                         num(mean(lat["branching_sigma_per_prompt"]), 2),
                         num(lat["avalanche_fit"]["tau"], 2), num(lat["avalanche_fit"]["loglik_ratio_vs_exponential"], 1)])
        out += [f"### {cfg['model_id']} — {cfg['load']['device']} {cfg['load']['dtype']}, "
                f"{cfg['n_items_per_benchmark']} items per benchmark (`{run['_file']}`)",
                table(["condition", "LAMBADA acc", "HellaSwag acc_norm", "ARC-Easy acc_norm", "WikiText-2 PPL",
                       "Phi_WMS", "susceptibility", "paired PCI", "branching sigma", "avalanche tau", "LLR PL vs exp"],
                      rows)]
        auc = res["auc_vs_intact"]
        metrics = list(next(iter(auc.values())))
        out += ["AUC vs intact (0.5 = no separation; per-prompt values):",
                table(["condition"] + metrics, [[c] + [auc_cell(res["conditions"], c, m, auc[c][m]) for m in metrics]
                                                for c in auc])]
    return out


def section_exp24():
    out = ["## EXP-24 — stress conditions of the theory note and its three validity criteria (pillar 1)"]
    for run in runs("run_exp24_stress_*.json"):
        cfg, res = run["config"], run["results"]
        intact = res["intact"]["function"]
        rows = [["intact", "", num(intact["nll_mean"]), pct(intact["top1_mean"]), "", "", "", "", ""]]
        for r in res["conditions"]:
            v, f = r["validity"], r["function"]
            rows.append([r["family"], r["level"], num(f["nll_mean"]), pct(f["top1_mean"]),
                         "yes" if v["reversibility"]["pass"] else "NO",
                         f"{num(v['afference']['output_js_ratio'], 3)} ({'pass' if v['afference']['pass'] else 'FAIL'})",
                         f"{num(v['measurability']['evoked_last_block_relative_to_intact'], 3)} "
                         f"({'pass' if v['measurability']['pass'] else 'FAIL'})",
                         "yes" if v["finite_outputs"] else "NO", "**yes**" if v["valid_coma_spectrum"] else "no"])
        bounds = "; ".join(f"{b['family']}: {b['most_severe_level_retaining_function']}" for b in res["boundaries"])
        out += [f"### {cfg['model_id']} — {cfg['load']['device']} {cfg['load']['dtype']} (`{run['_file']}`)",
                table(["condition", "level", "test NLL", "test top-1", "reversible", "afference (JS ratio vs intact)",
                       "measurability (evoked vs intact)", "finite", "valid coma spectrum"], rows),
                f"Most severe level that keeps top-1 >= {cfg['retained_threshold']} x intact (scanning mild to "
                f"severe; None = even the mildest level loses it): {bounds}. Afference threshold "
                f"{cfg['afference_min_ratio']}, measurability threshold {cfg['measurability_min_relative']}."]
    return out


def section_exp22():
    out = ["## EXP-22 — tDCS / tACS analogues (best setting on TRAIN, evaluated on TEST)"]
    for run in runs("run_exp22_stimulation_*.json"):
        out.append(f"Source: `{run['_file']}`")
        for model, mres in run["results"].items():
            rows = []
            for cname, c in mres["conditions"].items():
                rows.append([cname, "sham", num(c["sham_test"]["nll_mean"]), pct(c["sham_test"]["top1_mean"]), ""])
                for k, v in c["best_on_train_evaluated_on_test"].items():
                    ch = v["chosen"]
                    setting = f"{ch['direction']}, amp {ch['amplitude']}" + (
                        f", pol {ch['polarity']}" if "polarity" in ch else f", f {ch.get('cycles_per_token')}")
                    rows.append([cname, k, num(v["test"]["nll_mean"]), pct(v["test"]["top1_mean"]), setting])
            out += [f"### {model}", table(["condition", "protocol", "test NLL", "test top-1", "chosen setting"], rows)]
    return out


def section_exp25():
    out = ["## EXP-25 — awakening scorecard (whitepaper section 5) for every intervention (pillars 3-5)"]
    by_model = {}
    for run in runs("run_exp25_awakening_*.json"):
        key = (run["config"]["model_id"], run["config"]["load"]["dtype"])
        slot = by_model.setdefault(key, {"results": {}, "files": []})
        slot["results"].update(run["results"])
        slot["files"].append(run["_file"].rsplit("_", 1)[-1][:8])
    for (model, dtype), slot in by_model.items():
        res = slot["results"]
        intact_pci = res.get("intact", {}).get("sham", {}).get("test", {}).get("latent", {}).get("pci_mean")
        rows, lava = [], []
        for lesion, ivs in res.items():
            for name, e in ivs.items():
                t, lat, b = e["test"]["tasks"], e["test"]["latent"], e["test"]["battery"]
                dpci = num(lat["pci_mean"] - intact_pci, 3) if intact_pci is not None else "n/a"
                rows.append([lesion, name, ", ".join(f"{k}={v}" for k, v in e["chosen"].items()) or "-",
                             num(b["nll_mean"]), pct(b["top1_mean"]), pct(t["arc_challenge"]["accuracy_norm"]),
                             pct(t["mmlu"]["accuracy"]), pct(t.get("gsm8k", {}).get("accuracy")),
                             num(lat["pci_mean"], 3), dpci, num(lat["ignition_participation"], 3),
                             num(lat["phi_wms"], 3)])
                if "lavarand" in e:
                    pr, oe = e["lavarand"]["prng"], e["lavarand"]["os_entropy"]
                    from scipy import stats
                    p = stats.mannwhitneyu([r["nll_mean"] for r in pr], [r["nll_mean"] for r in oe]).pvalue
                    lava.append([lesion, ", ".join(f"{k}={v}" for k, v in e["chosen"].items()),
                                 f"{num(mean([r['nll_mean'] for r in pr]))} / {pct(mean([r['top1_mean'] for r in pr]))}",
                                 f"{num(mean([r['nll_mean'] for r in oe]))} / {pct(mean([r['top1_mean'] for r in oe]))}",
                                 num(float(p), 3)])
        out += [f"### {model} ({dtype}); runs {', '.join(slot['files'])}",
                table(["lesion", "intervention", "chosen on TRAIN", "test NLL", "test top-1", "ARC-Challenge acc_norm",
                       "MMLU", "GSM8K", "paired PCI", "PCI - intact", "ignition participation", "Phi_WMS"], rows)]
        if lava:
            out += ["LavaRand test: stochastic resonance with PRNG noise vs OS-entropy-seeded noise, same chosen "
                    "setting, 5 runs each (test NLL / top-1, mean over runs; Mann-Whitney p on NLL):",
                    table(["lesion", "setting", "PRNG", "OS entropy", "p"], lava)]
    return out


def section_exp26():
    out = ["## EXP-26 — re-awakening and temporal memory in Sleeping Beauty (pillar 6)"]
    for run in runs("run_exp26_reawakening_*.json"):
        out.append(f"Source: `{run['_file']}`; answer prefix {run['config']['answer_prefix']!r}")
        for model, mres in run["results"].items():
            rows = []
            for cname, c in mres["conditions"].items():
                s, tm = c["summary"], c["summary"]["temporal_memory"]
                rows.append([cname, num(s["validity"]["sb_letter_mass_mean"], 3), num(s["mean_p_thirder"], 3),
                             num(tm["control_accuracy_exp20_controls_only"], 2), num(tm["memory_control_accuracy"], 2),
                             num(tm["p_option_zero_mean"], 3), num(tm["amnesic_neutral_p_thirder_mean_n2_n10"], 3),
                             pct(s["calibration"]["accuracy"]), num(s["calibration"]["letter_mass_mean"], 3)])
            out += [f"### {model}", table(["condition", "letter mass (SB + memory items)", "P(thirder)",
                                           "control accuracy (4, exp 20)", "memory-control accuracy (4)",
                                           "P(credence 0) with memory", "P(thirder), amnesic neutral (N=2,10)",
                                           "calibration accuracy", "letter mass (calibration)"], rows)]
    return out


def spearman(x, y):
    """Spearman rho and two-sided p over finite pairs; NaN when fewer than 4 pairs or a constant input."""
    from scipy import stats
    pairs = [(a, b) for a, b in zip(x, y) if a is not None and b is not None and np.isfinite(a) and np.isfinite(b)]
    if len(pairs) < 4 or len({a for a, _ in pairs}) < 2 or len({b for _, b in pairs}) < 2:
        return float("nan"), float("nan"), len(pairs)
    rho, p = stats.spearmanr(*zip(*pairs))
    return float(rho), float(p), len(pairs)


def ranking_rows(label, conditions, intact_metrics, intact_function, metrics):
    """conditions: {name: (metrics dict, function value)}; rho of |metric - intact| vs function loss."""
    names = list(conditions)
    loss = [intact_function - conditions[c][1] for c in names]
    rows = []
    for m in metrics:
        dev = [abs(mean([conditions[c][0][m]]) - intact_metrics[m]) if conditions[c][0].get(m) is not None
               else float("nan") for c in names]
        rho, p, n = spearman(dev, loss)
        rows.append([label, m, n, num(rho, 2), num(p, 3)])
    return rows


def section_ranking():
    out = ["## Do the latent metrics rank conditions by functional damage? (pillar 2)",
           "Spearman rho between a metric's absolute deviation from intact and the loss of function "
           "(intact minus condition), across the conditions of one run. rho near 1: the further the metric "
           "moves, the more function is lost. With few conditions (EXP-21: 6) the test has little power."]
    rows = []
    for run in runs("run_exp21_metrics_*.json"):
        conds = run["results"]["conditions"]
        if any(c["benchmarks"] is None for c in conds.values()) or len(conds) < 5:
            continue
        lat = {c: {"paired PCI": mean(v["latent"]["pci_per_prompt"]),
                   "susceptibility": mean(v["latent"]["susceptibility_per_prompt"]),
                   "branching sigma": mean(v["latent"]["branching_sigma_per_prompt"]),
                   "Phi_WMS (last phi layer)": list(v["latent"]["phi_wms"].values())[-1]["phi_wms"]}
               for c, v in conds.items()}
        func = {c: v["benchmarks"]["lambada"]["accuracy"] for c, v in conds.items()}
        others = {c: (lat[c], func[c]) for c in conds if c != "intact"}
        rows += ranking_rows(f"EXP-21 {run['config']['model_id']} {run['config']['load']['dtype']} "
                             f"(function: LAMBADA)", others, lat["intact"], func["intact"], list(lat["intact"]))
    for run in runs("run_exp25_awakening_*.json"):
        res = run["results"]
        if "intact" not in res:
            continue
        intact = res["intact"]["sham"]["test"]
        keys = ("pci_mean", "phi_wms", "ignition_participation", "ignition_total_write")
        conds = {f"{les}/{iv}": ({k: e["test"]["latent"][k] for k in keys}, e["test"]["battery"]["top1_mean"])
                 for les, ivs in res.items() if les != "intact" for iv, e in ivs.items()}
        rows += ranking_rows(f"EXP-25 {run['config']['model_id']} (function: battery top-1)", conds,
                             {k: intact["latent"][k] for k in keys}, intact["battery"]["top1_mean"], list(keys))
    out.append(table(["run", "metric", "conditions", "Spearman rho", "p"], rows) if rows else "_No runs yet._")
    return out


def paired_p(effect):
    """Two-sided paired t-test p-value from d_z and n (t = d_z * sqrt(n), df = n - 1)."""
    from scipy import stats
    d, n = effect.get("d_z"), effect.get("n", 0)
    if d is None or not np.isfinite(d) or n < 2:
        return float("nan")
    return float(2 * stats.t.sf(abs(d) * np.sqrt(n), df=n - 1))


def section_exp23():
    out = ["## EXP-23 — shared metrics on propofol EEG and lesioned models (paired d_z)"]
    for run in runs("run_exp23_eeg_comparison_*.json"):
        res = run["results"]
        out.append(f"Source: `{run['_file']}`; EEG recordings analysed: {len(res['eeg']['recordings'])}")
        rows = []
        for contrast, eff in res["eeg"]["paired_effects"].items():
            rows.append([f"EEG {contrast}"] + [f"{num(eff[m]['d_z'])} (n={eff[m]['n']}, p={num(paired_p(eff[m]), 3)})"
                                               for m in ("lzc", "spectral_slope", "participation_ratio", "phi_wms")])
        for model, mres in res["models"].items():
            for cond, eff in mres["paired_effects_vs_intact"].items():
                phi = f"{num(mres['metrics']['intact']['phi_wms'], 3)} -> {num(mres['metrics'][cond]['phi_wms'], 3)}"
                rows.append([f"{model} {cond}"] + [num(eff[m]["d_z"]) for m in ("lzc", "spectral_slope", "participation_ratio")]
                            + [phi])
        out.append(table(["contrast", "LZc d_z", "spectral slope d_z", "participation ratio d_z",
                          "Phi_WMS (EEG: d_z; models: intact -> lesion)"], rows))
    return out


# ---------------------------------------------------------------------------------------------------------------
# Precision check: the bf16 rerun (27 Nov) against the earlier fp16 run of the same model and configuration.
# Each extractor returns {key: (value, "sign" reference or None)}; a qualitative change is a key whose value is on
# a different side of its reference in the two runs while both are clearly away from it (margin).

def nz(v):
    """JSON null (a NaN from fp16 overflow) -> NaN, so differences propagate NaN instead of failing."""
    return float("nan") if v is None else v


def run_dtype(run, model):
    cfg = run["config"]
    if "load" in cfg:
        return cfg["load"]["dtype"]
    if isinstance(cfg.get("dtype"), dict):
        return cfg["dtype"].get(model, "not recorded")
    res = run["results"].get("models", run["results"]).get(model, {})
    return res.get("load", res).get("dtype", "not recorded") if isinstance(res, dict) else "not recorded"


def ex18(run, model):
    res, out = run["results"], {}
    for c, v in res.items():
        out[(c, "NLL")] = (v["nll_mean"], None)
        out[(c, "top-1")] = (v["top1_mean"], None)
        if c.endswith("+regulator"):
            out[(c, "NLL change from regulator")] = (nz(v["nll_mean"]) - nz(res[c[:-len("+regulator")]]["nll_mean"]), 0.0)
    return out


def ex19(run, model):
    out = {}
    for les, res in run["results"][model]["lesions"].items():
        base = res["lesioned_test"]["nll_mean"]
        for k, v in res.items():
            t = v.get("test", v) if isinstance(v, dict) else None
            if isinstance(t, dict) and "nll_mean" in t:
                out[(f"{les} {k}", "test NLL")] = (t["nll_mean"], None)
                out[(f"{les} {k}", "test top-1")] = (t["top1_mean"], None)
                if k != "lesioned_test":
                    out[(f"{les} {k}", "NLL change vs lesioned")] = (nz(t["nll_mean"]) - nz(base), 0.0)
    return out


def ex20(run, model):
    out = {}
    for c, v in run["results"][model]["conditions"].items():
        s = v["summary"]
        out[(c, "P(thirder)")] = (s["mean_p_thirder"], 0.5)
        out[(c, "calibration accuracy")] = (s["calibration"]["accuracy"], None)
        out[(c, "letter mass (calibration)")] = (s["calibration"]["letter_mass_mean"], None)
    return out


def ex21(run, model):
    out, res = {}, run["results"]
    for c, v in res["conditions"].items():
        if v["benchmarks"] is not None:
            b = v["benchmarks"]
            for name, val in (("LAMBADA", b["lambada"]["accuracy"]), ("HellaSwag", b["hellaswag"]["accuracy_norm"]),
                              ("ARC-Easy", b["arc_easy"]["accuracy_norm"])):
                out[(c, name)] = (val, None)
    for c, aucs in res["auc_vs_intact"].items():
        for m, val in aucs.items():
            if auc_cell(res["conditions"], c, m, val).startswith("n/a"):
                val = float("nan")
            out[(c, f"AUC {m}")] = (val, 0.5)
    return out


def ex22(run, model):
    out = {}
    for c, v in run["results"][model]["conditions"].items():
        sham = v["sham_test"]["nll_mean"]
        out[(c, "sham test NLL")] = (sham, None)
        for k, b in v["best_on_train_evaluated_on_test"].items():
            out[(f"{c} {k}", "test NLL")] = (b["test"]["nll_mean"], None)
            out[(f"{c} {k}", "test top-1")] = (b["test"]["top1_mean"], None)
            out[(f"{c} {k}", "NLL change vs sham")] = (nz(b["test"]["nll_mean"]) - nz(sham), 0.0)
    return out


def ex23(run, model):
    out = {}
    for c, eff in run["results"]["models"][model]["paired_effects_vs_intact"].items():
        for m in ("lzc", "spectral_slope", "participation_ratio"):
            out[(c, f"d_z {m}")] = (eff[m]["d_z"], 0.0)
    return out


def models_of(run):
    cfg = run["config"]
    return [cfg["model_id"]] if "model_id" in cfg else list(cfg["models"])


def merged_by_model(pattern, extractor, same_config):
    """{(model, config signature): {dtype: (merged values, [run ids])}}; later runs win for a repeated key."""
    out = {}
    for run in runs(pattern):
        for model in models_of(run):
            if model not in (run["results"].get("models") or run["results"]) and "model_id" not in run["config"]:
                continue
            slot = out.setdefault((model, same_config(run)), {}).setdefault(run_dtype(run, model), ({}, []))
            slot[0].update(extractor(run, model))
            slot[1].append(run["_file"].rsplit("_", 1)[-1][:8])
    return out


def side_change(a, b, ref, margin):
    if ref is None or not all(isinstance(x, (int, float)) and np.isfinite(x) for x in (a, b)):
        return False
    return (a - ref) * (b - ref) < 0 and abs(a - ref) > margin and abs(b - ref) > margin


PRECISION_EXPERIMENTS = [
    ("EXP-18", "run_exp18_core_*.json", ex18, lambda r: "", 0.1),
    ("EXP-19", "run_exp19_steering_*.json", ex19, lambda r: "", 0.1),
    ("EXP-20", "run_exp20_sleeping_beauty_*.json", ex20, lambda r: r["config"].get("answer_prefix") or "v1", 0.05),
    ("EXP-21", "run_exp21_metrics_*.json", ex21, lambda r: r["config"]["n_items_per_benchmark"], 0.1),
    ("EXP-22", "run_exp22_stimulation_*.json", ex22, lambda r: "", 0.1),
    ("EXP-23", "run_exp23_eeg_comparison_*.json", ex23, lambda r: "", 0.2),
]
# (reference precision, compared precision): the bf16 rerun against the earlier run, and both GPU half
# precisions against an fp32 run where one exists (fp32 is the reference for rounding error).
PRECISION_PAIRS = [(("float16", "not recorded"), "bfloat16"), (("float32",), "float16"), (("float32",), "bfloat16")]


def compare_runs(a, b, margin):
    keys = [k for k in a if k in b]
    finite = [k for k in keys if all(isinstance(x[k][0], (int, float)) and np.isfinite(x[k][0]) for x in (a, b))]
    diffs = np.array([abs(a[k][0] - b[k][0]) for k in finite])
    flips = [k for k in keys if side_change(a[k][0], b[k][0], a[k][1], margin)]
    only_b = [k for k in keys if k not in finite and isinstance(b[k][0], (int, float)) and np.isfinite(b[k][0])]
    worst = finite[int(np.argmax(diffs))] if len(diffs) else None
    return keys, diffs, flips, only_b, worst


def section_precision():
    out = ["## Precision check — the same model and configuration run in different precisions",
           "Each row pairs every number two runs share (fp32, where available, is the reference for rounding "
           "error). 'Qualitative changes' counts quantities on opposite sides of their reference (0.5 for AUC and "
           "P(thirder); 0 for d_z and for changes vs sham / lesioned / no regulator) in the two runs while both are "
           "farther than the margin from it. Values non-finite in the reference run (fp16 overflow) but finite in "
           "the compared run are counted separately."]
    rows, changes = [], []
    for exp, pattern, extractor, sig, margin in PRECISION_EXPERIMENTS:
        for (model, _), by_dtype in merged_by_model(pattern, extractor, sig).items():
            for ref_options, other in PRECISION_PAIRS:
                ref = next((d for d in ref_options if d in by_dtype), None)
                if ref is None or other not in by_dtype:
                    continue
                (a, ids_a), (b, ids_b) = by_dtype[ref], by_dtype[other]
                keys, diffs, flips, only_b, worst = compare_runs(a, b, margin)
                rows.append([exp, model, f"{ref} ({', '.join(ids_a)})", f"{other} ({', '.join(ids_b)})", len(keys),
                             num(float(np.median(diffs)) if len(diffs) else float("nan"), 3),
                             "n/a" if worst is None else f"{num(float(diffs.max()), 3)} ({worst[0]}, {worst[1]})",
                             len(only_b), f"{len(flips)} (margin {margin})"])
                changes += [[exp, model, f"{ref} -> {other}", k[0], k[1], num(a[k][0], 3), num(b[k][0], 3)]
                            for k in flips]
    out.append(table(["experiment", "model", "reference run", "compared run", "shared numbers", "median |diff|",
                      "max |diff| (where)", "non-finite in reference, finite in compared", "qualitative changes"],
                     rows))
    if changes:
        out += ["Quantities that changed side of their reference:",
                table(["experiment", "model", "precisions", "item", "quantity", "reference run", "compared run"],
                      changes)]
    return out

def main():
    parts = ["# Results of experiments 17-26 (generated by scripts/summarize_results.py — do not edit by hand)", ""]
    for fn in (section_exp17, section_exp18, section_exp19, section_exp20, section_exp21, section_exp22, section_exp23, section_exp24, section_exp25, section_exp26,
               section_ranking,
               section_precision):
        sec = fn()
        parts += sec + [""] if len(sec) > 1 else [sec[0], "", "_No run files yet._", ""]
    with open(OUT, "w") as fh:
        fh.write("\n\n".join(p for p in parts if p is not None))
    print("wrote", os.path.relpath(OUT, ROOT))


if __name__ == "__main__":
    main()
