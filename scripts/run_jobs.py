"""
Run small experiment jobs ONE AT A TIME, sized for a 4 GB GPU / 8-thread laptop.

Each job is one model x a few conditions, so a crash loses minutes, not hours. For every job:
  - CPU threads are capped (OMP/MKL/torch read OMP_NUM_THREADS) and the job runs at low priority;
  - GPU jobs wait until the GPU has `min_free_gpu_mb` free; CPU jobs get CUDA_VISIBLE_DEVICES="" so they
    can never grab the GPU by accident;
  - wall time, peak RAM, peak GPU memory and mean CPU use are recorded;
  - completed jobs are skipped on re-run (state file), failed ones are retried.

Jobs file (JSON list):
  [{"name": "exp21_qwen15_noise", "device": "cuda", "threads": 2,
    "cmd": ["experiments/21_metrics_benchmarks_phi_criticality.py", "--model", "Qwen/Qwen2.5-1.5B",
            "--prefer", "cuda", "--gpu-dtype", "bfloat16", "--conditions", "noise_s1.0"]}]

Usage: python scripts/run_jobs.py jobs.json [--log-dir experiments/logs] [--stop-on-fail]
"""

import argparse
import json
import os
import subprocess
import sys
import time

import psutil

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PYTHON = sys.executable
SAMPLE_SECONDS = 5


def gpu_memory_mb():
    """(used, total) GPU memory in MB, or None if nvidia-smi is unavailable."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=20).stdout.strip().splitlines()[0]
        used, total = (float(x) for x in out.split(","))
        return used, total
    except (OSError, IndexError, ValueError, subprocess.TimeoutExpired):
        return None


def wait_for_gpu(min_free_mb, timeout_s=3600):
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        mem = gpu_memory_mb()
        if mem is None or mem[1] - mem[0] >= min_free_mb:
            return True
        time.sleep(30)
    return False


def job_env(job):
    env = dict(os.environ)
    threads = str(job.get("threads", 2 if job["device"] == "cuda" else 4))
    env.update({"OMP_NUM_THREADS": threads, "MKL_NUM_THREADS": threads, "OPENBLAS_NUM_THREADS": threads,
                "TOKENIZERS_PARALLELISM": "false", "PYTHONDONTWRITEBYTECODE": "1"})
    if job["device"] == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
    return env


def run_job(job, log_path):
    """Run one job and return a resource summary (dict)."""
    t0 = time.time()
    peak_rss, peak_gpu, cpu_samples = 0.0, 0.0, []
    with open(log_path, "w") as log:
        proc = subprocess.Popen([PYTHON, "-B"] + job["cmd"], cwd=ROOT, env=job_env(job), stdout=log,
                                stderr=subprocess.STDOUT, preexec_fn=lambda: os.nice(10))
        root = psutil.Process(proc.pid)
        while proc.poll() is None:
            try:
                procs = [root] + root.children(recursive=True)
                cpu_samples.append(sum(p.cpu_percent(interval=None) for p in procs))
                peak_rss = max(peak_rss, sum(p.memory_info().rss for p in procs) / 2 ** 30)
            except psutil.NoSuchProcess:
                pass
            mem = gpu_memory_mb()
            if mem is not None:
                peak_gpu = max(peak_gpu, mem[0])
            time.sleep(SAMPLE_SECONDS)
    cpu = cpu_samples[1:] or cpu_samples or [0.0]
    return {"returncode": proc.returncode, "wall_minutes": round((time.time() - t0) / 60, 2),
            "peak_ram_gb": round(peak_rss, 2), "peak_gpu_used_mb_whole_gpu": round(peak_gpu),
            "mean_cpu_percent": round(sum(cpu) / len(cpu)), "log": log_path}


def validate(jobs):
    names = [j.get("name") for j in jobs]
    if len(set(names)) != len(names) or None in names:
        raise SystemExit("every job needs a unique 'name'")
    for j in jobs:
        if j.get("device") not in ("cuda", "cpu") or not isinstance(j.get("cmd"), list):
            raise SystemExit(f"job {j.get('name')}: needs device 'cuda'|'cpu' and a 'cmd' list")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jobs")
    ap.add_argument("--log-dir", default=os.path.join(ROOT, "experiments", "logs"))
    ap.add_argument("--min-free-gpu-mb", type=float, default=3300)
    ap.add_argument("--stop-on-fail", action="store_true")
    args = ap.parse_args()
    jobs = json.load(open(args.jobs))
    validate(jobs)
    os.makedirs(args.log_dir, exist_ok=True)
    state_path = os.path.join(args.log_dir, "jobs_state.json")
    state = json.load(open(state_path)) if os.path.exists(state_path) else {}
    for job in jobs:
        if state.get(job["name"], {}).get("returncode") == 0:
            print(f"skip {job['name']} (already done)", flush=True)
            continue
        if job["device"] == "cuda" and not wait_for_gpu(args.min_free_gpu_mb):
            print(f"skip {job['name']}: GPU never had {args.min_free_gpu_mb:.0f} MB free", flush=True)
            continue
        print(f"start {job['name']} {time.strftime('%Y-%m-%dT%H:%M:%S')}", flush=True)
        res = run_job(job, os.path.join(args.log_dir, f"{job['name']}.log"))
        state[job["name"]] = {**res, "cmd": job["cmd"], "device": job["device"],
                              "finished": time.strftime("%Y-%m-%dT%H:%M:%S")}
        with open(state_path, "w") as fh:
            json.dump(state, fh, indent=2)
        print(f"done  {job['name']}: {res}", flush=True)
        if res["returncode"] != 0 and args.stop_on_fail:
            raise SystemExit(f"{job['name']} failed; see {res['log']}")


if __name__ == "__main__":
    main()
