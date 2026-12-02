
"""Job grid helpers shared by the experiment scripts.

A job is a plain dict:

    {"method": "SGTNet", "scale": 4000, "seed": 42, "optimizer": "TPO",
     "category": "All_Beauty", "noise": 0.0, "tag": "rho0.1",
     "sets": {"population": 7}}

Jobs are executed as independent subprocesses so that (i) a crashed run cannot
poison the rest of the sweep, (ii) each worker gets its own CPU threads, and
(iii) an interrupted sweep resumes with --resume (the default).
"""
from __future__ import annotations

import glob
import os
import subprocess
import sys
import time
from dataclasses import dataclass

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def results_dir() -> str:
    return os.environ.get("SGTNET_RESULTS", os.path.join(ROOT, "results"))


def job_tag(job: dict) -> str:
    return job.get("tag", "")


def already_done(job: dict) -> bool:
    base = f"{job.get('category', 'All_Beauty')}_{job['method']}_n{job['scale']}_s{job['seed']}"
    tag = job_tag(job)
    if tag:
        pattern = os.path.join(results_dir(), "raw", base + "_" + tag + "*.json")
        return len(glob.glob(pattern)) > 0
    # untagged runs must match exactly, otherwise a tagged sibling (ablation,
    # efficiency) would be mistaken for the main run
    return os.path.exists(os.path.join(results_dir(), "raw", base + ".json"))


def to_cmd(job: dict, threads: int = 2) -> list[str]:
    cmd = [sys.executable, "-m", "src.train",
           "--method", job["method"],
           "--scale", str(job["scale"]),
           "--seed", str(job["seed"]),
           "--category", job.get("category", "All_Beauty"),
           "--threads", str(threads)]
    if job.get("optimizer"):
        cmd += ["--optimizer", job["optimizer"]]
    if job.get("noise"):
        cmd += ["--noise", str(job["noise"])]
    if job.get("gbdt_mode"):
        cmd += ["--gbdt-mode", job["gbdt_mode"]]
    if job_tag(job):
        cmd += ["--tag", job_tag(job)]
    if job.get("epochs"):
        cmd += ["--epochs", str(job["epochs"])]
    if job.get("patience"):
        cmd += ["--patience", str(job["patience"])]
    if job.get("data_dir"):
        cmd += ["--data-dir", job["data_dir"]]
    for k, v in (job.get("sets") or {}).items():
        if isinstance(v, tuple):
            v = ",".join(repr(float(x)) for x in v)
        cmd += ["--set", f"{k}={v}"]
    return cmd


def run_jobs(jobs: list[dict], workers: int = 1, resume: bool = True,
             dry_run: bool = False, threads: int = 2, verbose: bool = True) -> list[int]:
    env = dict(os.environ)
    pending = []
    for job in jobs:
        if resume and already_done(job):
            if verbose:
                print(f"[skip] {job['method']} n={job['scale']} s={job['seed']} "
                      f"{job_tag(job)}", flush=True)
            continue
        pending.append(job)

    if verbose:
        print(f"{len(pending)} jobs to run ({len(jobs) - len(pending)} already done), "
              f"workers={workers}", flush=True)
    if dry_run:
        for job in pending[:20]:
            print(" ".join(to_cmd(job, threads)))
        return [0] * len(pending)

    failures = []
    running = []
    codes = []
    t0 = time.time()
    idx = 0
    while idx < len(pending) or running:
        while idx < len(pending) and len(running) < max(1, workers):
            job = pending[idx]
            idx += 1
            cmd = to_cmd(job, threads)
            if verbose:
                print(f"[run {idx}/{len(pending)}] {' '.join(cmd[3:])}", flush=True)
            proc = subprocess.Popen(cmd, cwd=ROOT, env=env,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    text=True)
            running.append((proc, job))
        if not running:
            break
        time.sleep(1.0)
        still = []
        for proc, job in running:
            rc = proc.poll()
            if rc is None:
                still.append((proc, job))
                continue
            out = proc.stdout.read() if proc.stdout else ""
            codes.append(rc)
            if rc != 0:
                failures.append((job, out[-2000:]))
                print(f"[fail] {job['method']} n={job['scale']} s={job['seed']} "
                      f"rc={rc}\n{out[-1500:]}", flush=True)
            elif verbose:
                print(f"[ok] {job['method']} n={job['scale']} s={job['seed']} "
                      f"({time.time() - t0:.0f}s elapsed)", flush=True)
        running = still

    if verbose:
        print(f"finished {len(codes)} jobs in {time.time() - t0:.0f}s; "
              f"{len(failures)} failures", flush=True)
        for job, out in failures[:5]:
            print(f"  FAILED {job}\n  {out[:500]}", flush=True)
    return codes


def seeds(n: int = 10, start: int = 42) -> list[int]:
    return list(range(start, start + n))