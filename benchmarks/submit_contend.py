#!/usr/bin/env python3
"""Submit multi-job storage contention waves (K=1,2,4 concurrent OSTRICH 4D I/O beams)."""
from __future__ import annotations
import argparse, datetime, os, subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MODE_NT = {"quick": 160, "medium": 720, "full": 1800}


def _sbatch(n: int, name: str, log: Path, env: dict[str, str], dep: str | None, dry: bool) -> str:
    exp = "ALL," + ",".join(f"{k}={v}" for k, v in env.items())
    cmd = ["sbatch", "--parsable", f"--nodes={n}", "--job-name", name, "--output", str(log)]
    if dep: cmd.append(f"--dependency={dep}")
    cmd += ["--export", exp, str(REPO / "benchmarks/run_contend_wave.sh")]
    if dry:
        print("[DRYRUN]", " ".join(cmd)); return f"DRY_{name}"
    jid = subprocess.check_output(cmd, text=True).strip().split(";")[0]
    print(f"[SUBMIT] {name:<26} nodes={n:2d} dep={dep or '-'} -> job {jid}")
    return jid


def main() -> None:
    ap = argparse.ArgumentParser(description="Submit OSTRICH multi-beam contention benchmark")
    ap.add_argument("--mode", choices=["quick", "medium", "full"], default="medium")
    ap.add_argument("--backends", default="raw-daos,zarr-daos,zarr-lustre")
    ap.add_argument("--concurrency", default="1,2,4")
    ap.add_argument("--nodes-per-job", type=int, default=2)
    ap.add_argument("--n-time", type=int, default=None)
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--write-rpn", type=int, default=4)
    ap.add_argument("--read-rpn", type=int, default=4)
    ap.add_argument("--write-workers", type=int, default=2)
    ap.add_argument("--raw-oclass", default="S1")
    ap.add_argument("--raw-inflight", type=int, default=4)
    ap.add_argument("--lustre-stripe", type=int, default=1)
    ap.add_argument("--lustre-stripe-size", default="1M")
    ap.add_argument("--shard-slab", action="store_true")
    ap.add_argument("--no-drop-cache", action="store_true")
    ap.add_argument("--tag", default=datetime.datetime.now().strftime("%Y%m%d_%H%M%S"))
    ap.add_argument("--after", default=None)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    bes = [b.strip() for b in a.backends.split(",") if b.strip()]
    ks = [int(k) for k in a.concurrency.split(",") if k.strip()]
    nt = a.n_time or MODE_NT[a.mode]
    gib = nt * 8 * 3584 * 3584 * 4 / (1024**3)
    cdir = REPO / "benchmarks/results" / f"contend_{a.mode}_{a.tag}"
    cdir.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] {cdir} | nt={nt} ({gib:.1f} GiB/beam, max {max(ks)*gib/1024:.2f} TiB) | K={ks}x{a.nodes_per_job}N")

    user, prev = os.environ.get("USER", "adrianj"), a.after
    for r in range(1, a.repeats + 1):
        for k in ks:
            for be in bes:
                rd = cdir / f"{be}_K{k}_N{a.nodes_per_job}_r{r}"; rd.mkdir(parents=True, exist_ok=True)
                env = {
                    "OSTRICH_HOME": str(REPO), "CONTEND_BACKEND": be, "CONTEND_JOBS": str(k),
                    "CONTEND_NODES_PER_JOB": str(a.nodes_per_job), "CONTEND_RUN_DIR": str(rd),
                    "CONTEND_N_TIME": str(nt), "CONTEND_WRITE_RPN": str(a.write_rpn),
                    "CONTEND_READ_RPN": str(a.read_rpn), "CONTEND_WRITE_WORKERS": str(a.write_workers),
                    "CONTEND_LUSTRE_STRIPE": str(a.lustre_stripe), "CONTEND_LUSTRE_STRIPE_SIZE": a.lustre_stripe_size,
                    "CONTEND_ZARR_SHARDS": "1" if a.shard_slab else "0",
                    "CONTEND_DROP_CACHE": "0" if a.no_drop_cache else "1",
                    "CONTEND_TAG": f"{a.tag}_r{r}",
                    "CONTEND_ZARR_ROOT": f"/newlust/{user}/ostrich_contend/{a.tag}_{be}_K{k}_r{r}",
                    "RAW_DAOS_OCLASS": a.raw_oclass, "RAW_WRITE_INFLIGHT": str(a.raw_inflight),
                    "RAW_CUTOUT_BATCH": str(a.raw_inflight),
                }
                dep = f"afterany:{prev}" if prev else None
                prev = _sbatch(k * a.nodes_per_job, f"oc_{be}_K{k}r{r}", rd / "wave.%j.out", env, dep, a.dry_run)


if __name__ == "__main__":
    main()
