#!/usr/bin/env python3
"""Submit contention-free 4D I/O microbenchmarks across DAOS and Lustre."""
from __future__ import annotations
import argparse, datetime, os, subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def _sbatch(n: int, name: str, log: Path, env: dict[str, str], dep: str | None, dry: bool) -> str:
    exp = "ALL," + ",".join(f"{k}={v}" for k, v in env.items())
    cmd = ["sbatch", "--parsable", f"--nodes={n}", "--job-name", name, "--output", str(log)]
    if dep:
        cmd.append(f"--dependency={dep}")
    cmd += ["--export", exp, str(REPO / "benchmarks/run_io_micro.sh")]
    if dry:
        print("[DRYRUN]", " ".join(cmd))
        return f"DRY_{name}"
    jid = subprocess.check_output(cmd, text=True).strip().split(";")[0]
    print(f"[SUBMIT] {name:<26} nodes={n} dep={dep or '-'} -> job {jid}")
    return jid


def main() -> None:
    ap = argparse.ArgumentParser(description="Submit OSTRICH 4D I/O microbenchmarks")
    ap.add_argument("--mode", choices=["quick", "full", "scale"], default="quick")
    ap.add_argument("--backends", default="raw-daos,zarr-daos,zarr-lustre")
    ap.add_argument("--nodes", default=None)
    ap.add_argument("--n-time", type=int, default=None)
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--write-rpn", type=int, default=4)
    ap.add_argument("--read-rpn", type=int, default=4)
    ap.add_argument("--lustre-stripe", type=int, default=1)
    ap.add_argument("--lustre-stripe-size", default="1M")
    ap.add_argument("--lustre-mdts", type=int, default=1)
    ap.add_argument("--shard-slab", action="store_true")
    ap.add_argument("--no-drop-cache", action="store_true")
    ap.add_argument("--raw-oclass", default="S1")
    ap.add_argument("--raw-inflight", type=int, default=4)
    ap.add_argument("--write-workers", type=int, default=1)
    ap.add_argument("--split-rw", action="store_true")
    ap.add_argument("--tag", default=datetime.datetime.now().strftime("%Y%m%d_%H%M%S"))
    ap.add_argument("--after", default=None)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    bes = [b.strip() for b in a.backends.split(",") if b.strip()]
    nodes = [int(n) for n in (a.nodes or ("1,2,4,8" if a.mode == "scale" else "8")).split(",")]
    nt = a.n_time or (160 if a.mode == "quick" else 1800)
    cdir = REPO / "benchmarks/results" / f"micro_{a.mode}_{a.tag}"
    cdir.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] {cdir} | n_time={nt} | nodes={nodes} | reps={a.repeats} | split_rw={a.split_rw}")

    user, prev = os.environ.get("USER", "adrianj"), a.after
    for r in range(1, a.repeats + 1):
        for n in nodes:
            for be in bes:
                rd = cdir / f"{be}_N{n}_r{r}"; rd.mkdir(parents=True, exist_ok=True)
                env = {
                    "OSTRICH_HOME": str(REPO), "MICRO_BACKEND": be, "MICRO_N_TIME": str(nt),
                    "MICRO_WRITE_RPN": str(a.write_rpn), "MICRO_READ_RPN": str(a.read_rpn),
                    "MICRO_LUSTRE_STRIPE": str(a.lustre_stripe),
                    "MICRO_LUSTRE_STRIPE_SIZE": a.lustre_stripe_size,
                    "MICRO_LUSTRE_MDTS": str(a.lustre_mdts),
                    "MICRO_ZARR_SHARDS": "1" if a.shard_slab else "0",
                    "MICRO_DROP_CACHE": "0" if a.no_drop_cache else "1",
                    "MICRO_WRITE_WORKERS": str(a.write_workers),
                    "RAW_DAOS_OCLASS": a.raw_oclass,
                    "RAW_WRITE_INFLIGHT": str(a.raw_inflight),
                    "RAW_CUTOUT_BATCH": str(a.raw_inflight),
                    "MICRO_CONT": f"ostrich_m_{be.replace('-', '_')}_N{n}_r{r}_{a.tag}",
                    "MICRO_ZARR_DIR": f"/newlust/{user}/ostrich_micro/{a.tag}_{be}_N{n}_r{r}",
                }
                dep = f"afterany:{prev}" if prev else None
                if a.split_rw:
                    w = _sbatch(n, f"om_{be}_N{n}r{r}_w", rd / "write.%j.out", {**env, "MICRO_PHASE": "write", "MICRO_KEEP_CUBE": "1"}, dep, a.dry_run)
                    prev = _sbatch(n, f"om_{be}_N{n}r{r}_r", rd / "read.%j.out", {**env, "MICRO_PHASE": "read", "MICRO_KEEP_CUBE": "0"}, f"afterok:{w}", a.dry_run)
                else:
                    prev = _sbatch(n, f"om_{be}_N{n}r{r}", rd / "micro.%j.out", {**env, "MICRO_PHASE": "all"}, dep, a.dry_run)


if __name__ == "__main__":
    main()
