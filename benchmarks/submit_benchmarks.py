#!/usr/bin/env python3
"""Submit contention-free Slurm storage benchmarks: raw-daos vs zarr-daos vs zarr-posix."""
from __future__ import annotations
import argparse, datetime, os, re, subprocess, sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DEFAULT_MS = "/newlust/adrianj/askap_ms/scienceData.EMU_2129-04B.SB75059.EMU_2129-04B.beam20_averaged_cal.leakage.ms"
DEFAULT_FITS = "/newlust/zarr_lustre_tmp/vaster_4d_1800x8/deep_model-MFS-image.fits"


def _cli_choices(script: Path) -> list[str]:
    import ast
    for node in ast.walk(ast.parse(script.read_text())):
        if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "add_argument":
            if any(isinstance(a, ast.Constant) and a.value == "--backend" for a in node.args):
                for kw in node.keywords:
                    if kw.arg == "choices" and isinstance(kw.value, (ast.List, ast.Tuple)):
                        return [e.value for e in kw.value.elts if isinstance(e, ast.Constant) and isinstance(e.value, str)]
    return []


def _resolve_backend(canon: str, choices: list[str], stage: str) -> str:
    if not choices or canon in choices:
        return canon
    aliases = {
        "raw-daos": ("raw-daos", "daos-raw", "raw_daos"),
        "zarr-daos": ("zarr-daos", "daos", "daos-zarr", "zarr_daos"),
        "zarr-posix": ("zarr-posix", "zarr-lustre", "posix", "zarr", "lustre", "zarr_posix"),
    }
    for cand in aliases.get(canon, (canon,)):
        if cand in choices:
            return cand
    raise SystemExit(f"ERROR: backend '{canon}' not in {stage} choices {choices}")


def _sbatch(nodes: int, name: str, log: Path, env: dict[str, str], dep: str | None, dry: bool) -> str:
    exp = "ALL," + ",".join(f"{k}={v}" for k, v in env.items())
    cmd = ["sbatch", "--parsable", f"--nodes={nodes}", "--job-name", name, "--output", str(log)]
    if dep:
        cmd.append(f"--dependency={dep}")
    cmd += ["--export", exp, str(REPO / "benchmarks/run_bench_one.sh")]
    if dry:
        print("[DRYRUN]", " ".join(cmd))
        return f"DRY_{name}"
    jid = subprocess.check_output(cmd, text=True).strip().split(";")[0]
    print(f"[SUBMIT] {name:<28} nodes={nodes} dep={dep or '-'} -> job {jid}")
    return jid


def main() -> None:
    ap = argparse.ArgumentParser(description="Submit OSTRICH storage benchmarks")
    ap.add_argument("--mode", choices=["quick", "full", "scale"], default="quick")
    ap.add_argument("--backends", default="raw-daos,zarr-daos,zarr-posix")
    ap.add_argument("--nodes", default=None)
    ap.add_argument("--n-time", type=int, default=None)
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--lustre-stripe", type=int, default=1)
    ap.add_argument("--split-rw", action="store_true")
    ap.add_argument("--ms", default=DEFAULT_MS)
    ap.add_argument("--cont-fits", default=DEFAULT_FITS)
    ap.add_argument("--tag", default=datetime.datetime.now().strftime("%Y%m%d_%H%M%S"))
    ap.add_argument("--after", default=None, help="Chain first job via afterany:<jobid>")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    for lbl, p in (("MS", a.ms), ("continuum FITS", a.cont_fits)):
        if not Path(p).exists():
            if a.dry_run:
                print(f"[WARN] Missing {lbl}: {p}")
            else:
                raise SystemExit(f"ERROR: Missing {lbl}: {p}")

    s1_ch = _cli_choices(REPO / "src/ostrich/stages/stage1_image.py")
    s2_ch = _cli_choices(REPO / "src/ostrich/stages/stage2_search.py")
    print(f"[INFO] stage1: {s1_ch or '(any)'} | stage2: {s2_ch or '(any)'}")

    backends = [b.strip() for b in a.backends.split(",") if b.strip()]
    nodes = [int(n) for n in (a.nodes or ("1,2,4,8" if a.mode == "scale" else "8")).split(",")]
    nt = a.n_time or (160 if a.mode == "quick" else 1800)
    cdir = REPO / "benchmarks/results" / f"{a.mode}_{a.tag}"
    cdir.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] {cdir} | n_time={nt} | nodes={nodes} | reps={a.repeats} | split_rw={a.split_rw}")

    user, prev = os.environ.get("USER", "adrianj"), a.after
    for r in range(1, a.repeats + 1):
        for n in nodes:
            for be in backends:
                rd = cdir / f"{be}_N{n}_r{r}"; rd.mkdir(parents=True, exist_ok=True)
                env = {
                    "OSTRICH_HOME": str(REPO), "OSTRICH_PROFILE": "askap", "BENCH_BACKEND": be,
                    "BENCH_S1_BACKEND": _resolve_backend(be, s1_ch, "stage1"),
                    "BENCH_S2_BACKEND": _resolve_backend(be, s2_ch, "stage2"),
                    "BENCH_N_TIME": str(nt), "BENCH_RUN_DIR": str(rd), "BENCH_MS": a.ms,
                    "BENCH_CONT_FITS": a.cont_fits, "BENCH_LUSTRE_STRIPE": str(a.lustre_stripe),
                    "BENCH_CONT": f"ostrich_b_{be.replace('-', '_')}_N{n}_r{r}_{a.tag}",
                    "BENCH_ZARR_DIR": f"/newlust/{user}/ostrich_bench/{a.tag}_{be}_N{n}_r{r}",
                }
                dep = f"afterany:{prev}" if prev else None
                if a.split_rw:
                    w = _sbatch(n, f"ob_{be}_N{n}r{r}_w", rd / "write.%j.out", {**env, "BENCH_PHASE": "write", "BENCH_KEEP_CUBE": "1"}, dep, a.dry_run)
                    prev = _sbatch(n, f"ob_{be}_N{n}r{r}_r", rd / "read.%j.out", {**env, "BENCH_PHASE": "read", "BENCH_KEEP_CUBE": "0"}, f"afterok:{w}", a.dry_run)
                else:
                    prev = _sbatch(n, f"ob_{be}_N{n}r{r}", rd / "bench.%j.out", {**env, "BENCH_PHASE": "all"}, dep, a.dry_run)


if __name__ == "__main__":
    main()
