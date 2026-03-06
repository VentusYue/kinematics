import argparse
import os
import subprocess
from datetime import datetime
from typing import List

try:
    from tqdm import tqdm  # type: ignore
except Exception:  # pragma: no cover
    tqdm = None  # type: ignore


def _ckpt_stem(path: str) -> str:
    base = os.path.basename(path)
    for ext in [".pt", ".pth", ".ckpt", ".tar"]:
        if base.endswith(ext):
            base = base[: -len(ext)]
            break
    return base


def _parse_task_seeds(task_seeds: str | None, seed_start: int, seed_end: int) -> List[int]:
    if task_seeds is not None and str(task_seeds).strip() != "":
        parts = [p.strip() for p in str(task_seeds).split(",")]
        seeds = [int(p) for p in parts if p != ""]
        if len(seeds) == 0:
            raise ValueError("--task_seeds provided but parsed empty list")
        return seeds
    if int(seed_end) <= int(seed_start):
        raise ValueError("Require seed_end > seed_start when using range mode")
    return list(range(int(seed_start), int(seed_end)))


def _parse_int_list(csv: str | None) -> List[int]:
    if csv is None:
        return []
    parts = [p.strip() for p in str(csv).split(",")]
    vals = [int(p) for p in parts if p != ""]
    return vals


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run plot/plot_rnn_limit_cycle_gpt.py for multiple task seeds (same env+ckpt), "
            "saving exactly one image per task under its own subfolder."
        )
    )
    parser.add_argument("--ckpt_path", type=str, required=True)
    parser.add_argument("--env_name", type=str, required=True)

    parser.add_argument(
        "--task_seeds",
        type=str,
        default=None,
        help="Comma-separated list, e.g. '0,1,2'. If omitted, uses [seed_start, seed_end).",
    )
    parser.add_argument("--seed_start", type=int, default=0)
    parser.add_argument("--seed_end", type=int, default=1)

    parser.add_argument("--device", type=str, default=None, help="Forwarded to plot script (e.g. cuda/cpu).")
    parser.add_argument(
        "--env_seeds",
        type=str,
        default="0,1,2",
        help="Comma-separated env RNG seeds to run (e.g. '0,1,2').",
    )
    parser.add_argument("--target_trial", type=int, default=-1)
    parser.add_argument("--max_env_steps", type=int, default=50000)
    parser.add_argument("--min_trial_steps", type=int, default=400)
    parser.add_argument("--pca_dim", type=int, default=3, choices=[2, 3])
    parser.add_argument("--min_period", type=int, default=5)
    parser.add_argument("--max_period", type=int, default=400)
    parser.add_argument("--close_factor", type=float, default=0.75)
    parser.add_argument("--tail_steps", type=int, default=300)
    parser.add_argument("--seed_rng_seed", type=int, default=0, help="Forwarded (though we force sequential per-task).")

    parser.add_argument(
        "--output_root",
        type=str,
        default=None,
        help="Root output directory. If omitted, uses plot/rnn_limit_cycle_tasks/<env>/<ckpt_stem>/<timestamp>/",
    )
    parser.add_argument("--conda_env", type=str, default="ede", help="Conda env name for running the plot script.")
    parser.add_argument("--dry_run", action="store_true", default=False, help="Print commands but don't execute.")
    parser.add_argument(
        "--fail_fast",
        action="store_true",
        default=False,
        help="If set, abort on first failing task seed (default: continue).",
    )

    args = parser.parse_args()

    plot_script = os.path.join(os.path.dirname(__file__), "plot_rnn_limit_cycle_gpt.py")
    if not os.path.exists(plot_script):
        raise FileNotFoundError(f"Expected plot script at: {plot_script}")

    ckpt_stem = _ckpt_stem(str(args.ckpt_path))
    out_root = (
        str(args.output_root)
        if args.output_root is not None
        else os.path.join(
            os.path.dirname(__file__),
            "rnn_limit_cycle_tasks",
            str(args.env_name),
            str(ckpt_stem),
            datetime.now().strftime("%Y%m%d_%H%M%S"),
        )
    )
    os.makedirs(out_root, exist_ok=True)

    seeds = _parse_task_seeds(args.task_seeds, int(args.seed_start), int(args.seed_end))
    env_seeds = _parse_int_list(args.env_seeds)
    if len(env_seeds) == 0:
        raise ValueError("--env_seeds parsed empty list")

    print(f"Output root: {out_root}", flush=True)
    print(f"Env seeds ({len(env_seeds)}): {env_seeds}", flush=True)
    print(f"Task seeds ({len(seeds)}): {seeds}", flush=True)

    saved = []
    total = len(env_seeds) * len(seeds)
    iterator = [(e, s) for e in env_seeds for s in seeds]
    use_pbar = bool(tqdm is not None)
    if use_pbar:
        iterator = tqdm(iterator, total=total, desc=f"run {args.env_name} rnn", unit="job")  # type: ignore[assignment]

    for env_seed, s in iterator:  # type: ignore[misc]
        out_dir = os.path.join(out_root, f"env_seed_{int(env_seed)}", f"task_seed_{int(s)}")
        os.makedirs(out_dir, exist_ok=True)

        cmd = [
            "conda",
            "run",
            "-n",
            str(args.conda_env),
            "python",
            plot_script,
            "--ckpt_path",
            str(args.ckpt_path),
            "--env_name",
            str(args.env_name),
            "--env_seed",
            str(int(env_seed)),
            # Force a single task seed for this call.
            "--seed_start",
            str(int(s)),
            "--seed_end",
            str(int(s) + 1),
            "--max_tasks_to_try",
            "1",
            "--seed_mode",
            "sequential",
            "--progress",
            "0",
            "--out_dir",
            str(out_dir),
            # Forwarded knobs
            "--target_trial",
            str(int(args.target_trial)),
            "--max_env_steps",
            str(int(args.max_env_steps)),
            "--min_trial_steps",
            str(int(args.min_trial_steps)),
            "--pca_dim",
            str(int(args.pca_dim)),
            "--min_period",
            str(int(args.min_period)),
            "--max_period",
            str(int(args.max_period)),
            "--close_factor",
            str(float(args.close_factor)),
            "--tail_steps",
            str(int(args.tail_steps)),
            "--seed_rng_seed",
            str(int(args.seed_rng_seed)),
        ]
        if args.device is not None:
            cmd += ["--device", str(args.device)]

        if not use_pbar:
            print(" ".join(cmd), flush=True)
        if args.dry_run:
            saved.append(None)
            continue

        try:
            subprocess.run(cmd, check=True)
            saved.append(out_dir)
        except subprocess.CalledProcessError as e:
            msg = f"[warn] env_seed={int(env_seed)} task_seed={int(s)} failed (exit={e.returncode}). out_dir={out_dir}"
            if use_pbar and hasattr(iterator, "write"):
                iterator.write(msg)  # type: ignore[attr-defined]
            else:
                print(msg, flush=True)
            if bool(args.fail_fast):
                raise
            saved.append(None)

    ok = [p for p in saved if p is not None]
    print(f"Done. Completed {len(ok)}/{len(saved)} jobs under: {out_root}", flush=True)


if __name__ == "__main__":
    main()

