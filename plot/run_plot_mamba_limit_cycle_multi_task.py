import os
import argparse

from plot_mamba_limit_cycle import plot_one_task


def _parse_task_seeds(task_seeds: str | None, seed_start: int, seed_end: int):
    if task_seeds is not None and str(task_seeds).strip() != "":
        parts = [p.strip() for p in str(task_seeds).split(",")]
        seeds = [int(p) for p in parts if p != ""]
        if len(seeds) == 0:
            raise ValueError("--task_seeds provided but parsed empty list")
        return seeds
    if int(seed_end) <= int(seed_start):
        raise ValueError("Require seed_end > seed_start when using range mode")
    return list(range(int(seed_start), int(seed_end)))


def main():
    parser = argparse.ArgumentParser(
        description="Run plot/plot_mamba_limit_cycle.py across multiple Procgen tasks (level seeds)."
    )
    parser.add_argument(
        "--model_path",
        type=str,
        required=True,
        help="Single checkpoint path (same env).",
    )
    parser.add_argument("--env_name", type=str, required=True)
    parser.add_argument("--num_steps", type=int, default=2000)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--env_seed", type=int, default=123, help="RNG seed for the env (kept same across tasks).")

    parser.add_argument(
        "--task_seeds",
        type=str,
        default=None,
        help="Comma-separated list, e.g. '0,1,2'. If omitted, uses [seed_start, seed_end).",
    )
    parser.add_argument("--seed_start", type=int, default=0)
    parser.add_argument("--seed_end", type=int, default=10)

    parser.add_argument("--distribution_mode", type=str, default="hard")
    parser.add_argument("--paint_vel_info", action="store_true", default=False)
    parser.add_argument("--use_sequential_levels", action="store_true", default=False)
    parser.add_argument("--no_ret_normalization", action="store_true", default=False)
    parser.add_argument("--alpha", type=float, default=0.2)

    parser.add_argument(
        "--output_root",
        type=str,
        default=None,
        help="Root output directory. If omitted, uses plot/mamba_limit_cycle_tasks/<env_name>/<ckpt_stem>/",
    )

    args = parser.parse_args()

    ckpt_stem = os.path.basename(args.model_path).replace(".tar", "")
    out_root = (
        args.output_root
        if args.output_root is not None
        else os.path.join(os.path.dirname(__file__), "mamba_limit_cycle_tasks", args.env_name, ckpt_stem)
    )
    os.makedirs(out_root, exist_ok=True)

    seeds = _parse_task_seeds(args.task_seeds, args.seed_start, args.seed_end)
    print(f"Output folder: {out_root}")
    print(f"Running {len(seeds)} tasks for env={args.env_name}: {seeds}")

    saved = []
    for s in seeds:
        out_png = plot_one_task(
            model_path=args.model_path,
            env_name=args.env_name,
            num_steps=int(args.num_steps),
            device=str(args.device),
            task_seed=int(s),
            env_seed=int(args.env_seed),
            distribution_mode=str(args.distribution_mode),
            paint_vel_info=bool(args.paint_vel_info),
            use_sequential_levels=bool(args.use_sequential_levels),
            no_ret_normalization=bool(args.no_ret_normalization),
            output_root=str(out_root),
            alpha=float(args.alpha),
        )
        saved.append(out_png)

    ok = [p for p in saved if p is not None]
    print(f"Done. Saved {len(ok)}/{len(saved)} plots under: {out_root}")


if __name__ == "__main__":
    main()

