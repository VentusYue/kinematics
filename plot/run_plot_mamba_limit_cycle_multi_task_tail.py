import os
import json
import argparse
from datetime import datetime

from plot_mamba_limit_cycle_tail import plot_one_task_tail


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
    parser = argparse.ArgumentParser(description="Batch plot: only plot the last tail segment per task.")
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--env_name", type=str, required=True)
    parser.add_argument("--num_steps", type=int, default=2000)
    parser.add_argument("--device", type=str, default="cuda")

    parser.add_argument("--env_seed", type=int, default=123)
    parser.add_argument("--distribution_mode", type=str, default="hard")
    parser.add_argument("--paint_vel_info", action="store_true", default=False)
    parser.add_argument("--use_sequential_levels", action="store_true", default=False)
    parser.add_argument("--no_ret_normalization", action="store_true", default=False)

    parser.add_argument("--tail_frac", type=float, default=0.2)
    parser.add_argument("--tail_steps", type=int, default=0)
    parser.add_argument("--tail_after_last_done", type=int, default=1)
    parser.add_argument("--min_period", type=int, default=5)
    parser.add_argument("--max_period", type=int, default=400)
    parser.add_argument("--close_factor", type=float, default=0.75)
    parser.add_argument("--plot_alpha", type=float, default=0.15)
    parser.add_argument("--plot_mode", type=str, default="time", choices=["time", "overlap"])
    parser.add_argument("--plot_cmap", type=str, default="viridis")
    parser.add_argument("--save_npz", type=int, default=1)
    parser.add_argument("--min_tail_step_scale", type=float, default=1e-3)
    parser.add_argument("--min_tail_std", type=float, default=1e-3)

    parser.add_argument("--task_seeds", type=str, default=None)
    parser.add_argument("--seed_start", type=int, default=0)
    parser.add_argument("--seed_end", type=int, default=10)

    parser.add_argument(
        "--output_root",
        type=str,
        default=None,
        help="If omitted, uses plot/mamba_limit_cycle_tail_tasks/<env>/<ckpt_stem>/<timestamp>/",
    )

    args = parser.parse_args()

    ckpt_stem = os.path.basename(args.model_path).replace(".tar", "")
    out_root = (
        args.output_root
        if args.output_root is not None
        else os.path.join(
            os.path.dirname(__file__),
            "mamba_limit_cycle_tail_tasks",
            args.env_name,
            ckpt_stem,
            datetime.now().strftime("%Y%m%d_%H%M%S"),
        )
    )
    os.makedirs(out_root, exist_ok=True)

    seeds = _parse_task_seeds(args.task_seeds, args.seed_start, args.seed_end)
    print(f"Output folder: {out_root}")
    print(f"Running {len(seeds)} tasks: {seeds}")

    tail_steps = int(args.tail_steps)
    tail_steps = None if tail_steps <= 0 else tail_steps

    out_jsonl = os.path.join(out_root, "metrics.jsonl")
    with open(out_jsonl, "a") as f:
        for s in seeds:
            metrics = plot_one_task_tail(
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
                tail_frac=float(args.tail_frac),
                tail_steps=tail_steps,
                tail_after_last_done=bool(int(args.tail_after_last_done) != 0),
                min_period=int(args.min_period),
                max_period=int(args.max_period),
                close_factor=float(args.close_factor),
                plot_alpha=float(args.plot_alpha),
                plot_mode=str(args.plot_mode),
                plot_cmap=str(args.plot_cmap),
                save_npz=bool(int(args.save_npz) != 0),
                min_tail_step_scale=float(args.min_tail_step_scale),
                min_tail_std=float(args.min_tail_std),
            )
            f.write(json.dumps(metrics, ensure_ascii=False) + "\n")
            f.flush()

    print(f"Done. Metrics saved to: {out_jsonl}")


if __name__ == "__main__":
    main()

