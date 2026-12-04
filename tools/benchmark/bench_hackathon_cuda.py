"""Measure fresh Phase1Trainer rollout and PPO throughput on CUDA."""
import argparse
import multiprocessing
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import python_ai  # Load the engine path and BLAS settings before torch.
import torch

from python_ai.rl.config import PPOConfig
from python_ai.trainers.train import Phase1Trainer


def measure(num_envs, seconds):
    cfg = PPOConfig(num_envs=num_envs, update_timestep=100, bptt_chunk=25,
                    ppo_epochs=2, num_minibatches=8, seed=42)
    with tempfile.TemporaryDirectory(prefix="royale-cuda-") as directory:
        trainer = Phase1Trainer(cfg)
        trainer.weight_path = str(Path(directory) / "unused.pth")
        trainer.log_dir = str(Path(directory) / "tensorboard")
        try:
            trainer.setup()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            rollout_seconds = 0.0
            steps = updates = 0
            while time.perf_counter() - start < seconds:
                rollout_start = time.perf_counter()
                trainer.collect_rollout()
                torch.cuda.synchronize()
                rollout_seconds += time.perf_counter() - rollout_start
                stats = trainer.run_update()
                trainer.log_update(stats)
                trainer.buffer.clear()
                trainer._hx = trainer._hx.detach()
                trainer._cx = trainer._cx.detach()
                torch.cuda.synchronize()
                updates += 1
                steps += cfg.num_envs * cfg.update_timestep
                print(f"envs={num_envs} update={updates} steps={steps} "
                      f"wall_s={time.perf_counter() - start:.1f}", flush=True)
            elapsed = time.perf_counter() - start
            throughput = steps / elapsed
            mib = 1024 ** 2
            print(f"envs={num_envs} wall_s={elapsed:.1f} steps={steps} "
                  f"train_steps_per_s={throughput:.1f} "
                  f"rollout_steps_per_s={steps / rollout_seconds:.1f} "
                  f"peak_allocated_mib={torch.cuda.max_memory_allocated() / mib:.1f} "
                  f"peak_reserved_mib={torch.cuda.max_memory_reserved() / mib:.1f}",
                  flush=True)
            return throughput
        finally:
            if trainer.writer is not None:
                trainer.writer.close()
            if trainer.envs is not None:
                trainer.envs.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=180)
    parser.add_argument("--num-envs", type=int, nargs="+", default=[8, 10, 12])
    parser.add_argument("--tune-seconds", type=float, default=20)
    args = parser.parse_args()
    if args.seconds <= 0 or args.tune_seconds <= 0 or any(n <= 0 for n in args.num_envs):
        parser.error("durations and environment counts must be positive")
    if not torch.cuda.is_available():
        parser.error(f"torch {torch.__version__}: torch.cuda.is_available() is False")
    print(f"torch={torch.__version__} CUDA={torch.version.cuda} "
          f"GPU={torch.cuda.get_device_name()} available=True", flush=True)
    torch.set_num_threads(4)
    best = args.num_envs[0]
    if len(args.num_envs) > 1:
        rates = {n: measure(n, args.tune_seconds) for n in args.num_envs}
        best = max(rates, key=rates.get)
    print(f"Timed run with {best} environments", flush=True)
    measure(best, args.seconds)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
