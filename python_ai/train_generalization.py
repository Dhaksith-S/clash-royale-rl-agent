"""Fine-tune epoch 250 against varied opponents, without forgetting the mirror.

Reuses what already exists rather than inventing a second trainer:

    opponent       MicroRoyaleEnv `opponent`: "builtin" (C++ heuristic) and
                   "teacher" (opponents/teacher.py), at the pool's decks
    decks          opponents/deck_pool.py's meta pool, PFSP-weighted per worker
    PPO            python_ai.rl.base_trainer + rl.ppo, unchanged
    checkpoint     HackathonTrainer (train_hackathon.py) -- format hackathon-v1,
                   obs 13,977, same MicroRoyaleNet architecture
    curriculum     held-out decks excluded from training; teacher stage 4

Why fine-tune instead of restarting: the mirror matchup is where epoch 250 is
strong (98% vs the heuristic at 1.0x, 49/50), and that skill is worth keeping.
Every worker set here includes mirror workers; the others play held-out-free
meta decks against the teacher. Three decks are never trained on so the
evaluation can test transfer to decks the run has never seen.

The run directory is separate (`runs/hackathon-generalization/`). `--init` is
read, verified, then COPIED into the new checkpoint directory; the original
`runs/hackathon-main/` is never written to. Resuming is `--resume` against
that copy, so a later restart continues from the newest epoch.

    # smoke test (this is the only run you should start today)
    python_ai/venv/Scripts/python.exe python_ai/train_generalization.py --smoke

    # the real run, launched manually
    python_ai/venv/Scripts/python.exe python_ai/train_generalization.py `
        --init "C:/Class Royale/integration/checkpoints/epoch_250.pt" `
        --updates 400 --num-envs 8

Expected resource use: CPU-only (torch uses CUDA when available; the loop is
CPU-bound on the engine, so an 8-worker run keeps ~8 cores busy and ~1.5-2 GB
of RAM plus the CUDA context if a GPU is present). An update is 8 workers x 100
steps; on this machine the 250-epoch run averaged ~1,000 episodes per minute,
so 400 updates (~40k episodes, 4-5x the original 7,994) is roughly 30-45 min.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import python_ai  # noqa: E402

import clash_royale_env as E  # noqa: E402
import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from python_ai.deck import DEFAULT_DECK  # noqa: E402
from python_ai.envs import gym_wrapper, scenarios  # noqa: E402
from python_ai.eval.match_outcome import score_from_towers  # noqa: E402
from python_ai.opponents import deck_pool  # noqa: E402
from python_ai.rl.config import PPOConfig  # noqa: E402
from python_ai.train_hackathon import HackathonTrainer, read_checkpoint  # noqa: E402

CE = E.ClashRoyaleEnv
FORMAT = "hackathon-v1"
OBS_SIZE = 13977
RUN_DIR = ROOT / "runs" / "hackathon-generalization"
EVAL_SEED = 880001          # held out from every training seed used so far

#: Never trained on, only evaluated on: transfer to unseen decks.
HOLDOUT_DECKS = ("royal_hogs_furnace", "graveyard_control", "mega_knight_ram")

#: Teacher rungs for the non-mirror workers. Stage 4 is the rung the old
#: six-rung stage 4 mapped to (`remap_legacy_stage(4)`); stage 3 adds variety
#: without dropping below what the pool evaluation already faced.
TEACHER_STAGES = (3, 4)

#: Fraction of workers on the mirror (C++ heuristic, same deck). A third is
#: enough to keep the Hog Cycle matchup while two thirds explore new decks.
MIRROR_FRACTION = 1 / 3


def training_pool_names() -> list[str]:
    """Every pool deck except the held-out three."""
    return [d.name for d in deck_pool.load_pool()
            if d.name not in HOLDOUT_DECKS]


def make_env(index: int, *, mirror: bool):
    """One fine-tuning worker. `mirror` is decided from the worker count in
    `build_envs`, so a resume rebuilds the same worker set and no global state
    has to survive process spawn.
    """
    def _init():
        if mirror:
            return gym_wrapper.MicroRoyaleEnv({
                "ai_deck": list(DEFAULT_DECK),
                # The mirror: the heuristic plays our deck back, so the
                # original matchup stays in the mix.
                "opp_deck": list(DEFAULT_DECK),
                "opponent": "builtin",
                "defensive_scenario_prob": scenarios.SCENARIO_INJECTION_PROB,
                "scenario_seed": index,
            })
        return gym_wrapper.MicroRoyaleEnv({
            "ai_deck": list(DEFAULT_DECK),
            "opponent": "teacher",
            "teacher_stage": TEACHER_STAGES[index % len(TEACHER_STAGES)],
            "deck_pool": training_pool_names(),
            "defensive_scenario_prob": scenarios.SCENARIO_INJECTION_PROB,
            "scenario_seed": index,
        })
    return _init


def _dev(net):
    return next(net.parameters()).device


def greedy_engine_episode(net, game, seed: int, max_steps: int = 400) -> float:
    """One greedy episode against the engine's own opponent. Win 1 / draw 0.5 / loss 0."""
    dev = _dev(net)
    game.seed(int(seed))
    obs = game.reset()
    hid = (torch.zeros(1, 256, device=dev), torch.zeros(1, 256, device=dev))
    for _ in range(max_steps):
        t = torch.as_tensor(np.asarray(obs, np.float32),
                            device=dev).unsqueeze(0)
        with torch.no_grad():
            feats, emb, spatial = net.extract_features(t)
            logits, _, _, _, hid = net.step_lstm_and_card(
                feats, hid, net.affordability_mask(t))
            slot = int(logits.argmax())
            cell = int(net.placement_given_card(
                hid[0], emb, torch.tensor([slot], device=dev), t,
                spatial).argmax())
        x, y = net.cell_to_xy(torch.tensor([cell], device=dev))
        result = game.step(slot, float(x), float(y), 10)
        obs = result.observation
        if result.done:
            break
    return score_from_towers(game, 0)


def greedy_wrapper_episode(net, env, seed: int, max_steps: int = 400) -> float:
    """One greedy episode through MicroRoyaleEnv (teacher or pool opponent)."""
    dev = _dev(net)
    obs, _ = env.reset(seed=int(seed))
    hid = (torch.zeros(1, 256, device=dev), torch.zeros(1, 256, device=dev))
    for _ in range(max_steps):
        t = torch.as_tensor(np.asarray(obs, np.float32),
                            device=dev).unsqueeze(0)
        with torch.no_grad():
            feats, emb, spatial = net.extract_features(t)
            logits, _, _, _, hid = net.step_lstm_and_card(
                feats, hid, net.affordability_mask(t))
            slot = int(logits.argmax())
            cell = int(net.placement_given_card(
                hid[0], emb, torch.tensor([slot], device=dev), t,
                spatial).argmax())
        x, y = net.cell_to_xy(torch.tensor([cell], device=dev))
        obs, _r, term, trunc, _info = env.step({
            "card_index": np.array([slot]),
            "target_x": np.array([[float(x)]]),
            "target_y": np.array([[float(y)]]),
        })
        if term or trunc:
            break
    return score_from_towers(env.game, 0)


class GeneralizationTrainer(HackathonTrainer):
    """HackathonTrainer (PPO + resume) with a varied opponent set and a held-out eval."""

    pipeline_name = "generalization"

    def build_envs(self):
        # Mirrors the base builder; the worker factory is the only change. The
        # mirror workers come first, and `round` is deterministic, so a resume
        # is the same set.
        mirrors = round(self.cfg.num_envs * MIRROR_FRACTION)
        return gym.vector.SyncVectorEnv([
            make_env(i, mirror=i < mirrors)
            for i in range(self.cfg.num_envs)])

    def evaluate_epoch(self, net, epoch):
        net.eval()
        results = []
        try:
            # 1. The original matchup, at the protocol train_hackathon used,
            #    so forgetting is visible as a fall from ~98%.
            wins = [greedy_engine_episode(
                net, CE(list(DEFAULT_DECK), list(DEFAULT_DECK), 3600),
                EVAL_SEED + i) for i in range(self.args.eval_mirror)]
            results.append({"opponent": "builtin mirror", "stage": None,
                            "n": len(wins), "win_rate": float(np.mean(wins))})
            # 2. The held-out decks, never trained on.
            for name in HOLDOUT_DECKS:
                deck = next(d for d in deck_pool.load_pool() if d.name == name)
                env = gym_wrapper.MicroRoyaleEnv({
                    "ai_deck": list(DEFAULT_DECK),
                    "opp_deck": list(deck.card_ids),
                    "opponent": "teacher",
                    "teacher_stage": TEACHER_STAGES[-1],
                })
                games = [greedy_wrapper_episode(net, env, EVAL_SEED + 1000 + i)
                         for i in range(self.args.eval_holdout)]
                results.append({"opponent": name,
                                "stage": TEACHER_STAGES[-1],
                                "n": len(games),
                                "win_rate": float(np.mean(games))})
        finally:
            net.train()
        record = {"epoch": epoch, "eval_seed": EVAL_SEED,
                  "results": results,
                  "mirror_win_rate": results[0]["win_rate"],
                  "holdout_win_rate": float(np.mean(
                      [r["win_rate"] for r in results[1:]]))}
        out_dir = Path(self.args.checkpoints).parent / "eval"
        out_dir.mkdir(parents=True, exist_ok=True)
        with (out_dir / f"eval_epoch_{epoch:03d}.json").open("w") as fh:
            json.dump(record, fh, indent=2)
        print(f"  eval@ep{epoch}: mirror {record['mirror_win_rate']:.3f} "
              f"(n={results[0]['n']}), held-out decks "
              f"{record['holdout_win_rate']:.3f} "
              f"(n={results[1]['n']} each)", flush=True)
        with self.args.log.open("a") as fh:
            fh.write(json.dumps(record, separators=(",", ":")) + "\n")


def seed_from_init(args) -> None:
    """Verify `--init` and copy it into this run's checkpoint directory.

    The copy is the resumable lineage: the original file is only read. An
    existing newest epoch means a resume, and a DIFFERENT init is refused
    rather than silently ignored.
    """
    if args.init is None:
        return
    init = args.init.resolve()
    if not init.is_file():
        raise SystemExit(f"--init does not exist: {init}")
    blob = read_checkpoint(init, "cpu")              # format/obs/bc_done
    if list(blob["deck"]) != list(DEFAULT_DECK):
        raise SystemExit("--init was trained on a different deck")
    args.checkpoints.mkdir(parents=True, exist_ok=True)
    target = args.checkpoints / init.name
    existing = sorted(args.checkpoints.glob("epoch_*.pt"))
    if existing and existing[-1].name != init.name:
        raise SystemExit(
            f"{args.checkpoints} already holds {existing[-1].name}; resuming "
            f"with --resume, not from {init.name}")
    if not target.exists():
        shutil.copy2(init, target)
        print(f"seeded {target} from {init} (original untouched)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    ap.add_argument("--num-envs", type=int, default=8)
    ap.add_argument("--updates", type=int, default=0,
                    help="PPO updates (required unless --seconds or --smoke)")
    ap.add_argument("--seconds", type=float, default=0)
    ap.add_argument("--rollout-steps", type=int, default=100)
    ap.add_argument("--checkpoint-every", type=int, default=25)
    ap.add_argument("--seed", type=int, default=4242)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--init", type=Path,
                    default=ROOT / "integration" / "checkpoints" / "epoch_250.pt")
    ap.add_argument("--checkpoints", type=Path,
                    default=RUN_DIR / "checkpoints")
    ap.add_argument("--log", type=Path, default=RUN_DIR / "progress.jsonl")
    ap.add_argument("--eval-mirror", type=int, default=20,
                    help="mirror games per evaluation")
    ap.add_argument("--eval-holdout", type=int, default=5,
                    help="held-out games per deck per evaluation")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--smoke", action="store_true",
                    help="1 update, 4 workers, small eval: pipeline check only")
    args = ap.parse_args()

    if args.smoke:
        # Short on purpose. Not overridden by default flags above.
        args.num_envs = min(args.num_envs, 4)
        args.updates = 1
        args.checkpoint_every = 1
        args.rollout_steps = 50
        args.eval_mirror = 6
        args.eval_holdout = 2
        args.checkpoints = RUN_DIR / "smoke" / "checkpoints"
        args.log = RUN_DIR / "smoke" / "progress.jsonl"
        args.resume = False
        if args.checkpoints.exists():
            shutil.rmtree(args.checkpoints)
    elif not args.updates and not args.seconds:
        # Never launch an unbounded run: print the command instead.
        print("Refusing to start without a limit. Use --smoke, --updates N or "
              "--seconds T.\nExample:\n  python_ai/venv/Scripts/python.exe "
              "python_ai/train_generalization.py --updates 400 --num-envs 8")
        return

    seed_from_init(args)
    # The seeded copy is the input to resume; the original is never opened for
    # writing.
    args.resume = True

    use_cuda = torch.cuda.is_available() and args.device != "cpu"
    device = torch.device("cuda" if use_cuda else "cpu")
    torch.set_num_threads(args.threads)
    if device.type == "cuda":
        total = torch.cuda.get_device_properties(device).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, 4 * 1024**3 / total))

    chunk = min(args.rollout_steps, 25)
    if args.rollout_steps % chunk:
        ap.error("--rollout-steps above 25 must be divisible by 25")
    cfg = PPOConfig(num_envs=args.num_envs, update_timestep=args.rollout_steps,
                    bptt_chunk=chunk, ppo_epochs=2, num_minibatches=8,
                    seed=args.seed)
    trainer = GeneralizationTrainer(args, cfg, device)
    print(f"generalization fine-tune: init={args.init.name} "
          f"workers={args.num_envs} mirror_fraction={MIRROR_FRACTION:.2f} "
          f"heldout={HOLDOUT_DECKS} device={device}", flush=True)
    trainer.run()


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
