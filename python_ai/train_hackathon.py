"""Train MicroRoyaleNet from scratch with scripted imitation, PPO, and evaluation."""
from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import python_ai

import clash_royale_env
import gymnasium as gym
import numpy as np
import torch

from python_ai.deck import DEFAULT_DECK
from python_ai.envs.gym_wrapper import MicroRoyaleEnv
from python_ai.models.net import MicroRoyaleNet
from python_ai.rl import abilities
from python_ai.rl.base_trainer import BaseTrainer
from python_ai.rl.config import PPOConfig
from python_ai.trainers.bc_pretrain import collect_demonstrations, train_bc

FORMAT = "hackathon-v1"
EVAL_SEED = 71501
EVAL_GAMES = 50
EVAL_BATCH = 25
MATCH_TICKS = 3600
OBS_SIZE = 13977
ENGINE = clash_royale_env.ClashRoyaleEnv
OPPONENT = "builtin-heuristic-mirror"


def make_env():
    return MicroRoyaleEnv({"opponent": "builtin", "offensive_scenario_prob": 0.0})


def sample_logits(logits, rng):
    return torch.multinomial(logits.softmax(dim=-1), 1, generator=rng).squeeze(-1)


@torch.inference_mode()
def evaluate(net, deck, device, epoch):
    """Reuse the same engine seeds, decks and action RNG across checkpoints."""
    rng = torch.Generator(device=device).manual_seed(EVAL_SEED)
    net.eval()
    rewards = np.zeros(EVAL_GAMES, dtype=np.float64)
    placements = []
    ability_slots = abilities.ability_engine_slots(deck)
    try:
        for first in range(0, EVAL_GAMES, EVAL_BATCH):
            games = {}
            observations = {}
            for index in range(first, min(first + EVAL_BATCH, EVAL_GAMES)):
                game = ENGINE(list(deck), list(deck), MATCH_TICKS)
                game.seed(EVAL_SEED + index)
                games[index] = game
                observations[index] = game.reset()

            active = list(games)
            hx = cx = torch.zeros((len(active), net.LSTM_HIDDEN), device=device)
            while active:
                obs = torch.as_tensor(np.asarray([observations[i] for i in active],
                                                 dtype=np.float32), device=device)
                feats, embeds, spatial, hires = net.extract_features_hires(obs)
                logits, ab1, ab2, _, (hx, cx) = net.step_lstm_and_card(
                    feats, (hx, cx), net.affordability_mask(obs))
                cards = sample_logits(logits, rng)
                cells = sample_logits(net.placement_given_card(
                    hx, embeds, cards, obs, spatial, hires_map=hires), rng)
                x, y = net.cell_to_xy(cells)
                actions = torch.stack((cards, x, y), dim=1).cpu().tolist()
                ability_choices = {slot: sample_logits(logits, rng).tolist()
                                   for slot, logits in zip(ability_slots, (ab1, ab2))}
                survivors = []
                for row, (index, (slot, tx, ty)) in enumerate(zip(active, actions)):
                    game = games[index]
                    card = game.get_hand()[int(slot)] if slot < net.hand_size else None
                    tick = game.get_current_tick()
                    result = game.step(int(slot), float(tx), float(ty), 10,
                                       bool(ability_choices.get(1) and ability_choices[1][row]),
                                       bool(ability_choices.get(2) and ability_choices[2][row]))
                    if card is not None and game.get_last_played_tick(0, card) == tick:
                        placements.append({"game": index + 1, "tick": tick,
                                           "card": int(card), "x": int(tx), "y": int(ty)})
                    rewards[index] += result.reward
                    if not result.done:
                        observations[index] = result.observation
                        survivors.append(row)
                    else:
                        # Release the completed game's replay buffer.
                        del games[index], observations[index]
                active = [active[row] for row in survivors]
                hx, cx = hx[survivors], cx[survivors]
    finally:
        net.train()
    return {"epoch": epoch, "games": EVAL_GAMES, "seed": EVAL_SEED,
            "opponent": OPPONENT, "win_rate": float((rewards > 0.5).mean()),
            "mean_reward": float(rewards.mean()), "placements": placements}


def logged_epochs(path):
    """Drop only a torn final line left by an interrupted append."""
    if not path.exists():
        return set()
    epochs = set()
    with path.open("r+b") as stream:
        while True:
            offset = stream.tell()
            line = stream.readline()
            if not line:
                break
            if not line.endswith(b"\n"):
                stream.truncate(offset)
                break
            epoch = int(json.loads(line)["epoch"])
            if epoch in epochs:
                raise ValueError(f"{path}: duplicate evaluation for epoch {epoch}")
            epochs.add(epoch)
    return epochs


def append_evaluation(path, result):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("ab") as stream:
        stream.write((json.dumps(result, separators=(",", ":")) + "\n").encode("utf-8"))
        stream.flush()
        os.fsync(stream.fileno())


def report(result):
    print(f"epoch={result['epoch']} games={result['games']} "
          f"win_rate={result['win_rate']:.1%} mean_reward={result['mean_reward']:.3f} "
          f"placements={len(result['placements'])}", flush=True)


def read_checkpoint(path, device):
    blob = torch.load(path, map_location=device, weights_only=True)
    if (blob.get("format") != FORMAT or blob.get("obs_size") != OBS_SIZE
            or not blob.get("bc_done")):
        raise ValueError(f"{path}: expected a checkpoint produced by this script")
    return blob


class HackathonTrainer(BaseTrainer):
    pipeline_name = "hackathon"

    def __init__(self, args, cfg, device):
        super().__init__(cfg)
        self.device = device
        self.args = args
        self.update = self.epoch = 0
        self.log_dir = str(args.checkpoints / "tensorboard")
        self.checkpoints = sorted(
            (p for p in args.checkpoints.glob("epoch_*.pt")
             if re.fullmatch(r"epoch_\d+\.pt", p.name)),
            key=lambda p: int(p.stem.split("_")[1]))
        self.logged = logged_epochs(args.log)
        if not args.resume and (self.checkpoints or self.logged):
            raise ValueError("Run already exists. Use --resume or choose new --checkpoints and --log.")
        if self.logged - set(range(1, len(self.checkpoints) + 1)):
            raise ValueError("The progress log has epochs missing from the checkpoint directory.")

    def build_envs(self):
        if self.device.type == "cpu":
            return gym.vector.SyncVectorEnv([make_env] * self.cfg.num_envs)
        return gym.vector.AsyncVectorEnv([make_env] * self.cfg.num_envs)

    def load_checkpoint(self):
        if not self.checkpoints:
            return False
        self.weight_path = str(self.checkpoints[-1])
        checkpoint = read_checkpoint(self.weight_path, self.device)
        if list(checkpoint["deck"]) != list(DEFAULT_DECK):
            raise ValueError("The checkpoint deck does not match the active CLASH_DECK.")
        if not self.restore_common(checkpoint):
            raise ValueError("The checkpoint architecture does not match MicroRoyaleNet.")
        self.update, self.epoch = checkpoint["update"], checkpoint["epoch"]
        print(f"Resuming epoch {self.epoch}, update {self.update}", flush=True)
        return True

    def checkpoint_payload(self):
        return {"format": FORMAT, "obs_size": OBS_SIZE, "bc_done": True,
                "update": self.update, "epoch": self.epoch}

    def on_episode_end(self, i, ctx):
        self.metrics.finish_episode(i, ctx.raw_rewards[i], 0, 0)

    def evaluate_epoch(self, net, epoch):
        result = evaluate(net, DEFAULT_DECK, self.device, epoch)
        append_evaluation(self.args.log, result)
        report(result)

    def save_and_evaluate(self):
        self.epoch += 1
        self.weight_path = str(self.args.checkpoints / f"epoch_{self.epoch:03d}.pt")
        self.save_checkpoint()
        self.evaluate_epoch(self.net, self.epoch)

    def run(self):
        args = self.args
        start = time.monotonic()
        try:
            self.setup()
            params = sum(p.numel() for p in self.net.parameters())
            if params >= 10_000_000:
                raise ValueError(f"Network has {params:,} parameters and must have fewer than 10 million.")
            print(f"device={self.device} params={params:,}", flush=True)
            if self.full_resume:
                for epoch, path in enumerate(self.checkpoints, 1):
                    if epoch in self.logged:
                        continue
                    net = self.net if epoch == self.epoch else load_eval_model(path, self.device)[0]
                    self.evaluate_epoch(net, epoch)
                    del net
            else:
                print("Collecting UtilityTeacher demonstrations", flush=True)
                demos = collect_demonstrations(args.bc_games, teachers=("UtilityTeacher",),
                                               seed=args.seed,
                                               max_steps=args.bc_steps)
                train_bc(demos, net=self.net, epochs=args.bc_epochs,
                         batch_episodes=1, device=self.device)
                del demos
            saved_update = self.update
            target = self.update + args.updates if args.updates else float("inf")
            while self.update < target and (self.update == saved_update or
                                             not args.seconds or time.monotonic() - start < args.seconds):
                tick = time.monotonic()
                self.collect_rollout()
                stats = self.run_update()
                self.log_update(stats)
                self.buffer.clear()
                self._hx, self._cx = self._hx.detach(), self._cx.detach()
                self.update += 1
                steps = self.cfg.num_envs * self.cfg.update_timestep
                print(f"update={self.update} steps_per_s={steps / (time.monotonic() - tick):.1f}",
                      flush=True)
                if self.update % args.checkpoint_every == 0:
                    self.save_and_evaluate()
            if self.update % args.checkpoint_every:
                self.save_and_evaluate()
        finally:
            if self.writer is not None:
                self.writer.close()
            if self.envs is not None:
                self.envs.close()
            elapsed = time.monotonic() - start
            print(f"elapsed_s={elapsed:.1f}", flush=True)
            if self.device.type == "cuda":
                mib = 1024 ** 2
                print(f"peak_allocated_mib={torch.cuda.max_memory_allocated() / mib:.1f} "
                      f"peak_reserved_mib={torch.cuda.max_memory_reserved() / mib:.1f}",
                      flush=True)


def load_eval_model(path, device):
    checkpoint = read_checkpoint(path, "cpu")
    deck = checkpoint["deck"]
    net = MicroRoyaleNet(num_ability_slots=len(abilities.ability_engine_slots(deck)))
    net.load_state_dict(checkpoint["model"])
    return net.to(device), deck, checkpoint["epoch"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--num-envs", type=int, default=8)
    parser.add_argument("--updates", type=int, default=0, help="additional PPO updates (0 is unlimited)")
    parser.add_argument("--seconds", type=float, default=0, help="wall time budget checked between PPO updates")
    parser.add_argument("--rollout-steps", type=int, default=100)
    parser.add_argument("--checkpoint-every", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bc-games", type=int, default=4)
    parser.add_argument("--bc-steps", type=int, default=120)
    parser.add_argument("--bc-epochs", type=int, default=2)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--checkpoints", type=Path, default=ROOT / "checkpoints")
    parser.add_argument("--log", type=Path, default=ROOT / "logs" / "progress.jsonl")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--evaluate", type=Path, metavar="CHECKPOINT",
                        help="evaluate one checkpoint and print its metrics")
    args = parser.parse_args()
    if (min(args.num_envs, args.rollout_steps, args.checkpoint_every, args.bc_games,
            args.bc_steps, args.bc_epochs, args.threads) <= 0
            or args.seconds < 0 or args.updates < 0 or args.seed < 0):
        parser.error("expected positive sizes and nonnegative limits and seed")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error(f"CUDA requested but unavailable in torch {torch.__version__}")
    use_cuda = args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())
    device = torch.device("cuda" if use_cuda else "cpu")
    torch.set_num_threads(args.threads)
    if use_cuda:
        total = torch.cuda.get_device_properties(device).total_memory
        # Leave room for the CUDA context, libraries, capture and the desktop.
        torch.cuda.set_per_process_memory_fraction(min(1.0, 4 * 1024**3 / total))
        torch.cuda.reset_peak_memory_stats()
    if args.evaluate:
        net, deck, epoch = load_eval_model(args.evaluate, device)
        report(evaluate(net, deck, device, epoch))
        return
    chunk = min(args.rollout_steps, 25)
    if args.rollout_steps % chunk:
        parser.error("--rollout-steps above 25 must be divisible by 25")
    cfg = PPOConfig(num_envs=args.num_envs, update_timestep=args.rollout_steps,
                    bptt_chunk=chunk, ppo_epochs=2, num_minibatches=8, seed=args.seed)
    HackathonTrainer(args, cfg, device).run()


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
