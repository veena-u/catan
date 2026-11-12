"""Can a plain network learn what the search knows, without the rest of training moving at the same time?

`collect` plays games with the network and searches every position it meets (the past-self search: earlier networks
play the opponents' moves inside it), saving each search's raw statistics. `tune` fine-tunes a copy of the network on
targets built from those statistics by one recipe, and rates the plain copy, without search, against a fixed anchor
on the same games as the original. Each recipe is a quick, isolated test of how to learn from the search.
"""
import argparse
import copy
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

import catan

from .agents import Network
from .evaluate import matchup, rules_named
from .model import device, load
from .search import run

VISIT_INIT = 50.0

def improved(logp, visits, q, raw, value_scale=0.1, rescale=True):
    """The search's improved policy (mctx's, as the engine builds it) from its raw statistics, for any value scale."""
    legal = np.isfinite(logp) & (logp > -1e8)
    searched = visits.sum(1) > 0
    logits = np.where(legal, logp, -np.inf)
    logits = logits - np.logaddexp.reduce(np.where(legal & (visits >= 0), logits, -np.inf), axis=1, keepdims=True)
    prior = np.exp(logits)
    seen = ~np.isnan(q)
    total = visits.sum(1, keepdims=True).astype(np.float64)
    mass = np.where(seen, prior, 0).sum(1, keepdims=True)
    weighted = np.where(seen, prior * np.nan_to_num(q), 0).sum(1, keepdims=True) / np.maximum(mass, 1e-12)
    mixed = (raw[:, None] + total * weighted) / (total + 1)
    completed = np.where(seen, np.nan_to_num(q), mixed)
    completed = np.where(legal, completed, np.nan)
    low, high = np.nanmin(completed, 1, keepdims=True), np.nanmax(completed, 1, keepdims=True)
    unit = (completed - low) / np.maximum(high - low, 1e-8) if rescale else (completed + 1) / 2
    scale = (VISIT_INIT + visits.max(1, keepdims=True)) * value_scale
    score = np.where(legal, logits + np.nan_to_num(unit) * scale, -np.inf)
    score = score - score.max(1, keepdims=True)
    policy = np.exp(score)
    policy = policy / policy.sum(1, keepdims=True)
    return np.where(searched[:, None], policy, prior)

def target(data, recipe):
    """Training targets by recipe: `sharp` (value scale 0.1, as training used), `soft` (0.03), `gentle` (0.01),
    `visits` (the search's visit counts), or `confident` (the network's own policy, moved to the search's pick only
    where the search clearly prefers it)."""
    logp, visits, q, raw = data["logp"], data["visits"].astype(np.float64), data["q"], data["raw"]
    if recipe in ("sharp", "soft", "gentle"):
        return improved(logp, visits, q, raw, value_scale={"sharp": 0.1, "soft": 0.03, "gentle": 0.01}[recipe])
    prior = np.exp(np.where(logp > -1e8, logp, -np.inf))
    if recipe == "visits":
        v = visits / np.maximum(visits.sum(1, keepdims=True), 1)
        return np.where(visits.sum(1, keepdims=True) > 0, v, prior)
    if recipe.startswith("confident"):
        # Where the most-visited move's value beats the network's favourite's by a clear margin, teach the former.
        # "confident-w1-m0.015" moves weight 1 (all of it) to that move where it is ahead by 0.015.
        parts = dict((p[0], float(p[1:])) for p in recipe.split("-")[1:])
        weight, margin = parts.get("w", 0.5), parts.get("m", 0.03)
        best = visits.argmax(1)
        favourite = prior.argmax(1)
        rows = np.arange(len(best))
        gain = q[rows, best] - q[rows, favourite]
        clear = (best != favourite) & np.isfinite(gain) & (gain > margin) & (visits[rows, best] >= 16)
        out = prior.copy()
        out[clear] = (1 - weight) * prior[clear]
        out[rows[clear], best[clear]] += weight
        return out
    raise ValueError(recipe)

def collect(args):
    at = device()
    model = load(args.checkpoint, at)
    opponents = [load(p, at) for p in args.opponents]
    rules = rules_named(args.rules, trading=not args.no_trading)
    player = Network(model, at, seed=args.seed)
    buffer = catan.Buffer(args.parallel, max_decisions=8000, players=args.players, rules=rules, seed=args.seed)
    rng = np.random.default_rng(args.seed)
    keep = {k: [] for k in ("obs", "masks", "logp", "visits", "q", "raw")}
    total, start = 0, time.time()
    while total < args.positions:
        obs, masks, actors = buffer.observe()
        forbidden, counts = buffer.forbidden()
        rows = np.flatnonzero(rng.random(len(obs)) < args.share)
        if len(rows):
            search = buffer.search(rows.astype(np.uint64), args.simulations, args.worlds, args.considered,
                                   seed=int(rng.integers(1 << 62)), noise=True, value_scale=0.1, rescale=True)
            run(search, model, at, opponents=opponents or None)
            visits, q, raw, searched = search.root_stats()
            if searched.any():
                with torch.no_grad():
                    logp, _, _ = model(torch.from_numpy(obs[rows][searched]).to(at), torch.from_numpy(masks[rows][searched]).to(at))
                keep["obs"].append(obs[rows][searched])
                keep["masks"].append(masks[rows][searched])
                keep["logp"].append(logp.float().cpu().numpy().astype(np.float32))
                keep["visits"].append(visits[searched].astype(np.uint16))
                keep["q"].append(q[searched].astype(np.float16))
                keep["raw"].append(raw[searched])
                total += int(searched.sum())
        actions, offers = player(obs, masks, forbidden, counts)
        buffer.step(actions, offers)
        if len(keep["raw"]) % 20 == 1:
            print(f"{total} positions, {time.time() - start:.0f}s", flush=True)
    data = {k: np.concatenate(v) for k, v in keep.items()}
    np.savez_compressed(args.out, **data)
    print(f"saved {len(data['raw'])} positions to {args.out}", flush=True)

def tune(args):
    at = device()
    data = dict(np.load(args.data))
    original = load(args.checkpoint, at)
    anchor = load(args.anchor, at)
    rules = rules_named(args.rules, trading=not args.no_trading)
    n = len(data["raw"])
    held = np.random.default_rng(0).random(n) < 0.05
    for recipe in args.recipes:
        # `none` rates the untouched network through the same path: the baseline every recipe is read against.
        aim = torch.from_numpy(target(data, "sharp" if recipe == "none" else recipe).astype(np.float32))
        model = copy.deepcopy(original).train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
        obs, masks = torch.from_numpy(data["obs"]), torch.from_numpy(data["masks"])
        with torch.no_grad():
            anchor_values = torch.cat([original(obs[i:i + 4096].to(at), masks[i:i + 4096].to(at))[1].float().cpu()
                                       for i in range(0, n, 4096)])
        train_rows = np.flatnonzero(~held)
        for epoch in range(0 if recipe == "none" else args.epochs):
            for pick in torch.from_numpy(np.random.default_rng(epoch).permutation(train_rows)).split(args.batch):
                logp, values, _ = model(obs[pick].to(at), masks[pick].to(at))
                policy_loss = -(aim[pick].to(at) * torch.where(logp > -1e8, logp, torch.zeros_like(logp))).sum(1).mean()
                # Keep the value head where it was: only what the search teaches about moves is being tested.
                value_loss = nn.functional.mse_loss(values.float(), anchor_values[pick].to(at))
                loss = policy_loss + args.value_weight * value_loss
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
        model.eval()
        with torch.no_grad():
            h = torch.from_numpy(np.flatnonzero(held))
            logp, _, _ = model(obs[h].to(at), masks[h].to(at))
            p0, _, _ = original(obs[h].to(at), masks[h].to(at))
            t = aim[h].to(at)
            safe = lambda x: torch.where(x > -1e8, x, torch.zeros_like(x))
            fit = -(t * safe(logp)).sum(1).mean().item()
            fit0 = -(t * safe(p0)).sum(1).mean().item()
            moved = (p0.exp() * (safe(p0) - safe(logp))).sum(1).mean().item()
        shares = []
        for seed in args.seeds:
            r = matchup(Network(model, at, seed=1), Network(anchor, at, seed=3), games=args.games, players=args.players,
                        rules=rules, seed=seed)
            shares.append(r["share"])
        spread = 0.5 / (2 * args.games * len(args.seeds)) ** 0.5
        clear = 0.0 if recipe == "none" else float((aim.numpy().argmax(1) != data["logp"].argmax(1)).mean())
        print(f"{recipe:>9s} (lr {args.lr:g}, top move changed in {clear:.2f} of positions): held-out target loss {fit0:.3f} -> {fit:.3f}, moved {moved:.3f} nats from the original; "
              f"plain copy vs anchor {np.mean(shares):.3f} ± {spread:.3f} ({' / '.join(f'{s:.3f}' for s in shares)})", flush=True)
        if args.save:
            torch.save({"model": model.state_dict()}, Path(args.save) / f"tuned-{recipe}.pt")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("collect", "tune"):
        p = sub.add_parser(name)
        p.add_argument("checkpoint")
        p.add_argument("--players", type=int, default=2)
        p.add_argument("--rules", default="colonist-1v1")
        p.add_argument("--no-trading", action="store_true", default=True)
    c = sub.choices["collect"]
    c.add_argument("--opponents", nargs="*", default=[], help="past networks to play the opponents' moves inside the search")
    c.add_argument("--positions", type=int, default=60000)
    c.add_argument("--parallel", type=int, default=512)
    c.add_argument("--share", type=float, default=0.25, help="share of each step's positions searched")
    c.add_argument("--simulations", type=int, default=256)
    c.add_argument("--worlds", type=int, default=4)
    c.add_argument("--considered", type=int, default=16)
    c.add_argument("--seed", type=int, default=11)
    c.add_argument("--out", required=True)
    t = sub.choices["tune"]
    t.add_argument("--data", required=True)
    t.add_argument("--anchor", required=True)
    t.add_argument("--recipes", nargs="+", default=["none", "sharp", "soft", "gentle", "visits", "confident"])
    t.add_argument("--lr", type=float, default=3e-5)
    t.add_argument("--epochs", type=int, default=2)
    t.add_argument("--batch", type=int, default=1024)
    t.add_argument("--value-weight", type=float, default=1.0)
    t.add_argument("--games", type=int, default=256)
    t.add_argument("--seeds", type=int, nargs="+", default=[0, 7])
    t.add_argument("--save")
    args = parser.parse_args()
    (collect if args.command == "collect" else tune)(args)

if __name__ == "__main__":
    main()
