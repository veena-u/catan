"""Everything the browser player needs from Python: board tables, each checkpoint's weights, and test positions with
PyTorch's own outputs, so the JavaScript network can be checked number by number (python web/export.py OUT TESTS)."""
import base64, json, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, ".")
import catan
from train.model import load, KIND_RUNS
from train.features import decode, players, resources, token_relations
from train.evaluate import rules_named

out, tests = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True); tests.mkdir(parents=True, exist_ok=True)
hex_corners, edge_ends = (a.tolist() for a in catan.topology())
hex_points, vertex_points, coast = (a.tolist() for a in catan.geometry())
rel = token_relations().numpy().astype(np.uint8)
json.dump({"hexCorners": hex_corners, "edgeEnds": edge_ends, "hexPoints": hex_points, "vertexPoints": vertex_points,
           "coast": coast, "relations": base64.b64encode(rel.tobytes()).decode(), "observationBytes": catan.OBSERVATION_BYTES},
          open(out / "tables.json", "w"))

# The networks the player ships, each with the rules it was trained under (read from its own saved settings).
CHECKPOINTS = {"2p": "final/2p-final.pt", "4p": "final/4p-best-4000.pt"}
for name, path in CHECKPOINTS.items():
    saved = torch.load(path, map_location="cpu", weights_only=False)["args"]
    saved = vars(saved) if hasattr(saved, "__dict__") else saved
    players_n, rules, budget, trading = saved["players"], saved["rules"], saved["turn_budget"], not saved.get("no_trading", False)
    model = load(path, "cpu")
    sd = {k: v.float().contiguous() for k, v in model.state_dict().items()}
    manifest, chunks, offset = {}, [], 0
    for k, v in sd.items():
        a = v.numpy().astype("<f2")
        manifest[k] = {"offset": offset, "shape": list(v.shape)}
        chunks.append(a.tobytes()); offset += a.size
    (out / f"weights-{name}.bin").write_bytes(b"".join(chunks))
    r = rules_named(rules, trading=trading, turn_budget=budget)
    json.dump({"tensors": manifest, "players": players_n, "rules": {"points": r.points, "discardLimit": r.discard_limit,
               "friendlyRobber": r.friendly_robber, "balancedDice": r.balanced_dice, "trading": r.trading, "turnBudget": budget}},
              open(out / f"weights-{name}.json", "w"))
    # Full-precision weights and test positions, for the Node check only.
    (tests / f"weights-{name}-f32.bin").write_bytes(b"".join(v.numpy().astype("<f4").tobytes() for v in sd.values()))
    rng = np.random.default_rng(7)
    obs_list, mask_list = [], []
    for g in range(6):
        game = catan.Game(100 + g, players_n, rules=r); game.settle()
        while game.winner() is None and game.steps() < 1500:
            o, m = game.observe()
            if rng.random() < 0.08: obs_list.append(o.copy()); mask_list.append(m.copy())
            with torch.no_grad(): lp, _, _ = model(torch.from_numpy(o[None]), torch.from_numpy(m[None]))
            p = lp[0].exp().numpy() * m; p /= p.sum(); a = int(rng.choice(len(p), p=p))
            deal = None
            if a in (234, 249):
                deal = [-1, 1, 0, 0, 0]
            try:
                game.step(a, [int(x) for x in rng.permutation([-1, 1, 0, 0, 0])] if deal else None)
            except Exception:
                game.step(225 if m[225] else int(np.flatnonzero(m)[0]))
            game.settle()
    obs = torch.from_numpy(np.stack(obs_list[:400])); masks = torch.from_numpy(np.stack(mask_list[:400]))
    with torch.no_grad():
        hexes, vertices, edges, globals_ = decode(obs)
        lp, values, summary, goods = model(obs, masks, with_goods=True)
        counts = torch.from_numpy(rng.integers(-2, 3, (len(obs), 5))).long()
        counter = torch.from_numpy(rng.random(len(obs)) < 0.3)
        stop, cards = model.deal_scores(summary, goods, counter, counts, obs[:, 222:227])
    f32 = lambda t: base64.b64encode(t.float().numpy().astype("<f4").tobytes()).decode()
    json.dump({"n": len(obs), "obs": base64.b64encode(obs.numpy().tobytes()).decode(), "masks": base64.b64encode(masks.numpy().astype(np.uint8).tobytes()).decode(),
               "hexes": f32(hexes), "vertices": f32(vertices), "edges": f32(edges), "globals": f32(globals_),
               "players": f32(players(obs)), "resources": f32(resources(obs)),
               "logProbs": f32(lp), "values": f32(values), "summary": f32(summary),
               "counts": counts.flatten().tolist(), "counter": counter.tolist(), "stop": f32(stop), "cards": f32(cards)},
              open(tests / f"golden-{name}.json", "w"))
    print(name, "positions", len(obs), "weights", offset, "values", flush=True)
