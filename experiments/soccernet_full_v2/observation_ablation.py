"""Inference-time ablation: how many broadcast observations does identification need?

The published numbers sit at two extremes: 43.44% scores every crop alone (1,448
predictions, players with more screen time get more votes) and 55.74% pools every
available crop of a player-by-match group (183 predictions, one vote per group).
This experiment measures the steps between them. The model, reference prototypes,
per-match candidate rosters, and fusion weight all stay exactly as in
``number_channel.py``'s per-tracklet protocol; only the number of query crops
averaged per prediction changes.

Protocols (all on the test split's player-by-match groups):

* ``k1_exhaustive``  -- every crop is predicted once; crops are averaged within
  their group first, then across groups. This equals the expectation of drawing
  one random crop per group, with zero sampling noise.
* ``k1_random``      -- one random crop per group (183 predictions, seeded).
* ``cap`` (截断)     -- k in {2,4,6,8,10}; each group contributes min(k, n) random
  crops. All groups stay in at every k.
* ``drop`` (丢弃)    -- same k values, but a group with fewer than k crops is
  dropped for that setting, so the evaluation set shrinks as k grows.
* ``all``            -- every crop of every group (the published pooled protocol);
  must reproduce the 55.74% / 79.23% / 69.98% test row as a harness check.

Sampling is without replacement with a fixed seed (SEED below), one independent
draw per (protocol, k, group). Scored at alpha=0.5 (photo+number fusion, the
validation-chosen weight) and alpha=1.0 (photos only).
"""
import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from soccer_gif_reid.common import atomic_json, digest_file
from soccer_gif_reid.model import build_model

from .metadata import DATA, ROOT
from .numbers import load as load_anchors, label
from .train import Images

SEED = 42
K_VALUES = (2, 4, 6, 8, 10)
K_COHORT = (2, 4, 6, 8)
COHORT_MIN = 8
ALPHAS = (0.5, 1.0)


def encode(model, rows, device, workers=4, batch=16):
    model.eval()
    out = []
    with torch.inference_mode():
        for x in DataLoader(Images(rows), batch_size=batch, num_workers=workers):
            out.append(model(x.to(device)).float().cpu())
    return torch.cat(out)


def cached(model, rows, path, device, workers=4):
    """Same cache format as number_channel.py, so the two scripts share caches."""
    if path.exists():
        saved = torch.load(path, map_location='cpu', weights_only=True)
        if saved['paths'] == [r['path'] for r in rows]:
            return saved['features']
    features = encode(model, rows, device, workers)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'features': features, 'paths': [r['path'] for r in rows]}, path)
    return features


def build_prototypes(refs, ref_ids, adapted, numbers, alpha):
    """One fused prototype per player, exactly as score_split builds them."""
    photo = {}
    rows = defaultdict(list)
    for i, pid in enumerate(ref_ids):
        rows[pid].append(i)
    for pid, idx in rows.items():
        photo[pid] = F.normalize(refs[idx].mean(0), dim=0)
    proto = {}
    for pid in photo:
        anchor = adapted[numbers[pid]] if numbers.get(pid, -1) >= 0 else torch.zeros_like(photo[pid])
        proto[pid] = F.normalize(alpha * photo[pid] + (1 - alpha) * anchor, dim=0)
    return photo, proto


def eval_groups(q, meta, proto, selections, roster_keys=None):
    """Rank each group's averaged selected crops against its match roster.

    ``selections``: {(pid, game): list of crop row indices}. Returns per-group ranks.
    ``roster_keys``: keys that define each game's candidate roster; defaults to
    ``selections``. Pass the full group set when scoring a subset of groups, so
    the task does not get easier just because fewer groups are being scored.
    """
    roster_by_game = defaultdict(set)
    for key in (roster_keys if roster_keys is not None else selections):
        roster_by_game[key[1]].add(key[0])
    by_game = defaultdict(list)
    for key in selections:
        by_game[key[1]].append(key)
    ranks = {}
    for game, keys in by_game.items():
        roster = sorted({pid for pid in roster_by_game[game] if pid in proto})
        if len(roster) < 2:
            continue
        matrix = torch.stack([proto[pid] for pid in roster])
        arr = np.asarray(roster)
        for key in keys:
            if key[0] not in proto:
                continue
            e = F.normalize(q[selections[key]].mean(0), dim=0)
            order = torch.argsort(matrix @ e, descending=True, stable=True).numpy()
            ranks[key] = 1 + int(np.flatnonzero(arr[order] == key[0])[0])
    return ranks


def metrics(ranks):
    r = np.asarray(list(ranks.values()), dtype=float)
    return {'rank1': float(np.mean(r == 1)), 'top3': float(np.mean(r <= 3)),
            'MRR': float(np.mean(1 / r)), 'units': len(r)}


def k1_exhaustive(q, meta, proto, group_rows, roster_keys=None):
    """Every crop predicted once, averaged within group then across groups."""
    singles = {(pid, game, i): [i] for (pid, game), idx in group_rows.items() for i in idx}
    crop_ranks = eval_groups(q, meta_singles(meta, singles), proto, singles,
                             roster_keys if roster_keys is not None else group_rows)
    per_group = defaultdict(list)
    for (pid, game, _i), rank in crop_ranks.items():
        per_group[(pid, game)].append(rank)
    g = [np.asarray(v, dtype=float) for v in per_group.values()]
    return {'rank1': float(np.mean([np.mean(v == 1) for v in g])),
            'top3': float(np.mean([np.mean(v <= 3) for v in g])),
            'MRR': float(np.mean([np.mean(1 / v) for v in g])),
            'units': len(g), 'crop_predictions': len(crop_ranks)}


def meta_singles(meta, selections):
    return meta  # eval_groups only reads selections; meta kept for symmetry


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--checkpoint', type=Path, default=ROOT / 'runs/soccernet_full_v8/best.pt')
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--workers', type=int, default=4)
    args = ap.parse_args()

    rows = [json.loads(s) for s in (DATA / 'manifest.jsonl').read_text().splitlines()]
    test_q = [r for r in rows if r['split'] == 'test' and r['domain'] == 'query']
    test_ref = [r for r in rows if r['split'] == 'test' and r['domain'] == 'reference']

    payload = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    if 'number_adapter.map.weight' not in payload['model']:
        raise SystemExit('This script expects a checkpoint with a jointly trained number adapter (v8).')
    model = build_model(args.device, ROOT / 'weights', numbers=True)
    model.load_state_dict(payload['model'])
    model.eval()

    stem = args.checkpoint.stem
    cache = args.checkpoint.parent / ('number_cache' if stem == 'best' else f'number_cache_{stem}')
    print('encoding test split (cached after first run)...', flush=True)
    q = cached(model, test_q, cache / 'test_query.pt', args.device, args.workers)
    g = cached(model, test_ref, cache / 'test_reference.pt', args.device, args.workers)
    q = F.normalize(q, dim=-1)
    g = F.normalize(g, dim=-1)

    with torch.no_grad():
        adapted = model.number_adapter(load_anchors().to(args.device)).cpu()

    numbers = {}
    for r in test_q:
        numbers.setdefault(r['pid'], label(r.get('number')))
    ref_ids = [r['pid'] for r in test_ref]

    group_rows = defaultdict(list)
    for i, r in enumerate(test_q):
        group_rows[(r['pid'], r['game'])].append(i)
    sizes = {k: len(v) for k, v in group_rows.items()}
    print(f'{len(group_rows)} player-by-match groups, crop counts min {min(sizes.values())} '
          f'median {int(np.median(list(sizes.values())))} max {max(sizes.values())}', flush=True)

    report = {'checkpoint': str(args.checkpoint), 'checkpoint_sha256': digest_file(args.checkpoint),
              'seed': SEED, 'k_values': list(K_VALUES), 'protocols': {}}
    for alpha in ALPHAS:
        _photo, proto = build_prototypes(g, ref_ids, adapted, numbers, alpha)
        tag = f'alpha_{alpha}'
        out = {}

        out['k1_exhaustive'] = k1_exhaustive(q, test_q, proto, group_rows)

        rng = random.Random(SEED)
        pick1 = {k: rng.sample(v, 1) for k, v in sorted(group_rows.items())}
        out['k1_random'] = metrics(eval_groups(q, test_q, proto, pick1))

        out['cap'] = {}
        for k in K_VALUES:
            rng = random.Random(SEED + k)
            sel = {key: rng.sample(v, min(k, len(v))) for key, v in sorted(group_rows.items())}
            out['cap'][k] = metrics(eval_groups(q, test_q, proto, sel))

        out['drop'] = {}
        for k in K_VALUES:
            rng = random.Random(SEED + k)
            sel = {key: rng.sample(v, k) for key, v in sorted(group_rows.items()) if len(v) >= k}
            out['drop'][k] = metrics(eval_groups(q, test_q, proto, sel, group_rows))

        out['all'] = metrics(eval_groups(q, test_q, proto, dict(group_rows)))

        # Fixed cohort: only groups with >= COHORT_MIN crops, the same groups at
        # every k, so nothing but the observation count changes between settings.
        cohort = {key: v for key, v in group_rows.items() if len(v) >= COHORT_MIN}
        ch = {'k1_exhaustive': k1_exhaustive(q, test_q, proto, cohort, group_rows)}
        rng = random.Random(SEED)
        ch['k1_random'] = metrics(eval_groups(q, test_q, proto,
                                              {k: rng.sample(v, 1) for k, v in sorted(cohort.items())},
                                              group_rows))
        for k in K_COHORT:
            rng = random.Random(SEED + k)
            sel = {key: rng.sample(v, k) for key, v in sorted(cohort.items())}
            ch[f'k{k}'] = metrics(eval_groups(q, test_q, proto, sel, group_rows))
        ch['all'] = metrics(eval_groups(q, test_q, proto, cohort, group_rows))
        out['cohort_min8'] = ch
        report['protocols'][tag] = out

    atomic_json(ROOT / 'reports/soccernet_full_v2/observation_ablation_v8.json', report)

    def fmt(m):
        return f"R1 {100*m['rank1']:5.2f}  Top3 {100*m['top3']:5.2f}  MRR {100*m['MRR']:5.2f}  (n={m['units']})"

    for alpha in ALPHAS:
        out = report['protocols'][f'alpha_{alpha}']
        name = 'photo+number fusion' if alpha != 1.0 else 'photos only'
        print(f"\n=== alpha={alpha} ({name}) ===")
        print(f"k=1  exhaustive expectation : {fmt(out['k1_exhaustive'])}")
        print(f"k=1  one random crop        : {fmt(out['k1_random'])}")
        for k in K_VALUES:
            print(f"k={k:<2} cap/截断  min(k,n)      : {fmt(out['cap'][k])}")
        for k in K_VALUES:
            print(f"k={k:<2} drop/丢弃 groups>=k     : {fmt(out['drop'][k])}")
        print(f"all  (published protocol)   : {fmt(out['all'])}")
        ch = out['cohort_min8']
        print(f"--- fixed cohort: groups with >={COHORT_MIN} crops, same groups at every k ---")
        print(f"k=1  exhaustive expectation : {fmt(ch['k1_exhaustive'])}")
        print(f"k=1  one random crop        : {fmt(ch['k1_random'])}")
        for k in K_COHORT:
            print(f"k={k:<2} exact k random crops   : {fmt(ch[f'k{k}'])}")
        print(f"all  crops of these groups  : {fmt(ch['all'])}")


if __name__ == '__main__':
    main()
