"""Paired bootstrap significance for the observation-count ablation.

For each of the 77 fixed-cohort groups, per-group Rank-1 accuracy is computed at
k=1 (exact expectation over all crops) and at k=4 and k=8 (mean over DRAWS
random draws). The k=1 vs k=4/k=8 differences are paired within groups and
bootstrapped with clusters resampled at the player level (groups of the same
player are not independent), matching the repo's v7-v8 comparison methodology.

Run from the repository root:  python -m experiments.observation_ablation.significance
"""
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.soccernet_full_v2.metadata import DATA, ROOT
from experiments.soccernet_full_v2.numbers import load as load_anchors, label

SEED = 42
DRAWS = 50
KS = (4, 8)
ALPHAS = (0.5, 1.0)
BOOT = 10_000
CACHE = ROOT / 'runs/soccernet_full_v8/number_cache'
CHECKPOINT = ROOT / 'runs/soccernet_full_v8/best.pt'
COHORT_MIN = 8


def load_cached(name, rows):
    saved = torch.load(CACHE / name, map_location='cpu', weights_only=True)
    assert saved['paths'] == [r['path'] for r in rows], f'{name} cache is stale'
    return F.normalize(saved['features'], dim=-1)


def main():
    rows = [json.loads(s) for s in (DATA / 'manifest.jsonl').read_text().splitlines()]
    test_q = [r for r in rows if r['split'] == 'test' and r['domain'] == 'query']
    test_ref = [r for r in rows if r['split'] == 'test' and r['domain'] == 'reference']
    q = load_cached('test_query.pt', test_q)
    g = load_cached('test_reference.pt', test_ref)

    state = torch.load(CHECKPOINT, map_location='cpu', weights_only=False)['model']
    with torch.no_grad():
        adapted = F.normalize(
            F.linear(load_anchors(), state['number_adapter.map.weight'],
                     state['number_adapter.map.bias']), dim=-1)

    numbers = {}
    for r in test_q:
        numbers.setdefault(r['pid'], label(r.get('number')))
    photo = {}
    ref_rows = defaultdict(list)
    for i, r in enumerate(test_ref):
        ref_rows[r['pid']].append(i)
    for pid, idx in ref_rows.items():
        photo[pid] = F.normalize(g[idx].mean(0), dim=0)

    group_rows = defaultdict(list)
    for i, r in enumerate(test_q):
        group_rows[(r['pid'], r['game'])].append(i)
    cohort = {k: v for k, v in sorted(group_rows.items()) if len(v) >= COHORT_MIN}

    results = {}
    for alpha in ALPHAS:
        proto = {pid: F.normalize(
            alpha * photo[pid] + (1 - alpha) * (adapted[numbers[pid]] if numbers.get(pid, -1) >= 0
                                                else torch.zeros_like(photo[pid])), dim=0)
            for pid in photo}
        # one candidate matrix per game, over that game's cohort+non-cohort roster,
        # matching the main experiment's per-match retrieval
        by_game = defaultdict(set)
        for (pid, game) in group_rows:
            if pid in proto:
                by_game[game].add(pid)
        matrices = {game: (sorted(pids), torch.stack([proto[p] for p in sorted(pids)]))
                    for game, pids in by_game.items() if len(pids) >= 2}

        def hit(pid, game, idx):
            roster, matrix = matrices[game]
            e = F.normalize(q[idx].mean(0), dim=0)
            order = torch.argsort(matrix @ e, descending=True, stable=True)
            return roster[order[0]] == pid

        acc = {k: [] for k in ('k1',) + tuple(f'k{k}' for k in KS)}
        keys = list(cohort)
        for (pid, game), idx in cohort.items():
            acc['k1'].append(np.mean([hit(pid, game, [i]) for i in idx]))
            for k in KS:
                rng = random.Random(SEED + k * 1000 + hash((pid, game)) % 10_000)
                acc[f'k{k}'].append(np.mean(
                    [hit(pid, game, rng.sample(idx, k)) for _ in range(DRAWS)]))
        acc = {name: np.asarray(v) for name, v in acc.items()}

        # paired bootstrap, clusters = players
        pids = [k[0] for k in keys]
        clusters = defaultdict(list)
        for i, pid in enumerate(pids):
            clusters[pid].append(i)
        cluster_list = list(clusters.values())
        rng = np.random.default_rng(SEED)
        out = {}
        for k in KS:
            diff = acc[f'k{k}'] - acc['k1']
            boots = np.empty(BOOT)
            for b in range(BOOT):
                picked = rng.integers(0, len(cluster_list), len(cluster_list))
                idx = np.concatenate([cluster_list[c] for c in picked])
                boots[b] = diff[idx].mean()
            out[f'k{k}_minus_k1'] = {
                'point': float(diff.mean()),
                'ci95': [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
                'p_le_0': float(np.mean(boots <= 0))}
        out['k1'] = float(acc['k1'].mean())
        for k in KS:
            out[f'k{k}'] = float(acc[f'k{k}'].mean())
        results[f'alpha_{alpha}'] = out

    report = {'seed': SEED, 'draws': DRAWS, 'bootstrap_iterations': BOOT,
              'clusters': 'player', 'groups': len(cohort),
              'players': len({k[0] for k in cohort}), 'results': results}
    out_path = Path(__file__).parent / 'significance.json'
    out_path.write_text(json.dumps(report, indent=2))
    print(f"{len(cohort)} groups, {report['players']} player clusters, "
          f"{DRAWS} draws/setting, {BOOT} bootstrap iterations\n")
    for alpha in ALPHAS:
        o = results[f'alpha_{alpha}']
        name = 'photo+number fusion' if alpha != 1.0 else 'photos only'
        print(f"alpha={alpha} ({name})")
        print(f"  mean per-group Rank-1: k=1 {100*o['k1']:.2f}  " +
              '  '.join(f"k={k} {100*o[f'k{k}']:.2f}" for k in KS))
        for k in KS:
            d = o[f'k{k}_minus_k1']
            print(f"  k={k} - k=1: +{100*d['point']:.2f}pp  "
                  f"95% CI [{100*d['ci95'][0]:+.2f}, {100*d['ci95'][1]:+.2f}]  "
                  f"P(diff<=0) = {d['p_le_0']:.4f}")
        print()


if __name__ == '__main__':
    main()
