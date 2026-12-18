#!/usr/bin/env python3
"""Create a random subset of ColBERT query blocks + matching ground truth files."""
import argparse, random, struct
from pathlib import Path

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--queries', required=True)
    ap.add_argument('--gt-passages', required=True)
    ap.add_argument('--gt-scores', required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--count', type=int, default=30)
    ap.add_argument('--seed', type=int, default=None)
    args = ap.parse_args()

    qpath = Path(args.queries)
    gt_passages = Path(args.gt_passages).read_bytes()
    gt_scores = Path(args.gt_scores).read_bytes()
    with qpath.open('rb') as f:
        n_rows, cols = struct.unpack('<ii', f.read(8))
        if n_rows % 32:
            raise SystemExit(f'query rows {n_rows} not divisible by 32')
        n_queries = n_rows // 32
        if len(gt_passages) != len(gt_scores):
            raise SystemExit('ground-truth passage/score file sizes differ')
        if len(gt_passages) % (4 * n_queries):
            raise SystemExit('ground truth not divisible by query count')
        depth = len(gt_passages) // (4 * n_queries)
        query_bytes = 32 * cols * 4
        f.seek(8)
        all_query_blocks = f.read()
    if len(all_query_blocks) != n_queries * query_bytes:
        raise SystemExit('query block size mismatch')

    seed = args.seed if args.seed is not None else random.SystemRandom().randrange(2**32)
    rng = random.Random(seed)
    if args.count > n_queries:
        raise SystemExit(f'count {args.count} > queries {n_queries}')
    selected = rng.sample(range(n_queries), args.count)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'queries_random.fbin').open('wb') as f:
        f.write(struct.pack('<ii', args.count * 32, cols))
        for qi in selected:
            start = qi * query_bytes
            f.write(all_query_blocks[start:start + query_bytes])
    with (out / 'ground_truth_passages_random.i32').open('wb') as fp, \
         (out / 'ground_truth_scores_random.f32').open('wb') as fs:
        for qi in selected:
            start = qi * depth * 4
            end = start + depth * 4
            fp.write(gt_passages[start:end])
            fs.write(gt_scores[start:end])
    (out / 'query_ids.txt').write_text(''.join(f'{i}\n' for i in selected))
    (out / 'seed.txt').write_text(f'{seed}\n')
    print(f'wrote {args.count} random queries (seed {seed}) to {out}')
    print('query_ids:', selected)

if __name__ == '__main__':
    main()
