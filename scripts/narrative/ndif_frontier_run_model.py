"""Hotswap-polite per-model runner for Wave 2 Flagship (N1, N2, N3) on free NDIF."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Sequence

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts/narrative"))

import ndif_frontier_common as nfc
import ndif_n1_goal_reveal as n1
import ndif_n2_absential as n2
import ndif_n3_rotate_l9 as n3


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run N1/N2/N3 grouped on ONE NDIF model")
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True, help="Short output folder tag, e.g. gemma4_31b_it")
    ap.add_argument("--experiments", default="n1,n2", help="Comma-separated subset of n1,n2,n3")
    ap.add_argument(
        "--results-root",
        type=Path,
        default=ROOT / "research/narrative/results/ndif_frontier_70b",
    )
    ap.add_argument("--probe-batch-size", type=int, default=12)
    ap.add_argument("--choice-batch-size", type=int, default=16)
    ap.add_argument("--n3-vecs-per-job", type=int, default=4)
    ap.add_argument("--n3-skip-engine", action="store_true")
    ap.add_argument("--n3-patch-layers", default="", help="Optional comma-separated override of N3 patch layers")
    args = ap.parse_args(argv)

    exps = [e.strip().lower() for e in args.experiments.split(",") if e.strip()]
    out_dir = args.results_root / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    session = nfc.NDIFModelSession(args.model)
    print(
        f"=== NDIF Frontier Session: {args.model} (tag={args.tag}, L={session.n_layers}, "
        f"d={session.d_model}, softcap={session.softcap}, rev={session.revision}, exps={exps}) ===",
        flush=True,
    )
    nfc.atomic_write_json(out_dir / "model_meta.json", session.meta)

    if "n1" in exps:
        print("\n--- Starting Experiment N1 (Goal-Reversal V5, Late-Reveal, Goal-Relative, Reveal-Invariance) ---", flush=True)
        n1.run_n1(
            session,
            out_dir / "n1",
            probe_batch_size=args.probe_batch_size,
            choice_batch_size=args.choice_batch_size,
        )

    if "n2" in exps:
        print("\n--- Starting Experiment N2 (Absential v2 Scaling, Neutral-PC Plateau & Causal Bridge) ---", flush=True)
        n2.run_n2(session, out_dir / "n2")

    if "n3" in exps:
        print("\n--- Starting Experiment N3 (Law L9 Compositional rotate & Engine Patching) ---", flush=True)
        pl_override = [int(x) for x in args.n3_patch_layers.split(",") if x.strip()] or None
        n3.run_n3(
            session,
            out_dir / "n3",
            patch_layers_override=pl_override,
            vecs_per_job=args.n3_vecs_per_job,
            skip_engine=args.n3_skip_engine,
        )

    print(
        f"\n=== DONE {args.tag} ({args.model}): {session.n_jobs_submitted} NDIF jobs in {time.time() - t0:.1f}s ===",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
