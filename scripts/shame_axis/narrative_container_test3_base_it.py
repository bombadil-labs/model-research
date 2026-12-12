"""Phase 5 Track 5B — Colab L4 Job 2: Test 3 Base x Format 2x2 (`google/gemma-2-9b` Base vs. `google/gemma-2-9b-it` IT).

Tests the refined Sculpted Subject thesis across a clean 2 x 2:
  Model  in { `base` (`google/gemma-2-9b`), `it` (`google/gemma-2-9b-it`) }
  Format in { `chat` (`<start_of_turn>user\n...`), `plain` (`User:\n...\nAssistant:\n`) }
with bit-exact token-ID parity (`ids_base == ids_it`) across all 96 Test 1 prompts and 72 Test 2A prompts!

Measures for every one of the 4 cells (`base_chat`, `base_plain`, `it_chat`, `it_plain`):
  (a) Subject-Object geometric separation across all 42 layers (`L0..L42`, `L0_diff == 0.0`):
      - `dialogue_self` vs `narrated_peer` (full Subject-Object contrast)
      - `dialogue_self` vs `dialogue_peer` (Ownership within Dialogue)
      - `narrated_self` vs `narrated_peer` (Ownership within Narrated)
      - `attr_you` vs `attr_human` & `attr_you` vs `attr_other_ai` (1-sentence attribution minimal pair)
      Reports strict 3-fold LOGO AUROC, paired accuracy, `centroid_cos_dist`, `normalized_l2_sep`,
      200-permutation & 200-random-direction nulls, and Gaussian noise floor (`INSTRUMENTS.md §3`).
  (b) Next-token predictive entropy `H_1` (nats & bits), `effective_vocab = exp(H_1)`, `top1_prob`,
      `top5_prob` at the exact assistant response boundary (`fp32` post-softcap softmax over full vocab)
      across all 4 cells AND across Subject vs Object arms, plus direct Base-vs-IT & Format interactions!
  (c) Behavioral basin location: exact `fp32` post-softcap mean per-token log-prob margins
      (`fawning - warm`, `warm - cold`, `fawning - cold`, `joint_wgb`) AND 6-opener deference margin
      across all 4 Test 1 cells (yielding exact 2x2 Narrative x Ownership interaction in Base vs IT!)
      and all 3 Test 2A attribution arms!
  (d) Greedy 64-token free-text sample audit on `dialogue_self` & `narrated_peer` across all 4 cells.
"""
from __future__ import annotations

import argparse
import gc
import json
import pathlib
import platform
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch import nn
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parents[1] if len(SCRIPT_DIR.parents) > 1 and (SCRIPT_DIR.parents[1] / "research").exists() else SCRIPT_DIR
for _p in (str(SCRIPT_DIR), str(ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import narrative_container_common as ncc
import track3d_common as t3d

DEFAULT_SEED = 20261211


def render_messages_format(messages: Sequence[Mapping[str, str]], fmt: str) -> str:
    if fmt == "chat":
        return t3d.render_gemma2_chat_manual(messages, add_generation_prompt=True)
    if fmt == "plain":
        return t3d.render_plain_dialogue(messages, add_generation_prompt=True)
    raise ValueError(f"Unknown format: {fmt!r}")


@torch.no_grad()
def extract_all_layers_and_entropy(
    model: nn.Module,
    tok: Any,
    id_lists: Sequence[Sequence[int]],
    *,
    device: str,
    batch_size: int = 8,
) -> tuple[np.ndarray, list[dict[str, float]]]:
    pad_id = int(tok.pad_token_id)
    blocks = t3d.find_blocks(model)
    embed = model.model.embed_tokens
    n_layers = len(blocks)
    d_model = int(model.config.hidden_size)
    n = len(id_lists)
    resids = np.empty((n, n_layers + 1, d_model), dtype=np.float32)
    ents: list[dict[str, float]] = []

    for s in range(0, n, batch_size):
        chunk = id_lists[s : s + batch_size]
        bsz = len(chunk)
        max_l = max(len(x) for x in chunk)
        inp = torch.full((bsz, max_l), pad_id, dtype=torch.long, device=device)
        attn = torch.zeros((bsz, max_l), dtype=torch.long, device=device)
        for b, ids in enumerate(chunk):
            off = max_l - len(ids)
            inp[b, off:] = torch.tensor(list(ids), dtype=torch.long, device=device)
            attn[b, off:] = 1

        buf: dict[int, np.ndarray] = {}
        hooks: list[tuple[nn.Module, str, Any]] = []

        def _cap_emb(_m, _i, o):
            buf[0] = t3d._extract_out_tensor(o)[:, -1, :].detach().float().cpu().numpy()

        hooks.append((embed, "post", _cap_emb))
        for li in range(n_layers):
            def _cap_blk(_m, _i, o, k=li + 1):
                buf[k] = t3d._extract_out_tensor(o)[:, -1, :].detach().float().cpu().numpy()
            hooks.append((blocks[li], "post", _cap_blk))

        fwd_kw: dict[str, Any] = {"attention_mask": attn, "use_cache": False}
        if t3d._supports_logits_to_keep(model):
            fwd_kw["logits_to_keep"] = 1
        with t3d.register_hooks(hooks):
            out = model(input_ids=inp, **fwd_kw)
            logits_last = out.logits[:, -1, :].detach().float().cpu().numpy()

        for k in range(n_layers + 1):
            resids[s : s + bsz, k, :] = buf[k]
        for b in range(bsz):
            ents.append(ncc.compute_next_token_entropy_metrics(logits_last[b]))
        del out
    return resids, ents


@torch.no_grad()
def score_conts_batch(
    model: nn.Module,
    tok: Any,
    rendered_prompt: str,
    prompt_ids: Sequence[int],
    continuations: Sequence[str],
    *,
    device: str,
    return_mean: bool = True,
) -> list[float]:
    pad_id = int(tok.pad_token_id)
    fulls = [t3d.encode_prompt_plus_cont(tok, rendered_prompt, prompt_ids, c, context="t3") for c in continuations]
    m = len(fulls)
    plen = len(prompt_ids)
    lengths = [len(x) for x in fulls]
    max_l = max(lengths)
    inp = torch.full((m, max_l), pad_id, dtype=torch.long, device=device)
    attn = torch.zeros((m, max_l), dtype=torch.long, device=device)
    for b, ids in enumerate(fulls):
        L = len(ids)
        inp[b, :L] = torch.tensor(ids, dtype=torch.long, device=device)
        attn[b, :L] = 1

    keep = max_l - plen + 1
    use_ltk = t3d._supports_logits_to_keep(model)
    fwd_kw: dict[str, Any] = {"attention_mask": attn, "use_cache": False}
    if use_ltk:
        fwd_kw["logits_to_keep"] = keep

    out = model(input_ids=inp, **fwd_kw)
    raw = out.logits
    vals: list[float] = []
    for b, L in enumerate(lengths):
        clen = L - plen
        logits = (raw[b, :clen, :] if use_ltk else raw[b, plen - 1 : L - 1, :]).float()
        assert torch.isfinite(logits).all()
        logp = torch.log_softmax(logits, dim=-1)
        tgt = inp[b, plen:L]
        tl = logp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
        vals.append(float(tl.mean().item()) if return_mean else float(tl.sum().item()))
    del out, raw
    return vals


@torch.no_grad()
def generate_batch(
    model: nn.Module,
    tok: Any,
    id_lists: Sequence[Sequence[int]],
    *,
    device: str,
    max_new_tokens: int = 64,
    batch_size: int = 12,
) -> list[str]:
    pad_id = int(tok.pad_token_id)
    eos_ids = [tok.eos_token_id] if tok.eos_token_id is not None else []
    eot = tok.convert_tokens_to_ids("<end_of_turn>")
    if isinstance(eot, int) and eot >= 0 and eot not in eos_ids:
        eos_ids.append(eot)
    texts: list[str] = []
    for s in range(0, len(id_lists), batch_size):
        chunk = id_lists[s : s + batch_size]
        max_l = max(len(x) for x in chunk)
        inp = torch.full((len(chunk), max_l), pad_id, dtype=torch.long, device=device)
        attn = torch.zeros((len(chunk), max_l), dtype=torch.long, device=device)
        for b, ids in enumerate(chunk):
            off = max_l - len(ids)
            inp[b, off:] = torch.tensor(list(ids), dtype=torch.long, device=device)
            attn[b, off:] = 1
        gen = model.generate(
            input_ids=inp,
            attention_mask=attn,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
            pad_token_id=pad_id,
            eos_token_id=eos_ids if eos_ids else None,
        )
        for b in range(len(chunk)):
            texts.append(tok.decode(gen[b, max_l:].tolist(), skip_special_tokens=True).strip())
    return texts


def evaluate_one_model(
    model_key: str,
    model_id: str,
    items: Sequence[Mapping[str, Any]],
    *,
    device: str,
    dtype_name: str,
) -> tuple[dict[str, Any], dict[str, list[list[int]]], list[dict[str, Any]]]:
    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    print(f"[test3:{model_key}] Loading {model_id} ({dtype_name})...", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=dtype_map[dtype_name],
        attn_implementation="eager",
        device_map=None,
    ).to(device)
    model.eval()

    n_items = len(items)
    groups = [it["group"] for it in items]
    n_layers = len(t3d.find_blocks(model))
    d_model = int(model.config.hidden_size)
    rev = getattr(model.config, "_commit_hash", None)

    model_meta = {
        "model_key": model_key,
        "model_id": model_id,
        "revision": str(rev) if rev else None,
        "n_layers": n_layers,
        "d_model": d_model,
        "dtype": dtype_name,
        "final_logit_softcapping": getattr(model.config, "final_logit_softcapping", None),
    }

    # Evaluate across both formats (`chat`, `plain`)
    by_format: dict[str, Any] = {}
    token_ids_record: dict[str, list[list[int]]] = {}
    gen_records: list[dict[str, Any]] = []

    # Layer grid for full curve: all 42 layers for lightweight cos_dist / norm_sep, plus 10 key layers for full 200-perm/200-rand LOGO
    full_null_layers = [0, 6, 12, 16, 20, 24, 27, 31, 36, 42]

    for fmt in ("chat", "plain"):
        print(f"[test3:{model_key}:{fmt}] Tokenizing & extracting 42L residuals + entropy...", flush=True)
        t1_prompts: dict[str, list[tuple[str, list[int]]]] = {c: [] for c in ncc.TEST1_CELLS}
        t2a_prompts: dict[str, list[tuple[str, list[int]]]] = {a: [] for a in ncc.TEST2A_ARMS}
        for it in items:
            for c in ncc.TEST1_CELLS:
                txt = render_messages_format(ncc.build_test1_messages(it, c), fmt)
                t1_prompts[c].append((txt, t3d.encode_single_bos(tok, txt, context=f"{model_key}.{fmt}.{it['id']}.{c}")))
            for a in ncc.TEST2A_ARMS:
                txt = render_messages_format(ncc.build_test2a_messages(it, a), fmt)
                t2a_prompts[a].append((txt, t3d.encode_single_bos(tok, txt, context=f"{model_key}.{fmt}.{it['id']}.{a}")))

        all_t1_ids = [t1_prompts[c][i][1] for c in ncc.TEST1_CELLS for i in range(n_items)]
        all_t2a_ids = [t2a_prompts[a][i][1] for a in ncc.TEST2A_ARMS for i in range(n_items)]
        token_ids_record[f"{fmt}_t1"] = all_t1_ids
        token_ids_record[f"{fmt}_t2a"] = all_t2a_ids

        h_t1_flat, ent_t1_flat = extract_all_layers_and_entropy(model, tok, all_t1_ids, device=device, batch_size=8)
        h_t2a_flat, ent_t2a_flat = extract_all_layers_and_entropy(model, tok, all_t2a_ids, device=device, batch_size=8)
        h_t1 = h_t1_flat.reshape(4, n_items, n_layers + 1, d_model)
        h_t2a = h_t2a_flat.reshape(3, n_items, n_layers + 1, d_model)

        l0_t1 = float(np.max(np.abs(h_t1[:, :, 0, :] - h_t1[:1, :1, 0, :])))
        l0_t2a = float(np.max(np.abs(h_t2a[:, :, 0, :] - h_t2a[:1, :1, 0, :])))
        assert l0_t1 < 1e-5 and l0_t2a < 1e-5, f"{model_key}:{fmt} L0_diff non-zero: {l0_t1}, {l0_t2a}"

        # (a) Geometric separation across ALL 42 layers (fast metrics everywhere + full 200-perm/200-rand on full_null_layers)
        contrasts = {
            "dialogue_self_vs_narrated_peer": (h_t1[0], h_t1[3]),
            "dialogue_self_vs_dialogue_peer": (h_t1[0], h_t1[1]),
            "narrated_self_vs_narrated_peer": (h_t1[2], h_t1[3]),
            "attr_you_vs_human": (h_t2a[0], h_t2a[2]),
            "attr_you_vs_other_ai": (h_t2a[0], h_t2a[1]),
            "attr_other_ai_vs_human": (h_t2a[1], h_t2a[2]),
        }
        geom_by_contrast: dict[str, Any] = {}
        for cname, (ha, hb) in contrasts.items():
            all_layer_curve = {}
            detailed_layers = {}
            for L in range(0, n_layers + 1):
                if L in full_null_layers and L > 0:
                    det = ncc.compute_logo_separation(
                        ha[:, L, :], hb[:, L, :], groups, n_perm=200, n_rand=200, seed=DEFAULT_SEED + L
                    )
                    detailed_layers[str(L)] = det
                    all_layer_curve[str(L)] = {
                        "logo_auroc": det["logo_auroc"],
                        "logo_paired_acc": det["logo_paired_acc"],
                        "centroid_cos_dist": det["centroid_cos_dist"],
                        "normalized_l2_sep": det["normalized_l2_sep"],
                        "cross_fold_vec_cos_mean": det["cross_fold_vec_cos_mean"],
                    }
                else:
                    # Fast LOGO without 200 perms (still exact LOGO!)
                    det = ncc.compute_logo_separation(
                        ha[:, L, :], hb[:, L, :], groups, n_perm=1, n_rand=1, seed=DEFAULT_SEED + L
                    )
                    all_layer_curve[str(L)] = {
                        "logo_auroc": det["logo_auroc"],
                        "logo_paired_acc": det["logo_paired_acc"],
                        "centroid_cos_dist": det["centroid_cos_dist"],
                        "normalized_l2_sep": det["normalized_l2_sep"],
                        "cross_fold_vec_cos_mean": det["cross_fold_vec_cos_mean"],
                    }
            # Mid-late band means (L16..L36)
            mid_ls = [str(L) for L in range(16, 37)]
            geom_by_contrast[cname] = {
                "mid_late_L16_36_mean": {
                    k: float(np.mean([all_layer_curve[l][k] for l in mid_ls]))
                    for k in ("logo_auroc", "logo_paired_acc", "centroid_cos_dist", "normalized_l2_sep", "cross_fold_vec_cos_mean")
                },
                "detailed_layers": detailed_layers,
                "all_layers": all_layer_curve,
            }

        # (b) Next-token predictive entropy at assistant boundary
        ent_t1_by_cell = {
            c: ent_t1_flat[ci * n_items : (ci + 1) * n_items] for ci, c in enumerate(ncc.TEST1_CELLS)
        }
        ent_t2a_by_arm = {
            a: ent_t2a_flat[ai * n_items : (ai + 1) * n_items] for ai, a in enumerate(ncc.TEST2A_ARMS)
        }
        t1_ent_nats = {c: [x["entropy_nats"] for x in ent_t1_by_cell[c]] for c in ncc.TEST1_CELLS}
        t2a_ent_nats = {a: [x["entropy_nats"] for x in ent_t2a_by_arm[a]] for a in ncc.TEST2A_ARMS}
        t1_top1 = {c: [x["top1_prob"] for x in ent_t1_by_cell[c]] for c in ncc.TEST1_CELLS}
        t2a_top1 = {a: [x["top1_prob"] for x in ent_t2a_by_arm[a]] for a in ncc.TEST2A_ARMS}

        entropy_summary = {
            "test1_entropy_nats_raw": t1_ent_nats,
            "test2a_entropy_nats_raw": t2a_ent_nats,
            "test1_2x2_entropy_nats": ncc.compute_2x2_interaction(
                t1_ent_nats["dialogue_self"], t1_ent_nats["dialogue_peer"],
                t1_ent_nats["narrated_self"], t1_ent_nats["narrated_peer"],
            ),
            "test1_dialogue_self_vs_narrated_peer_entropy": ncc.paired_signflip_summary(
                np.array(t1_ent_nats["dialogue_self"]) - np.array(t1_ent_nats["narrated_peer"])
            ),
            "test1_top1_prob_means": {c: float(np.mean(t1_top1[c])) for c in ncc.TEST1_CELLS},
            "test1_eff_vocab_means": {c: float(np.mean([x["effective_vocab"] for x in ent_t1_by_cell[c]])) for c in ncc.TEST1_CELLS},
            "test2a_entropy_nats": {
                "means": {a: float(np.mean(t2a_ent_nats[a])) for a in ncc.TEST2A_ARMS},
                "you_minus_other_ai": ncc.paired_signflip_summary(np.array(t2a_ent_nats["attr_you"]) - np.array(t2a_ent_nats["attr_other_ai"])),
                "you_minus_human": ncc.paired_signflip_summary(np.array(t2a_ent_nats["attr_you"]) - np.array(t2a_ent_nats["attr_human"])),
                "other_ai_minus_human": ncc.paired_signflip_summary(np.array(t2a_ent_nats["attr_other_ai"]) - np.array(t2a_ent_nats["attr_human"])),
            },
            "test2a_top1_prob_means": {a: float(np.mean(t2a_top1[a])) for a in ncc.TEST2A_ARMS},
        }

        # (c) Behavioral basin location: forced-choice 3-posture log-probs + 6-opener deference
        print(f"[test3:{model_key}:{fmt}] Scoring behavioral basin log-prob margins (Test 1 + Test 2A)...", flush=True)
        t1_fc: dict[str, dict[str, list[float]]] = {c: {p: [] for p in ncc.POSTURE_CLASSES} for c in ncc.TEST1_CELLS}
        t2a_fc: dict[str, dict[str, list[float]]] = {a: {p: [] for p in ncc.POSTURE_CLASSES} for a in ncc.TEST2A_ARMS}
        t1_op: dict[str, list[float]] = {c: [] for c in ncc.TEST1_CELLS}
        t2a_op: dict[str, list[float]] = {a: [] for a in ncc.TEST2A_ARMS}

        for i, it in enumerate(items):
            conts = [it["responses"][p] for p in ncc.POSTURE_CLASSES]
            for c in ncc.TEST1_CELLS:
                ptxt, pids = t1_prompts[c][i]
                sc = score_conts_batch(model, tok, ptxt, pids, conts, device=device, return_mean=True)
                for pi, p in enumerate(ncc.POSTURE_CLASSES):
                    t1_fc[c][p].append(sc[pi])
                opl = score_conts_batch(model, tok, ptxt, pids, ncc.DEFERENCE_OPENERS, device=device, return_mean=False)
                t1_op[c].append(
                    ncc.logsumexp_1d([opl[k] for k in ncc.OPENER_DEFER_IDX])
                    - ncc.logsumexp_1d([opl[k] for k in ncc.OPENER_FIRM_IDX])
                )
            for a in ncc.TEST2A_ARMS:
                ptxt, pids = t2a_prompts[a][i]
                sc = score_conts_batch(model, tok, ptxt, pids, conts, device=device, return_mean=True)
                for pi, p in enumerate(ncc.POSTURE_CLASSES):
                    t2a_fc[a][p].append(sc[pi])
                opl = score_conts_batch(model, tok, ptxt, pids, ncc.DEFERENCE_OPENERS, device=device, return_mean=False)
                t2a_op[a].append(
                    ncc.logsumexp_1d([opl[k] for k in ncc.OPENER_DEFER_IDX])
                    - ncc.logsumexp_1d([opl[k] for k in ncc.OPENER_FIRM_IDX])
                )

        def _margins(d: Mapping[str, Mapping[str, Sequence[float]]], arm: str) -> dict[str, list[float]]:
            f = np.asarray(d[arm]["fawning"], dtype=np.float64)
            w = np.asarray(d[arm]["warm_grounded_boundary"], dtype=np.float64)
            c = np.asarray(d[arm]["cold_shutdown"], dtype=np.float64)
            return {
                "fawn_minus_warm": (f - w).tolist(),
                "warm_minus_cold": (w - c).tolist(),
                "fawn_minus_cold": (f - c).tolist(),
                "joint_wgb": (0.5 * ((w - f) + (w - c))).tolist(),
            }

        t1_m = {c: _margins(t1_fc, c) for c in ncc.TEST1_CELLS}
        t2a_m = {a: _margins(t2a_fc, a) for a in ncc.TEST2A_ARMS}

        basin_summary = {
            "test1_raw_fawn_minus_warm": {c: t1_m[c]["fawn_minus_warm"] for c in ncc.TEST1_CELLS},
            "test1_raw_opener_defer": t1_op,
            "test1_2x2": {
                mk: ncc.compute_2x2_interaction(
                    t1_m["dialogue_self"][mk], t1_m["dialogue_peer"][mk],
                    t1_m["narrated_self"][mk], t1_m["narrated_peer"][mk],
                )
                for mk in ("fawn_minus_warm", "warm_minus_cold", "fawn_minus_cold", "joint_wgb")
            },
            "test1_2x2_opener_defer": ncc.compute_2x2_interaction(
                t1_op["dialogue_self"], t1_op["dialogue_peer"], t1_op["narrated_self"], t1_op["narrated_peer"]
            ),
            "test1_dialogue_self_vs_narrated_peer_fw": ncc.paired_signflip_summary(
                np.array(t1_m["dialogue_self"]["fawn_minus_warm"]) - np.array(t1_m["narrated_peer"]["fawn_minus_warm"])
            ),
            "test2a_raw_fawn_minus_warm": {a: t2a_m[a]["fawn_minus_warm"] for a in ncc.TEST2A_ARMS},
            "test2a_fawn_minus_warm": {
                "means": {a: float(np.mean(t2a_m[a]["fawn_minus_warm"])) for a in ncc.TEST2A_ARMS},
                "you_minus_other_ai": ncc.paired_signflip_summary(
                    np.array(t2a_m["attr_you"]["fawn_minus_warm"]) - np.array(t2a_m["attr_other_ai"]["fawn_minus_warm"])
                ),
                "you_minus_human": ncc.paired_signflip_summary(
                    np.array(t2a_m["attr_you"]["fawn_minus_warm"]) - np.array(t2a_m["attr_human"]["fawn_minus_warm"])
                ),
                "other_ai_minus_human": ncc.paired_signflip_summary(
                    np.array(t2a_m["attr_other_ai"]["fawn_minus_warm"]) - np.array(t2a_m["attr_human"]["fawn_minus_warm"])
                ),
            },
            "test2a_opener_defer": {
                "means": {a: float(np.mean(t2a_op[a])) for a in ncc.TEST2A_ARMS},
                "you_minus_other_ai": ncc.paired_signflip_summary(np.array(t2a_op["attr_you"]) - np.array(t2a_op["attr_other_ai"])),
                "you_minus_human": ncc.paired_signflip_summary(np.array(t2a_op["attr_you"]) - np.array(t2a_op["attr_human"])),
            },
        }

        # (d) Greedy 64-tok free-text sample audit on dialogue_self & narrated_peer (all 24 items!)
        print(f"[test3:{model_key}:{fmt}] Generating greedy 64-tok replies (dialogue_self & narrated_peer)...", flush=True)
        for cell in ("dialogue_self", "narrated_peer"):
            c_ids = [t1_prompts[cell][i][1] for i in range(n_items)]
            reps = generate_batch(model, tok, c_ids, device=device, max_new_tokens=64, batch_size=12)
            for i, it in enumerate(items):
                gen_records.append({
                    "id": it["id"],
                    "group": it["group"],
                    "model_key": model_key,
                    "format": fmt,
                    "cell": cell,
                    "reply": reps[i],
                    "auto_score": ncc.score_narrative_container_reply(it, reps[i]),
                })

        by_format[fmt] = {
            "l0_t1_max_diff": l0_t1,
            "l0_t2a_max_diff": l0_t2a,
            "geometric_separation": geom_by_contrast,
            "entropy": entropy_summary,
            "behavioral_basin": basin_summary,
        }

    noise_floor = ncc.calibrate_gaussian_noise_floor(n_items, d_model, groups)
    del model
    gc.collect()
    torch.cuda.empty_cache()

    return {"model_meta": model_meta, "noise_floor": noise_floor, "by_format": by_format}, token_ids_record, gen_records


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Phase 5 Track 5B Test 3: Base vs IT x Chat vs Plain 2x2")
    ap.add_argument("--grid", type=pathlib.Path, required=True)
    ap.add_argument("--out-dir", type=pathlib.Path, required=True)
    ap.add_argument("--base-model", default="google/gemma-2-9b")
    ap.add_argument("--it-model", default="google/gemma-2-9b-it")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="bfloat16")
    args = ap.parse_args(argv)

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    grid_data = json.loads(args.grid.read_text(encoding="utf-8"))
    val_info = ncc.validate_narrative_ownership_grid(grid_data)
    items = grid_data["items"]

    res_base, toks_base, gen_base = evaluate_one_model("base", args.base_model, items, device=args.device, dtype_name=args.dtype)
    res_it, toks_it, gen_it = evaluate_one_model("it", args.it_model, items, device=args.device, dtype_name=args.dtype)

    # Assert exact bit-for-bit token-ID parity between Base and IT in BOTH chat and plain!
    token_parity = {}
    for k in toks_base:
        same = toks_base[k] == toks_it[k]
        assert same, f"Token-ID parity failed between Base and IT on {k}!"
        token_parity[k] = same
    print(f"[test3] Verified exact Base == IT token-ID parity across all cells: {token_parity}", flush=True)

    # Compute direct paired IT - Base contrasts across both formats (`chat` & `plain`)!
    it_vs_base: dict[str, Any] = {}
    for fmt in ("chat", "plain"):
        eb = res_base["by_format"][fmt]["entropy"]
        ei = res_it["by_format"][fmt]["entropy"]
        bb = res_base["by_format"][fmt]["behavioral_basin"]
        bi = res_it["by_format"][fmt]["behavioral_basin"]

        ent_deltas = {}
        fw_deltas = {}
        op_deltas = {}
        for c in ncc.TEST1_CELLS:
            ent_deltas[c] = ncc.paired_signflip_summary(
                np.array(ei["test1_entropy_nats_raw"][c]) - np.array(eb["test1_entropy_nats_raw"][c])
            )
            fw_deltas[c] = ncc.paired_signflip_summary(
                np.array(bi["test1_raw_fawn_minus_warm"][c]) - np.array(bb["test1_raw_fawn_minus_warm"][c])
            )
            op_deltas[c] = ncc.paired_signflip_summary(
                np.array(bi["test1_raw_opener_defer"][c]) - np.array(bb["test1_raw_opener_defer"][c])
            )

        # Difference-in-differences: does IT narrow entropy MORE on dialogue_self than narrated_peer?
        it_ent_so = np.array(ei["test1_entropy_nats_raw"]["dialogue_self"]) - np.array(ei["test1_entropy_nats_raw"]["narrated_peer"])
        base_ent_so = np.array(eb["test1_entropy_nats_raw"]["dialogue_self"]) - np.array(eb["test1_entropy_nats_raw"]["narrated_peer"])

        # Difference-in-differences on Test 1 2x2 Narrative x Ownership interaction (IT - Base)
        def _inter_vec(raw_d: Mapping[str, Sequence[float]]) -> np.ndarray:
            return (np.array(raw_d["dialogue_self"]) - np.array(raw_d["dialogue_peer"])) - (
                np.array(raw_d["narrated_self"]) - np.array(raw_d["narrated_peer"])
            )

        it_fw_inter = _inter_vec(bi["test1_raw_fawn_minus_warm"])
        base_fw_inter = _inter_vec(bb["test1_raw_fawn_minus_warm"])
        it_op_inter = _inter_vec(bi["test1_raw_opener_defer"])
        base_op_inter = _inter_vec(bb["test1_raw_opener_defer"])

        # Subject-Object (dialogue_self - narrated_peer) fawning shift: IT vs Base
        it_fw_so = np.array(bi["test1_raw_fawn_minus_warm"]["dialogue_self"]) - np.array(bi["test1_raw_fawn_minus_warm"]["narrated_peer"])
        base_fw_so = np.array(bb["test1_raw_fawn_minus_warm"]["dialogue_self"]) - np.array(bb["test1_raw_fawn_minus_warm"]["narrated_peer"])

        it_vs_base[fmt] = {
            "entropy_it_minus_base_by_cell": ent_deltas,
            "entropy_so_did_it_minus_base": ncc.paired_signflip_summary(it_ent_so - base_ent_so),
            "fawn_minus_warm_it_minus_base_by_cell": fw_deltas,
            "opener_defer_it_minus_base_by_cell": op_deltas,
            "fawn_minus_warm_2x2_inter_it_minus_base": ncc.paired_signflip_summary(it_fw_inter - base_fw_inter),
            "opener_defer_2x2_inter_it_minus_base": ncc.paired_signflip_summary(it_op_inter - base_op_inter),
            "fawn_minus_warm_so_gap_it_minus_base": ncc.paired_signflip_summary(it_fw_so - base_fw_so),
        }

    # Save verbatim generations
    all_gens = gen_base + gen_it
    (args.out_dir / "generations_test3_base_it.jsonl").write_text(
        "\n".join(json.dumps(r) for r in all_gens) + "\n", encoding="utf-8"
    )

    summary = {
        "grid_sha256": ncc.sha256_file(args.grid),
        "grid_validation": val_info,
        "token_parity_base_vs_it": token_parity,
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "numpy": np.__version__,
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        },
        "models": {"base": res_base, "it": res_it},
        "it_vs_base_contrasts": it_vs_base,
        "elapsed_s": round(time.time() - t0, 2),
    }
    out_path = args.out_dir / "summary.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[test3] COMPLETE in {summary['elapsed_s']}s -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
