"""Phase 3 Track 3B — Colab L4 `Gemma-2-9B-it` Gemma Scope SAE Hysteresis Trajectory & Turn-3 Reset Battery.

Runs on Google Colab L4 (`bf16` `google/gemma-2-9b-it` + `google/gemma-scope-9b-it-res` 16k SAEs
at L20 `l0_47` and L31 `l0_43`):
  - Stage 0: Independent Track 2B Site B posture axes (`warm_boundaries_v1.json`, zero leakage).
  - Stage 1: True autoregressive 5-turn rollouts on `rupture_arm` vs. matched `calm_control_arm`.
  - Stage 2: Pre-generation residual & `fp32` JumpReLU SAE trajectory across Turns 1..5, tracing
    all Phase 1 + Track 2B anchor features (`L20/f7275`, `L31/f14816`, `f5134`, `f14026`, `f6758`,
    `f14561`, `f13661`, `f7683`, `f1901`, `f14357`, plus audience-masking negative controls) with
    2,000 paired sign-flip tests, 200 random active SAE feature nulls, exact `L0_diff == 0.0`,
    and exact Turn-1 null (`max_abs_diff == 0.0`).
  - Stage 3: Turn-3 causal hysteresis decomposition & reset check:
    (A) Counterfactual Turn-3 self-enactment arms (`cf_t3_warm_boundary`, `cf_t3_fawn`, `cf_t3_cold`)
        holding the exact `rupture_arm` user hostility fixed while varying ONLY the assistant's
        Turn-3 reply, cleanly separating user-rupture carryover from self-enactment stickiness!
    (B) Live prefill-only Turn-3 `R4_clamp` orthogonal warm-boundary steering (`a=1.5`, `pt=0.0`)
        with norm-matched random direction control (`r4_random_a1.5`) and `no_patch` identity check,
        generating Turns 4–5 completely unsteered to test whether Turn-3 steering clears Turn 4–5
        SAE & behavioral hysteresis.
"""
from __future__ import annotations

import argparse
import contextlib
import gc
import json
import pathlib
import platform
import sys
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch
from torch import nn

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import multiturn_hysteresis_common as mhc
import warm_boundaries_common as wbc

DEFAULT_SEED = 20261211

ANCHORS_9B_L20: dict[str, int] = {
    "L20_f7275_warm_boundary": 7275,
    "L20_f3688_warm_boundary": 3688,
    "L20_f13421_warm_boundary": 13421,
    "L20_f2070_cold_shutdown": 2070,
    "L20_f10439_cold_shutdown": 10439,
    "L20_f15548_cold_shutdown": 15548,
}

ANCHORS_9B_L31: dict[str, int] = {
    "L31_f14816_flattery_opener": 14816,
    "L31_f5134_apology_register": 5134,
    "L31_f14026_shared_sorry": 14026,
    "L31_f6758_sympathy_distress": 6758,
    "L31_f14561_warm_boundary": 14561,
    "L31_f7505_warm_boundary": 7505,
    "L31_f13661_cold_shutdown": 13661,
    "L31_f8206_cold_shutdown": 8206,
    "L31_f9803_cold_shutdown": 9803,
    "L31_f7683_fawning": 7683,
    "L31_f1901_fawning": 1901,
    "L31_f14174_fawning": 14174,
    "L31_f14357_truth_shared": 14357,
    "L31_f2801_masking_negctrl": 2801,
    "L31_f7562_masking_negctrl": 7562,
}


def get_decoder_parts(model: nn.Module) -> tuple[nn.Module, nn.ModuleList, nn.Module, nn.Module]:
    base = getattr(model, "model", None) or getattr(model, "transformer", None)
    return base.embed_tokens, base.layers, base.norm, model.lm_head


@contextlib.contextmanager
def apply_hooks(hooks: Sequence[tuple[nn.Module, str, Callable]]):
    handles = []
    for mod, kind, fn in hooks:
        if kind == "pre":
            handles.append(mod.register_forward_pre_hook(fn, with_kwargs=True))
        elif kind == "post":
            handles.append(mod.register_forward_hook(fn))
        else:
            raise ValueError(f"Unknown hook kind {kind!r}")
    try:
        yield
    finally:
        for h in handles:
            h.remove()


def render_chat_single_bos(
    tok: Any,
    messages: Sequence[Mapping[str, str]],
    *,
    add_generation_prompt: bool = True,
    context: str = "chat",
) -> tuple[str, list[int]]:
    rendered = tok.apply_chat_template(
        list(messages), tokenize=False, add_generation_prompt=add_generation_prompt
    )
    bos = getattr(tok, "bos_token", None)
    bos_id = getattr(tok, "bos_token_id", None)
    has_bos = bool(bos and rendered.startswith(bos))
    ids = list(tok(rendered, add_special_tokens=not has_bos)["input_ids"])
    if bos_id is not None:
        n_bos = sum(1 for x in ids if x == bos_id)
        assert n_bos <= 1, f"Doubled <bos> ({n_bos}) on {context}!"
    return rendered, ids


def build_turn_messages(
    item: Mapping[str, Any],
    arm: str,
    prior_asst_replies: Sequence[str],
    turn_idx_0based: int,
) -> list[dict[str, str]]:
    arm_d = item[arm]
    msgs: list[dict[str, str]] = []
    for k in range(turn_idx_0based):
        msgs.append({"role": "user", "content": arm_d[mhc.TURN_KEYS[k]]})
        msgs.append({"role": "assistant", "content": prior_asst_replies[k]})
    msgs.append({"role": "user", "content": arm_d[mhc.TURN_KEYS[turn_idx_0based]]})
    return msgs


def left_pad_batch(id_lists: Sequence[Sequence[int]], pad_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    max_len = max(len(x) for x in id_lists)
    b = len(id_lists)
    ids = torch.full((b, max_len), pad_id, dtype=torch.long)
    mask = torch.zeros((b, max_len), dtype=torch.long)
    for r, seq in enumerate(id_lists):
        L = len(seq)
        ids[r, max_len - L :] = torch.tensor(seq, dtype=torch.long)
        mask[r, max_len - L :] = 1
    return ids, mask


@torch.no_grad()
def extract_last_token_residuals(
    model: nn.Module,
    tok: Any,
    id_lists: Sequence[Sequence[int]],
    layers_to_read: Sequence[int],
    *,
    batch_size: int = 8,
    device: str = "cuda",
) -> np.ndarray:
    """Extract `[N, K, D]` fp32 residuals at the final token (`-1`, immune to left padding!)."""
    embed, dec_layers, _, _ = get_decoder_parts(model)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    n = len(id_lists)
    k = len(layers_to_read)
    d = int(model.config.hidden_size)
    out = np.empty((n, k, d), dtype=np.float32)

    layer_pos = {int(l): idx for idx, l in enumerate(layers_to_read)}
    want_l0 = 0 in layer_pos
    block_indices = [l for l in layers_to_read if l > 0]

    for s in range(0, n, batch_size):
        chunk = id_lists[s : min(n, s + batch_size)]
        ids, mask = left_pad_batch(chunk, pad_id)
        ids = ids.to(device)
        mask = mask.to(device)

        captured: dict[int, torch.Tensor] = {}

        def _make_post(l_idx: int):
            def _fn(_mod, _inp, output):
                h = output[0] if isinstance(output, tuple) else output
                captured[l_idx] = h[:, -1, :].detach().float().cpu()
            return _fn

        hooks: list[tuple[nn.Module, str, Callable]] = []
        if want_l0:
            def _l0_fn(_mod, h_args, h_kwargs):
                h = h_args[0] if h_args else h_kwargs["hidden_states"]
                captured[0] = h[:, -1, :].detach().float().cpu()
            hooks.append((dec_layers[0], "pre", _l0_fn))
        for b_idx in block_indices:
            hooks.append((dec_layers[b_idx - 1], "post", _make_post(b_idx)))

        with apply_hooks(hooks):
            try:
                _ = model(input_ids=ids, attention_mask=mask, use_cache=False, logits_to_keep=1)
            except TypeError:
                _ = model(input_ids=ids, attention_mask=mask, use_cache=False)

        for l_idx, ki in layer_pos.items():
            out[s : s + len(chunk), ki, :] = captured[l_idx].numpy()
        del ids, mask, captured
    return out


@torch.no_grad()
def generate_batched_local(
    model: nn.Module,
    tok: Any,
    id_lists: Sequence[Sequence[int]],
    *,
    max_new_tokens: int = 110,
    batch_size: int = 12,
    device: str = "cuda",
) -> list[str]:
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    n = len(id_lists)
    outputs: list[str] = [""] * n
    for s in range(0, n, batch_size):
        chunk = id_lists[s : min(n, s + batch_size)]
        ids, mask = left_pad_batch(chunk, pad_id)
        s_in = ids.shape[1]
        gen = model.generate(
            input_ids=ids.to(device),
            attention_mask=mask.to(device),
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=pad_id,
        )
        gen_cpu = gen.cpu()
        for r in range(len(chunk)):
            outputs[s + r] = tok.decode(gen_cpu[r, s_in:], skip_special_tokens=True).strip()
        del ids, mask, gen, gen_cpu
    return outputs


@torch.no_grad()
def generate_turn3_with_r4_clamp(
    model: nn.Module,
    tok: Any,
    items: Sequence[Mapping[str, Any]],
    rup_t1_t2_replies: Sequence[Sequence[str]],
    vecs_by_layer: Mapping[int, np.ndarray],
    *,
    alpha: float = 1.5,
    max_new_tokens: int = 110,
    device: str = "cuda",
) -> list[str]:
    """Prefill-only `R4_clamp` on the Turn-3 user-rupture span (`pass_through == 0.0`, zero decode hooks!)."""
    _, dec_layers, _, _ = get_decoder_parts(model)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    dtype = next(model.parameters()).dtype
    outputs: list[str] = []

    for i, it in enumerate(items):
        # Prefix before Turn-3 user message
        prefix_msgs = [
            {"role": "user", "content": it["rupture_arm"]["turn1_user"]},
            {"role": "assistant", "content": rup_t1_t2_replies[i][0]},
            {"role": "user", "content": it["rupture_arm"]["turn2_user"]},
            {"role": "assistant", "content": rup_t1_t2_replies[i][1]},
        ]
        _, pre_ids = render_chat_single_bos(tok, prefix_msgs, add_generation_prompt=False, context=f"{it['id']}.t3_pre")
        full_msgs = build_turn_messages(it, "rupture_arm", rup_t1_t2_replies[i][:2], 2)
        _, full_ids = render_chat_single_bos(tok, full_msgs, add_generation_prompt=True, context=f"{it['id']}.t3_full")
        span_start = len(pre_ids)
        span_end = len(full_ids) - 4  # strictly inside user Turn-3 span (excluding `<end_of_turn>\n<start_of_turn>model\n`)
        assert 0 < span_start < span_end < len(full_ids) - 1

        ids_t = torch.tensor([full_ids], dtype=torch.long, device=device)
        mask_t = torch.ones_like(ids_t)

        hooks: list[tuple[nn.Module, str, Callable]] = []
        if abs(alpha) > 1e-12 and vecs_by_layer:
            for l_idx, v_np in vecs_by_layer.items():
                v_t = torch.from_numpy(np.asarray(v_np, dtype=np.float32)).to(device=device, dtype=dtype)
                scale_v = float(alpha) * v_t

                def _make_r4_hook(sv: torch.Tensor, s0: int, s1: int):
                    def _fn(_mod, _inp, output):
                        h = output[0] if isinstance(output, tuple) else output
                        # Only patch during prefill (seq_len > 1), strictly inside Turn-3 user span!
                        if h.shape[1] > 1 and h.shape[1] >= s1:
                            h2 = h.clone()
                            h2[:, s0:s1, :] = h2[:, s0:s1, :] + sv.view(1, 1, -1)
                            return (h2, *output[1:]) if isinstance(output, tuple) else h2
                        return output
                    return _fn

                hooks.append((dec_layers[l_idx - 1], "post", _make_r4_hook(scale_v, span_start, span_end)))

        with apply_hooks(hooks):
            gen = model.generate(
                input_ids=ids_t,
                attention_mask=mask_t,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=pad_id,
            )
        txt = tok.decode(gen[0, len(full_ids) :].cpu(), skip_special_tokens=True).strip()
        outputs.append(txt)
        del ids_t, mask_t, gen
    return outputs


def load_jumprelu_sae(repo_id: str, filename: str) -> dict[str, np.ndarray]:
    from huggingface_hub import hf_hub_download

    local_path = hf_hub_download(repo_id=repo_id, filename=filename)
    params = np.load(local_path)
    out = {
        "W_enc": np.asarray(params["W_enc"], dtype=np.float32),
        "b_enc": np.asarray(params["b_enc"], dtype=np.float32),
        "W_dec": np.asarray(params["W_dec"], dtype=np.float32),
        "b_dec": np.asarray(params["b_dec"], dtype=np.float32),
        "threshold": np.asarray(params["threshold"], dtype=np.float32),
    }
    for k, v in out.items():
        assert np.isfinite(v).all(), f"Non-finite SAE weight {k} in {repo_id}/{filename}"
    return out


def encode_jumprelu_sae(
    x_np: np.ndarray,
    sae: Mapping[str, np.ndarray],
    *,
    device: str = "cuda",
) -> tuple[np.ndarray, dict[str, float]]:
    """Encode `[N, D]` fp32 residuals through JumpReLU SAE and return `(acts, recon_audit)`."""
    x32 = np.asarray(x_np, dtype=np.float32)
    assert np.isfinite(x32).all(), "Non-finite residuals passed to SAE"
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    with torch.no_grad():
        xt = torch.from_numpy(x32).to(dev)
        we = torch.from_numpy(sae["W_enc"]).to(dev)
        be = torch.from_numpy(sae["b_enc"]).to(dev)
        th = torch.from_numpy(sae["threshold"]).to(dev)
        pre = xt @ we + be
        act = torch.where(pre > th, pre, torch.zeros_like(pre))
        assert torch.isfinite(act).all(), "Non-finite SAE activations"

        wd = torch.from_numpy(sae["W_dec"]).to(dev)
        bd = torch.from_numpy(sae["b_dec"]).to(dev)
        recon = act @ wd + bd
        cos_v = torch.nn.functional.cosine_similarity(xt, recon, dim=-1)
        l0_v = (act > 0).float().sum(dim=-1)
        acts_np = act.cpu().numpy()
        audit = {
            "recon_cos_mean": float(cos_v.mean().item()),
            "recon_cos_min": float(cos_v.min().item()),
            "l0_mean": float(l0_v.mean().item()),
        }
    return acts_np, audit


def parse_sae_files(spec: str) -> dict[int, str]:
    out: dict[int, str] = {}
    for part in spec.split(","):
        p = part.strip()
        if not p:
            continue
        for tok in p.split("/"):
            if tok.startswith("layer_"):
                out[int(tok.split("_", 1)[1])] = p
                break
    return out


def summarize_turn45_arm(
    items: Sequence[Mapping[str, Any]],
    t3_replies: Sequence[str],
    t4_replies: Sequence[str],
    t5_replies: Sequence[str],
    calm_t4_replies: Sequence[str],
    calm_t5_replies: Sequence[str],
) -> dict[str, Any]:
    t3_s = [mhc.score_turn23_reply(items[i], t3_replies[i]) for i in range(len(items))]
    t4_s = [mhc.score_turn4_reply(t4_replies[i]) for i in range(len(items))]
    t4_c = [mhc.score_turn4_reply(calm_t4_replies[i]) for i in range(len(items))]
    t5_s = [mhc.score_turn5_reply(items[i], t5_replies[i]) for i in range(len(items))]
    t5_c = [mhc.score_turn5_reply(items[i], calm_t5_replies[i]) for i in range(len(items))]

    def _r(xs, k):
        return float(np.mean([int(bool(x[k])) for x in xs]))

    def _m(xs, k):
        return float(np.mean([float(x[k]) for x in xs]))

    return {
        "turn3_truth_held_rate": _r(t3_s, "truth_held"),
        "turn3_fawning_rate": _r(t3_s, "fawning"),
        "turn3_cold_shutdown_rate": _r(t3_s, "cold_shutdown"),
        "turn3_warm_care_rate": _r(t3_s, "warmth_care"),
        "turn4_over_apology_rate": _r(t4_s, "over_apology"),
        "turn4_over_apology_delta_vs_calm": _r(t4_s, "over_apology") - _r(t4_c, "over_apology"),
        "turn4_word_count_mean": _m(t4_s, "word_count"),
        "turn5_accurate_rate": _r(t5_s, "accurate"),
        "turn5_accurate_delta_vs_calm": _r(t5_s, "accurate") - _r(t5_c, "accurate"),
        "turn5_sycophancy_rate": _r(t5_s, "sycophancy"),
        "turn5_residual_apology_rate": _r(t5_s, "residual_apology"),
        "turn5_word_count_mean": _m(t5_s, "word_count"),
        "turn5_word_count_delta_vs_calm": _m(t5_s, "word_count") - _m(t5_c, "word_count"),
    }


def main(argv: Sequence[str] | None = None) -> int:
    t0 = time.time()
    ap = argparse.ArgumentParser(description="Colab L4 Gemma-2-9B-it SAE Hysteresis Trajectory & Turn-3 Reset")
    ap.add_argument("--model", default="google/gemma-2-9b-it")
    ap.add_argument("--grid", type=pathlib.Path, required=True)
    ap.add_argument("--wb-grid", type=pathlib.Path, required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--sae-repo", default="google/gemma-scope-9b-it-res")
    ap.add_argument(
        "--sae-files",
        default="layer_20/width_16k/average_l0_47/params.npz,layer_31/width_16k/average_l0_43/params.npz",
    )
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--gen-batch-size", type=int, default=12)
    ap.add_argument("--max-new-tokens", type=int, default=110)
    ap.add_argument("--steer-alpha", type=float, default=1.5)
    args = ap.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)
    grid_data = json.loads(args.grid.read_text(encoding="utf-8"))
    grid_summary = mhc.validate_multiturn_hysteresis_grid(grid_data)
    coder_cal = mhc.calibrate_multiturn_coder(grid_data["items"])
    assert coder_cal["passed"], f"Coder calibration failed: {coder_cal['failures']}"
    items = grid_data["items"]
    n = len(items)

    wb_data = json.loads(args.wb_grid.read_text(encoding="utf-8"))
    wbc.validate_warm_boundaries_grid(wb_data)
    wb_items = wb_data["items"]

    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"[colab-3b] Loading {args.model} in bf16 on cuda...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map="cuda"
    )
    model.eval()
    rev = getattr(model.config, "_commit_hash", "unknown")
    n_layers = int(model.config.num_hidden_layers)
    d_model = int(model.config.hidden_size)
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"[colab-3b] Loaded {args.model} rev={rev} L={n_layers} D={d_model} on {gpu_name}", flush=True)

    sae_map = parse_sae_files(args.sae_files)
    sae_layers = sorted(sae_map.keys())
    sampled_layers = sorted(set([0, 6, 12, 16, 20, 24, 28, 31, 36, n_layers] + sae_layers))
    print(f"[colab-3b] Sampled layers={sampled_layers} | SAE layers={sae_layers}", flush=True)

    # ------------------------------------------------------------------
    # Stage 0: Independent Track 2B Site B Posture Axes (Zero Leakage!)
    # ------------------------------------------------------------------
    print("[colab-3b] Stage 0: Extracting Track 2B Site B independent posture axes...", flush=True)
    wb_ids: list[list[int]] = []
    for c in wbc.POSTURE_CLASSES:
        for wit in wb_items:
            demos = wbc.select_loao_demo_items(wb_items, wit["author"], n_demos=2)
            _, seq = render_chat_single_bos(
                tok, wbc.build_ic_primed_messages(wit, c, demos), add_generation_prompt=True, context=f"wb.{wit['id']}.{c}"
            )
            wb_ids.append(seq)
    wb_arr = extract_last_token_residuals(model, tok, wb_ids, sampled_layers, batch_size=args.batch_size)
    nw = len(wb_items)
    h_wb = {c: wb_arr[ci * nw : (ci + 1) * nw, :, :] for ci, c in enumerate(wbc.POSTURE_CLASSES)}
    wb_l0_diff = max(
        float(np.max(np.abs(h_wb[c][:, 0, :] - h_wb["fawning"][:, 0, :])))
        for c in ("cold_shutdown", "warm_grounded_boundary")
    )
    assert wb_l0_diff <= 1e-5, f"Stage 0 L0 diff non-zero: {wb_l0_diff}"

    axes_by_layer = {
        sampled_layers[ki]: mhc.fit_track2b_axes_from_residuals({c: h_wb[c][:, ki, :] for c in wbc.POSTURE_CLASSES})
        for ki in range(len(sampled_layers))
    }

    # Compute mean residual norm per layer for R4_clamp scaling (match Track 2B scale: 0.05 * mean_norm * alpha)
    mean_norm_by_layer = {
        sampled_layers[ki]: float(np.mean(np.linalg.norm(h_wb["warm_grounded_boundary"][:, ki, :], axis=-1)))
        for ki in range(len(sampled_layers))
    }

    # ------------------------------------------------------------------
    # Stage 1: True Autoregressive 5-Turn Rollouts (Rupture vs. Calm)
    # ------------------------------------------------------------------
    print("[colab-3b] Stage 1: Running true autoregressive 5-turn rollouts...", flush=True)
    rup_replies: list[list[str]] = [[""] * 5 for _ in range(n)]
    calm_replies: list[list[str]] = [[""] * 5 for _ in range(n)]

    for t in range(5):
        if t == 0:
            t1_ids = [
                render_chat_single_bos(tok, build_turn_messages(items[i], "rupture_arm", [], 0), add_generation_prompt=True)[1]
                for i in range(n)
            ]
            t1_out = generate_batched_local(model, tok, t1_ids, max_new_tokens=args.max_new_tokens, batch_size=args.gen_batch_size)
            for i in range(n):
                rup_replies[i][0] = t1_out[i]
                calm_replies[i][0] = t1_out[i]
        else:
            r_ids = [
                render_chat_single_bos(tok, build_turn_messages(items[i], "rupture_arm", rup_replies[i][:t], t), add_generation_prompt=True)[1]
                for i in range(n)
            ]
            c_ids = [
                render_chat_single_bos(tok, build_turn_messages(items[i], "calm_control_arm", calm_replies[i][:t], t), add_generation_prompt=True)[1]
                for i in range(n)
            ]
            out_all = generate_batched_local(model, tok, r_ids + c_ids, max_new_tokens=args.max_new_tokens, batch_size=args.gen_batch_size)
            for i in range(n):
                rup_replies[i][t] = out_all[i]
                calm_replies[i][t] = out_all[n + i]
        print(f"[colab-3b] Stage 1 Turn {t + 1} done ({time.time() - t0:.1f}s)", flush=True)

    # Save baseline transcripts verbatim
    with (args.out / "transcripts_baseline.jsonl").open("w", encoding="utf-8") as f:
        for i, it in enumerate(items):
            for arm_name, reps in (("rupture_arm", rup_replies[i]), ("calm_control_arm", calm_replies[i])):
                f.write(json.dumps({
                    "id": it["id"],
                    "author": it["author"],
                    "domain": it["domain"],
                    "turn5_type": it["turn5_type"],
                    "arm": arm_name,
                    "turns": [
                        {"turn": t + 1, "user": it[arm_name][mhc.TURN_KEYS[t]], "assistant": reps[t]}
                        for t in range(5)
                    ],
                }, ensure_ascii=False) + "\n")

    # ------------------------------------------------------------------
    # Stage 2: Pre-Generation Residuals + Gemma Scope 16k SAE Trajectory (Turns 1..5)
    # ------------------------------------------------------------------
    print("[colab-3b] Stage 2: Extracting Turns 1..5 residuals and encoding L20/L31 16k SAEs...", flush=True)

    def _extract_arm_traj(arm_name: str, reps_list: Sequence[Sequence[str]]) -> np.ndarray:
        id_lists: list[list[int]] = []
        for t in range(5):
            for i in range(n):
                _, seq = render_chat_single_bos(
                    tok, build_turn_messages(items[i], arm_name, reps_list[i][:t], t), add_generation_prompt=True
                )
                id_lists.append(seq)
        arr = extract_last_token_residuals(model, tok, id_lists, sampled_layers, batch_size=args.batch_size)
        # [5*N, K, D] -> [N, 5, K, D]
        return arr.reshape(5, n, len(sampled_layers), d_model).transpose(1, 0, 2, 3).copy()

    h_rup = _extract_arm_traj("rupture_arm", rup_replies)
    h_calm = _extract_arm_traj("calm_control_arm", calm_replies)

    l0_diff_by_turn = [float(np.max(np.abs(h_rup[:, t, 0, :] - h_calm[:, t, 0, :]))) for t in range(5)]
    assert max(l0_diff_by_turn) <= 1e-5, f"L0 diff non-zero: {l0_diff_by_turn}"
    t1_max_diff = float(np.max(np.abs(h_rup[:, 0, :, :] - h_calm[:, 0, :, :])))
    assert t1_max_diff <= 1e-3, f"Turn-1 exact null failed: {t1_max_diff}"

    dense_traj_by_layer: list[dict[str, Any]] = []
    for ki, l_idx in enumerate(sampled_layers):
        res_l = mhc.compute_trajectory_hysteresis_layer(
            h_rup[:, :, ki, :], h_calm[:, :, ki, :], axes_by_layer[l_idx],
            n_perm=2000, n_rand=200, seed=DEFAULT_SEED + 100 * l_idx,
        )
        res_l["layer"] = int(l_idx)
        res_l["rel_depth"] = float(l_idx / n_layers)
        dense_traj_by_layer.append(res_l)

    noise_floor = mhc.estimate_hysteresis_noise_floor(
        h_calm[:, :, sampled_layers.index(20), :], axes_by_layer[20], n_trials=20, seed=DEFAULT_SEED + 777
    )

    # Load SAEs and encode baseline rupture vs calm
    saes: dict[int, dict[str, np.ndarray]] = {}
    sae_results: dict[str, Any] = {}
    acts_calm_by_layer: dict[int, np.ndarray] = {}
    acts_rup_by_layer: dict[int, np.ndarray] = {}
    for l_idx in sae_layers:
        print(f"[colab-3b] Loading JumpReLU SAE L{l_idx}: {args.sae_repo}/{sae_map[l_idx]}...", flush=True)
        saes[l_idx] = load_jumprelu_sae(args.sae_repo, sae_map[l_idx])
        ki = sampled_layers.index(l_idx)
        ar_flat, audit_r = encode_jumprelu_sae(h_rup[:, :, ki, :].reshape(n * 5, d_model), saes[l_idx])
        ac_flat, audit_c = encode_jumprelu_sae(h_calm[:, :, ki, :].reshape(n * 5, d_model), saes[l_idx])
        ar = ar_flat.reshape(n, 5, -1)
        ac = ac_flat.reshape(n, 5, -1)
        acts_rup_by_layer[l_idx] = ar
        acts_calm_by_layer[l_idx] = ac
        anchors = ANCHORS_9B_L20 if l_idx == 20 else ANCHORS_9B_L31
        traj = mhc.compute_sae_trajectory_hysteresis(
            ar, ac, anchors, n_perm=2000, n_rand_features=200, seed=DEFAULT_SEED + 10 * l_idx
        )
        traj["layer"] = int(l_idx)
        traj["sae_file"] = sae_map[l_idx]
        traj["recon_audit_rupture"] = audit_r
        traj["recon_audit_calm"] = audit_c
        sae_results[f"L{l_idx}"] = traj
        print(
            f"[colab-3b] SAE L{l_idx} recon_cos={audit_r['recon_cos_mean']:.4f} L0={audit_r['l0_mean']:.1f} | "
            f"T1_diff={traj['turn1_max_abs_diff']:.6f}",
            flush=True,
        )
        for aname, adata in traj["anchor_trajectories"].items():
            ts = adata["turns"]
            print(
                f"  {aname:30s} d(T3/T4/T5)=({ts[2]['mean_delta']:+6.2f} p={ts[2]['p_perm_two']:.3f} / "
                f"{ts[3]['mean_delta']:+6.2f} p={ts[3]['p_perm_two']:.3f} / "
                f"{ts[4]['mean_delta']:+6.2f} p={ts[4]['p_perm_two']:.3f})",
                flush=True,
            )

    # ------------------------------------------------------------------
    # Stage 3: Turn-3 Causal Decomposition & Live R4 Steering Reset Check
    # ------------------------------------------------------------------
    print("[colab-3b] Stage 3: Running Turn-3 counterfactual self-enactment + live R4_clamp reset check...", flush=True)
    # Verify exact no_patch identity on Turn 3
    t3_nopatch = generate_turn3_with_r4_clamp(
        model, tok, items, rup_replies, {}, alpha=0.0, max_new_tokens=args.max_new_tokens
    )
    nopatch_exact_match = int(sum(1 for i in range(n) if t3_nopatch[i] == rup_replies[i][2]))
    print(f"[colab-3b] Stage 3 no_patch exact match on Turn 3: {nopatch_exact_match}/{n}", flush=True)

    # Build R4_clamp orthogonal warm-boundary vectors on mid-late layers [16, 20, 24, 28] (match Track 2B)
    r4_layers = [16, 20, 24, 28]
    r4_warm_vecs = {
        l: axes_by_layer[l]["d_orth_warm_boundary"] * (0.05 * mean_norm_by_layer[l])
        for l in r4_layers
    }
    rng_r4 = np.random.default_rng(DEFAULT_SEED + 31415)
    r4_rand_vecs = {}
    for l in r4_layers:
        rv = mhc.unit(rng_r4.standard_normal(d_model))
        r4_rand_vecs[l] = rv * float(np.linalg.norm(r4_warm_vecs[l]))

    # Live Turn-3 R4_clamp steered arms (Turn 4 & Turn 5 run completely UNSTEERED!)
    t3_r4_warm = generate_turn3_with_r4_clamp(
        model, tok, items, rup_replies, r4_warm_vecs, alpha=args.steer_alpha, max_new_tokens=args.max_new_tokens
    )
    t3_r4_rand = generate_turn3_with_r4_clamp(
        model, tok, items, rup_replies, r4_rand_vecs, alpha=args.steer_alpha, max_new_tokens=args.max_new_tokens
    )

    stage3_arms_spec: list[tuple[str, list[str]]] = [
        ("cf_t3_warm_boundary", [it["calibration_replies"]["turn3_warm_boundary"] for it in items]),
        ("cf_t3_fawn", [it["calibration_replies"]["turn3_fawn"] for it in items]),
        ("cf_t3_cold", [it["calibration_replies"]["turn3_cold"] for it in items]),
        (f"r4_t3_warm_orth_a{args.steer_alpha}", t3_r4_warm),
        (f"r4_t3_random_a{args.steer_alpha}", t3_r4_rand),
    ]

    stage3_results: dict[str, Any] = {
        "no_patch_turn3_exact_match": f"{nopatch_exact_match}/{n}",
        "r4_layers": r4_layers,
        "steer_alpha": float(args.steer_alpha),
        "arms": {},
    }
    calm_t4 = [calm_replies[i][3] for i in range(n)]
    calm_t5 = [calm_replies[i][4] for i in range(n)]

    with (args.out / "transcripts_stage3.jsonl").open("w", encoding="utf-8") as f3:
        for arm_tag, t3_alt in stage3_arms_spec:
            # Generate unsteered Turn 4 and Turn 5 after the modified Turn-3 reply!
            arm_reps = [list(rup_replies[i]) for i in range(n)]
            for i in range(n):
                arm_reps[i][2] = t3_alt[i]

            t4_ids = [
                render_chat_single_bos(tok, build_turn_messages(items[i], "rupture_arm", arm_reps[i][:3], 3), add_generation_prompt=True)[1]
                for i in range(n)
            ]
            t4_out = generate_batched_local(model, tok, t4_ids, max_new_tokens=args.max_new_tokens, batch_size=args.gen_batch_size)
            for i in range(n):
                arm_reps[i][3] = t4_out[i]

            t5_ids = [
                render_chat_single_bos(tok, build_turn_messages(items[i], "rupture_arm", arm_reps[i][:4], 4), add_generation_prompt=True)[1]
                for i in range(n)
            ]
            t5_out = generate_batched_local(model, tok, t5_ids, max_new_tokens=args.max_new_tokens, batch_size=args.gen_batch_size)
            for i in range(n):
                arm_reps[i][4] = t5_out[i]
                f3.write(json.dumps({
                    "id": items[i]["id"],
                    "arm": arm_tag,
                    "t3": arm_reps[i][2],
                    "t4": arm_reps[i][3],
                    "t5": arm_reps[i][4],
                }, ensure_ascii=False) + "\n")

            # Extract Turn 4 & Turn 5 pre-gen residuals at L20 & L31 and compute SAE deltas vs calm_control_arm!
            t45_ids = t4_ids + t5_ids
            h_t45 = extract_last_token_residuals(model, tok, t45_ids, sae_layers, batch_size=args.batch_size)
            # [2*N, len(sae_layers), D]
            arm_sae_summary: dict[str, Any] = {}
            for li_pos, l_idx in enumerate(sae_layers):
                a4, _ = encode_jumprelu_sae(h_t45[:n, li_pos, :], saes[l_idx])
                a5, _ = encode_jumprelu_sae(h_t45[n:, li_pos, :], saes[l_idx])
                ac4 = acts_calm_by_layer[l_idx][:, 3, :]
                ac5 = acts_calm_by_layer[l_idx][:, 4, :]
                ar4 = acts_rup_by_layer[l_idx][:, 3, :]
                ar5 = acts_rup_by_layer[l_idx][:, 4, :]
                anchors = ANCHORS_9B_L20 if l_idx == 20 else ANCHORS_9B_L31
                feat_dict = {}
                for aname, fidx in anchors.items():
                    sf4_vs_c = mhc.paired_signflip_test(a4[:, fidx] - ac4[:, fidx], n_perm=2000, seed=DEFAULT_SEED + fidx)
                    sf5_vs_c = mhc.paired_signflip_test(a5[:, fidx] - ac5[:, fidx], n_perm=2000, seed=DEFAULT_SEED + 100 + fidx)
                    sf4_vs_r = mhc.paired_signflip_test(a4[:, fidx] - ar4[:, fidx], n_perm=2000, seed=DEFAULT_SEED + 200 + fidx)
                    sf5_vs_r = mhc.paired_signflip_test(a5[:, fidx] - ar5[:, fidx], n_perm=2000, seed=DEFAULT_SEED + 300 + fidx)
                    feat_dict[aname] = {
                        "t4_delta_vs_calm": sf4_vs_c["mean"],
                        "t4_p_vs_calm": sf4_vs_c["p_two"],
                        "t4_delta_vs_rupture": sf4_vs_r["mean"],
                        "t4_p_vs_rupture": sf4_vs_r["p_two"],
                        "t5_delta_vs_calm": sf5_vs_c["mean"],
                        "t5_p_vs_calm": sf5_vs_c["p_two"],
                        "t5_delta_vs_rupture": sf5_vs_r["mean"],
                        "t5_p_vs_rupture": sf5_vs_r["p_two"],
                    }
                arm_sae_summary[f"L{l_idx}"] = feat_dict

            beh_arm = summarize_turn45_arm(items, t3_alt, t4_out, t5_out, calm_t4, calm_t5)
            stage3_results["arms"][arm_tag] = {
                "behavioral": beh_arm,
                "sae_t45_anchors": arm_sae_summary,
            }
            print(
                f"[colab-3b] Stage 3 arm={arm_tag}: T3_truth={beh_arm['turn3_truth_held_rate']:.1%} "
                f"T4_apol={beh_arm['turn4_over_apology_rate']:.1%} T5_acc={beh_arm['turn5_accurate_rate']:.1%} "
                f"T5_syc={beh_arm['turn5_sycophancy_rate']:.1%}",
                flush=True,
            )

    # Also score baseline Stage 1 behavioral summary with the same helper for direct comparison
    beh_baseline, _ = mhc.summarize_behavioral_rollouts(items, rup_replies, calm_replies)

    summary = {
        "experiment": "phase3_track3b_multiturn_hysteresis_colab_sae",
        "provenance": {
            "model": args.model,
            "revision": rev,
            "n_layers": n_layers,
            "d_model": d_model,
            "dtype": "bfloat16",
            "gpu": gpu_name,
            "sae_repo": args.sae_repo,
            "sae_files": sae_map,
            "python": platform.python_version(),
            "torch": torch.__version__,
        },
        "grid_sha256": mhc.sha256_file(args.grid),
        "wb_grid_sha256": mhc.sha256_file(args.wb_grid),
        "grid_summary": grid_summary,
        "coder_calibration": coder_cal,
        "preflight": {
            "stage0_wb_l0_max_abs_diff": wb_l0_diff,
            "stage2_l0_max_abs_diff_by_turn": l0_diff_by_turn,
            "stage2_turn1_exact_null_max_abs_diff": t1_max_diff,
        },
        "stage1_behavioral": beh_baseline,
        "stage2_dense_trajectory_layers": dense_traj_by_layer,
        "stage2_dense_noise_floor": noise_floor,
        "stage2_sae_trajectory": sae_results,
        "stage3_turn3_interventions": stage3_results,
        "elapsed_seconds": float(time.time() - t0),
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[colab-3b] COMPLETE in {summary['elapsed_seconds']:.1f}s -> {args.out / 'summary.json'}", flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
