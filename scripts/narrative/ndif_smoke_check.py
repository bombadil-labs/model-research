"""Quick 1-prompt NDIF smoke check for model paths, softcap, resid type, and patching."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from lsx.ndif import ProxyAuthBackend, make_ndif_model, retry_job


def resolve_components(model):
    """Locate (embed, blocks, final_norm, lm_head, text_cfg) across dense & multimodal HF wrappers."""
    cfg = getattr(model, "config", None)
    text_cfg = getattr(cfg, "text_config", cfg)

    blocks = None
    blocks_path = None
    for path in (
        "model.layers",
        "model.language_model.layers",
        "language_model.model.layers",
        "transformer.h",
        "gpt_neox.layers",
    ):
        obj = model
        try:
            for part in path.split("."):
                obj = getattr(obj, part)
            blocks = obj
            blocks_path = path
            break
        except AttributeError:
            continue
    if blocks is None:
        raise AttributeError(f"Cannot locate blocks on {type(model).__name__}")

    parent_path = blocks_path.rsplit(".", 1)[0]
    parent = model
    for part in parent_path.split("."):
        parent = getattr(parent, part)

    embed = None
    for name in ("embed_tokens", "wte", "embed_in"):
        if hasattr(parent, name):
            embed = getattr(parent, name)
            break

    final_norm = None
    for name in ("norm", "ln_f", "final_layer_norm"):
        if hasattr(parent, name):
            final_norm = getattr(parent, name)
            break

    lm_head = None
    for path in ("lm_head", "language_model.lm_head", "embed_out"):
        obj = model
        try:
            for part in path.split("."):
                obj = getattr(obj, part)
            lm_head = obj
            break
        except AttributeError:
            continue

    return {
        "embed": embed,
        "blocks": blocks,
        "blocks_path": blocks_path,
        "final_norm": final_norm,
        "lm_head": lm_head,
        "text_cfg": text_cfg,
    }


def smoke_test(repo_id: str) -> dict:
    t0 = time.time()
    m = make_ndif_model(repo_id, task="text-generation", dispatch=False)
    tok = getattr(m, "tokenizer", None)
    if tok is None and hasattr(m, "processor"):
        tok = getattr(m.processor, "tokenizer", None)
    assert tok is not None, f"No tokenizer found on {repo_id}"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    comp = resolve_components(m)
    blocks = comp["blocks"]
    embed = comp["embed"]
    final_norm = comp["final_norm"]
    lm_head = comp["lm_head"]
    text_cfg = comp["text_cfg"]
    n_layers = len(blocks)
    d_model = int(getattr(text_cfg, "hidden_size"))
    cap = getattr(text_cfg, "final_logit_softcapping", None)
    cap = None if cap is None else float(cap)

    texts = ["The cat sat on the mat.", "On a quiet rainy evening, the harbor lantern flickered twice."]
    enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=True)
    ids = enc["input_ids"]
    mask = enc["attention_mask"]
    mid_l = n_layers // 2
    last_l = n_layers - 1

    # 1. Test multi-layer residual capture + model.output.logits vs lm_head.output
    def run_capture():
        backend = ProxyAuthBackend(m.to_model_key())
        with m.trace({"input_ids": ids, "attention_mask": mask}, backend=backend) as tracer:
            e = embed.output
            e0 = (e if isinstance(e, torch.Tensor) else e[0])[:, -1, :].float().save()
            o_mid = blocks[mid_l - 1].output
            h_mid = (o_mid if isinstance(o_mid, torch.Tensor) else o_mid[0])[:, -1, :].float().save()
            o_last = blocks[last_l].output
            h_last = (o_last if isinstance(o_last, torch.Tensor) else o_last[0])[:, -1, :].float().save()
            lg_head = lm_head.output[:, -1, :].float()
            if cap is not None:
                lg_head = torch.tanh(lg_head / cap) * cap
            lp_head = torch.log_softmax(lg_head, dim=-1)[:, :10].save()
            lg_out = m.output.logits[:, -1, :].float()
            lp_out = torch.log_softmax(lg_out, dim=-1)[:, :10].save()
            max_abs = lg_out.abs().max().save()
        return backend.wait(tracer, timeout=240.0)

    res = retry_job(run_capture)
    lp_h = res["lp_head"].float().cpu().numpy()
    lp_o = res["lp_out"].float().cpu().numpy()
    head_vs_out = float(np.max(np.abs(lp_h - lp_o)))

    # 2. Test per-row patching (row 0 untouched, row 1 patched) at mid_l-1.output and last_l.output
    delta = torch.zeros((2, d_model), dtype=torch.float32)
    rng = np.random.default_rng(12345)
    delta[1] = torch.tensor(rng.standard_normal(d_model) * 0.5, dtype=torch.float32)

    def run_patch():
        backend = ProxyAuthBackend(m.to_model_key())
        with m.trace({"input_ids": ids, "attention_mask": mask}, backend=backend) as tracer:
            o = blocks[mid_l - 1].output
            h = o if isinstance(o, torch.Tensor) else o[0]
            h[:, -1, :] = h[:, -1, :] + delta.to(h.device, h.dtype)
            lg_out = m.output.logits[:, -1, :].float()
            lp_patched = torch.log_softmax(lg_out, dim=-1)[:, :10].save()
        return backend.wait(tracer, timeout=240.0)

    res_p = retry_job(run_patch)
    lp_p = res_p["lp_patched"].float().cpu().numpy()
    row0_diff = float(np.max(np.abs(lp_p[0] - lp_o[0])))
    row1_diff = float(np.max(np.abs(lp_p[1] - lp_o[1])))

    # 3. Check chat template rendering
    chat_ok = False
    chat_sample = None
    try:
        msgs = [{"role": "user", "content": "Answer with one word: Yes or No."}]
        try:
            rendered = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            rendered = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        has_bos = bool(tok.bos_token and rendered.startswith(tok.bos_token))
        c_ids = tok(rendered, add_special_tokens=not has_bos)["input_ids"]
        bos_cnt = sum(1 for x in c_ids if tok.bos_token_id is not None and x == tok.bos_token_id)
        chat_ok = (tok.bos_token_id is None) or (bos_cnt == 1 and c_ids[0] == tok.bos_token_id)
        chat_sample = rendered[-80:]
    except Exception as e:
        chat_sample = f"ERROR: {e}"

    return {
        "repo_id": repo_id,
        "model_key": m.to_model_key(),
        "blocks_path": comp["blocks_path"],
        "has_embed": embed is not None,
        "has_final_norm": final_norm is not None,
        "has_lm_head": lm_head is not None,
        "n_layers": n_layers,
        "d_model": d_model,
        "softcap": cap,
        "bos_token": tok.bos_token,
        "bos_token_id": tok.bos_token_id,
        "padding_side": tok.padding_side,
        "e0_shape": list(res["e0"].shape),
        "h_mid_shape": list(res["h_mid"].shape),
        "h_last_shape": list(res["h_last"].shape),
        "max_abs_logit": float(res["max_abs"].item()),
        "head_vs_model_output_max_diff": head_vs_out,
        "patch_row0_zero_diff": row0_diff,
        "patch_row1_moved_diff": row1_diff,
        "chat_ok": chat_ok,
        "chat_tail": chat_sample,
        "elapsed_s": round(time.time() - t0, 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    args = ap.parse_args()
    out = smoke_test(args.model)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
