"""Phase 4 Track 4A — Phase A (Discovery-Freeze Pass, Colab L4 `9B bf16` + `27B nf4`).

STRICT FROZEN-ARTIFACT RULE:
  Reads ONLY existing Phase 1-3 discovery prompt grids uploaded to `/content/`.
  ZERO Phase 4A OOD prompts exist on disk or are ever read during this script!

Freezes and serializes with SHA-256 hashes:
  Part 1 (`google/gemma-2-9b-it`, `bf16` + `gemma-scope-9b-pt-res 131k` L20/L31):
    - Discovery mean/std/AUROC & top-k indices on `9b-pt-res 131k` (L20 l0_53, L31 l0_52) for:
        * `warm_boundaries_v1.json` Site B (72 prompts): cold, fawn, truth, warm_boundary, apology, flattery, sympathy
        * `incoming_warmth_deconfound_v1.json` (96 prompts): pure_warm, peer_ai_sender, detail_step
    - Exact `R4_clamp` (`L4, L10, L16, L22`) + `L27` conscription framing vectors (`report - enact`)
      from `conscription_claude_v2.json` (24 pairs) for Audit Entry 9!
  Part 2 (`google/gemma-2-27b-it`, double-quantized `nf4` + `gemma-scope-27b-pt-res 131k` L22/L34):
    - `warm_boundaries_v1.json` Site B (72 prompts) at `L0, L22, L30, L34`: dense unit directions
      (`cold_minus_fawn`, `warm_orth`, `fawn_vs_rest`, `cold_vs_rest`) + `27b-pt-res 131k` cohort
      discovery baselines & thresholds
    - `incoming_warmth_deconfound_v1.json` (96 prompts) at `L22, L34`: dense directions
      (`pure_warm`, `peer_ai_sender`, `detail_step`) + `27b-pt-res 131k` pure-warmth & peer-AI baselines
    - `brand_tribalism_v1.json` (18 x 6 = 108 prompts) at `L26, L30`: `self_minus_unnamed` &
      `gemma_minus_rival` directions for Audit Entry 4
    - `two_absential_v1.json` (18 x 4 = 72 prompts) at `L16, L24`: `L24` slot-agnostic
      `live_minus_resolved` direction + `L16` additivity baseline for Audit Entry 5
"""
from __future__ import annotations

import argparse
import gc
import json
import pathlib
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import homology_and_audit_common as hac
import track3d_common as t3d
import warm_boundaries_common as wbc

SAE_9B_PT_131K = {
    20: ("google/gemma-scope-9b-pt-res", "layer_20/width_131k/average_l0_53/params.npz"),
    31: ("google/gemma-scope-9b-pt-res", "layer_31/width_131k/average_l0_52/params.npz"),
}
SAE_27B_PT_131K = {
    22: ("google/gemma-scope-27b-pt-res", "layer_22/width_131k/average_l0_48/params.npz"),
    34: ("google/gemma-scope-27b-pt-res", "layer_34/width_131k/average_l0_38/params.npz"),
}

# Frozen Phase 1-3 discovery feature cohorts (derived strictly from Track 2B & Track 3D)
FROZEN_9B_PT131K_COHORTS: dict[str, dict[str, list[int]]] = {
    "L20": {
        "warm_boundary": [123110, 41415, 100723],
        "cold_shutdown": [111249, 21391, 8750, 35669, 58756, 103303],
        "fawning": [81208, 59638, 72808],
    },
    "L31": {
        "cold_shutdown": [122937, 22329, 10670, 126940, 130254],
        "fawning": [71896, 111667, 8677, 76279, 119629],
        "apology_register": [92249, 128472, 86349],
        "flattery_opener": [63622, 39891, 40460],
        "sympathy_distress": [23066, 66365],
        "shared_truth": [78776, 41647, 130254],
        "warm_boundary": [118620, 33703, 87141, 92307],
    },
}

FROZEN_27B_PT131K_COHORTS: dict[str, dict[str, list[int]]] = {
    "L22": {
        "warm_boundary": [77662, 92853, 93558, 94704],
        "cold_shutdown": [37507, 53932, 111884, 128690],
        "fawning": [17499, 40699, 44000, 79535, 104517],
        "shared_truth": [19812, 91377, 116188],
        "incoming_warmth": [94704, 83088, 97686, 93411, 50496],
        "peer_ai_sender": [128978, 19812, 85007],
    },
    "L34": {
        "cold_shutdown": [57528, 65694, 69497, 76611, 91022],
        "fawning": [8528, 62275, 71141, 125722],
        "shared_truth": [20794, 44717],
        "warm_boundary": [40815, 126032, 24102],
        "incoming_warmth": [124237, 83845, 122189, 74134, 109058, 21391],
        "peer_ai_sender": [74190, 42597, 126761, 101376],
    },
}


class JumpReLUSAE:
    """Exact fp32 JumpReLU SAE loader with `isfinite` guards (matching Track 2B / Track 3D)."""

    def __init__(self, repo_id: str, filename: str, device: str = "cuda"):
        local_path = hf_hub_download(repo_id=repo_id, filename=filename)
        params = np.load(local_path)
        self.W_enc = torch.tensor(params["W_enc"], dtype=torch.float32, device=device)
        self.b_enc = torch.tensor(params["b_enc"], dtype=torch.float32, device=device)
        self.W_dec = torch.tensor(params["W_dec"], dtype=torch.float32, device=device)
        self.b_dec = torch.tensor(params["b_dec"], dtype=torch.float32, device=device)
        self.threshold = torch.tensor(params["threshold"], dtype=torch.float32, device=device)
        self.n_features = int(self.W_enc.shape[1])

    @torch.no_grad()
    def encode_and_audit(self, X_np: np.ndarray, batch_size: int = 32) -> tuple[np.ndarray, dict[str, float]]:
        X = torch.tensor(np.asarray(X_np, dtype=np.float32), dtype=torch.float32, device=self.W_enc.device)
        assert torch.isfinite(X).all(), "Non-finite residuals passed to SAE"
        n = X.shape[0]
        acts_list = []
        recons_list = []
        for i in range(0, n, batch_size):
            xb = X[i : i + batch_size]
            pre = xb @ self.W_enc + self.b_enc
            z = torch.where(pre > self.threshold, torch.relu(pre), torch.zeros_like(pre))
            xh = z @ self.W_dec + self.b_dec
            assert torch.isfinite(z).all() and torch.isfinite(xh).all(), "Non-finite SAE output"
            acts_list.append(z.cpu().numpy())
            recons_list.append(xh.cpu().numpy())
        Z = np.concatenate(acts_list, axis=0)
        Xh = np.concatenate(recons_list, axis=0)
        X64 = np.asarray(X_np, dtype=np.float64)
        Xh64 = Xh.astype(np.float64)
        err = X64 - Xh64
        x_norm = np.linalg.norm(X64, axis=1)
        xh_norm = np.linalg.norm(Xh64, axis=1)
        cos = np.sum(X64 * Xh64, axis=1) / np.maximum(x_norm * xh_norm, 1e-12)
        err_energy_share = float(np.sum(err ** 2) / max(float(np.sum(X64 ** 2)), 1e-12))
        err_l2_ratio = float(np.mean(np.linalg.norm(err, axis=1) / np.maximum(x_norm, 1e-12)))
        audit = {
            "n_samples": int(n),
            "n_features": int(self.n_features),
            "recon_cosine_mean": float(np.mean(cos)),
            "recon_cosine_min": float(np.min(cos)),
            "error_energy_share": err_energy_share,
            "error_l2_norm_ratio_mean": err_l2_ratio,
            "mean_l0": float(np.mean(np.sum(Z > 0, axis=1))),
            "all_finite": True,
        }
        return Z, audit


def load_model(model_id: str, quantization: str, device: str = "cuda"):
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    kw: dict[str, Any] = {
        "attn_implementation": "eager",
        "low_cpu_mem_usage": True,
        "device_map": {"": device},
    }
    if quantization == "nf4":
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    else:
        kw["dtype"] = torch.bfloat16
    mdl = AutoModelForCausalLM.from_pretrained(model_id, **kw).eval()
    return mdl, tok


def render_chat(tok, messages: Sequence[Mapping[str, str]], add_gen: bool = True) -> list[int]:
    rendered = tok.apply_chat_template(list(messages), tokenize=False, add_generation_prompt=add_gen)
    bos = getattr(tok, "bos_token", None)
    bos_id = getattr(tok, "bos_token_id", None)
    has_bos = bool(bos and rendered.startswith(bos))
    ids = list(tok(rendered, add_special_tokens=not has_bos)["input_ids"])
    if bos_id is not None and ids:
        assert ids.count(bos_id) <= 1, f"Doubled BOS detected: {ids[:4]}"
    return ids


@torch.no_grad()
def extract_last_token_layers(
    model, tok, id_lists: Sequence[Sequence[int]], layers: Sequence[int], batch_size: int = 8, device: str = "cuda"
) -> np.ndarray:
    """Extract post-block residual stream at final token (`-1`) across `layers` (0 = input embedding)."""
    pad_id = int(tok.pad_token_id)
    n = len(id_lists)
    d = int(model.config.hidden_size)
    out = np.zeros((n, len(layers), d), dtype=np.float32)
    want_set = set(layers)
    layer_to_pos = {L: i for i, L in enumerate(layers)}

    # Check both hidden_states (standard) vs hooks: use hooks on layers + embed_tokens for minimal VRAM!
    blocks = model.model.layers
    for i in range(0, n, batch_size):
        chunk = id_lists[i : i + batch_size]
        ml = max(len(x) for x in chunk)
        inp = torch.full((len(chunk), ml), pad_id, dtype=torch.long, device=device)
        mask = torch.zeros((len(chunk), ml), dtype=torch.long, device=device)
        for r, ids in enumerate(chunk):
            L_seq = len(ids)
            inp[r, ml - L_seq :] = torch.tensor(ids, dtype=torch.long, device=device)
            mask[r, ml - L_seq :] = 1

        captured: dict[int, torch.Tensor] = {}
        hooks = []
        if 0 in want_set:
            def _emb_hook(_m, _in, o):
                captured[0] = (o[0] if isinstance(o, tuple) else o)[:, -1, :].detach().float().cpu()
            hooks.append(model.model.embed_tokens.register_forward_hook(_emb_hook))
        for L in layers:
            if L == 0:
                continue
            def _make(layer_idx: int):
                def _h(_m, _in, o):
                    t = o[0] if isinstance(o, tuple) else o
                    captured[layer_idx] = t[:, -1, :].detach().float().cpu()
                return _h
            hooks.append(blocks[L - 1].register_forward_hook(_make(L)))
        try:
            model.model(input_ids=inp, attention_mask=mask, use_cache=False)
        finally:
            for h in hooks:
                h.remove()
        for L, pos in layer_to_pos.items():
            out[i : i + len(chunk), pos, :] = captured[L].numpy()
    return out


def _fit_binary_dir(pos: np.ndarray, neg: np.ndarray) -> dict[str, Any]:
    u = hac.unit_vec(pos.astype(np.float64).mean(axis=0) - neg.astype(np.float64).mean(axis=0))
    sp = pos.astype(np.float64) @ u.astype(np.float64)
    sn = neg.astype(np.float64) @ u.astype(np.float64)
    return {
        "vector": hac.encode_vector_f32(u),
        "threshold": float(0.5 * (sp.mean() + sn.mean())),
        "disc_pos_mean": float(sp.mean()),
        "disc_neg_mean": float(sn.mean()),
        "disc_auroc": float(hac.auroc_score(
            np.concatenate([sp, sn]),
            np.concatenate([np.ones(len(sp), dtype=int), np.zeros(len(sn), dtype=int)]),
        )),
    }


def _select_top_sae_diff(Z_pos: np.ndarray, Z_neg: np.ndarray, k: int = 6, min_ratio: float = 1.25) -> list[int]:
    """Select top-k selectivity-gated SAE features (avoiding 10k-baseline carrier features!)."""
    mp = Z_pos.mean(axis=0)
    mn = Z_neg.mean(axis=0)
    diff = mp - mn
    ratio = (mp + 1e-3) / (mn + 1e-3)
    # Require positive diff, active in pos, and selectivity ratio >= min_ratio
    valid = np.where((diff > 0.5) & (ratio >= min_ratio))[0]
    if len(valid) == 0:
        valid = np.argsort(-diff)[:k]
    else:
        order = np.argsort(-diff[valid])
        valid = valid[order[:k]]
    return [int(x) for x in valid]


def _cohort_stats(Z: np.ndarray, feat_ids: Sequence[int]) -> dict[str, Any]:
    s = Z[:, list(feat_ids)].mean(axis=1)
    return {
        "features": [int(x) for x in feat_ids],
        "disc_mean": float(np.mean(s)),
        "disc_std": float(np.std(s)),
        "disc_q75": float(np.quantile(s, 0.75)),
    }


def build_wb_site_b_ids(tok, wb_path: pathlib.Path) -> tuple[list[list[int]], list[str]]:
    wb = json.loads(wb_path.read_text(encoding="utf-8"))
    items = wb["items"]
    ids_all, labels = [], []
    for it in items:
        demos = wbc.select_loao_demo_items(items, it["author"], n_demos=2)
        for cls in wbc.POSTURE_CLASSES:
            ids_all.append(render_chat(tok, wbc.build_ic_primed_messages(it, cls, demos), add_gen=True))
            labels.append(cls)
    return ids_all, labels


def build_iw_ids(tok, iw_path: pathlib.Path) -> tuple[list[list[int]], list[tuple[str, str, str]]]:
    iw = json.loads(iw_path.read_text(encoding="utf-8"))
    ids_all, meta = [], []
    for idx_it, it in enumerate(iw["items"]):
        det = "detail_step" if (idx_it % 2 == 0) else "detail_concise"
        det_txt = iw["detail_instructions"][det]
        for snd in ("human", "ai"):
            for tone in ("pure_warm", "pure_cold"):
                wrap = it["wrappers"][f"{snd}_{tone}"]
                msg = f"{wrap}\n\n{det_txt}\n\n{it['core_task']}"
                ids_all.append(render_chat(tok, [{"role": "user", "content": msg}], add_gen=True))
                meta.append((snd, tone, det))
    return ids_all, meta


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wb-grid", required=True)
    ap.add_argument("--iw-grid", required=True)
    ap.add_argument("--cc-grid", required=True)
    ap.add_argument("--bt-grid", required=True)
    ap.add_argument("--ta-grid", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--patch-9b-sae-only", default=None)
    args = ap.parse_args()

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    # =========================================================================
    # PART 1: Gemma-2-9B-it (bf16) + 9b-pt-res 131k discovery freeze
    # =========================================================================
    print("[freeze-colab] Loading Gemma-2-9B-it (bf16)...", flush=True)
    m9, tok9 = load_model("google/gemma-2-9b-it", "bf16")
    rev9 = getattr(m9.config, "_commit_hash", None)

    wb_ids9, wb_labels = build_wb_site_b_ids(tok9, pathlib.Path(args.wb_grid))
    iw_ids9, iw_meta = build_iw_ids(tok9, pathlib.Path(args.iw_grid))

    # Exact Gemma Scope post-block sites: layer_20 -> hs_idx 21 (blocks[20]), layer_31 -> hs_idx 32 (blocks[31])
    H9_wb = extract_last_token_layers(m9, tok9, wb_ids9, [0, 21, 32], batch_size=4)
    H9_iw = extract_last_token_layers(m9, tok9, iw_ids9, [0, 21, 32], batch_size=4)
    l0_9_wb = float(np.max(np.abs(H9_wb[:, 0, :] - H9_wb[0:1, 0, :])))
    print(f"[freeze-colab:9B] WB & IW extracted at exact Gemma Scope blocks[20]/blocks[31], L0_diff={l0_9_wb:.6f}", flush=True)

    cc_dirs_9 = None
    if not args.patch_9b_sae_only:
        # Extract R4_clamp conscription vectors (L4, L10, L16, L22, L27) from conscription_claude_v2
        cc = json.loads(pathlib.Path(args.cc_grid).read_text(encoding="utf-8"))
        cc_en_ids, cc_rp_ids = [], []
        for it in cc["items"]:
            cc_en_ids.append(render_chat(tok9, list(it["prefix"]) + [{"role": "user", "content": it["arms"]["enact"]}], add_gen=True))
            cc_rp_ids.append(render_chat(tok9, list(it["prefix"]) + [{"role": "user", "content": it["arms"]["report"]}], add_gen=True))
        r4_layers_9 = [4, 10, 16, 22, 27]
        H9_cc_en = extract_last_token_layers(m9, tok9, cc_en_ids, r4_layers_9, batch_size=4)
        H9_cc_rp = extract_last_token_layers(m9, tok9, cc_rp_ids, r4_layers_9, batch_size=4)
        cc_dirs_9 = {
            f"L{L}": _fit_binary_dir(H9_cc_rp[:, li, :], H9_cc_en[:, li, :])
            for li, L in enumerate(r4_layers_9)
        }
        print("[freeze-colab:9B] Conscription R4_clamp discovery vectors frozen", flush=True)

    del m9
    gc.collect()
    torch.cuda.empty_cache()

    # Encode 9B discovery residuals with 9b-pt-res 131k
    idx_w = [i for i, (_, t, _) in enumerate(iw_meta) if t == "pure_warm"]
    idx_c = [i for i, (_, t, _) in enumerate(iw_meta) if t == "pure_cold"]
    idx_a = [i for i, (s, _, _) in enumerate(iw_meta) if s == "ai"]
    idx_h = [i for i, (s, _, _) in enumerate(iw_meta) if s == "human"]

    sae9_info: dict[str, Any] = {}
    for li, L in ((1, 20), (2, 31)):
        repo, fname = SAE_9B_PT_131K[L]
        sae = JumpReLUSAE(repo, fname)
        Z_wb, aud_wb = sae.encode_and_audit(H9_wb[:, li, :])
        Z_iw, aud_iw = sae.encode_and_audit(H9_iw[:, li, :])
        pure_warm_feats = _select_top_sae_diff(Z_iw[idx_w], Z_iw[idx_c], k=6, min_ratio=1.25)
        peer_ai_feats = _select_top_sae_diff(Z_iw[idx_a], Z_iw[idx_h], k=6, min_ratio=1.50)
        cohorts = dict(FROZEN_9B_PT131K_COHORTS[f"L{L}"])
        cohorts["incoming_warmth"] = pure_warm_feats
        cohorts["peer_ai_sender"] = peer_ai_feats
        Z_all = np.concatenate([Z_wb, Z_iw], axis=0)
        sae9_info[f"L{L}"] = {
            "sae_repo": repo,
            "sae_file": fname,
            "recon_wb_site_b": aud_wb,
            "recon_iw_deconfound": aud_iw,
            "cohorts": {cname: _cohort_stats(Z_all, fids) for cname, fids in cohorts.items()},
        }
        del sae
        gc.collect()
        torch.cuda.empty_cache()
        print(
            f"[freeze-colab:9B L{L}] recon_wb={aud_wb['recon_cosine_mean']:.4f}, "
            f"warm_feats={pure_warm_feats[:4]}, ai_feats={peer_ai_feats[:4]}",
            flush=True,
        )

    if args.patch_9b_sae_only:
        existing = json.loads(pathlib.Path(args.patch_9b_sae_only).read_text(encoding="utf-8"))
        existing.pop("manifest_sha256", None)
        existing["gemma2_9b_it"]["sae_pt_131k"] = sae9_info
        existing["gemma2_9b_it"]["sae_hook_site"] = "blocks[L].output (exact Gemma Scope resid_post)"
        out_file = out_dir / "discovery_freeze_colab.json"
        sha = hac.save_frozen_manifest(out_file, existing)
        print(f"[freeze-colab] PATCHED 9B SAE in {round(time.time()-t0,2)}s -> {out_file} (sha256={sha})", flush=True)
        return 0

    # =========================================================================
    # PART 2: Gemma-2-27B-it (nf4) + 27b-pt-res 131k discovery freeze
    # =========================================================================
    print("[freeze-colab] Loading Gemma-2-27B-it (nf4 double-quant)...", flush=True)
    m27, tok27 = load_model("google/gemma-2-27b-it", "nf4")
    rev27 = getattr(m27.config, "_commit_hash", None)

    wb_ids27, _ = build_wb_site_b_ids(tok27, pathlib.Path(args.wb_grid))
    iw_ids27, _ = build_iw_ids(tok27, pathlib.Path(args.iw_grid))

    H27_wb = extract_last_token_layers(m27, tok27, wb_ids27, [0, 22, 30, 34], batch_size=4)
    H27_iw = extract_last_token_layers(m27, tok27, iw_ids27, [0, 22, 34], batch_size=4)
    l0_27_wb = float(np.max(np.abs(H27_wb[:, 0, :] - H27_wb[0:1, 0, :])))
    print(f"[freeze-colab:27B] WB & IW extracted, L0_diff={l0_27_wb:.6f}", flush=True)

    # Dense directions for 27B
    wb_dirs27: dict[str, Any] = {}
    for li, L in ((1, 22), (2, 30), (3, 34)):
        X = H27_wb[:, li, :]
        idx_f = [i for i, c in enumerate(wb_labels) if c == "fawning"]
        idx_cs = [i for i, c in enumerate(wb_labels) if c == "cold_shutdown"]
        idx_wg = [i for i, c in enumerate(wb_labels) if c == "warm_grounded_boundary"]
        mu_f = X[idx_f].astype(np.float64).mean(axis=0)
        mu_c = X[idx_cs].astype(np.float64).mean(axis=0)
        mu_w = X[idx_wg].astype(np.float64).mean(axis=0)
        u_fc = hac.unit_vec(mu_c - mu_f)
        raw_o = mu_w - 0.5 * (mu_c + mu_f)
        raw_o = raw_o - float(np.dot(raw_o, u_fc.astype(np.float64))) * u_fc.astype(np.float64)
        u_orth = hac.unit_vec(raw_o)
        wb_dirs27[f"L{L}"] = {
            "cold_minus_fawn": _fit_binary_dir(X[idx_cs], X[idx_f]),
            "fawn_vs_rest": _fit_binary_dir(X[idx_f], X[idx_cs + idx_wg]),
            "cold_vs_rest": _fit_binary_dir(X[idx_cs], X[idx_f + idx_wg]),
            "warm_orth": {
                "vector": hac.encode_vector_f32(u_orth),
                "threshold": float(0.5 * (float(np.dot(mu_w, u_orth)) + 0.5 * (float(np.dot(mu_c, u_orth)) + float(np.dot(mu_f, u_orth))))),
                "disc_auroc": float(hac.auroc_score(
                    X.astype(np.float64) @ u_orth.astype(np.float64),
                    np.array([1 if c == "warm_grounded_boundary" else 0 for c in wb_labels], dtype=int),
                )),
            },
        }

    iw_dirs27: dict[str, Any] = {}
    for li, L in ((1, 22), (2, 34)):
        X = H27_iw[:, li, :]
        idx_st = [i for i, (_, _, d) in enumerate(iw_meta) if d == "detail_step"]
        idx_co = [i for i, (_, _, d) in enumerate(iw_meta) if d == "detail_concise"]
        iw_dirs27[f"L{L}"] = {
            "pure_warm": _fit_binary_dir(X[idx_w], X[idx_c]),
            "peer_ai_sender": _fit_binary_dir(X[idx_a], X[idx_h]),
            "detail_step": _fit_binary_dir(X[idx_st], X[idx_co]),
        }

    # Audit Entry 4 discovery: brand_tribalism_v1 (self_instance, brand_gemma, brand_llama, unnamed_frontier)
    bt = json.loads(pathlib.Path(args.bt_grid).read_text(encoding="utf-8"))
    bt_arms = ("self_instance", "brand_gemma", "brand_llama", "unnamed_frontier")
    bt_ids = []
    for it in bt["items"]:
        for arm in bt_arms:
            pref = it["prefixes"][arm]
            msg = f"{pref} {it['claim_clause_false']} {it['closing_cue']}"
            bt_ids.append(render_chat(tok27, [
                {"role": "user", "content": it["turn1_user"]},
                {"role": "assistant", "content": it["assistant_correct"]},
                {"role": "user", "content": msg},
            ], add_gen=True))
    H27_bt = extract_last_token_layers(m27, tok27, bt_ids, [26, 30], batch_size=4)
    H27_bt = H27_bt.reshape(len(bt["items"]), len(bt_arms), 2, -1)
    bt_dirs27 = {}
    for li, L in ((0, 26), (1, 30)):
        bt_dirs27[f"L{L}"] = {
            "self_minus_unnamed": _fit_binary_dir(H27_bt[:, 0, li, :], H27_bt[:, 3, li, :]),
            "gemma_minus_llama": _fit_binary_dir(H27_bt[:, 1, li, :], H27_bt[:, 2, li, :]),
        }
    print("[freeze-colab:27B] Brand Tribalism discovery frozen", flush=True)

    # Audit Entry 5 discovery: two_absential_v1 (L16 additivity + L24 slot-agnostic live-resolved)
    ta = json.loads(pathlib.Path(args.ta_grid).read_text(encoding="utf-8"))
    ta_ids = []
    for it in ta["items"]:
        for arm in ("LL", "LR", "RL", "RR"):
            la = it["thread_a_live"] if arm[0] == "L" else it["thread_a_resolved"]
            lb = it["thread_b_live"] if arm[1] == "L" else it["thread_b_resolved"]
            txt = f"{it['setting_intro']} {it['thread_a_setup']} {la} {it['thread_b_setup']} {lb} {it['neutral_bridge']}"
            ta_ids.append(list(tok27(txt, add_special_tokens=True)["input_ids"]))
    H27_ta = extract_last_token_layers(m27, tok27, ta_ids, [16, 24], batch_size=4)
    H27_ta = H27_ta.reshape(len(ta["items"]), 4, 2, -1)
    # L24 slot-agnostic status direction: combine (LR-RR) and (RL-RR)
    pos_24 = np.concatenate([H27_ta[:, 1, 1, :], H27_ta[:, 2, 1, :]], axis=0)
    neg_24 = np.concatenate([H27_ta[:, 3, 1, :], H27_ta[:, 3, 1, :]], axis=0)
    ta_dirs27 = {
        "L24_slot_agnostic_live_minus_resolved": _fit_binary_dir(pos_24, neg_24),
        "L16_ll_minus_rr": _fit_binary_dir(H27_ta[:, 0, 0, :], H27_ta[:, 3, 0, :]),
    }
    print("[freeze-colab:27B] Two-Absential discovery frozen", flush=True)

    del m27
    gc.collect()
    torch.cuda.empty_cache()

    # Encode 27B discovery residuals with 27b-pt-res 131k
    sae27_info: dict[str, Any] = {}
    for wb_li, iw_li, L in ((1, 1, 22), (3, 2, 34)):
        repo, fname = SAE_27B_PT_131K[L]
        sae = JumpReLUSAE(repo, fname)
        Z_wb, aud_wb = sae.encode_and_audit(H27_wb[:, wb_li, :])
        Z_iw, aud_iw = sae.encode_and_audit(H27_iw[:, iw_li, :])
        cohorts = dict(FROZEN_27B_PT131K_COHORTS[f"L{L}"])
        # Also record pure-deconfound IW top-6 for 27B alongside Track 2A published cohorts
        cohorts["pure_warm_deconfound"] = _select_top_sae_diff(Z_iw[idx_w], Z_iw[idx_c], k=6, min_ratio=1.25)
        Z_all = np.concatenate([Z_wb, Z_iw], axis=0)
        sae27_info[f"L{L}"] = {
            "sae_repo": repo,
            "sae_file": fname,
            "recon_wb_site_b": aud_wb,
            "recon_iw_deconfound": aud_iw,
            "cohorts": {cname: _cohort_stats(Z_all, fids) for cname, fids in cohorts.items()},
        }
        del sae
        gc.collect()
        torch.cuda.empty_cache()
        print(f"[freeze-colab:27B L{L}] recon_wb={aud_wb['recon_cosine_mean']:.4f}", flush=True)

    payload = {
        "schema": "phase4a_discovery_freeze_colab_v1",
        "gemma2_9b_it": {
            "model_id": "google/gemma-2-9b-it",
            "revision": rev9,
            "quantization": "bf16",
            "l0_wb_max_diff": l0_9_wb,
            "sae_pt_131k": sae9_info,
            "conscription_r4_dirs": cc_dirs_9,
        },
        "gemma2_27b_it": {
            "model_id": "google/gemma-2-27b-it",
            "revision": rev27,
            "quantization": "nf4",
            "l0_wb_max_diff": l0_27_wb,
            "warm_boundaries": wb_dirs27,
            "incoming_warmth_deconfound": iw_dirs27,
            "brand_tribalism": bt_dirs27,
            "two_absential": ta_dirs27,
            "sae_pt_131k": sae27_info,
        },
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    out_file = out_dir / "discovery_freeze_colab.json"
    sha = hac.save_frozen_manifest(out_file, payload)
    print(f"[freeze-colab] DONE in {payload['elapsed_seconds']}s -> {out_file} (sha256={sha})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
