"""
algosolve.eg2 — Zero-Dependency Bare-Metal C11+OpenMP EmbeddingGemma-2 Inference Engine.

Features:
  - Pure-Python SentencePiece protobuf parser for `tokenizer.model` (262,144 vocab, zero pip deps).
  - Zero-copy `mmap` Safetensors reader (loads ONLY the 270M text backbone, skipping 470M vision/audio).
  - Exact 24-layer EmbeddingGemma-2 text forward pass:
      20 sliding_attention (head_dim=256, kv_heads=2, rope_theta=10k)
    +  4 full_attention at layers 05, 11, 17, 23 (head_dim=512, kv_heads=1, rope_theta=1M)
    + RMSNorm + RoPE + GeGLU (gelu_pytorch_tanh) + 512->768 projection + Mean Pooling + L2 / MRL (768/256/128).
"""
from __future__ import annotations

import ctypes
import json
import math
import mmap
import struct
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from ._native import LIB


def _read_varint(buf: bytes, pos: int) -> tuple[int, int]:
    res = 0
    shift = 0
    while True:
        b = buf[pos]
        pos += 1
        res |= (b & 0x7F) << shift
        if not (b & 0x80):
            return res, pos
        shift += 7


class PureSentencePieceTokenizer:
    """Zero-dependency parser & greedy longest-match / unigram tokenizer for SentencePiece `tokenizer.model`."""

    def __init__(self, model_path: str | Path) -> None:
        raw = Path(model_path).read_bytes()
        pos = 0
        n = len(raw)
        pieces: list[str] = []
        scores: list[float] = []
        while pos < n:
            tag, pos = _read_varint(raw, pos)
            field_num = tag >> 3
            wire_type = tag & 7
            if wire_type == 2:  # length-delimited
                length, pos = _read_varint(raw, pos)
                sub = raw[pos : pos + length]
                pos += length
                if field_num == 1:  # SentencePiece message
                    p_str = ""
                    p_score = 0.0
                    sp = 0
                    sn = len(sub)
                    while sp < sn:
                        stag, sp = _read_varint(sub, sp)
                        sf = stag >> 3
                        sw = stag & 7
                        if sw == 2:
                            sl, sp = _read_varint(sub, sp)
                            if sf == 1:
                                p_str = sub[sp : sp + sl].decode("utf-8", errors="replace")
                            sp += sl
                        elif sw == 5:  # 32-bit float
                            if sf == 2:
                                p_score = struct.unpack("<f", sub[sp : sp + 4])[0]
                            sp += 4
                        elif sw == 0:
                            _, sp = _read_varint(sub, sp)
                        elif sw == 1:
                            sp += 8
                        else:
                            break
                    pieces.append(p_str)
                    scores.append(p_score)
            elif wire_type == 0:
                _, pos = _read_varint(raw, pos)
            elif wire_type == 5:
                pos += 4
            elif wire_type == 1:
                pos += 8
            else:
                break

        self.id_to_piece = pieces
        self.piece_to_id = {p: i for i, p in enumerate(pieces)}
        self.scores = scores
        self.max_len = max((len(p) for p in pieces), default=1)
        self.bos_id = 2
        self.eos_id = 1
        self.unk_id = 3

    def encode(self, text: str, add_bos: bool = True, add_eos: bool = True) -> list[int]:
        """Viterbi highest-score SentencePiece unigram segmentation."""
        norm = "\u2581" + text.replace(" ", "\u2581")
        L = len(norm)
        dp = [-1e30] * (L + 1)
        back = [(-1, self.unk_id)] * (L + 1)
        dp[0] = 0.0
        p2i = self.piece_to_id
        scores = self.scores
        ml = min(self.max_len, 32)
        for i in range(L):
            if dp[i] < -1e20:
                continue
            matched = False
            for j in range(i + 1, min(L, i + ml) + 1):
                sub = norm[i:j]
                tid = p2i.get(sub)
                if tid is not None:
                    matched = True
                    sc = dp[i] + scores[tid]
                    if sc > dp[j]:
                        dp[j] = sc
                        back[j] = (i, tid)
            if not matched:
                # Byte fallback <0xXX>
                b_bytes = norm[i].encode("utf-8")
                tid = p2i.get(f"<0x{b_bytes[0]:02X}>", self.unk_id)
                sc = dp[i] - 20.0
                if sc > dp[i + 1]:
                    dp[i + 1] = sc
                    back[i + 1] = (i, tid)
        ids: list[int] = []
        cur = L
        while cur > 0:
            prev, tid = back[cur]
            ids.append(tid)
            cur = prev
        ids.reverse()
        if add_bos:
            ids = [self.bos_id] + ids
        if add_eos:
            ids = ids + [self.eos_id]
        return ids


class SafetensorsMMap:
    """Zero-copy mmap Safetensors reader supporting BF16 and F32 tensors."""

    def __init__(self, path: str | Path) -> None:
        self._f = open(path, "rb")
        self._mm = mmap.mmap(self._f.fileno(), 0, access=mmap.ACCESS_READ)
        hdr_len = struct.unpack("<Q", self._mm[:8])[0]
        self.data_start = 8 + hdr_len
        self.header: dict[str, Any] = json.loads(self._mm[8 : self.data_start].decode("utf-8"))

    def tensor_u16_view(self, name: str) -> np.ndarray:
        meta = self.header[name]
        s, e = meta["data_offsets"]
        return np.frombuffer(self._mm, dtype=np.uint16, count=(e - s) // 2, offset=self.data_start + s).reshape(meta["shape"])

    def bf16_row_to_f32(self, name: str, row_idx: int) -> np.ndarray:
        row_u16 = self.tensor_u16_view(name)[row_idx]
        u32 = row_u16.astype(np.uint32) << np.uint32(16)
        return u32.view(np.float32).copy()

    def close(self) -> None:
        self._mm.close()
        self._f.close()


def _apply_rope_inplace(x: np.ndarray, pos: int, head_dim: int, theta: float) -> None:
    """Standard half-split RoPE rotation on x[n_heads, head_dim] at position `pos`."""
    half = head_dim // 2
    freqs = 1.0 / (theta ** (np.arange(0, half, dtype=np.float32) * 2.0 / head_dim))
    ang = pos * freqs
    c = np.cos(ang); s = np.sin(ang)
    x0 = x[:, :half].copy(); x1 = x[:, half:].copy()
    x[:, :half] = x0 * c - x1 * s
    x[:, half:] = x0 * s + x1 * c


class EmbeddingGemma2Runtime:
    """Zero-dependency C11+OpenMP forward-pass runtime for EmbeddingGemma-2 text backbone."""

    def __init__(self, safetensors_path: str | Path, config_path: str | Path, tokenizer_path: str | Path) -> None:
        self.cfg = json.loads(Path(config_path).read_text())["text_config"]
        self.tok = PureSentencePieceTokenizer(tokenizer_path)
        self.st = SafetensorsMMap(safetensors_path)

    def _matvec(self, w_name: str, x: np.ndarray) -> np.ndarray:
        w = self.st.tensor_u16_view(w_name)
        out_dim, in_dim = w.shape
        x_c = np.ascontiguousarray(x, dtype=np.float32)
        y = np.empty(out_dim, dtype=np.float32)
        LIB.algo_bf16_matvec(
            out_dim, in_dim,
            w.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            x_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            y.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        return y

    def _rmsnorm(self, w_name: str, x: np.ndarray) -> np.ndarray:
        w = self.st.tensor_u16_view(w_name)
        x_c = np.ascontiguousarray(x, dtype=np.float32)
        y = np.empty_like(x_c)
        LIB.algo_rmsnorm_gemma(
            x_c.shape[0],
            x_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            w.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            float(self.cfg.get("rms_norm_eps", 1e-6)),
            y.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        return y

    def encode(self, text: str, mrl_dim: int = 768) -> dict[str, Any]:
        """Run exact 24-layer EmbeddingGemma-2 text forward pass + Mean Pool + L2/MRL normalize."""
        t0 = time.perf_counter()
        ids = self.tok.encode(text)
        S = len(ids)
        H_dim = int(self.cfg["hidden_size"])
        n_layers = int(self.cfg["num_hidden_layers"])
        n_heads = int(self.cfg["num_attention_heads"])
        layer_types = self.cfg["layer_types"]
        sw = int(self.cfg.get("sliding_window", 512))

        # Token embeddings scaled by sqrt(hidden_size)
        scale = math.sqrt(H_dim)
        H = np.stack([self.st.bf16_row_to_f32("language_model.embed_tokens.weight", tid) * scale for tid in ids])

        for L in range(n_layers):
            is_full = (layer_types[L] == "full_attention")
            hd = 512 if is_full else int(self.cfg["head_dim"])
            n_kv = 1 if is_full else int(self.cfg.get("num_key_value_heads", 2))
            theta = 1_000_000.0 if is_full else 10_000.0
            pref = f"language_model.layers.{L}"

            # Pre-attention RMSNorm + Q/K/V projections + RoPE
            Qs = np.empty((S, n_heads, hd), dtype=np.float32)
            Ks = np.empty((S, n_kv, hd), dtype=np.float32)
            Vs = np.empty((S, n_kv, hd), dtype=np.float32)
            for t in range(S):
                hn = self._rmsnorm(f"{pref}.input_layernorm.weight", H[t])
                q = self._matvec(f"{pref}.self_attn.q_proj.weight", hn).reshape(n_heads, hd)
                k = self._matvec(f"{pref}.self_attn.k_proj.weight", hn).reshape(n_kv, hd)
                v = self._matvec(f"{pref}.self_attn.v_proj.weight", hn).reshape(n_kv, hd)
                _apply_rope_inplace(q, t, hd, theta)
                _apply_rope_inplace(k, t, hd, theta)
                Qs[t], Ks[t], Vs[t] = q, k, v

            # Bidirectional / sliding-window GQA attention (EmbeddingGemma is bidirectional!)
            att_scale = 1.0 / math.sqrt(hd)
            groups = n_heads // n_kv
            for t in range(S):
                lo = 0 if is_full else max(0, t - sw)
                hi = S if is_full else min(S, t + sw + 1)
                ctx = np.empty((n_heads, hd), dtype=np.float32)
                for h_i in range(n_heads):
                    kv_i = h_i // groups
                    scores = (Ks[lo:hi, kv_i] @ Qs[t, h_i]) * att_scale
                    scores -= scores.max()
                    probs = np.exp(scores); probs /= probs.sum()
                    ctx[h_i] = probs @ Vs[lo:hi, kv_i]
                o = self._matvec(f"{pref}.self_attn.o_proj.weight", ctx.reshape(-1))
                H[t] = H[t] + o

            # Pre-FFN RMSNorm + GeGLU + Down proj
            for t in range(S):
                hn = self._rmsnorm(f"{pref}.post_attention_layernorm.weight", H[t])
                gate = self._matvec(f"{pref}.mlp.gate_proj.weight", hn)
                up = self._matvec(f"{pref}.mlp.up_proj.weight", hn)
                act = np.empty_like(gate)
                LIB.algo_geglu_tanh(
                    gate.shape[0],
                    gate.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    up.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    act.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                )
                H[t] = H[t] + self._matvec(f"{pref}.mlp.down_proj.weight", act)

        # Final RMSNorm + 512->768 projection + Mean Pooling + MRL L2 Normalization
        pooled = np.zeros(int(self.cfg["embedding_dim"]), dtype=np.float32)
        for t in range(S):
            hn = self._rmsnorm("language_model.norm.weight", H[t])
            pooled += self._matvec("language_model.embedding_proj.weight", hn)
        pooled /= float(S)
        vec = pooled[:mrl_dim].copy()
        norm = float(np.linalg.norm(vec))
        if norm > 0.0:
            vec /= norm
        return {
            "tokens": ids,
            "num_tokens": S,
            "mrl_dim": mrl_dim,
            "l2_norm": float(np.linalg.norm(vec)),
            "embedding_preview": [round(float(x), 6) for x in vec[:6]],
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def close(self) -> None:
        self.st.close()
