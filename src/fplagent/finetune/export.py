"""Turn the PEFT LoRA adapter into a GGUF adapter that llama.cpp loads on top of the base.

The Lambda already runs Llama 3.2 3B as a Q4_K_M GGUF. Rather than merge the adapter
into a new 2 GB model, llama.cpp can apply the LoRA matrices at run time, so all that
ships is this ~100 MB file.

Written with numpy only, so it runs anywhere the package does:
  - safetensors is a JSON header followed by raw little-endian arrays
  - GGUF v3 is a small header, key-value metadata, tensor descriptions, then the data

Two details matter for llama.cpp to accept and apply it correctly:
  - tensor names follow the GGUF names for the base weights, plus ".lora_a" / ".lora_b"
  - Hugging Face stores q_proj and k_proj with the rotary halves interleaved differently
    from GGUF, and the base model was converted with a row permutation. W = B @ A, so the
    same permutation is applied to the rows of B.
"""

from __future__ import annotations

import json
import re
import struct
from pathlib import Path

import numpy as np

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
ALIGN = 32
_DT = {"F32": np.float32, "F16": np.float16, "BF16": None}
_GGML = {np.dtype(np.float32): 0, np.dtype(np.float16): 1}
_VAL_UINT32, _VAL_FLOAT32, _VAL_STRING = 4, 6, 8

NAMES = {"self_attn.q_proj": "attn_q", "self_attn.k_proj": "attn_k", "self_attn.v_proj": "attn_v",
         "self_attn.o_proj": "attn_output", "mlp.gate_proj": "ffn_gate",
         "mlp.up_proj": "ffn_up", "mlp.down_proj": "ffn_down"}
_PEFT = re.compile(r"base_model\.model\.model\.layers\.(\d+)\.(\w+\.\w+)\.lora_([AB])\.weight$")


def read_safetensors(path: Path) -> dict[str, np.ndarray]:
    raw = Path(path).read_bytes()
    n = struct.unpack("<Q", raw[:8])[0]
    header = json.loads(raw[8:8 + n])
    base = 8 + n
    out = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        if info["dtype"] == "BF16":  # numpy has no bfloat16: widen to float32
            u16 = np.frombuffer(raw[base + info["data_offsets"][0]: base + info["data_offsets"][1]],
                                dtype="<u2")
            arr = (u16.astype(np.uint32) << 16).view(np.float32)
        else:
            a, b = info["data_offsets"]
            arr = np.frombuffer(raw[base + a: base + b], dtype=_DT[info["dtype"]])
        out[name] = arr.reshape(info["shape"])
    return out


def permute(w: np.ndarray, n_head: int) -> np.ndarray:
    """Same row permutation llama.cpp's converter applies to q_proj / k_proj."""
    return (w.reshape(n_head, 2, w.shape[0] // n_head // 2, *w.shape[1:])
            .swapaxes(1, 2).reshape(w.shape))


def lora_tensors(weights: dict[str, np.ndarray], n_head: int, n_head_kv: int) -> dict[str, np.ndarray]:
    out = {}
    for name, w in weights.items():
        m = _PEFT.match(name)
        if not m:
            raise ValueError(f"unexpected tensor in adapter: {name}")
        layer, module, ab = m.groups()
        if module not in NAMES:
            raise ValueError(f"no GGUF name for {module}")
        w = np.ascontiguousarray(w, dtype=np.float32)
        if ab == "B" and module == "self_attn.q_proj":
            w = permute(w, n_head)
        elif ab == "B" and module == "self_attn.k_proj":
            w = permute(w, n_head_kv)
        out[f"blk.{layer}.{NAMES[module]}.weight.lora_{ab.lower()}"] = np.ascontiguousarray(w)
    return out


def _s(text: str) -> bytes:
    b = text.encode()
    return struct.pack("<Q", len(b)) + b


def _kv(key: str, value) -> bytes:
    if isinstance(value, str):
        return _s(key) + struct.pack("<I", _VAL_STRING) + _s(value)
    if isinstance(value, float):
        return _s(key) + struct.pack("<If", _VAL_FLOAT32, value)
    return _s(key) + struct.pack("<II", _VAL_UINT32, value)


def write_gguf(path: Path, metadata: dict, tensors: dict[str, np.ndarray]) -> None:
    head = GGUF_MAGIC + struct.pack("<IQQ", GGUF_VERSION, len(tensors), len(metadata))
    head += b"".join(_kv(k, v) for k, v in metadata.items())
    offset, infos, blobs = 0, [], []
    for name, arr in tensors.items():
        ne = list(reversed(arr.shape))  # GGUF lists the fastest-moving dimension first
        infos.append(_s(name) + struct.pack("<I", len(ne)) + struct.pack(f"<{len(ne)}Q", *ne)
                     + struct.pack("<IQ", _GGML[arr.dtype], offset))
        data = arr.tobytes()
        pad = (-len(data)) % ALIGN
        blobs.append(data + b"\0" * pad)
        offset += len(data) + pad
    head += b"".join(infos)
    head += b"\0" * ((-len(head)) % ALIGN)
    with Path(path).open("wb") as fh:
        fh.write(head)
        fh.writelines(blobs)


def read_gguf_index(path: Path) -> tuple[dict, dict[str, tuple[list[int], int]]]:
    """Metadata and tensor shapes of a GGUF file (enough to check what we wrote)."""
    raw = Path(path).read_bytes()
    assert raw[:4] == GGUF_MAGIC
    _, n_t, n_kv = struct.unpack_from("<IQQ", raw, 4)
    pos = 24

    def string():
        nonlocal pos
        (n,) = struct.unpack_from("<Q", raw, pos)
        pos += 8
        s = raw[pos:pos + n].decode()
        pos += n
        return s

    meta = {}
    for _ in range(n_kv):
        key = string()
        (t,) = struct.unpack_from("<I", raw, pos)
        pos += 4
        if t == _VAL_STRING:
            meta[key] = string()
        elif t == _VAL_FLOAT32:
            (meta[key],) = struct.unpack_from("<f", raw, pos)
            pos += 4
        else:
            (meta[key],) = struct.unpack_from("<I", raw, pos)
            pos += 4
    tensors = {}
    for _ in range(n_t):
        name = string()
        (nd,) = struct.unpack_from("<I", raw, pos)
        pos += 4
        ne = list(struct.unpack_from(f"<{nd}Q", raw, pos))
        pos += 8 * nd
        (typ, _off) = struct.unpack_from("<IQ", raw, pos)
        pos += 12
        tensors[name] = (ne, typ)
    return meta, tensors


def export(adapter_dir: Path, out: Path, n_head: int = 24, n_head_kv: int = 8) -> Path:
    """adapter_dir: what PEFT's save_pretrained wrote (adapter_config.json + safetensors).
    Defaults are Llama 3.2 3B's attention heads."""
    adapter_dir = Path(adapter_dir)
    cfg = json.loads((adapter_dir / "adapter_config.json").read_text())
    tensors = lora_tensors(read_safetensors(adapter_dir / "adapter_model.safetensors"),
                           n_head, n_head_kv)
    meta = {"general.architecture": "llama", "general.type": "adapter",
            "general.name": f"fpl news reader ({cfg.get('base_model_name_or_path', '')})",
            "adapter.type": "lora", "adapter.lora.alpha": float(cfg["lora_alpha"])}
    write_gguf(out, meta, tensors)
    return Path(out)
