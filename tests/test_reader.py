"""The live news reader and the adapter export, without a real model."""

import ast
import json
import re
import struct
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from fplagent.finetune.export import export, permute, read_gguf_index
from fplagent.news.fetch import Article
from fplagent.news.players import PlayerLinker
from fplagent.news.reader import (
    SYSTEM,
    WeeklyReader,
    blend,
    chat_text,
    load_readings,
    news_adjustment,
    prompt_for,
)

DEADLINE = datetime(2026, 12, 19, 11, 0, tzinfo=UTC)


def test_prompt_matches_training():
    src = (Path(__file__).parents[1] / "src/fplagent/finetune/train.py").read_text()
    m = re.search(r'SYSTEM = \((.*?)\)\n', src, re.DOTALL)
    assert ast.literal_eval("(" + m.group(1) + ")") == SYSTEM
    text = chat_text(prompt_for("Saka (ARS)", "Saka is fit.", 0.42))
    assert text.startswith("<|begin_of_text|><|start_header_id|>system")
    assert "Today Date: 12 Dec 2026" in text
    assert "Stats model's chance he starts (recent minutes only, no news): 42%" in text
    assert text.endswith("<|start_header_id|>assistant<|end_header_id|>\n\n")


def test_blend_is_a_log_odds_average():
    assert np.isclose(blend(0.5, 0.5), 0.5)
    assert np.isclose(blend(0.9, 0.1), 0.5)
    assert 0.2 < blend(0.2, 0.8) < 0.8
    assert np.isclose(blend(0.7, 0.3), 1 - blend(0.3, 0.7))


class FakeReader:
    name = "fake"

    def __init__(self):
        self.calls = 0

    def probs(self, prompt):
        self.calls += 1
        if "ruled out" in prompt:
            return 0.02, 0.08, 0.90
        return 0.80, 0.15, 0.05


def _players():
    return pd.DataFrame({"name": ["Bukayo Saka", "Declan Rice"], "web_name": ["Saka", "Rice"],
                         "selected_by_percent": [30.0, 10.0]}, index=pd.Index([1, 2], name="player_id"))


def _article(url, text, hours_before, source="premierleague"):
    t = (DEADLINE - timedelta(hours=hours_before)).isoformat()
    return Article(source, url, "t", t, t, text)


def test_weekly_reader_reads_window_and_caches(tmp_path):
    pl = "https://www.premierleague.com/en/news/"
    arts = [_article(pl + "1/team-news-saka-out", "Saka has been ruled out with a hamstring injury.", 30),
            _article(pl + "2/arsenal-press-conference", "Rice trained fully on Thursday.", 50),
            _article(pl + "3/injury-news-rice", "Rice is ruled out for a month.", 200),  # too old
            _article(pl + "4/the-scout-captain-picks", "Rice is ruled out for a month.", 20)]  # not club news
    linker = PlayerLinker(_players())
    names = {1: "Saka (ARS)", 2: "Rice (ARS)"}
    nxt = pd.DataFrame({"player_id": [1, 2], "p_start": [0.9, 0.85], "p_sub": [0.05, 0.1]})
    fake = FakeReader()
    wr = WeeklyReader(fake, arts, tmp_path / "readings.jsonl", budget_seconds=60)
    out = wr.adjust(nxt, 16, DEADLINE, linker, names)
    assert fake.calls == 2
    assert out.loc[0, "p_start_news"] < 0.9 < out.loc[1, "p_start_news"] + 0.2
    assert out.loc[0, "p_start_news"] + out.loc[0, "p_sub_news"] <= 1
    assert "ruled out" in out.loc[0, "news_evidence"]
    assert len(load_readings(tmp_path / "readings.jsonl")) == 2

    # the run an hour later reads nothing again
    again = WeeklyReader(fake, arts, tmp_path / "readings.jsonl", budget_seconds=60)
    again.adjust(nxt, 16, DEADLINE, linker, names)
    assert fake.calls == 2

    # out of time: skips instead of reading
    late = WeeklyReader(FakeReader(), arts, tmp_path / "other.jsonl", budget_seconds=-1)
    assert late.adjust(nxt, 16, DEADLINE, linker, names).empty and late.skipped == 2


def test_no_readings_means_no_change():
    nxt = pd.DataFrame({"player_id": [1], "p_start": [0.9], "p_sub": [0.05]})
    assert news_adjustment(nxt, []).empty


def _write_safetensors(path, tensors):
    header, blobs, off = {}, [], 0
    for name, arr in tensors.items():
        b = arr.astype("<f4").tobytes()
        header[name] = {"dtype": "F32", "shape": list(arr.shape), "data_offsets": [off, off + len(b)]}
        blobs.append(b)
        off += len(b)
    h = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(h)) + h + b"".join(blobs))


def test_export_names_shapes_and_permutation(tmp_path):
    rng = np.random.default_rng(0)
    r, d, n_head, n_kv = 2, 16, 4, 2
    kv = d * n_kv // n_head
    pre = "base_model.model.model.layers.0."
    t = {pre + "self_attn.q_proj.lora_A.weight": rng.normal(size=(r, d)),
         pre + "self_attn.q_proj.lora_B.weight": rng.normal(size=(d, r)),
         pre + "self_attn.k_proj.lora_A.weight": rng.normal(size=(r, d)),
         pre + "self_attn.k_proj.lora_B.weight": rng.normal(size=(kv, r)),
         pre + "mlp.down_proj.lora_A.weight": rng.normal(size=(r, 3 * d)),
         pre + "mlp.down_proj.lora_B.weight": rng.normal(size=(d, r))}
    (tmp_path / "a").mkdir()
    _write_safetensors(tmp_path / "a" / "adapter_model.safetensors", t)
    (tmp_path / "a" / "adapter_config.json").write_text(json.dumps({"lora_alpha": 32, "r": r}))
    out = export(tmp_path / "a", tmp_path / "lora.gguf", n_head=n_head, n_head_kv=n_kv)
    meta, tensors = read_gguf_index(out)
    assert meta["general.type"] == "adapter" and meta["adapter.type"] == "lora"
    assert meta["adapter.lora.alpha"] == 32.0 and meta["general.architecture"] == "llama"
    assert tensors["blk.0.attn_q.weight.lora_a"][0] == [d, r]  # GGUF lists the inner dim first
    assert tensors["blk.0.attn_q.weight.lora_b"][0] == [r, d]
    assert tensors["blk.0.ffn_down.weight.lora_a"][0] == [3 * d, r]
    # permutation is a reordering of rows, and only of the q/k B matrices
    b = t[pre + "self_attn.q_proj.lora_B.weight"]
    pb = permute(b, n_head)
    assert sorted(map(tuple, pb)) == sorted(map(tuple, b)) and not np.array_equal(pb, b)
