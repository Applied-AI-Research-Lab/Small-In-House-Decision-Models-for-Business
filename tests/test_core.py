import math

import numpy as np
import pytest

from bp13 import metrics as M
from bp13 import stats as S
from bp13.prompts import verbalized_probs
from bp13.readout import score_options
from bp13.runners.api import parse_response


CIDS = {c: i for i, c in enumerate("0123456789]")}


def make_backend(target: dict[str, float]):
    inv = {v: k for k, v in CIDS.items()}

    def fn(batch):
        out = []
        for ids in batch:
            s = "".join(inv[i] for i in ids[1:])
            mass = {}
            for lab, p in target.items():
                full = lab + "]"
                if full.startswith(s) and len(full) > len(s):
                    ch = full[len(s)]
                    mass[ch] = mass.get(ch, 0.0) + p
            tot = sum(mass.values())
            out.append({CIDS[ch]: math.log(m / tot) for ch, m in mass.items()})
        return out

    return fn


@pytest.mark.parametrize("k", [3, 12, 77, 151])
def test_trie_recovers_distribution(k):
    rng = np.random.default_rng(k)
    w = rng.dirichlet(np.ones(k))
    target = {str(i + 1): float(w[i]) for i in range(k)}
    probs, diags = score_options([[999]], [k], make_backend(target), CIDS, prune=0.0)
    np.testing.assert_allclose(probs[0], w, atol=1e-9)
    assert abs(diags[0]["mass"] - 1.0) < 1e-9


def test_trie_pruning_keeps_mass():
    target = {"1": 0.9, "2": 0.0999999, "12": 1e-7}
    probs, _ = score_options([[999]], [12], make_backend(target), CIDS, prune=1e-5)
    assert probs[0][0] == pytest.approx(0.9 / 0.9999999, rel=1e-6)


def test_ece_perfect_and_overconfident():
    y = np.array([0, 1] * 50)
    P = np.eye(2)[y]
    assert M.ece_equal_mass(P, y) == pytest.approx(0.0)
    Pw = np.tile([0.99, 0.01], (100, 1))
    assert M.ece_equal_mass(Pw, y) == pytest.approx(0.49, abs=1e-9)


def test_brier_nll_accuracy():
    y = np.array([0, 1])
    P = np.array([[0.8, 0.2], [0.4, 0.6]])
    assert M.accuracy(P, y) == 1.0
    assert M.brier(P, y) == pytest.approx(((0.2**2 + 0.2**2) + (0.4**2 + 0.4**2)) / 2)
    assert M.nll(P, y) == pytest.approx(-(math.log(0.8) + math.log(0.6)) / 2)


def test_aurc_perfect_ranking():
    y = np.array([0, 0, 0, 1])
    P = np.array([[0.9, 0.1], [0.8, 0.2], [0.7, 0.3], [0.6, 0.4]])
    cov, risk = M.risk_coverage(P, y)
    assert risk[-1] == 0.25 and risk[0] == 0.0
    assert M.coverage_at_risk(P, y, 0.0) == 0.75


def test_holm_and_mcnemar():
    assert S.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    a = np.array([1] * 20 + [0] * 0, bool); b = np.array([0] * 20, bool)
    assert S.mcnemar_exact(a, b) < 1e-4
    assert S.mcnemar_exact(a, a) == 1.0


def test_tost():
    assert S.tost_equivalent(-0.01, 0.015, 0.02)
    assert not S.tost_equivalent(-0.03, 0.01, 0.02)


import json

from bp13 import student as ST
from bp13.analyze import fit_temperature, parse_key, scale
from bp13.config import runs, run_name
from bp13.data import norm, split_in_domain
from bp13.queue import priority
from bp13.readout import score_options


def test_splits_are_disjoint_and_stratified():
    rows = [(f"text {i} about {i % 7}", f"lab{i % 7}") for i in range(12000)]
    sp = split_in_domain(rows, None, 2500, 1)
    sets = {k: {norm(t) for t, _ in v} for k, v in sp.items()}
    assert [len(sp[k]) for k in ("train", "val", "test", "pool")] == [5000, 500, 1000, 2500]
    for a in sets:
        for b in sets:
            if a < b:
                assert not sets[a] & sets[b], (a, b)
    labs = [y for _, y in sp["test"]]
    assert max(labs.count(l) for l in set(labs)) - min(labs.count(l) for l in set(labs)) <= 3


def test_run_list_and_priority():
    rs = runs()
    assert len(rs) == 44 and len({run_name(r) for r in rs}) == 44
    first = sorted(rs, key=priority)[0]
    assert first["student"] in ("qwen2b", "gemmaE2b") and first["teacher"] == "clef" and first["seed"] != 3
    assert sorted(rs, key=priority)[-1]["teacher"] == "pplx"
    assert parse_key("qwen0.8b-T-clef-s2") == {"kind": "student", "student": "qwen0.8b", "arm": "T", "teacher": "clef", "seed": 2}
    assert parse_key("gemmaE2b-G-s3")["teacher"] is None and parse_key("qwen2b-base")["kind"] == "base"
    assert parse_key("jev")["kind"] == "reference"


class CharTok:
    pad_token_id = 0

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False):
        return "<u>" + msgs[0]["content"] + "<a>"

    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) for c in text]}

    def decode(self, ids):
        return "".join(map(chr, ids))


def _rec(gold="b", n=12):
    opts = [f"o{i}" for i in range(n)]
    opts[1] = "b"
    return {"id": "x", "text": "hello", "state": "Msg: hello", "instructions": "Which?", "options": opts,
            "criteria": {o: o for o in opts}, "gold": gold}


def test_training_target_is_what_the_readout_scores():
    tok = CharTok()
    cids = {c: ord(c) for c in "0123456789]"}
    for label in ("b", "o11"):
        r = _rec(label)
        tgt = ST.target_ids(r, label, cids)
        prefix = ST.prompt_ids(tok, r)

        def backend(batch, tgt=tgt, prefix=prefix):
            out = []
            for ids in batch:
                k = len(ids) - len(prefix)
                nxt = tgt[k] if k < len(tgt) else ord("]")
                out.append({c: (0.0 if c == nxt else -50.0) for c in cids.values()})
            return out
        probs, _ = score_options([prefix], [len(r["options"])], backend, cids, prune=0.0)
        assert probs[0][r["options"].index(label)] == pytest.approx(1.0, abs=1e-9)


def test_truncation_keeps_prefix():
    tok = CharTok()
    r = {"text": "abcdefghij", "state": "Msg: abcdefghij"}
    assert ST.truncate_text(r, tok, 4)["state"] == "Msg: abcd"
    assert ST.truncate_text(r, tok, 40) is r


def test_training_items_by_arm(tmp_path, monkeypatch):
    import bp13.config as C
    monkeypatch.setattr(ST, "IN_DOMAIN", ["t1"])
    monkeypatch.setattr(ST, "records_path", lambda task, split: tmp_path / f"{task}_{split}.jsonl")
    monkeypatch.setattr(ST, "raw_path", lambda run, model, task, split: tmp_path / f"{model}_{task}_{split}.jsonl")
    def w(p, rows):
        p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    w(tmp_path / "t1_train.jsonl", [{"id": f"a{i}", "gold": "x"} for i in range(4)])
    w(tmp_path / "t1_pool.jsonl", [{"id": f"p{i}", "gold": "x"} for i in range(3)])
    w(tmp_path / "clef_t1_train.jsonl", [{"id": f"a{i}", "pred": "y", "error": None} for i in range(3)])
    w(tmp_path / "clef_t1_pool.jsonl", [{"id": f"p{i}", "pred": "x", "error": None} for i in range(3)])
    g, _ = ST.training_items("G", "clef", "main")
    t, st = ST.training_items("T", "clef", "main")
    m, _ = ST.training_items("M", "clef", "main")
    assert [l for _, l in g] == ["x"] * 4
    assert [l for _, l in t] == ["y"] * 3 + ["x"] * 3 and st["t1_teacher_missing"] == 1
    assert [l for _, l in m] == ["x"] * 4 + ["x"] * 3


def test_temperature_scaling_recovers_overconfidence():
    rng = np.random.default_rng(0)
    logits = rng.normal(size=(4000, 4)) * 2
    y = np.array([rng.choice(4, p=np.exp(l) / np.exp(l).sum()) for l in logits])
    P_true = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
    P_over = scale(P_true, 0.5)
    T = fit_temperature([(P_over, y)])
    assert 1.6 < T < 2.5


def test_cached_scorer_equals_trie_on_a_real_model():
    torch = pytest.importorskip("torch")
    tr = pytest.importorskip("transformers")
    try:
        tok = tr.AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B", local_files_only=True)
        m = tr.AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B", dtype=torch.float32, local_files_only=True).eval()
    except Exception:
        pytest.skip("Qwen3-0.6B not in the local cache")
    cids = ST.char_token_ids(tok) if hasattr(ST, "char_token_ids") else __import__("bp13.readout", fromlist=["x"]).char_token_ids(tok)
    opts = "\n".join(f"[{i}] option {i}" for i in range(1, 24))
    text = tok.apply_chat_template([{"role": "user", "content": f"Pick one.\n{opts}"}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)
    prompt = tok.encode(text + "Best answer: [", add_special_tokens=False)
    pc, _ = ST.cached_option_probs(m, prompt, 23, cids, "cpu", chunk=8)
    pt, _ = score_options([prompt], [23], ST.batched_backend(m, list(cids.values()), "cpu", tok.pad_token_id or 0, 16),
                          cids, prune=0.0)
    np.testing.assert_allclose(pc, pt[0], atol=1e-4)
