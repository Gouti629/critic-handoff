from __future__ import annotations

import json
import random

import pytest

from critic_handoff import data


def test_gsm8k_answer_parsing_and_reference_solution():
    raw = ("Natalia sold 48/2 = <<48/2=24>>24 clips in May.\n"
           "Natalia sold 48+24 = <<48+24=72>>72 clips altogether.\n#### 1,072")
    reasoning, answer = data.split_gsm8k_answer(raw)
    assert answer == "1072"
    assert "<<" not in reasoning and ">>" not in reasoning
    assert reasoning == "Natalia sold 48/2 = 24 clips in May.\nNatalia sold 48+24 = 72 clips altogether."
    ex = data.gsm8k_example({"question": "How many?", "answer": raw}, 7, "train")
    assert ex == {
        "id": "gsm8k-train-7", "source": "gsm8k", "level": None, "question": "How many?",
        "solution": reasoning + "\nThe final answer is \\boxed{1072}.", "answer": "1072",
    }
    with pytest.raises(ValueError):
        data.split_gsm8k_answer("no delimiter here")


@pytest.mark.parametrize(
    "text,expected",
    [
        ("so \\boxed{42}.", "42"),
        ("\\boxed{1} then \\boxed{\\frac{\\sqrt{3}}{2}}", "\\frac{\\sqrt{3}}{2}"),
        ("\\boxed{\\{1, 2\\}}", "\\{1, 2\\}"),
        ("no box", None),
        ("\\boxed{unclosed", None),
        ("\\boxed 5", None),
    ],
)
def test_last_boxed(text, expected):
    assert data.last_boxed(text) == expected


def test_parse_level():
    assert data.parse_level("Level 3") == 3
    assert data.parse_level(" Level 5 ") == 5
    assert data.parse_level(4) == 4
    assert data.parse_level("Level ?") is None
    assert data.parse_level(True) is None


def test_math_train_example_rules():
    row = {"problem": "P", "level": "Level 4", "type": "Algebra", "solution": "x \\boxed{\\frac{1}{2}}."}
    ex, reason = data.math_train_example(row, 12, "algebra", [3, 4, 5])
    assert reason is None
    assert ex == {"id": "math-train-algebra-12", "source": "math", "level": 4, "question": "P",
                  "solution": row["solution"], "answer": "\\frac{1}{2}"}
    assert data.math_train_example({**row, "level": "Level 2"}, 0, "algebra", [3, 4, 5]) == (None,
                                                                                         "level_out_of_range")
    assert data.math_train_example({**row, "level": "Level ?"}, 0, "algebra", [3, 4, 5])[1] == "unparsable_level"
    assert data.math_train_example({**row, "solution": "no box"}, 0, "algebra", [3, 4, 5])[1] == "no_boxed_answer"
    assert data.math_train_example({**row, "solution": "\\boxed{ }"}, 0, "algebra", [3, 4, 5])[1] == \
        "empty_boxed_answer"
    assert data.math_train_example({**row, "solution": "\\boxed{unclosed"}, 0, "algebra", [3, 4, 5])[1] == \
        "no_boxed_answer"


def test_math500_example():
    row = {"problem": "P", "solution": "S", "answer": " \\frac{14}{3} ", "subject": "Algebra", "level": 2,
           "unique_id": "test/algebra/1.json"}
    assert data.math500_example(row, 3) == {"id": "math500-3", "source": "math500", "level": 2, "question": "P",
                                            "solution": "S", "answer": "\\frac{14}{3}"}


@pytest.fixture
def fake_hub(monkeypatch, cfg):
    """Replace dataset downloads with tiny in-memory splits; every load must ask for the pinned revision."""
    from critic_handoff.config import dataset_revisions

    pins = dataset_revisions(cfg)
    rows = {
        ("openai/gsm8k", "main", "train"): [
            {"question": "Q one", "answer": "a <<1+1=2>>2\n#### 2"},
            {"question": "Q  TWO", "answer": "b\n#### 1,000"},
            {"question": "q two", "answer": "dup\n#### 5"},  # duplicate of the previous question
        ],
        ("openai/gsm8k", "main", "test"): [{"question": "Test question", "answer": "t\n#### 3"}],
        ("HuggingFaceH4/MATH-500", None, "test"): [
            {"problem": "Eval problem", "solution": "s", "answer": "1", "level": 3},
        ],
    }
    for subject in ["algebra", "counting_and_probability", "geometry", "intermediate_algebra", "number_theory",
                    "prealgebra", "precalculus"]:
        rows[("EleutherAI/hendrycks_math", subject, "train")] = [
            {"problem": f"{subject} easy", "level": "Level 1", "type": subject, "solution": "\\boxed{1}"},
            {"problem": f"{subject} hard", "level": "Level 5", "type": subject, "solution": "so \\boxed{x+1}"},
            {"problem": f"{subject} odd", "level": "Level ?", "type": subject, "solution": "\\boxed{2}"},
            {"problem": f"{subject} nobox", "level": "Level 3", "type": subject, "solution": "answer 3"},
        ]

    def fake_load_rows(path, name, split, revision):
        assert revision == pins[path], f"{path} loaded at {revision!r}, not its pinned revision"
        return [dict(r) for r in rows[(path, name, split)]]

    monkeypatch.setattr(data, "_load_rows", fake_load_rows)
    return rows


def test_loaders_and_train_pool(cfg, fake_hub):
    pool, stats = data.load_train_pool(cfg)
    ids = [ex["id"] for ex in pool]
    assert ids[:2] == ["gsm8k-train-0", "gsm8k-train-1"]
    assert "gsm8k-train-2" not in ids and stats["duplicates_dropped"] == ["gsm8k-train-2"]
    assert "math-train-algebra-1" in ids and "math-train-algebra-0" not in ids
    assert stats["by_source"] == {"gsm8k": 2, "math": 7}
    assert stats["math_rows_skipped"] == {"level_out_of_range": 7, "unparsable_level": 7, "no_boxed_answer": 7}
    assert stats["contaminated"] == 0
    assert stats["fingerprint"] == data.pool_fingerprint(pool)
    evals = data.load_eval_sets(cfg)
    assert [ex["id"] for ex in evals["math500"]] == ["math500-0"]
    assert [ex["id"] for ex in evals["gsm8k_test"]] == ["gsm8k-test-0"]


def test_contamination_check_uses_normalized_text(cfg, fake_hub):
    fake_hub[("openai/gsm8k", "main", "test")].append({"question": "  q   ONE ", "answer": "x\n#### 2"})
    with pytest.raises(data.ContaminationError, match="1 train-pool questions"):
        data.load_train_pool(cfg)
    assert data.find_overlaps([{"id": "a", "question": "Hello  World"}],
                              {"e": [{"id": "b", "question": "hello world"}]}) == [("a", "b")]


def _records(n_by_k):
    out, i = [], 0
    for k, count in n_by_k.items():
        for _ in range(count):
            out.append({"id": f"p{i:04d}", "source": "gsm8k" if i % 2 else "math", "level": None,
                        "n": 8, "k": k, "p_hat": k / 8})
            i += 1
    return out


def test_filtered_pool_keep_rule_and_zero_sample(cfg):
    records = _records({0: 30, 1: 10, 4: 20, 7: 10, 8: 25})
    result = data.build_filtered_pool(records, cfg["filter"], seed=123)
    assert len(result["kept"]) == 40  # 1/8 .. 7/8
    assert all(0 < r["p_hat"] < 1 for r in result["kept"])
    assert len(result["zero_sample"]) == 8  # 20% of 40
    assert all(r["p_hat"] == 0 for r in result["zero_sample"])
    assert len(result["pool"]) == 48
    assert [r["id"] for r in result["pool"]] == sorted(r["id"] for r in result["pool"])
    shuffled = records[:]
    random.Random(0).shuffle(shuffled)
    assert data.build_filtered_pool(shuffled, cfg["filter"], seed=123) == result  # order-independent
    assert data.build_filtered_pool(records, cfg["filter"], seed=124)["zero_sample"] != result["zero_sample"]
    few_zeros = data.build_filtered_pool(_records({0: 3, 4: 50}), cfg["filter"], seed=1)
    assert len(few_zeros["zero_sample"]) == 3


@pytest.mark.parametrize(
    "size,layout", [(20000, "128x1"), (12800, "128x1"), (12799, "64x2"), (6400, "64x2"), (6399, "32x4"), (0, "32x4")]
)
def test_recommended_layout(cfg, size, layout):
    out = data.recommended_layout(size, cfg["filter"])
    assert out["layout"] == layout
    assert out["prompts_per_step"] * out["rollouts_per_prompt"] == 128


def test_split_heldout_is_seeded_and_disjoint():
    pool = [{"id": f"x{i:03d}", "p_hat": 0.5} for i in range(50)]
    rest, held = data.split_heldout(pool, 10, seed=5)
    assert len(held) == 10 and len(rest) == 40
    assert not {r["id"] for r in rest} & {r["id"] for r in held}
    assert data.split_heldout(list(reversed(pool)), 10, seed=5) == (rest, held)
    assert data.split_heldout(pool[:5], 10, seed=5)[1] == pool[:5]


def test_truncated_samples_are_graded_like_any_other():
    """The truncation rule: a sample cut off at max_new_tokens that already boxed the right answer counts as
    correct; truncation is only tracked (n_truncated, n_truncated_correct)."""
    ex = {"id": "math-train-algebra-1", "source": "math", "level": 3}
    rec = data.pass_rate_record(ex, [1, 1, 0, 0], ["length", "stop", "length", "stop"], [1024, 300, 1024, 280], 0)
    assert (rec["k"], rec["p_hat"]) == (2, 0.5)  # the truncated correct sample is in k
    assert (rec["n_truncated"], rec["n_truncated_correct"]) == (2, 1)


def test_pass_rate_records_roundtrip_and_survive_a_cut_line(tmp_path):
    path = tmp_path / "pass_rates.jsonl"
    ex = {"id": "gsm8k-train-1", "source": "gsm8k", "level": None}
    rec = data.pass_rate_record(ex, [1, 0, 1, 1], ["stop", "length", "stop", "stop"], [10, 30, 12, 8], shard=2)
    assert rec == {"id": "gsm8k-train-1", "source": "gsm8k", "level": None, "n": 4, "k": 3, "p_hat": 0.75,
                   "n_truncated": 1, "n_truncated_correct": 0, "n_grading_timeouts": 0, "n_grading_crashes": 0,
                   "mean_tokens": 15.0, "shard": 2}
    timed_out = data.pass_rate_record(ex, [0, 0, 1, 0], ["stop"] * 4, [5] * 4, 0, ["timeout", "crash", "ok", "ok"])
    assert (timed_out["k"], timed_out["n_grading_timeouts"], timed_out["n_grading_crashes"]) == (1, 1, 1)
    data.append_jsonl(path, [rec])
    with open(path, "a", encoding="utf-8") as f:
        f.write('{"id": "cut-off-by-a-cra')  # simulated crash mid-write
    rec2 = {**rec, "id": "gsm8k-train-2"}
    data.append_jsonl(path, [rec2])
    assert data.read_pass_rates(path) == {"gsm8k-train-1": rec, "gsm8k-train-2": rec2}
    assert json.loads(path.read_text(encoding="utf-8").splitlines()[-1]) == rec2
