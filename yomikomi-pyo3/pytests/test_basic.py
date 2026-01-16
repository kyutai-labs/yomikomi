import os

import numpy as np
import yomikomi as yk


def test_jsonl():
    pwd = os.path.realpath(__file__)
    current_dir = os.path.dirname(pwd)
    ds = yk.jsonl(os.path.join(current_dir, "sample.jsonl"), field="text")
    ds = list(ds)
    assert "".join([chr(c) for c in ds[0]["text"]]) == "this is a text"
    assert "".join([chr(c) for c in ds[2]["text"]]) == "this is a text3"
    assert ds[0].get("quality") is None

    ds = yk.jsonl(os.path.join(current_dir, "sample.jsonl"), field=[])
    ds = list(ds)
    assert "".join([chr(c) for c in ds[0]["text"]]) == "this is a text"
    assert "".join([chr(c) for c in ds[2]["text"]]) == "this is a text3"
    assert ds[0]["quality"] == 3.14
    assert ds[2]["quality"] == 299792458


def test_range():
    ds = yk.stream(range(10), field="foo")
    values = np.array([d["foo"] for d in ds]).flatten()
    np.testing.assert_equal(values, range(10))


def test_scalar():
    ds = yk.stream(range(10), field="bar")
    ds = list(ds)
    assert isinstance(ds[0], dict)
    assert isinstance(ds[0]["bar"], int)
    ds = yk.stream([float(r) for r in range(10)], field="bar")
    ds = list(ds)
    assert isinstance(ds[0], dict)
    assert isinstance(ds[0]["bar"], float)


def test_filter():
    ds = yk.stream(range(10), field="foo").filter(lambda x: x["foo"] % 2 == 0)
    values = np.array([d["foo"] for d in ds]).flatten()
    np.testing.assert_equal(values, range(0, 10, 2))
    ds = ds.key_transform(lambda x: x // 2, field="foo")
    values = np.array([d["foo"] for d in ds]).flatten()
    np.testing.assert_equal(values, range(5))
    values = np.array([d["foo"] for d in ds]).flatten()
    np.testing.assert_equal(values, range(5))


def test_map():
    ds = yk.stream(range(10), field="foo")
    ds = ds.map(
        lambda x: {"bar": np.array([x["foo"]] * 2)} if x["foo"] % 3 == 0 else None
    )
    values = list(ds)
    np.testing.assert_equal(
        values,
        [
            {"bar": np.array([0, 0])},
            {"bar": np.array([3, 3])},
            {"bar": np.array([6, 6])},
            {"bar": np.array([9, 9])},
        ],
    )


def test_prefetch():
    ds = yk.stream(range(4), field="foo").prefetch(num_threads=1)
    values = list(ds)
    np.testing.assert_equal(
        values,
        [
            {"foo": 0},
            {"foo": 1},
            {"foo": 2},
            {"foo": 3},
        ],
    )
    ds = (
        yk.stream(range(4), field="foo")
        .filter(lambda x: x % 2 == 1, field="foo")
        .prefetch(num_threads=1)
    )
    values = list(ds)
    np.testing.assert_equal(
        values,
        [
            {"foo": 1},
            {"foo": 3},
        ],
    )


def test_first():
    ds = yk.stream([[c] for c in range(3)], field="foo").first_slice(
        2, field="foo", pad_with=42
    )
    values = [d["foo"] for d in ds]
    np.testing.assert_equal(values, [[0, 42], [1, 42], [2, 42]])


def test_window():
    ds = yk.stream([[c] for c in range(7)], field="foo").sliding_window(
        2, field="foo", overlap_over_samples=True
    )
    values = [d["foo"] for d in ds]
    np.testing.assert_equal(values, [[0, 1], [2, 3], [4, 5]])

    ds = (
        yk.stream([[c] for c in range(50)], field="foo")
        .sliding_window(20, field="foo", overlap_over_samples=True)
        .sliding_window(7, field="foo")
    )
    values = [d["foo"] for d in ds]
    np.testing.assert_equal(
        values,
        [
            [0, 1, 2, 3, 4, 5, 6],
            [7, 8, 9, 10, 11, 12, 13],
            [20, 21, 22, 23, 24, 25, 26],
            [27, 28, 29, 30, 31, 32, 33],
        ],
    )


def test_jsonl_with_objects():
    import json

    pwd = os.path.realpath(__file__)
    current_dir = os.path.dirname(pwd)

    ds = yk.jsonl(
        os.path.join(current_dir, "sample_with_objects.jsonl"),
        field=["text", "scores"],
    )
    ds = list(ds)

    assert len(ds) == 3

    # Check first sample
    assert "".join([chr(c) for c in ds[0]["text"]]) == "sample one"

    # Decode the JSON object from byte array
    scores0 = json.loads(bytes(ds[0]["scores"]).decode("utf-8"))
    assert scores0["stem"] == 0.1
    assert scores0["wiki"] == 0.95
    assert scores0["hum"] == 0.05
    assert scores0["rand"] == 0.3

    # Check second sample
    assert "".join([chr(c) for c in ds[1]["text"]]) == "sample two"

    scores1 = json.loads(bytes(ds[1]["scores"]).decode("utf-8"))
    assert scores1["stem"] == 0.87
    assert scores1["wiki"] == 0.13


def test_pack_documents():
    # Create a stream of tokenized documents (as numpy arrays, u32 like tokenizer output)
    docs = [
        {"text": np.array([101, 102, 103], dtype=np.uint32)},           # len 3
        {"text": np.array([201, 202, 203, 204, 205], dtype=np.uint32)}, # len 5
        {"text": np.array([301, 302], dtype=np.uint32)},                # len 2
        {"text": np.array([401, 402, 403, 404], dtype=np.uint32)},      # len 4
    ]
    ds = yk.stream(iter(docs))
    ds = ds.pack_documents(
        sequence_length=8,
        field="text",
        pad_token=0,
        eos_token=2,
        buffer_size=10,
        drop_long=False,
        add_eos=True,
    )
    results = list(ds)

    # Should produce 3 packed sequences
    assert len(results) == 3

    # Check that all results have the expected keys
    for r in results:
        assert "text" in r
        assert "document_mask" in r
        assert "padding_mask" in r
        assert "cu_seqlens" in r
        assert "max_seqlen" in r
        assert len(r["text"]) == 8

    # Collect and sort tokens for deterministic comparison
    all_tokens = sorted([tuple(r["text"].tolist()) for r in results])
    assert all_tokens[0] == (101, 102, 103, 2, 0, 0, 0, 0)       # Doc1 + padding
    assert all_tokens[1] == (201, 202, 203, 204, 205, 2, 0, 0)   # Doc2 + padding
    assert all_tokens[2] == (401, 402, 403, 404, 2, 301, 302, 2) # Doc4 + Doc3

    # Check cu_seqlens and max_seqlen for packed bin (Doc4 + Doc3)
    packed_bin = [r for r in results if tuple(r["text"].tolist()) == (401, 402, 403, 404, 2, 301, 302, 2)][0]
    np.testing.assert_equal(packed_bin["cu_seqlens"], [0, 5, 8])  # Doc4=5, Doc3=3
    assert packed_bin["max_seqlen"] == 5  # Doc4 is longest

    # Check cu_seqlens for single-doc bin
    single_bin = [r for r in results if tuple(r["text"].tolist()) == (101, 102, 103, 2, 0, 0, 0, 0)][0]
    np.testing.assert_equal(single_bin["cu_seqlens"], [0, 4])  # Doc1=4 tokens
    assert single_bin["max_seqlen"] == 4


def test_pack_documents_drop_long():
    # Test dropping documents that are too long
    docs = [
        {"text": np.array([1, 2, 3], dtype=np.uint32)},     # fits
        {"text": np.array([100] * 20, dtype=np.uint32)},   # too long
        {"text": np.array([4, 5], dtype=np.uint32)},        # fits
    ]
    ds = yk.stream(iter(docs))
    ds = ds.pack_documents(
        sequence_length=8,
        field="text",
        pad_token=0,
        eos_token=2,
        buffer_size=10,
        drop_long=True,
        add_eos=True,
    )
    results = list(ds)

    # Long doc is dropped, remaining two should pack into one sequence
    assert len(results) == 1
    np.testing.assert_equal(results[0]["text"], [1, 2, 3, 2, 4, 5, 2, 0])
