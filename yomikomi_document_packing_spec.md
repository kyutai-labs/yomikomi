# Feature Request: Document-Boundary-Aligned Packing

## Summary

Add a new `pack_documents()` operation that packs multiple tokenized documents into fixed-length sequences **without splitting documents across sequence boundaries**, using a bin-packing algorithm to minimize padding.

## Motivation

The current `sliding_window()` with `overlap_over_samples=True` concatenates all documents into a continuous token stream, which causes:
- Cross-document attention contamination (model attends to tokens from different documents)
- Documents being split mid-sentence across sequences

For training quality, we want sequences where:
- Each sequence contains one or more **complete** documents
- Documents are packed efficiently to minimize padding tokens
- No document is ever split across sequences

## Proposed API

```python
dataset = dataset.pack_documents(
    sequence_length: int,           # Target sequence length (e.g., 2048)
    field: str = "text",            # Field containing tokenized document (list[int] or np.ndarray)
    pad_token: int = 0,             # Token ID used for padding
    drop_long: bool = False,        # If True, drop documents longer than sequence_length
                                    # If False, truncate them (or split with special handling)
    buffer_size: int = 1000,        # Number of documents to buffer for packing optimization
    add_eos: bool = True,           # Add EOS token between packed documents
    eos_token: int | None = None,   # EOS token ID (required if add_eos=True)
)
```

## Input/Output

**Input:** Stream of samples where each sample has:
```python
{
    "text": [token_ids...],  # Variable length tokenized document
    ...other_fields...
}
```

**Output:** Stream of samples where each sample has:
```python
{
    "text": np.ndarray,      # Shape: (sequence_length,) - packed and padded
    "document_mask": np.ndarray,  # Shape: (sequence_length,) - which document each token belongs to (0, 1, 2, ...)
    "padding_mask": np.ndarray,   # Shape: (sequence_length,) - 1 for real tokens, 0 for padding
    ...other_fields...       # From first document in the pack (or aggregated somehow)
}
```

## Algorithm Description

### First Fit Decreasing (Recommended)

1. **Buffer Phase:** Accumulate `buffer_size` tokenized documents
2. **Sort:** Sort buffered documents by length (descending)
3. **Pack:** For each document:
   - Find the first open sequence (bin) where `current_length + doc_length + 1 (for EOS) <= sequence_length`
   - If found, append document + EOS to that sequence
   - If not found, create a new sequence starting with this document
4. **Yield:** When all bins are full or buffer is exhausted, yield packed sequences
5. **Repeat:** Continue with next buffer

### Handling Long Documents

Documents longer than `sequence_length`:
- **Option A (drop_long=True):** Skip the document entirely
- **Option B (drop_long=False, default):** Truncate to `sequence_length` and yield as a single-document sequence

## Example

```python
# Input documents (tokenized):
# Doc1: [101, 102, 103]           (length 3)
# Doc2: [201, 202, 203, 204, 205] (length 5)
# Doc3: [301, 302]                (length 2)
# Doc4: [401, 402, 403, 404]      (length 4)

# With sequence_length=8, eos_token=2, pad_token=0

# Output sequences:
# Seq1: [201, 202, 203, 204, 205, 2, 0, 0]  # Doc2 + EOS + padding
#       document_mask: [0, 0, 0, 0, 0, 0, -1, -1]
#       padding_mask:  [1, 1, 1, 1, 1, 1, 0, 0]

# Seq2: [401, 402, 403, 404, 2, 301, 302, 2]  # Doc4 + EOS + Doc3 + EOS
#       document_mask: [0, 0, 0, 0, 0, 1, 1, 1]
#       padding_mask:  [1, 1, 1, 1, 1, 1, 1, 1]

# Seq3: [101, 102, 103, 2, 0, 0, 0, 0]  # Doc1 + EOS + padding
#       document_mask: [0, 0, 0, 0, -1, -1, -1, -1]
#       padding_mask:  [1, 1, 1, 1, 0, 0, 0, 0]
```

## Current Usage Context

In `klimt/data.py`, we currently use:

```python
sliding_window_size = 10 * args.bsz * (args.csz + 1)
dataset = yk.jsonl(f, field=fields, offset=offset, include_if_missing=True)
dataset = dataset.filter(quality_filter)
dataset = dataset.tokenize(args.tokenizer, in_field="text", out_field="text")
dataset = dataset.prefetch(num_threads=16, buffer_size=2 * sliding_window_size)
dataset = dataset.sliding_window(
    sliding_window_size,
    field="text",
    overlap_over_samples=True,  # <-- This concatenates documents
)
```

**Desired replacement:**

```python
dataset = yk.jsonl(f, field=fields, offset=offset, include_if_missing=True)
dataset = dataset.filter(quality_filter)
dataset = dataset.tokenize(args.tokenizer, in_field="text", out_field="text")
dataset = dataset.prefetch(num_threads=16, buffer_size=buffer_size)
dataset = dataset.pack_documents(
    sequence_length=args.csz + 1,
    field="text",
    pad_token=tokenizer.pad_id(),
    eos_token=tokenizer.eos_id(),
    buffer_size=1000,
)
```

## Considerations

### Distributed Training
- The packing should be deterministic given the same input order
- Different workers process different file shards, so each worker packs independently

### Streaming Efficiency
- The buffer should be large enough to enable good packing but small enough for memory efficiency
- Consider a streaming variant that maintains open bins across the stream

### Metadata Handling
- When multiple documents are packed, how to handle their metadata?
- Option 1: Keep metadata from first document only
- Option 2: Return list of metadata dicts
- Option 3: Aggregate numeric fields, concatenate string fields

### Alternative: Attention Mask Output
Instead of/in addition to `document_mask`, output an attention mask that prevents cross-document attention:

```python
"attention_mask": np.ndarray  # Shape: (sequence_length, sequence_length)
                              # attention_mask[i,j] = 1 if token i can attend to token j
```

This would be a block-diagonal matrix where each block corresponds to one document.

## References

- [Packing: Towards 2x NLP BERT Acceleration](https://arxiv.org/abs/2107.02027) - Shows 2x speedup from efficient packing
- Common in LLM training (GPT, LLaMA, etc.) to avoid wasting compute on padding
