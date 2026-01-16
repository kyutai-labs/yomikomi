# Feature Request: Return cu_seqlens from pack_documents

## Summary

Modify `pack_documents()` to return `cu_seqlens` and `max_seqlen` directly, enabling efficient use with flash attention's variable-length API.

## Motivation

When using `flash_mha_varlen` for document-boundary-aware attention, we need:
- `cu_seqlens`: Cumulative sequence lengths marking document boundaries
- `max_seqlen`: Maximum document length in the batch

The `pack_documents()` function already knows document boundaries during packing, so it can compute these efficiently without requiring post-processing in the training loop.

## Proposed Output

```python
{
    "text": np.ndarray,           # Shape: (sequence_length,) - packed tokens
    "padding_mask": np.ndarray,   # Shape: (sequence_length,) - 1 for real, 0 for padding
    "document_mask": np.ndarray,  # Shape: (sequence_length,) - document index per token
    "cu_seqlens": np.ndarray,     # Shape: (num_docs + 1,) - cumulative lengths, e.g. [0, 512, 1024, 1536]
    "max_seqlen": int,            # Maximum document length in this packed sequence
}
```

## Example

```python
# Input: 3 documents packed into sequence_length=2048
# Doc0: 512 tokens, Doc1: 1024 tokens, Doc2: 400 tokens, Padding: 112 tokens

# Output:
{
    "text": [...],                    # (2048,)
    "padding_mask": [1]*1936 + [0]*112,
    "document_mask": [0]*512 + [1]*1024 + [2]*400 + [-1]*112,
    "cu_seqlens": np.array([0, 512, 1536, 1936], dtype=np.int32),
    "max_seqlen": 1024,
}
```

## Usage with flash_mha_varlen

```python
from flash_attn3_jax import flash_mha_varlen

# After batching multiple packed sequences:
# - Flatten batch dimension
# - Concatenate cu_seqlens with proper offsets
# - Use max of max_seqlens

output = flash_mha_varlen(
    q_flat, k_flat, v_flat,
    cu_seqlens_q=cu_seqlens_batched,
    cu_seqlens_k=cu_seqlens_batched,
    max_seqlen_q=max_seqlen,
    max_seqlen_k=max_seqlen,
)
```

## Notes

- `cu_seqlens` should NOT include padding - only real document boundaries
- The last value in `cu_seqlens` equals total non-padding tokens
- `max_seqlen` is per-sample; when batching, take the max across the batch
