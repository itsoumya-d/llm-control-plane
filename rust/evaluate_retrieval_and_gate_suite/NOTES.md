# Notes: evaluate_retrieval_and_gate_suite

This crate ports `evaluate_retrieval_and_gate_suite` from `integrations/aeo_geo/adapter.py` to standard-library Rust, comparing keyword-only ranking against citation-grounded ranking on recall@1 and MRR with exact parity.

## Design decisions

1. **ASCII alphanumeric tokenization (`[a-z0-9]+`)**: Implemented directly without the `regex` crate so the crate stays zero-dependency while matching Python's `re.findall(r"[a-z0-9]+", s.lower())` behavior on accented and punctuation-heavy text.
2. **Stable descending sort via `total_cmp`**: Rust's `sort_by` is stable, preserving input order on equal scores identically to Python's Timsort `sorted(..., reverse=True)`.
3. **Explicit round-half-to-even (`round4_ties_even`) and `checked_add`**: Mirrors Python's `round(x, 4)` rounding rule and returns `RetrievalSuiteError::CountOverflow` instead of panicking or wrapping on `i64` overflow.

## Interviewer questions

1. Q: How do you guarantee parity between the Python and Rust ranking logic when candidate scores tie?
   A: Both implementations use a stable sort in descending score order, so tied candidates keep their original relative order and produce identical match ranks and MRR values.
2. Q: Why reject unsafe code and avoid external crates in the core library?
   A: Keeping `#![forbid(unsafe_code)]` and standard-library-only code eliminates memory-safety surface and supply-chain dependencies while keeping compilation and auditing minimal.
3. Q: What happens on empty query lists or queries with zero candidates?
   A: An empty query slice returns zeroed metrics without dividing by zero, and queries with no candidates contribute zero to recall@1 and MRR while still counting in `total_queries`.
