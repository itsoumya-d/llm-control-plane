//! Measures unverified keyword ranking against citation-grounded ranking on recall@1 and MRR.
#![forbid(unsafe_code)]

use std::collections::HashSet;
use std::fmt;

/// A single candidate document considered for a judged query.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CandidateDoc {
    /// Canonical document URL used to check exact matches against `expected_doc_url`.
    pub url: String,
    /// Document title included in keyword tokenization.
    pub title: String,
    /// Document body text included in keyword tokenization.
    pub text: String,
    /// Whether the candidate's citation passed verification.
    pub citation_verified: bool,
}

/// A judged retrieval query and its candidate documents.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JudgedQuery {
    /// Query text tokenized into lowercase ASCII alphanumeric terms.
    pub query: String,
    /// Ground-truth URL expected at rank 1.
    pub expected_doc_url: String,
    /// Candidate documents to rank for this query.
    pub candidates: Vec<CandidateDoc>,
}

/// Aggregate recall@1 and MRR metrics comparing baseline and grounded ranking.
#[derive(Debug, Clone, PartialEq)]
pub struct SuiteMetrics {
    /// Number of evaluated queries.
    pub total_queries: i64,
    /// Fraction of queries whose expected URL ranked first under keyword score only.
    pub baseline_recall_at_1: f64,
    /// Fraction of queries whose expected URL ranked first with verified-citation boost.
    pub grounded_recall_at_1: f64,
    /// Mean reciprocal rank under keyword score only.
    pub baseline_mrr: f64,
    /// Mean reciprocal rank with verified-citation boost.
    pub grounded_mrr: f64,
}

/// Refusals returned when input invariants cannot be satisfied safely.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RetrievalSuiteError {
    /// The number of queries overflowed `i64`.
    CountOverflow,
}

impl fmt::Display for RetrievalSuiteError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::CountOverflow => write!(f, "query count overflowed i64"),
        }
    }
}

impl std::error::Error for RetrievalSuiteError {}

fn tokenize(text: &str) -> HashSet<String> {
    let mut tokens = HashSet::new();
    let mut cur = String::new();
    for ch in text.chars() {
        let low = ch.to_ascii_lowercase();
        if low.is_ascii_lowercase() || low.is_ascii_digit() {
            cur.push(low);
        } else if !cur.is_empty() {
            tokens.insert(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        tokens.insert(cur);
    }
    tokens
}

fn keyword_score(query_tokens: &HashSet<String>, title: &str, text: &str) -> f64 {
    let combined = format!("{title} {text}");
    let doc_tokens = tokenize(&combined);
    let overlap = query_tokens.intersection(&doc_tokens).count() as f64;
    let denom = query_tokens.len().max(1) as f64;
    overlap / denom
}

fn round4_ties_even(value: f64) -> f64 {
    let scaled = value * 10_000.0;
    let floor = scaled.floor();
    let frac = scaled - floor;
    let rounded = if frac > 0.5 || (frac == 0.5 && (floor as i64) % 2 != 0) {
        floor + 1.0
    } else {
        floor
    };
    rounded / 10_000.0
}

fn first_match_rank(ranked: &[(f64, &CandidateDoc)], expected_url: &str) -> Option<usize> {
    ranked
        .iter()
        .position(|(_, doc)| doc.url == expected_url)
        .map(|idx| idx + 1)
}

/// Evaluates unverified keyword ranking against citation-grounded ranking on recall@1 and MRR.
pub fn evaluate_retrieval_and_gate_suite(
    judged_queries: &[JudgedQuery],
) -> Result<SuiteMetrics, RetrievalSuiteError> {
    let mut total_queries: i64 = 0;
    let mut base_r1 = 0.0_f64;
    let mut base_mrr = 0.0_f64;
    let mut gr_r1 = 0.0_f64;
    let mut gr_mrr = 0.0_f64;

    for item in judged_queries {
        total_queries = total_queries
            .checked_add(1)
            .ok_or(RetrievalSuiteError::CountOverflow)?;
        let q_tokens = tokenize(&item.query);

        let mut base_ranked: Vec<(f64, &CandidateDoc)> = item
            .candidates
            .iter()
            .map(|c| (keyword_score(&q_tokens, &c.title, &c.text), c))
            .collect();
        base_ranked.sort_by(|a, b| b.0.total_cmp(&a.0));

        let mut gr_ranked: Vec<(f64, &CandidateDoc)> = item
            .candidates
            .iter()
            .map(|c| {
                let boost = if c.citation_verified { 1.0 } else { 0.0 };
                (keyword_score(&q_tokens, &c.title, &c.text) + boost, c)
            })
            .collect();
        gr_ranked.sort_by(|a, b| b.0.total_cmp(&a.0));

        if let Some(rank) = first_match_rank(&base_ranked, &item.expected_doc_url) {
            if rank == 1 {
                base_r1 += 1.0;
            }
            base_mrr += 1.0 / (rank as f64);
        }
        if let Some(rank) = first_match_rank(&gr_ranked, &item.expected_doc_url) {
            if rank == 1 {
                gr_r1 += 1.0;
            }
            gr_mrr += 1.0 / (rank as f64);
        }
    }

    if total_queries == 0 {
        return Ok(SuiteMetrics {
            total_queries: 0,
            baseline_recall_at_1: 0.0,
            grounded_recall_at_1: 0.0,
            baseline_mrr: 0.0,
            grounded_mrr: 0.0,
        });
    }

    let n = total_queries as f64;
    Ok(SuiteMetrics {
        total_queries,
        baseline_recall_at_1: round4_ties_even(base_r1 / n),
        grounded_recall_at_1: round4_ties_even(gr_r1 / n),
        baseline_mrr: round4_ties_even(base_mrr / n),
        grounded_mrr: round4_ties_even(gr_mrr / n),
    })
}
