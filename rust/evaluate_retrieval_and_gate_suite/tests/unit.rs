use evaluate_retrieval_and_gate_suite::*;

fn doc(url: &str, title: &str, text: &str, verified: bool) -> CandidateDoc {
    CandidateDoc {
        url: url.to_string(),
        title: title.to_string(),
        text: text.to_string(),
        citation_verified: verified,
    }
}

#[test]
fn normal_verified_doc_improves_recall_and_mrr() {
    let queries = vec![JudgedQuery {
        query: "rust memory safety".to_string(),
        expected_doc_url: "https://docs.example/rust".to_string(),
        candidates: vec![
            doc(
                "https://docs.example/a",
                "rust memory safety",
                "guide",
                false,
            ),
            doc("https://docs.example/rust", "rust", "safety", true),
        ],
    }];
    let got = evaluate_retrieval_and_gate_suite(&queries).expect("metrics");
    assert_eq!(got.total_queries, 1);
    assert_eq!(got.baseline_recall_at_1, 0.0);
    assert_eq!(got.grounded_recall_at_1, 1.0);
    assert_eq!(got.baseline_mrr, 0.5);
    assert_eq!(got.grounded_mrr, 1.0);
}

#[test]
fn empty_queries_returns_zero_metrics() {
    let got = evaluate_retrieval_and_gate_suite(&[]).expect("empty metrics");
    assert_eq!(got.total_queries, 0);
    assert_eq!(got.baseline_recall_at_1, 0.0);
    assert_eq!(got.grounded_recall_at_1, 0.0);
    assert_eq!(got.baseline_mrr, 0.0);
    assert_eq!(got.grounded_mrr, 0.0);
}

#[test]
fn zero_candidates_yields_zero_scores() {
    let queries = vec![JudgedQuery {
        query: "alert rule".to_string(),
        expected_doc_url: "https://docs.example/a".to_string(),
        candidates: vec![],
    }];
    let got = evaluate_retrieval_and_gate_suite(&queries).expect("zero candidates");
    assert_eq!(got.total_queries, 1);
    assert_eq!(got.baseline_mrr, 0.0);
    assert_eq!(got.grounded_mrr, 0.0);
}

#[test]
fn unicode_tokens_follow_ascii_alphanumeric_splitting() {
    let queries = vec![JudgedQuery {
        query: "café API v2.0 über".to_string(),
        expected_doc_url: "https://docs.example/u".to_string(),
        candidates: vec![
            doc("https://docs.example/u", "API v2 0", "caf ber", true),
            doc("https://docs.example/other", "unrelated", "text", false),
        ],
    }];
    let got = evaluate_retrieval_and_gate_suite(&queries).expect("unicode");
    assert_eq!(got.baseline_recall_at_1, 1.0);
    assert_eq!(got.grounded_recall_at_1, 1.0);
}

#[test]
fn duplicate_urls_match_highest_ranked_entry() {
    let queries = vec![JudgedQuery {
        query: "audit trail hash".to_string(),
        expected_doc_url: "https://docs.example/dup".to_string(),
        candidates: vec![
            doc("https://docs.example/dup", "audit", "", false),
            doc("https://docs.example/dup", "audit trail hash", "", true),
        ],
    }];
    let got = evaluate_retrieval_and_gate_suite(&queries).expect("duplicate");
    assert_eq!(got.baseline_recall_at_1, 1.0);
    assert_eq!(got.grounded_recall_at_1, 1.0);
}

#[test]
fn tie_order_preserves_stable_ranking_at_limit() {
    let queries = vec![JudgedQuery {
        query: "k8s pod".to_string(),
        expected_doc_url: "https://docs.example/c4".to_string(),
        candidates: vec![
            doc("https://docs.example/c1", "k8s pod", "", false),
            doc("https://docs.example/c2", "k8s pod", "", false),
            doc("https://docs.example/c3", "k8s pod", "", false),
            doc("https://docs.example/c4", "k8s pod", "", false),
        ],
    }];
    let got = evaluate_retrieval_and_gate_suite(&queries).expect("limit order");
    assert_eq!(got.baseline_mrr, 0.25);
    assert_eq!(got.grounded_mrr, 0.25);
}
