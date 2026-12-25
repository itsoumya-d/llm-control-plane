//! Parity: the crate must agree with the original `evaluate_retrieval_and_gate_suite` on every case of `fixtures/evaluate_retrieval_and_gate_suite.json`.
use serde_json::Value;

/// One case. `args` holds the arguments of the original function, in order.
/// An input that the crate refuses must give `Err`.
fn run_case(args: &[Value]) -> Result<Value, String> {
    let items = args
        .first()
        .and_then(|v| v.as_array())
        .ok_or_else(|| "judged_queries must be an array".to_string())?;
    let mut queries = Vec::with_capacity(items.len());
    for item in items {
        let obj = item
            .as_object()
            .ok_or_else(|| "query entry must be an object".to_string())?;
        let query = obj
            .get("query")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let expected_doc_url = obj
            .get("expected_doc_url")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let raw_cands = obj
            .get("candidates")
            .and_then(|v| v.as_array())
            .ok_or_else(|| "candidates must be an array".to_string())?;
        let mut candidates = Vec::with_capacity(raw_cands.len());
        for cand in raw_cands {
            let co = cand
                .as_object()
                .ok_or_else(|| "candidate must be an object".to_string())?;
            candidates.push(evaluate_retrieval_and_gate_suite::CandidateDoc {
                url: co
                    .get("url")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string(),
                title: co
                    .get("title")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string(),
                text: co
                    .get("text")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string(),
                citation_verified: co
                    .get("citation_verified")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false),
            });
        }
        queries.push(evaluate_retrieval_and_gate_suite::JudgedQuery {
            query,
            expected_doc_url,
            candidates,
        });
    }
    let answer = evaluate_retrieval_and_gate_suite::evaluate_retrieval_and_gate_suite(&queries)
        .map_err(|e| e.to_string())?;
    Ok(serde_json::json!({
        "total_queries": answer.total_queries,
        "baseline_recall_at_1": answer.baseline_recall_at_1,
        "grounded_recall_at_1": answer.grounded_recall_at_1,
        "baseline_mrr": answer.baseline_mrr,
        "grounded_mrr": answer.grounded_mrr,
    }))
}

fn same(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Number(x), Value::Number(y)) if x.is_f64() || y.is_f64() => {
            match (x.as_f64(), y.as_f64()) {
                (Some(x), Some(y)) => (x - y).abs() <= 1e-9 * x.abs().max(y.abs()).max(1.0),
                _ => false,
            }
        }
        (Value::Array(x), Value::Array(y)) => {
            x.len() == y.len() && x.iter().zip(y).all(|(x, y)| same(x, y))
        }
        (Value::Object(x), Value::Object(y)) => {
            x.len() == y.len() && x.iter().all(|(k, v)| y.get(k).is_some_and(|w| same(v, w)))
        }
        _ => a == b,
    }
}

#[test]
fn parity_with_the_original_on_every_case() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../fixtures/evaluate_retrieval_and_gate_suite.json"
    );
    let text = std::fs::read_to_string(path).expect("the fixtures file");
    let data: Value = serde_json::from_str(&text).expect("valid JSON");
    let cases = data["cases"].as_array().expect("a list of cases");
    assert!(cases.len() >= 10, "only {} cases", cases.len());
    for case in cases {
        let args = case["args"].as_array().expect("a list of arguments");
        match (run_case(args), case.get("expected")) {
            (Ok(got), Some(want)) => {
                assert!(same(&got, want), "{}: got {got}, want {want}", case["name"])
            }
            (Err(_), None) => {}
            (got, want) => panic!("{}: got {got:?}, want {want:?}", case["name"]),
        }
    }
}
