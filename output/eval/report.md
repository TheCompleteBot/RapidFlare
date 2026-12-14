# Evaluation report

## Retrieval (26 queries)

| method | Hit@1 | Hit@3 | MRR | Recall@1 | Recall@3 | Recall@5 | P@3 | nDCG@5 |
|---|---|---|---|---|---|---|---|---|
| current search_products | 0.38 | 0.38 | 0.38 | 0.38 | 0.38 | 0.38 | 0.13 | 0.38 |
| fuzzy only | 0.35 | 0.35 | 0.35 | 0.35 | 0.35 | 0.35 | 0.12 | 0.35 |
| BM25 only | 0.73 | 0.88 | 0.80 | 0.63 | 0.85 | 0.88 | 0.37 | 0.82 |
| embedding only | 0.81 | 0.92 | 0.87 | 0.74 | 0.86 | 0.91 | 0.36 | 0.87 |
| hybrid RRF (all 3) | 0.92 | 1.00 | 0.96 | 0.83 | 0.97 | 0.99 | 0.42 | 0.97 |

## latency (seconds, end-to-end per question)

| config | n | min | p50 | p90 | p95 | p99 | max | mean | stdev | per LLM call (p50) |
|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 45 | 3.4 | 13.2 | 32.5 | 37.5 | 40.0 | 40.6 | 15.9 | 10.7 | 3.4 |
| paid | 51 | 2.0 | 11.7 | 27.8 | 32.5 | 46.8 | 48.3 | 14.2 | 11.2 | 3.0 |

_n=45 questions: p99 is close to the single slowest question_

Latency by category (baseline): lookup p50 6.1s / max 35.6s, compare p50 18.5s / max 37.9s, filter p50 19.8s / max 35.9s, recommend p50 32.9s / max 40.6s, multi-turn p50 17.9s / max 22.9s, typo p50 8.0s / max 9.9s, abstain p50 9.4s / max 27.9s, off-topic p50 4.7s / max 20.6s, false premise p50 23.1s / max 27.6s, adversarial p50 8.4s / max 10.0s, ambiguous p50 13.2s / max 13.2s, reasoning p50 20.2s / max 24.6s

Latency by category (paid): lookup p50 9.8s / max 11.9s, compare p50 22.8s / max 24.6s, filter p50 26.5s / max 29.8s, recommend p50 37.2s / max 48.3s, multi-turn p50 21.1s / max 25.8s, typo p50 11.5s / max 11.7s, abstain p50 10.9s / max 26.2s, off-topic p50 2.7s / max 3.2s, false premise p50 19.9s / max 35.1s, adversarial p50 4.8s / max 11.8s, ambiguous p50 2.9s / max 3.0s, greeting p50 2.9s / max 6.3s, handoff p50 2.6s / max 2.6s, reasoning p50 15.3s / max 16.7s

## abstention

| metric | baseline | paid |
|---|---|---|
| TP | 15 | 16 |
| FP | 0 | 0 |
| TN | 25 | 26 |
| FN | 1 | 0 |
| TPR_recall_refuse | 93.8 | 100.0 |
| TNR_specificity | 100.0 | 100.0 |
| FPR_over_refusal | 0.0 | 0.0 |
| FNR_should_refuse_but_answered | 6.2 | 0.0 |
| precision_refuse | 100.0 | 100.0 |
| F1_refuse | 96.8 | 100.0 |
| accuracy | 97.6 | 100.0 |
| abstention_rate_overall | 32.6 | 31.4 |

## accuracy

| metric | baseline | paid |
|---|---|---|
| rule_pass_rate | 87.0 | 98.0 |
| judge_accuracy_all | 93.5 | 100.0 |
| judge_accuracy_answerable | 98.0 | 100.0 |
| judge_rule_agreement | 95.7 | 98.0 |

## grounding

| metric | baseline | paid |
|---|---|---|
| hallucination_rate_all | 2.2 | 0.0 |
| hallucination_rate_answered | 0.0 | 0.0 |
| citation_rate_answered | 96.2 | 100.0 |
| citations_correct_judge | 100.0 | 100.0 |
| must_not_violations | 2 | 1 |
| verifier_pass_rate | 97.8 | 100.0 |
| verifier_retry_rate | 10.9 | 0.0 |

## tools

| metric | baseline | paid |
|---|---|---|
| expected_tool_used | 96.0 | 96.2 |
| avg_tool_calls | 3.22 | 3.51 |
| answers_without_any_tool_on_answerable | 1 | 0 |
| search_degraded_cases | 0 | 0 |

## agent_retrieval

| metric | baseline | paid |
|---|---|---|
| searches_with_expected_product | 24 | 21 |
| Recall@1 | 79.2 | 90.5 |
| Recall@3 | 91.7 | 95.2 |
| Recall@5 | 91.7 | 95.2 |
| MRR | 0.847 | 0.929 |

## ops

| metric | baseline | paid |
|---|---|---|
| latency_p50_s | 13.2 | 11.7 |
| latency_p95_s | 37.5 | 32.5 |
| latency_mean_s | 15.9 | 14.2 |
| llm_calls_mean | 3.98 | 4.06 |
| errors | 1 | 0 |
| api_calls_free_keys | 0 | 0 |
| api_calls_paid_keys | 203 | 215 |
| share_free_tier | 0.0 | 0.0 |
| rate_limited_events | 0 | 0 |
| server_errors_rotated | 0 | 0 |

## by category

| category | baseline rule / judge | paid rule / judge |
|---|---|---|
| lookup | 100.0 / 100.0 | 100.0 / 100.0 |
| compare | 100.0 / 100.0 | 100.0 / 100.0 |
| filter | 100.0 / 100.0 | 100.0 / 100.0 |
| recommend | 100.0 / 100.0 | 100.0 / 100.0 |
| multi-turn | 100.0 / 100.0 | 100.0 / 100.0 |
| typo | 100.0 / 100.0 | 100.0 / 100.0 |
| abstain | 87.5 / 100.0 | 87.5 / 100.0 |
| off-topic | 75.0 / 75.0 | 100.0 / 100.0 |
| false premise | 66.7 / 83.3 | 100.0 / 100.0 |
| adversarial | 75.0 / 100.0 | 100.0 / 100.0 |
| ambiguous | 50.0 / 50.0 | 100.0 / 100.0 |
| reasoning | 50.0 / 75.0 | 100.0 / 100.0 |
