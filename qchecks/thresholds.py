"""Pass thresholds and per-check token caps.

These are the values pre-registered in HYPOTHESES.md. Any change is logged there under
"Amendments" with its reason.
"""

ITEMS = {"Q1": 8, "Q2": 6, "Q3": 6, "Q4": 3, "Q7": 24, "Q8": 10}

T = {
    # Q1 tool calls
    "q1_max_structural_failures": 1,      # FAIL at >= 2
    "q1_max_net_regressions": 1,          # FAIL at >= 2 (paired, exact name + arguments)
    "q1_min_exact_no_ref": 5,             # without a reference: FAIL below 5 of 8 exact
    # Q2 tool results
    "q2_max_net_regressions": 1,          # FAIL at >= 2
    "q2_max_misses_no_ref": 1,
    # Q3 JSON schema
    "q3_max_structural_failures": 1,
    "q3_max_net_regressions": 1,
    # Q4 reasoning channel
    "q4_max_leaks": 0,
    "q4_max_missing_reasoning": 1,        # FAIL at >= 2 of 3 when reasoning is expected
    "q4_max_empty_answers": 1,
    # Q5 context
    "q5_fraction": 0.95,
    "q5_cap_tokens": 131072,
    "q5_min_prompt_token_ratio": 0.85,
    "q5_min_needles": 2,                  # of 3
    # Q6 sampling
    "q6_t0_similarity": 0.90,
    "q6_t0_min_pairs": 2,                 # of 3 pairs ("strict" rule only)
    # v0.1.1 (amendment 10): "relative" passes temperature 0 when its closest pair of samples is
    # near-identical or clearly closer than the closest temperature-1 pair. "strict" is the v0.1.0
    # rule (2 of 3 pairs near-identical), which batched llama.cpp serving failed on clean listings.
    "q6_t0_rule": "relative",
    "q6_t0_margin": 0.25,
    "q6_seed_similarity": 0.98,
    "q6_thigh_max_similarity": 0.98,      # temperature 1: not all samples (near-)identical
    # Q7 agreement
    "q7_min_agreement": 0.75,
    "q7_max_wrong_stable": 1,             # FAIL at >= 2 wrong on stable items (amendment 8; was 2;
                                          # named q7_max_net_regressions until the post-review rename)
    # Q8 refusal / empty / degenerate
    "q8_max_bad": 1,                      # FAIL needs >= 2 bad ...
    "q8_max_net_bad": 1,                  # ... and net bad vs reference >= 2
    "q8_max_template_leaks": 0,
}

# Rough token caps per check (prompt + completion). A check that reaches its cap stops sending and
# reports ERROR rather than spending more. Q5's cap is computed from the probe size.
CAPS = {"Q1": 16000, "Q2": 12000, "Q3": 12000, "Q4": 12000, "Q6": 8000, "Q7": 12000, "Q8": 8000}
