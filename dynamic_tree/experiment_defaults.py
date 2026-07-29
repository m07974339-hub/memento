"""Default constants for the iterative training pipeline."""

DEFAULT_DECOMPOSITION_RULES = """- Each root child must be self-contained and understandable in isolation.
- I should explicitly name the product, entity, and evidence target inside each question whenever relevant.
- I should avoid pronouns or phrases like "this solution", "this stack", or "this platform" unless the reference is completely unambiguous inside the question itself.
- If the root question names a central artifact, system, method, product, platform, tool, or component, I should allocate at least one self-contained question to establish its core capabilities, properties, constraints, or behavior."""

DEFAULT_DECOMPOSITION_RULES_LIST = [
    "Each root child must be self-contained and understandable in isolation.",
    "I should explicitly name the product, entity, and evidence target inside each question whenever relevant.",
    "I should avoid pronouns or phrases like \"this solution\", \"this stack\", or \"this platform\" unless the reference is completely unambiguous inside the question itself.",
    "If the root question names a central artifact, system, method, product, platform, tool, or component, I should allocate at least one self-contained question to establish its core capabilities, properties, constraints, or behavior.",
]

# Reconstructed from legal_checkpoint_batch_6.json's decomposition_rule_state
# ("kind": "base" entries) — the original LEGAL_DECOMPOSITION_RULES constants
# were missing from the repo (no code anywhere else defines them), so these
# are recovered from the trained checkpoint that used them as its seed rules.
LEGAL_DECOMPOSITION_RULES = """- First identify the constitutional clause, statute, or legal doctrine at issue in the case.
- Allocate one sub-question to determine the applicable standard of review (e.g., strict scrutiny, rational basis, AEDPA deference).
- Allocate one sub-question to identify relevant precedent cases and their holdings.
- For cases involving statutory interpretation, create a sub-question about legislative text and intent.
- Each sub-question must name the specific legal principle, party, or constitutional provision it investigates."""

LEGAL_DECOMPOSITION_RULES_LIST = [
    "First identify the constitutional clause, statute, or legal doctrine at issue in the case.",
    "Allocate one sub-question to determine the applicable standard of review (e.g., strict scrutiny, rational basis, AEDPA deference).",
    "Allocate one sub-question to identify relevant precedent cases and their holdings.",
    "For cases involving statutory interpretation, create a sub-question about legislative text and intent.",
    "Each sub-question must name the specific legal principle, party, or constitutional provision it investigates.",
]

DEFAULT_WEB_ACTION_RULES_LIST = []

ACTIVE_WEB_ACTION_RULE_LIMITS = {
    "scrape_constraint": 4,
    "url_selection": 6,
    "query": 10,
}
