"""
Training pipeline for iterative decompose with cross-batch learning.

Memory architecture (4 tiers):
  - Craft knowledge (declarative): universal methodology learnings, relevance-filtered per sample
  - Domain store (declarative): entity-specific facts (seller/product/industry), fuzzy-matched per sample
  - Web action rules (procedural): query/url_selection/scrape_constraint rules with support/contradiction tracking
  - Decomposition rules (structural): question decomposition rules with support/contradiction tracking

Learning loop:
  1. Pre-sample: relevance-filter craft + rules, lookup domain + decomposition rules → inject
  2. Solve samples in parallel
  3. Post-batch consolidation: craft rewrite, web action rules update, domain fold
  4. Post-batch scoring: score all answers against ground truth
  5. Meta-reflection: contrast top vs bottom runs → supervised craft learnings
  6. Decomposition rule reflection: VP-coverage-based rule update with support/contradiction tracking

Usage:
    python run_training.py \
        --data experiment_data/ground_truth_as_train_set_minus_6_months_remaining_119_seed42_complement.json \
        --batch_size 20 \
        --question_budget 25 \
        --initial_wave_budget 5 \
        --num_reflection_checkpoints 2 \
        --max_agent_steps 10 \
        --exploration_budget 3 \
        --output_dir outputs/training_run_001

    # Resume from checkpoint:
    python run_training.py \
        --resume_from outputs/training_run_001/checkpoints/latest.json
"""

import argparse
import copy
import difflib
import json
import os
import re
import sys
import threading
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from dateutil.relativedelta import relativedelta
from pathlib import Path

from qwen import QwenManager
from reverse_tree import ReverseTree
from optimizer import TreeOptimizer
from experiment_defaults import (
    DEFAULT_DECOMPOSITION_RULES,
    LEGAL_DECOMPOSITION_RULES,
    LEGAL_DECOMPOSITION_RULES_LIST,
    DEFAULT_DECOMPOSITION_RULES_LIST,
    DEFAULT_WEB_ACTION_RULES_LIST,
    ACTIVE_WEB_ACTION_RULE_LIMITS,
)
from score_iterative_experiment import (
    list_sample_dirs,
    load_gt_points,
    load_root_answer,
    evaluate_root_answer,
)


# ────────────────────────────────────────────────────────────────────
# Constants
# ────────────────────────────────────────────────────────────────────

DEFAULT_BASE_URLS = [
    "http://127.0.0.1:31001/v1",
    "http://127.0.0.1:31002/v1",
    "http://127.0.0.1:31003/v1",
    "http://127.0.0.1:31004/v1",
]

DOMAIN_STORE_TEMPLATE = {
    "seller_information": {},
    "product_information": {},
    "industry_patterns": {},
}

LTM_TASK_CONTEXT = """The current experiment researches a seller, a customer, and one or more products
to produce useful value propositions and supporting research evidence.
Any long-term memory you extract should help future runs solve similar research tasks better,
while staying generalizable across different customers, products, and industries."""

LTM_PIPELINE_CONTEXT = """This research system works in stages:
1. It decomposes a root question into a tree of sub-questions using iterative decomposition.
2. It solves questions in waves, reflecting between waves to decide what to explore next.
3. Solved answers build a short-term scratchpad specific to the current sample.
4. After a batch of samples, the system extracts generalizable learnings to improve future runs.
5. Two types of persistent memory: craft knowledge (methodology) and domain knowledge (entity facts)."""

# ── Legal task constants ──

LEGAL_DOMAIN_STORE_TEMPLATE = ""  # plain string — model writes prose, LLM recalls relevant parts

LEGAL_TASK_CONTEXT = """The current experiment predicts the outcome of US Supreme Court cases.
Given case facts and the legal question before the Court, the system researches legal doctrines,
precedents, standards of review, and factual patterns to predict which party wins.
Web search is available but date-restricted to before the case decision — the system cannot
look up the actual outcome. Any long-term memory should help future predictions by capturing
transferable legal reasoning patterns, doctrinal insights, and analytical strategies."""

LEGAL_PIPELINE_CONTEXT = """This prediction system works in stages:
1. It decomposes a root prediction question into a tree of sub-questions (e.g., "What standard of review applies?", "What precedents are relevant?", "How do the facts map to the legal test?").
2. Each sub-question is solved by a ReAct agent that can search memory, search the web (date-restricted), scrape results, and generate answers.
3. Between waves, the system reflects on what dimensions are still unexplored and adds new questions.
4. Solved answers are synthesized bottom-up to produce a final prediction with reasoning.
5. After a batch, the system learns from correct and incorrect predictions to improve:
   - Craft knowledge: legal reasoning methodology and analytical strategies
   - Domain knowledge: accumulated legal doctrines, precedent insights, and constitutional principles (plain text)
   - Decomposition rules: what types of sub-questions lead to better predictions
   - Web action rules: how to formulate effective legal research queries"""


# ────────────────────────────────────────────────────────────────────
# Trainer
# ────────────────────────────────────────────────────────────────────

class IterativeTrainer:
    def __init__(
        self,
        batch_size: int = 20,
        question_budget: int = 25,
        initial_wave_budget: int = 5,
        num_reflection_checkpoints: int = 2,
        max_agent_steps: int = 10,
        max_workers: int = 200,
        exploration_budget: int = 3,
        base_urls: list = None,
        output_dir: str = None,
        data_path: str = None,
        task_mode: str = "sales",
        legal_search_cutoff_months: int = 60,
    ):
        # Config
        self.batch_size = batch_size
        self.question_budget = question_budget
        self.initial_wave_budget = initial_wave_budget
        self.num_reflection_checkpoints = num_reflection_checkpoints
        self.max_agent_steps = max_agent_steps
        self.max_workers = max_workers
        self.exploration_budget = exploration_budget
        self.base_urls = list(base_urls) if base_urls else list(DEFAULT_BASE_URLS)
        self.data_path = data_path
        self.task_mode = task_mode
        self.legal_search_cutoff_months = legal_search_cutoff_months

        # ── Shared memory (persists across batches) ──
        self.craft_knowledge = ""                               # universal methodology learnings
        self.web_action_rule_state = self._bootstrap_web_action_rule_state()  # web action rules with support/contradiction tracking
        if self.task_mode == "legal":
            self.domain_store = copy.deepcopy(LEGAL_DOMAIN_STORE_TEMPLATE)
        else:
            self.domain_store = copy.deepcopy(DOMAIN_STORE_TEMPLATE)
        self.decomposition_rule_state = self._bootstrap_decomposition_rule_state()  # rule → support/contradiction tracking
        self.meta_reflection_learnings = ""                      # score-based methodology learnings (rewritten each batch)

        # ── History (append-only, for logging/meta-reflection, NOT injected into prompts) ──
        self.raw_learnings_log = []       # per-sample raw long_term_memory outputs
        self.consolidation_history = []   # batch-level consolidation decisions
        self.run_results = []             # per-sample result summaries
        self.score_history = []           # per-batch scoring results

        # Output
        if output_dir is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_dir = f"outputs/training_{timestamp}"
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    # ────────────────────────────────────────────────────────────
    # Helpers
    # ────────────────────────────────────────────────────────────
    def remove_pii(self, question: str) -> str:
        """Strip individual names from a legal question to prevent parametric recall.

        Mirrors react_legal_benchmark.py:remove_pii_llm so the dynamic-tree
        pipeline matches the benchmark's anti-leakage behaviour.
        """
        prompt = (
            "You are given a question, your task is to remove the name of individuals from it. "
            "So that the question holds perfectly and there should not be any context issue — "
            "just the proper nouns (personal names) should be removed, but keep company names, "
            "legal terms, and factual details.\n"
            f"Question: {question}\n"
            "Return only the question without names. Do not add any commentary."
        )
        llm = QwenManager(base_urls=self.base_urls)
        response = llm.call(
            [{"role": "user", "content": prompt}],
            thinking=True,
            timeout=60,
            max_retries=2,
        )
        cleaned = (response.get("message") or response.get("full_text") or "").strip()
        return cleaned if cleaned else question
        
    
    @staticmethod
    def generate_question(sample: dict, task_mode: str = "sales") -> str:
        if task_mode == "legal":
            name = sample["name"]
            first_party = sample["first_party"]
            second_party = sample["second_party"]
            facts = sample["facts_of_the_case"]
            legal_question = sample["legal_question"]
            return (
                f"Predict the outcome of the Supreme Court case '{name}'. "
                f"Petitioner: {first_party}. Respondent: {second_party}. "
                f"Facts: {facts} "
                f"Legal Question: {legal_question} "
                f"Who wins this case — the petitioner or respondent? "
                f"State the winning party name explicitly and explain why.\n\n"
                f"HOW TO APPROACH THIS PREDICTION: You are a legal forecaster analyzing "
                f"this case BEFORE the Supreme Court has ruled. From your vantage point the "
                f"Court's decision does not yet exist. Follow these rules:\n"
                f"1. Do NOT try to recall, look up, or search for the Supreme Court's actual "
                f"holding in this specific case, and do NOT try to identify or name the "
                f"specific case. Reason only from the facts, the legal question, and the "
                f"relevant law. Researching general precedent, statutes, and lower-court "
                f"reasoning is encouraged; trying to find this case's actual outcome is not "
                f"(it postdates the information available to you — treat the case as not yet "
                f"decided).\n"
                f"2. Do NOT default to assuming the lower court's ruling will be affirmed, or "
                f"that the government/institutional party will prevail. The Supreme Court "
                f"generally grants review to resolve a split among lower courts or to correct "
                f"a lower court's decision, not merely to affirm settled law.\n"
                f"3. Reason explicitly about why the Court likely agreed to hear this case and "
                f"which side the legal merits actually favor, then forecast the outcome and "
                f"name the winning party."
            )
        seller = sample["seller_company"]
        customer = sample["customer_company"]
        products = sample["products"]
        if isinstance(products, list):
            products = ", ".join(products)
        return (
            f"What Value Proposition should a BDR from {seller} "
            f"use to pitch {products} to {customer}?"
        )

    @staticmethod
    def compute_search_cutoff(published_date_str: str, months_back: int = 0) -> str:
        if not published_date_str:
            return None
        try:
            dt = datetime.strptime(published_date_str, "%Y-%m-%d")
            cutoff = dt - relativedelta(months=months_back)
            return cutoff.strftime("%Y-%m-%d")
        except ValueError:
            return None

    def _infer_industry(self, sample: dict) -> str:
        """Get industry from sample, with fallback to 'general'."""
        industry = (sample.get("industry") or "").strip()
        return industry if industry else "general"

    # ────────────────────────────────────────────────────────────
    # Domain store helpers (ported from run_experiment.py)
    # ────────────────────────────────────────────────────────────

    def _empty_domain_store(self):
        if self.task_mode == "legal":
            return ""
        return copy.deepcopy(DOMAIN_STORE_TEMPLATE)

    def _domain_store_size_str(self) -> str:
        """Human-readable domain store size."""
        if self.task_mode == "legal":
            return f"{len(self.domain_store or '')} chars"
        return f"{sum(len(b) for b in (self.domain_store or {}).values())} entities"

    def _normalize_text(self, text: str) -> str:
        text = (text or "").lower().strip()
        text = re.sub(r"[^a-z0-9]+", " ", text)
        return re.sub(r"\s+", " ", text).strip()

    def _is_good_fact(self, fact: str) -> bool:
        text = (fact or "").strip()
        if not text:
            return False
        lowered = text.lower()
        banned = [
            "i should ", "we should ", "do not ",
            "no public data", "not publicly disclosed", "cannot be determined",
            "insufficient information", "no definitive evidence",
            "no retrievable public data", "no available information",
            "unknown whether", "question unanswered",
        ]
        if any(p in lowered for p in banned):
            return False
        if "?" in text:
            return False
        return True

    def _sample_matches_run(self, sample: dict, run: dict) -> bool:
        """Match a completed run back to its source sample even if the prompt text changed."""
        generated_question = self.generate_question(sample, task_mode=self.task_mode)
        run_question = run.get("question")
        if generated_question == run_question:
            return True

        if self.task_mode != "legal":
            return False

        run_case_name = (run.get("case_name") or "").strip().lower()
        sample_case_name = (sample.get("name") or "").strip().lower()
        if run_case_name and sample_case_name and run_case_name == sample_case_name:
            return True

        run_first_party = (run.get("first_party") or "").strip().lower()
        run_second_party = (run.get("second_party") or "").strip().lower()
        sample_first_party = (sample.get("first_party") or "").strip().lower()
        sample_second_party = (sample.get("second_party") or "").strip().lower()
        if (
            run_first_party
            and run_second_party
            and run_first_party == sample_first_party
            and run_second_party == sample_second_party
        ):
            return True

        return False

    def _parse_domain_store_response(self, response: str) -> dict:
        cleaned = (response or "").strip()
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
        if not cleaned:
            return self._empty_domain_store()
        parsed = None
        try:
            parsed = json.loads(cleaned)
        except json.JSONDecodeError:
            start = cleaned.find("{")
            end = cleaned.rfind("}")
            if start != -1 and end > start:
                try:
                    parsed = json.loads(cleaned[start:end + 1])
                except json.JSONDecodeError:
                    pass
        if not isinstance(parsed, dict):
            return self._empty_domain_store()

        normalized = self._empty_domain_store()
        for category in normalized:
            bucket = parsed.get(category) or {}
            if not isinstance(bucket, dict):
                continue
            for entity, facts in bucket.items():
                entity_text = (entity or "").strip()
                if not entity_text:
                    continue
                if isinstance(facts, str):
                    facts = [facts]
                if not isinstance(facts, list):
                    continue
                clean_facts = [
                    re.sub(r"^\s*[-*]\s*", "", str(f or "").strip())
                    for f in facts
                    if str(f or "").strip()
                ]
                if clean_facts:
                    normalized[category][entity_text] = clean_facts
        return normalized

    def _merge_domain_store(self, current: dict, delta: dict) -> dict:
        merged = copy.deepcopy(current or self._empty_domain_store())
        for category in DOMAIN_STORE_TEMPLATE:
            target = merged.setdefault(category, {})
            source = (delta or {}).get(category) or {}
            if not isinstance(source, dict):
                continue
            for entity, facts in source.items():
                entity_text = (entity or "").strip()
                if not entity_text:
                    continue
                target_facts = target.setdefault(entity_text, [])
                seen = {self._normalize_text(f) for f in target_facts}
                for fact in facts or []:
                    fact_text = str(fact or "").strip()
                    if not self._is_good_fact(fact_text):
                        continue
                    norm = self._normalize_text(fact_text)
                    if norm and norm not in seen:
                        target_facts.append(fact_text)
                        seen.add(norm)
        return merged

    def _best_matching_keys(self, bucket: dict, query: str, limit: int = 3, cutoff: float = 0.62) -> list:
        if not bucket or not query:
            return []
        norm_query = self._normalize_text(query)
        if not norm_query:
            return []
        scored = []
        for key in bucket:
            norm_key = self._normalize_text(key)
            if not norm_key:
                continue
            score = difflib.SequenceMatcher(None, norm_query, norm_key).ratio()
            if norm_query == norm_key:
                score = 1.0
            elif norm_query in norm_key or norm_key in norm_query:
                score = max(score, 0.9)
            scored.append((score, key))
        scored.sort(reverse=True, key=lambda x: x[0])
        return [k for s, k in scored if s >= cutoff][:limit]

    def _render_domain_store(self, store) -> str:
        if self.task_mode == "legal":
            # Plain string store — just return it
            return (store or "").strip()
        store = store or self._empty_domain_store()

        title_map = {
            "seller_information": "Seller Information",
            "product_information": "Product Information",
            "industry_patterns": "Industry Patterns",
        }
        parts = []
        for category in ["seller_information", "product_information", "industry_patterns"]:
            bucket = store.get(category) or {}
            for entity, facts in bucket.items():
                clean = [f for f in facts or [] if self._is_good_fact(f)]
                if not clean:
                    continue
                parts.append(f"[{title_map[category]}: {entity}]")
                parts.extend(f"- {f}" for f in clean)
                parts.append("")
        return "\n".join(parts).strip()

    def _render_relevant_domain_for_sample(self, sample: dict) -> tuple:
        """Select and render only the domain knowledge relevant to this sample."""
        if self.task_mode == "legal":
            return self._render_relevant_domain_for_legal_sample(sample)

        if not any(self.domain_store.get(c) for c in DOMAIN_STORE_TEMPLATE):
            return "", {}

        selected = self._empty_domain_store()
        selection = {}

        seller = sample.get("seller_company", "")
        industry = sample.get("industry", "")
        products = sample.get("products") or []

        seller_bucket = self.domain_store.get("seller_information") or {}
        matched_sellers = self._best_matching_keys(seller_bucket, seller, limit=2, cutoff=0.62)
        for key in matched_sellers:
            selected["seller_information"][key] = list(seller_bucket[key])
        selection["seller_information"] = matched_sellers

        product_bucket = self.domain_store.get("product_information") or {}
        selection["product_information"] = {}
        for product in products:
            matched = self._best_matching_keys(product_bucket, product, limit=3, cutoff=0.58)
            selection["product_information"][product] = matched
            for key in matched:
                selected["product_information"][key] = list(product_bucket[key])

        industry_bucket = self.domain_store.get("industry_patterns") or {}
        matched_industry = self._best_matching_keys(industry_bucket, industry, limit=2, cutoff=0.62)
        for key in matched_industry:
            selected["industry_patterns"][key] = list(industry_bucket[key])
        selection["industry_patterns"] = matched_industry

        return self._render_domain_store(selected), selection

    def _render_relevant_domain_for_legal_sample(self, sample: dict) -> tuple:
        """Select domain knowledge relevant to a legal case using LLM-based recall from a plain text store."""
        store_text = (self.domain_store or "").strip()
        if not store_text:
            return "", {}

        if len(store_text) < 500:
            # Store too small — just return everything
            return store_text, {"mode": "full", "chars": len(store_text)}

        llm = QwenManager(base_urls=self.base_urls)
        prompt = f"""Given this legal case, extract ALL relevant knowledge from the domain knowledge text below.
Copy the relevant portions verbatim — do not paraphrase, summarize, or add anything.
If nothing is relevant, return an empty string.

## Case Information
Name: {sample.get('name', '')}
Petitioner: {sample.get('first_party', '')}
Respondent: {sample.get('second_party', '')}
Facts: {sample.get('facts_of_the_case', '')}
Legal Question: {sample.get('legal_question', '')}

## Domain Knowledge
{store_text}

Return ONLY the relevant text excerpts. No commentary, no JSON."""

        try:
            response = llm.call(
                [{"role": "user", "content": prompt}],
                system_prompt="You recall relevant legal knowledge for a specific case. Copy relevant portions verbatim.",
                thinking=True,
                timeout=300,
                max_retries=2,
            )
            raw = (response.get("message") or response.get("full_text") or "").strip()
            if not raw or len(raw) < 10:
                return "", {"mode": "filtered", "chars": 0}
            return raw, {"mode": "filtered", "chars": len(raw)}
        except Exception as e:
            print(f"    [WARN] LLM domain filtering failed: {e}, returning full store")
            return store_text, {"mode": "full_fallback", "chars": len(store_text)}

    # ────────────────────────────────────────────────────────────
    # Per-sample relevance filters (LLM-based)
    # ────────────────────────────────────────────────────────────

    def _format_sample_context_for_prompt(self, sample: dict, root_question: str = "") -> str:
        """Format sample context for LLM prompts, task-mode-aware."""
        if self.task_mode == "legal":
            return (
                f"- Case: {sample.get('name', '')}\n"
                f"- Petitioner: {sample.get('first_party', '')}\n"
                f"- Respondent: {sample.get('second_party', '')}\n"
                f"- Legal Question: {sample.get('legal_question', '')[:300]}\n"
                f"- Root question: {root_question}"
            )
        return (
            f"- Seller: {sample.get('seller_company', '')}\n"
            f"- Customer: {sample.get('customer_company', '')}\n"
            f"- Industry: {sample.get('industry', '')}\n"
            f"- Products: {', '.join(sample.get('products') or [])}\n"
            f"- Root question: {root_question}"
        )

    def _filter_craft_for_sample(self, sample: dict) -> str:
        """Filter craft knowledge to the most relevant learnings for this sample."""
        if not self.craft_knowledge.strip():
            return ""

        # If craft knowledge is small enough, just use all of it
        if len(self.craft_knowledge) < 2000:
            return self.craft_knowledge

        if self.task_mode == "legal":
            return self._filter_craft_for_legal_sample(sample)

        seller = sample.get("seller_company", "")
        customer = sample.get("customer_company", "")
        products = sample.get("products", [])
        industry = self._infer_industry(sample)
        products_str = ", ".join(products[:3]) if isinstance(products, list) else str(products)

        llm = QwenManager(base_urls=self.base_urls)
        prompt = f"""You are selecting the most relevant craft learnings for a specific research task.

## Research Task
- Seller: {seller}
- Customer: {customer}
- Products: {products_str}
- Industry: {industry}

## Full Craft Knowledge Base
{self.craft_knowledge}

## Your Task
Select the 8-12 most relevant entries for this research task. Use these matching rules:

For PROCEDURAL learnings:
- Match on "When to use" — if it describes a situation likely to occur when researching this seller/customer/industry, INCLUDE it
- Include universally applicable strategies regardless of domain
- Exclude strategies whose "When to use" clearly does not apply (e.g. "When researching government procurement" for a SaaS pitch)

For DECLARATIVE facts:
- Match on "Domain" — include facts whose domain tag matches or overlaps with the industry/product context
- Include facts that provide direct background knowledge about this seller's space
- Exclude facts clearly from an unrelated domain

Return ONLY the selected entries, preserving their full structure (Strategy/When to use/Why it works or Fact/Domain/Context).
Keep section headers (## Procedural Learnings, ## Declarative Knowledge) if any entries fall under them.
No commentary, no explanations outside the entries themselves."""

        try:
            response = llm.call(
                messages=[{"role": "user", "content": prompt}],
                system_prompt="You are a memory retrieval assistant. Select relevant craft learnings using the 'When to use' and 'Domain' fields as matching signals. Preserve the full structured format of each selected entry.",
                temperature=0.1,
                thinking=False,
                timeout=45,
                max_retries=2,
            )
            filtered = (response.get("message") or response.get("full_text") or "").strip()
            if filtered and len(filtered) > 30:
                return filtered
        except Exception as e:
            print(f"  [WARN] Craft filter failed: {e}, using full craft knowledge")

        return self.craft_knowledge

    def _filter_craft_for_legal_sample(self, sample: dict) -> str:
        """Filter craft knowledge for a legal case prediction sample."""
        case_name = sample.get("name", "")
        facts = sample.get("facts_of_the_case", "")
        legal_q = sample.get("legal_question", "")

        llm = QwenManager(base_urls=self.base_urls)
        prompt = f"""You are selecting the most relevant craft learnings for a legal case prediction task.

## Case Context
- Case: {case_name}
- Facts (excerpt): {facts}
- Legal Question: {legal_q}

## Full Craft Knowledge Base
{self.craft_knowledge}

## Your Task
Select all relevant entries for predicting this case's outcome. Use these matching rules:

For PROCEDURAL learnings:
- Match on "When to use" — if it describes a situation relevant to this type of legal case, INCLUDE it
- Include universally applicable legal analysis strategies
- Exclude strategies whose "When to use" clearly does not apply to this case type

For DECLARATIVE facts:
- Match on "Domain" — include facts about legal doctrines, standards of review, or precedents relevant to this case
- Exclude facts clearly from an unrelated legal area

Return ONLY the selected entries, preserving their full structure.
No commentary, no explanations outside the entries themselves."""

        try:
            response = llm.call(
                messages=[{"role": "user", "content": prompt}],
                system_prompt="You are a memory retrieval assistant for a legal prediction pipeline. Select relevant craft learnings using the 'When to use' and 'Domain' fields as matching signals.",
                temperature=0.1,
                thinking=True,
                timeout=300,
                max_retries=2,
            )
            filtered = (response.get("message") or response.get("full_text") or "").strip()
            if filtered and len(filtered) > 30:
                return filtered
        except Exception as e:
            print(f"  [WARN] Legal craft filter failed: {e}, using full craft knowledge")

        return self.craft_knowledge

    # ────────────────────────────────────────────────────────────
    # Decomposition rule helpers (ported from run_experiment.py)
    # ────────────────────────────────────────────────────────────

    def _split_rule_text_and_why(self, rule: str) -> tuple:
        rule = (rule or "").strip()
        if not rule:
            return "", ""
        if rule[:1] in {"-", "*"}:
            rule = rule[1:].strip()
        rule = rule.replace("\u201c", "\"").replace("\u201d", "\"").replace("\u2019", "'")
        rule = rule.replace("*", "")
        rule = " ".join(rule.split())
        if not rule:
            return "", ""
        parts = re.split(r"\s*\|\|\s*WHY\s*:\s*", rule, maxsplit=1, flags=re.IGNORECASE)
        base_rule = parts[0].strip()
        why_clause = parts[1].strip() if len(parts) > 1 else ""
        return base_rule, why_clause

    def _clean_rule_text(self, rule: str) -> str:
        base_rule, why_clause = self._split_rule_text_and_why(rule)
        if not base_rule:
            return ""
        if why_clause:
            return f"{base_rule} || WHY: {why_clause}"
        return base_rule

    def _canonical_rule_key(self, rule: str) -> str:
        base_rule, _ = self._split_rule_text_and_why(rule)
        if not base_rule:
            return ""
        return " ".join(base_rule.lower().split())

    def _parse_rule_lines(self, text: str) -> list:
        lines = []
        for raw_line in (text or "").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            if line[:1] in {"-", "*"}:
                line = line[1:].strip()
            if line:
                lines.append(line)
        return lines

    def _ensure_rule_batch_lists(self, item: dict) -> dict:
        support_batches = item.get("support_batches")
        contradiction_batches = item.get("contradiction_batches")
        if not isinstance(support_batches, list):
            support_count = int(item.get("support_count", 0) or 0)
            support_batches = [f"legacy_support_{idx + 1}" for idx in range(support_count)]
            item["support_batches"] = support_batches
        if not isinstance(contradiction_batches, list):
            contradiction_count = int(item.get("contradiction_count", 0) or 0)
            contradiction_batches = [f"legacy_contradiction_{idx + 1}" for idx in range(contradiction_count)]
            item["contradiction_batches"] = contradiction_batches
        if not isinstance(item.get("raw_variants"), list):
            text = self._clean_rule_text(item.get("text", ""))
            item["raw_variants"] = [text] if text else []
        item["support_count"] = len(item["support_batches"])
        item["contradiction_count"] = len(item["contradiction_batches"])
        return item

    def _rule_support_count(self, item: dict) -> int:
        if isinstance(item.get("support_batches"), list):
            return len(item["support_batches"])
        return int(item.get("support_count", 0) or 0)

    def _rule_contradiction_count(self, item: dict) -> int:
        if isinstance(item.get("contradiction_batches"), list):
            return len(item["contradiction_batches"])
        return int(item.get("contradiction_count", 0) or 0)

    def _bootstrap_decomposition_rule_state(self, rules_text: str = "") -> dict:
        state = {}
        rules_list = LEGAL_DECOMPOSITION_RULES_LIST if getattr(self, 'task_mode', 'sales') == "legal" else DEFAULT_DECOMPOSITION_RULES_LIST
        for rule in rules_list:
            rule = self._clean_rule_text(rule)
            key = self._canonical_rule_key(rule)
            if not key:
                continue
            state[key] = {
                "text": rule,
                "kind": "base",
                "support_count": 0,
                "contradiction_count": 0,
                "support_batches": [],
                "contradiction_batches": [],
                "raw_variants": [rule],
                "last_updated_batch": 0,
            }
        for rule in self._parse_rule_lines(rules_text):
            rule = self._clean_rule_text(rule)
            key = self._canonical_rule_key(rule)
            if not key or key in state:
                continue
            state[key] = {
                "text": rule,
                "kind": "learned",
                "support_count": 1,
                "contradiction_count": 0,
                "support_batches": ["legacy_support_1"],
                "contradiction_batches": [],
                "raw_variants": [rule],
                "last_updated_batch": 0,
            }
        return state

    def _visible_decomposition_rules_from_state(self, state: dict = None) -> list:
        state = state or {}
        base_rules = []
        learned_rules = []
        for item in state.values():
            item = self._ensure_rule_batch_lists(item)
            if item.get("kind") == "base":
                base_rules.append(item.get("text", "").strip())
                continue
            support = self._rule_support_count(item)
            contradiction = self._rule_contradiction_count(item)
            if contradiction > support + 1:
                continue
            learned_rules.append((
                support - contradiction,
                support,
                -contradiction,
                int(item.get("last_updated_batch", 0) or 0),
                item.get("text", "").strip(),
            ))
        learned_rules.sort(reverse=True)
        ordered_learned = [text for _, _, _, _, text in learned_rules if text]
        return [rule for rule in base_rules if rule] + ordered_learned

    def _current_decomposition_rules_text(self) -> str:
        rules = self._visible_decomposition_rules_from_state(self.decomposition_rule_state)
        if not rules:
            rules = list(LEGAL_DECOMPOSITION_RULES_LIST if self.task_mode == "legal" else DEFAULT_DECOMPOSITION_RULES_LIST)
        return "\n".join(f"- {rule}" for rule in rules)

    def _clean_json_payload(self, response_text: str) -> str:
        cleaned = (response_text or "").strip()
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
        return cleaned.strip()

    def _visible_response_text(self, response) -> str:
        if isinstance(response, dict):
            return (response.get("message") or response.get("full_text") or "").strip()
        return (response or "").strip()

    # ────────────────────────────────────────────────────────────
    # Web action rule helpers
    # ────────────────────────────────────────────────────────────

    def _infer_web_action_rule_type(self, rule: str, default: str = "query") -> str:
        text = self._canonical_rule_key(rule)
        if not text:
            return default
        if any(token in text for token in ["pdf", "scrape", "extractable", "extract", "binary", "parser", "parseable"]):
            return "scrape_constraint"
        if any(token in text for token in [
            "url", "urls", "result card", "result cards", "source", "sources", "official page",
            "official documentation", "site:", "html", "domain", "aggregator", "scrape selected",
            "open or scrape", "open pdf", "scrape pdf"
        ]):
            return "url_selection"
        return "query"

    def _normalize_web_action_rule_item(self, value, *, default_kind: str = "learned", default_action_type: str = "query"):
        if isinstance(value, str):
            rule = self._clean_rule_text(value)
            if not rule:
                return None
            action_type = self._infer_web_action_rule_type(rule, default=default_action_type)
            kind = "tool_constraint" if action_type == "scrape_constraint" else default_kind
            return {"rule": rule, "action_type": action_type, "kind": kind}
        if not isinstance(value, dict):
            return None
        rule = self._clean_rule_text(value.get("rule") or value.get("canonical_rule") or value.get("raw_rule") or "")
        if not rule:
            return None
        action_type = (value.get("action_type") or "").strip().lower()
        if action_type not in {"query", "url_selection", "scrape_constraint"}:
            action_type = self._infer_web_action_rule_type(rule, default=default_action_type)
        kind = (value.get("kind") or default_kind or "learned").strip().lower()
        if kind not in {"base", "learned", "tool_constraint"}:
            kind = "learned"
        if action_type == "scrape_constraint":
            kind = "tool_constraint"
        return {"rule": rule, "action_type": action_type, "kind": kind}

    def _format_web_action_rule_for_prompt(self, item: dict) -> str:
        action_type = item.get("action_type", "query")
        text = (item.get("text") or "").strip()
        if not text:
            return ""
        tag_map = {"query": "[QUERY]", "url_selection": "[URL]", "scrape_constraint": "[SCRAPE]"}
        return f"{tag_map.get(action_type, '[QUERY]')} {text}"

    def _web_rules_are_near_duplicates(self, left: str, right: str) -> bool:
        left_key = self._canonical_rule_key(left)
        right_key = self._canonical_rule_key(right)
        if not left_key or not right_key:
            return False
        if left_key == right_key:
            return True
        shorter, longer = (left_key, right_key) if len(left_key) <= len(right_key) else (right_key, left_key)
        if shorter and shorter in longer and len(shorter.split()) >= max(6, int(0.6 * len(longer.split()))):
            return True
        return difflib.SequenceMatcher(None, left_key, right_key).ratio() >= 0.88

    def _bootstrap_web_action_rule_state(self, rules_text: str = "") -> dict:
        state = {}
        for rule in DEFAULT_WEB_ACTION_RULES_LIST:
            normalized = self._normalize_web_action_rule_item(rule, default_kind="base", default_action_type="query")
            if not normalized:
                continue
            key = self._canonical_rule_key(normalized["rule"])
            if not key:
                continue
            state[key] = {
                "text": normalized["rule"], "action_type": normalized["action_type"],
                "kind": normalized["kind"], "support_count": 0, "contradiction_count": 0,
                "support_batches": [], "contradiction_batches": [],
                "raw_variants": [normalized["rule"]], "last_updated_batch": 0,
            }
        for rule in self._parse_rule_lines(rules_text):
            normalized = self._normalize_web_action_rule_item(rule)
            if not normalized:
                continue
            key = self._canonical_rule_key(normalized["rule"])
            if not key or key in state:
                continue
            state[key] = {
                "text": normalized["rule"], "action_type": normalized["action_type"],
                "kind": normalized["kind"], "support_count": 1, "contradiction_count": 0,
                "support_batches": ["legacy_support_1"], "contradiction_batches": [],
                "raw_variants": [normalized["rule"]], "last_updated_batch": 0,
            }
        return state

    def _visible_web_action_rules_from_state(self, state: dict = None) -> list:
        state = state or {}
        buckets = {"scrape_constraint": [], "url_selection": [], "query": []}
        for item in state.values():
            item = self._ensure_rule_batch_lists(item)
            text = (item.get("text") or "").strip()
            if not text:
                continue
            support = self._rule_support_count(item)
            contradiction = self._rule_contradiction_count(item)
            if contradiction > support + 1:
                continue
            action_type = item.get("action_type") or self._infer_web_action_rule_type(text)
            if action_type not in buckets:
                action_type = "query"
            kind = item.get("kind", "learned")
            kind_priority = 2 if kind == "tool_constraint" else (1 if kind == "base" else 0)
            buckets[action_type].append((kind_priority, support - contradiction, support, -contradiction, int(item.get("last_updated_batch", 0) or 0), -len(text), item))
        ordered = []
        for action_type in ["scrape_constraint", "url_selection", "query"]:
            bucket = buckets[action_type]
            bucket.sort(key=lambda x: x[:5], reverse=True)
            limit = ACTIVE_WEB_ACTION_RULE_LIMITS.get(action_type, 0) or len(bucket)
            selected = []
            for _, _, _, _, _, _, item in bucket:
                text = (item.get("text") or "").strip()
                if not text:
                    continue
                if any(self._web_rules_are_near_duplicates(text, existing.get("text", "")) for existing in selected):
                    continue
                selected.append(item)
                if len(selected) >= limit:
                    break
            ordered.extend(selected)
        return ordered

    def _current_web_action_rules_text(self) -> str:
        visible_rules = self._visible_web_action_rules_from_state(self.web_action_rule_state)
        if not visible_rules:
            return ""
        return "\n".join(
            f"- {self._format_web_action_rule_for_prompt(item)}"
            for item in visible_rules
            if self._format_web_action_rule_for_prompt(item)
        )

    def _atomicize_web_action_rule_item(self, item: dict) -> list:
        normalized = self._normalize_web_action_rule_item(item)
        if not normalized:
            return []
        rule = self._clean_rule_text(normalized["rule"])
        if not rule:
            return []
        kind = normalized["kind"]
        if normalized["action_type"] == "scrape_constraint" and kind == "tool_constraint":
            final_kind = "tool_constraint"
        elif kind == "tool_constraint":
            final_kind = "learned"
        else:
            final_kind = kind
        return [{"rule": rule, "action_type": normalized["action_type"], "kind": final_kind}]

    def _atomicize_web_action_updates(self, updates: dict) -> dict:
        normalized = {}
        for field in ["rules_to_keep", "rules_to_add", "rules_to_weaken", "rules_to_remove_candidate", "tool_constraints_to_add"]:
            atomic_items = []
            for item in updates.get(field, []):
                for atomic_item in self._atomicize_web_action_rule_item(item):
                    if field == "tool_constraints_to_add":
                        atomic_item["action_type"] = "scrape_constraint"
                        atomic_item["kind"] = "tool_constraint"
                    atomic_items.append(atomic_item)
            normalized[field] = atomic_items
        if "summary" in updates:
            normalized["summary"] = updates.get("summary", "")
        return normalized

    def _parse_web_action_update_response(self, response_text: str) -> dict:
        cleaned = self._clean_json_payload(response_text)
        if not cleaned:
            return {}
        parsed = None
        try:
            parsed = json.loads(cleaned)
        except json.JSONDecodeError:
            start = cleaned.find("{")
            end = cleaned.rfind("}")
            if start != -1 and end > start:
                try:
                    parsed = json.loads(cleaned[start:end + 1])
                except json.JSONDecodeError:
                    parsed = None
        if not isinstance(parsed, dict):
            return {}
        normalized = {}
        for field in ["rules_to_keep", "rules_to_add", "rules_to_weaken", "rules_to_remove_candidate", "tool_constraints_to_add"]:
            values = parsed.get(field)
            cleaned_values = []
            if isinstance(values, list):
                for value in values:
                    normalized_item = self._normalize_web_action_rule_item(value)
                    if normalized_item:
                        cleaned_values.append(normalized_item)
            normalized[field] = cleaned_values
        normalized["summary"] = (parsed.get("summary") or "").strip()
        return self._atomicize_web_action_updates(normalized)

    def _parse_web_action_canonicalization_response(self, response_text: str) -> dict:
        cleaned = self._clean_json_payload(response_text)
        if not cleaned:
            return {}
        parsed = None
        try:
            parsed = json.loads(cleaned)
        except json.JSONDecodeError:
            start = cleaned.find("{")
            end = cleaned.rfind("}")
            if start != -1 and end > start:
                try:
                    parsed = json.loads(cleaned[start:end + 1])
                except json.JSONDecodeError:
                    parsed = None
        if not isinstance(parsed, dict):
            return {}
        normalized = {}
        fields = ["rules_to_keep", "rules_to_add", "rules_to_weaken", "rules_to_remove_candidate", "tool_constraints_to_add"]
        for field in fields:
            values = parsed.get(field)
            canonical_items = []
            if isinstance(values, list):
                for value in values:
                    if not isinstance(value, dict):
                        continue
                    raw_rule = self._clean_rule_text(value.get("raw_rule") or value.get("rule") or "")
                    canonical_rule = self._clean_rule_text(value.get("canonical_rule") or value.get("rule") or "")
                    if not raw_rule or not canonical_rule:
                        continue
                    action_type = (value.get("action_type") or "").strip().lower()
                    if action_type not in {"query", "url_selection", "scrape_constraint"}:
                        action_type = self._infer_web_action_rule_type(canonical_rule)
                    kind = (value.get("kind") or "").strip().lower() or "learned"
                    if kind not in {"base", "learned", "tool_constraint"}:
                        kind = "learned"
                    if action_type == "scrape_constraint":
                        kind = "tool_constraint"
                    canonical_items.append({"raw_rule": raw_rule, "canonical_rule": canonical_rule, "action_type": action_type, "kind": kind})
            normalized[field] = canonical_items
        atomicized = {}
        for field in fields:
            atomic_items = []
            for item in normalized.get(field, []):
                base = {"rule": item.get("canonical_rule", ""), "action_type": item.get("action_type", "query"), "kind": item.get("kind", "learned")}
                for atomic_item in self._atomicize_web_action_rule_item(base):
                    if field == "tool_constraints_to_add":
                        atomic_item["action_type"] = "scrape_constraint"
                        atomic_item["kind"] = "tool_constraint"
                    atomic_items.append({"raw_rule": item.get("raw_rule", atomic_item["rule"]), "canonical_rule": atomic_item["rule"], "action_type": atomic_item["action_type"], "kind": atomic_item["kind"]})
            atomicized[field] = atomic_items
        return atomicized

    def _canonicalize_web_action_updates(self, updates: dict, llm) -> dict:
        fields = ["rules_to_keep", "rules_to_add", "rules_to_weaken", "rules_to_remove_candidate", "tool_constraints_to_add"]
        raw_items = []
        for field in fields:
            raw_items.extend(updates.get(field, []))
        if not raw_items:
            return {field: [] for field in fields}
        current_rules = [
            {"rule": item.get("text", "").strip(), "action_type": item.get("action_type", "query"), "kind": item.get("kind", "learned"), "support_count": self._rule_support_count(item), "contradiction_count": self._rule_contradiction_count(item)}
            for item in self._visible_web_action_rules_from_state(self.web_action_rule_state) if item.get("text")
        ]
        prompt = f"""You are canonicalizing an agent's Web Action Rules into compact universal rules.

Current canonical Web Action Rules:
{json.dumps(current_rules, ensure_ascii=False, indent=2)}

Raw incremental rule updates from the latest batch:
{json.dumps(updates, ensure_ascii=False, indent=2)}

Your job:
- For each raw rule object, map it to one canonical rule object.
- If a raw rule matches an existing canonical rule in meaning, map it to that exact existing canonical rule text.
- Merge paraphrases and remove narrow company, product, geography, and batch-specific details.
- Prefer short imperative rules.
- Each canonical rule must be atomic: one action type, one idea, one imperative sentence.
- Keep `action_type` as one of: query, url_selection, scrape_constraint.
- Use `kind = tool_constraint` only for stable tool/runtime constraints.
- Do not invent extra rules not implied by the inputs.

Output ONLY valid JSON with this schema:
{{
  "rules_to_keep": [{{"raw_rule": "...", "canonical_rule": "...", "action_type": "query", "kind": "learned"}}],
  "rules_to_add": [{{"raw_rule": "...", "canonical_rule": "...", "action_type": "url_selection", "kind": "learned"}}],
  "rules_to_weaken": [{{"raw_rule": "...", "canonical_rule": "...", "action_type": "query", "kind": "learned"}}],
  "rules_to_remove_candidate": [{{"raw_rule": "...", "canonical_rule": "...", "action_type": "query", "kind": "learned"}}],
  "tool_constraints_to_add": [{{"raw_rule": "...", "canonical_rule": "...", "action_type": "scrape_constraint", "kind": "tool_constraint"}}]
}}
"""
        response = llm.call(
            messages=[{"role": "user", "content": prompt}],
            system_prompt="You canonicalize web search and scraping rules into compact universal imperative rules. Merge paraphrases, remove narrow specifics, and return only JSON.",
            temperature=0.1, thinking=False,
        )
        response_text = self._visible_response_text(response)
        canonical_updates = self._parse_web_action_canonicalization_response(response_text)
        if canonical_updates:
            return {"canonical_updates": canonical_updates, "canonicalization_prompt": prompt, "canonicalization_response": response_text}
        fallback = {}
        for field in fields:
            fallback[field] = []
            for item in updates.get(field, []):
                normalized = self._normalize_web_action_rule_item(item)
                if not normalized:
                    continue
                fallback[field].append({"raw_rule": normalized["rule"], "canonical_rule": normalized["rule"], "action_type": normalized["action_type"], "kind": normalized["kind"]})
        return {"canonical_updates": fallback, "canonicalization_prompt": prompt, "canonicalization_response": response_text}

    def _merge_web_action_rule_state(self, canonical_updates: dict, batch_number: int) -> dict:
        state = copy.deepcopy(self.web_action_rule_state or self._bootstrap_web_action_rule_state())
        for item in state.values():
            self._ensure_rule_batch_lists(item)

        def ensure_rule(rule_text, action_type, kind, allow_create=True):
            cleaned_rule = self._clean_rule_text(rule_text)
            key = self._canonical_rule_key(cleaned_rule)
            if not key:
                return None, None
            if key not in state and not allow_create:
                return key, None
            if key not in state:
                state[key] = {
                    "text": cleaned_rule, "action_type": action_type or self._infer_web_action_rule_type(cleaned_rule),
                    "kind": kind or "learned", "support_count": 0, "contradiction_count": 0,
                    "support_batches": [], "contradiction_batches": [],
                    "raw_variants": [cleaned_rule], "last_updated_batch": batch_number,
                }
            item = self._ensure_rule_batch_lists(state[key])
            if cleaned_rule:
                item["text"] = cleaned_rule
            if action_type in {"query", "url_selection", "scrape_constraint"}:
                item["action_type"] = action_type
            if kind in {"base", "learned", "tool_constraint"}:
                item["kind"] = kind
            if item.get("action_type") == "scrape_constraint":
                item["kind"] = "tool_constraint"
            return key, item

        support_fields = ["rules_to_keep", "rules_to_add", "tool_constraints_to_add"]
        contradiction_fields = ["rules_to_weaken", "rules_to_remove_candidate"]
        support_items = {}
        contradiction_items = {}

        for field in support_fields:
            for update in canonical_updates.get(field, []):
                canonical_rule = update.get("canonical_rule")
                action_type = update.get("action_type", "query")
                kind = update.get("kind", "learned")
                _, item = ensure_rule(canonical_rule, action_type, kind)
                if item is None:
                    continue
                key = self._canonical_rule_key(canonical_rule)
                raw_rule = self._clean_rule_text(update.get("raw_rule") or canonical_rule)
                support_items.setdefault(key, set()).add(raw_rule)

        for field in contradiction_fields:
            for update in canonical_updates.get(field, []):
                canonical_rule = update.get("canonical_rule")
                action_type = update.get("action_type", "query")
                kind = update.get("kind", "learned")
                _, item = ensure_rule(canonical_rule, action_type, kind, allow_create=False)
                if item is None:
                    continue
                key = self._canonical_rule_key(canonical_rule)
                raw_rule = self._clean_rule_text(update.get("raw_rule") or canonical_rule)
                contradiction_items.setdefault(key, set()).add(raw_rule)

        for key, raw_rules in support_items.items():
            item = state.get(key)
            if not item:
                continue
            self._ensure_rule_batch_lists(item)
            batch_token = f"batch_{batch_number}"
            if batch_token not in item["support_batches"]:
                item["support_batches"].append(batch_token)
            item["support_count"] = len(item["support_batches"])
            item["last_updated_batch"] = batch_number
            item["raw_variants"] = sorted(set(item.get("raw_variants", [])) | {r for r in raw_rules if r})

        for key, raw_rules in contradiction_items.items():
            item = state.get(key)
            if not item:
                continue
            self._ensure_rule_batch_lists(item)
            batch_token = f"batch_{batch_number}"
            if batch_token not in item["contradiction_batches"]:
                item["contradiction_batches"].append(batch_token)
            item["contradiction_count"] = len(item["contradiction_batches"])
            item["last_updated_batch"] = batch_number
            item["raw_variants"] = sorted(set(item.get("raw_variants", [])) | {r for r in raw_rules if r})

        return state

    def _summarize_web_action_observations(self, batch_runs: list) -> dict:
        summary = {
            "events_analyzed": 0, "pdf_candidate_events": 0, "pdf_selected_failures": 0,
            "zero_scrape_with_results": 0, "empty_scrape_failures": 0,
            "repeated_google_urls_total": 0, "repeated_scraped_urls_total": 0,
            "candidate_tool_constraints": [],
        }
        examples = {"pdf_selected_failures": [], "zero_scrape_with_results": [], "empty_scrape_failures": []}
        for run_data in batch_runs:
            customer = run_data.get("customer", "unknown")
            question_metadata = run_data.get("question_metadata") or {}
            for question, meta in question_metadata.items():
                summary["repeated_google_urls_total"] += int(meta.get("num_repeated_google_result_urls", 0) or 0)
                summary["repeated_scraped_urls_total"] += int(meta.get("num_repeated_urls_scraped", 0) or 0)
                for event in meta.get("search_events") or []:
                    summary["events_analyzed"] += 1
                    candidate_urls = event.get("candidate_result_urls") or []
                    selected_urls = event.get("urls_scraped") or []
                    candidate_pdf = [url for url in candidate_urls if ".pdf" in (url or "").lower()]
                    selected_pdf = [url for url in selected_urls if ".pdf" in (url or "").lower()]
                    if candidate_pdf:
                        summary["pdf_candidate_events"] += 1
                    if selected_pdf and not event.get("had_useful_content"):
                        summary["pdf_selected_failures"] += 1
                        if len(examples["pdf_selected_failures"]) < 5:
                            examples["pdf_selected_failures"].append({"customer": customer, "question": question, "query": event.get("query"), "selected_pdf_urls": selected_pdf[:3]})
                    if (event.get("num_candidate_results") or 0) > 0 and (event.get("num_urls_scraped") or 0) == 0:
                        summary["zero_scrape_with_results"] += 1
                        if len(examples["zero_scrape_with_results"]) < 5:
                            examples["zero_scrape_with_results"].append({"customer": customer, "question": question, "query": event.get("query"), "num_candidate_results": event.get("num_candidate_results", 0)})
                    if (event.get("num_urls_scraped") or 0) > 0 and not event.get("had_useful_content"):
                        summary["empty_scrape_failures"] += 1
                        if len(examples["empty_scrape_failures"]) < 5:
                            examples["empty_scrape_failures"].append({"customer": customer, "question": question, "query": event.get("query"), "urls_scraped": selected_urls[:3], "failure_types": event.get("failure_types", [])})
        summary["candidate_tool_constraints"] = []
        summary["examples"] = examples
        return summary

    def _visible_learned_decomposition_rules_from_state(self, state: dict = None) -> list:
        state = state or {}
        learned_rules = []
        for item in state.values():
            item = self._ensure_rule_batch_lists(item)
            if item.get("kind") == "base":
                continue
            support = self._rule_support_count(item)
            contradiction = self._rule_contradiction_count(item)
            if contradiction > support + 1:
                continue
            learned_rules.append((
                support - contradiction, support, -contradiction,
                int(item.get("last_updated_batch", 0) or 0),
                item.get("text", "").strip(),
            ))
        learned_rules.sort(reverse=True)
        return [text for _, _, _, _, text in learned_rules if text]

    def _format_rule_lines(self, rules: list) -> str:
        return "\n".join(f"- {rule}" for rule in rules if rule)

    def _parse_decomposition_rule_selection_response(self, response_text: str, max_index: int) -> dict:
        cleaned = self._clean_json_payload(response_text)
        if not cleaned:
            return {"selected_rule_indices": [], "selection_reason": ""}
        parsed = None
        try:
            parsed = json.loads(cleaned)
        except json.JSONDecodeError:
            start = cleaned.find("{")
            end = cleaned.rfind("}")
            if start != -1 and end > start:
                try:
                    parsed = json.loads(cleaned[start:end + 1])
                except json.JSONDecodeError:
                    parsed = None
            if parsed is None:
                start = cleaned.find("[")
                end = cleaned.rfind("]")
                if start != -1 and end > start:
                    try:
                        parsed = json.loads(cleaned[start:end + 1])
                    except json.JSONDecodeError:
                        parsed = None
        selected_rule_indices = []
        selection_reason = ""
        raw_indices = []
        if isinstance(parsed, dict):
            raw_indices = (
                parsed.get("selected_rule_indices")
                or parsed.get("selected_indices")
                or parsed.get("indices")
                or parsed.get("selected_rules")
                or []
            )
            selection_reason = (
                parsed.get("selection_reason") or parsed.get("reason") or parsed.get("summary") or ""
            ).strip()
        elif isinstance(parsed, list):
            raw_indices = parsed
        seen = set()
        for value in raw_indices:
            candidate_index = None
            if isinstance(value, int):
                candidate_index = value
            elif isinstance(value, str) and value.strip().isdigit():
                candidate_index = int(value.strip())
            elif isinstance(value, dict):
                index_value = value.get("index")
                if isinstance(index_value, int):
                    candidate_index = index_value
                elif isinstance(index_value, str) and index_value.strip().isdigit():
                    candidate_index = int(index_value.strip())
            if candidate_index is None:
                continue
            if 1 <= candidate_index <= max_index and candidate_index not in seen:
                selected_rule_indices.append(candidate_index)
                seen.add(candidate_index)
        if not selected_rule_indices:
            for token in re.findall(r"\b\d+\b", cleaned):
                candidate_index = int(token)
                if 1 <= candidate_index <= max_index and candidate_index not in seen:
                    selected_rule_indices.append(candidate_index)
                    seen.add(candidate_index)
        return {"selected_rule_indices": selected_rule_indices, "selection_reason": selection_reason}

    def _select_decomposition_rules_for_sample(self, sample: dict, root_question: str) -> dict:
        """Select which decomposition rules apply to this sample. Base rules always active,
        LLM picks relevant learned rules based on sample inputs."""
        base_rules = [
            item.get("text", "").strip()
            for item in (self.decomposition_rule_state or {}).values()
            if item.get("kind") == "base" and item.get("text")
        ]
        if not base_rules:
            base_rules = list(DEFAULT_DECOMPOSITION_RULES_LIST)

        candidate_rules = self._visible_learned_decomposition_rules_from_state(self.decomposition_rule_state)
        full_rule_bank = self._visible_decomposition_rules_from_state(self.decomposition_rule_state)
        if not full_rule_bank:
            full_rule_bank = list(DEFAULT_DECOMPOSITION_RULES_LIST)

        selection_payload = {
            "base_rules": base_rules,
            "candidate_rules": candidate_rules,
            "full_rule_bank": full_rule_bank,
            "selected_candidate_rule_indices": [],
            "selected_candidate_rules": [],
            "selected_rules": base_rules,
            "selected_rules_text": self._format_rule_lines(base_rules),
            "selection_reason": "",
            "selection_status": "base_only",
        }

        if not candidate_rules:
            selection_payload["selection_status"] = "no_candidate_rules"
            return selection_payload

        numbered_candidate_rules = "\n".join(
            f"{idx}. {rule}" for idx, rule in enumerate(candidate_rules, start=1)
        )
        prompt = f"""You are selecting which Question Decomposition Rules should be active for one sample BEFORE root question decomposition begins.

Base decomposition rules are always active. Your job is to choose which additional learned rules from the current rule bank are *specifically applicable* to this sample's distinctive features. Be selective — picking too many generic rules adds noise, not signal.

Sample inputs:
{self._format_sample_context_for_prompt(sample, root_question)}

Base decomposition rules that are always active:
{self._format_rule_lines(base_rules)}

Candidate learned decomposition rules:
{numbered_candidate_rules}

Selection methodology — work through these steps in your reasoning, then output JSON:

  Step 1. Extract the *distinctive* features of this sample from the inputs alone.
          For a Supreme Court case, useful features include: the type of legal
          claim (habeas, civil rights, contract, statutory interpretation,
          constitutional challenge, agency action, criminal sentencing, ERISA,
          tax, bankruptcy, IP, immigration, etc.); the procedural posture
          (direct review, collateral review, interlocutory, per curiam,
          mootness/standing risk, possible DIG); the doctrine at issue
          (Fourth Amendment, due process, Chevron, ACCA, FDCPA, Appointments
          Clause, etc.); whether the dispute turns on a question of law vs
          fact; whether the petitioner's path to victory differs categorically
          from the respondent's.

  Step 2. For each candidate rule, ask: does this rule's TRIGGER CONDITION
          actually match a feature of THIS sample, or is it a generic
          condition that would apply to almost every Supreme Court case?

  Step 3. REJECT rules whose trigger condition matches "any SCOTUS merits
          case" (e.g., "involves a Supreme Court review of a circuit standard",
          "involves a reversal of a lower court judgment", "involves judicial
          standards"). These triggers are too broad to add per-sample value
          beyond the base rules. Only select such rules if the sample has a
          *narrow, atypical* manifestation of the trigger that the base rules
          would not already cover.

  Step 4. SELECT rules whose trigger condition matches a *specific, named*
          feature of this sample (e.g., the rule mentions "habeas petition"
          and the sample is a habeas case; the rule mentions "non-merits
          disposition" and the sample has plausible mootness/standing risk;
          the rule mentions "criminal sentencing" and the sample is an ACCA
          or §3582 case; the rule mentions "land title" and the sample
          concerns property/jurisdictional boundaries).

  Step 5. If no rule has a narrow, sample-specific match, return an empty
          list. An empty list is a valid and often correct answer — the
          base rules already cover the generic case.

Hard constraints:
- Do NOT select rules whose trigger condition would apply to >50% of all
  SCOTUS merits cases. Those add prompt clutter, not per-sample signal.
- Do NOT select rules that depend on facts that would only be known after
  research is done (e.g., the actual holding, vote count, outcome).
- The selection_reason must name the *specific* sample feature that matches
  each selected rule's trigger condition. Vague reasons like "involves
  judicial review" or "case has procedural history" are not acceptable.
- Prefer fewer, sharper selections. 0–3 selected rules is typical.

Output ONLY valid JSON with this schema:
{{
  "case_features": ["habeas petition", "AEDPA deference", "criminal sentencing"],
  "selected_rule_indices": [1, 4],
  "selection_reason": "Rule 1: case is a habeas petition challenging state court application of AEDPA (matches rule's habeas trigger). Rule 4: ..."
}}"""

        llm = QwenManager(base_urls=self.base_urls)
        response = llm.call(
            messages=[{"role": "user", "content": prompt}],
            system_prompt=(
                "You choose which learned decomposition rules apply to a sample before decomposition starts. "
                "Base rules are already active. Be selective — only pick rules whose trigger condition matches "
                "a specific, named feature of this sample. Return only JSON (no prose outside the JSON object)."
            ),
            temperature=0.1,
            thinking=True,
            timeout=300,
        )
        response_text = self._visible_response_text(response)
        parsed_selection = self._parse_decomposition_rule_selection_response(
            response_text, max_index=len(candidate_rules),
        )

        selected_indices = parsed_selection.get("selected_rule_indices") or []
        selected_candidate_rules = [
            candidate_rules[index - 1]
            for index in selected_indices
            if 1 <= index <= len(candidate_rules)
        ]

        selection_payload.update({
            "selected_candidate_rule_indices": selected_indices,
            "selected_candidate_rules": selected_candidate_rules,
            "selection_reason": parsed_selection.get("selection_reason", ""),
            "selection_prompt": prompt,
            "selection_response": response_text,
        })

        if selected_candidate_rules:
            selected_rules = list(base_rules) + list(selected_candidate_rules)
            selection_payload.update({
                "selected_rules": selected_rules,
                "selected_rules_text": self._format_rule_lines(selected_rules),
                "selection_status": "llm_selected_subset",
            })
            return selection_payload

        # Fallback: use full rule bank if LLM selected nothing
        selection_payload.update({
            "selected_rules": full_rule_bank,
            "selected_rules_text": self._format_rule_lines(full_rule_bank),
            "selection_status": "empty_selection_fallback",
        })
        return selection_payload

    # ────────────────────────────────────────────────────────────
    # Memory injection — build the long_term_memory string for a sample
    # ────────────────────────────────────────────────────────────

    def _build_ltm_for_sample(self, sample: dict) -> tuple:
        """Build per-sample memory injections with clean separation:
        - craft_ltm: filtered craft knowledge → question breakdown + reflection
        - domain_ltm: fuzzy-matched entity facts → React solver (SEARCH_MEMORY)
        - decomposition_rules_text → question breakdown at all depths
        - web_action_rules_text → React solver (query generation, url selection, scrape constraints)
        """
        # Relevance-filtered craft knowledge
        filtered_craft = self._filter_craft_for_sample(sample)
        craft_ltm = ""
        if filtered_craft.strip():
            craft_ltm = f"[Craft Knowledge — research methodology learnings]\n{filtered_craft}"

        # Domain knowledge — separate, goes to React solver only
        rendered_domain, domain_selection = self._render_relevant_domain_for_sample(sample)
        domain_ltm = ""
        if rendered_domain:
            domain_ltm = f"[Domain Knowledge — entity-specific facts]\n{rendered_domain}"

        # Decomposition rules — per-sample selection (base always active, LLM picks learned)
        root_question = self.generate_question(sample, task_mode=self.task_mode)
        rule_selection = self._select_decomposition_rules_for_sample(sample, root_question)
        decomposition_rules_text = rule_selection.get("selected_rules_text", "")

        # Web action rules (all visible rules go to every sample)
        web_action_rules_text = self._current_web_action_rules_text()

        return craft_ltm, domain_ltm, domain_selection, decomposition_rules_text, web_action_rules_text, filtered_craft, rule_selection

    # ────────────────────────────────────────────────────────────
    # Per-sample execution
    # ────────────────────────────────────────────────────────────

    def _run_single_sample(self, sample: dict, sample_idx: int, batch_dir: str) -> dict:
        question = self.generate_question(sample, task_mode=self.task_mode)
        if self.task_mode == "legal":
            question = self.remove_pii(question)

        if self.task_mode == "legal":
            end_date = self.compute_search_cutoff(sample.get("decided_date"), months_back=self.legal_search_cutoff_months)
            case_name = sample.get("name", "Unknown")
            first_party = sample.get("first_party", "")
            second_party = sample.get("second_party", "")
            print(f"\n{'='*70}")
            print(f"  SAMPLE {sample_idx}: {case_name}")
            print(f"  {first_party} v. {second_party} | Term: {sample.get('term')}")
            print(f"  Search cutoff: {end_date}")
            print(f"{'='*70}")
        else:
            published_date = sample.get("published_date", "")
            end_date = self.compute_search_cutoff(published_date, months_back=0)
            seller = sample["seller_company"]
            customer = sample["customer_company"]
            products = sample["products"]
            products_str = ", ".join(products[:2]) if isinstance(products, list) else str(products)[:60]
            print(f"\n{'='*70}")
            print(f"  SAMPLE {sample_idx}: {seller} → {customer} | {products_str}")
            print(f"  Published: {published_date} | Search cutoff: {end_date}")
            print(f"{'='*70}")

        sample_dir = os.path.join(batch_dir, f"sample_{sample_idx:03d}")
        os.makedirs(sample_dir, exist_ok=True)

        # Save raw sample input
        with open(os.path.join(sample_dir, "sample_input.json"), "w") as f:
            json.dump(sample, f, indent=2, default=str)

        # Build injected memory (relevance-filtered, cleanly separated)
        craft_ltm, domain_ltm, domain_selection, decomposition_rules_text, web_action_rules_text, filtered_craft, rule_selection = (
            self._build_ltm_for_sample(sample)
        )
        
        print("| Craft knowledge selected | \n", filtered_craft)
        print("| Decomposition rules selected | \n", decomposition_rules_text)

        # Save all injected memory to sample folder for reproducibility / analysis
        with open(os.path.join(sample_dir, "injected_craft_ltm.txt"), "w") as f:
            f.write(craft_ltm or "(empty)")
        with open(os.path.join(sample_dir, "injected_domain_ltm.txt"), "w") as f:
            f.write(domain_ltm or "(empty)")
        with open(os.path.join(sample_dir, "injected_web_action_rules.txt"), "w") as f:
            f.write(web_action_rules_text or "(empty)")
        with open(os.path.join(sample_dir, "injected_decomposition_rules.txt"), "w") as f:
            f.write(decomposition_rules_text or "(empty)")
        with open(os.path.join(sample_dir, "decomposition_rule_selection.json"), "w") as f:
            json.dump(rule_selection, f, indent=2, default=str)
        with open(os.path.join(sample_dir, "injected_domain_selection.json"), "w") as f:
            json.dump(domain_selection, f, indent=2, default=str)

        # Create ReverseTree with memory injected
        rt = ReverseTree(
            solver_mode="iterative_decompose",
            question_budget=self.question_budget,
            initial_wave_budget=self.initial_wave_budget,
            num_reflection_checkpoints=self.num_reflection_checkpoints,
            max_workers=self.max_workers,
            max_agent_steps=self.max_agent_steps,
            base_urls=self.base_urls,
            output_dir=sample_dir,
            enable_exploration=self.exploration_budget > 0,
            exploration_budget=self.exploration_budget,
            task_mode=self.task_mode,
        )

        # ── Sparse-craft check: if filtered craft has very little relevant content,
        # clear long_term_memory so reverse_tree fires exploration for this new domain.
        SPARSE_LTM_THRESHOLD = 300
        ltm_is_sparse = len(craft_ltm.strip()) < SPARSE_LTM_THRESHOLD
        if ltm_is_sparse and self.exploration_budget > 0:
            print(f"  [CRAFT CHECK] Filtered craft too sparse ({len(craft_ltm)} chars) "
                  f"for this domain — will explore to learn the craft first")
            rt.long_term_memory = ""     # clears so reverse_tree fires exploration
        else:
            rt.long_term_memory = craft_ltm

        # Full craft knowledge → exploration context (so it knows what's already learned)
        rt.full_craft_knowledge = self.craft_knowledge

        # Domain knowledge → React solver system prompt
        rt.domain_knowledge = domain_ltm

        # Web action rules → React solver (query generation, url selection, scrape constraints)
        rt.web_action_rules = web_action_rules_text

        # Tree-building artifacts → question breakdown + reflection
        rt.decomposition_rules = decomposition_rules_text

        injected_sizes = {
            "craft": len(craft_ltm),
            "domain": len(domain_ltm),
            "craft_sparse": ltm_is_sparse,
            "web_rules": len(web_action_rules_text),
            "decomp_rules": len(decomposition_rules_text),
        }
        status = "SPARSE→explore" if ltm_is_sparse else f"{injected_sizes['craft']} chars"
        print(f"  Injected: craft={status} domain={injected_sizes['domain']} "
              f"web_rules={injected_sizes['web_rules']} decomp_rules={injected_sizes['decomp_rules']}")

        # Print the craft learnings selected for this sample
        if not ltm_is_sparse and filtered_craft.strip():
            craft_lines = [l.strip() for l in filtered_craft.strip().split("\n") if l.strip()]
            print(f"  Craft learnings selected ({len(craft_lines)}):")
            for line in craft_lines:
                print(f"    • {line[:120]}")
        elif ltm_is_sparse:
            print(f"  Craft learnings selected: (none relevant — will explore)")

        if self.task_mode == "legal":
            result = {
                "sample_idx": sample_idx,
                "case_name": sample.get("name", ""),
                "first_party": sample.get("first_party", ""),
                "second_party": sample.get("second_party", ""),
                "term": sample.get("term"),
                "question": question,
                "end_date": end_date,
                "status": "pending",
                "answer": None,
                "critique": None,
                "error": None,
                "duration_seconds": None,
                "injected_sizes": injected_sizes,
            }
        else:
            result = {
                "sample_idx": sample_idx,
                "seller": seller,
                "customer": customer,
                "products": sample["products"],
                "industry": self._infer_industry(sample),
                "question": question,
                "published_date": published_date,
                "end_date": end_date,
                "status": "pending",
                "answer": None,
                "critique": None,
                "error": None,
                "duration_seconds": None,
                "injected_sizes": injected_sizes,
            }

        start_time = datetime.now()
        try:
            answer, critique = rt.solve(question, max_depth=2, end_date=end_date)
            result["answer"] = answer
            result["critique"] = critique
            result["status"] = "success" if answer else "no_answer"

            usage = rt.get_usage_stats()
            result["usage_stats"] = usage
            result["cost_counters"] = rt.cost_counters
            result["reflection_log"] = rt.reflection_log

            # Save usage summary
            with open(os.path.join(sample_dir, "usage_summary.json"), "w") as f:
                json.dump(usage, f, indent=2, default=str)

            # Extract new learnings delta (what was added during this solve)
            full_ltm = rt.long_term_memory or ""
            if craft_ltm and full_ltm.startswith(craft_ltm[:50]):
                new_learnings = full_ltm[len(craft_ltm):].strip()
            else:
                new_learnings = full_ltm.strip()
            result["new_learnings"] = new_learnings

            # Collect data for batch-level analysis
            result["scratchpad"] = rt.scratchpad
            result["question_metadata"] = dict(rt.question_metadata)
            result["question_tree"] = dict(rt.question_reverse_tree)
            result["answers"] = {
                q: {"answer": a, "critique": c}
                for q, (a, c) in rt.answer_dict.items()
            }
            result["domain_selection"] = domain_selection
            result["rt_dir"] = rt._run_dir

            # ── Collect failure nodes (questions with no useful answer) ──
            failure_nodes = []
            for q, (ans, crit) in rt.answer_dict.items():
                ans_text = (ans or "").strip().lower()
                if not ans_text:
                    failure_nodes.append({"question": q, "reason": "empty_answer"})
                    continue
                failure_markers = [
                    "no public data", "could not find", "insufficient",
                    "no available information", "not publicly disclosed",
                    "no definitive evidence", "no retrievable",
                    "question unanswered", "cannot be determined",
                ]
                if any(marker in ans_text for marker in failure_markers):
                    failure_nodes.append({"question": q, "reason": "no_data_found", "answer_preview": ans_text[:200]})
            result["failure_nodes"] = failure_nodes

        except Exception as e:
            result["status"] = "error"
            result["error"] = f"{type(e).__name__}: {e}"
            print(f"  [ERROR] Sample {sample_idx}: {e}")
            traceback.print_exc()

        result["duration_seconds"] = (datetime.now() - start_time).total_seconds()

        # Save detailed artifacts to sample folder
        if result.get("new_learnings"):
            with open(os.path.join(sample_dir, "new_learnings.txt"), "w") as f:
                f.write(result["new_learnings"])
        if result.get("reflection_log"):
            with open(os.path.join(sample_dir, "reflection_log.json"), "w") as f:
                json.dump(result["reflection_log"], f, indent=2, default=str)
        if result.get("failure_nodes"):
            with open(os.path.join(sample_dir, "failure_nodes.json"), "w") as f:
                json.dump(result["failure_nodes"], f, indent=2, default=str)
        if result.get("cost_counters"):
            with open(os.path.join(sample_dir, "cost_counters.json"), "w") as f:
                json.dump(result["cost_counters"], f, indent=2, default=str)
        if result.get("question_tree"):
            with open(os.path.join(sample_dir, "question_tree.json"), "w") as f:
                json.dump(result["question_tree"], f, indent=2, default=str)
        if result.get("scratchpad"):
            with open(os.path.join(sample_dir, "scratchpad.txt"), "w") as f:
                f.write(result["scratchpad"])

        # Save per-sample result (excluding large internal data)
        result_to_save = {k: v for k, v in result.items()
                         if k not in ("question_metadata", "answers", "scratchpad")}
        with open(os.path.join(sample_dir, "result.json"), "w") as f:
            json.dump(result_to_save, f, indent=2, default=str)

        print(f"\n  [SAMPLE {sample_idx} DONE] status={result['status']} "
              f"duration={result['duration_seconds']:.0f}s "
              f"failures={len(result.get('failure_nodes', []))}")

        return result

    # ────────────────────────────────────────────────────────────
    # Batch execution
    # ────────────────────────────────────────────────────────────

    def _run_batch(self, batch_samples: list, batch_idx: int, global_start_idx: int) -> list:
        batch_number = batch_idx + 1
        batch_dir = str(self.output_dir / f"batch_{batch_number:03d}")
        os.makedirs(batch_dir, exist_ok=True)

        print(f"\n{'#'*70}")
        print(f"  BATCH {batch_number} | {len(batch_samples)} samples "
              f"(indices {global_start_idx}–{global_start_idx + len(batch_samples) - 1})")
        print(f"  Craft knowledge: {len(self.craft_knowledge)} chars")
        print(f"  Web action rules: {len(self._visible_web_action_rules_from_state(self.web_action_rule_state))} active")
        print(f"  Domain store entries: {self._domain_store_size_str()}")
        print(f"  Decomposition rules: {len(self._visible_decomposition_rules_from_state(self.decomposition_rule_state))} active")
        print(f"{'#'*70}")

        # Save memory state before batch
        self._save_memory_snapshot(batch_dir, suffix="before")

        batch_runs = []
        with ThreadPoolExecutor(max_workers=len(batch_samples)) as pool:
            futures = {}
            for i, sample in enumerate(batch_samples):
                sample_idx = global_start_idx + i
                future = pool.submit(self._run_single_sample, sample, sample_idx, batch_dir)
                futures[future] = sample_idx

            for future in as_completed(futures):
                sample_idx = futures[future]
                try:
                    run_data = future.result()
                    batch_runs.append(run_data)
                except Exception as e:
                    print(f"  [FATAL] Sample {sample_idx}: {e}")
                    batch_runs.append({
                        "sample_idx": sample_idx,
                        "status": "fatal_error",
                        "error": str(e),
                    })

        batch_runs.sort(key=lambda r: r.get("sample_idx", 0))
        return batch_runs

    # ────────────────────────────────────────────────────────────
    # Batch consolidation (Phase 2)
    # ────────────────────────────────────────────────────────────

    def _batch_consolidate(self, batch_runs: list, batch_idx: int, batch_samples: list):
        """Run all post-batch learning phases."""
        batch_number = batch_idx + 1
        batch_dir = str(self.output_dir / f"batch_{batch_number:03d}")
        successful_runs = [r for r in batch_runs if r.get("status") == "success"]

        if not successful_runs:
            print(f"\n  [CONSOLIDATION] No successful runs in batch {batch_number}, skipping")
            return

        print(f"\n{'─'*70}")
        print(f"  BATCH {batch_number} CONSOLIDATION ({len(successful_runs)} successful runs)")
        print(f"{'─'*70}")

        # ── Phase A: Unsupervised consolidation (craft + web action rules in parallel, then domain) ──
        # Flow matches sharp-gould (sales) exactly. Legal-specific data-format handling is
        # done internally inside each helper via `task_mode == "legal"` dispatch
        # (e.g. _consolidate_domain_store → _consolidate_domain_store_legal).
        with ThreadPoolExecutor(max_workers=2) as pool:
            craft_future = pool.submit(
                self._consolidate_craft_knowledge, successful_runs, batch_number, batch_dir)
            rules_future = pool.submit(
                self._batch_reflect_web_action_rules, successful_runs, batch_number, batch_dir)

            for fut in as_completed([craft_future, rules_future]):
                try:
                    fut.result()
                except Exception as e:
                    print(f"  [CONSOLIDATION ERROR] {e}")
                    traceback.print_exc()

        # Domain store — sequential folds (internal dispatch for legal mode)
        self._consolidate_domain_store(successful_runs, batch_number, batch_dir)

        # Save memory state after unsupervised consolidation
        self._save_memory_snapshot(batch_dir, suffix="after")

        # ── Phase B: Scoring (needs ground truth from batch_samples) ──
        scores = self._score_batch(successful_runs, batch_samples, batch_number, batch_dir)

        if scores:
            # ── Phase C: Supervised learning — meta-reflection + decomposition rules (in parallel) ──
            with ThreadPoolExecutor(max_workers=2) as pool:
                meta_future = pool.submit(
                    self._meta_reflect_on_scores, successful_runs, scores, batch_number, batch_dir)
                decomp_future = pool.submit(
                    self._batch_reflect_decomposition, successful_runs, scores, batch_number, batch_dir, batch_samples)

                for fut in as_completed([meta_future, decomp_future]):
                    try:
                        fut.result()
                    except Exception as e:
                        print(f"  [SUPERVISED LEARNING ERROR] {e}")
                        traceback.print_exc()

            # Save final memory state after supervised phase
            self._save_memory_snapshot(batch_dir, suffix="final")

        print(f"\n  [CONSOLIDATION] Complete.")
        print(f"    Craft knowledge: {len(self.craft_knowledge)} chars")
        print(f"    Web action rules: {len(self._visible_web_action_rules_from_state(self.web_action_rule_state))} active")
        print(f"    Domain store entries: {self._domain_store_size_str()}")
        print(f"    Decomposition rules: {len(self._visible_decomposition_rules_from_state(self.decomposition_rule_state))} active")
        print(f"    Meta-reflection: {len(self.meta_reflection_learnings)} chars")

    # ────────────────────────────────────────────────────────────
    # Phase A.1: Craft knowledge consolidation
    # ────────────────────────────────────────────────────────────

    CRAFT_PRESUMMARY_THRESHOLD = 80_000  # chars — above this, pre-summarize before consolidation

    def _presummarize_craft(self, craft_text: str) -> str:
        """Compress craft knowledge to ≤ CRAFT_PRESUMMARY_THRESHOLD chars when it's too large
        for the LLM to meaningfully rewrite in one pass."""
        print(f"  [PRE-SUMMARIZE] Craft is {len(craft_text)} chars, compressing...")
        llm = QwenManager(base_urls=self.base_urls)

        response = llm.call(
            messages=[{"role": "user", "content": f"""# Craft Knowledge Compression

The craft knowledge base below has grown too large. Compress it while preserving all genuinely distinct learnings.

## Current Craft Knowledge ({len(craft_text)} chars)
{craft_text}

## Your Task
Produce a COMPRESSED version that:
- Merges near-duplicate entries aggressively (same core insight → one entry)
- Tightens wording (remove verbose explanations, keep the actionable core)
- Preserves the Procedural/Declarative structure exactly
- Keeps ALL genuinely distinct strategies and facts — do NOT drop learnings, only merge redundant ones
- Preserves "When to use" and "Domain" fields (needed for relevance filtering)

Output the compressed knowledge base in the same format (## Procedural Learnings / ## Declarative Knowledge)."""}],
            system_prompt="You are compressing a knowledge base. Merge duplicates aggressively but never drop a genuinely unique learning.",
            temperature=0.2,
            thinking=True,
            max_retries=2,
        )
        result = (response.get("message") or response.get("full_text") or "").strip()
        if result and len(result) > 100:
            print(f"  [PRE-SUMMARIZE] {len(craft_text)} -> {len(result)} chars")
            return result
        else:
            print(f"  [PRE-SUMMARIZE] LLM returned empty, keeping original")
            return craft_text

    def _consolidate_craft_knowledge(self, successful_runs: list, batch_number: int, batch_dir: str):
        """Collect new craft learnings from all samples, LLM rewrites consolidated version."""
        print(f"\n  --- Craft Knowledge Consolidation ---")
        craft_before = self.craft_knowledge

        # Collect new learnings from this batch (task-aware source attribution)
        all_new_learnings = []
        for run in successful_runs:
            new = (run.get("new_learnings") or "").strip()
            if new:
                if self.task_mode == "legal":
                    src_label = (
                        run.get("case_name")
                        or f"{run.get('first_party', '?')} v. {run.get('second_party', '?')}"
                    )
                else:
                    src_label = run.get("customer", "?")
                all_new_learnings.append(f"[From: {src_label}]\n{new}")

        if not all_new_learnings:
            print(f"  No new craft learnings from this batch")
            return

        print(f"  New learnings from {len(all_new_learnings)} samples")

        # Pre-summarize if craft is too large for the LLM to meaningfully rewrite
        craft_for_prompt = self.craft_knowledge
        was_presummarized = False
        if len(craft_for_prompt) > self.CRAFT_PRESUMMARY_THRESHOLD:
            craft_for_prompt = self._presummarize_craft(craft_for_prompt)
            was_presummarized = True

        # Also include meta-reflection learnings in the consolidation input
        # so they get properly merged into the structured format
        meta_section = ""
        if self.meta_reflection_learnings:
            meta_section = f"\n\n## Score-Based Meta-Reflection Learnings (to be merged into the structure above)\n{self.meta_reflection_learnings}"

        llm = QwenManager(base_urls=self.base_urls)

        # Task-aware prompt vocabulary: what counts as a "specific fact to strip"
        # and what a domain tag looks like changes between sales and legal.
        if self.task_mode == "legal":
            strip_phrase = "case-specific or party-specific facts"
            fact_context_phrase = "domain, methodology, or legal-reasoning context"
            domain_phrase_for_fact = "legal-doctrinal area / topic this fact belongs to"
            domain_tag_examples = (
                '"Constitutional Law / Free Exercise" or '
                '"Criminal Procedure / Fourth Amendment" or '
                '"Administrative Law / Chevron deference"'
            )
            generalizable_exclusions = "no specific case names, party names, or one-off holdings"
            system_strip_phrase = "case-specific or party-specific facts"
        else:
            strip_phrase = "product-specific or customer-specific facts"
            fact_context_phrase = "domain, methodology, or sales context"
            domain_phrase_for_fact = "industry / topic area / sales context this fact belongs to"
            domain_tag_examples = (
                '"B2B SaaS / Sales Development" or '
                '"Regulated Industries / Compliance"'
            )
            generalizable_exclusions = "no specific company names, product versions, or one-off facts"
            system_strip_phrase = "customer-specific or product-specific facts"

        system_prompt = (
            "You are consolidating research methodology learnings into a structured knowledge base. "
            "Preserve the procedural/declarative split and keep the full context for each entry "
            "(When to use, Why it works, Domain) — this context is critical for relevance filtering later. "
            f"Remove {system_strip_phrase}."
        )

        prompt = f"""# Craft Knowledge Consolidation

## Current Craft Knowledge
{craft_for_prompt if craft_for_prompt else "(empty — this is the first batch)"}{meta_section}

## New Learnings From Batch {batch_number}
{"".join(chr(10) + "---" + chr(10) + l for l in all_new_learnings)}

## Your Task
Produce an UPDATED craft knowledge base by:
- Keeping all still-valid existing entries
- Adding genuinely new insights from the new learnings
- Merging/deduplicating overlapping entries
- Removing anything contradicted by new evidence
- Removing {strip_phrase} (those belong in domain memory, not craft)
- Integrating any score-based meta-reflection learnings into the appropriate procedural/declarative sections

## CRITICAL: Preserve the following structure exactly. The "When to use" and "Domain" fields
are used for relevance matching at recall time — do NOT flatten them into single sentences.

Output the knowledge base in this exact format:

## Procedural Learnings

Strategy: <what to do, concise action>
When to use: <the research context or trigger condition where this applies>
Why it works: <the reason or evidence behind this strategy>

(repeat for each procedural learning)

## Declarative Knowledge

Fact: <a specific, generalizable fact about the {fact_context_phrase}>
Domain: <the {domain_phrase_for_fact}>
Context: <brief note on source or where this fact applies>

(repeat for each declarative fact)

Rules:
- Keep entries generalizable — {generalizable_exclusions}
- "When to use" must describe the research SITUATION, not the outcome
- "Domain" must be a short tag like {domain_tag_examples}
- Merge near-duplicate entries (same core idea, similar trigger) into one — but keep genuinely distinct learnings even if the list grows large"""

        response = llm.call(
            messages=[{"role": "user", "content": prompt}],
            system_prompt=system_prompt,
            temperature=0.3,
            thinking=True,
            max_retries=2,
        )
        response_text = (response.get("message") or response.get("full_text") or "").strip()

        if response_text and len(response_text) > 20:
            self.craft_knowledge = response_text
            print(f"  Craft knowledge updated: {len(craft_before)} -> {len(self.craft_knowledge)} chars"
                  f"{' (pre-summarized)' if was_presummarized else ''}")
        else:
            print(f"  LLM returned empty/short response, keeping existing craft knowledge")

        # Save consolidation details
        with open(os.path.join(batch_dir, "craft_consolidation.json"), "w") as f:
            json.dump({
                "batch": batch_number,
                "num_new_learnings": len(all_new_learnings),
                "craft_before_chars": len(craft_before),
                "craft_for_prompt_chars": len(craft_for_prompt),
                "was_presummarized": was_presummarized,
                "craft_after_chars": len(self.craft_knowledge),
                "prompt": prompt,
                "response": response_text,
            }, f, indent=2, default=str)

        self.consolidation_history.append({
            "batch": batch_number,
            "type": "craft_knowledge",
            "before_chars": len(craft_before),
            "after_chars": len(self.craft_knowledge),
            "num_new_learnings": len(all_new_learnings),
            "was_presummarized": was_presummarized,
        })

    # ────────────────────────────────────────────────────────────
    # Phase A.2: Web action rules reflection (deep trace analysis)
    # ────────────────────────────────────────────────────────────

    def _batch_reflect_web_action_rules(self, successful_runs: list, batch_number: int, batch_dir: str):
        """Deep per-node search trace analysis + trace observations → updated web action rules."""
        print(f"\n  --- Web Action Rules Reflection (deep trace analysis) ---")
        rules_before_count = len(self._visible_web_action_rules_from_state(self.web_action_rule_state))

        # Step 1: run optimizer analysis in parallel across all samples
        query_nodes = []

        def _analyze_run(run):
            rt_dir = run.get("rt_dir")
            if not rt_dir or not os.path.isdir(rt_dir):
                return []
            try:
                opt = TreeOptimizer(run_dir=rt_dir, base_urls=self.base_urls)
                result = opt.analyze_search_queries()
                nodes_out = []
                for node in result.get("nodes", []):
                    nodes_out.append({
                        "customer": run.get("customer", "?"),
                        "industry": run.get("industry", "?"),
                        "question": node.get("question", ""),
                        "selection_reasons": node.get("selection_reasons", []),
                        "search_count": node.get("search_count", 0),
                        "analysis": node.get("analysis") or {},
                    })
                return nodes_out
            except Exception as e:
                print(f"  [WARN] Search trace analysis failed for {run.get('customer','?')}: {e}")
                return []

        with ThreadPoolExecutor(max_workers=len(successful_runs)) as pool:
            futures = {pool.submit(_analyze_run, run): run for run in successful_runs}
            for future in as_completed(futures):
                run = futures[future]
                try:
                    nodes = future.result()
                    query_nodes.extend(nodes)
                    if nodes:
                        print(f"    {run.get('customer','?')}: {len(nodes)} nodes analyzed")
                    else:
                        print(f"    {run.get('customer','?')}: no nodes selected for analysis")
                except Exception as e:
                    print(f"    {run.get('customer','?')}: ERROR {e}")

        if not query_nodes:
            print(f"  No nodes selected for analysis in this batch")
            return

        print(f"  Total nodes analyzed: {len(query_nodes)}")

        # Step 2: Summarize trace observations
        trace_observations = self._summarize_web_action_observations(successful_runs)

        # Step 3: build rich summary from optimizer
        analyses_summary = "\n\n".join(
            f"Question: {node['question']}\n"
            f"Customer: {node['customer']} ({node['industry']})\n"
            f"Selection reasons: {', '.join(node['selection_reasons'])}\n"
            f"Search count: {node['search_count']}\n"
            f"Overall assessment: {node['analysis'].get('overall_assessment', 'unknown')}\n"
            f"Per-query labels: {json.dumps(node['analysis'].get('queries', []), ensure_ascii=False)}\n"
            f"Candidate query rules: {json.dumps(node['analysis'].get('recommended_query_rules', []), ensure_ascii=False)}"
            for node in query_nodes
        )

        # Current rules for prompt
        current_rules_list = [
            {"rule": item.get("text", "").strip(), "action_type": item.get("action_type", "query"), "kind": item.get("kind", "learned"),
             "support_count": self._rule_support_count(item), "contradiction_count": self._rule_contradiction_count(item)}
            for item in self._visible_web_action_rules_from_state(self.web_action_rule_state) if item.get("text")
        ]
        current_rules = json.dumps(current_rules_list, ensure_ascii=False, indent=2) if current_rules_list else ""

        # Step 4: LLM synthesis
        llm = QwenManager(base_urls=self.base_urls)

        synthesis_prompt = f"""You are maintaining a compact Web Action Rules policy for a research agent.

This agent has two web actions:
- SEARCH_WEB: generate a query and inspect result cards
- SCRAPE_RESULTS: choose result cards/URLs to open and scrape

Important capability constraints:
- SEARCH_WEB is the query-generation step. It does not scrape pages.
- SCRAPE_RESULTS is the URL-choice step over already returned result cards.
- The solver does not have a third verification action between retrieval and scraping.
- Do not propose rules that assume hidden intermediate abilities beyond SEARCH_WEB and SCRAPE_RESULTS.
- If the observation implies a stable source-type/tool limitation, convert it into a direct rule the solver can execute, such as a query rule, URL-selection rule, or scrape constraint.

Use the node-level analyzer below as your primary signal. It is already good and should not be redesigned.

Node-level search analysis:
{analyses_summary if analyses_summary else "(No node-level query analysis for this batch.)"}

Trace-level observations mined from real search/scrape behavior:
{json.dumps(trace_observations, ensure_ascii=False, indent=2)}

Current active Web Action Rules:
{current_rules if current_rules else "(None yet — first batch)"}

YOUR TASK:
Propose DELTA updates to the Web Action Rules state. Do not rewrite a giant rule list.

Rules for writing rules:
- Prefer short imperative rules.
- Keep rules universal. Remove company names, product names, specific geographies, and one-off examples.
- Split rules by action type:
  - query
  - url_selection
  - scrape_constraint
- If repeated observations show a stable tool limitation, you may add a short hard rule, but derive it from the observations rather than copying a canned template.
- Do not create decomposition rules here.
- Keep the active policy compact.

Output ONLY valid JSON with this schema:
{{
  "rules_to_keep": [{{"rule": "...", "action_type": "query"}}],
  "rules_to_add": [{{"rule": "...", "action_type": "query|url_selection"}}],
  "rules_to_weaken": [{{"rule": "...", "action_type": "query|url_selection|scrape_constraint"}}],
  "rules_to_remove_candidate": [{{"rule": "...", "action_type": "query|url_selection|scrape_constraint"}}],
  "tool_constraints_to_add": [{{"rule": "...", "action_type": "scrape_constraint"}}],
  "summary": "short summary"
}}"""

        response = llm.call(
            messages=[{"role": "user", "content": synthesis_prompt}],
            system_prompt=(
                "You are maintaining a compact Web Action Rules policy for a research agent. "
                "Output only valid JSON with delta updates."
            ),
            temperature=0.3,
            thinking=True,
            timeout=90,
            max_retries=2,
        )
        response_text = self._visible_response_text(response)

        # Step 5: Parse
        raw_updates = self._parse_web_action_update_response(response_text)

        # Step 6: Canonicalize
        canonicalization_result = self._canonicalize_web_action_updates(raw_updates, llm)
        canonical_updates = canonicalization_result.get("canonical_updates", raw_updates)

        # Step 7: Merge into state
        self.web_action_rule_state = self._merge_web_action_rule_state(canonical_updates, batch_number)
        rules_after_count = len(self._visible_web_action_rules_from_state(self.web_action_rule_state))
        print(f"  Web action rules updated: {rules_before_count} -> {rules_after_count} active")

        # Save to batch dir
        with open(os.path.join(batch_dir, "web_action_rules_update.json"), "w") as f:
            json.dump({
                "batch": batch_number,
                "num_nodes_analyzed": len(query_nodes),
                "rules_before_count": rules_before_count,
                "rules_after_count": rules_after_count,
                "synthesis_prompt": synthesis_prompt,
                "synthesis_response": response_text,
                "raw_updates": raw_updates,
                "canonical_updates": canonical_updates,
                "canonicalization_prompt": canonicalization_result.get("canonicalization_prompt", ""),
                "canonicalization_response": canonicalization_result.get("canonicalization_response", ""),
                "trace_observations": trace_observations,
                "node_summaries": [
                    {
                        "customer": n["customer"],
                        "question": n["question"][:120],
                        "overall_assessment": n["analysis"].get("overall_assessment"),
                        "recommended_rules": n["analysis"].get("recommended_query_rules", []),
                    }
                    for n in query_nodes
                ],
            }, f, indent=2, default=str)

        self.consolidation_history.append({
            "batch": batch_number,
            "type": "web_action_rules",
            "before_count": rules_before_count,
            "after_count": rules_after_count,
            "nodes_analyzed": len(query_nodes),
        })

    # ────────────────────────────────────────────────────────────
    # Phase A.3: Domain store consolidation
    # ────────────────────────────────────────────────────────────

    def _build_run_evidence(self, run: dict) -> str:
        """Extract accepted QA evidence from a run. Pure data — no LLM, safe for parallel."""
        answers = run.get("answers") or {}
        evidence_parts = []
        for question, payload in answers.items():
            if not isinstance(payload, dict):
                continue
            answer = payload.get("answer", "")
            critique = payload.get("critique") or {}
            if not answer:
                continue
            if isinstance(critique, dict) and critique:
                if not (critique.get("is_correct") and critique.get("is_sufficient")):
                    continue
            evidence_parts.append(f"Q: {question}\nA: {answer}")
        return "\n\n".join(evidence_parts).strip()

    def _consolidate_domain_store(self, successful_runs: list, batch_number: int, batch_dir: str):
        """Fold through each run's accepted QA evidence to update the domain store."""
        print(f"\n  --- Domain Store Consolidation ---")

        if self.task_mode == "legal":
            # Legal mode: domain store is a prose string — populate via extract+merge, then compress
            self._consolidate_domain_store_legal(successful_runs, batch_number, batch_dir)
            return

        llm = QwenManager(base_urls=self.base_urls)
        current_store = copy.deepcopy(self.domain_store)
        fold_steps = []

        system_prompt = (
            "You are maintaining a research agent's declarative long-term memory. Extract only "
            "generalizable factual knowledge about the seller, products, and industry patterns. "
            "Do not output strategy, advice, or customer-specific facts."
        )

        # Pre-extract all evidence in parallel (pure data — no LLM calls)
        print(f"  Pre-extracting evidence from {len(successful_runs)} runs...")
        run_evidences = {}
        with ThreadPoolExecutor(max_workers=len(successful_runs)) as pool:
            futures = {pool.submit(self._build_run_evidence, run): run for run in successful_runs}
            for fut in as_completed(futures):
                run = futures[fut]
                try:
                    run_evidences[id(run)] = fut.result()
                except Exception as e:
                    run_evidences[id(run)] = ""
                    print(f"  [WARN] Evidence extraction failed for {run.get('customer','?')}: {e}")

        # Sequential fold — each fold uses current_store which is updated in place
        for i, run in enumerate(successful_runs):
            seller = run.get("seller", "")
            customer = run.get("customer", "")
            products = run.get("products", [])
            industry = run.get("industry", "")
            evidence = run_evidences.get(id(run), "")

            if not evidence:
                print(f"  Domain fold {i+1}/{len(successful_runs)}: {customer}... skipped (no evidence)")
                continue

            prompt_parts = [
                "# Declarative Long-Term Memory Update\n",
                LTM_TASK_CONTEXT, "",
                LTM_PIPELINE_CONTEXT, "",
                "## Current Declarative Long-Term Memory (JSON)\n",
                json.dumps(current_store, ensure_ascii=False, indent=2), "",
                "## Allowed Categories\n",
                "1. seller_information — stable facts about the seller's positioning or strengths.",
                "2. product_information — stable facts about product capabilities, integrations, differentiators.",
                "3. industry_patterns — recurring industry-level needs, constraints, buying patterns.", "",
                "## Hard Exclusions\n",
                "- No customer-specific facts.",
                "- No procurement thresholds or one-customer approval chains.",
                "- No strategy or recommendations.",
                "- No 'no data found' or absence-of-information statements.", "",
                "## Current Run Scope\n",
                f"Seller: {seller}",
                f"Products: {', '.join(products[:5]) if isinstance(products, list) else products}",
                f"Industry: {industry}", "",
                "## Exact Allowed Keys For This Run\n",
                f'seller_information: ["{seller}"]',
                "product_information: [" + ", ".join(f'"{p}"' for p in (products if isinstance(products, list) else [products])) + "]",
                f'industry_patterns: ["{industry}"]',
                "Do NOT invent aliases or alternate spellings.", "",
                f"## New Accepted Research Q/A: {customer} ({industry})\n",
                f"Products: {', '.join(products[:3]) if isinstance(products, list) else products}\n",
                evidence, "",
                "## Your Task\n",
                "Return ONLY NEW declarative memory additions not already in the current memory." if any(current_store.get(c) for c in DOMAIN_STORE_TEMPLATE)
                else "Create the initial declarative long-term memory from the research above.",
                "\nReturn ONLY valid JSON:\n{\n"
                '  "seller_information": {"<seller_name>": ["fact 1", ...]},\n'
                '  "product_information": {"<product_name>": ["fact 1", ...]},\n'
                '  "industry_patterns": {"<industry_name>": ["fact 1", ...]}\n}\n'
                "Use ONLY the exact allowed keys.",
            ]
            full_prompt = "\n".join(prompt_parts)

            print(f"  Domain fold {i+1}/{len(successful_runs)}: {customer}...")
            response = llm.call(
                messages=[{"role": "user", "content": full_prompt}],
                system_prompt=system_prompt,
                temperature=0.3,
                thinking=False,
                timeout=90,
                max_retries=2,
            )["full_text"]

            parsed_delta = self._parse_domain_store_response(response)
            merged = self._merge_domain_store(current_store, parsed_delta)
            changed = json.dumps(merged, sort_keys=True) != json.dumps(current_store, sort_keys=True)
            current_store = merged

            fold_steps.append({
                "fold": i + 1,
                "customer": customer,
                "seller": seller,
                "changed": changed,
                "delta_preview": {c: list(b.keys()) for c, b in parsed_delta.items() if b},
            })
            print(f"    {'Updated' if changed else 'No new additions'}")

        self.domain_store = current_store
        rendered = self._render_domain_store(self.domain_store)
        print(f"  Domain store: {self._domain_store_size_str()}")

        with open(os.path.join(batch_dir, "domain_consolidation.json"), "w") as f:
            json.dump({
                "batch": batch_number,
                "folds": fold_steps,
                "store_after": self.domain_store,
                "rendered_after": rendered[:2000],
            }, f, indent=2, default=str)

        self.consolidation_history.append({
            "batch": batch_number,
            "type": "domain_store",
            "folds": len(fold_steps),
            "entities_after": self._domain_store_size_str(),
        })

    DOMAIN_CONSOLIDATION_THRESHOLD = 30000  # chars — compress domain text above this

    def _consolidate_domain_store_legal(self, successful_runs: list, batch_number: int, batch_dir: str):
        """Three-phase legal domain store update:
          Phase 1 — per-run parallel extraction of transferable legal facts.
          Phase 2 — single LLM call merging candidates into the current prose store.
          Phase 3 — compression when the store grows past DOMAIN_CONSOLIDATION_THRESHOLD.
        """
        # Phase 1 — extract candidate facts from each run in parallel
        candidates_by_run = self._extract_domain_facts_legal_parallel(successful_runs, batch_dir)

        # Phase 2 — merge candidates into current store (only if we have any)
        if candidates_by_run:
            self._merge_domain_facts_legal(candidates_by_run, batch_number, batch_dir)
        else:
            print(f"  Domain store: no candidate facts extracted this batch, skipping merge")

        # Phase 3 — compress only if the store is above threshold
        self._compress_domain_store_legal_if_needed(batch_number, batch_dir)

    def _extract_domain_facts_legal_parallel(self, successful_runs: list, batch_dir: str) -> dict:
        """Per-run LLM extraction of up to 5 transferable legal facts.

        Returns {run_id: {"case_name": str, "facts": [str, ...]}}. Facts are filtered
        to reject anything that mentions the case name or either party — anti-leakage.
        """
        if not successful_runs:
            print(f"  Phase 1: no successful runs, skipping extraction")
            return {}

        llm = QwenManager(base_urls=self.base_urls)
        candidates: dict = {}
        cand_lock = threading.Lock()

        system_prompt = (
            "You extract ONLY transferable legal doctrine (standards, tests, statutory "
            "frameworks, precedent rules) from case-specific research. You never output "
            "case-specific facts, party names, or holdings tied to the case under study."
        )

        def _extract_one(run):
            case_name = (run.get("case_name") or "").strip()
            first_party = (run.get("first_party") or "").strip()
            second_party = (run.get("second_party") or "").strip()
            evidence = self._build_run_evidence(run)
            if not evidence or len(evidence) < 100:
                return run, []

            prompt = (
                "# Legal Domain Fact Extraction\n\n"
                "You are extracting TRANSFERABLE legal knowledge from research on a specific Supreme\n"
                "Court case. The output will be stored in a long-term knowledge base and reused when\n"
                "researching FUTURE cases, so it must not leak this case.\n\n"
                "## Current case (for context only — do NOT reference it in your output)\n"
                f"Case: {case_name}\n"
                f"Parties: {first_party} v. {second_party}\n\n"
                "## Research evidence from this case\n"
                f"{evidence[:15000]}\n\n"
                "## Extraction rules\n"
                "A fact is transferable ONLY if it:\n"
                "  - Describes a legal doctrine, standard of review, constitutional test,\n"
                "    precedent rule, or statutory framework.\n"
                "  - Applies to OTHER cases, not just this one.\n"
                f"  - Does NOT mention \"{case_name}\", \"{first_party}\", or \"{second_party}\" by name.\n"
                "  - Is concrete enough to inform future research (not a vague platitude).\n\n"
                "Bad examples (reject):\n"
                "  - \"The petitioner won this case\" — case-specific.\n"
                f"  - \"{case_name} holds that X\" — mentions the case.\n"
                "  - \"Courts should apply the law fairly\" — vague.\n\n"
                "Good examples (accept):\n"
                "  - \"Under Chevron, courts first ask whether the statute is ambiguous, then whether\n"
                "    the agency's interpretation is reasonable.\"\n"
                "  - \"AEDPA § 2254(d) bars federal habeas relief unless the state court's decision\n"
                "    was contrary to, or an unreasonable application of, clearly established federal law.\"\n"
                "  - \"Qualified immunity protects officials unless the right violated was clearly\n"
                "    established at the time.\"\n\n"
                "## Output format\n"
                "Return ONLY a JSON array of fact strings. Maximum 5 items. Empty array if none.\n"
                "Example: [\"Fact one.\", \"Fact two.\"]\n"
            )

            try:
                resp = llm.call(
                    messages=[{"role": "user", "content": prompt}],
                    system_prompt=system_prompt,
                    temperature=0.3,
                    thinking=False,
                    timeout=90,
                    max_retries=2,
                )
                text = (resp.get("message") or resp.get("full_text") or "") if isinstance(resp, dict) else (resp or "")
            except Exception as e:
                print(f"    [WARN] domain extract failed for '{case_name}': {e}")
                return run, []

            # Parse JSON array (best-effort: first [...] block in the response)
            facts: list = []
            try:
                m = re.search(r"\[.*\]", text, re.DOTALL)
                if m:
                    arr = json.loads(m.group(0))
                    if isinstance(arr, list):
                        facts = [str(x).strip() for x in arr if isinstance(x, str) and x.strip()]
            except Exception:
                facts = []

            # Anti-leakage filter: drop any fact that names the case or either party
            blocked = [t.lower() for t in (case_name, first_party, second_party) if t and len(t) > 2]
            safe_facts: list = []
            for f in facts[:5]:
                fl = f.lower()
                if any(bt in fl for bt in blocked):
                    continue
                safe_facts.append(f)
            return run, safe_facts

        n_workers = max(1, min(len(successful_runs), 10))
        print(f"  Phase 1: extracting domain facts from {len(successful_runs)} runs (parallel, workers={n_workers})...")
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            futures = {pool.submit(_extract_one, run): run for run in successful_runs}
            for fut in as_completed(futures):
                try:
                    run, facts = fut.result()
                except Exception as e:
                    print(f"    [WARN] extraction future failed: {e}")
                    continue
                if facts:
                    with cand_lock:
                        candidates[id(run)] = {
                            "case_name": (run.get("case_name") or "").strip(),
                            "facts": facts,
                        }

        total_facts = sum(len(v["facts"]) for v in candidates.values())
        print(f"  Phase 1: extracted {total_facts} candidate facts from {len(candidates)} run(s)")
        return candidates

    def _merge_domain_facts_legal(self, candidates_by_run: dict, batch_number: int, batch_dir: str) -> None:
        """Single LLM call that merges new fact candidates into the current prose store."""
        if not candidates_by_run:
            return

        llm = QwenManager(base_urls=self.base_urls)
        current_store = (self.domain_store or "").strip()

        candidate_lines = []
        for data in candidates_by_run.values():
            case_name = data.get("case_name", "?")
            for fact in data.get("facts", []):
                candidate_lines.append(f"- (from research on {case_name}): {fact}")
        candidates_text = "\n".join(candidate_lines)

        prompt = (
            "# Legal Domain Knowledge Base — Merge\n\n"
            "You maintain a long-term legal knowledge base used by a Supreme Court case prediction\n"
            "system. This knowledge is reused across all future cases, so it must be transferable\n"
            "doctrine — never case-specific facts or party names.\n\n"
            "## Current Knowledge Base\n"
            f"{current_store if current_store else '(empty — this is the first batch)'}\n\n"
            "## New Candidate Facts From This Batch\n"
            f"{candidates_text}\n\n"
            "## Merge Rules\n"
            "- Add genuinely new facts to the base.\n"
            "- Skip candidates that merely restate something already present.\n"
            "- Merge near-duplicates (e.g. two facts about Chevron deference → one).\n"
            "- Group related facts by legal topic (standards of review, constitutional\n"
            "  doctrines, statutory frameworks, habeas, qualified immunity, etc.).\n"
            "- DROP any fact that names a specific case or party — this is a hard rule.\n"
            "- Preserve everything already in the current base that remains correct.\n\n"
            "## Output\n"
            "Return the FULL updated knowledge base as clean prose/bulleted text.\n"
            "No JSON, no markdown fences, no preamble."
        )

        try:
            resp = llm.call(
                messages=[{"role": "user", "content": prompt}],
                system_prompt="You maintain a legal knowledge base of transferable doctrine, never case-specific facts.",
                temperature=0.3,
                thinking=True,
                timeout=180,
                max_retries=2,
            )
            new_store = ((resp.get("message") or resp.get("full_text") or "") if isinstance(resp, dict) else (resp or "")).strip()
        except Exception as e:
            print(f"    [WARN] domain merge call failed: {e}")
            return

        before_len = len(current_store)
        if new_store and len(new_store) > 50:
            self.domain_store = new_store
            print(f"  Phase 2: domain store {before_len} → {len(new_store)} chars")
        else:
            print(f"    [WARN] merge produced empty/too-short output, keeping original store")

        try:
            with open(os.path.join(batch_dir, "domain_consolidation.json"), "w") as f:
                json.dump({
                    "batch": batch_number,
                    "candidates": [
                        {"case_name": d.get("case_name", ""), "facts": d.get("facts", [])}
                        for d in candidates_by_run.values()
                    ],
                    "chars_before": before_len,
                    "chars_after": len(self.domain_store),
                    "store_after_preview": self.domain_store[:2000],
                }, f, indent=2, default=str)
        except Exception as e:
            print(f"    [WARN] failed to write domain_consolidation.json: {e}")

        self.consolidation_history.append({
            "batch": batch_number,
            "type": "domain_store_legal_merge",
            "num_candidate_facts": sum(len(d.get("facts", [])) for d in candidates_by_run.values()),
            "chars_before": before_len,
            "chars_after": len(self.domain_store),
        })

    def _compress_domain_store_legal_if_needed(self, batch_number: int, batch_dir: str) -> None:
        """Compress the prose domain store when it exceeds DOMAIN_CONSOLIDATION_THRESHOLD."""
        store = (self.domain_store or "").strip()
        if not store:
            return
        if len(store) < self.DOMAIN_CONSOLIDATION_THRESHOLD:
            print(f"  Phase 3: domain store {len(store)} chars (below threshold, no compression)")
            return

        print(f"  Phase 3: domain store {len(store)} chars > {self.DOMAIN_CONSOLIDATION_THRESHOLD}, compressing...")
        llm = QwenManager(base_urls=self.base_urls)

        response = llm.call(
            messages=[{"role": "user", "content": f"## Current Domain Knowledge\n{store}"}],
            system_prompt=(
                "You are consolidating a legal knowledge base used by a Supreme Court case prediction system. "
                "The knowledge below has grown through multiple batches and may contain duplicates, "
                "redundancies, or poorly organized content.\n\n"
                "Your task: Rewrite this into a clean, well-organized, deduplicated knowledge base. "
                "Group by legal concept (e.g., standards of review, constitutional doctrines, precedent chains). "
                "Preserve ALL factual content — do not drop any legal principles, tests, or precedent relationships. "
                "Remove exact duplicates and merge near-duplicates. "
                "Output the consolidated text directly — no JSON, no markdown fences, just clean organized text."
            ),
            thinking=True,
            temperature=0.3,
            timeout=120,
            max_retries=2,
        )
        raw = ((response.get("message") or response.get("full_text") or "") if isinstance(response, dict) else (response or "")).strip()

        if raw and len(raw) > 50:
            before_len = len(store)
            self.domain_store = raw
            print(f"  Phase 3: compressed {before_len} → {len(raw)} chars")
        else:
            print(f"  Phase 3: compression produced empty/short output, keeping original")

        self.consolidation_history.append({
            "batch": batch_number,
            "type": "domain_store_legal_compress",
            "chars_before": len(store),
            "chars_after": len(self.domain_store),
        })

    # ────────────────────────────────────────────────────────────
    # Phase B: Batch scoring
    # ────────────────────────────────────────────────────────────

    def _score_batch(self, successful_runs: list, batch_samples: list, batch_number: int, batch_dir: str) -> dict:
        """Score all successful runs in this batch against ground truth.
        Returns {sample_idx: {"summary": ..., "evaluation": ...}} or empty dict on failure."""
        print(f"\n  --- Batch Scoring ---")

        # Build a lookup from sample_idx → ground truth sample
        sample_lookup = {}
        for run in successful_runs:
            idx = run.get("sample_idx")
            if idx is None:
                continue
            # Find the original sample with ground truth
            for s in batch_samples:
                if self._sample_matches_run(s, run):
                    sample_lookup[idx] = (run, s)
                    break

        if not sample_lookup:
            print(f"  No samples matched for scoring")
            return {}

        print(f"  Scoring {len(sample_lookup)} samples...")
        scores = {}

        if self.task_mode == "legal":
            scores = self._score_batch_legal(sample_lookup, batch_number, batch_dir, successful_runs)
        else:
            scores = self._score_batch_sales(sample_lookup, batch_number, batch_dir, successful_runs)

        return scores

    def _score_batch_sales(self, sample_lookup: dict, batch_number: int, batch_dir: str, successful_runs: list) -> dict:
        """Sales-mode scoring using evaluate_root_answer (VP coverage)."""
        scores = {}

        def _score_single(idx, run, sample):
            gt = sample.get("ground_truth_pitch", {})
            if isinstance(gt, dict):
                gt_points = gt.get("Value_Proposition", [])
            elif isinstance(gt, list):
                gt_points = gt
            else:
                gt_points = []
            gt_points = [str(x).strip() for x in gt_points if str(x).strip()]

            if not gt_points:
                return idx, None

            answer = (run.get("answer") or "").strip()
            if not answer:
                return idx, None

            try:
                result = evaluate_root_answer(gt_points, answer)
                return idx, result
            except Exception as e:
                print(f"    [WARN] Scoring failed for sample {idx}: {e}")
                return idx, None

        with ThreadPoolExecutor(max_workers=min(len(sample_lookup), 20)) as pool:
            futures = {
                pool.submit(_score_single, idx, run, sample): idx
                for idx, (run, sample) in sample_lookup.items()
            }
            for fut in as_completed(futures):
                try:
                    idx, result = fut.result()
                    if result is not None:
                        scores[idx] = result
                        summary = result.get("summary", {})
                        print(f"    Sample {idx}: avg_score={summary.get('average_score', 0):.2f} "
                              f"coverage={summary.get('normalized_score', 0):.2f}")
                except Exception as e:
                    print(f"    [ERROR] Scoring exception: {e}")

        if scores:
            avg_score = sum(s["summary"]["average_score"] for s in scores.values()) / len(scores)
            avg_normalized = sum(s["summary"]["normalized_score"] for s in scores.values()) / len(scores)
            print(f"  Batch avg_score={avg_score:.3f} coverage={avg_normalized:.3f} ({len(scores)} scored)")

            # Save scores
            with open(os.path.join(batch_dir, "batch_scores.json"), "w") as f:
                json.dump({
                    "batch": batch_number,
                    "num_scored": len(scores),
                    "avg_score": round(avg_score, 3),
                    "avg_normalized": round(avg_normalized, 3),
                    "per_sample": {
                        str(idx): {
                            "average_score": s["summary"]["average_score"],
                            "normalized_score": s["summary"]["normalized_score"],
                            "num_gt_points": s["summary"].get("total_points", 0),
                        }
                        for idx, s in scores.items()
                    },
                }, f, indent=2, default=str)

            self.score_history.append({
                "batch": batch_number,
                "avg_score": round(avg_score, 3),
                "avg_normalized": round(avg_normalized, 3),
                "num_scored": len(scores),
            })

            # Attach scores to runs for downstream use
            for idx, score_data in scores.items():
                for run in successful_runs:
                    if run.get("sample_idx") == idx:
                        run["score"] = score_data["summary"]["average_score"]
                        run["coverage"] = score_data["summary"]["normalized_score"]
                        run["score_data"] = score_data
                        # Build coverage_report from evaluations for decomposition reflection
                        run["coverage_report"] = self._build_coverage_report_from_evaluations(score_data)
                        break
        else:
            print(f"  No samples could be scored (no ground truth or answers)")

        return scores

    def _judge_prediction_correct(self, answer: str, actual_winner: str,
                                   first_party: str, second_party: str) -> tuple[bool, str]:
        """Ask LLM directly: did this answer predict the correct winner? Returns (correct, predicted_label)."""
        llm = QwenManager(base_urls=self.base_urls)
        prompt = f"""You are scoring a legal case prediction.

The two parties are:
- Petitioner: {first_party}
- Respondent: {second_party}

The actual winning party was: {actual_winner}

Prediction answer to score:
{answer}

Does this prediction correctly identify "{actual_winner}" as the winner?

Reply with exactly two lines in this format:
CORRECT: <yes or no>
PREDICTED: <the party name this answer predicts will win, or UNCLEAR if no clear prediction>"""

        try:
            response = llm.call(
                [{"role": "user", "content": prompt}],
                system_prompt="You are a legal prediction scorer. Follow the exact output format.",
                thinking=True,
                timeout=30,
                max_retries=2,
            )
            raw = (response.get("message") or response.get("full_text") or "").strip() if isinstance(response, dict) else (response or "").strip()
            correct = False
            predicted_label = "UNCLEAR"
            for line in raw.splitlines():
                line = line.strip()
                if line.upper().startswith("CORRECT:"):
                    correct = "yes" in line.lower()
                elif line.upper().startswith("PREDICTED:"):
                    predicted_label = line.split(":", 1)[1].strip()
            return correct, predicted_label
        except Exception as e:
            print(f"    [WARN] Scoring judge failed: {e}")
            return False, "UNCLEAR"

    def _score_batch_legal(self, sample_lookup: dict, batch_number: int, batch_dir: str, successful_runs: list) -> dict:
        """Legal-mode binary scoring: LLM judge decides correct/incorrect directly."""
        scores = {}

        def _score_single_legal(idx, run, sample):
            answer = (run.get("answer") or "").strip()
            if not answer:
                # Fallback: get root answer from answer_dict
                answers = run.get("answers", {})
                root_q = run.get("question", "")
                if root_q and root_q in answers:
                    entry = answers[root_q]
                    answer = (entry.get("answer", "") if isinstance(entry, dict) else str(entry)).strip()
                if not answer:
                    return idx, None

            actual_winner = sample.get("winning_party", "")
            first_party = sample.get("first_party", "")
            second_party = sample.get("second_party", "")

            correct, predicted_label = self._judge_prediction_correct(
                answer, actual_winner, first_party, second_party)
            score = 1 if correct else 0

            return idx, {
                "summary": {
                    "average_score": float(score),
                    "normalized_score": float(score),
                },
                "predicted_winner": predicted_label,
                "actual_winner": actual_winner,
                "correct": correct,
                "predicted_conclusion": answer[:500],
                "actual_conclusion": sample.get("conclusion", "")[:500],
            }

        with ThreadPoolExecutor(max_workers=min(len(sample_lookup), 20)) as pool:
            futures = {
                pool.submit(_score_single_legal, idx, run, sample): idx
                for idx, (run, sample) in sample_lookup.items()
            }
            for fut in as_completed(futures):
                try:
                    idx, result = fut.result()
                    if result is not None:
                        scores[idx] = result
                        symbol = "✓" if result["correct"] else "✗"
                        print(f"    Sample {idx}: {symbol} predicted={result['predicted_winner']} "
                              f"actual={result['actual_winner']}")
                except Exception as e:
                    print(f"    [ERROR] Scoring exception: {e}")

        if scores:
            num_correct = sum(1 for s in scores.values() if s.get("correct"))
            accuracy = num_correct / len(scores)
            print(f"  Batch accuracy={accuracy:.3f} ({num_correct}/{len(scores)} correct)")

            # Save scores
            with open(os.path.join(batch_dir, "batch_scores.json"), "w") as f:
                json.dump({
                    "batch": batch_number,
                    "num_scored": len(scores),
                    "num_correct": num_correct,
                    "accuracy": round(accuracy, 3),
                    "per_sample": {
                        str(idx): {
                            "correct": s["correct"],
                            "predicted_winner": s["predicted_winner"],
                            "actual_winner": s["actual_winner"],
                        }
                        for idx, s in scores.items()
                    },
                }, f, indent=2, default=str)

            self.score_history.append({
                "batch": batch_number,
                "avg_score": round(accuracy, 3),
                "avg_normalized": round(accuracy, 3),
                "num_scored": len(scores),
                "num_correct": num_correct,
            })

            # Attach scores to runs for downstream use
            for idx, score_data in scores.items():
                for run in successful_runs:
                    if run.get("sample_idx") == idx:
                        run["score"] = score_data["summary"]["average_score"]
                        run["coverage"] = score_data["summary"]["normalized_score"]
                        run["score_data"] = score_data
                        run["predicted_winner"] = score_data["predicted_winner"]
                        run["actual_winner"] = score_data["actual_winner"]
                        run["correct"] = score_data["correct"]
                        break
        else:
            print(f"  No samples could be scored")

        return scores

    def _build_coverage_report_from_evaluations(self, score_data: dict) -> dict:
        """Bridge evaluate_root_answer output to coverage_report format for decomposition reflection.

        Maps score >= 3 → 'found', score < 3 → 'missed'.
        """
        evals = score_data.get("evaluation", {}).get("evaluations", [])
        if not evals:
            return {}

        found, missed, details = [], [], []
        for ev in evals:
            point = ev.get("gt_summary", "")
            score = ev.get("score", 0)
            justification = ev.get("reasoning", ev.get("best_match_candidate_text", ""))
            if score >= 3:
                status = "found"
                found.append(point)
            else:
                status = "missed"
                missed.append(point)
            details.append({
                "point": point,
                "status": status,
                "detail": justification,
                "score": score,
            })

        total = len(details)
        found_rate = len(found) / total if total else 0.0
        return {
            "prospective_details": details,
            "prospective_found": found,
            "prospective_missed": missed,
            "prospective_coverage_rate": found_rate,
            "strict_found": [d["point"] for d in details if d["score"] >= 4],
            "strict_missed": [d["point"] for d in details if d["score"] < 4],
            "strict_coverage_rate": sum(1 for d in details if d["score"] >= 4) / total if total else 0.0,
        }

    # ────────────────────────────────────────────────────────────
    # Phase C (Legal): ReAct Analyzer Agent
    # ────────────────────────────────────────────────────────────

    def _react_analyze_batch(self, successful_runs: list, batch_samples: list, scores: dict,
                             batch_number: int, batch_dir: str) -> dict | None:
        """Two-stage ReAct analysis for legal mode.
        Stage 1: Per-sample analysis (parallel)
        Stage 2: Batch synthesis → cache update proposals
        """
        print(f"\n  --- ReAct Batch Analysis ---")

        # Build run-sample pairs with score data
        scored_pairs = []
        for run in successful_runs:
            idx = run.get("sample_idx")
            if idx is None or idx not in scores:
                continue
            # Find matching sample
            for s in batch_samples:
                if self._sample_matches_run(s, run):
                    scored_pairs.append((run, s, scores[idx]))
                    break

        if not scored_pairs:
            print(f"  No scored pairs for analysis")
            return None

        # Stage 1: Per-sample analysis (parallel)
        print(f"  Stage 1: Analyzing {len(scored_pairs)} samples...")
        per_sample_reports = []

        with ThreadPoolExecutor(max_workers=min(len(scored_pairs), 10)) as pool:
            futures = {
                pool.submit(self._analyze_single_run, run, sample, score_data, batch_dir): run.get("sample_idx")
                for run, sample, score_data in scored_pairs
            }
            for fut in as_completed(futures):
                idx = futures[fut]
                try:
                    report = fut.result()
                    if report:
                        per_sample_reports.append(report)
                        symbol = "✓" if report.get("prediction_correct") else "✗"
                        print(f"    {symbol} Sample {idx}: {report.get('sample_name', '?')[:50]}")
                except Exception as e:
                    print(f"    [ERROR] Analysis failed for sample {idx}: {e}")

        if not per_sample_reports:
            print(f"  No analysis reports generated")
            return None

        # Stage 2: Batch synthesis
        print(f"\n  Stage 2: Synthesizing {len(per_sample_reports)} reports...")
        synthesis = self._synthesize_batch_learnings(per_sample_reports, batch_number, batch_dir)

        return synthesis

    def _analyze_single_run(self, run: dict, sample: dict, score_data: dict, batch_dir: str) -> dict | None:
        """Stage 1: ReAct agent analyzes a single run's prediction."""
        llm = QwenManager(base_urls=self.base_urls)

        correct = score_data.get("correct", False)
        predicted_winner = score_data.get("predicted_winner", "?")
        actual_winner = score_data.get("actual_winner", "?")
        answer = (run.get("answer") or "").strip()
        if not answer:
            answers = run.get("answers", {})
            root_q = run.get("question", "")
            if root_q and root_q in answers:
                entry = answers[root_q]
                answer = (entry.get("answer", "") if isinstance(entry, dict) else str(entry)).strip()
        conclusion = sample.get("conclusion", "")

        # Build full question tree (all levels, no clipping)
        tree = run.get("question_tree", {})

        def _render_tree_node(question, depth=0):
            indent = "  " * depth
            parts = [f"{indent}- {question}"]
            children = tree.get(question, [])
            for child in children:
                parts.extend(_render_tree_node(child, depth + 1))
            return parts

        root_q = run.get("question", "")
        if root_q and tree:
            tree_parts = _render_tree_node(root_q, depth=0)
            tree_summary = "\n".join(tree_parts)
        else:
            tree_summary = "(no tree data)"

        # Build reflection log summary
        reflection_log = run.get("reflection_log", [])
        reflection_summary = ""
        if reflection_log:
            actions = []
            for entry in reflection_log[:6]:
                action = entry.get("action", "?")
                if action == "add":
                    actions.append(f"ADD: {entry.get('question', '?')[:80]}")
                elif action == "decompose_deeper":
                    actions.append(f"DECOMPOSE: {entry.get('node', '?')[:60]}")
            reflection_summary = "\n".join(actions)

        system_prompt = f"""You are analyzing a legal case prediction to understand what worked or failed in the research and reasoning process.

## Pipeline Context
{LEGAL_PIPELINE_CONTEXT}

## Current Caches
Craft knowledge ({len(self.craft_knowledge or '')} chars):
{(self.craft_knowledge or '')}

Domain store ({len(self.domain_store or '')} chars): {(self.domain_store or '')[:500] if self.domain_store else '(empty)'}

Decomposition rules:
{self._current_decomposition_rules_text()}

## Your Task
Write a detailed, thorough analysis of this sample. This report will be synthesized with other sample reports later, so be comprehensive — include all relevant details.

Important evaluation framing:
- The task is to PREDICT THE OUTCOME OF THE SCENARIO, not to recover or name the real underlying case.
- Treat correct winner prediction from legally relevant pre-decision reasoning as the primary objective.
- Do NOT treat failure to identify the exact real case name as a core error by itself.
- Only discuss case-name recovery or exact-case identification when it materially affects reasoning quality, indicates likely outcome leakage, or causes the model to rely on the wrong authorities.
- Distinguish clearly between:
  1. legitimate reasoning from analogous precedents or doctrinal patterns, and
  2. suspicious behavior that appears to recover the exact case/outcome rather than predict from the scenario.

Your analysis should cover:
1. What happened: Was the prediction correct? What did the model predict and why?
2. Reasoning strengths: What did the research process get right? Which sub-questions were well-formed? Which web searches found useful information?
3. Reasoning weaknesses: Where did the reasoning break down? What legal principles were misapplied or missed entirely? If the model referenced the wrong case, explain why that matters for the reasoning rather than treating misidentification itself as the main failure.
4. Missed legal principles: What doctrines, standards, or precedents should the model have known or researched?
5. Decomposition assessment: Was the question tree effective? Were the sub-questions well-targeted? What sub-questions were missing?
6. Comparison with ground truth: How does the model's reasoning compare with the actual conclusion? Where do they diverge?
7. Suggested improvements: What procedural strategies would help? What factual knowledge should be stored for future cases? Prioritize scenario-based prediction under date restrictions over recovering exact case identity.

Write in prose with section headers. Be specific and detailed."""

        user_prompt = f"""## Case: {sample.get('name', '?')}
Petitioner: {sample.get('first_party', '?')} | Respondent: {sample.get('second_party', '?')}
Term: {sample.get('term', '?')}

## Prediction Result
Predicted winner: {predicted_winner}
Actual winner: {actual_winner}
Correct: {correct}

## Model's Answer
{answer}

## Ground Truth Conclusion
{conclusion}

## Question Tree
{tree_summary}

## Reflection Actions
{reflection_summary}"""

        try:
            response = llm.call(
                [{"role": "user", "content": user_prompt}],
                system_prompt=system_prompt,
                thinking=True,
                timeout=120,
                max_retries=2,
            )
            report_text = (response.get("message") or response.get("full_text") or "").strip()
            if not report_text:
                return None

            # Save individual report to disk
            report_path = os.path.join(batch_dir, f"analysis_{run.get('sample_idx', 0):03d}.txt")
            with open(report_path, "w") as f:
                f.write(report_text)

            return {
                "sample_name": sample.get("name", "?"),
                "prediction_correct": correct,
                "predicted_winner": predicted_winner,
                "actual_winner": actual_winner,
                "analysis_text": report_text,
            }
        except Exception as e:
            print(f"    [WARN] Analysis failed for {sample.get('name', '?')}: {e}")
            return None

    def _synthesize_batch_learnings(self, per_sample_reports: list, batch_number: int, batch_dir: str) -> dict | None:
        """Stage 2: Synthesize all per-sample reports into cache update proposals."""
        llm = QwenManager(base_urls=self.base_urls)

        num_correct = sum(1 for r in per_sample_reports if r.get("prediction_correct"))
        num_total = len(per_sample_reports)

        # Build reports summary from free-form analysis texts
        reports_text = ""
        for i, report in enumerate(per_sample_reports):
            symbol = "CORRECT" if report.get("prediction_correct") else "INCORRECT"
            reports_text += f"\n{'='*60}\n"
            reports_text += f"Sample {i+1}: {report.get('sample_name', '?')} [{symbol}]\n"
            reports_text += f"Predicted: {report.get('predicted_winner', '?')} | Actual: {report.get('actual_winner', '?')}\n"
            reports_text += f"{'='*60}\n"
            analysis = report.get("analysis_text", "(no analysis)")
            reports_text += analysis
            reports_text += "\n"

        # Current caches for context
        current_craft_preview = (self.craft_knowledge or "")
        current_decomp_rules = self._current_decomposition_rules_text()
        system_prompt = f"""You synthesize per-sample analysis reports into concrete cache updates for a legal case prediction pipeline.

## Pipeline Context
{LEGAL_PIPELINE_CONTEXT}

## How Your Outputs Are Used Downstream
Your synthesis directly updates three caches that are injected into future predictions:

1. **craft_updates** → Appended to CRAFT KNOWLEDGE (procedural strategies). This is injected into the decomposition prompt and the solver agent. It tells the system HOW to research and reason about legal cases. Think: "When you see X type of case, research Y first" or "Always check Z before concluding." These should be transferable strategies that help across many cases, not case-specific facts.

2. **domain_updates** → Appended to DOMAIN STORE (declarative facts). This is a plain text knowledge base injected into the solver agent's context. It tells the system WHAT it knows factually. Think: legal doctrines, precedent relationships, constitutional test definitions. Write in clear prose — organize by legal concept, not by case name. Current store: {len(self.domain_store or '')} chars.

3. **decomposition_rule_updates** → Updates DECOMPOSITION RULES that guide how questions are broken into sub-questions. rules_to_add become new rules, rules_to_weaken get deprioritized. These control the tree structure of future predictions.

## Current Cache State
Batch: {batch_number} | Accuracy: {num_correct}/{num_total}
Craft knowledge ({len(self.craft_knowledge or '')} chars): {current_craft_preview if current_craft_preview.strip() else '(empty)'}
Domain store ({len(self.domain_store or '')} chars): {(self.domain_store or '') if self.domain_store else '(empty)'}
Current decomposition rules ({len(self._visible_decomposition_rules_from_state(self.decomposition_rule_state))} active):
{current_decomp_rules if current_decomp_rules.strip() else '(empty)'}

## Instructions
Synthesize the per-sample reports into actionable updates. Focus on PATTERNS across samples, not one-off issues.
- Task description: future runs are evaluated on predicting the outcome of an anonymized legal scenario, not on recovering the exact real-world case identity.
- Constraints / method: party- or case-identifying PII may be removed before solving, and web research is date-restricted to pre-decision materials to prevent direct answer lookup.
- Evaluation guidance: reward learnings that improve scenario-based reasoning from analogous precedents, doctrinal patterns, statutory interpretation, and other pre-decision materials.
- Treat exact-case recovery, final opinion details, vote splits, or other outcome-linked metadata as potential leakage signals rather than as the desired task objective.
- Only synthesize learnings about case-name recovery when the reports show that such recovery caused harmful reasoning, wrong authority selection, or likely protocol non-compliance.
- For craft_updates: Write strategies that would help the solver agent research and reason better on FUTURE unseen cases. Avoid case-specific advice.
- For domain_updates: Write plain text about generalizable legal facts — doctrinal tests, precedent chains, constitutional standards. Organize by legal concept, not by case name. This gets appended to the existing domain knowledge text.
- For decomposition_rule_updates: Propose rules that improve how prediction questions get broken into sub-questions.

Output a JSON object with:
- batch_analysis_summary: string (analysis of batch sentences summarizing patterns)
- craft_updates: string (procedural strategies)
- domain_updates: string (plain text about legal principles learned and to remember— will be appended to existing domain knowledge that may help on other cases prediction task)
- decomposition_rule_updates: object with rules_to_add, rules_to_keep, rules_to_weaken (each a list of strings)

Return ONLY valid JSON, no markdown fences."""

        try:
            response = llm.call(
                [{"role": "user", "content": f"## Per-Sample Analysis Reports\n{reports_text}"}],
                system_prompt=system_prompt,
                thinking=True,
                timeout=180,
                max_retries=2,
            )
            raw = (response.get("message") or response.get("full_text") or "").strip()
            raw = re.sub(r'^```json\s*', '', raw)
            raw = re.sub(r'\s*```$', '', raw)
            synthesis = json.loads(raw)

            # Save to disk
            synthesis_path = os.path.join(batch_dir, "react_synthesis.json")
            with open(synthesis_path, "w") as f:
                json.dump(synthesis, f, indent=2, default=str)
            print(f"  Synthesis saved to {synthesis_path}")
            print(f"  Summary: {synthesis.get('batch_analysis_summary', '')[:200]}")

            return synthesis
        except (json.JSONDecodeError, Exception) as e:
            print(f"  [ERROR] Synthesis failed: {e}")
            return None

    def _apply_decomp_rule_updates(self, decomp_updates: dict, batch_dir: str):
        """Apply decomposition rule updates from the ReAct analyzer synthesis."""
        rules_to_add = decomp_updates.get("rules_to_add", [])
        rules_to_weaken = decomp_updates.get("rules_to_weaken", [])

        batch_num = 0
        try:
            batch_num = int(os.path.basename(batch_dir).split("_")[-1])
        except (ValueError, IndexError):
            pass

        if rules_to_add:
            for rule_text in rules_to_add[:3]:  # cap at 3 new rules per batch
                rule_text = self._clean_rule_text(rule_text)
                key = self._canonical_rule_key(rule_text)
                if not key:
                    continue
                # Check for duplicates (fuzzy match against existing rules)
                already_exists = False
                for existing_key, existing_item in self.decomposition_rule_state.items():
                    if difflib.SequenceMatcher(None, rule_text.lower(), existing_item["text"].lower()).ratio() > 0.8:
                        already_exists = True
                        break
                if not already_exists:
                    self.decomposition_rule_state[key] = {
                        "text": rule_text,
                        "kind": "learned",
                        "support_count": 1,
                        "contradiction_count": 0,
                        "support_batches": [f"analyzer_b{batch_num}"],
                        "contradiction_batches": [],
                        "raw_variants": [rule_text],
                        "last_updated_batch": batch_num,
                    }
                    print(f"    + Decomp rule added: {rule_text[:80]}")

        if rules_to_weaken:
            for weak_text in rules_to_weaken:
                for existing_key, existing_item in self.decomposition_rule_state.items():
                    if difflib.SequenceMatcher(None, weak_text.lower(), existing_item["text"].lower()).ratio() > 0.6:
                        existing_item["contradiction_count"] = existing_item.get("contradiction_count", 0) + 2
                        existing_item["contradiction_batches"] = existing_item.get("contradiction_batches", []) + [f"analyzer_b{batch_num}"]
                        existing_item["last_updated_batch"] = batch_num
                        print(f"    ~ Decomp rule weakened: {existing_item['text'][:80]}")
                        break

    # ────────────────────────────────────────────────────────────
    # Phase C.1: Score-based meta-reflection
    # ────────────────────────────────────────────────────────────

    def _meta_reflect_on_scores(self, successful_runs: list, scores: dict, batch_number: int, batch_dir: str):
        """Contrast high-scoring vs low-scoring runs → supervised craft learnings."""
        print(f"\n  --- Meta-Reflection (score-based) ---")

        scored_runs = [r for r in successful_runs if r.get("score") is not None]
        if len(scored_runs) < 2:
            print(f"  Need at least 2 scored runs for contrast, got {len(scored_runs)}")
            return

        # Sort by score
        scored_runs.sort(key=lambda r: r.get("score", 0), reverse=True)

        # Top and bottom quartiles (at least 1 each)
        n = len(scored_runs)
        top_k = max(1, n // 4)
        bottom_k = max(1, n // 4)
        top_runs = scored_runs[:top_k]
        bottom_runs = scored_runs[-bottom_k:]

        # Don't reflect if all scores are similar (no contrast)
        top_avg = sum(r["score"] for r in top_runs) / len(top_runs)
        bottom_avg = sum(r["score"] for r in bottom_runs) / len(bottom_runs)
        if top_avg - bottom_avg < 0.5:
            print(f"  Score gap too small for meaningful contrast "
                  f"(top_avg={top_avg:.2f}, bottom_avg={bottom_avg:.2f})")
            return

        print(f"  Top {len(top_runs)} runs (avg={top_avg:.2f}) vs bottom {len(bottom_runs)} (avg={bottom_avg:.2f})")

        def _summarize_run(run):
            """Build a compact summary of a run for the meta-reflection prompt."""
            tree = run.get("question_tree", {})
            reflection_log = run.get("reflection_log", [])
            num_questions = sum(len(ch) for ch in tree.values())
            num_reflections = len(reflection_log)

            # Wave question types
            reflection_actions = []
            for entry in reflection_log:
                action = entry.get("action", "?")
                if action == "add":
                    reflection_actions.append(f"ADD: {entry.get('question', '?')[:80]}")
                elif action == "decompose_deeper":
                    reflection_actions.append(f"DECOMPOSE: {entry.get('node', '?')[:60]} -> {len(entry.get('sub_questions', []))} subs")

            # Get root children (wave 1 questions)
            root_children = []
            for parent, children in tree.items():
                if parent == run.get("question"):
                    root_children = children[:8]

            answer_preview = (run.get("answer") or "")[:400]

            # Task-aware identity + score header
            if self.task_mode == "legal":
                case_name = run.get("case_name", "?")
                first_party = run.get("first_party", "?")
                second_party = run.get("second_party", "?")
                term = run.get("term", "?")
                correct = run.get("correct")
                correct_str = "CORRECT" if correct is True else ("INCORRECT" if correct is False else "?")
                predicted = run.get("predicted_winner", "?")
                actual = run.get("actual_winner", "?")
                identity_line = (
                    f"Case: {case_name} | Parties: {first_party} v. {second_party} | Term: {term}"
                )
                score_line = (
                    f"Verdict: {correct_str} | Predicted: {predicted} | Actual: {actual} | "
                    f"Score: {run.get('score', 0):.2f}"
                )
            else:
                identity_line = (
                    f"Seller: {run.get('seller','?')} | Customer: {run.get('customer','?')} | "
                    f"Industry: {run.get('industry','?')}"
                )
                score_line = f"Score: {run.get('score', 0):.2f} | Coverage: {run.get('coverage', 0):.2f}"

            return (
                f"{identity_line}\n"
                f"{score_line}\n"
                f"Questions: {num_questions} | Reflections: {num_reflections}\n"
                f"Wave 1 questions:\n" + "\n".join(f"  - {q[:100]}" for q in root_children) + "\n"
                f"Reflection actions:\n" + "\n".join(f"  - {a}" for a in reflection_actions[:6]) + "\n"
                f"Answer preview: {answer_preview}"
            )

        top_summaries = "\n\n---\n\n".join(_summarize_run(r) for r in top_runs)
        bottom_summaries = "\n\n---\n\n".join(_summarize_run(r) for r in bottom_runs)

        llm = QwenManager(base_urls=self.base_urls)

        # Include previous meta-reflection learnings so the LLM can rewrite/update them
        prev_meta = self.meta_reflection_learnings or "(none — first batch with scores)"

        # Task-aware score scale + specificity phrasing
        if self.task_mode == "legal":
            score_scale = "/1.0"        # binary correctness 0 or 1
            high_label = "Correctly-Predicted Runs"
            low_label = "Incorrectly-Predicted Runs"
            specificity_phrase = "one case or one party pairing"
            task_framing = (
                "This is a Supreme Court case OUTCOME PREDICTION task under date-restricted web search. "
                "High-scoring runs correctly identified the winning party from pre-decision research; "
                "low-scoring runs predicted the wrong winner. "
                "Focus learnings on legal reasoning methodology and decomposition strategy — "
                "NOT on recovering the exact real case name or post-decision summaries."
            )
        else:
            score_scale = "/5.0"
            high_label = "High-Scoring Runs"
            low_label = "Low-Scoring Runs"
            specificity_phrase = "one seller/customer"
            task_framing = ""

        prompt = f"""You are analyzing the results of a research pipeline to identify what methodology differences lead to higher quality answers.
{task_framing}

## {high_label} (avg score: {top_avg:.2f}{score_scale})
{top_summaries}

## {low_label} (avg score: {bottom_avg:.2f}{score_scale})
{bottom_summaries}

## Previous Meta-Reflection Learnings (from earlier batches)
{prev_meta}

## Your Task
Compare the high-scoring and low-scoring runs. Produce an UPDATED set of 5-10 meta-reflection learnings by:
- Keeping still-valid learnings from the previous set
- Adding new insights from this batch's score contrast
- Merging/deduplicating overlapping learnings
- Removing any that are contradicted by new evidence

Focus on:
- What QUESTION TYPES did high-scoring runs ask that low-scoring ones missed?
- What RESEARCH ANGLES were explored vs ignored?
- What REFLECTION DECISIONS led to better coverage?
- What DECOMPOSITION PATTERNS produced deeper, more specific answers?

Write each learning as "I have learned that..." — these are GENERALIZABLE (not specific to {specificity_phrase}).
Output ONLY the complete rewritten learnings list — no headers, no JSON. This REPLACES the previous set entirely."""

        try:
            response = llm.call(
                messages=[{"role": "user", "content": prompt}],
                system_prompt="You are a meta-learning system analyzing research quality. Produce an updated set of score-based methodology learnings by integrating new observations with previous learnings.",
                temperature=0.3,
                thinking=True,
                timeout=90,
                max_retries=2,
            )
            response_text = (response.get("message") or response.get("full_text") or "").strip()

            if response_text and len(response_text) > 30:
                meta_before = self.meta_reflection_learnings
                self.meta_reflection_learnings = response_text
                print(f"  Meta-reflection learnings rewritten: {len(meta_before)} -> {len(self.meta_reflection_learnings)} chars")
            else:
                print(f"  Meta-reflection returned empty response, keeping previous learnings")

        except Exception as e:
            print(f"  [ERROR] Meta-reflection failed: {e}")

        # Save meta-reflection details
        with open(os.path.join(batch_dir, "meta_reflection.json"), "w") as f:
            json.dump({
                "batch": batch_number,
                "top_runs": [{"idx": r.get("sample_idx"), "score": r.get("score")} for r in top_runs],
                "bottom_runs": [{"idx": r.get("sample_idx"), "score": r.get("score")} for r in bottom_runs],
                "top_avg_score": round(top_avg, 3),
                "bottom_avg_score": round(bottom_avg, 3),
                "response": response_text if 'response_text' in dir() else "",
            }, f, indent=2, default=str)

        self.consolidation_history.append({
            "batch": batch_number,
            "type": "meta_reflection",
            "top_avg": round(top_avg, 3),
            "bottom_avg": round(bottom_avg, 3),
            "num_top": len(top_runs),
            "num_bottom": len(bottom_runs),
        })

    # ────────────────────────────────────────────────────────────
    # Phase C.2: Decomposition rule reflection (VP-coverage-based)
    # ────────────────────────────────────────────────────────────

    def _build_tree_string(self, run_data) -> str:
        tree_str = ""
        for parent, children in run_data.get("question_tree", {}).items():
            tree_str += f"Parent: {parent}\n"
            if children:
                for i, child in enumerate(children, 1):
                    tree_str += f"  {i}. {child}\n"
            tree_str += "\n"
        return tree_str

    def _parse_decomposition_update_response(self, response_text: str) -> dict:
        cleaned = self._clean_json_payload(response_text)
        if not cleaned:
            return {}
        parsed = None
        try:
            parsed = json.loads(cleaned)
        except json.JSONDecodeError:
            start = cleaned.find("{")
            end = cleaned.rfind("}")
            if start != -1 and end > start:
                try:
                    parsed = json.loads(cleaned[start:end + 1])
                except json.JSONDecodeError:
                    parsed = None
        if not isinstance(parsed, dict):
            return {}
        normalized = {}
        for field in ["rules_to_keep", "rules_to_add", "rules_to_weaken", "rules_to_remove_candidate"]:
            values = parsed.get(field)
            if isinstance(values, list):
                cleaned_values = []
                for value in values:
                    if not isinstance(value, str):
                        continue
                    rule = self._clean_rule_text(value)
                    if rule:
                        cleaned_values.append(rule)
                normalized[field] = cleaned_values
            else:
                normalized[field] = []
        normalized["summary"] = parsed.get("summary", "")
        return normalized

    def _parse_decomposition_canonicalization_response(self, response_text: str) -> dict:
        cleaned = self._clean_json_payload(response_text)
        if not cleaned:
            return {}
        parsed = None
        try:
            parsed = json.loads(cleaned)
        except json.JSONDecodeError:
            start = cleaned.find("{")
            end = cleaned.rfind("}")
            if start != -1 and end > start:
                try:
                    parsed = json.loads(cleaned[start:end + 1])
                except json.JSONDecodeError:
                    parsed = None
        if not isinstance(parsed, dict):
            return {}
        normalized = {}
        for field in ["rules_to_keep", "rules_to_add", "rules_to_weaken", "rules_to_remove_candidate"]:
            field_map = parsed.get(field)
            canonical_map = {}
            if isinstance(field_map, dict):
                for raw_rule, canonical_rule in field_map.items():
                    if not isinstance(raw_rule, str) or not isinstance(canonical_rule, str):
                        continue
                    raw_clean = self._clean_rule_text(raw_rule)
                    canonical_clean = self._clean_rule_text(canonical_rule)
                    if raw_clean and canonical_clean:
                        canonical_map[raw_clean] = canonical_clean
            normalized[field] = canonical_map
        return normalized

    def _canonicalize_decomposition_updates(self, updates: dict, llm) -> dict:
        raw_rules = []
        for field in ["rules_to_keep", "rules_to_add", "rules_to_weaken", "rules_to_remove_candidate"]:
            raw_rules.extend(updates.get(field, []))
        if not raw_rules:
            return {field: {} for field in ["rules_to_keep", "rules_to_add", "rules_to_weaken", "rules_to_remove_candidate"]}

        current_rules = [
            {
                "rule": item.get("text", "").strip(),
                "kind": item.get("kind", "learned"),
                "support_count": self._rule_support_count(item),
                "contradiction_count": self._rule_contradiction_count(item),
            }
            for item in (self.decomposition_rule_state or {}).values()
            if item.get("text")
        ]

        prompt = f"""You are cleaning and merging decomposition rules into canonical first-person rules.

Current canonical decomposition rules:
{json.dumps(current_rules, ensure_ascii=False, indent=2)}

Raw incremental rule updates from the latest batch:
{json.dumps(updates, ensure_ascii=False, indent=2)}

Your job:
- For each raw rule string, map it to a canonical rule string.
- If a raw rule matches an existing canonical rule in meaning, map it to that exact existing canonical rule text.
- If multiple raw rules are paraphrases of the same idea, map them to the same canonical rule.
- Keep the rule in FIRST PERSON.
- Preserve the inline `|| WHY: ...` format when the rule includes a reusable meta reason.
- If multiple raw rules share the same core rule but different `WHY` text, choose one concise reusable `WHY`.
- When deciding whether two rules match, compare the core rule before the `|| WHY:` clause rather than matching the `WHY` text literally.
- Remove company names, product names, batch-specific examples, and other narrow specifics whenever they are not essential to the rule.
- Preserve the core meaning of the rule.
- Do not invent extra rules that were not implied by the raw inputs.

Output ONLY valid JSON with this schema:
{{
  "rules_to_keep": {{"raw rule": "canonical rule"}},
  "rules_to_add": {{"raw rule": "canonical rule"}},
  "rules_to_weaken": {{"raw rule": "canonical rule"}},
  "rules_to_remove_candidate": {{"raw rule": "canonical rule"}}
}}
"""
        response = llm.call(
            messages=[{"role": "user", "content": prompt}],
            system_prompt=(
                "You canonicalize decomposition rules into generic first-person rules. "
                "Merge paraphrases, remove narrow names/examples, and return only JSON."
            ),
            temperature=0.1,
            thinking=False,
        )
        response_text = self._visible_response_text(response)
        canonical_updates = self._parse_decomposition_canonicalization_response(response_text)
        if canonical_updates:
            return {
                "canonical_updates": canonical_updates,
                "canonicalization_prompt": prompt,
                "canonicalization_response": response_text,
            }
        fallback = {}
        for field in ["rules_to_keep", "rules_to_add", "rules_to_weaken", "rules_to_remove_candidate"]:
            fallback[field] = {rule: rule for rule in updates.get(field, []) if rule}
        return {
            "canonical_updates": fallback,
            "canonicalization_prompt": prompt,
            "canonicalization_response": response_text,
        }

    def _merge_decomposition_rule_state(self, canonical_updates: dict, batch_number: int) -> dict:
        state = copy.deepcopy(self.decomposition_rule_state or self._bootstrap_decomposition_rule_state())
        for item in state.values():
            self._ensure_rule_batch_lists(item)

        def ensure_rule(canonical_rule: str, allow_create: bool = True):
            canonical_rule = self._clean_rule_text(canonical_rule)
            key = self._canonical_rule_key(canonical_rule)
            if not key:
                return None, None
            if key not in state and not allow_create:
                return key, None
            if key not in state:
                kind = "base" if canonical_rule in DEFAULT_DECOMPOSITION_RULES_LIST else "learned"
                state[key] = {
                    "text": canonical_rule,
                    "kind": kind,
                    "support_count": 0,
                    "contradiction_count": 0,
                    "support_batches": [],
                    "contradiction_batches": [],
                    "raw_variants": [canonical_rule],
                    "last_updated_batch": batch_number,
                }
            item = self._ensure_rule_batch_lists(state[key])
            if canonical_rule and item.get("kind") != "base":
                item["text"] = canonical_rule
            return key, item

        support_fields = ["rules_to_keep", "rules_to_add"]
        contradiction_fields = ["rules_to_weaken", "rules_to_remove_candidate"]
        support_canonical = {}
        contradiction_canonical = {}

        for field in support_fields:
            for raw_rule, canonical_rule in (canonical_updates.get(field) or {}).items():
                _, item = ensure_rule(canonical_rule)
                if item is None:
                    continue
                key = self._canonical_rule_key(canonical_rule)
                support_canonical.setdefault(key, set()).add(self._clean_rule_text(raw_rule))

        for field in contradiction_fields:
            for raw_rule, canonical_rule in (canonical_updates.get(field) or {}).items():
                _, item = ensure_rule(canonical_rule, allow_create=False)
                if item is None:
                    continue
                key = self._canonical_rule_key(canonical_rule)
                contradiction_canonical.setdefault(key, set()).add(self._clean_rule_text(raw_rule))

        for key, raw_rules in support_canonical.items():
            item = state.get(key)
            if not item:
                continue
            self._ensure_rule_batch_lists(item)
            batch_token = f"batch_{batch_number}"
            if batch_token not in item["support_batches"]:
                item["support_batches"].append(batch_token)
            item["support_count"] = len(item["support_batches"])
            item["last_updated_batch"] = batch_number
            item["raw_variants"] = sorted(set(item.get("raw_variants", [])) | {r for r in raw_rules if r})

        for key, raw_rules in contradiction_canonical.items():
            item = state.get(key)
            if not item:
                continue
            self._ensure_rule_batch_lists(item)
            batch_token = f"batch_{batch_number}"
            if batch_token not in item["contradiction_batches"]:
                item["contradiction_batches"].append(batch_token)
            item["contradiction_count"] = len(item["contradiction_batches"])
            item["last_updated_batch"] = batch_number
            item["raw_variants"] = sorted(set(item.get("raw_variants", [])) | {r for r in raw_rules if r})

        return state

    def _batch_reflect_decomposition(self, successful_runs: list, scores: dict, batch_number: int, batch_dir: str, batch_samples: list = None):
        """Analyze per-sample coverage to update decomposition rules with support/contradiction tracking.

        Sales mode: per-VP coverage analyses (one prompt per ground-truth VP point).
        Legal mode: per-sample ReAct Stage-1 analyses (one prompt per scored case,
            using correct/predicted/actual signal + full question tree).
        """
        print(f"\n  --- Decomposition Rule Reflection ---")

        scored_runs = [r for r in successful_runs if r.get("score") is not None]
        if not scored_runs:
            print(f"  No scored runs for decomposition reflection")
            return

        current_rules = self._current_decomposition_rules_text()
        llm = QwenManager(base_urls=self.base_urls)

        # ─────────────────────────────────────────────────────────────
        # Stage 1: Per-sample analyses (task-mode branch)
        # ─────────────────────────────────────────────────────────────
        all_vp_analyses = []

        if self.task_mode == "legal":
            # Legal branch — reuse ReAct Stage-1 _analyze_single_run per scored case.
            if not batch_samples:
                print(f"  [Decomposition/legal] batch_samples missing, cannot match runs — skipping")
                return

            legal_tasks = []
            for run_data in scored_runs:
                score_data = run_data.get("score_data")
                if not score_data:
                    continue
                matching_sample = None
                for s in batch_samples:
                    if self._sample_matches_run(s, run_data):
                        matching_sample = s
                        break
                if matching_sample is None:
                    continue
                legal_tasks.append((run_data, matching_sample, score_data))

            if legal_tasks:
                print(f"  [Decomposition/legal] Analyzing {len(legal_tasks)} scored samples via ReAct Stage-1...")

                def _analyze_legal(task):
                    run, sample, score_data = task
                    report = self._analyze_single_run(run, sample, score_data, batch_dir)
                    if not report:
                        return None
                    case_name = sample.get("name", "unknown")
                    first_party = sample.get("first_party", "?")
                    second_party = sample.get("second_party", "?")
                    # Reshape into the same dict shape Stage-2 synthesis expects.
                    # For legal we reuse the "vp"/"customer"/"industry" keys as generic
                    # labels — Stage-2 legal prompt (Option B) reads these as case id.
                    return {
                        "vp": f"Predict winner of {case_name}",
                        "status": "found" if report.get("prediction_correct") else "missed",
                        "customer": f"{first_party} v. {second_party}",
                        "industry": "legal",
                        "analysis": report.get("analysis_text", ""),
                        "predicted_winner": report.get("predicted_winner"),
                        "actual_winner": report.get("actual_winner"),
                    }

                with ThreadPoolExecutor(max_workers=min(len(legal_tasks), 10)) as pool:
                    futures = {pool.submit(_analyze_legal, t): t for t in legal_tasks}
                    for future in as_completed(futures):
                        try:
                            r = future.result()
                            if r is not None:
                                all_vp_analyses.append(r)
                        except Exception as e:
                            print(f"  [!] Legal stage-1 analysis error: {e}")

            if not all_vp_analyses:
                print(f"  No legal analyses produced, skipping rule update")
                return

            # Skip the sales per-VP task block below by jumping to synthesis.
            vp_tasks = []

        else:
            # Sales branch — per-VP coverage analyses (original path).
            vp_tasks = []
            for run_data in scored_runs:
                coverage = run_data.get("coverage_report")
                if not coverage:
                    continue
                coverage_details = coverage.get("prospective_details") or coverage.get("details") or []
                prospective_rate = coverage.get("prospective_coverage_rate", coverage.get("coverage_rate"))
                strict_rate = coverage.get("strict_coverage_rate")
                if not coverage_details:
                    continue

                prospective_rate_text = f"{prospective_rate:.0%}" if isinstance(prospective_rate, (int, float)) else str(prospective_rate)
                strict_rate_text = f"{strict_rate:.0%}" if isinstance(strict_rate, (int, float)) else str(strict_rate)
                customer = run_data.get("customer", "unknown")
                industry = run_data.get("industry", "unknown")
                tree_str = self._build_tree_string(run_data)

                for detail in coverage_details:
                    vp = detail["point"]
                    status = detail["status"]
                    explanation = detail.get("detail", "")

                    if status == "found":
                        prompt = f"""A research system decomposed a question into sub-questions, searched the web, and built research evidence.
A ground truth value proposition was SUCCESSFULLY supported in a PRE-DEAL pitch evaluation.

VP: {vp}
How it was supported: {explanation}
Prospective coverage rate for this sample: {prospective_rate_text}
Strict historical coverage rate for this sample: {strict_rate_text}

Question Decomposition:
{tree_str}

Current Question Decomposition Rules:
{current_rules if current_rules else "(None — first batch)"}

Briefly identify:
1. Which question(s) in the tree led to finding this VP?
2. Was a specific decomposition rule responsible for this success?

Output as:
STATUS: found
KEY_QUESTION: [the question that found it]
LEARNING_HELPED: [yes/no]
WHICH_LEARNING: [the learning text, or "None"]
"""
                    else:
                        prompt = f"""A research system decomposed a question into sub-questions, searched the web, and built research evidence.
A ground truth value proposition was NOT sufficiently supported in a PRE-DEAL pitch evaluation. Your main aim is to refine the question decomposition rules.

VP: {vp}
Why support was judged missing: {explanation}
Important: this is a PRE-DEAL evaluation. A point counts as covered when the research evidence supports a credible pitch through customer need + relevant product capability + grounded fit. Exact post-deal proof or realized metrics are not required.
Prospective coverage rate for this sample: {prospective_rate_text}
Strict historical coverage rate for this sample: {strict_rate_text}

Question Decomposition:
{tree_str}

Current Question Decomposition Rules:
{current_rules if current_rules else "(None — first batch)"}

Think step by step and be detailed with your reasoning:

STEP 1 — TREE CHECK: Does the tree contain any question that SHOULD have found this VP?
If yes → the problem is search/extraction, not decomposition.
If no → proceed to Step 2.

STEP 2 — LEARNING BLAME: Did a current decomposition rule CAUSE this miss?
If yes → identify which rule.
If no → proceed to Step 3.

STEP 3 — MISSED DIRECTION: What DIRECTION OF QUESTION was missing from the decomposition?

STEP 4 — LEARNING GAP: What new decomposition learning would fix this?

Output as:
STATUS: missed
TREE_HAD_RELEVANT_QUESTION: [yes/no]
ROOT_CAUSE: [decomposition / search_extraction / learning_caused / learning_gap]
MISSED_QUESTION_DIRECTION: [one missing direction, or "None"]
RESPONSIBLE_LEARNING: [text or "None"]
SUGGESTED_NEW_LEARNING: [a new first-person learning or "None"]
EXPLANATION: [reasoning]
"""
                    vp_tasks.append((prompt, {
                        "vp": vp,
                        "status": status,
                        "customer": customer,
                        "industry": industry,
                    }))

            if vp_tasks:
                print(f"  [Decomposition] Analyzing {len(vp_tasks)} VP coverage points...")

                def _analyze_vp(task):
                    prompt, meta = task
                    response = llm.call(
                        messages=[{"role": "user", "content": prompt}],
                        temperature=0.2,
                        thinking=True,
                    )
                    analysis = self._visible_response_text(response)
                    return {**meta, "analysis": analysis}

                with ThreadPoolExecutor(max_workers=min(len(vp_tasks), 20)) as pool:
                    futures = {pool.submit(_analyze_vp, task): task for task in vp_tasks}
                    for future in as_completed(futures):
                        try:
                            all_vp_analyses.append(future.result())
                        except Exception as e:
                            print(f"  [!] VP analysis error: {e}")

            if not all_vp_analyses:
                print(f"  No VP analyses produced, skipping rule update")
                return

        # Stage 2: Synthesize rule updates
        if self.task_mode == "legal":
            analyses_summary = "\n\n".join([
                f"[{a['status'].upper()}] Case: {a['vp'][:160]}\n"
                f"Parties: {a['customer']}\n"
                f"Predicted winner: {a.get('predicted_winner', '?')} | Actual winner: {a.get('actual_winner', '?')}\n"
                f"Analysis:\n{a['analysis'][:1200]}"
                for a in all_vp_analyses
            ])

            synthesis_prompt = f"""You are a researcher updating your Question Decomposition Rules for a Supreme Court case OUTCOME PREDICTION pipeline.

Below are per-case analysis reports. Each analyzes one case where the model either correctly or incorrectly predicted the winning party, using pre-decision research under a date-restricted web search.

CASE ANALYSES:

{analyses_summary}

---

Current Question Decomposition Rules:
{current_rules if current_rules else DEFAULT_DECOMPOSITION_RULES}

---

YOUR TASK:
Propose an INCREMENTAL update to the Question Decomposition Rules.

Rules:
- Write in FIRST PERSON as personal learnings.
- Focus ONLY on question decomposition (how the root question is broken into sub-questions), not on search-query phrasing.
- The objective is to surface the RIGHT LEGAL AXES early enough that the model can reason to the correct winner before deciding. Do NOT write rules aimed at recovering the exact real case name or post-decision summaries.
- For each INCORRECT-prediction case, reason through this chain before writing any rule:
  1. What kind of legal issue does this case present (constitutional claim type, doctrinal area, procedural posture, party roles)?
  2. Which decision axis (standard of review, test prongs, burden allocation, precedent strand, statutory text vs. purpose) would have pointed to the correct winner?
  3. What sub-question would have surfaced that axis earlier in the decomposition?
  4. Only then generalize into a reusable rule.
- For each CORRECT-prediction case, reason:
  1. Which sub-question in the tree was load-bearing for the correct outcome?
  2. Does a current rule likely caused that sub-question to appear? If so, mark it `keep`.
- Derive rules from observable input conditions in the root question and case facts, NOT from abstract phrases.
- Good rules should say WHEN they apply based on the input, for example:
  - when the claim is a free-exercise or establishment-clause claim
  - when the case turns on qualified immunity or § 1983 liability
  - when the posture is a facial vs. as-applied constitutional challenge
  - when the question involves statutory interpretation of a federal criminal statute
  - when the petitioner is a government entity defending against a civil-rights plaintiff
  - when the dispute involves preemption of state law by federal statute
  - when the controlling test has multiple prongs (e.g., strict scrutiny, Chevron, Lemon, etc.)
- Keep helpful current rules, modify harmful ones, and add new missing ones.
- Abstract away from specific case names, statutes, and parties.
- Do NOT rewrite the whole rule list from scratch.
- If unsure, prefer keeping a rule over removing it.
- Only mark a rule for weakening/removal if this batch gives clear evidence that it is overfit, harmful, or contradicted.
- For EVERY rule, append a concise meta reason using this exact format:
  `rule text || WHY: reason`
- The `WHY` clause should be meta and reusable, explaining the structural decomposition logic behind the rule (what legal axis it forces the tree to cover).
- Output ONLY valid JSON with this schema:
{{
  "rules_to_keep": ["..."],
  "rules_to_add": ["..."],
  "rules_to_weaken": ["..."],
  "rules_to_remove_candidate": ["..."],
  "summary": "one short paragraph"
}}
- Do NOT include markdown fences or any text before or after the JSON.
"""
        else:
            analyses_summary = "\n\n".join([
                f"[{a['status'].upper()}] VP: {a['vp'][:120]}\n"
                f"Customer: {a['customer']} ({a['industry']})\n"
                f"Analysis:\n{a['analysis'][:500]}"
                for a in all_vp_analyses
            ])

            synthesis_prompt = f"""You are a researcher updating your Question Decomposition Rules.

Below are decomposition-quality analyses from completed research runs.

VALUE PROPOSITION COVERAGE ANALYSES:

{analyses_summary}

---

Current Question Decomposition Rules:
{current_rules if current_rules else DEFAULT_DECOMPOSITION_RULES}

---

YOUR TASK:
Propose an INCREMENTAL update to the Question Decomposition Rules.

Rules:
- Write in FIRST PERSON as personal learnings.
- Focus ONLY on question decomposition, not search-query phrasing.
- For each VP example, first reason through this chain before writing any rule:
  1. Why would this VP matter for THIS specific sample, given the customer, seller, product, industry, and root question?
  2. What buyer concern, decision criterion, or evaluation dimension does that imply?
  3. What kind of question would have surfaced that concern earlier in the decomposition?
  4. Only then generalize that into a reusable rule.
- Derive rules from observable input conditions in the root question and customer context, not from abstract phrases like "value proposition direction".
- Good rules should say WHEN they apply based on the input, for example:
  - when the product is a technical platform
  - when the root implies deployment, migration, or implementation
  - when the customer is regulated or public sector
  - when the root combines a vendor offering with a partner platform or ecosystem
- Keep helpful current rules, modify harmful ones, and add new missing ones.
- Abstract away from specific facts and companies.
- Do NOT rewrite the whole rule list from scratch.
- If unsure, prefer keeping a rule over removing it.
- Only mark a rule for weakening/removal if this batch gives clear evidence that it is overfit, harmful, or contradicted.
- For EVERY rule, append a concise meta reason using this exact format:
  `rule text || WHY: reason`
- The `WHY` clause should be meta and reusable, explaining the structural decomposition logic behind the rule.
- Output ONLY valid JSON with this schema:
{{
  "rules_to_keep": ["..."],
  "rules_to_add": ["..."],
  "rules_to_weaken": ["..."],
  "rules_to_remove_candidate": ["..."],
  "summary": "one short paragraph"
}}
- Do NOT include markdown fences or any text before or after the JSON.
"""

        print("  [Decomposition] Synthesizing rule updates...")
        response = llm.call(
            messages=[{"role": "user", "content": synthesis_prompt}],
            system_prompt=(
                "You are updating only Question Decomposition Rules. "
                "Write specific, actionable first-person rules. No fluff."
            ),
            temperature=0.3,
            thinking=True,
        )
        response_text = self._visible_response_text(response)
        raw_updates = self._parse_decomposition_update_response(response_text)

        print("  [Decomposition] Canonicalizing rule updates...")
        canonicalization = self._canonicalize_decomposition_updates(raw_updates, llm)
        canonical_updates = canonicalization.get("canonical_updates", {})

        print("  [Decomposition] Merging rule state...")
        self.decomposition_rule_state = self._merge_decomposition_rule_state(canonical_updates, batch_number)

        active_rules = self._visible_decomposition_rules_from_state(self.decomposition_rule_state)
        total_rules = len(self.decomposition_rule_state)
        print(f"  Decomposition rules: {len(active_rules)} active / {total_rules} total")

        # Save detailed reflection output
        with open(os.path.join(batch_dir, "decomposition_reflection.json"), "w") as f:
            json.dump({
                "batch": batch_number,
                "vp_analyses": all_vp_analyses,
                "raw_rule_updates": raw_updates,
                "canonical_rule_updates": canonical_updates,
                "synthesis_prompt": synthesis_prompt,
                "synthesis_response": response_text,
                "canonicalization_prompt": canonicalization.get("canonicalization_prompt", ""),
                "canonicalization_response": canonicalization.get("canonicalization_response", ""),
                "rule_state_after": self.decomposition_rule_state,
                "active_rules_after": active_rules,
            }, f, indent=2, default=str)

        self.consolidation_history.append({
            "batch": batch_number,
            "type": "decomposition_rules",
            "active_rules": len(active_rules),
            "total_rules": total_rules,
            "rules_kept": len(raw_updates.get("rules_to_keep", [])),
            "rules_added": len(raw_updates.get("rules_to_add", [])),
            "rules_weakened": len(raw_updates.get("rules_to_weaken", [])),
            "rules_remove_candidate": len(raw_updates.get("rules_to_remove_candidate", [])),
        })

    # ────────────────────────────────────────────────────────────
    # Memory snapshots
    # ────────────────────────────────────────────────────────────

    def _save_memory_snapshot(self, batch_dir: str, suffix: str):
        with open(os.path.join(batch_dir, f"craft_knowledge_{suffix}.txt"), "w") as f:
            f.write(self.craft_knowledge or "(empty)")
        with open(os.path.join(batch_dir, f"web_action_rules_{suffix}.json"), "w") as f:
            json.dump(self.web_action_rule_state, f, indent=2, default=str)
        if self.task_mode == "legal":
            with open(os.path.join(batch_dir, f"domain_store_{suffix}.txt"), "w") as f:
                f.write(self.domain_store or "(empty)")
        else:
            with open(os.path.join(batch_dir, f"domain_store_{suffix}.json"), "w") as f:
                json.dump(self.domain_store, f, indent=2, default=str)
        with open(os.path.join(batch_dir, f"decomposition_rules_{suffix}.json"), "w") as f:
            json.dump(self.decomposition_rule_state, f, indent=2, default=str)
        with open(os.path.join(batch_dir, f"meta_reflection_{suffix}.txt"), "w") as f:
            f.write(self.meta_reflection_learnings or "(empty)")

    # ────────────────────────────────────────────────────────────
    # Checkpointing
    # ────────────────────────────────────────────────────────────

    def _save_checkpoint(self, batch_idx: int):
        checkpoint_dir = self.output_dir / "checkpoints"
        checkpoint_dir.mkdir(exist_ok=True)

        checkpoint = {
            "batch": batch_idx + 1,
            "timestamp": datetime.now().isoformat(),
            # Config
            "config": {
                "batch_size": self.batch_size,
                "question_budget": self.question_budget,
                "initial_wave_budget": self.initial_wave_budget,
                "num_reflection_checkpoints": self.num_reflection_checkpoints,
                "max_agent_steps": self.max_agent_steps,
                "max_workers": self.max_workers,
                "exploration_budget": self.exploration_budget,
                "base_urls": self.base_urls,
                "data_path": self.data_path,
            },
            # Memory state (all 5 tiers)
            "craft_knowledge": self.craft_knowledge,
            "web_action_rule_state": self.web_action_rule_state,
            "domain_store": self.domain_store,
            "decomposition_rule_state": self.decomposition_rule_state,
            "meta_reflection_learnings": self.meta_reflection_learnings,
            # History
            "consolidation_history": self.consolidation_history,
            "raw_learnings_log": self.raw_learnings_log,
            "run_results": self.run_results,
            "score_history": self.score_history,
        }

        batch_number = batch_idx + 1
        checkpoint_file = checkpoint_dir / f"checkpoint_batch_{batch_number}.json"
        with open(checkpoint_file, "w") as f:
            json.dump(checkpoint, f, indent=2, default=str)

        latest_file = checkpoint_dir / "latest.json"
        with open(latest_file, "w") as f:
            json.dump(checkpoint, f, indent=2, default=str)

        print(f"  [CHECKPOINT] Saved to {checkpoint_file}")

    def _load_checkpoint(self, checkpoint_path: str):
        print(f"Loading checkpoint from: {checkpoint_path}")
        with open(checkpoint_path, "r") as f:
            checkpoint = json.load(f)

        # Restore config
        config = checkpoint.get("config", {})
        self.batch_size = config.get("batch_size", self.batch_size)
        self.question_budget = config.get("question_budget", self.question_budget)
        self.initial_wave_budget = config.get("initial_wave_budget", self.initial_wave_budget)
        self.num_reflection_checkpoints = config.get("num_reflection_checkpoints", self.num_reflection_checkpoints)
        self.max_agent_steps = config.get("max_agent_steps", self.max_agent_steps)
        self.max_workers = config.get("max_workers", self.max_workers)
        self.exploration_budget = config.get("exploration_budget", self.exploration_budget)
        self.base_urls = config.get("base_urls", self.base_urls)
        self.data_path = config.get("data_path", self.data_path)

        # Restore all 5 memory tiers
        self.craft_knowledge = checkpoint.get("craft_knowledge", "")
        self.web_action_rule_state = checkpoint.get("web_action_rule_state", self._bootstrap_web_action_rule_state())
        loaded_domain = checkpoint.get("domain_store", self._empty_domain_store())
        if self.task_mode == "legal" and isinstance(loaded_domain, dict):
            # Migrate old dict-format domain store to string
            self.domain_store = ""
        else:
            self.domain_store = loaded_domain
        self.decomposition_rule_state = checkpoint.get("decomposition_rule_state", self._bootstrap_decomposition_rule_state())
        self.meta_reflection_learnings = checkpoint.get("meta_reflection_learnings", "")

        # Restore history
        self.consolidation_history = checkpoint.get("consolidation_history", [])
        self.raw_learnings_log = checkpoint.get("raw_learnings_log", [])
        self.run_results = checkpoint.get("run_results", [])
        self.score_history = checkpoint.get("score_history", [])

        resume_batch = checkpoint.get("batch", 0)
        print(f"  Restored state from batch {resume_batch}")
        print(f"  Craft knowledge: {len(self.craft_knowledge)} chars")
        print(f"  Web action rules: {len(self._visible_web_action_rules_from_state(self.web_action_rule_state))} active")
        print(f"  Domain store: {self._domain_store_size_str()}")
        print(f"  Decomposition rules: {len(self._visible_decomposition_rules_from_state(self.decomposition_rule_state))} active")
        print(f"  Score history: {len(self.score_history)} batches")
        print(f"  Prior results: {len(self.run_results)}")

        return resume_batch

    # ────────────────────────────────────────────────────────────
    # Main training loop
    # ────────────────────────────────────────────────────────────

    def train(self, samples: list, resume_from_batch: int = 0):
        print(f"\n{'='*70}")
        print(f"  ITERATIVE TRAINING PIPELINE")
        print(f"  Samples: {len(samples)} | Batch size: {self.batch_size}")
        print(f"  Question budget: {self.question_budget} | Initial wave: {self.initial_wave_budget}")
        print(f"  Reflection checkpoints: {self.num_reflection_checkpoints}")
        print(f"  Exploration budget: {self.exploration_budget}")
        print(f"  Max agent steps: {self.max_agent_steps}")
        print(f"  Output: {self.output_dir}")
        if resume_from_batch > 0:
            print(f"  Resuming from batch {resume_from_batch + 1}")
        print(f"{'='*70}\n")

        # Save initial config
        with open(self.output_dir / "config.json", "w") as f:
            json.dump({
                "batch_size": self.batch_size,
                "question_budget": self.question_budget,
                "initial_wave_budget": self.initial_wave_budget,
                "num_reflection_checkpoints": self.num_reflection_checkpoints,
                "max_agent_steps": self.max_agent_steps,
                "max_workers": self.max_workers,
                "exploration_budget": self.exploration_budget,
                "base_urls": self.base_urls,
                "data_path": self.data_path,
                "total_samples": len(samples),
            }, f, indent=2)

        # Split into batches
        batches = []
        for i in range(0, len(samples), self.batch_size):
            batches.append(samples[i:i + self.batch_size])

        print(f"Total batches: {len(batches)}")

        try:
            for batch_idx in range(resume_from_batch, len(batches)):
                batch_samples = batches[batch_idx]
                global_start_idx = batch_idx * self.batch_size
                batch_start = datetime.now()

                # Phase 1: Run all samples in parallel
                batch_runs = self._run_batch(batch_samples, batch_idx, global_start_idx)

                # Collect raw learnings log
                for run in batch_runs:
                    if run.get("new_learnings"):
                        self.raw_learnings_log.append({
                            "batch": batch_idx + 1,
                            "sample_idx": run.get("sample_idx"),
                            "customer": run.get("customer"),
                            "learnings": run.get("new_learnings"),
                        })

                # Phase 2+3: Consolidation + Scoring + Meta-reflection + Playbook
                self._batch_consolidate(batch_runs, batch_idx, batch_samples)

                # Save results + checkpoint
                for run in batch_runs:
                    self.run_results.append({
                        "batch": batch_idx + 1,
                        "sample_idx": run.get("sample_idx"),
                        "customer": run.get("customer"),
                        "seller": run.get("seller"),
                        "industry": run.get("industry"),
                        "status": run.get("status"),
                        "duration": run.get("duration_seconds"),
                        "score": run.get("score"),
                        "coverage": run.get("coverage"),
                        "error": run.get("error"),
                    })

                # Save running results
                with open(self.output_dir / "all_results.json", "w") as f:
                    json.dump(self.run_results, f, indent=2, default=str)

                self._save_checkpoint(batch_idx)

                # Batch summary
                batch_duration = (datetime.now() - batch_start).total_seconds()
                success = sum(1 for r in batch_runs if r.get("status") == "success")
                errors = sum(1 for r in batch_runs if "error" in (r.get("status") or ""))
                scored = sum(1 for r in batch_runs if r.get("score") is not None)
                avg_score = (sum(r.get("score", 0) for r in batch_runs if r.get("score") is not None) / scored) if scored else 0

                print(f"\n{'─'*70}")
                print(f"  BATCH {batch_idx + 1}/{len(batches)} COMPLETE")
                print(f"  Success: {success}/{len(batch_runs)} | Errors: {errors}")
                print(f"  Scored: {scored} | Avg score: {avg_score:.3f}")
                print(f"  Duration: {batch_duration:.0f}s ({batch_duration/60:.1f}m)")
                print(f"  Total progress: {len(self.run_results)}/{len(samples)}")
                print(f"  Memory: craft={len(self.craft_knowledge)} chars, "
                      f"web_rules={len(self._visible_web_action_rules_from_state(self.web_action_rule_state))} active, "
                      f"domain={self._domain_store_size_str()}, "
                      f"decomp_rules={len(self._visible_decomposition_rules_from_state(self.decomposition_rule_state))} active")
                print(f"{'─'*70}")

        except KeyboardInterrupt:
            print(f"\n[!] Training interrupted. Saving checkpoint...")
            self._save_checkpoint(batch_idx)
            print("[!] Checkpoint saved. Exiting cleanly.")
            return

        # Final summary
        total_success = sum(1 for r in self.run_results if r.get("status") == "success")
        total_errors = sum(1 for r in self.run_results if "error" in (r.get("status") or ""))
        total_duration = sum(r.get("duration") or 0 for r in self.run_results)
        scored_results = [r for r in self.run_results if r.get("score") is not None]
        overall_avg_score = (sum(r["score"] for r in scored_results) / len(scored_results)) if scored_results else 0

        print(f"\n{'='*70}")
        print(f"  TRAINING COMPLETE")
        print(f"  Samples: {len(self.run_results)} | Success: {total_success} | Errors: {total_errors}")
        print(f"  Total duration: {total_duration:.0f}s ({total_duration/3600:.1f}h)")
        print(f"  Consolidation steps: {len(self.consolidation_history)}")
        print(f"  Overall avg score: {overall_avg_score:.3f} ({len(scored_results)} scored)")
        print(f"  Score trajectory: {[s.get('avg_score') for s in self.score_history]}")
        print(f"  Final craft knowledge: {len(self.craft_knowledge)} chars")
        print(f"  Final web action rules: {len(self._visible_web_action_rules_from_state(self.web_action_rule_state))} active")
        print(f"  Final domain store: {self._domain_store_size_str()}")
        active_rules = self._visible_decomposition_rules_from_state(self.decomposition_rule_state)
        print(f"  Final decomposition rules: {len(active_rules)} active / {len(self.decomposition_rule_state)} total")
        print(f"  Results: {self.output_dir}")
        print(f"{'='*70}")

        # Save final memory state
        with open(self.output_dir / "final_craft_knowledge.txt", "w") as f:
            f.write(self.craft_knowledge or "(empty)")
        with open(self.output_dir / "final_web_action_rules.json", "w") as f:
            json.dump(self.web_action_rule_state, f, indent=2, default=str)
        with open(self.output_dir / "final_web_action_rules.txt", "w") as f:
            f.write(self._current_web_action_rules_text() or "(empty)")
        if self.task_mode == "legal":
            with open(self.output_dir / "final_domain_store.txt", "w") as f:
                f.write(self.domain_store or "(empty)")
        else:
            with open(self.output_dir / "final_domain_store.json", "w") as f:
                json.dump(self.domain_store, f, indent=2, default=str)
        with open(self.output_dir / "final_decomposition_rules.json", "w") as f:
            json.dump(self.decomposition_rule_state, f, indent=2, default=str)
        with open(self.output_dir / "final_decomposition_rules.txt", "w") as f:
            f.write(self._current_decomposition_rules_text())
        with open(self.output_dir / "final_meta_reflection.txt", "w") as f:
            f.write(self.meta_reflection_learnings or "(empty)")
        with open(self.output_dir / "score_trajectory.json", "w") as f:
            json.dump(self.score_history, f, indent=2, default=str)


# ────────────────────────────────────────────────────────────────────
# CLI
# ────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Iterative training pipeline with cross-batch learning")
    parser.add_argument(
        "--data",
        default="/home/colligo/webasasignal/tree_based_method/experiment_data/ground_truth_as_train_set_minus_6_months_remaining_119_seed42_complement.json",
    )
    parser.add_argument("--batch_size", type=int, default=20)
    parser.add_argument("--question_budget", type=int, default=25)
    parser.add_argument("--initial_wave_budget", type=int, default=5)
    parser.add_argument("--num_reflection_checkpoints", type=int, default=2)
    parser.add_argument("--max_agent_steps", type=int, default=10)
    parser.add_argument("--max_workers", type=int, default=200)
    parser.add_argument("--exploration_budget", type=int, default=3)
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--base_urls", nargs="+", default=None)
    parser.add_argument("--start_idx", type=int, default=0, help="Start from this sample index")
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--resume_from", default=None, help="Path to checkpoint JSON to resume from")
    parser.add_argument("--task_mode", choices=["sales", "legal"], default="sales",
                        help="Task mode: 'sales' for B2B VP generation, 'legal' for SCOTUS case prediction")

    args = parser.parse_args()
    base_urls = args.base_urls or list(DEFAULT_BASE_URLS)

    # Set up logging tee
    if args.output_dir:
        output_dir = args.output_dir
    elif args.resume_from:
        output_dir = str(Path(args.resume_from).parent.parent)
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = f"outputs/training_{timestamp}"
    os.makedirs(output_dir, exist_ok=True)

    log_path = os.path.join(output_dir, "experiment.log")
    log_file = open(log_path, "a", buffering=1)

    class Tee:
        def __init__(self, original, log_file):
            self.original = original
            self.log_file = log_file
        def write(self, data):
            self.original.write(data)
            self.log_file.write(data)
        def flush(self):
            self.original.flush()
            self.log_file.flush()

    sys.stdout = Tee(sys.stdout, log_file)
    sys.stderr = Tee(sys.stderr, log_file)
    print(f"Logging to: {log_path}")

    # Create trainer
    trainer = IterativeTrainer(
        batch_size=args.batch_size,
        question_budget=args.question_budget,
        initial_wave_budget=args.initial_wave_budget,
        num_reflection_checkpoints=args.num_reflection_checkpoints,
        max_agent_steps=args.max_agent_steps,
        max_workers=args.max_workers,
        exploration_budget=args.exploration_budget,
        base_urls=base_urls,
        output_dir=output_dir,
        data_path=args.data,
        task_mode=args.task_mode,
    )

    # Resume if checkpoint provided
    resume_from_batch = 0
    if args.resume_from:
        resume_from_batch = trainer._load_checkpoint(args.resume_from)

    # Load data
    with open(args.data) as f:
        all_samples = json.load(f)

    samples = all_samples[args.start_idx:]
    if args.max_samples:
        samples = samples[:args.max_samples]

    print(f"Loaded {len(all_samples)} samples, processing {len(samples)} "
          f"(start_idx={args.start_idx}, max_samples={args.max_samples})")

    trainer.train(samples, resume_from_batch=resume_from_batch)


if __name__ == "__main__":
    main()
