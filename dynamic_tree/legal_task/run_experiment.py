"""
Run Experiment - Reverse Tree Pipeline
=======================================
Loads SDR Bench data, prepares train/test splits with ground truth,
and runs the reverse tree search pipeline on test samples.

Usage:
    python run_experiment.py --prepare              # Step 1: prepare data (15 train, 5 test)
    python run_experiment.py --run                  # Step 2: run pipeline on test set
    python run_experiment.py --prepare --run         # Both steps
"""

import json
import os
import re
import sys
import time
import random
import argparse
import copy
import difflib
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed
from reverse_tree import ReverseTree 
from optimizer import TreeOptimizer

# Add parent dir to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "webassignal"))

from sdr_data_loader import load_config, load_dataset_hf, dataset_to_records, filter_by_company
from qwen import QwenManager

# ── Config ──
SELLER_COMPANY = "Fujitsu"
TRAIN_SIZE = 70
TEST_SIZE = 5
SEED = 42
DEFAULT_MAX_DEPTH = 2
DEFAULT_MAX_AGENT_STEPS = 15

OUTPUT_DIR = Path("experiment_data/lowbud_53")
OUTPUT_DIR.mkdir(exist_ok=True)

DEFAULT_BASE_URLS = [
    "http://127.0.0.1:31001/v1",
    "http://127.0.0.1:31002/v1",
    "http://127.0.0.1:31003/v1",
    "http://127.0.0.1:31004/v1",
    # "http://localhost:8000/v1",
    # "http://127.0.0.1:31005/v1",
]
DEFAULT_CHILD_BUDGET_BY_DEPTH = {
    0: 5,
    1: 3,
}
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
LTM_TASK_CONTEXT_TEMPLATE = """The current experiment task is to research a seller, a customer, and one or more products in order to produce useful value propositions and supporting research.

Current root question for this run:
{root_question}

Any long-term memory you extract should help future runs solve similar research tasks better, while staying generalizable across different customers, products, and industries."""

LTM_PIPELINE_CONTEXT = """This research system works in stages:
1. It decomposes a root question into a tree of sub-questions under per-node child budgets.
2. It solves the tree bottom-up, with nodes at the same level solved in parallel.
3. Solved answers are merged into a short-term scratchpad that is specific to the current sample.
4. After a batch of samples, the system extracts generalizable learnings into long-term memory to improve future runs.
5. The system later reflects on decomposition quality, search-query quality, coverage signals, and information gain across sibling questions to improve strategy.

Important optimization ideas:
- Sibling questions under the same parent should contribute different useful information with low overlap.
- Short-term memory is sample-specific, but long-term memory should contain only reusable, transferable learnings.
- Long-term memory should help future question decomposition, search behavior, and answer synthesis without storing customer-specific facts."""

llm = QwenManager(base_urls=DEFAULT_BASE_URLS)

LTM_STORE_TEMPLATE = {
    "seller_information": {},
    "product_information": {},
    "industry_patterns": {},
}

def normalize_child_budget_by_depth(raw_config) -> Dict[int, int]:
    normalized = {}
    if not raw_config:
        return normalized

    items = None
    if isinstance(raw_config, dict):
        items = raw_config.items()
    elif isinstance(raw_config, str):
        parsed_items = []
        for entry in raw_config.split(","):
            chunk = entry.strip()
            if not chunk or ":" not in chunk:
                continue
            depth_str, budget_str = chunk.split(":", 1)
            parsed_items.append((depth_str.strip(), budget_str.strip()))
        items = parsed_items

    if items is None:
        return normalized

    for raw_depth, raw_budget in items:
        try:
            depth = int(raw_depth)
            budget = int(raw_budget)
        except (TypeError, ValueError):
            continue
        if budget > 0:
            normalized[depth] = budget

    return normalized

def load_company_records() -> List[Dict]:
    """Load and shuffle all records for the seller company."""
    config_path = str(Path(__file__).parent.parent / "webassignal" / "experiment_config.yaml")
    config = load_config(config_path)
    config['target_company'] = SELLER_COMPANY

    data = load_dataset_hf(config)
    records = dataset_to_records(data)
    company_records = filter_by_company(records, SELLER_COMPANY, valid_only=True)

    # Deduplicate by customer_company — source data has repeated entries
    seen = set()
    unique_records = []
    for r in company_records:
        key = r['customer_company']
        if key not in seen:
            seen.add(key)
            unique_records.append(r)
    print(f"Deduplicated: {len(company_records)} → {len(unique_records)} unique companies")
    company_records = unique_records

    random.seed(SEED)
    random.shuffle(company_records)

    print(f"Total records for '{SELLER_COMPANY}': {len(company_records)}")
    return company_records


def scrape_stories(records: List[Dict]) -> List[Dict]:
    """Scrape success story text from URLs. Uses caching."""
    from utils import scrape_webpage

    cache_file = OUTPUT_DIR / "story_cache.json"
    cache = {}
    if cache_file.exists():
        with open(cache_file, 'r', encoding='utf-8') as f:
            cache = json.load(f)

    for i, record in enumerate(records):
        url = record['story_url']
        customer = record['customer_company']

        if url in cache and cache[url]:
            record['story_text'] = cache[url]
            print(f"  [{i+1}/{len(records)}] Cached: {customer}")
            continue

        print(f"  [{i+1}/{len(records)}] Scraping: {customer}...")
        story = scrape_webpage(url, extract_full=True)
        record['story_text'] = story
        cache[url] = story

        if (i + 1) % 5 == 0:
            with open(cache_file, 'w', encoding='utf-8') as f:
                json.dump(cache, f, ensure_ascii=False, indent=2)
        time.sleep(0.5)

    with open(cache_file, 'w', encoding='utf-8') as f:
        json.dump(cache, f, ensure_ascii=False, indent=2)

    valid = [r for r in records if r.get('story_text')]
    print(f"Stories scraped: {len(valid)}/{len(records)}")
    return records


def extract_ground_truth(records: List[Dict]) -> List[Dict]:
    """Use LLM to extract ground truth pitch points from story text."""
    cache_file = OUTPUT_DIR / "pitch_points_cache.json"
    cache = {}
    if cache_file.exists():
        with open(cache_file, 'r', encoding='utf-8') as f:
            cache = json.load(f)

    for i, record in enumerate(records):
        url = record['story_url']
        customer = record['customer_company']
        seller = record['seller_company']
        products = record.get('products', [])
        story = record.get('story_text', '')

        if not story:
            continue

        if url in cache:
            record['ground_truth_pitch'] = cache[url]
            print(f"  [{i+1}/{len(records)}] Cached GT: {customer}")
            continue

        print(f"  [{i+1}/{len(records)}] Extracting GT: {customer}...")

        prompt = f"""Read this success story about {seller} selling {', '.join(products)} to {customer}.

SUCCESS STORY:
{story[:80000]}

Extract the REAL detailed Value Proposition of the product from this story. Return ONLY a JSON object:
{{
  "customer_challenge": "The main business problem the customer faced",
  "Value_Proposition": ["pitch point 1", "pitch point 2", "...as many as relevant"],
  "business_outcomes": ["outcome 1", "...as many as relevant"]
}}"""

        response = llm.call(
            messages=[{"role": "user", "content": prompt}],
            system_prompt="Extract pitch points from the success story. Return ONLY valid JSON.",
            temperature=0.2,
            thinking=False,
        )["full_text"]

        pitch_data = None
        if response:
            try:
                start = response.find('{')
                end = response.rfind('}') + 1
                if start >= 0 and end > start:
                    pitch_data = json.loads(response[start:end])
            except json.JSONDecodeError:
                pass

        if not pitch_data:
            pitch_data = {
                "customer_challenge": "Could not extract",
                "Value_Proposition": [],
                "business_outcomes": []
            }

        record['ground_truth_pitch'] = pitch_data
        cache[url] = pitch_data

        if (i + 1) % 5 == 0:
            with open(cache_file, 'w', encoding='utf-8') as f:
                json.dump(cache, f, ensure_ascii=False, indent=2)
        time.sleep(0.3)

    with open(cache_file, 'w', encoding='utf-8') as f:
        json.dump(cache, f, ensure_ascii=False, indent=2)

    valid = [r for r in records if r.get('ground_truth_pitch')]
    print(f"Ground truth extracted: {len(valid)}/{len(records)}")
    return records


def prepare_data():
    """Full data preparation pipeline: load -> scrape -> extract GT -> split -> save."""
    print("\n" + "=" * 60)
    print("DATA PREPARATION")
    print("=" * 60)

    if os.path.exists(OUTPUT_DIR / "train_set.json") and os.path.exists(OUTPUT_DIR / "test_set.json"):
        print("\n--- Loading existing data ---")
        with open(OUTPUT_DIR / "train_set.json", 'r', encoding='utf-8') as f:
            train = json.load(f)
        with open(OUTPUT_DIR / "test_set.json", 'r', encoding='utf-8') as f:
            test = json.load(f)
        print(f"Loaded {len(train)} train records")
        print(f"Loaded {len(test)} test records")
        return train, test

    # Load records
    print("\n--- Loading records ---")
    records = load_company_records()

    total_needed = TRAIN_SIZE + TEST_SIZE
    if len(records) < total_needed:
        print(f"Warning: only {len(records)} records available, need {total_needed}")
        total_needed = len(records)

    records = records[:total_needed]
    print(f"Using {len(records)} records")

    # Scrape stories
    print("\n--- Scraping stories ---")
    records = scrape_stories(records)

    # Filter to records with stories
    records = [r for r in records if r.get('story_text')]
    print(f"Records with stories: {len(records)}")

    # Extract ground truth
    print("\n--- Extracting ground truth pitch points ---")
    records = extract_ground_truth(records)

    # Filter to records with ground truth
    records = [r for r in records if r.get('ground_truth_pitch')]
    print(f"Records with ground truth: {len(records)}")

    # Split
    train_size = min(TRAIN_SIZE, len(records) - TEST_SIZE)
    test_size = min(TEST_SIZE, len(records) - train_size)

    train = records[:train_size]
    test = records[train_size:train_size + test_size]

    print(f"\nSplit: {len(train)} train, {len(test)} test")

    # Save
    train_file = OUTPUT_DIR / "train_set.json"
    test_file = OUTPUT_DIR / "test_set.json"

    # Save clean records (only needed fields)
    def clean_record(r):
        return {
            "customer_company": r["customer_company"],
            "seller_company": r["seller_company"],
            "industry": r["industry"],
            "products": r["products"],
            "story_url": r["story_url"],
            "published_date": r.get("published_date", ""),
            "ground_truth_pitch": r["ground_truth_pitch"],
        }

    with open(train_file, 'w', encoding='utf-8') as f:
        json.dump([clean_record(r) for r in train], f, ensure_ascii=False, indent=2)

    with open(test_file, 'w', encoding='utf-8') as f:
        json.dump([clean_record(r) for r in test], f, ensure_ascii=False, indent=2)

    print(f"\nSaved: {train_file} ({len(train)} records)")
    print(f"Saved: {test_file} ({len(test)} records)")

    # Print summary
    print("\n--- Test set samples ---")
    for i, r in enumerate(test):
        gt = r.get('ground_truth_pitch', {})
        print(f"  {i+1}. {r['customer_company']} | {', '.join(r['products'][:2])}")
        print(f"     Challenge: {gt.get('customer_challenge', 'N/A')[:80]}...")
        print(f"     Pitch points: {len(gt.get('Value_Proposition', []))}")

    print("\n" + "=" * 60)
    print("DATA PREPARATION COMPLETE")
    print("=" * 60)

    return train, test

class Trainer():
    def __init__(
        self,
        batch_size=3,
        max_depth=DEFAULT_MAX_DEPTH,
        max_agent_steps=DEFAULT_MAX_AGENT_STEPS,
        output_dir=None,
        solver_mode="react_levelwise",
        max_attempts=3,
        max_workers=200,
        ltm_source="accepted_qa",
        base_urls=None,
        child_budget_by_depth=None,
        question_budget=15,
        initial_wave_budget=None,
    ):
        self.question_budget = question_budget
        self.initial_wave_budget = initial_wave_budget
        self.batch_size = batch_size
        self.decomposition_strategy = ""
        self.decomposition_rule_state = self._bootstrap_decomposition_rule_state()
        self.long_term_memory = ""
        self.long_term_memory_store = copy.deepcopy(LTM_STORE_TEMPLATE)
        self.strategy_history = []
        self.ltm_history = []
        self.run_results = []
        self.global_step = 0
        self.max_depth = max_depth
        self.max_agent_steps = max_agent_steps
        self.solver_mode = solver_mode
        self.max_attempts = max_attempts
        self.max_workers = max_workers
        self.ltm_source = ltm_source
        self.base_urls = list(base_urls) if base_urls else list(DEFAULT_BASE_URLS)
        self.child_budget_by_depth = normalize_child_budget_by_depth(
            child_budget_by_depth or DEFAULT_CHILD_BUDGET_BY_DEPTH
        )
        self.output_dir = Path(output_dir) if output_dir else OUTPUT_DIR
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def generate_initial_question(self, seller_company, customer_company, products, industry):
        if isinstance(products, list):
            products = ", ".join(products)
        return (
            f"What Value Proposition should a Business Development Representative from {seller_company} use to pitch {products} to {customer_company}. "
        )

    def _build_ltm_source_text(self, run_data):
        """Build the evidence block used to update long-term memory for one run."""
        if self.ltm_source == "scratchpad":
            return (run_data.get("scratchpad") or "").strip()

        if self.ltm_source == "accepted_qa":
            answers = run_data.get("answers") or {}
            blocks = []
            for question, payload in answers.items():
                if not isinstance(payload, dict):
                    continue
                answer = payload.get("answer")
                critique = payload.get("critique") or {}
                if not answer:
                    continue
                if not (critique.get("is_correct") and critique.get("is_sufficient")):
                    continue
                blocks.append(f"Q: {question}\nA: {answer}")
            return "\n\n".join(blocks).strip()

        raise ValueError(f"Unknown ltm_source: {self.ltm_source}")

    def _empty_ltm_store(self):
        return copy.deepcopy(LTM_STORE_TEMPLATE)

    def _normalize_ltm_text(self, text: str) -> str:
        text = (text or "").lower().strip()
        text = re.sub(r"[^a-z0-9]+", " ", text)
        return re.sub(r"\s+", " ", text).strip()

    def _clean_json_payload(self, response: Optional[str]) -> str:
        cleaned = (response or "").strip()
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
        return cleaned.strip()

    def _parse_ltm_store_response(self, response: Optional[str]) -> dict:
        cleaned = self._clean_json_payload(response)
        if not cleaned:
            return self._empty_ltm_store()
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
            return self._empty_ltm_store()

        normalized = self._empty_ltm_store()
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
                clean_facts = []
                for fact in facts:
                    fact_text = re.sub(r"^\s*[-*]\s*", "", str(fact or "").strip())
                    if fact_text:
                        clean_facts.append(fact_text)
                if clean_facts:
                    normalized[category][entity_text] = clean_facts
        return normalized

    def _is_good_ltm_fact(self, fact: str) -> bool:
        text = (fact or "").strip()
        if not text:
            return False
        lowered = text.lower()
        banned_patterns = [
            "i should ",
            "we should ",
            "do not ",
            "no public data",
            "not publicly disclosed",
            "cannot be determined",
            "insufficient information",
            "no definitive evidence",
            "no retrievable public data",
            "no available information",
            "unknown whether",
            "question unanswered",
        ]
        if any(pattern in lowered for pattern in banned_patterns):
            return False
        if "?" in text:
            return False
        return True

    def _merge_ltm_store(self, current_store: dict, delta_store: dict) -> dict:
        merged = copy.deepcopy(current_store or self._empty_ltm_store())
        for category in LTM_STORE_TEMPLATE:
            target_bucket = merged.setdefault(category, {})
            source_bucket = (delta_store or {}).get(category) or {}
            if not isinstance(source_bucket, dict):
                continue
            for entity, facts in source_bucket.items():
                entity_text = (entity or "").strip()
                if not entity_text:
                    continue
                target_facts = target_bucket.setdefault(entity_text, [])
                seen = {self._normalize_ltm_text(f) for f in target_facts}
                for fact in facts or []:
                    fact_text = str(fact or "").strip()
                    if not self._is_good_ltm_fact(fact_text):
                        continue
                    norm = self._normalize_ltm_text(fact_text)
                    if norm and norm not in seen:
                        target_facts.append(fact_text)
                        seen.add(norm)
        return merged

    def _best_matching_ltm_keys(self, bucket: dict, query: str, limit: int = 3, cutoff: float = 0.72) -> List[str]:
        if not bucket or not query:
            return []
        norm_query = self._normalize_ltm_text(query)
        if not norm_query:
            return []

        scored = []
        for key in bucket.keys():
            norm_key = self._normalize_ltm_text(key)
            if not norm_key:
                continue
            score = difflib.SequenceMatcher(None, norm_query, norm_key).ratio()
            if norm_query == norm_key:
                score = 1.0
            elif norm_query in norm_key or norm_key in norm_query:
                score = max(score, 0.9)
            scored.append((score, key))

        scored.sort(reverse=True, key=lambda item: item[0])
        selected = [key for score, key in scored if score >= cutoff][:limit]
        return selected

    def _render_ltm_store(self, store: dict) -> str:
        store = store or self._empty_ltm_store()
        title_map = {
            "seller_information": "Seller Information",
            "product_information": "Product Information",
            "industry_patterns": "Industry Patterns",
        }
        parts = []
        for category in ["seller_information", "product_information", "industry_patterns"]:
            bucket = store.get(category) or {}
            for entity, facts in bucket.items():
                clean_facts = [fact for fact in facts or [] if self._is_good_ltm_fact(fact)]
                if not clean_facts:
                    continue
                parts.append(f"[{title_map[category]}: {entity}]")
                parts.extend(f"- {fact}" for fact in clean_facts)
                parts.append("")
        return "\n".join(parts).strip()

    def _render_relevant_ltm_for_sample(self, sample: dict) -> tuple[str, dict]:
        if not any((self.long_term_memory_store or {}).get(category) for category in LTM_STORE_TEMPLATE):
            return (self.long_term_memory or "").strip(), {"legacy_fallback": bool(self.long_term_memory)}

        selected = self._empty_ltm_store()
        selection = {
            "seller_information": [],
            "product_information": {},
            "industry_patterns": [],
        }

        seller = sample.get("seller_company")
        industry = sample.get("industry")
        products = sample.get("products") or []

        seller_bucket = self.long_term_memory_store.get("seller_information") or {}
        for key in self._best_matching_ltm_keys(seller_bucket, seller, limit=2, cutoff=0.62):
            selected["seller_information"][key] = list(seller_bucket.get(key) or [])
            selection["seller_information"].append(key)

        product_bucket = self.long_term_memory_store.get("product_information") or {}
        for product in products:
            matched = self._best_matching_ltm_keys(product_bucket, product, limit=3, cutoff=0.58)
            selection["product_information"][product] = matched
            for key in matched:
                selected["product_information"][key] = list(product_bucket.get(key) or [])

        industry_bucket = self.long_term_memory_store.get("industry_patterns") or {}
        for key in self._best_matching_ltm_keys(industry_bucket, industry, limit=2, cutoff=0.62):
            selected["industry_patterns"][key] = list(industry_bucket.get(key) or [])
            selection["industry_patterns"].append(key)

        return self._render_ltm_store(selected), selection

    def _extract_strategy_section(self, strategy_text: str, section_title: str) -> str:
        strategy_text = (strategy_text or "").strip()
        if not strategy_text:
            return ""
        pattern = rf"^##\s+{re.escape(section_title)}\s*$\n?(.*?)(?=^##\s+|\Z)"
        match = re.search(pattern, strategy_text, flags=re.MULTILINE | re.DOTALL)
        if match:
            return match.group(1).strip()
        if section_title == "Question Decomposition Rules":
            return strategy_text
        return ""

    def _clean_rule_section(self, text: str) -> str:
        text = (text or "").strip()
        if not text:
            return ""
        text = re.sub(r"^WHAT I'VE LEARNED SO FAR:\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"^##\s+[^\n]+\n?", "", text).strip()
        return text

    def _visible_response_text(self, response) -> str:
        if isinstance(response, dict):
            return (response.get("message") or response.get("full_text") or "").strip()
        return (response or "").strip()

    def _format_strategy_section(self, title: str, body: str, empty_line: str) -> str:
        cleaned = self._clean_rule_section(body)
        if not cleaned:
            cleaned = empty_line
        return f"## {title}\n{cleaned}".strip()

    def _parse_rule_lines(self, text: str) -> List[str]:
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

    def _clean_rule_text(self, rule: str) -> str:
        rule = (rule or "").strip()
        if not rule:
            return ""
        if rule[:1] in {"-", "*"}:
            rule = rule[1:].strip()
        rule = rule.replace("“", "\"").replace("”", "\"").replace("’", "'")
        rule = rule.replace("*", "")
        return " ".join(rule.split())

    def _canonical_rule_key(self, rule: str) -> str:
        cleaned = self._clean_rule_text(rule)
        if not cleaned:
            return ""
        return " ".join(cleaned.lower().split())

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
        for rule in DEFAULT_DECOMPOSITION_RULES_LIST:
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

    def _visible_decomposition_rules_from_state(self, state: Optional[dict] = None) -> List[str]:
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
        ordered_learned = [
            text
            for _, _, _, _, text in learned_rules
            if text
        ]
        return [rule for rule in base_rules if rule] + ordered_learned

    def _current_decomposition_rules_text(self) -> str:
        rules = self._visible_decomposition_rules_from_state(self.decomposition_rule_state)
        if not rules:
            rules = list(DEFAULT_DECOMPOSITION_RULES_LIST)
        return "\n".join(f"- {rule}" for rule in rules)

    def _parse_decomposition_update_response(self, response: Optional[str]) -> dict:
        cleaned = self._clean_json_payload(response)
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

    def _parse_decomposition_canonicalization_response(self, response: Optional[str]) -> dict:
        cleaned = self._clean_json_payload(response)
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
            thinking=True,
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
            fallback[field] = {
                rule: rule
                for rule in updates.get(field, [])
                if rule
            }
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

    def _build_tree_string(self, run_data) -> str:
        tree_str = ""
        for parent, children in run_data["question_tree"].items():
            tree_str += f"Parent: {parent}\n"
            if children:
                for i, child in enumerate(children, 1):
                    tree_str += f"  {i}. {child}\n"
            tree_str += "\n"
        return tree_str

    def _batch_reflect_decomposition(self, batch_runs, llm, batch_number: Optional[int] = None):
        if batch_number is None:
            batch_number = len(self.strategy_history) + 1
        current_rules = self._current_decomposition_rules_text()
        print(f"\n--- Stage 1A: Analyzing decomposition quality across {len(batch_runs)} runs ---")

        vp_tasks = []
        root_gain_summaries = []
        for run_data in batch_runs:
            coverage = run_data.get("coverage_report")
            root_info = run_data.get("root_information_gain_analysis") or {}
            root_info_analysis = root_info.get("analysis") or {}
            if root_info_analysis:
                node_assessments = root_info_analysis.get("node_assessments", [])
                if not isinstance(node_assessments, list):
                    node_assessments = []
                overlap_groups = root_info_analysis.get("overlap_groups", [])
                if not isinstance(overlap_groups, list):
                    overlap_groups = []
                missing_information = root_info_analysis.get("missing_information", [])
                if not isinstance(missing_information, list):
                    missing_information = []
                decomposition_feedback = root_info_analysis.get("decomposition_feedback", [])
                if not isinstance(decomposition_feedback, list):
                    decomposition_feedback = []
                recommended_rules = root_info_analysis.get("recommended_rules", [])
                if not isinstance(recommended_rules, list):
                    recommended_rules = []
                node_lines = []
                for node in node_assessments:
                    node_lines.append(
                        f"- Question: {node.get('question')}\n"
                        f"  Info gain score: {node.get('info_gain_score')}\n"
                        f"  Judgment: {node.get('judgment')}\n"
                        f"  Overlap with: {', '.join(node.get('overlap_with', [])) or '(none)'}\n"
                        f"  Unique information: {json.dumps(node.get('unique_information', []), ensure_ascii=False)}\n"
                        f"  Shared information: {json.dumps(node.get('shared_information', []), ensure_ascii=False)}"
                    )
                root_gain_summaries.append(
                    f"Customer: {run_data['sample']['customer_company']} ({run_data['sample'].get('industry', 'unknown')})\n"
                    f"Root question: {root_info.get('root_question')}\n"
                    f"Child budget by depth: {json.dumps(run_data.get('child_budget_by_depth', {}), ensure_ascii=False)}\n"
                    f"Assessment: {root_info_analysis.get('assessment', 'unknown')}\n"
                    f"Overlap groups: {json.dumps(overlap_groups, ensure_ascii=False)}\n"
                    f"Missing information: {json.dumps(missing_information, ensure_ascii=False)}\n"
                    f"Decomposition feedback: {json.dumps(decomposition_feedback, ensure_ascii=False)}\n"
                    f"Candidate decomposition rules: {json.dumps(recommended_rules, ensure_ascii=False)}\n"
                    f"Per-question assessment:\n" + ("\n".join(node_lines) if node_lines else "- (none)")
                )

            if not coverage or not coverage.get("details"):
                continue

            customer = run_data["sample"]["customer_company"]
            industry = run_data["sample"].get("industry", "unknown")
            tree_str = self._build_tree_string(run_data)

            for detail in coverage["details"]:
                vp = detail["point"]
                status = detail["status"]
                explanation = detail.get("detail", "")

                if status == "found":
                    prompt = f"""A research system decomposed a question into sub-questions, searched the web, and built research evidence.
A ground truth value proposition was SUCCESSFULLY found.

VP: {vp}
How it was found: {explanation}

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
A ground truth value proposition was MISSED. Your main aim is to refine the question decomposition rules.

VP: {vp}
Category: {explanation}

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

        all_vp_analyses = []
        if vp_tasks:
            print(f"  Analyzing {len(vp_tasks)} VP cases in parallel...")

            def _analyze_vp(task):
                prompt, meta = task
                response = llm.call(
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.2,
                    thinking=True,
                )
                analysis = self._visible_response_text(response)
                return {**meta, "analysis": analysis}

            with ThreadPoolExecutor(max_workers=len(vp_tasks)) as pool:
                futures = {pool.submit(_analyze_vp, task): task for task in vp_tasks}
                for future in as_completed(futures):
                    try:
                        result = future.result()
                        all_vp_analyses.append(result)
                        icon = "✓" if result["status"] == "found" else "✗"
                        print(f"  [{icon}] {result['customer']}: {result['vp'][:70]}...")
                    except Exception as e:
                        print(f"  [!] VP analysis error: {e}")

        if not all_vp_analyses and not root_gain_summaries:
            return {
                "vp_analyses": [],
                "root_information_gain_analyses": [],
                "rules": current_rules,
                "rule_updates": {},
                "raw_rule_updates": {},
                "canonical_rule_updates": {},
                "synthesis_prompt": "",
                "synthesis_response": current_rules,
                "canonicalization_prompt": "",
                "canonicalization_response": "",
            }

        analyses_sections = []
        if root_gain_summaries:
            analyses_sections.append(
                "ROOT-LEVEL INFORMATION GAIN ANALYSES:\n\n" + "\n\n".join(root_gain_summaries)
            )
        if all_vp_analyses:
            analyses_sections.append(
                "VALUE PROPOSITION COVERAGE ANALYSES:\n\n" + "\n\n".join([
                    f"[{a['status'].upper()}] VP: {a['vp'][:120]}\n"
                    f"Customer: {a['customer']} ({a['industry']})\n"
                    f"Analysis:\n{a['analysis'][:500]}"
                    for a in all_vp_analyses
                ])
            )
        analyses_summary = "\n\n".join(analyses_sections)

        synthesis_prompt = f"""You are a researcher updating your Question Decomposition Rules.

Below are decomposition-quality analyses from completed research runs.
These include:
- root-level information gain analyses showing which top-level questions were unique vs overlapping
- value proposition coverage analyses showing which important outputs were found or missed

Core decomposition objective:
- sibling top-level questions under the same root should uncover DIFFERENT useful information, not restate the same discoveries in different wording
- each node is decomposed under an explicit child budget, so each sibling question should justify spending one budget slot
- when the budget gets smaller, the decomposition should spend those slots on the highest-yield, least-overlapping questions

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
- Prefer decompositions where sibling questions produce different useful information with low overlap.
- Use VP coverage as the constraint that keeps those sibling questions aligned to the real task.
- When VP coverage shows that an important value-proposition direction was missed, convert that into a directional decomposition rule.
- Explicitly reason about what direction of question was absent from the tree:
  - sustainability / ESG
  - compliance / regulation
  - implementation / support / partnership model
  - customer pain points / strategic priorities
  - technology stack / integration environment
  - business outcomes / ROI
  - competitive differentiation
  - relationship status / deployment evidence
- If a VP was missed because the tree never asked in that direction, add or strengthen a rule that would cause future decompositions to ask at least one question in that direction when relevant.
- Learn how to spend limited child-question budget well at each node depth.
- Each root child should be self-contained and understandable in isolation.
- Explicitly name the product, entity, and evidence target inside each question whenever relevant.
- Avoid pronouns or phrases like "this solution", "this stack", or "this platform" unless the reference is completely unambiguous inside the question itself.
- If the root question names a central artifact, system, method, product, platform, tool, or component, ensure the decomposition allocates at least one self-contained question to establish its core capabilities, properties, constraints, or behavior.
- Keep helpful current rules, modify harmful ones, and add new missing ones.
- Abstract away from specific facts and companies.
- Do NOT rewrite the whole rule list from scratch.
- If unsure, prefer keeping a rule over removing it.
- Only mark a rule for weakening/removal if this batch gives clear evidence that it is overfit, harmful, or contradicted.
- Put directional coverage lessons into rules, not just the summary. For example:
  - "I should include at least one question about sustainability commitments when the VP depends on sustainability value."
  - "I should include at least one question about implementation/support model when the VP depends on delivery confidence."
  - "I should include at least one question about the customer's current technology environment when the VP depends on integration fit."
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

        print("  Synthesizing raw decomposition rule updates...")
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
        print("  Canonicalizing decomposition rule updates...")
        canonicalization = self._canonicalize_decomposition_updates(raw_updates, llm)
        canonical_updates = canonicalization.get("canonical_updates", {})
        print("  Merging canonical decomposition rule state...")
        merged_rule_state = self._merge_decomposition_rule_state(
            canonical_updates,
            batch_number,
        )
        merged_rules = "\n".join(
            f"- {rule}" for rule in self._visible_decomposition_rules_from_state(merged_rule_state)
        )

        return {
            "vp_analyses": all_vp_analyses,
            "root_information_gain_analyses": root_gain_summaries,
            "rules": merged_rules or current_rules,
            "rule_updates": canonical_updates,
            "raw_rule_updates": raw_updates,
            "canonical_rule_updates": canonical_updates,
            "rule_state": merged_rule_state,
            "synthesis_prompt": synthesis_prompt,
            "synthesis_response": response_text,
            "canonicalization_prompt": canonicalization.get("canonicalization_prompt", ""),
            "canonicalization_response": canonicalization.get("canonicalization_response", ""),
        }

    def _batch_reflect_search_queries(self, batch_runs, llm):
        current_rules = self._extract_strategy_section(
            self.decomposition_strategy,
            "Search Query Rules",
        )
        print(f"\n--- Stage 1B: Analyzing search-query quality across {len(batch_runs)} runs ---")

        query_nodes = []
        for run_data in batch_runs:
            report = run_data.get("search_query_analysis") or {}
            for node in report.get("nodes", []):
                query_nodes.append({
                    "customer": run_data["sample"]["customer_company"],
                    "industry": run_data["sample"].get("industry", "unknown"),
                    "question": node.get("question"),
                    "selection_reasons": node.get("selection_reasons", []),
                    "search_count": node.get("search_count", 0),
                    "analysis": node.get("analysis") or {},
                })

        if not query_nodes:
            return {
                "query_nodes": [],
                "rules": current_rules,
                "synthesis_prompt": "",
                "synthesis_response": current_rules,
            }

        analyses_summary = "\n\n".join([
            f"Question: {node['question']}\n"
            f"Customer: {node['customer']} ({node['industry']})\n"
            f"Selection reasons: {', '.join(node['selection_reasons'])}\n"
            f"Search count: {node['search_count']}\n"
            f"Overall assessment: {node['analysis'].get('overall_assessment', 'unknown')}\n"
            f"Per-query labels: {json.dumps(node['analysis'].get('queries', []), ensure_ascii=False)}\n"
            f"Failure patterns: {json.dumps(node['analysis'].get('failure_patterns', []), ensure_ascii=False)}\n"
            f"Candidate query rules: {json.dumps(node['analysis'].get('recommended_query_rules', []), ensure_ascii=False)}"
            for node in query_nodes
        ])

        synthesis_prompt = f"""You are a researcher updating your Search Query Rules.

Below are analyses of search-query behavior from multiple research runs:

{analyses_summary}

---

Current Search Query Rules:
{current_rules if current_rules else "(Nothing yet — this is your first batch)"}

---

YOUR TASK:
Update ONLY the Search Query Rules.

Rules:
- Write in FIRST PERSON as personal learnings.
- Focus ONLY on how to write, revise, and avoid bad search queries.
- Keep helpful current rules, modify harmful ones, and add new missing ones.
- Abstract away from specific products, brands, and one-off facts.
- Do NOT create decomposition rules here.
- Output ONLY a bullet list of rules.
- Do NOT include a heading.
"""

        response = llm.call(
            messages=[{"role": "user", "content": synthesis_prompt}],
            system_prompt=(
                "You are updating only Search Query Rules. "
                "Write specific, actionable first-person rules about query quality and retries."
            ),
            temperature=0.3,
            thinking=True,
        )
        response_text = self._visible_response_text(response)

        return {
            "query_nodes": query_nodes,
            "rules": self._clean_rule_section(response_text) or current_rules,
            "synthesis_prompt": synthesis_prompt,
            "synthesis_response": response_text,
        }

    def _assemble_strategy_document(self, decomposition_rules: str, search_query_rules: str) -> str:
        decomposition_section = self._format_strategy_section(
            "Question Decomposition Rules",
            decomposition_rules,
            DEFAULT_DECOMPOSITION_RULES,
        )
        search_section = self._format_strategy_section(
            "Search Query Rules",
            search_query_rules,
            "- No stable search-query rules learned yet.",
        )
        return f"{decomposition_section}\n\n{search_section}".strip()

    def _run_single_sample(self, sample, step_number,max_depth=2):
        """
        Run one sample end-to-end (forward pass + analysis + coverage).
        No reflection — that happens at batch level.
        Returns a dict with all raw data for later saving and aggregation.
        Error-resilient: catches errors at each stage and returns partial data.
        """
        seller = sample['seller_company']
        customer = sample['customer_company']
        products = sample['products']
        industry = sample['industry']

        question = self.generate_initial_question(seller, customer, products, industry)

        print(f"\n{'=' * 60}")
        print(f"STEP {step_number}: {customer} | {', '.join(products[:2])}")
        print(f"{'=' * 60}")

        # Create a fresh ReverseTree for this sample
        rt = ReverseTree(
            max_workers=self.max_workers,
            solver_mode=self.solver_mode,
            max_attempts=self.max_attempts,
            max_agent_steps=self.max_agent_steps,
            base_urls=self.base_urls,
            child_budget_by_depth=self.child_budget_by_depth,
            question_budget=self.question_budget,
            initial_wave_budget=self.initial_wave_budget,
        )
        rt.decomposition_strategy = self.decomposition_strategy
        rendered_ltm, ltm_selection = self._render_relevant_ltm_for_sample(sample)
        rt.long_term_memory = rendered_ltm

        if self.decomposition_strategy:
            print(f"  Using strategy v{len(self.strategy_history)} ({len(self.decomposition_strategy)} chars)")
        else:
            print(f"  No strategy yet (first batch)")
        if rendered_ltm:
            print(f"  Long-term memory for sample: {len(rendered_ltm)} chars")

        errors = []
        optimizer = None

        # Forward pass
        published_date = sample.get("published_date")
        if published_date:
            print(f"  Search cutoff: {published_date}")
        try:
            rt.solve(question, max_depth=max_depth, end_date=published_date)
        except Exception as e:
            errors.append(f"solve failed: {e}")
            print(f"  [!] Forward pass error: {e}")

        redundancy = {}
        coverage_report = None
        coverage_evidence = ""
        search_query_analysis = None
        root_information_gain_analysis = None
        ground_truth = sample.get("ground_truth_pitch")

        # Post-solve analysis can run in parallel because all tasks are read-only
        # over the finished ReverseTree state.
        if rt.question_reverse_tree:
            optimizer = TreeOptimizer(reverse_tree=rt)

            def _run_redundancy():
                return optimizer.redundancy_analysis()

            def _run_coverage():
                evidence = optimizer.build_coverage_evidence()
                if not evidence or not ground_truth:
                    return evidence, None
                return evidence, optimizer.evaluate_coverage(ground_truth, evidence)

            analysis_tasks = {
                "redundancy": _run_redundancy,
                "search_query_analysis": optimizer.analyze_search_queries,
                "root_information_gain_analysis": optimizer.analyze_root_information_gain,
            }
            if ground_truth:
                analysis_tasks["coverage"] = _run_coverage

            max_analysis_workers = min(len(analysis_tasks), 4)
            with ThreadPoolExecutor(max_workers=max_analysis_workers) as pool:
                futures = {
                    pool.submit(task): task_name
                    for task_name, task in analysis_tasks.items()
                }
                for future in as_completed(futures):
                    task_name = futures[future]
                    try:
                        result = future.result()
                        if task_name == "redundancy":
                            redundancy = result or {}
                        elif task_name == "coverage":
                            coverage_evidence, coverage_report = result
                        elif task_name == "search_query_analysis":
                            search_query_analysis = result
                        elif task_name == "root_information_gain_analysis":
                            root_information_gain_analysis = result
                    except Exception as e:
                        if task_name == "redundancy":
                            errors.append(f"analysis failed: {e}")
                            print(f"  [!] Analysis error: {e}")
                        elif task_name == "coverage":
                            errors.append(f"coverage failed: {e}")
                            print(f"  [!] Coverage error: {e}")
                        elif task_name == "search_query_analysis":
                            errors.append(f"search query analysis failed: {e}")
                            print(f"  [!] Search query analysis error: {e}")
                        elif task_name == "root_information_gain_analysis":
                            errors.append(f"root information gain analysis failed: {e}")
                            print(f"  [!] Root information gain analysis error: {e}")

            if redundancy:
                optimizer.print_redundancy_report(report=redundancy)

        # Package all data (whatever we have)
        run_data = {
            "step_number": step_number,
            "sample": sample,
            "question": question,
            "redundancy": redundancy,
            "coverage_report": coverage_report,
            "errors": errors if errors else None,
            # Raw tree data for saving
            "question_tree": dict(rt.question_reverse_tree),
            "thinking_tree": dict(rt.thinking_reverse_tree),
            "answers": {
                q: {
                    "answer": ans,
                    "critique": crit,
                    "direct_citations": rt.question_metadata.get(q, {}).get("direct_citations", []),
                    "all_citations": rt.question_metadata.get(q, {}).get("all_citations", []),
                }
                for q, (ans, crit) in rt.answer_dict.items()
            },
            "question_metadata": dict(rt.question_metadata),
            "decomposition_metadata": dict(rt.decomposition_metadata),
            "rendered_long_term_memory": rendered_ltm,
            "long_term_memory_selection": ltm_selection,
            "scratchpad": rt.scratchpad,
            "scratchpad_critique": rt.scratchpad_critique,
            "coverage_evidence": coverage_evidence,
            "search_query_analysis": search_query_analysis,
            "root_information_gain_analysis": root_information_gain_analysis,
            "search_queries": dict(rt.search_queries),
            "url_cache": dict(rt.url_cache),
            "cost_counters": dict(rt.cost_counters),
            "solver_mode": rt.solver_mode,
            "max_attempts": rt.max_attempts,
            "max_agent_steps": rt.max_agent_steps,
            "max_workers": rt.max_workers,
            "base_urls": rt.base_urls,
            "child_budget_by_depth": dict(rt.child_budget_by_depth),
            "ltm_context_chars": len(rendered_ltm or ""),
            "solve_start_time": getattr(rt, "solve_start_time", None),
            "solve_duration_seconds": getattr(rt, "solve_duration_seconds", None),
        }

        if errors:
            print(f"  ⚠ Step {step_number} completed with {len(errors)} error(s)")

        return run_data

    def _run_batch(self, batch_samples, batch_number, start_step):
        """
        Run a batch of samples in parallel, then do one aggregated reflection.
        """
        print(f"\n{'#' * 70}")
        print(f"BATCH {batch_number} ({len(batch_samples)} samples)")
        print(f"{'#' * 70}")

        # Run all samples in the batch in parallel
        batch_runs = []
        failed_runs = []
        pool = ThreadPoolExecutor(max_workers=len(batch_samples))
        futures = {}
        try:
            futures = {}
            for i, sample in enumerate(batch_samples):
                step_num = start_step + i
                future = pool.submit(self._run_single_sample, sample, step_num,max_depth=self.max_depth)
                futures[future] = (step_num, batch_samples[i])

            for future in as_completed(futures):
                step_num, sample = futures[future]
                try:
                    run_data = future.result()
                    batch_runs.append(run_data)
                    print(f"\n  ✓ Step {step_num} complete: {run_data['sample']['customer_company']}")
                except Exception as e:
                    import traceback
                    tb = traceback.format_exc()
                    print(f"\n  ✗ Step {step_num} failed: {e}")
                    # Save a minimal record for the failed run so data isn't lost
                    failed_runs.append({
                        "step_number": step_num,
                        "sample": sample,
                        "question": self.generate_initial_question(
                            sample['seller_company'], sample['customer_company'],
                            sample['products'], sample['industry']
                        ),
                        "error": str(e),
                        "traceback": tb,
                    })
        except KeyboardInterrupt:
            print(f"\n[!] KeyboardInterrupt received during batch {batch_number}. Cancelling unfinished sample futures...")
            for future in futures:
                future.cancel()
            pool.shutdown(wait=False, cancel_futures=True)
            raise
        finally:
            if hasattr(pool, "_shutdown") and not pool._shutdown:
                pool.shutdown(wait=True)

        # Sort by step number for consistent ordering
        batch_runs.sort(key=lambda x: x["step_number"])

        # Aggregated reflection across all batch runs (only if we have data)
        print(f"\n--- Batch {batch_number}: Aggregated Reflection ---")
        strategy_before = self.decomposition_strategy
        reflection = None
        new_strategy = None

        if batch_runs:
            reflection = self._batch_reflect(batch_runs, batch_number=batch_number)
            new_strategy = reflection.get("response") if reflection else None
        else:
            print(f"  No successful runs in batch — skipping reflection")

        if new_strategy:
            if reflection and reflection.get("decomposition_reflection", {}).get("rule_state"):
                self.decomposition_rule_state = copy.deepcopy(
                    reflection["decomposition_reflection"]["rule_state"]
                )
            self.strategy_history.append({
                "batch": batch_number,
                "samples": [r["sample"]["customer_company"] for r in batch_runs],
                "previous_strategy": self.decomposition_strategy,
                "new_strategy": new_strategy,
                "decomposition_rule_updates": (reflection or {}).get("decomposition_reflection", {}).get("rule_updates", {}),
                "decomposition_rule_updates_raw": (reflection or {}).get("decomposition_reflection", {}).get("raw_rule_updates", {}),
                "decomposition_rule_updates_canonical": (reflection or {}).get("decomposition_reflection", {}).get("canonical_rule_updates", {}),
            })
            self.decomposition_strategy = new_strategy
            print(f"\nStrategy updated (v{len(self.strategy_history)})")
        else:
            print(f"\nReflection returned nothing, strategy unchanged")

        # Long-term memory synthesis (only if we have data)
        print(f"\n--- Batch {batch_number}: Long-Term Memory Synthesis ---")
        ltm_before = self.long_term_memory
        ltm_store_before = copy.deepcopy(self.long_term_memory_store)
        ltm_result = None
        new_ltm = None

        if batch_runs:
            ltm_result = self._synthesize_long_term_memory(batch_runs)
            new_ltm = ltm_result.get("response") if ltm_result else None
        else:
            print(f"  No successful runs — skipping LTM synthesis")

        if new_ltm:
            self.ltm_history.append({
                "batch": batch_number,
                "previous_ltm": self.long_term_memory,
                "new_ltm": new_ltm,
            })
            self.long_term_memory_store = copy.deepcopy(ltm_result.get("store") or self._empty_ltm_store())
            self.long_term_memory = ltm_result.get("rendered_text") or new_ltm
            print(f"\nLong-term memory updated (v{len(self.ltm_history)}, {len(new_ltm)} chars)")
        else:
            print(f"\nLTM synthesis returned nothing, memory unchanged")

        # Save all step data for successful runs
        for run_data in batch_runs:
            self._save_step_data(
                run_data=run_data,
                reflection=reflection,
                ltm_result=ltm_result,
                strategy_before=strategy_before,
                strategy_after=self.decomposition_strategy,
                ltm_before=ltm_before,
                ltm_after=self.long_term_memory,
                ltm_store_before=ltm_store_before,
                ltm_store_after=self.long_term_memory_store,
                batch_number=batch_number,
            )

            # Build result summary for tracking
            coverage = run_data.get("coverage_report")
            result = {
                "iteration": run_data["step_number"],
                "batch": batch_number,
                "customer": run_data["sample"]["customer_company"],
                "seller": run_data["sample"]["seller_company"],
                "products": run_data["sample"]["products"],
                "redundancy_summary": {
                    parent: {
                        "total_children": data["total_children"],
                        "redundancy_rate": data["redundancy_rate"],
                        "memory_answered": data["memory_answered_count"],
                        "child_context_answered": data.get("child_context_answered_count", 0),
                    }
                    for parent, data in run_data["redundancy"].items()
                } if run_data.get("redundancy") else {},
                "coverage": {
                    "rate": coverage["coverage_rate"] if coverage else None,
                    "found": len(coverage["found"]) if coverage else 0,
                    "missed": len(coverage["missed"]) if coverage else 0,
                },
                "search_query_analysis": {
                    "analyzed_nodes": (run_data.get("search_query_analysis") or {}).get("summary", {}).get("analyzed_nodes", 0),
                    "good_queries": (run_data.get("search_query_analysis") or {}).get("summary", {}).get("good_queries", 0),
                    "weak_queries": (run_data.get("search_query_analysis") or {}).get("summary", {}).get("weak_queries", 0),
                    "bad_queries": (run_data.get("search_query_analysis") or {}).get("summary", {}).get("bad_queries", 0),
                },
                "strategy_version": len(self.strategy_history),
                "solver_mode": run_data.get("solver_mode", self.solver_mode),
                "max_attempts": run_data.get("max_attempts", self.max_attempts),
                "max_workers": run_data.get("max_workers", self.max_workers),
                "base_urls": run_data.get("base_urls", self.base_urls),
                "child_budget_by_depth": run_data.get("child_budget_by_depth", self.child_budget_by_depth),
                "ltm_source": self.ltm_source,
                "root_info_gain_assessment": ((run_data.get("root_information_gain_analysis") or {}).get("analysis") or {}).get("assessment"),
                "root_info_overlap_groups": len((((run_data.get("root_information_gain_analysis") or {}).get("analysis") or {}).get("overlap_groups") or [])),
            }
            self.run_results.append(result)

        # Save failed runs for debugging
        for failed in failed_runs:
            step_num = failed["step_number"]
            customer = failed["sample"]["customer_company"]
            step_dir = OUTPUT_DIR / "runs" / f"step_{step_num:03d}_{customer}_FAILED"
            step_dir.mkdir(parents=True, exist_ok=True)

            (step_dir / "error.txt").write_text(
                f"Error: {failed['error']}\n\nTraceback:\n{failed['traceback']}"
            )
            (step_dir / "initial_question.txt").write_text(failed["question"])
            (step_dir / "sample_input.json").write_text(
                json.dumps(failed["sample"], indent=2, default=str)
            )
            print(f"  📁 Saved failed run data: {step_dir.name}")

        return batch_runs

    def _batch_reflect(self, batch_runs, batch_number: Optional[int] = None):
        """
        Build the strategy document from decomposition-quality and query-quality signals:
        1. Root-level information gain + VP coverage → Question Decomposition Rules
        2. Search-query quality → Search Query Rules
        The two sections are synthesized separately, then merged deterministically.
        """
        llm = QwenManager(base_urls=self.base_urls)
        decomposition_reflection = self._batch_reflect_decomposition(batch_runs, llm, batch_number=batch_number)
        search_query_reflection = self._batch_reflect_search_queries(batch_runs, llm)
        full_strategy = self._assemble_strategy_document(
            decomposition_reflection.get("rules", ""),
            search_query_reflection.get("rules", ""),
        )

        print("\nBatch reflection complete.")
        print("\n" + "=" * 70)
        print("BATCH STRATEGY LEARNINGS")
        print("=" * 70)
        print(full_strategy)
        print("=" * 70)

        combined_prompt = "\n\n".join([
            "=== Question Decomposition Reflection Prompt ===",
            decomposition_reflection.get("synthesis_prompt", ""),
            "=== Search Query Reflection Prompt ===",
            search_query_reflection.get("synthesis_prompt", ""),
        ])

        return {
            "vp_analyses": decomposition_reflection.get("vp_analyses", []),
            "root_information_gain_analyses": decomposition_reflection.get("root_information_gain_analyses", []),
            "query_nodes": search_query_reflection.get("query_nodes", []),
            "decomposition_rules": decomposition_reflection.get("rules", ""),
            "search_query_rules": search_query_reflection.get("rules", ""),
            "decomposition_reflection": decomposition_reflection,
            "search_query_reflection": search_query_reflection,
            "full_prompt": combined_prompt,
            "system_prompt": "Deterministic merge of separately synthesized decomposition and search-query rules.",
            "response": full_strategy,
        }

    def _synthesize_long_term_memory(self, batch_runs):
        """
        Synthesize long-term memory by folding through each run's evidence sequentially.
        LTM_0 + evidence_1 → LTM_1, LTM_1 + evidence_2 → LTM_2, etc.
        This avoids context length issues from concatenating all run evidence at once.
        """
        llm = QwenManager(base_urls=self.base_urls)
        current_store = copy.deepcopy(self.long_term_memory_store or self._empty_ltm_store())
        all_steps = []  # track each fold for saving

        system_prompt = (
            "You are maintaining a research agent's declarative long-term memory. Extract only "
            "generalizable factual knowledge about the seller, products, and industry patterns. "
            "Do not output strategy, advice, or customer-specific facts."
        )

        for i, run_data in enumerate(batch_runs):
            customer = run_data["sample"]["customer_company"]
            seller = run_data["sample"]["seller_company"]
            products = run_data["sample"]["products"]
            industry = run_data["sample"]["industry"]
            ltm_evidence = self._build_ltm_source_text(run_data)
            root_question = run_data.get("question", "")

            if not ltm_evidence:
                print(f"\n  LTM fold {i+1}/{len(batch_runs)}: {customer}... skipped (no {self.ltm_source} evidence)")
                all_steps.append({
                    "fold": i + 1,
                    "customer": customer,
                    "ltm_source": self.ltm_source,
                    "prompt": None,
                    "response": None,
                    "ltm_before": self._render_ltm_store(current_store),
                    "ltm_store_before": copy.deepcopy(current_store),
                    "evidence_preview": "",
                    "skipped": True,
                })
                continue

            prompt_parts = []
            prompt_parts.append("# Declarative Long-Term Memory Update\n")
            prompt_parts.append(
                "You are updating a research agent's declarative long-term memory. This memory persists "
                "across future research runs and should contain only reusable facts about sellers, products, "
                "and industry patterns.\n"
            )
            prompt_parts.append("## Big Picture About The Task\n")
            prompt_parts.append(LTM_TASK_CONTEXT_TEMPLATE.format(root_question=root_question))
            prompt_parts.append("")
            prompt_parts.append("## Big Picture About The Pipeline\n")
            prompt_parts.append(LTM_PIPELINE_CONTEXT)
            prompt_parts.append("")

            prompt_parts.append("## Current Declarative Long-Term Memory (JSON)\n")
            prompt_parts.append(json.dumps(current_store, ensure_ascii=False, indent=2))
            prompt_parts.append("")
            prompt_parts.append("## Allowed Declarative Categories\n")
            prompt_parts.append("1. seller_information — stable facts about the seller's positioning or consistent strengths.")
            prompt_parts.append("2. product_information — stable facts about product capabilities, integrations, deployment properties, and differentiators.")
            prompt_parts.append("3. industry_patterns — recurring industry-level needs, constraints, and buying patterns.")
            prompt_parts.append("")
            prompt_parts.append("## Hard Exclusions\n")
            prompt_parts.append("- Do NOT include customer-specific facts.")
            prompt_parts.append("- Do NOT include procurement thresholds, one-off budgets, or one-customer approval chains.")
            prompt_parts.append("- Do NOT include search strategy, decomposition strategy, or recommendations.")
            prompt_parts.append("- Do NOT include 'no data found', 'cannot determine', or other absence-of-information statements.")
            prompt_parts.append("- Do NOT include facts about unrelated entities or jurisdictions.")
            prompt_parts.append("")
            prompt_parts.append("## Current Run Scope\n")
            prompt_parts.append(f"Seller: {seller}")
            prompt_parts.append(f"Products: {', '.join(products[:5])}")
            prompt_parts.append(f"Industry: {industry}")
            prompt_parts.append("")
            prompt_parts.append("## Exact Allowed Keys For This Run\n")
            prompt_parts.append("You may only add facts under these exact keys for this run.")
            prompt_parts.append(f'seller_information: ["{seller}"]')
            prompt_parts.append(
                "product_information: ["
                + ", ".join(f'"{product}"' for product in products)
                + "]"
            )
            prompt_parts.append(f'industry_patterns: ["{industry}"]')
            prompt_parts.append("Do NOT invent aliases, abbreviations, alternate spellings, or broader/narrower replacement keys.")
            prompt_parts.append("")

            rendered_current_ltm = self._render_ltm_store(current_store)
            if rendered_current_ltm:
                prompt_parts.append("## Current Declarative Long-Term Memory (Rendered View)\n")
                prompt_parts.append(rendered_current_ltm)
                prompt_parts.append("")

            if self.ltm_source == "scratchpad":
                prompt_parts.append(f"## New Research Scratchpad: {customer} ({industry})\n")
            else:
                prompt_parts.append(f"## New Accepted Research Q/A: {customer} ({industry})\n")
            prompt_parts.append(f"Products: {', '.join(products[:3])}\n")
            prompt_parts.append(ltm_evidence)

            prompt_parts.append("\n## Your Task\n")
            if current_store != self._empty_ltm_store():
                prompt_parts.append(
                    "Review the new research evidence and return ONLY NEW declarative memory additions "
                    "that are not already present in the current memory.\n"
                    "If there is nothing new to add, return an empty JSON object with the required keys.\n\n"
                )
            else:
                prompt_parts.append(
                    "Create the initial declarative long-term memory additions from the research findings above.\n\n"
                )

            prompt_parts.append(
                "Return ONLY valid JSON in this exact schema:\n\n"
                "{\n"
                '  "seller_information": {"<seller_name>": ["fact 1", "fact 2"]},\n'
                '  "product_information": {"<product_name>": ["fact 1", "fact 2"]},\n'
                '  "industry_patterns": {"<industry_name>": ["fact 1", "fact 2"]}\n'
                "}\n\n"
                "Facts must be concise, reusable, and factual. Prefer omission over weak or contaminated memory.\n"
                "Use ONLY the exact allowed keys listed above."
            )

            full_prompt = "\n".join(prompt_parts)

            print(f"\n  LTM fold {i+1}/{len(batch_runs)}: {customer}...")
            response = llm.call(
                messages=[{"role": "user", "content": full_prompt}],
                system_prompt=system_prompt,
                temperature=0.3,
                thinking=False,
            )["full_text"]

            all_steps.append({
                "fold": i + 1,
                "customer": customer,
                "ltm_source": self.ltm_source,
                "prompt": full_prompt,
                "response": response,
                "ltm_before": self._render_ltm_store(current_store),
                "ltm_store_before": copy.deepcopy(current_store),
                "evidence_preview": ltm_evidence[:2000],
            })

            parsed_delta = self._parse_ltm_store_response(response)
            merged_store = self._merge_ltm_store(current_store, parsed_delta)
            store_changed = json.dumps(merged_store, sort_keys=True, ensure_ascii=False) != json.dumps(current_store, sort_keys=True, ensure_ascii=False)
            current_store = merged_store
            all_steps[-1]["parsed_delta"] = parsed_delta
            all_steps[-1]["ltm_store_after"] = copy.deepcopy(current_store)
            all_steps[-1]["ltm_after"] = self._render_ltm_store(current_store)

            if store_changed:
                print(f"    ✓ Declarative LTM updated")
            else:
                print(f"    ✗ No new declarative additions, LTM unchanged")

        rendered_final_ltm = self._render_ltm_store(current_store)
        if rendered_final_ltm:
            print("\n" + "=" * 70)
            print("LONG-TERM MEMORY (after all folds)")
            print("=" * 70)
            print(rendered_final_ltm[:500] + "..." if len(rendered_final_ltm) > 500 else rendered_final_ltm)
            print("=" * 70)

        return {
            "response": rendered_final_ltm if rendered_final_ltm != self.long_term_memory else None,
            "rendered_text": rendered_final_ltm,
            "store": current_store,
            "steps": all_steps,
        }

    def _save_step_data(self, run_data, reflection, ltm_result,
                        strategy_before, strategy_after,
                        ltm_before, ltm_after, ltm_store_before, ltm_store_after, batch_number):
        """Save all data from a training step to its own folder. Nothing is truncated."""
        import re
        customer = run_data["sample"]["customer_company"]
        step_number = run_data["step_number"]
        clean_name = re.sub(r'[^\w\s-]', '', customer).strip().replace(' ', '_')
        step_dir = self.output_dir / "runs" / f"step_{step_number:03d}_{clean_name}"
        step_dir.mkdir(parents=True, exist_ok=True)

        def _save_json(filename, data):
            with open(step_dir / filename, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2)

        def _save_text(filename, text):
            with open(step_dir / filename, 'w', encoding='utf-8') as f:
                f.write(text if text else "")

        sample = run_data["sample"]

        _save_json("sample_input.json", sample)
        _save_text("initial_question.txt", run_data["question"])
        _save_json("question_tree.json", run_data["question_tree"])
        _save_json("thinking_tree.json", run_data["thinking_tree"])
        _save_json("answers.json", run_data["answers"])
        _save_json("question_metadata.json", run_data["question_metadata"])
        _save_json("decomposition_metadata.json", run_data.get("decomposition_metadata", {}))
        _save_text("scratchpad.txt", run_data["scratchpad"])
        _save_text("scratchpad_critique.txt", run_data["scratchpad_critique"])
        _save_text("coverage_evidence.txt", run_data.get("coverage_evidence", ""))
        _save_json("search_queries.json", run_data["search_queries"])
        _save_json("url_cache.json", run_data["url_cache"])
        _save_json("cost_counters.json", run_data["cost_counters"])
        _save_text("ltm_used_for_sample.txt", run_data.get("rendered_long_term_memory", ""))
        _save_json("ltm_selection.json", run_data.get("long_term_memory_selection", {}))
        _save_json(
            "solver_config.json",
            {
                "solver_mode": run_data.get("solver_mode", self.solver_mode),
                "max_depth": self.max_depth,
                "max_attempts": run_data.get("max_attempts", self.max_attempts),
                "max_agent_steps": run_data.get("max_agent_steps", self.max_agent_steps),
                "max_workers": run_data.get("max_workers", self.max_workers),
                "base_urls": run_data.get("base_urls", self.base_urls),
                "child_budget_by_depth": run_data.get("child_budget_by_depth", self.child_budget_by_depth),
                "ltm_source": self.ltm_source,
            },
        )

        # Redundancy
        redundancy_clean = {}
        for parent, data in run_data["redundancy"].items():
            redundancy_clean[parent] = {k: v for k, v in data.items()}
        _save_json("redundancy_analysis.json", redundancy_clean)

        # Coverage
        if run_data.get("coverage_report"):
            _save_json("coverage_report.json", run_data["coverage_report"])
        if run_data.get("search_query_analysis"):
            _save_json("search_query_analysis.json", run_data["search_query_analysis"])
        if run_data.get("root_information_gain_analysis"):
            _save_json("root_information_gain_analysis.json", run_data["root_information_gain_analysis"])

        # Reflection (shared across batch)
        if reflection:
            _save_text("reflection_prompt.txt", reflection.get("full_prompt", ""))
            _save_text("reflection_system_prompt.txt", reflection.get("system_prompt", ""))
            _save_text("reflection_response.txt", reflection.get("response", ""))
            _save_text("decomposition_rules.txt", reflection.get("decomposition_rules", ""))
            _save_text("search_query_rules.txt", reflection.get("search_query_rules", ""))
            _save_text(
                "decomposition_reflection_prompt.txt",
                (reflection.get("decomposition_reflection") or {}).get("synthesis_prompt", ""),
            )
            _save_text(
                "decomposition_reflection_response.txt",
                (reflection.get("decomposition_reflection") or {}).get("synthesis_response", ""),
            )
            _save_text(
                "decomposition_canonicalization_prompt.txt",
                (reflection.get("decomposition_reflection") or {}).get("canonicalization_prompt", ""),
            )
            _save_text(
                "decomposition_canonicalization_response.txt",
                (reflection.get("decomposition_reflection") or {}).get("canonicalization_response", ""),
            )
            _save_json(
                "decomposition_rule_updates_raw.json",
                (reflection.get("decomposition_reflection") or {}).get("raw_rule_updates", {}),
            )
            _save_json(
                "decomposition_rule_updates_canonical.json",
                (reflection.get("decomposition_reflection") or {}).get("canonical_rule_updates", {}),
            )
            _save_text(
                "search_query_reflection_prompt.txt",
                (reflection.get("search_query_reflection") or {}).get("synthesis_prompt", ""),
            )
            _save_text(
                "search_query_reflection_response.txt",
                (reflection.get("search_query_reflection") or {}).get("synthesis_response", ""),
            )

        _save_text("strategy_before.txt", strategy_before)
        _save_text("strategy_after.txt", strategy_after)

        # LTM (shared across batch — sequential folds)
        if ltm_result and ltm_result.get("steps"):
            _save_json("ltm_folds.json", ltm_result["steps"])
        _save_text("ltm_before.txt", ltm_before)
        _save_text("ltm_after.txt", ltm_after)
        _save_json("ltm_store_before.json", ltm_store_before)
        _save_json("ltm_store_after.json", ltm_store_after)

        if sample.get("ground_truth_pitch"):
            _save_json("ground_truth_pitch.json", sample["ground_truth_pitch"])

        # Step summary
        coverage = run_data.get("coverage_report")
        summary = {
            "iteration": step_number,
            "batch": batch_number,
            "customer": sample["customer_company"],
            "seller": sample["seller_company"],
            "products": sample["products"],
            "industry": sample["industry"],
            "published_date": sample.get("published_date"),
            "initial_question": run_data["question"],
            "num_questions_decomposed": len(run_data["question_tree"]),
            "num_answers": len(run_data["answers"]),
            "scratchpad_length": len(run_data["scratchpad"]) if run_data.get("scratchpad") else 0,
            "coverage_rate": coverage["coverage_rate"] if coverage else None,
            "coverage_found": len(coverage["found"]) if coverage else 0,
            "coverage_missed": len(coverage["missed"]) if coverage else 0,
            "search_query_nodes_analyzed": (run_data.get("search_query_analysis") or {}).get("summary", {}).get("analyzed_nodes", 0),
            "search_query_good": (run_data.get("search_query_analysis") or {}).get("summary", {}).get("good_queries", 0),
            "search_query_weak": (run_data.get("search_query_analysis") or {}).get("summary", {}).get("weak_queries", 0),
            "search_query_bad": (run_data.get("search_query_analysis") or {}).get("summary", {}).get("bad_queries", 0),
            "root_info_gain_assessment": ((run_data.get("root_information_gain_analysis") or {}).get("analysis") or {}).get("assessment"),
            "root_info_overlap_groups": len((((run_data.get("root_information_gain_analysis") or {}).get("analysis") or {}).get("overlap_groups") or [])),
            "root_info_missing_information": ((run_data.get("root_information_gain_analysis") or {}).get("analysis") or {}).get("missing_information", []),
            "strategy_version": len(self.strategy_history),
            "solver_mode": run_data.get("solver_mode", self.solver_mode),
            "max_attempts": run_data.get("max_attempts", self.max_attempts),
            "max_workers": run_data.get("max_workers", self.max_workers),
            "base_urls": run_data.get("base_urls", self.base_urls),
            "child_budget_by_depth": run_data.get("child_budget_by_depth", self.child_budget_by_depth),
            "ltm_source": self.ltm_source,
            "ltm_context_chars": len(run_data.get("rendered_long_term_memory") or ""),
            "ltm_selection": run_data.get("long_term_memory_selection", {}),
            "cost_counters": run_data["cost_counters"],
            "solve_start_time": run_data.get("solve_start_time"),
            "solve_duration_seconds": run_data.get("solve_duration_seconds"),
        }
        _save_json("step_summary.json", summary)

        print(f"  Step {step_number} data saved to: {step_dir}")

    def train(self, train_samples):
        """Run training loop in batches."""
        print(f"\nStarting training: {len(train_samples)} samples, batch_size={self.batch_size}")
        print(f"Initial strategy: {'(empty)' if not self.decomposition_strategy else 'loaded'}")
        print(f"Base URLs: {self.base_urls or '(env default)'}")
        print(f"ReverseTree max_workers: {self.max_workers}")
        print(f"Child budget by depth: {self.child_budget_by_depth or '(none)'}")
        print(f"LTM source: {self.ltm_source}")

        # Split into batches
        batches = []
        for i in range(0, len(train_samples), self.batch_size):
            batches.append(train_samples[i:i + self.batch_size])

        print(f"Total batches: {len(batches)}")

        batch_number = 0
        try:
            for batch_idx, batch_samples in enumerate(batches):
                batch_number = batch_idx + 1
                start_step = batch_idx * self.batch_size + 1

                self._run_batch(batch_samples, batch_number, start_step)

                # Save checkpoint after each batch
                self._save_checkpoint(batch_number, is_batch=True)
        except KeyboardInterrupt:
            print(f"\n[!] Training interrupted during batch {batch_number}. Saving checkpoint...")
            checkpoint_batch = max(0, batch_number)
            self._save_checkpoint(checkpoint_batch, is_batch=True)
            print("[!] Checkpoint saved. Exiting cleanly.")
            return

        print(f"\n{'=' * 60}")
        print(f"TRAINING COMPLETE")
        print(f"{'=' * 60}")
        print(f"Samples processed: {len(train_samples)}")
        print(f"Batches: {len(batches)}")
        print(f"Strategy versions: {len(self.strategy_history)}")
        print(f"\nFinal strategy:\n{self.decomposition_strategy}")

    def _save_checkpoint(self, batch_number, is_batch=False):
        """Save current state to disk."""
        checkpoint_dir = self.output_dir / "checkpoints"
        checkpoint_dir.mkdir(exist_ok=True)

        checkpoint = {
            "batch": batch_number,
            "batch_size": self.batch_size,
            "max_depth": self.max_depth,
            "solver_mode": self.solver_mode,
            "max_attempts": self.max_attempts,
            "max_agent_steps": self.max_agent_steps,
            "max_workers": self.max_workers,
            "base_urls": self.base_urls,
            "child_budget_by_depth": self.child_budget_by_depth,
            "ltm_source": self.ltm_source,
            "decomposition_strategy": self.decomposition_strategy,
            "decomposition_rule_state": self.decomposition_rule_state,
            "long_term_memory": self.long_term_memory,
            "long_term_memory_store": self.long_term_memory_store,
            "strategy_history": self.strategy_history,
            "ltm_history": self.ltm_history,
            "run_results": self.run_results,
        }

        checkpoint_file = checkpoint_dir / f"checkpoint_batch_{batch_number}.json"
        with open(checkpoint_file, 'w', encoding='utf-8') as f:
            json.dump(checkpoint, f, ensure_ascii=False, indent=2)

        # Also save latest
        latest_file = checkpoint_dir / "latest.json"
        with open(latest_file, 'w', encoding='utf-8') as f:
            json.dump(checkpoint, f, ensure_ascii=False, indent=2)

    def load_checkpoint(self, checkpoint_path):
        """Resume from a saved checkpoint."""
        with open(checkpoint_path, 'r', encoding='utf-8') as f:
            checkpoint = json.load(f)

        self.decomposition_strategy = checkpoint["decomposition_strategy"]
        self.decomposition_rule_state = checkpoint.get(
            "decomposition_rule_state",
            self._bootstrap_decomposition_rule_state(
                self._extract_strategy_section(
                    checkpoint.get("decomposition_strategy", ""),
                    "Question Decomposition Rules",
                )
            ),
        )
        for item in self.decomposition_rule_state.values():
            self._ensure_rule_batch_lists(item)
        self.long_term_memory = checkpoint.get("long_term_memory", "")
        self.long_term_memory_store = checkpoint.get("long_term_memory_store", self._empty_ltm_store())
        self.solver_mode = checkpoint.get("solver_mode", self.solver_mode)
        self.max_depth = checkpoint.get("max_depth", self.max_depth)
        self.max_attempts = checkpoint.get("max_attempts", self.max_attempts)
        self.max_agent_steps = checkpoint.get("max_agent_steps", self.max_agent_steps)
        self.max_workers = checkpoint.get("max_workers", self.max_workers)
        self.base_urls = checkpoint.get("base_urls", self.base_urls)
        self.child_budget_by_depth = normalize_child_budget_by_depth(
            checkpoint.get("child_budget_by_depth", self.child_budget_by_depth)
        )
        self.ltm_source = checkpoint.get("ltm_source", self.ltm_source)
        self.strategy_history = checkpoint["strategy_history"]
        self.ltm_history = checkpoint.get("ltm_history", [])
        self.run_results = checkpoint["run_results"]

        print(f"Loaded checkpoint: batch {checkpoint['batch']}, "
              f"strategy v{len(self.strategy_history)}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Reverse Tree Experiment Runner")
    parser.add_argument('--prepare', action='store_true', help='Prepare train/test data')
    parser.add_argument('--train', action='store_true', help='Run training loop')
    parser.add_argument('--resume', type=str, help='Resume from checkpoint path')
    parser.add_argument('--batch-size', type=int, default=3, help='Batch size for parallel training')
    parser.add_argument('--max-depth', type=int, default=DEFAULT_MAX_DEPTH, help='Maximum question-tree depth')
    parser.add_argument('--max-agent-steps', type=int, default=DEFAULT_MAX_AGENT_STEPS, help='Maximum ReAct steps per node')
    parser.add_argument('--max-workers', type=int, default=200, help='ReverseTree worker pool size')
    parser.add_argument('--train-size', type=int, default=TRAIN_SIZE)
    parser.add_argument('--test-size', type=int, default=TEST_SIZE)
    parser.add_argument(
        '--base-urls',
        type=str,
        help='Comma-separated OpenAI-compatible LLM base URLs to pass into ReverseTree/QwenManager',
    )
    parser.add_argument(
        '--child-budget-by-depth',
        type=str,
        help='Comma-separated depth:budget pairs, e.g. "0:20,1:10"',
    )
    parser.add_argument('--ltm-source', choices=['accepted_qa', 'scratchpad'], default='accepted_qa',
                        help='Evidence source for long-term memory updates')
    args = parser.parse_args()

    if args.train_size:
        TRAIN_SIZE = args.train_size
    if args.test_size:
        TEST_SIZE = args.test_size

    if args.prepare:
        prepare_data()

    if args.train:
        train_file = Path("experiment_data") / "train_set.json"
        if not train_file.exists():
            print("No train set found. Run with --prepare first.")
            sys.exit(1)

        # Set up logging to file + stdout
        import io

        class TeeWriter:
            """Write to both stdout and a log file simultaneously."""
            def __init__(self, log_path, original_stream):
                self.log_file = open(log_path, 'a', encoding='utf-8')
                self.original = original_stream
            def write(self, data):
                self.original.write(data)
                self.log_file.write(data)
                self.log_file.flush()
            def flush(self):
                self.original.flush()
                self.log_file.flush()
            def close(self):
                self.log_file.close()

        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_path = OUTPUT_DIR / f"run_{timestamp}.log"
        sys.stdout = TeeWriter(log_path, sys.__stdout__)
        sys.stderr = TeeWriter(log_path, sys.__stderr__)
        print(f"Logging to: {log_path}")

        with open(train_file, 'r', encoding='utf-8') as f:
            train_data = json.load(f)
        train_data = train_data
        print(f"Loaded {len(train_data)} training samples")

        parsed_base_urls = list(DEFAULT_BASE_URLS)
        if args.base_urls:
            parsed_base_urls = [url.strip() for url in args.base_urls.split(",") if url.strip()]
        parsed_child_budget_by_depth = normalize_child_budget_by_depth(
            args.child_budget_by_depth or DEFAULT_CHILD_BUDGET_BY_DEPTH
        )

        trainer = Trainer(
            batch_size=args.batch_size,
            max_depth=args.max_depth,
            max_agent_steps=args.max_agent_steps,
            max_workers=args.max_workers,
            ltm_source=args.ltm_source,
            base_urls=parsed_base_urls,
            child_budget_by_depth=parsed_child_budget_by_depth,
        )

        if args.resume:
            trainer.load_checkpoint(args.resume)

        trainer.train(train_data)

    if not args.prepare and not args.train:
        parser.print_help()
