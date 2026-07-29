"""
breaks down the task into more and more granular parts before executing them 
Maybe have a base level like a knowledge base that prevents it for breaking the task into more and more granular part 
otherwise it will break ki ABCD learn karne ko it'll do

"""

import json
import os
import re
import threading
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import Counter, deque, defaultdict
from typing import Optional
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

from tqdm import tqdm
from qwen import QwenManager
from utils import get_results_from_web_timed,scrape_webpage



class FastReverseTree:
    def __init__(
        self,
        max_workers: int = 200,
        use_critique_scratchpad: bool = False,
        output_dir: str = None,
        solver_mode: str = "react_levelwise",
        max_attempts: int = 3,
        max_agent_steps: int = 20,
        base_urls: Optional[list[str]] = None,
        child_budget_by_depth: Optional[dict[int, int]] = None,
        cite_all_levels: bool = False,
        enable_reflection: bool = False,
        num_reflection_checkpoints: int = 2,
        enable_exploration: bool = False,
        exploration_budget: int = 3,
        question_budget: int = 15,
        initial_wave_budget: int = None,
        leaf_solver: str = "react",
        citation_mode: str = "posthoc",
    ):
        self.output_dir = output_dir
        self.cite_all_levels = cite_all_levels
        self.citation_mode = citation_mode
        self.enable_reflection = enable_reflection
        self.num_reflection_checkpoints = num_reflection_checkpoints
        self.enable_exploration = enable_exploration
        self.exploration_budget = exploration_budget
        self.question_budget = question_budget
        self.initial_wave_budget = initial_wave_budget
        self.exploration_results = []  # Stores exploration findings
        self.base_urls = list(base_urls) if base_urls else None
        self.child_budget_by_depth = {}
        if child_budget_by_depth:
            for raw_depth, raw_budget in child_budget_by_depth.items():
                try:
                    depth = int(raw_depth)
                    budget = int(raw_budget)
                except (TypeError, ValueError):
                    continue
                if budget > 0:
                    self.child_budget_by_depth[depth] = budget
        self.actor = QwenManager(base_urls=self.base_urls)  # Acts on the task
        self.critique = QwenManager(base_urls=self.base_urls)  # Critiques the actor's actions

        self.answer_dict = {}
        self.scratchpad = ""  # Short-term: resets each run, product-specific
        self.long_term_memory = ""  # Craft knowledge (filtered): methodology learnings → question breakdown + reflection
        self.full_craft_knowledge = ""  # Craft knowledge (full): all consolidated learnings → exploration context
        self.domain_knowledge = ""  # Domain facts: entity-specific info → React solver system prompt
        self.decomposition_strategy = ""  # Search rules → React solver query generation (legacy)
        self.web_action_rules = ""  # Web action rules → React solver query generation
        self.decomposition_rules = ""  # Learned decomposition rules → question breakdown (all depths)
        self.search_end_date = None  # Cutoff date for web search (prevents data leakage)
        self.use_critique_scratchpad = use_critique_scratchpad
        self.scratchpad_critique = "" # critique's scratchpad

        self.question_reverse_tree = {}
        self.reflection_log = []  # Track all reflection actions for debugging
        self.thinking_reverse_tree = {}
        self.search_queries = {}
        self.thinking_search_queries = {}
        self.lock = threading.Lock()
        self.max_workers = max_workers
        self.solver_mode = solver_mode
        self.leaf_solver = leaf_solver
        self.max_attempts = max_attempts
        self.max_agent_steps = max_agent_steps
        self.visited = set()
        self.url_cache = {}  # URL -> scraped content cache
        self.url_diagnostics_cache = {}  # URL -> scrape diagnostics cache
        self._run_dir = None
        self.current_root_question = None
        self.decomposition_metadata = {}

        self.question_metadata = {}  # question -> dict of all metadata

        self.cost_counters = {
            "llm_calls": {
                "decomposition": 0,      # question_breakdown calls
                "extraction": 0,         # _extract_questions calls
                "query_generation": 0,   # generate_search_queries calls
                "answer_extraction": 0,  # _extract_answer_from_web_content calls
                "critique": 0,           # critique_answer calls
                "scratchpad_update": 0,  # _update_scratchpad calls
                "node_planning": 0,      # bounded node planner calls
                "answer_synthesis": 0,   # final node answer synthesis
            },
            "total_llm_calls": 0,
            "total_search_queries": 0,
            "total_urls_scraped": 0,
        }

    def reset(self):
        """Reset run-specific state for a new sample. Keeps LLM instances and long-term memory."""
        self.answer_dict = {}
        self.scratchpad = ""
        self.scratchpad_critique = ""
        self.question_reverse_tree = {}
        self.thinking_reverse_tree = {}
        self.search_queries = {}
        self.thinking_search_queries = {}
        self.visited = set()
        self.url_cache = {}
        self.url_diagnostics_cache = {}
        self.question_metadata = {}
        self._run_dir = None
        self.current_root_question = None
        self.decomposition_metadata = {}
        self.exploration_results = []
        self.reflection_log = []
        self.cost_counters = {
            "llm_calls": {k: 0 for k in self.cost_counters["llm_calls"]},
            "total_llm_calls": 0,
            "total_search_queries": 0,
            "total_urls_scraped": 0,
        }

    def _child_budget_for_depth(self, depth: int) -> Optional[int]:
        if not self.child_budget_by_depth:
            return None
        return self.child_budget_by_depth.get(depth)

    def _extract_questions(self, response: str,thing_to_extract = "question") -> list[str]:
        system_prompt = f"""You are a {thing_to_extract} extraction assistant. Your task is to extract the {thing_to_extract} from the response. Output format:
        Return ONLY a valid JSON list of strings.
        Example:
        ["What is the main objective?", "How does this system work?"]
        """
        user_prompt = f"""Response: {response}"""
        self.cost_counters["llm_calls"]["extraction"] += 1
        self.cost_counters["total_llm_calls"] += 1
        return self.actor.call(
            [{"role": "user", "content": user_prompt}],
            system_prompt=system_prompt,
            thinking=False,
        )["full_text"]

    def parse_response(self,response: str) -> list[str]:
        """Parse the string output from extract_questions into a Python list of strings."""
        cleaned = response.strip()
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
        cleaned = cleaned.strip()

        try:
            parsed = json.loads(cleaned)
            if isinstance(parsed, list):
                return [str(item) for item in parsed]
        except json.JSONDecodeError:
            pass

        matches = re.findall(r'"([^"]+)"', cleaned)
        if matches:
            return matches

        return [line.strip().strip('"-,') for line in cleaned.splitlines() if line.strip().strip('"-,')]

    def _parse_json_list_strict(self, response: str) -> Optional[list[str]]:
        """Return a parsed JSON list if the response is valid JSON, else None."""
        cleaned = response.strip()
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
        cleaned = cleaned.strip()

        try:
            parsed = json.loads(cleaned)
        except json.JSONDecodeError:
            return None

        if not isinstance(parsed, list):
            return None

        return [str(item) for item in parsed]

    def _parse_or_repair_list_response(self, message_text: str, full_text: str, thing_to_extract="question") -> list[str]:
        """
        Prefer direct JSON parsing from the model's final answer.
        Fall back to the older extractor pass only if the JSON is malformed.
        """
        parsed = self._parse_json_list_strict(message_text)
        if parsed is not None:
            return parsed

        repaired = self._extract_questions(full_text, thing_to_extract=thing_to_extract)
        return self.parse_response(repaired)

    def _clean_json_payload(self, response: Optional[str]) -> str:
        if not response:
            return ""
        cleaned = response.strip()
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
        return cleaned.strip()

    def _parse_json_object_strict(self, response: Optional[str]) -> Optional[dict]:
        cleaned = self._clean_json_payload(response)
        if not cleaned:
            return None
        try:
            parsed = json.loads(cleaned)
        except json.JSONDecodeError:
            return None
        return parsed if isinstance(parsed, dict) else None

    def _extract_json_object(self, response: Optional[str]) -> Optional[dict]:
        cleaned = self._clean_json_payload(response)
        if not cleaned:
            return None
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start == -1 or end <= start:
            return None
        try:
            parsed = json.loads(cleaned[start:end + 1])
        except json.JSONDecodeError:
            return None
        return parsed if isinstance(parsed, dict) else None

    def _find_parent_question(self, question: str) -> Optional[str]:
        for parent, children in self.question_reverse_tree.items():
            if question in (children or []):
                return parent
        return None

    def _build_decomposition_tree_context(self, question: str) -> str:
        parent_question = self._find_parent_question(question)
        sibling_questions = []
        if parent_question:
            sibling_questions = [
                child for child in (self.question_reverse_tree.get(parent_question) or [])
                if child != question
            ]

        lines = [
            f"Root question: {self.current_root_question or question}",
            f"Parent question: {parent_question or '(none — this is the root question)'}",
            f"Current question: {question}",
            "Sibling questions under the same parent:",
        ]
        if sibling_questions:
            lines.extend(f"- {sibling}" for sibling in sibling_questions)
        else:
            lines.append("- (none)")
        return "\n".join(lines)

    def question_breakdown(self, question: str, thinking= False, depth: int = 0) -> list[str]:
        prompt_mode = "shared_standard"
        system_prompt = """You are a question decomposition assistant.
Your task:
Given a complex question, break it down into a set of simpler, atomic sub-questions that a person must know answer of to fully solve the original question.

Solver context (read this FIRST — it shapes how granular your sub-questions must be):
- Each sub-question you emit will be solved by a SINGLE-CALL web-search agent that runs only a handful of searches and synthesizes once. It is NOT a multi-step research loop.
- So every sub-question must be narrow enough to be answered from roughly one to two targeted web searches.
- Target ONE entity + ONE specific attribute / fact / metric / time-window per sub-question. Good leaf: "What was Brooklinen's reported 2023 annual revenue?" Bad leaf: "What is Brooklinen's financial profile and growth trajectory?"
- If a candidate sub-question bundles multiple independent facts (e.g. "describe X AND how it compares to Y AND its implications for Z"), split it further — one sub-question per fact.
- Before emitting any sub-question, sanity-check: "Could a couple of focused web searches plausibly surface pages that answer this in full?" If not, split it.

Guidelines:
1. Each sub-question must be clear, specific, and independently answerable.
2. Each sub-question must be narrow enough for a single-call web-search agent (see Solver context above) — if answering it would require multiple distinct lines of investigation, split it further.
3. Do NOT restate or paraphrase the original question.
4. Do NOT include unnecessary or redundant questions.
5. Ensure the sub-questions logically cover all reasoning steps required to solve the original question.
6. If the question is already atomic, return an empty list.
7. Dont make question ambiguous or vague, try not to use too many pronouns or vague references.
8. Do not have pronouns and references to the previous questions as each question will be independently solved and with no context of previous questions, if you want to make a reference write it completelty in the question to remove any ambiguity.
9. Final answer must be ONLY a valid JSON list of strings.
10. Do NOT use markdown fences or any text before or after the JSON.
11. If tree context is provided, use the parent/root/sibling context to avoid overlap with sibling branches and keep the decomposition focused on what is still missing.
12. Each root child and each sub-question must be self-contained and understandable in isolation.
13. Explicitly name the product, entity, and evidence target inside each question whenever relevant.
14. Avoid pronouns or phrases like "this solution", "this stack", or "this platform" unless the reference is completely unambiguous inside the question itself.
15. If the question names a central artifact, system, method, product, platform, tool, or component, include at least one self-contained sub-question that establishes its core capabilities, properties, constraints, or behavior.
16. You have no prior knowledge of the products, the seller and the consumer. You should never use your world knowledge to break down the questions. Do the breakdown without relying on your internal knowledge.
""" if not thinking else """You are a question decomposition assistant.
Your task:
Given a complex question, break it down into a set of simpler, atomic sub-questions that a person must know answer of to fully solve the original question.
Think carefully in hidden reasoning before answering.

Solver context (read this FIRST — it shapes how granular your sub-questions must be):
- Each sub-question you emit will be solved by a SINGLE-CALL web-search agent that runs only a handful of searches and synthesizes once. It is NOT a multi-step research loop.
- So every sub-question must be narrow enough to be answered from roughly one to two targeted web searches.
- Target ONE entity + ONE specific attribute / fact / metric / time-window per sub-question. Good leaf: "What was Brooklinen's reported 2023 annual revenue?" Bad leaf: "What is Brooklinen's financial profile and growth trajectory?"
- If a candidate sub-question bundles multiple independent facts (e.g. "describe X AND how it compares to Y AND its implications for Z"), split it further — one sub-question per fact.
- Before emitting any sub-question, sanity-check: "Could a couple of focused web searches plausibly surface pages that answer this in full?" If not, split it.

Guidelines:
1. Each sub-question must be clear, specific, and independently answerable.
2. Each sub-question must be narrow enough for a single-call web-search agent (see Solver context above) — if answering it would require multiple distinct lines of investigation, split it further.
3. Do NOT restate or paraphrase the original question.
4. Do NOT include unnecessary or redundant questions.
5. Ensure the sub-questions logically cover all reasoning steps required to solve the original question.
6. If the question is already atomic, return an empty list.
7. Final answer must be ONLY a valid JSON list of strings.
8. Do NOT use markdown fences or any text before or after the JSON.
9. If tree context is provided, use the parent/root/sibling context to avoid overlap with sibling branches and keep the decomposition focused on what is still missing.
10. Each root child and each sub-question must be self-contained and understandable in isolation.
11. Explicitly name the product, entity, and evidence target inside each question whenever relevant.
12. Avoid pronouns or phrases like "this solution", "this stack", or "this platform" unless the reference is completely unambiguous inside the question itself.
13. If the question names a central artifact, system, method, product, platform, tool, or component, include at least one self-contained sub-question that establishes its core capabilities, properties, constraints, or behavior.
14. You have no prior knowledge of the products, the seller and the consumer. You should never use your world knowledge to break down the questions. Do the breakdown without relying on your internal knowledge.
"""
        child_budget = self._child_budget_for_depth(depth)
        if child_budget is not None:
            system_prompt += (
                f"\n15. You have a budget of {child_budget} sub-questions for this node. "
                f"Return at most {child_budget} strings in the JSON list.You can create less then {child_budget} sub-questions if you think it is not necessary to create more.\n"
            )
        # Inject craft knowledge to guide decomposition (what dimensions matter)
        if depth == 0 and (self.long_term_memory or "").strip():
            system_prompt += (
                "\n\nCraft knowledge from past research (use this to guide what dimensions and angles to explore — "
                "e.g., if past research found that competitive positioning or ROI evidence matters, include sub-questions for those):\n"
                f"{self.long_term_memory}\n"
            )
        # Inject learned decomposition rules at ALL depths
        if (self.decomposition_rules or "").strip():
            system_prompt += (
                "\n\nLearned Question Decomposition Rules (from analyzing previous runs):\n"
                f"{self.decomposition_rules}\n"
            )
        tree_context = self._build_decomposition_tree_context(question)
        user_prompt = f"""Question: {question}

Tree context:
{tree_context}
{f'Decomposition budget for this node: at most {child_budget} sub-questions.' if child_budget is not None else ''}"""
        self.cost_counters["llm_calls"]["decomposition"] += 1
        self.cost_counters["total_llm_calls"] += 1
        response = self.actor.call(
            [{"role": "user", "content": user_prompt}],
            system_prompt=system_prompt,
            thinking=thinking,
            timeout=60,
            max_retries=2,
        )
        raw_response = response["full_text"]
        final_message = response["message"] or "[]"
        list_of_questions = self._parse_or_repair_list_response(
            final_message,
            raw_response,
            thing_to_extract="question",
        )
        raw_child_count = len(list_of_questions)
        if child_budget is not None:
            list_of_questions = list_of_questions[:child_budget]
        kept_child_count = len(list_of_questions)

        with self.lock:
            self.question_reverse_tree[question] = list_of_questions
            self.thinking_reverse_tree[question] = raw_response
            self.decomposition_metadata[question] = {
                "depth": depth,
                "prompt_mode": prompt_mode,
                "child_budget": child_budget,
                "raw_child_count": raw_child_count,
                "kept_child_count": kept_child_count,
                "budget_truncated": bool(child_budget is not None and raw_child_count > kept_child_count),
            }
            self.visited.add(question)
            
        return list_of_questions, raw_response
    
    def reverse_tree_generate_questions(self, initial_question: str, max_depth: int = 3, current_depth: int = 0,thinking = False):
        # Using BFS (layer by layer) with ThreadPoolExecutor to prevent deadlocks and optimize performance.
        if current_depth == 0 and not self.current_root_question:
            self.current_root_question = initial_question
        current_layer = [initial_question]

        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            for depth in range(current_depth, max_depth):
                if not current_layer:
                    break

                # Filter out questions we've already processed to avoid redundant LLM calls
                with self.lock:
                    to_process = [q for q in current_layer if q not in self.visited]
                    for q in to_process:
                        self.visited.add(q)  # Mark early to prevent duplicates in concurrent submissions

                if not to_process:
                    break

                # Execute breaking down of questions in parallel
                future_to_question = {
                    executor.submit(self.question_breakdown, q, thinking, depth): q
                    for q in to_process
                }
                new_layer = []

                for future in tqdm(as_completed(future_to_question), total=len(future_to_question), desc=f"Layer {depth+1}/{max_depth} Questions"):
                    try:
                        questions, _ = future.result()
                        new_layer.extend(questions)
                    except Exception as exc:
                        q = future_to_question[future]
                        print(f"\nError breaking down question '{q}': {exc}")
                seen_next = set()
                current_layer = [x for x in new_layer if not (x in seen_next or seen_next.add(x))]

        return self.question_reverse_tree

    def generate_search_queries(self,question: str) -> list[str]:
        system_prompt = """You are a search query generation assistant.
Your task: Generate a list of search queries that can be used to find the answer to the given question.

Guidelines:
1. Generate 3-5 search queries.
2. Each search query should be concise and specific.
3. Use different phrasing and keywords for each query.
4. Include variations in search strategy (e.g., direct question, keyword-based, specific entity search).
5. Avoid generic or overly broad queries.
6. Think carefully in hidden reasoning before answering.
7. Final answer must be ONLY a valid JSON list of strings.
8. Do NOT use markdown fences or any text before or after the JSON.
"""
        search_rules = self._get_search_strategy_rules()
        if search_rules:
            system_prompt += f"\n\nLearned Web Action Rules (from analyzing previous runs):\n{search_rules}\n"
        user_prompt = f"""Question: {question}"""
        self.cost_counters["llm_calls"]["query_generation"] += 1
        self.cost_counters["total_llm_calls"] += 1
        response = self.actor.call(
            [{"role": "user", "content": user_prompt}],
            system_prompt=system_prompt,
            thinking=False,
        )
        raw_response = response["full_text"]
        final_message = response["message"] or "[]"
        list_of_search_queries = self._parse_or_repair_list_response(
            final_message,
            raw_response,
            thing_to_extract="search queries",
        )
        
        with self.lock:
            self.search_queries[question] = list_of_search_queries
            self.thinking_search_queries[question] = raw_response
            self.visited.add(question)
            
        return list_of_search_queries, raw_response

    def _extract_answer_from_web_content(self, search_query, scraped_web_content, question):
        system_prompt = """
        You are a research evidence extractor. You are given raw web page content from search results.
        Your job is to extract ONLY the facts relevant to answering the given question, while preserving
        useful detail, qualifiers, examples, metrics, and specific claims.

        Rules:
        - Do NOT force the output into bullets unless bullets are naturally the clearest format.
        - Preserve important detail instead of over-compressing.
        - Keep concrete facts, constraints, examples, numbers, timelines, and comparisons when relevant.
        - Ignore boilerplate: navigation, cookie banners, ads, social links, author bios.
        - Do NOT copy-paste long passages from the page. Paraphrase faithfully.
        - If the page has no relevant content for the question, say: "No relevant information found."
        - Prefer a compact evidence-style extract, not a polished final answer.
        - Total output should usually stay under ~2500 words unless the content is extremely dense.
        - IMPORTANT: After your main extraction, add a "## Side Findings" section listing any notable
          facts, signals, or angles found in the content that are NOT directly relevant to the current
          question but could be useful for the broader research (e.g., competitive intelligence,
          executive changes, regulatory updates, market trends, financial signals or anything else). If there are none, omit the section.
        """
        user_prompt = f"""
        Question: {question}
        Search Query: {search_query}
        Web Content: {scraped_web_content}

        Extract the relevant evidence in enough detail to support answering the question later:
        """
        self.cost_counters["llm_calls"]["answer_extraction"] += 1
        self.cost_counters["total_llm_calls"] += 1
        response = self.actor.call(
            [{"role": "user", "content": user_prompt}],
            system_prompt=system_prompt,
            thinking=False,
            timeout=60,
            max_retries=2,
        )["full_text"]
        return response

    @staticmethod
    def _extract_side_findings(text: str) -> list[str]:
        """Extract side findings from extraction output."""
        idx = text.find("\n## Side Findings")
        if idx == -1:
            idx = text.find("\n## side findings")
        if idx == -1:
            return []
        block = text[idx:]
        findings = []
        for line in block.split("\n"):
            line = line.strip()
            if line.startswith("- ") or line.startswith("* "):
                findings.append(line[2:].strip())
            elif line.startswith("•"):
                findings.append(line[1:].strip())
        return findings

    def parse_evaluation_json(self,text: str) -> dict:
        """
        Parses a fixed-schema JSON string of the form:
        {
            "is_correct": true/false,
            "is_sufficient": true/false,
            "explanation": "..."
        }
        """
        correct_pattern = r'"is_correct"\s*:\s*(true|false)'
        sufficient_pattern = r'"is_sufficient"\s*:\s*(true|false)'
        explanation_pattern = r'"explanation"\s*:\s*"((?:[^"\\]|\\.)*)"'
        correct_match = re.search(correct_pattern, text, re.IGNORECASE)
        sufficient_match = re.search(sufficient_pattern, text, re.IGNORECASE)
        explanation_match = re.search(explanation_pattern, text, re.DOTALL)

        if not (correct_match and sufficient_match and explanation_match):
            raise ValueError("Invalid JSON format")

        return {
            "is_correct": correct_match.group(1).lower() == "true",
            "is_sufficient": sufficient_match.group(1).lower() == "true",
            "explanation": explanation_match.group(1)
        }

    def _parse_json_object_strict(self, response: str) -> Optional[dict]:
        """Return a parsed JSON object if the response is valid JSON, else None."""
        if response is None:
            return None

        cleaned = response.strip()
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
        cleaned = cleaned.strip()

        if "{" in cleaned and "}" in cleaned:
            start = cleaned.find("{")
            end = cleaned.rfind("}") + 1
            cleaned = cleaned[start:end]

        try:
            parsed = json.loads(cleaned)
        except json.JSONDecodeError:
            return None

        return parsed if isinstance(parsed, dict) else None

    def _repair_json_object(self, response: str, schema_prompt: str) -> Optional[dict]:
        """Repair malformed JSON object output only as a fallback path."""
        self.cost_counters["llm_calls"]["extraction"] += 1
        self.cost_counters["total_llm_calls"] += 1
        repaired = self.actor.call(
            [{"role": "user", "content": f"Response to repair:\n{response}"}],
            system_prompt=schema_prompt,
            thinking=False,
        )["full_text"]
        return self._parse_json_object_strict(repaired)

    def _parse_or_repair_json_object(self, message_text: str, full_text: str, schema_prompt: str) -> Optional[dict]:
        parsed = self._parse_json_object_strict(message_text)
        if parsed is not None:
            return parsed
        return self._repair_json_object(full_text, schema_prompt)

    def _empty_question_metadata(self, level=None, node_type=None) -> dict:
        log_format_version = (
            "react_agent_trace_v1"
            if self.solver_mode in {"react_levelwise", "react_legacy"}
            else "attempt_trace_v2"
        )
        return {
            "scratchpad_snapshot": "",
            "search_queries_used": [],
            "search_events": [],
            "urls_scraped": [],
            "normalized_urls_scraped": [],
            "num_unique_urls_scraped": 0,
            "num_repeated_urls_scraped": 0,
            "repeated_urls_scraped": [],
            "num_memory_searches": 0,
            "num_memory_hits": 0,
            "direct_attribution_sources": [],
            "has_direct_memory_attribution": False,
            "has_direct_child_qa_attribution": False,
            "num_memory_to_web_attribution": 0,
            "memory_to_web_attribution_queries": [],
            "num_memory_helped_websearch": 0,
            "memory_helped_websearch_queries": [],
            "google_result_urls": [],
            "normalized_google_result_urls": [],
            "num_google_result_urls": 0,
            "num_unique_google_result_urls": 0,
            "num_repeated_google_result_urls": 0,
            "repeated_google_result_urls": [],
            "critique_results": [],
            "answer": None,
            "final_critique": None,
            "tree_level": level,
            "node_type": node_type,
            "num_search_retries": 0,
            "answered_from_scratchpad": False,
            "answered_from_child_context": False,
            "used_child_context": False,
            "used_scratchpad_fallback": False,
            "answer_source": None,
            "solver_mode": self.solver_mode,
            "log_format_version": log_format_version,
            "agent_trace": [],
            "attempt_trace": [],
            "judge_history": [],
            "attempt_count": 0,
            "successful_attempt": None,
            "scratchpad_delta": None,
            "was_new_info": None,
            "side_findings": [],
        }

    def _ensure_question_metadata(self, question: str, level=None, node_type=None) -> dict:
        with self.lock:
            if question not in self.question_metadata:
                self.question_metadata[question] = self._empty_question_metadata(level=level, node_type=node_type)

            meta = self.question_metadata[question]
            defaults = self._empty_question_metadata(level=level, node_type=node_type)
            for key, value in defaults.items():
                if key not in meta:
                    meta[key] = value

            if level is not None:
                meta["tree_level"] = level
            if node_type is not None:
                meta["node_type"] = node_type

            meta["solver_mode"] = self.solver_mode
            meta["log_format_version"] = (
                "react_agent_trace_v1"
                if self.solver_mode in {"react_levelwise", "react_legacy"}
                else "attempt_trace_v2"
            )
        return meta

    def _extract_strategy_section(self, section_title: str) -> str:
        """Extract one section from the strategy document if it uses section headers."""
        strategy_text = (self.decomposition_strategy or "").strip()
        if not strategy_text:
            return ""

        pattern = rf"^##\s+{re.escape(section_title)}\s*$\n?(.*?)(?=^##\s+|\Z)"
        match = re.search(pattern, strategy_text, flags=re.MULTILINE | re.DOTALL)
        if match:
            return match.group(1).strip()
        return ""

    def _get_decomposition_strategy_rules(self) -> str:
        return self._extract_strategy_section("Question Decomposition Rules")

    def _get_search_strategy_rules(self) -> str:
        # Prefer web_action_rules if set (new training pipeline), fall back to legacy decomposition_strategy
        if (self.web_action_rules or "").strip():
            return self.web_action_rules.strip()
        return self._extract_strategy_section("Search Query Rules")

    def _normalize_result_url(self, url_str: str) -> str:
        url_text = (url_str or "").strip()
        if not url_text:
            return ""

        parsed = urlparse(url_text)
        scheme = (parsed.scheme or "https").lower()
        netloc = (parsed.netloc or "").lower().strip()
        if not netloc:
            return ""
        if netloc.startswith("www."):
            netloc = netloc[4:]
        if scheme == "http" and netloc.endswith(":80"):
            netloc = netloc[:-3]
        if scheme == "https" and netloc.endswith(":443"):
            netloc = netloc[:-4]

        path = parsed.path or "/"
        path = re.sub(r"/{2,}", "/", path)
        if path != "/" and path.endswith("/"):
            path = path.rstrip("/")

        tracking_params = {
            "ved", "ei", "sa", "usg", "oq", "aqs", "source", "sxsrf",
            "gws_rd", "sei", "gs_lcrp", "gs_lp", "sca_esv", "iflsig",
            "rlz", "ie", "client",
        }
        filtered_query = []
        for key, value in parse_qsl(parsed.query, keep_blank_values=True):
            key_lower = key.lower()
            if key_lower.startswith("utm_") or key_lower in tracking_params:
                continue
            filtered_query.append((key, value))
        query = urlencode(filtered_query, doseq=True)

        return urlunparse((scheme, netloc, path, "", query, ""))

    def _repetition_stats(self, values: list[str]) -> dict:
        filtered = [value for value in values if value]
        counts = Counter(filtered)
        repeated = sorted(value for value, count in counts.items() if count > 1)
        return {
            "total": len(filtered),
            "unique": len(counts),
            "repeated_count": sum(count - 1 for count in counts.values() if count > 1),
            "repeated_values": repeated,
        }

    def _memory_observation_has_useful_content(self, observation: str) -> bool:
        text = (observation or "").strip()
        if not text:
            return False

        normalized = re.sub(r"\s+", " ", text).strip().lower()
        negative_markers = {
            "memory is empty. no prior knowledge available.",
            "i don't recall anything relevant about this.",
            "i do not recall anything relevant about this.",
            "i don't recall anything relevant",
            "i do not recall anything relevant",
        }
        return normalized not in negative_markers

    def _set_direct_attribution(self, meta: dict, *, memory: bool = False, child_qa: bool = False):
        sources = []
        if memory:
            sources.append("memory")
        if child_qa:
            sources.append("child_qa")
        meta["direct_attribution_sources"] = sources
        meta["has_direct_memory_attribution"] = bool(memory)
        meta["has_direct_child_qa_attribution"] = bool(child_qa)

    def _record_candidate_result_urls(self, meta: dict, candidate_results: list[dict]):
        if not candidate_results:
            return

        raw_urls = []
        normalized_urls = []
        for result in candidate_results:
            if not isinstance(result, dict):
                continue
            raw_url = (result.get("url") or result.get("href") or "").strip()
            if not raw_url:
                continue
            raw_urls.append(raw_url)
            normalized_url = self._normalize_result_url(raw_url)
            if normalized_url:
                normalized_urls.append(normalized_url)

        if not raw_urls and not normalized_urls:
            return

        meta.setdefault("google_result_urls", []).extend(raw_urls)
        meta.setdefault("normalized_google_result_urls", []).extend(normalized_urls)

        stats = self._repetition_stats(meta.get("normalized_google_result_urls", []))
        meta["num_google_result_urls"] = stats["total"]
        meta["num_unique_google_result_urls"] = stats["unique"]
        meta["num_repeated_google_result_urls"] = stats["repeated_count"]
        meta["repeated_google_result_urls"] = stats["repeated_values"]

    def _record_scraped_url(self, meta: dict, url_str: str):
        raw_url = (url_str or "").strip()
        if not raw_url:
            return

        meta.setdefault("urls_scraped", []).append(raw_url)
        normalized_url = self._normalize_result_url(raw_url)
        if normalized_url:
            meta.setdefault("normalized_urls_scraped", []).append(normalized_url)
        else:
            meta.setdefault("normalized_urls_scraped", [])

        stats = self._repetition_stats(meta.get("normalized_urls_scraped", []))
        meta["num_unique_urls_scraped"] = stats["unique"]
        meta["num_repeated_urls_scraped"] = stats["repeated_count"]
        meta["repeated_urls_scraped"] = stats["repeated_values"]

    def _append_search_event(
        self,
        meta: dict,
        node_question: str,
        query: str,
        urls_scraped: list[str],
        observation: str,
        search_error: str = None,
        had_useful_content: bool = False,
        had_relevant_content: Optional[bool] = None,
        step: Optional[int] = None,
        attempt: Optional[int] = None,
        url_attempts: Optional[list[dict]] = None,
        scrape_summary: Optional[str] = None,
        candidate_results: Optional[list[dict]] = None,
        selected_result_indices: Optional[list[int]] = None,
        event_type: str = "search",
        memory_assisted: bool = False,
        memory_assist_query: Optional[str] = None,
    ):
        url_attempts = list(url_attempts or [])
        candidate_results = list(candidate_results or [])
        candidate_result_urls = []
        normalized_candidate_result_urls = []
        for result in candidate_results:
            if not isinstance(result, dict):
                continue
            raw_url = (result.get("url") or result.get("href") or "").strip()
            if not raw_url:
                continue
            candidate_result_urls.append(raw_url)
            normalized_url = self._normalize_result_url(raw_url)
            if normalized_url:
                normalized_candidate_result_urls.append(normalized_url)
        failure_types = sorted({
            attempt_info.get("status")
            for attempt_info in url_attempts
            if attempt_info.get("status") and attempt_info.get("status") != "success"
        })
        event = {
            "query": query,
            "node_question": node_question,
            "step": step,
            "attempt": attempt,
            "urls_scraped": list(urls_scraped or []),
            "num_urls_scraped": len(urls_scraped or []),
            "url_attempts": url_attempts,
            "num_urls_attempted": len(url_attempts),
            "num_urls_with_content": sum(1 for attempt_info in url_attempts if attempt_info.get("status") == "success"),
            "num_urls_failed": sum(1 for attempt_info in url_attempts if attempt_info.get("status") != "success"),
            "failure_types": failure_types,
            "scrape_summary": scrape_summary,
            "candidate_results": candidate_results,
            "num_candidate_results": len(candidate_results),
            "candidate_result_urls": candidate_result_urls,
            "normalized_candidate_result_urls": normalized_candidate_result_urls,
            "selected_result_indices": list(selected_result_indices or []),
            "event_type": event_type,
            "memory_assisted": bool(memory_assisted),
            "memory_assist_query": memory_assist_query,
            "memory_to_web_attribution": bool(memory_assisted),
            "memory_to_web_attribution_memory_query": memory_assist_query,
            "observation": (observation or "")[:4000],
            "search_error": search_error,
            "had_useful_content": bool(had_useful_content),
            "had_relevant_content": bool(
                had_useful_content if had_relevant_content is None else had_relevant_content
            ),
        }
        meta.setdefault("search_events", []).append(event)
        self._record_candidate_result_urls(meta, candidate_results)

    def _update_latest_search_event(
        self,
        meta: dict,
        query: str,
        urls_scraped: list[str],
        observation: str,
        search_error: Optional[str] = None,
        had_useful_content: bool = False,
        had_relevant_content: Optional[bool] = None,
        url_attempts: Optional[list[dict]] = None,
        scrape_summary: Optional[str] = None,
        selected_result_indices: Optional[list[int]] = None,
    ):
        search_events = meta.get("search_events") or []
        for event in reversed(search_events):
            if event.get("query") != query:
                continue
            event["urls_scraped"] = list(urls_scraped or [])
            event["num_urls_scraped"] = len(urls_scraped or [])
            event["url_attempts"] = list(url_attempts or [])
            event["num_urls_attempted"] = len(url_attempts or [])
            event["num_urls_with_content"] = sum(
                1 for attempt_info in (url_attempts or [])
                if attempt_info.get("status") == "success"
            )
            event["num_urls_failed"] = sum(
                1 for attempt_info in (url_attempts or [])
                if attempt_info.get("status") != "success"
            )
            event["failure_types"] = sorted({
                attempt_info.get("status")
                for attempt_info in (url_attempts or [])
                if attempt_info.get("status") and attempt_info.get("status") != "success"
            })
            event["scrape_summary"] = scrape_summary
            event["selected_result_indices"] = list(selected_result_indices or [])
            event["observation"] = (observation or "")[:4000]
            event["search_error"] = search_error
            event["had_useful_content"] = bool(had_useful_content)
            event["had_relevant_content"] = bool(
                had_useful_content if had_relevant_content is None else had_relevant_content
            )
            event["event_type"] = "search_results_and_scrape"
            return

        self._append_search_event(
            meta=meta,
            node_question="",
            query=query,
            urls_scraped=urls_scraped,
            observation=observation,
            search_error=search_error,
            had_useful_content=had_useful_content,
            had_relevant_content=had_relevant_content,
            url_attempts=url_attempts,
            scrape_summary=scrape_summary,
            selected_result_indices=selected_result_indices,
            event_type="scrape_results",
        )

    def _summarize_url_attempts(self, url_attempts: list[dict]) -> dict:
        attempted = len(url_attempts)
        usable = sum(1 for attempt_info in url_attempts if attempt_info.get("status") == "success")
        failure_counts = defaultdict(int)
        for attempt_info in url_attempts:
            status = attempt_info.get("status")
            if status and status != "success":
                failure_counts[status] += 1
        return {
            "attempted": attempted,
            "usable": usable,
            "failed": max(0, attempted - usable),
            "failure_counts": dict(sorted(failure_counts.items())),
        }

    def _format_scrape_summary(self, url_attempts: list[dict]) -> str:
        summary = self._summarize_url_attempts(url_attempts)
        if summary["attempted"] == 0:
            return "Scrape summary: no result URLs were available to scrape."

        parts = [
            f"Scrape summary: {summary['usable']}/{summary['attempted']} URLs yielded usable content."
        ]
        if summary["failure_counts"]:
            parts.append(
                "Failures: " + ", ".join(
                    f"{status} x{count}" for status, count in summary["failure_counts"].items()
                ) + "."
            )
        return " ".join(parts)

    def _scrape_url_with_cache(self, url_str: str) -> tuple[str, dict]:
        if url_str in self.url_cache:
            cached_content = self.url_cache[url_str]
            cached_meta = dict(self.url_diagnostics_cache.get(url_str) or {})
            cached_meta["from_cache"] = True
            if "content_chars" not in cached_meta:
                cached_meta["content_chars"] = len(cached_content or "")
            if "status" not in cached_meta:
                cached_meta["status"] = "success" if cached_content else "empty_content"
            return cached_content, cached_meta

        try:
            content, scrape_meta = scrape_webpage(url_str, return_metadata=True)
        except TypeError as exc:
            if "return_metadata" not in str(exc):
                raise
            # Backward-compatible fallback if a long-lived process still has an older
            # utils.scrape_webpage loaded without the return_metadata argument.
            content = scrape_webpage(url_str)
            scrape_meta = {
                "status": "success" if content else "empty_content",
                "source": "legacy_scrape_webpage",
                "content_chars": len(content or ""),
                "attempts": [],
                "error_detail": "fallback_after_legacy_scrape_signature",
            }
        normalized_meta = {
            "status": scrape_meta.get("status", "empty_content"),
            "source": scrape_meta.get("source"),
            "content_chars": scrape_meta.get("content_chars", len(content or "")),
            "attempts": scrape_meta.get("attempts", []),
            "error_detail": scrape_meta.get("error_detail"),
            "from_cache": False,
        }
        with self.lock:
            self.url_cache[url_str] = content
            self.url_diagnostics_cache[url_str] = normalized_meta
        return content, dict(normalized_meta)

    def _sanitize_agent_action_input(self, action: str, action_input: str) -> str:
        cleaned = (action_input or "").strip()
        if not cleaned:
            return ""

        cleaned = re.split(r"\n(?:OBSERVATION|THOUGHT|ACTION|ACTION_INPUT):", cleaned, maxsplit=1)[0].strip()

        if action in {"SEARCH_WEB", "SCRAPE_RESULTS"}:
            cleaned = cleaned.splitlines()[0].strip()
        elif action == "GENERATE_ANSWER" and cleaned.lower() in {"not needed", "none", "n/a"}:
            cleaned = ""

        return cleaned

    def _tokenize_search_text(self, text: str) -> set[str]:
        return {
            token for token in re.findall(r"[a-z0-9]+", (text or "").lower())
            if len(token) >= 3
        }

    def _rank_search_results(self, search_query: str, question: str, results: list[dict]) -> list[dict]:
        query_tokens = self._tokenize_search_text(search_query)
        question_tokens = self._tokenize_search_text(question)
        noisy_domains = {
            "youtube.com", "www.youtube.com", "facebook.com", "www.facebook.com",
            "instagram.com", "www.instagram.com", "tiktok.com", "www.tiktok.com",
            "pinterest.com", "www.pinterest.com",
        }

        ranked = []
        for idx, result in enumerate(results or []):
            title = result.get("title", "") or ""
            snippet = result.get("snippet", "") or result.get("content", "") or ""
            url = result.get("url", "") or result.get("href", "") or ""
            domain = urlparse(url).netloc.lower()
            text_tokens = self._tokenize_search_text(" ".join([title, snippet, url]))

            query_overlap = len(query_tokens & text_tokens)
            question_overlap = len(question_tokens & text_tokens)
            score = (3.0 * query_overlap) + (1.2 * question_overlap)
            if snippet:
                score += 0.5
            if domain and any(token in domain for token in query_tokens):
                score += 1.0
            if domain.endswith(".gov") or ".gov." in domain or domain.endswith(".edu") or ".edu." in domain:
                score += 0.8
            if domain in noisy_domains:
                score -= 2.0
            if url.lower().endswith(".pdf"):
                score += 0.2

            ranked.append({
                **result,
                "domain": domain,
                "_ranking_score": score,
                "_original_index": idx,
            })

        ranked.sort(key=lambda item: (item.get("_ranking_score", 0.0), -(item.get("_original_index", 0))), reverse=True)
        return ranked

    def _format_search_candidates_observation(self, search_query: str, ranked_results: list[dict]) -> str:
        if not ranked_results:
            return (
                f"Search results for '{search_query}' returned no promising result cards.\n"
                "Do SEARCH_WEB again with a better, more targeted query."
            )

        lines = [f"Search result cards for '{search_query}':"]
        for idx, result in enumerate(ranked_results, 1):
            title = (result.get("title") or "").strip() or "(no title)"
            domain = result.get("domain") or urlparse(result.get("url", "")).netloc or "(unknown domain)"
            url = result.get("url") or result.get("href") or ""
            snippet = (result.get("snippet") or result.get("content") or "").strip()
            if len(snippet) > 280:
                snippet = snippet[:280] + "..."
            lines.append(f"[{idx}] {title}")
            lines.append(f"Domain: {domain}")
            lines.append(f"URL: {url}")
            lines.append(f"Snippet: {snippet or '(no snippet)'}")
            lines.append("")

        lines.append("If any results look promising, use SCRAPE_RESULTS with up to 3 result numbers, e.g. ACTION_INPUT: 1,3")
        lines.append("If none look promising, do SEARCH_WEB with a better query instead of scraping bad results.")
        return "\n".join(lines).strip()

    def _parse_scrape_selection(self, action_input: str, max_index: int) -> list[int]:
        raw_indices = re.findall(r"\d+", action_input or "")
        selected = []
        for raw_idx in raw_indices:
            try:
                idx = int(raw_idx)
            except ValueError:
                continue
            if 1 <= idx <= max_index and idx not in selected:
                selected.append(idx)
            if len(selected) >= 3:
                break
        return selected

    def _has_relevant_web_findings(self, extracted_text: str) -> bool:
        text = (extracted_text or "").strip().lower()
        if not text:
            return False

        negative_markers = [
            "no relevant information found",
            "contains no information regarding",
            "none of this content contains information regarding",
            "unrelated links",
            "provided web content consists of unrelated",
            "the content appears to be from a youtube footer",
            "the content appears to be from a page footer",
        ]
        return not any(marker in text for marker in negative_markers)

    def _append_agent_trace_step(
        self,
        meta: dict,
        action: str,
        action_input: str = "",
        observation: str = "",
        thought: str = "",
        reasoning: Optional[str] = None,
        model_output: Optional[str] = None,
        parsed_output=None,
        attempt: Optional[int] = None,
    ):
        step_record = {
            "step": len(meta["agent_trace"]) + 1,
            "thought": thought,
            "action": action,
            "action_input": action_input,
            "observation": observation,
        }
        if reasoning is not None:
            step_record["reasoning"] = reasoning
        if model_output is not None:
            step_record["model_output"] = model_output
        if parsed_output is not None:
            step_record["parsed_output"] = parsed_output
        if attempt is not None:
            step_record["attempt"] = attempt
        meta["agent_trace"].append(step_record)

    def _serialize_attempt_history(self, attempt_trace: list[dict]) -> str:
        if not attempt_trace:
            return "No previous attempts."

        lines = []
        for attempt in attempt_trace:
            lines.append(f"Attempt {attempt.get('attempt', '?')}:")
            plan = attempt.get("plan") or {}
            answer = attempt.get("answer") or {}
            search = attempt.get("web_search") or {}
            judge = attempt.get("judge") or {}
            outcome = attempt.get("outcome") or {}

            lines.append(f"- Decision: {plan.get('decision', 'UNKNOWN')}")
            if plan.get("rationale"):
                lines.append(f"- Plan Rationale: {plan['rationale'][:500]}")
            if search.get("query"):
                lines.append(f"- Search Query: {search['query']}")
            if answer.get("text"):
                lines.append(f"- Candidate Answer: {answer['text'][:1500]}")
            critique = judge.get("result") or attempt.get("critique")
            if critique:
                lines.append(
                    "- Judge Feedback: "
                    f"correct={critique.get('is_correct')} "
                    f"sufficient={critique.get('is_sufficient')} "
                    f"because {critique.get('explanation', '')}"
                )
            if search.get("findings"):
                lines.append(f"- Web Findings: {search['findings'][:2000]}")
            if outcome.get("retry_reason"):
                lines.append(f"- Retry Reason: {outcome['retry_reason'][:500]}")
        return "\n".join(lines)

    @staticmethod
    def _strip_sources_block(text: str) -> str:
        """Remove the ## Sources citation block from answer text."""
        idx = text.find("\n## Sources")
        if idx == -1:
            idx = text.find("\n## sources")
        return text[:idx].rstrip() if idx != -1 else text

    @staticmethod
    def _parse_citations(text: str) -> list[str]:
        """Extract URLs from the ## Sources block of an answer."""
        idx = text.find("\n## Sources")
        if idx == -1:
            idx = text.find("\n## sources")
        if idx == -1:
            return []
        sources_block = text[idx:]
        urls = re.findall(r'\[\d+\]\s+(https?://\S+)', sources_block)
        return list(dict.fromkeys(urls))  # dedup, preserve order

    @staticmethod
    def _normalize_url_for_compare(url: str) -> str:
        """Normalize a URL for comparison: strip trailing slashes, fragments, tracking params."""
        url = url.strip().rstrip("/")
        parsed = urlparse(url)
        # Strip fragment
        return urlunparse(parsed._replace(fragment="")).rstrip("/")

    def _filter_citations(self, answer: str, allowed_urls: list[str]) -> str:
        """Post-process answer to remove citations for URLs not in allowed_urls.

        Guarantees citation accuracy: only URLs that were actually scraped or
        inherited from child answers will appear in ## Sources.
        """
        if not allowed_urls:
            return self._strip_sources_block(answer)

        cited_urls = self._parse_citations(answer)
        if not cited_urls:
            return answer

        # Build normalized allowed set
        allowed_normalized = {self._normalize_url_for_compare(u) for u in allowed_urls}

        # Map old [N] -> url, filter to allowed only
        idx = answer.find("\n## Sources")
        if idx == -1:
            idx = answer.find("\n## sources")
        if idx == -1:
            return answer

        sources_block = answer[idx:]
        body = answer[:idx].rstrip()

        # Parse each citation line with its number
        old_entries = re.findall(r'\[(\d+)\]\s+(https?://\S+)', sources_block)

        # Filter: keep only URLs in allowed set
        kept = []
        old_to_new = {}  # old_num_str -> new_num_str
        for old_num_str, url in old_entries:
            norm = self._normalize_url_for_compare(url)
            if norm in allowed_normalized:
                new_num = len(kept) + 1
                old_to_new[old_num_str] = str(new_num)
                kept.append((new_num, url))

        if not kept:
            # No valid citations — strip entire Sources block
            return body

        # Rebuild Sources block
        new_sources = "\n\n## Sources\n" + "\n".join(f"[{n}] {url}" for n, url in kept)

        # Renumber inline references in the body
        # Replace [old_num] with [new_num], remove refs to dropped citations
        def _replace_inline_ref(m):
            old_n = m.group(1)
            if old_n in old_to_new:
                return f"[{old_to_new[old_n]}]"
            return ""  # Drop reference to removed citation

        body = re.sub(r'\[(\d+)\]', _replace_inline_ref, body)

        return body + new_sources

    def _get_allowed_citation_urls(self, question: str, search_log=None, meta=None) -> list[str]:
        """Build the set of URLs that are allowed as citations for a question.

        Includes: directly scraped URLs + all_citations from child nodes.
        """
        allowed = []
        # URLs scraped directly for this question
        if search_log and search_log.get("urls_scraped"):
            allowed.extend(search_log["urls_scraped"])
        if meta and meta.get("urls_scraped"):
            allowed.extend(meta["urls_scraped"])
        # URLs inherited from children
        children = self.question_reverse_tree.get(question, [])
        for child in children:
            child_meta = self.question_metadata.get(child, {})
            allowed.extend(child_meta.get("all_citations", []))
            allowed.extend(child_meta.get("direct_citations", []))
        # Dedup preserving order
        return list(dict.fromkeys(allowed))

    def _gather_source_material(self, meta: dict) -> str:
        """Build URL→content context from search events for citation mapping."""
        parts = []
        for event in meta.get("search_events", []):
            if not event.get("had_useful_content"):
                continue
            obs = event.get("observation", "")
            urls = event.get("urls_scraped", [])
            if obs and urls:
                url_list = ", ".join(urls)
                parts.append(f"URLs scraped: {url_list}\nContent:\n{obs}")
        return "\n\n---\n\n".join(parts)

    def _add_citations_posthoc(self, answer: str, allowed_urls: list[str], question: str, source_material: str = "") -> str:
        """Add citations to an accepted answer in a separate LLM call.

        This keeps the answer generation focused on quality, and adds
        accurate citations after the fact using only verified URLs.
        source_material contains the actual scraped content per URL so
        the LLM can accurately map claims to sources.
        """
        if not allowed_urls:
            return answer

        numbered_urls = "\n".join(f"[{i+1}] {url}" for i, url in enumerate(allowed_urls))

        system_prompt = """You are a citation assistant. Your job is to add source citations to a research answer.

Rules:
1. Do NOT change the answer content — keep every sentence, fact, and structure exactly as-is.
2. Add inline citations [1], [2], etc. after factual claims that are supported by the provided source material.
3. At the end, add a "## Sources" section listing only the URLs you actually referenced inline.
   Format: [N] https://...  (one per line, numbered sequentially).
4. Only cite from the provided URL list. Do not invent or guess URLs.
5. Match claims to sources by comparing the answer text against the scraped content provided below.
6. If a claim cannot be tied to any provided source, leave it uncited — do not force a citation.
7. If no source is relevant to the answer at all, return the answer unchanged with no ## Sources section."""

        source_section = ""
        if source_material:
            # Truncate to avoid blowing context
            max_chars = 30000
            if len(source_material) > max_chars:
                source_material = source_material[:max_chars] + "\n...[TRUNCATED]"
            source_section = f"""

Here is the actual scraped content from those URLs (use this to match claims to sources):
{source_material}"""

        prompt = f"""Here is the answer to annotate with citations:

---
{answer}
---

Here are the URLs that were actually scraped and read during research:
{numbered_urls}{source_section}

Add inline citations and a ## Sources section. Do not modify the answer content."""

        self.cost_counters["llm_calls"].setdefault("citation_posthoc", 0)
        self.cost_counters["llm_calls"]["citation_posthoc"] += 1
        self.cost_counters["total_llm_calls"] += 1
        response = self.actor.call(
            [{"role": "user", "content": prompt}],
            system_prompt=system_prompt,
            thinking=False,
        )
        cited_answer = response.get("message") or response.get("full_text") or answer

        # Safety net: filter out any hallucinated URLs
        cited_answer = self._filter_citations(cited_answer, allowed_urls)
        return cited_answer

    def _build_adhoc_citation_addon(self, allowed_urls: list[str]) -> tuple[str, str]:
        """Return (system_prompt_addon, user_prompt_addon) for adhoc citation mode.

        Uses Markdown hyperlink format ([N](url)) inline — no ## Sources block.
        """
        if not allowed_urls:
            return "", ""
        numbered = "\n".join(f"[{i+1}] {url}" for i, url in enumerate(allowed_urls))
        system_addon = """
Citation instructions:
- Cite inline using Markdown hyperlink format: ([1](https://url)) immediately after the claim.
- Multiple citations: ([1](https://url1), [2](https://url2))
- Only cite from the URL list provided. Do not invent URLs.
- Do NOT add a Sources section at the end.
- If a claim cannot be tied to any provided source, leave it uncited."""
        user_addon = f"\nVerified sources you may cite (use their numbers above):\n{numbered}"
        return system_addon, user_addon

    @staticmethod
    def _parse_citations_adhoc(text: str) -> list[str]:
        """Extract URLs from inline ([N](url)) citation markers."""
        urls = re.findall(r'\(\[\d+\]\((https?://[^)]+)\)\)', text)
        return list(dict.fromkeys(urls))

    def _filter_citations_adhoc(self, answer: str, allowed_urls: list[str]) -> str:
        """Remove inline ([N](url)) citations for URLs not in the allowed set."""
        if not allowed_urls:
            allowed_normalized = set()
        else:
            allowed_normalized = {self._normalize_url_for_compare(u) for u in allowed_urls}

        def _keep_or_drop(m):
            url = m.group(1)
            if self._normalize_url_for_compare(url) in allowed_normalized:
                return m.group(0)
            return ""

        return re.sub(r'\(\[\d+\]\((https?://[^)]+)\)\)', _keep_or_drop, answer)

    def _build_child_qa_context(self, question: str, strip_citations: bool = False) -> tuple[str, int, int]:
        children = self.question_reverse_tree.get(question, [])
        if not children:
            return "", 0, 0

        lines = []
        answered_children = 0
        unresolved_children = []

        for child in children:
            child_result = self.answer_dict.get(child)
            if child_result:
                answered_children += 1
                child_answer, _child_critique = child_result
                if strip_citations:
                    child_answer = self._strip_sources_block(child_answer)
                lines.append(f"Q: {child}\nA: {child_answer}")
            else:
                unresolved_children.append(child)

        return "\n\n".join(lines), answered_children, len(unresolved_children)

    def _generate_single_search_query(
        self,
        question: str,
        node_type: str,
        child_context: str = "",
        attempt_history: str = "",
        prior_search_queries: Optional[list[str]] = None,
    ) -> dict:
        prior_search_queries = prior_search_queries or []
        system_prompt = """You generate one web search query for a research task.

Rules:
1. Output ONLY one search query as plain text.
2. Make it specific enough to find unique evidence quickly.
3. Do not repeat prior search queries.
4. Prefer search terms a human would type into Google.
5. No quotes, bullets, numbering, or explanations.
"""
        search_rules = self._get_search_strategy_rules()
        if search_rules:
            system_prompt += f"\n\nLearned Web Action Rules (from analyzing previous runs):\n{search_rules}\n"
        child_context_block = f"Relevant Q/A context:\n{child_context}\n" if child_context else ""
        attempt_history_block = f"Previous attempts:\n{attempt_history}\n" if attempt_history else ""
        prior_queries_block = (
            "Prior search queries to avoid:\n" + "\n".join(prior_search_queries)
            if prior_search_queries
            else "Prior search queries to avoid: (none)"
        )
        user_prompt = (
            f"Question: {question}\n"
            f"Node type: {node_type}\n\n"
            f"{child_context_block}"
            f"{attempt_history_block}"
            f"{prior_queries_block}\n"
        )
        self.cost_counters["llm_calls"]["query_generation"] += 1
        self.cost_counters["total_llm_calls"] += 1
        response = self.actor.call(
            [{"role": "user", "content": user_prompt}],
            system_prompt=system_prompt,
            thinking=True,
        )
        response_text = response["message"] or response["full_text"] or ""
        query = response_text.strip().splitlines()[0].strip().strip('"').strip("'")
        if not query:
            query = question
        if query in prior_search_queries:
            query = f"{question} {node_type} angle {len(prior_search_queries) + 1}".strip()
        return {
            "query": query,
            "reasoning": response.get("reasoning"),
            "message": response.get("message"),
            "full_text": response.get("full_text"),
        }

    def _plan_node_attempt(
        self,
        question: str,
        node_type: str,
        child_context: str,
        attempt_history: str,
        prior_search_queries: Optional[list[str]] = None,
        include_scratchpad: bool = False,
    ) -> tuple[dict, dict]:
        prior_search_queries = prior_search_queries or []
        planner_schema_prompt = """You are a JSON repair assistant.
Return ONLY a valid JSON object with this exact schema:
{
  "decision": "ANSWER_DIRECTLY" or "SEARCH_WEB",
  "answer": string or null,
  "search_query": string or null,
  "rationale": "short reason"
}
Do not add any other text."""

        system_prompt = """You are deciding how to answer one research question efficiently.

Choose exactly one:
- ANSWER_DIRECTLY if the provided context is already sufficient to answer.
- SEARCH_WEB if you still need external evidence.

Rules:
1. Output ONLY a valid JSON object.
2. If decision is ANSWER_DIRECTLY, provide the full candidate answer in "answer" and set "search_query" to null.
3. If decision is SEARCH_WEB, provide one targeted query in "search_query" and set "answer" to null.
4. Never reuse a prior search query.
5. Keep "rationale" short.
"""
        search_rules = self._get_search_strategy_rules()
        if search_rules:
            system_prompt += f"\n\nLearned Web Action Rules (from analyzing previous runs):\n{search_rules}\nUse these rules when deciding whether to search, how to write SEARCH_WEB queries, and which result cards are worth scraping.\n"
        user_parts = [
            f"Question: {question}",
            f"Node type: {node_type}",
            f"Relevant Q/A context:\n{child_context or '(none)'}",
            f"Previous attempts:\n{attempt_history or 'No previous attempts.'}",
            "Prior search queries to avoid:\n" + ("\n".join(prior_search_queries) if prior_search_queries else "(none)"),
        ]
        if include_scratchpad:
            user_parts.append(f"Scratchpad fallback context:\n{self.scratchpad or '(empty)'}")
            user_parts.append("Use scratchpad only as fallback context because earlier attempts failed.")

        self.cost_counters["llm_calls"]["node_planning"] += 1
        self.cost_counters["total_llm_calls"] += 1
        response = self.actor.call(
            [{"role": "user", "content": "\n\n".join(user_parts)}],
            system_prompt=system_prompt,
            thinking=True,
        )
        raw_response = response["full_text"] or "{}"
        final_message = response["message"] or "{}"
        direct_plan = self._parse_json_object_strict(final_message)
        repair_used = False
        if direct_plan is not None:
            plan = direct_plan
        else:
            repair_used = True
            plan = self._repair_json_object(raw_response, planner_schema_prompt) or {}

        decision = str(plan.get("decision", "SEARCH_WEB")).upper()
        answer = plan.get("answer")
        search_query = plan.get("search_query")
        rationale = str(plan.get("rationale", "")).strip()
        issues = []
        decision_source = "planner"
        query_source = "planner"

        if decision not in {"ANSWER_DIRECTLY", "SEARCH_WEB"}:
            decision = "SEARCH_WEB"
            decision_source = "fallback_invalid_or_missing_decision"
            issues.append("planner_missing_or_invalid_decision")
        if node_type == "leaf":
            decision = "SEARCH_WEB"
            decision_source = "forced_leaf_search"
            issues.append("leaf_nodes_cannot_answer_directly")
        if isinstance(answer, str):
            answer = answer.strip() or None
        else:
            answer = None
        if isinstance(search_query, str):
            search_query = search_query.strip() or None
        else:
            search_query = None

        if decision == "ANSWER_DIRECTLY" and not answer:
            decision = "SEARCH_WEB"
            decision_source = "fallback_missing_direct_answer"
            issues.append("planner_selected_direct_answer_without_answer")
        if decision == "SEARCH_WEB" and (not search_query or search_query in prior_search_queries):
            generated_query = self._generate_single_search_query(
                question,
                node_type=node_type,
                child_context=child_context,
                attempt_history=attempt_history,
                prior_search_queries=prior_search_queries,
            )
            search_query = generated_query["query"]
            query_source = "generated_fallback"
            if not plan.get("search_query"):
                issues.append("planner_missing_search_query")
            elif plan.get("search_query") in prior_search_queries:
                issues.append("planner_reused_previous_search_query")
        else:
            generated_query = None

        plan_payload = {
            "decision": decision,
            "answer": answer,
            "search_query": search_query,
            "rationale": rationale,
        }
        return plan_payload, {
            "reasoning": response.get("reasoning"),
            "message": response.get("message"),
            "full_text": raw_response,
            "parsed_plan": plan_payload,
            "repair_used": repair_used,
            "issues": issues,
            "decision_source": decision_source,
            "query_source": query_source,
            "generated_query": generated_query,
        }

    def _search_web_once(self, search_query: str, question: str, meta: dict, attempt: Optional[int] = None) -> dict:
        meta["search_queries_used"].append(search_query)
        self.cost_counters["total_search_queries"] += 1

        urls = get_results_from_web_timed(search_query, end_date=self.search_end_date)
        urls_to_scrape = urls[:3]
        scraped_urls = []
        url_attempts = []

        scraped_content = ""
        with ThreadPoolExecutor(max_workers=3) as scrape_pool:
            futures = {scrape_pool.submit(self._scrape_url_with_cache, u["url"]): u["url"] for u in urls_to_scrape}
            for future in as_completed(futures):
                url_str = futures[future]
                try:
                    content, scrape_meta = future.result()
                    scraped_content += content + "\n\n" + "=" * 50 + "\n\n"
                except Exception as exc:
                    content = ""
                    scrape_meta = {
                        "status": "scrape_worker_error",
                        "source": None,
                        "content_chars": 0,
                        "attempts": [],
                        "from_cache": False,
                        "error_detail": str(exc),
                    }
                self._record_scraped_url(meta, url_str)
                scraped_urls.append(url_str)
                url_attempt = {
                    "url": url_str,
                    "status": scrape_meta.get("status", "empty_content"),
                    "source": scrape_meta.get("source"),
                    "content_chars": scrape_meta.get("content_chars", len(content or "")),
                    "from_cache": bool(scrape_meta.get("from_cache", False)),
                    "error_detail": scrape_meta.get("error_detail"),
                    "attempts": scrape_meta.get("attempts", []),
                }
                url_attempts.append(url_attempt)
                self.cost_counters["total_urls_scraped"] += 1

        scrape_summary = self._format_scrape_summary(url_attempts)

        if not scraped_content.strip():
            findings = (
                f"Web search for '{search_query}' returned no useful content.\n"
                f"{scrape_summary}"
            )
            self._append_search_event(
                meta=meta,
                node_question=question,
                query=search_query,
                urls_scraped=scraped_urls,
                observation=findings,
                had_useful_content=False,
                had_relevant_content=False,
                attempt=attempt,
                url_attempts=url_attempts,
                scrape_summary=scrape_summary,
                candidate_results=urls,
            )
            return {
                "query": search_query,
                "urls_scraped": scraped_urls,
                "url_attempts": url_attempts,
                "scrape_summary": scrape_summary,
                "findings": findings,
                "error": None,
                "had_useful_content": False,
                "had_relevant_content": False,
            }

        max_chars = 30000
        if len(scraped_content) > max_chars:
            scraped_content = scraped_content[:max_chars] + "\n\n...[CONTENT TRUNCATED FOR LENGTH]..."

        extracted = self._extract_answer_from_web_content(search_query, scraped_content, question)
        had_relevant_content = self._has_relevant_web_findings(extracted)
        # Collect side findings for reflection
        side = self._extract_side_findings(extracted)
        if side:
            meta.setdefault("side_findings", []).extend(side)
        findings = f"Web search results for '{search_query}':\n{extracted}"
        if any(attempt_info.get("status") != "success" for attempt_info in url_attempts):
            findings += f"\n\n{scrape_summary}"
        self._append_search_event(
            meta=meta,
            node_question=question,
            query=search_query,
            urls_scraped=scraped_urls,
            observation=findings,
            had_useful_content=True,
            had_relevant_content=had_relevant_content,
            attempt=attempt,
            url_attempts=url_attempts,
            scrape_summary=scrape_summary,
            candidate_results=urls,
        )
        return {
            "query": search_query,
            "urls_scraped": scraped_urls,
            "url_attempts": url_attempts,
            "scrape_summary": scrape_summary,
            "findings": findings,
            "error": None,
            "had_useful_content": True,
            "had_relevant_content": had_relevant_content,
        }

    def _synthesize_node_answer(
        self,
        question: str,
        node_type: str,
        child_context: str,
        attempt_history: str,
        web_findings: str = "",
        include_scratchpad: bool = False,
        allowed_urls: list[str] = None,
    ) -> dict:
        system_prompt = """You are a research assistant answering one question.

Rules:
1. Answer the exact question asked.
2. Use the provided Q/A context and web findings as evidence.
3. If prior attempts failed, correct the gaps called out by the judge.
4. Be complete.
5. Do not mention that you are using prior Q/A context or scratchpad.
"""
        prompt_parts = [f"Question: {question}", f"Node type: {node_type}"]
        if child_context:
            prompt_parts.append(f"Relevant Q/A context:\n{child_context}")
        if web_findings:
            prompt_parts.append(f"Web findings:\n{web_findings}")
        if attempt_history:
            prompt_parts.append(f"Previous attempts and judge feedback:\n{attempt_history}")
        if include_scratchpad:
            prompt_parts.append(f"Scratchpad fallback context:\n{self.scratchpad or '(empty)'}")
        if self.citation_mode == "adhoc" and allowed_urls:
            sys_addon, usr_addon = self._build_adhoc_citation_addon(allowed_urls)
            system_prompt += sys_addon
            prompt_parts.append(usr_addon)

        self.cost_counters["llm_calls"]["answer_synthesis"] += 1
        self.cost_counters["total_llm_calls"] += 1
        response = self.actor.call(
            [{"role": "user", "content": "\n\n".join(prompt_parts)}],
            system_prompt=system_prompt,
            thinking=True,
            timeout=90,
            max_retries=2,
        )
        return {
            "answer": response["message"] or response["full_text"] or "",
            "reasoning": response.get("reasoning"),
            "message": response.get("message"),
            "full_text": response.get("full_text"),
        }

    def _solve_node_levelwise(self, question: str, node_type="leaf", level=None):
        meta = self._ensure_question_metadata(question, level=level, node_type=node_type)
        meta["scratchpad_snapshot"] = self.scratchpad

        child_context, answered_children, unresolved_children = self._build_child_qa_context(question)
        child_context_for_planning, _, _ = self._build_child_qa_context(question, strip_citations=True)
        effective_node_type = node_type if self.question_reverse_tree.get(question) else "leaf"
        child_context_used = bool(child_context) and effective_node_type in {"parent", "root"}
        meta["used_child_context"] = child_context_used

        last_critique = None

        for attempt in range(1, self.max_attempts + 1):
            attempt_history = self._serialize_attempt_history(meta["attempt_trace"])
            meta["attempt_count"] = attempt
            use_scratchpad_fallback = (
                node_type in {"parent", "root"}
                and attempt == self.max_attempts
                and bool(self.scratchpad)
                and bool(meta["attempt_trace"])
            )
            if use_scratchpad_fallback:
                meta["used_scratchpad_fallback"] = True

            plan_raw = None
            plan_log = None
            search_log = None
            web_findings = ""
            decision = "SEARCH_WEB"
            rationale = ""
            search_query = None
            candidate_answer = None
            search_query_log = None
            answer_log = None

            if effective_node_type == "leaf":
                rationale = "Leaf nodes must gather external evidence before answering."
                decision = "SEARCH_WEB"
                search_query_log = self._generate_single_search_query(
                    question,
                    node_type=effective_node_type,
                    attempt_history=attempt_history if meta["attempt_trace"] else "",
                    prior_search_queries=meta["search_queries_used"],
                )
                search_query = search_query_log["query"]
            else:
                plan, plan_log = self._plan_node_attempt(
                    question,
                    node_type=effective_node_type,
                    child_context=child_context_for_planning,
                    attempt_history=attempt_history,
                    prior_search_queries=meta["search_queries_used"],
                    include_scratchpad=use_scratchpad_fallback,
                )
                plan_raw = plan_log["full_text"]
                decision = plan["decision"]
                rationale = plan["rationale"]
                candidate_answer = plan["answer"]
                search_query = plan["search_query"]
                search_query_log = plan_log.get("generated_query")

            if search_query:
                decision = "SEARCH_WEB"
                try:
                    search_log = self._search_web_once(search_query, question, meta, attempt=attempt)
                    web_findings = search_log["findings"]
                except Exception as exc:
                    search_log = {
                        "query": search_query,
                        "urls_scraped": [],
                        "findings": f"Web search failed for '{search_query}': {exc}",
                        "error": str(exc),
                        "had_useful_content": False,
                        "had_relevant_content": False,
                    }
                    self._append_search_event(
                        meta=meta,
                        node_question=question,
                        query=search_query,
                        urls_scraped=[],
                        observation=search_log["findings"],
                        search_error=str(exc),
                        had_useful_content=False,
                        had_relevant_content=False,
                        attempt=attempt,
                    )
                    web_findings = f"Web search failed for '{search_query}': {exc}"
                _adhoc_urls = (
                    self._get_allowed_citation_urls(question, search_log=search_log, meta=meta)
                    if self.citation_mode == "adhoc" and (effective_node_type == "leaf" or self.cite_all_levels)
                    else None
                )
                answer_log = self._synthesize_node_answer(
                    question,
                    node_type=effective_node_type,
                    child_context=child_context,
                    attempt_history=attempt_history,
                    web_findings=web_findings,
                    include_scratchpad=use_scratchpad_fallback,
                    allowed_urls=_adhoc_urls,
                )
                candidate_answer = answer_log["answer"]
            elif not candidate_answer:
                _adhoc_urls = (
                    self._get_allowed_citation_urls(question, search_log=search_log, meta=meta)
                    if self.citation_mode == "adhoc" and (effective_node_type == "leaf" or self.cite_all_levels)
                    else None
                )
                answer_log = self._synthesize_node_answer(
                    question,
                    node_type=effective_node_type,
                    child_context=child_context,
                    attempt_history=attempt_history,
                    include_scratchpad=use_scratchpad_fallback,
                    allowed_urls=_adhoc_urls,
                )
                candidate_answer = answer_log["answer"]

            critique, judge_log = self.critique_answer(candidate_answer, question, include_trace=True)
            last_critique = critique

            if effective_node_type == "leaf":
                plan_section = {
                    "decision": "SEARCH_WEB",
                    "rationale": rationale,
                    "decision_source": "forced_leaf_search",
                    "issues": ["leaf_nodes_must_search_before_answering"],
                    "reasoning": None,
                    "final_output": None,
                    "raw_output": None,
                    "parsed_output": None,
                    "repair_used": False,
                }
            else:
                plan_section = {
                    "decision": decision,
                    "rationale": rationale,
                    "decision_source": plan_log.get("decision_source") if plan_log else "planner",
                    "issues": plan_log.get("issues", []) if plan_log else [],
                    "reasoning": plan_log.get("reasoning") if plan_log else None,
                    "final_output": plan_log.get("message") if plan_log else None,
                    "raw_output": plan_log.get("full_text") if plan_log else plan_raw,
                    "parsed_output": plan_log.get("parsed_plan") if plan_log else None,
                    "repair_used": plan_log.get("repair_used", False) if plan_log else False,
                }

            search_query_section = None
            if search_query:
                search_query_section = {
                    "query": search_query,
                    "source": (
                        plan_log.get("query_source")
                        if plan_log and effective_node_type != "leaf"
                        else "generated_for_leaf"
                    ),
                    "reasoning": (
                        search_query_log.get("reasoning")
                        if search_query_log
                        else (plan_log.get("reasoning") if plan_log and plan_log.get("query_source") == "planner" else None)
                    ),
                    "final_output": (
                        search_query_log.get("message")
                        if search_query_log
                        else search_query
                    ),
                    "raw_output": (
                        search_query_log.get("full_text")
                        if search_query_log
                        else None
                    ),
                }

            answer_source_for_attempt = "planner_direct_answer" if (plan_log and candidate_answer == plan_log.get("parsed_plan", {}).get("answer") and not answer_log) else (
                "synthesis_after_web_search" if search_query else "synthesis_from_context"
            )
            answer_section = {
                "source": answer_source_for_attempt,
                "text": candidate_answer,
                "reasoning": answer_log.get("reasoning") if answer_log else None,
                "final_output": answer_log.get("message") if answer_log else candidate_answer,
                "raw_output": answer_log.get("full_text") if answer_log else None,
            }

            judge_section = {
                "result": critique,
                "reasoning": judge_log.get("reasoning"),
                "final_output": judge_log.get("message"),
                "raw_output": judge_log.get("full_text"),
            }

            accepted = critique["is_correct"] and critique["is_sufficient"]
            attempt_record = {
                "attempt": attempt,
                "context": {
                    "node_type": effective_node_type,
                    "used_child_context": child_context_used,
                    "used_scratchpad_fallback": use_scratchpad_fallback,
                    "answered_children": answered_children,
                    "unresolved_children": unresolved_children,
                },
                "plan": plan_section,
                "search_query": search_query_section,
                "web_search": {
                    "executed": bool(search_query),
                    "query": search_query,
                    "urls_scraped": search_log.get("urls_scraped", []) if search_log else [],
                    "findings": web_findings,
                    "error": search_log.get("error") if search_log else None,
                },
                "answer": answer_section,
                "judge": judge_section,
                "outcome": {
                    "accepted": accepted,
                    "retry_required": (not accepted and attempt < self.max_attempts),
                    "retry_reason": critique.get("explanation") if not accepted else None,
                },
            }
            meta["attempt_trace"].append(attempt_record)
            meta["judge_history"].append(critique)
            meta["critique_results"].append(critique)
            meta["num_search_retries"] = max(0, len(meta["search_queries_used"]) - 1)

            if accepted:
                meta["answer"] = candidate_answer
                meta["final_critique"] = critique
                meta["used_scratchpad_fallback"] = use_scratchpad_fallback
                meta["successful_attempt"] = attempt

                successful_attempt_used_web = bool(search_query)
                if use_scratchpad_fallback and successful_attempt_used_web:
                    answer_source = "scratchpad_fallback_plus_web"
                elif use_scratchpad_fallback:
                    answer_source = "scratchpad_fallback"
                elif child_context_used and successful_attempt_used_web:
                    answer_source = "child_context_plus_web"
                elif child_context_used:
                    answer_source = "child_context"
                elif successful_attempt_used_web:
                    answer_source = "web_search"
                else:
                    answer_source = "direct_answer"

                meta["answer_source"] = answer_source
                meta["answered_from_scratchpad"] = answer_source.startswith("scratchpad_fallback")
                meta["answered_from_child_context"] = answer_source in {"child_context", "child_context_plus_web"}
                if effective_node_type == "leaf" or self.cite_all_levels:
                    allowed = self._get_allowed_citation_urls(question, search_log=search_log, meta=meta)
                    if self.citation_mode == "posthoc":
                        candidate_answer = self._add_citations_posthoc(candidate_answer, allowed, question, source_material=self._gather_source_material(meta))
                    else:
                        candidate_answer = self._filter_citations_adhoc(candidate_answer, allowed)
                meta["answer"] = candidate_answer
                meta["direct_citations"] = (
                    self._parse_citations(candidate_answer)
                    if self.citation_mode == "posthoc"
                    else self._parse_citations_adhoc(candidate_answer)
                )
                self._set_direct_attribution(
                    meta,
                    memory=use_scratchpad_fallback,
                    child_qa=child_context_used,
                )
                return candidate_answer, critique

        meta["final_critique"] = last_critique
        meta["answer_source"] = None
        return None

    def _solve_node_simple_retry(self, question: str, node_type="leaf", level=None):
        meta = self._ensure_question_metadata(question, level=level, node_type=node_type)
        meta["scratchpad_snapshot"] = self.scratchpad

        child_context, answered_children, unresolved_children = self._build_child_qa_context(question)
        child_context_for_planning, _, _ = self._build_child_qa_context(question, strip_citations=True)
        effective_node_type = node_type if self.question_reverse_tree.get(question) else "leaf"
        child_context_used = bool(child_context) and effective_node_type in {"parent", "root"}
        meta["used_child_context"] = child_context_used

        last_critique = None

        for attempt in range(1, self.max_attempts + 1):
            attempt_history = self._serialize_attempt_history(meta["attempt_trace"])
            meta["attempt_count"] = attempt
            use_scratchpad_fallback = (
                node_type in {"parent", "root"}
                and attempt == self.max_attempts
                and bool(self.scratchpad)
                and bool(meta["attempt_trace"])
            )
            if use_scratchpad_fallback:
                meta["used_scratchpad_fallback"] = True

            rationale = (
                "Simple retry mode performs one targeted web search, scrapes up to three URLs, "
                "then synthesizes and judges the answer."
            )
            print(f"\n[SIMPLE] Question: {question}")
            print(f"[SIMPLE] Attempt {attempt}/{self.max_attempts}")
            search_query_log = self._generate_single_search_query(
                question,
                node_type=effective_node_type,
                child_context=child_context_for_planning if child_context_used else "",
                attempt_history=attempt_history if meta["attempt_trace"] else "",
                prior_search_queries=meta["search_queries_used"],
            )
            search_query = search_query_log["query"]
            print(f"[SIMPLE] Search query: {search_query}")

            try:
                search_log = self._search_web_once(search_query, question, meta, attempt=attempt)
                web_findings = search_log["findings"]
                print(
                    f"[SIMPLE] Scraped URLs: {len(search_log.get('urls_scraped', []))} | "
                    f"relevant={search_log.get('had_relevant_content', False)}"
                )
                if search_log.get("scrape_summary"):
                    print(f"[SIMPLE] {search_log['scrape_summary']}")
            except Exception as exc:
                search_log = {
                    "query": search_query,
                    "urls_scraped": [],
                    "findings": f"Web search failed for '{search_query}': {exc}",
                    "error": str(exc),
                    "had_useful_content": False,
                    "had_relevant_content": False,
                }
                self._append_search_event(
                    meta=meta,
                    node_question=question,
                    query=search_query,
                    urls_scraped=[],
                    observation=search_log["findings"],
                    search_error=str(exc),
                    had_useful_content=False,
                    had_relevant_content=False,
                    attempt=attempt,
                )
                web_findings = search_log["findings"]
                print(f"[SIMPLE] Search error: {exc}")

            _adhoc_urls = (
                self._get_allowed_citation_urls(question, search_log=search_log, meta=meta)
                if self.citation_mode == "adhoc" and (effective_node_type == "leaf" or self.cite_all_levels)
                else None
            )
            answer_log = self._synthesize_node_answer(
                question,
                node_type=effective_node_type,
                child_context=child_context if child_context_used else "",
                attempt_history=attempt_history,
                web_findings=web_findings,
                include_scratchpad=use_scratchpad_fallback,
                allowed_urls=_adhoc_urls,
            )
            candidate_answer = answer_log["answer"]
            answer_preview = (candidate_answer or "").replace("\n", " ").strip()
            if len(answer_preview) > 300:
                answer_preview = answer_preview[:300] + "..."
            print(f"[SIMPLE] Answer preview: {answer_preview}")

            critique, judge_log = self.critique_answer(candidate_answer, question, include_trace=True)
            last_critique = critique
            print(
                f"[SIMPLE] Judge: correct={critique['is_correct']} "
                f"sufficient={critique['is_sufficient']}"
            )
            if critique.get("explanation"):
                print(f"[SIMPLE] Judge explanation: {critique['explanation']}")

            accepted = critique["is_correct"] and critique["is_sufficient"]
            attempt_record = {
                "attempt": attempt,
                "context": {
                    "node_type": effective_node_type,
                    "used_child_context": child_context_used,
                    "used_scratchpad_fallback": use_scratchpad_fallback,
                    "answered_children": answered_children,
                    "unresolved_children": unresolved_children,
                },
                "plan": {
                    "decision": "SEARCH_WEB",
                    "rationale": rationale,
                    "decision_source": "simple_retry_fixed_policy",
                    "issues": [],
                    "reasoning": None,
                    "final_output": None,
                    "raw_output": None,
                    "parsed_output": None,
                    "repair_used": False,
                },
                "search_query": {
                    "query": search_query,
                    "source": "generated_fixed_policy",
                    "reasoning": search_query_log.get("reasoning"),
                    "final_output": search_query_log.get("message"),
                    "raw_output": search_query_log.get("full_text"),
                },
                "web_search": {
                    "executed": True,
                    "query": search_query,
                    "urls_scraped": search_log.get("urls_scraped", []),
                    "findings": web_findings,
                    "error": search_log.get("error"),
                },
                "answer": {
                    "source": "synthesis_after_web_search",
                    "text": candidate_answer,
                    "reasoning": answer_log.get("reasoning"),
                    "final_output": answer_log.get("message"),
                    "raw_output": answer_log.get("full_text"),
                },
                "judge": {
                    "result": critique,
                    "reasoning": judge_log.get("reasoning"),
                    "final_output": judge_log.get("message"),
                    "raw_output": judge_log.get("full_text"),
                },
                "outcome": {
                    "accepted": accepted,
                    "retry_required": (not accepted and attempt < self.max_attempts),
                    "retry_reason": critique.get("explanation") if not accepted else None,
                },
            }
            meta["attempt_trace"].append(attempt_record)
            meta["judge_history"].append(critique)
            meta["critique_results"].append(critique)
            meta["num_search_retries"] = max(0, len(meta["search_queries_used"]) - 1)

            if accepted:
                meta["answer"] = candidate_answer
                meta["final_critique"] = critique
                meta["used_scratchpad_fallback"] = use_scratchpad_fallback
                meta["successful_attempt"] = attempt

                if use_scratchpad_fallback and child_context_used:
                    answer_source = "scratchpad_fallback_plus_child_context_plus_web"
                elif use_scratchpad_fallback:
                    answer_source = "scratchpad_fallback_plus_web"
                elif child_context_used:
                    answer_source = "child_context_plus_web"
                else:
                    answer_source = "web_search"

                meta["answer_source"] = answer_source
                meta["answered_from_scratchpad"] = answer_source.startswith("scratchpad_fallback")
                meta["answered_from_child_context"] = "child_context" in answer_source
                if effective_node_type == "leaf" or self.cite_all_levels:
                    allowed = self._get_allowed_citation_urls(question, search_log=search_log, meta=meta)
                    if self.citation_mode == "posthoc":
                        candidate_answer = self._add_citations_posthoc(candidate_answer, allowed, question, source_material=self._gather_source_material(meta))
                    else:
                        candidate_answer = self._filter_citations_adhoc(candidate_answer, allowed)
                meta["answer"] = candidate_answer
                meta["direct_citations"] = (
                    self._parse_citations(candidate_answer)
                    if self.citation_mode == "posthoc"
                    else self._parse_citations_adhoc(candidate_answer)
                )
                self._set_direct_attribution(
                    meta,
                    memory=use_scratchpad_fallback,
                    child_qa=child_context_used,
                )
                print(f"[SIMPLE] Accepted on attempt {attempt}.")
                return candidate_answer, critique

            print(f"[SIMPLE] Retry required after attempt {attempt}.")

        meta["final_critique"] = last_critique
        meta["answer_source"] = None
        print(f"[SIMPLE] Failed to answer after {self.max_attempts} attempts: {question}")
        return None

    def critique_answer(self, answer, question, include_trace: bool = False):
        system_prompt = """
        You are a rigorous evaluator.

        Your task is to assess whether a student's answer to a given question:

        1. Is factually and logically correct.
        2. Is sufficient to fully answer the question.

        Definitions:

        - Correct:
            The answer contains no factual errors, logical inconsistencies, or incorrect reasoning.

        - Sufficient:
            The answer addresses all components of the question.
            It provides enough detail, justification, and coverage to be considered complete.
            Partial answers are NOT sufficient.
            Superficial answers are NOT sufficient.

        Evaluation Procedure (think step-by-step internally, but DO NOT output the reasoning steps):

        1. Identify what the question is asking (all sub-parts).
        2. Extract the claims made in the student's answer.
        3. Check factual and logical correctness.
        4. Check completeness and depth.
        5. Decide independently:
            - is_correct
            - is_sufficient

        You have your own scratchpad which contains the list if all the information you have gathered so far.

        Important Rules:
        - An answer can be correct but not sufficient.
        - An answer cannot be sufficient if it is incorrect.
        - Do not be lenient.
        - Do not assume missing information.
        - Base your judgment only on the provided answer.

        Return ONLY the following JSON format:

        {
            "is_correct": true or false,
            "is_sufficient": true or false,
            "explanation": "Concise explanation (2-5 sentences) justifying your decision."
        }

        Do NOT include any additional text outside the JSON.
        """
        user_prompt = f"""
        {f'Scratchpad: {self.scratchpad_critique}' if self.use_critique_scratchpad and self.scratchpad_critique else ''}
        Question: {question}
        Learnings: {answer}
        """
        self.cost_counters["llm_calls"]["critique"] += 1
        self.cost_counters["total_llm_calls"] += 1
        response = self.critique.call(
            [{"role": "user", "content": user_prompt}],
            system_prompt=system_prompt,
            thinking=True,
            timeout=45,
            max_retries=2,
        )
        response_text = response["message"] or response["full_text"] or ""
        critique = self.parse_evaluation_json(response_text)
        if include_trace:
            return critique, {
                "reasoning": response.get("reasoning"),
                "message": response.get("message"),
                "full_text": response.get("full_text"),
                "parsed_critique": critique,
            }
        return critique

    def _parse_agent_action(self, response):
        """Parse the agent's structured response into thought, action, and action_input."""
        thought_match = re.search(r'THOUGHT:\s*(.*?)(?=\nACTION:)', response, re.DOTALL)
        action_match = re.search(r'ACTION:\s*(\w+)', response)
        action_input_match = re.search(r'ACTION_INPUT:\s*(.*?)(?=\n[A-Z_]+:|\Z)', response, re.DOTALL)

        thought = thought_match.group(1).strip() if thought_match else ""
        action = action_match.group(1).strip() if action_match else "GENERATE_ANSWER"
        action_input = action_input_match.group(1).strip() if action_input_match else ""
        action_input = self._sanitize_agent_action_input(action, action_input)

        return thought, action, action_input

    def get_answer(self, question: str, original_question: str = None, max_steps: int = 20) -> Optional[tuple]:
        """
        ReAct agent loop to answer a question autonomously.
        The agent thinks and picks from tools:
          - SEARCH_MEMORY: check the scratchpad for relevant knowledge
          - SEARCH_WEB: retrieve ranked web result cards for a query
          - SCRAPE_RESULTS: scrape selected result cards from the latest web search
          - GENERATE_ANSWER: produce a final answer from accumulated context
        """
        q_key = original_question or question

        meta = self._ensure_question_metadata(q_key)
        child_context, answered_children, unresolved_children = self._build_child_qa_context(question)
        child_context_for_planning, _, _ = self._build_child_qa_context(question, strip_citations=True)
        effective_node_type = meta.get("node_type") or ("parent" if self.question_reverse_tree.get(question) else "leaf")
        child_context_used = bool(child_context) and effective_node_type in {"parent", "root"}
        meta["used_child_context"] = child_context_used

        # Agent context: accumulates observations across steps
        agent_history = []
        pending_search_context = None
        active_memory_context = None
        saw_useful_memory_hit = False

        system_prompt = """You are a solver of a research pipeline where the main question is broken down into a tree of sub-questions and then solved bottom-up. You are the solver of this pipeline
        For this task is a sales research task where the goal is to produce useful value propositions for a product of seller to pitch to a consumer company. The deal has not happened yet.
        You will be given a question from the tree to solve it. Your task is to answer this question as thoroughly as possible using the tools available to you. The question can be complex
        and most probably will not be solved in a single search query so do not try to solve it in a single step. Instead, break it down into smaller sub-questions and solve them one by one.
        For example how can this product be helpful in this industry can be broken down into what are the features of this product then if you know the features it may help you for doing better search.

        You are given a question to answer.

You have 3 tools available:

1. SEARCH_WEB — Search the web for result cards only. Use a specific, targeted search query.
   ACTION_INPUT: A concise search query (like you would type into Google).

2. SCRAPE_RESULTS — Scrape promising results from the MOST RECENT SEARCH_WEB observation.
   ACTION_INPUT: Up to 3 result numbers from the latest SEARCH_WEB result cards, e.g. 1,3

3. GENERATE_ANSWER — Generate your final answer based on everything you've gathered.
   Use this when you have enough information to fully answer the question.
   ACTION_INPUT: not needed.

Rules:
- If answers to previously solved questions are provided, treat them as trusted information that you already know explicitly.
- Use those known question/answer pairs before SEARCH_WEB.
- If those known question/answer pairs already give enough information, go directly to GENERATE_ANSWER.
- Many questions are too broad to answer with a single search query or a single webpage. When that happens, decompose the question into 2-4 smaller evidence targets in your THOUGHT and resolve them one at a time across multiple steps.
- For broad questions, each SEARCH_WEB query should target only ONE smaller evidence target, not the whole question at once.
- After you resolve one smaller evidence target, move to the next missing one. Then GENERATE_ANSWER only after you have enough partial findings to synthesize a complete answer.
- SEARCH_WEB only gives you result cards. Inspect them before deciding what to scrape.
- Use SCRAPE_RESULTS only when one or more result cards look promising for the question.
- If the latest SEARCH_WEB result cards look poor or off-topic, do NOT scrape them. Instead, try a DIFFERENT SEARCH_WEB query.
- Do NOT repeat the same search query.
- Scrape at most 3 results from a given SEARCH_WEB step.
- Do NOT expect one search result set or one scrape step to answer a multi-part question completely.
- Never invent search results, URLs, snippets, scraped content, observations, or future tool outputs.
- Never simulate a future ACTION, SCRAPE_RESULTS choice, or OBSERVATION inside your response. The environment will execute the action and provide the observation.
- Think step by step about what information you need and what you already have.
- When you have sufficient information, use GENERATE_ANSWER.

Respond in this EXACT format:
THOUGHT: [your reasoning about what to do next]
ACTION: [SEARCH_WEB or SCRAPE_RESULTS or GENERATE_ANSWER]
ACTION_INPUT: [input for the action]"""
        search_rules = self._get_search_strategy_rules()
        if search_rules:
            system_prompt += (
                "\n\nLearned Web Action Rules (from analyzing previous runs):\n"
                f"{search_rules}\n"
                "Follow these rules when deciding whether to search, when writing SEARCH_WEB queries, and when choosing SCRAPE_RESULTS."
            )
        if (self.domain_knowledge or "").strip():
            system_prompt += (
                "\n\nDomain knowledge (entity-specific facts from past research — use these as context):\n"
                f"{self.domain_knowledge}\n"
            )

        for step in range(max_steps):
            # Build the agent prompt with history
            history_str = ""
            for h in agent_history:
                # Truncate past observations aggressively for the planning loop
                # so the agent doesn't get overwhelmed by massive scraped text from past steps
                obs_text = h['observation']
                if len(obs_text) > 5000:
                    obs_text = obs_text[:5000] + "\n...[OBSERVATION TRUNCATED FOR PLANNING. Full text saved for final answer.]"
                    
                history_str += f"\n\nStep {h['step']}:\nTHOUGHT: {h['thought']}\nACTION: {h['action']}\nACTION_INPUT: {h['action_input']}\nOBSERVATION: {obs_text}"

            child_context_block = ""
            if child_context_used:
                child_context_block = (
                    "You already know the answers to these previously solved questions:\n"
                    f"{child_context_for_planning}\n\n"
                    f"Child coverage: answered children={answered_children}, unresolved children={unresolved_children}.\n"
                    "Treat these question/answer pairs as trusted known information relevant to the current question. "
                )
            else:
                child_context_block = "Previously solved question/answer pairs already known: (none)"

            # [FAST] Inject all previously solved QAs from prior waves so the agent
            # has cross-question context without a SEARCH_MEMORY round-trip.
            prior_wave_block = self._build_prior_wave_qa_block(question)

            user_prompt = f"""Question to answer: {question}

{child_context_block}

{prior_wave_block}

{f'Previous steps:{history_str}' if history_str else 'This is your first step.'}

What do you want to do next?"""

            # Get agent's decision
            self.cost_counters["llm_calls"]["agent_reasoning"] = self.cost_counters["llm_calls"].get("agent_reasoning", 0) + 1
            self.cost_counters["total_llm_calls"] += 1
            plan_response = self.actor.call(
                [{"role": "user", "content": user_prompt}],
                system_prompt=system_prompt,
                thinking=False,
                timeout=45,
                max_retries=2,
            )
            plan_response_text = plan_response.get("message") or plan_response.get("full_text") or ""
            thought, action, action_input = self._parse_agent_action(plan_response_text)

            observation = ""
            step_reasoning = plan_response.get("reasoning")
            step_model_output = plan_response_text

            # ── Execute the chosen action ──
            if action == "SEARCH_MEMORY":
                # [FAST] SEARCH_MEMORY is disabled — prior wave QAs are injected
                # directly into the user prompt. If the agent still picks it,
                # nudge it toward SEARCH_WEB without spending an LLM call.
                observation = (
                    "SEARCH_MEMORY is not available in this run. Previously solved questions "
                    "and their answers are already provided in your prompt under "
                    "'Previously solved question/answer pairs'. Use those directly, "
                    "or use SEARCH_WEB for new evidence."
                )
                meta["num_memory_searches"] = meta.get("num_memory_searches", 0) + 1
                active_memory_context = None

            elif action == "SEARCH_WEB":
                search_query = action_input
                meta["search_queries_used"].append(search_query)
                self.cost_counters["total_search_queries"] += 1
                search_error = None
                memory_assisted = bool(active_memory_context)
                memory_assist_query = None
                if memory_assisted:
                    memory_assist_query = active_memory_context.get("query")
                    if not active_memory_context.get("counted_for_websearch"):
                        meta["num_memory_to_web_attribution"] = meta.get("num_memory_to_web_attribution", 0) + 1
                        meta.setdefault("memory_to_web_attribution_queries", []).append(search_query)
                        meta["num_memory_helped_websearch"] = meta.get("num_memory_helped_websearch", 0) + 1
                        meta.setdefault("memory_helped_websearch_queries", []).append(search_query)
                        active_memory_context["counted_for_websearch"] = True

                try:
                    urls = get_results_from_web_timed(
                        search_query,
                        end_date=self.search_end_date,
                        max_results=10,
                    )
                    ranked_results = self._rank_search_results(search_query, question, urls)[:10]
                    pending_search_context = {
                        "query": search_query,
                        "results": ranked_results,
                    }
                    observation = self._format_search_candidates_observation(search_query, ranked_results)
                except Exception as e:
                    pending_search_context = None
                    search_error = str(e)
                    observation = f"Web search failed: {str(e)}"

                self._append_search_event(
                    meta=meta,
                    node_question=q_key,
                    query=search_query,
                    urls_scraped=[],
                    observation=observation,
                    search_error=search_error,
                    had_useful_content=False,
                    had_relevant_content=False,
                    step=step + 1,
                    url_attempts=[],
                    scrape_summary=None,
                    candidate_results=pending_search_context.get("results", []) if pending_search_context else [],
                    selected_result_indices=[],
                    event_type="search_results",
                    memory_assisted=memory_assisted,
                    memory_assist_query=memory_assist_query,
                )

            elif action == "SCRAPE_RESULTS":
                if not pending_search_context:
                    observation = "There are no pending SEARCH_WEB result cards to scrape. Use SEARCH_WEB first."
                else:
                    selected_indices = self._parse_scrape_selection(
                        action_input,
                        len(pending_search_context.get("results") or []),
                    )
                    if not selected_indices:
                        observation = (
                            "No valid result numbers were selected from the latest SEARCH_WEB result cards. "
                            "Use SCRAPE_RESULTS with 1-3 result numbers like '1,3', or run SEARCH_WEB with a better query."
                        )
                    else:
                        search_query = pending_search_context["query"]
                        selected_results = [
                            pending_search_context["results"][idx - 1]
                            for idx in selected_indices
                        ]
                        scraped_urls = []
                        url_attempts = []
                        search_error = None
                        had_useful_content = False
                        had_relevant_content = False

                        try:
                            scraped_content = ""
                            with ThreadPoolExecutor(max_workers=min(3, len(selected_results))) as scrape_pool:
                                futures = {
                                    scrape_pool.submit(self._scrape_url_with_cache, result["url"]): result["url"]
                                    for result in selected_results
                                }
                                for future in as_completed(futures, timeout=30):
                                    url_str = futures[future]
                                    try:
                                        content, scrape_meta = future.result(timeout=30)
                                        scraped_content += content + "\n\n" + "=" * 50 + "\n\n"
                                    except Exception as exc:
                                        content = ""
                                        scrape_meta = {
                                            "status": "scrape_worker_error",
                                            "source": None,
                                            "content_chars": 0,
                                            "attempts": [],
                                            "from_cache": False,
                                            "error_detail": str(exc),
                                        }
                                    self._record_scraped_url(meta, url_str)
                                    scraped_urls.append(url_str)
                                    url_attempts.append({
                                        "url": url_str,
                                        "status": scrape_meta.get("status", "empty_content"),
                                        "source": scrape_meta.get("source"),
                                        "content_chars": scrape_meta.get("content_chars", len(content or "")),
                                        "from_cache": bool(scrape_meta.get("from_cache", False)),
                                        "error_detail": scrape_meta.get("error_detail"),
                                        "attempts": scrape_meta.get("attempts", []),
                                    })
                                    self.cost_counters["total_urls_scraped"] += 1

                            scrape_summary = self._format_scrape_summary(url_attempts)

                            if scraped_content.strip():
                                max_chars = 30000
                                if len(scraped_content) > max_chars:
                                    print(f"Truncating scraped content from {len(scraped_content)} to {max_chars} chars")
                                    scraped_content = scraped_content[:max_chars] + "\n\n...[CONTENT TRUNCATED FOR LENGTH]..."

                                extracted = self._extract_answer_from_web_content(search_query, scraped_content, question)
                                had_relevant_content = self._has_relevant_web_findings(extracted)
                                # Collect side findings for reflection
                                _side = self._extract_side_findings(extracted)
                                if _side:
                                    meta.setdefault("side_findings", []).extend(_side)
                                observation = (
                                    f"Scraped results {selected_indices} for '{search_query}':\n{extracted}"
                                )
                                if any(attempt_info.get("status") != "success" for attempt_info in url_attempts):
                                    observation += f"\n\n{scrape_summary}"
                                had_useful_content = True
                            else:
                                observation = (
                                    f"Scraping results {selected_indices} for '{search_query}' returned no useful content.\n"
                                    f"{scrape_summary}"
                                )
                        except Exception as e:
                            search_error = str(e)
                            scrape_summary = None
                            observation = f"Scraping selected results failed: {str(e)}"

                        self._update_latest_search_event(
                            meta=meta,
                            query=search_query,
                            urls_scraped=scraped_urls,
                            observation=observation,
                            search_error=search_error,
                            had_useful_content=had_useful_content,
                            had_relevant_content=had_relevant_content,
                            url_attempts=url_attempts,
                            scrape_summary=scrape_summary,
                            selected_result_indices=selected_indices,
                        )
                        pending_search_context = None


            elif action == "GENERATE_ANSWER":
                # Generate final answer from all gathered context
                # Cap total length to stay safely under 34k token context limit
                max_total_obs_chars = 40000

                obs_parts = []
                current_chars = 0
                for h in reversed(agent_history): # Prioritize recent observations
                    part = f"[Step {h['step']}] {h['action']}: {h['observation']}"
                    if current_chars + len(part) > max_total_obs_chars:
                        chars_left = max(0, max_total_obs_chars - current_chars)
                        if chars_left > 100:
                            obs_parts.append(part[:chars_left] + "\n...[TRUNCATED TO FIT CONTEXT LIMIT]")
                        break
                    obs_parts.append(part)
                    current_chars += len(part)

                obs_parts.reverse() # Put back in chronological order
                all_observations = "\n\n".join(obs_parts)
                child_context_for_answer = ""
                if child_context_used:
                    child_context_for_answer = (
                        "You already know the answers to these previously solved questions:\n"
                        f"{child_context}\n\n"
                    )

                answer_system_prompt = """You are a knowledgeable assistant. Provide a comprehensive answer based on the research provided."""
                _react_adhoc_urls = None
                if self.citation_mode == "adhoc" and (effective_node_type == "leaf" or self.cite_all_levels):
                    _react_adhoc_urls = self._get_allowed_citation_urls(question, meta=meta)
                    sys_addon, usr_addon = self._build_adhoc_citation_addon(_react_adhoc_urls)
                    answer_system_prompt += sys_addon

                answer_prompt = f"""Question: {question}

{child_context_for_answer}

Here is everything I've gathered:
{all_observations}

Based on all the information above, provide a comprehensive and accurate answer to the question."""
                if _react_adhoc_urls:
                    _, usr_addon = self._build_adhoc_citation_addon(_react_adhoc_urls)
                    answer_prompt += usr_addon

                self.cost_counters["llm_calls"]["answer_extraction"] += 1
                self.cost_counters["total_llm_calls"] += 1
                answer_response = self.actor.call(
                    [{"role": "user", "content": answer_prompt}],
                    system_prompt=answer_system_prompt,
                    thinking=False,
                    timeout=90,
                    max_retries=2,
                )
                answer = answer_response.get("message") or answer_response.get("full_text") or ""
                step_reasoning = answer_response.get("reasoning")
                step_model_output = answer_response.get("message") or answer_response.get("full_text") or ""

                # Critique the answer

                critique = self.critique_answer(answer, q_key)
                meta["critique_results"].append(critique)

                if critique["is_correct"] and critique["is_sufficient"]:

                    used_web = any(step.get("action") == "SEARCH_WEB" for step in agent_history)
                    used_memory = any(step.get("action") == "SEARCH_MEMORY" for step in agent_history)
                    meta["answer"] = answer
                    meta["final_critique"] = critique
                    meta["agent_trace"] = agent_history
                    if child_context_used and used_web:
                        meta["answer_source"] = "child_context_plus_web"
                    elif child_context_used:
                        meta["answer_source"] = "child_context"
                    elif used_web:
                        meta["answer_source"] = "web_search"
                    elif used_memory:
                        meta["answer_source"] = "scratchpad_fallback"
                        meta["answered_from_scratchpad"] = True
                    else:
                        meta["answer_source"] = "direct_answer"
                    meta["answered_from_child_context"] = meta["answer_source"] in {"child_context", "child_context_plus_web"}
                    if effective_node_type == "leaf" or self.cite_all_levels:
                        allowed = _react_adhoc_urls or self._get_allowed_citation_urls(question, meta=meta)
                        if self.citation_mode == "posthoc":
                            answer = self._add_citations_posthoc(answer, allowed, question, source_material=self._gather_source_material(meta))
                        else:
                            answer = self._filter_citations_adhoc(answer, allowed)
                    meta["answer"] = answer
                    meta["direct_citations"] = (
                        self._parse_citations(answer)
                        if self.citation_mode == "posthoc"
                        else self._parse_citations_adhoc(answer)
                    )
                    self._set_direct_attribution(
                        meta,
                        memory=saw_useful_memory_hit,
                        child_qa=child_context_used,
                    )
                    return answer, critique
                else:
                    observation = f"Answer critique FAILED: {critique.get('explanation', 'Unknown reason')}. Need to gather more/better information."
                    meta["num_search_retries"] += 1


            else:
                observation = f"Unknown action '{action}'. Use SEARCH_MEMORY, SEARCH_WEB, SCRAPE_RESULTS, or GENERATE_ANSWER."

            # Record this step
            agent_history.append({
                "step": step + 1,
                "thought": thought,
                "action": action,
                "action_input": action_input,
                "observation": observation,
                "reasoning": step_reasoning,
                "model_output": step_model_output,
            })

        # If we hit max_steps without a good answer, return the last attempt
        if agent_history:
            max_total_obs_chars = 40000
            obs_parts = []
            current_chars = 0
            for h in reversed(agent_history):
                part = f"[Step {h['step']}] {h['action']}: {h['observation']}"
                if current_chars + len(part) > max_total_obs_chars:
                    chars_left = max(0, max_total_obs_chars - current_chars)
                    if chars_left > 100:
                        obs_parts.append(part[:chars_left] + "\n...[TRUNCATED TO FIT CONTEXT LIMIT]")
                    break
                obs_parts.append(part)
                current_chars += len(part)

            obs_parts.reverse()
            all_observations = "\n\n".join(obs_parts)
            child_context_for_answer = ""
            if child_context_used:
                child_context_for_answer = (
                    "You already know the answers to these previously solved questions:\n"
                    f"{child_context}\n\n"
                )

            forced_answer_system_prompt = """You are a knowledgeable assistant. Provide the best possible answer based on the research provided."""
            _forced_adhoc_urls = None
            if self.citation_mode == "adhoc" and (effective_node_type == "leaf" or self.cite_all_levels):
                _forced_adhoc_urls = self._get_allowed_citation_urls(question, meta=meta)
                sys_addon, usr_addon = self._build_adhoc_citation_addon(_forced_adhoc_urls)
                forced_answer_system_prompt += sys_addon

            answer_prompt = f"""Question: {question}

{child_context_for_answer}

Here is everything I've gathered:
{all_observations}

Based on all the information above, provide the best possible answer to the question. If the evidence is incomplete, answer using what is supported and clearly note the limitations."""
            if _forced_adhoc_urls:
                _, usr_addon = self._build_adhoc_citation_addon(_forced_adhoc_urls)
                answer_prompt += usr_addon

            self.cost_counters["llm_calls"]["answer_extraction"] += 1
            self.cost_counters["total_llm_calls"] += 1
            answer_response = self.actor.call(
                [{"role": "user", "content": answer_prompt}],
                system_prompt=forced_answer_system_prompt,
                thinking=False,
                timeout=60,
                max_retries=2,
            )
            answer = answer_response.get("message") or answer_response.get("full_text") or ""
            critique = {
                "is_correct": None,
                "is_sufficient": None,
                "explanation": "Forced final synthesis after max_steps using accumulated observations.",
            }

            used_web = any(step.get("action") == "SEARCH_WEB" for step in agent_history)
            used_memory = any(step.get("action") == "SEARCH_MEMORY" for step in agent_history)
            meta["answer"] = answer
            meta["final_critique"] = critique
            meta["agent_trace"] = agent_history
            if child_context_used and used_web:
                meta["answer_source"] = "child_context_plus_web"
            elif child_context_used:
                meta["answer_source"] = "child_context"
            elif used_web:
                meta["answer_source"] = "web_search"
            elif used_memory:
                meta["answer_source"] = "scratchpad_fallback"
                meta["answered_from_scratchpad"] = True
            else:
                meta["answer_source"] = "direct_answer"
            meta["answered_from_child_context"] = meta["answer_source"] in {"child_context", "child_context_plus_web"}
            if effective_node_type == "leaf" or self.cite_all_levels:
                allowed = _forced_adhoc_urls or self._get_allowed_citation_urls(question, meta=meta)
                if self.citation_mode == "posthoc":
                    answer = self._add_citations_posthoc(answer, allowed, question, source_material=self._gather_source_material(meta))
                else:
                    answer = self._filter_citations_adhoc(answer, allowed)
            meta["answer"] = answer
            meta["direct_citations"] = (
                self._parse_citations(answer)
                if self.citation_mode == "posthoc"
                else self._parse_citations_adhoc(answer)
            )
            self._set_direct_attribution(
                meta,
                memory=saw_useful_memory_hit,
                child_qa=child_context_used,
            )
            return answer, critique

        meta["agent_trace"] = agent_history
        return None

    def nodes_by_level(self,tree, root):
        levels = defaultdict(list)
        visited = set()
        
        queue = deque([(root, 0)])
        visited.add(root)
        
        while queue:
            node, level = queue.popleft()
            levels[level].append(node)
            
            for child in tree.get(node, []):
                if child not in visited:
                    visited.add(child)
                    queue.append((child, level + 1))

        for x in dict(levels):
            print("Level: ",x,"Number of nodes: ",len(dict(levels)[x]))
        return dict(levels)

    def print_question_tree(self, root=None):
        """Print a visual tree of the decomposed questions."""
        if not self.question_reverse_tree:
            print("(question tree is empty)")
            return

        if root is None:
            all_children = set()
            for children in self.question_reverse_tree.values():
                all_children.update(children)
            roots = [k for k in self.question_reverse_tree if k not in all_children]
            root = roots[0] if roots else list(self.question_reverse_tree.keys())[0]

        visited = set()

        def _print_node(node, prefix="", is_last=True):
            if node in visited:
                connector = "└── " if is_last else "├── "
                print(prefix + connector + node + " (↻ cycle)")
                return
            visited.add(node)

            connector = "└── " if is_last else "├── "
            if prefix == "":
                print(node)
            else:
                print(prefix + connector + node)

            children = self.question_reverse_tree.get(node, [])
            child_prefix = prefix + ("    " if is_last else "│   ")
            for i, child in enumerate(children):
                _print_node(child, child_prefix, i == len(children) - 1)

        _print_node(root)

    def _update_scratchpad(self, question, answer):
        """
        After every answer, extract ONLY the new learnings and append them
        to the scratchpad. The LLM sees the existing scratchpad to avoid
        duplicates, but only outputs the delta — not the whole thing.
        """
        system_prompt = """You are simulating the internal mind of a curious researcher who is learning step by step.

You will be given what you have learned so far (your current knowledge) and a new question-answer pair you just researched.

Your task:
1. Read your current knowledge to understand what you already know.
2. Extract ONLY the NEW things you learned from this Q&A that you didn't already know.
3. If you didn't learn anything new, return exactly: NOTHING_NEW
4. Write your new learnings in first person, as if you are a person reflecting on what you just learned.
5. Group learnings by topic. Start each group with "I have learned about [topic] that..." or "I now understand that..."
6. Preserve substantial detail. Keep concrete facts, examples, metrics, constraints, objections, stakeholder details, pricing details, timelines, comparisons, and implementation nuances when they are useful.
7. Do NOT over-compress into a shallow summary. This scratchpad is a sample-specific working notebook, not a polished executive summary.
8. Do NOT repeat things you already know from your current knowledge.
9. If the new answer contains uncertainty, caveats, or contradictions relative to earlier notes, preserve that nuance explicitly instead of smoothing it away.
10. Only deduplicate obvious repeats. If two points are related but add different detail, keep both.

Example format:
I have learned about Marketo that it is an Adobe product focused on B2B marketing automation. Its key selling points are lead scoring, email campaigns, and CRM integration. Its main competitors include HubSpot and Pardot.

I have learned that in order to do B2B sales effectively, you need to understand the customer's pain points and map your product's capabilities to their specific use cases.

I now understand that RTCDP unifies customer data from multiple sources, and its main value prop is real-time audience segmentation for personalization.
"""
        user_prompt = f"""My current knowledge:
{self.scratchpad if self.scratchpad else '(I have not learned anything yet — this is my first research step)'}

---

New Question I just researched: {question}
Answer I found: {answer}

---

Write ONLY what I newly learned (or NOTHING_NEW if I already knew all of this):"""
        self.cost_counters["llm_calls"]["scratchpad_update"] += 1
        self.cost_counters["total_llm_calls"] += 1
        new_learnings = self.actor.call(
            [{"role": "user", "content": user_prompt}],
            system_prompt=system_prompt,
            thinking=False,
            timeout=60,
            max_retries=2,
        )["full_text"]

        if question in self.question_metadata:
            cleaned_delta = new_learnings.strip()
            self.question_metadata[question]["scratchpad_delta"] = None if cleaned_delta == "NOTHING_NEW" else cleaned_delta
            self.question_metadata[question]["was_new_info"] = cleaned_delta != "NOTHING_NEW"

        if new_learnings.strip() != "NOTHING_NEW":
            if self.scratchpad:
                self.scratchpad += "\n\n" + new_learnings.strip()
            else:
                self.scratchpad = new_learnings.strip()

    def _batch_update_scratchpad(self, qa_pairs):
        """
        Synthesize all child Q&A pairs into the scratchpad in ONE LLM call
        instead of N sequential calls. Much faster for large batches.
        """
        if not qa_pairs:
            return

        qa_block = "\n\n".join(
            f"Q: {q}\nA: {a}" for q, a in qa_pairs
        )

        system_prompt = """You are simulating the internal mind of a curious researcher who is synthesizing learnings from multiple research questions at once.

You will be given what you have learned so far (your current knowledge) and a batch of question-answer pairs you just researched.

Your task:
1. Read your current knowledge to understand what you already know.
2. Extract ONLY the NEW things you learned from these Q&As that you didn't already know.
3. If you didn't learn anything new, return exactly: NOTHING_NEW
4. Write your new learnings in first person, as if you are a person reflecting on what you just learned.
5. Group learnings by topic. Start each group with "I have learned about [topic] that..." or "I now understand that..."
6. Preserve substantial detail. Keep concrete facts, examples, metrics, constraints, objections, stakeholder details, pricing details, timelines, comparisons, implementation nuances, and sales-relevant edge cases when they are useful.
7. This scratchpad is a sample-specific working notebook. Do NOT over-compress it into a short summary.
8. Do NOT repeat things you already know from your current knowledge.
9. Deduplicate only obvious repeats across the Q&A pairs. If multiple answers add different angles or levels of detail on the same topic, merge them into a richer note instead of collapsing them into one shallow sentence.
10. If different Q&As disagree or create uncertainty, preserve that nuance explicitly instead of forcing a single clean conclusion.
"""
        user_prompt = f"""My current knowledge:
{self.scratchpad if self.scratchpad else '(I have not learned anything yet — this is my first research step)'}

---

New research batch ({len(qa_pairs)} questions):
{qa_block}

---

Write ONLY what I newly learned (or NOTHING_NEW if I already knew all of this):"""
        self.cost_counters["llm_calls"]["scratchpad_update"] += 1
        self.cost_counters["total_llm_calls"] += 1
        new_learnings = self.actor.call(
            [{"role": "user", "content": user_prompt}],
            system_prompt=system_prompt,
            thinking=False,
            timeout=60,
            max_retries=2,
        )["full_text"]

        if new_learnings and new_learnings.strip() != "NOTHING_NEW":
            if self.scratchpad:
                self.scratchpad += "\n\n" + new_learnings.strip()
            else:
                self.scratchpad = new_learnings.strip()

    def _extract_long_term_learnings(self):
        """
        At the end of a solve run, extract generalizable/transferable learnings
        from the scratchpad and append them to long-term memory.
        Product-specific facts stay in short-term only.
        """
        if not self.scratchpad:
            return

        system_prompt = """
You are extracting GENERALIZABLE KNOWLEDGE from a research scratchpad.

The scratchpad contains learnings collected while researching a specific product/topic across multiple questions.

Your goal is to extract ONLY insights that transfer to OTHER products, domains, or research tasks.

Instructions:

1. Process the scratchpad QUESTION BY QUESTION in order.

2. For each question, decide:
   - Is this learning specific to the product/topic being researched?
   - Or is it a general principle that applies broadly?

3. ONLY keep learnings that are GENERALIZABLE.
   Reject anything that depends on:
   - the specific product
   - brand names
   - specific features
   - specific numbers tied to that product

4. When you extract a learning from a question, capture the COMPLETE insight.
   Do NOT convert it into short bullet snippets or partial points.
   Preserve the full reasoning and context of the learning.

5. Rewrite the learning so it becomes domain-agnostic.
   Remove product-specific references and convert them into general principles.

6. Write every learning in FIRST PERSON using the format:
   "I have learned that ..."

7. Each learning should express a clear transferable principle that could help research ANY product or topic.

Output format:
Return a list of full statements, one per line.

Example style:
I have learned that understanding the target customer segment is critical before evaluating product features because features only matter relative to user needs.
"""
        user_prompt = f"""Scratchpad from this research session:
{self.scratchpad}
{f'My existing long-term knowledge (do NOT repeat these):{chr(10)}{self.long_term_memory}' if self.long_term_memory else ''}"""

        self.cost_counters["llm_calls"]["long_term_extraction"] = self.cost_counters["llm_calls"].get("long_term_extraction", 0) + 1
        self.cost_counters["total_llm_calls"] += 1
        result = self.actor.call(
            [{"role": "user", "content": user_prompt}],
            system_prompt=system_prompt,
            thinking=False,
            timeout=60,
            max_retries=2,
        )["full_text"]

        if result.strip() != "NOTHING_GENERALIZABLE":
            if self.long_term_memory:
                self.long_term_memory += "\n\n" + result.strip()
            else:
                self.long_term_memory = result.strip()

    def _update_critique_scratchpad(self, question, answer):
        """Simple append of Q&A info to the critique's scratchpad. No LLM needed."""
        if not self.use_critique_scratchpad:
            return
        entry = f"Q: {question}\nA: {answer}\n---"
        if self.scratchpad_critique:
            self.scratchpad_critique += "\n" + entry
        else:
            self.scratchpad_critique = entry

    def _get_answer_with_scratchpad(self, question, node_type="leaf", level=None):
        """
        Answer a question using the ReAct agent. The agent autonomously
        decides whether to check memory, search web, or generate an answer.
        """
        meta = self._ensure_question_metadata(question, node_type=node_type, level=level)
        meta["scratchpad_snapshot"] = self.scratchpad

        if self.solver_mode == "levelwise_retry":
            return self._solve_node_levelwise(question, node_type=node_type, level=level)
        if self.solver_mode == "simple_retry":
            return self._solve_node_simple_retry(question, node_type=node_type, level=level)

        # The agent handles memory/web search decisions autonomously
        return self.get_answer(
            question,
            original_question=question,
            max_steps=self.max_agent_steps,
        )

    # ── Reflection ──────────────────────────────────────────────────────

    def _collect_side_findings(self, solved_questions: list[str]) -> list[str]:
        """Gather all side findings from solved questions."""
        findings = []
        for q in solved_questions:
            meta = self.question_metadata.get(q, {})
            for sf in meta.get("side_findings", []):
                findings.append(f"[While researching: {q[:80]}] {sf}")
        if findings:
            print(f"  [REFLECT] Collected {len(findings)} side findings from {len(solved_questions)} solved questions:")
            for sf in findings:
                print(f"    • {sf}")
        else:
            print(f"  [REFLECT] No side findings collected from {len(solved_questions)} solved questions")
        return findings

    def _reflect_and_replan(
        self,
        original_question: str,
        solved_qas: list[tuple[str, str]],
        remaining_questions: list[str],
        side_findings: list[str],
        checkpoint_num: int,
        total_checkpoints: int,
        reflection_history: list[dict] = None,
    ) -> dict:
        """Reflection at a checkpoint: review progress and modify the remaining plan.

        Returns a dict with:
            keep: list[str]     — questions to keep as-is
            modify: list[dict]  — [{"old": str, "new": str}, ...]
            drop: list[str]     — questions to remove
            add: list[dict]     — [{"question": str, "parent": str}, ...] — new nodes at any level
        """
        # Build tree visualization
        tree_lines = []
        for parent, children in self.question_reverse_tree.items():
            for child in children:
                status = "SOLVED" if child in self.answer_dict else "PENDING"
                tree_lines.append(f"  {parent} → {child} [{status}]")
        tree_viz = "\n".join(tree_lines) if tree_lines else "(empty tree)"

        # Build solved QA summaries (truncated answers)
        solved_summary = ""
        for q, a in solved_qas:
            ans_preview = (a or "")[:500]
            quality = "good"
            meta = self.question_metadata.get(q, {})
            attempts = meta.get("attempt_count", 0) or len(meta.get("agent_trace", []))
            if attempts >= 3:
                quality = "struggled (multiple retries)"
            solved_summary += f"\nQ: {q}\nA: {ans_preview}\nQuality: {quality}\n---"

        # Build remaining questions list
        remaining_list = "\n".join(f"- {q}" for q in remaining_questions)

        # Build side findings
        side_findings_text = "\n".join(f"- {sf}" for sf in side_findings) if side_findings else "(none)"

        # Build reflection history
        history_text = ""
        if reflection_history:
            history_parts = []
            for past in reflection_history:
                cp = past.get("checkpoint", "?")
                reasoning = past.get("reasoning", "n/a")
                actions = []
                for m in past.get("modify", []):
                    actions.append(f"  Modified: '{m.get('old', '?')}' → '{m.get('new', '?')}'")
                for d in past.get("drop", []):
                    actions.append(f"  Dropped: '{d}'")
                for a in past.get("add", []):
                    actions.append(f"  Added: '{a.get('question', '?')}' under '{a.get('parent', '?')}'")
                for k in past.get("keep", []):
                    actions.append(f"  Kept: '{k}'")
                actions_str = "\n".join(actions) if actions else "  (no changes)"
                history_parts.append(f"Checkpoint {cp}:\n  Reasoning: {reasoning}\n{actions_str}")
            history_text = "\n\n".join(history_parts)

        system_prompt = """You are a research planning assistant. You are reviewing the progress of a research task and deciding whether to modify the remaining plan.

The research is organized as a tree of questions. Some leaf questions have been answered. You need to decide if the remaining questions are still the best use of the research budget.

You can:
1. KEEP a remaining question as-is
2. MODIFY a remaining question (rephrase to be more targeted based on what you've learned)
3. DROP a remaining question (it's redundant or no longer needed)
4. ADD a new question under any existing parent (you discovered an important angle that's missing)

Rules:
- Be conservative — only change what clearly needs changing based on evidence
- Prioritize accuracy: don't add speculative questions, only ones motivated by concrete findings or side findings
- The total number of remaining questions after modifications should not exceed the original count + 2
- Output valid JSON only"""

        history_section = ""
        if history_text:
            history_section = f"""
## Prior Reflection Decisions
{history_text}
"""

        prompt = f"""## Research Goal
{original_question}

## Current Tree Structure
{tree_viz}

## Progress: Checkpoint {checkpoint_num}/{total_checkpoints}
{history_section}
## Solved Questions & Answers
{solved_summary}

## Side Findings (notable things discovered that aren't directly relevant to the solved questions)
{side_findings_text}

## Remaining Unsolved Questions
{remaining_list}

Based on what you've learned so far (and considering any prior reflection decisions), should any remaining questions be modified, dropped, or should new questions be added?

Respond with JSON:
{{
    "reasoning": "brief explanation of your decisions",
    "keep": ["question text", ...],
    "modify": [{{"old": "original question", "new": "modified question"}}, ...],
    "drop": ["question text", ...],
    "add": [{{"question": "new question text", "parent": "parent question text"}}, ...]
}}"""

        print(f"  [REFLECT] Sending reflection prompt to LLM...")
        print(f"  [REFLECT] Input: {len(solved_qas)} solved QAs, {len(remaining_questions)} remaining, {len(side_findings)} side findings")
        self.cost_counters["llm_calls"].setdefault("reflection", 0)
        self.cost_counters["llm_calls"]["reflection"] += 1
        self.cost_counters["total_llm_calls"] += 1
        response = self.actor.call(
            [{"role": "user", "content": prompt}],
            system_prompt=system_prompt,
            thinking=True,
            timeout=90,
            max_retries=2,
        )
        response_text = response.get("message") or response.get("full_text") or ""
        print(f"  [REFLECT] Raw LLM response ({len(response_text)} chars):")
        print(f"  {response_text}")

        # Parse the JSON response
        try:
            # Find JSON in response
            json_match = re.search(r'\{.*\}', response_text, re.DOTALL)
            if json_match:
                plan = json.loads(json_match.group())
            else:
                print("[REFLECT] Could not parse reflection response, keeping plan unchanged")
                return {"keep": remaining_questions, "modify": [], "drop": [], "add": [], "reasoning": "parse_failed"}
        except json.JSONDecodeError:
            print("[REFLECT] JSON parse error in reflection response, keeping plan unchanged")
            print(f"  [REFLECT] Failed text: {response_text}")
            return {"keep": remaining_questions, "modify": [], "drop": [], "add": [], "reasoning": "parse_failed"}

        # Ensure all keys exist
        plan.setdefault("keep", [])
        plan.setdefault("modify", [])
        plan.setdefault("drop", [])
        plan.setdefault("add", [])
        plan.setdefault("reasoning", "")

        # Detailed print of the plan
        print(f"\n  [REFLECT] === Reflection Plan ===")
        print(f"  [REFLECT] Reasoning: {plan['reasoning']}")
        if plan["keep"]:
            print(f"  [REFLECT] KEEP ({len(plan['keep'])}):")
            for q in plan["keep"]:
                print(f"    ✓ {q}")
        if plan["modify"]:
            print(f"  [REFLECT] MODIFY ({len(plan['modify'])}):")
            for m in plan["modify"]:
                print(f"    ✎ OLD: {m.get('old', '?')}")
                print(f"      NEW: {m.get('new', '?')}")
        if plan["drop"]:
            print(f"  [REFLECT] DROP ({len(plan['drop'])}):")
            for q in plan["drop"]:
                print(f"    ✗ {q}")
        if plan["add"]:
            print(f"  [REFLECT] ADD ({len(plan['add'])}):")
            for a in plan["add"]:
                print(f"    + {a.get('question', '?')} (under: {a.get('parent', '?')})")
        if not plan["modify"] and not plan["drop"] and not plan["add"]:
            print(f"  [REFLECT] No changes — keeping all remaining questions as-is")
        print(f"  [REFLECT] === End Reflection Plan ===\n")

        return plan

    def _apply_replan(self, plan: dict, remaining_questions: list[str]) -> list[str]:
        """Apply reflection plan to the tree and return updated remaining question list."""
        new_remaining = []

        # Track modifications
        modify_map = {m["old"]: m["new"] for m in plan.get("modify", []) if "old" in m and "new" in m}
        drop_set = set(plan.get("drop", []))

        for q in remaining_questions:
            if q in drop_set:
                # Remove from tree
                for parent, children in self.question_reverse_tree.items():
                    if q in children:
                        children.remove(q)
                        break
                self.reflection_log.append({"action": "drop", "question": q})
                print(f"  [REFLECT] Dropped: {q}")
                continue

            if q in modify_map:
                new_q = modify_map[q]
                # Update tree: replace old question with new one
                for parent, children in self.question_reverse_tree.items():
                    if q in children:
                        idx = children.index(q)
                        children[idx] = new_q
                        break
                # Move children if old question had any
                if q in self.question_reverse_tree:
                    self.question_reverse_tree[new_q] = self.question_reverse_tree.pop(q)
                self.reflection_log.append({"action": "modify", "old": q, "new": new_q})
                print(f"  [REFLECT] Modified: {q} → {new_q}")
                new_remaining.append(new_q)
            else:
                new_remaining.append(q)

        # Handle additions
        for addition in plan.get("add", []):
            new_q = addition.get("question")
            parent = addition.get("parent")
            if new_q and parent and parent in self.question_reverse_tree:
                self.question_reverse_tree[parent].append(new_q)
                new_remaining.append(new_q)
                self.reflection_log.append({"action": "add", "question": new_q, "parent": parent})
                print(f"  [REFLECT] Added: {new_q} (under: {parent})")
            elif new_q and parent:
                self.reflection_log.append({"action": "skip_add", "question": new_q, "parent": parent, "reason": "parent not in tree"})
                print(f"  [REFLECT] SKIP add (parent not in tree): {new_q} (parent: {parent})")

        # Check for cycles
        for parent, children in self.question_reverse_tree.items():
            if parent in children:
                print(f"  [REFLECT] WARNING: cycle detected! '{parent}' is its own child — removing")
                children.remove(parent)

        print(f"  [REFLECT] Tree after replan:")
        for parent, children in self.question_reverse_tree.items():
            for child in children:
                status = "SOLVED" if child in self.answer_dict else "PENDING"
                print(f"    {parent} → {child} [{status}]")

        return new_remaining

    def _solve_level_with_reflection(
        self,
        nodes_at_level: list[str],
        level: int,
        original_question: str,
        solve_fn,
    ) -> list[tuple[str, str]]:
        """Solve nodes at the deepest level with reflection checkpoints.

        Splits nodes into (num_reflection_checkpoints + 1) batches.
        After each batch (except the last), runs reflection to potentially
        modify the remaining nodes.

        Args:
            nodes_at_level: Questions to solve at this level.
            level: Tree level being solved.
            original_question: Root question for context.
            solve_fn: Callable(node) -> (node, result) where result is (answer, critique) or None.

        Returns:
            List of (question, answer) pairs for successfully solved nodes.
        """
        n_checkpoints = self.num_reflection_checkpoints
        total_nodes = len(nodes_at_level)
        num_batches = n_checkpoints + 1

        # Split into exactly num_batches batches (distribute remainder evenly)
        batches = []
        base_size = total_nodes // num_batches
        extra = total_nodes % num_batches
        start = 0
        for i in range(num_batches):
            size = base_size + (1 if i < extra else 0)
            if size > 0:
                batches.append(nodes_at_level[start:start + size])
                start += size

        print(f"\n[REFLECT] === Reflection-enabled solving at level {level} ===")
        print(f"[REFLECT] Total nodes: {total_nodes}, Checkpoints: {n_checkpoints}, Batches: {len(batches)} (size ~{base_size}-{base_size+1})")
        for bi, b in enumerate(batches):
            print(f"[REFLECT]   Batch {bi+1}: {len(b)} nodes")
            for q in b:
                print(f"[REFLECT]     - {q}")

        all_successful_qa_pairs = []
        all_solved_questions = []  # Track for side findings collection
        remaining_pool = []  # Nodes not yet in a batch
        for b in batches[1:]:
            remaining_pool.extend(b)

        checkpoint_count = 0
        batch_idx = 0
        reflection_history = []  # Accumulate past reflection decisions

        while batch_idx < len(batches):
            batch = batches[batch_idx]
            is_last_batch = (batch_idx == len(batches) - 1)

            # Ensure metadata
            for node in batch:
                self._ensure_question_metadata(
                    node, level=level, node_type=self._node_type_for_level(node, level),
                )

            # Solve batch in parallel
            successful_qa_pairs = []
            solved_count = 0
            failed_count = 0

            max_workers = min(self.max_workers, max(1, len(batch)))
            pbar = tqdm(
                total=len(batch),
                desc=f"  L{level} batch {batch_idx + 1}/{len(batches)}",
                leave=True,
            )
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                futures = {pool.submit(solve_fn, node): node for node in batch}
                for future in as_completed(futures):
                    node = futures[future]
                    try:
                        _, result = future.result()
                        if result:
                            answer, critique = result
                            self.answer_dict[node] = (answer, critique)
                            successful_qa_pairs.append((node, answer))
                            solved_count += 1
                        else:
                            failed_count += 1
                    except Exception as exc:
                        failed_count += 1
                        print(f"\n[WARN] Solve failed for '{node}': {exc}")
                    pbar.set_postfix({"✓": solved_count, "✗": failed_count})
                    pbar.update(1)
            pbar.close()

            all_successful_qa_pairs.extend(successful_qa_pairs)
            all_solved_questions.extend([q for q, _ in successful_qa_pairs])

            # Scratchpad update for this batch
            if successful_qa_pairs:
                chunk_size = 3
                total_chunks = (len(successful_qa_pairs) + chunk_size - 1) // chunk_size
                for idx in range(0, len(successful_qa_pairs), chunk_size):
                    chunk = successful_qa_pairs[idx:idx + chunk_size]
                    chunk_num = idx // chunk_size + 1
                    print(
                        f"  [Scratchpad] L{level} batch {batch_idx + 1} chunk {chunk_num}/{total_chunks} "
                        f"({len(chunk)} QAs, scratchpad={len(self.scratchpad)} chars)"
                    )
                    self._batch_update_scratchpad(chunk)

                for question, answer in successful_qa_pairs:
                    self._update_critique_scratchpad(question, answer)

            # Reflection checkpoint (not after the last batch, and respect configured limit)
            if not is_last_batch and remaining_pool and checkpoint_count < n_checkpoints:
                checkpoint_count += 1
                print(f"\n[REFLECT] === Checkpoint {checkpoint_count}/{n_checkpoints} "
                      f"({len(all_solved_questions)}/{total_nodes} nodes solved) ===")

                side_findings = self._collect_side_findings(all_solved_questions)
                plan = self._reflect_and_replan(
                    original_question=original_question,
                    solved_qas=[(q, a) for q, a in all_successful_qa_pairs],
                    remaining_questions=remaining_pool,
                    side_findings=side_findings,
                    checkpoint_num=checkpoint_count,
                    total_checkpoints=n_checkpoints,
                    reflection_history=reflection_history,
                )

                # Store this reflection's decisions for future checkpoints
                reflection_history.append({
                    "checkpoint": checkpoint_count,
                    "reasoning": plan.get("reasoning", ""),
                    "keep": plan.get("keep", []),
                    "modify": plan.get("modify", []),
                    "drop": plan.get("drop", []),
                    "add": plan.get("add", []),
                })

                print(f"  [REFLECT] Reasoning: {plan.get('reasoning', 'n/a')}")
                print(f"  [REFLECT] Keep: {len(plan.get('keep', []))}, "
                      f"Modify: {len(plan.get('modify', []))}, "
                      f"Drop: {len(plan.get('drop', []))}, "
                      f"Add: {len(plan.get('add', []))}")

                # Apply the replan
                old_remaining_count = len(remaining_pool)
                remaining_pool = self._apply_replan(plan, remaining_pool)
                print(f"  [REFLECT] Remaining pool: {old_remaining_count} → {len(remaining_pool)} nodes")

                # Rebuild remaining batches from the updated pool
                nodes_left = len(remaining_pool)
                reflections_remaining = n_checkpoints - checkpoint_count
                if nodes_left > 0:
                    if reflections_remaining > 0:
                        # More reflections coming — split into exactly (reflections_remaining + 1) batches
                        num_new_batches = reflections_remaining + 1
                        new_batches = []
                        base_size = nodes_left // num_new_batches
                        extra = nodes_left % num_new_batches
                        start = 0
                        for i in range(num_new_batches):
                            size = base_size + (1 if i < extra else 0)
                            new_batches.append(remaining_pool[start:start + size])
                            start += size
                    else:
                        # No more reflections — solve everything in one batch
                        new_batches = [remaining_pool]

                    # Replace remaining batches
                    batches = batches[:batch_idx + 1] + new_batches
                    remaining_pool = []
                    for b in batches[batch_idx + 2:]:
                        remaining_pool.extend(b)

                    print(f"  [REFLECT] Rebuilt {len(new_batches)} remaining batch(es) "
                          f"(reflections left: {reflections_remaining}):")
                    for bi, b in enumerate(new_batches):
                        print(f"  [REFLECT]   Batch {batch_idx + 2 + bi}: {len(b)} nodes")
                        for q in b:
                            print(f"  [REFLECT]     - {q}")
                elif nodes_left == 0:
                    print(f"  [REFLECT] No remaining nodes — skipping remaining batches")
                    batches = batches[:batch_idx + 1]

            # Checkpoint save
            if self._run_dir:
                self._save_checkpoint()

            batch_idx += 1

        # Print reflection summary
        if self.reflection_log:
            print(f"\n[REFLECT] === REFLECTION SUMMARY ===")
            for entry in self.reflection_log:
                action = entry["action"]
                if action == "modify":
                    solved = entry["new"] in self.answer_dict
                    print(f"  MODIFY: '{entry['old']}' → '{entry['new']}' [{'SOLVED' if solved else 'NOT SOLVED'}]")
                elif action == "add":
                    solved = entry["question"] in self.answer_dict
                    print(f"  ADD: '{entry['question']}' (under: {entry['parent']}) [{'SOLVED' if solved else 'NOT SOLVED'}]")
                elif action == "drop":
                    print(f"  DROP: '{entry['question']}'")
                elif action == "skip_add":
                    print(f"  SKIP ADD: '{entry['question']}' (parent '{entry['parent']}' not in tree)")
            print(f"[REFLECT] Total answer_dict keys: {len(self.answer_dict)}")
            print(f"[REFLECT] === END REFLECTION SUMMARY ===\n")

        return all_successful_qa_pairs

    def _node_type_for_level(self, question: str, level: int) -> str:
        children = self.question_reverse_tree.get(question, [])
        if level == 0:
            return "root"
        if children:
            return "parent"
        return "leaf"

    def _propagate_citations(self):
        """Bottom-up traversal to compute all_citations for each node.
        Leaf nodes: all_citations = direct_citations.
        Parent nodes: all_citations = own direct_citations + all children's all_citations (deduped).
        Uses visited set to prevent infinite recursion from any cycles in the tree.
        """
        visited = set()

        def _walk(question):
            if question in visited:
                return
            visited.add(question)
            children = self.question_reverse_tree.get(question, [])
            child_citations = []
            for child in children:
                _walk(child)
                child_citations.extend(self.question_metadata.get(child, {}).get("all_citations", []))
            direct = self.question_metadata.get(question, {}).get("direct_citations", [])
            all_cits = list(dict.fromkeys(direct + child_citations))
            if question in self.question_metadata:
                self.question_metadata[question]["all_citations"] = all_cits

        if self.current_root_question:
            _walk(self.current_root_question)

    # ── Exploration ──────────────────────────────────────────────────────

    def _explore_for_caches(self, original_question: str):
        """Exploration phase: agent surfs the web to build procedural and declarative caches.

        Uses a ReAct-style loop with SEARCH_WEB and SCRAPE_RESULTS tools.
        The agent decides what to explore based on the research it just completed.
        At the end, it outputs structured cache updates.
        """
        print(f"\n[EXPLORE] === EXPLORATION PHASE ===")
        print(f"[EXPLORE] Budget: {self.exploration_budget} search+scrape cycles")

        # Build context about what was just researched
        solved_summary = ""
        for q, (answer, _) in self.answer_dict.items():
            solved_summary += f"\nQ: {q}\nA: {(answer or '')[:300]}\n---"

        # Collect all side findings
        all_side_findings = []
        for q, meta in self.question_metadata.items():
            for sf in meta.get("side_findings", []):
                all_side_findings.append(f"[From: {q[:60]}] {sf}")
        side_findings_text = "\n".join(f"- {sf}" for sf in all_side_findings) if all_side_findings else "(none)"

        system_prompt = f"""You are a deep research agent in exploration mode. You just finished a research task and now have remaining budget to explore the web and learn.

You are a deep research pipeline — you break down questions, search the web, scrape content, and synthesize answers. Your goal now is to get better at this craft for future tasks by actually exploring the web.

You want to build two things by exploring:
- **PROCEDURAL CACHE**: How to do this TYPE of research better (the craft, methodology, how professionals do it)
- **DECLARATIVE CACHE**: Broad domain knowledge useful across many future tasks in this space

You MUST use your search budget to explore the web FIRST, THEN update caches based on what you actually found. Do NOT output cache entries without searching first — you need real evidence from the web.

You have {self.exploration_budget} exploration cycles. Each cycle = one SEARCH_WEB followed by one SCRAPE_RESULTS.

IMPORTANT: You MUST SCRAPE after each SEARCH. Search cards only show titles and snippets — the real learning is inside the pages.

Tools:
1. SEARCH_WEB — Search the web. ACTION_INPUT: A search query.
2. SCRAPE_RESULTS — Scrape results from the latest search. ACTION_INPUT: Up to 3 result numbers, e.g. 1,3
3. UPDATE_CACHES — Use ONLY after you have exhausted your search budget. ACTION_INPUT: not needed.

You MUST start with SEARCH_WEB. Do NOT use UPDATE_CACHES until all {self.exploration_budget} search cycles are done.

Respond in this EXACT format:
THOUGHT: [your reasoning about what to explore next]
ACTION: [SEARCH_WEB or SCRAPE_RESULTS or UPDATE_CACHES]
ACTION_INPUT: [input for the action]"""

        # Use full craft knowledge so exploration knows everything already learned
        existing_knowledge = self.full_craft_knowledge or self.long_term_memory or ""

        user_prompt = f"""You just completed a deep research task on: "{original_question}"

Side findings (interesting tangents noticed during research):
{side_findings_text}

Your current knowledge base (everything already learned from past research — do NOT re-explore these topics):
{existing_knowledge if existing_knowledge else '(empty — this is the first exploration)'}

Now explore to improve your research craft and domain knowledge. Focus on things NOT already covered above. Learn about the CRAFT of doing this type of research, not more about the specific topic."""

        agent_history = []
        pending_search_context = None
        searches_done = 0
        max_steps = self.exploration_budget * 3 + 3  # enough steps for search+scrape cycles + final update

        for step in range(max_steps):
            # Build history string
            history_str = ""
            for h in agent_history:
                obs_text = h['observation']
                if len(obs_text) > 5000:
                    obs_text = obs_text[:5000] + "\n...[TRUNCATED]"
                history_str += f"\n\nStep {h['step']}:\nTHOUGHT: {h['thought']}\nACTION: {h['action']}\nACTION_INPUT: {h['action_input']}\nOBSERVATION: {obs_text}"

            budget_status = f"Searches used: {searches_done}/{self.exploration_budget}"
            if searches_done >= self.exploration_budget:
                budget_status += " (budget exhausted — use UPDATE_CACHES to finalize)"

            step_prompt = f"""{user_prompt}

{f'Previous steps:{history_str}' if history_str else 'This is your first step.'}

{budget_status}

What do you want to do next?"""

            self.cost_counters["llm_calls"].setdefault("exploration", 0)
            self.cost_counters["llm_calls"]["exploration"] += 1
            self.cost_counters["total_llm_calls"] += 1
            response = self.actor.call(
                [{"role": "user", "content": step_prompt}],
                system_prompt=system_prompt,
                thinking=True,
                timeout=60,
                max_retries=2,
            )
            response_text = response.get("message") or response.get("full_text") or ""
            thought, action, action_input = self._parse_agent_action(response_text)

            print(f"  [EXPLORE] Step {step+1}: {action} — {thought}")
            observation = ""

            if action == "SEARCH_WEB":
                if searches_done >= self.exploration_budget:
                    observation = "Search budget exhausted. Use UPDATE_CACHES to finalize your learnings."
                else:
                    search_query = action_input
                    self.cost_counters["total_search_queries"] += 1
                    try:
                        urls = get_results_from_web_timed(
                            search_query,
                            end_date=self.search_end_date,
                            max_results=10,
                        )
                        ranked_results = self._rank_search_results(search_query, original_question, urls)[:10]
                        pending_search_context = {
                            "query": search_query,
                            "results": ranked_results,
                        }
                        observation = self._format_search_candidates_observation(search_query, ranked_results)
                        searches_done += 1
                        print(f"  [EXPLORE] Search {searches_done}/{self.exploration_budget}: '{search_query}'")
                    except Exception as e:
                        pending_search_context = None
                        observation = f"Web search failed: {str(e)}"

            elif action == "SCRAPE_RESULTS":
                if not pending_search_context:
                    observation = "No pending search results to scrape. Use SEARCH_WEB first."
                else:
                    selected_indices = self._parse_scrape_selection(
                        action_input,
                        len(pending_search_context.get("results") or []),
                    )
                    if not selected_indices:
                        observation = "No valid result numbers selected."
                    else:
                        search_query = pending_search_context["query"]
                        selected_results = [
                            pending_search_context["results"][idx - 1]
                            for idx in selected_indices
                        ]
                        try:
                            scraped_content = ""
                            with ThreadPoolExecutor(max_workers=min(3, len(selected_results))) as scrape_pool:
                                futures = {
                                    scrape_pool.submit(self._scrape_url_with_cache, result["url"]): result["url"]
                                    for result in selected_results
                                }
                                for future in as_completed(futures):
                                    url_str = futures[future]
                                    try:
                                        content, scrape_meta = future.result()
                                        scraped_content += content + "\n\n" + "=" * 50 + "\n\n"
                                    except Exception:
                                        pass
                                    self.cost_counters["total_urls_scraped"] += 1

                            if scraped_content.strip():
                                max_chars = 30000
                                if len(scraped_content) > max_chars:
                                    scraped_content = scraped_content[:max_chars] + "\n...[TRUNCATED]"
                                # Use the extraction LLM to pull out useful info
                                extracted = self._extract_answer_from_web_content(
                                    search_query, scraped_content, f"Exploration: {search_query}"
                                )
                                observation = f"Scraped results {selected_indices}:\n{extracted}"
                            else:
                                observation = f"Scraping returned no useful content."
                        except Exception as e:
                            observation = f"Scraping failed: {str(e)}"
                    pending_search_context = None

            elif action == "UPDATE_CACHES":
                # Final step: extract cache updates from everything explored
                print(f"  [EXPLORE] Agent finalizing cache updates...")
                cache_update = self._extract_exploration_learnings(agent_history, original_question)
                observation = "Cache update complete."

                agent_history.append({
                    "step": step + 1,
                    "thought": thought,
                    "action": action,
                    "action_input": action_input,
                    "observation": observation,
                })
                break  # Done
            elif action == "GENERATE_ANSWER":
                # LLM sometimes falls back to main ReAct tool name — treat as UPDATE_CACHES
                print(f"  [EXPLORE] Mapping GENERATE_ANSWER → UPDATE_CACHES")
                print(f"  [EXPLORE] Agent finalizing cache updates...")
                cache_update = self._extract_exploration_learnings(agent_history, original_question)
                observation = "Cache update complete."
                agent_history.append({
                    "step": step + 1,
                    "thought": thought,
                    "action": "UPDATE_CACHES",
                    "action_input": action_input,
                    "observation": observation,
                })
                break
            else:
                observation = f"Unknown action '{action}'. Use SEARCH_WEB, SCRAPE_RESULTS, or UPDATE_CACHES."

            agent_history.append({
                "step": step + 1,
                "thought": thought,
                "action": action,
                "action_input": action_input,
                "observation": observation,
            })

        else:
            # Hit max_steps without UPDATE_CACHES — force extraction
            print(f"  [EXPLORE] Max steps reached, forcing cache extraction...")
            self._extract_exploration_learnings(agent_history, original_question)

        self.exploration_results = agent_history
        print(f"[EXPLORE] === EXPLORATION COMPLETE ({searches_done} searches used) ===\n")

    def _extract_exploration_learnings(self, agent_history: list, original_question: str) -> dict:
        """Extract procedural and declarative cache updates from exploration results."""

        # Build full exploration context
        exploration_text = ""
        for h in agent_history:
            obs_text = h['observation']
            if len(obs_text) > 8000:
                obs_text = obs_text[:8000] + "\n...[TRUNCATED]"
            exploration_text += f"\nStep {h['step']} — {h['action']}:\nThought: {h['thought']}\nResult: {obs_text}\n---"

        system_prompt = """You are extracting learnings from a web exploration session into two caches.

**PROCEDURAL CACHE** — About the CRAFT of doing this type of research, NOT about the specific topic. These are transferable strategies that help a researcher do better work on ANY similar task. Think: what sources to trust, what methodology to follow, what pitfalls to avoid, how professionals in this domain actually work.
Format:
- Strategy: [what to do — must be generalizable, not specific to one product/company]
- When to use: [in what class of research situations]
- Why it works: [evidence from this exploration]

**DECLARATIVE CACHE** — Broad domain knowledge that applies across many tasks in this space. NOT facts about the specific entity that was researched, but knowledge about the broader industry, market structure, or domain dynamics.
Format:
- Fact: [the knowledge — must be broadly applicable, not about one specific product]
- Domain: [what area this applies to]
- Source context: [where you learned this]

Output in this exact format:

## Procedural Cache Updates
[one entry per strategy, separated by blank lines]

## Declarative Cache Updates
[one entry per fact, separated by blank lines]

If you have nothing useful for a cache, write "(no updates)" under that section.
Focus on quality over quantity — only include genuinely useful, TRANSFERABLE learnings."""

        user_prompt = f"""Original research task type: {original_question}

Exploration session:
{exploration_text}

Existing procedural knowledge (do NOT repeat):
{self.long_term_memory if self.long_term_memory else '(none yet)'}

Extract the useful learnings. Remember: procedural = how to do this TYPE of research better (the craft). Declarative = broad domain knowledge (not specific to the entity researched)."""

        self.cost_counters["llm_calls"].setdefault("exploration_extraction", 0)
        self.cost_counters["llm_calls"]["exploration_extraction"] += 1
        self.cost_counters["total_llm_calls"] += 1
        response = self.actor.call(
            [{"role": "user", "content": user_prompt}],
            system_prompt=system_prompt,
            thinking=True,
            timeout=60,
            max_retries=2,
        )
        result = response.get("message") or response.get("full_text") or ""

        print(f"\n[EXPLORE] === CACHE UPDATES ===")
        print(result)
        print(f"[EXPLORE] === END CACHE UPDATES ===\n")

        # Append to long_term_memory (which serves as the persistent cache)
        if result.strip():
            if self.long_term_memory:
                self.long_term_memory += "\n\n--- Exploration Learnings ---\n" + result.strip()
            else:
                self.long_term_memory = "--- Exploration Learnings ---\n" + result.strip()

        return result

    def _finalize_solve_run(self, original_question: str):
        _solve_end = datetime.now()
        if hasattr(self, "_solve_start_time") and self._solve_start_time:
            self.solve_duration_seconds = (_solve_end - self._solve_start_time).total_seconds()
            self.solve_start_time = self._solve_start_time.isoformat()
        else:
            self.solve_duration_seconds = None
            self.solve_start_time = None

        print(f"\n[INFO] === FINAL SCRATCHPAD ({len(self.scratchpad)} chars) ===")
        print(self.scratchpad)

        self._extract_long_term_learnings()
        self._propagate_citations()

        # Exploration phase: if enabled and answer exists, explore to build caches
        if self.enable_exploration and self.exploration_budget > 0 and original_question in self.answer_dict:
            self._explore_for_caches(original_question)

        self.print_cost_summary()

        if original_question in self.answer_dict:
            final_answer, final_critique = self.answer_dict[original_question]
            print(f"\n[INFO] === FINAL ANSWER ===")
            print(f"Answer: {final_answer[:500]}")
            print(f"Critique: {final_critique}")
            if self.output_dir:
                self._save_run(original_question)
            return final_answer, final_critique

        print("[WARN] Could not produce a final answer for the root question.")
        if self.output_dir:
            self._save_run(original_question)
        return None, None

    def _solve_level_standard(self, nodes_at_level, level, solve_fn):
        """Solve all nodes at a level in parallel (no reflection). Shared by all solver modes."""
        for node in nodes_at_level:
            self._ensure_question_metadata(
                node, level=level, node_type=self._node_type_for_level(node, level),
            )

        successful_qa_pairs = []
        solved_count = 0
        failed_count = 0

        max_workers = min(self.max_workers, max(1, len(nodes_at_level)))
        pbar = tqdm(total=len(nodes_at_level), desc=f"  L{level} solving nodes", leave=True)
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = {pool.submit(solve_fn, node): node for node in nodes_at_level}
            for future in as_completed(futures):
                node = futures[future]
                try:
                    _, result = future.result()
                    if result:
                        answer, critique = result
                        self.answer_dict[node] = (answer, critique)
                        successful_qa_pairs.append((node, answer))
                        solved_count += 1
                    else:
                        failed_count += 1
                except Exception as exc:
                    failed_count += 1
                    print(f"\n[WARN] Solve failed for '{node}': {exc}")
                pbar.set_postfix({"✓": solved_count, "✗": failed_count})
                pbar.update(1)
        pbar.close()

        # [FAST] Skip scratchpad batch update between waves — solved QAs are passed
        # directly to the ReAct agent and reflection step instead.
        if self._run_dir:
            self._save_checkpoint()

        return successful_qa_pairs

    def _solve_levelwise_retry(self, levels, original_question):
        deepest_level = max(levels.keys()) if levels else 0

        for level in range(deepest_level, -1, -1):
            # Re-derive nodes from tree (reflection may have added/removed nodes)
            fresh_levels = self.nodes_by_level(self.question_reverse_tree, original_question)
            nodes_at_level = [node for node in fresh_levels.get(level, []) if node not in self.answer_dict]
            print(f"\n[INFO] === Processing level {level} ({len(nodes_at_level)} nodes) ===")

            if not nodes_at_level:
                continue

            def _solve_node(node, _level=level):
                node_type = self._node_type_for_level(node, _level)
                return node, self._solve_node_levelwise(node, node_type=node_type, level=_level)

            use_reflection = (
                self.enable_reflection
                and level == deepest_level
                and len(nodes_at_level) > self.num_reflection_checkpoints + 1
            )

            if use_reflection:
                self._solve_level_with_reflection(nodes_at_level, level, original_question, _solve_node)
            else:
                self._solve_level_standard(nodes_at_level, level, _solve_node)

        return self._finalize_solve_run(original_question)

    # ── Iterative Decompose solver ─────────────────────────────────────

    @staticmethod
    def _compute_wave_budgets(budget: int, num_waves: int) -> list[int]:
        """Distribute budget evenly across waves, remainder to earlier waves."""
        if num_waves <= 0:
            return []
        base = budget // num_waves
        extra = budget % num_waves
        return [base + (1 if i < extra else 0) for i in range(num_waves)]

    def _iterative_initial_decompose(self, root_question: str, wave_budget: int) -> list[str]:
        """Wave 1: decompose root into wave_budget children using existing question_breakdown."""
        print(f"  [WAVE 1 DECOMPOSE] Decomposing root into up to {wave_budget} questions...")
        print(f"  [WAVE 1 DECOMPOSE] Root: {root_question}")
        original_budget = self.child_budget_by_depth.get(0)
        self.child_budget_by_depth[0] = wave_budget
        try:
            sub_questions, _ = self.question_breakdown(root_question, thinking=True, depth=0)
        finally:
            if original_budget is not None:
                self.child_budget_by_depth[0] = original_budget
            else:
                self.child_budget_by_depth.pop(0, None)
        print(f"\n  [WAVE 1 DECOMPOSE] Generated {len(sub_questions)} questions:")
        for i, q in enumerate(sub_questions, 1):
            print(f"    {i}. {q}")
        print()
        return sub_questions

    def _iterative_reflect_and_plan(
        self,
        original_question: str,
        solved_qas: list[tuple[str, str]],
        side_findings: list[str],
        wave_budget: int,
        wave_idx: int,
        total_waves: int,
        reflection_history: list[dict],
    ) -> dict:
        """Reflection between waves: decide what to explore next.

        Returns a dict with:
            reasoning: str
            new_questions: list[dict] — [{"question": str, "parent": str}, ...]
            decompose_deeper: list[dict] — [{"node": str, "sub_questions": [str, ...]}, ...]
        """
        # Build tree visualization
        tree_lines = []
        for parent, children in self.question_reverse_tree.items():
            for child in children:
                status = "SOLVED" if child in self.answer_dict else "PENDING"
                tree_lines.append(f"  {parent} → {child} [{status}]")
        tree_viz = "\n".join(tree_lines) if tree_lines else "(empty tree)"

        # Build solved QA summaries
        solved_summary = ""
        for q, a in solved_qas:
            ans_preview = (a or "")[:500]
            quality = "good"
            meta = self.question_metadata.get(q, {})
            attempts = meta.get("attempt_count", 0) or len(meta.get("agent_trace", []))
            if attempts >= 3:
                quality = "struggled (multiple retries)"
            solved_summary += f"\nQ: {q}\nA: {ans_preview}\nQuality: {quality}\n---"

        # Build side findings
        side_findings_text = "\n".join(f"- {sf}" for sf in side_findings) if side_findings else "(none)"

        # Build reflection history
        history_text = ""
        if reflection_history:
            history_parts = []
            for past in reflection_history:
                widx = past.get("wave_idx", "?")
                reasoning = past.get("reasoning", "n/a")
                actions = []
                for nq in past.get("new_questions", []):
                    actions.append(f"  Added: '{nq.get('question', '?')}' under '{nq.get('parent', '?')}'")
                for dd in past.get("decompose_deeper", []):
                    subs = ", ".join(dd.get("sub_questions", []))
                    actions.append(f"  Decomposed '{dd.get('node', '?')}' into: [{subs}]")
                actions_str = "\n".join(actions) if actions else "  (no changes)"
                history_parts.append(f"Wave {widx} reflection:\n  Reasoning: {reasoning}\n{actions_str}")
            history_text = "\n\n".join(history_parts)

        system_prompt = f"""You are a research planning assistant. You are reviewing the progress of an iterative research task and deciding what to explore next.

The research is organized as a tree of questions rooted at the original question. Questions have been answered in waves. After each wave, you decide how to use the next wave's budget.

You can:
1. ADD NEW QUESTIONS: New questions under any existing node (new angles, follow-ups to side findings, gaps you noticed)
2. DECOMPOSE DEEPER: Take an existing solved question whose answer is shallow or incomplete, and break it into sub-questions to get more depth

Solver context (shapes how narrow each question must be):
- Each new question or sub-question you emit will be solved by a SINGLE-CALL web-search agent that runs only a handful of searches and synthesizes once — NOT a multi-step research loop.
- Every question must therefore be narrow enough to be answered from roughly one to two targeted web searches.
- Target ONE entity + ONE specific attribute / fact / metric / time-window per question. Good: "What was Brooklinen's reported 2023 annual revenue?" Bad: "What is Brooklinen's financial profile and growth trajectory?"
- If a candidate question bundles multiple independent facts ("describe X AND how it compares to Y AND its implications for Z"), split it — one question per fact, using the wave_budget for the additional pieces.

Rules:
- You have a remaining budget of {wave_budget} questions across all future waves (including this one)
- Use as many as you think are needed right now — you don't have to use all of them. Remaining budget carries over to the next wave.
- But don't hold back on good questions just to save budget — if you see important gaps, fill them now
- The total count of new questions + sub-questions must not exceed {wave_budget}
- Each question must be self-contained and independently answerable (no pronouns or vague references)
- Each question must be narrow enough for a single-call web-search agent (see Solver context above) — if answering it would require multiple distinct lines of investigation, split it further across the wave_budget
- Explicitly name the product, entity, and evidence target inside each question
- Prioritize questions motivated by concrete findings or side findings, not speculation
- When decomposing deeper, the sub-questions should cover what the original answer was missing, and each sub-question must itself satisfy the single-call-agent granularity bar
- Output valid JSON only"""

        history_section = ""
        if history_text:
            history_section = f"""
## Prior Wave Reflections
{history_text}
"""

        craft_section = ""
        if (self.long_term_memory or "").strip():
            craft_section = f"""
## Craft Knowledge (learnings from past research about what makes good research)
{self.long_term_memory}

Use this to identify blind spots — are there important dimensions this craft knowledge suggests that haven't been explored yet?
"""

        prompt = f"""## Research Goal
{original_question}

## Current Tree Structure
{tree_viz}

## Progress: Wave {wave_idx}/{total_waves - 1} (waves remaining: {total_waves - wave_idx - 1})
{history_section}{craft_section}
## Solved Questions & Answers
{solved_summary}

## Side Findings (notable things discovered that aren't directly relevant to the solved questions)
{side_findings_text}

## Remaining Budget: {wave_budget} questions (across this and future waves)

Based on what you've learned so far, decide which questions to explore next. Use as many of the {wave_budget} remaining as you need — don't hold back on good questions, but don't waste budget on low-value ones either.
Consider:
- Are there important angles or dimensions not yet covered?
- Did any side findings reveal something worth pursuing?
- Were any answers shallow or incomplete and need deeper decomposition?
- Are there gaps in the information that would strengthen the final synthesis?

Respond with JSON:
{{
    "reasoning": "brief explanation of your allocation decisions",
    "new_questions": [
        {{"question": "full self-contained question text", "parent": "exact parent question text"}},
        ...
    ],
    "decompose_deeper": [
        {{"node": "exact text of existing solved question to decompose", "sub_questions": ["sub-q1", "sub-q2"]}},
        ...
    ]
}}"""

        print(f"  [ITERATIVE REFLECT] Sending reflection prompt to LLM...")
        print(f"  [ITERATIVE REFLECT] Input: {len(solved_qas)} solved QAs, {len(side_findings)} side findings, budget={wave_budget}")
        self.cost_counters["llm_calls"].setdefault("reflection", 0)
        self.cost_counters["llm_calls"]["reflection"] += 1
        self.cost_counters["total_llm_calls"] += 1
        response = self.actor.call(
            [{"role": "user", "content": prompt}],
            system_prompt=system_prompt,
            thinking=True,
            timeout=90,
            max_retries=2,
        )
        response_text = response.get("message") or response.get("full_text") or ""
        print(f"  [ITERATIVE REFLECT] Raw LLM response ({len(response_text)} chars):")
        print(f"  {response_text}")

        # Parse JSON
        try:
            json_match = re.search(r'\{.*\}', response_text, re.DOTALL)
            if json_match:
                plan = json.loads(json_match.group())
            else:
                print("[ITERATIVE REFLECT] Could not parse response, generating new root children as fallback")
                return {"reasoning": "parse_failed", "new_questions": [], "decompose_deeper": [], "wave_idx": wave_idx}
        except json.JSONDecodeError:
            print(f"[ITERATIVE REFLECT] JSON parse error, falling back to empty plan")
            return {"reasoning": "parse_failed", "new_questions": [], "decompose_deeper": [], "wave_idx": wave_idx}

        plan.setdefault("reasoning", "")
        plan.setdefault("new_questions", [])
        plan.setdefault("decompose_deeper", [])
        plan["wave_idx"] = wave_idx

        # Normalize new_questions: LLM sometimes returns strings instead of dicts
        normalized_nq = []
        for nq in plan["new_questions"]:
            if isinstance(nq, str):
                normalized_nq.append({"question": nq, "parent": original_question})
            elif isinstance(nq, dict):
                normalized_nq.append(nq)
        plan["new_questions"] = normalized_nq

        # Normalize decompose_deeper: ensure sub_questions is always a list
        for dd in plan["decompose_deeper"]:
            if isinstance(dd.get("sub_questions"), str):
                dd["sub_questions"] = [dd["sub_questions"]]

        # Budget enforcement: cap at remaining budget
        total_requested = len(plan["new_questions"]) + sum(
            len(d.get("sub_questions", [])) for d in plan["decompose_deeper"]
        )
        if total_requested > wave_budget:
            print(f"  [ITERATIVE REFLECT] WARNING: plan requests {total_requested} questions but remaining budget is {wave_budget}, trimming from end")
            # Flatten all questions in order, trim to budget
            budget_left = wave_budget
            trimmed_new = []
            for nq in plan["new_questions"]:
                if budget_left <= 0:
                    break
                trimmed_new.append(nq)
                budget_left -= 1
            trimmed_decompose = []
            for d in plan["decompose_deeper"]:
                if budget_left <= 0:
                    break
                subs = d.get("sub_questions", [])
                if len(subs) <= budget_left:
                    trimmed_decompose.append(d)
                    budget_left -= len(subs)
                elif budget_left > 0:
                    d["sub_questions"] = subs[:budget_left]
                    trimmed_decompose.append(d)
                    budget_left = 0
            plan["new_questions"] = trimmed_new
            plan["decompose_deeper"] = trimmed_decompose

        # Log the plan
        print(f"\n  [ITERATIVE REFLECT] === Reflection Plan (Wave {wave_idx}) ===")
        print(f"  [ITERATIVE REFLECT] Reasoning: {plan['reasoning']}")
        if plan["new_questions"]:
            print(f"  [ITERATIVE REFLECT] NEW QUESTIONS ({len(plan['new_questions'])}):")
            for nq in plan["new_questions"]:
                print(f"    + {nq.get('question', '?')} (under: {nq.get('parent', '?')})")
        if plan["decompose_deeper"]:
            print(f"  [ITERATIVE REFLECT] DECOMPOSE DEEPER ({len(plan['decompose_deeper'])}):")
            for dd in plan["decompose_deeper"]:
                print(f"    ↓ {dd.get('node', '?')} → {dd.get('sub_questions', [])}")
        if not plan["new_questions"] and not plan["decompose_deeper"]:
            print(f"  [ITERATIVE REFLECT] No new questions or decompositions planned")
        print(f"  [ITERATIVE REFLECT] === End Reflection Plan ===\n")

        return plan

    def _apply_iterative_plan(self, plan: dict, original_question: str) -> list[str]:
        """Apply an iterative reflection plan to the tree. Returns list of new questions to solve."""
        wave_questions = []

        # Handle new questions
        for nq in plan.get("new_questions", []):
            question = nq.get("question")
            parent = nq.get("parent")
            if not question or not parent:
                continue
            if parent not in self.question_reverse_tree:
                # Default to root if parent not found
                print(f"  [ITERATIVE] Parent '{parent[:60]}' not found, adding under root")
                parent = original_question
            self.question_reverse_tree.setdefault(parent, []).append(question)
            wave_questions.append(question)
            self.reflection_log.append({"action": "add", "question": question, "parent": parent})
            print(f"  [ITERATIVE] Added: {question[:80]} (under: {parent[:60]})")

        # Handle decompose_deeper
        for dd in plan.get("decompose_deeper", []):
            node = dd.get("node")
            sub_questions = dd.get("sub_questions", [])
            if not node or not sub_questions:
                continue
            if node not in self.answer_dict:
                print(f"  [ITERATIVE] SKIP decompose (node not solved): {node[:80]}")
                continue
            # Invalidate existing answer — will be re-synthesized later
            self.answer_dict.pop(node, None)
            # Add sub-questions as children
            self.question_reverse_tree.setdefault(node, []).extend(sub_questions)
            wave_questions.extend(sub_questions)
            self.reflection_log.append({
                "action": "decompose_deeper", "node": node,
                "sub_questions": sub_questions,
            })
            print(f"  [ITERATIVE] Decomposed: {node[:80]} → {len(sub_questions)} sub-questions")

        # Cycle detection
        for parent, children in self.question_reverse_tree.items():
            if parent in children:
                print(f"  [ITERATIVE] WARNING: cycle detected! '{parent[:60]}' is its own child — removing")
                children.remove(parent)

        # Print tree after changes
        print(f"  [ITERATIVE] Tree after applying plan:")
        self.print_question_tree()

        return wave_questions

    def _solve_leaf_with_agent_search(self, question: str) -> Optional[tuple]:
        """[FAST] Single-call leaf solver using Azure Agents + Bing grounding.

        Replaces the multi-step ReAct loop with one async agent call that does
        search + scrape + synthesis internally. Returns (answer, critique=None)
        to match get_answer()'s signature, or None on hard failure.
        """
        from azure_bing_search import execute_web_search_sync

        meta = self._ensure_question_metadata(question)

        # Compose a minimal, directed prompt. End date constraint protects against leakage.
        date_clause = ""
        if self.search_end_date:
            date_clause = (
                f"\n\nDate constraint: ONLY use sources published on or before "
                f"{self.search_end_date}. Disregard newer pages."
            )

        citation_accuracy_clause = (
            "\n\nSource-accuracy rules (strict — follow every one):\n"
            "1. ENTITY-SPECIFIC vs GENERAL: For every factual claim, clearly distinguish "
            "whether the source is entity-specific (the named organization itself said, "
            "reported, or did this — e.g. their press release, official website, earnings "
            "call, annual report, official blog) or a general industry/trend source "
            "(e.g. a market-research article, a vendor blog, a roundup piece). "
            "If the source is general/industry, you MUST label the claim explicitly, "
            "e.g. 'Industry sources suggest universities generally face X; this has not "
            "been confirmed as a stated priority by [entity].' "
            "Never present an industry-trend claim as if the named entity acknowledged it.\n"
            "2. NO CASE-STUDY MISATTRIBUTION: If a source is a case study or vendor story "
            "showing that Company A (solver/vendor) solved a problem for Company B (client), "
            "do NOT attribute that pain point to Company A — A is the solver, not the "
            "sufferer. Attribute the pain point only to Company B (the client who had it). "
            "Separately, do not generalize Company B's pain point to other organizations "
            "(e.g. ASU) unless those organizations are explicitly named in the source.\n"
            "3. VERIFY THE SUBJECT: Before citing a source to support a claim about a "
            "specific organization, confirm the source actually discusses that organization "
            "— not just the same industry or a similar organization. If the source is only "
            "tangentially related, say so explicitly rather than presenting it as direct evidence.\n"
            "4. LABEL INFERENCES: If you are drawing a reasonable inference "
            "(e.g., 'given ASU's scale, it likely faces X'), label it as an inference, "
            "not a cited fact."
        )

        agent_query = (
            f"Research the following question thoroughly using web search and provide "
            f"a detailed, well-organized answer with inline citations and a Sources list "
            f"at the end.{date_clause}"
            f"{citation_accuracy_clause}\n\n"
            f"Question: {question}"
        )

        start = datetime.now()
        try:
            result = execute_web_search_sync(agent_query, timeout=180.0)
        except Exception as exc:
            print(f"  [agent_search] Hard error on '{question[:80]}': {exc}")
            return None

        elapsed = (datetime.now() - start).total_seconds()
        answer = (result.get("answer") or "").strip()
        urls = result.get("urls") or []
        sources = result.get("sources") or []
        err = result.get("error")

        self.cost_counters["llm_calls"].setdefault("agent_search", 0)
        self.cost_counters["llm_calls"]["agent_search"] += 1
        self.cost_counters["total_llm_calls"] += 1
        self.cost_counters["total_search_queries"] += 1
        self.cost_counters["total_urls_scraped"] += len(urls)

        # Record in metadata for parity with ReAct path (urls feed _final_synthesis citations).
        with self.lock:
            for url_str in urls:
                if url_str and url_str not in meta.get("urls_scraped", []):
                    meta.setdefault("urls_scraped", []).append(url_str)
                    normalized = self._normalize_result_url(url_str)
                    if normalized:
                        meta.setdefault("normalized_urls_scraped", []).append(normalized)
            meta["search_queries_used"].append(question)
            meta["answer"] = answer
            meta["answer_source"] = "agent_search"
            meta.setdefault("search_events", []).append({
                "query": question,
                "node_question": question,
                "urls_scraped": list(urls),
                "num_urls_scraped": len(urls),
                "observation": answer[:4000],
                "search_error": err,
                "had_useful_content": bool(answer) and not err,
                "had_relevant_content": bool(answer) and not err,
                "event_type": "agent_search",
                "elapsed_s": result.get("elapsed_s"),
                "num_sources": len(sources),
            })

        if err:
            print(f"  [agent_search] '{question[:80]}' returned error after {elapsed:.1f}s: {err}")
            if not answer:
                return None

        print(f"  [agent_search] '{question[:80]}' done in {elapsed:.1f}s, {len(urls)} urls")
        return (answer, None)

    def _build_prior_wave_qa_block(self, current_question: str, per_answer_chars: int = 800) -> str:
        """[FAST] Compact block of all solved QAs (excluding current question and its tree-children,
        which are already shown in child_context_block). Replaces SEARCH_MEMORY recall."""
        children = set(self.question_reverse_tree.get(current_question, []) or [])
        with self.lock:
            entries = [
                (q, ans) for q, (ans, _crit) in self.answer_dict.items()
                if q != current_question and q not in children and ans
            ]
        if not entries:
            return "Prior solved questions in this run: (none yet)"

        lines = ["Prior solved questions in this run (treat as trusted known facts; do not re-search if covered here):"]
        for q, ans in entries:
            ans_preview = (ans or "").strip()
            if len(ans_preview) > per_answer_chars:
                ans_preview = ans_preview[:per_answer_chars] + "…"
            lines.append(f"\nQ: {q}\nA: {ans_preview}")
        return "\n".join(lines)

    def _final_synthesis(self, original_question: str, solved_qas: list[tuple[str, str]]) -> str:
        """[FAST] Single-call synthesis: collapse all solved QAs into one final answer for the root.
        Replaces the bottom-up ReAct synthesis (_iterative_synthesize) with one LLM call."""
        if not solved_qas:
            print("  [FAST SYNTHESIS] No solved QAs — nothing to synthesize.")
            self.answer_dict[original_question] = ("", None)
            return ""

        qa_block = "\n\n".join(
            f"Q: {q}\nA: {a}" for q, a in solved_qas if a
        )

        # Collect citation URLs from leaf metadata so _add_citations_posthoc can re-cite at root.
        allowed_urls: list[str] = []
        source_material_parts: list[str] = []
        for q, _a in solved_qas:
            meta = self.question_metadata.get(q, {}) or {}
            allowed_urls.extend(meta.get("urls_scraped", []) or [])
            allowed_urls.extend(meta.get("normalized_urls_scraped", []) or [])
            for event in meta.get("search_events", []) or []:
                if not event.get("had_useful_content"):
                    continue
                obs = event.get("observation", "")
                urls = event.get("urls_scraped", [])
                if obs and urls:
                    source_material_parts.append(f"URLs: {', '.join(urls)}\nContent:\n{obs}")
        # Dedup, preserve order
        allowed_urls = list(dict.fromkeys(u for u in allowed_urls if u))
        source_material = "\n\n---\n\n".join(source_material_parts)

        # Build citation instructions for synthesis prompt
        if self.citation_mode == "adhoc" and allowed_urls:
            url_list = "\n".join(f"  {url}" for url in allowed_urls)
            citation_rules = f"""
Citation rules (apply during writing — do NOT add a Sources section at the end):
- Cite inline using Markdown hyperlink format immediately after the supported claim:
    ([Concise Label](https://url))
- The label must be a concise 3–6 word human-readable description of what the source IS,
  derived from the source content you have seen in the research findings — NOT the URL domain or path.
  Good examples: "Apollo FY26 Annual Results", "Adobe Dräger Case Study", "OX.DH NHS Consent Case",
  "Adobe HIPAA Guidance", "Kofax Inselspital Case Study", "Pfeiffer ROI Benchmark".
  Bad examples: "www.adobe.com — hipaa ready.html", "business.adobe.com — drager case study.html".
- Multiple citations: ([Label A](url_a), [Label B](url_b))
- Only cite from the verified URL list below. Do not invent URLs.

Pain point citation rule (IMPORTANT):
- For the Customer Pain Points section specifically: only cite from the TARGET CUSTOMER's own
  public disclosures — annual reports, earnings calls, press releases, news articles, executive
  interviews, or job postings that reveal technology gaps.
- Do NOT cite generic industry reports (CSA, Gartner, IDC, etc.) or vendor product pages as
  evidence of the specific customer's pain points.
- If no customer-specific source exists for a pain point, write [Inferred from X] where X
  describes the actual basis of the inference (e.g. "Inferred from Apollo's EMR modernization
  context", "Inferred from comparable hospital deployments", "Inferred from Apollo's scale and
  multi-site operations") — never force a generic citation and never use a vague label like
  "Inferred from sector norms".

Verified sources (URLs you may cite):
{url_list}"""
        else:
            citation_rules = "6. Do NOT add a \"Sources\" or citations section here — citations will be added in a separate step."

        system_prompt = f"""You are synthesizing a final research report from a set of sub-question / answer pairs.

Rules:
1. Use ONLY the information in the provided Q&A pairs. Do not invent facts.
2. Organize the answer logically and cover all relevant angles the Q&As reveal.
3. Preserve concrete facts, metrics, examples, quotes, and qualifiers from the sub-answers.
4. Resolve overlapping content into a coherent narrative — do not just concatenate sub-answers.
5. If the sub-answers disagree or leave a gap, acknowledge it briefly rather than glossing over it.
{citation_rules}
7. Write in the tone of a thorough analyst report, not a chat reply."""

        user_prompt = f"""Root question:
{original_question}

Sub-question research findings ({len(solved_qas)} solved):
{qa_block}

Write the final comprehensive answer to the root question, grounded entirely in the findings above."""

        self.cost_counters["llm_calls"].setdefault("answer_synthesis", 0)
        self.cost_counters["llm_calls"]["answer_synthesis"] += 1
        self.cost_counters["total_llm_calls"] += 1

        print(f"  [FAST SYNTHESIS] Single-call synthesis over {len(solved_qas)} QAs "
              f"(qa_block={len(qa_block)} chars, allowed_urls={len(allowed_urls)})")
        final = self.actor.call(
            [{"role": "user", "content": user_prompt}],
            system_prompt=system_prompt,
            thinking=False,
            reasoning_effort="low",
            timeout=300,
            max_retries=2,
        )["full_text"] or ""

        # Post-hoc citation pass only for posthoc mode (adhoc already cited inline above)
        if self.citation_mode == "posthoc" and allowed_urls:
            try:
                final = self._add_citations_posthoc(final, allowed_urls, original_question, source_material)
            except Exception as exc:
                print(f"  [FAST SYNTHESIS] Citation step failed: {exc}; using uncited answer.")

        self.answer_dict[original_question] = (final, None)

        # Track in metadata for parity with iterative_synthesize output
        meta = self._ensure_question_metadata(original_question, level=0, node_type="root")
        meta["answer"] = final
        meta["answer_source"] = "fast_final_synthesis"
        meta["urls_scraped"] = list(dict.fromkeys((meta.get("urls_scraped") or []) + allowed_urls))

        return final

    def _solve_wave(self, wave_questions: list[str], wave_label: str = "") -> list[tuple[str, str]]:
        """Solve a batch of questions in parallel (all treated as leaf nodes)."""
        print(f"\n  [SOLVE {wave_label}] Solving {len(wave_questions)} questions in parallel:")
        for i, q in enumerate(wave_questions, 1):
            print(f"    {i}. {q}")
        print()

        # Compute real level for each question from the current tree state
        level_map = {
            q: lvl
            for lvl, qs in self.nodes_by_level(self.question_reverse_tree, self.current_root_question).items()
            for q in qs
        }

        for q in wave_questions:
            real_level = level_map.get(q, 1)
            self._ensure_question_metadata(q, level=real_level, node_type="leaf")

        def _solve_node(node):
            real_level = level_map.get(node, 1)
            if self.leaf_solver == "agent_search":
                return node, self._solve_leaf_with_agent_search(node)
            if self.leaf_solver == "levelwise":
                return node, self._solve_node_levelwise(node, node_type="leaf", level=real_level)
            return node, self.get_answer(node, original_question=node, max_steps=self.max_agent_steps)

        # Pass level=None so _solve_level_standard doesn't overwrite the per-question levels we set above
        results = self._solve_level_standard(wave_questions, level=None, solve_fn=_solve_node)

        # Print results summary
        print(f"\n  [SOLVE {wave_label}] Results ({len(results)}/{len(wave_questions)} solved):")
        for q, a in results:
            ans_preview = (a or "")[:200].replace("\n", " ")
            meta = self.question_metadata.get(q, {})
            attempts = meta.get("attempt_count", 1)
            side_count = len(meta.get("side_findings", []))
            print(f"    ✓ Q: {q[:80]}")
            print(f"      A: {ans_preview}...")
            print(f"      (attempts={attempts}, side_findings={side_count})")
        failed = set(wave_questions) - {q for q, _ in results}
        for q in failed:
            print(f"    ✗ FAILED: {q[:80]}")
        print()

        return results

    def _iterative_synthesize(self, original_question: str):
        """Bottom-up synthesis after all waves. Re-synthesizes decomposed parents and root."""
        levels = self.nodes_by_level(self.question_reverse_tree, original_question)
        if not levels:
            print("  [SYNTHESIS] No levels found in tree, skipping synthesis")
            return
        deepest_level = max(levels.keys())

        # Print what needs synthesis
        print(f"  [SYNTHESIS] Tree has {deepest_level + 1} levels. Scanning for nodes needing synthesis...")
        for level in range(deepest_level, -1, -1):
            for node in levels.get(level, []):
                children = self.question_reverse_tree.get(node, [])
                has_answer = node in self.answer_dict
                if children:
                    status = "SOLVED" if has_answer else "NEEDS SYNTHESIS"
                    child_status = ", ".join(
                        f"{'✓' if c in self.answer_dict else '?'} {c[:50]}"
                        for c in children
                    )
                    print(f"    L{level} [{status}] {node[:70]}")
                    print(f"         children: [{child_status}]")

        for level in range(deepest_level, -1, -1):
            nodes_to_synthesize = []
            for node in levels.get(level, []):
                children = self.question_reverse_tree.get(node, [])
                if children and node not in self.answer_dict:
                    nodes_to_synthesize.append(node)

            if not nodes_to_synthesize:
                continue

            print(f"\n  [SYNTHESIS] === Synthesizing level {level} ({len(nodes_to_synthesize)} nodes) ===")
            for node in nodes_to_synthesize:
                children = self.question_reverse_tree.get(node, [])
                node_type = self._node_type_for_level(node, level)
                print(f"    Synthesizing ({node_type}): {node[:80]}")
                print(f"      From {len(children)} children: {[c[:50] for c in children]}")
                self._ensure_question_metadata(node, level=level, node_type=node_type)

            def _synth_node(node, _level=level):
                return node, self.get_answer(node, original_question=node, max_steps=self.max_agent_steps)

            synth_results = self._solve_level_standard(nodes_to_synthesize, level, _synth_node)

            for q, a in synth_results:
                ans_preview = (a or "")[:300].replace("\n", " ")
                print(f"    [SYNTHESIS RESULT] {q[:70]}")
                print(f"      → {ans_preview}...")

    def _solve_iterative_decompose(self, original_question: str):
        """Main orchestrator for iterative decomposition solver mode."""
        # ── Craft check: if exploration enabled and memory is empty, learn the craft first ──
        if self.enable_exploration and self.exploration_budget > 0 and not (self.long_term_memory or "").strip():
            print(f"\n{'='*80}")
            print(f"  CRAFT CHECK — Memory is empty, exploring to learn the craft first...")
            print(f"{'='*80}")
            self._explore_for_caches(original_question)
            print(f"  [CRAFT CHECK] Exploration complete. Craft knowledge: {len(self.long_term_memory)} chars")
        elif (self.long_term_memory or "").strip():
            print(f"\n  [CRAFT CHECK] Memory already has {len(self.long_term_memory)} chars — skipping exploration")

        num_waves = self.num_reflection_checkpoints + 1
        total_budget = self.question_budget
        # Wave 1 budget: explicit if set, otherwise even share
        initial_wave_budget = self.initial_wave_budget if self.initial_wave_budget is not None else total_budget // num_waves
        initial_wave_budget = min(initial_wave_budget, total_budget)  # can't exceed total
        remaining_budget = total_budget - initial_wave_budget

        print(f"\n{'='*80}")
        print(f"  ITERATIVE DECOMPOSE SOLVER")
        print(f"  Question: {original_question}")
        print(f"  Total budget: {total_budget} questions")
        print(f"  Waves: {num_waves} (= {self.num_reflection_checkpoints} reflection checkpoints + 1)")
        print(f"  Wave 1 budget: {initial_wave_budget}{' (hardcoded)' if self.initial_wave_budget is not None else ' (auto)'} | Remaining pool for waves 2+: {remaining_budget}")
        print(f"{'='*80}\n")

        all_solved_qas = []
        reflection_history = []
        total_questions_asked = 0

        for wave_idx in range(num_waves):
            is_last = (wave_idx == num_waves - 1)
            wave_start = datetime.now()

            if wave_idx == 0:
                wave_budget = initial_wave_budget
            else:
                wave_budget = remaining_budget  # LLM decides how many to use (up to this)

            print(f"\n{'─'*70}")
            print(f"  WAVE {wave_idx + 1}/{num_waves} | remaining budget={wave_budget} | "
                  f"total solved so far={len(all_solved_qas)}/{total_questions_asked}")
            if is_last:
                print(f"  (final wave — no reflection after this)")
            print(f"{'─'*70}")

            if wave_budget <= 0:
                print(f"  [WAVE {wave_idx + 1}] Budget exhausted, ending early")
                break

            if wave_idx == 0:
                wave_questions = self._iterative_initial_decompose(original_question, wave_budget)
            else:
                # Collect side findings from all solved questions so far
                print(f"\n  [REFLECTION {wave_idx}] Gathering context for reflection...")
                side_findings = self._collect_side_findings([q for q, _ in all_solved_qas])

                print(f"  [REFLECTION {wave_idx}] Context summary:")
                print(f"    Solved QAs: {len(all_solved_qas)}")
                print(f"    Side findings: {len(side_findings)}")
                print(f"    Reflection history entries: {len(reflection_history)}")
                print(f"    Scratchpad size: {len(self.scratchpad)} chars")
                print(f"    Remaining budget: {remaining_budget} (waves left including this: {num_waves - wave_idx})")

                plan = self._iterative_reflect_and_plan(
                    original_question, all_solved_qas, side_findings,
                    remaining_budget, wave_idx, num_waves, reflection_history,
                )
                reflection_history.append(plan)
                wave_questions = self._apply_iterative_plan(plan, original_question)

            if not wave_questions:
                print(f"  [WAVE {wave_idx + 1}] No questions generated, ending early")
                break

            total_questions_asked += len(wave_questions)
            if wave_idx > 0:
                remaining_budget -= len(wave_questions)

            # Solve this wave
            wave_qas = self._solve_wave(wave_questions, wave_label=f"WAVE {wave_idx + 1}")
            all_solved_qas.extend(wave_qas)

            wave_duration = (datetime.now() - wave_start).total_seconds()
            wave_side = sum(
                len(self.question_metadata.get(q, {}).get("side_findings", []))
                for q in wave_questions
            )

            print(f"\n  [WAVE {wave_idx + 1} SUMMARY]")
            print(f"    Duration: {wave_duration:.1f}s")
            print(f"    Questions asked: {len(wave_questions)}")
            print(f"    Successfully solved: {len(wave_qas)}")
            print(f"    New side findings this wave: {wave_side}")
            print(f"    Running total: {len(all_solved_qas)} solved, {total_questions_asked} asked")
            print(f"    Remaining budget: {remaining_budget}")
            print(f"    Scratchpad size: {len(self.scratchpad)} chars")

            if self._run_dir:
                self._save_checkpoint()

        # Final summary before synthesis
        total_side_findings = sum(
            len(self.question_metadata.get(q, {}).get("side_findings", []))
            for q, _ in all_solved_qas
        )
        print(f"\n{'='*80}")
        print(f"  ALL WAVES COMPLETE")
        print(f"  Total questions asked: {total_questions_asked}")
        print(f"  Total solved: {len(all_solved_qas)}")
        print(f"  Total side findings: {total_side_findings}")
        print(f"  Budget used: {total_questions_asked}/{total_budget}")
        print(f"  Tree nodes: {sum(len(ch) for ch in self.question_reverse_tree.values())}")
        print(f"  Reflection actions: {len(self.reflection_log)}")
        print(f"{'='*80}")

        # Print full tree state before synthesis
        print(f"\n  [FINAL TREE before synthesis]")
        self.print_question_tree()

        # [FAST] Replace bottom-up ReAct-based synthesis with a single-call synthesis
        # over all solved QAs. Eliminates per-parent ReAct loops at synthesis time.
        print(f"\n{'─'*70}")
        print(f"  FAST FINAL SYNTHESIS (single LLM call over all solved QAs)")
        print(f"{'─'*70}")
        self._final_synthesis(original_question, all_solved_qas)

        # Print final reflection log
        if self.reflection_log:
            print(f"\n  [REFLECTION LOG] ({len(self.reflection_log)} total actions):")
            for i, entry in enumerate(self.reflection_log, 1):
                action = entry.get("action", "?")
                if action == "add":
                    print(f"    {i}. ADD: {entry.get('question', '?')[:70]}")
                    print(f"       under: {entry.get('parent', '?')[:70]}")
                elif action == "decompose_deeper":
                    print(f"    {i}. DECOMPOSE: {entry.get('node', '?')[:70]}")
                    for sq in entry.get("sub_questions", []):
                        print(f"       → {sq[:70]}")
                else:
                    print(f"    {i}. {entry}")

        return self._finalize_solve_run(original_question)

    def _solve_simple_retry(self, levels, original_question):
        deepest_level = max(levels.keys()) if levels else 0

        for level in range(deepest_level, -1, -1):
            fresh_levels = self.nodes_by_level(self.question_reverse_tree, original_question)
            nodes_at_level = [node for node in fresh_levels.get(level, []) if node not in self.answer_dict]
            print(f"\n[INFO] === Processing level {level} ({len(nodes_at_level)} nodes) ===")

            if not nodes_at_level:
                continue

            def _solve_node(node, _level=level):
                node_type = self._node_type_for_level(node, _level)
                return node, self._solve_node_simple_retry(node, node_type=node_type, level=_level)

            use_reflection = (
                self.enable_reflection
                and level == deepest_level
                and len(nodes_at_level) > self.num_reflection_checkpoints + 1
            )

            if use_reflection:
                self._solve_level_with_reflection(nodes_at_level, level, original_question, _solve_node)
            else:
                self._solve_level_standard(nodes_at_level, level, _solve_node)

        return self._finalize_solve_run(original_question)

    def _solve_react_legacy(self, levels, original_question):
        deepest_level = max(levels.keys()) if levels else 0

        for level in range(deepest_level, -1, -1):
            nodes_at_level = levels.get(level, [])
            print(f"\n[INFO] === Processing level {level} ({len(nodes_at_level)} nodes) ===")

            def _solve_node(node, ntype, lvl):
                result = self._get_answer_with_scratchpad(node, node_type=ntype, level=lvl)
                return node, result

            for node in nodes_at_level:
                children = self.question_reverse_tree.get(node, [])
                node_type = self._node_type_for_level(node, level)

                if not children:
                    if node not in self.answer_dict:
                        pbar_leaf = tqdm(total=1, desc=f"  L{level} solving leaf '{node}'", leave=True)
                        result = self._get_answer_with_scratchpad(node, node_type=node_type, level=level)
                        if result:
                            answer, critique = result
                            self.answer_dict[node] = (answer, critique)
                            self._update_scratchpad(node, answer)
                            self._update_critique_scratchpad(node, answer)
                            pbar_leaf.set_postfix({"status": "✓"})
                        else:
                            pbar_leaf.set_postfix({"status": "✗"})
                        pbar_leaf.update(1)
                        pbar_leaf.close()
                    continue

                unsolved_children = [child for child in children if child not in self.answer_dict]
                if unsolved_children:
                    solved_count = 0
                    failed_count = 0
                    completed_qa_pairs = []
                    pbar = tqdm(
                        total=len(unsolved_children),
                        desc=f"  L{level} solving children of '{node}'",
                        leave=True,
                    )
                    with ThreadPoolExecutor(max_workers=min(self.max_workers, len(unsolved_children))) as pool:
                        futures = {
                            pool.submit(_solve_node, child, "child", level + 1): child
                            for child in unsolved_children
                        }
                        for future in as_completed(futures):
                            child = futures[future]
                            try:
                                _, result = future.result()
                                if result:
                                    answer, critique = result
                                    self.answer_dict[child] = (answer, critique)
                                    completed_qa_pairs.append((child, answer))
                                    self._update_critique_scratchpad(child, answer)
                                    solved_count += 1
                                else:
                                    failed_count += 1
                            except Exception:
                                failed_count += 1
                            pbar.set_postfix({"✓": solved_count, "✗": failed_count})
                            pbar.update(1)
                    pbar.close()

                    if completed_qa_pairs:
                        chunk_size = 2
                        total_chunks = (len(completed_qa_pairs) + chunk_size - 1) // chunk_size
                        for idx in range(0, len(completed_qa_pairs), chunk_size):
                            chunk = completed_qa_pairs[idx:idx + chunk_size]
                            chunk_num = idx // chunk_size + 1
                            print(
                                f"  [Scratchpad] Batch {chunk_num}/{total_chunks} "
                                f"({len(chunk)} QAs, scratchpad={len(self.scratchpad)} chars)"
                            )
                            self._batch_update_scratchpad(chunk)
                        print(f"  [Scratchpad] Done. Final size: {len(self.scratchpad)} chars")

                    if self._run_dir:
                        self._save_checkpoint()

                pbar_parent = tqdm(total=1, desc=f"  L{level} solving parent '{node}'", leave=True)
                result = self._get_answer_with_scratchpad(node, node_type=node_type, level=level)
                if result:
                    answer, critique = result
                    self.answer_dict[node] = (answer, critique)
                    self._update_scratchpad(node, answer)
                    self._update_critique_scratchpad(node, answer)
                    pbar_parent.set_postfix({"status": "✓"})
                else:
                    pbar_parent.set_postfix({"status": "✗"})
                pbar_parent.update(1)
                pbar_parent.close()

                if self._run_dir:
                    self._save_checkpoint()

        return self._finalize_solve_run(original_question)

    def _solve_react_levelwise(self, levels, original_question):
        deepest_level = max(levels.keys()) if levels else 0

        for level in range(deepest_level, -1, -1):
            fresh_levels = self.nodes_by_level(self.question_reverse_tree, original_question)
            nodes_at_level = [node for node in fresh_levels.get(level, []) if node not in self.answer_dict]
            print(f"\n[INFO] === Processing level {level} ({len(nodes_at_level)} nodes) ===")

            if not nodes_at_level:
                continue

            def _solve_node(node, _level=level):
                node_type = self._node_type_for_level(node, _level)
                return node, self._get_answer_with_scratchpad(node, node_type=node_type, level=_level)

            use_reflection = (
                self.enable_reflection
                and level == deepest_level
                and len(nodes_at_level) > self.num_reflection_checkpoints + 1
            )

            if use_reflection:
                self._solve_level_with_reflection(nodes_at_level, level, original_question, _solve_node)
            else:
                self._solve_level_standard(nodes_at_level, level, _solve_node)

        return self._finalize_solve_run(original_question)

    def solve(self, original_question, max_depth, end_date=None):
        """
        Pipeline:
          1. Decompose the question into a reverse tree of sub-questions (top-down).
          2. Solve bottom-up from the deepest level to the root.
             - `react_levelwise`: use the older ReAct node solver, but solve every node at a level in parallel.
             - `levelwise_retry`: use the newer bounded retry node solver, with levelwise parallelism.
             - `simple_retry`: generate one query, scrape top search results, synthesize once, judge, and retry.
             - `react_legacy`: preserve the older sibling-by-sibling ReAct scheduler.
          3. Every answer is judged by the critique model.

        Args:
            end_date: Cutoff date for web search results (prevents data leakage).
        """
        _solve_start = datetime.now()
        self.reset()
        self.search_end_date = end_date
        self.current_root_question = original_question

        # ── Iterative decompose: skip upfront tree build ──
        if self.solver_mode == "iterative_decompose":
            print("[INFO] Solving question (iterative decompose):", original_question)
            self.question_reverse_tree[original_question] = []
            if self.output_dir:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                clean_q = re.sub(r'[^\w\s-]', '', original_question).strip().replace(' ', '_')[:100]
                self._run_dir = os.path.join(self.output_dir, f"{clean_q}_{timestamp}")
                os.makedirs(self._run_dir, exist_ok=True)
            else:
                self._run_dir = None
            self._solve_start_time = _solve_start
            return self._solve_iterative_decompose(original_question)

        # ── Step 1: build the question tree ──
        print("[INFO] Solving question:", original_question)
        print("[INFO] Breaking down question into reverse tree...")
        self.reverse_tree_generate_questions(original_question, max_depth)
        print("[INFO] Question breakdown done.")

        # ── Step 2: collect nodes per level (BFS) ──
        print("[INFO] Number of nodes at each level:")
        levels = self.nodes_by_level(self.question_reverse_tree, original_question)
        # printing tree for better visualization
        self.print_question_tree()

        # Create run output dir at the start (so checkpoints can save mid-run)
        if self.output_dir:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            clean_q = re.sub(r'[^\w\s-]', '', original_question).strip().replace(' ', '_')
            self._run_dir = os.path.join(self.output_dir, f"{clean_q}_{timestamp}")
            os.makedirs(self._run_dir, exist_ok=True)
        else:
            self._run_dir = None

        self._solve_start_time = _solve_start

        if self.solver_mode == "react_levelwise":
            return self._solve_react_levelwise(levels, original_question)
        if self.solver_mode == "react_legacy":
            return self._solve_react_legacy(levels, original_question)
        if self.solver_mode == "levelwise_retry":
            return self._solve_levelwise_retry(levels, original_question)
        if self.solver_mode == "simple_retry":
            return self._solve_simple_retry(levels, original_question)
        raise ValueError(f"Unknown solver_mode: {self.solver_mode}")

    def _save_checkpoint(self):
        """Save current state to run_dir (overwrites previous checkpoint)."""
        if not self._run_dir:
            return
        self._save_to_dir(self._run_dir)

    def _save_run(self, original_question):
        """Final save — same as checkpoint but guaranteed."""
        if not self._run_dir:
            return
        self._save_to_dir(self._run_dir)
        print(f"\n[SAVED] Run artifacts saved to: {self._run_dir}")

    def _save_to_dir(self, run_dir):
        """Save all run artifacts to the given directory."""
        # 1. Scratchpad (short-term)
        with open(os.path.join(run_dir, "scratchpad.txt"), "w") as f:
            f.write(self.scratchpad or "(empty)")

        # 2. Long-term memory
        with open(os.path.join(run_dir, "long_term_memory.txt"), "w") as f:
            f.write(self.long_term_memory or "(empty)")

        # 3. Critique scratchpad
        if self.use_critique_scratchpad:
            with open(os.path.join(run_dir, "critique_scratchpad.txt"), "w") as f:
                f.write(self.scratchpad_critique or "(empty)")

        # 4. Question tree
        with open(os.path.join(run_dir, "question_tree.json"), "w") as f:
            json.dump(self.question_reverse_tree, f, indent=2)

        # 5. All metadata (includes agent_trace, urls, search queries, etc.)
        with open(os.path.join(run_dir, "question_metadata.json"), "w") as f:
            json.dump(self.question_metadata, f, indent=2, default=str)

        with open(os.path.join(run_dir, "decomposition_metadata.json"), "w") as f:
            json.dump(self.decomposition_metadata, f, indent=2, default=str)

        # 6. Cost summary (full computed stats)
        with open(os.path.join(run_dir, "cost_summary.json"), "w") as f:
            json.dump(self.get_usage_stats(), f, indent=2, default=str)

        # 7. Answer dict (question -> answer, with citations)
        answers = {}
        for q, (ans, crit) in self.answer_dict.items():
            meta = self.question_metadata.get(q, {})
            answers[q] = {
                "answer": ans,
                "critique": crit,
                "direct_citations": meta.get("direct_citations", []),
                "all_citations": meta.get("all_citations", []),
            }
        with open(os.path.join(run_dir, "answers.json"), "w") as f:
            json.dump(answers, f, indent=2, default=str)

        # 8. URL cache stats
        with open(os.path.join(run_dir, "url_cache.json"), "w") as f:
            json.dump({"total_cached_urls": len(self.url_cache), "urls": list(self.url_cache.keys())}, f, indent=2)

        with open(os.path.join(run_dir, "solver_config.json"), "w") as f:
            json.dump(
                {
                    "solver_mode": self.solver_mode,
                    "max_attempts": self.max_attempts,
                    "max_workers": self.max_workers,
                    "base_urls": self.base_urls,
                    "child_budget_by_depth": self.child_budget_by_depth,
                },
                f,
                indent=2,
            )

        print(f"\n[SAVED] Run artifacts saved to: {run_dir}")


    def print_cost_summary(self):
        """Print a detailed breakdown of all costs and metadata."""
        c = self.cost_counters
        scratchpad_answered = sum(1 for m in self.question_metadata.values() if m.get("answered_from_scratchpad"))
        child_context_answered = sum(1 for m in self.question_metadata.values() if m.get("answered_from_child_context"))
        web_answered = sum(
            1
            for m in self.question_metadata.values()
            if m.get("answer_source") in {"web_search", "child_context_plus_web", "scratchpad_fallback_plus_web"}
        )
        direct_memory_attribution = sum(
            1 for m in self.question_metadata.values() if m.get("has_direct_memory_attribution")
        )
        direct_child_qa_attribution = sum(
            1 for m in self.question_metadata.values() if m.get("has_direct_child_qa_attribution")
        )
        direct_any_attribution = sum(
            1
            for m in self.question_metadata.values()
            if (m.get("has_direct_memory_attribution") or m.get("has_direct_child_qa_attribution"))
        )
        total_memory_searches = sum(m.get("num_memory_searches", 0) for m in self.question_metadata.values())
        total_memory_hits = sum(m.get("num_memory_hits", 0) for m in self.question_metadata.values())
        total_memory_to_web_attribution = sum(
            m.get("num_memory_to_web_attribution", 0) for m in self.question_metadata.values()
        )
        all_normalized_google_result_urls = []
        all_normalized_scraped_urls = []
        for meta in self.question_metadata.values():
            all_normalized_google_result_urls.extend(meta.get("normalized_google_result_urls", []) or [])
            all_normalized_scraped_urls.extend(meta.get("normalized_urls_scraped", []) or [])
        google_result_url_stats = self._repetition_stats(all_normalized_google_result_urls)
        visited_url_stats = self._repetition_stats(all_normalized_scraped_urls)
        avg_steps = 0
        traces = []
        for meta in self.question_metadata.values():
            trace = meta.get("attempt_trace") or meta.get("agent_trace") or []
            if trace:
                traces.append(trace)
        if traces:
            avg_steps = sum(len(t) for t in traces) / len(traces)
        print(f"\n{'='*60}")
        print(f"  COST & USAGE SUMMARY")
        print(f"{'='*60}")
        if hasattr(self, "solve_duration_seconds") and self.solve_duration_seconds is not None:
            print(f"  Solve duration:           {self.solve_duration_seconds:.1f}s")
        print(f"  Total LLM calls:          {c['total_llm_calls']}")
        print(f"    ├── Decomposition:      {c['llm_calls']['decomposition']}")
        print(f"    ├── Extraction:         {c['llm_calls']['extraction']}")
        print(f"    ├── Agent Reasoning:    {c['llm_calls'].get('agent_reasoning', 0)}")
        print(f"    ├── Node Planning:      {c['llm_calls'].get('node_planning', 0)}")
        print(f"    ├── Query Generation:   {c['llm_calls']['query_generation']}")
        print(f"    ├── Answer Extraction:  {c['llm_calls']['answer_extraction']}")
        print(f"    ├── Answer Synthesis:   {c['llm_calls'].get('answer_synthesis', 0)}")
        print(f"    ├── Critique:           {c['llm_calls']['critique']}")
        print(f"    └── Scratchpad Update:  {c['llm_calls']['scratchpad_update']}")
        print(f"  Direct attribution:       {direct_any_attribution}")
        print(f"    ├── Memory:             {direct_memory_attribution}")
        print(f"    └── Child Q&A:          {direct_child_qa_attribution}")
        print(f"  Total memory searches:    {total_memory_searches}")
        print(f"    ├── With useful hits:   {total_memory_hits}")
        print(f"    └── Memory->web attr:   {total_memory_to_web_attribution}")
        print(f"  Total search queries:     {c['total_search_queries']}")
        print(f"  Total URLs scraped:       {c['total_urls_scraped']}")
        print(f"  Google result URLs seen:  {google_result_url_stats['total']}")
        print(f"    ├── Unique normalized:  {google_result_url_stats['unique']}")
        print(f"    └── Repeated normalized:{google_result_url_stats['repeated_count']}")
        print(f"  Scraped URLs visited:     {visited_url_stats['total']}")
        print(f"    ├── Unique normalized:  {visited_url_stats['unique']}")
        print(f"    └── Repeated normalized:{visited_url_stats['repeated_count']}")
        print(f"  Questions answered:       {len(self.answer_dict)}")
        print(f"    ├── From scratchpad:    {scratchpad_answered}")
        print(f"    ├── From child context: {child_context_answered}")
        print(f"    └── Using web search:   {web_answered}")
        print(f"  Avg agent steps/question: {avg_steps:.1f}")
        print(f"  Questions with metadata:  {len(self.question_metadata)}")
        print(f"  Final scratchpad size:    {len(self.scratchpad)} chars")
        print(f"{'='*60}")

    def get_usage_stats(self) -> dict:
        """Return all cost/usage metrics as a dict (mirrors print_cost_summary)."""
        c = self.cost_counters
        scratchpad_answered = sum(1 for m in self.question_metadata.values() if m.get("answered_from_scratchpad"))
        child_context_answered = sum(1 for m in self.question_metadata.values() if m.get("answered_from_child_context"))
        web_answered = sum(
            1 for m in self.question_metadata.values()
            if m.get("answer_source") in {"web_search", "child_context_plus_web", "scratchpad_fallback_plus_web"}
        )
        direct_memory_attribution = sum(1 for m in self.question_metadata.values() if m.get("has_direct_memory_attribution"))
        direct_child_qa_attribution = sum(1 for m in self.question_metadata.values() if m.get("has_direct_child_qa_attribution"))
        direct_any_attribution = sum(
            1 for m in self.question_metadata.values()
            if (m.get("has_direct_memory_attribution") or m.get("has_direct_child_qa_attribution"))
        )
        total_memory_searches = sum(m.get("num_memory_searches", 0) for m in self.question_metadata.values())
        total_memory_hits = sum(m.get("num_memory_hits", 0) for m in self.question_metadata.values())
        total_memory_to_web_attribution = sum(m.get("num_memory_to_web_attribution", 0) for m in self.question_metadata.values())

        all_normalized_google_result_urls = []
        all_normalized_scraped_urls = []
        for meta in self.question_metadata.values():
            all_normalized_google_result_urls.extend(meta.get("normalized_google_result_urls", []) or [])
            all_normalized_scraped_urls.extend(meta.get("normalized_urls_scraped", []) or [])
        google_stats = self._repetition_stats(all_normalized_google_result_urls)
        scraped_stats = self._repetition_stats(all_normalized_scraped_urls)

        traces = [
            meta.get("attempt_trace") or meta.get("agent_trace") or []
            for meta in self.question_metadata.values()
        ]
        traces = [t for t in traces if t]
        avg_steps = sum(len(t) for t in traces) / len(traces) if traces else 0

        # Breadth = number of direct children of root (wave 1 questions)
        root_children = 0
        for parent, children in self.question_reverse_tree.items():
            if not any(parent in ch for ch in self.question_reverse_tree.values()):
                root_children = len(children)
                break

        return {
            "solve_duration_seconds": getattr(self, "solve_duration_seconds", None),
            "total_llm_calls": c["total_llm_calls"],
            "llm_calls_breakdown": {
                "decomposition": c["llm_calls"].get("decomposition", 0),
                "extraction": c["llm_calls"].get("extraction", 0),
                "agent_reasoning": c["llm_calls"].get("agent_reasoning", 0),
                "node_planning": c["llm_calls"].get("node_planning", 0),
                "query_generation": c["llm_calls"].get("query_generation", 0),
                "answer_extraction": c["llm_calls"].get("answer_extraction", 0),
                "answer_synthesis": c["llm_calls"].get("answer_synthesis", 0),
                "critique": c["llm_calls"].get("critique", 0),
                "scratchpad_update": c["llm_calls"].get("scratchpad_update", 0),
                "reflection": c["llm_calls"].get("reflection", 0),
            },
            "direct_attribution": {
                "total": direct_any_attribution,
                "memory": direct_memory_attribution,
                "child_qa": direct_child_qa_attribution,
            },
            "memory_searches": {
                "total": total_memory_searches,
                "useful_hits": total_memory_hits,
                "memory_to_web_attribution": total_memory_to_web_attribution,
            },
            "num_search_queries": c["total_search_queries"],
            "num_urls_scraped_total": c["total_urls_scraped"],
            "google_result_urls": {
                "total_seen": google_stats["total"],
                "unique_normalized": google_stats["unique"],
                "repeated_normalized": google_stats["repeated_count"],
            },
            "scraped_urls": {
                "total_visited": scraped_stats["total"],
                "unique_normalized": scraped_stats["unique"],
                "repeated_normalized": scraped_stats["repeated_count"],
            },
            "questions_answered": {
                "total": len(self.answer_dict),
                "from_scratchpad": scratchpad_answered,
                "from_child_context": child_context_answered,
                "using_web_search": web_answered,
            },
            "avg_agent_steps_per_question": round(avg_steps, 2),
            "questions_with_metadata": len(self.question_metadata),
            "scratchpad_chars": len(self.scratchpad),
            "breadth": root_children,
            "tree_nodes": sum(len(ch) for ch in self.question_reverse_tree.values()),
            "reflection_actions": len(self.reflection_log),
        }

    def get_question_metadata(self, question: str) -> dict:
        """Get full metadata for a specific question (for backtracking/analysis)."""
        return self.question_metadata.get(question, {})

    def dump_all_metadata(self) -> dict:
        """Dump all metadata and cost counters as a dict (for saving to JSON)."""
        return {
            "solver_mode": self.solver_mode,
            "max_attempts": self.max_attempts,
            "base_urls": self.base_urls,
            "child_budget_by_depth": self.child_budget_by_depth,
            "cost_counters": self.cost_counters,
            "question_metadata": self.question_metadata,
            "decomposition_metadata": self.decomposition_metadata,
            "question_tree": self.question_reverse_tree,
            "final_scratchpad": self.scratchpad,
            "answers": {q: {"answer": a, "critique": c} for q, (a, c) in self.answer_dict.items()},
        }

        
