"""
this will optimize the question tree 
back prop ke liye 
dekhte hai how it shapes out? abhi to hope kam hai

Analyzes a completed run to extract strategy learnings for future decomposition.
Focuses on: redundancy, info gain, generic-ness, self-containedness, coverage, count, answerability.
"""

import json
import pickle
import os
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import defaultdict
from qwen import QwenManager

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover - fallback when tqdm is unavailable
    tqdm = None


SEARCH_QUERY_ANALYSIS_TIMEOUT_SEC = float(
    os.environ.get("SEARCH_QUERY_ANALYSIS_TIMEOUT_SEC", "120")
)


class TreeOptimizer:
    def __init__(self, reverse_tree=None, run_dir: str = None, use_pickle: bool = False, base_urls=None):
        """
        Initialize from a live ReverseTree instance OR a saved run directory.
        
        Args:
            reverse_tree: A ReverseTree instance (after solve has been called)
            run_dir: Path to saved run output dir (alternative to live instance)
            use_pickle: If True, load .pkl files instead of .json (for older runs)
            base_urls: Optional list of OpenAI-compatible LLM base URLs for analysis calls.
        """
        resolved_base_urls = list(base_urls) if base_urls else None

        if reverse_tree is not None:
            self.question_tree = reverse_tree.question_reverse_tree
            self.question_metadata = reverse_tree.question_metadata
            self.answer_dict = reverse_tree.answer_dict
            if resolved_base_urls is None:
                inherited_base_urls = getattr(reverse_tree, "base_urls", None)
                resolved_base_urls = list(inherited_base_urls) if inherited_base_urls else None
        elif run_dir is not None:
            self.answer_dict = {}
            if use_pickle:
                with open(os.path.join(run_dir, "question_reverse_tree.pkl"), "rb") as f:
                    self.question_tree = pickle.load(f)
                with open(os.path.join(run_dir, "question_metadata.pkl"), "rb") as f:
                    self.question_metadata = pickle.load(f)
            else:
                with open(os.path.join(run_dir, "question_tree.json"), "r") as f:
                    self.question_tree = json.load(f)
                with open(os.path.join(run_dir, "question_metadata.json"), "r") as f:
                    self.question_metadata = json.load(f)
                answers_path = os.path.join(run_dir, "answers.json")
                if os.path.exists(answers_path):
                    with open(answers_path, "r") as f:
                        self.answer_dict = json.load(f)
                if resolved_base_urls is None:
                    solver_config_path = os.path.join(run_dir, "solver_config.json")
                    if os.path.exists(solver_config_path):
                        with open(solver_config_path, "r") as f:
                            solver_config = json.load(f)
                        inherited_base_urls = solver_config.get("base_urls")
                        resolved_base_urls = list(inherited_base_urls) if inherited_base_urls else None
        else:
            raise ValueError("Provide either reverse_tree or run_dir")

        self.base_urls = resolved_base_urls
        self.llm = QwenManager(base_urls=self.base_urls)

    def build_coverage_evidence(self):
        """
        Build a single evidence blob from all answered node Q/A pairs.
        Uses answer_dict as the primary source so coverage reflects what the tree
        actually answered, not just what was merged into the scratchpad.
        """
        evidence_blocks = []

        if self.answer_dict:
            for idx, (question, value) in enumerate(self.answer_dict.items(), 1):
                if isinstance(value, dict):
                    answer = value.get("answer")
                elif isinstance(value, (list, tuple)):
                    answer = value[0] if value else None
                else:
                    answer = value

                if not answer:
                    continue

                evidence_blocks.append(
                    f"Node {idx}\n"
                    f"Q: {question}\n"
                    f"A: {answer}"
                )

        if evidence_blocks:
            return "\n\n".join(evidence_blocks)

        # Backward-compatible fallback for older runs that may not have answers.json.
        for idx, (question, meta) in enumerate(self.question_metadata.items(), 1):
            answer = meta.get("answer")
            if not answer:
                continue
            evidence_blocks.append(
                f"Node {idx}\n"
                f"Q: {question}\n"
                f"A: {answer}"
            )

        return "\n\n".join(evidence_blocks)

    def _normalize_search_query(self, query: str) -> str:
        query = (query or "").lower()
        query = re.sub(r"[^\w\s]", " ", query)
        query = re.sub(r"\s+", " ", query)
        return query.strip()

    def _parse_json_object(self, text: str):
        cleaned = (text or "").strip()
        if not cleaned:
            return None
        if cleaned.startswith("```"):
            cleaned = cleaned.split("\n", 1)[1]
            cleaned = cleaned.rsplit("```", 1)[0]
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start == -1 or end <= start:
            return None
        try:
            parsed = json.loads(cleaned[start:end + 1])
        except json.JSONDecodeError:
            return None
        return parsed if isinstance(parsed, dict) else None

    def _find_root_question(self):
        if not self.question_tree:
            return None

        all_children = set()
        for children in self.question_tree.values():
            all_children.update(children or [])

        roots = [question for question in self.question_tree if question not in all_children]
        if roots:
            return roots[0]
        return next(iter(self.question_tree.keys()), None)

    def _get_answer_text(self, question: str):
        value = self.answer_dict.get(question)
        if value is not None:
            if isinstance(value, dict):
                return value.get("answer")
            if isinstance(value, (list, tuple)):
                return value[0] if value else None
            return value
        return (self.question_metadata.get(question) or {}).get("answer")

    def _normalize_fact_text(self, fact: str) -> str:
        fact = (fact or "").lower().strip()
        fact = re.sub(r"[^\w\s]", " ", fact)
        fact = re.sub(r"\s+", " ", fact)
        return fact.strip()

    def _extract_answer_facts(self, root_question: str, child_question: str, answer: str):
        clipped_answer = (answer or "").strip()

        extraction_prompt = f"""You are extracting atomic information units from one answered research node.

Root question:
{root_question}

Sub-question:
{child_question}

Answer:
{clipped_answer}

Extract only the substantive information this answer contributes.

Output ONLY valid JSON with this schema:
{{
  "facts": [
    {{
      "fact": "one atomic fact or insight",
      "importance": 1
    }}
  ]
}}

Rules:
- Return 3 to 8 facts when possible.
- Each fact should be a distinct information unit, not a paragraph.
- Avoid restating the whole answer.
- Keep facts concrete and specific.
- Importance must be an integer from 1 to 5.
"""

        response = self.llm.call(
            messages=[{"role": "user", "content": extraction_prompt}],
            system_prompt="You extract atomic information units from answers. Be precise and structured.",
            temperature=0.1,
            thinking=False,
        )
        response_text = response.get("message") or response.get("full_text") or ""
        parsed = self._parse_json_object(response_text) or {}

        cleaned_facts = []
        for item in parsed.get("facts", []) if isinstance(parsed.get("facts"), list) else []:
            if not isinstance(item, dict):
                continue
            fact_text = str(item.get("fact", "")).strip()
            if not fact_text:
                continue
            try:
                importance = int(item.get("importance", 3))
            except (TypeError, ValueError):
                importance = 3
            cleaned_facts.append({
                "fact": fact_text,
                "importance": max(1, min(5, importance)),
            })

        return {
            "question": child_question,
            "facts": cleaned_facts,
            "raw_extraction": response_text,
            "extraction_failed": not bool(cleaned_facts),
        }

    def _fallback_root_information_gain_analysis(self, root_question: str, child_fact_extractions: list):
        normalized_fact_map = defaultdict(list)

        for child in child_fact_extractions:
            for fact in child.get("facts", []):
                normalized = self._normalize_fact_text(fact.get("fact", ""))
                if normalized:
                    normalized_fact_map[normalized].append(child["question"])

        overlap_groups = []
        for normalized_fact, questions in normalized_fact_map.items():
            deduped_questions = sorted(set(questions))
            if len(deduped_questions) > 1:
                overlap_groups.append({
                    "shared_theme": normalized_fact,
                    "questions": deduped_questions,
                })

        node_assessments = []
        for child in child_fact_extractions:
            unique_information = []
            shared_information = []
            overlap_with = set()

            for fact in child.get("facts", []):
                normalized = self._normalize_fact_text(fact.get("fact", ""))
                if not normalized:
                    continue
                linked_questions = sorted(set(normalized_fact_map.get(normalized, [])))
                if len(linked_questions) > 1:
                    shared_information.append(fact.get("fact", ""))
                    overlap_with.update(q for q in linked_questions if q != child["question"])
                else:
                    unique_information.append(fact.get("fact", ""))

            total = len(unique_information) + len(shared_information)
            info_gain_score = (len(unique_information) / total) if total else 0.0
            if info_gain_score >= 0.67:
                judgment = "high"
            elif info_gain_score >= 0.34:
                judgment = "medium"
            else:
                judgment = "low"

            node_assessments.append({
                "question": child["question"],
                "unique_information": unique_information,
                "shared_information": shared_information,
                "overlap_with": sorted(overlap_with),
                "info_gain_score": round(info_gain_score, 2),
                "judgment": judgment,
            })

        low_gain_questions = [node["question"] for node in node_assessments if node["judgment"] == "low"]
        decomposition_feedback = []
        if overlap_groups:
            decomposition_feedback.append(
                "Some top-level questions produced overlapping information instead of distinct contributions."
            )
        if low_gain_questions:
            decomposition_feedback.append(
                "Some top-level questions had low marginal information gain and should be merged or rewritten."
            )
        if not decomposition_feedback:
            decomposition_feedback.append(
                "The top-level decomposition produced mostly distinct information with limited overlap."
            )

        recommended_rules = []
        if overlap_groups:
            recommended_rules.append(
                "I should make each root-level question target a different kind of information instead of repeating the same aspect."
            )
        if low_gain_questions:
            recommended_rules.append(
                "I should rewrite or merge sibling questions that mostly repeat what other siblings already uncover."
            )

        avg_gain = (
            sum(node["info_gain_score"] for node in node_assessments) / len(node_assessments)
            if node_assessments else 0.0
        )
        if avg_gain >= 0.67 and not overlap_groups:
            assessment = "good"
        elif avg_gain >= 0.34:
            assessment = "mixed"
        else:
            assessment = "poor"

        return {
            "assessment": assessment,
            "node_assessments": node_assessments,
            "overlap_groups": overlap_groups,
            "missing_information": [],
            "decomposition_feedback": decomposition_feedback,
            "recommended_rules": recommended_rules,
            "failure_patterns": ["llm_analysis_parse_failed"],
            "root_question": root_question,
        }

    def analyze_root_information_gain(self):
        """
        Analyze only the root's direct children for information gain / overlap.
        This is intended as a decomposition-quality signal: each top-level question
        should ideally contribute distinct information about the root problem.
        """
        root_question = self._find_root_question()
        if not root_question:
            return {
                "root_question": None,
                "root_children": [],
                "child_fact_extractions": [],
                "analysis": None,
                "analysis_raw": "",
                "summary": {
                    "children_considered": 0,
                    "children_with_answers": 0,
                    "overlap_groups": 0,
                    "assessment": "not_applicable",
                },
            }

        root_children = list(self.question_tree.get(root_question, []) or [])
        if not root_children:
            return {
                "root_question": root_question,
                "root_children": [],
                "child_fact_extractions": [],
                "analysis": None,
                "analysis_raw": "",
                "summary": {
                    "children_considered": 0,
                    "children_with_answers": 0,
                    "overlap_groups": 0,
                    "assessment": "not_applicable",
                },
            }

        answered_children = []
        for child_question in root_children:
            answer_text = self._get_answer_text(child_question)
            answered_children.append({
                "question": child_question,
                "answer": answer_text,
                "answer_present": bool(answer_text),
            })

        child_fact_extractions = []
        answered_children_with_text = [child for child in answered_children if child["answer_present"]]

        if answered_children_with_text:
            with ThreadPoolExecutor(max_workers=len(answered_children_with_text)) as executor:
                futures = {
                    executor.submit(
                        self._extract_answer_facts,
                        root_question,
                        child["question"],
                        child["answer"],
                    ): child
                    for child in answered_children_with_text
                }
                for future in as_completed(futures):
                    child = futures[future]
                    try:
                        extraction = future.result()
                    except Exception as exc:
                        extraction = {
                            "question": child["question"],
                            "facts": [],
                            "raw_extraction": f"fact_extraction_exception: {exc}",
                            "extraction_failed": True,
                        }
                    child_fact_extractions.append(extraction)

        child_fact_extractions.sort(key=lambda item: root_children.index(item["question"]) if item["question"] in root_children else len(root_children))

        if len(child_fact_extractions) < 2:
            analysis = {
                "assessment": "not_applicable",
                "node_assessments": [],
                "overlap_groups": [],
                "missing_information": [],
                "decomposition_feedback": [
                    "Not enough answered root children were available to analyze information gain."
                ],
                "recommended_rules": [],
                "failure_patterns": [],
                "root_question": root_question,
            }
            return {
                "root_question": root_question,
                "root_children": root_children,
                "child_fact_extractions": child_fact_extractions,
                "analysis": analysis,
                "analysis_raw": "",
                "summary": {
                    "children_considered": len(root_children),
                    "children_with_answers": len(child_fact_extractions),
                    "overlap_groups": 0,
                    "assessment": "not_applicable",
                },
            }

        child_summaries = []
        for child in child_fact_extractions:
            fact_lines = []
            for fact in child.get("facts", []):
                fact_lines.append(
                    f"- {fact.get('fact', '')} (importance={fact.get('importance', 3)})"
                )
            child_summaries.append(
                f"Question: {child['question']}\n"
                f"Facts:\n" + ("\n".join(fact_lines) if fact_lines else "- (no facts extracted)")
            )

        analysis_prompt = f"""You are evaluating the quality of a root-level question decomposition.

Root question:
{root_question}

The system decomposed the root question into these direct sub-questions:
{chr(10).join(f"- {question}" for question in root_children)}

Below is the structured information extracted from each answered root-level sub-question:

{chr(10).join(child_summaries)}

Your task:
1. Determine what information each top-level question contributed uniquely.
2. Identify overlap between top-level questions.
3. Judge whether the decomposition created distinct information gain or repeated the same aspect.
4. Identify important missing information that the top-level decomposition did not cover.
5. Reflect on how to improve future decomposition strategy.

Output ONLY valid JSON with this schema:
{{
  "assessment": "good" | "mixed" | "poor",
  "node_assessments": [
    {{
      "question": "exact top-level question",
      "unique_information": ["fact 1", "fact 2"],
      "shared_information": ["fact 1", "fact 2"],
      "overlap_with": ["other question"],
      "info_gain_score": 0.0,
      "judgment": "high" | "medium" | "low"
    }}
  ],
  "overlap_groups": [
    {{
      "shared_theme": "what overlapped",
      "questions": ["question 1", "question 2"]
    }}
  ],
  "missing_information": ["missing area 1", "missing area 2"],
  "decomposition_feedback": ["concrete lesson 1", "concrete lesson 2"],
  "recommended_rules": ["I should ...", "I should ..."]
}}

Be strict. High information gain means a question contributed clearly different information than its siblings.
"""

        response = self.llm.call(
            messages=[{"role": "user", "content": analysis_prompt}],
            system_prompt=(
                "You are analyzing top-level decomposition quality using information gain. "
                "Prefer concrete overlap analysis over vague feedback."
            ),
            temperature=0.2,
            thinking=False,
        )
        response_text = response.get("message") or response.get("full_text") or ""
        parsed = self._parse_json_object(response_text)
        if parsed is None:
            parsed = self._fallback_root_information_gain_analysis(root_question, child_fact_extractions)

        summary = {
            "children_considered": len(root_children),
            "children_with_answers": len(child_fact_extractions),
            "overlap_groups": len(parsed.get("overlap_groups", [])) if isinstance(parsed, dict) else 0,
            "assessment": parsed.get("assessment", "unknown") if isinstance(parsed, dict) else "unknown",
        }

        return {
            "root_question": root_question,
            "root_children": root_children,
            "child_fact_extractions": child_fact_extractions,
            "analysis": parsed,
            "analysis_raw": response_text,
            "summary": summary,
        }

    def _extract_search_events(self, question: str, meta: dict):
        events = meta.get("search_events") or []
        if events:
            return events

        attempt_trace = meta.get("attempt_trace") or []
        if attempt_trace:
            derived_events = []
            for attempt in attempt_trace:
                web_search = attempt.get("web_search") or {}
                query = web_search.get("query")
                if not query:
                    continue
                observation = web_search.get("findings") or ""
                error = web_search.get("error")
                urls_scraped = web_search.get("urls_scraped") or []
                derived_events.append({
                    "query": query,
                    "node_question": question,
                    "step": None,
                    "attempt": attempt.get("attempt"),
                    "urls_scraped": urls_scraped,
                    "num_urls_scraped": len(urls_scraped),
                    "url_attempts": web_search.get("url_attempts") or [],
                    "num_urls_attempted": len(web_search.get("url_attempts") or []),
                    "num_urls_with_content": sum(1 for attempt_info in (web_search.get("url_attempts") or []) if attempt_info.get("status") == "success"),
                    "num_urls_failed": sum(1 for attempt_info in (web_search.get("url_attempts") or []) if attempt_info.get("status") != "success"),
                    "failure_types": sorted({
                        attempt_info.get("status")
                        for attempt_info in (web_search.get("url_attempts") or [])
                        if attempt_info.get("status") and attempt_info.get("status") != "success"
                    }),
                    "scrape_summary": web_search.get("scrape_summary"),
                    "observation": observation,
                    "search_error": error,
                    "had_useful_content": bool(
                        observation
                        and "returned no useful content" not in observation.lower()
                        and error is None
                    ),
                    "had_relevant_content": web_search.get(
                        "had_relevant_content",
                        bool(
                            observation
                            and "no relevant information found" not in observation.lower()
                            and "contains no information regarding" not in observation.lower()
                            and error is None
                        ),
                    ),
                })
            return derived_events

        agent_trace = meta.get("agent_trace") or []
        derived_events = []
        for step in agent_trace:
            if step.get("action") != "SEARCH_WEB":
                continue
            observation = step.get("observation") or ""
            derived_events.append({
                "query": step.get("action_input") or "",
                "node_question": question,
                "step": step.get("step"),
                "attempt": step.get("attempt"),
                "urls_scraped": [],
                "num_urls_scraped": 0,
                "url_attempts": [],
                "num_urls_attempted": 0,
                "num_urls_with_content": 0,
                "num_urls_failed": 0,
                "failure_types": [],
                "scrape_summary": None,
                "observation": observation,
                "search_error": observation if observation.lower().startswith("web search failed") else None,
                "had_useful_content": bool(
                    observation
                    and "returned no useful content" not in observation.lower()
                    and not observation.lower().startswith("web search failed")
                ),
                "had_relevant_content": bool(
                    observation
                    and "no relevant information found" not in observation.lower()
                    and "contains no information regarding" not in observation.lower()
                    and not observation.lower().startswith("web search failed")
                ),
            })
        return derived_events

    def _should_analyze_search_node(self, meta: dict, events: list[dict]):
        reasons = []
        if len(events) >= 2:
            reasons.append("multiple_searches")
        if any(event.get("search_error") for event in events):
            reasons.append("search_error")
        if any((event.get("num_urls_scraped") or 0) == 0 for event in events):
            reasons.append("zero_scraped_urls")
        if any(not event.get("had_useful_content", False) for event in events):
            reasons.append("no_useful_content")
        if any(not event.get("had_relevant_content", event.get("had_useful_content", False)) for event in events):
            reasons.append("no_relevant_content")
        if meta.get("num_search_retries", 0) > 0:
            reasons.append("needed_retries")
        if meta.get("answer") is None:
            reasons.append("node_failed")
        return reasons

    def _analyze_single_search_node(
        self,
        question: str,
        meta: dict,
        events: list[dict],
        selection_reasons: list[str],
        repeated_query_groups: list[list[dict]],
    ):
        event_lines = []
        for idx, event in enumerate(events, 1):
            url_attempt_lines = []
            for url_attempt in (event.get("url_attempts") or [])[:5]:
                url_attempt_lines.append(
                    "  * "
                    f"{url_attempt.get('url', '(unknown url)')} | "
                    f"status={url_attempt.get('status', 'unknown')} | "
                    f"source={url_attempt.get('source') or 'unknown'} | "
                    f"chars={url_attempt.get('content_chars', 0)} | "
                    f"error={url_attempt.get('error_detail') or 'None'}"
                )
            event_lines.append(
                f"Search {idx}:\n"
                f"- Query: {event.get('query', '')}\n"
                f"- Step: {event.get('step')}\n"
                f"- Attempt: {event.get('attempt')}\n"
                f"- URLs scraped: {event.get('num_urls_scraped', 0)}\n"
                f"- URL attempts: {event.get('num_urls_attempted', 0)}\n"
                f"- URLs with content: {event.get('num_urls_with_content', 0)}\n"
                f"- URL failures: {event.get('num_urls_failed', 0)}\n"
                f"- Failure types: {', '.join(event.get('failure_types', [])) or 'None'}\n"
                f"- Scrape summary: {event.get('scrape_summary') or 'None'}\n"
                f"- Had useful content: {event.get('had_useful_content', False)}\n"
                f"- Had relevant content: {event.get('had_relevant_content', event.get('had_useful_content', False))}\n"
                f"- Search error: {event.get('search_error') or 'None'}\n"
                f"- Observation: {(event.get('observation') or '')[:2000]}\n"
                f"- URL attempt details:\n" + ("\n".join(url_attempt_lines) if url_attempt_lines else "  * (none)")
            )

        duplicate_lines = []
        for group in repeated_query_groups:
            duplicate_lines.append(", ".join(f"{item['index']}: {item['query']}" for item in group))

        critique = meta.get("final_critique") or {}
        analysis_prompt = f"""You are analyzing the quality of search queries used during one research node.

Node question:
{question}

Node outcome:
- Answered: {meta.get("answer") is not None}
- Final critique: {json.dumps(critique, ensure_ascii=False)}
- Num search retries: {meta.get("num_search_retries", 0)}
- Selection reasons for analysis: {", ".join(selection_reasons)}

Ordered search events:
{chr(10).join(event_lines)}

Repeated / same-angle heuristic flags:
{chr(10).join(duplicate_lines) if duplicate_lines else "(none)"}

Label each query as:
- good: clearly helped reach the accepted answer
- weak: returned some content but did not materially progress the node
- bad: no results, no useful content, same-angle duplicate retry, wrong angle, too broad, too vague, or otherwise wasted search budget

Output ONLY valid JSON with this schema:
{{
  "overall_assessment": "effective" | "mixed" | "wasteful",
  "queries": [
    {{
      "query": "exact query text",
      "label": "good" | "weak" | "bad",
      "reason": "short explanation"
    }}
  ],
  "failure_patterns": ["pattern 1", "pattern 2"],
  "recommended_query_rules": ["I should ...", "I should ..."]
}}"""

        response = self.llm.call(
            messages=[{"role": "user", "content": analysis_prompt}],
            system_prompt="You are analyzing search-query quality. Be concrete, strict, and pattern-focused.",
            temperature=0.2,
            thinking=False,
            max_retries=1,
            timeout=SEARCH_QUERY_ANALYSIS_TIMEOUT_SEC,
        )
        response_text = response.get("message") or response.get("full_text") or ""
        parsed = self._parse_json_object(response_text)

        analysis_failed = False
        if parsed is None:
            analysis_failed = True
            heuristic_queries = []
            for event in events:
                if (
                    event.get("search_error")
                    or (event.get("num_urls_scraped") or 0) == 0
                    or not event.get("had_useful_content", False)
                    or not event.get("had_relevant_content", event.get("had_useful_content", False))
                ):
                    label = "bad"
                    reason = "No results, explicit search failure, no useful content, or no relevant content."
                else:
                    label = "weak"
                    reason = "Some content returned, but usefulness was not clearly established."
                heuristic_queries.append({
                    "query": event.get("query", ""),
                    "label": label,
                    "reason": reason,
                })
            parsed = {
                "overall_assessment": "wasteful" if any(q["label"] == "bad" for q in heuristic_queries) else "mixed",
                "queries": heuristic_queries,
                "failure_patterns": ["analysis_parse_failed"],
                "recommended_query_rules": [],
            }

        label_counts = defaultdict(int)
        for query_result in parsed.get("queries", []):
            label_counts[(query_result.get("label") or "").lower()] += 1

        return {
            "question": question,
            "selection_reasons": selection_reasons,
            "search_count": len(events),
            "repeated_query_groups": repeated_query_groups,
            "analysis": parsed,
            "analysis_raw": response_text,
            "events": events,
            "summary_delta": {
                "analyzed_nodes": 1,
                "total_queries_analyzed": len(parsed.get("queries", [])),
                "good_queries": label_counts["good"],
                "weak_queries": label_counts["weak"],
                "bad_queries": label_counts["bad"],
                "repeated_wasted_query_groups": len(repeated_query_groups),
                "analysis_failures": 1 if analysis_failed else 0,
            },
        }

    def analyze_search_queries(self):
        """
        Analyze query quality for nodes with search waste signals.
        Produces per-node backtracking analysis and run-level summary stats.
        """
        nodes = []
        summary = {
            "analyzed_nodes": 0,
            "total_queries_analyzed": 0,
            "good_queries": 0,
            "weak_queries": 0,
            "bad_queries": 0,
            "repeated_wasted_query_groups": 0,
            "analysis_failures": 0,
        }

        candidates = []
        for question, meta in self.question_metadata.items():
            events = self._extract_search_events(question, meta)
            if not events:
                continue

            selection_reasons = self._should_analyze_search_node(meta, events)
            if not selection_reasons:
                continue

            normalized_groups = defaultdict(list)
            for idx, event in enumerate(events, 1):
                normalized_groups[self._normalize_search_query(event.get("query", ""))].append({
                    "index": idx,
                    "query": event.get("query", ""),
                })
            repeated_query_groups = [
                group for group in normalized_groups.values()
                if group[0]["query"] and len(group) > 1
            ]
            candidates.append({
                "question": question,
                "meta": meta,
                "events": events,
                "selection_reasons": selection_reasons,
                "repeated_query_groups": repeated_query_groups,
            })

        if candidates:
            max_workers = len(candidates)
            progress_bar = tqdm(
                total=len(candidates),
                desc="Search query analysis",
                unit="node",
            ) if tqdm else None

            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                futures = {
                    executor.submit(
                        self._analyze_single_search_node,
                        candidate["question"],
                        candidate["meta"],
                        candidate["events"],
                        candidate["selection_reasons"],
                        candidate["repeated_query_groups"],
                    ): candidate
                    for candidate in candidates
                }

                for future in as_completed(futures):
                    candidate = futures[future]
                    try:
                        result = future.result()
                    except Exception as exc:
                        heuristic_queries = []
                        for event in candidate["events"]:
                            if (
                                event.get("search_error")
                                or (event.get("num_urls_scraped") or 0) == 0
                                or not event.get("had_useful_content", False)
                                or not event.get("had_relevant_content", event.get("had_useful_content", False))
                            ):
                                label = "bad"
                                reason = "Node-level query analysis failed; fallback marked this query as wasted due to no results, no useful content, or no relevant content."
                            else:
                                label = "weak"
                                reason = "Node-level query analysis failed; fallback kept this query as weak rather than clearly good."
                            heuristic_queries.append({
                                "query": event.get("query", ""),
                                "label": label,
                                "reason": reason,
                            })
                        result = {
                            "question": candidate["question"],
                            "selection_reasons": candidate["selection_reasons"],
                            "search_count": len(candidate["events"]),
                            "repeated_query_groups": candidate["repeated_query_groups"],
                            "analysis": {
                                "overall_assessment": "wasteful" if any(q["label"] == "bad" for q in heuristic_queries) else "mixed",
                                "queries": heuristic_queries,
                                "failure_patterns": ["node_analysis_exception"],
                                "recommended_query_rules": [],
                            },
                            "analysis_raw": f"node_analysis_exception: {exc}",
                            "events": candidate["events"],
                            "summary_delta": {
                                "analyzed_nodes": 1,
                                "total_queries_analyzed": len(heuristic_queries),
                                "good_queries": 0,
                                "weak_queries": sum(1 for q in heuristic_queries if q["label"] == "weak"),
                                "bad_queries": sum(1 for q in heuristic_queries if q["label"] == "bad"),
                                "repeated_wasted_query_groups": len(candidate["repeated_query_groups"]),
                                "analysis_failures": 1,
                            },
                        }
                    nodes.append(result)
                    delta = result["summary_delta"]
                    for key, value in delta.items():
                        summary[key] += value
                    if progress_bar is not None:
                        progress_bar.update(1)

            if progress_bar is not None:
                progress_bar.close()

            nodes.sort(key=lambda item: item["question"])

        print("\n--- Search Query Analysis ---")
        print(
            f"Analyzed nodes: {summary['analyzed_nodes']} | "
            f"Queries: {summary['total_queries_analyzed']} | "
            f"Good: {summary['good_queries']} | "
            f"Weak: {summary['weak_queries']} | "
            f"Bad: {summary['bad_queries']}"
        )

        return {
            "summary": summary,
            "nodes": nodes,
        }

    def _evaluate_single_coverage_point(self, point: str, evidence_text: str):
        recall_prompt = f"""You are checking if a specific piece of information was discovered during research.

Research evidence (question/answer pairs from all answered nodes):
{evidence_text}

Check if this specific insight was found:
"{point}"

Was this insight (or something very close to it) present in the research evidence?
Answer with ONLY one of:
- FOUND: [brief explanation of where/how it was covered]
- MISSED: [what category of information this belongs to, e.g. "competitive positioning", "implementation support", "business outcomes"]

Do NOT add any other text."""

        response = self.llm.call(
            messages=[{"role": "user", "content": recall_prompt}],
            system_prompt="You are checking research coverage. Be strict — only mark as FOUND if the insight is clearly present.",
            temperature=0.1,
            thinking=False,
        )
        response_text = response.get("message") or response.get("full_text") or ""
        normalized = (response_text or "").strip()
        if normalized.upper().startswith("FOUND"):
            return {
                "point": point,
                "status": "found",
                "detail": normalized,
            }
        return {
            "point": point,
            "status": "missed",
            "detail": normalized or "MISSED: coverage evaluation returned no result",
        }

    # ─── Helper: get sibling data ──────────────────────────────────

    def _get_sibling_data(self, children):
        """Extract analysis-ready data for a list of sibling questions."""
        sibling_data = []
        for child in children:
            meta = self.question_metadata.get(child, {})
            trace = meta.get("attempt_trace") or meta.get("agent_trace") or []
            sibling_data.append({
                "question": child,
                "urls": set(meta.get("urls_scraped", [])),
                "search_queries": meta.get("search_queries_used", []),
                "searches": len(meta.get("search_queries_used", [])),
                "steps": len(trace),
                "has_answer": meta.get("answer") is not None,
                "retries": meta.get("num_search_retries", 0),
                "scratchpad_delta": meta.get("scratchpad_delta", None),
                "was_new_info": meta.get("was_new_info", None),
                "solver_mode": meta.get("solver_mode", "react_legacy"),
                "answer_source": meta.get("answer_source"),
                "answered_from_scratchpad": meta.get("answered_from_scratchpad", False),
                "answered_from_child_context": meta.get("answered_from_child_context", False),
            })
        return sibling_data

    # ─── Redundancy Analysis ───────────────────────────────────────

    def redundancy_analysis(self):
        """
        For each parent, analyze its siblings (children) for redundancy.
        
        Three signals:
        1. URL overlap: siblings that scraped the same URLs → likely asking the same thing
        2. Memory-answered: later siblings answered in 1 step with 0 searches → 
           info was already in scratchpad from an earlier sibling
        3. NOTHING_NEW: scratchpad update produced no new learnings (if tracked)
        
        Returns:
            dict with per-parent redundancy report
        """
        report = {}

        for parent, children in self.question_tree.items():
            if not children:
                continue

            sibling_data = self._get_sibling_data(children)

            # ── Signal 1: URL overlap between sibling pairs ──
            url_overlaps = []
            for i, s1 in enumerate(sibling_data):
                for j, s2 in enumerate(sibling_data):
                    if j <= i:
                        continue
                    if s1["urls"] and s2["urls"]:
                        overlap = s1["urls"] & s2["urls"]
                        if overlap:
                            url_overlaps.append({
                                "q1": s1["question"],
                                "q2": s2["question"],
                                "shared_urls": list(overlap),
                                "overlap_count": len(overlap),
                            })

            # ── Signal 2: How siblings were answered ──
            scratchpad_answered = []
            child_context_answered = []
            web_searched = []
            for s in sibling_data:
                if s["answered_from_scratchpad"]:
                    scratchpad_answered.append(s["question"])
                if s["answered_from_child_context"]:
                    child_context_answered.append(s["question"])
                if s["searches"] > 0 or s.get("answer_source") in {"web_search", "child_context_plus_web", "scratchpad_fallback_plus_web"}:
                    web_searched.append(s["question"])

            # ── Signal 3: Scratchpad delta NOTHING_NEW (if tracked) ──
            nothing_new = []
            for s in sibling_data:
                if s["was_new_info"] is False:
                    nothing_new.append(s["question"])

            report[parent] = {
                "total_children": len(children),
                "web_searched_count": len(web_searched),
                "web_searched_questions": web_searched,
                "memory_answered_count": len(scratchpad_answered),
                "memory_answered_questions": scratchpad_answered,
                "scratchpad_answered_count": len(scratchpad_answered),
                "scratchpad_answered_questions": scratchpad_answered,
                "child_context_answered_count": len(child_context_answered),
                "child_context_answered_questions": child_context_answered,
                "url_overlaps": url_overlaps,
                "nothing_new_questions": nothing_new,
                "redundancy_rate": len(scratchpad_answered) / len(children) if children else 0,
            }

        return report

    def print_redundancy_report(self, report=None):
        """Pretty-print the redundancy analysis."""
        report = report if report is not None else self.redundancy_analysis()

        print("=" * 70)
        print("REDUNDANCY ANALYSIS REPORT")
        print("=" * 70)

        total_children = 0
        total_memory = 0
        total_url_overlaps = 0

        for parent, data in report.items():
            total_children += data["total_children"]
            total_memory += data["memory_answered_count"]
            total_url_overlaps += len(data["url_overlaps"])

            print(f"\n┌─ Parent: {parent}")
            print(f"│  Children: {data['total_children']}  |  "
                  f"Web-searched: {data['web_searched_count']}  |  "
                  f"Scratchpad-fallback: {data['scratchpad_answered_count']}  |  "
                  f"Redundancy: {data['redundancy_rate']:.0%}")

            if data["url_overlaps"]:
                print(f"│")
                print(f"│  URL Overlaps (siblings hitting same pages):")
                for ov in data["url_overlaps"]:
                    print(f"│    • '{ov['q1']}'")
                    print(f"│      ↔ '{ov['q2']}'")
                    print(f"│      Shared {ov['overlap_count']} URL(s)")

            if data["scratchpad_answered_questions"]:
                print(f"│")
                print(f"│  Answered from scratchpad fallback:")
                for q in data["scratchpad_answered_questions"]:
                    print(f"│    • {q}")

            if data["child_context_answered_questions"]:
                print(f"│")
                print(f"│  Answered from child Q/A context:")
                for q in data["child_context_answered_questions"]:
                    print(f"│    • {q}")

            if data["nothing_new_questions"]:
                print(f"│")
                print(f"│  Added NOTHING NEW to scratchpad:")
                for q in data["nothing_new_questions"]:
                    print(f"│    • {q}")

            print(f"└{'─' * 69}")

        print(f"\n{'=' * 70}")
        print(f"SUMMARY")
        print(f"  Total sub-questions: {total_children}")
        if total_children:
            print(f"  Scratchpad-fallback (redundant): {total_memory} ({total_memory/total_children:.0%})")
        print(f"  URL overlap pairs: {total_url_overlaps}")
        print(f"{'=' * 70}")

        return report

    # ─── Per-Question Stats ────────────────────────────────────────

    def _build_question_stats(self):
        """Build a compact stats summary for each question."""
        stats = {}
        for q, meta in self.question_metadata.items():
            trace = meta.get("attempt_trace") or meta.get("agent_trace") or []
            stats[q] = {
                "steps": len(trace),
                "searches": len(meta.get("search_queries_used", [])),
                "urls_scraped": len(meta.get("urls_scraped", [])),
                "retries": meta.get("num_search_retries", 0),
                "answered": meta.get("answer") is not None,
                "answer_length": len(meta.get("answer", "") or ""),
                "scratchpad_delta": meta.get("scratchpad_delta", "N/A"),
                "answer_source": meta.get("answer_source"),
            }
        return stats

    # ─── LLM Reflection on Decomposition ──────────────────────────

    def _truncate_answer(self, question, max_chars=300):
        """Get a truncated version of a question's answer for the LLM prompt."""
        meta = self.question_metadata.get(question, {})
        answer = meta.get("answer", "")
        if not answer:
            return "(no answer)"
        if len(answer) > max_chars:
            return answer[:max_chars] + "..."
        return answer

    def reflect_on_decomposition(self, current_strategy=None, coverage_report=None):
        """
        Use LLM to analyze the question tree + redundancy data and extract
        strategy rules for improving future question decomposition.
        
        Args:
            current_strategy: Previous strategy rules to refine (if any).
            coverage_report: Output from evaluate_coverage() — found/missed pitch points.
        
        Returns:
            str: Strategy learnings extracted by the LLM
        """
        redundancy = self.redundancy_analysis()
        question_stats = self._build_question_stats()

        # ── Build the prompt ──
        prompt_parts = []

        # System context — explain how the pipeline works
        prompt_parts.append("# Question Decomposition Analysis\n")
        prompt_parts.append(
            "## How this system works\n"
            "A research agent takes a high-level question and decomposes it into sub-questions (children). "
            "Each child may be further decomposed, forming a tree. Leaf questions are answered via web search.\n\n"
            "Key mechanics:\n"
            "- **Scratchpad**: A shared knowledge store that is synchronized after levels finish. "
            "In newer runs, questions are usually answered from child Q/A context first and use scratchpad only as a late fallback.\n"
            "- **Scratchpad-fallback answered**: When a question is marked this way, earlier work already contained enough information. "
            "That can indicate overlapping decomposition.\n"
            "- **Child-context answered**: When a parent is answered from its immediate child Q/A, that is expected and usually efficient, not redundant.\n"
            "- **URL overlap**: When two sibling questions end up scraping the same web pages, they were "
            "essentially asking the same thing from different aspects. Retrieved sources often cover "
            "multiple aspects together, so splitting into ultra-specific sibling questions can lead to all of them "
            "hitting the same broad source.\n"
            "- **Steps**: Number of agent actions taken. 1-2 steps = efficient. 4+ steps = question was too vague or hard to search.\n"
        )

        # Show the tree structure WITH truncated answers
        prompt_parts.append("## Question Tree with Answers\n")
        for parent, children in self.question_tree.items():
            prompt_parts.append(f"### Parent: {parent}")
            if children:
                for i, child in enumerate(children, 1):
                    stats = question_stats.get(child, {})
                    meta = self.question_metadata.get(child, {})
                    status = "ANSWERED" if stats.get("answered") else "FAILED"
                    
                    # Determine how it was answered
                    answer_source = stats.get("answer_source")
                    if answer_source == "scratchpad_fallback":
                        method = "from scratchpad fallback"
                    elif answer_source == "child_context":
                        method = "from child Q/A context"
                    elif answer_source == "child_context_plus_web":
                        method = f"from child Q/A + web search ({stats['searches']} searches, {stats['urls_scraped']} URLs)"
                    elif stats.get("searches", 0) > 0:
                        method = f"via web search ({stats['searches']} searches, {stats['urls_scraped']} URLs)"
                    else:
                        method = f"{stats['steps']} steps"
                    
                    truncated = self._truncate_answer(child)
                    
                    prompt_parts.append(
                        f"\n  {i}. **{child}**\n"
                        f"     Status: {status} | Method: {method} | Steps: {stats.get('steps',0)}\n"
                        f"     Answer preview: {truncated}\n"
                    )

                    # Show URLs scraped
                    urls = meta.get("urls_scraped", [])
                    if urls:
                        prompt_parts.append(f"     URLs scraped: {', '.join(urls)}")
            else:
                prompt_parts.append("  (no children — this was a leaf or was answered directly)")
            prompt_parts.append("")

        # Show redundancy findings
        prompt_parts.append("## Redundancy Analysis\n")
        for parent, data in redundancy.items():
            if not data.get("url_overlaps") and data["memory_answered_count"] == 0:
                continue  # skip clean parents
            
            prompt_parts.append(f"### Parent: {parent}")
            prompt_parts.append(
                f"Children: {data['total_children']} | "
                f"Web-searched: {data['web_searched_count']} | "
                f"Scratchpad-fallback: {data['scratchpad_answered_count']} | "
                f"Child-context answered: {data['child_context_answered_count']} | "
                f"Redundancy: {data['redundancy_rate']:.0%}"
            )

            if data["url_overlaps"]:
                prompt_parts.append(f"\nURL Overlaps — these siblings scraped the same pages:")
                for ov in data["url_overlaps"]:
                    prompt_parts.append(f"  - \"{ov['q1']}\" and \"{ov['q2']}\" shared {ov['overlap_count']} URL(s)")

            if data["scratchpad_answered_questions"]:
                prompt_parts.append(f"\nScratchpad-fallback questions (earlier work already had the answer):")
                for q in data["scratchpad_answered_questions"]:
                    prompt_parts.append(f"  - {q}")

            if data["child_context_answered_questions"]:
                prompt_parts.append(f"\nQuestions answered directly from child Q/A context:")
                for q in data["child_context_answered_questions"]:
                    prompt_parts.append(f"  - {q}")

            if data["nothing_new_questions"]:
                prompt_parts.append(f"\nQuestions that added NOTHING NEW:")
                for q in data["nothing_new_questions"]:
                    prompt_parts.append(f"  - {q}")

            prompt_parts.append("")

        # Show failed/slow questions
        prompt_parts.append("## Failed or Inefficient Questions\n")
        has_problems = False
        for q, meta in self.question_metadata.items():
            stats = question_stats[q]
            if not stats["answered"]:
                has_problems = True
                prompt_parts.append(f"**FAILED:** {q}")
                prompt_parts.append(f"  Steps: {stats['steps']}, Retries: {stats['retries']}")
                attempt_trace = meta.get("attempt_trace", [])
                if attempt_trace:
                    first_plan = (attempt_trace[0].get("plan") or {})
                    last_outcome = (attempt_trace[-1].get("outcome") or {})
                    if first_plan.get("rationale"):
                        prompt_parts.append(f"  First plan rationale: {first_plan['rationale'][:200]}")
                    if last_outcome.get("retry_reason"):
                        prompt_parts.append(f"  Final retry reason: {last_outcome['retry_reason'][:200]}")
                prompt_parts.append("")
            elif stats["steps"] >= 4:
                has_problems = True
                prompt_parts.append(f"**SLOW ({stats['steps']} steps):** {q}")
                prompt_parts.append(f"  Searches: {stats['searches']}, URLs: {stats['urls_scraped']}")
                prompt_parts.append("")

        if not has_problems:
            prompt_parts.append("No failed or slow questions.\n")

        # Show coverage results if available
        if coverage_report:
            coverage_section = self._build_coverage_prompt_section(coverage_report)
            if coverage_section:
                prompt_parts.append(coverage_section)

        # Show current strategy if we have one (for refinement)
        if current_strategy:
            prompt_parts.append("## Current Strategy Rules (from previous runs)\n")
            prompt_parts.append(
                "These rules were extracted from analyzing previous runs. "
                "Review them in light of this new run's data. "
                "Keep rules that are still valid, drop rules that are wrong, "
                "and add new rules based on what you see in this run.\n"
            )
            prompt_parts.append(current_strategy)
            prompt_parts.append("")

        # The ask — more specific, pattern-focused
        prompt_parts.append("## Your Task\n")

        if current_strategy:
            prompt_parts.append(
                "You have existing strategy rules from previous runs (shown above). "
                "Based on this NEW run's data, produce an UPDATED set of strategy rules. "
                "Keep rules that are confirmed by this run, refine rules that need adjustment, "
                "drop rules that are contradicted, and add new rules for patterns you see here.\n\n"
            )
        else:
            prompt_parts.append(
                "Analyze the decomposition above and produce SPECIFIC decomposition strategy rules. "
                "These rules will be injected into the question decomposer's prompt for future runs, "
                "so they must be directly actionable.\n\n"
            )

        prompt_parts.append(
            "Focus on:\n"
            "1. **What decomposition patterns caused redundancy?** Look at the answer previews — "
            "which questions produced overlapping content? What would a BETTER decomposition look like? "
            "Describe the abstract PATTERN, not the specific questions.\n"
            "2. **What questions were wasted?** If all children of a parent were already-known, "
            "was that parent even necessary? Should it have been a sub-question at all?\n"
            "3. **What questions were too vague for web search?** Questions needing 4+ steps or "
            "with dangling references like 'these customers' or 'the above channels'.\n"
            "4. **What important aspects were missed?** Based on the answers, what useful questions "
            "were NOT asked that would have added unique value?\n"
            "5. **What's the right number of sub-questions?** Based on which parents were efficient "
            "vs wasteful.\n\n"
            "CRITICAL: Your rules must be ABSTRACT and GENERALIZABLE.\n"
            "- Do NOT reference specific entities, products, domains, or industries from the run above.\n"
            "- Do NOT copy exact questions from the run. Instead, describe the PATTERN.\n"
            "- Use placeholders like [Entity], [Topic], [Task], [Domain] in before/after examples.\n"
            "- Each rule should apply to many kinds of tasks and topics, not just the one above.\n\n"
            "For each rule, provide:\n"
            "- A clear DO or AVOID instruction\n"
            "- The abstract decomposition pattern you're referring to\n"  
            "- A concrete BEFORE/AFTER example using PLACEHOLDERS (e.g. [Entity], [Topic], [Task])\n\n"
            "Format:\n"
            "STRATEGY RULES:\n\n"
            "1. [DO/AVOID]: [rule]\n"
            "   Pattern: [abstract pattern observed]\n"
            "   Before: [problematic decomposition using placeholders]\n"
            "   After: [improved decomposition using placeholders]\n\n"
            "2. [DO/AVOID]: [rule]\n"
            "   ...\n\n"
            "GENERALIZATION CHECK: Before finalizing, verify each rule — would it make sense "
            "if applied to a completely different company, product, and industry? If a rule "
            "mentions a specific company or product name, rewrite it to be abstract."
        )

        full_prompt = "\n".join(prompt_parts)

        # ── Call LLM ──
        system_prompt = (
            "You are an expert at optimizing research pipelines. You are reviewing how a question "
            "was decomposed into sub-questions for web research. Your goal is to find GENERALIZABLE patterns "
            "of bad decomposition and produce concrete, reusable rules with before/after examples. "
            "Do NOT give generic advice like 'be more specific'. Instead, show the abstract PATTERN "
            "of what went wrong and what the decomposition should have looked like instead. "
            "NEVER use specific company names, product names, or verbatim questions from the run in your rules. "
            "Use placeholders like [Company], [Product], [Industry]. "
            "Your rules will be applied to UNSEEN future customers and products."
        )

        print("\nReflecting on decomposition with LLM...")
        response = self.llm.call(
            messages=[{"role": "user", "content": full_prompt}],
            system_prompt=system_prompt,
            temperature=0.3,
            thinking=False,
        )["full_text"]

        if response:
            print("\nReflection complete.")
            print("\n" + "=" * 70)
            print("DECOMPOSITION STRATEGY LEARNINGS")
            print("=" * 70)
            print(response)
            print("=" * 70)

        return {
            "full_prompt": full_prompt,
            "system_prompt": system_prompt,
            "response": response,
        }

    # ─── Coverage Evaluation against Ground Truth ─────────────────

    def evaluate_coverage(self, ground_truth_pitch, evidence_text=None):
        """
        Check which ground truth pitch points were discovered in the aggregated
        node question/answer evidence.
        Uses LLM recall (same pattern as SEARCH_MEMORY) for semantic matching.
        
        Args:
            ground_truth_pitch: dict with 'Value_Proposition', 'customer_challenge', etc.
            evidence_text: optional prebuilt node Q/A evidence blob
        
        Returns:
            dict with 'found', 'missed', 'coverage_rate', and 'details'
        """
        pitch_points = ground_truth_pitch.get("Value_Proposition", [])
        if not pitch_points:
            return {"found": [], "missed": [], "coverage_rate": 0.0, "details": []}

        evidence_text = evidence_text or self.build_coverage_evidence()
        if not evidence_text.strip():
            return {
                "found": [],
                "missed": pitch_points,
                "coverage_rate": 0.0,
                "details": [
                    {
                        "point": point,
                        "status": "missed",
                        "detail": "MISSED: no node question/answer evidence was available",
                    }
                    for point in pitch_points
                ],
                "evidence_source": "all_node_qa",
                "evidence_node_count": 0,
            }

        found = []
        missed = []
        details = []
        evidence_node_count = evidence_text.count("\nQ: ")

        max_workers = len(pitch_points) if pitch_points else 0
        progress_bar = tqdm(
            total=len(pitch_points),
            desc="Coverage evaluation",
            unit="vp",
        ) if tqdm and pitch_points else None

        indexed_results = []
        if pitch_points:
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                futures = {
                    executor.submit(self._evaluate_single_coverage_point, point, evidence_text): (idx, point)
                    for idx, point in enumerate(pitch_points)
                }
                for future in as_completed(futures):
                    idx, point = futures[future]
                    try:
                        result = future.result()
                    except Exception as exc:
                        result = {
                            "point": point,
                            "status": "missed",
                            "detail": f"MISSED: coverage evaluation error: {exc}",
                        }
                    indexed_results.append((idx, result))
                    if progress_bar is not None:
                        progress_bar.update(1)

        if progress_bar is not None:
            progress_bar.close()

        indexed_results.sort(key=lambda item: item[0])
        for _idx, result in indexed_results:
            if result["status"] == "found":
                found.append(result["point"])
            else:
                missed.append(result["point"])
            details.append(result)

        coverage_rate = len(found) / len(pitch_points) if pitch_points else 0.0

        print(f"\n--- Coverage Report ---")
        print(f"Coverage: {len(found)}/{len(pitch_points)} ({coverage_rate:.0%})")
        for d in details:
            status = "FOUND" if d["status"] == "found" else "MISSED"
            print(f"  [{status}] {d['point']}")
            print(f"          {d['detail']}")

        return {
            "found": found,
            "missed": missed,
            "coverage_rate": coverage_rate,
            "details": details,
            "evidence_source": "all_node_qa",
            "evidence_node_count": evidence_node_count,
        }

    def _build_coverage_prompt_section(self, coverage_report):
        """
        Build the coverage prompt section showing what was found/missed.
        Shows actual missed points so the LLM can reason about what
        decomposition would have led to discovering them.
        """
        if not coverage_report or not coverage_report.get("details"):
            return ""

        lines = []
        lines.append("## Coverage Evaluation (Ground Truth)\n")
        lines.append(
            "The question decomposition above produced sub-questions. Answering those sub-questions "
            "produced question/answer evidence across the tree. We then checked whether those "
            "answered nodes collectively discovered the key pitch points that a real successful deal contained.\n"
        )
        lines.append(
            f"**Coverage: {coverage_report['coverage_rate']:.0%}** "
            f"({len(coverage_report['found'])}/{len(coverage_report['found']) + len(coverage_report['missed'])} "
            f"ground truth pitch points were found in the node Q/A evidence)\n"
        )

        if coverage_report["found"]:
            lines.append("### Pitch points the decomposition successfully discovered:\n")
            lines.append("These were found in the node Q/A evidence — the decomposition asked the right questions:")
            for d in coverage_report["details"]:
                if d["status"] == "found":
                    lines.append(f'  - "{d["point"]}"')
                    lines.append(f'    How: {d["detail"]}')

        if coverage_report["missed"]:
            lines.append("\n### Pitch points the decomposition FAILED to discover:\n")
            lines.append(
                "These ground truth points were NOT found in the node Q/A evidence. "
                "The decomposition did not produce any sub-question that would have led to "
                "discovering this information through web search:"
            )
            for d in coverage_report["details"]:
                if d["status"] == "missed":
                    lines.append(f'  - "{d["point"]}"')
                    lines.append(f'    Category: {d["detail"]}')

            lines.append(
                "\nReflect on this: What sub-questions SHOULD have been in the decomposition "
                "to discover these missed points? Learn the general PATTERN of what's missing "
                "(e.g. 'always ask about implementation support' or 'include a question about "
                "team/resource model') — do NOT memorize these specific facts."
            )

        lines.append("")
        return "\n".join(lines)


    # ─── Full Analysis Pipeline ────────────────────────────────────

    def full_analysis(self, save_to: str = None):
        """
        Run complete analysis: redundancy report + root information-gain analysis + LLM reflection.
        Optionally save strategy learnings to a file.
        
        Args:
            save_to: Path to save strategy learnings (e.g., 'strategy_memory.txt')
        
        Returns:
            dict with redundancy report and strategy learnings
        """
        print("\n--- Step 1: Redundancy Analysis ---")
        redundancy = self.print_redundancy_report()

        print("\n--- Step 2: Root Information Gain Analysis ---")
        root_information_gain = self.analyze_root_information_gain()

        print("\n--- Step 3: LLM Reflection ---")
        reflection = self.reflect_on_decomposition()
        strategy = reflection.get("response") if reflection else None

        if save_to and strategy:
            with open(save_to, "w") as f:
                f.write(strategy)
            print(f"\nStrategy learnings saved to: {save_to}")

        return {
            "redundancy_report": redundancy,
            "root_information_gain": root_information_gain,
            "strategy_learnings": strategy,
            "reflection": reflection,
        }


# ─── CLI ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python optimizer.py <run_dir> [--pickle] [--reflect] [--save <path>]")
        print("  e.g. python optimizer.py reverse_tree_outputs/rtcdp --reflect")
        print("  e.g. python optimizer.py reverse_tree_outputs/marketto --pickle --reflect --save strategy.txt")
        sys.exit(1)

    run_dir = sys.argv[1]
    use_pickle = "--pickle" in sys.argv
    do_reflect = "--reflect" in sys.argv
    save_path = None
    if "--save" in sys.argv:
        save_idx = sys.argv.index("--save")
        if save_idx + 1 < len(sys.argv):
            save_path = sys.argv[save_idx + 1]

    opt = TreeOptimizer(run_dir=run_dir, use_pickle=use_pickle)

    if do_reflect:
        opt.full_analysis(save_to=save_path)
    else:
        opt.print_redundancy_report()
