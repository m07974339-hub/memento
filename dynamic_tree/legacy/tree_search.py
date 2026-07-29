
import heapq
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Tuple

from qwen import QwenManager
from utils import get_results_from_web_timed, scrape_webpage
from value_function import Value_Calculator


@dataclass
class SearchNode:
    query: str
    depth: int = 0
    estimated_score: float = 0.5
    actual_score: float = -1.0
    report: str = ""
    cot: str = ""
    parent_query: str = ""
    parent_report: str = ""
    expanded: bool = False
    processed: bool = False
    children_queries: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "query": self.query,
            "depth": self.depth,
            "estimated_score": self.estimated_score,
            "actual_score": self.actual_score,
            "report": self.report,
            "cot": self.cot,
            "parent_query": self.parent_query,
            "expanded": self.expanded,
            "processed": self.processed,
            "children_queries": self.children_queries,
        }


SEED_QUERY_SYSTEM_PROMPT = """\
You are an expert B2B research strategist.
Given a Seller Company, its Product, and a Customer Company, generate exactly {n} diverse,
high-quality web search queries that would help uncover strategic signals useful for building
a compelling value proposition for selling the product to the customer.

Rules:
- Each query must target a DIFFERENT research dimension (pain points, financials,
  tech stack, leadership priorities, competitor landscape, digital transformation, etc.)
- Be specific — use company names, product names, industry terms.
- Output ONLY a JSON list of strings, nothing else.

Example output:
["query one", "query two", "query three"]
"""

SEED_QUERY_USER_PROMPT = """\
Seller Company: {seller}
Product: {product}
Customer Company: {customer}
"""

PAGE_INSIGHT_SYSTEM_PROMPT = """\
You are a senior B2B research analyst.
You are given raw scraped text from a single web page found via a search query.
Your task is to extract ALL strategically useful insights from this page.

Extract:
- Pain points, challenges, and business problems mentioned
- Technology decisions, migrations, or infrastructure details
- Financial data, budgets, spending, and cost information
- Named initiatives, programmes, contracts, or projects
- Leadership quotes, executive statements, or strategic priorities
- Competitive mentions or vendor comparisons
- Operational metrics, KPIs, or performance data
- Compliance, security, or regulatory requirements

Rules:
- Preserve concrete facts, numbers, dates, names.
- Ignore boilerplate, cookie notices, navigation, and irrelevant content.
- If the page has NO useful B2B signals, respond with: "NO USEFUL INSIGHTS"
- Be concise but miss nothing important.
"""

PAGE_INSIGHT_USER_PROMPT = """\
Search Query: "{query}"
Source URL: {url}

--- Page Content ---
{page_text}
---
Extract all strategically useful insights.
"""

COMBINE_INSIGHTS_SYSTEM_PROMPT = """\
You are a senior B2B research analyst.
You are given individual insights extracted from multiple web pages, all found for a
particular search query.

Your task is to synthesise these insights into a single, well-structured research report.

Rules:
- Merge duplicate information across sources.
- Preserve concrete facts, numbers, dates, names.
- Organise under clear thematic headings.
- Cite which source(s) support each finding when possible.
- Keep it concise but comprehensive — no filler.
"""

COMBINE_INSIGHTS_USER_PROMPT = """\
Search Query: "{query}"

--- Insights from Individual Pages ---
{all_insights}
---
Produce the synthesised research findings report.
"""

CHILD_QUERY_SYSTEM_PROMPT = """\
You are an expert B2B research strategist performing a DEPTH-FIRST search to build a strong
value proposition between a Seller Company and a Customer Company.

You are given:
1. A parent search query that was already executed
2. The research report generated from that parent query
3. The parent query's score (how useful it was)
4. Accumulated learning rules from previous iterations
5. The full history of past queries and scores

Your task: Generate exactly {n} NEW child search queries that DIG DEEPER into the
promising signals found in the parent's research report.

Rules:
- Each child query must REFINE or DEEPEN a specific signal found in the parent report.
- If the parent report mentions a specific initiative, program, contract, person, or
  technology — create queries that investigate those in more detail.
- Be MORE specific than the parent query, not broader.
- Use search operators (site:, intitle:, filetype:, "exact phrases") aggressively.
- Do NOT repeat any previously tried query.
- Apply the learning rules from the scratchpad.

Output ONLY a JSON list of strings, nothing else.
Example: ["query one", "query two", "query three"]
"""

CHILD_QUERY_USER_PROMPT = """\
Seller company: {seller}
Customer company: {customer}
Product: {product}

=== Parent Query (score: {parent_score:.2f}) ===
{parent_query}

=== Parent Research Report ===
{parent_report}

=== Accumulated Learning Rules ===
{scratchpad}

=== All Previous Queries and Scores ===
{search_text}

Generate {n} child queries that dig deeper into the most promising signals from the parent report.
"""

REFLECTION_SYSTEM_PROMPT = """\
You are an expert B2B research strategist optimizing web search queries to build a strong
value proposition between a Seller Company and a Customer Company.

You previously generated search queries and received a numerical value score for each query
indicating how useful the query was (higher = more strategically valuable for value
proposition building).

Your task is to reflect deeply on those past queries and their scores.

You must:

1. Analyze patterns across HIGH-scoring queries.
   - What made them effective?
   - What type of intent did they capture?
   - Were they specific? Targeted? Time-bound? Source-constrained?

2. Analyze LOW-scoring queries.
   - Why were they weak?
   - Too generic? Too broad? Redundant? Irrelevant?
   - Poor operator usage? Wrong domain targeting?

3. Extract transferable learning principles.
   - What query structures should be repeated?
   - What patterns should be avoided?
   - What operators (site:, filetype:, intitle:, etc.) worked well?

4. Identify missing research angles.
   - What important dimensions have not yet been explored?
   - What signals are still needed to build a compelling value proposition?

Be analytical. Do not summarize — reason.
Focus on strategic improvement, not surface observations.

Output in this exact structure:

=== Reflection on High-Scoring Queries ===
…

=== Reflection on Low-Scoring Queries ===
…

=== Extracted Learning Rules ===
1.
2.
3.
…

=== Missing Research Angles ===
- Angle 1:
- Angle 2:
…
"""

REFLECTION_USER_PROMPT = """\
Seller company: {seller}
Customer company: {customer}
Product: {product}

Search queries and their scores:
{search_text}
"""

class TreeSearch:

    def __init__(self, sample, queries_per_expansion=3, urls_per_query=5,
                 expansion_threshold=0.4, reflect_every_k=3, output_dir=None):

        self.sample = sample
        self.customer = sample["customer_company"]
        self.seller = sample["seller_company"]
        self.product = sample["products"][0] if isinstance(sample["products"], list) else sample["products"]
        self.ground_truth_VPs = sample["ground_truth_pitch"]["Value_Proposition"]
        self.end_date = sample.get("published_date")

        self.queries_per_expansion = queries_per_expansion
        self.urls_per_query = urls_per_query
        self.expansion_threshold = expansion_threshold
        self.reflect_every_k = reflect_every_k

        if output_dir is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            safe_customer = re.sub(r'[^\w]+', '_', self.customer)[:30]
            output_dir = os.path.join("outputs", "tree_search_runs", f"{safe_customer}_{timestamp}")
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

        self.model = QwenManager(log_path=os.path.join(self.output_dir, "llm_calls.jsonl"))
        self.scorer = Value_Calculator()

        self.pq = []
        self.nodes: Dict[str, SearchNode] = {}
        self.scratchpad = ""
        self.reflections = []
        self.nodes_processed = 0
        self._counter = 0

    def _push(self, node):
        self._counter += 1
        heapq.heappush(self.pq, (-node.estimated_score, self._counter, node.query))

    def _pop_best_unprocessed(self):
        while self.pq:
            neg_score, _, query = heapq.heappop(self.pq)
            node = self.nodes.get(query)
            if node and not node.processed:
                return node
        return None

    def _parse_query_list(self, text):
        match = re.search(r'\[.*?\]', text, re.DOTALL)
        if match:
            try:
                queries = json.loads(match.group())
                if isinstance(queries, list):
                    return [str(q).strip() for q in queries if str(q).strip()]
            except json.JSONDecodeError:
                pass
        lines = [l.strip() for l in text.strip().splitlines() if l.strip()]
        queries = []
        for line in lines:
            cleaned = re.sub(r'^[\d]+[.)]\s*', '', line).strip().strip('"').strip("'")
            if cleaned and len(cleaned) > 10:
                queries.append(cleaned)
        return queries

    def _format_query_scores(self):
        lines = []
        for q, node in self.nodes.items():
            if node.processed:
                depth_marker = "  " * node.depth + f"[d={node.depth}]"
                lines.append(f'{depth_marker} "{q}" — score: {node.actual_score:.2f}')
        return "\n".join(lines)

    def _extract_section(self, text, section_name):
        pattern = rf'===\s*{re.escape(section_name)}\s*===\s*\n(.*?)(?=\n===|\Z)'
        match = re.search(pattern, text, re.DOTALL)
        return match.group(1).strip() if match else ""

    def _save_state(self):
        state = {
            "sample": self.sample,
            "nodes_processed": self.nodes_processed,
            "tree": {q: n.to_dict() for q, n in self.nodes.items()},
            "scratchpad": self.scratchpad,
            "reflections": self.reflections,
            "pq_snapshot": [(-neg_s, q) for neg_s, _, q in self.pq],
        }
        with open(os.path.join(self.output_dir, "run_state.json"), "w", encoding="utf-8") as f:
            json.dump(state, f, ensure_ascii=False, indent=2)

        with open(os.path.join(self.output_dir, "scratchpad.txt"), "w", encoding="utf-8") as f:
            f.write(self.scratchpad)

        with open(os.path.join(self.output_dir, "query_scores.txt"), "w", encoding="utf-8") as f:
            f.write(f"=== Tree Search Results ({self.nodes_processed} nodes processed) ===\n\n")
            for q, n in sorted(self.nodes.items(), key=lambda x: -x[1].actual_score if x[1].processed else 0):
                if n.processed:
                    indent = "  " * n.depth
                    tag = " [expanded]" if n.expanded else (" [pruned]" if n.actual_score < self.expansion_threshold else "")
                    f.write(f"{indent}{n.actual_score:.2f}  (d={n.depth}) {q}{tag}\n")

        print(f"  [💾 Saved to {self.output_dir}]")

    def generate_seed_queries(self):
        print(f"\n{'='*60}")
        print(f"Generating {self.queries_per_expansion} seed queries...")
        print(f"{'='*60}")

        response = self.model.call(
            messages=[{"role": "user", "content": SEED_QUERY_USER_PROMPT.format(
                seller=self.seller, customer=self.customer, product=self.product)}],
            system_prompt=SEED_QUERY_SYSTEM_PROMPT.format(n=self.queries_per_expansion),
            temperature=0.7,
        )
        queries = self._parse_query_list(response)[:self.queries_per_expansion]

        nodes = []
        for q in queries:
            node = SearchNode(query=q, depth=0, estimated_score=0.5)
            self.nodes[q] = node
            self._push(node)
            nodes.append(node)
            print(f"  → Seed (est=0.50, d=0): {q}")
        return nodes

    def _extract_page_insight(self, query, url, page_text):
        response = self.model.call(
            messages=[{"role": "user", "content": PAGE_INSIGHT_USER_PROMPT.format(
                query=query, url=url, page_text=page_text[:5000])}],
            system_prompt=PAGE_INSIGHT_SYSTEM_PROMPT,
            temperature=0.3,
            max_tokens=2000,
        )
        return response or ""

    def process_node(self, node):
        print(f"\n  [Processing d={node.depth}] {node.query}")

        results = get_results_from_web_timed(node.query, end_date=self.end_date, max_results=self.urls_per_query)
        if not results:
            print(f"    ⚠ No search results")
            node.processed = True
            node.actual_score = 0.0
            return 0.0

        scraped_pages = []
        for r in results:
            url = r.get("href") or r.get("url", "")
            if not url:
                continue
            text = scrape_webpage(url)
            if text and len(text) > 100:
                scraped_pages.append((url, text))
                print(f"    ✓ Scraped: {url}")

        if not scraped_pages:
            print(f"    ⚠ No usable content scraped")
            node.processed = True
            node.actual_score = 0.0
            return 0.0

        print(f"    ⚡ Extracting insights from {len(scraped_pages)} pages in parallel...")
        page_insights = {}
        with ThreadPoolExecutor(max_workers=len(scraped_pages)) as executor:
            future_to_url = {
                executor.submit(self._extract_page_insight, node.query, url, text): url
                for url, text in scraped_pages
            }
            for future in as_completed(future_to_url):
                url = future_to_url[future]
                try:
                    insight = future.result()
                    if insight and "NO USEFUL INSIGHTS" not in insight.upper():
                        page_insights[url] = insight
                        print(f"    📝 Insights extracted: {url[:70]}")
                    else:
                        print(f"    ⊘ No useful insights: {url[:70]}")
                except Exception as e:
                    print(f"    ✗ Failed: {url[:50]}: {e}")

        if not page_insights:
            print(f"    ⚠ No useful insights from any page")
            node.processed = True
            node.actual_score = 0.0
            return 0.0

        all_insights = "\n\n".join(f"### Source: {url}\n{insight}" for url, insight in page_insights.items())
        print("Insights  = ",all_insights)
        print("-"*100)
        report = self.model.call(
            messages=[{"role": "user", "content": COMBINE_INSIGHTS_USER_PROMPT.format(
                query=node.query, all_insights=all_insights)}],
            system_prompt=COMBINE_INSIGHTS_SYSTEM_PROMPT,
            temperature=0.3,
            max_tokens=10000,
        )
        print("Report = ",report)
        print("-"*100)
        if not report:
            print(f"    ⚠ Report synthesis failed")
            node.processed = True
            node.actual_score = 0.0
            return 0.0

        score_dict, cot = self.scorer.promisingness_score(
            query=node.query,
            product_description=self.product,
            customer_company=self.customer,
            report_text=report,
            list_of_VPs=self.ground_truth_VPs,
        )
        score_val = list(score_dict.values())[0]

        node.report = report
        node.cot = cot
        print("="*100)
        print(cot)
        print("="*100)
        node.actual_score = score_val
        node.processed = True
        self.nodes_processed += 1

        print(f"    ★ Score: {score_val:.2f} (d={node.depth})")
        return score_val

    def expand_node(self, node):
        print(f"\n  [Expanding d={node.depth}] {node.query} (score={node.actual_score:.2f})")

        response = self.model.call(
            messages=[{"role": "user", "content": CHILD_QUERY_USER_PROMPT.format(
                seller=self.seller, customer=self.customer, product=self.product,
                parent_query=node.query, parent_score=node.actual_score,
                parent_report=node.report[:3000],
                scratchpad=self.scratchpad or "(none yet)",
                search_text=self._format_query_scores() or "(none yet)",
                n=self.queries_per_expansion)}],
            system_prompt=CHILD_QUERY_SYSTEM_PROMPT.format(n=self.queries_per_expansion),
            temperature=0.7,
        )

        queries = self._parse_query_list(response)[:self.queries_per_expansion]
        queries = [q for q in queries if q not in self.nodes]

        children = []
        for q in queries:
            child = SearchNode(
                query=q, depth=node.depth + 1, estimated_score=node.actual_score,
                parent_query=node.query, parent_report=node.report[:2000],
            )
            self.nodes[q] = child
            self._push(child)
            children.append(child)
            print(f"    → Child (est={node.actual_score:.2f}, d={child.depth}): {q}")

        node.expanded = True
        node.children_queries = [c.query for c in children]
        return children

    def reflect(self):
        print(f"\n  [Reflecting on {self.nodes_processed} processed nodes...]")

        response = self.model.call(
            messages=[{"role": "user", "content": REFLECTION_USER_PROMPT.format(
                seller=self.seller, customer=self.customer,
                product=self.product, search_text=self._format_query_scores())}],
            system_prompt=REFLECTION_SYSTEM_PROMPT,
            temperature=0.4,
            max_tokens=10000,
        )

        if response:
            self.reflections.append(response)
            learning_rules = self._extract_section(response, "Extracted Learning Rules")
            missing_angles = self._extract_section(response, "Missing Research Angles")
            entry = f"\n\n--- After {self.nodes_processed} nodes ---"
            if learning_rules:
                entry += f"\n=== Extracted Learning Rules ===\n{learning_rules}"
            if missing_angles:
                entry += f"\n=== Missing Research Angles ===\n{missing_angles}"
            self.scratchpad += entry
            print(f"  [Scratchpad updated. Total: {len(self.scratchpad)} chars]")

    def run(self, max_nodes=15):
        self.generate_seed_queries()

        while self.nodes_processed < max_nodes:
            node = self._pop_best_unprocessed()
            if node is None:
                print("\n  ⚠ No more nodes to process. Stopping.")
                break

            print(f"\n{'='*60}")
            print(f"[Node {self.nodes_processed + 1}/{max_nodes}]  "
                  f"Depth={node.depth}  Est={node.estimated_score:.2f}  "
                  f"PQ size={len(self.pq)}")
            print(f"{'='*60}")

            score = self.process_node(node)

            if score >= self.expansion_threshold:
                self.expand_node(node)
            else:
                print(f"  ✂ Pruned (score {score:.2f} < threshold {self.expansion_threshold})")

            if self.nodes_processed % self.reflect_every_k == 0:
                self.reflect()

            self._save_state()

        processed_nodes = [n for n in self.nodes.values() if n.processed]
        best_node = max(processed_nodes, key=lambda n: n.actual_score) if processed_nodes else SearchNode(query="(none)")

        print(f"\n{'='*60}")
        print(f"[DONE] {self.nodes_processed} nodes processed")
        print(f"Best: (score={best_node.actual_score:.2f}, d={best_node.depth}) {best_node.query}")
        print(f"{'='*60}")

        print("\n=== TREE VIEW ===")
        self._print_tree()

        return {
            "best_query": best_node.query,
            "best_score": best_node.actual_score,
            "best_report": best_node.report,
            "tree": {q: n.to_dict() for q, n in self.nodes.items()},
            "scratchpad": self.scratchpad,
        }

    def _print_tree(self):
        roots = [n for n in self.nodes.values() if n.depth == 0]
        for root in roots:
            self._print_subtree(root, "")

    def _print_subtree(self, node, prefix):
        score_str = f"{node.actual_score:.2f}" if node.processed else "pending"
        status = "✂" if (node.processed and not node.expanded and node.actual_score < self.expansion_threshold) else ""
        print(f"{prefix}[{score_str}] {node.query} {status}")
        for child_q in node.children_queries:
            child = self.nodes.get(child_q)
            if child:
                self._print_subtree(child, prefix + "  ├── ")


if __name__ == "__main__":
    sample = {
        "customer_company": "HM Revenue & Customs",
        "seller_company": "Fujitsu",
        "industry": "Technology",
        "products": ["Cloud Services for Microsoft Azure"],
        "story_url": "https://global.fujitsu/vi-apac/customer-stories/cs-hmrc-20220610",
        "published_date": "2022-06-10",
        "ground_truth_pitch": {
            "customer_challenge": "HMRC needed to transform over 650 complex business services from legacy environments to a combination of public cloud and Crown Hosting private cloud as part of their 'Securing our Technical Future' (SOTF) programme.",
            "Value_Proposition": [
                "Seamless migration of 13 core business services to Microsoft Azure, improving processes and technical capability.",
                "Development of a robust framework for future migrations to Azure Cloud.",
                "Close collaboration and joint agile team approach to ensure smooth execution and adherence to security controls.",
                "Utilization of advanced tools like Azure Migrate for efficient rehosting and replatforming.",
                "Enhanced communication and responsibility definition through detailed RACI charts and structured workshops."
            ],
            "business_outcomes": [
                "Successful migration of 13 core business services to Azure Cloud.",
                "Improved customer processes and technical capability.",
                "Establishment of a framework for future cloud migrations.",
                "Enhanced efficiency and effectiveness in HMRC's digital transformation journey."
            ],
        },
    }

    ts = TreeSearch(sample, queries_per_expansion=3, urls_per_query=5,
                    expansion_threshold=0.4, reflect_every_k=3)
    result = ts.run(max_nodes=12)
