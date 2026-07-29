"""
breaks down the task into more and more granular parts before executing them 
Maybe have a base level like a knowledge base that prevents it for breaking the task into more and more granular part 
otherwise it will break ki ABCD learn karne ko it'll do

"""

import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import deque, defaultdict

from tqdm import tqdm
from qwen import QwenManager
from utils import get_results_from_web_timed,scrape_webpage



class ReverseTree:
    def __init__(self, max_workers: int = 10):
        self.actor = QwenManager()  # Acts on the task 
        self.critique = QwenManager()  # Critiques the actor's actions

        self.answer_dict = {}

        self.question_reverse_tree = {}
        self.thinking_reverse_tree = {}
        self.search_queries = {}
        self.thinking_search_queries = {}
        self.lock = threading.Lock()
        self.max_workers = max_workers
        self.visited = set()

    def _extract_questions(self, response: str,thing_to_extract = "question") -> list[str]:
        system_prompt = f"""You are a {thing_to_extract} extraction assistant. Your task is to extract the {thing_to_extract} from the response. Output format:
        Return ONLY a valid JSON list of strings.
        Example:
        ["What is the main objective?", "How does this system work?"]
        """
        user_prompt = f"""Response: {response}"""
        return self.actor.call([{"role":"user", "content": user_prompt}],system_prompt = system_prompt)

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


    def question_breakdown(self, question: str, thinking= False) -> list[str]:
        system_prompt = """You are a question decomposition assistant.
Your task:
Given a complex question, break it down into a minimal set of simpler, atomic sub-questions that must be answered to fully solve the original question. 

Guidelines:
1. Each sub-question must be clear, specific, and independently answerable.
2. Do NOT restate or paraphrase the original question.
3. Do NOT include unnecessary or redundant questions.
4. Ensure the sub-questions logically cover all reasoning steps required to solve the original question.
5. If the question is already atomic, return an empty list.
""" if not thinking else """You are a question decomposition assistant.
Your task:
Given a complex question, break it down into a minimal set of simpler, atomic sub-questions that must be answered to fully solve the original question. 
Think before answering.

Guidelines:
1. Each sub-question must be clear, specific, and independently answerable.
2. Do NOT restate or paraphrase the original question.
3. Do NOT include unnecessary or redundant questions.
4. Ensure the sub-questions logically cover all reasoning steps required to solve the original question.
5. If the question is already atomic, return an empty list.
"""
        user_prompt = f"""Question: {question}"""
        response = self.actor.call([{"role":"user", "content": user_prompt}],system_prompt = system_prompt) # will contain the set of questions with explainations
        list_of_questions = self.parse_response(self._extract_questions(response)) # returns the set of questions along with the raw response
        
        with self.lock:
            self.question_reverse_tree[question] = list_of_questions
            self.thinking_reverse_tree[question] = response
            self.visited.add(question)
            
        return list_of_questions,response
    
    def reverse_tree_generate_questions(self, initial_question: str, max_depth: int = 3, current_depth: int = 0,thinking = False):
        # Using BFS (layer by layer) with ThreadPoolExecutor to prevent deadlocks and optimize performance.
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
                future_to_question = {executor.submit(self.question_breakdown, q,thinking): q for q in to_process}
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

    def generate_search_queries(self,question: str) -> list[str]:
        system_prompt = """You are a search query generation assistant.
Your task: Generate a list of search queries that can be used to find the answer to the given question.

Guidelines:
1. Generate 3-5 search queries.
2. Each search query should be concise and specific.
3. Use different phrasing and keywords for each query.
4. Include variations in search strategy (e.g., direct question, keyword-based, specific entity search).
5. Avoid generic or overly broad queries.
"""
        user_prompt = f"""Question: {question}"""
        response = self.actor.call([{"role":"user", "content": user_prompt}],system_prompt = system_prompt) # will contain the set of questions with explainations
        list_of_search_queries = self.parse_response(self._extract_questions(response,thing_to_extract="search queries")) # returns the set of questions along with the raw response
        
        with self.lock:
            self.search_queries[question] = list_of_search_queries
            self.thinking_search_queries[question] = response
            self.visited.add(question)
            
        return list_of_search_queries,response

    def _extract_answer_from_web_content(self,search_query,scraped_web_content,question):
        system_prompt = """
        You are a web contennt analyser for a particular question. So there is a question for which you did a web search query and got some web content.
        Your task is to extract all the learning from that web content for that particular question.
        """
        user_prompt = f"""
        Question: {question}
        Search Query: {search_query}
        Web Content: {scraped_web_content}
        """
        response = self.actor.call([{"role":"user", "content": user_prompt}],system_prompt = system_prompt) # will contain the set of questions with explainations
        return response 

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
        
    def critique_answer(self, answer, question):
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
        Question: {question}
        Learnings: {answer}
        """
        response = self.actor.call([{"role":"user", "content": user_prompt}],system_prompt = system_prompt) # will contain the set of questions with explainations
        return self.parse_evaluation_json(response)

    def get_answer(self,question: str) -> str:
        search_queries,cot = self.generate_search_queries(question)
        for query in search_queries:
            print("Query:  ",query)
            urls = get_results_from_web_timed(query)
            count = 0
            scraped_web_content = ""
            for url in urls:
                print(f"{count}-Scraping: ", url["url"][:70])
                scraped_web_content += scrape_webpage(url["url"])
                scraped_web_content += "\n\n"+"="*100+"\n\n"
                count += 1
                if count >2:
                    break
            
            answer = self._extract_answer_from_web_content(query,scraped_web_content,question)
            print("Answer generated - Critiquing answer")
            critique = self.critique_answer(answer,question)
            if critique["is_correct"] and critique["is_sufficient"]:
                print("Answer is correct and sufficient")
                return answer,critique
            else:
                print("Answer is not correct or sufficient, doing more searches")
                continue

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
        
    def _build_scratchpad(self, questions):
        """Build a scratchpad string from already-answered questions in answer_dict."""
        entries = []
        for q in questions:
            if q in self.answer_dict:
                answer, _critique = self.answer_dict[q]
                entries.append(f"Q: {q}\nA: {answer}")
        if not entries:
            return ""
        return "\n\n---\n\n".join(entries)

    def _get_answer_with_scratchpad(self, question, scratchpad=""):
        """
        Answer a question, optionally injecting a scratchpad of prior Q&A pairs
        as background context.  Delegates to self.get_answer().
        """
        if scratchpad:
            augmented_question = (
                f"{question}\n\n"
                f"[Context from related sub-question answers — use as background knowledge]\n"
                f"{scratchpad}"
            )
        else:
            augmented_question = question
        return self.get_answer(augmented_question)

    def _find_siblings(self, node):
        """Return all siblings of a node (children of the same parent)."""
        for _parent, children in self.question_reverse_tree.items():
            if node in children:
                return children
        return []

    # ── Main solve pipeline ──

    def solve(self, original_question, max_depth):
        """
        Pipeline:
          1. Decompose the question into a reverse tree of sub-questions (top-down).
          2. Solve bottom-up via BFS from the deepest level to the root.
             - Within each parent's children, solve sequentially so each new
               child sees its already-solved siblings in the scratchpad.
             - After all children are answered, solve the parent using the
               children's scratchpad.
          3. Every answer is judged by the critique model.
        """
        # ── Step 1: build the question tree ──
        print("[INFO] Solving question:", original_question)
        print("[INFO] Breaking down question into reverse tree...")
        self.reverse_tree_generate_questions(original_question, max_depth)
        print("[INFO] Question breakdown done.")

        # ── Step 2: collect nodes per level (BFS) ──
        print("[INFO] Number of nodes at each level:")
        levels = self.nodes_by_level(self.question_reverse_tree, original_question)


        # ── Step 3: solve bottom-up (deepest level → root) ──
        deepest_level = max(levels.keys()) if levels else 0

        for level in range(deepest_level, -1, -1):
            nodes_at_level = levels.get(level, [])
            print(f"\n[INFO] === Processing level {level} ({len(nodes_at_level)} nodes) ===")

            for node in nodes_at_level:
                children = self.question_reverse_tree.get(node, [])

                if not children:
                    # ── Leaf node: solve directly ──
                    if node not in self.answer_dict:
                        siblings = self._find_siblings(node)
                        scratchpad = self._build_scratchpad(siblings)
                        print(f"  [LEAF] Solving: {node}...")
                        result = self._get_answer_with_scratchpad(node, scratchpad)
                        if result:
                            answer, critique = result
                            self.answer_dict[node] = (answer, critique)
                            print(f"  [LEAF] ✓ Answered: {node}")
                        else:
                            print(f"  [LEAF] ✗ Could not answer: {node}")
                else:
                    # ── Internal node: ensure every child is answered first ──
                    for child in children:
                        if child not in self.answer_dict:
                            scratchpad = self._build_scratchpad(children)
                            print(f"  [CHILD] Solving: {child}...")
                            result = self._get_answer_with_scratchpad(child, scratchpad)
                            if result:
                                answer, critique = result
                                self.answer_dict[child] = (answer, critique)
                                print(f"  [CHILD] ✓ Answered: {child}")
                            else:
                                print(f"  [CHILD] ✗ Could not answer: {child}")

                    # ── Solve the parent node using children scratchpad ──
                    scratchpad = self._build_scratchpad(children)
                    print(f"  [NODE] Solving with scratchpad ({len(children)} children): {node}...")
                    result = self._get_answer_with_scratchpad(node, scratchpad)
                    if result:
                        answer, critique = result
                        self.answer_dict[node] = (answer, critique)
                        print(f"  [NODE] ✓ Answered: {node}")
                    else:
                        print(f"  [NODE] ✗ Could not answer: {node}")

        # ── Final result ──
        if original_question in self.answer_dict:
            final_answer, final_critique = self.answer_dict[original_question]
            print(f"\n[INFO] === FINAL ANSWER ===")
            print(f"Answer: {final_answer[:500]}")
            print(f"Critique: {final_critique}")
            return final_answer, final_critique
        else:
            print("[WARN] Could not produce a final answer for the root question.")
            return None, None

        


                




        


            


            
                



    
        

        
