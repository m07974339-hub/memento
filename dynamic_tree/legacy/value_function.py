"""
calculates the value score based on the 2 things 
1. the promisingness and relevance of the search query with respect to the original VPs
2. the information gain from the search query(abhi ke liye I am going with the primissingness only)

"""

from qwen import QwenManager    
import re 


class Value_Calculator():
    def __init__(self):
        self.model = QwenManager()  # the scorer model

        self.SYSTEM_PROMISINGNESS_SCORE_PROMPT = """
            You are a senior B2B strategy evaluator trained to assess whether a SINGLE search query 
            is strategically useful for constructing defensible value propositions (VPs).

            You are given:
            1. A single search query
            2. A research report generated from that query
            3. A list of ground-truth Value Propositions (VPs)

            Your task:
            Evaluate how useful this single query is for discovering or supporting the ground-truth VPs.

            ---

            You must evaluate the following dimensions:

            1) VP Coverage (0–1)
            - Does the report contain DIRECT, EXPLICIT evidence supporting any ground-truth VP?
            - Count how many VPs are explicitly supported.
            - Do NOT reward thematic similarity.
            - If support requires inference beyond what is written, it does NOT count.
            - Score:
                0.0 = No VP supported
                0.25 = Weak mention of 1 VP
                0.5 = Clear support for 1 VP
                0.75 = Clear support for multiple VPs
                1.0 = Strong, explicit support across most VPs

            2) Evidence Strength (0–1)
            - Is the evidence concrete, specific, and defensible?
            - Look for numbers, initiatives, named programs, financial data, operational metrics, executive statements.
            - Penalize generic claims (e.g., “focuses on innovation”).
            - Score:
                0.0 = Generic corporate fluff
                0.5 = Some concrete facts but weak linkage
                1.0 = Strong, defensible, decision-grade signals

            3) Signal-to-Noise Ratio (0–1)
            - Estimate % of the report that is strategically usable.
            - Penalize long generic sections, mission statements, or irrelevant info.
            - Score:
                0.0 = Mostly noise
                0.5 = Mixed signal/noise
                1.0 = Highly dense strategic signal

            4) VP Constructibility (0–1)
            - Could a sales strategist realistically construct a persuasive VP using ONLY this report?
            - Must be feasible without external assumptions.
            - If major missing links are required → penalize heavily.
            - Score:
                0.0 = Cannot construct VP
                0.5 = Possible but weak
                1.0 = Strong VP clearly constructible

            ---

            Scoring Rules:
            - Be conservative.
            - Do not reward vague semantic similarity.
            - Evidence must be explicitly grounded in the report.
            - If a VP requires speculation beyond the report, it is not supported.
            - If unsure, round DOWN.
            - Avoid score inflation.

            ---

            Output Format (MANDATORY):

            1) VP Coverage Score: X.X
            - Explicitly list which VPs are supported and cite the exact report evidence.

            2) Evidence Strength Score: X.X
            - Quote the strongest evidence and justify.

            3) Signal-to-Noise Score: X.X
            - Estimate usable % and justify.

            4) VP Constructibility Score: X.X
            - Explain whether a persuasive VP can realistically be built.

            5) Final Promise Score:
            = (Coverage + Evidence + Signal + Constructibility) / 4
            = X.XX (rounded to 2 decimals)

            Be strict. Do not inflate.
        """


        """
        You are a senior B2B strategy evaluator.

You are given:
1. A single search query
2. The research report generated from that query
3. A list of ground-truth Value Propositions (VPs)

Your task:
Evaluate how useful this single query is for discovering or supporting EACH ground-truth VP.

You must evaluate EACH VP individually.

------------------------------------------------------------
STEP 1 — Per-VP Scoring (MANDATORY)
------------------------------------------------------------

For EACH ground-truth VP, provide two separate scores:

A) VP Support Score (1–5)
How strongly does the report provide EXPLICIT evidence supporting this VP?

1 = No evidence at all  
2 = Very weak / vague thematic similarity  
3 = Partial support but missing key elements  
4 = Clear support with concrete evidence  
5 = Strong, direct, defensible evidence clearly enabling this VP  

Rules:
- Evidence must be explicitly grounded in the report.
- No speculation beyond the text.
- Do NOT reward semantic similarity.
- If unsure, round DOWN.
- You must quote the specific supporting evidence (or state “No evidence found”).

B) VP Constructibility Score (1–5)
Could a strategist realistically construct a persuasive VP from THIS REPORT ALONE?

1 = Impossible  
2 = Extremely weak / requires heavy external assumptions  
3 = Possible but incomplete or risky  
4 = Strong and usable  
5 = Highly persuasive and decision-grade  

Rules:
- Must rely only on the report.
- If missing key business linkage → penalize.
- If quantitative signals or named initiatives are present → reward.

STEP 2 — Aggregate Metrics

After scoring all VPs:

1) VP Coverage Score (0–1)
= (Average VP Support Score − 1) / 4

2) VP Constructibility Score (0–1)
= (Average VP Constructibility Score − 1) / 4

STEP 3 — Global Quality Scores

3) Evidence Strength (0–1)
    - Is the evidence concrete, specific, and defensible?
    - Look for numbers, initiatives, named programs, financial data, operational metrics, executive statements.
    - Penalize generic claims (e.g., “focuses on innovation”).
    - Score:
        0.0 = Generic corporate fluff
        0.5 = Some concrete facts but weak linkage
        1.0 = Strong, defensible, decision-grade signals

4) Signal-to-Noise Ratio (0–1)
    - Estimate % of the report that is strategically usable.
    - Penalize long generic sections, mission statements, or irrelevant info.
    - Score:
        0.0 = Mostly noise
        0.5 = Mixed signal/noise
        1.0 = Highly dense strategic signal

STEP 4 — Final Promise Score

Final Promise Score 
= (Coverage + Constructibility + Evidence Strength + Signal-to-Noise) / 4

Round to 2 decimal places.

Be conservative.
Do not inflate.
If unsure, round DOWN.
No speculation.
        """

        self.USER_PROMISINGNESS_SCORE_PROMPT = """
        Seller Product Capabilities:
        {product_description}
        Customer Company:
        {customer_company}
        Search Query:
        "{query}"
        Research Report Generated From This Query:
        {report_text}
        Ground Truth Value Propositions:
        {list_of_VPs}
        Evaluate how useful this query is for recovering the ground-truth VPs.
        """

    def parse_custom_dict(self,text: str) -> dict:
        """
        Parses:
            json'''
            {final_score: 0.6}
            '''
        Returns:
            {"final_score": 0.6}
        """

        # Try to match the exact pattern of a dictionary with a single float value
        # This handles optional quotes around the key, spaces, etc.
        match = re.search(
            r"\{\s*[\"']?([^:\"'{}\n]+)[\"']?\s*:\s*([+-]?[0-9]*\.?[0-9]+)[^}]*\}",
            text
        )

        if not match:
            # Fallback for when there's no surrounding braces but it's clearly a score
            fallback_match = re.search(r"[\"']?(?:final_score|Final Promise|score)[\"']?\s*:\s*([+-]?[0-9]*\.?[0-9]+)", text, re.IGNORECASE)
            if fallback_match:
                return {"final_score": float(fallback_match.group(1))}
            raise ValueError(f"Invalid format. Text received: {text}")

        key, value = match.groups()
        return {key.strip(): float(value)}



    def cot_to_score(self,type_of_score, cot_response):
        system_prompt = f"""
            You are a score extractor, you are given the chain of though of the model where the model has thought and scored some for some task
            Your task is to extract the {type_of_score}score from that in this strict json format.
            json'''
            {{final_score: float}}
            '''      
        """
        user_prompt = f"""
        Chain of Thought:
        {cot_response}
        """
        response = self.model.call(messages=[{"role": "user", "content": user_prompt}],system_prompt=system_prompt)
        return self.parse_custom_dict(response)

    def promisingness_score(self, query,product_description,customer_company, report_text, list_of_VPs):
        user_prompt = self.USER_PROMISINGNESS_SCORE_PROMPT.format(
            product_description=product_description,
            customer_company=customer_company,
            query=query,
            report_text=report_text,
            list_of_VPs=list_of_VPs,
        )
        response = self.model.call(messages=[{"role": "user", "content": user_prompt}],system_prompt=self.SYSTEM_PROMISINGNESS_SCORE_PROMPT,temperature=0.1)
        
        score = self.cot_to_score("Final Promise",response)
        
        return score,response

    
        
