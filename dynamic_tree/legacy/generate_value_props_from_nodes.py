import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed

from qwen import QwenManager


DEFAULT_BASE_PATH = (
    "/home/colligo/webasasignal/tree_based_method/"
    "experiment_data/max_agent_10_bud_10/runs"
)
DEFAULT_OUTPUT_FILENAME = "generated_value_props_from_nodes.json"
DEFAULT_AGGREGATE_OUTPUT = "generated_value_props_from_nodes_all.json"

PROMPT = """
You are given:
- the seller company, consumer company, industry, and product(s)
- Q/A of all the research nodes except the root node

Your task is to produce exactly 5 strong value propositions for selling the product(s) to the consumer company.

Rules:
- Use only the provided node Q/A evidence.
- Tailor the value propositions to the specific consumer company.
- Make them concrete and sales-useful, not generic fluff.
- Return ONLY a valid JSON list of exactly 5 strings.
"""

SYSTEM_PROMPT = (
    "You are a senior B2B enterprise sales strategist. "
    "Use only the provided node Q/A evidence. "
    "Return ONLY a valid JSON list of exactly 5 strings."
)


def read_text(path, default=""):
    try:
        with open(path, "r", encoding="utf-8") as handle:
            return handle.read()
    except FileNotFoundError:
        return default


def load_json(path, default=None):
    if default is None:
        default = {}
    try:
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def extract_json_list(text):
    text = (text or "").strip()
    if not text:
        return []

    start = text.find("[")
    end = text.rfind("]")
    if start != -1 and end != -1 and end > start:
        try:
            parsed = json.loads(text[start:end + 1])
            if isinstance(parsed, list):
                return [str(item).strip() for item in parsed if str(item).strip()]
        except json.JSONDecodeError:
            pass

    lines = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        line = line.lstrip("-*").strip()
        if line:
            lines.append(line)
    return lines[:5]


def get_root_question(sample_path):
    root_question = read_text(os.path.join(sample_path, "initial_question.txt")).strip()
    if root_question:
        return root_question

    question_tree = load_json(os.path.join(sample_path, "question_tree.json"), {})
    if isinstance(question_tree, dict) and question_tree:
        return next(iter(question_tree))
    return None


def build_non_root_qa(sample_path, per_answer_chars=2500, max_total_chars=120000):
    answers = load_json(os.path.join(sample_path, "answers.json"), {})
    root_question = get_root_question(sample_path)

    blocks = []
    total_chars = 0

    for question, payload in answers.items():
        if question == root_question:
            continue

        answer = payload.get("answer", "") if isinstance(payload, dict) else str(payload)
        answer = answer.strip()
        if not answer:
            continue

        if len(answer) > per_answer_chars:
            answer = answer[:per_answer_chars].rstrip() + "\n...[TRUNCATED]..."

        block = f"Q: {question}\nA: {answer}"
        if total_chars + len(block) > max_total_chars:
            break

        blocks.append(block)
        total_chars += len(block) + 2

    return "\n\n".join(blocks), root_question, len(blocks)


def build_user_prompt(sample_path):
    sample_input = load_json(os.path.join(sample_path, "sample_input.json"), {})
    non_root_qa, root_question, qa_count = build_non_root_qa(sample_path)

    seller_company = sample_input.get("seller_company", "")
    customer_company = sample_input.get("customer_company", "")
    industry = sample_input.get("industry", "")
    products = sample_input.get("products", [])

    products_text = "\n".join(f"- {product}" for product in products) if products else "- (unknown)"
    qa_text = non_root_qa if non_root_qa else "(no non-root node answers found)"

    return f"""{PROMPT.strip()}

Seller company: {seller_company}
Consumer company: {customer_company}
Industry: {industry}

Products:
{products_text}

Root question excluded:
{root_question or "(unknown)"}

Node QA evidence only (non-root nodes, count={qa_count}):
{qa_text}
"""


def process_run(model, base_path, run_name, output_filename):
    sample_path = os.path.join(base_path, run_name)
    user_prompt = build_user_prompt(sample_path)

    response = model.call(
        [{"role": "user", "content": user_prompt}],
        system_prompt=SYSTEM_PROMPT,
        thinking=True,
    )

    raw_text = response.get("message") or response.get("full_text") or ""
    value_props = extract_json_list(raw_text)[:5]

    result = {
        "value_propositions": value_props,
        "raw_response": raw_text,
    }

    output_path = os.path.join(sample_path, output_filename)
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, ensure_ascii=False)

    return run_name, result


def generate_value_props_for_all_runs_parallel(
    base_path=DEFAULT_BASE_PATH,
    output_filename=DEFAULT_OUTPUT_FILENAME,
    aggregate_output=DEFAULT_AGGREGATE_OUTPUT,
    max_workers=50,
):
    run_names = sorted(
        run_name
        for run_name in os.listdir(base_path)
        if os.path.isdir(os.path.join(base_path, run_name))
    )

    model = QwenManager()
    aggregate_results = {}

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(process_run, model, base_path, run_name, output_filename): run_name
            for run_name in run_names
        }

        for future in as_completed(futures):
            run_name = futures[future]
            try:
                finished_run_name, result = future.result()
                aggregate_results[finished_run_name] = result
                print(
                    f"[OK] {finished_run_name}: generated "
                    f"{len(result['value_propositions'])} value propositions"
                )
            except Exception as exc:
                aggregate_results[run_name] = {
                    "value_propositions": [],
                    "error": str(exc),
                }
                print(f"[ERR] {run_name}: {exc}")

    aggregate_path = os.path.join(base_path, aggregate_output)
    with open(aggregate_path, "w", encoding="utf-8") as handle:
        json.dump(aggregate_results, handle, indent=2, ensure_ascii=False)

    print(f"[OK] Saved aggregate results to {aggregate_path}")
    return aggregate_results


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-path", default=DEFAULT_BASE_PATH)
    parser.add_argument("--output-filename", default=DEFAULT_OUTPUT_FILENAME)
    parser.add_argument("--aggregate-output", default=DEFAULT_AGGREGATE_OUTPUT)
    parser.add_argument("--max-workers", type=int, default=50)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    generate_value_props_for_all_runs_parallel(
        base_path=args.base_path,
        output_filename=args.output_filename,
        aggregate_output=args.aggregate_output,
        max_workers=args.max_workers,
    )
