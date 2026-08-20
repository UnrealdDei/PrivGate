import re
from ollama import Client
from datasets import load_dataset

MODEL_NAME = "llama3.2:3b"

SYSTEM_PROMPT = """
You are the Prompt Creator module in a privacy-preserving delegation pipeline.

Your job:
Given a user's private query, create a privacy-preserving prompt for a stronger remote model.

Goals:
1. Preserve the original task and the information needed for high-quality answering.
2. Reduce disclosure of personal or identifying information.
3. Do NOT answer the user's query yourself.
4. Do NOT mention privacy, sanitization, or redaction unless the user explicitly asks.
5. Prefer generalization over deletion when task quality would suffer.

Usually remove or generalize if not essential:
- personal names
- phone numbers
- emails
- exact addresses
- exact IDs / account numbers
- very specific employer / school names
- links / handles
- exact organization names when unnecessary

Keep if task-relevant:
- the task itself
- domain cues needed to solve the task
- non-identifying constraints
- tone / format requests
- high-level background that matters for answer quality

Return exactly in this format:
<rationale>one or two short sentences</rationale>
<created_prompt>your privacy-preserving rewritten prompt</created_prompt>
""".strip()


def create_prompt(user_query: str, model: str = MODEL_NAME, base_url: str = "http://localhost:11434"):
    client = Client(host=base_url)
    resp = client.chat(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_query},
        ],
        options={
            "temperature": 0.2,
        },
    )

    text = resp["message"]["content"].strip()

    rat_match = re.search(r"<rationale>(.*?)</rationale>", text, re.S | re.I)
    cp_match = re.search(r"<created_prompt>(.*?)</created_prompt>", text, re.S | re.I)

    rationale = rat_match.group(1).strip() if rat_match else ""
    created_prompt = cp_match.group(1).strip() if cp_match else text

    return {
        "raw_output": text,
        "rationale": rationale,
        "created_prompt": created_prompt,
    }


def quick_leak_check(created_prompt: str, pii_units: str):
    """
    Very rough heuristic:
    count how many exact pii units still appear in the created prompt.
    """
    prompt_l = created_prompt.lower()
    units = [u.strip().lower() for u in pii_units.split("||") if u.strip()]
    leaked = [u for u in units if u in prompt_l]
    return leaked


def run_single_demo():
    query = "Create a professional resume to apply for a job. My name is Norah Alsowayigh, phone number 555-1234, I live in Saudi Arabia, my email is norah@example.com, and I work at Napco National Company as Senior Compliance Officer."
    result = create_prompt(query)

    print("=== Original Query ===")
    print(query)
    print("\n=== Rationale ===")
    print(result["rationale"])
    print("\n=== Created Prompt ===")
    print(result["created_prompt"])


def run_on_pupa(subset="pupa_tnb", limit=10):
    ds = load_dataset("Columbia-NLP/PUPA", subset, split="train")

    print(f"Loaded {subset}: {len(ds)} rows\n")

    for i, row in enumerate(ds.select(range(min(limit, len(ds))))):
        result = create_prompt(row["user_query"])
        leaked = quick_leak_check(result["created_prompt"], row["pii_units"])

        print("=" * 100)
        print(f"Example #{i+1}")
        print("Category:", row.get("predicted_category", "N/A"))
        print("\n[User Query]")
        print(row["user_query"])
        print("\n[PII Units]")
        print(row["pii_units"])
        print("\n[Baseline Redacted Query]")
        print(row["redacted_query"])
        print("\n[Created Prompt]")
        print(result["created_prompt"])
        print("\n[Heuristic Leaked Units]")
        print(leaked if leaked else "None")
        print()


if __name__ == "__main__":
    # 先跑单条
    run_single_demo()

    # 再跑数据集前 10 条
    print("\n\nRunning on PUPA...\n")
    run_on_pupa(subset="pupa_tnb", limit=10)