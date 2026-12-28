from utils.retry import get_with_retry
from tools.documents import ATTACHMENTS_DIR
from pathlib import Path
from agent import graph
from time import perf_counter
import json
import os
import requests
from dotenv import load_dotenv

load_dotenv()

BASE_URL = "https://agents-course-unit4-scoring.hf.space"


def fetch_questions():
    response = get_with_retry(f"{BASE_URL}/questions")
    return response.json()


def download_attachment(task_id, file_name):
    if not file_name:
        return ""

    base_name = Path(file_name).name
    for candidate in (ATTACHMENTS_DIR / f"{task_id}_{base_name}", ATTACHMENTS_DIR / base_name):
        if candidate.is_file() and candidate.stat().st_size > 0:
            return candidate.name

    try:
        response = get_with_retry(
            f"{BASE_URL}/files/{task_id}"
        )
    except requests.exceptions.HTTPError as exc:
        if exc.response is not None and exc.response.status_code == 404:
            return ""
        raise

    path = ATTACHMENTS_DIR / f"{task_id}_{Path(file_name).name}"

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(response.content)

    return path.name


def run_benchmark():
    questions = fetch_questions()
    results = []

    for item in questions:
        start = perf_counter()

        task_id = item["task_id"]
        question = item["question"]

        try:
            if item.get("file_name"):
                path = download_attachment(
                    task_id,
                    item["file_name"]
                )
                if path:
                    question += f"\nAttachment: {path}"

            response = graph.invoke({
                "question": question
            })

            answer = response["final_answer"]
            error = None

        except Exception as exc:
            answer = ""
            error = str(exc)

        results.append({
            "task_id": task_id,
            "question": item["question"],
            "submitted_answer": answer,
            "execution_time": round(perf_counter() - start, 2),
            "error": error
        })
        save_results(results)

        print(f"{len(results)}/{len(questions)}: {answer}")

    return results

def save_results(results):
    with open("results.json", "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4, ensure_ascii=False)


def load_results():
    try:
        with open("results.json", "r", encoding="utf-8") as file:
            return json.load(file)
    except FileNotFoundError:
        return []

import os
import requests
from dotenv import load_dotenv

load_dotenv()


def submit_answers(username, agent_code, answers):

    payload = {
        "username": username,
        "agent_code": agent_code,
        "answers": [
            {
                "task_id": item["task_id"],
                "submitted_answer": item["submitted_answer"]
            }
            for item in answers
        ]
    }

    response = requests.post(
        f"{BASE_URL}/submit",
        json=payload,
        timeout=120
    )

    response.raise_for_status()

    return response.json()

if __name__ == "__main__":
    import sys

    results = load_results()
    if not results or "--fresh" in sys.argv:
        results = run_benchmark()

    if "--no-submit" in sys.argv:
        print(f"Saved {len(results)} results to results.json (skipping submit).")
        sys.exit(0)

    score = submit_answers(
        username=os.getenv("HF_USERNAME"),
        agent_code=os.getenv("HF_SPACE_URL"),
        answers=results
    )

    print(json.dumps(score, indent=4))