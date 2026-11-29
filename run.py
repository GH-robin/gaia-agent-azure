"""Run the agent against the course scoring API from GitHub Codespaces.

Usage:
  python run.py one        # solve 1 random question (quick test)
  python run.py all        # solve all 20 questions, save to answers.json (no submission)
  python run.py submit     # submit answers.json to the scoring API

Required env for submit:
  HF_USERNAME   your Hugging Face username (the leaderboard / certificate is tied to it)
Optional:
  AGENT_CODE_URL  public URL of this code. Default: https://github.com/$GITHUB_REPOSITORY/tree/main
"""
import json
import os
import sys
import time

import requests

from agent import API_URL, BasicAgent

ANSWERS_FILE = "answers.json"


def solve_one():
    q = requests.get(f"{API_URL}/random-question", timeout=30).json()
    print("Q:", q["question"])
    print("file:", q.get("file_name") or "-")
    BasicAgent()(q["question"], q["task_id"], q.get("file_name"))


def solve_all():
    questions = requests.get(f"{API_URL}/questions", timeout=30).json()
    agent = BasicAgent()
    # resume: keep answers already saved from a previous (interrupted) run
    saved = {}
    if os.path.exists(ANSWERS_FILE):
        with open(ANSWERS_FILE) as f:
            saved = {a["task_id"]: a for a in json.load(f)}
    results = []
    for i, q in enumerate(questions, 1):
        tid = q["task_id"]
        if tid in saved and saved[tid]["submitted_answer"]:
            print(f"[{i}/{len(questions)}] skip (already answered)")
            results.append(saved[tid])
            continue
        print(f"\n[{i}/{len(questions)}] {q['question'][:100]}")
        t0 = time.time()
        ans = agent(q["question"], task_id=tid, file_name=q.get("file_name") or None)
        print(f"  -> {ans!r}  ({time.time() - t0:.0f}s)")
        results.append({"task_id": tid, "question": q["question"], "submitted_answer": ans})
        with open(ANSWERS_FILE, "w") as f:  # save after every question
            json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\nSaved {len(results)} answers to {ANSWERS_FILE}. Review it, then run: python run.py submit")


def submit():
    username = os.environ.get("HF_USERNAME", "").strip()
    if not username:
        sys.exit("HF_USERNAME is not set.")
    repo = os.environ.get("GITHUB_REPOSITORY", "")
    agent_code = os.environ.get("AGENT_CODE_URL") or (f"https://github.com/{repo}/tree/main" if repo else "")
    if not agent_code:
        sys.exit("Set AGENT_CODE_URL (public URL of your code).")
    with open(ANSWERS_FILE) as f:
        answers = [{"task_id": a["task_id"], "submitted_answer": a["submitted_answer"]} for a in json.load(f)]
    print(f"Submitting {len(answers)} answers as {username}\n  code: {agent_code}")
    resp = requests.post(
        f"{API_URL}/submit",
        json={"username": username, "agent_code": agent_code, "answers": answers},
        timeout=120,
    )
    print(resp.status_code)
    print(json.dumps(resp.json(), ensure_ascii=False, indent=2) if resp.ok else resp.text)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "one"
    {"one": solve_one, "all": solve_all, "submit": submit}.get(cmd, solve_one)()
