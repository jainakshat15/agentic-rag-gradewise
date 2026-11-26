"""
╭──────────────────────────────────────────────────────────────────────╮
│  🎓 Agentic RAG with LangChain & LangGraph                           │
│  🏠 Week 6 · Day 2: Home, the pipeline at a glance                   │
│                                                                      │
│  What: the six stages of GradeWise as a diagram, each lit up by what │
│        the API reports (ingested? approved? graded? waiting?).       │
│  ⏮ Built on: GET /health, /knowledge-bases, /exams, /batches        │
╰──────────────────────────────────────────────────────────────────────╯
"""

from __future__ import annotations

from html import escape

import streamlit as st

from gradewise.ui import client, styles
from gradewise.ui.common import demo, friendly_errors, status_pill

styles.hero(
    "From a pile of scripts to *report cards*",
    "GradeWise reads Emma's handwritten exam answers, grades them against the course notes with evidence, "
    "and asks her before anything uncertain becomes a mark.",
    kicker="Week 6 · Ship it",
)

with friendly_errors():
    kbs = client.get("/knowledge-bases", demo=demo())
    exams = client.get("/exams", demo=demo())
    batches = [b for b in client.get("/batches") if b["demo"] == demo()]

chunks = sum(kb["chunks"] for kb in kbs)
approved = [e for e in exams if e["source"] == "database"]
paused = [b for b in batches if b["status"] == "paused"]
running = [b for b in batches if b["status"] in ("queued", "running")]
graded = sum(len(b["reports"]) for b in batches)

styles.section("The pipeline", "account_tree", "lit up from what the API reports")
styles.flow(
    [
        ("library_books", "Knowledge base", f"{chunks} chunks" if chunks else "not ingested", "done" if chunks else ""),
        ("assignment", "Exam", f"{len(approved)} approved" if approved else "sample only", "done" if approved else ""),
        ("draw", "Transcribe", "vision LLM · verbatim", "done" if batches else ""),
        ("calculate", "Grade", "rubric + evidence", "wait" if running else ("done" if graded else "")),
        (
            "rate_review",
            "Review",
            f"{len(paused)} waiting" if paused else "human in the loop",
            "wait" if paused else "",
        ),
        ("description", "Report cards", f"{graded} this session" if graded else "HTML + PDF", "done" if graded else ""),
        ("forum", "Chat", "ask about results", "done" if graded else ""),
    ]
)

styles.stat_cards(
    [
        ("Knowledge bases", len(kbs), ", ".join(kb["name"] for kb in kbs) or "none yet", "library_books"),
        ("Exams", len(exams), f"{len(approved)} approved here", "assignment"),
        ("Batches", len(batches), f"{len(running)} running · {len(paused)} paused", "stacks"),
        ("Report cards", graded, "in this API session", "description"),
    ]
)

STEPS = [
    ("Knowledge base", "Ingest the CS201 course notes: the evidence the grader cites."),
    ("Exams", "Load the sample midterm pack, check the extracted questions, approve."),
    ("Grade a batch", "Grade a few synthetic students and watch the progress stream in."),
    ("Review, Reports, Chat", "Decide on the flags, read the cards, ask questions about the results."),
]

left, right = st.columns([3, 2], gap="large")
with left:
    styles.section("Your first run, in four clicks", "rocket_launch")
    styles.html(
        '<div class="gw-steps">'
        + "".join(
            f'<div class="it"><div class="n">{i}</div>'
            f'<div><b>{escape(name)}</b><div class="d">{escape(text)}</div></div></div>'
            for i, (name, text) in enumerate(STEPS, 1)
        )
        + "</div>"
    )
    if demo():
        st.info(
            "**Demo mode is on.** Every model is an offline fake: free and instant, but the marks are keyword "
            "matches, not judgement. Turn it off in the sidebar once your API key is in `.env`.",
            icon=":material/science:",
        )
with right:
    styles.section("Recent batches", "history")
    if not batches:
        styles.html('<div class="gw-empty">Nothing graded yet in this mode.</div>')
    for b in batches[:6]:
        st.html(
            f'<div class="gw-row"><div><div class="t gw-mono">{escape(b["batch_id"])}</div>'
            f'<div class="s">{escape(b["exam_id"])} · {len(b["students"])} student(s)</div></div>'
            f"{status_pill(b['status'])}</div>"
        )
