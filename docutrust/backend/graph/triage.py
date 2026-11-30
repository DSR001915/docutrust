"""
Query triage: runs BEFORE the CRAG graph and short-circuits inputs that
aren't document questions at all.

Without this, a greeting like "hi" runs the full pipeline: it retrieves
"hi", grades it incorrect, "rewrites" it to "hi" twice, escalates to web
search, and finally presents whatever came back as if it were an answer.
That is expensive (real reranker + LLM + web calls) and confusing to the
user. Triage is deliberately conservative: anything that might be a real
question goes through the graph untouched.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

_WORD_RE = re.compile(r"[a-z0-9']+")

_GREETINGS = {
    "hi", "hii", "hiii", "hello", "hey", "heya", "hola", "namaste", "yo", "sup",
    "good morning", "good afternoon", "good evening", "morning", "evening",
    "hi there", "hello there", "hey there",
}
_THANKS = {"thanks", "thank you", "thx", "ty", "thanks a lot", "thank you so much", "cheers"}
_GOODBYE = {"bye", "goodbye", "see you", "see ya", "cya"}
_ACKS = {"ok", "okay", "k", "cool", "nice", "great", "got it", "alright", "fine", "yes", "no"}
_META = {
    "help", "who are you", "what are you", "what can you do", "how does this work",
    "what is this", "how do i use this", "how to use", "how are you",
}


@dataclass
class TriageResult:
    kind: str     # "greeting" | "thanks" | "goodbye" | "ack" | "help" | "empty" | "no_documents"
    answer: str


_HELP_TEXT = (
    "I answer questions using only the documents you upload, and I check every "
    "answer against them before showing it. Upload a PDF on the left, then ask "
    "something specific, for example: \"How long must customer records be retained?\" "
    "or \"Who approves expanded data access?\". Every answer cites the exact page "
    "it came from, and if your documents don't cover a question I'll tell you "
    "instead of guessing."
)


def _normalize(query: str) -> str:
    words = _WORD_RE.findall(query.lower())
    return " ".join(words)


def triage_query(query: str, document_count: int) -> TriageResult | None:
    """Returns a canned response for non-questions, or None to run the graph."""
    normalized = _normalize(query)

    if not normalized:
        return TriageResult(
            "empty",
            "That doesn't look like a question. Try asking something about your documents.",
        )

    # Strip trailing politeness so "hi docutrust" / "hello!" still match.
    head = normalized.removesuffix(" docutrust").strip()

    if head in _GREETINGS:
        answer = "Hello! " + _HELP_TEXT
        return TriageResult("greeting", answer)
    if head in _THANKS:
        return TriageResult("thanks", "You're welcome! Ask another question whenever you're ready.")
    if head in _GOODBYE:
        return TriageResult("goodbye", "Goodbye! Your documents stay indexed for next time.")
    if head in _ACKS:
        return TriageResult("ack", "Ask me anything about your uploaded documents.")
    if head in _META:
        return TriageResult("help", _HELP_TEXT)

    if document_count == 0:
        return TriageResult(
            "no_documents",
            "There are no documents to search yet. Upload a PDF using the panel on "
            "the left, then ask your question again.",
        )

    return None
