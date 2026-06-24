"""
chat_history.py
---------------
Manages the in-session chat history as a simple list of message dicts.
Provides helpers for:
  - Appending messages (user / assistant)
  - Exporting the history as plain text
  - Clearing the history
"""

import logging
from datetime import datetime
from typing import List, Dict, Any

logger = logging.getLogger(__name__)

ROLE_USER = "user"
ROLE_ASSISTANT = "assistant"


class ChatHistory:
    """
    Lightweight chat-history store that holds a sequence of messages and
    their associated metadata (sources, timestamp).
    """

    def __init__(self):
        self._messages: List[Dict[str, Any]] = []

    # ------------------------------------------------------------------
    # Mutation
    # ------------------------------------------------------------------

    def add_user_message(self, content: str) -> None:
        """Append a user message."""
        self._messages.append(
            {
                "role": ROLE_USER,
                "content": content,
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "sources": [],
            }
        )

    def add_assistant_message(
        self, content: str, sources: List[Dict[str, Any]] = None
    ) -> None:
        """Append an assistant message with optional source citations."""
        self._messages.append(
            {
                "role": ROLE_ASSISTANT,
                "content": content,
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "sources": sources or [],
            }
        )

    def clear(self) -> None:
        """Remove all messages from the history."""
        self._messages.clear()
        logger.info("Chat history cleared.")

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------

    @property
    def messages(self) -> List[Dict[str, Any]]:
        """Return a shallow copy of all messages."""
        return list(self._messages)

    def get_last_n(self, n: int) -> List[Dict[str, Any]]:
        """Return the last *n* messages."""
        return self._messages[-n:]

    def __len__(self) -> int:
        return len(self._messages)

    # ------------------------------------------------------------------
    # Export
    # ------------------------------------------------------------------

    def export_to_text(self) -> str:
        """
        Render the full chat history as a readable plain-text string suitable
        for download or logging.
        """
        if not self._messages:
            return "No chat history available."

        lines = ["=" * 60, "  RAG Document Assistant – Chat Export", "=" * 60, ""]
        for msg in self._messages:
            role_label = "You" if msg["role"] == ROLE_USER else "Assistant"
            lines.append(f"[{msg['timestamp']}] {role_label}:")
            lines.append(msg["content"])

            if msg.get("sources"):
                lines.append("")
                lines.append("  Sources:")
                for src in msg["sources"]:
                    lines.append(
                        f"    • {src.get('source', '?')} – Page {src.get('page', '?')}"
                    )
            lines.append("")

        lines.append("=" * 60)
        return "\n".join(lines)

    def get_question_count(self) -> int:
        """Return the number of user (question) messages."""
        return sum(1 for m in self._messages if m["role"] == ROLE_USER)
