"""Inter-agent communication protocol for MDocAgent.

A lightweight :class:`MessageBus` routes :class:`AgentMessage` envelopes between
the coordinator and workers, keeping a full history for tracing and fusion.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class AgentMessage:
    """An envelope exchanged between agents."""

    sender: str
    receiver: str
    content: Any
    msg_type: str = "query"  # query | result | error | control
    subtask_id: str | None = None
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "sender": self.sender,
            "receiver": self.receiver,
            "content": self.content,
            "msg_type": self.msg_type,
            "subtask_id": self.subtask_id,
            "timestamp": self.timestamp,
        }


class MessageBus:
    """Routes messages between registered agents and records a transcript."""

    def __init__(self):
        self._agents: dict[str, Callable[[AgentMessage], AgentMessage | None]] = {}
        self.history: list[AgentMessage] = []

    def register(self, name: str, handler: Callable[[AgentMessage], AgentMessage | None]) -> None:
        self._agents[name] = handler

    def send(self, message: AgentMessage) -> AgentMessage | None:
        """Deliver ``message`` to its receiver and log it. Returns the reply, if any."""
        self.history.append(message)
        if message.receiver not in self._agents:
            return None
        reply = self._agents[message.receiver](message)
        if reply is not None:
            self.history.append(reply)
        return reply

    def broadcast(self, message: AgentMessage) -> list[AgentMessage]:
        """Send ``message`` to every registered agent except the sender."""
        replies: list[AgentMessage] = []
        for name, handler in self._agents.items():
            if name == message.sender:
                continue
            self.history.append(message)
            reply = handler(message)
            if reply is not None:
                self.history.append(reply)
                replies.append(reply)
        return replies

    def transcript(self) -> list[dict[str, Any]]:
        return [m.to_dict() for m in self.history]
