"""The messages of an SFT row: answers given with or without thinking and calls to tools.

The SFT script renders every row with thinking off, so a row with reasoning carries the switch itself: its system turn
opens with Gemma 4's <|think|> line. gemma4-chat.jinja and the E4B's stock template then render the row exactly like
the prompt the model is served with thinking on, followed by the reasoning and the answer. That needs a system turn,
because the templates trim the line break after the switch if nothing follows it."""

from typing import Literal

from pydantic import BaseModel

THINKING_SWITCH = "<|think|>\n"


class Function(BaseModel):
    name: str
    arguments: str  # a JSON object as text, because the columns of a data set hold one type


class ToolCall(BaseModel):
    id: str
    type: Literal["function"] = "function"
    function: Function


class Message(BaseModel):
    role: Literal["system", "user", "assistant", "tool"]
    content: str = ""
    reasoning_content: str | None = None
    tool_calls: list[ToolCall] | None = None
    tool_call_id: str | None = None


class TrainingRow(BaseModel):
    """What every row builder writes and the training script reads. Builders add their own columns."""

    messages: list[Message]
    tools: str | None = None  # the tool declarations as JSON text, for rows whose model calls tools natively
    task: str


def answered(prompt: list[dict[str, str]], reply: str, reasoning: str = "") -> list[Message]:
    """The prompt's messages followed by the model's answer and what it thought before."""
    system, *rest = [Message.model_validate(m) for m in prompt]
    answer = Message(role="assistant", content=reply.strip(), reasoning_content=reasoning.strip() or None)
    if answer.reasoning_content is not None:
        if system.role != "system":
            raise ValueError("a row with reasoning needs a system turn for the thinking switch")
        system = system.model_copy(update={"content": THINKING_SWITCH + system.content.strip()})
    return [system, *rest, answer]
