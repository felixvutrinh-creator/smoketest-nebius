"""Minimal smoke test: tool calling with a Nemotron model on Nebius Token Factory."""

import json
import os
import time

import streamlit as st
from openai import OpenAI
from pydantic import BaseModel, ValidationError

BASE_URL = "https://api.tokenfactory.nebius.com/v1/"
MAX_ITERATIONS = 8


def get_setting(name: str) -> str | None:
    """Read a setting from st.secrets, falling back to environment variables."""
    try:
        if name in st.secrets:
            return st.secrets[name]
    except Exception:  # no secrets.toml present (typical for local runs)
        pass
    return os.environ.get(name)


# --- The single dummy tool ---------------------------------------------------

class AreaScoreArgs(BaseModel):
    area: str


def get_area_score(area: str) -> dict:
    """Dummy tool: always returns the same score."""
    return {"area": area, "score": 42}


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_area_score",
            "description": "Return a score for the given area.",
            "parameters": {
                "type": "object",
                "properties": {"area": {"type": "string", "description": "Name of the area."}},
                "required": ["area"],
            },
        },
    }
]


def run_tool(name: str, raw_args: str) -> str:
    """Validate arguments with Pydantic and run the tool; errors become the tool result."""
    if name != "get_area_score":
        return json.dumps({"error": f"Unknown tool: {name}"})
    try:
        args = AreaScoreArgs.model_validate_json(raw_args or "{}")
    except ValidationError as exc:
        return json.dumps({"error": "Invalid arguments", "details": exc.errors(include_url=False)})
    return json.dumps(get_area_score(args.area))


# --- Tool-calling loop -------------------------------------------------------

def run_agent(client: OpenAI, model: str, user_text: str) -> dict:
    messages = [{"role": "user", "content": user_text}]
    trace, usage = [], {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    final_answer = None

    for _ in range(MAX_ITERATIONS):
        response = client.chat.completions.create(model=model, messages=messages, tools=TOOLS)
        if response.usage:
            for key in usage:
                usage[key] += getattr(response.usage, key, 0) or 0

        msg = response.choices[0].message
        if not msg.tool_calls:
            final_answer = msg.content
            break

        messages.append({
            "role": "assistant",
            "content": msg.content or "",
            "tool_calls": [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                }
                for tc in msg.tool_calls
            ],
        })
        for tc in msg.tool_calls:
            result = run_tool(tc.function.name, tc.function.arguments)
            trace.append({"tool": tc.function.name, "arguments": tc.function.arguments, "result": result})
            messages.append({"role": "tool", "tool_call_id": tc.id, "content": result})

    return {"answer": final_answer, "trace": trace, "usage": usage}


# --- UI ----------------------------------------------------------------------

st.title("Nebius tool-calling smoke test")

api_key = get_setting("NEBIUS_API_KEY")
model = get_setting("NEBIUS_MODEL")
if not api_key or not model:
    st.error("Set NEBIUS_API_KEY and NEBIUS_MODEL in st.secrets or as environment variables.")
    st.stop()

user_text = st.text_input("Prompt", "What is the area score for Berlin Mitte?")

if st.button("Run"):
    client = OpenAI(base_url=BASE_URL, api_key=api_key)
    start = time.perf_counter()
    try:
        result = run_agent(client, model, user_text)
    except Exception as exc:
        st.error(f"Model call failed: {exc!r}")
        st.stop()
    latency = time.perf_counter() - start

    st.subheader("Answer")
    if result["answer"] is None:
        st.warning(f"No final answer after {MAX_ITERATIONS} iterations.")
    else:
        st.write(result["answer"])

    st.subheader("Tool trace")
    if result["trace"]:
        st.table(result["trace"])
    else:
        st.write("No tool calls.")

    st.subheader("Run stats")
    st.write(f"Latency: {latency:.2f} s")
    st.json(result["usage"])
