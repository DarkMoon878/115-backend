import json
import os

import requests

API_URL = "https://integrate.api.nvidia.com/v1/chat/completions"
MODEL = "minimaxai/minimax-m3.1-flash"
DEMO_URL = "https://example.com/"

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "http_get",
            "description": "Fetch the demo page and return its HTTP status and a body preview.",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string", "enum": [DEMO_URL]},
                },
                "required": ["url"],
            },
        },
    }
]


def http_get(url):
    if url != DEMO_URL:
        return {"error": f"Expected {DEMO_URL}"}

    try:
        response = requests.get(url, timeout=10, allow_redirects=False)
    except requests.RequestException as error:
        return {"url": url, "error": str(error)}

    return {
        "status_code": response.status_code,
        "body_preview": " ".join(response.text.split())[:300],
    }


def dispatch(name, arguments):
    if name != "http_get":
        raise ValueError(f"Unknown tool: {name}")
    return http_get(json.loads(arguments)["url"])


def log(label, data):
    print(f"\n--- {label} ---")
    print(json.dumps(data, ensure_ascii=False, indent=2))


def call_model(messages, step, tools=None):
    payload = {"model": MODEL, "messages": messages, "max_tokens": 2048}
    if tools is not None:
        payload["tools"] = tools

    log(f"API request #{step}", payload)
    response = requests.post(
        API_URL,
        headers={"Authorization": f"Bearer {os.environ['NVIDIA_API_KEY']}"},
        json=payload,
        timeout=60,
    )
    print(f"NVIDIA API status #{step}: {response.status_code}")
    response.raise_for_status()
    message = response.json()["choices"][0]["message"]
    log(
        f"API response #{step}",
        {"tool_calls": message.get("tool_calls"), "content": message.get("content")},
    )
    return message


def main():
    messages = [
        {
            "role": "user",
            "content": (
                f"Call http_get exactly once with {DEMO_URL} as the url. "
                "Use its result to report the HTTP status and summarize the page "
                "in one sentence. If the tool reports an error, report it."
            ),
        }
    ]

    assistant = call_model(messages, step=1, tools=TOOLS)
    tool_calls = assistant.get("tool_calls") or []
    if len(tool_calls) != 1:
        raise RuntimeError(f"Expected one tool call, got {len(tool_calls)}.")

    tool_call = tool_calls[0]
    function = tool_call["function"]
    log("Model-proposed tool arguments", function)
    result = dispatch(function["name"], function["arguments"])
    log("Python tool execution result", result)

    messages.append(assistant)
    messages.append(
        {
            "role": "tool",
            "tool_call_id": tool_call["id"],
            "content": json.dumps(result, ensure_ascii=False),
        }
    )
    final_message = call_model(messages, step=2)
    if not final_message.get("content"):
        raise RuntimeError("The model returned no final content.")


if __name__ == "__main__":
    main()
