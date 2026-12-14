"""Shared V2 limits. V1 remains a separate short-context inference test."""
MINIMUM = 64_000
REQUESTED = 65_536
OUTPUT = 4_096

def validate_context(props):
    actual = props.get("default_generation_settings", {}).get("n_ctx")
    if type(actual) is not int or actual < MINIMUM:
        raise RuntimeError(f"Mini reports n_ctx={actual!r}. Hermes requires at least {MINIMUM:,} "
                           "per slot. Restart V2 with the updated Station launcher.")
    return actual

def check_budget(count, context, output=OUTPUT):
    if type(output) is not int or not 1 <= output <= 8192:
        raise ValueError("max_tokens must be 1 through 8192")
    if type(count) is not int or count < 0 or count + output > context:
        raise ValueError(f"Context budget exceeded: {count} input + {output} output, window {context}")

ITERATIONS = 32
SECONDS = 900

def validate_run(iterations, seconds):
    if type(iterations) is not int or iterations < 1:
        raise ValueError("max_iterations must be a positive integer")
    if type(seconds) is not int or seconds < 1:
        raise ValueError("time_budget_seconds must be a positive integer")

def plan_request(data, count_tokens, *, context, output, step, iterations, remaining,
                 seconds, tool_count, tool_limit):
    """Plan one request using the actual rendered prompt. Mutates a fresh wire copy."""
    if step > iterations or remaining <= 0:
        raise TimeoutError("Agent request or time budget exhausted")
    field = "max_completion_tokens" if data.get("max_completion_tokens") else "max_tokens"
    reserve = min(output, data.get(field) or output)
    check_budget(0,context,reserve)
    data[field]=reserve
    count=count_tokens(data)
    if type(count) is not int or count<0:
        raise ValueError("Invalid prompt count")
    reason=None
    if step==iterations:
        reason="iteration limit"
    elif tool_count>=tool_limit:
        reason="tool limit"
    elif remaining<=min(seconds/3,10+reserve/32):
        reason="time reserve"
    elif context-count-reserve<=max(4096,context//10):
        reason="context reserve"
    if reason and data.get("tools"):
        data.pop("tools")
        data.pop("tool_choice",None)
        data.pop("parallel_tool_calls",None)
        data["messages"].append({"role":"user","content":
            "Finish now using only evidence collected. No more tools. State limitations and missing evidence."})
        count=count_tokens(data)
    # A large final tool result can cross the boundary in a single turn.
    # Shorten only tool results, never the user's question. Retokenize every change.
    clipped=0
    for message in reversed(data["messages"]):
        if count+reserve<=context:
            break
        content=message.get("content")
        if message.get("role")=="tool" and isinstance(content,str) and len(content)>512:
            message["content"]=content[:384]+"\n[Remaining tool output omitted for context budget]"
            clipped+=1
            count=count_tokens(data)
    if type(count) is not int or count<0:
        raise ValueError("Invalid rendered prompt count")
    reserve=min(reserve,context-count)
    if reserve<1:
        raise ValueError("No room for an answer. Shorten the request.")
    data[field]=reserve
    check_budget(count,context,reserve)
    return dict(request=step,input_tokens=count,output_reserve=reserve,
                free_tokens=context-count-reserve,context=context,
                remaining_seconds=round(remaining,2),final_reason=reason,clipped_results=clipped)
