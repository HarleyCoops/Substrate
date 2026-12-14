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
