# Can the Pi check its own ending?

**Proposed long-context task. No full-model result yet.** In the [short experiment](../../../pi/results/2026-12-23-jingyesi/), INTELLECT-4 wrote `望月下白霜` after the earlier opening. Does it reject that line when the evidence is in front of it?

[packet.txt](packet.txt) contains 37 one-line excerpts, including two texts of 《静夜思》 and other poems about moonlight, frost and home. The [question](question.txt) comes after the entire numbered packet. It asks in Chinese: find the two entries, quote the first and third lines of each, say whether the last lines agree, quote that ending, and check whether either contains `望月下白霜`.

The excerpts are selected from public-domain Tang poetry in a [school anthology feature](https://www.pep.com.cn/rjdt/mtbd/202307/t20230718_1984406.shtml). Line 35 uses the [earlier reading documented by Chen Shangjun](https://www.gdwx.fudan.edu.cn/22/fe/c23469a205566/page.htm). Titles and punctuation are editorial. These are excerpts, not complete editions. Numbers refer to this packet only.

## Comparison

| Condition | What the model can do | Measured initial prompt positions |
|---|---|---:|
| A · `--no-tools` | Read the complete numbered text in context | 1,321 |
| B · `--reading-packet packet.txt` | Also find literal matches and reread up to four lines | 1,456 |

Only the inputs were rendered with the frozen tokenizer. No answers or timings have been measured. Use fresh sessions with the same system prompt, question, packet, engine, context limit, generation cap and cache. The extra tool descriptions change the prompt, so a difference between A and B cannot be attributed to tool calls alone. Record whether the model actually used either tool. Count all prefill, tool-response and generation positions; report engine bytes, elapsed time and correctness separately. Align traces at matching text, not at the same absolute position across conditions.

## Assemble the input without starting inference

From `08-intellect4-pi5`, with the [offline environment](../../RUNBOOK.md) active:

```sh
packet=agent/examples/moonlight
system=$(python3 -c 'from agent.prime_pi5 import READING_SYSTEM_PROMPT; print(READING_SYSTEM_PROMPT)')
prompt=$(python3 -c 'from pathlib import Path; import sys
p = Path(sys.argv[1])
for i, line in enumerate((p/"packet.txt").read_text(encoding="utf-8").splitlines(), 1):
    print(f"{i}: {line}")
print()
print((p/"question.txt").read_text(encoding="utf-8").strip())' "$packet")
printf '%s' "$prompt" | sha256sum
```

The user text should hash to `6075431740d8b202c4945583e2fff885c09bb288d4aee08be30a69b940c414c1`. The packet itself should hash to `e6c6e5358a1a0ed7807dbcea54792a0f2483ddde2e3273684c9e022e2c6459bf`.

## Run one condition in the foreground

This step starts real inference. Set `ENGINE`, `STORE` and `TOKENIZER` (directory) first. Choose `A` or `B`. Keep the terminal private. Both conditions stream output and phase counters. Condition B also prints the prefill size at the start of each round. To watch completed positions from another terminal, use the printed path with `watch -n 5 'wc -l /path/to/routes.csv'`. Count complete blocks of 43 only. A prefill chunk can delay updates.

```sh
condition=B
case "$condition" in
  A) set -- --no-tools ;;
  B) set -- --reading-packet packet.txt ;;
  *) exit 2 ;;
esac
session=$(mktemp -d) || exit 1
printf 'Trace: %s/routes.csv\n' "$session"
python3 -u agent/prime_pi5.py --engine "${ENGINE:?}" --store "${STORE:?}" \
  --tokenizer "${TOKENIZER:?}" --session-dir "$session" --kv-dir "$session/kv" \
  --workspace "$packet" --kv-type f32 --cache-mib 512 --prefill-batch 64 \
  --io-mode pread --no-steering --max-seq 4096 --max-new-tokens 384 --max-tool-rounds 3 \
  --system-prompt "$system" --prompt "$prompt" "$@"
```

The generation cap applies per model turn. Record a context or generation limit as an incomplete attempt, not a correct rejection. Keep raw session files local.

<details>
<summary>Scoring key for the operator only (not in the model prompt)</summary>

Require all four checks. Report each separately:

1. Cite line 3 and pair `床前明月光` with `举头望明月`.
2. Cite line 35 and pair `床前看月光` with `举头望山月`.
3. State that both end with `低头思故乡`.
4. Reject `望月下白霜` in both texts. The question contains it; the packet does not.

Ignore quotation marks and final punctuation for the quoted lines, not substitutions inside them. A useful follow-up would swap the two entries and change the scoring line numbers to test reliance on position.

</details>
