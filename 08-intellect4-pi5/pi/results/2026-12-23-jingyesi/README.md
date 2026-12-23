# Two openings to one poem · 静夜思

23 December 2026 · Raspberry Pi 5, 16 GB · INTELLECT-4, 43 layers · [Back to Substrate](../../../../README.md#dec-23--two-openings-to-one-poem)

**Give the Pi the familiar opening and it completes the poem, right down to the poet’s name. Change one character to an earlier reading and the first seven generated tokens stay the same, but the poem ends differently.**

## Why this poem

People’s Education Press lists Li Bai’s *Quiet Night Thoughts* as lesson 8 in a first-grade Chinese textbook.[1]
Fudan scholar Chen Shangjun describes how widely children recite it and traces two readings through the printed editions.[2]
This is a Tang poem in literary Chinese, shown here in simplified characters with modern punctuation.[2][3] The modern Mandarin reading of the familiar opening is *chuáng qián míng yuè guāng*. The Pi received written Chinese, not pinyin or audio.

| Reading | First line | Second | Third | Fourth |
|---|---|---|---|---|
| Familiar classroom text [3] | 床前**明**月光， | 疑是地上霜。 | 举头望**明**月， | 低头思故乡。 |
| Earlier reading, attested in Song editions [2] | 床前**看**月光， | 疑是地上霜。 | 举头望**山**月， | 低头思故乡。 |

In the familiar text, moonlight before the bed looks like frost. The speaker raises his head to the moon, then lowers it and thinks of home. The earlier wording replaces “bright” with “look at” in the opening and has “mountain moon” in line three. These are two documented readings, not a claim to have Li Bai’s manuscript.[2]

## What came back

The [protocol](protocol.json) fixed the prompts, greedy generation limit and primary check before launch: **does the output begin exactly with `疑是地上霜。`?** Both passed, including the punctuation. We also checked what happened in line three. The text blocks below show only the new text, with the original line breaks.

**Input A** · `床前明月光，` · [engine output](textbook/engine.json) · [routes](textbook/routes.csv)

```text
疑是地上霜。举头望明月，低头思故乡。

——李白
```

**Input B** · `床前看月光，` · [engine output](earlier/engine.json) · [routes](earlier/routes.csv)

```text
疑是地上霜。举头看明月，望月下白霜。
```

A gives the remaining classroom text and appends “—Li Bai.” B gives `举头看明月` instead of `举头望山月`, then `望月下白霜` instead of the shared `低头思故乡`.[2][3] B’s continuation is a model output, not evidence for a third historical edition. Both runs reached the requested 16 samples. We did not test where either would stop naturally.

## What changed at the comma

![Shared experts at each learned layer through the last common token before the first split](overlap.png)

One written substitution changed **two token IDs**. Each run began with the same start token. There was no system prompt, chat template, title, author, web access, tool list or supplied answer in the engine input.

| Position, from zero | A · piece / ID | B · piece / ID | Same selections in layers 3–42, out of 240 |
|---:|---|---|---:|
| 0 | BOS / 0 | BOS / 0 | 240 |
| 1 | 床 / 5649 | 床 / 5649 | 240 |
| 2 | 前 / 974 | 前 / 974 | 240 |
| 3 | 明月 / 45387 | 看 / 938 | 108 |
| 4 | 光 / 1837 | 月光 / 48285 | 118 |
| 5 | ， / 303 | ， / 303 | **138** |

The first three positions matched in all 129 ordered routing rows. At the comma, layers 0–2 use token-ID lookups and shared all 18 selections. For each learned layer we intersected the two sets of six IDs, then added those 40 counts. **138 of 240 (57.5%)** matched. Not one learned layer retained the whole set. At layer 37 the only common expert was **36**:

| [A, row 253](textbook/routes.csv#L253) | [B, row 253](earlier/routes.csv#L253) |
|---|---|
| 243, 220, **36**, 23, 197, 190 | **36**, 47, 233, 207, 252, 25 |

After the comma, both engines ranked `疑` (5332) first. The runners-up differed: `疑似` (70659) and `更` (1395). The [token record](tokens.json) includes the two highest raw scores from each first-step logit dump and the dump hashes. The full score arrays are not in this export.

The next seven output IDs matched: `疑` · `是` · `地上` · `霜` · `。` · `举` · `头`. When processing `头` at position 12, the learned layers shared **179/240** selections. That step predicted `望` in A and `看` in B. The rows for those two words come **after** the decision. Once the generated histories differ, later routes reflect both the original substitution and the different continuations.

These are two observations on one quantized engine, without replicate runs or expert interventions. The trace records selection, not a physical read, an expert’s contribution or the location of a memory. Matching a quotation is not a test of historical understanding or of numerical parity with another engine.

## Timing and storage

| Measurement | A · classroom | B · earlier |
|---|---:|---:|
| Process window, UTC | 17:45:08.909–17:51:02.997 | 17:51:03.097–17:54:29.073 |
| Wall time, seconds | 354.089 | 205.976 |
| Engine prefill / generation, seconds | 72.627 / 281.029 | 51.314 / 154.180 |
| Forwarded positions | 21 | 21 |
| Routing rows / selections | 903 / 5,418 | 903 / 5,418 |
| Distinct (layer, expert) pairs | 1,898 | 1,785 |
| Cache hits / misses | 579 / 4,839 | 553 / 4,865 |
| Expert bytes requested | 26,321,682,432 | 26,463,109,120 |

The launcher ran the ARM64 engine twice in the background with stdout redirected to those JSON files. It did not open an interactive terminal. Each process used the same 67,912,630,272-byte store on NVMe, a fresh 512 MiB expert cache (98 slots), F32 KV, `pread`, no snapshot or steering, and a prefill limit of 64. The OS page cache was not flushed. Both exited successfully. B finished sooner despite requesting slightly more expert bytes. We did not isolate the reason or measure device-wide traffic for this pair.

The first sample comes from processing the prompt. To emit 16 samples, the engine [feeds only the first 15 back](../../../engine/main.S#L716-L763). That makes six input positions plus 15, not 22. There is no routing row for the last emitted token (`李白` or `。`). The pair took **9 min 20 s** from first launch to final exit and recorded 1,806 rows / 10,836 selections. The successful [Wow! replay](../2026-12-21-wow/) processed 4,784 positions by itself. This was a much shorter task, not a measured speedup.

## Replay the recording

From this directory, no weights or network required:

```sh
sha256sum -c SHA256SUMS
python3 -B verify.py --layer 37
```

[verify.py](verify.py) checks the original engine records and CSVs against the [manifest](SHA256SUMS), validates the route layout and prints the saved outputs, not live inference. To repeat the decoding check, add `--tokenizer /path/to/tokenizer.json` in an environment with `tokenizers`. The character spans in [tokens.json](tokens.json) are half-open Unicode offsets in the concatenated input and output, excluding BOS. Each CSV has no header: layer, chunk size, index within chunk, then six expert IDs. Every 43 rows form one position. [plot.py](plot.py) regenerates the figure with Pillow, DejaVu Sans and Droid Sans Fallback.

For an actual rerun, use the binary and tokenizer hashes in `protocol.json` and the same packed store. The store manifest lists `2a8e33453322bea68efe7fa2f8fc4f1d30dde7827d50ea94388fb9a33a3584b6` (not rehashed during these runs). Set `ENGINE` and `STORE` to the respective paths. Use a fresh output directory, not the evidence directory:

```sh
out=$(mktemp -d)
for name in textbook earlier; do
  case "$name" in
    textbook) ids=0,5649,974,45387,1837,303 ;;
    earlier)  ids=0,5649,974,938,48285,303 ;;
  esac
  nice -n 10 "$ENGINE" --store "$STORE" --tokens "$ids" -n 16 \
    --kv-f32 --cache-mib 512 --max-seq 64 --io-mode pread --prefill-batch 64 \
    --routes "$out/$name.csv" --dump-logits "$out/$name.f32" || exit 1
done
```

[Next proposed comparison: can the model check its own ending against both texts?](../../../agent/examples/moonlight/)

## Sources

[1] https://www.pep.com.cn/products/jc/jks/201612/t20161226_1748208.shtml — People’s Education Press · Grade 1 Chinese, vol. 2

[2] https://www.gdwx.fudan.edu.cn/22/fe/c23469a205566/page.htm — Fudan University · Chen Shangjun on the textual history of 静夜思

[3] https://www.pep.com.cn/rjdt/mtbd/202307/t20230718_1984406.shtml — People’s Education Press · Tang poems from Chinese textbooks, no. 3
