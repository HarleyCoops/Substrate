# Substrate

## Latest results · 20 December 2026

**An experimental ARM64 build matched all 24 reference tokens on a 16 GB Raspberry Pi 5.** The test used the first four of INTELLECT-4’s 43 layers. On the default suite with F32 KV, the experimental build matched **192/208 expert sets**. The deployed build remains unchanged at **18/24 tokens** and **176/208 expert sets**.

**Full-model conversion has started.** Prime began exporting all 43 layers to BF16 GGUF. The next steps are to calibrate, quantize and verify the weights, then transfer them to the Pi for full-model inference.

| UTC | Milestone | Result |
| --- | --- | --- |
| 18:29 | [Experimental Pi result](#experimental-build-on-the-pi) | Token agreement rose from 18/24 to 24/24. The programs still chose different expert sets in 16 of 208 comparisons. |
| 18:29 | Weight export | Prime began writing the full BF16 GGUF from the existing checkpoint. |
| 18:28 | Source audit | The converter verified all 44 checkpoint shards and accounted for 34,223 tensors. |
| 18:25 | GPU startup | The replacement worker started after the 18:24 retry. The previous worker timed out at 18:21. |
| 18:04 | [GitHub checks](https://github.com/HarleyCoops/Substrate/pull/23/checks?sha=486cfc0db3ad66aa9c8fc38fcea5f8a2f72902a1) | All 24 checks passed on `486cfc0`. |
| 17:57 | Pi verification | All 32 native tests and all six cache restore checks passed. Switching back to F16 reproduced the original tokens and routing traces. |
| 17:56 | [Fixed-prefix replay](#using-the-disagreement-to-test-a-repair) | With 32-bit KV, the programs agreed on 44/44 expert sets, up from 43/44 at 16 bits. They still chose different next tokens. |
| 17:29 | [First four-layer run](#intellect-4-on-raspberry-pi-5) | The Pi verified 104 shared tensors and 3,072 expert slices on NVMe and generated tokens from the quantized weights. |

[Compare F16 and F32](#intellect-4-on-raspberry-pi-5) · [Reproduce the pilot](08-intellect4-pi5/pi/RUNBOOK.md#replaying-the-four-layer-pilot) · [Read the 43-layer plan](08-intellect4-pi5/PLAN.md)

## What if everyone could own their own intelligence?

Imagine a small business that keeps its AI beside the office router. Its invoices stay in the building. Its staff can inspect how the system handles a disputed charge. When they find a better way to handle it, they can keep that improvement on hardware they own.

**Substrate starts with a question of scale. How could a Raspberry Pi with 16 GB of memory run a model with 284 billion parameters?**

We’ve demonstrated local inference and tool use on a Raspberry Pi 5 with [Inkling 2 Mini](00-engine/inkling2/pi5/README.md). The memory figures below are design estimates for the full INTELLECT-4 model.

## How the weights fit

A model stores what it learned in numbers called *weights*. At two bytes per weight, INTELLECT-4 would need more than 35 times the Pi’s advertised memory.

```math
284.33 \times 10^9 \times 2\,\mathrm{B} = 568.66\,\mathrm{GB}
```

The trick is that the model uses different groups of weights, called *experts*, for different parts of a task. To generate a token (a word or piece of one), it selects six of 256 experts at each of 43 layers.

```math
43 \times 256 = 11{,}008 \qquad 43 \times 6 = 258
```

That’s 258 selections from 11,008 experts. Including the shared weights, that brings the active share to about **one parameter in twenty**.

```math
\frac{13.80}{284.33} \times 100 \approx 4.85\%
```

Substrate compresses the weights and stores the full expert collection on a solid-state drive (SSD). The Pi keeps shared weights in fast memory (RAM), alongside a rotating selection of experts. When an expert is missing, the Pi fetches its block from storage.

<p align="center">
  <a href="https://mermaid.ink/svg/pako:eNpdk01v4jAQhv_KKFxT1oF8gVaVKKx6YoUC6mXZg2OPISKJke1si9r-9x3ywbL1IVLG88z7jsd-94SW6M3BU6V-FUduHOye9jXQ2v7aewH9wc-XNcJ2u_qem2-PQeAzlgK-nZFy81KLk4V9w1ieAM914yCajdMUnp_23u-ukG3yg-HnI2yoYsbtOUdjLrApIBrIICYAssX6BgHIwqBwha5vjgAWVGFLLlHCKxaHo7OtqXicRvBcXCXh4eERsqsQeUEDFkuqYiEGrWASxb1zC_SFkl_Q3ElmV_ojw8YiaNrWXH7Akor96NoVXBxx8ByPI9aLDvyyVd8RsNTVmfTBUX6Nbw6cPmF9l7puk-o_aCxvm7SOO2y7YePJf93sOgZr2Q-md8klVIW1RX3o50BeuwxRcmtXqOgM7QlUUZbzUZBMoij0rTPkZD6KGY8U94UutZmPVLu-wBVWmubU4UKoXAU3nMlZmKYDHkxDDPkXXPRH0PEK1VQkN17OkoTFA5-k04jdy1OPV-v3kYW_9Ne9p_t45u8Gqf66uUuJsBl0AxWp2b-2wyRM80GXKToV7vngVWgqXkh6Ce8ezaxq34RExZvSeZ-UwBunt5daUNyZBinSnCVNbFVwutxVH_78C1lzBlQ?bgColor=white"><img src="https://mermaid.ink/svg/pako:eNpdk01v4jAQhv_KKFxT1oF8gVaVKKx6YoUC6mXZg2OPISKJke1si9r-9x3ywbL1IVLG88z7jsd-94SW6M3BU6V-FUduHOye9jXQ2v7aewH9wc-XNcJ2u_qem2-PQeAzlgK-nZFy81KLk4V9w1ieAM914yCajdMUnp_23u-ukG3yg-HnI2yoYsbtOUdjLrApIBrIICYAssX6BgHIwqBwha5vjgAWVGFLLlHCKxaHo7OtqXicRvBcXCXh4eERsqsQeUEDFkuqYiEGrWASxb1zC_SFkl_Q3ElmV_ojw8YiaNrWXH7Akor96NoVXBxx8ByPI9aLDvyyVd8RsNTVmfTBUX6Nbw6cPmF9l7puk-o_aCxvm7SOO2y7YePJf93sOgZr2Q-md8klVIW1RX3o50BeuwxRcmtXqOgM7QlUUZbzUZBMoij0rTPkZD6KGY8U94UutZmPVLu-wBVWmubU4UKoXAU3nMlZmKYDHkxDDPkXXPRH0PEK1VQkN17OkoTFA5-k04jdy1OPV-v3kYW_9Ne9p_t45u8Gqf66uUuJsBl0AxWp2b-2wyRM80GXKToV7vngVWgqXkh6Ce8ezaxq34RExZvSeZ-UwBunt5daUNyZBinSnCVNbFVwutxVH_78C1lzBlQ?bgColor=white" width="440" alt="The SSD holds 11,008 expert blocks. RAM holds 6.85 GiB of shared weights, a 6.50 GiB expert cache and 0.25 GiB of conversation state."></a>
</p>

<details>
<summary>View the diagram in GitHub’s Mermaid renderer</summary>

```mermaid
flowchart TB
    S["1 TB NVMe SSD<br/>11,008 expert blocks · about 59.88 GB"]
    subgraph P["Raspberry Pi 5 · 16 GB RAM"]
      direction TB
      A["Shared weights<br/>6.85 GiB"] --> R["Router selects 6 of 256 experts per layer"]
      R -->|Reuse or load| C["Expert cache · 6.50 GiB"]
      C --> T["Compute the next token"]
      M["Conversation state<br/>0.25 GiB"] --> T
    end
    S -->|Read missing blocks| C
    classDef disk fill:#172554,stroke:#60a5fa,color:#ffffff
    classDef memory fill:#ccfbf1,stroke:#0d9488,color:#134e4a
    classDef compute fill:#fef3c7,stroke:#d97706,color:#78350f
    class S disk
    class A,C,M memory
    class R,T compute
    style P fill:#f1f5f9,stroke:#64748b,color:#0f172a
```

</details>

The plan reserves another 1.50 GiB for Linux and 0.90 GiB for headroom. The big question is how often the Pi can reuse an expert before it has to read from the drive again.

## Follow one invoice from start to finish

An accountant opens an invoice, checks the supplier, compares the charges with a contract, spots a duplicate fee and drafts a dispute. Imagine recording that entire job as **one trace**, with each step lined up against the experts that lit up.

Across hundreds of invoices, how often does a particular expert get selected? For task **T**, count the tokens processed at that layer, **N(T)**, and the ones that selected expert **i**, **Nᵢ(T)**. Dividing the second count by the first gives the observed selection rate.

```math
P(E_i \mid T) = \frac{N_i(T)}{N(T)}
```

If the same experts repeatedly light up during contract checks, the Pi could load them before the next check begins. An accountant and an engineer could develop different memory profiles while using identical weights.

**That could make familiar work faster. Changing how the model makes a decision takes another step.**

## Can a mistake become a repair?

Suppose the model misses the duplicate fee. A trace tells us where to investigate. To learn what caused the miss, we need to change something, replay the task and check what else changed.

[FailureIsAllYouNeed](https://github.com/HarleyCoops/FailureIsAllYouNeed) tested this idea on a small neural network playing Breakout. An AI editor changed just **three of 17,253 parameters**. Across 1,024 games, the average score rose from 1.28 to 4.05 when the player sampled moves according to their probabilities. When it always chose the highest-ranked move, performance fell. The original miss persisted.

[KimiBrainSurgery](https://github.com/HarleyCoops/KimiBrainSurgery) explores how to limit those side effects. In one experiment, direct mathematical edits fixed eight targeted failures without retraining. The median edit changed 1.8% of decisions in a separate set of test situations.

## Intelligence you can keep

```math
W_{\mathrm{personalized}} = W_{\mathrm{original}} + \sum_{i=1}^{n} \Delta W_i
```

Each term in the sum represents a correction that passed verification. For the accountant, that might mean catching the duplicate fee while still approving legitimate recurring charges.

Whether such edits can work reliably at 284 billion parameters remains open. The ambition is for **each person or company to own the record of their experience**, control their private task traces and carry verified improvements from one machine to the next, subject to the base model’s license.

---

## The research program

<p align="center">
  <a href="assets/research-program.svg"><img src="assets/research-program.svg" width="600" alt="One private invoice trace supports two experiments. Preload recurring experts and check for faster, identical output. Separately, test a weight edit against the missed fee, valid charges and unrelated tasks. Keep passing edits with their tests and retest them together."></a>
</p>

The invoice is a proposed experiment. [Inkling 2 Mini on the Pi](00-engine/inkling2/pi5/README.md) demonstrated local tool use and recorded expert routes. The [Breakout study](https://github.com/HarleyCoops/FailureIsAllYouNeed) and [KimiBrainSurgery](https://github.com/HarleyCoops/KimiBrainSurgery) tested weight edits separately. Can a business carry its edits to another machine and still pass every check as those edits accumulate?

## Technical guide

[Pi 5 v2 Architecture Plan](08-intellect4-pi5/PLAN.md) · [`SUBI4ST` Expert Store Spec](08-intellect4-pi5/store/FORMAT.md) · [Pi 5 Baseline Runbook](08-intellect4-pi5/baseline/RUNBOOK.md) · [Early Hardware Proof (`Inkling 2 Mini`)](#early-hardware-proof-thinking-machines-inkling-2-mini-frozen-v1) · [Hugging Face Companion](https://huggingface.co/HarleyCooper/Substrate-Pi5)

<p align="center">
  <a href="assets/pi5-hermes.png"><img src="assets/pi5-hermes.png" width="660" alt="Live Pi server and Hermes session. The model called multiply with 17 and 23, returned 391 and recalled both inputs on the next turn."></a>
</p>

*Local inference and multi-turn tool execution on a 16 GB Raspberry Pi 5: the terminal is on the laptop; every weight fetch, router score, and generated token executes locally off the Pi's NVMe SSD.*

---

## Why `INTELLECT-4`'s MoE Architecture Makes Custom Inference Easier When You Divide Weight Storage

Trying to run a monolithic `284.33B`-parameter **dense** checkpoint (`~67.76 GB` / `63.11 GiB` quantized, estimated) on a `16.00 GiB` (measured) device is an engineering nightmare: every single matrix multiply overflows physical RAM, every token must stream over `50 GB` (estimated) off flash (`~70` to `85 s/token` of raw PCIe Gen 3 x1 I/O alone, estimated) with a `0%` LRU cache hit rate, and kernels stall mid-loop waiting on OS page faults.

[**Prime Intellect's `INTELLECT-4`**](https://huggingface.co/PrimeIntellect/INTELLECT-4) ([`INTELLECT-4-BF16`](https://huggingface.co/PrimeIntellect/INTELLECT-4-BF16) — `284,332,230,231` total parameters, `568.75 GB` in `BF16`, `296.28 GB` in `MXFP8`, all measured) flips that problem on its head. Once you **stop treating the checkpoint as one undifferentiated `mmap()` blob** and instead **divide weight storage along the MoE boundary across RAM and NVMe**, writing a freestanding handwritten ARM64 assembly engine (`08-intellect4-pi5/`) becomes dramatically simpler and cleaner:

<p align="center">
  <a href="https://mermaid.ink/svg/pako:eNqNlHlv20YQxb_KA4EUNCqyJHUxAVJU8iEbjuxAVBKgVWGsyLG4CC9wlzqQ47N3lowS2UiA8q_lkPv2zW9m9pMVlwlZr2A9ZuUuTkWtsZyuCvCjmvWmFlWK2ezd1T8ra14WZSZ1KuM2gq0UWIgd7iPkuajsM9gf0gPuhNwS3oqNLDZYprVQKa5FVVGhzlbWv522eWY-i-582Buh6YH2lTrrYdeH3VTf3wLYSbkruneoWGhNNSXYyI1YHzQpiIo9sy4c50_MApbsQxEHWRSV2JDzKJpMQ2mRZQoV1WAx4jxzmTi50HmTPbUVdFJ9lop0TSI3iXR7FBQjIryRRbNv1RGLOCXsmEv3LYHxWGhZFvgNddmwYQUWpK2MWSAtNXTdFB-_H0pFsiqeIY_eTc3xzVrpNpELuZUJa88pL-sDJnWcSk2xbtiMzT_fDKIlfoc_cj0PMznFW4khFpP5U-RLg3wpmYGPVeN56zH_WBQsHHXel8YZZGG2wv46csOhkeuBlJYMi5Kz48ax2_enMKBzhdcI3OH4BcpH5NxQGeychGJ3yTMDwdFAcNTx_Z7nhbhJDLRYZLjsyjOtZfxRgTHevZ9zll-HL90wxOynZoLx2PX6J3Zejt1B_3_46R_99I9SV3LPIPxeEAZOlHG17h8ubhaX58uWSZSJNeyRO_R-xWXo-uF4iDkX4TXL9IOwbZSu9dYmKdg_dj11Mzi6GRzVIm6-jJzb9841iQTnZV7VpBSZZaFprxmM5wZtlfAXBreI9f5ntqIPE26QwSsf55FZ-UHI6-vzybP6mOb_vLJ8xKwvN03ZKMjyoanNFFzMJ20auWwtfBske2Q4B8MRRKx5-P_IxIHqHk6Qf2bSp23YjtgtZ3tVE3sVRWLkJ4v5NnQDZ4K7y_s7NqkS5n9LdUE8usd-8bwXphSOLp0FbaTiAcObsqxUD39TXTL5xOn24MqMvnpW8e7sU-qnkXYarR6snOpcyITvxk-WTilvb8mE2tvE-sI_iEaX0aGIOc4DTRxpqoSZX0jBQ5x_C3_5D2M4pFM?bgColor=white"><img src="https://mermaid.ink/svg/pako:eNqNlHlv20YQxb_KA4EUNCqyJHUxAVJU8iEbjuxAVBKgVWGsyLG4CC9wlzqQ47N3lowS2UiA8q_lkPv2zW9m9pMVlwlZr2A9ZuUuTkWtsZyuCvCjmvWmFlWK2ezd1T8ra14WZSZ1KuM2gq0UWIgd7iPkuajsM9gf0gPuhNwS3oqNLDZYprVQKa5FVVGhzlbWv522eWY-i-582Buh6YH2lTrrYdeH3VTf3wLYSbkruneoWGhNNSXYyI1YHzQpiIo9sy4c50_MApbsQxEHWRSV2JDzKJpMQ2mRZQoV1WAx4jxzmTi50HmTPbUVdFJ9lop0TSI3iXR7FBQjIryRRbNv1RGLOCXsmEv3LYHxWGhZFvgNddmwYQUWpK2MWSAtNXTdFB-_H0pFsiqeIY_eTc3xzVrpNpELuZUJa88pL-sDJnWcSk2xbtiMzT_fDKIlfoc_cj0PMznFW4khFpP5U-RLg3wpmYGPVeN56zH_WBQsHHXel8YZZGG2wv46csOhkeuBlJYMi5Kz48ax2_enMKBzhdcI3OH4BcpH5NxQGeychGJ3yTMDwdFAcNTx_Z7nhbhJDLRYZLjsyjOtZfxRgTHevZ9zll-HL90wxOynZoLx2PX6J3Zejt1B_3_46R_99I9SV3LPIPxeEAZOlHG17h8ubhaX58uWSZSJNeyRO_R-xWXo-uF4iDkX4TXL9IOwbZSu9dYmKdg_dj11Mzi6GRzVIm6-jJzb9841iQTnZV7VpBSZZaFprxmM5wZtlfAXBreI9f5ntqIPE26QwSsf55FZ-UHI6-vzybP6mOb_vLJ8xKwvN03ZKMjyoanNFFzMJ20auWwtfBske2Q4B8MRRKx5-P_IxIHqHk6Qf2bSp23YjtgtZ3tVE3sVRWLkJ4v5NnQDZ4K7y_s7NqkS5n9LdUE8usd-8bwXphSOLp0FbaTiAcObsqxUD39TXTL5xOn24MqMvnpW8e7sU-qnkXYarR6snOpcyITvxk-WTilvb8mE2tvE-sI_iEaX0aGIOc4DTRxpqoSZX0jBQ5x_C3_5D2M4pFM?bgColor=white" width="560" alt="How the expert store groups weights into blocks for direct reads"></a>
</p>

<details>
<summary>View the diagram in GitHub’s Mermaid renderer</summary>

```mermaid
flowchart TB
    subgraph GGUF["Monolithic GGUF via Raw OS mmap() (Why Naive Paging Thrash Happens)"]
        G1["w1 (gate_exps), w3 (up_exps), w2 (down_exps) scattered gigabytes apart"] --> G2["3 separate page-fault stalls per expert mid-matmul"]
        G2 --> G3["Streaming experts share Linux page cache with shared attention & routers -> evicts hot trunk"]
    end

    subgraph SUB["Substrate Divided Memory Architecture (SUBI4ST + 16.00 GiB Pi 5 RAM)"]
        T1["Tier 1 · Pinned Shared Trunk in RAM (~6.85 GiB, estimated) · 7.31B params = 2.57% of model (measured)"]
        T2["Tier 2 · 11,008 Identical Expert Bricks on NVMe (~59.88 GB, estimated) · 277.03B params = 97.43% of model (measured)"]
        T3["Tier 3 · Fixed 1,282-Slot O_DIRECT RAM Slab (6.50 GiB, estimated) · 5.1875 MiB = 1,328 pages per brick (estimated)"]
        T4["Tier 4 · Single-KV-Head Compressed Context (~0.25 GiB @ 4K ctx, estimated) · SWA + 4:1 CSA + 128:1 HCA"]
        T2 -->|"1 contiguous io_uring DMA per missed expert (6 of 256 active/layer, measured)"| T3
        T1 --> K["Freestanding ARMv8.2-A NEON + sdot Kernels · 100% RAM-to-Register Loops, Zero Mid-Kernel Faults"]
        T3 --> K
        T4 --> K
    end
```

</details>

### Five Reasons Dividing MoE Weight Storage Simplifies Custom Assembly

1. **Every Complex Operator Lives 100% Permanently in RAM (`Tier 1: ~6.85 GiB`, estimated)**:
   - Only `7,306,839,639` parameters (`7.31B`, or **`2.57%` of the model** — measured) belong to the always-active shared trunk: Q/KV/O-LoRA attention, `4`-stream `20`-iteration Sinkhorn Hyper-Connections (`hc_mult = 4`, measured), `CSA`/`HCA` token compressors, the `64`-head Walsh-Hadamard Lightning Indexer (`top-512`, measured), router gates, `tid2eid` lookup tables, and the `1` shared expert per layer (`ffn_shexp`).
   - Kept in `Q8_0` and `F32`, that entire shared trunk fits permanently inside `~6.85 GiB` of RAM (estimated; `~3.70 GiB` estimated with optional `Q4_0` shared 2D projections). **None of those complex operators ever touch disk I/O or handle asynchronous page faults** — their assembly routines are pure, linear pointer-to-register math running at LPDDR4X memory speed (`~15` to `20 GB/s`, estimated).
2. **97.43% of the Model Collapses into `11,008` Identical, Self-Contained `5.1875 MiB` Bricks (`Tier 2 -> Tier 3`)**:
   - The remaining `277,025,390,592` parameters (`277.03B`, measured) are `43` layers x `256` routed experts = `11,008` structurally identical SwiGLU blocks, of which only **`6` per layer (`2.34%`, measured)** fire on a token (`13.80B` total active parameters per token — measured).
   - In standard GGUF, a single expert's `w1`, `w3`, and `w2` matrices sit in three separate multi-gigabyte tensors, causing scattered seeks. [`store/pack.py`](08-intellect4-pi5/store/pack.py) repacks each `(layer, expert)` triplet byte-for-byte (`[w1 (IQ1_S) | w3 (IQ1_S) | w2 (IQ2_XXS)]`) into **one contiguous `5,439,488`-byte (`5.1875 MiB` = exact `1,328` x `4 KiB` pages, `0` bytes padding — estimated) [`SUBI4ST`](08-intellect4-pi5/store/FORMAT.md) extent**.
3. **Zero `malloc`, Zero Fragmentation, and `O(1)` Assembly Addressing**:
   - Because all `11,008` (measured) expert bricks have the exact same byte length (`5,439,488` B, estimated), the freestanding engine needs **no dynamic heap allocator and no variable-size eviction logic** in assembly.
   - `engine/cache.S` manages a flat `6.50 GiB` (`1,282`-slot, estimated) `MAP_ANONYMOUS` slab where every slot is `5,439,488` bytes, resolving any `(layer, expert)` NVMe address in one multiply-add (`experts_offset + (layer * 256 + expert) * 5439488`) and transferring misses via `io_uring` + `O_DIRECT` without polluting the Linux page cache or evicting `Tier 1`.
4. **Compute Only Launches on Complete RAM-Resident Bricks (Zero Mid-Kernel I/O Stalls)**:
   - Layers `0..2` (`num_hash_layers = 3`, measured) select their `6` experts from a static `[129280, 6]` `I32` `tid2eid` table (`8.88 MiB` in RAM, measured), letting `uring.S` prefetch all `18` early-layer bricks **before layer `0` even starts**.
   - Layers `3..42` (`40` learned `sqrtsoftplus` layers, measured) submit `io_uring` reads for any of the `6` selected bricks missing from the `1,282`-slot slab **before** evaluating the resident shared expert (`ffn_shexp`), overlapping PCIe NVMe DMA (`~800 MB/s` on PCIe Gen 3 x1, estimated) with Cortex-A76 NEON `sdot` compute. By the time `gemv_iq1_s_q8_1` and `gemv_iq2_xxs_q8_1` run, all `6` bricks sit contiguously in RAM.
5. **Single-Head Compressed Context Isolates Conversation Growth (`Tier 4: ~0.25 GiB`, estimated)**:
   - Standard multi-head KV caches balloon with sequence length and squeeze out weight caches. `INTELLECT-4` shares **`1` `512`-dim KV vector (`K == V`, measured)** compressed via a `128`-token sliding window (`layers 0, 1`), `4:1` CSA (`21` even layers), and `128:1` HCA (`20` odd layers — all measured), keeping the entire `4,096`-token state + `4`-stream mHC scratch inside `~0.25 GiB` (estimated) and leaving `~1.50 GiB` for Linux plus `~0.90 GiB` free safety headroom inside `16.00 GiB` (measured).

| Pi 5 Memory / Storage Tier | Physical Device | Capacity / Footprint | What Lives There & Why It Simplifies Inference |
| --- | --- | ---: | --- |
| **Backing Expert Store** | `1 TB` PCIe x1 NVMe SSD | `~67.76 GB` / `63.11 GiB` (estimated) | Complete [`SUBI4ST`](08-intellect4-pi5/store/FORMAT.md) single-file store (`< 7%` of `1 TB` drive — estimated), SHA-256 verified byte-for-byte against the reference `llama.cpp` oracle GGUF. |
| **Tier 1 — Pinned Shared Trunk** | Pi 5 LPDDR4X RAM | `~6.85 GiB` (estimated) | All `43` layers of attention, Sinkhorn mHC, compressors, Lightning Indexers, routers, `tid2eid`, and shared experts (`7.31B` params — measured). Always hot; zero disk I/O. |
| **Tier 2/3 — Fixed Expert Slab** | NVMe -> LPDDR4X RAM | `6.50 GiB` (`1,282` bricks, estimated) | Uniform `5.1875 MiB` (`1,328`-page, estimated) `(layer, expert)` slots populated via `io_uring` `O_DIRECT`. Worst-case cold token reads `<= 1.31 GiB` (`258` bricks, estimated); decode target `~2.0` to `4.8 s/token` on PCIe Gen 3 x1 (estimated). |
| **Tier 4 — Compressed Context** | LPDDR4X RAM <-> NVMe | `~0.25 GiB` @ `4,096` ctx (estimated) | Single-head SWA + `4:1` CSA + `128:1` HCA + LID caches; `SAVE_KV` / `LOAD_KV` snapshots dump or restore full `4,096`-token state in `< 0.35 s` (estimated). |
| **Kernel + Free Safety Margin** | Pi 5 LPDDR4X RAM | `~2.40 GiB` (`1.50 + 0.90`, estimated) | Linux AArch64 kernel, `io_uring` SQ/CQ rings, and free headroom preventing OOM or swap thrashing inside `16.00 GiB` (measured). |

---

## Closed-Loop Harness Adaptation: Steering Divided Memory from User Behavior

Dividing memory into explicit tiers unlocks something an opaque OS page cache cannot do: **the agent harness can observe live routing and user behavior, then actively reshape which expert bricks and KV states sit in RAM**.

Slow local inference has a distinct physical cadence. Multi-minute model generation phases alternate with tool executions, file reads, and user reading/typing pauses (`Plate V`), while a concentrated subset of `(layer, expert)` bricks recurs across related turns (`Plate VI`):

<p align="center">
  <a href="assets/pi5-phases.png"><img src="assets/pi5-phases.png" width="580" alt="One question, three phases on the Pi 5: 74.36 seconds model-to-tool, 2.09 seconds GitHub lookup, and 217.48 seconds model reply."></a>
</p>

<p align="center">
  <a href="assets/pi5-experts.png"><img src="assets/pi5-experts.png" width="580" alt="Top five layer and expert pairs in rank order across runs, with repeated pairs highlighted in red."></a>
</p>

*Measured Pi 5 execution cadence (`Plate V`, `293.93 s` across `454` positions) and recurring `(layer, expert)` rankings (`Plate VI`, rolling profile estimates). Because routing math (`Tier 1`) and brick residency (`Tier 3`) are decoupled, steering the cache changes latency and SSD reads while keeping greedy logits and token IDs `100%` bit-identical.*

<p align="center">
  <a href="https://mermaid.ink/svg/pako:eNptkltv2kAQRv_KJz9EoJprLo2qqKq5hKAEgoCSh1KhxR5ghdm1dtcBFNLf3jG3VG394tVqdOZ8M_vmhToi7wu8WazX4UIYh6f-WIG_WvMhGP0Ye98tGVwgmJNyqNFCvEptME7L5elnBKGTr4R7GROG24R8DLWOURdx7KNn9Cpx6HALH-2IS16kivR67P1EofAVD0G_yw2CSCR7Sm_rFlrhQRhF1p5a9MgUMgRqRobLDDrjbhaf8DjCQInELjQ3EUrMyTD6YN_sthh9b4isEyqSao6g37m5QlPNpaITvOJXb6uFA3kQiylTy8XqNVqyluGHkrPnGCFXwlGUP5rvxt5TJtzXqSPUByPkYrEl4yPR1geVi0W6zjOrlBgdliJpl2zhLGpbR3bs7fbRD6LZ6cisFPHCkiih1-7C6eSMpU1CxuUxzUQtotRkgVw26guk2YISwb89utEJOLnUk0PR86TR7jfrw1PiX7flMjq1kkWv3ia0SOESm8pfKQ9ujNoviof5j2y1iEEwak54SiU8PQeN7LTWZmkTERISQzO5Qe6O53l5jWwqf_B3GHSDHmt2Rx0eoFaONu68zPPq7z6W8Q1Xjwjd5r-eGexD1PPhrcishIz4Zb95bkGr_RuPaCbS2HnvXCBSpwdbFfK9Mym_Ty9NIqY2pJgbsTpev_8GGPL34Q?bgColor=white"><img src="https://mermaid.ink/svg/pako:eNptkltv2kAQRv_KJz9EoJprLo2qqKq5hKAEgoCSh1KhxR5ghdm1dtcBFNLf3jG3VG394tVqdOZ8M_vmhToi7wu8WazX4UIYh6f-WIG_WvMhGP0Ye98tGVwgmJNyqNFCvEptME7L5elnBKGTr4R7GROG24R8DLWOURdx7KNn9Cpx6HALH-2IS16kivR67P1EofAVD0G_yw2CSCR7Sm_rFlrhQRhF1p5a9MgUMgRqRobLDDrjbhaf8DjCQInELjQ3EUrMyTD6YN_sthh9b4isEyqSao6g37m5QlPNpaITvOJXb6uFA3kQiylTy8XqNVqyluGHkrPnGCFXwlGUP5rvxt5TJtzXqSPUByPkYrEl4yPR1geVi0W6zjOrlBgdliJpl2zhLGpbR3bs7fbRD6LZ6cisFPHCkiih1-7C6eSMpU1CxuUxzUQtotRkgVw26guk2YISwb89utEJOLnUk0PR86TR7jfrw1PiX7flMjq1kkWv3ia0SOESm8pfKQ9ujNoviof5j2y1iEEwak54SiU8PQeN7LTWZmkTERISQzO5Qe6O53l5jWwqf_B3GHSDHmt2Rx0eoFaONu68zPPq7z6W8Q1Xjwjd5r-eGexD1PPhrcishIz4Zb95bkGr_RuPaCbS2HnvXCBSpwdbFfK9Mym_Ty9NIqY2pJgbsTpev_8GGPL34Q?bgColor=white" width="640" alt="How observed routes guide prefetching and cache placement"></a>
</p>

<details>
<summary>View the diagram in GitHub’s Mermaid renderer</summary>

```mermaid
flowchart LR
    BEHAV["User & Agent Behavior · Active File Type, Tool Call, Prompt Mode, Idle Window"] --> HARN["Adaptive Python Harness · Per-Mode Brick Profiles + KV Snapshot Manager"]
    ENG["Freestanding ARM64 Engine · 1,282-Brick Slab + 0.25 GiB KV Tier (estimated)"] -->|"Live Route CSV (layer, pos, e0..e5) + /proc/diskstats Bytes"| HARN
    HARN -->|"1. WARM / PIN top (layer, expert) bricks during tool & user pauses"| DMA["io_uring O_DIRECT · ~800 MB/s PCIe Gen 3 x1 (estimated)"]
    DMA --> ENG
    HARN -->|"2. SAVE_KV / LOAD_KV workspace prefix (< 0.35 s, estimated)"| SNAP["NVMe Context Snapshots · < 0.25 GiB @ 4K ctx (estimated)"]
    SNAP --> ENG
```

</details>

1. **Workflow-Clustered Brick Profiles (`profile_<mode>.json`)**: Extending v1's two-horizon rolling profiler ([`00-engine/inkling2/pi5/live.py`](00-engine/inkling2/pi5/live.py), `256`- and `65,536`-position half-lives — measured), the harness clusters observed `(layer, pos, e0..e5)` traces by user activity (Python RLM coding, shell diagnostics, JSON tool calls, prose Q&A) and pre-stages the matching `(layer, expert)` bricks on mode switch.
2. **Free-Window NVMe Prefetching During Tool Runs and User Think-Time**: While external tools execute or the user reads output and types a follow-up, CPU cores and PCIe Gen 3 x1 bandwidth (`~800 MB/s`, estimated) sit completely idle. Just `2.0 seconds` (estimated) of pause time streams `~300` predicted `5.1875 MiB` (estimated) bricks (`~1.52 GiB`, estimated) into cold slab slots before the next prompt arrives.
3. **Segmented Pinning Inside the `1,282`-Brick Slab**: A `1`-bit protected tier pins the user's highest-hit habitual `(layer, expert)` bricks (`256` to `512` slots = `1.30` to `2.59 GiB`, estimated) so pasting a noisy log cannot flush core syntax and reasoning bricks, while `770` to `1,026` dynamic LRU slots (`3.91` to `5.20 GiB`, estimated) absorb transient misses.
4. **Incremental `tid2eid` Staging and Sub-Second `SAVE_KV` / `LOAD_KV` Swaps**: Tokenizing incoming user text or tool stdout immediately reveals `100%` of layers `0..2` (`3` hash-routed layers, measured) via `tid2eid` before `PROMPT` dispatch, while `LOAD_KV` swaps pre-computed `4,096`-token project prefixes (`< 0.25 GiB`, estimated) from NVMe into `Tier 4` in **`< 0.35 seconds` (estimated)** — bypassing minutes of prompt prefill I/O.

---

## Production Rollout Gates & Tooling ([`08-intellect4-pi5/`](08-intellect4-pi5/PLAN.md))

All v2 components are designed for air-gapped on-Pi verification (one command returning one JSON telemetry report per hardware gate) paired with deterministic tiny-model parity tests under `qemu-aarch64` / ARM64 CI:

| Gate | Tooling & Specs in `08-intellect4-pi5/` | Verification Contract |
| --- | --- | --- |
| **Step 0 — Architecture & Memory Plan** | [`PLAN.md`](08-intellect4-pi5/PLAN.md) | Primary-source verification of `INTELLECT-4` (`43` layers, `284.33B` total / `13.80B` active — measured), converter patches, rejection of incomplete community shard `persadian/DeepSeek-V4-Flash-IQ1_S-XL` (`61.54 GB`, missing layers `35..42` — measured), and `16.00 GiB` tiered RAM budget. |
| **Gate 1 — On-Pi Demand-Paged Baseline** | [`baseline/RUNBOOK.md`](08-intellect4-pi5/baseline/RUNBOOK.md) · [`baseline/build.sh`](08-intellect4-pi5/baseline/build.sh) · [`baseline/measure.py`](08-intellect4-pi5/baseline/measure.py) · [`baseline/run.sh`](08-intellect4-pi5/baseline/run.sh) | Builds pinned CPU-only `llama.cpp` (`165d8a2f`, `armv8.2-a+dotprod`) offline with whole-file prefetch disabled; records greedy token IDs, prompt/decode `s/tok`, major faults, `/proc/diskstats` NVMe read bytes, peak RSS, swap delta, and PCIe link speed into `baseline.json`. |
| **Gate 2 — Converter & `SUBI4ST` Packer** | [`store/FORMAT.md`](08-intellect4-pi5/store/FORMAT.md) · [`store/convert_intellect4.py`](08-intellect4-pi5/store/convert_intellect4.py) · [`store/pack.py`](08-intellect4-pi5/store/pack.py) · [`store/verify.py`](08-intellect4-pi5/store/verify.py) · [`tests/test_store.py`](08-intellect4-pi5/tests/test_store.py) | Converts `INTELLECT-4-BF16` (`rope_parameters["compress"]` YaRN + `BF16`/`MXFP8` expert stacking) and stream-repacks (`<= 64 MiB` buffer — estimated) byte-identical quantized weights into `Tier 1` shared tensors and `11,008` `4 KiB`-aligned `Tier 2` expert bricks with SHA-256 verification. |
| **Gate 3 — Freestanding ARM64 Engine** | `engine/*.S` · [`tests/make_tiny_intellect4.py`](08-intellect4-pi5/tests/make_tiny_intellect4.py) · [`pi/experiment.py`](08-intellect4-pi5/pi/experiment.py) · [`pi/RUNBOOK.md`](08-intellect4-pi5/pi/RUNBOOK.md) | Freestanding static ELF (`0` `libc`, verified via `readelf -d`) implementing `IQ1_S`, `IQ2_XXS`, and `Q8_0` NEON + `sdot` kernels, `20`-step Sinkhorn mHC, SWA/CSA/HCA + Lightning Indexer, `io_uring` `O_DIRECT` slab cache, `SAVE_KV`/`LOAD_KV`, and NumPy kernel tests. Passing requires `100%` greedy token agreement with the reference. |

## INTELLECT-4 on Raspberry Pi 5

**2026-12-20 · 17:29 UTC — Four-layer pilot.** Substrate’s ARM64 engine generated tokens on a 16 GB Raspberry Pi 5 using quantized weights from the first four layers and output head of [Prime Intellect’s BF16 checkpoint](https://huggingface.co/PrimeIntellect/INTELLECT-4-BF16/tree/8864ca58f881f4f9190f45b478aa86d79201d30d). The [store verifier](08-intellect4-pi5/store/verify.py) matched all 104 shared tensors and 3,072 expert slices on the NVMe drive against the GGUF.

The [test harness](08-intellect4-pi5/pi/experiment.py) compared the engine with the pinned `llama.cpp` reference, both running natively on the Pi. On the nine-token prompt (`prompt_swa_9`), the first observed routing difference was at the seventh input token in layer 3. With an F16 key-value (KV) cache, the engine selected expert 208 and the reference selected expert 6. They agreed on the other five experts and the first two generated tokens.

**2026-12-20 · 17:56 UTC — F32 comparison.** The [pilot launcher at `46cbdb0`](https://github.com/HarleyCoops/Substrate/commit/46cbdb0e917e9f934bb8657d632041814088b9ec) confirmed 32-bit KV in both programs. All three F32 cache save and restore checks passed. Each expert set below covers one layer at one token position.

| Native Pi 5 measurement | F16 KV | F32 KV |
| --- | ---: | ---: |
| Short suite, matching token IDs | 3 / 3 | 3 / 3 |
| Default suite, matching token IDs | 18 / 24 | 18 / 24 |
| Default suite, matching expert sets | 185 / 208 | 176 / 208 |
| Fixed 11-token replay, matching expert sets | 43 / 44 | 44 / 44 |
| Replay, engine’s next token | `65802` | `122445` |
| Replay, reference’s next token | `40046` | `65802` |

**The replay recovered the missing expert set, but the third prediction still differed.** The reverse also occurred. On the 18-token prompt, F32 showed routing differences at 12 positions even though all eight generated IDs matched. The default suite lets each program continue with its own predictions. Once those diverge, later routing differences can reflect different input histories. The replay holds the history fixed.

**2026-12-20 · 17:57 UTC — Rollback verified.** All 32 native tests passed. Switching back to F16 reproduced the original short and default token IDs and routing traces exactly.

### Experimental build on the Pi

**2026-12-20 · 18:29 UTC — Four-layer results reported.** The experimental engine ran separately from the deployed pilot. Both comparisons used the default suite with F32 KV and the native `llama.cpp` reference.

| Build | Matching generated token IDs | Matching expert sets |
| --- | ---: | ---: |
| Deployed (`46cbdb0`) | 18 / 24 | 176 / 208 |
| Experimental | 24 / 24 | 192 / 208 |

The experimental engine and the reference generated the same token sequence for each prompt. That rules out different token histories as the explanation for the 16 remaining routing disagreements. The next comparison can focus on the router inputs and scores at the first differing position.

### Using the disagreement to test a repair

Layers 0–2 look up experts by token ID. Layer 3 is the [first to select experts from learned scores](08-intellect4-pi5/engine/router.S), so it can reveal numerical differences introduced earlier. The differing token gives us a specific decision to investigate. For engine parity, the reference defines the target. For the invoice example, success means catching a duplicate fee while accepting legitimate charges.

On the Pi and under **Cortex-A76 QEMU**, increasing the expert cache from 512 MiB to 2 GiB reduced evictions from 125 to zero. All 129,280 next-token scores stayed byte-identical within each run pair. Raising the Pi’s context limit from 256 to 1,024 also left the scores unchanged. At each KV precision, the assembly engine produced identical score hashes on the Pi and under QEMU. The native Pi and x86-64 reference hashes differed, so the table uses the Pi reference throughout.

The [four-layer pilot launcher](08-intellect4-pi5/pi/RUNBOOK.md#replaying-the-four-layer-pilot) uses F32 KV for both programs and keeps F16 available for comparison. The full 43-layer model needs its own parity test.

Our next Pi experiment applies the approach in [FailureIsAllYouNeed](https://github.com/HarleyCoops/FailureIsAllYouNeed/blob/37d2dee30e268afc908922402d98a79715ccad8a/docs/IDEA.md).

1. Replay `1,2,3,4,5,6,7,8,9,22059,2133` with the pilot weights and fixed KV precision.
2. Vary the NVMe read method, [expert cache residency](08-intellect4-pi5/agent/RUNBOOK.md) and KV restoration one at a time. Compare the bytes read, layer outputs and routing scores to locate the earliest difference.
3. Keep a correction only if it fixes the recorded decision and preserves performance on independent, held-out prompts.

---

## Early Hardware Proof: Thinking Machines' Inkling 2 Mini (Frozen v1)

Before redesigning the entire runtime into freestanding ARM64 assembly and `SUBI4ST` expert bricks for `INTELLECT-4`, Substrate v1 ([`00-engine/inkling2/pi5/`](00-engine/inkling2/pi5/README.md), frozen baseline) validated local NVMe-backed MoE inference and router observation on the same 16 GB Raspberry Pi 5 + 1 TB Lexar NVMe SSD using [Thinking Machines' `Inkling 2 Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (`10.32 GB` `IQ2_XXS` GGUF — measured):

- **Deterministic cross-platform smoke test (December 15, 2026)**: Two Cortex-A76 CPU workers running [`00-engine/inkling2/pi5/build.sh`](00-engine/inkling2/pi5/build.sh) (custom `llama.cpp` with whole-file prefetch disabled via [`install.py`](00-engine/inkling2/pi5/install.py) and ARM64 `48`-visit recurrent layer scheduling + BPE merges in [`mini_arm64.S`](00-engine/inkling2/snapdragon/mini_arm64.S)) generated ` Ottawa. The` (`[220, 37429, 13, 149917]` — measured) on `"The capital of Canada is"`, matching the Snapdragon X Elite reference token-for-token.
- **Offline multi-turn tool execution**: Paired with [Hermes Agent](https://github.com/NousResearch/hermes-agent) over an SSH tunnel, the Pi completed multi-turn arithmetic (`17 * 23 = 391` and input recall in `assets/pi5-hermes.png`), single-repo push verification (`293.93 s` across `454` evaluated positions — measured), and a two-repository timestamp diff (`728.11 s` across `1,018` positions and `390,912` routed expert selections — measured in [`assets/pi5-github-phases.json`](assets/pi5-github-phases.json)).
- **First closed-loop residency test**: Observing `10` positions on a France prompt ([`assets/pi5-first-run.json`](assets/pi5-first-run.json)) selected `46` of `3,072` physical expert sets under a `128 MiB` `POSIX_FADV_WILLNEED` budget ([`residency.py`](00-engine/inkling2/pi5/residency.py)), covering `21.93%` of Canada selections (measured) with identical routes and tokens (`PASS token and observed route agreement`). Controlled `312`-prompt follow-up traces (`16,866` positions — measured) in [`00-engine/inkling2/e124/`](00-engine/inkling2/e124/README.md) ([`assets/Expert-124.png`](assets/Expert-124.png)) showed `42.395%` pass-aware coverage across repeated layers (`56.249%` in Layer `17` — measured), directly motivating v2's dedicated `O_DIRECT` expert slab.

<details>
<summary>Reproduce the frozen Pi 5 v1 Inkling 2 Mini smoke test & explore earlier platforms</summary>

Place `Inkling-2-Mini-IQ2_XXS.gguf` ([`bartowski/Inkling-2-Mini-GGUF`](https://huggingface.co/bartowski/Inkling-2-Mini-GGUF)) on the Pi's NVMe drive and run from [`00-engine/inkling2/pi5/`](00-engine/inkling2/pi5/README.md):

```bash
set -e
umask 077
model="$HOME/substrate-pi5/Inkling-2-Mini-IQ2_XXS.gguf"
echo "bd4eb9ded7cabdafe9d94051fb75df947a75086f0575e09f69e61971e9029432  $model" | sha256sum -c -
bash build.sh "$HOME/substrate-pi5/bin"
python3 experiment.py --server "$HOME/substrate-pi5/bin/inkling-pi5" --model "$model" --learn --mib 128
```

<p align="center">
  <a href="assets/pi5-transfer.png"><img src="assets/pi5-transfer.png" width="660" alt="Inkling IQ2_XXS at 30% during the SSH transfer to the Pi NVMe"></a>
</p>

- **Pi 5 v1 guide & `systemd` service**: [`00-engine/inkling2/pi5/README.md`](00-engine/inkling2/pi5/README.md) · [Frozen v1 commit](https://github.com/HarleyCoops/Substrate/tree/0623d3b99d165e83fd046dfc883269f6a93b167b) · [Deployed ARM64 build](https://github.com/HarleyCoops/Substrate/actions/runs/49553556723)
- **Layer 17, Expert 124 routing study**: [`00-engine/inkling2/e124/README.md`](00-engine/inkling2/e124/README.md) · [Colab routing notebook](https://colab.research.google.com/github/HarleyCoops/Substrate/blob/main/00-engine/inkling2/e124/Expert124.ipynb)
- **Other platforms in this repo**: [Windows ARM64 + Snapdragon Adreno OpenCL](00-engine/inkling2/snapdragon/README.md) · [Hermes on NVIDIA L4 (`COLAB.md`)](COLAB.md) · [L4 stock comparison (`L4-results.md`)](L4-results.md) · [Freestanding `llm.asm` upstream phases (`01`–`07`, `UPSTREAM.md`)](UPSTREAM.md)

</details>

---

## Credits

Substrate began as a fork of [alesha-pro/llm.asm](https://github.com/alesha-pro/llm.asm) ([`UPSTREAM.md`](UPSTREAM.md)). Following the early Pi 5 v1 NVMe proof on [Thinking Machines' `Inkling 2 Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) with [llama.cpp](https://github.com/ggml-org/llama.cpp) and [Hermes Agent](https://github.com/NousResearch/hermes-agent), Pi 5 v2 ([`08-intellect4-pi5/`](08-intellect4-pi5/PLAN.md)) rebuilds local NVMe-streamed MoE inference from scratch in freestanding ARM64 assembly for [Prime Intellect's `INTELLECT-4`](https://huggingface.co/PrimeIntellect/INTELLECT-4).
