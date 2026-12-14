# Inkling 2 Mini on one Colab L4

**The specialized SiTU kernel took less time in both synthetic layouts. Full-model decode throughput was effectively tied on this workload.**

Source data comes from the maintainer's Colab console output for the [six-launch comparison](https://github.com/HarleyCoops/Substrate/blob/201f7caa3e1717be539d00faa6ea64803a730991/00-engine/inkling2/bench.py). This is a transcription of one run. The original archive, GPU telemetry, driver version, executable hashes and individual CUDA event samples have not been independently inspected.

## Full-model decode

The [V2 wrapper](00-engine/inkling2/v2/profile_station.py) requests one 65,536-token slot. Each launch warms up and generates three greedy 128-token continuations of the same short prompt with prompt caching disabled. The prompt asks for the first 100 primes. Across 18 completions, the prompt IDs and all 128 output IDs matched the first reference trace. This tests one deterministic sequence repeatedly.

| Configuration | Median tokens/s | Change vs stock |
| --- | ---: | ---: |
| Stock llama.cpp | 43.5734 | — |
| Host assembly, upstream SiTU | 43.5067 | −0.15% |
| Host assembly, specialized SiTU | 43.6405 | +0.15% |

The full candidate was 0.31% ahead of the host-only build. These medians pool six measurements per configuration, with only two separate server starts per configuration. Tokenization and prompt processing are excluded from the decode rate.

### Why order matters

All entries below are tokens per second.

| Launch | Build | Decode 1 | Decode 2 | Decode 3 | Launch median |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | Stock | 44.1795 | 43.9631 | 43.9685 | 43.9685 |
| 2 | Host | 43.8133 | 43.7032 | 43.6909 | 43.7032 |
| 3 | Host + PTX | 43.8947 | 43.7919 | 43.8247 | 43.8247 |
| 4 | Host + PTX | 43.4243 | 43.4890 | 43.3536 | 43.4243 |
| 5 | Host | 43.3226 | 43.2182 | 43.1399 | 43.2182 |
| 6 | Stock | 43.1838 | 43.1162 | 43.1001 | 43.1162 |

Stock slowed 1.94% from the first launch to the last. Comparing launch medians, the full candidate trailed stock by 0.33% in the first half and led by 0.71% in the reverse half. The observed 0.15% pooled advantage corresponds to about 35 microseconds per generated token. The direction changes with order. This run does not establish a repeatable end-to-end improvement or a cause for the drift.

## SiTU in isolation

[CUDA events](00-engine/inkling2/check_gpu.cu) measure stream time over batches of 1,000 launches. The profiler warms each implementation and alternates launch order across ten measured pairs per layout. The reported speed ratio divides the stock median by the specialized median.

| Synthetic layout | Stock µs/launch | Specialized µs/launch | Time saved | Speed ratio |
| --- | ---: | ---: | ---: | ---: |
| Separate buffers | 2.799104 | 2.748928 | 50.176 ns | 1.0183× |
| Interleaved views | 2.810368 | 2.735616 | 74.752 ns | 1.0273× |

The profiler runs outside model graph capture. Timings may include gaps between launches. The difference includes both launch geometry and generated instructions. It does not isolate the contribution of inline PTX alone.

## Next measurement

Repeat randomized, balanced blocks on the same GPU and compare within-block differences. Retain per-launch clocks, power, temperature, memory and token traces. Profile the live decode graph for time spent in expert matrix multiplies, attention, SiTU and launch overhead before choosing another kernel. Test long prompts separately and measure tokenization independently.

[Run the comparison](00-engine/inkling2/README.md#profile-a-running-v2-station)
