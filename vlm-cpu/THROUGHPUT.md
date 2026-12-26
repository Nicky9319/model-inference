# Throughput of four small vision-language models on CPU (2026-12-27)

## Conclusion

- **LFM2.5-VL 1.6B, MiniCPM-V 4.6 and Qwen3.5 0.8B all write about 35 to 42 output tokens per second** when running alone on short requests.
- **Gemma 4 E2B writes about half that (17 to 20)**, holds about 5 GB of memory and costs about twice the CPU time per token.
- **Qwen3.5 0.8B needs the least memory** (about 0.9 to 1.5 GB).
- **Running two models at once slowed both** in the cases seen.
- These figures come from ordinary use and a few short test prompts, not a controlled benchmark. Gaps of a few tokens per second between the three faster models mean nothing.

## Speed in real use

Ten requests sent by hand on 2026-12-27, 02:31 to 02:36 IST, taken from the model servers' own timing logs.
Overall speed is all output tokens divided by all generation time.

| Model | Requests | Output tokens | Overall output speed (tokens/s) | Range per request |
|---|---|---|---|---|
| MiniCPM-V 4.6 | 5 | 1578 | 29.1 | 24.5 to 44.4 |
| Gemma 4 E2B | 2 | 1130 | 17.2 | 16.5 to 20.3 |
| LFM2.5-VL 1.6B | 3 | 512 | 33.8 | 26.3 to 35.9 |
| Qwen3.5 0.8B | not available | | | |

Qwen's log was lost when its container was recreated during a benchmark run that was then cancelled.

MiniCPM's overall figure is pulled down by one reply of 815 tokens at 24.5 tokens/s. The cause is not known.
Its other four requests ran at 35.7 to 44.4.

| Time (IST) | Model | New input tokens | Input time (s) | Output tokens | Output time (s) | Output tokens/s |
|---|---|---|---|---|---|---|
| 02:31:01 | MiniCPM | 13 | 0.1 | 17 | 0.4 | 44.4 |
| 02:31:05 | MiniCPM | 34 | 0.1 | 43 | 1.1 | 39.1 |
| 02:31:13 | MiniCPM | 61 | 0.2 | 48 | 1.3 | 38.2 |
| 02:31:30 | Gemma | 15 | 0.1 | 235 | 11.6 | 20.3 |
| 02:32:07 | LFM | 17 | 0.1 | 82 | 3.1 | 26.3 |
| 02:32:36 | Gemma | 273 | 0.7 | 895 | 54.1 | 16.5 |
| 02:33:00 | LFM | 1404 | 33.9 | 89 | 2.6 | 34.9 |
| 02:33:20 | LFM | 22 | 0.1 | 341 | 9.5 | 35.9 |
| 02:34:36 | MiniCPM | 520 | 15.4 | 655 | 18.4 | 35.7 |
| 02:35:33 | MiniCPM | 672 | 4.1 | 815 | 33.2 | 24.5 |

Times are when the reply finished. "New input tokens" leaves out tokens the server reused from its cache.

## Resource use

From short test prompts run one model at a time, reasoning on and off, before the runs above.

| Model | Output tokens/s | CPU cores used | CPU-seconds per 100 output tokens* | Peak memory | 512 px plain image: first token |
|---|---|---|---|---|---|
| Qwen3.5 0.8B | 36 to 42 | 4.2 to 4.5 | about 11 | 1.3 to 1.5 GB | 1.5 s |
| MiniCPM-V 4.6 | 36 to 40 | 4.1 to 5.5 | about 11 | 2.1 to 2.3 GB | 6.8 s |
| LFM2.5-VL 1.6B | about 40 | 5.0 to 5.1 | about 13 | 1.9 to 2.0 GB | 5.4 s |
| Gemma 4 E2B | 18 to 20 | 4.8 to 4.9 | about 26 | 5.1 to 5.2 GB | 2.5 s |

\* From the logic puzzle with reasoning off. It includes the CPU time spent reading the prompt.

Qwen has also been seen at about 0.9 GB shortly after a start. The image was a single flat colour.

## What this means

- **Reply length decides the wait.** 500 output tokens take about 13 s at 40 tokens/s and about 29 s at 17 tokens/s.
- **Long input can cost more than the reply.** LFM read 1404 tokens in 33.9 s (about 41 tokens/s) and then answered in 2.6 s. MiniCPM's input speed varied widely between requests (520 tokens in 15.4 s, 672 in 4.1 s). The logs do not say which requests carried images, so the cause is not known.
- **Models share the CPU.** LFM wrote 26.3 tokens/s while Gemma was generating, against 35.9 when the logs show no other request. Gemma's running average fell from 17.8 to 16.5 while LFM was reading its long input. Stop idle models only to free memory; it is simultaneous requests that cost speed.
- **Reasoning multiplies output tokens**, so time and CPU rise with it. On the logic puzzle, MiniCPM went from 195 to 931 tokens and Gemma from 345 to 574. Qwen reached the 1500-token limit without an answer.

## Setup

| Item | Value |
|---|---|
| CPU | Intel Core Ultra 9 185H, 16 cores, 22 threads |
| Memory | 30 GB, plus 8 GB swap (7.7 GB in use when checked at 02:42 IST) |
| OS | Linux 7.0.0-44-generic, power profile "balanced" |
| Server | llama.cpp `server-b13681` in Docker 29.6.2, CPU only |
| Threads | 6 per server (from the server logs) |
| Slots and context | 4 slots, 8192 tokens |
| Also running | other containers (DINO, YOLO detect, YOLO pose, a pose viewer), idle when checked |

| Model | Weights | Licence |
|---|---|---|
| [Qwen3.5 0.8B](https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF) | Q4_K_M | not checked |
| [MiniCPM-V 4.6](https://huggingface.co/openbmb/MiniCPM-V-4.6-gguf) | Q4_K_M | not checked |
| [Gemma 4 E2B](https://huggingface.co/ggml-org/gemma-4-E2B-it-GGUF) | Q4_0 | Apache 2.0 (per the model card, as noted in its README) |
| [LFM2.5-VL 1.6B](https://huggingface.co/LiquidAI/LFM2.5-VL-1.6B-GGUF) | Q4_K_M | LFM Open License v1.0 |

## Limits

- Few requests per model, with different prompts and lengths, so the models did not do equal work.
- Memory and CPU were not logged for the hand-sent requests.
- Answer quality is not assessed here.
- Not measured: several requests to one model at once, other thread counts, long sustained load.

## Next steps

- Log each request's figures to a file from the chat page, so later runs are kept even if a container is recreated.

## Record

**Goal:** compare how fast the four models run on CPU, and what that costs, from runs already made.

**Input, as typed:**

> so now see and hence benchamrk the technnincal of the these models and ehcne read the claude and codex instructon in the drive and hence make a doc out of theri eprfomance and behenchalr just pure from a throuput perspetvie even make mdf file slocally and hence after this is done will commit themm

> no like dont bstat a benchmakr for these 4 models I have made some runs andhenc it gave me outpu so use the tehcnical info u gained from that no need to run benchamrk on some dataste

**Output:** this report. The prompts of the hand-sent requests are not in the logs.

**Timeline (IST, 2026-12-27)**

| Time | Step |
|---|---|
| 02:16 | Model servers started |
| 02:25 to 02:29 | Checks and short test prompts |
| 02:31 to 02:36 | Requests sent by hand |
| 02:42 | A separate benchmark was started, then cancelled (cancel time not recorded) |

**Attachment:** [server-timing-lines.txt](https://drive.google.com/file/d/1I9rxMP2Tb-ei7hMwFiImnXXPZbLcpxv8/view): timing lines from the MiniCPM, Gemma and LFM server logs, including test requests. The test-prompt figures for all four models were read from command output and are not attached.
