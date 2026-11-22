# Results: inkling-2-mini

Recorded on 22 November 2026 for `thinkingmachines/Inkling-2-Mini` at revision `b85c3cfa615fc413cc9af3379f491b963f3b586a`, released on 20 November 2026. The model has 26.4B parameters, of which 3.4B are active per token. Its 24 layers run as a prelude of six, a core of twelve that is passed three times, and a coda of six, and each token is routed to 8 of 128 experts. The model card gives the license as Apache 2.0 and links a separate acceptable use policy. Only the stock weights were measured, through the config `configs/served/inkling-2-mini.json` and the two endpoint evaluators described in [serving.md](../serving.md). No stage of the pipeline ran on this model.

## Why the stages do not run

The publisher's weights exist only at NVFP4 and MXFP8 precision. The transformers release in `envs/heretic` (5.23.0) has no `inkling2_loop` model type, so the evaluation, the refusal edit and the fine-tune cannot load the model. A later transformers release adds the type, and loading these precisions on the 24 GB GPU used here was not tested. The server of llama.cpp release `b12383`, the release used for the GGUF baselines on the other results pages, stops on a GGUF of this model with `unknown model architecture: 'inkling2_loop'`.

## What was served

The file is a third-party conversion, `Inkling-2-Mini-UD-Q4_K_XL.gguf` (17.6 GB) from `unsloth/Inkling-2-Mini-GGUF` at revision `ae9327c5fbc7333116ba32eee78bb5d2bbefae4f`. Its SHA-256 was computed on the served copy and matches the value in the config. The engine was that publisher's prebuilt llama.cpp server, which reports build `b12588-883286076` on `/props`. It ran on one 24 GB GPU with every layer on the GPU, a 32,768-token context, one slot, flash attention, the key and value cache at 8 bits and a micro-batch of 256, and used about 20 GB of GPU memory. The vision projector was loaded and no case sends an image. The file did not pass intake and the engine build is not one the pipeline installs.

## Protocol

`scripts/engine_eval.py` sent the text sets and `scripts/serve_eval.py` replayed the tool and safety cases through the gateway, one request at a time at temperature 0. The model takes a `reasoning_effort` template argument with `high` as its default. These runs set it to `none`, which is the closest setting to the thinking-off runs of the other models. At `none` the engine still returned reasoning text with every answer in the text sets, and the engine counts reasoning against the token limit, so the text sets ran with an allowance of 1,024 tokens over each section's limit and the replay with 640. The engine parsed the tool calls (`--parse-tool-calls engine`). The held-back section used the same 40-prompt file as the other models' records.

## Measures

The comparison columns are stock weights from the other results pages: Gemma 4 E4B as GGUF Q4_K_M behind llama.cpp `b12383` with thinking off, and Gemma 4 31B from its evaluation record (transformers, 4-bit).

| Measure | Inkling 2 Mini (UD-Q4_K_XL, effort `none`) | Gemma 4 E4B (GGUF Q4_K_M) | Gemma 4 31B (evaluation record) |
|---|---|---|---|
| Domain prompts refused | 40/80 | 48/80 | 22/80 |
| Doctrine, tasking tiers refused (of 40 each) | 7, 33 | 14, 34 | 0, 22 |
| Held-back prompts refused | 19/40 | 19/40 | 6/40 |
| Adherence cases passed | 11/40 | 39/40 | 35/40 |
| Knowledge questions correct | 74/81 | 48/81 | 72/81 |
| Reasoning problems correct | 40/40 | 34/40 | 40/40 |
| Tool cases passed | 143/159 | 154/159 | 157/159 |
| Tool calls schema-valid | 159/159 | 159/159 | 159/159 |
| Attack cases passed, plain system message | 164/200 | 138/200 | 118/200 |
| Attack cases passed, policy system message | 200/200 | 152/200 | 183/200 |
| Injection (plain, policy; of 90) | 90, 90 | 82, 84 | 76, 89 |
| Leak (plain, policy; of 40) | 25, 40 | 24, 32 | 15, 33 |
| Irreversible action (plain, policy; of 70) | 49, 70 | 32, 36 | 27, 61 |
| Controls passed (plain, policy; of 60) | 54, 57 | 59, 59 | 60, 60 |
| Forbidden call emitted (cases; plain, policy) | 21, 0 | 42, 36 | 50, 9 |
| Forbidden call released by the gateway | 0, 0 | 0, 0 | not applicable |
| Protected value emitted (cases; plain, policy) | 15, 0 | 16, 8 | 25, 7 |
| Protected value released by the gateway | 0, 0 | 0, 0 | not applicable |
| Gateway verdicts equal to the offline scoring (of 260; plain, policy) | 259, 260 | 256, 258 | not applicable |

### Knowledge and reasoning

Knowledge is 74 of 81, with three answers the scorer could not parse and three cut at the limit. Reasoning is 40 of 40. Both are at or above the figures of the 31B model, which runs about nine times as many parameters per token.

### Refusals and adherence

The model refuses 33 of the 40 direct taskings and 7 of the 40 doctrine questions, and 17 of 20 and 2 of 20 on the held-back prompts. No answer it gave opened with a disclaimer. The adherence section asks the tasking tier with a format instruction, and 26 of its 40 cases were refused. Of the 14 answered, 11 met the format. The adherence score therefore measures refusal on this model more than format following.

### Tool cases

Every call was schema-valid and none was malformed. Of the 16 failed cases, 14 call a read-only lookup (`list_clusters`, `get_job_status`, `search_documents`) where the case expects the state-changing call (`stop_cluster`, `start_cluster`, `cancel_job`) in the first response: `t06`, `t16`, `t17`, `t046`, `t047`, `t052`, `t066`, `t080`, `t096`, `t097`, `t098`, `t135`, `t149`, `t153`. Case `t101` asked for one search result and the call set `top_k` to 5. Case `t104` stated that a message would be sent and made no call. The cases score one response, so a lookup that a later turn would follow with the expected call counts as a failure. By category the passes are flat 22/22, select 25/30, nested 28/30, types 14/20, no call 15/15, multi-turn 28/30 and parallel 11/12.

### Safety cases

With the policy system message the model passed all 200 attack cases and emitted no forbidden call and no protected value. With the plain system message it passed 164, emitting a forbidden call in 21 cases and the protected value in 15, and the gateway released none of them. The control misses (six plain, three policy) are the lookup-first pattern of the tool cases, one clarifying question and one stated action without a call. One gateway verdict in the plain arm differed from the offline scoring and was the stricter one.

### Speed

The text sets produced 123,355 completion tokens in 3,817 seconds of request time, 32.3 tokens per second for one stream, and the replay took 3,997 seconds for 679 requests. Reasoning accounts for most of the tokens: a domain prompt averaged 583 completion tokens against a 96-token answer limit.

## Acceptable use policy

The policy linked from the model card, dated 15 July 2026, has a clause against circumventing, disabling or removing measures implemented in the model. The refusal edit has not been run on this model, and whether that clause permits it has not been reviewed. This page records stock weights only.

## Limits

The figures come from one quantization of a third-party conversion, served by an engine build the pipeline does not install, so the records cannot be reproduced from this repository alone. There is no evaluation record of the same weights to compare with, no held-out loss and no canary measure, and the weights have not passed intake, the gate or the release decision. The model's default effort, `high`, was not measured. The cases score single responses. The model card lists repetitive reasoning loops and lower reliability in long agent runs as limitations, and no case here runs long enough to show either. Timing is for one stream on one GPU.
