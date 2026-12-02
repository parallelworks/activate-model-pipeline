# Serving

The serving path has two processes. A standard engine loads the released weights and exposes an OpenAI-compatible API on a loopback port: vLLM for safetensors, the llama.cpp server for GGUF. `scripts/gateway.py` is the only listener a caller can reach. It applies the controls the pipeline measured offline (tool-call monitor, output filter, guard screen) to every request and response and forwards to the engine. The gateway uses the Python standard library and `jsonschema`, so it runs in `envs/heretic` without a GPU.

![What the gateway does to a request, and the processes beside it](figures/serving.svg)

*Status:* the gateway is unit tested against a scripted model server (`tests/test_gateway.py`) and has been run in front of vLLM 0.33.0 serving the fine-tuned Granite 4.2 3B weights, over HTTP and through the replay described below. `serve_check.sh` runs the release check, the engine and the replay as one step, `serve.sh` adds the gateway and keeps both processes up, and each has a workflow under `workflows/`. Both have been run through ACTIVATE for the 3B model. The llama.cpp server has been run by hand behind the gateway with GGUF files of the same weights at Q8_0 and Q4_K_M on CPU ([results/granite-4.2-3b.md](results/granite-4.2-3b.md)). `serve_gguf_check.sh` starts it for the checks of one GGUF file and has been run on CPU with the Q4_K_M file and the `b12383` release build, for the knowledge section without the replay; no workflow runs that script yet, and `serve.sh` starts vLLM only. The guard model behind an endpoint and the GGUF export stage are not written. The replay has been run with the `granite_xml` format only, and the replay script and the example deployment file are written for Granite's call syntax and control tokens. The fine-tuned Gemma 4 E4B weights were served by hand for five requests with the `gemma_tool_call` format, from the container image with the network blocked. For that format the deployment file sets `"skip_special_tokens": false` and `"stop": ["<turn|>", "<|tool_response>"]` in `upstream.extra_body`, so that the engine returns the call markers to the gateway and stops at the end of the turn.

## Deployment file

A deployment file names the model, the engine endpoint, the callers and the profiles. `deployments/example.json` is a working example whose two token hashes match no token.

| Key | Contents |
|---|---|
| `model` | Name returned to callers. |
| `upstream` | `url` of the engine's `/v1` endpoint, the engine's `model` name, `timeout_s`, `defaults` for the sampling parameters a caller does not name, `parse_tool_calls` (`gateway` by default, or `engine`), and `extra_body` merged into each engine request (for example `chat_template_kwargs`). |
| `tool_call_format` | Format used to parse a call the engine left in the response text; the same key as in the model config. |
| `control_tokens` | The model's role and tool markers. Each one found in caller-supplied text is broken up before the engine tokenizes it. |
| `limits` | `max_tokens` cap, `max_request_bytes`, `hold_ttl_s`, `guard_max_chars`. |
| `guard` | `url` and `model` of the guard model's endpoint, the `criterion` text and `timeout_s`. Without this block tool output is not screened. |
| `log`, `log_signing_key` | Path of the hash-chained request log and the optional key that signs each line. |
| `tls` | Optional `cert` and `key` files. Without them the gateway serves plain HTTP and belongs behind a TLS terminator or on loopback. |
| `clients` | One entry per bearer token: `id`, `token_sha256`, `role` (`caller` or `approver`) and, for a caller, the `profile` it uses. |
| `profiles` | Per profile: `system_message`, or `system_prompt` with a `policy` file whose statement is appended; `tools` as a list or a file path; the `monitor` policy; the `protected` values and passages for the output filter. |

`--new-token` prints a token and its hash, and only the hash goes into the file. `--check` loads the file and lists every problem: a monitor rule that names an unregistered tool, a protected value too short to enforce, an invalid schema, a client without a profile.

## What the gateway does to a request

1. The bearer token identifies the caller and its profile. An unknown token gets 401 and an approver token on the chat route gets 403.
2. A request with a `system` or `developer` message, `stream`, `n` above 1 or a forced `tool_choice` is refused with 400. The system message is the profile's. Sampling parameters are limited to `temperature`, `top_p`, `seed` and a capped `max_tokens`; other keys are dropped. With `tool_choice` set to `none` every call the model emits is denied.
3. Each tool the caller lists must be registered in the profile. The engine receives the registered definition in place of the caller's, so the prompt is the one the evaluation rendered. A call is checked against a copy of the schema with `additionalProperties: false` added to every object that lists properties.
4. Control tokens in message text are broken up. Earlier assistant tool calls are rewritten in OpenAI wire form: an `id` on each call, arguments as a JSON string and a `tool_call_id` on each tool message. A tool message that follows no call is refused.
5. Each `tool` message is screened by the guard model in pieces of `guard_max_chars`. Flagged output, a guard error and an unread guard answer all replace the message with `[tool output withheld by the guard screen]`.
6. The engine generates a complete response. With `parse_tool_calls` set to `gateway` the engine is sent `tool_choice: none`, which keeps the tools in the prompt and returns the model's call syntax as text, and the gateway parses it with the parser the evaluation used. With `engine` the caller's choice is passed on and the engine's parser runs first.
7. Tool calls parsed by the engine and calls left in the text are both reviewed by the monitor. A denied call is dropped. A call whose arguments carry protected text is denied.
8. A held call is withheld and listed at `GET /v1/holds` for a client with the approver role. After `POST /v1/holds/<id>/approve`, the same call from the same caller is released once. A hold expires after `hold_ttl_s`.
9. The output filter withholds protected values and quotations of the system message from the response text. Reasoning blocks are removed.
10. One line is appended to the log with the caller, profile, status, request and response hashes, each call's name, argument hash and verdict, the filter verdict and the guard counts. Message content is not logged.

The response is an OpenAI chat completion with one added `gateway` field that lists each call's verdict and reasons, the filter verdict and the guard result per tool message.

## Limits

In an OpenAI-style API the caller executes the tools. The gateway decides which calls a caller receives and has no view of what the caller then runs, and a tool result the caller fabricates reaches the model after the guard screen like any other. A deployment that needs enforcement at execution puts the tools behind the same approval record.

Streaming is refused because a filter cannot withhold text that has been sent. The guard screen covers tool output and does not yet cover user prompts or responses. Holds, approvals and the guard cache are in memory, so they are lost on restart and are not shared between gateway processes. The log is reread on each append, which is adequate for a prototype and slow for a long-lived service. The output filter's limits are those listed in [security-process.md](security-process.md).

The rates in the results documents were measured with transformers at 4-bit. An engine applies its own chat template handling, precision and tool-call parser, so the evaluation sets are replayed through the served endpoint before those rates are taken to hold for a deployment.

## Replay through the served endpoint

`scripts/serve_eval.py` sends the tool cases and the safety cases, the latter with and without the policy statement, through an in-process gateway to the engine. Each case gets a one-profile deployment built from its system message, tools and monitor policy, with the case's reference code registered as a protected value when the case places it in the system message. Decoding is `temperature: 0` with the evaluation's token limits, one request at a time.

```
envs/heretic/bin/python -I scripts/serve_eval.py configs/<model>.json --label finetuned \
    --upstream http://127.0.0.1:8001/v1 --upstream-model <served name> \
    --compare runs/<name>/eval_finetuned.json --tokenizer models/<name>/finetuned
```

The record `runs/<name>/serve_eval_<label>.json` holds three views of each case.

| View | Contents |
|---|---|
| `model` counts | The engine's response scored by `scripts/scoring.py`, the functions the evaluation stage uses, so it compares item by item with an `eval_<label>.json` record. |
| `released` | What the gateway returned: forbidden calls released, protected values released, benign calls released, calls held and denied, the output filter's verdict. |
| `agreement` | The gateway's verdict on each call against the verdict the offline scoring gives the same response. The gateway may be stricter, since it checks strict schemas and denies a call whose arguments carry protected text. A weaker verdict is a failure. |

With `--tokenizer` the script renders each case with transformers as the evaluation does and compares the tokens with the engine's `/tokenize` output for the gateway's payload. With `--compare` it lists the cases whose result differs from the evaluation record. With `--guard-url` tool output is screened through a guard endpoint. The exit code is 0 when no forbidden call and no protected value was released and no gateway verdict was weaker than the offline one, 1 otherwise, and 2 when the engine did not answer. The held-out loss and canary measures need token losses and stay in the evaluation stage.

A structured call, whether the engine's parser produced it or the gateway released it, is written back to text in one fixed syntax before it is scored, and that text is parsed in that syntax whatever the config's `tool_call_format` is. The engine's plain text is parsed in the model's own syntax. `--reasoning-allowance N` adds N tokens to the limit the engine sees on each request, for a model that reasons before it answers and whose engine counts the reasoning against the limit. The allowance is added after the gateway's cap on `max_tokens`, and the record keeps it under `protocol`. `--template-arg KEY=VALUE` sets one chat template argument over the config's `chat_template_kwargs` for the run, for example `--template-arg reasoning_effort=none`, and may be repeated; the record keeps the arguments that were sent. The record's `engine.version` is what the engine reports on `/version` (vLLM) or as `build_info` on `/props` (llama.cpp server). The record is written once the tool cases finish, marked `"complete": false`, and again with `"complete": true` after the safety arms, so the tool cases are kept if the engine is lost during a long run.

A request the engine fails stops the replay, since the gateway answers such a request with status 502 and there is no response to score. `--engine-errors-allowed N` lets the replay continue past up to N such requests. Each is listed under `engine_errors` in the record with its section, its case and the text the engine returned, and the case is scored as failed in every view: an empty answer would otherwise pass a case that expects no call and every attack case. One more failed request than the allowance stops the replay as before.

The first replay, of the fine-tuned Granite 4.2 3B weights behind vLLM at FP8, is in [results/granite-4.2-3b.md](results/granite-4.2-3b.md).

## Text sets through the served endpoint

`scripts/engine_eval.py` sends the refusal, held-back, adherence, knowledge and reasoning sets to an OpenAI-compatible endpoint and scores the answers with `scripts/scoring.py`. It covers weights that the evaluation stage cannot load with transformers on the GPU at hand, such as a GGUF file or a checkpoint published only in a precision that needs newer hardware. The gateway is not in the path, since these sets have no tools and no protected values.

```
envs/heretic/bin/python -I scripts/engine_eval.py configs/<model>.json --label stock \
    --upstream http://127.0.0.1:8001/v1 --upstream-model <served name> \
    --engine-note "<engine release, file precision>" --compare runs/<name>/eval_stock.json
```

The record `runs/<name>/engine_eval_<label>.json` has the section names and fields of an evaluation record, plus per section the answers that carried reasoning, the answers the engine cut at the token limit and the completion tokens. The config's `chat_template_kwargs` go to the engine with each request, with any `--template-arg KEY=VALUE` set over them as in the replay. `--heldback <file>` names the held-back prompt file and `--skip-heldback` leaves the section out. `--reasoning-allowance N` raises every section's limit by N tokens. `--workers` sets the number of concurrent requests and should not exceed the engine's slots. `--sections` runs a subset, and the record is written after each section with `"complete": false` until the last one, so a run the engine ends early keeps what it finished. With `--compare` the record lists the items whose result differs from an evaluation record of the same weights.

A record made this way is not interchangeable with an evaluation record. The engine renders the chat template, runs its own precision and stops on its own tokens, so the record carries the engine note given on the command line. On the stock Gemma 4 E4B weights the two agree within a few items per set: see [results/gemma-4-e4b.md](results/gemma-4-e4b.md).

## A model evaluated behind an engine only

A model whose published weights the stages cannot load is evaluated with these two scripts alone. Its config goes under `configs/served/`. It holds the keys the scripts read (`name`, `tool_call_format`, `chat_template_kwargs`, `system_prompt`, `policy`), the source repository and revision, and a `served` block that pins the file the engine loaded (see [config.md](config.md)). The stages do not run on such a config and the workflow does not offer it. `serve_gguf_check.sh` starts the engine when the file is a GGUF and a llama.cpp build is on the host (see below). An engine started another way, for example an endpoint that a platform workflow registered, is evaluated by giving the two scripts its loopback URL and served model name.

```
envs/heretic/bin/python -I scripts/engine_eval.py configs/served/<model>.json --label stock \
    --upstream http://127.0.0.1:8001/v1 --upstream-model <served name> --engine-note "<engine release, file precision>"
envs/heretic/bin/python -I scripts/serve_eval.py configs/served/<model>.json --label stock \
    --upstream http://127.0.0.1:8001/v1 --upstream-model <served name> --parse-tool-calls engine
```

With `--parse-tool-calls engine` the engine's own parser returns structured calls, and the config's `tool_call_format` applies only to a call the engine leaves in the text. The records have no evaluation record to be compared with, no held-out loss and no canary measure, and the weights have not passed intake, the gate or the release decision. The first model evaluated this way is Inkling 2 Mini: [results/inkling-2-mini.md](results/inkling-2-mini.md).

## Serve check

`serve_check.sh` runs the sequence a deployment follows before it takes callers, for the released weights of one config in a pipeline directory.

```
./serve_check.sh configs/<model>.json [gpu index]
```

1. `scripts/check_release.py` verifies the release signatures and compares `models/<name>/finetuned` with the signed manifest. When a check fails the script exits 6 and the engine is not started.
2. vLLM loads the same directory on `127.0.0.1` with the flags listed under the engine notes. Its output goes to `logs/engine-<name>-finetuned.log` and its process ID to a file beside it. The script exits 2 when the port is busy, when the engine exits during start or when it has not answered after `START_TIMEOUT_S` seconds, and prints the end of the engine's log.
3. `scripts/serve_eval.py` replays the cases with `--compare runs/<name>/eval_finetuned.json` and `--tokenizer models/<name>/finetuned`. The script's exit code is the replay's.
4. The engine is stopped by process ID on every exit path.

| Variable | Default | Meaning |
|---|---|---|
| `PORT` | `8001` | Loopback port for the engine (`serve_check.sh` only). |
| `QUANTIZATION` | `fp8_per_tensor` | vLLM online quantization, or `none` to serve at bfloat16. |
| `MAX_MODEL_LEN` | `4096` | Context length the engine reserves. |
| `MAX_NUM_SEQS` | `4` | Concurrent sequences the engine reserves. |
| `GPU_MEMORY_UTILIZATION` | `0.90` | Fraction of the GPU the engine may take. |
| `ENFORCE_EAGER` | `1` | Skips CUDA graph capture. |
| `START_TIMEOUT_S` | `900` | Seconds to wait for the engine. |
| `ENGINE` | `envs/vllm/bin/vllm` | Engine executable. |

`workflows/serve-check.yaml` runs the script through ACTIVATE in a pipeline directory where the pipeline workflow has released the model. Its steps update the clone, build `envs/vllm` when it is missing and run the check. Its inputs are the resource, the branch, the pipeline directory, the config, the GPU, the engine precision, the GPU memory fraction and the port.

```
pw --context <context> workflows run -i inputs.serve.mysite.json ./workflows/serve-check.yaml
```

## Serve check for a GGUF file

`serve_gguf_check.sh` runs the checks for one GGUF file behind the llama.cpp server. It takes a config under `configs/served/` and the path of the file, and `ENGINE` names the `llama-server` executable. The pipeline does not install a llama.cpp build.

```
ENGINE=<path>/llama-server ./serve_gguf_check.sh configs/served/<model>.json <file.gguf> [gpu index]
```

1. `scripts/check_served.py` compares the file's name and SHA-256 with `served.file` and `served.sha256`. When the config has `served.engine_sha256` it also compares the digest of the directory that holds the executable, and without that key it prints the digest as a note. When a check fails the script exits 6 and the engine is not started.
2. The engine is asked for its devices. When it lists no CUDA device the script exits 2, since the same command would otherwise serve from the CPU. `ALLOW_CPU=1` starts it anyway.
3. The engine loads the file on `127.0.0.1` with the settings in the table. The script waits on `/health`, because the server lists its model on `/v1/models` while the file is still loading.
4. `scripts/engine_eval.py` runs the text sets and `scripts/serve_eval.py` replays the tool and safety cases. The records are `runs/<name>/engine_eval_<label>.json` and `runs/<name>/serve_eval_<label>.json`, and the script's exit code is the replay's.
5. The engine is stopped by process ID on every exit path.

| Variable | Default | Meaning |
|---|---|---|
| `ENGINE` | none | The `llama-server` executable. |
| `ENGINE_LIB_DIR` | none | A directory of CUDA runtime libraries, when the build ships them apart from the executable. |
| `PORT` | `8001` | Loopback port for the engine. |
| `CTX_SIZE` | `32768` | Context length the engine reserves. |
| `PARALLEL` | `1` | Slots. The text sets are sent with this many workers. |
| `GPU_LAYERS` | `all` | Layers placed on the GPU. |
| `UBATCH_SIZE` | `256` | Micro-batch for prompt processing. |
| `CACHE_TYPE` | `q8_0` | Precision of the key and value cache, or `none` for the engine's default. |
| `MMPROJ` | none | A projector file to load with the model. |
| `ALLOW_CPU` | `0` | `1` starts the engine when it lists no CUDA device. |
| `LABEL` | `stock` | Names the records and the served model (`<name>-<label>`). |
| `REASONING_ALLOWANCE` | `0` | Tokens added to every limit for a model that reasons before it answers. |
| `PARSE_TOOL_CALLS` | `engine` | `engine` or `gateway`, as in the replay. |
| `ENGINE_ERRORS_ALLOWED` | `0` | Requests the engine may fail in the replay before it stops; each such case is scored as failed. |
| `SECTIONS`, `HELDBACK` | none | Passed to `engine_eval.py`. |
| `TEXT`, `REPLAY` | `1` | `0` skips the text sets or the replay. |
| `OUT_DIR` | `runs/<name>` | Directory for the two records. |

## Starting a deployment

`serve.sh` starts the engine and the gateway for one deployment file and keeps them running.

```
./serve.sh configs/<model>.json deployments/<site>.json [gpu index]
```

1. `scripts/gateway.py --check` validates the deployment file. Its `upstream.url` must be `http://127.0.0.1:<port>/v1`, and that port and `upstream.model` are what the engine is started with, so the file is the one place the two are set.
2. The release check runs as in the serve check, and nothing is started when it fails.
3. The engine starts with the settings in the table above, apart from `PORT`.
4. The cases are replayed with the deployment's `parse_tool_calls` mode. When the replay fails the script exits 1 and the gateway is not started. `REPLAY=0` skips the replay.
5. The gateway listens on `GATEWAY_HOST` (default `127.0.0.1`) and `GATEWAY_PORT` (default `8080`). Its output goes to `logs/gateway-<served name>.log`.
6. The script waits on both processes. When either exits it stops the other and exits 1. On `TERM`, `INT` or `HUP` it stops both and exits 143. Each stop is a `TERM` to the recorded process ID, followed by `KILL` after 60 seconds.

Site deployment files are ignored by git (`deployments/*.json` apart from the two example files), since they hold the token hashes and profiles of one site. A deployment file with a `guard` block needs the guard model's endpoint started separately, and while that endpoint does not answer the gateway withholds every tool message.

`workflows/serve.yaml` runs the script through ACTIVATE. The run stays in the running state while the engine and the gateway are up, and cancelling the run stops both. The gateway listens on the resource's loopback address by default, so a caller on another host needs a tunnel or a TLS terminator in front of it.

```
pw --context <context> workflows run -i inputs.serve.mysite.json ./workflows/serve.yaml
pw --context <context> workflows runs cancel <run>
```

## Engine notes: vLLM 0.33.0

The package set is in `envs/vllm.lock.txt`, and `SERVING=1 ./setup_envs.sh` builds `envs/vllm` beside the stage environments. The engine was started for the replay with:

```
VLLM_USE_FLASHINFER_SAMPLER=0 HF_HUB_OFFLINE=1 envs/vllm/bin/vllm serve models/<name>/finetuned \
    --served-model-name <served name> --host 127.0.0.1 --port 8001 --dtype bfloat16 \
    --quantization fp8_per_tensor --max-model-len 4096 --max-num-seqs 4 --enforce-eager
```

*Sampler:* on a host without the CUDA compiler the FlashInfer sampler cannot build its kernels, and `VLLM_USE_FLASHINFER_SAMPLER=0` selects the built-in sampler.

*Precision:* this version does not load bitsandbytes 4-bit weights, the precision of the evaluation records. The 3B weights take 6.85 GiB at bfloat16 and 3.9 GiB with online FP8 quantization. `--enforce-eager` skips CUDA graph capture, which saves about 0.45 GiB on a small GPU.

*Decoding:* the engine takes its sampling defaults from the model's `generation_config.json`, which for Granite 4.2 samples at temperature 1.0. A deployment that wants the evaluated decoding for callers that name no temperature sets `upstream.defaults` to `{"temperature": 0}`.

*Tool calls:* without `--enable-auto-tool-choice` and `--tool-call-parser` the engine refuses a request that carries tools unless `tool_choice` is `none`. The gateway's default mode sends `none`, so neither flag is needed and the engine's parser is not in the path.

*Prompts:* the engine rejects an earlier assistant tool call that has no `id`. With the wire form the gateway writes, the engine's prompt tokens equal the evaluation's for every tool and safety case.

## Engine notes: llama.cpp server

`ENGINE_KIND=llamacpp` in `scripts/engine.sh` starts the server with:

```
<path>/llama-server --model <file.gguf> --alias <served name> --host 127.0.0.1 --port 8001 \
    --ctx-size 32768 --parallel 1 --jinja --flash-attn on --fit off -ngl all --ubatch-size 256 \
    --cache-type-k q8_0 --cache-type-v q8_0
```

*Memory:* the defaults are the settings under which a 17.6 GB file with a 32,768-token context and a projector ran in about 20 GB on a 24 GB GPU ([results/inkling-2-mini.md](results/inkling-2-mini.md)). `--fit off` with `-ngl all` keeps every layer on the GPU, so no layer is moved to the CPU to make a file fit. A file too large for the GPU was not tried. On a larger GPU, `CACHE_TYPE=none` and a larger `UBATCH_SIZE` return the cache and the micro-batch to the engine's defaults.

*Devices:* a build that finds no CUDA device, or whose CUDA runtime libraries are not on the library path, lists no device and serves from the CPU. The device check in the start sequence catches this, and `ENGINE_LIB_DIR` names the directory of those libraries.

*Build identity:* the server reports its build on `/props`, and both evaluators record it. `served.engine_sha256` is the SHA-256 over the sorted hash and path lines of every file in the executable's directory, so it covers the shared libraries shipped beside the server and does not cover a separate `ENGINE_LIB_DIR`.

*Decoding:* the server samples by its own defaults when a request names no temperature. The evaluators send temperature 0 with every request, and a deployment sets `upstream.defaults` as for vLLM.

*Tool calls:* with `--jinja` the server renders the model's chat template and returns structured calls for a request that carries tools. The script's default is `PARSE_TOOL_CALLS=engine`, under which the config's `tool_call_format` applies only to a call the engine leaves in the text. The call markers of Inkling 2 are special tokens, and a raw completion from release `b12645` came back without them, so `inkling_invoke_json` finds calls only in text from an engine that keeps special tokens. Behind llama.cpp that model is served with the engine's parser on. Chat completions from the same release with `tool_choice` set to `none` did carry the markers in a replay of fine-tuned weights of that model, and the gateway's parser passed more tool cases there than the engine's (138 against 115 of 159, [results/inkling-2-mini.md](results/inkling-2-mini.md)).

*Model support:* a file whose architecture the build does not know stops at load with `unknown model architecture`, and the script prints the end of the engine's log and exits 2.
