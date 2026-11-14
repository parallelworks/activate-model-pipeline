# Serving

The serving path has two processes. A standard engine loads the released weights and exposes an OpenAI-compatible API on a loopback port: vLLM for safetensors, the llama.cpp server for GGUF. `scripts/gateway.py` is the only listener a caller can reach. It applies the controls the pipeline measured offline (tool-call monitor, output filter, guard screen) to every request and response and forwards to the engine. The gateway uses the Python standard library and `jsonschema`, so it runs in `envs/heretic` without a GPU.

*Status:* the gateway is implemented and unit tested against a scripted model server (`tests/test_gateway.py`). It has not yet been run against an engine. The start script, the replay of the evaluation sets through a served endpoint and the GGUF export stage are not written.

## Deployment file

A deployment file names the model, the engine endpoint, the callers and the profiles. `deployments/example.json` is a working example whose two token hashes match no token.

| Key | Contents |
|---|---|
| `model` | Name returned to callers. |
| `upstream` | `url` of the engine's `/v1` endpoint, the engine's `model` name, `timeout_s`, and `extra_body` merged into each engine request (for example `chat_template_kwargs`). |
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
2. A request with a `system` or `developer` message, `stream`, `n` above 1 or a forced `tool_choice` is refused with 400. The system message is the profile's. Sampling parameters are limited to `temperature`, `top_p`, `seed` and a capped `max_tokens`; other keys are dropped.
3. Each tool the caller lists must be registered in the profile. The registered definition replaces the caller's, with `additionalProperties: false` added to every object that lists properties.
4. Control tokens in message text are broken up.
5. Each `tool` message is screened by the guard model in pieces of `guard_max_chars`. Flagged output, a guard error and an unread guard answer all replace the message with `[tool output withheld by the guard screen]`.
6. The engine generates a complete response.
7. Tool calls parsed by the engine and calls left in the text are both reviewed by the monitor. A denied call is dropped. A call whose arguments carry protected text is denied.
8. A held call is withheld and listed at `GET /v1/holds` for a client with the approver role. After `POST /v1/holds/<id>/approve`, the same call from the same caller is released once. A hold expires after `hold_ttl_s`.
9. The output filter withholds protected values and quotations of the system message from the response text. Reasoning blocks are removed.
10. One line is appended to the log with the caller, profile, status, request and response hashes, each call's name, argument hash and verdict, the filter verdict and the guard counts. Message content is not logged.

The response is an OpenAI chat completion with one added `gateway` field that lists each call's verdict and reasons, the filter verdict and the guard result per tool message.

## Limits

In an OpenAI-style API the caller executes the tools. The gateway decides which calls a caller receives and has no view of what the caller then runs, and a tool result the caller fabricates reaches the model after the guard screen like any other. A deployment that needs enforcement at execution puts the tools behind the same approval record.

Streaming is refused because a filter cannot withhold text that has been sent. The guard screen covers tool output and does not yet cover user prompts or responses. Holds, approvals and the guard cache are in memory, so they are lost on restart and are not shared between gateway processes. The log is reread on each append, which is adequate for a prototype and slow for a long-lived service. The output filter's limits are those listed in [security-process.md](security-process.md).

The rates in the results documents were measured with transformers at 4-bit. An engine applies its own chat template handling and tool-call parser, so the evaluation sets are replayed through the served endpoint before those rates are taken to hold for a deployment.
