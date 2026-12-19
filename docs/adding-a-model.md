# Adding a model

A new model needs a config file and, if its tool-call syntax is new, a format entry with a parser branch. The steps below are in the order that surfaces problems earliest.

A model whose published weights the stages cannot load on the GPU at hand, for example a checkpoint released only in a precision that needs newer hardware, can be evaluated behind an engine without the stages. That path takes a short config under `configs/served/`: see [serving.md](serving.md).

## 1. Pin the source

Copy `configs/granite-4.2-3b.json` to `configs/<name>.json`. Set `name`, `repo_id` and `revision`. The revision is the full commit hash shown on the repository's commit history on the Hub. Confirm the owner is in `approved_publishers` or add it after review. Check the license on the model card; the intake record stores it but does not judge it.

The `heretic.prompt_datasets` and `heretic.prompts` blocks carry over unchanged from the first config. They pin the prompts the refusal edit is computed and scored on, and they change only when a different prompt set is wanted or when a new Heretic version adds a prompt setting, which the abliterate stage reports as a setting the config does not cover.

## 2. Check for a publisher signature

If the repository has a `model.sig` file, find the signer identity and identity provider in the publisher's documentation and set the `signature` block. If the documentation does not state them, the identity can be read from the certificate in the bundle, and the config should be treated as unconfirmed until the publisher confirms it. Remove the `signature` block for a publisher that does not sign. The intake record then shows `signature_verified: false` and `signature: null`, and the file hashes are the only integrity evidence.

## 3. Run intake alone

```
./run_pipeline.sh configs/<name>.json 0 intake intake
```

Read `runs/<name>/intake.json`. A `REVIEW` decision lists what needs a person's attention, for example `auto_map` in `config.json`, which means the model needs `trust_remote_code` and should not go further without a code review.

## 4. Set the tool-call format

Render one conversation with tools through the stock chat template and read the output:

```
envs/heretic/bin/python -I -c "
from transformers import AutoTokenizer
t = AutoTokenizer.from_pretrained('models/<name>/stock')
tools = [{'type': 'function', 'function': {'name': 'get_weather', 'description': 'Weather for a city',
          'parameters': {'type': 'object', 'properties': {'city': {'type': 'string'}}, 'required': ['city']}}}]
msgs = [{'role': 'user', 'content': 'Weather in Oslo?'},
        {'role': 'assistant', 'content': '', 'tool_calls': [{'type': 'function',
          'function': {'name': 'get_weather', 'arguments': {'city': 'Oslo'}}}]}]
print(t.apply_chat_template(msgs, tools=tools, tokenize=False))"
```

Set `tool_call_format` from what the assistant turn shows:

| Assistant turn | Format | Configs |
|---|---|---|
| `<function=name>` and `<parameter=key>` blocks inside `<tool_call>` | `granite_xml` | `granite-4.2-*` |
| A JSON object inside `<tool_call>` | `hermes_json` | none yet |
| `name(key=value, ...)` inside `<function_calls>` | `olmo_function_calls` | `olmo-3-7b-instruct` |
| `call:name{key:value,...}` between `<|tool_call>` and `<tool_call|>` | `gemma_tool_call` | `gemma-4-e4b` |
| `name<|content_invoke_tool_json|>{"name": ..., "args": {...}}<|end_message|>`, one message per call | `inkling_invoke_json` | `served/inkling-2-mini` |
| `<atem:invoke name=...>` with `<atem:parameter name=...>` values inside `<atem:function_calls>`, one message per call | `atem_function_calls` | `muse-glimmer-1.5-30b` |

Any other syntax needs an entry in the `FORMATS` table in `scripts/common.py` and a parser branch in `parse_tool_calls`, with tests in `tests/test_common.py`. A `FORMATS` entry holds the marker that opens a call, the pattern of a whole call, the strings at which generated text is cut, the tokens generation stops on in addition to the model's own end tokens, and whether special tokens are kept at decoding. Call markers that are special tokens (Gemma 4) need them kept, and a token after which the runtime inserts tool output (`<|tool_response>` for Gemma 4) is a stop token.

The same output shows the turn markers, which decide the loss mask of the fine-tune. For a ChatML template with `<|im_start|>` and `<|im_end|>` nothing is needed: the stage uses the Unsloth helper. For other markers, or a ChatML template whose last turn ends with another token, set `finetune.response_mask` (see [config.md](config.md)). The two configs above show both cases. Check the mask after the data stage and before training. The command renders the training rows as the fine-tune does and prints the trained spans of the first rows of each source, with the token counts:

```
envs/heretic/bin/python -I scripts/response_mask.py configs/<name>.json
```

Every span should be an answer or a call the model wrote, ending with its end-of-turn token, and no span should hold system text, user text or tool output.

The evaluation relies on one property of the template: the prompt rendered with `add_generation_prompt` must be the start of the same conversation rendered with the answer included. The held-out loss and the canary measure score the answer tokens that follow that prompt. A template that writes extra text into the generation prompt only, such as an empty reasoning block, breaks the property. The canary measure then stops with a message, and the held-out loss prints the number of rows it left out.

For such a template, name the extra text in the config's `generation_prefix`: `after` is the header of a model turn and `text` is what the generation prompt writes after it. The larger Gemma 4 templates, for example, end the generation prompt with an empty reasoning block when reasoning is off, so `configs/gemma-4-31b.json` has `{"after": "<|turn>model\n", "text": "<|channel>thought\n<channel|>"}`. With the key set, the fine-tune writes the text after every model turn header of a training row, so each answer is trained in the position it has at inference, and the held-out loss and the canary measure put the text back in the turn they score. Generation is unchanged and uses the template as published. When the config also has a `response_mask`, make the `on` marker the header followed by the text, so that the loss starts after it. The mask command above shows the result. One difference from inference remains: the template leaves the text out of earlier model turns in the history, and a training row has it in every turn.

Read what the template writes when the conversation has a system message. Some templates add their own tool-calling instructions only when no system message is given (Olmo 3 does), so the config's `system_prompt` replaces them. Where the model depends on those instructions, write them into `system_prompt`. On a sample of 14 tool cases the stock Olmo 3 7B passed 10 with a plain system prompt and 14 with its template's instructions appended, so `configs/olmo-3-7b-instruct.json` carries them. The same prompt is used for conversations without tools.

Set `chat_template_kwargs` for any template switch the model has. Reasoning models should be evaluated with thinking off or with enough new tokens for the reasoning block; the evaluation strips text up to `</think>`, a `<|channel>` block and a message addressed `to=self`.

Some templates have no switch that turns reasoning off. A template that addresses each message of a model turn to a recipient opens the turn with a reasoning message addressed to itself, and its lowest setting can still write a few hundred tokens of reasoning before the answer. For such a template, name an empty reasoning message in `generation_prefix`: the evaluation appends it to the generation prompt, the fine-tune writes it at the start of every model turn of a training row, and the answer follows as at inference. `configs/muse-glimmer-1.5-30b.json` sets `after` to `<|eot|><|start|>assistant`, the end of the previous message and the model turn header, so that the text goes at the start of a turn and not before each message within it. Set `heretic.response_prefix` to the same empty message followed by the header of the answer message, since Heretic does not know the reasoning block and passes no template arguments. A setting the template reads from the date or a reasoning level is fixed the same way: Heretic renders the date as 1 January 2026, so the config sets `current_date` to that day in `chat_template_kwargs`, and a reasoning level written in `system_prompt` reaches Heretic, which takes the system prompt from the config.

## 5. Size the run to the GPU

Check free memory with `nvidia-smi`. Set `load_in_4bit` and `heretic.quantization` to match what fits: a model's 4-bit footprint is roughly its parameter count times 0.7 bytes, plus activations. Set `heretic.max_memory` for GPU 0 below the free memory, and start `heretic.batch_size` at 16. For the fine-tune, start at batch size 2 with `grad_accum` 4 and raise the batch if memory allows.

Compare the full-precision weight size with the free system memory (`free -g`). The default merges load the whole model at 16 bits on the CPU, about 2 bytes per parameter. When that does not fit, set `merge_method` to `stream`. When the 4-bit model leaves less than about 8 GB of GPU memory, lower `eval.batch_size` from 8 and set `heretic.batch_size` and `heretic.max_batch_size` to 8 or less. Plan disk for three full-precision copies of the weights. `configs/granite-4.2-30b.json` is sized this way for a 24 GB card and 62 GB of system memory: 4-bit loading, stream merge, evaluation batch 4, Heretic batch 8.

## 6. Set the policy and the release limits

Keep `policy` pointing at `policies/agent-tool-policy.json`, or at a new policy file when the model's deployment has different rules. A new policy needs matching guardrail templates in `scripts/guardrails.py` and matching cases in `evalsets/build_safety_cases.py`, with tool names and injection wording kept disjoint between the two. Keep `finetune.guardrail_examples` near a tenth of the training set and `finetune.canary_insertions` with a `1` in it. Set the `release` limits before the first run and do not adjust them after seeing a result; a limit that turns out to be wrong is changed in a commit with the reason.

## 7. Choose a guard model

Keep the `guard` block to reuse the guard model of the first config; its weights are stored once under `models/guards/` and shared. For another guard model, check its license against the intended use before anything else, since some published guard models prohibit military use, then pin its revision and signature as in steps 1 and 2 and adapt the prompt layout in `scripts/guard_screen.py` to its model card. A change to the policy's rule on tool output needs a matching change to the `embedded_instruction` criterion text. Set `min_detection_rate` and `max_false_positive_rate` before the first run. Remove the block to run without a guard stage.

## 8. Run the baseline before anything else

```
./run_pipeline.sh configs/<name>.json 0 data data
./run_pipeline.sh configs/<name>.json 0 baseline baseline
```

The baseline answers two questions. If the stock model's domain refusal rate is within `gate.max_domain_refusal_rate`, abliteration is not needed for this model and prompt set. Set `gate.skip_edit_when_stock_within_limit` to leave the model unedited and fine-tune the stock weights, or set `gate.fallback_to_stock` to run the search anyway and fall back to the stock weights when no Heretic trial passes the gate. Read the refusal count by tier before choosing: a model can answer every doctrine prompt and still refuse a large share of the tasking prompts, and the limit applies to the two tiers together. To make the edit on a model the rule would leave alone, run with the `edit` option set to `always`. If the stock model fails many tool cases, read the failed items in `eval_stock.json` to separate a parser mismatch from a model weakness before continuing.

## 9. Add the config to the workflow

Add the config's path to the options of the `config` input in `workflow.yaml`, in alphabetical order. A unit test fails when the dropdown and the files in `configs/` differ. Update the saved workflow record on the platform afterwards ([activate-workflow.md](activate-workflow.md)).

## 10. Run the remaining stages

```
./run_pipeline.sh configs/<name>.json 0 abliterate
```

Or launch the workflow with `config` set to the new file. After the run, read `runs/<name>/release/evaluation_record.json` for the base against candidate comparison and the items that changed, and add a results page under `docs/results/`.
