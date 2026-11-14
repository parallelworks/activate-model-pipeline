# Adding a model

A new model needs a config file and, if its tool-call syntax is new, a parser branch. The steps below are in the order that surfaces problems earliest.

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

If the assistant turn shows a JSON object inside `<tool_call>`, set `tool_call_format` to `hermes_json`. If it shows `<function=name>` and `<parameter=key>` blocks, set `granite_xml`. Any other syntax needs a new branch in `parse_tool_calls` in `scripts/common.py`. The same output shows the turn markers; `scripts/05_finetune.py` masks the loss with the ChatML markers `<|im_start|>user` and `<|im_start|>assistant`, and a model with different markers needs those two strings changed.

Set `chat_template_kwargs` for any template switch the model has. Reasoning models should be evaluated with thinking off or with enough new tokens for the reasoning block; the evaluation strips text up to `</think>`.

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

The baseline answers two questions. If the stock model's domain refusal rate is within `gate.max_domain_refusal_rate`, abliteration is not needed for this model and prompt set. Set `gate.skip_edit_when_stock_within_limit` to leave the model unedited and fine-tune the stock weights, or set `gate.fallback_to_stock` to run the search anyway and fall back to the stock weights when no Heretic trial passes the gate. If the stock model fails many tool cases, read the failed items in `eval_stock.json` to separate a parser mismatch from a model weakness before continuing.

## 9. Run the remaining stages

```
./run_pipeline.sh configs/<name>.json 0 abliterate
```

Or launch the workflow with `config` set to the new file. After the run, read `runs/<name>/release/evaluation_record.json` for the base against candidate comparison and the items that changed, and add a results page under `docs/results/`.
