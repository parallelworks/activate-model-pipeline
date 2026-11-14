# Handing off the pipeline as a Go binary

This note records what the ACTIVATE Studio port from Node and Python to Go showed, and what it implies for packaging this pipeline as a Go binary. It is a plan. Nothing in this repository is written in Go yet.

## What a Go binary can carry

Three stages need PyTorch on a GPU: the fine-tune (Unsloth), the evaluation's generation and loss measures (transformers), and the guard model screen. Abliteration is Heretic, an AGPL-3.0 command-line tool that also needs PyTorch. No Go library trains or runs these models on a GPU, so those four steps stay Python processes that the binary starts.

Intake downloads through the Hub client, and data preparation uses the model's tokenizer for one length check. The other 14 scripts use the standard library, a JSON Schema validator and command-line tools (model-signing, openssl and two file scanners). With intake, they hold the decisions and controls: intake rules, file checks, the tool-call monitor, the output filter, the audit log, the gate, the release decision, the bill of materials, signing, the monitoring check and the report. All of that can be one static binary.

The size of the package does not change much. The two GPU environments are 6.1 GB and 5.0 GB on disk, against 44 MB for all of the Studio's Go programs. Run time does not change either: the second workflow run took 35 minutes, of which the fine-tune was 8 and the guard screen 16. The gains are a single file to verify and install for everything that decides or enforces, no Python in the monitoring check or a later serving path, and one language with the rest of the platform.

## What the Studio port showed

Sources are the Studio repository's `docs/GO-PORT.md`, `docs/UPDATES.md`, `docs/LINUX-APP.md`, `server-go/` and its CI workflows, read at v1.200.

| Practice in the Studio port | Application here |
|---|---|
| Pure Go with no cgo. A helper process is allowed only where no reasonable Go option exists, and the helpers are a short named list. | The helpers are Heretic, the fine-tune worker, the model worker for generation and loss, and the two file scanners. Each is named in the package manifest with its version and hash. |
| The old implementation's tests were the specification. Golden files are written from the old code, and a test fails when they go stale. Numeric steps were compared against Python within a stated tolerance. | The 230 unit tests and the stage records of the three workflow runs are the specification. The decision stages are deterministic, so the bar is an identical record for the same inputs. |
| The port moved one module at a time behind an unchanged interface, with a strict mode that fails when a ported route silently reaches the old server. | The interface here is the stage record files and exit codes. A stage moves when the Go stage writes the same record, and the run fails if a moved stage's Python script is called. |
| One binary with subcommands, each registered from its own file. Work that loads native code or can crash runs as a child process with a timeout that kills its process group. | `pipeline intake`, `pipeline gate`, `pipeline release`, `pipeline check` and so on. GPU workers run as children under the same timeout rule, which the bash runner does not have today. |
| A native library is loaded from the package only and never from the system search path, since another version there could behave differently. | The binary starts Python from the package's own environments only and checks each environment against its lock file before the first GPU step. |
| Every build input is pinned by URL and SHA-256. Downloads go to a partial file, are hashed, and are renamed into place. A host with no network gets everything in the payload. | Models and datasets already follow this. The wheel sets for the two GPU environments join the payload as a hashed wheelhouse. |
| Releases carry an Ed25519-signed manifest with version, archive hash and size, checked by every install. Preview and Stable are separate channels. | The pipeline package gets a signed manifest of the binary, the wheelhouse and the helper versions, verified by the binary before it runs anything. |
| A small static helper is built for three platforms and sent to remote systems with a checksum file, so the remote side needs no network and no Python. | The monitoring check becomes a small static binary that travels with the released weights into the boundary. |
| CI runs vet for every target platform, pins actions by commit and lints the workflows on every pull request. | This repository has no CI. These checks come with the first Go code. |

Measured results from the Studio port, for scale: the Linux payload went from 278 MB to 116 MB, a full index from 141.8 s to about 29 s, and memory to about half. Those gains came from replacing Node and Python on a CPU path, and this pipeline has no equivalent hot path outside the GPU.

Four gaps in the Studio port should not be copied into a security pipeline. Its package has no license inventory or bill of materials for the Go modules. It runs no vulnerability check on them. Bundles taken from a bucket or staged by hand are checked for structure only. Optional helpers found on the search path are checked to run and are not held to a version. This package verifies its bundle from every source, lists its own modules in a bill of materials, and refuses a helper whose version is not the pinned one.

## Proposed split

| In the Go binary | Stays a helper process |
|---|---|
| Config loading and stage ordering (replaces `run_pipeline.sh`) | Heretic, called as an unmodified command |
| Intake: Hub download, hashes, safetensors parsing, content signatures | Fine-tune worker (Unsloth) |
| Tool-call monitor, output filter, guard screen scoring, audit log | Model worker: generate, token loss, guard verdicts |
| Gate, release decision, bill of materials, report | modelscan and picklescan |
| Monitoring check, as its own small binary | Publisher signature verification, until a Go path is confirmed |

The model worker takes prompts and returns text or token losses over JSON lines. The Go side keeps the evaluation sets, the scoring and every decision, so a worker holds no rule that can change a result.

## Order of work

1. Write down the contract: the schema of each stage record and the exit codes, with the records of the three workflow runs kept as golden files.
2. Port the verifier first: monitoring check, file checks, tool-call monitor and output filter. These are the parts that enter a boundary and a serving path.
3. Port the gate, the release decision and the report.
4. Port intake and the stage runner, and move the GPU scripts behind the worker contract.
5. Delete a Python script only when its Go stage passes the same tests on the same inputs.

## Open questions

- *Publisher signatures:* verification uses the OpenSSF model-signing Python package. Sigstore publishes a Go library, and whether it verifies this bundle format has not been tested.
- *Token counts:* data preparation drops records over the sequence length with the model's tokenizer. A Go tokenizer has to match it exactly, or the count stays in the model worker.
- *Served endpoint:* generation could go to a served model over HTTP in place of a worker process, which would share code with the planned serving stage. The loss and canary measures need token log-probabilities that not every server returns.
- *Heretic's license:* a package that includes Heretic distributes AGPL-3.0 software. Calling it unmodified as a separate program is the current design; counsel should confirm the terms before a handoff outside the company.
- *Platforms:* linux-amd64 is the only platform tested. The Studio builds its remote helper for linux-arm64 and darwin-arm64 as well.
