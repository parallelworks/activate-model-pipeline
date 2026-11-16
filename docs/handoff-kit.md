# Handoff kit

The goal is one kit of files that a site can review, move through a cross-domain solution or on approved media into a boundary of any classification level, verify with tools already on the host, and run with no network at all. The kit carries the pipeline, its software, the weights and the datasets, so the refusal edit, the fine-tune, the evaluation, the release decision and serving all run inside the boundary on the site's own data.

*Status:* the pieces the kit depends on are in the repository or have been tried by hand, and the kit itself is not assembled yet. The table under "Status" lists each piece. No kit has been moved through a cross-domain solution. Transfer rules are set by each site, so the design below is stated as what the kit provides, and the open questions for a receiving site are listed at the end.

![Handoff from a connected host to a boundary with no network](figures/handoff.svg)

## What the kit holds

| Item | Form | Measured size |
|---|---|---|
| Repository at a pinned commit, with a lock file per environment | text files | under 10 MB |
| Container image per environment: refusal edit, fine-tune, serving | one Apptainer image file each | 3.3 GB, 3.3 GB and 4.3 GB in trial builds |
| Stock weights at the pinned revision | safetensors | 15.9 GB for Gemma 4 E4B, 62.5 GB for Gemma 4 31B |
| Guard model weights | safetensors | 16.8 GB |
| Pinned datasets, including the prompt datasets of the refusal edit search | Parquet, JSON and JSON Lines | 52 MB |
| Evaluation sets, written policy and model config | JSON, in the repository | included above |
| Manifest | plain text, one SHA-256 line per part and per file | small |
| Signature over the manifest | one file, verified with `openssl` | small |
| Bill of materials and scan report per image and per weights directory | JSON and text | small |

A kit for Gemma 4 E4B comes to about 44 GB and a kit for Gemma 4 31B to about 90 GB.

## Two ways to move a model

*Whole pipeline inside:* the kit carries stock weights, and every stage runs inside the boundary with site data. This is the case the kit is designed for, because the training data never leaves the boundary and the evaluation record describes the weights that are served.

*Released weights only:* the pipeline runs on a connected host with data that can be held there, and the signed weights, the signed evidence bundle and the serving image move in. The site verifies both signatures, runs the monitoring check and serves. The kit is smaller (one weights directory or one GGUF file plus the serving image), and the model has seen no site data.

## Transfer design

The kit keeps to a small number of file types so that a site's content inspection has little to decide: safetensors and GGUF for weights, JSON, JSON Lines, Parquet and plain text for data and records, and one image file per environment. No pickle-format file is in the kit; intake already rejects a model repository that holds one.

Large files are cut into parts of a fixed size, and the part size is a build option set to the site's per-file limit. The manifest lists the SHA-256 of every part and of every file after reassembly, and one signature covers the manifest. The public key travels by a separate path that the site chooses.

Review material travels with the kit and can go ahead of it: the bill of materials of each image (packages, versions and licenses), the bill of materials of the weights, the scanner reports, and the intake record with the publisher, revision and publisher signature result.

Movement is from low to high only. Run records, tuned weights, request logs and the monitoring log stay inside the boundary. Weights tuned on site data are handled at the level of that data unless the site's classification authority decides otherwise.

*Uncertain until a site confirms:* an image file is a compressed file system that holds executables, and some transfer paths accept executables only on approved media after a software approval review. The kit is a set of plain parts in either case. Where images are not accepted at all, the fallback is the hashed wheel set per lock file that `setup_envs.sh` installs with `WHEELHOUSE=`, and that set also holds compiled libraries.

## Steps on the receiving side

1. Check every part against the manifest with `sha256sum -c`.
2. Verify the signature on the manifest with `openssl dgst -sha256 -verify` and the public key received separately.
3. Reassemble the parts and check the reassembled files against the manifest.
4. Place the images, weights and datasets in a pipeline directory and run the stages from the images.
5. Serve the signed weights with `serve.sh`, which repeats the release check before the engine starts.

Steps 1 and 2 use `sha256sum` and `openssl` only, so nothing from the kit runs before the kit is verified.

## Running with no network

The refusal edit search already reads its prompt datasets from files that intake pinned and hashed, with the Hub client offline. The release stage already verifies both signatures inside a network namespace with no interface up, and the monitoring check needs no network. In kit mode, intake will read weights and datasets from the kit and check them against the signed manifest, and the publisher signature result will be the one recorded on the connected side, because that verification contacts a public transparency service.

## What the host needs

| Need | Detail |
|---|---|
| GPU | NVIDIA, with memory for the model at 4-bit: 16 GB for Gemma 4 E4B, 24 GB for Gemma 4 31B ([performance.md](performance.md)) |
| Driver | the trial images were built and run on driver 580; the minimum version will be recorded in the manifest and checked before a stage starts |
| Container runtime | Apptainer; the trial used 1.3.4 with `--nv` |
| Disk | the kit plus about three times the weight size, for the stock, edited and fine-tuned copies |
| Tools | `sha256sum`, `openssl` |

## Status

| Piece | State |
|---|---|
| Offline reads of the pinned datasets in the search | in the repository |
| Signature verification with no network | in the repository, run for every release |
| Content checks and two file scanners on every downloaded file | in the repository |
| Bill of materials for the weights (CycloneDX 1.7) | in the repository |
| Install from a wheel set (`WHEELHOUSE=`) | in the repository; not rehearsed with the network blocked |
| Container images | three built by hand in 80 to 97 seconds each from a warm package cache; the refusal edit image saw the GPU and ran with the network blocked, each tested separately; no stage has run from an image |
| GGUF files | converted and served by hand for one model ([results/granite-4.2-3b.md](results/granite-4.2-3b.md)); no export stage |
| Kit assembly: parts, manifest, signature | planned |
| Kit mode in the runner and the workflows | planned |
| Bill of materials and scan report per image | planned |
| Rehearsal with the network blocked: pipeline, serving, replay | planned, on Gemma 4 E4B |
| Transfer through a cross-domain solution | not attempted; needs a receiving site |

## Open questions for a receiving site

The answers set build options of the kit: the per-file size limit, the file types the transfer path accepts (image files, safetensors, GGUF, Parquet), whether executables move through the cross-domain solution or on media, the scanners the site runs and the report formats it wants, the Apptainer and NVIDIA driver versions on the host, who holds the public key, and how the site classifies weights tuned on its data.
