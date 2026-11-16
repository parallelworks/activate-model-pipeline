# Handoff kit

The goal is one kit of files that a site can review, move through a cross-domain solution or on approved media into a boundary of any classification level, verify with tools already on the host, and run with no network at all. The kit carries the pipeline, its software, the weights and the datasets, so the refusal edit, the fine-tune, the evaluation, the release decision and serving all run inside the boundary on the site's own data.

*Status:* a kit for Gemma 4 E4B was built, verified and assembled on one host, and every stage and the serving of the released weights ran there from the image with the network blocked (see "Rehearsal"). No kit has been moved through a cross-domain solution. Transfer rules are set by each site, so the design below is stated as what the kit provides, and the open questions for a receiving site are listed at the end.

![Handoff from a connected host to a boundary with no network](figures/handoff.svg)

## What the kit holds

The sizes are those of the Gemma 4 E4B kit.

| Item | Form | Files | Size |
|---|---|---|---|
| Repository at a pinned commit: stage scripts, evaluation sets, written policy, configs, a lock file per environment | text files | 170 | 4.3 MB |
| Container image with all five environments | one Apptainer image file | 1 | 7.53 GB |
| Package inventory of the image and the image index | CycloneDX 1.7 JSON, JSON | 2 | 0.2 MB |
| Stock weights at the pinned revision | safetensors | 8 | 16.0 GB |
| Guard model weights | safetensors | 15 | 16.8 GB |
| Pinned datasets, including the prompt datasets of the refusal edit search | Parquet, JSON and JSON Lines | 8 | 53 MB |
| Intake record of the connected host | JSON | 1 | 13 KB |
| `KIT.json`, `FILES.sha256`, `MANIFEST.sha256`, `MANIFEST.sig`, `README.txt` | text, and one signature file | 5 | small |

The kit is 40.4 GB in 217 files on disk: the 205 files of the first seven rows, with the five files above 4 GB stored as 12 parts, and the five files of the last row. A kit for Gemma 4 31B would be about 87 GB by the same count.

The image inventory lists 485 Python packages in the five environments and 150 operating system packages, each with name, version and package URL, and with a license field for all but 12 of the Python packages. It is an inventory. It holds no vulnerability findings; a site runs its own scanner over the image or over the list.

## Two ways to move a model

*Whole pipeline inside:* the kit carries stock weights, and every stage runs inside the boundary with site data. This is the case the kit is built for, because the training data never leaves the boundary and the evaluation record describes the weights that are served.

*Released weights only:* the pipeline runs on a connected host with data that can be held there, and the signed weights, the signed evidence bundle and the image move in. The site verifies both signatures, runs the monitoring check and serves. The kit is smaller, and the model has seen no site data. `kit.py` does not build this kind of kit yet.

## Building a kit

On a connected host with the repository at a clean commit:

```
packaging/build_images.sh images                         # pipeline.sif, its inventory, images.json
./setup_envs.sh                                          # local environments for the intake run
./run_pipeline.sh configs/<model>.json 0 intake intake   # download, check, record
python3 scripts/kit.py build configs/<model>.json --images images --out <kit directory>
```

`kit.py build` stops unless the intake record has decision `ACCEPT` and every weights and dataset file on disk still has the hash in that record. It copies the tracked files of the commit, the weights, the guard model, the datasets, the images and the intake record, cuts any file above the part size into parts (`--part-size`, default `4G`, set to the site's per-file limit), writes the two hash lists and signs the manifest with an ECDSA P-256 key that it creates on first use (`--key`, default `keys/kit.key`). The public key is written beside the private key and is never put in the kit. `kit.py` uses the Python standard library, `git` and `openssl`.

`KIT.json` records the model and guard model revisions, the pipeline commit, each file with its size, hash and parts, the fingerprint of the public key, and the NVIDIA driver and container runtime versions of the build host.

## Transfer design

The kit keeps to a small number of file types so that a site's content inspection has little to decide: safetensors for weights, JSON, JSON Lines, Parquet and plain text for data and records, and one image file. No pickle-format file is in the kit; intake rejects a model repository that holds one.

Every file of the kit, parts included, has a line in `MANIFEST.sha256`, and one signature covers that file. `FILES.sha256` has a line for every file as it is after joining. The public key travels by a separate path that the site chooses, and its fingerprint is printed in `README.txt` and `KIT.json` for comparison.

Review material is in the kit and can go ahead of it: `KIT.json`, the image inventory, and the intake record with the publisher, revision, license, publisher signature result, content check and scanner results.

Movement is from low to high only. Run records, tuned weights, request logs and the monitoring log stay inside the boundary. Weights tuned on site data are handled at the level of that data unless the site's classification authority decides otherwise.

*Uncertain until a site confirms:* an image file is a compressed file system that holds executables, and some transfer paths accept executables only on approved media after a software approval review. The kit is a set of plain parts in either case. Where images are not accepted at all, the fallback is the hashed wheel set per lock file that `setup_envs.sh` installs with `WHEELHOUSE=`, and that set also holds compiled libraries.

## Receiving a kit

The same steps are in `README.txt` at the top of the kit.

```
sha256sum -c --quiet MANIFEST.sha256
openssl dgst -sha256 -verify <public key> -signature MANIFEST.sig MANIFEST.sha256
python3 payload/scripts/kit.py assemble . <pipeline directory> --pubkey <public key>
cd <pipeline directory>
IMAGES=images ./setup_envs.sh
./run_pipeline.sh configs/<model>.json <GPU index>
```

The first two commands use `sha256sum` and `openssl` only, so nothing from the kit runs before the kit is verified. `kit.py assemble` verifies the signature again, hashes each part while joining it, compares each joined file with `FILES.sha256`, refuses a file the lists do not name, and removes the directory it was writing when any check fails. A host without Python can join the parts with `cat` and check them with `sha256sum`; `README.txt` gives those commands.

`IMAGES=images ./setup_envs.sh` installs nothing. It writes one small script per command under `envs/`, and each script runs its command from the image with the pipeline directory bound at its own path, so the runner and the stage scripts are the same files as on a connected host. Host paths outside the pipeline directory, such as site training data, are named in `PIPELINE_BIND`.

## What is checked, and when

![Checks from the public key to the files a stage reads](figures/kit-checks.svg)

A pipeline directory that holds `kit/KIT.json` runs in kit mode. The runner sets the model and dataset libraries offline and compares the host's NVIDIA driver with the version the kit names before the first stage. The intake stage then makes no network request:

| Check | Against | On failure |
|---|---|---|
| Publisher on the approved list, revisions are full commit hashes | the config | `REJECT`, before any file is read |
| Model, guard model and every dataset file named in the config | the intake record of the connected host | `REJECT`, before any file is read |
| SHA-256 of every weights, guard model and dataset file; no file added or missing | that record and `FILES.sha256` | `REJECT` |
| Repository files, images and the record itself | `FILES.sha256`, the manifest and its signature | `REJECT` |
| Content check and both file scanners, run again from the image | the files on disk | `REJECT` on a finding |
| Public key present | `PIPELINE_KIT_PUBKEY`, or the key stored by `assemble --pubkey` | `REVIEW` |

Three results cannot be produced without a network and are carried from the connected host's record: the revision resolved on the Hub, the comparison with the Hub's file hashes, and the verification of the publisher's Sigstore signature, which contacts a public transparency service. The intake record written inside the boundary names them as carried, and records the kit manifest hash, the public key fingerprint and the hash of the connected record. The release stage puts that intake record in the signed evidence bundle and records the pipeline commit from `KIT.json`.

*Limit:* these checks find a kit file that changed in transfer or on disk. An account that can write to the pipeline directory is outside what they cover: it could add a file that the lists do not name beside the scripts, or replace the stored key together with the manifest and its signature. File permissions on the directory and a public key held outside it (`PIPELINE_KIT_PUBKEY`) cover that case.

## Rehearsal

The rehearsal host has one 24 GB GPU for the model and a 6 GB GPU for the guard model screen. The network was blocked with `unshare -rn`, which starts the runner in a network namespace with no interface.

The first rehearsal found a defect. Intake, data, the baseline evaluation, the refusal edit search and the gate ran from the image, and the fine-tune stopped: the fine-tune of Gemma 4 runs a Triton kernel, Triton builds a small C library at first use, and the image had no C compiler. Runs from local environments had used the compiler of the host. The image definition now installs `gcc` with the C library and Python headers, and the remaining stages passed from the rebuilt image in the same directory.

A second kit was then built at the corrected commit, verified, assembled into a new directory and run from the first stage to the last. Every stage ended with exit code 0. Intake hashed 31 weights and dataset files and checked 174 other files against the kit lists, with the manifest signature verified. The release decision was `ACCEPT` with 18 of 18 checks, and the search chose the same trial with the same scores as the run from local environments on a connected host. The released weights were then served from the image by vLLM behind the gateway, also with the network blocked: a request with no token was refused, two tool calls in the model's call format were parsed and allowed, and a call marked irreversible was held for approval.

Stage times, the comparison with the connected run and the kit step times are in [performance.md](performance.md).

## What the host needs

| Need | Detail |
|---|---|
| GPU | NVIDIA, with memory for the model at 4-bit: 16 GB for Gemma 4 E4B, 24 GB for Gemma 4 31B ([performance.md](performance.md)) |
| Driver | at least the version in `KIT.json`, by default the major version of the build host's driver (580 for this kit); the runner stops before the first stage on an older one |
| Container runtime | Apptainer; built and run with 1.3.4, unprivileged |
| Disk | the kit, the assembled directory of the same size, and about three times the weight size for the stock, edited and fine-tuned copies; the kit can be removed after assembly |
| Tools | `sha256sum`, `openssl`; Python 3 for `kit.py assemble`, or `cat` in its place |
| Writable paths | the pipeline directory, and `/tmp` for the compile cache of the fine-tune |

## Status

| Piece | State |
|---|---|
| One image with every environment, built without root | in the repository |
| Package inventory per image (CycloneDX 1.7) | in the repository; no vulnerability scan |
| Kit build, verification and assembly | in the repository |
| Kit mode in the runner and the intake stage | in the repository |
| Rehearsal with the network blocked | every stage and serving, one model, one host |
| Install from a wheel set (`WHEELHOUSE=`) | in the repository; not rehearsed with the network blocked |
| Kit of released weights only | planned |
| Kit mode in the ACTIVATE workflows | planned |
| GGUF files | converted and served by hand for one model ([results/granite-4.2-3b.md](results/granite-4.2-3b.md)); no export stage |
| Pinned base image digest and a rebuild that gives the same image hash | not done; the base image is named by tag |
| Transfer through a cross-domain solution | not attempted; needs a receiving site |

## Open questions for a receiving site

The answers set build options of the kit: the per-file size limit, the file types the transfer path accepts (image files, safetensors, GGUF, Parquet), whether executables move through the cross-domain solution or on media, the scanners the site runs and the report formats it wants, the Apptainer and NVIDIA driver versions on the host, who holds the public key, and how the site classifies weights tuned on its data.
