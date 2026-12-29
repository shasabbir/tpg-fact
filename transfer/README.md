# Moving the study to another PC

Use a fresh clone of the repository. The main paper is in paper/output.pdf, the supplement is in paper/ESM_1.pdf, and the latest slides and script are the files ending in _Updated under output/presentation. The submission ZIP at the root is a smaller package for review.

## Restore the experiment records

Install Git and Python 3.10 or newer. Allow at least 20 GB of free space for the clone, compressed files, and extracted records. Run these commands in PowerShell.

~~~powershell
git clone --depth 1 https://github.com/shasabbir/tpg-fact.git
cd tpg-fact
python -m pip install zstandard==0.26.0
python transfer/restore.py
~~~

The restore script reads transfer/results/manifest.json and decompresses the individual Zstandard files into their original paths. It verifies the SHA-256 hash and size of every file, including records already tracked in Git. Identical files share a compressed copy. Run the same command again after an interruption. The script refuses to overwrite a differing file. Use the following command to check the archive without extraction.

~~~powershell
python transfer/restore.py --verify
~~~

## Restore the complete local record

Copy **PC_Transfer_Extra.zip** (1,186,344,930 bytes) from the old PC to the new clone's root via private storage. Keep the ZIP intact. This separate file contains the remaining run records, raw source text, reference images, model-generated reference statements, logs, official exports, MOCHEG processed inputs and embedding cache, and AVerImaTeC annotations. It is excluded from Git. You can run `Get-FileHash PC_Transfer_Extra.zip` after copying and check for `7f7f18826739c86f9bff2b451217389dd62b6694c833833acf7ec60e1b4511e6`. With the ZIP in place, run the following command.

~~~powershell
python transfer/restore.py --extra PC_Transfer_Extra.zip
~~~

Together the two archives restore every file from experiments/outputs, tmp/averimatec-semantic-full and tmp/averimatec-semantic-pilot. The main run includes 3,800 cases, 1,318 distinct Gemma judgments and 152 reference checkpoints. The archive also preserves older trials, partial runs and clean reruns under their original names. The paper uses the publication_confirmation and external_confirmation results.

## Recheck the figures and metrics

The reports can be regenerated from the saved records without repeating model inference. The following commands use a new Python environment. The Gemma check needs the extra ZIP. The expected report hashes are listed below.

~~~powershell
python -m venv experiments/.venv-workstation
$python = (Resolve-Path experiments/.venv-workstation/Scripts/python.exe).Path
& $python -m pip install -e "./experiments[formal,analysis,retrieval,dev]"
cd experiments
& $python scripts/build_publication_reporting.py --research-root ../tmp/recheck/mocheg --generated-root ../tmp/recheck/tables --figure-root ../tmp/recheck/figures
& $python scripts/build_external_reporting.py --output-root ../tmp/recheck/averimatec
cd ..
Copy-Item -Recurse tmp/averimatec-semantic-full tmp/recheck/gemma
& $python scripts/build_averimatec_semantic_report.py --run tmp/recheck/gemma
Get-FileHash tmp/recheck/mocheg/final_results.json, tmp/recheck/averimatec/external_results.json, tmp/recheck/gemma/verified_report.json
~~~

- MOCHEG final results: 54743e47f421a16f4d90cd332103855ac2da27bb5e1a0717550b454a513647ba
- AVerImaTeC exact-source results: 0751ce76ecb7b4abd7c535bea7bb35313643b8f4ae746502763e807734ad915d
- Gemma verified report: 4ff789fcadd9c2dbfc47ad055c3df40a85530c189c4a1c3502a501c7db2fa143

For exact software versions see research/external_confirmation/one_shot_delivery.md and the restored Gemma manifest. For LaTeX build commands see paper/README.md.

## Full training and inference

To repeat the original GPU experiments, obtain the full benchmark stores and model weights separately. The original machine has these under experiments/data/public, experiments/cache/external_confirmation and tmp/gemma-hub. The full Gemma launcher also uses the organizer checkout at tmp/averimatec_shared_task_audit. See the pinned versions and paths in experiments/configs, research/external_confirmation/semantic_27b_run.md and research/external_confirmation/execution_log.md. Recreate credentials locally and use the original training and validation splits. Keep the official test sets sealed.

