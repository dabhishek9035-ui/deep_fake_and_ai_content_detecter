# Verity English prose editor

Verity V2 is an experimental English prose editor. It uses a LoRA adapter on Qwen3-4B-Instruct-2507 to suggest clearer wording. Review suggestions for changes to meaning and tone. Training, evaluation and rewriting run independently of the text detector.

[Run V2 in Verity](../../README.md#text-humanizer-v2) · [Train in Colab](#train-in-colab) · [Read the V2 results](#v2-results-from-the-l4-run)

## Try the trained model in Colab

Upload [try_humanizer_colab.ipynb](try_humanizer_colab.ipynb) to Colab, select an L4 or A100 and run all cells. When prompted, select the exported ZIP for V1 or V2. The editor reads the version from its report. Use the last cell to compare revisions with the original. No training is required. Any passages you enter are processed in the Colab runtime.

## Train in Colab

For V1, open [the original training notebook](train_humanizer_colab.ipynb). For V2, open [the continuation notebook](continue_humanizer_v2.ipynb) and select the original V1 ZIP when prompted. The continuation checks the [original V1 archive digest](#v1-results-from-the-l4-run).

If you trained your own V1, verify its contents and calculate its ZIP digest with `Get-FileHash .\verity-humanizer.zip -Algorithm SHA256`. Set both `PARENT` in [continue_training.py](continue_training.py) and `expected` in [build_colab.py](build_colab.py) to the lowercase SHA-256. Regenerate the notebooks with `python training/humanizer/build_colab.py` before uploading the continuation notebook.

Select an **L4 or A100**, then run all cells. The first run fetches public weights and data. Colab compute units may apply. A runtime uses temporary storage and generates a new timestamped output directory on each run. Save the ZIP before releasing the runtime. V1 also downloads a strength comparison JSON. If the browser misses the ZIP, rerun only the cell containing `files.download(str(archive))`.

The ZIP contains a PEFT adapter, a report with software versions and selection metrics, a side-by-side comparison and attribution. The base model is downloaded separately from the pinned revision in the report. It takes roughly 8 GB of disk space at BF16 precision. Keep the source and license notices with the adapter.

## Local editing

Follow the [V2 setup instructions](../../README.md#text-humanizer-v2) to install the dependencies, extract the V2 archive and download the base files. From the project root with your environment activated, use the same files on the command line. The following example uses 4-bit CUDA. Omit `--four-bit` on a CPU or a GPU with room for the full weights.

```powershell
python -m training.humanizer.download_base --verify-only
"We made a decision to take the train." | python -m training.humanizer.rewrite --adapter runs/humanizer/v2/verity-humanizer --base runs/humanizer/qwen-base --four-bit
```

Passing `--base` selects local files and built-in PyTorch attention. This avoids extra Hub kernel downloads. If the base is missing or an Xet transfer failed, follow the [download recovery steps](../../README.md#resume-a-download-or-check-readiness).

### V1 and the default Hugging Face cache

Use an isolated Python environment with a PyTorch build appropriate for your machine. From the repository root on Windows, extract the ZIP to `runs\humanizer` and run

```powershell
python -m venv .qa\editor-env
.\.qa\editor-env\Scripts\python.exe -m pip install -r training\humanizer\requirements.txt
"Due to the fact that it was raining, we decided to stay inside." | .\.qa\editor-env\Scripts\python.exe -m training.humanizer.rewrite
```

For a smaller CUDA card, install `bitsandbytes` in the editor environment and add `--four-bit`. Quantization can change the output. CPU inference uses float32 and needs substantially more RAM. Use `--offline` once the base model has been cached. Use `--adapter PATH` to select another compatible exported adapter. The command accepts English passages up to 650 input tokens. It returns the original on detected changes to protected spans, paragraph counts or extreme length shifts. Check names, meaning and tone by hand. The checks do not guarantee factual accuracy.

Use `--strength 0.65` for the V1 default, `--strength 1` for the full adapter or `--strength 0` to compare the frozen base. A higher value increases the influence of the adapter, which sometimes makes *fewer* edits. The guard checks apply to every setting.

### V2 continuation

Extract `verity-humanizer-v2.zip` under `runs/humanizer/v2` to keep the parent intact. The V2 ZIP contains all updated adapter tensors. You can inspect them and reproduce the comparison from the archived generations without loading Qwen or running inference.

```powershell
$v2 = 'runs\humanizer\v2\verity-humanizer'
python -m training.humanizer.review $v2 --offline
python -m training.humanizer.paired $v2
python -m training.humanizer.results $v2
```

The continuation starts with the verified V1 weights. It keeps rank 16, alpha 32 and all seven attention and feed-forward projections. The V1 ZIP omitted optimizer state, so V2 restarts AdamW with 10% warmup, a peak learning rate of 0.000025 and a cosine decay over one pass. Both GPUs use the same token budget. Validation scores at the midpoint and end balance reference edits, changes to clean prose, guard failures and loss on prior validation text. The best development checkpoint is loaded again before final evaluation at full adapter strength.

Training adds original synthetic scenarios, paragraph examples and controls. These include several variants of each story, so the number of pairs exceeds the number of independent subjects. A [DeBERTa NLI model](https://huggingface.co/cross-encoder/nli-deberta-v3-small) scores both directions of selected public editing pairs. We require a lower of the two entailment scores of at least 0.73 for those pairs. NLI can miss a changed detail or reject a valid paraphrase. It is used for data selection and diagnostics. The inference command has no NLI dependency.

### Reading the comparison

The 152 examples cover 40 manually specified wordy constructions, 32 clean passages, 40 previously unused CoEdIT pairs and the 40 prior test pairs. The last group is a regression check. Reference wording is one possible edit. Both versions use the same prompts, greedy decoding and paragraph checks. This comparison re-scores V1 with the new checks. Raw text and accepted outputs are both saved in `comparison.json`. Short passages can be condensed more than long ones. If a paragraph fails a check, the original paragraph is returned. Changing paragraph count returns the entire original passage.

- A structural edit requires removing the specified construction, passing the checks and matching reference word changes with F1 of at least 0.25. Minor changes and pure copying earn no structural credit. A stricter count also requires at least 0.5 entailment in both directions.
- `paired.json` compares V2 against V1 at 0.65 and 1.0. Differences use paired resampling with 4,000 draws. These exploratory intervals describe the particular sample. They do not measure overall human preference.
- Review `blind-review.csv` before consulting `blind-key.json`. It shows only cases where V1 at 0.65 and V2 differ. Mark meaning loss first, then judge clarity, tone and flow. Keep the original if both outputs lose information.
- Open `compare.html` in a browser to inspect raw and accepted rewrites. Choose either V1 setting and filter for differences or warnings. The page runs offline and includes the test passages.

## V2 results from the L4 run

The continuation used 1,565 training examples, 60 development and validation examples, and 152 evaluation examples. The run took 561 seconds including evaluation and peaked at 11.32 GiB of allocated GPU memory. Validation selected update 68 of 137. The exported adapter has 33,030,144 trainable parameters across 504 tensors.

| Check | V1 at 0.65 | V1 at 1.0 | V2 at 1.0 |
| --- | ---: | ---: | ---: |
| Target edits meeting the structural criteria | 18/40 | 18/40 | 30/40 |
| Clear passages left unchanged | 29/32 | 27/32 | 26/32 |
| Candidates flagged by paragraph checks | 6/152 | 9/152 | 6/152 |
| Changed outputs with entailment below 0.5 in either direction | 2 | 3 | 4 |
| Edit F1 on targeted passages | 0.416 | 0.416 | 0.685 |
| Edit F1 on new CoEdIT pairs | 0.233 | 0.248 | 0.272 |
| Edit F1 on prior test pairs | 0.333 | 0.314 | 0.336 |

Compared with V1 at its default strength, V2 met the target criteria on 12 additional passages and preserved three fewer clear passages. Gains were smaller on the two reference datasets. Four V2 rewrites received a low entailment score even after the paragraph checks. Inspect these cases for possible meaning changes before using the editor on consequential text.

These results describe the BF16 Colab run. The [local 4-bit configuration](../../README.md#local-performance) can produce different wording. The SHA-256 of this run's `verity-humanizer-v2.zip` is `4f9dcc8bdfbec351545d8f662ccfd25b950a39b979fedad3a311ea6a728f973a`. You can check your copy with `Get-FileHash .\runs\humanizer\v2\verity-humanizer-v2.zip -Algorithm SHA256`.

## V1 results from the L4 run

The first Colab run used 1,779 training pairs, 40 validation pairs and 40 test pairs. The best checkpoint was update 196 of 196. The training process, including evaluation, took 471 seconds and reached 10.7 GiB of allocated GPU memory. The exported adapter contains 33,030,144 parameters. Its ZIP has SHA-256 `fffc8d67ba7c2b38fb8770e16adb3e14be3874508b588d634b2140655313fc37`.

| Check | Base | Full adapter |
| --- | ---: | ---: |
| Test loss per target token, lower is better | 2.333 | 0.344 |
| Reference edit F1 on 24 passages | 0.286 | 0.375 |
| Passages retaining all checked details across 36 cases | 27 | 35 |
| Clear passages changed out of 4 | 3 | 1 |
| Wordy passages skipped out of 8 | 0 | 4 |

The 12 handwritten cases from that comparison then served as development examples for choosing adapter strength. The score counts three points per failed check, two per unnecessary edit and one per missed edit. Both 0.65 and 0.4 scored 7, ahead of 1.0 at 9. The first setting in the tie was 0.65. We tested that choice on 20 new passages.

| Fresh cases | Base | 0.65 | 1.0 |
| --- | ---: | ---: | ---: |
| Clear passages left unchanged out of 8 | 3 | 7 | 7 |
| Wordy passages revised out of 12 | 12 | 8 | 9 |
| Candidates flagged across all 20 | 7 | 2 | 3 |
| Wordy passages revised and passing checks out of 12 | 6 | 6 | 6 |

At 0.65, one candidate lost a paragraph break. Another condensed 20 words to 11 and tripped the length check even though the meaning appeared intact. The editor returns the original in both cases. Some accepted rewrites were minor. These counts measure behavior on a small sample. A change alone does not establish better writing.

Run `python -m training.humanizer.review runs/humanizer/verity-humanizer --semantic` to inspect exported tensors and flag examples for human review. This optionally downloads MiniLM for a sentence similarity check. Similarity can stay high even when facts change. Check `comparison.json` inside the ZIP and `verity-strength.json` beside it for actual outputs.

## V1 training method

- Start with [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507). Freeze the BF16 base and train LoRA rank 16, alpha 32 with dropout 0.05 across attention and feed-forward projections. Train one epoch with a cosine learning rate schedule peaking at 0.00007.
- This size leaves room for full BF16 weights on an L4. Use supervised training because these datasets provide revisions without human rankings of competing outputs. Preference training would need reliable comparisons.
- Use the actual chat template. Only completion tokens and the end token contribute to the loss. Drop examples that exceed the sequence budget. Shuffle length-batched groups to limit padding without a fixed progression from short to long examples.
- [GoHumanize team, Open Humanizer Dataset](https://doi.org/10.5281/zenodo.22843083) supplies modern public-agency prose paired with synthetic rewrites. The dataset card specifies [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Use its modern subset, hold out test articles, and assign validation articles by URL. Where whole pairs fail fidelity checks, align disjoint short spans within the same document. This material favors formal US institutional writing.
- [Raheja et al., CoEdIT](https://aclanthology.org/2023.findings-emnlp.350/) supplies clarity, coherence and grammar edits. The [dataset card](https://huggingface.co/datasets/grammarly/coedit) lists Apache-2.0. Split the public training partition by normalized source text because its official validation split lacks clarity and coherence. There are no document IDs for enforcing article separation in this component. Near duplicates are still possible.
- Apply lexical overlap, length and protected-span checks. Add clean examples and synthetic verbose variants only within the training partition. Keep exact normalized input and output matches out of other partitions. The raw files have pinned revisions and verified hashes in `data.py`.

## Evaluate

V1 selects between the halfway and final adapters using validation negative log likelihood. V2 uses the [combined development score](#v2-continuation). Reference edit F1 compares added and removed word multisets with an editor's changes. It can penalize valid alternative phrasing. Clean-text and wordiness probes check unnecessary edits and failures to revise. The small probe set is a diagnostic, and the protected-span metric cannot detect all omissions, made-up facts or changes in intent.

Before deployment, review blinded examples covering conversational messages, reports, technical prose and personal essays. Prefer the model only when it improves clarity without losing the writer's voice or changing claims. Check full paragraphs and unseen domains separately.

Regenerate all three notebooks with `python training/humanizer/build_colab.py` and run `python -m unittest discover -s tests -p test_humanizer.py` after changing their source.
