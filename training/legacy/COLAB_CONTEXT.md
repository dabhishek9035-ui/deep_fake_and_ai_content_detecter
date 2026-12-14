# Training the image detector in Google Colab

## Cross-source training and automatic search

Use the existing Colab runtime with Drive mounted and the original images in `/content/images`. Upload the updated [train_auto.py](train_auto.py) to the Files panel, then run this cell once.

```python
!python -u /content/train_auto.py --cross-source
```

The command reads `MyDrive/deepfake/runs/convnext-pilot-01/manifest.csv` and uses the completed section 8 four-generator run when present. The separate `cross-source/` directory holds the new search and export. If you get a GPU memory error, use `--batch 6 --output /content/drive/MyDrive/deepfake/runs/cross-small` on a fresh run. Run the same command again to resume using the same batch size and manifest.

### Data used by this command

| Purpose | Sources for the section 8 setup | Default count |
| --- | --- | ---: |
| Fit weights | ImageNet, AFHQ, LSUN Church and FFHQ photos. BigGAN, SD 1.4, ADM, Midjourney, FLUX Schnell and PixArt Sigma generations | 10,500 |
| Select configuration and epoch | COCO and DIV2K photographs against GLIDE and VQDM, evaluating all four pairings | 2,000 |
| Calibrate the selected model | CelebA-HQ and LAION-5B photographs against DDIM and Imagen | 2,000 |
| Compare with the previous run | Existing Unsplash and Synthbuster DALL-E 3 diagnostic set | 2,000 |

The command adds 500 examples per new source. It reads five pinned WildFake sample shards (about 2.70 GB in total) plus the paired-image manifest and enough FLUX and PixArt training shards to meet the quotas. Budget several additional GB for image files, download caches, Drive checkpoints and temporary replacements. The paired corpus is designated for noncommercial research. Photo labels are inherited from the source datasets. [WildFake sample](https://huggingface.co/datasets/buxtcodes/WildFake-Sample) and [paired training data](https://huggingface.co/datasets/Shanmuk4622/ai-detection-dataset-v2)

The loader rejects repeated file hashes, crossed source and lineage IDs, and conflicting labels. It uses at most one generated variant per new paired source ID. Across datasets, re-encodings, shared subjects and caption overlap can escape those checks. The new paired generations use prompts derived from ImageNet and COCO. Check original scene identities before making an independence claim. The default calibration mixture approximates a balanced research workload. Real upload prevalence, camera types and generators may differ.

### How the search works

Four combinations of learning rate, label smoothing and weight decay start from identical weights. The top two after one epoch continue to epoch three. The leader continues to epoch six. This costs 11 training epochs in total. Each candidate retains its best epoch. The clean and JPEG-50 validation views each produce a score, and the lower score determines ranking. If the strongest candidate fails to beat the original four-generator checkpoint under this same rule, epoch zero wins and those starting weights receive the new calibration.

The score weights the weakest source-pair AUROC by 0.6 and the mean pair AUROC by 0.4. It adds 0.15 times the lowest source coverage and subtracts half the sum of the worst real-photo false-alarm rate and worst fake-clearance rate. These are initial selection weights. Coverage uses the app's 0.30 and 0.70 cutoffs before calibration. The search excludes the calibration and test sets.

After selection the trainer fits a positive logit scale and intercept by class- and source-balanced log loss on clean and recompressed calibration images. The intercept is included in the exported classifier bias. The API needs only its existing temperature division. Inspect both raw and calibrated coverage, errors, and per-pair AUROCs in `report.json`. A low error count with most images under review still indicates poor automatic coverage. These development sources have influenced earlier decisions. Reserve an independent generator and photo collection before making a final accuracy claim.

The run saves `extra_sources.csv`, the expanded `manifest.csv`, `search_plan.json`, resumable `trial-*.pt` files, `search_results.json`, `report.json` and the verified `detector.pt`. Public shards and extracted images live on runtime disk. After a runtime reset, restore the original staged images, remount Drive and rerun the same command. The trainer can rebuild missing extra images from pinned public data.

## Run the automatic trainer on the staged data

For an existing automatic run, upload the updated `train_auto.py` and use the saved checkpoint directly:

```python
!python -u /content/train_auto.py --diagnose
```

This reads the existing `auto-train/detector.pt`, checks the original manifests and evaluation images, and writes `auto-train/diagnostics.json`. It requires the validation, calibration and test images. Training images can be offline. The table shows scores before and after the saved temperature scaling. Coverage is the share receiving either automatic verdict. Acc@50 forces every image into one of two classes at a 50% cutoff. The deployed app uses the 30% and 70% boundaries. Read coverage alongside both error counts. The JSON also records score percentiles by class, recall and false alarms at 50%, and accuracy among automatic decisions when any were issued.

If coverage falls sharply after calibration, temperature scaling has moved many predictions into review. If both rows have low coverage, most scores already fall in the review range. The clean and JPEG-50 comparisons describe the current development data. Reserve fresh sources for evaluating any resulting policy change.

Upload [train_auto.py](train_auto.py) through the **Files** panel of the current Colab runtime, then run one cell:

```python
!python -u /content/train_auto.py
```

The script runs independently of notebook variables. It expects images in `/content/images` and the pilot manifest in `/content/drive/MyDrive/deepfake/runs/convnext-pilot-01`. It uses the four-generator training manifest when present and initializes from its completed, matching section 8 checkpoint. With only the pilot manifest it uses the pilot training images and ImageNet initialization. Use `--data` and `--pilot` for other paths. If the runtime was replaced, remount Drive and restore the staged images at their manifest paths. The manifest and checkpoints on Drive do not contain the image pixels.

The trainer updates the last two feature stages and classifier head with separate learning rates. It gives each class equal total weight, shared across its sources, and applies random resizing and JPEG compression to either class. After each epoch it scores the clean and JPEG-50 validation views. In each view it averages the highest real-source loss and the highest fake-source loss; the worse view determines selection. When validation progress plateaus, the optimizer halves its learning rates. The loop stops after five epochs without a new best or at the 16-epoch cap. Epoch zero is eligible, so the starting weights can win. The winning weights are temperature-calibrated on the separate calibration split. The script reports clean and compressed test results with the app's fixed decision thresholds.

The default run directory is `convnext-pilot-01/auto-train/`. It contains `resume.pt` (updated after each completed epoch), `report.json` (validation history, selection and final test counts), and an API-compatible `detector.pt`. Rerun the same command after a disconnect. Use `--max-epochs` to change the total epoch cap. Use a separate `--output` when changing batch size, seed or data. Allow several GB of Drive space for checkpoint replacement. The earlier DALL-E/Unsplash results already informed development; use a fresh source pair for a final quality claim.

## What this run answers

Can a pretrained ConvNeXt-Tiny distinguish camera photographs from the generation or manipulation families in your training data, and how does it behave on an unseen family? The first experiment targets still images. Its single output is the probability assigned to the positive class under the calibration sample's class mix. Face-swap and splice coverage require labeled examples and separate tests for those tasks. A clean result cannot establish authorship or provenance.

## Start a run

1. Open Google Colab, choose **File → Upload notebook**, and select `train_detector.ipynb`. In **Runtime → Change runtime type**, select a GPU. The notebook uses the Colab Python runtime with torch, torchvision, Pillow, NumPy, pandas, SciPy and scikit-learn. If a scientific package is missing, install it with `%pip install pandas scipy scikit-learn pillow` in a setup cell. Keep the runtime's matched torch and torchvision builds.
2. On Drive, create `MyDrive/deepfake/images/`. Extract the selected dataset folders there or stage them on runtime disk and edit `DATA` in cell 1. Put a `sources.csv` inside that directory using the example below. The CSV lets you use each dataset's existing folder structure.
3. Run the runtime and inventory cells. Grant Drive access when Colab prompts. Inspect the printed source, class, format and byte counts. Remove overlap, unexpected images, masks or mislabeled folders before starting the expensive cells.
4. Run the remaining cells in order. The default is batch 16, 224-pixel inputs, five epochs, AdamW at 0.0001 and seed 42. Network access is needed for the first public backbone download. Record the GPU and printed library versions. Start with 2–4 images per class per split and one epoch in a separate run to check your setup.
5. For a full pilot use a new `RUN` name. If interrupted, reconnect, mount the same Drive and rerun the notebook with the same data and settings. Only completed epochs are saved. Increasing `EPOCHS` extends the run. Change the run name for a different recipe or batch size. Treat the test partition as consumed once its results guide a change.

## Data sources and scale

| Source | Contents and acquisition | Use in this project |
| --- | --- | --- |
| GenImage | 1,331,167 real and 1,350,000 synthetic images. The official repository links the archives and documents the generator/train-or-val/ai-or-nature layout. Download selected shards, extract each complete multipart archive, and sample the extracted directory. | Start with one GAN and one diffusion family. All nature folders draw from ImageNet. Use one real pool and assign the ImageNet source to a single partition. See the [official downloads](https://github.com/GenImage-Dataset/GenImage) and [dataset paper](https://arxiv.org/abs/2306.08571). |
| COCO photos | Download only the 2017 validation images for a small independent real pool, 5,000 images, approximately 1 GB zipped. No segmentation annotations are required. Review image terms and filter graphics or composites. | Real validation photographs from varied scenes. Track original IDs and check for overlap with other web collections. [COCO downloads](https://cocodataset.org/#download) |
| Consented camera captures and independently generated images | Collect originals with known capture history. Save generator name, version, workflow, prompt ID and seed for synthetic examples. Disk size depends on resolution and codec. | Supply a separate camera/device pool for calibration and a known generator for each held-out split. Include both classes across the same subjects, resolutions and file formats where possible. |
| Synthbuster and RAISE-1k | Synthbuster has 9,000 generated images across nine models in a 12.4 GB archive. Obtain the matching 1,000 RAISE photographs separately. Use a documented RGB rendition of the raw photos for the loader. | External test on paired scene descriptions. Use a family unseen in fitting and keep the entire RAISE-derived prompt collection in test. [Synthbuster release](https://zenodo.org/records/10066460) and [authors' real-data instructions](https://github.com/qbammey/synthbuster) |
| FaceForensics++ | Request access from the maintainers. The original benchmark pairs 1,000 source videos with four methods, yielding 4,000 manipulated sequences. Download size depends on the compression level and selected methods. | Expansion for facial manipulation. Extract stills sparsely at matching timestamps. Keep both source and donor identities, original clips, frames and all compressed versions in a single partition. [Official access and terms](https://github.com/ondyari/FaceForensics) |
| Splices and inpainting | Columbia provides 183 authentic and 180 spliced images (about 800 MB). Request the release, convert TIFF/BMP images consistently to RGB PNG and exclude the boundary masks from classifier inputs. For inpainting, collect additional original/edited pairs. | Add this branch if the product needs claims about localized edits. Count independent composites and donor/host groups. [Columbia image splicing dataset](https://www.ee.columbia.edu/ln/dvmm/downloads/authsplcuncmp/) |

For each acquired source, retain its release, download URL, terms, acquisition date and conversion settings alongside the data. Public availability alone does not establish redistribution rights. For self-collected material, preserve consent and label provenance. Use RGB JPEG, PNG or still WebP, at most 20 MB and 24 megapixels per file. Apply equivalent documented transformations to both classes. Keep originals separately for later full-resolution forensics.

## A copyable 12,000-image pilot

The example allocates 8,000 training images, 1,000 validation images, 1,000 calibration images and 2,000 test images. Each split has equal real and fake counts. The folder names below are staging aliases you choose when extracting the files. Point each row at a folder containing **only** examples from that label and source. The two self-generated folders in this example require 500 distinct samples each, or you can substitute another documented held-out family.

```csv
split,label,source,folder,group_from,namespace,limit
train,real,imagenet,GenImage/BigGAN/train/nature,stem,imagenet,4000
train,fake,biggan,GenImage/BigGAN/train/ai,stem,biggan-original,2000
train,fake,stable-diffusion,GenImage/SD14/train/ai,stem,sd-original,2000
val,real,coco,COCO/val2017,stem,coco,500
val,fake,firefly,generated/firefly,stem,firefly-prompts,500
cal,real,camera-collection-a,own/camera-originals,stem,capture-a,500
cal,fake,flux,generated/flux,stem,flux-prompts,500
test,real,raise,RAISE/rgb,stem,raise-scene,1000
test,fake,dalle,Synthbuster/dalle3,stem,raise-scene,1000
```

**Public-data alternative for an academic pilot.** If you have no original captures or self-generated images, replace the three rows for Firefly, the camera collection and FLUX with the rows below. Use photo-only, reviewed DIV2K high-resolution originals. Its training release has 800 source images. This alternative shares the GenImage collection across fitting partitions while reserving its GLIDE and VQDM generator families for separate uses. The final RAISE/Synthbuster test still comes from a separate collection. [DIV2K access and academic-use terms](https://data.vision.ee.ethz.ch/cvl/DIV2K/) and [GenImage downloads](https://github.com/GenImage-Dataset/GenImage)

```csv
val,fake,glide,GenImage/GLIDE/train/ai,stem,glide-original,500
cal,real,div2k,DIV2K/DIV2K_train_HR,stem,div2k,500
cal,fake,vqdm,GenImage/VQDM/train/ai,stem,vqdm-original,500
```

- `split` determines the only use of each image. `train` fits weights, `val` selects the epoch, `cal` fits temperature, and `test` measures the locked result.
- `source` is the real collection or manipulation/generator family. Give related versions the same canonical name. Record the parent dataset separately. The example holds out whole collections for real photos and whole model families for synthetic examples. If two partitions draw from the same benchmark, describe that shared collection when reporting results.
- `group_from=stem` uses the filename without its extension. Use it only when the filename is a stable original/scene identifier. `parent` uses the immediate parent folder as the group, useful for frames stored under canonical clip IDs. `namespace` identifies the lineage scheme. Share it across derivatives and paired real/fake images. For Synthbuster/RAISE use the release's prompt mapping to align stems or organize by matching scene folders. Different crops, recompressions, repeated prompts, subjects and host/donor chains need a common group even when their filenames differ.
- `limit` takes a seeded sample without replacement. Leave it empty to use all images in the folder. Put label masks, thumbnails, generated reports and unrelated images elsewhere. A missing directory or insufficient count stops the inventory cell with the offending folder.
- Alternatively, omit `sources.csv` and arrange every image as `images/<split>/<real|fake>/<source>/<global-group>/<file>`. For example, `images/test/fake/dalle/raise-scene-0042/render.png`. Both modes produce the same manifest.
- The audit checks declared source IDs, group IDs and SHA-256 file hashes across splits. Near-duplicates, renamed lineages and unknown donor relationships require curation. Use perceptual similarity review and provenance records before splitting. Keep generated variants of one prompt together. Group by connected donor/host or identity sets for face swaps. Respect any official test partition when selecting a source.
- Compare both labels' format, image size, subject matter and compression distributions. If real images are mostly JPEG while positives are mostly PNG, prepare a matched evaluation set. Adding random JPEG during training alone cannot establish that the shortcut is gone.

## Storage, GPU and time

At an **assumed** average of 0.5 MB per staged image, 12,000 images occupy about 6 GB. At 2 MB each they occupy 24 GB. Add the full downloaded archives, their extracted members, intermediate renditions and at least 1 GB per run for weights, checkpoint replacement and runtime cache. A row limit reduces training examples after extraction. It does not reduce an upstream archive download. Measure a representative sample before reserving Drive space. The inventory prints the actual selected bytes.

Use a GPU such as a T4 when available. The ~109 MB pretrained ConvNeXt-Tiny backbone is downloaded once per fresh cache. Start with batch 16 and reduce to 8 or 4 for an out-of-memory error. The notebook prints seconds per epoch including validation. Multiply that measurement by the number of remaining epochs, then allow time for calibration, two test passes and export. Reading thousands of small Drive files can dominate runtime. Reading from `/content` can help, while storing `RUN` on Drive preserves checkpoints after disconnects. [Torchvision model and weights](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.convnext_tiny.html)

## What each stage produces

| Stage | Operation | Output |
| --- | --- | --- |
| Inventory | Decode images, check source/group ownership and hashes, count by split, label, source and format. | `manifest.csv` with paths, hashes, dimensions, bytes, formats and lineage. `settings.json` identifies the run. |
| Preprocessing | Apply EXIF orientation, convert to RGB, crop to 224 pixels and normalize with ImageNet channel statistics. During training apply random crop, flip, downsizing, blur and JPEG quality 40–95 to both classes. | Image tensors. Validation, calibration, clean test and serving use the same deterministic center crop. |
| Training | Fine-tune the final ConvNeXt feature stage and one binary logit. Minimize binary cross-entropy. Select the epoch with lowest validation negative log likelihood. | `resume.pt` stores progress, optimizer, current trainable parameters and the best trainable parameters. |
| Calibration | Use the independent calibration partition to fit a positive temperature. | The API computes `sigmoid(logit / temperature)`. Calibration loss before/after is saved. Compare probability quality on test too. |
| Evaluation | Score the held-out images and a JPEG-quality-50 rendition of each. | `metrics.json` contains raw and calibrated metrics, source counts, error and review rates. `test_predictions.csv` contains per-image scores. |
| Export | Save full weights, label meaning, preprocessing ID, temperature and training inventory fingerprint. Reload on CPU and compare a test prediction. | `detector.pt`, approximately 111 MB. Copy only this file to serve the neural model. Keep metrics, settings and inventory with the experiment record. |

## Is the pilot enough?

### Comparing the second training recipe in Colab

In `train_detector_colab.ipynb`, section 4b uses the same manifest, splits and JPEG augmentation as the pilot. It initializes a fresh ConvNeXt-Tiny from the same ImageNet weights. The first epoch trains the classification head at 0.0003. Subsequent epochs also train the final feature stage at 0.00001. The binary targets are 0.02 and 0.98 to reduce the incentive for extreme logits. Training runs for up to eight epochs and stops after three epochs without a better validation checkpoint.

The comparison uses the pilot's actual count of false alarms at a 50% cutoff on the same validation images. Among candidates within that budget, select the epoch with the most correctly flagged fakes. Fewer false alarms and then lower validation loss break ties. If every candidate exceeds the budget, the table shows the one closest to meeting it. The pilot remains selected unless the candidate catches more fakes within the budget. For a pilot with 243 correctly flagged fakes and 22 real photos flagged, v2 needs at least 244 correctly flagged fakes and at most 22 false alarms. A difference of one image qualifies for this experiment but gives little evidence of generalization.

If you already ran section 4 in a live Colab session, copy the new section 4b code cell into that tab below section 4. Also copy the updated code cells for sections 6 and 7 so their outputs go to the experiment directory. Run 4b, then 5–7. If using a fresh session, run the updated notebook in order with the same Drive run name and staged images. Section 4 reloads the pilot when its checkpoint matches. The comparison, resumable candidate checkpoint, test metrics and selected export go under `runs/<pilot-name>/recall-experiment-v2/`.

Read `validation_comparison.json` for both checkpoints' true positives, false positives, fake recall, real false-alarm rate, AUROC and negative log likelihood. Section 6 measures the selected model on held-out images at the deployment thresholds. If those test results have already influenced a training decision, reserve another independent test set for the final performance claim.

### Deciding whether to expand the data

The optional section 8 in `train_detector_colab.ipynb` compares generator coverage after a v2 run. With the public pilot it retains all 4,000 training photographs and replaces 1,000 of the 2,000 examples from each original generator with 1,000 ADM and 1,000 Midjourney examples. The new images come from a pinned upstream train split. The original GenImage pilot used images from the upstream validation pool. Generator families, image content and preparation can therefore all contribute to a measured change. The experiment keeps the class counts, real photos and evaluation inputs fixed. [GenImage Arrow source and terms](https://huggingface.co/datasets/nebula/GenImage-arrow)

Copy the section 8 code cell into the existing Colab runtime after section 4b, enable `RUN_GENERATOR_EXPERIMENT`, and run it. It streams and caches images on runtime disk, checks exact file hashes against every pilot split, and resumes from the last completed epoch on Drive. It trains for the same number of epochs as the selected v2 checkpoint. Read the before/after AUROCs in `runs/<pilot-name>/generator-mix-v3/source_comparison.csv`. Use these known source pairs for diagnosis and collect an untouched generator and real-photo source for final evaluation.

**For a first experiment, yes. For a detector covering real-world AI, face swaps and edits, more evidence is needed.** A few thousand images can reveal gross errors and support a learning curve. The number alone cannot establish generalization. ImageNet pretraining also means ImageNet photographs are a poor independent test of novelty.

1. Compare nested group-level training subsets (for example 25%, 50% and 100%) against the same validation sources. Keep the final external test sealed. If validation performance is still improving, expand training coverage and rerun calibration on separate data.
2. Read the actual false-accusation rate (`real_flagged_fake`), false-authentic rate, and manual-review rate together. A detector can avoid both kinds of confident error by sending everything to review. Report AUROC, average precision, negative log likelihood and Brier score alongside those rates. Set operating targets for the intended workflow before using the external test. The prototype boundaries are below 0.30, inclusive 0.30–0.70, and above 0.70.
3. Quantify uncertainty using independent originals, devices or prompt groups. For example, zero false accusations among 300 independent real images gives an approximate one-sided 95% upper bound of 1% (the rule of three). Hundreds of frames from one clip do not provide hundreds of independent observations. For mixed repeated groups, bootstrap whole groups.
4. Add data to failing slices first. Examples include low-light phone captures, portraits, unseen generators, small edits that fall outside a center crop, and screenshots or messenger re-encodes. Build an independent camera/device and collection holdout. Add face swaps and paired splices before claiming either capability. Track report coverage and error per source and manipulation type.
5. Use a calibration set reflecting expected traffic and class prevalence before interpreting scores in deployment. A 50/50 research mix can yield misleading probabilities where positives are rare. Recalibrate after changes in the model or upload distribution. The median-filter, ELA and spectral measurements in the API require separate calibration and evidence of incremental value before receiving fusion weights.
