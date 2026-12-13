# tiatoolbox-qupath-extension

Train [TIAToolbox](https://github.com/TissueImageAnalytics/tiatoolbox) models
from QuPath project annotations and run trained or pretrained models on whole
slides. The extension manages one Python environment for both workflows and
imports predictions into QuPath.

Extension v0.7.0 uses [TIAToolbox 2.2.1](https://pypi.org/project/tiatoolbox/2.2.1/).
To use it from source, [build and install the JAR](#developers-local-build),
restart QuPath, then follow [Python setup](#python-setup).

## Requirements

- QuPath 0.7.0 or compatible.
- The managed runtime targets Windows and Linux on x86-64, and macOS 13+
  on Apple Silicon. Training uses CUDA when available or CPU, including on
  Macs. TIAToolbox 2.2.1 training requires operations unsupported by MPS.
  The bundled PyTorch runs on NVIDIA GPUs from the Turing generation
  (GeForce RTX 20xx, T4) onwards; with an older GPU, **auto** uses the CPU.
- JDK 21+ — only required to **build** the extension. End users do not need
  a JDK installed, QuPath ships its own JRE.

## Installation

### Published versions via the QuPath extension catalog

1. Open **Extensions → Manage extensions → Manage extension catalogs**.
2. Paste the TIA catalog URL and click **Add**.
   ```
   https://github.com/TissueImageAnalytics/qupath-catalog
   ```
3. In **Manage extensions**, select **TIAToolbox QuPath extension** under the TIA
   catalog. Choose a listed version and click **Install**. For a catalog-managed
   upgrade, use the settings button next to the extension and click **Update**.
4. Restart QuPath.

Then set up the Python runtime (see [Python setup](#python-setup) below).

The previous extension and its JAR remain available on the
[v0.6.0 release page](https://github.com/TissueImageAnalytics/tiatoolbox-qupath-extension/releases/tag/v0.6.0).

### Python setup

Inside QuPath, click **Extensions → TIAToolbox → Install Python runtime…**
and press **Install**.

The wizard sets up an isolated Python environment under your QuPath user
directory (`<QuPath user dir>/tiatoolbox-runtime/`) using
[uv](https://github.com/astral-sh/uv). It installs Python 3.12, the bundled
`qupath-tiatoolbox` sidecar and TIAToolbox 2.2.1 from PyPI. On first install,
uv builds TIAToolbox from its source archive and caches the result. Without a
Rust compiler, TIAToolbox uses NumPy for contrast enhancement. Training and
inference can still use the GPU through PyTorch.

To upgrade from the GitHub tag, PR #1178 or an older runtime, install the
updated extension JAR and restart QuPath. Open **Install Python runtime…**,
leave the local clone or Git URL option unchecked under **Advanced**, then click
**Re-install**. The installer updates the managed environment in place and
checks that training and inference both load.

## Usage

### Train a model

1. Save classified area annotations on local images in a QuPath project.
   Validation needs at least two independent files or groups. For a single
   image, set **Validation** to **0%** and evaluate on other images yourself.
   Each image needs a pixel size. TIAToolbox reads it from the file and
   uses QuPath's calibration when the file has none, as with PNG or JPEG
   tiles. Crops and generated pyramids retain the source coordinates.
   Rotations and flips, including those inside crops or pyramids, are rejected
   because Python reads the original file.
2. Open **Extensions → TIAToolbox → Train model…**. Choose **Patch classification**
   for a single label per patch, or **Semantic segmentation** for a pixel mask.
3. Select the classes and architecture. Both tasks start with **256 × 256 px**
   patches at **0.5 µm/px** and **10 epochs**. Review the sampling and
   validation settings below. Learning rate, seed, training stride and the
   other settings that rarely need changing are under **Advanced options**.
   Use a different run name for each experiment.
4. Click **Review data…** to sample the saved annotations. Select a class in
   the review table to see real patches. Toggle **Show overlay** to compare
   the highlighted annotation with the underlying tissue. Hover over an
   example for its image name and position. Check the training and validation
   counts, excluded images and any warnings. Expand **Training details and class IDs** for
   the class mapping and training device.
5. Choose **Start training** or **Back to setup**. Going back keeps the
   exported annotations and sampling summary. Each run has its own folder under
   `<project>/tiatoolbox-training/`. Keep `model_config.yaml` and
   `best_model_weights.pth` together when moving a model.

Both **Train model…** buttons open the same window. Closing it hides the
window while a job is running. Reopen it to see progress or cancel the job.

For a quick workflow check, set **Epochs** to 1. For a small dataset, use
the sampled patch count and batch size to judge how much training each
epoch provides. With 16 training patches and a batch size of 8, ten epochs
give just 20 updates. With **Balance classes**, use the number of draws per
epoch in place of the patch count.

#### Follow training and review results

**Results** opens automatically when training starts. The patch counts appear
after sampling and the chart updates after each completed epoch. The time
estimate uses up to five recent epochs and skips the first one, which can
include worker startup.

- Choose **Loss** to compare training and validation. A falling training loss
  alongside a rising validation loss can indicate overfitting.
- For segmentation, choose **Dice** or **IoU** and select **All classes** or
  one class. The checkpoint summary always refers to the metric chosen in
  setup. For classification, choose **Accuracy** or **Macro F1**.
- Click or drag on the graph, or use the epoch control to inspect the scores
  below it. **View best** jumps to the selected checkpoint. **Latest** follows
  new epochs as they finish. A dash means a score was unavailable or undefined.
- The saved model is the best epoch by the chosen measure, which is not
  always the last. When an earlier epoch was kept, the results say so.
- **Run this model…** opens the saved best checkpoint in the inference window
  with **Current image** selected. Review the settings and click **Run**.
  Moving along the graph changes which scores you see. It does not select
  different weights. The button appears once training has stopped and a
  confirmed checkpoint, model configuration and weights are available.
- **Show folder** opens the run's files. To revisit a run later, choose
  **Extensions → TIAToolbox → Train model… → Open run…** and pick the folder
  containing `training_config.json` and `history.json`. This works without the
  original project, slides or Python runtime. Older runs only show the metrics
  they recorded.

#### Classes and unlabelled regions

The class list counts saved areas and how many project images contain them.
It preserves full class names, including parent classes. QuPath's ignored
classes start unchecked. Use
**Refresh** after saving edits. **Review data** checks open images for unsaved
changes to the selected area annotations. Changes to image names or image type
alone do not block training. Tagged TIAToolbox predictions are excluded by
default. Enable their inclusion only after reviewing them.

Patch classification needs at least two classes. With two or more classes,
segmentation learns only annotated pixels by default, so you can annotate
example regions. The extension excludes
unannotated pixels from the loss, Dice and IoU using target value 255.
Class 0 is the first selected class in the project's class list. Additional
classes follow in alphabetical order. The review dialog shows the exact mapping.

Select **Treat unannotated pixels as Background** only when your annotations
cover every region of the selected classes in the areas you annotated. The
extension then adds `Background` as class 0 and learns it from unannotated
pixels inside sampled patches, so the name `Background` is reserved for that
class. With one selected class this mode is always used, and the model learns
that class against everything else. Only selected annotations are exported.
Unclassified annotations do not erase overlapping selected annotations.

#### Reading the sample review

Examples come from eligible grid patches before jitter, augmentation or
balancing. The review shows up to two training patches and one validation
patch per class, with a limit of 24 thumbnails across the project. The
selection uses its own seeded random stream and leaves training unchanged.
The run folder keeps the coverage summary. Thumbnail images are only held
in memory during review.

- **Patch classification** assigns one class to each patch. **Mean cover**
  shows how much of the patch that class covers on average. The cyan overlay
  shows its annotated area. If a class has training patches both below and
  above the 50% threshold, the review tries to show one of each. A low
  percentage can indicate that most of the tissue is unrelated to the label.
- **Semantic segmentation** counts every patch containing the class in its
  final mask. The cyan overlay shows that class after resolving overlaps.
  **Pixel share** is measured across all sampled pixels in that split,
  including ignored or background pixels in the denominator. Overlapping
  patches count separately. With **Balance classes**, the number in brackets
  shows how often the class dominates a patch. A small class can contribute
  to training even if it never dominates. When ignoring unlabelled pixels,
  at least two classes must occur in the training masks.

#### Sampling and validation

- **Split defined by** uses **Random split** unless QuPath's own split is
  detected. To create one, choose **Classify → Training images → Split project
  train/validation/test…**. In the training window click **Refresh**. The
  extension preselects **Train/Validation/Test type** when it first appears.
  Switching to another split ignores QuPath's assignments and can bring test
  images back into training.
- For a **fixed split**, use QuPath's field or a custom image metadata field.
  Use `Train` for training, `Val` or `Validation` for validation, and `Test` or
  `None` to exclude an image from the class list, sampling and training.
  Capitalisation and surrounding whitespace do not matter. The dropdown lists
  fields with at least one `Train` and no unknown nonblank values. Missing
  values are checked when reviewing images with selected annotations. Click
  **Refresh** after editing metadata.
- With **Random split**, **Validation (%)** holds out 0–90% of images or
  groups. The default is 20%. Zero trains on all participating images.
  Entries referencing the same source file stay together.
- **Keep together by** defaults to **Image only**. Choose a patient, case
  or source field such as `patient_id` to hold out related images together.
  Supply an ID on every participating image. IDs are trimmed
  and case-sensitive. Random splitting holds out whole groups, so the image
  percentage can differ from the requested percentage. With an explicit split,
  the extension rejects groups shared between training and validation and
  checks for matching IDs on test images. QuPath's split command assigns
  images independently, so check patient IDs before training.
- **Cap per class per slide** samples up to the requested number for each
  class on each training image. The validation cap is one quarter of this
  number, with a minimum of one.
- **Minimum class fraction** applies to patch classification in both sampling
  modes: a patch takes the label of the class covering most of it, and is used
  only if that class covers at least this fraction (default `0.5`). With small
  example regions, few patches may qualify. The review dialog warns about
  classes with few patches; use a smaller patch size or larger annotations.
- **Balance classes** first finds the class covering the largest fraction
  of each patch on the fixed grid. For segmentation, the default minimum
  fraction of `0.05` requires a single class to cover at least 5% of the whole
  patch. The training sampler
  draws the requested number of patches per epoch with replacement, weighting
  each patch by the inverse frequency of its dominant class. Validation uses
  every eligible held-out patch once, with no balancing or cap.

#### Advanced options

**Training stride** spaces the candidate training patches. It starts at the
patch size and follows it until edited; a smaller stride samples overlapping
patches. It has no effect on prediction (see below).

Classification starts from ImageNet weights by default. TorchVision or timm
downloads them on first use of each backbone (10–100 MB). If the weights are
unavailable offline, the review dialog warns that training will start from
random weights. Incompatible weights stop the run. Clear **Start classification
from ImageNet weights** to train from scratch. In `training_config.json`,
`model.pretrained_requested` records your choice and `model.pretrained` records
whether the weights loaded.

**Light** augmentation is on by default for both tasks. It flips and rotates
training patches together with their masks and makes small changes to image
brightness, contrast or gamma. Choose **None** to turn it off. **Patch jitter**
shifts training patches by up to the chosen number of pixels at the training
resolution. Eligibility is computed before jitter. Validation stays on the
original grid without augmentation. If jitter moves every sampled target off
its labels in an epoch, training stops before that epoch can be selected.
Reduce jitter or use zero to keep patches on their original grid.

Choose Adam or AdamW, a weight decay and either a fixed learning rate or
cosine decay over the requested epochs. Segmentation saves the epoch with the
**Highest validation Dice** by default; validation loss often rises after the
first epoch while Dice still improves. Classification saves the lowest
validation loss. Without validation images, both select by training loss.

Each loader uses four workers by default. Enabling validation can keep eight
workers in memory between epochs. The first epoch can take longer on Windows.
For images that need QuPath calibration, each worker opens images on demand
and caches up to two readers. Large plain images can still use substantial RAM.
Reduce **Workers per loader** on memory-constrained systems, or set it to
`0` to load patches in the main process.

#### Segmentation models and inference

Trained segmentation models predict with tiles that overlap by about an
eighth of their output size, as TIAToolbox's own segmentation models do.
Averaging overlapping predictions helps reduce visible seams.
Patch classifiers predict side-by-side patches without overlap.

**Efficient U-Net** requires a patch size divisible by 32.

**Compact U-Net** takes RGB input and predicts a label at every
training pixel. Use a patch size divisible by eight. The **Inference margin**
discards context at each edge only during prediction. For example, a 256 px
patch with a 32 px margin yields a 192 px output, and tiles step by 168 px.
Disable automatic tissue masking when predicting the whole area of an
already cropped region.

The extension reloads CompactUNet automatically. To load this architecture
in Python outside QuPath, install the matching sidecar package and use
`load_trained_model(run_dir, model=CompactUNet)` after importing
`CompactUNet` from `qupath_tiatoolbox.compact_unet` and
`load_trained_model` from `tiatoolbox.models.training`.

#### Run files

| File | Contents |
|---|---|
| `training_request.json` | Original request, class mapping, slide paths and split assignments |
| `training_config.json` | Resolved options, grid and eligible patch counts, monitored metric and best epoch |
| `history.json` | Learning rate, loss, timing and available metrics per epoch, including per-class segmentation scores |
| `model_config.yaml` and `best_model_weights.pth` | Inference configuration and selected weights |
| `last.ckpt` | Latest TIAToolbox trainer checkpoint |

The history and best-epoch summary update after each complete epoch.
Undefined metric values are saved as JSON `null`. Keep the source images and
exported annotations if you want to repeat training. Different hardware or
changes to polygon coordinates can affect results even with the same seed.

TIAToolbox 2.2.1 uses the same native model export as the PR #1178 runtime.
Models from that runtime can be opened directly. Models from the earlier
`training_artifact.json` prototype require retraining.

### Run a model

1. Open a whole-slide image (or a QuPath project).
2. **Extensions → TIAToolbox → Run TIAToolbox…**
3. Choose a pretrained model or select **Use a trained TIAToolbox model** and
   browse to the training run folder. The saved configuration supplies the task,
   classes and resolution. Choose a device and batch size. **auto** (the
   default) uses a supported NVIDIA GPU, or the Apple GPU on a Mac, and the
   CPU otherwise. Search also matches common terms such as *nuclei*, *cell*
   and *tumour*.
4. Choose the **Run on** scope.
   - **Current image** runs on the active viewer. If this image already has
     tagged predictions from the same model name, keep them all (the default)
     or select a specific run to replace. Replacement also removes any edits
     to those tagged objects. Cancelled, failed or empty predictions leave the
     old run intact. Save the image to keep your changes.
   - **Selected annotations** runs on the union of the selected areas in the
     active image. Select one or more area annotations on the first image plane.
     Only tiles whose output overlaps the selection are processed. The network
     can use surrounding pixels for context. Results are clipped to the outlines
     and exclude holes. The automatic tissue mask still applies if enabled.
     This scope always keeps earlier predictions.
   - **All project images** — saves predictions to each project entry in turn.
     Save open images first. The batch uses the open viewer's hierarchy and
     skips entries with unsaved edits or conflicting views. Batches always
     append predictions. Repeating a batch can create duplicates.
5. For semantic segmentation, optionally set **Min region** to discard small
   connected regions after clipping. **Min hole** fills smaller enclosed gaps
   while preserving retained objects, mask boundaries and excluded areas.
   Both limits use µm² and require a calibrated image when greater than zero.
   The defaults keep all regions and holes. **Combine regions of the same class**
   creates one multipart annotation per class, useful when individual islands
   would be hard to manage. It does not reduce the complexity of the outlines.
6. Click **Run**. For project runs, check the image count before confirming.
   For a trained model with a known resolution and calibrated project images,
   the dialog estimates tiles from the saved image sizes and prediction stride.
   A tissue mask can reduce the number processed.

**Cancel** stops queued work and discards pending imports. Completed images
remain in place. Inference checks for cancellation between batches and during
export. If Python stays blocked for five seconds after a stop request, the
extension stops its inference process and restarts it on the next run. QuPath
may need to finish a geometry operation or an import already in progress.

The first run of a pretrained model downloads its weights from Hugging Face.
Predicted classes are added to the project's class list, so you can recolour
or hide them.

#### Interpreting the results

Nucleus detectors such as KongNet and MapDe create one QuPath point detection
per prediction. HoVerNet and HoVerNet+ create polygon detections that outline
individual nuclei. These models do not estimate whole-cell boundaries. Use
**Show detections** to toggle the nuclei. HoVerNet+ also produces epithelial
layer annotations, which you can show or hide separately.

Try one representative image before a large segmentation batch. A fragmented
mask can produce thousands of contours. The status line reports progress through
prediction batches, tracing each class and saving predictions.

Trained Efficient U-Net models now use TIAToolbox's native decision rule.
Earlier builds applied an extra confidence threshold and smoothed the mask,
so rerunning the same model can change its output. Automatic tissue masking
remains a separate option.

- QuPath now traces complete semantic regions along pixel edges. Areas and counts
  can differ from the previous contour exporter, especially for small regions.
  The summary reports regions below the minimum area and holes filled separately.
- **Clipped** counts predictions trimmed to the image or selection. **Outside**
  counts predictions entirely outside that area. Measurements supplied by the
  model retain their original values even when the shape is trimmed.
- Semantic and selected-area runs save the resulting objects in
  `predictions.geojson` in original slide coordinates. A temporary label map
  uses one or two bytes per prediction pixel during semantic export. The
  extension removes it on completion, failure or cancellation.

### Scripting

The extension exposes a Groovy-friendly API. Three templates are
shipped under **Extensions → TIAToolbox → Script templates**:

- **Patch classification**: `resnet18-kather100k` on the current image.
- **Nucleus segmentation**: `hovernet_fast-pannuke` on the current image.
- **Batch process project**: iterates `project.getImageList()` and saves
  each entry's hierarchy.

The underlying API is easy to use:

```groovy
import qupath.ext.tiatoolbox.TIAToolbox

TIAToolbox.builder()
    .model("resnet18-kather100k")
    .device("auto")           // "auto" | "cpu" | "cuda" | "mps"
    .batchSize(8)
    .build()
    .run()                    // active viewer image; returns int (objects added)
```

`run(ImageData)` and `run(ImageData, ProgressListener)` overloads are
available for batch loops. `.numWorkers(n)` sets the tile-reading processes.
By default whole slides use up to four and smaller images use none, because
starting them takes longer than they save on a small image. The Python path used is the uv-managed runtime
installed by the extension, unless overridden with `.pythonExecutable(...)`
on the builder.

Add `.selectedAnnotations(getSelectedObjects())` before `.build()` to
restrict a run on the current image. For semantic models,
`.segmentationRegions(25, 10, true)` discards regions below 25 µm², fills
eligible holes below 10 µm² and groups the remaining regions by class.

To run a trained classifier or segmentor, pass the run directory or the path
to `model_config.yaml` using the same builder.

```groovy
TIAToolbox.builder()
    .artifactPath("/path/to/tiatoolbox-training/my-run")
    .device("auto")
    .build()
    .run()
```

### Models included

| Model | Engine | Output |
|-------|--------|--------|
| `resnet18-kather100k` | PatchPredictor | Patch-level colorectal tissue classification (9 classes). |
| `resnet18-pcam` | PatchPredictor | Binary lymph-node metastasis classification (tumor vs. negative). |
| `resnet34-idars-msi` | PatchPredictor | IDaRS microsatellite-instability biomarker prediction (MSS / MSI). |
| `fcn-tissue_mask` | SemanticSegmentor | Foreground tissue / background mask. |
| `efficientunet-tissue_mask` | SemanticSegmentor | Tissue mask at 8 µm/pixel. |
| `grandqc_tissue_detection` | SemanticSegmentor | Tissue mask at 10 µm/pixel. |
| `fcn_resnet50_unet-bcss` | SemanticSegmentor | Breast cancer tissue segmentation (5 classes). |
| `hovernet_fast-pannuke` | MultiTaskSegmentor | Per-nucleus polygons with 6 type classes (PanNuke). |
| `hovernetplus-oed` | MultiTaskSegmentor | Nuclei + epithelial layer segmentation, OED dataset. |
| `KongNet_CoNIC_1` | NucleusDetector | KongNet 6-class nucleus point detection on colorectal H&E (CoNIC). |
| `KongNet_PanNuke_1` | NucleusDetector | KongNet 5-class nucleus point detection (PanNuke). |
| `KongNet_MONKEY_1` | NucleusDetector | KongNet immune-cell point detection on PAS-stained kidney biopsies (MONKEY challenge). |
| `KongNet_Det_MIDOG_1` | NucleusDetector | KongNet mitotic-figure point detection on H&E (MIDOG). |
| `KongNet_PUMA_T1_3` | NucleusDetector | KongNet 3-class point detection on melanoma H&E (PUMA Track 1). |
| `KongNet_PUMA_T2_3` | NucleusDetector | KongNet 10-class point detection on melanoma H&E (PUMA Track 2). |
| `mapde-conic` | NucleusDetector | MapDe single-class nucleus point detection (CoNIC). |
| `mapde-crchisto` | NucleusDetector | MapDe single-class nucleus point detection (CRCHisto). |

NucleusDetector outputs points (centroids) rather than polygons, so it imports
into QuPath as `Detection` objects at the detected coordinates. This is the
faster option when you only need cell counts or density — for full nucleus
masks, use a MultiTaskSegmentor model instead.

The list is curated from tiatoolbox's
[`pretrained_model.yaml`](https://github.com/TissueImageAnalytics/tiatoolbox/blob/v2.2.1/tiatoolbox/data/pretrained_model.yaml).
To add or remove models, edit
[`src/main/resources/qupath/ext/tiatoolbox/ui/models.json`](src/main/resources/qupath/ext/tiatoolbox/ui/models.json)
and rebuild the JAR. Any pretrained
model accepted by the corresponding tiatoolbox engine works (see
`PatchPredictor`, `SemanticSegmentor`, `MultiTaskSegmentor`, `NucleusDetector`).


## Developers (local build)

### Installation 
From a clone of this repo:

```bash
./gradlew jar
# → build/libs/qupath-extension-tiatoolbox-0.7.0.jar
```

For a manual upgrade, remove the previous TIAToolbox extension from
**Extensions → Manage extensions** so QuPath loads only one copy. Drag the
new JAR onto the QuPath window, or copy it into
`<QuPath user directory>/extensions/`. The user directory is shown under
**Edit → Preferences**.

Restart QuPath and [install or refresh the Python runtime](#python-setup).

### TIAToolbox version

The `tiatoolbox==2.2.1` dependency in
[`runtime/pyproject.toml`](runtime/pyproject.toml) selects the PyPI release
for the managed runtime and CI. To update TIAToolbox, change the version there,
rebuild the JAR and re-install the runtime in QuPath. On Windows and Linux the
default runtime selects CUDA 12.8 PyTorch wheels. To develop against a checkout,
choose a local path or Git URL under **Advanced**. The checkout's dependency and
package index settings then determine the PyTorch build.

### Tests

Run the Java tests from the repository root.

```bash
./gradlew test
```

The Python suite covers the wire format, CPU training, model reload and WSI
inference on synthetic images. To run it against the same TIAToolbox release
as QuPath, stage the bundled runtime in a test directory. From the repository
root in Bash (including Git Bash on Windows), run

```bash
./gradlew copyRuntimeTemplate copySidecarSources
mkdir -p build/test-runtime
cp -R build/generated/runtime/qupath/ext/tiatoolbox/runtime/{pyproject.toml,sidecar} build/test-runtime/
uv sync --project build/test-runtime
uv pip install --python build/test-runtime/.venv --group python/pyproject.toml:test
uv run --project build/test-runtime --no-sync python -I -X utf8 -m pytest python
```

### Publishing a release

The [release workflow](.github/workflows/release.yml) runs when a maintainer
pushes a version tag to the extension repository. Before tagging, configure
the repository's Actions secret `CATALOG_TOKEN` with a fine-grained token for
[`TissueImageAnalytics/qupath-catalog`](https://github.com/TissueImageAnalytics/qupath-catalog).
Grant **Contents** read and write access and make sure the token owner can
push to the catalog's default branch.

1. Set the extension version in `build.gradle.kts`, both `pyproject.toml`
   files and `python/src/qupath_tiatoolbox/__init__.py`. Check
   `extension.qupath.version` and `extension.description` in
   [strings.properties](src/main/resources/qupath/ext/tiatoolbox/ui/strings.properties).
   These supply the minimum supported QuPath version and catalog description.
2. Merge the reviewed changes into `main` and check out the intended release
   commit. For example, to release 0.7.0, run `git tag v0.7.0` followed by
   `git push origin v0.7.0`.
3. Check the **release** run in GitHub Actions. It checks the tag and secret,
   runs the Java and Python suites, publishes the tested JAR with generated
   release notes, then verifies the uploaded asset and updates the catalog.

If publication succeeds but the catalog update fails, fix the reported issue
and use **Re-run failed jobs** in Actions. The catalog job can run independently
and leaves matching entries alone. A conflicting entry requires manual review.
Keep the published release and tag in place.

### Architecture

The project has two halves: a Java extension that runs inside QuPath, and a
Python sidecar that wraps the tiatoolbox engines. They communicate over
[Py4J](https://www.py4j.org/) in `ClientServer` mode. Python is the server
hosting a `TIATask` entry point, the JVM is the client.

```
┌──────────── QuPath (JVM) ─────────┐  Py4J   ┌──── Python sidecar ────┐
│  TIAToolboxExtension (menus)      │ ◄─────► │  qupath_tiatoolbox     │
│  TIAToolbox (scripting API)       │         │   bridge.TIATask       │
│  TIAController (FXML dialog)      │         │   runners.run_engine   │
│  BridgeManager (sidecar lifecycle)│         │   tiatoolbox.engine    │
│  ResultImporter (GeoJSON → hier.) │         │                        │
└───────────────────────────────────┘         └────────────────────────┘
```

The dialogs and Groovy scripts share a process-wide `BridgeManager`.
The first call starts the Python sidecar. Training and inference reuse it
until the interpreter changes, the runtime is reinstalled or QuPath exits.

When `TIAToolbox.train(request, listener)` runs, the sidecar converts
project GeoJSON to annotation stores, samples labelled
patches, then calls `listener.confirmTraining(previewJson)`. The default
implementation accepts the sample for unattended scripts. Listeners can
opt in to thumbnail data by returning true from `wantsTrainingExamples()`.
Returning false from the confirmation callback
stops before fitting. After approval the prepared dataset goes directly to
the TIAToolbox trainer with a `ModelExport`.

When two area annotations cover the same pixel, TIAToolbox gives the smaller
area priority. It breaks equal-area ties by annotation key. The extension uses
QuPath object IDs for these keys, with a position suffix to distinguish repeated
or missing IDs. This keeps mask targets consistent across imports of the same data.

For inference, the sidecar runs the matching TIAToolbox engine. For semantic
segmentation it averages overlapping probabilities in strips and writes a
temporary label map. QuPath traces each class across the whole prediction grid.
Other engines return GeoJSON. Java tags imported objects
with `tiatoolbox.model` and `tiatoolbox.run` in
QuPath object metadata. Use `InferenceTarget.forProject(gui, project, entry)`
as in the batch script to check open viewers and save the results.


### Repository layout

```
.
├── build.gradle.kts                         # Java/Gradle build
├── settings.gradle.kts
├── gradle/                                  # Gradle wrapper
├── src/main/
│   ├── java/qupath/ext/tiatoolbox/
│   │   ├── TIAToolboxExtension.java         # entry point: menus + script templates
│   │   ├── TIAToolbox.java                  # public scripting API (builder) + shared run() path
│   │   ├── core/                            # bridge, wire format, and import logic
│   │   │   ├── BridgeManager.java           # owns the Py4J ClientServer + Python subprocess
│   │   │   ├── PythonLauncher.java          # spawns `python -m qupath_tiatoolbox`
│   │   │   ├── TiaRunner.java               # Java view of the Python TIATask interface
│   │   │   ├── InferenceRequest.java        # JSON sent to Python
│   │   │   ├── InferenceResponse.java       # JSON returned by Python
│   │   │   ├── TrainingRequest.java         # slides, classes and training settings
│   │   │   ├── TrainingResponse.java        # exported model and sample counts
│   │   │   ├── ProgressListener.java        # status / heartbeat callbacks (Python → Java)
│   │   │   └── ResultImporter.java          # GeoJSON → QuPath hierarchy, reapplies PathClass
│   │   ├── install/                         # uv-managed runtime installation
│   │   │   ├── RuntimeInstaller.java         # extracts uv/sidecar and runs `uv sync`
│   │   │   └── RuntimePaths.java             # resolves runtime paths under the QuPath user dir
│   │   └── ui/                              # JavaFX dialog (scope radios, model picker, progress)
│   │       ├── RuntimeInstallCommand.java
│   │       ├── RuntimeInstallController.java
│   │       ├── TIACommand.java
│   │       ├── TIAController.java
│   │       ├── InferenceTarget.java          # current image and project batch imports
│   │       ├── TrainingCommand.java
│   │       ├── TrainingController.java
│   │       ├── TrainingProject.java          # class scan and annotation export
│   │       ├── TrainingPlan.java             # class mapping and split validation
│   │       ├── TrainingPreview.java          # sampled data review
│   │       ├── TrainingHistory.java          # live and saved epoch metrics
│   │       ├── TrainedModelInfo.java
│   │       ├── TIAPrefs.java
│   │       └── ModelInfo.java
│   └── resources/
│       ├── META-INF/services/qupath.lib.gui.extensions.QuPathExtension
│       └── qupath/ext/tiatoolbox/
│           ├── scripts/                      # Groovy script templates
│           │   ├── PatchClassification.groovy
│           │   ├── NucleusSegmentation.groovy
│           │   └── BatchProcessProject.groovy
│           └── ui/{tiatoolbox_control.fxml, training.fxml, runtime_install.fxml, strings.properties, models.json}
├── runtime/
│   └── pyproject.toml                       # uv-managed runtime environment
└── python/
    ├── pyproject.toml                       # qupath-tiatoolbox package
    └── src/qupath_tiatoolbox/
        ├── __init__.py
        ├── __main__.py                      # python -m qupath_tiatoolbox
        ├── bridge.py                        # Py4J ClientServer entry point
        ├── compact_unet.py                  # inference-only centre crop
        ├── runners.py                       # engine dispatch
        ├── semantic.py                      # merge overlapping tiles and export semantic labels
        ├── training.py                      # sampling, training and model export
        └── training_preview.py              # coverage and in-memory patch examples
```

### Wire protocol

The Java side sends JSON requests to the Python sidecar over Py4J.

**Training** uses
[`TrainingRequest`](src/main/java/qupath/ext/tiatoolbox/core/TrainingRequest.java)
and [`TrainingResponse`](src/main/java/qupath/ext/tiatoolbox/core/TrainingResponse.java).
The dialog groups related settings when constructing `TrainingRequest.Options`.
Scripts can still use the existing constructors and the JSON options remain flat.
The short constructor also defaults to Light. To disable augmentation in a
script, use `new Options.Augmentation("none", 0)` with the grouped constructor
or set `"augmentation": "none"` in the JSON options.
The response contains the model location, sample counts and selected checkpoint
summary. Both live and reopened results read epoch metrics from `history.json`
and the checkpoint summary from `training_config.json` in the run folder.

**Inference** uses
[`InferenceRequest.java`](src/main/java/qupath/ext/tiatoolbox/core/InferenceRequest.java)
and
[`InferenceResponse.java`](src/main/java/qupath/ext/tiatoolbox/core/InferenceResponse.java)
on the Java side and `runners.run_engine` on the Python side.
For trained models, `artifact_path` points to the run directory or YAML file.
The sidecar calls `load_trained_model` and selects the engine from the exported
IO configuration. The `engine`, `model` and `classes` fields are optional in this case.

```jsonc
// request: Java → Python
{
  "engine":      "patch_predictor",       // also: "semantic_segmentor", "multi_task_segmentor", "nucleus_detector"
  "model":       "resnet18-kather100k",   // any model accepted by the engine
  "wsi_path":    "/abs/path/to/slide.svs",
  "save_dir":    "/tmp/tia-{uuid}",       // staging directory for one image
  "selection":   null,                    // optional WKT geometry in full-slide pixels
  "native_export": true,                  // semantic models return metadata for labels.bin
  "device":      "auto",                  // "auto" | "cpu" | "cuda" | "mps"
  "batch_size":  8,
  "num_workers": -1,                     // -1: workers only for large images
  "classes":     ["Tumor", "Stroma", "Immune cells", "..."],
                                          // remaps numeric labels to QuPath class names
  "mpp":         [0.25, 0.25]             // QuPath's pixel size, used only if the file has none
}

// response: Python → Java
{ "status": "ok",    "geojson": ["/tmp/tia-{uuid}/0.geojson"] }
{ "status": "ok",    "geojson": [], "raster": { "width": 128, "height": 128, "bytes": 1,
  "x": 0, "y": 0, "scale_x": 4, "scale_y": 4, "classes": { "1": "Tumour" } } }
{ "status": "error", "message": "...", "trace": "..." }
```

Training and inference both report progress through the Java `ProgressListener`.

- `onStatus(String)` reports milestones such as sampling, completed epochs
  and GeoJSON export.
- `onHeartbeat(int elapsedSeconds)` reports elapsed time roughly every two seconds.
- `isCancelled()` requests a stop when it returns true.

For batch runs, Java processes one `InferenceTarget` at a time with a separate
`save_dir` per image.

## Current limitations

- Selected-area inference applies to the current image only.
- The slide(s) must have a real file path on disk.
- Only one inference run at a time per QuPath instance.

## License

See [LICENSE](LICENSE).
