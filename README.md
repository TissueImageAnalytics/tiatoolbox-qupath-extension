# tiatoolbox-qupath-extension

A QuPath extension for running and training
[TIAToolbox](https://github.com/TissueImageAnalytics/tiatoolbox) models.
Use the QuPath menus or Groovy scripts to classify tissue, segment regions
and detect nuclei. TIAToolbox runs locally in Python, and the extension
adds predictions to your image as QuPath annotations or detections.

## Requirements

- QuPath 0.7.0 or compatible.
- Windows or Linux on x86-64, or macOS 13+ on Apple Silicon.
- JDK 21+ only if you want to [build the extension](#developers-local-build).

## Installation

### Recommended (via the QuPath extension catalog)

1. In QuPath, open **Extensions → Manage extensions → Manage extension catalogs**.
2. Paste the TIA catalog URL and click **Add**.

   ```text
   https://github.com/TissueImageAnalytics/qupath-catalog
   ```

3. In **Manage extensions**, find **TIAToolbox QuPath extension** in the TIA
   catalog and click **Install**.
4. Restart QuPath.

### Python setup

Inside QuPath, click **Extensions → TIAToolbox → Install Python runtime…**
and press **Install**. The first installation can take several minutes.

The wizard sets up an isolated Python environment under your QuPath user
directory (`<QuPath user dir>/tiatoolbox-runtime/`) using
[uv](https://github.com/astral-sh/uv). It installs Python, TIAToolbox, and
the small `qupath-tiatoolbox` sidecar package that connects QuPath to
TIAToolbox.

To update the extension, click **Update** in **Manage extensions** and
restart QuPath. Open **Install Python runtime…** again and click
**Re-install**. You can also use **Re-install** if setup was interrupted.

## Usage

### Run a model

1. Open a local slide with a known pixel size, or open a QuPath project.
2. Choose **Extensions → TIAToolbox → Run TIAToolbox…**.
3. Search by task, tissue or model name. For a quick first run, try
   `efficientunet-tissue_mask` to outline tissue. To load your own model,
   select **Use a trained TIAToolbox model** and choose the run folder.
4. Leave **Device** on **auto** to use a compatible GPU when available
   and the CPU otherwise.
5. Under **Run on**, choose where to apply the model.
   - **Current image** — Run on the open image. Save the image data in
     QuPath to keep the predictions.
   - **Selected annotations** — Select one or more area annotations on the
     open image. Predictions are clipped to their outlines. Turn off
     **Restrict to tissue mask** to include the entire selection.
   - **All project images** — Save your edits first. The extension skips
     images with unsaved changes and saves results after each image.
6. Click **Run**. The first run of a pretrained model downloads its weights
   from Hugging Face. Click **Cancel** to stop. Completed images keep their
   results.

For semantic segmentation, use **Min region** to discard small fragments
and **Min hole** to fill small gaps. Leave both at zero to preserve all detail.

If you run the same model again on **Current image**, you can keep earlier
predictions or replace a previous run, including any edits to its predictions.
The other two options always keep earlier results, so repeating a run can
create duplicates.

### Train a model

Use **Extensions → TIAToolbox → Train model…** to train a patch classifier
or a semantic segmentation model from your own QuPath annotations.
The [training guide](docs/training.md) covers preparing examples, checking
the data and using the saved model.

### Scripting

Open **Extensions → TIAToolbox → Script templates** for three Groovy examples.

- **Patch classification** runs `resnet18-kather100k` on the current image.
- **Nucleus segmentation** runs `hovernet_fast-pannuke` on the current image.
- **Batch process project** runs a model on each project image and saves
  the results as it goes.

Here’s how to classify patches on the current image in a script.

```groovy
import qupath.ext.tiatoolbox.TIAToolbox

TIAToolbox.builder()
    .model("resnet18-kather100k")
    .device("auto")
    .batchSize(8)
    .build()
    .run()  // Returns the number of objects added
```

Add `.selectedAnnotations(getSelectedObjects())` before `.build()` to
restrict the run to selected areas. For batch scripts, use `run(ImageData)`
or `run(ImageData, ProgressListener)`. The
[scripting API](src/main/java/qupath/ext/tiatoolbox/TIAToolbox.java) uses the
managed Python environment unless you specify `.pythonExecutable(...)`.

### Models included

| Model | Engine | Output |
|-------|--------|--------|
| `resnet18-kather100k` | PatchPredictor | Patch-level colorectal tissue classification (9 classes). |
| `resnet18-pcam` | PatchPredictor | Binary lymph-node metastasis classification (tumor vs. negative). |
| `resnet34-idars-msi` | PatchPredictor | IDaRS microsatellite-instability biomarker prediction (MSS / MSI). |
| `fcn-tissue_mask` | SemanticSegmentor | Foreground tissue / background mask. |
| `efficientunet-tissue_mask` | SemanticSegmentor | Tissue mask at 8 µm/px. |
| `grandqc_tissue_detection` | SemanticSegmentor | Tissue mask at 10 µm/px. |
| `fcn_resnet50_unet-bcss` | SemanticSegmentor | Breast cancer tissue segmentation (5 classes). |
| `hovernet_fast-pannuke` | MultiTaskSegmentor | Nucleus outlines and types (PanNuke). |
| `hovernetplus-oed` | MultiTaskSegmentor | Nucleus outlines and epithelial layers (OED). |
| `KongNet_CoNIC_1` | NucleusDetector | KongNet 6-class nucleus point detection on colorectal H&E (CoNIC). |
| `KongNet_PanNuke_1` | NucleusDetector | KongNet 5-class nucleus point detection (PanNuke). |
| `KongNet_MONKEY_1` | NucleusDetector | KongNet immune-cell point detection on PAS-stained kidney biopsies (MONKEY challenge). |
| `KongNet_Det_MIDOG_1` | NucleusDetector | KongNet mitotic-figure point detection on H&E (MIDOG). |
| `KongNet_PUMA_T1_3` | NucleusDetector | KongNet 3-class point detection on melanoma H&E (PUMA Track 1). |
| `KongNet_PUMA_T2_3` | NucleusDetector | KongNet 10-class point detection on melanoma H&E (PUMA Track 2). |
| `mapde-conic` | NucleusDetector | MapDe single-class nucleus point detection (CoNIC). |
| `mapde-crchisto` | NucleusDetector | MapDe single-class nucleus point detection (CRCHisto). |

KongNet and MapDe mark points, which is useful for counting nuclei.
HoVerNet and HoVerNet+ outline individual nuclei. QuPath imports both points
and nucleus outlines as detections. Turn on **Show detections** to see them.
HoVerNet+ also adds epithelial layers as annotations.

The extension lists a selection of
[TIAToolbox pretrained models](https://github.com/TissueImageAnalytics/tiatoolbox/blob/v2.2.1/tiatoolbox/data/pretrained_model.yaml).
To change the list, edit
[`models.json`](src/main/resources/qupath/ext/tiatoolbox/ui/models.json)
and rebuild the JAR.

## Developers (local build)

### Build and install

Run `./gradlew clean jar` from the repository root to build
`build/libs/qupath-extension-tiatoolbox-<version>.jar`.

Remove any previous copy of the extension. Drag the JAR onto the QuPath
window or copy it to `<QuPath user dir>/extensions/`. You can find the
user directory under **Edit → Preferences → User directory**.
Restart QuPath and follow [Python setup](#python-setup).

Extension 0.7.0 uses [TIAToolbox 2.2.1](https://pypi.org/project/tiatoolbox/2.2.1/).
The [runtime template](runtime/pyproject.toml) sets the version for both
the installer and CI.

### Tests

Run `./gradlew test` for Java. To test the bundled Python runtime, use
[uv](https://github.com/astral-sh/uv) in Bash from the repository root.

```bash
./gradlew copyRuntimeTemplate copySidecarSources
mkdir -p build/test-runtime
cp -R build/generated/runtime/qupath/ext/tiatoolbox/runtime/{pyproject.toml,sidecar} build/test-runtime/
uv sync --project build/test-runtime
uv pip install --python build/test-runtime/.venv --group python/pyproject.toml:test
uv run --project build/test-runtime --no-sync python -I -X utf8 -m pytest python
```

### Architecture

The Java extension runs inside QuPath. It starts a local Python process
(the sidecar) on first use and communicates with it over
[Py4J](https://www.py4j.org/). Training, inference and Groovy scripts
reuse the sidecar until the Python interpreter changes, the runtime is
reinstalled or QuPath exits.

```text
┌─────────── QuPath (JVM) ───────────┐  Py4J   ┌────── Python sidecar ─────┐
│  TIAToolboxExtension (menus)       │         │  qupath_tiatoolbox        │
│  TIAToolbox (scripting API)        │ ◄─────► │    bridge.TIATask         │
│  TIAController (inference)         │         │    runners.run_engine     │
│  TrainingController (training)     │         │    training.run_training  │
│  BridgeManager (Python process)    │         │  TIAToolbox               │
└────────────────────────────────────┘         └───────────────────────────┘
```

For inference, Python reads the slide and returns predictions as GeoJSON
or a temporary label map. Java converts these into QuPath objects. For
training, Java exports the saved annotations and Python uses them to
sample patches, train the model and save it in the project.

### Repository layout

```text
.
├── build.gradle.kts                         # Gradle build
├── docs/training.md                         # Training guide
├── src/main/
│   ├── java/qupath/ext/tiatoolbox/
│   │   ├── TIAToolboxExtension.java         # Menus and script templates
│   │   ├── TIAToolbox.java                  # Scripting API
│   │   ├── core/                            # Python bridge and results
│   │   ├── install/                         # Runtime installer
│   │   └── ui/                              # JavaFX controllers
│   └── resources/qupath/ext/tiatoolbox/
│       ├── scripts/                         # Groovy examples
│       └── ui/                              # Dialogs, text and model list
├── runtime/pyproject.toml                   # Python runtime dependencies
└── python/src/qupath_tiatoolbox/
    ├── bridge.py                            # Py4J entry point
    ├── runners.py                           # Inference
    └── training.py                          # Training
```

### Wire protocol

Java and Python exchange JSON requests and responses over Py4J. See
[`InferenceRequest.java`](src/main/java/qupath/ext/tiatoolbox/core/InferenceRequest.java)
and [`TrainingRequest.java`](src/main/java/qupath/ext/tiatoolbox/core/TrainingRequest.java)
for the request fields. The sidecar uses
[`ProgressListener`](src/main/java/qupath/ext/tiatoolbox/core/ProgressListener.java)
to report progress and check for cancellation.

### Publishing a release

1. To have the workflow update the catalog, configure the Actions secret
   `CATALOG_TOKEN` with **Contents** read and write access to
   [qupath-catalog](https://github.com/TissueImageAnalytics/qupath-catalog).
   The token owner needs permission to push to its default branch. Without
   this secret, the release is published but the catalog update is skipped.
2. Set the same extension version in `build.gradle.kts`, both
   `pyproject.toml` files and `python/src/qupath_tiatoolbox/__init__.py`.
   Check the minimum QuPath version and catalog description in
   [strings.properties](src/main/resources/qupath/ext/tiatoolbox/ui/strings.properties).
3. Tag the reviewed commit on `main` and push the tag, for example
   `git tag v0.7.0` followed by `git push origin v0.7.0`.

The [release workflow](.github/workflows/release.yml) runs both test suites,
publishes the JAR and updates the catalog when the token is configured. If only
the catalog update fails, fix the issue and choose **Re-run failed jobs** in
Actions. Keep the published release and tag in place.

## Current limitations

- Images must be accessible as local files.
- **Selected annotations** is available only on the current image.
- Only one inference run can be active at a time per QuPath instance.
- Training on a Mac uses the CPU. Inference can use the Apple GPU.

## License

See [LICENSE](LICENSE).
