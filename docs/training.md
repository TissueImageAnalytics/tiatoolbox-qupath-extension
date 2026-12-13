# Train a model in QuPath

After [setting up the extension](../README.md#installation), open a QuPath
project. Check that your images are stored locally and have a pixel size
set. Draw area annotations, assign classes and save your changes.

## Choose what to predict

Open **Extensions → TIAToolbox → Train model…** and select a task.

| Task | What the model predicts | What to annotate |
|---|---|---|
| **Patch classification** | One class per square patch | Mark examples of at least two classes. By default, one class must cover at least half the patch. |
| **Semantic segmentation** | One class per pixel | Outline the regions you want the model to recognise. |

Choose your classes under **Annotations to use**. If you edit annotations,
save and click **Refresh**. The extension excludes its own predictions by default.

### When to use Background

If you’ve outlined a few examples of tumour and stroma, leave **Treat
unannotated pixels as Background** unchecked. With two or more classes
selected, segmentation ignores unannotated pixels by default.

Tick the box only if you’ve marked every example of the selected classes
in the sampled patches. **With one class selected, Background is automatic.**
If you outline one tumour region but miss another in the same patch, the
model learns to treat the missed region as Background.

## Set aside validation images

Under **Sampling and validation**, choose which images to hold back so you
can see how well the model performs on images it hasn’t trained on.

- **Random split** holds out 20% of images by default. For a single image,
  set **Validation (%)** to `0` and check predictions on separate images later.
- If several slides come from the same patient, choose the patient ID field
  under **Keep together by** so all their slides stay in one set.

If you’ve used **Classify → Training images → Split project train/validation/test…**
in QuPath, click **Refresh** and check that **Split defined by** shows
**Train/Validation/Test type**. Switching to **Random split** can bring test
images back into training.

For a custom split, use an image metadata field with values `Train` and
`Validation` (or `Val`). Use `Test` or `None` to exclude images. Click
**Refresh** and select the field under **Split defined by**.

## Review the patches

The defaults are 256 × 256 pixels at 0.5 µm/px, 10 epochs and light
augmentation. Click **Review data…**, select a class and toggle **Show overlay**
to compare the cyan highlight with the tissue.

- **Too few patches?** Try a smaller patch size or annotate larger areas.
  For classification, **Mean cover** shows how much of each patch its
  assigned class covers on average.
- **Uneven class counts?** Try **Balance classes** to favour patches where a rare
  class covers the largest area. For segmentation, also check **Pixel share**.
  A class can appear in many patches but cover few pixels.

Choose **Back to setup** to adjust the settings or **Start training** when
you’re ready. Training continues if you close the window. Reopen it to
check progress or cancel.

## Use the saved model

The **Results** tab updates after each epoch. By default, the extension saves the
model with the lowest validation loss for classification or the highest
validation Dice score for segmentation. Without validation it uses the
lowest training loss.

Choose **Run this model…** to try the saved model on the current image.
To use it later, open **Run TIAToolbox…**, select **Use a trained TIAToolbox model**
and choose the run folder under `<project>/tiatoolbox-training/`.
Keep `model_config.yaml` and `best_model_weights.pth` together if you move it.
Use **Train model… → Open run…** to revisit the graphs.
