package qupath.ext.tiatoolbox.core;

import com.google.gson.Gson;

import java.util.List;
import java.util.Map;

/** Wire format sent from Java to Python for project training. */
public record TrainingRequest(
        String task_type,
        List<Slide> slides,
        List<String> classes,
        Map<String, Integer> class_mapping,
        ModelSpec model,
        Options options,
        String output_dir
) {
    private static final Gson GSON = new Gson();

    public String toJson() {
        return GSON.toJson(this);
    }

    /**
     * @param mpp QuPath's pixel width and height in microns, or null. Python uses it
     *            only for files that record no pixel size, such as PNG or JPEG tiles.
     */
    public record Slide(
            String name,
            String wsi_path,
            String geojson_path,
            String split,
            double origin_x,
            double origin_y,
            List<Double> mpp
    ) {
        /** Earlier signature, without a pixel size. */
        public Slide(String name, String wsi_path, String geojson_path, String split,
                     double origin_x, double origin_y) {
            this(name, wsi_path, geojson_path, split, origin_x, origin_y, null);
        }
    }

    public record ModelSpec(
            String model_type,
            String backbone,
            boolean pretrained
    ) {}

    public record Options(
            String device,
            int epochs,
            int batch_size,
            double learning_rate,
            int patch_size,
            int stride,
            double mpp,
            double validation_fraction,
            int max_patches_per_class_slide,
            int seed,
            double min_mask_ratio,
            int log_every_n_steps,
            String split_metadata_key,
            boolean ignore_unlabelled,
            String sampling,
            double min_fraction,
            int samples_per_epoch,
            String augmentation,
            int jitter,
            String optimizer,
            double weight_decay,
            String scheduler,
            String monitor,
            int num_workers,
            int inference_margin,
            String group_metadata_key,
            boolean include_predictions
    ) {
        public record Run(String device, int epochs, int batchSize, int seed, int workers, int logEveryNSteps) {}
        public record Patches(int size, int stride, double mpp, int inferenceMargin) {}
        public record Validation(double fraction, String splitKey, String groupKey) {}
        public record Labels(boolean ignoreUnlabelled, boolean includePredictions) {}
        public record Sampling(String mode, int maxPerClassSlide, double minMaskRatio,
                               double minFraction, int samplesPerEpoch) {}
        public record Augmentation(String mode, int jitter) {}
        public record Optimization(String optimizer, double learningRate, double weightDecay,
                                   String scheduler, String monitor) {}

        /** Group related choices at the call site while keeping the flat JSON and script constructors. */
        public Options(Run run, Patches patches, Validation validation, Labels labels, Sampling sampling,
                       Augmentation augmentation, Optimization optimization) {
            this(run.device, run.epochs, run.batchSize, optimization.learningRate,
                    patches.size, patches.stride, patches.mpp, validation.fraction,
                    sampling.maxPerClassSlide, run.seed, sampling.minMaskRatio, run.logEveryNSteps,
                    validation.splitKey, labels.ignoreUnlabelled, sampling.mode,
                    sampling.minFraction, sampling.samplesPerEpoch, augmentation.mode, augmentation.jitter,
                    optimization.optimizer, optimization.weightDecay, optimization.scheduler, optimization.monitor,
                    run.workers, patches.inferenceMargin, validation.groupKey, labels.includePredictions);
        }

        /** Original script signature with the current defaults for omitted settings. */
        public Options(String device, int epochs, int batchSize, double learningRate,
                       int patchSize, int stride, double mpp, double validationFraction,
                       int maxPatchesPerClassSlide, int seed, double minMaskRatio, int logEveryNSteps) {
            this(new Run(device, epochs, batchSize, seed, 4, logEveryNSteps),
                    new Patches(patchSize, stride, mpp, 0),
                    new Validation(validationFraction, "", ""), new Labels(false, false),
                    new Sampling("capped", maxPatchesPerClassSlide, minMaskRatio, 0.0, 384),
                    new Augmentation("light", 0),
                    new Optimization("adam", learningRate, 0.0, "none", "loss"));
        }
    }
}
