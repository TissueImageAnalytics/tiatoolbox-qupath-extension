package qupath.ext.tiatoolbox;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import qupath.ext.tiatoolbox.core.BridgeManager;
import qupath.ext.tiatoolbox.core.ImageServerCoordinates;
import qupath.ext.tiatoolbox.core.InferenceRequest;
import qupath.ext.tiatoolbox.core.InferenceResponse;
import qupath.ext.tiatoolbox.core.ProgressListener;
import qupath.ext.tiatoolbox.core.ResultImporter;
import qupath.ext.tiatoolbox.core.SemanticRegions;
import qupath.ext.tiatoolbox.core.TiaRunner;
import qupath.ext.tiatoolbox.core.TrainingRequest;
import qupath.ext.tiatoolbox.core.TrainingResponse;
import qupath.ext.tiatoolbox.install.RuntimePaths;
import qupath.ext.tiatoolbox.ui.ModelInfo;
import qupath.ext.tiatoolbox.ui.TIAPrefs;
import qupath.ext.tiatoolbox.ui.TrainedModelInfo;
import qupath.lib.images.ImageData;
import qupath.lib.scripting.QP;
import qupath.lib.objects.PathObject;
import qupath.lib.roi.GeometryTools;
import qupath.lib.roi.RoiTools;
import qupath.lib.roi.interfaces.ROI;
import org.locationtech.jts.geom.prep.PreparedGeometry;
import org.locationtech.jts.geom.prep.PreparedGeometryFactory;
import org.locationtech.jts.geom.util.AffineTransformation;

import java.awt.image.BufferedImage;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.LocalDateTime;
import java.time.format.DateTimeFormatter;
import java.nio.file.FileAlreadyExistsException;
import java.util.List;
import java.util.Collection;
import java.util.Comparator;
import java.util.concurrent.CancellationException;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.locks.ReentrantLock;

import static qupath.ext.tiatoolbox.core.ProgressListener.checkCancelled;

/**
 * Public scripting API for the TIAToolbox QuPath extension.
 *
 * <p>This is the single entry point used by both the GUI dialog and Groovy
 * scripts; both code paths build a {@link TIAToolbox} via {@link #builder()}
 * and call one of the {@code run(...)} methods. The Python sidecar is owned
 * as a JVM-wide singleton — first call starts it, subsequent calls reuse it,
 * a shutdown hook tears it down on JVM exit.
 *
 * <h3>Example (Groovy)</h3>
 * <pre>{@code
 * import qupath.ext.tiatoolbox.TIAToolbox
 *
 * TIAToolbox.builder()
 *     .model("resnet18-kather100k")
 *     .device("auto")
 *     .batchSize(8)
 *     .build()
 *     .run()                          // active image in the current viewer
 * }</pre>
 */
public final class TIAToolbox {

    private static final Logger logger = LoggerFactory.getLogger(TIAToolbox.class);

    // -- Bridge singleton -----------------------------------------------------

    // One Python process. Hold this lock from interpreter selection through the
    // response, so neither another executable nor a reinstall can replace it.
    private static final ReentrantLock RUNTIME = new ReentrantLock(true);
    private static volatile BridgeManager bridge;
    private static boolean shutdownHookRegistered;
    private static volatile boolean installing;

    /** Close the idle sidecar, waiting for any active call to finish. */
    public static void closeBridge() {
        RUNTIME.lock();
        try {
            if (bridge != null) {
                bridge.close();
                bridge = null;
            }
        } finally {
            RUNTIME.unlock();
        }
    }

    public interface RuntimeInstallGuard extends AutoCloseable {
        @Override void close();
    }

    /** Reserve the runtime for installation, without interrupting someone else's job. */
    public static RuntimeInstallGuard beginRuntimeInstall() {
        if (RUNTIME.isHeldByCurrentThread() || !RUNTIME.tryLock()) {
            throw new IllegalStateException("TIAToolbox is busy. Finish the current run or installation first.");
        }
        try {
            closeBridge();
            installing = true;
            return () -> {
                installing = false;
                RUNTIME.unlock();
            };
        } catch (RuntimeException e) {
            RUNTIME.unlock();
            throw e;
        }
    }

    private static void reserveRuntime(ProgressListener listener) {
        try {
            do {
                checkCancelled(listener);
                if (installing) throw new IllegalStateException("Wait for the Python runtime installation to finish.");
            } while (!RUNTIME.tryLock(200, TimeUnit.MILLISECONDS));
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            throw new CancellationException("TIAToolbox run cancelled.");
        }
    }

    private static BridgeManager runtime(Path pythonExe) {
        if (bridge != null && !pythonExe.equals(bridge.pythonExe())) closeBridge();
        if (bridge == null) {
            bridge = new BridgeManager(pythonExe);
            registerShutdownHookOnce();
        }
        return bridge;
    }

    private static void registerShutdownHookOnce() {
        if (shutdownHookRegistered) return;
        // At JVM shutdown a training callback may be waiting for a JavaFX
        // dialog that can no longer run. Do not wait for its runtime lock.
        Runtime.getRuntime().addShutdownHook(new Thread(() -> {
            var current = bridge;
            if (current != null) current.close();
        }, "tiatoolbox-bridge-shutdown"));
        shutdownHookRegistered = true;
    }

    // -- Public factories -----------------------------------------------------

    /** Builder for a configured {@link TIAToolbox} runner. */
    public static Builder builder() {
        return new Builder();
    }

    /** The curated model list bundled with the extension. */
    public static List<ModelInfo> getModels() {
        return ModelInfo.loadBundled();
    }

    // -- Builder --------------------------------------------------------------

    public static final class Builder {
        private String model;
        private String engine;
        private String device = TIAPrefs.device.get();
        private int batchSize = TIAPrefs.batchSize.get();
        private int numWorkers = -1;
        private List<String> classes;
        private String pythonExecutable;
        private String artifactPath;
        private boolean autoGetMask = true;
        private List<ROI> areas = List.of();
        private SemanticRegions.Options regions = new SemanticRegions.Options(0, 0, false);

        private Builder() {}

        /**
         * Pretrained tiatoolbox model name (e.g. {@code resnet18-kather100k}).
         * If the name appears in the extension's bundled {@code models.json},
         * the engine and class labels are auto-filled.
         */
        public Builder model(String name) {
            this.model = name;
            for (var info : getModels()) {
                if (info.name().equals(name)) {
                    this.engine = info.engine();
                    this.classes = info.classes();
                    break;
                }
            }
            return this;
        }

        /**
         * Tiatoolbox engine key — one of {@code patch_predictor},
         * {@code semantic_segmentor}, {@code multi_task_segmentor},
         * {@code nucleus_detector}. Only required for models that aren't in
         * {@code models.json}.
         */
        public Builder engine(String engine) { this.engine = engine; return this; }

        /**
         * Inference device: {@code "auto"} (a supported NVIDIA GPU, then Apple's MPS,
         * then the CPU), {@code "cpu"}, {@code "cuda"} or {@code "mps"}.
         */
        public Builder device(String device) { this.device = device; return this; }

        public Builder batchSize(int batchSize) { this.batchSize = batchSize; return this; }

        /**
         * Data loader worker processes; 0 reads tiles in the main Python process.
         * The default, -1, lets Python choose: up to four workers for whole slides,
         * where reading tiles is the bottleneck (twice as fast in a test), and none
         * for smaller images, where starting workers takes longer than it saves.
         */
        public Builder numWorkers(int numWorkers) { this.numWorkers = numWorkers; return this; }

        /** Whether WSI-mode inference should auto-generate a tissue mask. */
        public Builder autoGetMask(boolean autoGetMask) {
            this.autoGetMask = autoGetMask;
            return this;
        }

        /** Snapshot this image's selected areas. An empty or unsupported selection never runs the whole slide. */
        public Builder selectedAnnotations(Collection<? extends PathObject> annotations) {
            if (annotations.isEmpty() || annotations.stream().anyMatch(a -> !a.isAnnotation() || !a.hasROI()
                    || !a.getROI().isArea() || a.getROI().isEmpty()
                    || a.getROI().getZ() != 0 || a.getROI().getT() != 0))
                throw new IllegalArgumentException("Select one or more area annotations on the first image plane.");
            areas = annotations.stream().map(PathObject::getROI).toList();
            return this;
        }

        /** Minimum region and hole areas in square microns, and whether to group regions by class. */
        public Builder segmentationRegions(double minArea, double minHoleArea, boolean merge) {
            regions = new SemanticRegions.Options(minArea, minHoleArea, merge);
            return this;
        }

        /** Override the human-readable label list for the model's classes. */
        public Builder classes(List<String> classes) { this.classes = classes; return this; }

        /** Use a TIAToolbox training directory or its model_config.yaml file. */
        public Builder artifactPath(String artifactPath) {
            this.artifactPath = artifactPath;
            if (artifactPath != null && !artifactPath.isBlank()) {
                // The exported IO configuration selects the engine and class labels.
                this.engine = null;
                this.classes = null;
                this.model = artifactRunName(artifactPath);
            }
            return this;
        }

        private static String artifactRunName(String artifactPath) {
            try {
                var path = Path.of(artifactPath.trim());
                var fileName = path.getFileName();
                if (fileName != null
                        && TrainedModelInfo.CONFIG_FILENAME.equals(fileName.toString())
                        && path.getParent() != null
                        && path.getParent().getFileName() != null) {
                    return path.getParent().getFileName().toString();
                }
                if (fileName != null && !fileName.toString().isBlank()) {
                    return fileName.toString();
                }
            } catch (RuntimeException ignored) {
                // Fall back to a generic name; validation happens before inference.
            }
            return "training-artifact";
        }

        /**
         * Override the bundled runtime Python. Most users should install the
         * runtime from the GUI and leave this unset.
         */
        public Builder pythonExecutable(String pythonExecutable) {
            this.pythonExecutable = pythonExecutable;
            return this;
        }

        public TIAToolbox build() {
            if ((model == null || model.isBlank()) && (artifactPath == null || artifactPath.isBlank()))
                throw new IllegalStateException("model is required");
            if ((artifactPath == null || artifactPath.isBlank()) && (engine == null || engine.isBlank()))
                throw new IllegalStateException(
                        "engine is required (use .model(<known>) or .engine(<name>))");
            return new TIAToolbox(this);
        }
    }

    // -- Instance state -------------------------------------------------------

    private static final DateTimeFormatter RUN_DIR_TIMESTAMP =
            DateTimeFormatter.ofPattern("yyyyMMdd-HHmmss");

    private final String model;
    private final String engine;
    private final String device;
    private final int batchSize;
    private final int numWorkers;
    private final List<String> classes;
    private final String pythonExecutableOverride;
    private final String artifactPath;
    private final boolean autoGetMask;
    private final List<ROI> areas;
    private final SemanticRegions.Options regions;

    /** This run's output folder, created lazily on the first {@code run(...)}. */
    private Path runResultsDir;
    private boolean published;
    private int imageIndex;

    private TIAToolbox(Builder b) {
        this.model = b.model;
        this.engine = b.engine;
        this.device = b.device;
        this.batchSize = b.batchSize;
        this.numWorkers = b.numWorkers;
        this.classes = b.classes;
        this.pythonExecutableOverride = b.pythonExecutable;
        this.artifactPath = b.artifactPath;
        this.autoGetMask = b.autoGetMask;
        this.areas = b.areas;
        this.regions = b.regions;
    }

    // -- Run entry points -----------------------------------------------------

    /** Run on the active viewer's image. Returns the number of objects added. */
    public int run() {
        var imageData = QP.getCurrentImageData();
        if (imageData == null)
            throw new IllegalStateException("No image is open in the active viewer.");
        return run(imageData);
    }

    /** Run on the given image. Returns the number of objects added. */
    public int run(ImageData<BufferedImage> imageData) {
        return run(imageData, NoOpListener.INSTANCE);
    }

    /**
     * Run on the given image, reporting progress through {@code listener}.
     * Used by the GUI to bridge progress events to the JavaFX status label.
     */
    public int run(ImageData<BufferedImage> imageData, ProgressListener listener) {
        var objects = predict(imageData, listener);
        checkCancelled(listener);
        return ResultImporter.addPredictions(imageData, objects);
    }

    /** Run and parse predictions without touching the hierarchy until the caller is ready to commit. */
    public List<PathObject> predict(ImageData<BufferedImage> imageData, ProgressListener listener) {
        return predictWithStats(imageData, listener).objects();
    }

    /** Objects ready for import, with separate counts for export repairs and image clipping. */
    public record Predictions(List<PathObject> objects, int clipped, int outside,
                              InferenceResponse.Geometry geometry) {}

    public Predictions predictWithStats(ImageData<BufferedImage> imageData, ProgressListener listener) {
        if (imageData == null) throw new IllegalArgumentException("imageData must not be null");
        var server = imageData.getServer();
        var region = ImageServerCoordinates.displayRegionInFullSlideCoordinates(server);
        var wsiPath = ImageServerCoordinates.sourcePath(server);
        if (wsiPath == null) throw new IllegalStateException("Image has no file path on disk; cannot run inference.");

        checkCancelled(listener);
        var selection = selection(region);
        var mpp = ImageServerCoordinates.pixelSizeMicrons(server);
        double pixelArea = regions.pixelArea(mpp);
        reserveRuntime(listener);
        Path staging = null;
        try {
            checkCancelled(listener);
            var saveDir = imageSaveDir(wsiPath);
            // Only publish a complete image. A cancelled job can leave partial JSON,
            // loader caches or a large label map, even after forced termination.
            staging = Files.createTempDirectory(runResultsDir, ".working-");
            var raw = staging.resolve("engine");
            var wkt = selection == null ? null : AffineTransformation.translationInstance(region.x(), region.y())
                    .transform(selection.getGeometry()).toText();
            var request = new InferenceRequest(engine, model, wsiPath.toAbsolutePath().toString(),
                    raw.toAbsolutePath().toString(), device, batchSize, numWorkers, classes,
                    artifactPath, autoGetMask, visibleBoundsFor(region), mpp, wkt, true);

            var response = InferenceResponse.fromJson(runtime(resolvePythonExe()).runInference(request.toJson(), listener));
            checkCancelled(listener);
            if (!response.ok()) {
                if (response.trace() != null) logger.error("Inference failed: {}", response.trace());
                throw new RuntimeException(response.message() == null ? "Inference failed" : response.message());
            }
            var run = runResultsDir.getFileName().toString();
            Predictions predictions;
            if (response.raster() != null) {
                predictions = SemanticRegions.trace(raw.resolve("labels.bin"), response.raster(), regions,
                        pixelArea, region, selection, model, run, listener);
            } else {
                listener.onStatus("Reading predictions and checking image bounds…");
                var result = ResultImporter.readPredictionsWithStats(imageData, response.geojson(), model,
                        run, selection, listener);
                predictions = new Predictions(result.objects(), result.clipped(), result.dropped(), response.geometry());
            }
            Path ready = raw;
            if (response.raster() != null || selection != null) {
                ready = Files.createDirectory(staging.resolve("results"));
                ResultImporter.writePredictions(ready.resolve("predictions.geojson"), predictions.objects(), region, listener);
            }
            checkCancelled(listener);
            Files.move(ready, saveDir);
            published = true;
            logger.info("Predictions for {}: {} ready for import, {} clipped, {} outside image",
                    wsiPath.getFileName(), predictions.objects().size(), predictions.clipped(), predictions.outside());
            return predictions;
        } catch (RuntimeException e) {
            throw e;
        } catch (Exception e) {
            checkCancelled(listener);
            throw new RuntimeException(e);
        } finally {
            try {
                if (staging != null) cleanStaging(staging);
            } finally {
                RUNTIME.unlock();
            }
        }
    }

    private PreparedGeometry selection(ImageServerCoordinates.DisplayRegion region) {
        if (areas.isEmpty()) return null;
        var area = GeometryTools.ensurePolygonal(GeometryTools.constrainToBounds(
                RoiTools.union(areas).getGeometry(), 0, 0, region.width(), region.height()));
        if (!area.isValid() || area.getArea() <= 0)
            throw new IllegalArgumentException("Select valid area annotations inside the image.");
        return PreparedGeometryFactory.prepare(area);
    }

    private void cleanStaging(Path staging) {
        try {
            try (var paths = Files.walk(staging)) {
                for (var path : paths.sorted(Comparator.reverseOrder()).toList()) Files.deleteIfExists(path);
            }
            if (!published) {
                Files.deleteIfExists(runResultsDir);
                runResultsDir = null;
            }
        } catch (IOException | java.io.UncheckedIOException e) {
            logger.warn("Could not remove temporary inference files in {}", staging, e);
        }
    }

    // -- Results location -----------------------------------------------------

    /**
     * The folder this runner writes its outputs into, or {@code null} if it has
     * not run yet. One folder per runner (i.e. per run); each image lands in a
     * subfolder named after the slide.
     */
    public Path resultsDir() {
        return runResultsDir;
    }

    /**
     * Resolve a per-image output subfolder under this run's results folder,
     * creating the parent run folder on first use. Each image gets its own
     * subfolder so a batch never clobbers earlier results.
     */
    private synchronized Path imageSaveDir(Path wsiPath) {
        if (runResultsDir == null) {
            var stamp = LocalDateTime.now().format(RUN_DIR_TIMESTAMP);
            var root = resultsRoot();
            var name = "tiatoolbox_" + sanitize(model) + "_" + stamp;
            try {
                Files.createDirectories(root);
                for (int i = 1; ; i++) {
                    try {
                        runResultsDir = Files.createDirectory(root.resolve(i == 1 ? name : name + "_" + i));
                        break;
                    } catch (FileAlreadyExistsException ignored) {
                        // Another run started within this second.
                    }
                }
            } catch (IOException e) {
                throw new RuntimeException("Failed to create results directory under " + root, e);
            }
        }
        // A numeric prefix also disambiguates names on case-insensitive storage.
        return runResultsDir.resolve(++imageIndex + "-" + sanitize(stemOf(wsiPath)));
    }

    /**
     * Store results with the active project when one is open; otherwise fall
     * back to the QuPath user directory for isolated slides and scripts.
     */
    private static Path resultsRoot() {
        try {
            var project = QP.getProject();
            if (project != null && project.getPath() != null) {
                var projectPath = project.getPath();
                var base = Files.isDirectory(projectPath) ? projectPath : projectPath.getParent();
                if (base != null) {
                    return base.resolve(RuntimePaths.RESULTS_DIR_NAME);
                }
            }
        } catch (RuntimeException e) {
            logger.debug("Could not resolve project results directory; using user results directory", e);
        }
        return RuntimePaths.resultsRoot();
    }

    /** Filename stem (drops the final extension), matching tiatoolbox's naming. */
    private static String stemOf(Path wsiPath) {
        var name = wsiPath.getFileName().toString();
        int dot = name.lastIndexOf('.');
        return dot > 0 ? name.substring(0, dot) : name;
    }

    /** Make a string safe to use as a folder name across platforms. */
    private static String sanitize(String s) {
        var cleaned = s.replaceAll("[^A-Za-z0-9._-]", "_");
        return cleaned.isBlank() ? "output" : cleaned;
    }

    // -- Helpers --------------------------------------------------------------

    private static InferenceRequest.VisibleBounds visibleBoundsFor(ImageServerCoordinates.DisplayRegion region) {
        if (!region.bounded()) {
            return null;
        }
        return new InferenceRequest.VisibleBounds(
                region.x(),
                region.y(),
                region.width(),
                region.height());
    }

    private Path resolvePythonExe() {
        if (pythonExecutableOverride != null && !pythonExecutableOverride.isBlank()) {
            return Path.of(pythonExecutableOverride);
        }
        var p = RuntimePaths.installedPython();
        if (p == null)
            throw new IllegalStateException(
                    "Install or update the Python runtime using Extensions → TIAToolbox → "
                            + "Install Python runtime…");
        return p;
    }

    // Guard admission separately from RUNTIME. Cancellation must reach Python
    // during a blocking call, and a second training request must never queue.
    private static final Object TRAINING = new Object();
    private static ProgressListener trainingOwner;
    private static TiaRunner activeTrainer;

    /** Run a project training request through the shared Python sidecar. */
    public static TrainingResponse train(TrainingRequest request, ProgressListener listener) {
        if (listener == null) listener = NoOpListener.INSTANCE;
        synchronized (TRAINING) {
            if (trainingOwner != null) throw new IllegalStateException("A training run is already in progress.");
            trainingOwner = listener;
        }
        try {
            reserveRuntime(listener);
            try {
                var python = RuntimePaths.installedPython();
                if (python == null) throw new IllegalStateException(
                        "Install or update the Python runtime using Extensions → TIAToolbox → Install Python runtime…");
                var runner = runtime(python).runner();
                synchronized (TRAINING) {
                    checkCancelled(listener);
                    activeTrainer = runner;
                }
                var response = TrainingResponse.fromJson(runner.runTraining(request.toJson(), listener));
                checkCancelled(listener);
                if (!response.ok()) {
                    throw new RuntimeException(response.message() == null ? "Training failed" : response.message());
                }
                return response;
            } finally {
                synchronized (TRAINING) { activeTrainer = null; }
                RUNTIME.unlock();
            }
        } catch (RuntimeException e) {
            throw e;
        } catch (Exception e) {
            throw new RuntimeException(e);
        } finally {
            synchronized (TRAINING) { trainingOwner = null; }
        }
    }

    /** Request best-effort cancellation of active training from a script. */
    public static void cancelTraining() {
        cancelTraining(null);
    }

    /** A delayed stop from a dialog must never affect the next run. */
    public static void cancelTraining(ProgressListener owner) {
        synchronized (TRAINING) {
            if (activeTrainer == null || (owner != null && trainingOwner != owner)) return;
            try {
                activeTrainer.cancelTraining();
            } catch (Exception e) {
                logger.debug("cancelTraining failed", e);
            }
        }
    }

    private static final class NoOpListener implements ProgressListener {
        static final NoOpListener INSTANCE = new NoOpListener();
        @Override public void onStatus(String message) { }
        @Override public void onHeartbeat(int elapsedSeconds) { }
    }
}
