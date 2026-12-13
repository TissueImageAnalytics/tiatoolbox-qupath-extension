package qupath.ext.tiatoolbox.ui;

import javafx.application.Platform;
import qupath.ext.tiatoolbox.TIAToolbox;
import qupath.ext.tiatoolbox.core.ProgressListener;
import qupath.ext.tiatoolbox.core.ResultImporter;
import qupath.lib.gui.QuPathGUI;
import qupath.lib.images.ImageData;
import qupath.lib.objects.PathObject;
import qupath.lib.objects.PathObjectTools;
import qupath.lib.objects.classes.PathClass;
import qupath.lib.projects.Project;
import qupath.lib.projects.ProjectImageEntry;

import java.awt.image.BufferedImage;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.TreeMap;
import java.util.concurrent.Callable;
import java.util.concurrent.CancellationException;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.FutureTask;

/** An open image belongs to its viewer. Only close images we read ourselves. */
public final class InferenceTarget {
    private final QuPathGUI gui;
    private final Project<BufferedImage> project;
    private final ProjectImageEntry<BufferedImage> entry;
    private final ImageData<BufferedImage> current;
    private final List<PathObject> previous;

    private InferenceTarget(QuPathGUI gui, Project<BufferedImage> project,
                            ProjectImageEntry<BufferedImage> entry, ImageData<BufferedImage> current,
                            List<PathObject> previous) {
        this.gui = gui;
        this.project = project;
        this.entry = entry;
        this.current = current;
        this.previous = previous;
    }

    static InferenceTarget current(QuPathGUI gui, ImageData<BufferedImage> current, List<PathObject> previous) {
        return new InferenceTarget(gui, gui == null ? null : gui.getProject(), null, current, previous);
    }

    /** Offer only tagged runs for this model, never matching on class or geometry. */
    static Map<String, List<PathObject>> previousRuns(ImageData<BufferedImage> image, String model) {
        var runs = new TreeMap<String, List<PathObject>>();
        for (var obj : image.getHierarchy().getFlattenedObjectList(null)) {
            if (!obj.hasMetadata() || !model.equals(obj.getMetadata().get(ResultImporter.PREDICTION_KEY))) continue;
            var run = obj.getMetadata().get(ResultImporter.RUN_KEY);
            if (run != null && !run.isBlank())
                runs.computeIfAbsent(run, key -> new ArrayList<>()).add(obj);
        }
        return runs;
    }

    public static InferenceTarget forProject(QuPathGUI gui, Project<BufferedImage> project,
                                              ProjectImageEntry<BufferedImage> entry) {
        return new InferenceTarget(gui, project, entry, null, List.of());
    }

    String name() {
        return entry == null ? current.getServer().getMetadata().getName() : entry.getImageName();
    }

    /** Use stored metadata only. Opening project images would block the UI. */
    long estimatedTiles(TrainedModelInfo.TileGrid grid) {
        var builder = entry == null ? null : entry.getServerBuilder();
        if (builder == null) return 0;
        var meta = builder.getMetadata().orElse(null);
        if (meta == null || !meta.getPixelCalibration().hasPixelSizeMicrons()) return 0;
        var pixel = meta.getPixelCalibration();
        return grid.estimate(meta.getWidth() * pixel.getPixelWidthMicrons(),
                meta.getHeight() * pixel.getPixelHeightMicrons());
    }

    public int run(TIAToolbox runner) throws Exception {
        return run(runner, new ProgressListener() {
            @Override public void onStatus(String message) {}
            @Override public void onHeartbeat(int seconds) {}
        }).objects().size();
    }

    TIAToolbox.Predictions run(TIAToolbox runner, ProgressListener listener) throws Exception {
        var live = gui == null ? null : onFx(this::viewerImage);
        try (var owned = live == null ? entry.readImageData() : null) {
            var image = live == null ? owned : live;
            // A viewer can also open, save and close an entry while Python is busy.
            var saved = owned == null || owned.getLastSavedPath() == null
                    ? null : Path.of(owned.getLastSavedPath());
            var modified = saved == null ? null : Files.getLastModifiedTime(saved);
            var predictions = runner.predictWithStats(image, listener);
            listener.onStatus("Adding " + predictions.objects().size() + " predictions to QuPath…");
            // Do not save a second hierarchy over one opened or edited during inference.
            if (gui != null) {
                onFx(() -> {
                    if (viewerImage() != live)
                        throw new IOException("The open image changed. Run again on " + name() + ".");
                    if (live != null) commit(live, predictions.objects(), listener);
                    return null;
                });
                if (live != null) return predictions;
            }
            if (saved == null ? entry.hasImageData() : !modified.equals(Files.getLastModifiedTime(saved)))
                throw new IOException("Saved annotations changed during inference. Run again on " + name() + ".");
            commit(owned, predictions.objects(), listener);
            return predictions;
        }
    }

    void commit(ImageData<BufferedImage> image, List<PathObject> predictions,
                ProgressListener listener) throws IOException {
        if (listener.isCancelled() || Thread.currentThread().isInterrupted()) throw new CancellationException();
        int count = ResultImporter.addPredictions(image, predictions);
        // A failed, cancelled or empty run must never erase previous results.
        if (count > 0 && !previous.isEmpty()) {
            var hierarchy = image.getHierarchy();
            var replace = previous.stream()
                    .filter(obj -> obj.hasMetadata() && obj.getMetadata().containsKey(ResultImporter.PREDICTION_KEY)
                            && obj.getMetadata().containsKey(ResultImporter.RUN_KEY))
                    .filter(obj -> PathObjectTools.hierarchyContainsObject(hierarchy, obj))
                    .toList();
            if (!replace.isEmpty()) hierarchy.removeObjects(replace, true);
        }
        if (entry != null && count > 0) entry.saveImageData(image);
        if (count > 0) addToClassList(predictions);
    }

    /** List predicted classes in QuPath, which saves the list with the project, so users can recolour or hide them. */
    private void addToClassList(List<PathObject> predictions) {
        if (gui == null) return;
        var classes = new LinkedHashSet<PathClass>();
        for (var obj : predictions) {
            var pathClass = obj.getPathClass();
            if (pathClass != null && pathClass != PathClass.NULL_CLASS) classes.add(pathClass);
        }
        if (classes.isEmpty()) return;
        Runnable update = () -> {
            // A batch save can finish after the user switched projects.
            if (gui.getProject() != project) return;
            var available = gui.getAvailablePathClasses();
            var missing = classes.stream().filter(pathClass -> !available.contains(pathClass)).toList();
            if (!missing.isEmpty()) available.addAll(missing);
        };
        if (Platform.isFxApplicationThread()) update.run();
        else Platform.runLater(update);
    }

    private ImageData<BufferedImage> viewerImage() throws IOException {
        if (gui.getProject() != project) throw new IOException("The active project changed.");
        if (entry == null) {
            if (gui.getAllViewers().stream().noneMatch(viewer -> viewer.getImageData() == current))
                throw new IOException("The selected image is no longer open.");
            return current;
        }
        ImageData<BufferedImage> open = null;
        for (var viewer : gui.getAllViewers()) {
            var image = viewer.getImageData();
            if (image == null || !entry.equals(project.getEntry(image))) continue;
            if (open != null && open != image) throw new IOException("Close duplicate views of " + name() + ".");
            if (image.isChanged()) throw new IOException("Save changes to " + name() + " before batch inference.");
            open = image;
        }
        return open;
    }

    private static <T> T onFx(Callable<T> work) throws Exception {
        if (Platform.isFxApplicationThread()) return work.call();
        var future = new FutureTask<>(work);
        Platform.runLater(future);
        try {
            return future.get();
        } catch (ExecutionException e) {
            if (e.getCause() instanceof Exception cause) throw cause;
            throw e;
        } catch (InterruptedException e) {
            future.cancel(false);
            Thread.currentThread().interrupt();
            throw e;
        }
    }
}
