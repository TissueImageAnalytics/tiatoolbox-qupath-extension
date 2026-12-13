package qupath.ext.tiatoolbox.ui;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import qupath.ext.tiatoolbox.core.ImageServerCoordinates;
import qupath.ext.tiatoolbox.core.ResultImporter;
import qupath.ext.tiatoolbox.core.TrainingRequest;
import qupath.lib.images.servers.ImageServer;
import qupath.lib.io.PathIO;
import qupath.lib.objects.PathObject;
import qupath.lib.objects.classes.PathClassTools;
import qupath.lib.projects.ProjectImageEntry;
import qupath.lib.roi.interfaces.ROI;

import java.awt.image.BufferedImage;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.text.MessageFormat;
import java.util.ArrayList;
import java.util.Collection;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.ResourceBundle;
import java.util.Set;
import java.util.TreeMap;
import java.util.concurrent.CancellationException;
import java.util.function.BooleanSupplier;
import java.util.function.Consumer;

/** Read saved area annotations and prepare a reproducible training request off the FX thread. */
final class TrainingProject {
    private static final Logger logger = LoggerFactory.getLogger(TrainingProject.class);
    private static final ResourceBundle RES = ResourceBundle.getBundle("qupath.ext.tiatoolbox.ui.strings");

    private TrainingProject() {}

    record Settings(String taskType, ImageSelection images,
                    Map<String, Integer> mapping, TrainingRequest.ModelSpec model,
                    TrainingRequest.Options options, Path directory, List<OpenImage> openImages) {}

    record OpenImage(ProjectImageEntry<BufferedImage> entry, Map<Area, Integer> annotations) {}
    record Area(String label, ROI roi) {}

    record ImageSelection(List<ProjectImageEntry<BufferedImage>> included,
                          List<ProjectImageEntry<BufferedImage>> test, int unassigned, boolean hasQuPathSplit) {
        int excluded() { return test.size() + unassigned; }
    }

    /** Apply the chosen split before reading hierarchies, checking edits or opening slides. */
    static ImageSelection select(List<ProjectImageEntry<BufferedImage>> entries, String key) {
        boolean nativeSplit = entries.stream().anyMatch(entry ->
                entry.getMetadata().containsKey(TrainingPlan.QUPATH_SPLIT));
        if (key.isEmpty()) return new ImageSelection(List.copyOf(entries), List.of(), 0, nativeSplit);
        var included = new ArrayList<ProjectImageEntry<BufferedImage>>();
        var test = new ArrayList<ProjectImageEntry<BufferedImage>>();
        int unassigned = 0;
        for (var entry : entries) {
            switch (TrainingPlan.splitValue(entry.getMetadata().get(key))) {
                case "test" -> test.add(entry);
                case "none" -> unassigned++;
                // Missing or invalid values are checked after filtering by selected classes.
                default -> included.add(entry);
            }
        }
        return new ImageSelection(List.copyOf(included), List.copyOf(test), unassigned, nativeSplit);
    }

    // QuPath can mark an image changed just by updating its display name. Compare
    // only training labels and shapes, retaining duplicates regardless of hierarchy order.
    static Map<Area, Integer> annotationSnapshot(List<PathObject> objects) {
        var counts = new HashMap<Area, Integer>();
        for (var obj : objects) {
            counts.merge(new Area(obj.getPathClass().toString(), obj.getROI()), 1, Integer::sum);
        }
        return counts;
    }

    record Counts(int annotations, int predictions, int manualImages, int allImages, boolean ignored) {
        int total(boolean includePredictions) {
            return annotations + (includePredictions ? predictions : 0);
        }

        int images(boolean includePredictions) {
            return includePredictions ? allImages : manualImages;
        }
    }

    static Map<String, Counts> scan(List<ProjectImageEntry<BufferedImage>> entries,
                                    BooleanSupplier cancelled) throws Exception {
        var classes = new TreeMap<String, Counts>();
        for (var entry : entries) {
            if (cancelled.getAsBoolean()) throw new CancellationException();
            countAreas(entry.readHierarchy().getAnnotationObjects(), classes);
        }
        return classes;
    }

    static void countAreas(Collection<PathObject> objects, Map<String, Counts> classes) {
        var manual = new HashSet<String>();
        var all = new HashSet<String>();
        for (var obj : objects) {
            if (!classifiedArea(obj)) continue;
            var pc = obj.getPathClass();
            String name = pc.toString();
            var count = classes.get(name);
            if (count == null) count = new Counts(0, 0, 0, 0, PathClassTools.isIgnoredClass(pc));
            boolean prediction = isPrediction(obj);
            classes.put(name, new Counts(count.annotations + (prediction ? 0 : 1),
                    count.predictions + (prediction ? 1 : 0),
                    count.manualImages + (!prediction && manual.add(name) ? 1 : 0),
                    count.allImages + (all.add(name) ? 1 : 0), count.ignored));
        }
    }

    private static boolean classifiedArea(PathObject obj) {
        return obj.isAnnotation() && obj.hasROI() && obj.getROI().isArea() && !obj.getROI().isEmpty()
                && obj.getPathClass() != null && obj.getPathClass().getName() != null;
    }

    private static boolean isPrediction(PathObject obj) {
        return obj.hasMetadata() && obj.getMetadata().containsKey(ResultImporter.PREDICTION_KEY);
    }

    static List<PathObject> filteredAnnotations(Collection<PathObject> objects,
                                                 Set<String> selected, boolean includePredictions) {
        return objects.stream()
                .filter(TrainingProject::classifiedArea)
                .filter(obj -> includePredictions || !isPrediction(obj))
                .filter(obj -> selected.contains(obj.getPathClass().toString()))
                .toList();
    }

    static TrainingRequest export(Settings settings, Consumer<String> status) throws Exception {
        var options = settings.options();
        var selectedClasses = List.copyOf(settings.mapping().keySet());

        var pendingSlides = new ArrayList<PendingSlide>();
        var patchSizeIssues = new ArrayList<String>();
        int index = 0;
        for (var entry : settings.images().included()) {
            status.accept(MessageFormat.format(RES.getString("training.status.reading"),
                    ++index, settings.images().included().size()));
            // Images without selected annotations are never opened, so a moved file
            // elsewhere in the project cannot stop training.
            var objects = filteredAnnotations(entry.readHierarchy().getAnnotationObjects(),
                    settings.mapping().keySet(), options.include_predictions());
            for (var open : settings.openImages()) {
                if (entry.equals(open.entry()) && !open.annotations().equals(annotationSnapshot(objects))) {
                    throw new IllegalStateException(MessageFormat.format(
                            RES.getString("training.error.unsaved"), entry.getImageName()));
                }
            }
            if (objects.isEmpty()) {
                continue;
            }
            try (var server = openServer(entry)) {
                var origin = ImageServerCoordinates.displayRegionInFullSlideCoordinates(server, entry.getImageName());
                var wsiPath = ImageServerCoordinates.sourcePath(server);
                if (wsiPath == null) {
                    logger.warn("Skipping {} because it has no local file path", entry.getImageName());
                    continue;
                }
                var issue = patchSizeIssue(entry.getImageName(), server, options.patch_size(), options.mpp());
                if (issue != null) {
                    patchSizeIssues.add(issue);
                }
                pendingSlides.add(new PendingSlide(entry, wsiPath.toRealPath(), objects, origin.x(), origin.y(),
                        ImageServerCoordinates.pixelSizeMicrons(server)));
            }
        }

        // TrainingPlan enforces distinct images or groups when validation is requested.
        if (pendingSlides.isEmpty()) {
            throw new IllegalStateException(RES.getString("training.error.slides"));
        }
        if (!patchSizeIssues.isEmpty()) {
            throw new IllegalStateException(patchSizeTooLargeMessage(options.patch_size(), options.mpp(), patchSizeIssues));
        }

        String key = options.split_metadata_key();
        String groupKey = options.group_metadata_key();
        var inputs = pendingSlides.stream()
                .map(slide -> new TrainingPlan.SplitInput(slide.entry.getImageName(),
                        key.isEmpty() ? null : slide.entry.getMetadata().get(key), slide.wsiPath,
                        groupKey.isEmpty() ? null : slide.entry.getMetadata().get(groupKey)))
                .toList();
        // Without validation images, Python selects the best epoch by training loss
        // instead of validation Dice, and the review dialog says so.
        var splits = TrainingPlan.split(inputs, key, groupKey, options.validation_fraction(), options.seed(), false);
        checkTestOverlap(settings.images().test(), inputs, groupKey);

        var runDir = settings.directory();
        var annotationDir = Files.createDirectories(runDir.resolve("annotations"));
        var slides = new ArrayList<TrainingRequest.Slide>();
        for (int i = 0; i < pendingSlides.size(); i++) {
            status.accept(MessageFormat.format(RES.getString("training.status.exporting"),
                    i + 1, pendingSlides.size()));
            var slide = pendingSlides.get(i);
            var name = slide.entry.getImageName();
            // Display names can be repeated or differ only by unsafe filename characters.
            var geojson = annotationDir.resolve(i + "-" + safeName(name) + ".geojson");
            PathIO.exportObjectsAsGeoJSON(
                    geojson,
                    slide.objects,
                    PathIO.GeoJsonExportOptions.FEATURE_COLLECTION,
                    PathIO.GeoJsonExportOptions.EXCLUDE_MEASUREMENTS);
            slides.add(new TrainingRequest.Slide(
                    name, slide.wsiPath.toAbsolutePath().toString(), geojson.toAbsolutePath().toString(),
                    splits.get(i), slide.originX, slide.originY, slide.mpp));
        }
        var request = new TrainingRequest(
                settings.taskType(), slides, selectedClasses, settings.mapping(), settings.model(),
                options, runDir.toAbsolutePath().toString());
        Files.writeString(runDir.resolve("training_request.json"),
                request.toJson(), StandardCharsets.UTF_8);
        return request;
    }

    /** QuPath splits entries independently, so a test slide or patient can also appear in training. */
    static void checkTestOverlap(List<ProjectImageEntry<BufferedImage>> test,
                                 List<TrainingPlan.SplitInput> inputs, String groupKey) {
        if (test.isEmpty()) return;
        var files = new HashSet<Path>();
        var groups = new HashSet<String>();
        for (var entry : test) {
            if (!groupKey.isEmpty()) {
                var group = entry.getMetadata().get(groupKey);
                if (group != null && !group.isBlank()) groups.add(group.trim());
            }
            for (var uri : entry.getServerBuilder().getURIs()) {
                if (!"file".equalsIgnoreCase(uri.getScheme())) continue;
                try {
                    files.add(Path.of(uri).toRealPath());
                } catch (java.io.IOException | IllegalArgumentException ignored) {
                    // An unavailable test file need not be present to train.
                }
            }
        }
        for (var input : inputs) {
            if (files.contains(input.source()))
                throw new IllegalArgumentException(MessageFormat.format(
                        RES.getString("training.error.test-file"), input.imageName()));
            if (input.group() != null && groups.contains(input.group().trim()))
                throw new IllegalArgumentException(MessageFormat.format(
                        RES.getString("training.error.test-group"), groupKey, input.group()));
        }
    }

    /** Name the image whose file cannot be opened, for example after it was moved. */
    private static ImageServer<BufferedImage> openServer(ProjectImageEntry<BufferedImage> entry) {
        try {
            return entry.getServerBuilder().build();
        } catch (Exception e) {
            throw new IllegalStateException(MessageFormat.format(RES.getString("training.error.open-image"),
                    entry.getImageName(), e.getMessage()), e);
        }
    }

    private static String patchSizeIssue(
            String imageName,
            ImageServer<BufferedImage> server,
            int patchSize,
            double mpp) {
        var calibration = server.getPixelCalibration();
        if (calibration == null || !calibration.hasPixelSizeMicrons()) {
            return null;
        }
        var pixelWidth = calibration.getPixelWidthMicrons();
        var pixelHeight = calibration.getPixelHeightMicrons();
        if (pixelWidth <= 0 || pixelHeight <= 0) {
            return null;
        }

        var widthAtResolution = server.getWidth() * pixelWidth / mpp;
        var heightAtResolution = server.getHeight() * pixelHeight / mpp;
        if (patchSize <= widthAtResolution && patchSize <= heightAtResolution) {
            return null;
        }

        return MessageFormat.format(
                "{0}: requested {1}x{1} px at {2} MPP, image is {3}x{4} px at that resolution",
                imageName,
                patchSize,
                mpp,
                Math.max(0, (int)Math.floor(widthAtResolution)),
                Math.max(0, (int)Math.floor(heightAtResolution)));
    }

    private static String patchSizeTooLargeMessage(int patchSize, double mpp, List<String> examples) {
        var sb = new StringBuilder(MessageFormat.format(
                RES.getString("training.error.patch-size-too-large"),
                patchSize,
                mpp));
        var limit = Math.min(examples.size(), 5);
        for (int i = 0; i < limit; i++) {
            sb.append('\n').append("- ").append(examples.get(i));
        }
        if (examples.size() > limit) {
            sb.append('\n')
                    .append("- ... and ")
                    .append(examples.size() - limit)
                    .append(" more");
        }
        return sb.toString();
    }

    private static String safeName(String name) {
        return name.replaceAll("[^A-Za-z0-9._-]+", "_");
    }

    private record PendingSlide(
            ProjectImageEntry<BufferedImage> entry,
            Path wsiPath,
            List<PathObject> objects,
            double originX,
            double originY,
            List<Double> mpp
    ) {}

}
