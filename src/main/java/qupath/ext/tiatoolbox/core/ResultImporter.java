package qupath.ext.tiatoolbox.core;

import com.google.gson.stream.JsonWriter;
import org.locationtech.jts.geom.Geometry;
import org.locationtech.jts.geom.prep.PreparedGeometry;
import org.locationtech.jts.geom.util.GeometryFixer;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import qupath.lib.images.ImageData;
import qupath.lib.io.PathIO;
import qupath.lib.io.GsonTools;
import qupath.lib.objects.PathObject;
import qupath.lib.objects.PathObjectTools;
import qupath.lib.objects.classes.PathClass;
import qupath.lib.roi.GeometryTools;
import qupath.lib.roi.ROIs;
import qupath.lib.roi.interfaces.ROI;

import java.awt.image.BufferedImage;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

import static qupath.ext.tiatoolbox.core.ProgressListener.checkCancelled;

/** Loads GeoJSON files written by tiatoolbox into a QuPath hierarchy. */
public final class ResultImporter {

    private static final Logger logger = LoggerFactory.getLogger(ResultImporter.class);

    public static final String PREDICTION_KEY = "tiatoolbox.model";
    public static final String RUN_KEY = "tiatoolbox.run";

    private ResultImporter() {}

    /**
     * Read every GeoJSON file in {@code paths}, add its objects to
     * {@code imageData}'s hierarchy, and return the count.
     */
    public static int importGeoJson(ImageData<BufferedImage> imageData, List<String> paths) throws IOException {
        return addPredictions(imageData, readPredictions(imageData, paths, "TIAToolbox", null));
    }

    public static List<PathObject> readPredictions(ImageData<BufferedImage> imageData, List<String> paths,
                                                   String model, String run) throws IOException {
        return readPredictionsWithStats(imageData, paths, model, run).objects();
    }

    /** Clipped counts retained objects that lost geometry. Dropped counts objects with no visible geometry. */
    public record ImportResult(List<PathObject> objects, int clipped, int dropped) {}

    /** Read and constrain predictions to the displayed canvas without changing the image hierarchy. */
    public static ImportResult readPredictionsWithStats(ImageData<BufferedImage> imageData, List<String> paths,
                                                         String model, String run) throws IOException {
        return readPredictionsWithStats(imageData, paths, model, run, null, null);
    }

    public static ImportResult readPredictionsWithStats(ImageData<BufferedImage> imageData, List<String> paths,
            String model, String run, PreparedGeometry selection, ProgressListener listener) throws IOException {
        if (paths == null || paths.isEmpty()) {
            return new ImportResult(List.of(), 0, 0);
        }
        var server = imageData.getServer();
        int width = server.getWidth(), height = server.getHeight();
        var origin = ImageServerCoordinates.displayOriginInFullSlideCoordinates(server);
        if (!origin.isZero()) {
            logger.info("Applying QuPath crop-origin correction to imported GeoJSON: dx={}, dy={}",
                    -origin.x(), -origin.y());
        }
        var added = new ArrayList<PathObject>();
        int clipped = 0;
        int dropped = 0;
        for (var p : paths) {
            checkCancelled(listener);
            var objects = PathIO.readObjects(Path.of(p).toFile());
            logger.info("Read {} objects from {}", objects.size(), p);
            for (var source : objects) {
                checkCancelled(listener);
                var roi = toDisplay(source.getROI(), origin);
                var visible = clip(roi, width, height, selection);
                if (visible == null) {
                    dropped++;
                    continue;
                }
                var nucleus = toDisplay(PathObjectTools.getNucleusROI(source), origin);
                var visibleNucleus = clip(nucleus, width, height, selection);
                boolean trimmed = visible != roi || visibleNucleus != nucleus;
                if (trimmed) clipped++;
                var obj = trimmed || !origin.isZero() ? withGeometry(source, visible, visibleNucleus) : source;
                // Keep parent classes. PathClass.getName() returns only the leaf.
                var pc = source.getPathClass();
                if (pc != null && pc.getName() != null) {
                    var color = obj.getColor();
                    obj.setPathClass(PathClass.fromString(pc.toString()), source.getClassProbability());
                    if (color != null) obj.setColor(color);
                }
                obj.getMetadata().put(PREDICTION_KEY, model);
                if (run != null) obj.getMetadata().put(RUN_KEY, run);
                added.add(obj);
            }
        }
        return new ImportResult(added, clipped, dropped);
    }

    public static int addPredictions(ImageData<BufferedImage> imageData, List<PathObject> added) {
        if (added.isEmpty()) return 0;
        var hierarchy = imageData.getHierarchy();
        hierarchy.addObjects(added);
        hierarchy.fireHierarchyChangedEvent(ResultImporter.class);
        return added.size();
    }

    private static ROI toDisplay(ROI roi, ImageServerCoordinates.Origin origin) {
        return roi == null || origin.isZero() ? roi : roi.translate(-origin.x(), -origin.y());
    }

    /** Return the same ROI if unchanged, or null if only a lower-dimensional contact remains. */
    private static ROI clip(ROI roi, int width, int height, PreparedGeometry selection) {
        if (roi == null || roi.isEmpty()) return null;
        double x = roi.getBoundsX(), y = roi.getBoundsY();
        double right = x + roi.getBoundsWidth(), bottom = y + roi.getBoundsHeight();
        if (x > width || y > height || right < 0 || bottom < 0) return null;
        if (selection == null && x >= 0 && y >= 0 && right <= width && bottom <= height
                && (!roi.isPoint() || (right < width && bottom < height))) return roi;

        if (roi.isPoint()) {
            var points = roi.getAllPoints().stream()
                    .filter(p -> p.getX() >= 0 && p.getX() < width && p.getY() >= 0 && p.getY() < height)
                    .filter(p -> selection == null || selection.covers(GeometryTools.getDefaultFactory()
                            .createPoint(new org.locationtech.jts.geom.Coordinate(p.getX(), p.getY()))))
                    .toList();
            if (points.size() == roi.getNumPoints()) return roi;
            return points.isEmpty() ? null : ROIs.createPointsROI(points, roi.getImagePlane());
        }

        var geometry = roi.getGeometry();
        if (!geometry.isValid()) geometry = GeometryFixer.fix(geometry);
        var intersection = clipToAnalysisArea(geometry, width, height, selection);
        if (intersection == geometry) return roi;
        if (intersection.isEmpty() || intersection.getDimension() != geometry.getDimension()) return null;
        var result = GeometryTools.geometryToROI(
                GeometryTools.homogenizeGeometryCollection(intersection), roi.getImagePlane());
        return result.isEmpty() || result.getRoiType() != roi.getRoiType() ? null : result;
    }

    // The selection is already bounded by the image. A second intersection can
    // feed a mixture of edge contacts and polygons into JTS, which it rejects.
    static Geometry clipToAnalysisArea(Geometry geometry, double width, double height, PreparedGeometry selection) {
        if (selection == null) return GeometryTools.constrainToBounds(geometry, 0, 0, width, height);
        return selection.covers(geometry) ? geometry : selection.getGeometry().intersection(geometry);
    }

    /** Stream finished objects in original slide coordinates, including clipped selections. */
    public static void writePredictions(Path output, List<PathObject> objects,
            ImageServerCoordinates.DisplayRegion region, ProgressListener listener) throws IOException {
        var gson = GsonTools.getInstance();
        try (var writer = new JsonWriter(Files.newBufferedWriter(output))) {
            writer.beginObject().name("type").value("FeatureCollection").name("features").beginArray();
            int i = 0;
            for (var obj : objects) {
                if (i++ % 500 == 0) listener.onStatus("Saving annotations " + i + " of " + objects.size() + "…");
                checkCancelled(listener);
                // Run tags belong to imported objects only. QuPath 0.7 also
                // serializes duplicate metadata keys if those tags are present.
                var nucleus = PathObjectTools.getNucleusROI(obj);
                boolean translate = region.x() != 0 || region.y() != 0;
                var copy = withGeometry(obj, translate ? obj.getROI().translate(region.x(), region.y()) : obj.getROI(),
                        translate && nucleus != null ? nucleus.translate(region.x(), region.y()) : nucleus, false);
                gson.toJson(copy, PathObject.class, writer);
            }
            writer.endArray().endObject();
        }
    }

    private static PathObject withGeometry(PathObject source, ROI roi, ROI nucleus) {
        return withGeometry(source, roi, nucleus, true);
    }

    private static PathObject withGeometry(PathObject source, ROI roi, ROI nucleus, boolean metadata) {
        // setROI clears measurements and cannot update a cell's nucleus.
        var copy = PathObjectTools.createLike(source, roi, nucleus);
        copy.setID(source.getID());
        if (metadata && source.hasMetadata()) copy.getMetadata().putAll(source.getMetadata());
        if (source.hasMeasurements()) {
            try (var measurements = copy.getMeasurementList()) {
                measurements.putAll(source.getMeasurementList());
            }
        }
        return copy;
    }
}
