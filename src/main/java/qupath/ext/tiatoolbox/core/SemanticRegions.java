package qupath.ext.tiatoolbox.core;

import org.locationtech.jts.algorithm.Area;
import org.locationtech.jts.geom.Geometry;
import org.locationtech.jts.geom.LinearRing;
import org.locationtech.jts.geom.Polygon;
import org.locationtech.jts.geom.prep.PreparedGeometry;
import org.locationtech.jts.geom.util.AffineTransformation;
import org.locationtech.jts.index.strtree.STRtree;
import qupath.ext.tiatoolbox.TIAToolbox;
import qupath.lib.analysis.images.ContourTracing;
import qupath.lib.objects.PathObject;
import qupath.lib.objects.PathObjects;
import qupath.lib.objects.classes.PathClass;
import qupath.lib.roi.GeometryTools;

import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;

import static qupath.ext.tiatoolbox.core.ProgressListener.checkCancelled;

/** Trace one class at a time on the complete prediction grid, without artificial tile borders. */
public final class SemanticRegions {
    private SemanticRegions() {}

    public record Options(double minArea, double minHoleArea, boolean merge) {
        public Options {
            if (!(minArea >= 0 && minHoleArea >= 0 && Double.isFinite(minArea) && Double.isFinite(minHoleArea)))
                throw new IllegalArgumentException("Enter non-negative areas in µm².");
        }

        public double pixelArea(List<Double> mpp) {
            if (mpp != null) return mpp.get(0) * mpp.get(1);
            if (minArea > 0 || minHoleArea > 0)
                throw new IllegalArgumentException("Set the image pixel size in QuPath or clear the area limits.");
            return 1;
        }
    }

    public static TIAToolbox.Predictions trace(Path file, InferenceResponse.Raster map, Options options,
            double pixelArea, ImageServerCoordinates.DisplayRegion region, PreparedGeometry selection,
            String model, String run, ProgressListener listener) throws IOException {
        var parts = new LinkedHashMap<String, List<Polygon>>();
        var index = options.minHoleArea > 0 ? new STRtree() : null;
        int filtered = 0, filled = 0, clipped = 0, outside = 0;
        var objects = new ArrayList<PathObject>();
        try (var image = new LabelImage(file, map, listener)) {
            // Clip in QuPath coordinates so that a second scaling doesn't move ROI edges.
            double sx = map.scale_x(), sy = map.scale_y();
            double dx = map.x() * sx - region.x(), dy = map.y() * sy - region.y();
            var toDisplay = new AffineTransformation(sx, 0, dx, 0, sy, dy);
            var toMap = new AffineTransformation(1 / sx, 0, -dx / sx, 0, 1 / sy, -dy / sy);
            int i = 0;
            for (var entry : map.classes().entrySet()) {
                checkCancelled(listener);
                listener.onStatus("Tracing " + entry.getValue() + " (" + (++i) + " of " + map.classes().size() + ")…");
                int label = entry.getKey();
                var traced = ContourTracing.createTracedGeometry(image, label, label, null);
                if (traced == null || traced.isEmpty()) continue;
                var accepted = parts.computeIfAbsent(entry.getValue(), k -> new ArrayList<>());
                for (int j = 0; j < traced.getNumGeometries(); j++) {
                    checkCancelled(listener);
                    var piece = toDisplay.transform(traced.getGeometryN(j));
                    var visible = ResultImporter.clipToAnalysisArea(piece, region.width(), region.height(), selection);
                    if (visible.isEmpty() || visible.getDimension() < 2) {
                        outside++;
                        continue;
                    }
                    if (visible != piece) clipped++;
                    for (int k = 0; k < visible.getNumGeometries(); k++) {
                        if (!(visible.getGeometryN(k) instanceof Polygon polygon)) continue;
                        if (polygon.getArea() * pixelArea < options.minArea) {
                            filtered++;
                            continue;
                        }
                        accepted.add(polygon);
                        if (index != null) index.insert(polygon.getEnvelopeInternal(), polygon);
                    }
                }
            }

            for (var entry : parts.entrySet()) {
                var pathClass = PathClass.fromString(entry.getKey());
                listener.onStatus("Creating " + entry.getKey() + " annotations…");
                var polygons = entry.getValue();
                for (int j = 0; j < polygons.size(); j++) {
                    checkCancelled(listener);
                    Polygon p = polygons.get(j);
                    if (index != null && p.getNumInteriorRing() > 0) {
                        var result = fillGaps(p, options.minHoleArea / pixelArea, index, selection, image, toMap, listener);
                        filled += p.getNumInteriorRing() - result.getNumInteriorRing();
                        p = result;
                    }
                    if (options.merge) polygons.set(j, p);
                    else objects.add(annotation(p, pathClass, model, run));
                }
                if (options.merge && !polygons.isEmpty()) {
                    var combined = GeometryTools.getDefaultFactory().buildGeometry(polygons);
                    objects.add(annotation(combined, pathClass, model, run));
                }
                polygons.clear();
            }
        }
        return new TIAToolbox.Predictions(objects, clipped, outside,
                new InferenceResponse.Geometry(objects.size(), 0, 0, filtered, filled));
    }

    private static PathObject annotation(Geometry area, PathClass pathClass, String model, String run) {
        var obj = PathObjects.createAnnotationObject(GeometryTools.geometryToROI(area), pathClass);
        obj.getMetadata().put(ResultImporter.PREDICTION_KEY, model);
        obj.getMetadata().put(ResultImporter.RUN_KEY, run);
        return obj;
    }

    /** Filling rings independently per class could cover a retained island of another class. */
    private static Polygon fillGaps(Polygon p, double minHole, STRtree retained, PreparedGeometry clip,
                                     LabelImage image, AffineTransformation toMap, ProgressListener listener) {
        var keep = new ArrayList<LinearRing>();
        for (int i = 0; i < p.getNumInteriorRing(); i++) {
            checkCancelled(listener);
            var ring = p.getInteriorRingN(i);
            if (Area.ofRing(ring.getCoordinateSequence()) >= minHole) {
                keep.add(ring);
                continue;
            }
            var hole = p.getFactory().createPolygon(ring);
            var bounds = hole.getEnvelopeInternal();
            if ((clip != null && !clip.covers(hole)) || image.containsMaskedPixel(toMap.transform(hole).getEnvelopeInternal())) {
                keep.add(ring);
                continue;
            }
            for (var candidate : retained.query(bounds)) {
                var other = (Polygon)candidate;
                if (other != p && bounds.covers(other.getEnvelopeInternal()) && hole.covers(other.getInteriorPoint())) {
                    keep.add(ring);
                    break;
                }
            }
        }
        return keep.size() == p.getNumInteriorRing() ? p
                : p.getFactory().createPolygon(p.getExteriorRing(), keep.toArray(LinearRing[]::new));
    }
}
