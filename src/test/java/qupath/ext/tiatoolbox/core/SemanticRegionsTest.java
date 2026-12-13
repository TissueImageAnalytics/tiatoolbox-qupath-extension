package qupath.ext.tiatoolbox.core;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.locationtech.jts.geom.prep.PreparedGeometryFactory;
import qupath.ext.tiatoolbox.TIAToolbox;
import qupath.lib.io.PathIO;
import qupath.lib.objects.PathObjects;
import qupath.lib.roi.ROIs;

import java.nio.ByteBuffer;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CancellationException;

import static org.junit.jupiter.api.Assertions.*;

class SemanticRegionsTest {
    @TempDir Path dir;
    private static final ImageServerCoordinates.DisplayRegion REGION =
            new ImageServerCoordinates.DisplayRegion(20, 30, 64, 96, true);
    private static final SemanticRegions.Options ALL = new SemanticRegions.Options(0, 0, false);

    private static class Listener implements ProgressListener {
        boolean cancel;
        public void onStatus(String message) {}
        public void onHeartbeat(int elapsed) {}
        public boolean isCancelled() { return cancel; }
    }

    private TIAToolbox.Predictions trace(byte[] labels, SemanticRegions.Options options, Listener listener)
            throws Exception {
        var map = new InferenceResponse.Raster(10, 10, 1, 11, 12, 2, 3, Map.of(0, "Tumour", 1, "Stroma"));
        return SemanticRegions.trace(Files.write(dir.resolve("labels"), labels), map, options,
                0.25, REGION, null, "model", "run", listener);
    }

    @Test void keepsZeroAndAccountsForMapOriginCropAndAnisotropicPixels() throws Exception {
        var data = new byte[100];
        Arrays.fill(data, (byte)255);
        data[21] = 0;
        data[22] = 0;
        var result = trace(data, ALL, new Listener());
        assertEquals(1, result.objects().size());
        var obj = result.objects().getFirst();
        assertEquals("Tumour", obj.getPathClass().toString());
        assertEquals("model", obj.getMetadata().get(ResultImporter.PREDICTION_KEY));
        assertEquals("run", obj.getMetadata().get(ResultImporter.RUN_KEY));
        assertEquals(4, obj.getROI().getBoundsX());
        assertEquals(12, obj.getROI().getBoundsY());
        assertEquals(12, obj.getROI().getArea());
        var file = dir.resolve("result.geojson");
        ResultImporter.writePredictions(file, result.objects(), REGION, new Listener());
        var saved = PathIO.readObjects(file.toFile()).iterator().next();
        assertEquals(24, saved.getROI().getBoundsX());
        assertEquals(42, saved.getROI().getBoundsY());
        assertEquals(obj.getPathClass(), saved.getPathClass());
        assertFalse(Files.readString(file).contains(ResultImporter.RUN_KEY));
        assertEquals(1, trace(data, new SemanticRegions.Options(3, 0, false), new Listener()).objects().size());
        assertEquals(1, trace(data, new SemanticRegions.Options(3.01, 0, false), new Listener()).geometry().filtered());
    }

    @Test void keepsMaskedAndOccupiedHolesAndFillsOnlyEligibleGaps() throws Exception {
        var labels = new byte[100];
        labels[22] = 1;
        labels[25] = 2; // ignored background
        labels[28] = -1; // outside the tissue mask
        var result = trace(labels, new SemanticRegions.Options(0, 2, false), new Listener());
        assertEquals(2, result.objects().size());
        assertEquals(1, result.geometry().filled());
        assertEquals(99 * 6, result.objects().stream().mapToDouble(p -> p.getROI().getArea()).sum());
        var filtered = trace(labels, new SemanticRegions.Options(2, 2, false), new Listener());
        assertEquals(1, filtered.objects().size());
        assertEquals(1, filtered.geometry().filtered());
        assertEquals(2, filtered.geometry().filled());
        assertEquals(99 * 6, filtered.objects().getFirst().getROI().getArea());
    }

    @Test void intersectsSelectionBeforeFilteringAndMerging() throws Exception {
        var path = Files.write(dir.resolve("map"), new byte[100]);
        var map = new InferenceResponse.Raster(10, 10, 1, 10, 10, 2, 3, Map.of(0, "A"));
        var hole = ROIs.createRectangleROI(4, 4, 2, 2).getGeometry();
        var area = ROIs.createRectangleROI(2, 2, 8, 8).getGeometry().difference(hole)
                .union(ROIs.createRectangleROI(12, 12, 3, 4).getGeometry());
        var result = SemanticRegions.trace(path, map, new SemanticRegions.Options(0, 100, true),
                1, REGION, PreparedGeometryFactory.prepare(area), "model", "run", new Listener());
        assertEquals(1, result.clipped());
        assertEquals(1, result.objects().size());
        assertEquals(72, result.objects().getFirst().getROI().getArea(), 0.1);
        assertEquals(0, result.geometry().filled());
    }

    @Test void cropBoundaryCanTouchAndCutTheSameComponent() throws Exception {
        // A bridge just outside the image connects one visible arm to one that only touches it.
        var data = new byte[] {
                0, 0, 0, 0, 0,
                0, 0,-1, 0, 0,
                0, 0,-1,-1,-1,
                0, 0,-1,-1,-1
        };
        var map = new InferenceResponse.Raster(5, 4, 1, 20, 28, 1, 1, Map.of(0, "A"));
        var selection = PreparedGeometryFactory.prepare(ROIs.createRectangleROI(1, 0, 4, 3).getGeometry());
        var result = SemanticRegions.trace(Files.write(dir.resolve("touch"), data), map, ALL,
                1, REGION, selection, "model", "run", new Listener());
        assertEquals(1, result.objects().size());
        assertEquals(2, result.objects().getFirst().getROI().getArea());
    }

    @Test void validatesMapAndPreserves16BitLabels() throws Exception {
        var path = Files.write(dir.resolve("labels"), ByteBuffer.allocate(4).putShort((short)400).putShort((short)-1).array());
        var map = new InferenceResponse.Raster(2, 1, 2, 0, 0, 1, 1, Map.of(400, "Other"));
        try (var image = new LabelImage(path, map, new Listener())) {
            assertEquals(400, image.getValue(0, 0));
            assertEquals(65535, image.getValue(1, 0));
        }
        Files.write(path, new byte[3]);
        assertThrows(java.io.IOException.class, () -> new LabelImage(path, map, new Listener()));
        assertThrows(IllegalArgumentException.class, () -> new SemanticRegions.Options(-1, 0, false));
        assertThrows(IllegalArgumentException.class, () -> new SemanticRegions.Options(1, 0, false).pixelArea(null));
    }

    @Test void cancellationAndInvalidSelectionsFailClosed() {
        var stop = new Listener() {
            @Override public void onStatus(String message) { cancel = true; }
        };
        assertThrows(CancellationException.class, () -> trace(new byte[100], ALL, stop));
        assertThrows(IllegalArgumentException.class, () -> TIAToolbox.builder().selectedAnnotations(List.of()));
        var point = PathObjects.createAnnotationObject(ROIs.createPointsROI(4, 6));
        assertThrows(IllegalArgumentException.class, () -> TIAToolbox.builder().selectedAnnotations(List.of(point)));
    }
}
