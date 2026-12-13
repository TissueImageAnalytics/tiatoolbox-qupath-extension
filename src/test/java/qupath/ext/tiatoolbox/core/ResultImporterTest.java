package qupath.ext.tiatoolbox.core;

import com.google.gson.JsonParser;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.locationtech.jts.geom.prep.PreparedGeometryFactory;
import qupath.lib.images.ImageData;
import qupath.lib.images.servers.CroppedImageServer;
import qupath.lib.images.servers.ImageServers;
import qupath.lib.images.servers.RotatedImageServer;
import qupath.lib.images.servers.WrappedBufferedImageServer;
import qupath.lib.io.PathIO;
import qupath.lib.objects.PathObject;
import qupath.lib.objects.PathObjectTools;
import qupath.lib.objects.PathObjects;
import qupath.lib.objects.classes.PathClass;
import qupath.lib.regions.ImagePlane;
import qupath.lib.regions.ImageRegion;
import qupath.lib.roi.ROIs;

import java.awt.image.BufferedImage;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class ResultImporterTest {

    @Test
    void rotationInsideCropOrGeneratedPyramidIsRejected() throws Exception {
        var pixels = new BufferedImage(500, 400, BufferedImage.TYPE_INT_RGB);
        try (var source = new WrappedBufferedImageServer("test", pixels)) {
            var rotated = new RotatedImageServer(source, RotatedImageServer.Rotation.ROTATE_90);
            var cropped = new CroppedImageServer(rotated, ImageRegion.createInstance(10, 20, 100, 100, 0, 0));
            var pyramid = ImageServers.pyramidalize(rotated, 1, 2, 4);
            for (var server : List.of(rotated, cropped, pyramid)) {
                var ex = assertThrows(IllegalStateException.class,
                        () -> ImageServerCoordinates.displayRegionInFullSlideCoordinates(server, "Slide A"));
                assertTrue(ex.getMessage().contains("Slide A"));
                assertTrue(ex.getMessage().contains("RotatedImageServer"));
                assertThrows(IllegalStateException.class,
                        () -> ImageServerCoordinates.displayOriginInFullSlideCoordinates(server));
            }
        }
    }

    @Test
    void nestedCropOffsetsSurviveAPyramidAndPredictionImport(@TempDir Path dir) throws Exception {
        var source = new WrappedBufferedImageServer("test", new BufferedImage(500, 400, BufferedImage.TYPE_INT_RGB));
        var first = new CroppedImageServer(source, ImageRegion.createInstance(30, 50, 300, 300, 0, 0));
        var crop = new CroppedImageServer(ImageServers.pyramidalize(first, 1, 2, 4),
                ImageRegion.createInstance(10, 20, 100, 90, 0, 0));
        try (var image = new ImageData<>(crop)) {
            assertEquals(new ImageServerCoordinates.DisplayRegion(40, 70, 100, 90, true),
                    ImageServerCoordinates.displayRegionInFullSlideCoordinates(crop));
            var file = dir.resolve("nested.geojson");
            Files.writeString(file, """
                    {"type":"FeatureCollection","features":[
                      {"type":"Feature","properties":{"objectType":"annotation"},
                       "geometry":{"type":"Point","coordinates":[47,83]}}]}
                    """);
            var roi = ResultImporter.readPredictions(image, List.of(file.toString()), "test", "run")
                    .getFirst().getROI();
            assertEquals(7, roi.getCentroidX());
            assertEquals(13, roi.getCentroidY());
        }
    }

    @Test
    void predictionImportPreservesAncestryAndMarksOnlyNewObjects(@TempDir Path dir) throws Exception {
        var file = dir.resolve("predictions.geojson");
        Files.writeString(file, """
                {"type":"FeatureCollection","features":[
                  {"type":"Feature",
                   "geometry":{"type":"Polygon","coordinates":[[[1,1],[9,1],[9,9],[1,1]]]},
                   "properties":{"objectType":"annotation",
                                 "classification":{"name":"Tissu: Nécrose","color":[64,16,128]}}}
                ]}
                """);
        var pixels = new BufferedImage(16, 16, BufferedImage.TYPE_INT_RGB);
        try (var image = new ImageData<>(new WrappedBufferedImageServer("test", pixels))) {
            var predictions = ResultImporter.readPredictions(image, List.of(file.toString()), "model", "run-1");
            assertEquals(0, image.getHierarchy().getAnnotationObjects().size());
            assertEquals(1, ResultImporter.addPredictions(image, predictions));
            var obj = image.getHierarchy().getAnnotationObjects().iterator().next();
            assertEquals("Tissu: Nécrose", obj.getPathClass().toString());
            assertEquals("model", obj.getMetadata().get(ResultImporter.PREDICTION_KEY));
            assertEquals("run-1", obj.getMetadata().get(ResultImporter.RUN_KEY));
        }
    }

    @Test
    void paddedGridCoversTheImageExactly(@TempDir Path dir) throws Exception {
        int width = 3162, height = 2707, size = 256;
        var tiles = new ArrayList<PathObject>();
        for (int y = 0; y < height; y += size) {
            for (int x = 0; x < width; x += size) {
                tiles.add(PathObjects.createTileObject(ROIs.createRectangleROI(x, y, size, size)));
            }
        }
        var file = dir.resolve("tiles.geojson");
        PathIO.exportObjectsAsGeoJSON(file, tiles, PathIO.GeoJsonExportOptions.FEATURE_COLLECTION);
        var pixels = new BufferedImage(width, height, BufferedImage.TYPE_BYTE_GRAY);
        try (var image = new ImageData<>(new WrappedBufferedImageServer("test", pixels))) {
            var result = ResultImporter.readPredictionsWithStats(image, List.of(file.toString()), "model", null);
            assertEquals(143, result.objects().size());
            assertEquals(23, result.clipped());
            assertEquals(0, result.dropped());
            double area = 0;
            for (var tile : result.objects()) {
                assertTrue(tile.isTile());
                var roi = tile.getROI();
                assertTrue(roi.isArea() && roi.getArea() > 0);
                assertTrue(roi.getBoundsX() >= 0 && roi.getBoundsX() + roi.getBoundsWidth() <= width);
                assertTrue(roi.getBoundsY() >= 0 && roi.getBoundsY() + roi.getBoundsHeight() <= height);
                area += roi.getArea();
            }
            assertEquals(width * height, area);
        }
    }

    @Test
    void cropOriginAppliedBeforeClippingPreservesHolesAndDropsEdgeContacts(@TempDir Path dir) throws Exception {
        var file = dir.resolve("crop.geojson");
        Files.writeString(file, """
                {"type":"FeatureCollection","features":[
                  {"type":"Feature","properties":{"objectType":"detection"},
                   "geometry":{"type":"Polygon","coordinates":[
                     [[5,15],[30,15],[30,40],[5,40],[5,15]],
                     [[12,23],[12,27],[16,27],[16,23],[12,23]]]}},
                  {"type":"Feature","properties":{"objectType":"annotation"},
                   "geometry":{"type":"Point","coordinates":[15,25]}},
                  {"type":"Feature","properties":{"objectType":"annotation"},
                   "geometry":{"type":"Polygon","coordinates":[[[8,21],[10,21],[10,24],[8,21]]]}},
                  {"type":"Feature","properties":{"objectType":"annotation"},
                   "geometry":{"type":"Polygon","coordinates":[[[35,22],[38,22],[38,27],[35,22]]]}}
                ]}
                """);
        var pixels = new BufferedImage(64, 64, BufferedImage.TYPE_INT_RGB);
        var server = new WrappedBufferedImageServer("test", pixels);
        var crop = new CroppedImageServer(server, ImageRegion.createInstance(10, 20, 16, 12, 0, 0));
        try (var image = new ImageData<>(crop)) {
            var result = ResultImporter.readPredictionsWithStats(image, List.of(file.toString()), "model", "run");
            assertEquals(2, result.objects().size());
            assertEquals(1, result.clipped());
            assertEquals(2, result.dropped());
            var detection = result.objects().getFirst();
            assertTrue(detection.isDetection());
            assertFalse(detection.isCell());
            var roi = detection.getROI();
            assertTrue(roi.getGeometry().isValid());
            assertEquals(16 * 12 - 4 * 4, roi.getArea());
            assertTrue(roi.contains(1, 1));
            assertFalse(roi.contains(4, 5));
            var point = result.objects().getLast().getROI();
            assertTrue(point.isPoint());
            assertEquals(5, point.getCentroidX());
            assertEquals(5, point.getCentroidY());
        }
    }

    @Test
    void clippingRetainsOnlyFragmentsOfTheOriginalDimension(@TempDir Path dir) throws Exception {
        var areas = dir.resolve("areas.geojson");
        Files.writeString(areas, """
                {"type":"Feature","properties":{"objectType":"annotation"},
                 "geometry":{"type":"MultiPolygon","coordinates":[
                   [[[-5,1],[5,1],[5,3],[-5,3],[-5,1]]],
                   [[[8,1],[15,1],[15,4],[8,4],[8,1]]],
                   [[[-1,5],[0,5],[0,6],[-1,6],[-1,5]]]]}}
                """);
        var other = dir.resolve("other.geojson");
        Files.writeString(other, """
                {"type":"FeatureCollection","features":[
                  {"type":"Feature","properties":{"objectType":"annotation"},
                   "geometry":{"type":"LineString","coordinates":[[-5,4],[12,4]]}},
                  {"type":"Feature","properties":{"objectType":"annotation"},
                   "geometry":{"type":"LineString","coordinates":[[-1,0],[0,0]]}},
                  {"type":"Feature","properties":{"objectType":"annotation"},
                   "geometry":{"type":"MultiPoint","coordinates":[[0,0],[9,9],[10,4],[1,10],[-1,0]]}}
                ]}
                """);
        var pixels = new BufferedImage(10, 10, BufferedImage.TYPE_INT_RGB);
        try (var image = new ImageData<>(new WrappedBufferedImageServer("test", pixels))) {
            var result = ResultImporter.readPredictionsWithStats(
                    image, List.of(areas.toString(), other.toString()), "model", null);
            assertEquals(3, result.objects().size());
            assertEquals(3, result.clipped());
            assertEquals(1, result.dropped());
            var roi = result.objects().getFirst().getROI();
            assertEquals(2, roi.getGeometry().getNumGeometries());
            assertEquals(16, roi.getArea());
            assertEquals(10, result.objects().get(1).getROI().getLength());
            assertEquals(2, result.objects().getLast().getROI().getNumPoints());
        }
    }

    @Test
    void selectionClipsInDisplayCoordinatesAndExportsInSlideCoordinates(@TempDir Path dir) throws Exception {
        var file = dir.resolve("test.geojson");
        var cell = PathObjects.createCellObject(ROIs.createRectangleROI(10, 20, 15, 12),
                ROIs.createRectangleROI(15, 23, 6, 4), PathClass.fromString("Stroma"));
        cell.getMeasurementList().put("score", 0.75);
        var inside = PathObjects.createDetectionObject(ROIs.createPointsROI(14, 22));
        var outside = PathObjects.createDetectionObject(ROIs.createPointsROI(22, 21));
        PathIO.exportObjectsAsGeoJSON(file, List.of(cell, inside, outside), PathIO.GeoJsonExportOptions.FEATURE_COLLECTION);
        var source = new WrappedBufferedImageServer("test", new BufferedImage(64, 64, BufferedImage.TYPE_INT_RGB));
        var crop = new CroppedImageServer(source, ImageRegion.createInstance(10, 20, 20, 20, 0, 0));
        try (var image = new ImageData<>(crop)) {
            var selection = PreparedGeometryFactory.prepare(ROIs.createRectangleROI(1, 1, 7, 9).getGeometry());
            var result = ResultImporter.readPredictionsWithStats(image, List.of(file.toString()),
                    "model", "run", selection, null);
            assertEquals(2, result.objects().size());
            assertEquals(1, result.clipped());
            assertEquals(1, result.dropped());
            var saved = dir.resolve("saved.geojson");
            ResultImporter.writePredictions(saved, result.objects(),
                    ImageServerCoordinates.displayRegionInFullSlideCoordinates(crop), new ProgressListener() {
                        public void onStatus(String message) {}
                        public void onHeartbeat(int seconds) {}
                    });
            var objects = PathIO.readObjects(saved.toFile());
            assertEquals(2, objects.size());
            var point = objects.stream().filter(o -> o.getROI().isPoint()).findFirst().orElseThrow();
            assertTrue(point.isDetection());
            assertFalse(point.isCell());
            assertEquals(14, point.getROI().getCentroidX());
            assertEquals(22, point.getROI().getCentroidY());
            var restored = objects.stream().filter(PathObject::isCell).findFirst().orElseThrow();
            assertEquals(63, restored.getROI().getArea());
            assertEquals(11, restored.getROI().getBoundsX());
            assertEquals(21, restored.getROI().getBoundsY());
            assertEquals(12, PathObjectTools.getNucleusROI(restored).getArea());
            assertEquals(15, PathObjectTools.getNucleusROI(restored).getBoundsX());
            assertEquals(0.75, restored.getMeasurementList().get("score"));
        }
    }

    @Test
    void clippedCellsKeepNucleiMeasurementsAndMetadata(@TempDir Path dir) throws Exception {
        var plane = ImagePlane.getPlane(2, 1);
        var cell = PathObjects.createCellObject(
                ROIs.createRectangleROI(10, 22, 15, 8, plane),
                ROIs.createRectangleROI(17, 23, 6, 4, plane),
                PathClass.fromString("Tissue: Stroma"));
        cell.setName("cell");
        cell.setColor(120, 130, 140);
        cell.getMetadata().put("source", "test");
        cell.getMeasurementList().put("score", 0.75);
        var file = dir.resolve("cell.geojson");
        PathIO.exportObjectsAsGeoJSON(file, List.of(cell), PathIO.GeoJsonExportOptions.FEATURE_COLLECTION);
        var pixels = new BufferedImage(64, 64, BufferedImage.TYPE_INT_RGB);
        var server = new WrappedBufferedImageServer("test", pixels);
        var crop = new CroppedImageServer(server, ImageRegion.createInstance(10, 20, 10, 10, 0, 0));
        try (var image = new ImageData<>(crop)) {
            var result = ResultImporter.readPredictionsWithStats(image, List.of(file.toString()), "model", "run");
            assertEquals(1, result.clipped());
            assertEquals(0, result.dropped());
            var imported = result.objects().getFirst();
            assertTrue(imported.isCell());
            assertEquals(plane, imported.getROI().getImagePlane());
            assertEquals(80, imported.getROI().getArea());
            var nucleus = PathObjectTools.getNucleusROI(imported);
            assertEquals(12, nucleus.getArea());
            assertEquals(7, nucleus.getBoundsX());
            assertEquals(3, nucleus.getBoundsY());
            assertEquals(cell.getID(), imported.getID());
            assertEquals("cell", imported.getName());
            assertEquals(cell.getColor(), imported.getColor());
            assertEquals("Tissue: Stroma", imported.getPathClass().toString());
            assertEquals("test", imported.getMetadata().get("source"));
            assertEquals("model", imported.getMetadata().get(ResultImporter.PREDICTION_KEY));
            assertEquals("run", imported.getMetadata().get(ResultImporter.RUN_KEY));
            assertEquals(0.75, imported.getMeasurementList().get("score"));
        }
    }

    @Test
    void openSlideOriginUsesBoundsWhenServerIsCropped() {
        var metadata = JsonParser.parseString("""
                {
                  "openslide.level[0].width": "272128",
                  "openslide.level[0].height": "294144",
                  "openslide.bounds-x": "2048",
                  "openslide.bounds-y": "14592",
                  "openslide.bounds-width": "100352",
                  "openslide.bounds-height": "168448"
                }
                """);

        var origin = ImageServerCoordinates.openSlideOriginFromMetadata(metadata, 100352, 168448);

        assertEquals(2048.0, origin.x());
        assertEquals(14592.0, origin.y());
    }

    @Test
    void openSlideRegionUsesBoundsWhenServerIsCropped() {
        var metadata = JsonParser.parseString("""
                {
                  "openslide.level[0].width": "272128",
                  "openslide.level[0].height": "294144",
                  "openslide.bounds-x": "2048",
                  "openslide.bounds-y": "14592",
                  "openslide.bounds-width": "100352",
                  "openslide.bounds-height": "168448"
                }
                """);

        var region = ImageServerCoordinates.openSlideRegionFromMetadata(metadata, 100352, 168448);

        assertEquals(2048.0, region.x());
        assertEquals(14592.0, region.y());
        assertEquals(100352.0, region.width());
        assertEquals(168448.0, region.height());
        assertEquals(true, region.bounded());
    }

    @Test
    void openSlideOriginIsSkippedWhenServerIsNotCropped() {
        var metadata = JsonParser.parseString("""
                {
                  "openslide.bounds-x": "2048",
                  "openslide.bounds-y": "14592",
                  "openslide.bounds-width": "100352",
                  "openslide.bounds-height": "168448"
                }
                """);

        var origin = ImageServerCoordinates.openSlideOriginFromMetadata(metadata, 272128, 294144);

        assertEquals(0.0, origin.x());
        assertEquals(0.0, origin.y());
    }

    @Test
    void openSlideRegionIsUnboundedWhenServerIsNotCropped() {
        var metadata = JsonParser.parseString("""
                {
                  "openslide.bounds-x": "2048",
                  "openslide.bounds-y": "14592",
                  "openslide.bounds-width": "100352",
                  "openslide.bounds-height": "168448"
                }
                """);

        var region = ImageServerCoordinates.openSlideRegionFromMetadata(metadata, 272128, 294144);

        assertEquals(0.0, region.x());
        assertEquals(0.0, region.y());
        assertEquals(272128.0, region.width());
        assertEquals(294144.0, region.height());
        assertEquals(false, region.bounded());
    }
}
