package qupath.ext.tiatoolbox.ui;

import org.junit.jupiter.api.Test;
import qupath.ext.tiatoolbox.TIAToolbox;
import qupath.ext.tiatoolbox.core.InferenceResponse;
import qupath.lib.objects.PathObjects;
import qupath.lib.regions.ImagePlane;
import qupath.lib.roi.ROIs;

import java.io.IOException;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

class InferenceSummaryTest {

    @Test
    void distinguishesExportFailuresFromEdgeClippingAndCountsEachImportOnce() {
        var summary = new InferenceSummary();
        assertEquals("Added 0 objects", summary.describe());
        var item = PathObjects.createAnnotationObject(ROIs.createRectangleROI(0, 0, 8, 8, ImagePlane.getDefaultPlane()));
        summary.include(new TIAToolbox.Predictions(List.of(item), 0, 0, null));
        assertEquals("Added 1 object", summary.describe());
        summary.include(new TIAToolbox.Predictions(List.of(item), 1, 2,
                new InferenceResponse.Geometry(3, 1, 7)));
        summary.include(new TIAToolbox.Predictions(List.of(), 0, 0,
                new InferenceResponse.Geometry(0, 0, 3)));
        summary.failed("Slide 4", new IOException("Save changes"));
        var text = summary.describe();
        assertTrue(text.startsWith("Added 2 objects"));
        assertTrue(text.contains("1 repaired"));
        assertTrue(text.contains("10 skipped during export"));
        assertTrue(text.contains("1 clipped"));
        assertTrue(text.contains("2 outside"));
        assertTrue(text.contains("1 failure. Last error on Slide 4 — Save changes"));
    }
}
