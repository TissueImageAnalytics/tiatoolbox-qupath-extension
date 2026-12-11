package qupath.ext.tiatoolbox.ui;

import org.junit.jupiter.api.Test;
import qupath.ext.tiatoolbox.core.ProgressListener;
import qupath.ext.tiatoolbox.core.ResultImporter;
import qupath.lib.images.ImageData;
import qupath.lib.images.servers.WrappedBufferedImageServer;
import qupath.lib.objects.PathObject;
import qupath.lib.objects.PathObjects;
import qupath.lib.roi.ROIs;

import java.awt.image.BufferedImage;
import java.util.List;
import java.util.Set;
import java.util.concurrent.CancellationException;

import static org.junit.jupiter.api.Assertions.*;

class InferenceTargetTest {
    private static PathObject tagged(String model, String run) {
        var obj = PathObjects.createAnnotationObject(ROIs.createRectangleROI(0, 0, 16, 16));
        obj.getMetadata().put(ResultImporter.PREDICTION_KEY, model);
        obj.getMetadata().put(ResultImporter.RUN_KEY, run);
        return obj;
    }

    @Test
    void replaceOnlyOneChosenRunAfterSuccessfulImport() throws Exception {
        var pixels = new BufferedImage(16, 16, BufferedImage.TYPE_BYTE_GRAY);
        try (var data = new ImageData<>(new WrappedBufferedImageServer("test", pixels))) {
            var old = tagged("model", "run1");
            var manual = PathObjects.createAnnotationObject(ROIs.createRectangleROI(2, 2, 5, 5));
            old.addChildObject(manual);
            var other = tagged("different model", "run1");
            var keep = tagged("model", "run2");
            var untagged = tagged("model", "run1");
            var hierarchy = data.getHierarchy();
            hierarchy.addObjects(List.of(old, other, keep, untagged));
            var runs = InferenceTarget.previousRuns(data, "model");
            assertEquals(Set.of("run1", "run2"), runs.keySet());
            var target = InferenceTarget.current(null, data, runs.get("run1"));
            var listener = new ProgressListener() {
                boolean cancel;
                public void onStatus(String message) {}
                public void onHeartbeat(int seconds) {}
                public boolean isCancelled() { return cancel; }
            };
            untagged.getMetadata().clear();
            var fresh = tagged("model", "run3");
            listener.cancel = true;
            assertThrows(CancellationException.class, () -> target.commit(data, List.of(fresh), listener));
            listener.cancel = false;
            target.commit(data, List.of(), listener);
            assertTrue(hierarchy.getAnnotationObjects().contains(old));
            assertFalse(hierarchy.getAnnotationObjects().contains(fresh));
            target.commit(data, List.of(fresh), listener);
            assertEquals(Set.of(manual, other, keep, untagged, fresh), Set.copyOf(hierarchy.getAnnotationObjects()));
        }
    }
}
