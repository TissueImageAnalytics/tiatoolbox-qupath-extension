package qupath.ext.tiatoolbox.core;

import com.google.gson.JsonParser;
import org.junit.jupiter.api.Test;
import qupath.ext.tiatoolbox.core.TrainingRequest.Options;

import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

class TrainingRequestTest {
    @Test
    void originalOptionsConstructorPreservesCappedTrainingDefaults() {
        var options = new TrainingRequest.Options("cpu", 1, 8, 1e-4, 224, 224, 0.5, 0.2, 250, 1, 0.01, 10);
        assertEquals("capped", options.sampling());
        assertEquals(0, options.min_fraction());
        assertEquals("", options.split_metadata_key());
        assertEquals("", options.group_metadata_key());
        assertFalse(options.include_predictions());
        assertFalse(options.ignore_unlabelled());
        assertEquals("light", options.augmentation());
        assertEquals(0, options.jitter());
        assertEquals("adam", options.optimizer());
        assertEquals("none", options.scheduler());
        assertEquals("loss", options.monitor());
        assertEquals(4, options.num_workers());
        assertEquals(0, options.inference_margin());
    }

    @Test
    void groupedOptionsMatchEveryFieldOfTheFlatScriptConstructor() {
        var grouped = new Options(
                new Options.Run("cpu", 3, 8, 17, 2, 10),
                new Options.Patches(128, 96, 1.5, 16),
                new Options.Validation(0.2, "fold", "patient"),
                new Options.Labels(true, false),
                new Options.Sampling("balanced", 250, 0.01, 0.07, 512),
                new Options.Augmentation("light", 4),
                new Options.Optimization("adamw", 1e-3, 1e-4, "cosine", "dice"));
        var flat = new Options("cpu", 3, 8, 1e-3, 128, 96, 1.5, 0.2, 250, 17, 0.01, 10,
                "fold", true, "balanced", 0.07, 512, "light", 4, "adamw", 1e-4, "cosine", "dice", 2, 16,
                "patient", false);
        assertEquals(flat, grouped);
    }

    @Test
    void slidesCarryQuPathsPixelSizeOnlyWhenCalibrated() {
        var calibrated = new TrainingRequest.Slide("tile", "tile.png", "tile.geojson", "train", 0, 0,
                List.of(0.5, 0.25));
        var json = JsonParser.parseString(new com.google.gson.Gson().toJson(calibrated)).getAsJsonObject();
        assertEquals(0.5, json.getAsJsonArray("mpp").get(0).getAsDouble());
        assertEquals(0.25, json.getAsJsonArray("mpp").get(1).getAsDouble());
        var original = new TrainingRequest.Slide("slide", "slide.svs", "slide.geojson", "val", 1, 2);
        assertFalse(JsonParser.parseString(new com.google.gson.Gson().toJson(original)).getAsJsonObject().has("mpp"));
    }

    @Test
    void serializesTheResolvedSplitAndTrainingAndInferenceSettings() {
        var options = new TrainingRequest.Options("cpu", 2, 4, 1e-3, 128, 96, 2.0, 0.2, 250, 7, 0.01, 10,
                "fold", true, "balanced", 0.07, 512, "light", 8, "adamw", 1e-4, "cosine", "dice", 0, 16,
                "patient", true);
        var request = new TrainingRequest("semantic_segmentation", List.of(
                new TrainingRequest.Slide("sample", "sample.tif", "sample.geojson", "train", 0, 0)),
                List.of("Z", "A"), Map.of("Z", 0, "A", 1),
                new TrainingRequest.ModelSpec("CompactUNet", "unet", false), options, "run");
        var json = JsonParser.parseString(request.toJson()).getAsJsonObject();
        assertEquals("train", json.getAsJsonArray("slides").get(0).getAsJsonObject().get("split").getAsString());
        assertEquals(0, json.getAsJsonObject("class_mapping").get("Z").getAsInt());
        assertEquals("CompactUNet", json.getAsJsonObject("model").get("model_type").getAsString());
        var fields = json.getAsJsonObject("options");
        assertEquals("fold", fields.get("split_metadata_key").getAsString());
        assertEquals("patient", fields.get("group_metadata_key").getAsString());
        assertTrue(fields.get("include_predictions").getAsBoolean());
        assertTrue(fields.get("ignore_unlabelled").getAsBoolean());
        assertEquals("balanced", fields.get("sampling").getAsString());
        assertEquals(0.07, fields.get("min_fraction").getAsDouble());
        assertEquals(512, fields.get("samples_per_epoch").getAsInt());
        assertEquals("light", fields.get("augmentation").getAsString());
        assertEquals(8, fields.get("jitter").getAsInt());
        assertEquals("adamw", fields.get("optimizer").getAsString());
        assertEquals(1e-4, fields.get("weight_decay").getAsDouble());
        assertEquals("cosine", fields.get("scheduler").getAsString());
        assertEquals("dice", fields.get("monitor").getAsString());
        assertEquals(0, fields.get("num_workers").getAsInt());
        assertEquals(16, fields.get("inference_margin").getAsInt());
        assertEquals(96, fields.get("stride").getAsInt());
    }
}
