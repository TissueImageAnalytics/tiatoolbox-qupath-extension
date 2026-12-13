package qupath.ext.tiatoolbox.ui;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.*;

class TrainingHistoryTest {
    private static final String CONFIG = """
            {
              "task_type": "semantic_segmentation",
              "class_mapping": {"Stroma": 2, "Tumour": 1},
              "options": {"epochs": 5, "ignore_unlabelled": false},
              "train_samples": 17, "val_samples": 4,
              "best_metric": "val_dice"
            }
            """;

    private static final String HISTORY = """
            [
              {"epoch": 1.0, "lr": 0.001, "train_loss": 0.9, "val_dice": 0.75, "val_dice_2": null},
              {"epoch": 2.0, "lr": 0.0005, "train_loss": 0.8, "val_dice": 0.7, "epoch_time": 12.5}
            ]
            """;

    @TempDir Path dir;

    private void writeBest(int epoch, double value) throws IOException {
        Files.writeString(dir.resolve("training_config.json"), CONFIG.replace(
                "\"best_metric\"", "\"best_epoch\": " + epoch + ", \"best_value\": " + value + ", \"best_metric\""));
    }

    @Test
    void estimatesTimeUsingRecentEpochsAndSkipsStartupAndUnavailableValues() throws IOException {
        Files.writeString(dir.resolve("training_config.json"), CONFIG);
        Files.writeString(dir.resolve("history.json"), """
                [{"epoch":1,"epoch_time":87},{"epoch":2,"epoch_time":10},
                 {"epoch":3,"epoch_time":null},{"epoch":4,"epoch_time":12}]
                """);
        assertEquals(11, TrainingHistory.read(dir).remainingSeconds());
        Files.writeString(dir.resolve("history.json"), "[{\"epoch\":1,\"epoch_time\":65}]");
        assertEquals(0, TrainingHistory.read(dir).remainingSeconds());
        Files.writeString(dir.resolve("history.json"), "[{\"epoch\":1},{\"epoch\":5,\"epoch_time\":10}]");
        assertEquals(0, TrainingHistory.read(dir).remainingSeconds());
    }

    @Test
    void readsBeforeAndBetweenEpochUpdates() throws IOException {
        Files.writeString(dir.resolve("training_config.json"), CONFIG);
        var initial = TrainingHistory.read(dir);
        assertEquals(5, initial.totalEpochs());
        assertEquals(17, initial.trainSamples());
        assertEquals(0, initial.balancedDraws());
        assertEquals(4, initial.valSamples());
        assertEquals(List.of("Background", "Tumour", "Stroma"), List.copyOf(initial.classNames().values()));
        assertTrue(initial.epochs().isEmpty());
        assertNull(initial.latest());
        assertNull(initial.best());
        assertFalse(initial.hasMetric("val_dice"));

        Files.writeString(dir.resolve("history.json"), HISTORY);
        var updating = TrainingHistory.read(dir);
        assertEquals(2, updating.latest().number());
        assertNull(updating.best());
        assertNull(updating.bestValue());

        writeBest(1, 0.75);
        var saved = TrainingHistory.read(dir);
        assertEquals(1, saved.bestEpoch());
        assertEquals("val_dice", saved.bestMetric());
        assertEquals(0.75, saved.bestValue());
        assertEquals(saved.epochs().getFirst(), saved.best());
        assertEquals(0.0005, saved.latest().value("lr"));
        assertEquals(12.5, saved.latest().value("epoch_time"));
        assertTrue(saved.hasMetric("val_dice_2"));
        assertFalse(saved.hasMetric("val_dice_3"));
        assertNull(saved.best().value("val_dice_2"));
        assertNull(saved.latest().value("val_dice_2"));
        assertThrows(UnsupportedOperationException.class, () -> saved.epochs().clear());
        assertThrows(UnsupportedOperationException.class, () -> saved.classNames().clear());
        assertThrows(UnsupportedOperationException.class, () -> saved.best().metrics().clear());
    }

    @Test
    void distinguishesBalancedDrawsFromEligibleExamples() throws IOException {
        Files.writeString(dir.resolve("training_config.json"), CONFIG.replace(
                "\"epochs\": 5", "\"epochs\": 5, \"sampling\": \"balanced\", \"samples_per_epoch\": 32"));
        var history = TrainingHistory.read(dir);
        assertEquals(17, history.trainSamples());
        assertEquals(32, history.balancedDraws());
    }

    @Test
    void offersOnlyTheConfirmedExportAndKeepsHistoryReadableWhenItIsMissing() throws IOException {
        Files.writeString(dir.resolve("history.json"), HISTORY);
        writeBest(1, 0.75);
        assertNull(TrainingHistory.read(dir).modelDirectory());
        Files.writeString(dir.resolve("model_config.yaml"), """
                architecture: {class: qupath_tiatoolbox.compact_unet.CompactUNet}
                ioconfig:
                  class: io_config.IOSegmentorConfig
                  kwargs:
                    input_resolutions: [{units: mpp, resolution: 1.0}]
                    patch_input_shape: [128, 128]
                    stride_shape: [128, 128]
                weights: best_model_weights.pth
                """);
        Files.write(dir.resolve("best_model_weights.pth"), new byte[]{1});
        assertEquals(dir, TrainingHistory.read(dir).modelDirectory());
        assertNull(TrainingHistory.read(dir, false).modelDirectory());
        var config = dir.resolve("training_config.json");
        Files.writeString(config, Files.readString(config).replace("semantic_segmentation", "patch_classification"));
        assertNull(TrainingHistory.read(dir).modelDirectory());
        writeBest(1, 0.8);
        assertNull(TrainingHistory.read(dir).modelDirectory());
        writeBest(1, 0.75);
        Files.writeString(dir.resolve("model_config.yaml"), "invalid: [");
        var history = TrainingHistory.read(dir);
        assertNull(history.modelDirectory());
        assertEquals(1, history.best().number());
    }

    @Test
    void suppressesUnconfirmedBestValues() throws IOException {
        Files.writeString(dir.resolve("history.json"), HISTORY);
        writeBest(3, 0.9);
        assertNull(TrainingHistory.read(dir).best());
        writeBest(1, 0.2);
        var history = TrainingHistory.read(dir);
        assertNull(history.best());
        assertNull(history.bestValue());
        assertEquals(0, history.bestEpoch());
    }

    @Test
    void preservesClassZeroForPartialAnnotationsAndClassification() throws IOException {
        String foreground = CONFIG.replace("false", "true").replace("\"Stroma\": 2", "\"Stroma\": 0");
        Files.writeString(dir.resolve("training_config.json"), foreground);
        assertEquals("Stroma", TrainingHistory.read(dir).classNames().get(0));

        Files.writeString(dir.resolve("training_config.json"), foreground
                .replace("semantic_segmentation", "patch_classification")
                .replace("true", "false")
                .replace("val_dice", "train_loss")
                .replace("\"val_samples\": 4", "\"val_samples\": 0"));
        Files.writeString(dir.resolve("history.json"), """
                [{"epoch": 1, "train_loss": 0.51, "train_accuracy": 0.8, "train_f1": 0.78}]
                """);
        var classification = TrainingHistory.read(dir);
        assertEquals("Stroma", classification.classNames().get(0));
        assertEquals(0.8, classification.latest().value("train_accuracy"));
        assertEquals(0.78, classification.latest().value("train_f1"));
        assertFalse(classification.hasMetric("val_loss"));
    }

    @Test
    void hidesNonFiniteScoresWithoutDroppingKeys() {
        var epoch = new TrainingHistory.Epoch(1, Map.of(
                "train_loss", Double.POSITIVE_INFINITY, "val_iou_1", Double.NaN));
        assertNull(epoch.value("train_loss"));
        assertNull(epoch.value("val_iou_1"));
        assertTrue(epoch.metrics().containsKey("val_iou_1"));
    }

    @Test
    void rejectsMissingConfigurationAndMalformedFiles() throws IOException {
        assertThrows(IOException.class, () -> TrainingHistory.read(dir));
        for (String invalid : List.of("", "null", "{}", "{", "[]")) {
            Files.writeString(dir.resolve("training_config.json"), invalid);
            assertThrows(IOException.class, () -> TrainingHistory.read(dir), invalid);
        }
        Files.writeString(dir.resolve("training_config.json"), CONFIG);
        for (String invalid : List.of("", "[", "{}", "[null]", "[{}]", "[{\"epoch\": 1.5}]",
                "[{\"epoch\": 1, \"lr\": \"x\"}]")) {
            Files.writeString(dir.resolve("history.json"), invalid);
            assertThrows(IOException.class, () -> TrainingHistory.read(dir), invalid);
        }
    }
}
