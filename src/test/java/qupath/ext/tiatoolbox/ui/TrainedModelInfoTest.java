package qupath.ext.tiatoolbox.ui;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.yaml.snakeyaml.error.YAMLException;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

class TrainedModelInfoTest {
    private static final String CONFIG = """
            architecture:
              class: vanilla.CNNModel
              kwargs: {backbone: resnet18, num_classes: 2}
            ioconfig:
              class: io_config.IOPatchPredictorConfig
              kwargs:
                input_resolutions:
                - units: mpp
                  resolution: 16.0
                patch_input_shape: [128, 128]
                stride_shape: [64, 64]
            class_dict: {1: Positive, 0: Negative}
            weights: best_model_weights.pth
            """;

    @Test
    void previewsFolderAndYamlInClassIdOrder(@TempDir Path dir) throws IOException {
        var config = Files.writeString(dir.resolve("model_config.yaml"), CONFIG);
        var info = TrainedModelInfo.read(dir);
        assertEquals(info, TrainedModelInfo.read(config));
        assertEquals("CNNModel (resnet18)", info.architecture());
        assertEquals("training.task.patch-classification", info.taskKey());
        assertEquals("Negative, Positive", info.classes());
        assertEquals("128 × 128", info.patch());
        assertEquals("64 × 64", info.stride());
        assertEquals("16.0 mpp", info.resolution());
        assertEquals(6, info.grid().estimate(2500, 2000));
    }

    @Test
    void estimateRespectsStrideOrderAndSkipsUnknownUnits(@TempDir Path dir) throws IOException {
        var config = dir.resolve("model_config.yaml");
        Files.writeString(config, CONFIG.replace("[64, 64]", "[16, 32]"));
        assertEquals(10, TrainedModelInfo.read(dir).grid().estimate(5120, 256));
        Files.writeString(config, CONFIG.replace("units: mpp", "units: power"));
        org.junit.jupiter.api.Assertions.assertNull(TrainedModelInfo.read(dir).grid());
    }

    @Test
    void checksTheRecordedWeightsRelativeToTheYamlBeforeHandoff(@TempDir Path dir) throws IOException {
        var config = Files.writeString(dir.resolve("model_config.yaml"), CONFIG);
        assertThrows(IOException.class, () -> TrainedModelInfo.readComplete(dir));
        var weights = Files.createFile(dir.resolve("best_model_weights.pth"));
        assertThrows(IOException.class, () -> TrainedModelInfo.readComplete(config));
        Files.write(weights, new byte[]{1});
        assertEquals(TrainedModelInfo.read(dir), TrainedModelInfo.readComplete(config));
        Files.writeString(config, CONFIG.replace("best_model_weights.pth", "other.pth"));
        assertThrows(IOException.class, () -> TrainedModelInfo.readComplete(dir));
    }

    @Test
    void segmentorPreviewUsesExportedIoConfig(@TempDir Path dir) throws IOException {
        Files.writeString(dir.resolve("model_config.yaml"), CONFIG
                .replace("IOPatchPredictorConfig", "IOSegmentorConfig")
                .replace("vanilla.CNNModel", "efficientunet_tissue_mask_model.EfficientUNetTissueMaskModel")
                .replace("backbone: resnet18, ", ""));
        var info = TrainedModelInfo.read(dir);
        assertEquals("EfficientUNetTissueMaskModel", info.architecture());
        assertEquals("training.task.semantic-segmentation", info.taskKey());
    }

    @Test
    void previewShowsCentralOutputAndPreservesForegroundClassZero(@TempDir Path dir) throws IOException {
        Files.writeString(dir.resolve("model_config.yaml"), """
                architecture:
                  class: qupath_tiatoolbox.compact_unet.CompactUNet
                  kwargs:
                    inference_margin: 32
                    class_dict: {1: Stroma, 0: Epithelium}
                ioconfig:
                  class: io_config.IOSegmentorConfig
                  kwargs:
                    input_resolutions: [{units: mpp, resolution: 1.0}]
                    patch_input_shape: [256, 256]
                    patch_output_shape: [192, 192]
                    stride_shape: [192, 192]
                """);
        var info = TrainedModelInfo.read(dir);
        assertEquals("CompactUNet", info.architecture());
        assertEquals("Epithelium, Stroma", info.classes());
        assertEquals("256 × 256 → 192 × 192", info.patch());
        assertEquals("192 × 192", info.stride());
    }

    @Test
    void previewOnlyAcceptsPlainYaml(@TempDir Path dir) throws IOException {
        Files.writeString(dir.resolve("model_config.yaml"), "!!java.util.HashMap {}");
        assertThrows(YAMLException.class, () -> TrainedModelInfo.read(dir));
    }
}
