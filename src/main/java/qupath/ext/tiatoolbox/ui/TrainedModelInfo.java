package qupath.ext.tiatoolbox.ui;

import org.yaml.snakeyaml.LoaderOptions;
import org.yaml.snakeyaml.Yaml;
import org.yaml.snakeyaml.constructor.SafeConstructor;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Comparator;
import java.util.List;
import java.util.Map;
import java.util.stream.Collectors;

/** Preview of a TIAToolbox ModelExport. Python loads the actual model and weights. */
public record TrainedModelInfo(String architecture, String taskKey, String classes,
                               String patch, String stride, String resolution, TileGrid grid) {
    public static final String CONFIG_FILENAME = "model_config.yaml";

    /** The saved IO configuration orders stride by height, then width. */
    public record TileGrid(double mpp, int strideY, int strideX) {
        static TileGrid from(Map<?, ?> input, Object stride) {
            if ("mpp".equals(input.get("units")) && input.get("resolution") instanceof Number resolution
                    && stride instanceof List<?> dims && dims.size() == 2
                    && dims.get(0) instanceof Number y && dims.get(1) instanceof Number x
                    && resolution.doubleValue() > 0 && y.intValue() > 0 && x.intValue() > 0)
                return new TileGrid(resolution.doubleValue(), y.intValue(), x.intValue());
            return null;
        }

        long estimate(double widthMicrons, double heightMicrons) {
            return (long) (Math.ceil(widthMicrons / (mpp * strideX)) * Math.ceil(heightMicrons / (mpp * strideY)));
        }
    }

    static Path configPath(Path path) {
        return Files.isDirectory(path) ? path.resolve(CONFIG_FILENAME) : path;
    }

    static TrainedModelInfo read(Path path) throws IOException {
        return read(path, false);
    }

    /** Check the recorded weights are present. Python validates the tensors when the model runs. */
    static TrainedModelInfo readComplete(Path path) throws IOException {
        return read(path, true);
    }

    private static TrainedModelInfo read(Path path, boolean requireWeights) throws IOException {
        var yaml = new Yaml(new SafeConstructor(new LoaderOptions()));
        var config = configPath(path);
        try (var reader = Files.newBufferedReader(config)) {
            Map<?, ?> root = yaml.load(reader);
            if (requireWeights) {
                if (!(root.get("weights") instanceof String file) || file.isBlank()) {
                    throw new IOException("No weights specified in " + config);
                }
                var weights = config.resolveSibling(file);
                if (!Files.isRegularFile(weights) || !Files.isReadable(weights) || Files.size(weights) == 0) {
                    throw new IOException("Missing or empty model weights at " + weights);
                }
            }
            var architecture = (Map<?, ?>) root.get("architecture");
            var model = simpleName(architecture.get("class"));
            if (architecture.get("kwargs") instanceof Map<?, ?> args && args.get("backbone") != null) {
                model += " (" + args.get("backbone") + ")";
            }
            var io = (Map<?, ?>) root.get("ioconfig");
            var taskKey = switch (simpleName(io.get("class"))) {
                case "IOPatchPredictorConfig" -> "training.task.patch-classification";
                case "IOSegmentorConfig" -> "training.task.semantic-segmentation";
                default -> throw new IllegalArgumentException("Unsupported model IO configuration");
            };
            var options = (Map<?, ?>) io.get("kwargs");
            var input = (Map<?, ?>) ((List<?>) options.get("input_resolutions")).getFirst();
            Object labels = root.get("class_dict");
            if (labels == null && architecture.get("kwargs") instanceof Map<?, ?> args) {
                labels = args.get("class_dict");
            }
            String classes = labels instanceof Map<?, ?> dict
                    ? dict.entrySet().stream()
                        .sorted(Comparator.comparingInt(e -> Integer.parseInt(e.getKey().toString())))
                        .map(e -> e.getValue().toString()).collect(Collectors.joining(", "))
                    : "—";
            String patch = shape(options.get("patch_input_shape"));
            if (options.get("patch_output_shape") instanceof List<?> output
                    && output.size() == 2 && !output.equals(options.get("patch_input_shape"))) {
                patch += " → " + shape(output);
            }
            return new TrainedModelInfo(model, taskKey, classes,
                    patch, shape(options.get("stride_shape")),
                    input.get("resolution") + " " + input.get("units"),
                    TileGrid.from(input, options.get("stride_shape")));
        }
    }

    private static String simpleName(Object qualifiedName) {
        var name = qualifiedName.toString();
        return name.substring(name.lastIndexOf('.') + 1);
    }

    private static String shape(Object value) {
        if (value instanceof List<?> dims && dims.size() == 2) {
            return dims.get(0) + " × " + dims.get(1);
        }
        return "?";
    }
}
