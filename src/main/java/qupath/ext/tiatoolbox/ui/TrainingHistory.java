package qupath.ext.tiatoolbox.ui;

import com.google.gson.Gson;
import com.google.gson.GsonBuilder;
import com.google.gson.JsonObject;
import com.google.gson.JsonParseException;
import com.google.gson.Strictness;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.TreeMap;

/** A snapshot of the completed epochs in a live or saved training run. */
record TrainingHistory(int totalEpochs, int trainSamples, int valSamples, int balancedDraws,
                       String bestMetric, int bestEpoch, Double bestValue,
                       Map<Integer, String> classNames, List<Epoch> epochs, Path modelDirectory) {
    private static final Gson GSON = new GsonBuilder().setStrictness(Strictness.STRICT).create();

    TrainingHistory {
        classNames = Collections.unmodifiableMap(new TreeMap<>(classNames));
        epochs = List.copyOf(epochs);
    }

    record Epoch(int number, Map<String, Double> metrics) {
        Epoch {
            // Null scores (e.g. absent classes) must keep their keys for chart selection.
            var copy = new LinkedHashMap<>(metrics);
            copy.replaceAll((key, value) -> value != null && Double.isFinite(value) ? value : null);
            metrics = Collections.unmodifiableMap(copy);
        }

        Double value(String key) {
            return metrics.get(key);
        }
    }

    boolean hasMetric(String key) {
        return epochs.stream().anyMatch(epoch -> epoch.metrics().containsKey(key));
    }

    Epoch best() {
        return epochs.stream().filter(epoch -> epoch.number() == bestEpoch).findFirst().orElse(null);
    }

    Epoch latest() {
        return epochs.isEmpty() ? null : epochs.getLast();
    }

    /** Use recent epoch times, excluding first-epoch worker startup. */
    long remainingSeconds() {
        if (epochs.size() < 2 || latest().number() >= totalEpochs) return 0;
        double average = epochs.subList(Math.max(1, epochs.size() - 5), epochs.size()).stream()
                .map(e -> e.value("epoch_time"))
                .filter(seconds -> seconds != null && seconds > 0)
                .mapToDouble(Double::doubleValue).average().orElse(0);
        return Math.round(average * (totalEpochs - latest().number()));
    }

    private record Options(int epochs, boolean ignore_unlabelled, String sampling, int samples_per_epoch) {}

    private record Config(String task_type, Options options, Map<String, Integer> class_mapping,
                          Integer train_samples, Integer val_samples, String best_metric,
                          int best_epoch, Double best_value) {}

    static TrainingHistory read(Path runDir) throws IOException {
        return read(runDir, true);
    }

    static TrainingHistory read(Path runDir, boolean checkExport) throws IOException {
        var config = readJson(runDir.resolve("training_config.json"), Config.class);
        if (config.options == null || config.options.epochs < 1 || config.task_type == null
                || config.train_samples == null || config.train_samples < 0
                || config.val_samples == null || config.val_samples < 0
                || config.best_metric == null || config.best_metric.isBlank()
                || config.class_mapping == null || config.class_mapping.isEmpty()) {
            throw new IOException("Invalid training_config.json in " + runDir);
        }
        var names = new TreeMap<Integer, String>();
        if ("semantic_segmentation".equals(config.task_type) && !config.options.ignore_unlabelled) {
            names.put(0, "Background");
        }
        for (var entry : config.class_mapping.entrySet()) {
            var id = entry.getValue();
            if (id == null || id < 0 || names.put(id, entry.getKey()) != null) {
                throw new IOException("Invalid class mapping in " + runDir);
            }
        }

        // Python publishes history before updating the checkpoint summary. Display
        // only a checkpoint confirmed by both files, never a guess from the curve.
        var epochs = readEpochs(runDir.resolve("history.json"));
        boolean confirmed = config.best_value != null && epochs.stream().anyMatch(epoch ->
                epoch.number() == config.best_epoch && config.best_value.equals(epoch.value(config.best_metric)));
        Path modelDirectory = null;
        if (confirmed && checkExport) {
            try {
                var export = TrainedModelInfo.readComplete(runDir);
                if (export.taskKey().equals("training.task." + config.task_type.replace('_', '-'))) {
                    modelDirectory = runDir;
                }
            } catch (IOException | RuntimeException ignored) {
                // A copied history remains useful without the matching model export.
            }
        }
        int draws = "balanced".equals(config.options.sampling) ? config.options.samples_per_epoch : 0;
        return new TrainingHistory(config.options.epochs, config.train_samples, config.val_samples, draws,
                config.best_metric, confirmed ? config.best_epoch : 0, confirmed ? config.best_value : null,
                names, epochs, modelDirectory);
    }

    private static List<Epoch> readEpochs(Path path) throws IOException {
        var epochs = new ArrayList<Epoch>();
        if (Files.notExists(path)) {
            return epochs;
        }
        for (var row : readJson(path, JsonObject[].class)) {
            if (row == null) {
                throw new IOException("Missing epoch data in " + path);
            }
            var metrics = new LinkedHashMap<String, Double>();
            for (var entry : row.entrySet()) {
                var value = entry.getValue();
                if (value.isJsonNull()) {
                    metrics.put(entry.getKey(), null);
                } else if (value.isJsonPrimitive() && value.getAsJsonPrimitive().isNumber()) {
                    metrics.put(entry.getKey(), value.getAsDouble());
                } else {
                    throw new IOException("Invalid metric " + entry.getKey() + " in " + path);
                }
            }
            var number = metrics.get("epoch");
            if (number == null || number < 1 || number != number.intValue()
                    || (!epochs.isEmpty() && number <= epochs.getLast().number())) {
                throw new IOException("Invalid epoch number in " + path);
            }
            epochs.add(new Epoch(number.intValue(), metrics));
        }
        return epochs;
    }

    private static <T> T readJson(Path path, Class<T> type) throws IOException {
        try (var reader = Files.newBufferedReader(path)) {
            var data = GSON.fromJson(reader, type);
            if (data == null) {
                throw new IOException("Missing JSON data in " + path);
            }
            return data;
        } catch (JsonParseException e) {
            throw new IOException("Invalid JSON in " + path, e);
        }
    }
}
