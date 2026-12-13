package qupath.ext.tiatoolbox.ui;

import java.nio.file.Path;
import java.text.MessageFormat;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Random;
import java.util.ResourceBundle;
import java.util.TreeSet;

/** Resolve project choices before creating any training files. */
final class TrainingPlan {
    private static final ResourceBundle RES =
            ResourceBundle.getBundle("qupath.ext.tiatoolbox.ui.strings");

    private TrainingPlan() {}

    // Written by QuPath's SplitProjectTrainingCommand (an optional extension).
    static final String QUPATH_SPLIT = "Train/Validation/Test type";

    static String splitValue(String value) {
        if (value == null) return "";
        return switch (value.strip().toLowerCase(Locale.ROOT)) {
            case "train" -> "train";
            case "val", "validation" -> "val";
            case "test" -> "test";
            case "none" -> "none";
            default -> "";
        };
    }

    record MetadataFields(List<String> splits, List<String> groups) {}

    /** Inspect only populated metadata. Missing values matter only on participating images. */
    static MetadataFields metadataFields(List<Map<String, String>> metadata) {
        var keys = new HashSet<String>();
        var training = new HashSet<String>();
        var invalid = new HashSet<String>();
        for (var row : metadata) {
            row.forEach((key, value) -> {
                if (key.isBlank()) return;
                keys.add(key);
                if (value == null || value.isBlank() || invalid.contains(key)) return;
                switch (splitValue(value)) {
                    case "train" -> training.add(key);
                    case "" -> invalid.add(key);
                }
            });
        }
        var groups = keys.stream().sorted(String.CASE_INSENSITIVE_ORDER).toList();
        var splits = groups.stream().filter(k -> training.contains(k) && !invalid.contains(k)).toList();
        return new MetadataFields(splits, groups);
    }

    static Map<String, Integer> classMapping(List<String> selected, List<String> projectOrder,
                                             boolean segmentation, boolean ignoreUnlabelled) {
        var remaining = new TreeSet<>(selected);
        var mapping = new LinkedHashMap<String, Integer>();
        if (segmentation && ignoreUnlabelled) {
            for (var name : projectOrder) {
                if (name != null && remaining.remove(name)) {
                    mapping.put(name, mapping.size());
                }
            }
        }
        int offset = segmentation && !ignoreUnlabelled ? 1 : 0;
        for (var name : remaining) {
            mapping.put(name, offset + mapping.size());
        }
        return mapping;
    }

    record SplitInput(String imageName, String metadataValue, Path source, String group) {
        SplitInput(String imageName, String metadataValue, Path source) {
            this(imageName, metadataValue, source, null);
        }
    }

    static List<String> split(List<SplitInput> inputs, String key, double fraction, int seed,
                              boolean requireValidation) {
        return split(inputs, key, "", fraction, seed, requireValidation);
    }

    /** Split whole groups, retaining project order and never dividing one source file. */
    static List<String> split(List<SplitInput> inputs, String key, String groupKey, double fraction,
                              int seed, boolean requireValidation) {
        var sourceGroups = new LinkedHashMap<Path, String>();
        var assignments = new LinkedHashMap<String, String>();
        for (var input : inputs) {
            String group;
            if (groupKey.isBlank()) {
                group = sourceGroups.computeIfAbsent(input.source(), Path::toString);
            } else {
                group = input.group() == null ? "" : input.group().trim();
                if (group.isEmpty()) {
                    throw new IllegalArgumentException(MessageFormat.format(
                            RES.getString("training.error.group-missing"), input.imageName(), groupKey));
                }
                String previous = sourceGroups.putIfAbsent(input.source(), group);
                if (previous != null && !previous.equals(group)) {
                    throw new IllegalArgumentException(MessageFormat.format(
                            RES.getString("training.error.group-source"), input.source(), groupKey));
                }
            }
            if (key.isBlank()) {
                assignments.put(group, "train");
                continue;
            }
            var value = input.metadataValue();
            var split = splitValue(value);
            if (!split.equals("train") && !split.equals("val")) {
                throw new IllegalArgumentException(MessageFormat.format(
                        RES.getString("training.error.split-value"), input.imageName(), key,
                        value == null || value.isBlank() ? RES.getString("training.split.missing") : value));
            }
            var previous = assignments.putIfAbsent(group, split);
            if (previous != null && !previous.equals(split)) {
                var message = groupKey.isBlank() ? "training.error.split-conflict" : "training.error.group-conflict";
                throw new IllegalArgumentException(MessageFormat.format(RES.getString(message), group, key, groupKey));
            }
        }
        if (key.isBlank() && fraction > 0) {
            var groups = new ArrayList<>(assignments.keySet());
            if (groups.size() < 2) {
                throw new IllegalArgumentException(RES.getString("training.error.split-groups"));
            }
            Collections.shuffle(groups, new Random(seed));
            int count = Math.max(1, (int) Math.round(fraction * groups.size()));
            for (int i = 0; i < Math.min(count, groups.size() - 1); i++) {
                assignments.put(groups.get(i), "val");
            }
        }
        if (!assignments.containsValue("train")) {
            throw new IllegalArgumentException(RES.getString("training.error.split-train"));
        }
        if (requireValidation && !assignments.containsValue("val")) {
            throw new IllegalArgumentException(RES.getString("training.error.split-dice"));
        }
        return inputs.stream().map(input -> assignments.get(sourceGroups.get(input.source()))).toList();
    }

    static void validateEfficientPatch(int patchSize) {
        if (patchSize < 32 || patchSize % 32 != 0) {
            throw new IllegalArgumentException(RES.getString("training.error.efficient-patch"));
        }
    }

    static void validateCompactPatch(int patchSize, int margin) {
        if (patchSize < 32 || patchSize % 8 != 0) {
            throw new IllegalArgumentException(RES.getString("training.error.compact-patch"));
        }
        if (margin < 0 || 2L * margin >= patchSize) {
            throw new IllegalArgumentException(RES.getString("training.error.margin"));
        }
    }
}
