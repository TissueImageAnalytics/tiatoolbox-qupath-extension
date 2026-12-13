package qupath.ext.tiatoolbox.ui;

import com.google.gson.Gson;
import com.google.gson.reflect.TypeToken;

import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

/**
 * Curated entry from {@code resources/qupath/ext/tiatoolbox/ui/models.json}. The
 * {@code engine} string must match a key in the Python-side runners registry;
 * {@code classes}, if non-empty, is the human-readable label list (in label
 * order) that the Python sidecar substitutes for the model's numeric labels
 * before writing GeoJSON. {@code keywords} are extra search terms, such as
 * synonyms and spelling variants that the description does not contain.
 */
public record ModelInfo(String name, String engine, String task, String description, List<String> classes,
                        List<String> keywords) {

    public ModelInfo(String name, String engine, String task, String description, List<String> classes) {
        this(name, engine, task, description, classes, List.of());
    }

    @Override
    public String toString() {
        return name + " — " + task;
    }

    /** Lower-case text that the model search matches against. */
    String searchText() {
        var parts = new ArrayList<String>();
        for (var part : new String[] {name, description, task}) {
            if (part != null) parts.add(part);
        }
        if (classes != null) parts.addAll(classes);
        if (keywords != null) parts.addAll(keywords);
        return String.join(" ", parts).toLowerCase(Locale.ROOT);
    }

    /** Load the bundled curated model list from classpath resources. */
    public static List<ModelInfo> loadBundled() {
        var url = ModelInfo.class.getResource("models.json");
        if (url == null) {
            throw new IllegalStateException("Missing resource: models.json");
        }
        try (var in = url.openStream();
             var reader = new InputStreamReader(in, StandardCharsets.UTF_8)) {
            var type = new TypeToken<List<ModelInfo>>() {}.getType();
            List<ModelInfo> list = new Gson().fromJson(reader, type);
            return List.copyOf(list);
        } catch (Exception e) {
            throw new IllegalStateException("Failed to load models.json", e);
        }
    }
}
