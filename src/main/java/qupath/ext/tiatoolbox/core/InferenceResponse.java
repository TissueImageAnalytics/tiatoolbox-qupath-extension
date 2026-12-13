package qupath.ext.tiatoolbox.core;

import com.google.gson.Gson;
import java.util.List;
import java.util.Map;

/**
 * Wire format returned from Python to Java. Mirrors the JSON written by
 * {@code TIATask.runInference} — keep field names in sync with the Python side.
 */
public record InferenceResponse(
        String status,
        List<String> geojson,
        String message,
        String trace,
        Geometry geometry,
        Raster raster
) {
    private static final Gson GSON = new Gson();

    /** Semantic export counts, including area filtering and hole filling after clipping. */
    public record Geometry(int kept, int repaired, int dropped, int filtered, int filled) {
        public Geometry(int kept, int repaired, int dropped) { this(kept, repaired, dropped, 0, 0); }
    }

    /** Row-major labels.bin, with origin in prediction pixels and scale to the original image. */
    public record Raster(int width, int height, int bytes, int x, int y, double scale_x, double scale_y,
                         Map<Integer, String> classes) {}

    public InferenceResponse(String status, List<String> geojson, String message, String trace, Geometry geometry) {
        this(status, geojson, message, trace, geometry, null);
    }

    public InferenceResponse(String status, List<String> geojson, String message, String trace) {
        this(status, geojson, message, trace, null);
    }

    public static InferenceResponse fromJson(String json) {
        return GSON.fromJson(json, InferenceResponse.class);
    }

    public boolean ok() {
        return "ok".equals(status);
    }
}
