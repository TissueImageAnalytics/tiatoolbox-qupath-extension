package qupath.ext.tiatoolbox.core;

import com.google.gson.Gson;
import java.util.List;

/**
 * Wire format sent from Java to Python. Field names are part of the contract
 * with {@code qupath_tiatoolbox.bridge.TIATask.runInference} — do not rename
 * without updating the Python side.
 *
 * @param num_workers data loader workers, or -1 to let Python choose from the image size
 * @param mpp QuPath's pixel width and height in microns, or null. Python uses it
 *            only for files that record no pixel size of their own.
 */
public record InferenceRequest(
        String engine,
        String model,
        String wsi_path,
        String save_dir,
        String device,
        int batch_size,
        int num_workers,
        List<String> classes,
        String artifact_path,
        boolean auto_get_mask,
        VisibleBounds visible_bounds,
        List<Double> mpp,
        String selection,
        boolean native_export
) {
    private static final Gson GSON = new Gson();

    public InferenceRequest(String engine, String model, String wsi_path, String save_dir, String device,
                            int batch_size, int num_workers, List<String> classes, String artifact_path,
                            boolean auto_get_mask, VisibleBounds visible_bounds, List<Double> mpp) {
        this(engine, model, wsi_path, save_dir, device, batch_size, num_workers, classes, artifact_path,
                auto_get_mask, visible_bounds, mpp, null, false);
    }

    /** Earlier signature, without a pixel size. */
    public InferenceRequest(String engine, String model, String wsi_path, String save_dir, String device,
                            int batch_size, int num_workers, List<String> classes, String artifact_path,
                            boolean auto_get_mask, VisibleBounds visible_bounds) {
        this(engine, model, wsi_path, save_dir, device, batch_size, num_workers, classes, artifact_path,
                auto_get_mask, visible_bounds, null);
    }

    public String toJson() {
        return GSON.toJson(this);
    }

    public record VisibleBounds(double x, double y, double width, double height) {}
}
