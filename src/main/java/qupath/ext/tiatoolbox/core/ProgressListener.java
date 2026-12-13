package qupath.ext.tiatoolbox.core;

/**
 * Callbacks invoked by the Python sidecar and by Java during import.
 * Implementations must be thread-safe and marshal UI updates onto JavaFX.
 */
public interface ProgressListener {

    /** Coarse status update (e.g. "Loading model"). */
    void onStatus(String message);

    /** Periodic heartbeat with elapsed seconds since {@code .run()} started. */
    void onHeartbeat(int elapsedSeconds);

    /** Called once after sampling. Non-interactive scripts continue automatically. */
    default boolean confirmTraining(String previewJson) { return true; }

    /** Include in-memory example images in the review callback only when requested. */
    default boolean wantsTrainingExamples() { return false; }

    /** A stop request can arrive while this job is waiting to use the sidecar. */
    default boolean isCancelled() { return false; }

    static void checkCancelled(ProgressListener listener) {
        if (Thread.currentThread().isInterrupted() || (listener != null && listener.isCancelled()))
            throw new java.util.concurrent.CancellationException("TIAToolbox run cancelled.");
    }
}
