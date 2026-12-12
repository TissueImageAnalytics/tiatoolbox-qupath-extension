package qupath.ext.tiatoolbox;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.parallel.Isolated;
import qupath.ext.tiatoolbox.core.ProgressListener;
import qupath.ext.tiatoolbox.core.TrainingRequest;

import java.util.List;
import java.util.Map;
import java.util.concurrent.CancellationException;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;
import java.util.function.BooleanSupplier;

import static org.junit.jupiter.api.Assertions.*;

@Isolated("Training and installation share a JVM-wide runtime")
class TrainingLifecycleTest {
    // Both guards run before Python starts or the training request is read.
    private static final TrainingRequest REQUEST = new TrainingRequest(
            "patch_classification", List.of(), List.of(), Map.of(), null, null, "unused");

    private record Listener(BooleanSupplier cancelled) implements ProgressListener {
        @Override public void onStatus(String message) {}
        @Override public void onHeartbeat(int seconds) {}
        @Override public boolean isCancelled() { return cancelled.getAsBoolean(); }
    }

    @Test
    void secondTrainerIsRejectedUntilTheFirstFinishesCancelling() throws Exception {
        var admitted = new CompletableFuture<Void>();
        var stop = new CompletableFuture<Boolean>();
        var first = new Listener(() -> {
            admitted.complete(null);
            return stop.orTimeout(10, TimeUnit.SECONDS).join();
        });
        var next = new Listener(() -> true);
        try (var executor = Executors.newSingleThreadExecutor()) {
            var running = executor.submit(() -> assertThrows(CancellationException.class,
                    () -> TIAToolbox.train(REQUEST, first)));
            try {
                admitted.get(5, TimeUnit.SECONDS);
                assertThrows(IllegalStateException.class, () -> TIAToolbox.train(REQUEST, next));
            } finally {
                stop.complete(true);
            }
            running.get(5, TimeUnit.SECONDS);
        }
        assertThrows(CancellationException.class, () -> TIAToolbox.train(REQUEST, next));
    }

    @Test
    void installationRejectsNestedInstallsAndTrainingThenReleasesTheRuntime() {
        try (var guard = TIAToolbox.beginRuntimeInstall()) {
            assertThrows(IllegalStateException.class, TIAToolbox::beginRuntimeInstall);
            var busy = assertThrows(IllegalStateException.class,
                    () -> TIAToolbox.train(REQUEST, new Listener(() -> false)));
            assertTrue(busy.getMessage().contains("installation"));
        }
        try (var guard = TIAToolbox.beginRuntimeInstall()) {
            assertNotNull(guard);
        }
    }
}
