package qupath.ext.tiatoolbox.core;

import org.junit.jupiter.api.Test;
import org.slf4j.event.Level;

import java.nio.file.Path;
import java.util.concurrent.TimeUnit;

import static org.junit.jupiter.api.Assertions.*;

class PythonLauncherTest {
    /** Stand-in for a slow interpreter before it writes its READY line. */
    public static void main(String[] args) throws InterruptedException {
        Thread.sleep(30_000);
    }

    @Test
    void pythonLogLevelsMapToQuPathLevelsAndTracebacksKeepTheirRecordsLevel() {
        var error = PythonLauncher.levelOf("2026-12-12 20:34:38,671 ERROR qupath_tiatoolbox.bridge: Training failed",
                Level.INFO);
        assertEquals(Level.ERROR, error);
        assertEquals(Level.ERROR, PythonLauncher.levelOf("Traceback (most recent call last):", error));
        assertEquals(Level.WARN, PythonLauncher.levelOf("2026-12-12 20:34:38,671 WARNING root: low memory", error));
        assertEquals(Level.INFO, PythonLauncher.levelOf("2026-12-12 20:34:38,671 INFO root: Epoch 1/10", error));
        assertEquals(Level.DEBUG, PythonLauncher.levelOf("2026-12-12 20:34:38,671 DEBUG py4j: detail", error));
        // Messages that merely mention a level keep the previous record's level.
        assertEquals(Level.INFO, PythonLauncher.levelOf("ERROR in a progress bar", Level.INFO));
    }

    @Test
    void interruptDuringStartupStopsTheProcess() throws Exception {
        String java = ProcessHandle.current().info().command().orElseThrow();
        var classes = Path.of(getClass().getProtectionDomain().getCodeSource().getLocation().toURI());
        var child = new ProcessBuilder(java, "-cp", classes.toString(), getClass().getName()).start();
        try {
            Thread.currentThread().interrupt();
            assertThrows(InterruptedException.class, () -> PythonLauncher.awaitReady(child));
            assertTrue(child.waitFor(5, TimeUnit.SECONDS));
        } finally {
            Thread.interrupted();
            child.destroyForcibly();
        }
    }
}
