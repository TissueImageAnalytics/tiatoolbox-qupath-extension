package qupath.ext.tiatoolbox.core;

import org.junit.jupiter.api.Test;

import java.nio.file.Path;
import java.util.concurrent.TimeUnit;

import static org.junit.jupiter.api.Assertions.*;

class PythonLauncherTest {
    /** Stand-in for a slow interpreter before it writes its READY line. */
    public static void main(String[] args) throws InterruptedException {
        Thread.sleep(30_000);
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
