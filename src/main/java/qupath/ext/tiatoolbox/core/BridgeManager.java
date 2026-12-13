package qupath.ext.tiatoolbox.core;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import py4j.ClientServer;
import py4j.Protocol;

import java.nio.file.Path;
import java.time.Duration;
import java.util.concurrent.CancellationException;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * Owns the lifecycle of the Python sidecar process and the Py4J
 * {@link ClientServer} that talks to it. One instance per extension load —
 * lazily started on first {@link #runner()} call, shared by subsequent runs.
 */
public final class BridgeManager implements AutoCloseable {

    private static final Logger logger = LoggerFactory.getLogger(BridgeManager.class);
    private static final Duration SHUTDOWN_GRACE = Duration.ofSeconds(5);

    private final Path pythonExe;
    private Process process;
    private ClientServer clientServer;
    private TiaRunner runner;

    public BridgeManager(Path pythonExe) {
        this.pythonExe = pythonExe;
    }

    /** The Python executable this bridge was started with. */
    public Path pythonExe() {
        return pythonExe;
    }

    public synchronized TiaRunner runner() throws Exception {
        if (runner != null && process != null && process.isAlive()) {
            return runner;
        }
        closeQuietly();

        var started = PythonLauncher.start(pythonExe);
        this.process = started.process();
        int pythonPort = started.port();

        this.clientServer = new ClientServer.ClientServerBuilder()
                .javaPort(0)
                .pythonPort(pythonPort)
                .build();
        // Py4J's ClientServer.getPythonServerEntryPoint(Class[]) builds the
        // proxy with the *system* classloader, which can't see TiaRunner —
        // QuPath loads our jar in a child classloader. Bypass it and use the
        // Gateway directly with the right ClassLoader.
        var gateway = clientServer.getJavaServer().getGateway();
        var loader = TiaRunner.class.getClassLoader();
        var proxy = (TiaRunner) gateway.createProxy(
                loader,
                new Class[]{TiaRunner.class},
                Protocol.ENTRY_POINT_OBJECT_ID);

        // Sanity-check the channel before handing the proxy to callers.
        var pong = proxy.ping();
        if (!"pong".equals(pong)) {
            close();
            throw new IllegalStateException("Unexpected ping response: " + pong);
        }
        logger.info("Bridge ready (python pid {}, port {})", process.pid(), pythonPort);
        this.runner = proxy;
        return runner;
    }

    /** Called with the runtime reserved. A blocked native call cannot poll the listener. */
    public String runInference(String request, ProgressListener listener) throws Exception {
        var task = runner();
        var child = process;
        var owner = Thread.currentThread();
        var finished = new AtomicBoolean();
        var watcher = Thread.ofPlatform().daemon().name("tiatoolbox-cancel").start(() -> {
            try {
                while (!listener.isCancelled() && !owner.isInterrupted()) Thread.sleep(150);
                Thread.sleep(SHUTDOWN_GRACE.toMillis());
                synchronized (finished) {
                    if (finished.get()) return;
                    logger.info("Stopping unresponsive inference process {}", child.pid());
                    // Never lend out the proxy again, even while the OS is still
                    // shutting the interpreter down.
                    synchronized (this) {
                        if (process == child) runner = null;
                    }
                    // Windows virtual environments run a launcher and a separate interpreter.
                    child.descendants().toList().forEach(ProcessHandle::destroyForcibly);
                    child.destroyForcibly();
                }
            } catch (InterruptedException ignored) {
                // The call returned before the grace period elapsed.
            }
        });
        try {
            ProgressListener.checkCancelled(listener);
            return task.runInference(request, listener);
        } catch (RuntimeException e) {
            if (owner.isInterrupted() || listener.isCancelled()) throw new CancellationException();
            if (!child.isAlive() || child.waitFor(300, java.util.concurrent.TimeUnit.MILLISECONDS))
                throw new IllegalStateException("The Python runtime exited during inference (code "
                        + child.exitValue() + "). Check the QuPath log for details.", e);
            throw e;
        } finally {
            // Disarm before the next caller can borrow this same process.
            synchronized (finished) { finished.set(true); }
            watcher.interrupt();
        }
    }

    @Override
    public synchronized void close() {
        try {
            if (runner != null) {
                try {
                    runner.shutdown();
                } catch (Exception e) {
                    logger.debug("shutdown() call failed (ignored)", e);
                }
            }
        } finally {
            closeQuietly();
        }
    }

    private void closeQuietly() {
        if (clientServer != null) {
            try {
                clientServer.shutdown();
            } catch (Exception e) {
                logger.debug("ClientServer.shutdown failed (ignored)", e);
            }
            clientServer = null;
        }
        if (process != null) {
            try {
                if (!process.waitFor(SHUTDOWN_GRACE.toMillis(), java.util.concurrent.TimeUnit.MILLISECONDS)) {
                    process.destroy();
                    if (!process.waitFor(SHUTDOWN_GRACE.toMillis(), java.util.concurrent.TimeUnit.MILLISECONDS)) {
                        process.destroyForcibly();
                    }
                }
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                process.destroyForcibly();
            }
            process = null;
        }
        runner = null;
    }
}
