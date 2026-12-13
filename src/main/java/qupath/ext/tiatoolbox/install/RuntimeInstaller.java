package qupath.ext.tiatoolbox.install;

import qupath.ext.tiatoolbox.TIAToolbox;

import java.io.BufferedReader;
import java.io.IOException;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.nio.channels.FileChannel;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.nio.file.StandardOpenOption;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Objects;
import java.util.function.Consumer;
import java.util.stream.Stream;

/**
 * Sets up the bundled Python runtime: extracts the uv binary and sidecar
 * source from JAR resources, writes {@code pyproject.toml}, then runs
 * {@code uv sync} against it.
 *
 * <p>This is pure logic — no JavaFX. A {@code Consumer<String>} accepts
 * progress lines so the caller (CLI test harness or FX wizard) can route
 * them wherever it wants.
 */
public final class RuntimeInstaller {

    /** Root path of the JAR resources holding runtime assets. */
    private static final String RES_BASE = "qupath/ext/tiatoolbox/runtime/";

    private final Consumer<String> log;
    private volatile Process process;
    private volatile boolean cancelled;

    public RuntimeInstaller(Consumer<String> log) {
        this.log = Objects.requireNonNull(log);
    }

    /**
     * Install (or repair) the runtime. Returns the path to the venv's Python
     * executable on success; throws on any failure.
     */
    public Path install() throws IOException, InterruptedException {
        return install(RuntimeInstallOptions.defaultInstall());
    }

    /**
     * Install (or repair) the runtime with the supplied options. Returns the
     * path to the venv's Python executable on success; throws on any failure.
     */
    public Path install(RuntimeInstallOptions options) throws IOException, InterruptedException {
        Objects.requireNonNull(options);
        checkCancelled();
        var uv = uvResourceName(System.getProperty("os.name"), System.getProperty("os.arch"),
                System.getProperty("os.version"));
        if (options.useLocalTiatoolboxClone()) {
            validateLocalTiatoolboxClone(options.localTiatoolboxClone());
        }
        var root = RuntimePaths.runtimeRoot().toAbsolutePath();
        try (var guard = TIAToolbox.beginRuntimeInstall()) {
            Files.createDirectories(root);
            // Separate QuPath processes may use the same user directory.
            try (var channel = FileChannel.open(root.resolve(".install.lock"),
                    StandardOpenOption.CREATE, StandardOpenOption.WRITE);
                 var lock = channel.tryLock()) {
                if (lock == null) {
                    throw new IOException("Another QuPath instance is installing this runtime.");
                }
                log.accept("Runtime directory: " + root);
                extractUvBinary(uv);
                prepareProject(root, options);
                return syncAndVerify(root);
            }
        }
    }

    private void prepareProject(Path root, RuntimeInstallOptions options) throws IOException, InterruptedException {
        // A bad checkout or dependency conflict must leave a working environment and
        // its editable Git source available. Only stage the small project files.
        var staged = Files.createTempDirectory(root, ".setup-");
        try {
            var source = options.localTiatoolboxClone();
            if (options.useRemoteTiatoolboxClone()) {
                source = RuntimePaths.tiatoolboxSourceDir().getFileName();
                cloneRemoteTiatoolbox(options, staged.resolve(source));
            }
            var sidecar = staged.resolve("sidecar");
            extractSidecarSources(sidecar);
            var project = staged.resolve("pyproject.toml");
            writeProjectFile(project, options, source);
            if (Files.isExecutable(RuntimePaths.venvPython())) {
                log.accept("Checking dependencies before updating the runtime…");
                runUvSync(staged, true);
            }
            checkCancelled();
            // Once the update begins, an interrupted install must require repair.
            Files.deleteIfExists(RuntimePaths.readyFile());
            if (options.useRemoteTiatoolboxClone()) {
                replaceDirectory(staged.resolve(source), RuntimePaths.tiatoolboxSourceDir());
            }
            replaceDirectory(sidecar, RuntimePaths.sidecarDir());
            Files.move(project, RuntimePaths.projectFile(), StandardCopyOption.REPLACE_EXISTING);
        } finally {
            deleteRecursive(staged);
        }
    }

    private static void replaceDirectory(Path staged, Path target) throws IOException {
        deleteRecursive(target);
        Files.move(staged, target);
    }

    private Path syncAndVerify(Path root) throws IOException, InterruptedException {
        runUvSync(root, false);

        var python = RuntimePaths.venvPython();
        if (!Files.isExecutable(python)) {
            throw new IOException("uv sync completed but venv python is missing at " + python);
        }
        log.accept("Checking TIAToolbox inference and training imports…");
        runLoggedCommand(List.of(python.toString(), "-I", "-X", "utf8", "-c",
                "from importlib.metadata import version; "
                + "from qupath_tiatoolbox import runners, training; "
                + "from tiatoolbox.models.training import load_trained_model; "
                + "print('Installed TIAToolbox', version('tiatoolbox'))"), root);
        checkCancelled();
        Files.writeString(RuntimePaths.readyFile(), runtimeMarker());
        log.accept("Done. Runtime is ready at " + root);
        return python;
    }

    /** Stop the active step and prevent any subsequent steps from starting. */
    public void cancel() {
        cancelled = true;
        var p = process;
        if (p != null) stopProcess(p);
    }

    private static void stopProcess(Process p) {
        p.descendants().forEach(ProcessHandle::destroyForcibly);
        p.destroyForcibly();
    }

    private void checkCancelled() throws InterruptedException {
        if (cancelled || Thread.currentThread().isInterrupted()) throw new InterruptedException();
    }

    // -- Steps ----------------------------------------------------------------

    private void extractUvBinary(String resourceName) throws IOException {
        var target = RuntimePaths.uvBinary();
        log.accept("Extracting uv binary (" + resourceName + ")…");
        try (var in = openResource(resourceName)) {
            Files.copy(in, target, StandardCopyOption.REPLACE_EXISTING);
        }
        if (!RuntimePaths.isWindows() && !target.toFile().setExecutable(true, true)) {
            throw new IOException("Cannot make uv executable at " + target);
        }
    }

    private void extractSidecarSources(Path sidecarDir) throws IOException {
        log.accept("Extracting sidecar source…");
        var manifest = readResourceText(RES_BASE + "sidecar/MANIFEST");
        var lines = manifest.lines().filter(s -> !s.isBlank()).toList();
        for (var rel : lines) {
            var dst = sidecarDir.resolve(rel);
            Files.createDirectories(dst.getParent());
            try (var in = openResource("sidecar/" + rel)) {
                Files.copy(in, dst, StandardCopyOption.REPLACE_EXISTING);
            }
        }
    }

    private void cloneRemoteTiatoolbox(RuntimeInstallOptions options, Path target)
            throws IOException, InterruptedException {
        var cmd = new ArrayList<String>();
        cmd.add("git");
        cmd.add("clone");
        cmd.add("--depth");
        cmd.add("1");
        if (options.remoteTiatoolboxGitBranch() != null) {
            cmd.add("--branch");
            cmd.add(options.remoteTiatoolboxGitBranch());
        }
        cmd.add(options.remoteTiatoolboxGitUrl());
        cmd.add(target.toString());

        log.accept("Cloning TIAToolbox source: " + options.remoteTiatoolboxGitUrl()
                + (options.remoteTiatoolboxGitBranch() == null
                ? ""
                : " (branch " + options.remoteTiatoolboxGitBranch() + ")"));
        runLoggedCommand(cmd, RuntimePaths.runtimeRoot());
        validateLocalTiatoolboxClone(target);
    }

    static String projectTemplate() throws IOException {
        return readResourceText(RES_BASE + "pyproject.toml");
    }

    static String runtimeMarker() throws IOException {
        return projectTemplate() + "\n" + readResourceText(RES_BASE + "sidecar/SHA256");
    }

    private void writeProjectFile(Path project, RuntimeInstallOptions options, Path tiatoolboxSource)
            throws IOException {
        var contents = projectTemplate();
        if (tiatoolboxSource != null) {
            log.accept("TIAToolbox source: " + tiatoolboxSource + sourceModeSuffix(options));
            contents = withLocalTiatoolboxSource(contents, options, tiatoolboxSource);
        }
        Files.writeString(project, contents, StandardCharsets.UTF_8);
        log.accept("Wrote pyproject.toml");
    }

    private void runUvSync(Path project, boolean dryRun) throws IOException, InterruptedException {
        var cmd = new ArrayList<String>();
        cmd.add(RuntimePaths.uvBinary().toString());
        cmd.add("sync");
        // The template's requires-python selects the interpreter for both workflows.
        cmd.add("--managed-python");
        cmd.add("--project");
        cmd.add(project.toAbsolutePath().toString());
        cmd.add("--reinstall-package");
        cmd.add("qupath-tiatoolbox");
        if (dryRun) cmd.add("--dry-run");

        var pb = new ProcessBuilder(cmd);
        configureUvEnvironment(pb.environment(), RuntimePaths.venvDir());
        pb.environment().put("UV_CACHE_DIR", RuntimePaths.uvCacheDir().toAbsolutePath().toString());
        pb.environment().put("UV_PYTHON_INSTALL_DIR",
                RuntimePaths.runtimeRoot().resolve("python").toAbsolutePath().toString());
        runLoggedCommand(pb, RuntimePaths.runtimeRoot());
    }

    static void configureUvEnvironment(Map<String, String> env, Path venv) {
        // Even with --project, uv honours an inherited environment path and can
        // uninstall unrelated packages. Always use the extension's own venv.
        for (var key : List.of("PYTHONHOME", "PYTHONPATH", "VIRTUAL_ENV", "CONDA_PREFIX", "UV_PYTHON")) {
            env.remove(key);
        }
        env.put("UV_PROJECT_ENVIRONMENT", venv.toAbsolutePath().toString());
        env.put("PYTHONNOUSERSITE", "1");
        env.put("PYTHONUTF8", "1");
        env.put("UV_NO_PROGRESS", "1");
    }

    // -- Helpers --------------------------------------------------------------

    static String uvResourceName(String osName, String arch, String version) throws IOException {
        var os = osName.toLowerCase(Locale.ROOT);
        boolean x64 = "amd64".equalsIgnoreCase(arch) || "x86_64".equalsIgnoreCase(arch);
        if (os.startsWith("windows") && x64) return "uv-win-x86_64.exe";
        if (os.equals("linux") && x64) return "uv-linux-x86_64";
        if (os.startsWith("mac") || os.equals("darwin")) {
            if (!"aarch64".equalsIgnoreCase(arch) && !"arm64".equalsIgnoreCase(arch)) {
                throw new IOException("TIAToolbox requires an Apple Silicon Mac running the ARM64 version of QuPath.");
            }
            int major;
            try {
                major = Integer.parseInt(version.split("\\.", 2)[0]);
            } catch (NumberFormatException e) {
                throw new IOException("Could not identify macOS version " + version, e);
            }
            if (major < 13) {
                throw new IOException("TIAToolbox requires macOS 13 or newer on Apple Silicon.");
            }
            return "uv-macos-arm64";
        }
        throw new IOException("Unsupported platform " + osName + " (" + arch
                + "). Use x86-64 Windows or Linux, or macOS 13+ on Apple Silicon.");
    }

    private static InputStream openResource(String name) throws IOException {
        var path = RES_BASE + name;
        var in = RuntimeInstaller.class.getClassLoader().getResourceAsStream(path);
        if (in == null) {
            throw new IOException("Missing JAR resource: " + path);
        }
        return in;
    }

    private static String readResourceText(String fullPath) throws IOException {
        try (var in = RuntimeInstaller.class.getClassLoader().getResourceAsStream(fullPath)) {
            if (in == null) throw new IOException("Missing JAR resource: " + fullPath);
            return new String(in.readAllBytes(), StandardCharsets.UTF_8);
        }
    }

    private static void validateLocalTiatoolboxClone(Path path) throws IOException {
        if (!Files.isDirectory(path)) {
            throw new IOException("Local TIAToolbox clone is not a directory: " + path);
        }
        if (!Files.isRegularFile(path.resolve("pyproject.toml"))) {
            throw new IOException("Local TIAToolbox clone must contain pyproject.toml: " + path);
        }
    }

    private static String sourceModeSuffix(RuntimeInstallOptions options) {
        return options.editableLocalClone() ? " (editable install)" : "";
    }

    private void runLoggedCommand(List<String> cmd, Path directory)
            throws IOException, InterruptedException {
        runLoggedCommand(new ProcessBuilder(cmd), directory);
    }

    private void runLoggedCommand(ProcessBuilder pb, Path directory)
            throws IOException, InterruptedException {
        var cmd = pb.command();
        log.accept("Running: " + String.join(" ", cmd));
        pb.directory(directory.toFile());
        pb.redirectErrorStream(true);

        checkCancelled();
        var proc = pb.start();
        process = proc;
        try (var reader = new BufferedReader(
                new InputStreamReader(proc.getInputStream(), StandardCharsets.UTF_8))) {
            checkCancelled();
            String line;
            while ((line = reader.readLine()) != null) {
                log.accept(line);
            }
            int code = proc.waitFor();
            checkCancelled();
            if (code != 0) {
                throw new IOException(String.join(" ", cmd) + " exited with code " + code);
            }
        } catch (IOException e) {
            checkCancelled();
            throw e;
        } finally {
            process = null;
            if (proc.isAlive()) stopProcess(proc);
        }
    }

    static String withLocalTiatoolboxSource(
            String contents,
            RuntimeInstallOptions options,
            Path tiatoolboxSource) {
        var dependencies = contents.indexOf("dependencies = [");
        if (dependencies < 0) {
            throw new IllegalStateException("Missing dependencies in bundled runtime template.");
        }
        // The checkout supplies its own PyTorch dependencies and indexes.
        return contents.substring(0, dependencies) + """
                dependencies = ["qupath-tiatoolbox", "tiatoolbox"]

                [tool.uv.sources]
                qupath-tiatoolbox = { path = "./sidecar" }
                tiatoolbox = { path = %s%s }
                """.formatted(tomlString(tiatoolboxSource.toString()),
                        options.editableLocalClone() ? ", editable = true" : "");
    }

    private static String tomlString(String value) {
        var out = new StringBuilder(value.length() + 2);
        out.append('"');
        for (int i = 0; i < value.length(); i++) {
            var c = value.charAt(i);
            switch (c) {
                case '\\' -> out.append("\\\\");
                case '"' -> out.append("\\\"");
                case '\b' -> out.append("\\b");
                case '\t' -> out.append("\\t");
                case '\n' -> out.append("\\n");
                case '\f' -> out.append("\\f");
                case '\r' -> out.append("\\r");
                default -> {
                    if (c < 0x20) {
                        out.append(String.format("\\u%04x", (int)c));
                    } else {
                        out.append(c);
                    }
                }
            }
        }
        out.append('"');
        return out.toString();
    }

    private static void deleteRecursive(Path root) throws IOException {
        if (!Files.exists(root)) return;
        try (Stream<Path> walk = Files.walk(root)) {
            var entries = walk.sorted((a, b) -> b.getNameCount() - a.getNameCount()).toList();
            for (var p : entries) {
                clearReadOnlyAttribute(p);
                Files.deleteIfExists(p);
            }
        }
    }

    private static void clearReadOnlyAttribute(Path path) throws IOException {
        if (!RuntimePaths.isWindows()) {
            return;
        }
        try {
            Files.setAttribute(path, "dos:readonly", false);
        } catch (UnsupportedOperationException ignored) {
            // Non-DOS filesystem; delete will still report any real failure.
        }
    }
}
