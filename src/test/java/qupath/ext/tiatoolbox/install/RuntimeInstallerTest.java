package qupath.ext.tiatoolbox.install;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.HashMap;

import static org.junit.jupiter.api.Assertions.*;

class RuntimeInstallerTest {

    @Test
    void choosesUvOnlyForSupportedTargets() throws IOException {
        assertEquals("uv-win-x86_64.exe", RuntimeInstaller.uvResourceName("Windows 11", "amd64", "10.0"));
        assertEquals("uv-linux-x86_64", RuntimeInstaller.uvResourceName("Linux", "x86_64", "6.1"));
        assertEquals("uv-macos-arm64", RuntimeInstaller.uvResourceName("Mac OS X", "aarch64", "13.0"));
        assertEquals("uv-macos-arm64", RuntimeInstaller.uvResourceName("Darwin", "arm64", "15.1.1"));
        assertThrows(IOException.class, () -> RuntimeInstaller.uvResourceName("Linux", "aarch64", "6.1"));
        assertThrows(IOException.class, () -> RuntimeInstaller.uvResourceName("Mac OS X", "x86_64", "15.4"));
        assertThrows(IOException.class, () -> RuntimeInstaller.uvResourceName("Mac OS X", "arm64", "12.7"));
        assertThrows(IOException.class, () -> RuntimeInstaller.uvResourceName("FreeBSD", "amd64", "14"));
    }

    @Test
    void inheritedEnvironmentCannotRedirectSync(@TempDir Path dir) {
        var env = new HashMap<String, String>();
        env.put("UV_PROJECT_ENVIRONMENT", dir.resolve("external").toString());
        env.put("VIRTUAL_ENV", "other");
        env.put("UV_PYTHON", "3.11");
        env.put("PYTHONPATH", "unrelated");
        var managed = dir.resolve("QuPath user").resolve(".venv");
        RuntimeInstaller.configureUvEnvironment(env, managed);
        assertEquals(managed.toAbsolutePath().toString(), env.get("UV_PROJECT_ENVIRONMENT"));
        assertFalse(env.containsKey("VIRTUAL_ENV"));
        assertFalse(env.containsKey("UV_PYTHON"));
        assertFalse(env.containsKey("PYTHONPATH"));
    }

    @Test
    void oldAndIncompleteInstallsRequireRefresh(@TempDir Path dir) throws IOException {
        var marker = dir.resolve("ready");
        assertFalse(RuntimePaths.isCurrent(marker));
        Files.writeString(marker, "older runtime");
        assertFalse(RuntimePaths.isCurrent(marker));
        Files.writeString(marker, RuntimeInstaller.projectTemplate());
        assertFalse(RuntimePaths.isCurrent(marker));
        Files.writeString(marker, RuntimeInstaller.projectTemplate() + "\nold-sidecar");
        assertFalse(RuntimePaths.isCurrent(marker));
        Files.writeString(marker, RuntimeInstaller.runtimeMarker());
        assertTrue(RuntimePaths.isCurrent(marker));
    }

    @Test
    void defaultSourcePinsThePyPiRelease() throws IOException {
        var template = RuntimeInstaller.projectTemplate();
        assertTrue(template.matches("(?s).*\"tiatoolbox==[0-9]+\\.[0-9]+\\.[0-9]+\".*"));
        assertFalse(template.lines().anyMatch(line -> line.stripLeading().startsWith("tiatoolbox =")));
        assertTrue(template.contains("https://download.pytorch.org/whl/cu128"));
    }

    @Test
    void advancedSourceReplacesDefaultForBothWorkflows(@TempDir Path dir) throws IOException {
        var source = dir.resolve("local clone");
        var project = RuntimeInstaller.withLocalTiatoolboxSource(
                RuntimeInstaller.projectTemplate(), RuntimeInstallOptions.fromLocalClone(source), source);
        var sources = project.lines().filter(line -> line.startsWith("tiatoolbox = ")).toList();
        assertEquals(1, sources.size());
        assertTrue(sources.getFirst().contains("local clone"));
        assertTrue(sources.getFirst().contains("editable = true"));
        assertTrue(project.contains("dependencies = [\"qupath-tiatoolbox\", \"tiatoolbox\"]"));
        assertFalse(project.contains("\"tiatoolbox=="));
        assertTrue(project.contains("qupath-tiatoolbox = { path = \"./sidecar\" }"));
        assertFalse(project.contains("torch ="));
        assertFalse(project.contains("torchvision ="));
        assertFalse(project.contains("[[tool.uv.index]]"));
    }
}
