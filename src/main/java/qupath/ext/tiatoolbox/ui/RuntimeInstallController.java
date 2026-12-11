package qupath.ext.tiatoolbox.ui;

import javafx.application.Platform;
import javafx.concurrent.Task;
import javafx.fxml.FXML;
import javafx.scene.control.Button;
import javafx.scene.control.CheckBox;
import javafx.scene.control.Label;
import javafx.scene.control.ProgressBar;
import javafx.scene.control.TextArea;
import javafx.scene.control.TextField;
import javafx.scene.control.TitledPane;
import javafx.scene.layout.VBox;
import javafx.stage.DirectoryChooser;
import javafx.stage.Stage;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import qupath.ext.tiatoolbox.install.RuntimeInstallOptions;
import qupath.ext.tiatoolbox.install.RuntimeInstaller;
import qupath.ext.tiatoolbox.install.RuntimePaths;

import java.nio.file.Files;
import java.nio.file.Path;
import java.text.MessageFormat;
import java.util.ResourceBundle;

/**
 * Backs {@code runtime_install.fxml}. Runs {@link RuntimeInstaller} on a
 * background task, streams the log into the dialog, and re-enables the
 * Install button on completion so the user can repair or refresh the env.
 */
public class RuntimeInstallController {

    private static final Logger logger = LoggerFactory.getLogger(RuntimeInstallController.class);
    private static final ResourceBundle RES =
            ResourceBundle.getBundle("qupath.ext.tiatoolbox.ui.strings");

    @FXML private Label pathLabel;
    @FXML private VBox statusBox;
    @FXML private Label statusLabel;
    @FXML private ProgressBar progressBar;
    @FXML private TitledPane logPane;
    @FXML private TextArea logArea;
    @FXML private CheckBox localCloneCheckBox;
    @FXML private TextField localCloneField;
    @FXML private Button browseLocalCloneButton;
    @FXML private CheckBox editableCheckBox;
    @FXML private Button installButton;
    @FXML private Button closeButton;

    private RuntimeInstaller currentInstaller;

    @FXML
    private void initialize() {
        pathLabel.setText(RuntimePaths.runtimeRoot().toString());
        localCloneCheckBox.disableProperty().bind(installButton.disableProperty());
        var disableSource = localCloneCheckBox.selectedProperty().not().or(installButton.disableProperty());
        localCloneField.disableProperty().bind(disableSource);
        browseLocalCloneButton.disableProperty().bind(disableSource);
        editableCheckBox.disableProperty().bind(disableSource);

        // If a previous install left a working venv, surface that immediately.
        var python = RuntimePaths.installedPython();
        if (python != null) {
            setInfoStatusStyle();
            statusLabel.setText(MessageFormat.format(
                    RES.getString("runtime.install.status.already"), python));
        } else if (Files.exists(RuntimePaths.venvPython())) {
            statusLabel.setText(RES.getString("runtime.install.status.outdated"));
        }
        if (Files.exists(RuntimePaths.venvPython())) {
            installButton.setText(RES.getString("runtime.install.button.reinstall"));
        }
    }

    @FXML
    private void onInstall() {
        if (currentInstaller != null) return;
        RuntimeInstallOptions options;
        try {
            options = installOptions();
        } catch (IllegalArgumentException e) {
            statusLabel.textProperty().unbind();
            clearStatusStyle();
            statusLabel.setText(String.format(
                    RES.getString("runtime.install.status.failed"), e.getMessage()));
            return;
        }

        logArea.clear();
        logPane.setExpanded(true);
        statusLabel.textProperty().unbind();
        clearStatusStyle();
        statusLabel.setText(RES.getString("runtime.install.status.running"));
        progressBar.setProgress(ProgressBar.INDETERMINATE_PROGRESS);
        installButton.setDisable(true);
        // Keep Close as 'Cancel' while running so the user can abort.
        closeButton.setText(RES.getString("runtime.install.button.cancel"));

        currentInstaller = new RuntimeInstaller(line -> Platform.runLater(() -> logArea.appendText(line + "\n")));
        var task = installTask(currentInstaller, options);
        var th = new Thread(task, "tiatoolbox-runtime-install");
        th.setDaemon(true);
        th.start();
    }

    @FXML
    private void onBrowseLocalClone() {
        var chooser = new DirectoryChooser();
        chooser.setTitle(RES.getString("runtime.install.local-clone.path"));
        initialLocalCloneDirectory().ifPresent(dir -> chooser.setInitialDirectory(dir.toFile()));

        var window = closeButton.getScene() == null ? null : closeButton.getScene().getWindow();
        var selected = chooser.showDialog(window);
        if (selected != null) {
            localCloneField.setText(selected.toPath().toString());
            localCloneCheckBox.setSelected(true);
        }
    }

    @FXML
    private void onClose() {
        if (currentInstaller != null) {
            // Keep the form busy until installation has actually stopped and released its lock.
            closeButton.setDisable(true);
            currentInstaller.cancel();
            return;
        }
        var stage = (Stage) closeButton.getScene().getWindow();
        stage.close();
    }

    private void finishInstall() {
        currentInstaller = null;
        installButton.setDisable(false);
        closeButton.setDisable(false);
        closeButton.setText(RES.getString("runtime.install.button.close"));
    }

    private Task<Path> installTask(RuntimeInstaller installer, RuntimeInstallOptions options) {
        return new Task<>() {
            @Override
            protected Path call() throws Exception {
                try {
                    return installer.install(options);
                } catch (InterruptedException e) {
                    cancel(false);
                    return null;
                }
            }

            @Override
            protected void succeeded() {
                progressBar.setProgress(1.0);
                statusLabel.textProperty().unbind();
                setInfoStatusStyle();
                statusLabel.setText(MessageFormat.format(
                        RES.getString("runtime.install.status.done"), getValue()));
                finishInstall();
                installButton.setText(RES.getString("runtime.install.button.reinstall"));
            }

            @Override
            protected void failed() {
                progressBar.setProgress(0.0);
                statusLabel.textProperty().unbind();
                clearStatusStyle();
                var ex = getException();
                logger.error("Runtime install failed", ex);
                statusLabel.setText(String.format(
                        RES.getString("runtime.install.status.failed"),
                        ex == null ? "unknown" : ex.getMessage()));
                finishInstall();
                if (ex != null) {
                    logArea.appendText("\n" + ex + "\n");
                }
            }

            @Override
            protected void cancelled() {
                progressBar.setProgress(0.0);
                statusLabel.textProperty().unbind();
                clearStatusStyle();
                statusLabel.setText(RES.getString("runtime.install.status.cancelled"));
                finishInstall();
            }
        };
    }

    private RuntimeInstallOptions installOptions() {
        if (!localCloneCheckBox.isSelected()) {
            return RuntimeInstallOptions.defaultInstall();
        }
        var text = localCloneField.getText() == null ? "" : localCloneField.getText().trim();
        if (text.isBlank()) {
            throw new IllegalArgumentException(
                    RES.getString("runtime.install.local-clone.error.blank"));
        }
        return RuntimeInstallOptions.fromTiatoolboxSource(text, editableCheckBox.isSelected());
    }

    private java.util.Optional<Path> initialLocalCloneDirectory() {
        var text = localCloneField.getText() == null ? "" : localCloneField.getText().trim();
        if (!text.isBlank()) {
            try {
                var path = Path.of(text);
                if (Files.isDirectory(path)) {
                    return java.util.Optional.of(path);
                }
                var parent = path.getParent();
                if (parent != null && Files.isDirectory(parent)) {
                    return java.util.Optional.of(parent);
                }
            } catch (RuntimeException ignored) {
                // Fall back to the default chooser location.
            }
        }
        return java.util.Optional.empty();
    }

    private void setInfoStatusStyle() {
        statusBox.setStyle("-fx-background-color: #fff7e0; -fx-border-color: #d68a00; "
                + "-fx-border-radius: 4; -fx-background-radius: 4; -fx-padding: 8 10 8 10;");
        statusLabel.setStyle("-fx-text-fill: #3f2a00;");
    }

    private void clearStatusStyle() {
        statusBox.setStyle("");
        statusLabel.setStyle("");
    }
}
