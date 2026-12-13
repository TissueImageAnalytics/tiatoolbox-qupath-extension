package qupath.ext.tiatoolbox.ui;

import javafx.application.Platform;
import javafx.beans.binding.Bindings;
import javafx.collections.FXCollections;
import javafx.collections.ObservableList;
import javafx.collections.transformation.FilteredList;
import javafx.concurrent.Task;
import javafx.fxml.FXML;
import javafx.scene.control.Alert;
import javafx.scene.control.Button;
import javafx.scene.control.ButtonBar;
import javafx.scene.control.ButtonType;
import javafx.scene.control.CheckBox;
import javafx.scene.control.ChoiceBox;
import javafx.scene.control.ChoiceDialog;
import javafx.scene.control.ComboBox;
import javafx.scene.control.Hyperlink;
import javafx.scene.control.Label;
import javafx.scene.control.ProgressBar;
import javafx.scene.control.RadioButton;
import javafx.scene.control.Spinner;
import javafx.scene.control.SpinnerValueFactory;
import javafx.scene.control.TextField;
import javafx.scene.input.KeyEvent;
import javafx.scene.layout.HBox;
import javafx.scene.layout.VBox;
import javafx.stage.DirectoryChooser;
import javafx.util.StringConverter;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import qupath.ext.tiatoolbox.TIAToolbox;
import qupath.ext.tiatoolbox.core.ProgressListener;
import qupath.ext.tiatoolbox.install.RuntimePaths;
import qupath.fx.dialogs.Dialogs;
import qupath.lib.gui.QuPathGUI;
import qupath.lib.gui.tools.GuiTools;
import qupath.lib.objects.PathObject;

import java.nio.file.Files;
import java.nio.file.Path;
import java.text.MessageFormat;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.ResourceBundle;
import java.util.concurrent.CancellationException;

/**
 * Backs {@code tiatoolbox_control.fxml}. Wires UI state, prefs, and the
 * inference call. The heavy lifting now lives in {@link TIAToolbox}; this
 * controller only collects parameters and binds JavaFX progress updates.
 */
public class TIAController {

    private static final Logger logger = LoggerFactory.getLogger(TIAController.class);
    private static final ResourceBundle RES =
            ResourceBundle.getBundle("qupath.ext.tiatoolbox.ui.strings");

    @FXML private HBox runtimeMissingBox;
    @FXML private ComboBox<ModelInfo> modelChoice;
    @FXML private Label modelFilterIcon;
    @FXML private Button modelInfoButton;
    @FXML private Button modelClearButton;
    @FXML private ChoiceBox<String> deviceChoice;
    @FXML private Spinner<Integer> batchSpinner;
    @FXML private CheckBox artifactCheckBox;
    @FXML private TextField artifactField;
    @FXML private Button artifactBrowseButton;
    @FXML private Button trainModelButton;
    @FXML private CheckBox autoMaskCheckBox;
    @FXML private RadioButton scopeCurrent;
    @FXML private RadioButton scopeSelected;
    @FXML private RadioButton scopeProject;
    @FXML private VBox regionOptions;
    @FXML private Spinner<Double> minArea;
    @FXML private Spinner<Double> minHole;
    @FXML private CheckBox mergeRegions;
    @FXML private Label modelDescription;
    @FXML private Label statusLabel;
    @FXML private ProgressBar progressBar;
    @FXML private Hyperlink resultsLink;
    @FXML private Button runButton;
    @FXML private Button cancelButton;

    private QuPathGUI qupath;
    private RuntimeInstallCommand runtimeInstallCommand;
    private TrainingCommand trainingCommand;
    private InferenceTask currentTask;
    /** Results folder of the most recent run, for the "Open results folder" link. */
    private Path lastResultsDir;

    /** Full, unfiltered model list; the ComboBox shows a FilteredList view of it. */
    private final ObservableList<ModelInfo> allModels =
            FXCollections.observableArrayList(ModelInfo.loadBundled());

    void setQuPath(QuPathGUI qupath, TrainingCommand training, RuntimeInstallCommand installer) {
        this.qupath = qupath;
        this.runtimeInstallCommand = installer;
        this.trainingCommand = training;
        // Disable "All project images" when no project is open. The binding
        // tracks live changes so opening a project mid-dialog enables it.
        scopeProject.disableProperty().bind(qupath.projectProperty().isNull());
    }

    @FXML
    private void initialize() {
        TrainingNumber.decimal(minArea, "ui.region.area", 0, 1e12, 0, 10);
        TrainingNumber.decimal(minHole, "ui.region.holes", 0, 1e12, 0, 10);
        regionOptions.managedProperty().bind(regionOptions.visibleProperty());
        regionOptions.visibleProperty().addListener((obs, old, visible) -> {
            if (regionOptions.getScene() != null && regionOptions.getScene().getWindow() != null)
                regionOptions.getScene().getWindow().sizeToScene();
        });
        installModelFilter();
        modelChoice.getSelectionModel().selectedItemProperty().addListener((obs, old, sel) ->
                updateModelDescription());
        modelChoice.getSelectionModel().selectFirst();

        // Offer only devices this platform can have: CUDA is never available on a Mac, MPS only there.
        boolean mac = System.getProperty("os.name", "").startsWith("Mac");
        deviceChoice.setItems(FXCollections.observableArrayList("auto", "cpu", mac ? "mps" : "cuda"));
        var savedDevice = TIAPrefs.device.get();
        deviceChoice.getSelectionModel().select(deviceChoice.getItems().contains(savedDevice) ? savedDevice : "auto");
        TIAPrefs.device.bind(deviceChoice.getSelectionModel().selectedItemProperty());

        batchSpinner.setValueFactory(
                new SpinnerValueFactory.IntegerSpinnerValueFactory(1, 256, TIAPrefs.batchSize.get()));
        TIAPrefs.batchSize.bind(batchSpinner.valueProperty());

        artifactField.disableProperty().bind(artifactCheckBox.selectedProperty().not());
        artifactBrowseButton.disableProperty().bind(artifactCheckBox.selectedProperty().not());
        modelChoice.disableProperty().bind(artifactCheckBox.selectedProperty());
        artifactCheckBox.selectedProperty().addListener((obs, old, selected) -> updateModelDescription());
        artifactField.textProperty().addListener((obs, old, text) -> updateModelDescription());

        var statusTip = new javafx.scene.control.Tooltip();
        statusTip.textProperty().bind(statusLabel.textProperty());
        statusLabel.setTooltip(statusTip);
        refreshRuntimeBanner();
        updateModelDescription();
    }

    /**
     * Wire the editable ComboBox so typing in its editor filters the dropdown
     * by Google-style multi-token substring match across each model's
     * <em>name</em>, <em>description</em>, and <em>task</em> (case-insensitive).
     * Typing {@code "nuclei classification"} keeps a model only if both
     * tokens appear somewhere across those three fields.
     *
     * <p>JavaFX has no native filtering ComboBox, so we back it with a
     * {@link FilteredList} and re-evaluate the predicate from the editor's
     * text property. We detect "selection echoes" (editor text being set to
     * a model's display name as a side effect of selection) and skip
     * filtering in that case, so picking an item doesn't reopen or narrow
     * the popup.</p>
     */
    private void installModelFilter() {
        var filtered = new FilteredList<>(allModels, m -> true);
        modelChoice.setItems(filtered);

        modelChoice.setConverter(new StringConverter<>() {
            @Override
            public String toString(ModelInfo model) {
                return model == null ? "" : model.toString();
            }

            @Override
            public ModelInfo fromString(String text) {
                if (text == null || text.isBlank()) {
                    return modelChoice.getSelectionModel().getSelectedItem();
                }
                for (var m : allModels) {
                    if (m.toString().equalsIgnoreCase(text.trim())) {
                        return m;
                    }
                }
                return modelChoice.getSelectionModel().getSelectedItem();
            }
        });

        TextField editor = modelChoice.getEditor();
        // Make space on the left so typed text and the prompt don't sit
        // under the overlaid funnel icon (see FXML modelFilterIcon).
        editor.setStyle("-fx-padding: 4 6 4 22;");
        // Show the clear-button only when there's something in the editor.
        // managed mirrors visible so the layout doesn't reserve space when
        // the button is hidden.
        modelClearButton.visibleProperty().bind(
                editor.textProperty().isNotEmpty());
        modelClearButton.managedProperty().bind(
                modelClearButton.visibleProperty());
        // Typing over a selected model's full name crashes the ComboBox skin
        // ("start must be <= end", JDK-8228055). Clear the editor first so the
        // keystroke lands in an empty field. Filter runs before the skin.
        editor.addEventFilter(KeyEvent.KEY_TYPED, e -> {
            String ch = e.getCharacter();
            if (ch == null || ch.isEmpty() || Character.isISOControl(ch.charAt(0))) {
                return;
            }
            var selected = modelChoice.getSelectionModel().getSelectedItem();
            if (selected != null && selected.toString().equals(editor.getText())) {
                editor.clear();
            }
        });
        // Filter as the user types. Selection-driven "echo" updates (where
        // the editor text is set to a model's display name) are detected below
        // and ignored so choosing an item doesn't re-filter or reopen the popup.
        editor.textProperty().addListener((obs, old, text) -> {
            // Selection echo guard: if the editor text exactly equals any
            // model's display name, treat this as a selection round-trip
            // (not a filter intent) regardless of which order selection
            // model and editor text were updated in.
            final String value = text == null ? "" : text;
            for (var m : allModels) {
                if (m.toString().equals(value)) {
                    return;
                }
            }
            // Tokenise the query on whitespace; every token must match
            // somewhere across name + description + task. This is the
            // "google-style" behaviour: "nuclei classification" finds
            // models whose haystack contains both words, in any order.
            final String[] tokens = value.trim().toLowerCase().split("\\s+");
            filtered.setPredicate(m -> {
                if (tokens.length == 0 || (tokens.length == 1 && tokens[0].isEmpty())) {
                    return true;
                }
                String haystack = m.searchText();
                for (String tok : tokens) {
                    if (!tok.isEmpty() && !haystack.contains(tok)) {
                        return false;
                    }
                }
                return true;
            });
            // Showing the popup from inside the editor's text listener while
            // a key is still being processed can leave the editor's caret /
            // selection in a transient state ("start must be <= end" on
            // Backspace, JDK-8228055 family). Defer the show() to the next
            // pulse so the keystroke fully resolves first.
            if (!value.isBlank()) {
                Platform.runLater(() -> {
                    if (!modelChoice.isShowing()) {
                        modelChoice.show();
                    }
                });
            }
        });
    }

    /**
     * Wired to the in-field clear button. Empties the editor (which kicks
     * the filter listener to reset the predicate to "show all"), and
     * deselects any currently-selected model so the user's next click on a
     * dropdown item registers as a fresh selection.
     */
    @FXML
    private void onClearModelFilter() {
        modelChoice.getSelectionModel().clearSelection();
        modelChoice.getEditor().clear();
        modelChoice.getEditor().requestFocus();
    }

    /**
     * Show the selected model's full summary text in an information dialog.
     * Backed by QuPath's {@link Dialogs#showMessageDialog(String, String)} so
     * it matches the rest of the UI and avoids a ControlsFX dependency.
     */
    @FXML
    private void onShowModelInfo() {
        if (artifactCheckBox != null && artifactCheckBox.isSelected()) {
            Dialogs.showMessageDialog(RES.getString("title"), artifactDescription());
            return;
        }
        var model = modelChoice.getSelectionModel().getSelectedItem();
        if (model == null) {
            Dialogs.showMessageDialog(RES.getString("title"),
                    RES.getString("ui.model.info-none"));
            return;
        }
        var sb = new StringBuilder();
        sb.append(model.name()).append("\n")
          .append(RES.getString("ui.engine")).append(": ").append(model.task()).append("\n\n")
          .append(model.description());
        if (model.classes() != null && !model.classes().isEmpty()) {
            sb.append("\n\n").append(RES.getString("ui.model.info-classes")).append(": ")
              .append(String.join(", ", model.classes()));
        }
        Dialogs.showMessageDialog(RES.getString("title"), sb.toString());
    }

    /** Show or hide the "runtime not installed" banner and wire Run availability. */
    void refreshRuntimeBanner() {
        var runtimeReady = RuntimePaths.installedPython() != null;
        runtimeMissingBox.setVisible(!runtimeReady);
        runtimeMissingBox.setManaged(!runtimeReady);

        runButton.disableProperty().unbind();
        if (!runtimeReady || currentTask != null) {
            runButton.setDisable(true);
        } else {
            runButton.disableProperty().bind(Bindings.createBooleanBinding(() -> {
                if (artifactCheckBox != null && artifactCheckBox.isSelected()) {
                    var path = artifactField == null || artifactField.getText() == null
                            ? ""
                            : artifactField.getText().trim();
                    return path.isBlank();
                }
                return modelChoice.getSelectionModel().getSelectedItem() == null;
            }, artifactCheckBox.selectedProperty(),
                    artifactField.textProperty(),
                    modelChoice.getSelectionModel().selectedItemProperty()));
        }
    }

    @FXML
    private void onOpenInstaller() {
        if (runtimeInstallCommand == null) return;
        runtimeInstallCommand.run();
    }

    @FXML
    private void onTrainModel() {
        if (trainingCommand == null) return;
        trainingCommand.run();
    }

    /** Prepare the saved checkpoint for review without starting inference or replacing an active job. */
    boolean selectTrainedModel(Path run) throws java.io.IOException {
        if (currentTask != null) return false;
        TrainedModelInfo.readComplete(run);
        scopeCurrent.setSelected(true);
        artifactField.setText(run.toString());
        artifactCheckBox.setSelected(true);
        hideResultsLink();
        progressBar.setProgress(0);
        statusLabel.setText(RES.getString("ui.status.idle"));
        refreshRuntimeBanner();
        return true;
    }

    @FXML
    private void onBrowseArtifact() {
        var chooser = new DirectoryChooser();
        chooser.setTitle(RES.getString("ui.artifact.browse-title"));
        var initialDirectory = artifactInitialDirectory();
        if (initialDirectory != null && Files.isDirectory(initialDirectory)) {
            chooser.setInitialDirectory(initialDirectory.toFile());
        }
        var directory = chooser.showDialog(runButton.getScene().getWindow());
        if (directory != null) {
            artifactField.setText(directory.toPath().toString());
            artifactCheckBox.setSelected(true);
        }
    }

    @FXML
    private void onCancel() {
        if (currentTask != null) {
            cancelButton.setDisable(true);
            currentTask.stop();
        }
    }

    @FXML
    private void onRun() {
        if (RuntimePaths.installedPython() == null) {
            Dialogs.showErrorMessage(RES.getString("title"), RES.getString("error.python-not-set"));
            refreshRuntimeBanner();
            return;
        }
        var useArtifact = artifactCheckBox.isSelected();
        var model = modelChoice.getSelectionModel().getSelectedItem();
        if (!useArtifact && model == null) {
            return;
        }
        var artifactPath = useArtifact ? selectedArtifactPath() : null;
        if (useArtifact && artifactPath == null) {
            Dialogs.showErrorMessage(RES.getString("title"), RES.getString("error.artifact-not-set"));
            return;
        }
        TrainedModelInfo info = null;
        if (useArtifact) {
            try {
                info = TrainedModelInfo.readComplete(artifactPath);
            } catch (Exception e) {
                Dialogs.showErrorMessage(RES.getString("title"), e instanceof java.io.IOException
                        ? e.getMessage() : MessageFormat.format(RES.getString("ui.artifact.description.invalid"), artifactPath));
                return;
            }
        }
        var runLabel = useArtifact ? selectedArtifactLabel() : model.name();
        var builder = TIAToolbox.builder()
                .device(deviceChoice.getValue())
                .batchSize(batchSpinner.getValue())
                .autoGetMask(autoMaskCheckBox.isSelected());
        boolean semantic = info == null ? "semantic_segmentor".equals(model.engine())
                : "training.task.semantic-segmentation".equals(info.taskKey());
        if (semantic) {
            try {
                TrainingNumber.commit(minArea);
                TrainingNumber.commit(minHole);
                builder.segmentationRegions(minArea.getValue(), minHole.getValue(), mergeRegions.isSelected());
            } catch (IllegalArgumentException e) {
                Dialogs.showErrorMessage(RES.getString("title"), e.getMessage());
                return;
            }
        }
        var batch = resolveScope(runLabel, builder);
        if (batch == null || batch.isEmpty()) {
            return;
        }

        if (scopeProject.isSelected() && !confirmBatch(batch, runLabel, info, model)) return;

        if (useArtifact) {
            builder.artifactPath(artifactPath.toString());
        } else {
            builder.model(model.name());
        }
        var runner = builder.build();

        var task = new InferenceTask(batch, runLabel, runner);
        currentTask = task;
        statusLabel.textProperty().bind(task.messageProperty());

        runButton.disableProperty().unbind();
        runButton.disableProperty().set(true);
        cancelButton.setDisable(false);
        progressBar.progressProperty().bind(task.progressProperty());
        hideResultsLink();

        var th = new Thread(task, "tiatoolbox-run");
        th.setDaemon(true);
        th.start();
    }

    private boolean confirmBatch(List<InferenceTarget> batch, String modelName,
                                 TrainedModelInfo info, ModelInfo model) {
        boolean regions = info == null ? !"patch_predictor".equals(model.engine())
                : "training.task.semantic-segmentation".equals(info.taskKey());
        var message = new StringBuilder(MessageFormat.format(RES.getString("ui.batch.model"), modelName));
        if (info != null && info.grid() != null) {
            long total = 0;
            for (var entry : batch) {
                long tiles = entry.estimatedTiles(info.grid());
                if (tiles <= 0) {
                    total = 0;
                    break;
                }
                total += tiles;
            }
            if (total > 0) message.append("\n").append(MessageFormat.format(RES.getString("ui.batch.tiles"), total));
        }
        message.append("\n\n").append(RES.getString("ui.batch.saving"));
        if (regions) message.append("\n\n").append(RES.getString("ui.batch.regions"));
        var start = new ButtonType(RES.getString("ui.batch.run"), ButtonBar.ButtonData.OK_DONE);
        var alert = new Alert(Alert.AlertType.CONFIRMATION, message.toString(), ButtonType.CANCEL, start);
        alert.initOwner(runButton.getScene().getWindow());
        alert.setTitle(RES.getString("title"));
        alert.setHeaderText(MessageFormat.format(RES.getString("ui.batch.title"), batch.size()));
        alert.setResizable(true);
        alert.getDialogPane().setPrefWidth(500);
        return alert.showAndWait().orElse(ButtonType.CANCEL) == start;
    }

    /**
     * Build the work list from the selected scope radio. Shows an error dialog
     * and returns {@code null} on a misconfigured scope (no image / no project)
     * so the caller can bail without running.
     */
    private List<InferenceTarget> resolveScope(String model, TIAToolbox.Builder builder) {
        if (!scopeProject.isSelected()) {
            var imageData = qupath.getViewer().getImageData();
            if (imageData == null) {
                Dialogs.showErrorMessage(RES.getString("title"), RES.getString("error.no-image"));
                return null;
            }
            if (scopeSelected.isSelected()) {
                try {
                    builder.selectedAnnotations(imageData.getHierarchy().getSelectionModel().getSelectedObjects());
                } catch (IllegalArgumentException e) {
                    Dialogs.showErrorMessage(RES.getString("title"), e.getMessage());
                    return null;
                }
                // A partial run must not offer to erase a previous whole-slide result.
                return List.of(InferenceTarget.current(qupath, imageData, List.of()));
            }
            var runs = InferenceTarget.previousRuns(imageData, model);
            if (runs.isEmpty()) return List.of(InferenceTarget.current(qupath, imageData, List.of()));
            var choices = new LinkedHashMap<String, List<PathObject>>();
            String keep = RES.getString("ui.repeat.keep");
            choices.put(keep, List.of());
            runs.forEach((run, objects) -> choices.put(MessageFormat.format(
                    RES.getString("ui.repeat.replace"), run, objects.size()), objects));
            var dialog = new ChoiceDialog<>(keep, choices.keySet());
            dialog.initOwner(runButton.getScene().getWindow());
            dialog.setTitle(RES.getString("title"));
            dialog.setHeaderText(MessageFormat.format(RES.getString("ui.repeat.title"), model));
            dialog.setContentText(RES.getString("ui.repeat.results"));
            dialog.setResizable(true);
            var selection = dialog.showAndWait();
            if (selection.isEmpty()) return null;
            return List.of(InferenceTarget.current(qupath, imageData, choices.get(selection.get())));
        }
        var project = qupath.getProject();
        if (project == null || project.getImageList().isEmpty()) {
            Dialogs.showErrorMessage(RES.getString("title"), RES.getString("error.no-project"));
            return null;
        }
        var entries = new ArrayList<InferenceTarget>(project.getImageList().size());
        for (var entry : project.getImageList()) {
            entries.add(InferenceTarget.forProject(qupath, project, entry));
        }
        return entries;
    }

    private final class InferenceTask extends Task<Void> {
        private final List<InferenceTarget> entries;
        private final String runLabel;
        private final TIAToolbox runner;
        private final InferenceSummary summary = new InferenceSummary();
        private volatile boolean stopping;
        private volatile String prefix = "";
        private final ProgressListener listener = new ProgressListener() {
            private volatile String phase = "";

            @Override public void onStatus(String message) {
                phase = message;
                if (!stopping) updateMessage(prefix + message);
            }
            @Override public void onHeartbeat(int seconds) {
                if (!stopping) updateMessage(prefix + String.format(RES.getString("ui.status.phase"), phase, seconds));
            }
            @Override public boolean isCancelled() { return stopping; }
        };

        InferenceTask(List<InferenceTarget> entries, String runLabel, TIAToolbox runner) {
            this.entries = entries;
            this.runLabel = runLabel;
            this.runner = runner;
        }

        void stop() {
            stopping = true;
            updateMessage(RES.getString("ui.status.cancelling"));
        }

        @Override
        protected Void call() {
            updateProgress(entries.size() == 1 ? -1 : 0, entries.size());
            for (int i = 0; i < entries.size() && !stopping; i++) {
                var entry = entries.get(i);
                prefix = entries.size() == 1 ? ""
                        : String.format("[%d/%d] %s — ", i + 1, entries.size(), entry.name());
                listener.onStatus(String.format(RES.getString("ui.status.running"), runLabel));
                try {
                    summary.include(entry.run(runner, listener));
                } catch (CancellationException e) {
                    stopping = true;
                } catch (Exception e) {
                    logger.warn("Inference failed on {}", entry.name(), e);
                    summary.failed(entry.name(), e);
                }
                updateProgress(i + 1, entries.size());
            }
            if (stopping) cancel(false);
            return null;
        }

        @Override
        protected void succeeded() {
            resetButtons();
            statusLabel.setText(summary.describe());
            progressBar.setProgress(1.0);
            showResultsLink(runner.resultsDir());
        }

        @Override
        protected void failed() {
            resetButtons();
            var ex = getException();
            logger.error("Inference failed", ex);
            statusLabel.setText(String.format(RES.getString("ui.status.error"),
                    ex == null ? "unknown" : ex.getMessage()));
            progressBar.setProgress(0.0);
            Dialogs.showErrorMessage(RES.getString("title"), ex);
        }

        @Override
        protected void cancelled() {
            resetButtons();
            statusLabel.setText(RES.getString("ui.status.cancelled") + " " + summary.describe());
            progressBar.setProgress(0.0);
            showResultsLink(runner.resultsDir());
        }
    }

    private void resetButtons() {
        currentTask = null;
        progressBar.progressProperty().unbind();
        statusLabel.textProperty().unbind();
        cancelButton.setDisable(true);
        refreshRuntimeBanner();
    }

    private Path artifactInitialDirectory() {
        var projectBase = projectBaseDirectory();
        if (projectBase != null) {
            var trainingRoot = projectBase.resolve("tiatoolbox-training");
            if (Files.isDirectory(trainingRoot)) {
                return trainingRoot;
            }
            return Files.isDirectory(projectBase) ? projectBase : null;
        }

        var existingText = artifactField.getText() == null ? "" : artifactField.getText().trim();
        if (!existingText.isBlank()) {
            var existingPath = Path.of(existingText);
            var parent = Files.isDirectory(existingPath) ? existingPath : existingPath.getParent();
            if (parent != null && Files.isDirectory(parent)) {
                return parent;
            }
        }
        return null;
    }

    private Path projectBaseDirectory() {
        if (qupath == null || qupath.getProject() == null || qupath.getProject().getPath() == null) {
            return null;
        }
        var projectPath = qupath.getProject().getPath();
        var base = Files.isDirectory(projectPath) ? projectPath : projectPath.getParent();
        return base == null ? null : base;
    }

    private Path selectedArtifactPath() {
        var text = artifactField.getText() == null ? "" : artifactField.getText().trim();
        if (text.isBlank()) {
            return null;
        }
        return TrainedModelInfo.configPath(Path.of(text));
    }

    private String selectedArtifactLabel() {
        var text = artifactField.getText() == null ? "" : artifactField.getText().trim();
        if (text.isBlank()) {
            return "training artifact";
        }
        var path = Path.of(text);
        if (Files.isDirectory(path)) {
            var name = path.getFileName();
            return name == null ? text : name.toString();
        }
        var parent = path.getParent();
        var name = parent == null ? path.getFileName() : parent.getFileName();
        return name == null ? text : name.toString();
    }

    private void updateModelDescription() {
        if (artifactCheckBox != null && artifactCheckBox.isSelected()) {
            modelDescription.setText(artifactDescription());
            return;
        }
        var model = modelChoice == null ? null : modelChoice.getSelectionModel().getSelectedItem();
        regionOptions.setVisible(model != null && "semantic_segmentor".equals(model.engine()));
        modelDescription.setText(model == null ? "" : model.description());
    }

    private String artifactDescription() {
        regionOptions.setVisible(false);
        var text = artifactField.getText() == null ? "" : artifactField.getText().trim();
        if (text.isBlank()) {
            return RES.getString("ui.artifact.description.empty");
        }

        var path = selectedArtifactPath();
        if (!Files.isRegularFile(path)) {
            return MessageFormat.format(RES.getString("ui.artifact.description.missing"), path);
        }

        try {
            var info = TrainedModelInfo.read(path);
            regionOptions.setVisible("training.task.semantic-segmentation".equals(info.taskKey()));
            return MessageFormat.format(RES.getString("ui.artifact.description"),
                    info.architecture(), RES.getString(info.taskKey()), info.classes(),
                    info.patch(), info.stride(), info.resolution());
        } catch (Exception e) {
            logger.debug("Could not read training artifact {}", text, e);
            return MessageFormat.format(RES.getString("ui.artifact.description.invalid"), text);
        }
    }

    /** Open the most recent run's results folder in the system file browser. */
    @FXML
    private void onOpenResults() {
        resultsLink.setVisited(false);
        if (lastResultsDir != null) {
            GuiTools.browseDirectory(lastResultsDir.toFile());
        }
    }

    /** Reveal the "Open results folder" link, pointing at {@code dir}. */
    private void showResultsLink(Path dir) {
        lastResultsDir = dir;
        boolean show = dir != null && dir.toFile().isDirectory();
        if (show) {
            resultsLink.setText(MessageFormat.format(
                    RES.getString("ui.results.open"), dir.getFileName().toString()));
            if (resultsLink.getTooltip() != null) {
                resultsLink.getTooltip().setText(
                        RES.getString("ui.results.open-tip") + "\n" + dir.toAbsolutePath());
            }
        }
        resultsLink.setVisited(false);
        resultsLink.setVisible(show);
    }

    private void hideResultsLink() {
        resultsLink.setVisible(false);
    }
}
