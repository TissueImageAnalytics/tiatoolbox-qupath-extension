package qupath.ext.tiatoolbox.ui;

import javafx.application.Platform;
import javafx.beans.binding.Bindings;
import javafx.beans.property.BooleanProperty;
import javafx.beans.property.ReadOnlyObjectProperty;
import javafx.beans.property.SimpleBooleanProperty;
import javafx.beans.value.ChangeListener;
import javafx.collections.FXCollections;
import javafx.concurrent.Task;
import javafx.fxml.FXML;
import javafx.scene.Node;
import javafx.scene.control.Button;
import javafx.scene.control.CheckBox;
import javafx.scene.control.ChoiceBox;
import javafx.scene.control.ContentDisplay;
import javafx.scene.control.Label;
import javafx.scene.control.ProgressBar;
import javafx.scene.control.Spinner;
import javafx.scene.control.SpinnerValueFactory;
import javafx.scene.control.ScrollPane;
import javafx.scene.control.Tab;
import javafx.scene.control.TabPane;
import javafx.scene.control.TextField;
import javafx.scene.layout.FlowPane;
import javafx.scene.layout.VBox;
import javafx.stage.DirectoryChooser;
import javafx.stage.Stage;
import javafx.util.StringConverter;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import qupath.ext.tiatoolbox.TIAToolbox;
import qupath.ext.tiatoolbox.core.ProgressListener;
import qupath.ext.tiatoolbox.core.TrainingRequest;
import qupath.ext.tiatoolbox.core.TrainingRequest.Options;
import qupath.ext.tiatoolbox.core.TrainingResponse;
import qupath.ext.tiatoolbox.install.RuntimePaths;
import qupath.fx.dialogs.Dialogs;
import qupath.lib.gui.QuPathGUI;
import qupath.lib.objects.classes.PathClass;
import qupath.lib.projects.Project;

import java.awt.image.BufferedImage;
import java.nio.file.Files;
import java.nio.file.Path;
import java.text.MessageFormat;
import java.time.LocalDateTime;
import java.time.format.DateTimeFormatter;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.ResourceBundle;
import java.util.concurrent.CancellationException;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.FutureTask;
import java.util.function.Consumer;

/** Controller for QuPath project training. */
public class TrainingController {

    private static final Logger logger = LoggerFactory.getLogger(TrainingController.class);
    private static final ResourceBundle RES =
            ResourceBundle.getBundle("qupath.ext.tiatoolbox.ui.strings");
    private static final DateTimeFormatter RUN_ID_FORMAT =
            DateTimeFormatter.ofPattern("yyyyMMdd-HHmmss");
    private static final String TASK_PATCH_CLASSIFICATION = "patch_classification";
    private static final String TASK_SEMANTIC_SEGMENTATION = "semantic_segmentation";
    private static final String COMPACT_UNET = "CompactUNet:unet";
    private static final String EFFICIENT_UNET = "EfficientUNetTissueMaskModel:efficientnet_b0";

    @FXML private Label projectLabel;
    @FXML private TabPane tabs;
    @FXML private Tab setupTab;
    @FXML private Tab resultsTab;
    @FXML private ScrollPane resultsScroll;
    @FXML private TrainingResults results;
    @FXML private Button openRunButton;
    @FXML private Button setupButton;
    @FXML private VBox settingsBox;
    @FXML private FlowPane classBox;
    @FXML private Label classHint;
    @FXML private Label taskHint;
    @FXML private CheckBox includePredictionsCheck;
    @FXML private ChoiceBox<String> groupKeyField;
    @FXML private CheckBox backgroundCheck;
    @FXML private Node compactOptions;
    @FXML private Spinner<Integer> marginSpinner;
    @FXML private Label marginHint;
    @FXML private ChoiceBox<String> taskChoice;
    @FXML private ChoiceBox<String> backboneChoice;
    @FXML private ChoiceBox<String> deviceChoice;
    @FXML private Spinner<Integer> epochsSpinner;
    @FXML private Spinner<Integer> batchSpinner;
    @FXML private Spinner<Integer> patchSizeSpinner;
    @FXML private Spinner<Integer> strideSpinner;
    @FXML private Spinner<Double> mppSpinner;
    @FXML private Spinner<Integer> maxPatchesSpinner;
    @FXML private Spinner<Integer> seedSpinner;
    @FXML private Spinner<Double> validationSpinner;
    @FXML private ChoiceBox<String> splitKeyField;
    @FXML private Label splitHint;
    @FXML private ChoiceBox<String> samplingChoice;
    @FXML private Label minFractionLabel;
    @FXML private Spinner<Double> minFractionSpinner;
    @FXML private Label samplesLabel;
    @FXML private Spinner<Integer> samplesSpinner;
    @FXML private Label balancedHint;
    @FXML private ChoiceBox<String> augmentationChoice;
    @FXML private Spinner<Integer> jitterSpinner;
    @FXML private ChoiceBox<String> optimizerChoice;
    @FXML private TextField weightDecayField;
    @FXML private ChoiceBox<String> schedulerChoice;
    @FXML private ChoiceBox<String> monitorChoice;
    @FXML private CheckBox pretrainedCheck;
    @FXML private Spinner<Integer> workersSpinner;
    @FXML private TextField runNameField;
    @FXML private TextField learningRateField;
    @FXML private Label statusLabel;
    @FXML private ProgressBar progressBar;
    @FXML private Button refreshButton;
    @FXML private Button trainButton;
    @FXML private Button cancelButton;

    private ReadOnlyObjectProperty<Project<BufferedImage>> projectProperty;
    private QuPathGUI qupath;
    private TrainingTask currentTask;
    private Task<Map<String, TrainingProject.Counts>> scanTask;
    private Map<String, TrainingProject.Counts> classCounts = Map.of();
    private final Map<String, Boolean> selections = new HashMap<>();
    private final BooleanProperty segmentationTask = new SimpleBooleanProperty();
    /** The user's own choice, kept while one selected class forces Background on. */
    private boolean backgroundChosen;
    private boolean syncingBackground;
    private boolean strideLinked = true;
    private String validationMonitor = "dice";
    private final TrainingHistoryReader historyReader = new TrainingHistoryReader();
    private boolean refreshAfterTraining;
    private boolean refreshingMetadata;
    private TrainingProject.ImageSelection scannedImages;
    private final ChangeListener<Project<BufferedImage>> projectListener = (obs, old, project) -> {
        selections.clear();
        includePredictionsCheck.setSelected(false);
        if (currentTask == null) {
            refreshProjectClasses(true);
        } else {
            refreshAfterTraining = true;
        }
    };

    public void setQuPath(QuPathGUI qupath) {
        this.qupath = qupath;
        setProjectProperty(qupath.projectProperty());
    }

    void setModelOpener(Consumer<Path> opener) {
        results.setModelOpener(opener);
    }

    void setProjectProperty(ReadOnlyObjectProperty<Project<BufferedImage>> property) {
        if (projectProperty != null) {
            projectProperty.removeListener(projectListener);
        }
        projectProperty = property;
        projectProperty.addListener(projectListener);
        refreshProjectClasses(true);
    }

    @FXML
    private void initialize() {
        trainButton.visibleProperty().bind(setupTab.selectedProperty());
        setupButton.visibleProperty().bind(resultsTab.selectedProperty());
        cancelButton.visibleProperty().bind(cancelButton.disableProperty().not());
        progressBar.visibleProperty().bind(cancelButton.visibleProperty());
        classHint.managedProperty().bind(classHint.textProperty().isNotEmpty());
        classBox.managedProperty().bind(Bindings.isNotEmpty(classBox.getChildren()));
        includePredictionsCheck.visibleProperty().bind(includePredictionsCheck.disableProperty().not());
        includePredictionsCheck.managedProperty().bind(includePredictionsCheck.visibleProperty());
        statusLabel.visibleProperty().bind(setupTab.selectedProperty().or(statusLabel.textProperty().isNotEmpty()));
        for (var node : List.of(trainButton, setupButton, cancelButton, progressBar, statusLabel)) {
            node.managedProperty().bind(node.visibleProperty());
        }
        historyReader.valueProperty().addListener((observable, old, history) -> {
            if (history == null) return;
            boolean running = currentTask != null;
            results.show(history, running);
            if (running && history.latest() != null) {
                progressBar.setProgress((double) history.latest().number() / history.totalEpochs());
            }
        });
        setChoices(taskChoice, TASK_PATCH_CLASSIFICATION, TASK_SEMANTIC_SEGMENTATION);
        taskChoice.valueProperty().addListener(
                (obs, old, selected) -> updateTaskOptions());
        deviceChoice.setItems(FXCollections.observableArrayList("auto", "cpu"));
        if (!System.getProperty("os.name", "").startsWith("Mac")) deviceChoice.getItems().add("cuda");
        deviceChoice.getSelectionModel().select("auto");

        TrainingNumber.integer(epochsSpinner, "training.epochs", 1, 1000, 10, 1);
        TrainingNumber.integer(batchSpinner, "ui.batch-size", 1, 256, 8, 1);
        TrainingNumber.integer(patchSizeSpinner, "training.patch-size", 32, 2048, 256, 16);
        TrainingNumber.integer(strideSpinner, "training.stride", 32, 2048, patchSizeSpinner.getValue(), 16);
        TrainingNumber.decimal(mppSpinner, "training.mpp", 0.05, 20.0, 0.5, 0.05);
        TrainingNumber.integer(maxPatchesSpinner, "training.max-patches", 1, 100000, 250, 1);
        TrainingNumber.integer(seedSpinner, "training.seed", 0, Integer.MAX_VALUE, 1, 1);
        TrainingNumber.decimal(validationSpinner, "training.validation", 0, 90, 20, 5);
        TrainingNumber.integer(marginSpinner, "training.margin", 0, 1023, 0, 8);
        TrainingNumber.decimal(minFractionSpinner, "training.min-fraction", 0, 1, 0.5, 0.01);
        TrainingNumber.integer(samplesSpinner, "training.samples", 1, Integer.MAX_VALUE, 384, 16);
        TrainingNumber.integer(jitterSpinner, "training.jitter", 0, Integer.MAX_VALUE, 0, 1);
        TrainingNumber.integer(workersSpinner, "training.workers", 0, 128, 4, 1);
        learningRateField.setText("0.0001");
        backboneChoice.setConverter(new StringConverter<>() {
            @Override public String toString(String key) {
                return switch (key) {
                    case null -> "";
                    case COMPACT_UNET -> RES.getString("training.choice.compact");
                    case EFFICIENT_UNET -> RES.getString("training.choice.efficient");
                    default -> key;
                };
            }

            @Override public String fromString(String text) {
                throw new UnsupportedOperationException("Choice boxes are not editable");
            }
        });
        backboneChoice.valueProperty().addListener((obs, old, backbone) -> {
            var factory = (SpinnerValueFactory.IntegerSpinnerValueFactory) patchSizeSpinner.getValueFactory();
            factory.setAmountToStepBy(COMPACT_UNET.equals(backbone) ? 8 : isSegmentation() ? 32 : 16);
        });

        setChoices(samplingChoice, "capped", "balanced");
        setChoices(augmentationChoice, "light", "none");
        setChoices(optimizerChoice, "adam", "adamw");
        setChoices(schedulerChoice, "none", "cosine");
        setChoices(monitorChoice, "dice", "loss");
        pretrainedCheck.visibleProperty().bind(segmentationTask.not());
        pretrainedCheck.managedProperty().bind(pretrainedCheck.visibleProperty());
        var balanced = samplingChoice.valueProperty().isEqualTo("balanced");
        // A classification patch takes its dominant class's label, so its coverage matters in both modes.
        var minFraction = balanced.or(segmentationTask.not());
        for (var node : List.of(samplesLabel, samplesSpinner, balancedHint)) node.visibleProperty().bind(balanced);
        minFractionLabel.visibleProperty().bind(minFraction);
        minFractionSpinner.visibleProperty().bind(minFraction);
        for (var node : List.of(backgroundCheck, compactOptions, samplesLabel, samplesSpinner, balancedHint,
                minFractionLabel, minFractionSpinner)) {
            node.managedProperty().bind(node.visibleProperty());
        }
        compactOptions.visibleProperty().bind(backboneChoice.valueProperty().isEqualTo(COMPACT_UNET));
        maxPatchesSpinner.disableProperty().bind(balanced);
        configureMetadata(splitKeyField, "training.split-prompt");
        configureMetadata(groupKeyField, "training.group-prompt");
        splitKeyField.valueProperty().addListener((obs, old, key) -> {
            validationSpinner.setDisable(key != null && !key.isEmpty());
            updateMonitor();
            if (!refreshingMetadata && key != null) scanClasses(false);
        });
        validationSpinner.valueProperty().addListener((obs, old, value) -> updateMonitor());
        backgroundCheck.selectedProperty().addListener((obs, old, selected) -> {
            if (syncingBackground) return;
            backgroundChosen = selected;
            updateTrainAvailability();
        });
        includePredictionsCheck.selectedProperty().addListener((obs, old, selected) -> showClasses());
        patchSizeSpinner.valueProperty().addListener((obs, old, size) -> {
            if (strideLinked) strideSpinner.getValueFactory().setValue(size);
            updateMarginHint();
        });
        strideSpinner.valueProperty().addListener((obs, old, stride) ->
                strideLinked = stride.equals(patchSizeSpinner.getValue()));
        marginSpinner.valueProperty().addListener((obs, old, margin) -> updateMarginHint());
        updateTaskOptions();
    }

    /** Keep machine-readable option keys separate from localised choices. */
    private static void setChoices(ChoiceBox<String> choice, String... keys) {
        choice.setConverter(new StringConverter<>() {
            @Override public String toString(String key) {
                return switch (key) {
                    case null -> "";
                    case TASK_PATCH_CLASSIFICATION, TASK_SEMANTIC_SEGMENTATION ->
                            RES.getString("training.task." + key.replace('_', '-'));
                    default -> RES.getString("training.choice." + key);
                };
            }

            @Override public String fromString(String text) {
                throw new UnsupportedOperationException("Choice boxes are not editable");
            }
        });
        choice.getItems().setAll(keys);
        choice.getSelectionModel().selectFirst();
    }

    private void updateMarginHint() {
        int margin = marginSpinner.getValue();
        int output = patchSizeSpinner.getValue() - 2 * margin;
        marginHint.setVisible(margin > 0);
        marginHint.setText(output > 0 ? MessageFormat.format(RES.getString("training.margin-hint"), output)
                : RES.getString("training.error.margin"));
    }

    @FXML
    private void onRefresh() {
        refreshProjectClasses(false);
    }

    @FXML
    private void onSetup() {
        tabs.getSelectionModel().select(setupTab);
    }

    @FXML
    private void onOpenRun() {
        var chooser = new DirectoryChooser();
        chooser.setTitle(RES.getString("ui.artifact.browse-title"));
        if (projectProperty != null && projectProperty.get() != null) {
            var root = trainingRoot();
            if (Files.isDirectory(root)) chooser.setInitialDirectory(root.toFile());
        }
        var dir = chooser.showDialog(tabs.getScene().getWindow());
        if (dir != null) showRun(dir.toPath(), false);
    }

    private void showRun(Path directory, boolean live) {
        statusLabel.setText("");
        showResults(directory, live);
    }

    /** Training status stays bound to the running task, so leave the label alone. */
    private void showResults(Path directory, boolean live) {
        results.reset(directory, live);
        tabs.getSelectionModel().select(resultsTab);
        resultsScroll.setVvalue(0);
        readHistory(directory, live, false);
    }

    private void readHistory(Path directory, boolean live, boolean interrupted) {
        historyReader.setOnFailed(event -> {
            if (!interrupted) logger.debug("Unable to read training results from {}", directory, historyReader.getException());
            results.unavailable(interrupted);
            if (!interrupted && !live) statusLabel.setText(RES.getString("training.status.history"));
        });
        historyReader.read(directory, live);
    }

    @FXML
    private void onCancel() {
        if (currentTask != null) currentTask.stopTraining();
    }

    @FXML
    private void onTrain() {
        if (RuntimePaths.installedPython() == null) {
            Dialogs.showErrorMessage(RES.getString("title"), RES.getString("error.python-not-set"));
            return;
        }
        TrainingProject.Settings settings;
        try {
            settings = captureSettings();
        } catch (Exception e) {
            Dialogs.showErrorMessage(RES.getString("training.title"), e);
            return;
        }

        var task = new TrainingTask(settings);
        currentTask = task;
        setRunning(true);
        // Stay on Setup while sampling. The results open once the user starts training from the review.
        statusLabel.setText(RES.getString("training.status.sampling"));
        progressBar.setProgress(ProgressBar.INDETERMINATE_PROGRESS);
        var th = new Thread(task, "tiatoolbox-training");
        th.setDaemon(true);
        th.start();
    }

    private static void configureMetadata(ChoiceBox<String> choice, String prompt) {
        choice.setConverter(new StringConverter<>() {
            @Override public String toString(String value) {
                if (value == null || value.isEmpty()) return RES.getString(prompt);
                return choice.getItems().contains(value) ? value
                        : MessageFormat.format(RES.getString("training.metadata-missing"), value);
            }

            @Override public String fromString(String text) { return text; }
        });
        choice.getItems().add("");
        choice.setValue("");
    }

    private static void updateMetadata(ChoiceBox<String> field, List<String> keys, String selected) {
        field.getItems().setAll("");
        field.getItems().addAll(keys);
        // Never silently change to a random split or drop a grouping key on refresh.
        field.setValue(selected);
        field.setDisable(keys.isEmpty() && selected.isEmpty());
    }

    private void refreshProjectClasses(boolean newProject) {
        var project = projectProperty.get();
        var fields = TrainingPlan.metadataFields(project == null ? List.of() : project.getImageList().stream()
                .map(entry -> entry.getMetadata()).toList());
        var split = newProject ? "" : splitKeyField.getValue();
        boolean detected = fields.groups().contains(TrainingPlan.QUPATH_SPLIT);
        if (detected && split.isEmpty() && (newProject || !scannedImages.hasQuPathSplit())) {
            split = TrainingPlan.QUPATH_SPLIT;
        }
        refreshingMetadata = true;
        try {
            updateMetadata(splitKeyField, fields.splits(), split);
            updateMetadata(groupKeyField, fields.groups(), newProject ? "" : groupKeyField.getValue());
        } finally {
            refreshingMetadata = false;
        }
        scanClasses(true);
    }

    private String splitHintKey(String key, boolean nativeSplit) {
        if (!splitKeyField.getItems().contains(key)) return "training.split-unavailable";
        if (nativeSplit && !TrainingPlan.QUPATH_SPLIT.equals(key)) return "training.split-override";
        if (groupKeyField.isDisable()) return "training.no-metadata";
        if (splitKeyField.isDisable()) return "training.no-split";
        return key.isEmpty() ? "training.split-random" : "training.split-fixed";
    }

    private void scanClasses(boolean refresh) {
        var project = projectProperty.get();
        var key = splitKeyField.getValue();
        var images = TrainingProject.select(project == null ? List.of() : project.getImageList(), key);
        splitHint.setText(RES.getString(splitHintKey(key, images.hasQuPathSplit())));
        boolean unchanged = scannedImages != null && images.included().equals(scannedImages.included());
        scannedImages = images;
        if (!refresh && unchanged) return;
        if (scanTask != null) {
            scanTask.cancel(false);
            scanTask = null;
        }
        classCounts = Map.of();
        classBox.getChildren().clear();
        syncBackgroundOption();
        includePredictionsCheck.setDisable(true);
        trainButton.setDisable(true);
        classHint.setText("");
        if (project == null) {
            projectLabel.setText(RES.getString("training.no-project"));
            statusLabel.setText(RES.getString("training.project-required"));
            tabs.getSelectionModel().select(resultsTab);
            return;
        }
        projectLabel.setText(project.getName());
        var scan = new Task<Map<String, TrainingProject.Counts>>() {
            @Override protected Map<String, TrainingProject.Counts> call() throws Exception {
                return TrainingProject.scan(images.included(), this::isCancelled);
            }
        };
        scanTask = scan;
        statusLabel.setText(RES.getString("training.status.scanning"));
        scan.setOnSucceeded(event -> {
            if (scan != scanTask) return;
            scanTask = null;
            classCounts = scan.getValue();
            int predictions = classCounts.values().stream().mapToInt(TrainingProject.Counts::predictions).sum();
            includePredictionsCheck.setText(MessageFormat.format(
                    RES.getString("training.include-predictions"), predictions));
            if (predictions == 0) includePredictionsCheck.setSelected(false);
            includePredictionsCheck.setDisable(predictions == 0);
            showClasses();
            statusLabel.setText("");
        });
        scan.setOnFailed(event -> {
            if (scan != scanTask) return;
            scanTask = null;
            logger.error("Failed to scan project classes", scan.getException());
            statusLabel.setText(String.format(RES.getString("ui.status.error"), scan.getException().getMessage()));
        });
        Thread.ofPlatform().daemon().name("tiatoolbox-scan").start(scan);
    }

    private void showClasses() {
        classBox.getChildren().clear();
        classCounts.forEach((name, counts) -> {
            int total = counts.total(includePredictionsCheck.isSelected());
            if (total == 0) return;
            var cb = new CheckBox(name);
            cb.setMnemonicParsing(false);
            cb.setGraphic(new Label(MessageFormat.format(RES.getString("training.class-count"),
                    total, counts.images(includePredictionsCheck.isSelected()))));
            cb.setContentDisplay(ContentDisplay.RIGHT);
            cb.setSelected(selections.getOrDefault(name, !counts.ignored()));
            cb.selectedProperty().addListener((obs, old, selected) -> {
                selections.put(name, selected);
                updateTrainAvailability();
            });
            classBox.getChildren().add(cb);
        });
        updateTrainAvailability();
    }

    private void updateMonitor() {
        if (!monitorChoice.isDisable()) validationMonitor = monitorChoice.getValue();
        boolean fixedSplit = splitKeyField.getValue() != null && !splitKeyField.getValue().isEmpty();
        boolean canChoose = isSegmentation() && (validationSpinner.getValue() > 0 || fixedSplit);
        monitorChoice.setDisable(!canChoose);
        monitorChoice.setValue(canChoose ? validationMonitor : "loss");
    }

    private void updateTaskOptions() {
        boolean segmentation = isSegmentation();
        segmentationTask.set(segmentation);
        updateMonitor();
        minFractionSpinner.getValueFactory().setValue(segmentation ? 0.05 : 0.5);
        if (segmentation) {
            backboneChoice.setItems(FXCollections.observableArrayList(EFFICIENT_UNET, COMPACT_UNET));
        } else {
            backboneChoice.setItems(FXCollections.observableArrayList(
                    "CNNModel:resnet18",
                    "CNNModel:resnet34",
                    "CNNModel:resnet50",
                    "CNNModel:densenet121",
                    "CNNModel:mobilenet_v3_small",
                    "TimmModel:efficientnet_b0"
            ));
        }
        backboneChoice.getSelectionModel().selectFirst();
        updateMarginHint();
        updateTrainAvailability();
    }

    /** Capture FX state once. Reading slides and exporting their annotations can take several seconds. */
    private TrainingProject.Settings captureSettings() {
        var project = projectProperty.get();
        if (project == null || project.getImageList().isEmpty()) {
            throw new IllegalStateException(RES.getString("error.no-project"));
        }

        var mapping = selectedClassMapping();
        String issue = classIssue(mapping);
        if (!issue.isEmpty()) throw new IllegalStateException(RES.getString(issue));
        var options = trainingOptions();
        var images = TrainingProject.select(project.getImageList(), options.split_metadata_key());
        if (!images.equals(scannedImages)) {
            refreshProjectClasses(false);
            throw new IllegalStateException(RES.getString("training.error.split-changed"));
        }
        var openImages = new ArrayList<TrainingProject.OpenImage>();
        if (qupath != null) {
            for (var viewer : qupath.getAllViewers()) {
                var data = viewer.getImageData();
                if (data == null || !data.isChanged()) continue;
                var entry = project.getEntry(data);
                if (entry != null && images.included().contains(entry)) {
                    var objects = TrainingProject.filteredAnnotations(data.getHierarchy().getAnnotationObjects(),
                            mapping.keySet(), options.include_predictions());
                    openImages.add(new TrainingProject.OpenImage(entry, TrainingProject.annotationSnapshot(objects)));
                }
            }
        }
        return new TrainingProject.Settings(selectedTaskType(), images, mapping,
                parseBackbone(backboneChoice.getValue()), options, resolveRunDirectory(), List.copyOf(openImages));
    }

    private Options trainingOptions() {
        boolean compact = COMPACT_UNET.equals(backboneChoice.getValue());
        boolean balanced = "balanced".equals(samplingChoice.getValue());
        var splitKey = splitKeyField.getValue();
        for (var spinner : List.of(epochsSpinner, batchSpinner, patchSizeSpinner, strideSpinner,
                mppSpinner, seedSpinner, jitterSpinner, workersSpinner)) {
            TrainingNumber.commit(spinner);
        }
        if (splitKey.isEmpty()) TrainingNumber.commit(validationSpinner);
        boolean minFraction = balanced || !isSegmentation();
        if (minFraction) TrainingNumber.commit(minFractionSpinner);
        if (balanced) {
            TrainingNumber.commit(samplesSpinner);
        } else {
            TrainingNumber.commit(maxPatchesSpinner);
        }
        if (compact) TrainingNumber.commit(marginSpinner);
        double learningRate = parseNumber(learningRateField, false, "training.error.learning-rate");
        double weightDecay = parseNumber(weightDecayField, true, "training.error.weight-decay");
        int margin = compact ? marginSpinner.getValue() : 0;
        if (compact) {
            TrainingPlan.validateCompactPatch(patchSizeSpinner.getValue(), margin);
        } else if (isSegmentation()) {
            TrainingPlan.validateEfficientPatch(patchSizeSpinner.getValue());
        }
        return new Options(
                new Options.Run(deviceChoice.getValue(), epochsSpinner.getValue(), batchSpinner.getValue(),
                        seedSpinner.getValue(), workersSpinner.getValue(), 10),
                new Options.Patches(patchSizeSpinner.getValue(), strideSpinner.getValue(), mppSpinner.getValue(), margin),
                new Options.Validation(splitKey.isEmpty() ? validationSpinner.getValue() / 100.0 : 0.0,
                        splitKey, groupKeyField.getValue()),
                new Options.Labels(ignoreUnlabelled(), includePredictionsCheck.isSelected()),
                new Options.Sampling(samplingChoice.getValue(), maxPatchesSpinner.getValue(), 0.01,
                        minFraction ? minFractionSpinner.getValue() : 0.0, samplesSpinner.getValue()),
                new Options.Augmentation(augmentationChoice.getValue(), jitterSpinner.getValue()),
                new Options.Optimization(optimizerChoice.getValue(), learningRate, weightDecay,
                        schedulerChoice.getValue(), monitorChoice.getValue()));
    }

    private static double parseNumber(TextField field, boolean allowZero, String errorKey) {
        try {
            double value = Double.parseDouble(field.getText().trim());
            if (Double.isFinite(value) && (allowZero ? value >= 0 : value > 0)) {
                return value;
            }
        } catch (NumberFormatException ignored) {
            // Give the same field-specific error for invalid syntax and invalid range.
        }
        field.requestFocus();
        throw new IllegalArgumentException(RES.getString(errorKey));
    }

    private String selectedTaskType() {
        return taskChoice.getValue();
    }

    private boolean isSegmentation() {
        return TASK_SEMANTIC_SEGMENTATION.equals(selectedTaskType());
    }

    /** Segmentation learns only annotated pixels unless they are treated as Background. */
    private boolean ignoreUnlabelled() {
        return isSegmentation() && !backgroundCheck.isSelected();
    }

    /**
     * Without Background, segmentation needs two classes to learn anything. With one
     * class selected, force Background on, but restore the user's choice afterwards.
     */
    private void syncBackgroundOption() {
        if (!isSegmentation()) {
            taskHint.setText(RES.getString("training.task.patch-hint"));
            backgroundCheck.setVisible(false);
            return;
        }
        long selected = classBox.getChildren().stream()
                .filter(node -> node instanceof CheckBox box && box.isSelected())
                .count();
        backgroundCheck.setVisible(selected > 0);
        boolean single = selected == 1;
        syncingBackground = true;
        backgroundCheck.setSelected(single || backgroundChosen);
        syncingBackground = false;
        backgroundCheck.setDisable(single);
        var hint = RES.getString("training.task.pixel-hint");
        if (selected > 0) {
            hint += " " + RES.getString(single ? "training.background-single"
                    : backgroundChosen ? "training.background-hint" : "training.background-ignore");
        }
        taskHint.setText(hint);
    }

    private String classIssue(Map<String, Integer> mapping) {
        if (classBox.getChildren().isEmpty())
            return classCounts.isEmpty() ? "training.error.no-areas" : "training.error.only-predictions";
        if (isSegmentation() && mapping.isEmpty()) return "training.error.classes.segmentation";
        if (isSegmentation() && !ignoreUnlabelled()) {
            if (mapping.containsKey("Background")) return "training.error.background";
        } else if (mapping.size() < 2) {
            return "training.error.classes";
        }
        if (ignoreUnlabelled() && mapping.size() > 255) return "training.error.too-many-classes";
        return "";
    }

    private void updateTrainAvailability() {
        syncBackgroundOption();
        var mapping = selectedClassMapping();
        boolean hasProject = projectProperty != null && projectProperty.get() != null;
        String issue = scanTask == null && hasProject ? classIssue(mapping) : "";
        classHint.setText(issue.isEmpty() ? "" : RES.getString(issue));
        trainButton.setDisable(currentTask != null || !hasProject || scanTask != null || !issue.isEmpty());
    }

    private Map<String, Integer> selectedClassMapping() {
        var selected = classBox.getChildren().stream()
                .filter(CheckBox.class::isInstance)
                .map(CheckBox.class::cast)
                .filter(CheckBox::isSelected)
                .map(CheckBox::getText)
                .toList();
        var project = projectProperty == null ? null : projectProperty.get();
        List<String> order = project == null || !ignoreUnlabelled() ? List.of()
                : project.getPathClasses().stream().map(PathClass::toString).toList();
        return TrainingPlan.classMapping(selected, order, isSegmentation(), ignoreUnlabelled());
    }

    private TrainingRequest.ModelSpec parseBackbone(String value) {
        var parts = value.split(":", 2);
        var type = parts.length > 0 ? parts[0] : "CNNModel";
        var backbone = parts.length > 1 ? parts[1] : "resnet18";
        boolean classifier = type.equals("CNNModel") || type.equals("TimmModel");
        return new TrainingRequest.ModelSpec(type, backbone, classifier && pretrainedCheck.isSelected());
    }

    private Path trainingRoot() {
        var projectPath = projectProperty.get().getPath();
        var base = Files.isDirectory(projectPath) ? projectPath : projectPath.getParent();
        if (base == null) {
            base = Path.of(System.getProperty("user.home"));
        }
        return base.resolve("tiatoolbox-training");
    }

    private Path resolveRunDirectory() {
        var trainingRoot = trainingRoot();
        var name = runNameField.getText() == null ? "" : runNameField.getText().trim();
        var runName = safeRunName(name);
        if (runName.isBlank()) {
            runName = "run-" + RUN_ID_FORMAT.format(LocalDateTime.now());
        }
        var runDir = trainingRoot.resolve(runName);
        if (!Files.exists(runDir)) {
            return runDir;
        }

        var timestamp = RUN_ID_FORMAT.format(LocalDateTime.now());
        runDir = trainingRoot.resolve(runName + "-" + timestamp);
        for (int i = 2; Files.exists(runDir); i++) {
            runDir = trainingRoot.resolve(runName + "-" + timestamp + "-" + i);
        }
        return runDir;
    }

    private final class TrainingTask extends Task<TrainingResponse> {
        private final TrainingProject.Settings settings;
        private volatile boolean stopping;
        /** Set once the user starts training from the review, when the results open. */
        private volatile boolean reviewed;
        private volatile TrainingRequest request;

        TrainingTask(TrainingProject.Settings settings) {
            this.settings = settings;
        }

        void stopTraining() {
            stopping = true;
            cancelButton.setDisable(true);
            updateMessage(RES.getString("training.status.cancelling"));
            Thread.ofPlatform().daemon().name("tiatoolbox-stop").start(() -> TIAToolbox.cancelTraining(listener));
        }

        @Override
        protected void scheduled() {
            statusLabel.textProperty().bind(messageProperty());
        }

        @Override
        protected TrainingResponse call() throws Exception {
            updateMessage(RES.getString("training.status.sampling"));
            try {
                request = TrainingProject.export(settings, message -> {
                    if (stopping) throw new CancellationException();
                    updateMessage(message);
                });
                if (stopping) throw new CancellationException();
                updateMessage(RES.getString("training.status.starting"));
                return TIAToolbox.train(request, listener);
            } finally {
                // Release this dialog only after the source reader or Python call has ended.
                if (stopping) cancel(false);
            }
        }

        private final ProgressListener listener = new ProgressListener() {
            private volatile String status = "";

            @Override public boolean isCancelled() {
                return stopping;
            }

            @Override public boolean wantsTrainingExamples() { return true; }

            @Override public boolean confirmTraining(String previewJson) {
                if (stopping) return false;
                var preview = TrainingPreview.parse(previewJson);
                var confirm = new FutureTask<>(() -> {
                    if (stopping) return false;
                    var owner = tabs.getScene() == null ? null : tabs.getScene().getWindow();
                    if (owner instanceof Stage stage && (!stage.isShowing() || stage.isIconified())) {
                        // The user may have hidden training while sampling. Use the main window instead.
                        owner = stage.getOwner();
                        if (owner == null || !owner.isShowing()) return false;
                    }
                    if (!preview.confirm(owner, request, settings.images())) return false;
                    reviewed = true;
                    showResults(settings.directory(), true);
                    return true;
                });
                Platform.runLater(confirm);
                try {
                    if (confirm.get()) return true;
                    stopping = true;
                    return false;
                } catch (InterruptedException e) {
                    Thread.currentThread().interrupt();
                    stopping = true;
                    return false;
                } catch (ExecutionException e) {
                    throw new IllegalStateException("Cannot show training preview", e.getCause());
                }
            }

            @Override public void onStatus(String message) {
                if (stopping) return;
                status = message;
                updateMessage(message);
            }

            @Override public void onHeartbeat(int seconds) {
                if (stopping) return;
                updateMessage(status.isEmpty()
                        ? String.format(RES.getString("ui.status.heartbeat"), seconds)
                        : String.format(RES.getString("training.status.heartbeat"), status, seconds));
            }
        };

        @Override
        protected void succeeded() {
            statusLabel.textProperty().unbind();
            statusLabel.setText(MessageFormat.format(RES.getString("training.status.done"),
                    getValue().best_epoch(), settings.options().epochs()));
            progressBar.setProgress(1.0);
            setRunning(false);
            readHistory(settings.directory(), false, false);
        }

        @Override
        protected void failed() {
            statusLabel.textProperty().unbind();
            var ex = getException();
            logger.error("Training failed", ex);
            statusLabel.setText(String.format(RES.getString("ui.status.error"),
                    ex == null ? "unknown" : ex.getMessage()));
            progressBar.setProgress(0.0);
            setRunning(false);
            afterStop();
            Dialogs.showErrorMessage(RES.getString("training.title"), ex);
        }

        @Override
        protected void cancelled() {
            statusLabel.textProperty().unbind();
            statusLabel.setText(RES.getString("training.status.cancelled"));
            progressBar.setProgress(0.0);
            setRunning(false);
            afterStop();
        }

        /** Show any completed epochs, or return to Setup if training never started. */
        private void afterStop() {
            if (reviewed) {
                readHistory(settings.directory(), false, true);
            } else {
                onSetup();
            }
        }
    }

    private void setRunning(boolean running) {
        settingsBox.setDisable(running);
        refreshButton.setDisable(running);
        openRunButton.setDisable(running);
        cancelButton.setDisable(!running);
        if (!running) {
            currentTask = null;
            if (refreshAfterTraining) {
                refreshAfterTraining = false;
                refreshProjectClasses(true);
                return;
            }
        }
        updateTrainAvailability();
    }

    private static String safeRunName(String name) {
        if (name == null) {
            return "";
        }
        return name.trim()
                .replaceAll("[\\\\/:*?\"<>|\\p{Cntrl}]+", "_")
                .replaceAll("\\s+", " ")
                .replaceAll("^[. ]+|[. ]+$", "");
    }

}
