package qupath.ext.tiatoolbox.ui;

import javafx.collections.FXCollections;
import javafx.geometry.Insets;
import javafx.geometry.Pos;
import javafx.scene.Node;
import javafx.scene.control.Button;
import javafx.scene.control.ChoiceBox;
import javafx.scene.control.Hyperlink;
import javafx.scene.control.Label;
import javafx.scene.control.Separator;
import javafx.scene.control.Spinner;
import javafx.scene.control.SpinnerValueFactory;
import javafx.scene.control.ToggleButton;
import javafx.scene.control.ToggleGroup;
import javafx.scene.control.Tooltip;
import javafx.scene.layout.ColumnConstraints;
import javafx.scene.layout.GridPane;
import javafx.scene.layout.HBox;
import javafx.scene.layout.Priority;
import javafx.scene.layout.Region;
import javafx.scene.layout.VBox;
import javafx.scene.paint.Color;
import javafx.scene.shape.Circle;
import javafx.util.StringConverter;
import qupath.lib.gui.tools.GuiTools;

import java.nio.file.Path;
import java.text.DecimalFormat;
import java.text.MessageFormat;
import java.util.ArrayList;
import java.util.List;
import java.util.ResourceBundle;
import java.util.function.Consumer;

/** Shared view for live training and saved runs. All values below the plot use the selected epoch. */
public final class TrainingResults extends VBox {
    private static final ResourceBundle RES = ResourceBundle.getBundle("qupath.ext.tiatoolbox.ui.strings");
    private final Label name = new Label();
    private final Label samples = new Label();
    private final Hyperlink folder = new Hyperlink(text("folder"));
    private final Label placeholder = new Label(text("empty"));
    private final Label checkpoint = new Label();
    private final Label kept = new Label();
    private final Button best = new Button(text("best"));
    private final Button runModel = new Button(text("run-model"));
    private final HBox metrics = row();
    private final ChoiceBox<Integer> plotClass = new ChoiceBox<>();
    private final Label training = legend("train", TrainingCurve.TRAIN);
    private final Label validation = legend("val", TrainingCurve.VALIDATION);
    private final Spinner<Integer> epoch = new Spinner<>();
    private final Button latest = new Button(text("latest"));
    private final Label timing = new Label();
    private final TrainingCurve curve = new TrainingCurve(text("epoch"), text("curve-hint"),
            text("no-values"), this::select);
    private final VBox tables = new VBox(10);
    private final VBox contents;
    private final HBox heading;
    private final DecimalFormat scoreFormat = new DecimalFormat("0.0000");
    private final DecimalFormat rateFormat = new DecimalFormat("0.###E0");

    private TrainingHistory history;
    private TrainingHistory.Epoch selected;
    private boolean followLatest;
    private boolean changing;
    private String metric;

    public TrainingResults() {
        super(9);
        setPadding(new Insets(12, 16, 14, 16));
        name.setStyle("-fx-font-weight: bold; -fx-font-size: 1.15em;");
        name.setMinWidth(0);
        HBox.setHgrow(name, Priority.ALWAYS);
        samples.setOpacity(0.85);
        samples.setWrapText(true);
        var title = new VBox(3, name, samples);
        title.setMinWidth(0);
        heading = row(title, folder);
        HBox.setHgrow(title, Priority.ALWAYS);
        checkpoint.setStyle("-fx-font-weight: bold;");
        checkpoint.setWrapText(true);
        runModel.setTooltip(new Tooltip(text("run-hint")));
        runModel.setMinWidth(Region.USE_PREF_SIZE);
        var bestRow = row(checkpoint, space(), best, runModel);
        bestRow.setPadding(new Insets(5, 8, 5, 10));
        bestRow.setStyle("-fx-background-color: derive(-fx-control-inner-background, -6%);"
                + "-fx-background-radius: 5;");
        best.setOnAction(e -> choose(history.best()));
        latest.setOnAction(e -> choose(history.latest()));
        plotClass.setMinWidth(80);
        plotClass.setPrefWidth(158);
        plotClass.setAccessibleText(text("chart-class"));
        plotClass.setConverter(new StringConverter<>() {
            @Override public String toString(Integer id) {
                if (id == null || history == null) return "";
                return id == -1 ? text("all") : history.classNames().get(id);
            }

            @Override public Integer fromString(String text) {
                throw new UnsupportedOperationException("Choice boxes are not editable");
            }
        });
        plotClass.setOnAction(event -> {
            if (selected != null) draw();
        });
        epoch.setPrefWidth(86);
        epoch.setAccessibleText(text("epoch"));
        epoch.valueProperty().addListener((obs, old, value) -> {
            if (!changing && value != null) {
                history.epochs().stream().filter(item -> item.number() == value).findFirst().ifPresent(this::choose);
            }
        });
        var controls = row(new Label(text("epoch")), epoch, latest, space(), timing);
        timing.setOpacity(0.85);
        kept.setWrapText(true);
        kept.setMinHeight(Region.USE_PREF_SIZE);
        visible(kept, false);
        contents = new VBox(9, bestRow, kept, row(metrics, plotClass, space(), training, validation), curve,
                controls, tables);
        placeholder.setWrapText(true);
        placeholder.setPadding(new Insets(16, 0, 0, 0));
        getChildren().setAll(placeholder);
    }

    void setModelOpener(Consumer<Path> opener) {
        if (opener != null) runModel.setOnAction(event -> opener.accept(history.modelDirectory()));
    }

    void reset(Path run, boolean live) {
        selected = null;
        history = null;
        plotClass.getItems().clear();
        metric = null;
        followLatest = live;
        name.setText(run.getFileName() == null ? run.toString() : run.getFileName().toString());
        name.setTooltip(new Tooltip(run.toString()));
        folder.setOnAction(event -> {
            folder.setVisited(false);
            GuiTools.browseDirectory(run.toFile());
        });
        folder.setDisable(true);
        samples.setText("");
        placeholder.setText(text(live ? "waiting" : "loading"));
        getChildren().setAll(heading, placeholder);
    }

    void unavailable(boolean interrupted) {
        if (history == null || history.latest() == null) {
            placeholder.setText(text(interrupted ? "no-epochs" : "unavailable"));
        }
    }

    void show(TrainingHistory snapshot, boolean live) {
        history = snapshot;
        folder.setDisable(false);
        var counts = text("patches", history.trainSamples(), history.valSamples());
        if (history.balancedDraws() > 0) {
            counts += "   ·   " + text("draws", history.balancedDraws());
        }
        int completed = history.latest() == null ? 0 : history.latest().number();
        String summary = counts + "   ·   " + text("completed", completed, history.totalEpochs());
        long seconds = live ? history.remainingSeconds() : 0;
        if (seconds > 0) {
            summary += "   ·   " + (seconds < 60 ? text("seconds-left", seconds)
                    : text("minutes-left", Math.round(seconds / 60.0)));
        }
        samples.setText(summary);
        if (history.latest() == null) {
            placeholder.setText(text(live ? "waiting" : "no-epochs"));
            return;
        }
        if (metric == null) {
            buildChoices();
            getChildren().setAll(heading, contents);
        }
        checkpoint.setText(history.best() == null ? text("no-best")
                : text("checkpoint", metricTitle(history.bestMetric()), scoreFormat.format(history.bestValue()),
                        history.bestEpoch()));
        // Users expect the model from the last epoch. Say when an earlier one was kept.
        boolean earlier = !live && history.best() != null && completed == history.totalEpochs()
                && history.bestEpoch() < completed;
        String note = earlier ? text("kept", history.bestEpoch(), history.totalEpochs()) : "";
        // Advise only when the best epoch came within the first third of the run.
        if (earlier && history.bestEpoch() * 3 <= history.totalEpochs()) note += " " + text("kept-early");
        kept.setText(note);
        visible(kept, earlier);
        visible(runModel, !live && history.modelDirectory() != null && runModel.getOnAction() != null);
        var numbers = history.epochs().stream().map(TrainingHistory.Epoch::number).toList();
        changing = true;
        epoch.setValueFactory(new SpinnerValueFactory.ListSpinnerValueFactory<>(
                FXCollections.observableArrayList(numbers)));
        changing = false;
        if (!followLatest && selected != null && numbers.contains(selected.number())) {
            choose(selected);
        } else {
            choose(followLatest || history.best() == null ? history.latest() : history.best());
        }
    }

    private void buildChoices() {
        plotClass.getItems().add(-1);
        for (int id : history.classNames().keySet()) {
            if (history.hasMetric("train_dice_" + id) || history.hasMetric("val_dice_" + id)) {
                plotClass.getItems().add(id);
            }
        }
        plotClass.getSelectionModel().selectFirst();
        var toggles = new ToggleGroup();
        metrics.getChildren().clear();
        metric = history.bestMetric().equals("val_dice") && history.hasMetric("val_dice") ? "dice" : "loss";
        for (var key : List.of("loss", "dice", "iou", "accuracy", "f1", "lr")) {
            if (!key.equals("loss") && !history.hasMetric(key) && !history.hasMetric("train_" + key)
                    && !history.hasMetric("val_" + key)) continue;
            var toggle = new ToggleButton(text(key));
            toggle.setToggleGroup(toggles);
            toggle.setSelected(key.equals(metric));
            toggle.setOnAction(event -> {
                toggle.setSelected(true);
                metric = key;
                draw();
            });
            metrics.getChildren().add(toggle);
        }
    }

    private void select(int index) {
        var item = history.epochs().get(index);
        if (item != selected) choose(item);
    }

    private void choose(TrainingHistory.Epoch item) {
        if (item == null) return;
        selected = item;
        followLatest = item.number() == history.latest().number();
        changing = true;
        epoch.getValueFactory().setValue(item.number());
        changing = false;
        latest.setDisable(followLatest);
        best.setDisable(history.best() == null || history.bestEpoch() == item.number());
        var details = new ArrayList<String>();
        if (item.value("epoch_time") != null) details.add(text("duration", item.value("epoch_time")));
        if (item.value("lr") != null) details.add(text("rate", rateFormat.format(item.value("lr"))));
        timing.setText(String.join("   ·   ", details));
        draw();
        showScores();
    }

    private void draw() {
        boolean byClass = plotClass.getItems().size() > 1 && (metric.equals("dice") || metric.equals("iou"));
        visible(plotClass, byClass);
        Integer id = plotClass.getValue();
        String key = byClass && id != null && id >= 0 ? metric + "_" + id : metric;
        visible(training, !metric.equals("lr"));
        visible(validation, history.hasMetric("val_" + key));
        curve.show(history, key, selected.number());
    }

    private void showScores() {
        tables.getChildren().clear();
        var scores = List.of("loss", "dice", "iou", "accuracy", "f1").stream()
                .filter(k -> history.hasMetric("train_" + k) || history.hasMetric("val_" + k)).toList();
        var splits = history.hasMetric("val_loss") ? List.of("train", "val") : List.of("train");
        var summary = grid(scores.size());
        cell(summary, 0, 0, text("overall"));
        for (int i = 0; i < scores.size(); i++) cell(summary, i + 1, 0, text(scores.get(i)));
        for (int r = 0; r < splits.size(); r++) {
            var split = splits.get(r);
            cell(summary, 0, r + 1, text(split));
            for (int c = 0; c < scores.size(); c++) {
                value(summary, c + 1, r + 1, split + "_" + scores.get(c));
            }
        }
        tables.getChildren().add(summary);

        var columns = new ArrayList<String>();
        for (var score : List.of("dice", "iou")) {
            for (var split : splits) {
                String key = split + "_" + score;
                if (history.classNames().keySet().stream().anyMatch(i -> selected.metrics().containsKey(key + "_" + i))) {
                    columns.add(key);
                }
            }
        }
        if (columns.isEmpty()) return;
        var classes = grid(columns.size());
        cell(classes, 0, 0, text("class"));
        for (int c = 0; c < columns.size(); c++) cell(classes, c + 1, 0, text(columns.get(c)));
        int r = 0;
        for (var entry : history.classNames().entrySet()) {
            cell(classes, 0, ++r, entry.getValue());
            for (int c = 0; c < columns.size(); c++) {
                value(classes, c + 1, r, columns.get(c) + "_" + entry.getKey());
            }
        }
        tables.getChildren().addAll(new Separator(), classes);
    }

    private void value(GridPane grid, int column, int row, String key) {
        var value = selected.value(key);
        var label = cell(grid, column, row, value == null ? "—" : scoreFormat.format(value));
        if (value == null) label.setTooltip(new Tooltip(text("undefined")));
    }

    private static GridPane grid(int numericColumns) {
        var table = new GridPane();
        table.setHgap(8);
        table.setVgap(5);
        for (int i = 0; i <= numericColumns; i++) {
            var column = new ColumnConstraints();
            column.setPercentWidth(i == 0 ? 32 : 68.0 / numericColumns);
            table.getColumnConstraints().add(column);
        }
        return table;
    }

    private static Label cell(GridPane grid, int column, int row, String value) {
        var label = new Label(value);
        label.setAlignment(column == 0 ? Pos.CENTER_LEFT : Pos.CENTER_RIGHT);
        label.setMinWidth(0);
        label.setMaxWidth(Double.MAX_VALUE);
        if (row == 0) label.setStyle("-fx-font-weight: bold;");
        if (column == 0 && row > 0) label.setTooltip(new Tooltip(value));
        grid.add(label, column, row);
        return label;
    }

    private static Label legend(String key, Color color) {
        return new Label(text(key), new Circle(4, color));
    }

    private static void visible(Node node, boolean value) {
        node.setVisible(value);
        node.setManaged(value);
    }

    private static Region space() {
        var space = new Region();
        HBox.setHgrow(space, Priority.ALWAYS);
        return space;
    }

    private static HBox row(Node... nodes) {
        var row = new HBox(8, nodes);
        row.setAlignment(Pos.CENTER_LEFT);
        return row;
    }

    private static String metricTitle(String key) {
        String name = "training.results.best." + key;
        return RES.containsKey(name) ? RES.getString(name) : key;
    }

    private static String text(String key, Object... args) {
        var pattern = RES.getString("training.results." + key);
        return args.length == 0 ? pattern : MessageFormat.format(pattern, args);
    }
}
