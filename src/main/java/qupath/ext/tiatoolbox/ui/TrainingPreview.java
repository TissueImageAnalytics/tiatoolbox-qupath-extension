package qupath.ext.tiatoolbox.ui;

import com.google.gson.Gson;
import javafx.geometry.Insets;
import javafx.scene.control.ButtonBar;
import javafx.scene.control.ButtonType;
import javafx.scene.control.Dialog;
import javafx.scene.control.Label;
import javafx.scene.control.ScrollPane;
import javafx.scene.layout.ColumnConstraints;
import javafx.scene.layout.GridPane;
import javafx.scene.layout.VBox;
import javafx.stage.Window;
import qupath.ext.tiatoolbox.core.TrainingRequest;

import java.text.MessageFormat;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.ResourceBundle;

/** Confirmation after sampling, while the sidecar still owns the prepared datasets. */
record TrainingPreview(Map<String, Integer> train_counts, Map<String, Integer> val_counts,
                       int train_samples, int val_samples, int draws, String count_kind, List<String> warnings,
                       String device) {
    private static final ResourceBundle RES = ResourceBundle.getBundle("qupath.ext.tiatoolbox.ui.strings");

    static TrainingPreview parse(String json) {
        return new Gson().fromJson(json, TrainingPreview.class);
    }

    boolean confirm(Window owner, TrainingRequest request) {
        var dialog = new Dialog<ButtonType>();
        if (owner != null) dialog.initOwner(owner);
        dialog.setTitle(text("title"));
        dialog.setResizable(true);
        var pane = dialog.getDialogPane();
        var start = new ButtonType(text("start"), ButtonBar.ButtonData.OK_DONE);
        var back = new ButtonType(text("back"), ButtonBar.ButtonData.CANCEL_CLOSE);
        pane.getButtonTypes().setAll(back, start);

        long nTrain = request.slides().stream().filter(s -> "train".equals(s.split())).count();
        var content = new VBox(9);
        content.setPadding(new Insets(6, 12, 6, 6));
        var table = new GridPane();
        table.setVgap(5);
        for (var fraction : List.of(50, 25, 25)) {
            var column = new ColumnConstraints();
            column.setPercentWidth(fraction);
            table.getColumnConstraints().add(column);
        }
        addRow(table, 0, text("set"), text("train"), text("val"), true);
        addRow(table, 1, text("images"), String.valueOf(nTrain),
                String.valueOf(request.slides().size() - nTrain), false);
        addRow(table, 2, text("patches"), String.valueOf(train_samples), String.valueOf(val_samples), false);
        addRow(table, 3, text("class"), "", "", true);
        int row = 4;
        for (var label : train_counts.keySet()) {
            addRow(table, row++, label, String.valueOf(train_counts.get(label)),
                    String.valueOf(val_counts.getOrDefault(label, 0)), false);
        }
        content.getChildren().add(table);
        content.getChildren().add(label(text("contains".equals(count_kind) ? "contains" : "dominant")));
        if (val_samples == 0) content.getChildren().add(label(text("no-val")));
        var options = request.options();
        if ("balanced".equals(options.sampling())) {
            content.getChildren().add(label(MessageFormat.format(
                    RES.getString("training.results.draws"), draws)));
        }
        if (options.include_predictions()) content.getChildren().add(label(text("predictions")));
        content.getChildren().add(label(text("saved")));
        boolean segmentation = "semantic_segmentation".equals(request.task_type());
        content.getChildren().add(label(TrainingPlan.predictionHint(segmentation,
                options.patch_size(), options.inference_margin())));
        content.getChildren().add(label(RES.getString("training.class-ids") + ":   "
                + classIds(request.class_mapping(), segmentation && !options.ignore_unlabelled())));
        if (device != null && !device.isBlank()) {
            content.getChildren().add(label(MessageFormat.format(text("device"), device)));
        }
        for (var warning : warnings) {
            var message = label(warning);
            message.setStyle("-fx-font-weight: bold;");
            content.getChildren().add(message);
        }
        var scroll = new ScrollPane(content);
        scroll.setFitToWidth(true);
        scroll.setPrefViewportWidth(505);
        scroll.setPrefViewportHeight(Math.min(520, 240 + 26 * row + 40 * warnings.size()));
        pane.setContent(scroll);
        return dialog.showAndWait().orElse(back) == start;
    }

    /** The model's output IDs, which scripts and exported label maps use. */
    static String classIds(Map<String, Integer> mapping, boolean background) {
        var ids = new ArrayList<String>();
        if (background) ids.add("0 = Background");
        mapping.entrySet().stream()
                .sorted(Map.Entry.comparingByValue())
                .forEach(entry -> ids.add(entry.getValue() + " = " + entry.getKey()));
        return String.join(", ", ids);
    }

    private void addRow(GridPane table, int row, String name, String training, String validation, boolean header) {
        var fields = List.of(name, training, validation);
        for (int col = 0; col < (val_samples > 0 ? 3 : 2); col++) {
            var cell = label(fields.get(col));
            if (header) cell.setStyle("-fx-font-weight: bold;");
            table.add(cell, col, row);
        }
    }

    private static Label label(String text) {
        var label = new Label(text);
        label.setWrapText(true);
        label.setMinWidth(0);
        return label;
    }

    private static String text(String key) {
        return RES.getString("training.preview." + key);
    }
}
