package qupath.ext.tiatoolbox.ui;

import com.google.gson.Gson;
import javafx.beans.property.ReadOnlyStringWrapper;
import javafx.geometry.Insets;
import javafx.geometry.Pos;
import javafx.scene.Node;
import javafx.scene.control.ButtonBar;
import javafx.scene.control.ButtonType;
import javafx.scene.control.CheckBox;
import javafx.scene.control.Dialog;
import javafx.scene.control.Label;
import javafx.scene.control.ScrollPane;
import javafx.scene.control.TableColumn;
import javafx.scene.control.TableView;
import javafx.scene.control.TitledPane;
import javafx.scene.control.Tooltip;
import javafx.scene.image.Image;
import javafx.scene.image.ImageView;
import javafx.scene.layout.HBox;
import javafx.scene.layout.Priority;
import javafx.scene.layout.Region;
import javafx.scene.layout.StackPane;
import javafx.scene.layout.VBox;
import javafx.stage.Screen;
import javafx.stage.Window;
import qupath.ext.tiatoolbox.core.TrainingRequest;

import java.io.ByteArrayInputStream;
import java.text.MessageFormat;
import java.text.NumberFormat;
import java.util.ArrayList;
import java.util.Base64;
import java.util.List;
import java.util.Map;
import java.util.ResourceBundle;
import java.util.function.Function;

/** Confirmation after sampling, while the sidecar still owns the prepared datasets. */
record TrainingPreview(Map<String, Integer> train_counts, Map<String, Integer> val_counts,
                       int train_samples, int val_samples, int draws, String count_kind, List<String> warnings,
                       String device, Map<String, Coverage> train_coverage, Map<String, Coverage> val_coverage,
                       Map<String, List<Example>> examples) {
    private static final ResourceBundle RES = ResourceBundle.getBundle("qupath.ext.tiatoolbox.ui.strings");

    record Coverage(int patches, double fraction, int below_half) {}
    record Example(String slide, String split, double fraction, int x, int y, String image, String overlay) {}

    static TrainingPreview parse(String json) {
        return new Gson().fromJson(json, TrainingPreview.class);
    }

    boolean confirm(Window owner, TrainingRequest request, TrainingProject.ImageSelection images) {
        var dialog = new Dialog<ButtonType>();
        if (owner != null) dialog.initOwner(owner);
        dialog.setTitle(text("title"));
        dialog.setResizable(true);
        var pane = dialog.getDialogPane();
        var start = new ButtonType(text("start"), ButtonBar.ButtonData.OK_DONE);
        var back = new ButtonType(text("back"), ButtonBar.ButtonData.CANCEL_CLOSE);
        pane.getButtonTypes().setAll(back, start);

        var scroll = new ScrollPane(review(request, images));
        scroll.setFitToWidth(true);
        var screen = owner == null ? Screen.getPrimary()
                : Screen.getScreensForRectangle(owner.getX(), owner.getY(), 1, 1)
                        .stream().findFirst().orElse(Screen.getPrimary());
        scroll.setPrefViewportWidth(Math.min(720, screen.getVisualBounds().getWidth() - 85));
        scroll.setPrefViewportHeight(Math.min(675, screen.getVisualBounds().getHeight() - 155));
        pane.setContent(scroll);
        return dialog.showAndWait().orElse(back) == start;
    }

    VBox review(TrainingRequest request, TrainingProject.ImageSelection images) {
        var content = new VBox(9);
        content.setPadding(new Insets(6, 12, 6, 6));
        boolean segmentation = "semantic_segmentation".equals(request.task_type());
        var options = request.options();
        boolean balanced = "balanced".equals(options.sampling());
        long nTrain = request.slides().stream().filter(s -> "train".equals(s.split())).count();
        int skipped = images.included().size() - request.slides().size();
        content.getChildren().add(emphasis(MessageFormat.format(text("images"),
                nTrain, request.slides().size() - nTrain, images.excluded() + skipped)));
        if (images.excluded() > 0) {
            content.getChildren().add(label(MessageFormat.format(text("excluded"),
                    options.split_metadata_key(), images.test().size(), images.unassigned())));
        }
        if (skipped > 0) content.getChildren().add(label(MessageFormat.format(text("skipped"), skipped)));
        var table = new TableView<String>();
        table.setColumnResizePolicy(TableView.CONSTRAINED_RESIZE_POLICY_FLEX_LAST_COLUMN);
        table.setFixedCellSize(27);
        table.setPrefHeight(52 + 27 * Math.min(6, train_counts.size()));
        table.setMinHeight(Region.USE_PREF_SIZE);
        table.getColumns().add(column(text("class"), name -> name));
        table.getColumns().add(splitColumn(text("train"), train_samples, train_counts,
                train_coverage, segmentation, balanced));
        if (val_samples > 0) {
            table.getColumns().add(splitColumn(text("val"), val_samples,
                    val_counts, val_coverage, segmentation, balanced));
        }
        table.getItems().setAll(train_counts.keySet());
        content.getChildren().addAll(table, label(text(!segmentation ? "coverage"
                : balanced ? "balanced" : "contains")));
        var notices = new VBox(4);
        if (images.hasQuPathSplit() && !TrainingPlan.QUPATH_SPLIT.equals(options.split_metadata_key())) {
            notices.getChildren().add(label(RES.getString("training.split-override")));
        }
        if (!segmentation && train_coverage != null) {
            int weak = train_coverage.values().stream().mapToInt(Coverage::below_half).sum();
            if (weak > 0) notices.getChildren().add(label(MessageFormat.format(text("weak"), weak, train_samples)));
        }
        if (val_samples == 0) notices.getChildren().add(label(text("no-val")));
        if (options.include_predictions()) notices.getChildren().add(label(text("predictions")));
        for (var warning : warnings) notices.getChildren().add(label(warning));
        if (!notices.getChildren().isEmpty()) {
            notices.getChildren().addFirst(emphasis(text("check")));
            notices.setStyle("-fx-border-color: #d59834; -fx-border-width: 0 0 0 3; -fx-padding: 0 0 0 9;");
            content.getChildren().add(notices);
        }

        if (examples != null) {
            content.getChildren().add(gallery(table));
            table.getSelectionModel().selectFirst();
        }

        var details = new VBox(5);
        if (balanced) details.getChildren().add(label(MessageFormat.format(
                RES.getString("training.results.draws"), draws)));
        if (device != null && !device.isBlank())
            details.getChildren().add(label(MessageFormat.format(text("device"), device)));
        details.getChildren().add(label(RES.getString("training.class-ids") + "   "
                + classIds(request.class_mapping(), segmentation && !options.ignore_unlabelled())));
        details.getChildren().add(label(text("saved")));
        var info = new TitledPane(text("details"), details);
        info.setExpanded(false);
        content.getChildren().add(info);
        return content;
    }

    private static TableColumn<String, String> splitColumn(String split, int samples,
            Map<String, Integer> counts, Map<String, Coverage> coverage, boolean segmentation, boolean balanced) {
        var group = new TableColumn<String, String>(MessageFormat.format(text("totals"), split, samples));
        group.setReorderable(false);
        group.getColumns().add(column(text("patches"), name -> {
            int count = counts.getOrDefault(name, 0);
            var stats = coverage == null ? null : coverage.get(name);
            if (stats == null) return String.valueOf(count);
            if (stats.patches() == 0 && count == 0) return text("absent");
            if (balanced && segmentation)
                return MessageFormat.format(text("dominance"), stats.patches(), count);
            return NumberFormat.getIntegerInstance().format(stats.patches());
        }));
        if (coverage != null && !coverage.isEmpty()) {
            group.getColumns().add(column(text(segmentation ? "pixels" : "mean"), name -> {
                var stats = coverage.get(name);
                return stats == null || stats.patches() == 0 ? "—" : percent(stats.fraction());
            }));
        }
        return group;
    }

    private static TableColumn<String, String> column(String header, Function<String, String> value) {
        var column = new TableColumn<String, String>(header);
        column.setSortable(false);
        column.setReorderable(false);
        column.setCellValueFactory(c -> new ReadOnlyStringWrapper(value.apply(c.getValue())));
        return column;
    }

    static String percent(double value) {
        var format = NumberFormat.getPercentInstance();
        format.setMaximumFractionDigits(1);
        if (value > 0 && value < 0.001) return "<" + format.format(0.001);
        return format.format(value);
    }

    private Node gallery(TableView<String> table) {
        var title = emphasis("");
        var space = new Region();
        HBox.setHgrow(space, Priority.ALWAYS);
        var overlay = new CheckBox(text("overlay"));
        overlay.setSelected(true);
        var header = new HBox(8, title, space, overlay);
        header.setAlignment(Pos.CENTER_LEFT);
        var cards = new HBox(14);
        cards.setAlignment(Pos.TOP_CENTER);
        var note = label("");
        note.managedProperty().bind(note.visibleProperty());
        table.getSelectionModel().selectedItemProperty().addListener((obs, old, name) -> {
            cards.getChildren().clear();
            if (name == null) return;
            title.setText(MessageFormat.format(text("examples"), name));
            var items = examples.getOrDefault(name, List.of());
            var stats = train_coverage == null ? null : train_coverage.get(name);
            note.setVisible(stats != null && stats.below_half() > 0);
            if (note.isVisible())
                note.setText(MessageFormat.format(text("weak-class"), stats.below_half(), stats.patches()));
            overlay.setDisable(items.isEmpty());
            if (items.isEmpty()) {
                cards.getChildren().add(label(text("unavailable")));
                return;
            }
            items.stream().sorted(java.util.Comparator.comparing(Example::split))
                    .forEach(item -> cards.getChildren().add(card(item, overlay)));
        });
        return new VBox(6, header, note, cards, label(text("hint")));
    }

    private static Node card(Example example, CheckBox overlay) {
        var mask = picture(example.overlay());
        mask.visibleProperty().bind(overlay.selectedProperty());
        var image = new StackPane(picture(example.image()), mask);
        var caption = label(text(example.split()) + "  ·  " + percent(example.fraction()));
        var name = new Label(example.slide());
        name.setMaxWidth(190);
        name.setTextOverrun(javafx.scene.control.OverrunStyle.CENTER_ELLIPSIS);
        var card = new VBox(4, image, caption, name);
        card.setAlignment(Pos.TOP_CENTER);
        card.setMaxWidth(190);
        Tooltip.install(card, new Tooltip(example.slide() + "\n" +
                MessageFormat.format(text("position"), example.x(), example.y())));
        return card;
    }

    private static ImageView picture(String base64) {
        var view = new ImageView(new Image(new ByteArrayInputStream(Base64.getDecoder().decode(base64))));
        view.setFitWidth(180);
        view.setFitHeight(180);
        view.setPreserveRatio(true);
        return view;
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

    private static Label emphasis(String message) {
        var result = label(message);
        result.setStyle("-fx-font-weight: bold;");
        return result;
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
