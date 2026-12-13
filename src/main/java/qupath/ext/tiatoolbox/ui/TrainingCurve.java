package qupath.ext.tiatoolbox.ui;

import javafx.geometry.VPos;
import javafx.scene.Cursor;
import javafx.scene.canvas.Canvas;
import javafx.scene.canvas.GraphicsContext;
import javafx.scene.control.Label;
import javafx.scene.control.Tooltip;
import javafx.scene.layout.Region;
import javafx.scene.paint.Color;
import javafx.scene.text.TextAlignment;

import java.text.DecimalFormat;
import java.util.function.IntConsumer;

/** Compact chart with one cursor shared by the graph and the numerical scores. */
final class TrainingCurve extends Region {
    static final Color TRAIN = Color.web("#2b86c5");
    static final Color VALIDATION = Color.web("#dc762e");
    private static final double LEFT = 58;
    private static final double TOP = 10;
    private final Canvas canvas = new Canvas();
    private final Label axis;
    private final Label empty;
    private final IntConsumer select;
    private TrainingHistory history;
    private String metric;
    private int selected;
    private double width;
    private double height;

    TrainingCurve(String epochLabel, String hint, String noScores, IntConsumer select) {
        this.select = select;
        axis = new Label(epochLabel);
        axis.setOpacity(0.8);
        axis.setMouseTransparent(true);
        axis.textFillProperty().addListener(obs -> requestLayout());
        empty = new Label(noScores);
        empty.setMouseTransparent(true);
        getChildren().addAll(canvas, axis, empty);
        setMinHeight(145);
        setPrefHeight(169);
        setCursor(Cursor.CROSSHAIR);
        setOnMousePressed(event -> pick(event.getX()));
        setOnMouseDragged(event -> pick(event.getX()));
        Tooltip.install(this, new Tooltip(hint));
    }

    void show(TrainingHistory history, String metric, int selected) {
        this.history = history;
        this.metric = metric;
        this.selected = selected;
        requestLayout();
    }

    private double x(int number) {
        int start = history.epochs().getFirst().number();
        int span = history.latest().number() - start;
        return LEFT + (span == 0 ? width / 2 : width * (number - start) / span);
    }

    private void pick(double mouseX) {
        if (history == null) return;
        int nearest = 0;
        double distance = Double.POSITIVE_INFINITY;
        for (int i = 0; i < history.epochs().size(); i++) {
            double d = Math.abs(x(history.epochs().get(i).number()) - mouseX);
            if (d < distance) {
                nearest = i;
                distance = d;
            }
        }
        select.accept(nearest);
    }

    @Override
    protected void layoutChildren() {
        axis.autosize();
        width = getWidth() - LEFT - 20;
        height = getHeight() - TOP - axis.getHeight() - 25;
        axis.relocate(LEFT + (width - axis.getWidth()) / 2, getHeight() - axis.getHeight());
        canvas.setWidth(getWidth());
        canvas.setHeight(getHeight());
        var g = canvas.getGraphicsContext2D();
        g.clearRect(0, 0, getWidth(), getHeight());
        if (history == null || width <= 0 || height <= 0) return;

        String train = metric.equals("lr") ? "lr" : "train_" + metric;
        String val = "val_" + metric;
        double max = 0;
        boolean hasValue = false;
        for (var epoch : history.epochs()) {
            var a = epoch.value(train);
            var b = epoch.value(val);
            hasValue |= a != null || b != null;
            if (a != null) max = Math.max(max, a);
            if (b != null) max = Math.max(max, b);
        }
        empty.setVisible(!hasValue);
        if (!hasValue) {
            empty.autosize();
            empty.relocate((getWidth() - empty.getWidth()) / 2, (getHeight() - empty.getHeight()) / 2);
            return;
        }
        // A stable 0–1 scale for scores, a rounded upper limit for loss and learning rate.
        double limit = 1;
        if (max > 0 && (metric.equals("loss") || metric.equals("lr") || max > 1)) {
            double scale = Math.pow(10, Math.floor(Math.log10(max)));
            limit = Math.ceil(max / scale * 2) * scale / 2;
        }
        drawAxes(g, limit);
        g.setStroke(axis.getTextFill());
        g.setGlobalAlpha(0.5);
        g.setLineDashes(3, 3);
        g.strokeLine(x(selected), TOP, x(selected), TOP + height);
        g.setGlobalAlpha(1);
        g.setLineDashes();
        drawSeries(g, train, TRAIN, limit);
        drawSeries(g, val, VALIDATION, limit);
    }

    private void drawAxes(GraphicsContext g, double limit) {
        g.setFont(axis.getFont());
        g.setFill(axis.getTextFill());
        g.setStroke(axis.getTextFill());
        g.setTextBaseline(VPos.CENTER);
        g.setTextAlign(TextAlignment.RIGHT);
        var format = new DecimalFormat(limit < 0.01 || limit >= 1000 ? "0.##E0" : "0.####");
        for (int i = 0; i <= 4; i++) {
            double y = TOP + height * (1 - i / 4.0);
            g.setGlobalAlpha(i == 0 ? 0.32 : 0.13);
            g.strokeLine(LEFT, y, LEFT + width, y);
            g.setGlobalAlpha(0.87);
            g.fillText(i == 0 ? "0" : format.format(limit * i / 4), LEFT - 8, y, LEFT - 10);
        }
        g.setTextAlign(TextAlignment.CENTER);
        int first = history.epochs().getFirst().number();
        int last = history.latest().number();
        int step = 1;
        while ((last - first) / (double) step > width / 55) {
            step = step == 2 ? 5 : step * 2;
        }
        g.fillText(Integer.toString(first), x(first), TOP + height + 13);
        for (long tick = (first / (long) step + 1) * step; tick < last; tick += step) {
            double pos = x((int) tick);
            if (pos - x(first) > 36 && x(last) - pos > 36) {
                g.fillText(Long.toString(tick), pos, TOP + height + 13);
            }
        }
        if (last != first) g.fillText(Integer.toString(last), x(last), TOP + height + 13);
    }

    private void drawSeries(GraphicsContext g, String key, Color color, double limit) {
        g.setStroke(color);
        g.setFill(color);
        g.setLineWidth(2.1);
        Double lastY = null;
        int last = 0;
        for (var epoch : history.epochs()) {
            var value = epoch.value(key);
            int n = epoch.number();
            if (value == null) {
                lastY = null;
                continue;
            }
            double y = TOP + height * (1 - value / limit);
            if (lastY != null && last == n - 1) {
                g.strokeLine(x(last), lastY, x(n), y);
            } else {
                g.fillOval(x(n) - 2, y - 2, 4, 4);
            }
            if (n == selected) g.fillOval(x(n) - 4, y - 4, 8, 8);
            lastY = y;
            last = n;
        }
        g.setLineWidth(1);
    }
}
