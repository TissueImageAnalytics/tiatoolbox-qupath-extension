package qupath.ext.tiatoolbox.ui;

import qupath.ext.tiatoolbox.TIAToolbox;

import java.text.MessageFormat;
import java.util.ResourceBundle;

/** Totals for committed images only. Never retain a batch's PathObjects. */
final class InferenceSummary {
    private static final ResourceBundle RES = ResourceBundle.getBundle("qupath.ext.tiatoolbox.ui.strings");

    private long added;
    private long repaired;
    private long skipped;
    private long filtered;
    private long filled;
    private long clipped;
    private long outside;
    private int failed;
    private String lastError;

    void include(TIAToolbox.Predictions predictions) {
        added += predictions.objects().size();
        clipped += predictions.clipped();
        outside += predictions.outside();
        if (predictions.geometry() != null) {
            repaired += predictions.geometry().repaired();
            skipped += predictions.geometry().dropped();
            filtered += predictions.geometry().filtered();
            filled += predictions.geometry().filled();
        }
    }

    void failed(String image, Exception error) {
        failed++;
        lastError = image + " — " + (error.getMessage() == null ? error.getClass().getSimpleName() : error.getMessage());
    }

    String describe() {
        var text = new StringBuilder(MessageFormat.format(RES.getString("ui.summary.added"), added));
        append(text, "repaired", repaired);
        append(text, "skipped", skipped);
        append(text, "filtered", filtered);
        append(text, "filled", filled);
        append(text, "clipped", clipped);
        append(text, "outside", outside);
        if (failed > 0) {
            text.append("\n").append(MessageFormat.format(RES.getString("ui.summary.failed"), failed, lastError));
        }
        return text.toString();
    }

    private static void append(StringBuilder text, String key, long count) {
        if (count > 0) text.append("  ·  ").append(MessageFormat.format(RES.getString("ui.summary." + key), count));
    }
}
