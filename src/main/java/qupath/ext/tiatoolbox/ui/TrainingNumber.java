package qupath.ext.tiatoolbox.ui;

import javafx.scene.control.Spinner;
import javafx.scene.control.SpinnerValueFactory;
import javafx.util.StringConverter;

import java.text.MessageFormat;
import java.util.ResourceBundle;
import java.util.function.Function;

/** Keep invalid text visible on focus loss instead of letting JavaFX clamp it to a limit. */
final class TrainingNumber<T extends Number> extends StringConverter<T> {
    private static final ResourceBundle RES = ResourceBundle.getBundle("qupath.ext.tiatoolbox.ui.strings");
    private final SpinnerValueFactory<T> factory;
    private final String label;
    private final T min;
    private final T max;
    private final Function<String, T> parse;

    private TrainingNumber(SpinnerValueFactory<T> factory, String label, T min, T max, Function<String, T> parse) {
        this.factory = factory;
        this.label = label;
        this.min = min;
        this.max = max;
        this.parse = parse;
    }

    static void integer(Spinner<Integer> field, String label, int min, int max, int value, int step) {
        var factory = new SpinnerValueFactory.IntegerSpinnerValueFactory(min, max, value, step);
        factory.setConverter(new TrainingNumber<>(factory, label, min, max, Integer::valueOf));
        field.setValueFactory(factory);
    }

    static void decimal(Spinner<Double> field, String label, double min, double max, double value, double step) {
        var factory = new SpinnerValueFactory.DoubleSpinnerValueFactory(min, max, value, step);
        factory.setConverter(new TrainingNumber<>(factory, label, min, max, Double::valueOf));
        field.setValueFactory(factory);
    }

    @Override
    public String toString(T value) {
        return value == null ? "" : value.toString();
    }

    private T checked(String text) {
        try {
            T value = parse.apply(text.trim());
            if (value.doubleValue() >= min.doubleValue() && value.doubleValue() <= max.doubleValue()) {
                return value;
            }
        } catch (NumberFormatException ignored) {
            // Invalid format and out-of-range values need the same field-specific guidance.
        }
        throw new IllegalArgumentException(MessageFormat.format(RES.getString("training.error.range"),
                RES.getString(label), min.toString(), max.toString()));
    }

    @Override
    public T fromString(String text) {
        try {
            return checked(text);
        } catch (IllegalArgumentException e) {
            return factory.getValue();
        }
    }

    static void commit(Spinner<?> field) {
        try {
            var converter = (TrainingNumber<?>) field.getValueFactory().getConverter();
            converter.checked(field.getEditor().getText());
            field.commitValue();
        } catch (IllegalArgumentException e) {
            field.requestFocus();
            throw e;
        }
    }
}
