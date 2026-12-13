package qupath.ext.tiatoolbox.ui;

import javafx.fxml.FXMLLoader;
import javafx.scene.Scene;
import javafx.stage.Stage;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import qupath.lib.gui.QuPathGUI;

import java.nio.file.Path;
import java.util.ResourceBundle;
import java.util.function.Consumer;

/** Builds and shows the model training dialog. */
public final class TrainingCommand implements Runnable {

    private static final Logger logger = LoggerFactory.getLogger(TrainingCommand.class);
    private static final ResourceBundle RES =
            ResourceBundle.getBundle("qupath.ext.tiatoolbox.ui.strings");

    private final QuPathGUI qupath;
    private Stage stage;
    private Consumer<Path> modelOpener;

    public TrainingCommand(QuPathGUI qupath) {
        this.qupath = qupath;
    }

    public void setModelOpener(Consumer<Path> modelOpener) {
        this.modelOpener = modelOpener;
    }

    @Override
    public void run() {
        try {
            // Saved results can be reviewed without loading the original project or Python.
            if (qupath == null) return;
            if (stage == null) {
                buildStage();
            }
            if (stage.isIconified()) stage.setIconified(false);
            if (!stage.isShowing()) stage.show();
            stage.toFront();
            stage.requestFocus();
        } catch (Exception e) {
            logger.error("Failed to show training dialog", e);
        }
    }

    private void buildStage() throws Exception {
        var url = TrainingCommand.class.getResource("training.fxml");
        if (url == null) {
            throw new IllegalStateException("Missing FXML: training.fxml");
        }
        var loader = new FXMLLoader(url, RES);
        loader.setClassLoader(getClass().getClassLoader());
        var root = loader.<javafx.scene.Parent>load();
        var controller = loader.<TrainingController>getController();
        controller.setQuPath(qupath);
        controller.setModelOpener(modelOpener);

        var stg = new Stage();
        stg.initOwner(qupath.getStage());
        stg.setTitle(RES.getString("training.title"));
        stg.setScene(new Scene(root));
        this.stage = stg;
    }
}
