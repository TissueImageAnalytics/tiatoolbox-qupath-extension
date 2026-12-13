package qupath.ext.tiatoolbox.ui;

import javafx.fxml.FXMLLoader;
import javafx.scene.Scene;
import javafx.stage.Stage;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import qupath.fx.dialogs.Dialogs;
import qupath.lib.gui.QuPathGUI;

import java.nio.file.Path;
import java.util.ResourceBundle;

/** Lazily builds and shows the extension dialog. One stage per extension load. */
public final class TIACommand implements Runnable {

    private static final Logger logger = LoggerFactory.getLogger(TIACommand.class);
    private static final ResourceBundle RES =
            ResourceBundle.getBundle("qupath.ext.tiatoolbox.ui.strings");

    private final QuPathGUI qupath;
    private final TrainingCommand training;
    private final RuntimeInstallCommand installer;
    private Stage stage;
    private TIAController controller;

    public TIACommand(QuPathGUI qupath, TrainingCommand training, RuntimeInstallCommand installer) {
        this.qupath = qupath;
        this.training = training;
        this.installer = installer;
    }

    @Override
    public void run() {
        showModel(null);
    }

    public void showModel(Path run) {
        try {
            if (stage == null) {
                buildStage();
            }
            boolean busy = run != null && !controller.selectTrainedModel(run);
            if (stage.isIconified()) stage.setIconified(false);
            if (!stage.isShowing()) stage.show();
            stage.toFront();
            stage.requestFocus();
            if (busy) {
                Dialogs.showInfoNotification(RES.getString("title"), RES.getString("training.results.busy"));
            }
        } catch (Exception e) {
            logger.error("Failed to show TIAToolbox dialog", e);
            if (run != null) {
                Dialogs.showErrorMessage(RES.getString("title"), RES.getString("training.results.model-unavailable"));
            }
        }
    }

    private void buildStage() throws Exception {
        var url = TIACommand.class.getResource("tiatoolbox_control.fxml");
        if (url == null) {
            throw new IllegalStateException("Missing FXML: tiatoolbox_control.fxml");
        }
        var loader = new FXMLLoader(url, RES);
        loader.setClassLoader(getClass().getClassLoader());
        var root = loader.<javafx.scene.Parent>load();
        controller = loader.getController();
        controller.setQuPath(qupath, training, installer);

        var stg = new Stage();
        stg.initOwner(qupath.getStage());
        stg.setTitle(RES.getString("title"));
        stg.setScene(new Scene(root));
        // The user can install or upgrade through the separate Extensions menu.
        stg.focusedProperty().addListener((obs, old, focused) -> {
            if (focused) controller.refreshRuntimeBanner();
        });
        // The Python sidecar is now JVM-wide (owned by TIAToolbox); closing
        // the dialog leaves it running so subsequent runs and Groovy scripts
        // don't pay the cold-start cost.
        this.stage = stg;
    }
}
