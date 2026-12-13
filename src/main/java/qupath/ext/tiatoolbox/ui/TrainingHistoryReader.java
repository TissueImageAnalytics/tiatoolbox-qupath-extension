package qupath.ext.tiatoolbox.ui;

import javafx.concurrent.Service;
import javafx.concurrent.Task;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.attribute.FileTime;

/** Read results off the FX thread. A new run or final read supersedes the live watcher. */
final class TrainingHistoryReader extends Service<TrainingHistory> {
    private Path directory;
    private boolean live;

    void read(Path directory, boolean live) {
        this.directory = directory;
        this.live = live;
        restart();
    }

    @Override
    protected Task<TrainingHistory> createTask() {
        var run = directory;
        boolean watch = live;
        return new Task<>() {
            @Override
            protected TrainingHistory call() throws Exception {
                if (!watch) {
                    return TrainingHistory.read(run);
                }
                // The sidecar replaces the config after publishing each complete history.
                var config = run.resolve("training_config.json");
                FileTime lastRead = null;
                while (!isCancelled()) {
                    try {
                        var stamp = Files.getLastModifiedTime(config);
                        if (!stamp.equals(lastRead)) {
                            var snapshot = TrainingHistory.read(run, false);
                            if (isCancelled()) break;
                            updateValue(snapshot);
                            lastRead = stamp;
                        }
                    } catch (IOException ignored) {
                        // Files may not exist until sampling is done. The final read reports errors.
                    }
                    Thread.sleep(1000);
                }
                return null;
            }
        };
    }
}
