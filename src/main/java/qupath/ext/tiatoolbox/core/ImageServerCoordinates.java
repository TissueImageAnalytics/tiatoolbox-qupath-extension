package qupath.ext.tiatoolbox.core;

import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParseException;
import com.google.gson.JsonParser;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import qupath.lib.images.servers.CroppedImageServer;
import qupath.lib.images.servers.ImageServer;
import qupath.lib.images.servers.SparseImageServer;
import qupath.lib.images.servers.TiledTransformingImageServer;
import qupath.lib.images.servers.TransformingImageServer;
import qupath.lib.images.servers.ZConcatenatedImageServer;
import qupath.lib.images.servers.ZProjectedImageServer;

import java.awt.image.BufferedImage;
import java.nio.file.Path;
import java.util.List;

/** Coordinate helpers for translating between QuPath display and source-slide coordinates. */
public final class ImageServerCoordinates {

    private static final Logger logger = LoggerFactory.getLogger(ImageServerCoordinates.class);

    private ImageServerCoordinates() {}

    /** Source file that the Python reader can reopen, or null for non-file images. */
    public static Path sourcePath(ImageServer<?> server) {
        var uri = server.getURIs().stream().findFirst().orElse(null);
        if (uri == null) return null;
        try {
            return Path.of(uri);
        } catch (RuntimeException e) {
            return null;
        }
    }

    /**
     * Python reopens the original file, so QuPath may only crop it (handled by
     * {@link #displayRegionInFullSlideCoordinates}). A rotation, flip or other
     * transform, or an image combined from several files, would misplace every
     * label and prediction without any error.
     */
    public static void requireOriginalPixels(ImageServer<?> server, String imageName) {
        displayRegionInFullSlideCoordinates(server, imageName);
    }

    /** QuPath's pixel width and height in microns, or null for an uncalibrated image. */
    public static List<Double> pixelSizeMicrons(ImageServer<?> server) {
        var calibration = server.getPixelCalibration();
        if (calibration == null || !calibration.hasPixelSizeMicrons()) return null;
        double width = calibration.getPixelWidthMicrons();
        double height = calibration.getPixelHeightMicrons();
        if (!(width > 0 && height > 0 && Double.isFinite(width) && Double.isFinite(height))) return null;
        return List.of(width, height);
    }

    /**
     * Returns the full-slide coordinate of QuPath's displayed image origin.
     *
     * <p>Most image servers display the full source image, so this is (0, 0).
     * QuPath's OpenSlide server can instead display an OpenSlide bounds crop,
     * while still reading tiles from the original level-0 canvas.
     */
    public static Origin displayOriginInFullSlideCoordinates(ImageServer<BufferedImage> server) {
        var region = displayRegionInFullSlideCoordinates(server);
        return new Origin(region.x(), region.y());
    }

    /**
     * Returns the source-slide region displayed by QuPath.
     *
     * <p>When {@link DisplayRegion#bounded()} is true, QuPath is displaying
     * only a bounded subregion of the image source. This is used to restrict
     * tiatoolbox WSI inference to the same visible canvas.
     */
    public static DisplayRegion displayRegionInFullSlideCoordinates(ImageServer<BufferedImage> server) {
        return displayRegionInFullSlideCoordinates(server, server.getMetadata().getName());
    }

    /** Resolve and validate the same mapping for annotation export and prediction import. */
    public static DisplayRegion displayRegionInFullSlideCoordinates(ImageServer<?> server, String imageName) {
        int width = server.getWidth(), height = server.getHeight();
        double x = 0, y = 0;
        boolean cropped = false;
        while (true) {
            if (server instanceof CroppedImageServer crop) {
                var region = crop.getCropRegion();
                x += region.getX();
                y += region.getY();
                cropped = true;
                server = wrappedServer(server, TransformingImageServer.class, imageName);
            } else if (server.getClass().getName().equals("qupath.lib.images.servers.PyramidGeneratingImageServer")) {
                server = wrappedServer(server, server.getClass(), imageName);
            } else {
                break;
            }
        }
        if (server instanceof TransformingImageServer<?> || server instanceof SparseImageServer
                || server instanceof TiledTransformingImageServer || server instanceof ZProjectedImageServer
                || server instanceof ZConcatenatedImageServer || server.getURIs().size() > 1) {
            throw new IllegalStateException(String.format(
                    "“%s” is rotated, flipped or otherwise transformed in QuPath (%s). TIAToolbox reads "
                            + "the original file, so annotations and predictions would not line up. "
                            + "Add the image to the project again without the transform.",
                    imageName, server.getClass().getSimpleName()));
        }
        var base = openSlideRegionFor(server);
        return new DisplayRegion(x + base.x(), y + base.y(), width, height, cropped || base.bounded());
    }

    // QuPath 0.6 and 0.7 expose no public accessor for these two wrappers.
    // Never assume a wrapper hides an untransformed source if its layout changes.
    private static ImageServer<?> wrappedServer(ImageServer<?> wrapper, Class<?> owner, String imageName) {
        try {
            var field = owner.getDeclaredField("server");
            if (field.trySetAccessible() && field.get(wrapper) instanceof ImageServer<?> source && source != wrapper)
                return source;
        } catch (ReflectiveOperationException | SecurityException e) {
            logger.debug("Cannot inspect wrapped QuPath server", e);
        }
        throw new IllegalStateException("Cannot verify the source coordinates of “" + imageName
                + "”. Add the original image without QuPath transformations.");
    }

    private static DisplayRegion openSlideRegionFor(ImageServer<?> server) {
        if (!"OpenSlide".equals(server.getServerType())) {
            return unboundedRegion(server.getWidth(), server.getHeight());
        }
        try {
            var method = server.getClass().getMethod("dumpMetadata");
            var metadata = method.invoke(server);
            if (metadata instanceof String json) {
                return openSlideRegionFromMetadata(
                        JsonParser.parseString(json),
                        server.getWidth(),
                        server.getHeight());
            }
        } catch (ReflectiveOperationException | JsonParseException | IllegalStateException e) {
            logger.debug("Could not read OpenSlide bounds metadata for coordinate correction", e);
        }
        return unboundedRegion(server.getWidth(), server.getHeight());
    }

    static Origin openSlideOriginFromMetadata(JsonElement metadata, int serverWidth, int serverHeight) {
        var region = openSlideRegionFromMetadata(metadata, serverWidth, serverHeight);
        return new Origin(region.x(), region.y());
    }

    static DisplayRegion openSlideRegionFromMetadata(JsonElement metadata, int serverWidth, int serverHeight) {
        if (metadata == null || !metadata.isJsonObject()) {
            return unboundedRegion(serverWidth, serverHeight);
        }
        var props = metadata.getAsJsonObject();
        var boundsX = intProperty(props, "openslide.bounds-x");
        var boundsY = intProperty(props, "openslide.bounds-y");
        var boundsWidth = intProperty(props, "openslide.bounds-width");
        var boundsHeight = intProperty(props, "openslide.bounds-height");
        if (boundsX == null || boundsY == null || boundsWidth == null || boundsHeight == null) {
            return unboundedRegion(serverWidth, serverHeight);
        }
        if (serverWidth != boundsWidth || serverHeight != boundsHeight) {
            return unboundedRegion(serverWidth, serverHeight);
        }
        return new DisplayRegion(boundsX, boundsY, boundsWidth, boundsHeight, true);
    }

    private static Integer intProperty(JsonObject obj, String name) {
        var element = obj.get(name);
        if (element == null || !element.isJsonPrimitive()) {
            return null;
        }
        try {
            return element.getAsInt();
        } catch (NumberFormatException | ClassCastException | IllegalStateException e) {
            logger.debug("Could not parse OpenSlide integer property {}={}", name, element);
            return null;
        }
    }

    public record Origin(double x, double y) {
        public static final Origin ZERO = new Origin(0.0, 0.0);

        public boolean isZero() {
            return x == 0.0 && y == 0.0;
        }
    }

    public record DisplayRegion(double x, double y, double width, double height, boolean bounded) {}

    private static DisplayRegion unboundedRegion(int width, int height) {
        return new DisplayRegion(0.0, 0.0, width, height, false);
    }
}
