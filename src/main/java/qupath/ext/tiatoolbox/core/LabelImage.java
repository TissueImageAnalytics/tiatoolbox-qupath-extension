package qupath.ext.tiatoolbox.core;

import qupath.lib.analysis.images.SimpleImage;

import java.io.EOFException;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.ByteBuffer;
import java.nio.channels.FileChannel;
import java.nio.file.Path;

/**
 * Row-major label map written by the sidecar. QuPath compares each pixel
 * with its left and upper neighbours, so two rows suffice even on a WSI.
 * No memory mapping: the temporary file must be deletable on Windows.
 */
final class LabelImage implements SimpleImage, AutoCloseable {
    private final FileChannel input;
    private final InferenceResponse.Raster map;
    private final ProgressListener listener;
    private final byte[][] rows;
    private final int[] indices = {-1, -1};

    LabelImage(Path path, InferenceResponse.Raster map, ProgressListener listener) throws IOException {
        this.map = map;
        this.listener = listener;
        if (map.width() <= 0 || map.height() <= 0 || (map.bytes() != 1 && map.bytes() != 2)
                || !(map.scale_x() > 0 && map.scale_y() > 0 && Double.isFinite(map.scale_x() * map.scale_y()))
                || map.classes() == null)
            throw new IOException("Invalid segmentation map dimensions or scale.");
        int stride = Math.multiplyExact(map.width(), map.bytes());
        if (java.nio.file.Files.size(path) != (long) stride * map.height())
            throw new IOException("Incomplete segmentation map.");
        rows = new byte[2][stride];
        input = FileChannel.open(path);
    }

    @Override public int getWidth() { return map.width(); }
    @Override public int getHeight() { return map.height(); }

    @Override public float getValue(int x, int y) {
        int slot = y & 1;
        var row = rows[slot];
        if (indices[slot] != y) {
            ProgressListener.checkCancelled(listener);
            var buffer = ByteBuffer.wrap(row);
            try {
                while (buffer.hasRemaining()) {
                    if (input.read(buffer, (long)y * row.length + buffer.position()) < 0) throw new EOFException();
                }
            } catch (IOException e) {
                throw new UncheckedIOException(e);
            }
            indices[slot] = y;
        }
        if (map.bytes() == 1) return row[x] & 255;
        return ((row[2*x] & 255) << 8) | (row[2*x + 1] & 255);
    }

    /** Conservatively leave holes beside a mask boundary intact. */
    boolean containsMaskedPixel(org.locationtech.jts.geom.Envelope bounds) {
        int masked = map.bytes() == 1 ? 255 : 65535;
        for (int y = Math.max(0, (int)bounds.getMinY()); y < Math.min(getHeight(), bounds.getMaxY()); y++)
            for (int x = Math.max(0, (int)bounds.getMinX()); x < Math.min(getWidth(), bounds.getMaxX()); x++)
                if (getValue(x, y) == masked) return true;
        return false;
    }

    @Override public void close() throws IOException { input.close(); }
}
