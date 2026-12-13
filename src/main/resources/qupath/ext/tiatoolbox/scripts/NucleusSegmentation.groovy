/**
 * TIAToolbox — HoVerNet nucleus instance segmentation on the current image.
 *
 * GPU is strongly recommended; CPU runs are slow on full slides. Tune the
 * batch size to fit in GPU memory.
 *
 * Prerequisites:
 *   1. Open a whole-slide image in the active viewer.
 *   2. Install the Python runtime once via Extensions → TIAToolbox →
 *      Install Python runtime…
 */

import qupath.ext.tiatoolbox.TIAToolbox

int added = TIAToolbox.builder()
        .model("hovernet_fast-pannuke")
        .device("auto")           // a supported GPU if there is one, otherwise the CPU
        .batchSize(4)
        .build()
        .run()

print "TIAToolbox: added ${added} nucleus detections to the hierarchy."
