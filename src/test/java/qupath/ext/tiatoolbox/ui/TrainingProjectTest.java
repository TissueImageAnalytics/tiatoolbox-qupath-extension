package qupath.ext.tiatoolbox.ui;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import qupath.ext.tiatoolbox.core.ResultImporter;
import qupath.lib.images.servers.ImageServerBuilder.DefaultImageServerBuilder;
import qupath.lib.objects.PathObject;
import qupath.lib.objects.PathObjects;
import qupath.lib.objects.classes.PathClass;
import qupath.lib.projects.Projects;
import qupath.lib.regions.ImagePlane;
import qupath.lib.roi.ROIs;

import java.awt.image.BufferedImage;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.HashMap;
import java.util.List;
import java.util.Set;

import static org.junit.jupiter.api.Assertions.*;

class TrainingProjectTest {
    private static PathObject area(String name) {
        return PathObjects.createAnnotationObject(ROIs.createRectangleROI(
                0, 0, 20, 25, ImagePlane.getDefaultPlane()), PathClass.fromString(name));
    }

    @Test
    void fixedSplitExcludesHeldOutEntriesBeforeOpeningAnySlides(@TempDir Path dir) throws Exception {
        var project = Projects.createProject(dir.toFile(), BufferedImage.class);
        var labels = List.of("Train", "Validation", " tEst ", "NONE", "");
        for (var label : labels) {
            var entry = project.addImage(DefaultImageServerBuilder.createInstance(
                    null, dir.resolve("missing-" + project.getImageList().size() + ".tif").toUri()));
            if (!label.isEmpty()) entry.getMetadata().put(TrainingPlan.QUPATH_SPLIT, label);
        }
        var entries = project.getImageList();
        var selection = TrainingProject.select(entries, TrainingPlan.QUPATH_SPLIT);
        // Missing information must still be validated if the entry has selected annotations.
        assertEquals(List.of(entries.get(0), entries.get(1), entries.get(4)), selection.included());
        assertEquals(List.of(entries.get(2)), selection.test());
        assertEquals(1, selection.unassigned());
        assertEquals(2, selection.excluded());
        var random = TrainingProject.select(entries, "");
        assertTrue(random.hasQuPathSplit());
        assertEquals(entries, random.included());
    }

    @Test
    void rejectsTestOverlapBySourceOrKnownPatient(@TempDir Path dir) throws Exception {
        var project = Projects.createProject(dir.toFile(), BufferedImage.class);
        var file = Files.createFile(dir.resolve("test.tif")).toRealPath();
        var entry = project.addImage(DefaultImageServerBuilder.createInstance(null, file.toUri()));
        var sameFile = new TrainingPlan.SplitInput("duplicate", "train", file);
        var otherFile = new TrainingPlan.SplitInput("other", "val", dir.resolve("other.tif"), "P1");
        var test = List.of(entry);
        assertThrows(IllegalArgumentException.class,
                () -> TrainingProject.checkTestOverlap(test, List.of(sameFile), ""));
        assertDoesNotThrow(() -> TrainingProject.checkTestOverlap(test, List.of(otherFile), "patient"));
        entry.getMetadata().put("patient", " P1 ");
        assertThrows(IllegalArgumentException.class,
                () -> TrainingProject.checkTestOverlap(test, List.of(otherFile), "patient"));
    }

    @Test
    void countsAndExportsTheSameClassifiedAreasPreservingQuPathClassPaths() {
        var tumour = area("Tumour: Positive");
        var stroma = area("Stroma: Positive");
        var artefact = area("Artefact*");
        var necrosis = area("Nécrose");
        var point = PathObjects.createAnnotationObject(
                ROIs.createPointsROI(5, 6, ImagePlane.getDefaultPlane()), necrosis.getPathClass());
        var line = PathObjects.createAnnotationObject(
                ROIs.createLineROI(0, 0, 8, 8, ImagePlane.getDefaultPlane()), necrosis.getPathClass());
        var unknown = PathObjects.createAnnotationObject(necrosis.getROI());
        var objects = List.of(tumour, stroma, artefact, necrosis, point, line, unknown);

        var counts = new HashMap<String, TrainingProject.Counts>();
        TrainingProject.countAreas(objects, counts);
        assertEquals(Set.of("Tumour: Positive", "Stroma: Positive", "Nécrose", "Artefact*"), counts.keySet());
        assertTrue(counts.get("Artefact*").ignored());
        assertFalse(counts.get("Nécrose").ignored());
        assertEquals(1, counts.get("Nécrose").total(false));
        assertEquals(List.of(stroma, necrosis), TrainingProject.filteredAnnotations(
                objects, Set.of("Stroma: Positive", "Nécrose"), false));
    }

    @Test
    void taggedPredictionsRequireOptInEvenWhenTheClassMatchesAManualArea() {
        var manual = area("Tumour");
        var prediction = area("Tumour");
        prediction.getMetadata().put(ResultImporter.PREDICTION_KEY, "trained model");
        var objects = List.of(manual, prediction);
        var counts = new HashMap<String, TrainingProject.Counts>();
        TrainingProject.countAreas(objects, counts);
        assertEquals(1, counts.get("Tumour").total(false));
        assertEquals(2, counts.get("Tumour").total(true));
        assertEquals(1, counts.get("Tumour").images(true));
        TrainingProject.countAreas(List.of(prediction), counts);
        assertEquals(1, counts.get("Tumour").images(false));
        assertEquals(2, counts.get("Tumour").images(true));
        assertEquals(List.of(manual), TrainingProject.filteredAnnotations(objects, Set.of("Tumour"), false));
        assertEquals(objects, TrainingProject.filteredAnnotations(objects, Set.of("Tumour"), true));
        assertTrue(TrainingProject.filteredAnnotations(objects, Set.of("Stroma"), true).isEmpty());
    }

    @Test
    void areaComparisonIgnoresObjectIdentityOrderAndUnrelatedEdits() {
        var tumour = area("Tumour");
        var stroma = area("Stroma");
        var saved = TrainingProject.annotationSnapshot(List.of(tumour, stroma));
        var renamed = area("Tumour");
        renamed.setName("Reviewed");
        var prediction = area("Stroma");
        prediction.getMetadata().put(ResultImporter.PREDICTION_KEY, "model");
        var open = List.of(area("Stroma"), area("Other"), renamed, prediction);
        var selected = Set.of("Tumour", "Stroma");
        assertEquals(saved, TrainingProject.annotationSnapshot(TrainingProject.filteredAnnotations(open, selected, false)));
        assertNotEquals(saved, TrainingProject.annotationSnapshot(TrainingProject.filteredAnnotations(open, selected, true)));
    }

    @Test
    void areaComparisonDetectsEditsEvenWhenTheCountOrBoundsStayTheSame() {
        var tumour = area("Tumour");
        var saved = TrainingProject.annotationSnapshot(List.of(tumour));
        var ellipse = PathObjects.createAnnotationObject(ROIs.createEllipseROI(
                0, 0, 20, 25, ImagePlane.getDefaultPlane()), tumour.getPathClass());
        assertNotEquals(saved, TrainingProject.annotationSnapshot(List.of(ellipse)));
        assertNotEquals(saved, TrainingProject.annotationSnapshot(List.of(area("Stroma"))));
        assertNotEquals(saved, TrainingProject.annotationSnapshot(List.of(tumour, area("Tumour"))));
        assertNotEquals(saved, TrainingProject.annotationSnapshot(List.of()));
    }

    @Test
    void readsCoverageSeparatelyFromSamplingWeightsAndShowsRarePixels() {
        var preview = TrainingPreview.parse("""
                {"train_counts":{"Stroma":10,"Tumour":0},"val_counts":{},"warnings":[],
                 "train_coverage":{"Tumour":{"patches":3,"fraction":0.00002,"below_half":0}},
                 "examples":{"Tumour":[{"slide":"Région","split":"train","x":3,"y":4,"fraction":0.001}]}}
                """);
        assertEquals(0, preview.train_counts().get("Tumour"));
        assertEquals(3, preview.train_coverage().get("Tumour").patches());
        assertTrue(TrainingPreview.percent(preview.train_coverage().get("Tumour").fraction()).startsWith("<"));
        assertEquals("Région", preview.examples().get("Tumour").getFirst().slide());
    }

    @Test
    void readsClassCountsAndSamplingWarningsWithoutCollapsingLabels() {
        var preview = TrainingPreview.parse("""
                {"train_counts":{"Tumour: Positive":8,"Stroma: Positive":7},
                 "val_counts":{"Tumour: Positive":0,"Stroma: Positive":5},
                 "train_samples":15,"val_samples":5,"draws":32,"count_kind":"dominant",
                 "warnings":["No validation patches for Tumour: Positive."]}
                """);
        assertEquals(2, preview.train_counts().size());
        assertEquals(0, preview.val_counts().get("Tumour: Positive"));
        assertEquals(15, preview.train_samples());
        assertEquals(32, preview.draws());
        assertEquals(1, preview.warnings().size());
    }
}
