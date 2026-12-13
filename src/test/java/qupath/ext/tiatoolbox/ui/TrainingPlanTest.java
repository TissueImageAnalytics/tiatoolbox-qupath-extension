package qupath.ext.tiatoolbox.ui;

import org.junit.jupiter.api.Test;
import qupath.ext.tiatoolbox.ui.TrainingPlan.SplitInput;

import java.nio.file.Path;
import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.util.stream.IntStream;

import static org.junit.jupiter.api.Assertions.assertDoesNotThrow;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class TrainingPlanTest {
    private static SplitInput image(String name, String value) {
        return new SplitInput(name, value, Path.of(name));
    }

    @Test
    void ignoreUnlabelledUsesOnlySelectedProjectClassesThenAlphabeticalExtras() {
        var mapping = TrainingPlan.classMapping(
                List.of("Fourth", "Second", "Third", "First"),
                List.of("Third", "Deselected", "First", "Third"), true, true);
        assertEquals(List.of("Third", "First", "Fourth", "Second"), List.copyOf(mapping.keySet()));
        assertEquals(List.of(0, 1, 2, 3), List.copyOf(mapping.values()));
    }

    @Test
    void defaultMappingRemainsAlphabeticWithBackgroundReservedOnlyForSegmentation() {
        var names = List.of("Z", "A");
        assertEquals(Map.of("A", 1, "Z", 2), TrainingPlan.classMapping(names, names, true, false));
        assertEquals(Map.of("A", 0, "Z", 1), TrainingPlan.classMapping(names, names, false, false));
    }

    @Test
    void randomSplitIsSeededAndAlwaysLeavesTrainingSlides() {
        var inputs = IntStream.range(0, 5).mapToObj(i -> image("slide" + i, null)).toList();
        var first = TrainingPlan.split(inputs, "", 0.4, 42, false);
        assertEquals(2, Collections.frequency(first, "val"));
        assertEquals(first, TrainingPlan.split(inputs, "", 0.4, 42, false));
        assertEquals(1, Collections.frequency(TrainingPlan.split(inputs, "", 0.01, 1, true), "val"));
        assertEquals(1, Collections.frequency(TrainingPlan.split(inputs, "", 0.9, 1, false), "train"));
        assertEquals(0, Collections.frequency(TrainingPlan.split(inputs, "", 0, 1, false), "val"));
    }

    @Test
    void splitChoicesUseValuesAcrossTheProjectAndLeaveGroupingFieldsAvailable() {
        var fields = TrainingPlan.metadataFields(List.of(
                Map.of("cohort", " TRAIN ", "case", "A", "bad", "train", "constant", "none",
                        TrainingPlan.QUPATH_SPLIT, "Train", "partial", "Train"),
                Map.of("cohort", "Val", "case", "B", "bad", "typo", "constant", "test",
                        TrainingPlan.QUPATH_SPLIT, "Validation", "partial", " "),
                Map.of(TrainingPlan.QUPATH_SPLIT, "Test", "validation only", "val"),
                Map.of(TrainingPlan.QUPATH_SPLIT, "None")));
        assertEquals(List.of("cohort", "partial", TrainingPlan.QUPATH_SPLIT), fields.splits());
        assertTrue(fields.groups().containsAll(List.of("case", "bad", "constant", "validation only")));
        assertTrue(TrainingPlan.metadataFields(List.of(Map.of())).splits().isEmpty());
    }

    @Test
    void explicitSplitOverridesSeedAndFractionAndKeepsImageOrder() {
        var inputs = List.of(image("first", " Val "), image("second", "TRAIN"), image("third", " Validation "));
        assertEquals(List.of("val", "train", "val"), TrainingPlan.split(inputs, "group", 0, 1, true));
        assertEquals(List.of("val", "train", "val"), TrainingPlan.split(inputs, "group", 0.9, 4, false));
    }

    @Test
    void missingAndUnknownMetadataIdentifyTheOffendingImageAndKey() {
        for (String value : new String[]{null, " ", "vaildation"}) {
            var inputs = List.of(image("one", "train"), image("two", value));
            var error = assertThrows(IllegalArgumentException.class,
                    () -> TrainingPlan.split(inputs, "my-split", 0.5, 1, false));
            assertTrue(error.getMessage().contains("two"));
            assertTrue(error.getMessage().contains("my-split"));
        }
    }

    @Test
    void requireTrainingSlidesAndRequireValidationOnlyForDice() {
        var valOnly = List.of(image("one", "val"), image("two", "val"));
        var trainOnly = List.of(image("one", "train"), image("two", "train"));
        assertThrows(IllegalArgumentException.class, () -> TrainingPlan.split(valOnly, "key", 0, 1, false));
        assertThrows(IllegalArgumentException.class, () -> TrainingPlan.split(trainOnly, "key", 0.5, 1, true));
        assertThrows(IllegalArgumentException.class, () -> TrainingPlan.split(trainOnly, "", 0, 1, true));
        assertEquals(List.of("train", "train"), TrainingPlan.split(trainOnly, "key", 0.5, 1, false));
    }

    @Test
    void repeatedSlidesCannotLeakBetweenSplits() {
        var inputs = List.of(image("one", "train"), image("two", "val"),
                new SplitInput("renamed", "val", Path.of("one")));
        var random = TrainingPlan.split(inputs, "", 0.5, 2, true);
        assertEquals(random.get(0), random.get(2));
        var error = assertThrows(IllegalArgumentException.class,
                () -> TrainingPlan.split(inputs, "group", 0, 1, true));
        assertTrue(error.getMessage().contains("one"));
        assertTrue(error.getMessage().contains("group"));
    }

    @Test
    void randomValidationHoldsOutWholeGroupsEvenWhenTheyHaveDifferentImageCounts() {
        var inputs = List.of(
                new SplitInput("one", null, Path.of("one"), "patient 1"),
                new SplitInput("two", null, Path.of("two"), "patient 2"),
                new SplitInput("three", null, Path.of("three"), " patient 1 "));
        var split = TrainingPlan.split(inputs, "", "patient", 0.2, 7, false);
        assertEquals(split.get(0), split.get(2));
        assertTrue(split.containsAll(List.of("train", "val")));
        assertEquals(split, TrainingPlan.split(inputs, "", "patient", 0.2, 7, false));
    }

    @Test
    void rejectsConflictingGroupsMissingValuesAndAGroupSpanningTwoExplicitSplits() {
        var first = new SplitInput("one", "train", Path.of("one"), "patient 1");
        for (var other : List.of(
                new SplitInput("two", "val", Path.of("two"), "patient 1"),
                new SplitInput("two", "train", Path.of("one"), "patient 2"),
                new SplitInput("two", "train", Path.of("two"), "  "),
                new SplitInput("two", "train", Path.of("two"), null))) {
            var error = assertThrows(IllegalArgumentException.class, () ->
                    TrainingPlan.split(List.of(first, other), "split", "case", 0, 1, false));
            assertTrue(error.getMessage().contains("case"));
        }
        var second = new SplitInput("two", "val", Path.of("two"), "patient 2");
        assertEquals(List.of("train", "val"),
                TrainingPlan.split(List.of(first, second), "split", "case", 0, 1, true));
    }

    @Test
    void oneImageRequiresAnExplicitTrainingOnlySplit() {
        var inputs = List.of(image("one", "train"));
        assertThrows(IllegalArgumentException.class, () -> TrainingPlan.split(inputs, "", 0.2, 1, false));
        assertEquals(List.of("train"), TrainingPlan.split(inputs, "", 0, 1, false));
        assertEquals(List.of("train"), TrainingPlan.split(inputs, "split", 0, 1, false));
    }

    @Test
    void neverSilentlyDisablesValidationWhenThereIsOnlyOneGroup() {
        var inputs = List.of(
                new SplitInput("one", null, Path.of("one"), "patient 1"),
                new SplitInput("two", null, Path.of("two"), "patient 1"));
        assertThrows(IllegalArgumentException.class,
                () -> TrainingPlan.split(inputs, "", "patient", 0.2, 7, false));
        assertEquals(List.of("train", "train"),
                TrainingPlan.split(inputs, "", "patient", 0, 7, false));
    }

    @Test
    void efficientPatchMustFitFiveDownsamplingSteps() {
        assertDoesNotThrow(() -> TrainingPlan.validateEfficientPatch(224));
        assertThrows(IllegalArgumentException.class, () -> TrainingPlan.validateEfficientPatch(240));
    }

    @Test
    void compactPatchMustMatchEncoderAndLeaveAPositiveInferenceRegion() {
        assertDoesNotThrow(() -> TrainingPlan.validateCompactPatch(224, 32));
        assertThrows(IllegalArgumentException.class, () -> TrainingPlan.validateCompactPatch(24, 0));
        assertThrows(IllegalArgumentException.class, () -> TrainingPlan.validateCompactPatch(220, 0));
        assertThrows(IllegalArgumentException.class, () -> TrainingPlan.validateCompactPatch(224, -1));
        assertThrows(IllegalArgumentException.class, () -> TrainingPlan.validateCompactPatch(224, 112));
    }
}
