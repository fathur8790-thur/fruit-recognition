package app.ij.mlwithtensorflowlite;

import org.junit.Test;

import java.nio.ByteBuffer;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertNotNull;
import static org.junit.Assert.assertNull;
import static org.junit.Assert.assertTrue;

public class FruitClassifierTest {

    private FruitClassifier.FruitInfo[] sampleCatalog() {
        return new FruitClassifier.FruitInfo[]{
                new FruitClassifier.FruitInfo("APEL", "Manfaat apel", "Efek apel"),
                new FruitClassifier.FruitInfo("NANAS", "Manfaat nanas", "Efek nanas"),
                new FruitClassifier.FruitInfo("PEPAYA", "Manfaat pepaya", "Efek pepaya"),
                new FruitClassifier.FruitInfo("JAMBU", "Manfaat jambu", "Efek jambu"),
                new FruitClassifier.FruitInfo("JERUK", "Manfaat jeruk", "Efek jeruk")
        };
    }

    @Test
    public void interpretConfidences_picksHighestAboveThreshold() {
        float[] confidences = new float[]{0.05f, 0.87f, 0.03f, 0.03f, 0.02f};
        FruitClassifier.ClassificationResult result = FruitClassifier.interpretConfidences(
                confidences, sampleCatalog(), FruitClassifier.DEFAULT_CONFIDENCE_THRESHOLD
        );

        assertTrue(result.isRecognized());
        assertNotNull(result.getFruitInfo());
        assertEquals("NANAS", result.getFruitInfo().getName());
        assertEquals(1, result.getClassIndex());
        assertEquals(87, result.getConfidencePercent());
    }

    @Test
    public void interpretConfidences_rejectsBelowThreshold() {
        float[] confidences = new float[]{0.35f, 0.25f, 0.20f, 0.10f, 0.10f};
        FruitClassifier.ClassificationResult result = FruitClassifier.interpretConfidences(
                confidences, sampleCatalog(), 0.60f
        );

        assertFalse(result.isRecognized());
        assertNull(result.getFruitInfo());
        assertEquals(35, result.getConfidencePercent());
    }

    @Test
    public void interpretConfidences_handlesNullEmptyNaNAndOutOfBounds() {
        FruitClassifier.FruitInfo[] catalog = sampleCatalog();

        FruitClassifier.ClassificationResult emptyResult =
                FruitClassifier.interpretConfidences(new float[0], catalog, 0.60f);
        assertFalse(emptyResult.isRecognized());
        assertEquals(-1, emptyResult.getClassIndex());

        FruitClassifier.ClassificationResult nanResult = FruitClassifier.interpretConfidences(
                new float[]{Float.NaN, 0.90f, 0.05f, 0.03f, 0.02f}, catalog, 0.60f
        );
        assertTrue(nanResult.isRecognized());
        assertEquals("NANAS", nanResult.getFruitInfo().getName());

        FruitClassifier.ClassificationResult outOfBoundsResult = FruitClassifier.interpretConfidences(
                new float[]{0.01f, 0.01f, 0.01f, 0.01f, 0.01f, 0.95f}, catalog, 0.60f
        );
        assertFalse(outOfBoundsResult.isRecognized());
        assertNull(outOfBoundsResult.getFruitInfo());
    }

    @Test
    public void pixelsToFloatBuffer_normalizesRgbAndRewinds() {
        int[] pixels = new int[]{
                0xFFFF0000, // pure red
                0xFF00FF00, // pure green
                0xFF0000FF, // pure blue
                0xFF000000  // black
        };

        ByteBuffer buffer = FruitClassifier.pixelsToFloatBuffer(pixels, 2);
        assertEquals(0, buffer.position());
        assertEquals(4 * 2 * 2 * 3, buffer.capacity());

        // Pixel 0: Red
        assertEquals(1.0f, buffer.getFloat(), 1e-6f);
        assertEquals(0.0f, buffer.getFloat(), 1e-6f);
        assertEquals(0.0f, buffer.getFloat(), 1e-6f);

        // Pixel 1: Green
        assertEquals(0.0f, buffer.getFloat(), 1e-6f);
        assertEquals(1.0f, buffer.getFloat(), 1e-6f);
        assertEquals(0.0f, buffer.getFloat(), 1e-6f);

        // Pixel 2: Blue
        assertEquals(0.0f, buffer.getFloat(), 1e-6f);
        assertEquals(0.0f, buffer.getFloat(), 1e-6f);
        assertEquals(1.0f, buffer.getFloat(), 1e-6f);

        // Pixel 3: Black
        assertEquals(0.0f, buffer.getFloat(), 1e-6f);
        assertEquals(0.0f, buffer.getFloat(), 1e-6f);
        assertEquals(0.0f, buffer.getFloat(), 1e-6f);
    }

    @Test(expected = IllegalArgumentException.class)
    public void pixelsToFloatBuffer_rejectsInsufficientPixels() {
        FruitClassifier.pixelsToFloatBuffer(new int[]{0xFFFFFFFF}, 2);
    }
}
