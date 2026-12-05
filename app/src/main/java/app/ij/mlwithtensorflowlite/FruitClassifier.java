package app.ij.mlwithtensorflowlite;

import androidx.annotation.Nullable;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;

/**
 * Pure-Java helper for preprocessing RGB pixel buffers and interpreting TFLite fruit confidences.
 */
public final class FruitClassifier {

    public static final int IMAGE_SIZE = 224;
    public static final float DEFAULT_CONFIDENCE_THRESHOLD = 0.60f;
    private static final float RGB_NORMALIZATION_SCALE = 1.0f / 255.0f;
    private static final int CHANNELS = 3;
    private static final int BYTES_PER_FLOAT = 4;

    private FruitClassifier() {
    }

    /**
     * Metadata describing a supported fruit class and its health information.
     */
    public static final class FruitInfo {
        private final String name;
        private final String benefits;
        private final String sideEffects;

        public FruitInfo(String name, String benefits, String sideEffects) {
            this.name = name;
            this.benefits = benefits;
            this.sideEffects = sideEffects;
        }

        public String getName() {
            return name;
        }

        public String getBenefits() {
            return benefits;
        }

        public String getSideEffects() {
            return sideEffects;
        }
    }

    /**
     * Normalized prediction outcome after applying class bounds and confidence threshold checks.
     */
    public static final class ClassificationResult {
        private final boolean recognized;
        @Nullable
        private final FruitInfo fruitInfo;
        private final float confidence;
        private final int classIndex;

        public ClassificationResult(
                boolean recognized,
                @Nullable FruitInfo fruitInfo,
                float confidence,
                int classIndex
        ) {
            this.recognized = recognized;
            this.fruitInfo = fruitInfo;
            this.confidence = confidence;
            this.classIndex = classIndex;
        }

        public boolean isRecognized() {
            return recognized;
        }

        @Nullable
        public FruitInfo getFruitInfo() {
            return fruitInfo;
        }

        public float getConfidence() {
            return confidence;
        }

        public int getConfidencePercent() {
            return Math.round(confidence * 100.0f);
        }

        public int getClassIndex() {
            return classIndex;
        }
    }

    /**
     * Converts packed ARGB pixel values into a rewound FLOAT32 RGB buffer normalized to [0, 1].
     */
    public static ByteBuffer pixelsToFloatBuffer(int[] intValues, int imageSize) {
        if (imageSize <= 0) {
            throw new IllegalArgumentException("imageSize must be positive");
        }
        int expectedPixels = imageSize * imageSize;
        if (intValues == null || intValues.length < expectedPixels) {
            throw new IllegalArgumentException("intValues length must be at least " + expectedPixels);
        }

        ByteBuffer byteBuffer = ByteBuffer.allocateDirect(BYTES_PER_FLOAT * expectedPixels * CHANNELS);
        byteBuffer.order(ByteOrder.nativeOrder());

        for (int i = 0; i < expectedPixels; i++) {
            int val = intValues[i];
            byteBuffer.putFloat(((val >> 16) & 0xFF) * RGB_NORMALIZATION_SCALE);
            byteBuffer.putFloat(((val >> 8) & 0xFF) * RGB_NORMALIZATION_SCALE);
            byteBuffer.putFloat((val & 0xFF) * RGB_NORMALIZATION_SCALE);
        }
        byteBuffer.rewind();
        return byteBuffer;
    }

    /**
     * Selects the highest-confidence class and marks low-confidence or out-of-range outputs as unrecognized.
     */
    public static ClassificationResult interpretConfidences(
            @Nullable float[] confidences,
            @Nullable FruitInfo[] catalog,
            float threshold
    ) {
        if (confidences == null || confidences.length == 0 || catalog == null || catalog.length == 0) {
            return new ClassificationResult(false, null, 0.0f, -1);
        }

        int maxPos = -1;
        float maxConfidence = -1.0f;
        for (int i = 0; i < confidences.length; i++) {
            float score = confidences[i];
            if (!Float.isNaN(score) && score > maxConfidence) {
                maxConfidence = score;
                maxPos = i;
            }
        }

        if (maxPos < 0) {
            return new ClassificationResult(false, null, 0.0f, -1);
        }

        float clampedConfidence = Math.min(1.0f, Math.max(0.0f, maxConfidence));
        boolean validClass = maxPos < catalog.length && catalog[maxPos] != null;
        if (validClass && clampedConfidence >= threshold) {
            return new ClassificationResult(true, catalog[maxPos], clampedConfidence, maxPos);
        }
        return new ClassificationResult(false, null, clampedConfidence, maxPos);
    }
}
