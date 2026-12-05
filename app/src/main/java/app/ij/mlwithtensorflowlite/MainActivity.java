package app.ij.mlwithtensorflowlite;

import android.Manifest;
import android.content.ActivityNotFoundException;
import android.content.pm.PackageManager;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.graphics.Matrix;
import android.media.ExifInterface;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.util.Log;
import android.view.View;
import android.widget.Button;
import android.widget.ImageView;
import android.widget.TextView;
import android.widget.Toast;

import androidx.activity.result.ActivityResultLauncher;
import androidx.activity.result.contract.ActivityResultContracts;
import androidx.annotation.NonNull;
import androidx.annotation.Nullable;
import androidx.annotation.StringRes;
import androidx.appcompat.app.AppCompatActivity;
import androidx.core.content.ContextCompat;
import androidx.core.content.FileProvider;

import org.tensorflow.lite.DataType;
import org.tensorflow.lite.support.tensorbuffer.TensorBuffer;

import java.io.File;
import java.io.IOException;
import java.io.InputStream;
import java.nio.ByteBuffer;

import app.ij.mlwithtensorflowlite.ml.Model;

public class MainActivity extends AppCompatActivity {

    private static final String TAG = "MainActivity";
    private static final String STATE_PHOTO_URI = "state_photo_uri";
    private static final String STATE_PHOTO_PATH = "state_photo_path";
    private static final String CAPTURE_DIR_NAME = "images";
    private static final int MAX_DECODE_SIZE = 512;

    private TextView resultView;
    private TextView confidenceView;
    private TextView benefitsView;
    private TextView sideEffectsView;
    private ImageView imageView;

    private FruitClassifier.FruitInfo[] fruitCatalog;
    @Nullable
    private Uri pendingPhotoUri;
    @Nullable
    private String pendingPhotoPath;

    private final ActivityResultLauncher<String> cameraPermissionLauncher =
            registerForActivityResult(new ActivityResultContracts.RequestPermission(), isGranted -> {
                if (Boolean.TRUE.equals(isGranted)) {
                    openCamera();
                } else {
                    showToast(R.string.error_camera_permission_denied);
                }
            });

    private final ActivityResultLauncher<Uri> takePictureLauncher =
            registerForActivityResult(new ActivityResultContracts.TakePicture(), success -> {
                if (Boolean.TRUE.equals(success) && pendingPhotoUri != null) {
                    handleSelectedImage(pendingPhotoUri, pendingPhotoPath);
                }
            });

    private final ActivityResultLauncher<String> galleryPickerLauncher =
            registerForActivityResult(new ActivityResultContracts.GetContent(), uri -> {
                if (uri != null) {
                    handleSelectedImage(uri, null);
                }
            });

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setContentView(R.layout.activity_main);

        if (savedInstanceState != null) {
            String savedUri = savedInstanceState.getString(STATE_PHOTO_URI);
            pendingPhotoUri = savedUri != null ? Uri.parse(savedUri) : null;
            pendingPhotoPath = savedInstanceState.getString(STATE_PHOTO_PATH);
        }

        resultView = findViewById(R.id.result);
        confidenceView = findViewById(R.id.confidence);
        benefitsView = findViewById(R.id.benefits);
        sideEffectsView = findViewById(R.id.sideEffects);
        imageView = findViewById(R.id.imageView);
        Button btnCamera = findViewById(R.id.btnCamera);
        Button btnGallery = findViewById(R.id.btnGallery);

        fruitCatalog = buildFruitCatalog();

        btnCamera.setOnClickListener(view -> openCameraWithPermissionCheck());
        btnGallery.setOnClickListener(view -> galleryPickerLauncher.launch("image/*"));
    }

    @Override
    protected void onSaveInstanceState(@NonNull Bundle outState) {
        super.onSaveInstanceState(outState);
        if (pendingPhotoUri != null) {
            outState.putString(STATE_PHOTO_URI, pendingPhotoUri.toString());
        }
        if (pendingPhotoPath != null) {
            outState.putString(STATE_PHOTO_PATH, pendingPhotoPath);
        }
    }

    private FruitClassifier.FruitInfo[] buildFruitCatalog() {
        // Order must match the output indices of app/src/main/ml/model.tflite.
        return new FruitClassifier.FruitInfo[]{
                new FruitClassifier.FruitInfo(
                        getString(R.string.fruit_apel_name),
                        getString(R.string.fruit_apel_benefits),
                        getString(R.string.fruit_apel_side_effects)
                ),
                new FruitClassifier.FruitInfo(
                        getString(R.string.fruit_nanas_name),
                        getString(R.string.fruit_nanas_benefits),
                        getString(R.string.fruit_nanas_side_effects)
                ),
                new FruitClassifier.FruitInfo(
                        getString(R.string.fruit_pepaya_name),
                        getString(R.string.fruit_pepaya_benefits),
                        getString(R.string.fruit_pepaya_side_effects)
                ),
                new FruitClassifier.FruitInfo(
                        getString(R.string.fruit_jambu_name),
                        getString(R.string.fruit_jambu_benefits),
                        getString(R.string.fruit_jambu_side_effects)
                ),
                new FruitClassifier.FruitInfo(
                        getString(R.string.fruit_jeruk_name),
                        getString(R.string.fruit_jeruk_benefits),
                        getString(R.string.fruit_jeruk_side_effects)
                )
        };
    }

    private void openCameraWithPermissionCheck() {
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA)
                == PackageManager.PERMISSION_GRANTED) {
            openCamera();
        } else {
            cameraPermissionLauncher.launch(Manifest.permission.CAMERA);
        }
    }

    private void openCamera() {
        try {
            File photoFile = createTempImageFile();
            pendingPhotoPath = photoFile.getAbsolutePath();
            pendingPhotoUri = FileProvider.getUriForFile(
                    this,
                    getPackageName() + ".fileprovider",
                    photoFile
            );
            takePictureLauncher.launch(pendingPhotoUri);
        } catch (IOException | ActivityNotFoundException e) {
            Log.e(TAG, "Unable to launch camera", e);
            showToast(R.string.error_camera_unavailable);
        }
    }

    private File createTempImageFile() throws IOException {
        File imagesDir = new File(getCacheDir(), CAPTURE_DIR_NAME);
        if (!imagesDir.exists() && !imagesDir.mkdirs()) {
            throw new IOException("Failed to create cache directory: " + imagesDir);
        }
        File[] staleFiles = imagesDir.listFiles();
        if (staleFiles != null) {
            for (File file : staleFiles) {
                if (!file.delete()) {
                    Log.w(TAG, "Could not delete stale capture file: " + file.getName());
                }
            }
        }
        return File.createTempFile("capture_", ".jpg", imagesDir);
    }

    private void handleSelectedImage(@NonNull Uri imageUri, @Nullable String filePath) {
        try {
            Bitmap decoded = decodeSampledBitmap(imageUri);
            if (decoded == null) {
                showToast(R.string.error_load_image);
                return;
            }
            Bitmap oriented = applyExifOrientation(decoded, imageUri, filePath);
            Bitmap square = centerCropSquare(oriented);
            imageView.setImageBitmap(square);

            Bitmap modelInput = Bitmap.createScaledBitmap(
                    square,
                    FruitClassifier.IMAGE_SIZE,
                    FruitClassifier.IMAGE_SIZE,
                    true
            );
            if (modelInput.getConfig() != Bitmap.Config.ARGB_8888) {
                modelInput = modelInput.copy(Bitmap.Config.ARGB_8888, false);
            }
            classifyImage(modelInput);
        } catch (IOException | SecurityException e) {
            Log.e(TAG, "Failed to load selected image", e);
            showToast(R.string.error_load_image);
        }
    }

    @Nullable
    private Bitmap decodeSampledBitmap(@NonNull Uri uri) throws IOException {
        BitmapFactory.Options boundsOptions = new BitmapFactory.Options();
        boundsOptions.inJustDecodeBounds = true;
        try (InputStream boundsStream = getContentResolver().openInputStream(uri)) {
            if (boundsStream == null) {
                return null;
            }
            BitmapFactory.decodeStream(boundsStream, null, boundsOptions);
        }

        if (boundsOptions.outWidth <= 0 || boundsOptions.outHeight <= 0) {
            return null;
        }

        BitmapFactory.Options decodeOptions = new BitmapFactory.Options();
        decodeOptions.inSampleSize = calculateInSampleSize(boundsOptions, MAX_DECODE_SIZE, MAX_DECODE_SIZE);
        decodeOptions.inPreferredConfig = Bitmap.Config.ARGB_8888;
        try (InputStream decodeStream = getContentResolver().openInputStream(uri)) {
            if (decodeStream == null) {
                return null;
            }
            return BitmapFactory.decodeStream(decodeStream, null, decodeOptions);
        }
    }

    private static int calculateInSampleSize(
            BitmapFactory.Options options,
            int reqWidth,
            int reqHeight
    ) {
        int height = options.outHeight;
        int width = options.outWidth;
        int inSampleSize = 1;

        if (height > reqHeight || width > reqWidth) {
            int halfHeight = height / 2;
            int halfWidth = width / 2;
            while ((halfHeight / inSampleSize) >= reqHeight
                    && (halfWidth / inSampleSize) >= reqWidth) {
                inSampleSize *= 2;
            }
        }
        return inSampleSize;
    }

    private Bitmap applyExifOrientation(
            @NonNull Bitmap bitmap,
            @NonNull Uri imageUri,
            @Nullable String filePath
    ) {
        int orientation = readExifOrientation(imageUri, filePath);
        Matrix matrix = new Matrix();
        switch (orientation) {
            case ExifInterface.ORIENTATION_FLIP_HORIZONTAL:
                matrix.setScale(-1f, 1f);
                break;
            case ExifInterface.ORIENTATION_ROTATE_180:
                matrix.setRotate(180f);
                break;
            case ExifInterface.ORIENTATION_FLIP_VERTICAL:
                matrix.setScale(1f, -1f);
                break;
            case ExifInterface.ORIENTATION_TRANSPOSE:
                matrix.setRotate(90f);
                matrix.postScale(-1f, 1f);
                break;
            case ExifInterface.ORIENTATION_ROTATE_90:
                matrix.setRotate(90f);
                break;
            case ExifInterface.ORIENTATION_TRANSVERSE:
                matrix.setRotate(-90f);
                matrix.postScale(-1f, 1f);
                break;
            case ExifInterface.ORIENTATION_ROTATE_270:
                matrix.setRotate(270f);
                break;
            default:
                return bitmap;
        }
        return Bitmap.createBitmap(
                bitmap, 0, 0, bitmap.getWidth(), bitmap.getHeight(), matrix, true
        );
    }

    private int readExifOrientation(@NonNull Uri imageUri, @Nullable String filePath) {
        try {
            if (filePath != null) {
                ExifInterface exif = new ExifInterface(filePath);
                return exif.getAttributeInt(
                        ExifInterface.TAG_ORIENTATION,
                        ExifInterface.ORIENTATION_NORMAL
                );
            }
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.N) {
                try (InputStream stream = getContentResolver().openInputStream(imageUri)) {
                    if (stream != null) {
                        ExifInterface exif = new ExifInterface(stream);
                        return exif.getAttributeInt(
                                ExifInterface.TAG_ORIENTATION,
                                ExifInterface.ORIENTATION_NORMAL
                        );
                    }
                }
            }
        } catch (IOException e) {
            Log.w(TAG, "Unable to read EXIF orientation", e);
        }
        return ExifInterface.ORIENTATION_NORMAL;
    }

    private static Bitmap centerCropSquare(@NonNull Bitmap source) {
        int width = source.getWidth();
        int height = source.getHeight();
        if (width == height) {
            return source;
        }
        int dimension = Math.min(width, height);
        int xOffset = (width - dimension) / 2;
        int yOffset = (height - dimension) / 2;
        return Bitmap.createBitmap(source, xOffset, yOffset, dimension, dimension);
    }

    public void classifyImage(@NonNull Bitmap image) {
        Model model = null;
        try {
            model = Model.newInstance(getApplicationContext());

            TensorBuffer inputFeature0 = TensorBuffer.createFixedSize(
                    new int[]{1, FruitClassifier.IMAGE_SIZE, FruitClassifier.IMAGE_SIZE, 3},
                    DataType.FLOAT32
            );
            int[] intValues = new int[FruitClassifier.IMAGE_SIZE * FruitClassifier.IMAGE_SIZE];
            image.getPixels(
                    intValues, 0, image.getWidth(), 0, 0, image.getWidth(), image.getHeight()
            );

            ByteBuffer byteBuffer = FruitClassifier.pixelsToFloatBuffer(
                    intValues,
                    FruitClassifier.IMAGE_SIZE
            );
            inputFeature0.loadBuffer(byteBuffer);

            Model.Outputs outputs = model.process(inputFeature0);
            TensorBuffer outputFeature0 = outputs.getOutputFeature0AsTensorBuffer();

            FruitClassifier.ClassificationResult classification =
                    FruitClassifier.interpretConfidences(
                            outputFeature0.getFloatArray(),
                            fruitCatalog,
                            FruitClassifier.DEFAULT_CONFIDENCE_THRESHOLD
                    );
            renderResult(classification);
        } catch (IOException e) {
            Log.e(TAG, "Failed to classify image", e);
            showToast(R.string.error_classify_image);
        } finally {
            if (model != null) {
                model.close();
            }
        }
    }

    private void renderResult(@NonNull FruitClassifier.ClassificationResult classification) {
        confidenceView.setVisibility(View.VISIBLE);
        confidenceView.setText(
                getString(R.string.confidence_format, classification.getConfidencePercent())
        );

        if (classification.isRecognized() && classification.getFruitInfo() != null) {
            FruitClassifier.FruitInfo info = classification.getFruitInfo();
            resultView.setText(info.getName());
            benefitsView.setText(info.getBenefits());
            sideEffectsView.setText(info.getSideEffects());
        } else {
            resultView.setText(R.string.unrecognized_fruit);
            benefitsView.setText(
                    getString(R.string.unrecognized_description, classification.getConfidencePercent())
            );
            sideEffectsView.setText("-");
        }
    }

    private void showToast(@StringRes int messageResId) {
        Toast.makeText(this, messageResId, Toast.LENGTH_SHORT).show();
    }
}
