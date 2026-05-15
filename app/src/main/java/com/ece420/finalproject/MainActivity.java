package com.ece420.finalproject;

import android.Manifest;
import android.content.Context;
import android.content.pm.PackageManager;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.graphics.Matrix;
import android.graphics.SurfaceTexture;
import android.hardware.camera2.CameraAccessException;
import android.hardware.camera2.CameraCaptureSession;
import android.hardware.camera2.CameraCharacteristics;
import android.hardware.camera2.CameraDevice;
import android.hardware.camera2.CameraManager;
import android.hardware.camera2.CaptureRequest;
import android.hardware.camera2.CaptureResult;
import android.media.Image;
import android.media.ImageReader;
import android.os.Bundle;
import android.os.Environment;
import android.os.Handler;
import android.os.HandlerThread;
import android.util.Log;
import android.util.Range;
import android.util.Rational;
import android.view.Surface;
import android.view.TextureView;
import android.widget.Button;
import android.widget.ImageView;
import android.widget.SeekBar;
import android.widget.TextView;

import androidx.annotation.NonNull;
import androidx.appcompat.app.AppCompatActivity;
import androidx.core.app.ActivityCompat;
import androidx.core.content.ContextCompat;

import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.util.Arrays;
import java.util.ArrayList;
import java.util.List;

public class MainActivity extends AppCompatActivity {

    private static final String TAG = "MultiExposureApp";
    private static final int CAMERA_PERMISSION_REQUEST = 1001;

    private TextureView textureView;
    private Surface previewSurface;
    private Button captureBtn;
    private Button toggleBtn;
    private TextView statusText;
    private TextView windowLabel;
    private TextView resultLabel;
    private TextView resultPlaceholder;
    private ImageView resultView;
    private SeekBar windowSeekBar;

    private CameraDevice cameraDevice;
    private CameraCaptureSession captureSession;
    private ImageReader imageReader;
    private HandlerThread backgroundThread;
    private Handler backgroundHandler;
    private String cameraId;
    private CameraManager cameraManager;

    private int[] bracketSteps = {-2, 0, 2};
    private int currentBracketIndex = 0;
    private String currentCapturePrefix = "capture";

    private final List<byte[]> bracketedJpegs = new ArrayList<>();
    private float[][][] fusedImage255 = null;  // stored after fusion so slider can re-denoise without re-fusing
    private Bitmap processedBitmap = null;
    private Bitmap originalBitmap = null;
    private boolean showingProcessed = true;
    private volatile boolean denoiseRunning = false; // debounce slider events

    // slider: progress 0..16 → window size 3..35 (odd values)
    private static final int SLIDER_MIN_WINDOW = 3;
    private Bitmap scaleBitmap(Bitmap src, int targetW, int targetH) {
        return Bitmap.createScaledBitmap(src, targetW, targetH, true);
    }
    @Override
    protected void onCreate(Bundle savedInstanceState) {
        if (!org.opencv.android.OpenCVLoader.initDebug()) {
            Log.e(TAG, "OpenCV failed to load");
        } else {
            Log.d(TAG, "OpenCV loaded OK");
        }
        super.onCreate(savedInstanceState);
        setContentView(R.layout.activity_main);

        textureView      = findViewById(R.id.textureView);
        captureBtn       = findViewById(R.id.captureBtn);
        statusText       = findViewById(R.id.statusText);
        windowSeekBar    = findViewById(R.id.windowSeekBar);
        windowLabel      = findViewById(R.id.windowLabel);
        resultView       = findViewById(R.id.resultView);
        toggleBtn        = findViewById(R.id.toggleBtn);
        resultLabel      = findViewById(R.id.resultLabel);
        resultPlaceholder = findViewById(R.id.resultPlaceholder);

        cameraManager = (CameraManager) getSystemService(Context.CAMERA_SERVICE);

        textureView.setSurfaceTextureListener(new TextureView.SurfaceTextureListener() {
            @Override
            public void onSurfaceTextureAvailable(@NonNull SurfaceTexture surface,
                                                  int width, int height) {
                configurePreviewTransform(width, height);
                setStatus("Camera ready — tap Capture");
            }

            @Override
            public void onSurfaceTextureSizeChanged(@NonNull SurfaceTexture surface,
                                                    int width, int height) {
                configurePreviewTransform(width, height);
            }

            @Override
            public boolean onSurfaceTextureDestroyed(@NonNull SurfaceTexture surface) {
                return true;
            }

            @Override
            public void onSurfaceTextureUpdated(@NonNull SurfaceTexture surface) {}
        });

        // Capture button
        captureBtn.setOnClickListener(v -> {
            if (!hasCameraPermission()) {
                requestCameraPermission();
                return;
            }
            if (!textureView.isAvailable()) {
                setStatus("TextureView not ready");
                return;
            }
            if (cameraDevice == null || captureSession == null) {
                openCamera();
            } else {
                startBracketCapture();
            }
        });

        // NLM window slider
        // SeekBar max=16, so actual window = 2*progress + 3 → odd values 3..35
        windowSeekBar.setOnSeekBarChangeListener(new SeekBar.OnSeekBarChangeListener() {
            @Override
            public void onProgressChanged(SeekBar seekBar, int progress, boolean fromUser) {
                int windowSize = progressToWindowSize(progress);
                windowLabel.setText(String.valueOf(windowSize));

                // Re-denoise only if we already have a fused image
                if (fusedImage255 != null && fromUser) {
                    reDenoiseAsync(windowSize);
                }
            }

            @Override public void onStartTrackingTouch(SeekBar seekBar) {}
            @Override public void onStopTrackingTouch(SeekBar seekBar) {
                // Final re-denoise when finger lifts, in case slider events were skipped
                if (fusedImage255 != null) {
                    int windowSize = progressToWindowSize(seekBar.getProgress());
                    reDenoiseAsync(windowSize);
                }
            }
        });

        // Before/After toggle
        toggleBtn.setOnClickListener(v -> {
            if (processedBitmap == null || originalBitmap == null) return;

            showingProcessed = !showingProcessed;
            if (showingProcessed) {
                resultView.setImageBitmap(processedBitmap);
                toggleBtn.setText("BEFORE");
                resultLabel.setText("PROCESSED");
            } else {
                resultView.setImageBitmap(originalBitmap);
                toggleBtn.setText("AFTER");
                resultLabel.setText("ORIGINAL");
            }
        });
    }

    // fix stretched preview — camera buffer is landscape so we scale+center it
    private void configurePreviewTransform(int viewWidth, int viewHeight) {
        if (textureView == null) return;

        // Camera buffer is 1280×720
        int bufferWidth = 1280, bufferHeight = 720;

        float scaleX = (float) viewWidth  / bufferWidth;
        float scaleY = (float) viewHeight / bufferHeight;
        float scale  = Math.min(scaleX, scaleY);  // fit-inside

        float dx = (viewWidth  - bufferWidth  * scale) / 2f;
        float dy = (viewHeight - bufferHeight * scale) / 2f;

        Matrix matrix = new Matrix();
        matrix.setScale(scale, scale);
        matrix.postTranslate(dx, dy);
        textureView.setTransform(matrix);
    }

    @Override
    protected void onResume() {
        super.onResume();
        startBackgroundThread();
        if (hasCameraPermission() && textureView.isAvailable()) {
            openCamera();
        }
        setStatus("Ready");
    }

    @Override
    protected void onPause() {
        closeCamera();
        stopBackgroundThread();
        super.onPause();
    }

    // full pipeline: CLAHE → exposure fusion → NLM denoise
    private void runPipeline(List<byte[]> jpegs) {
        setStatus("Decoding captures…");

        // Decode JPEGs to Bitmaps
        List<Bitmap> bitmaps = new ArrayList<>();
        for (byte[] jpeg : jpegs) {
            Bitmap bmp = BitmapFactory.decodeByteArray(jpeg, 0, jpeg.length);
            if (bmp != null) bitmaps.add(bmp);
        }

        if (bitmaps.isEmpty()) {
            setStatus("Pipeline error: no valid images decoded");
            return;
        }

        int midIdx = bitmaps.size() > 1 ? 1 : 0;
        // scale down to 640x360
        final Bitmap origBmp = scaleBitmap(bitmaps.get(midIdx), 640, 360);
        List<Bitmap> scaledBitmaps = new ArrayList<>();
        for (Bitmap b : bitmaps) {
            scaledBitmaps.add(scaleBitmap(b, 640, 360));
        }
        bitmaps = scaledBitmaps;

        setStatus("Running CLAHE…");
        Bitmap claheBmp = applyClaheOpenCV(origBmp);

        setStatus("Building exposure stack…");
        float[][][] origF  = ExposureFusion.bitmapToFloat(origBmp);
        float[][][] claheF = ExposureFusion.bitmapToFloat(claheBmp);
        float[][][] midF   = origF;

        // use real bracket shots if available, otherwise simulate with gamma adjustment
        float[][][] stackDark, stackBright;
        if (bitmaps.size() >= 3) {
            stackDark   = ExposureFusion.bitmapToFloat(bitmaps.get(0));
            stackBright = ExposureFusion.bitmapToFloat(bitmaps.get(2));
        } else {
            stackDark   = ExposureFusion.adjustGamma(origF, 1.8f);
            stackBright = ExposureFusion.adjustGamma(origF, 0.6f);
        }

        setStatus("Fusing exposures (Laplacian pyramid)…");
        float[][][][] images = { stackDark, midF, stackBright, claheF };
        float[][][] fused = ExposureFusion.fuse(images, 3, 0.8f, 4);

        // scale to [0,255] in-place for NLM
        for (int y = 0; y < fused.length; y++)
            for (int x = 0; x < fused[0].length; x++) {
                fused[y][x][0] *= 255f;
                fused[y][x][1] *= 255f;
                fused[y][x][2] *= 255f;
            }
        fusedImage255 = fused;
        saveBitmapToDisk(NLMDenoiser.floatToBitmap255(fusedImage255),
                currentCapturePrefix + "_contrastEnhanceFused.jpg");

        setStatus("Denoising (NLM)…");
        int windowSize = progressToWindowSize(windowSeekBar.getProgress());
        float[][][] denoised = NLMDenoiser.denoise(
                fusedImage255,
                4,           // patchSize
                windowSize,  // searchWindow: user-controlled
                10f,         // sigma
                7f           // h
        );

        final Bitmap result = NLMDenoiser.floatToBitmap255(denoised);
        processedBitmap = result;
        originalBitmap  = origBmp;
        saveBitmapToDisk(result, currentCapturePrefix + "_processed.jpg");
        showingProcessed = true;

        runOnUiThread(() -> {
            resultPlaceholder.setVisibility(android.view.View.GONE);
            resultView.setImageBitmap(result);
            toggleBtn.setVisibility(android.view.View.VISIBLE);
            resultLabel.setVisibility(android.view.View.VISIBLE);
            toggleBtn.setText("BEFORE");
            resultLabel.setText("PROCESSED");
            setStatus("Done! Drag slider to adjust NLM window.");
        });
    }

    /**
     * Re-run ONLY the NLM denoiser with a new window size.
     * Skips the expensive CLAHE + fusion steps entirely.
     * Debounced: if a job is already running, the latest slider value
     * will be picked up on the next onStopTrackingTouch.
     */
    private void reDenoiseAsync(int windowSize) {
        if (fusedImage255 == null) return;
        if (denoiseRunning) return;  // debounce: avoid stacking jobs

        denoiseRunning = true;
        setStatus("Re-denoising with window=" + windowSize + "…");

        backgroundHandler.post(() -> {
            try {
                float[][][] denoised = NLMDenoiser.denoise(
                        fusedImage255,
                        4,
                        windowSize,
                        10f,
                        7f
                );
                final Bitmap result = NLMDenoiser.floatToBitmap255(denoised);
                processedBitmap = result;

                runOnUiThread(() -> {
                    if (showingProcessed) {
                        resultView.setImageBitmap(result);
                    }
                    setStatus("NLM window=" + windowSize + " — drag to compare");
                });
            } finally {
                denoiseRunning = false;
            }
        });
    }

    // CLAHE via OpenCV: converts to YCrCb, equalizes Y channel (luminance) only, converts back
    private Bitmap applyClaheOpenCV(Bitmap bmp) {
        org.opencv.core.Mat src = new org.opencv.core.Mat();
        org.opencv.android.Utils.bitmapToMat(bmp, src);

        org.opencv.core.Mat ycrcb = new org.opencv.core.Mat();
        org.opencv.imgproc.Imgproc.cvtColor(src, ycrcb,
                org.opencv.imgproc.Imgproc.COLOR_BGR2YCrCb);

        java.util.List<org.opencv.core.Mat> channels = new java.util.ArrayList<>();
        org.opencv.core.Core.split(ycrcb, channels);

        org.opencv.imgproc.CLAHE clahe = org.opencv.imgproc.Imgproc.createCLAHE(
                3.0, new org.opencv.core.Size(8, 8));
        clahe.apply(channels.get(0), channels.get(0));

        org.opencv.core.Core.merge(channels, ycrcb);
        org.opencv.imgproc.Imgproc.cvtColor(ycrcb, src,
                org.opencv.imgproc.Imgproc.COLOR_YCrCb2BGR);

        Bitmap result = Bitmap.createBitmap(bmp.getWidth(), bmp.getHeight(),
                Bitmap.Config.ARGB_8888);
        org.opencv.android.Utils.matToBitmap(src, result);
        return result;
    }

    private int progressToWindowSize(int progress) {
        return SLIDER_MIN_WINDOW + progress * 2;  // 3, 5, 7, ..., 35
    }

    private float[][][] scaleToRange255(float[][][] img) {
        int H = img.length, W = img[0].length;
        float[][][] out = new float[H][W][3];
        for (int y = 0; y < H; y++)
            for (int x = 0; x < W; x++) {
                out[y][x][0] = img[y][x][0] * 255f;
                out[y][x][1] = img[y][x][1] * 255f;
                out[y][x][2] = img[y][x][2] * 255f;
            }
        return out;
    }

    private void startBracketCapture() {
        currentBracketIndex = 0;
        bracketedJpegs.clear();
        currentCapturePrefix = "capture_" + System.currentTimeMillis();
        fusedImage255 = null;

        runOnUiThread(() -> {
            toggleBtn.setVisibility(android.view.View.GONE);
            resultLabel.setVisibility(android.view.View.GONE);
            resultPlaceholder.setVisibility(android.view.View.VISIBLE);
            resultView.setImageBitmap(null);
        });

        setStatus("Starting bracket capture…");
        captureNextBracketImage();
    }

    private void captureNextBracketImage() {
        if (currentBracketIndex >= bracketSteps.length) {
            setStatus("All shots captured — starting pipeline…");
            List<byte[]> snapshot = new ArrayList<>(bracketedJpegs);
            backgroundHandler.post(() -> runPipeline(snapshot));
            return;
        }

        int compensation = bracketSteps[currentBracketIndex];

        try {
            // let AE settle before taking the shot
            CaptureRequest.Builder previewBuilder =
                    cameraDevice.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW);
            previewBuilder.addTarget(previewSurface);
            previewBuilder.set(CaptureRequest.CONTROL_AE_MODE,
                    CaptureRequest.CONTROL_AE_MODE_ON);
            previewBuilder.set(CaptureRequest.CONTROL_AE_EXPOSURE_COMPENSATION,
                    compensation);
            captureSession.setRepeatingRequest(previewBuilder.build(), null, backgroundHandler);
            setStatus("Metering for EV" + (compensation >= 0 ? "+" : "") + compensation);

            backgroundHandler.postDelayed(() -> takeStillWithCompensation(compensation), 700);

        } catch (Exception e) {
            e.printStackTrace();
            setStatus("Preview meter error: " + e.getClass().getSimpleName());
        }
    }

    private void takeStillWithCompensation(int compensation) {
        try {
            CaptureRequest.Builder builder =
                    cameraDevice.createCaptureRequest(CameraDevice.TEMPLATE_STILL_CAPTURE);
            builder.addTarget(imageReader.getSurface());
            builder.set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_ON);
            builder.set(CaptureRequest.CONTROL_AE_EXPOSURE_COMPENSATION, compensation);

            setStatus("Capturing " + (currentBracketIndex + 1) + "/" + bracketSteps.length
                    + " (EV" + (compensation >= 0 ? "+" : "") + compensation + ")");

            captureSession.capture(builder.build(),
                    new CameraCaptureSession.CaptureCallback() {
                        @Override
                        public void onCaptureCompleted(@NonNull CameraCaptureSession session,
                                                       @NonNull CaptureRequest request,
                                                       @NonNull android.hardware.camera2.TotalCaptureResult result) {
                            Long exposureTime = result.get(CaptureResult.SENSOR_EXPOSURE_TIME);
                            Integer iso = result.get(CaptureResult.SENSOR_SENSITIVITY);
                            Log.d(TAG, "Shot done — exposure=" + exposureTime + " iso=" + iso);

                            currentBracketIndex++;
                            backgroundHandler.postDelayed(
                                    MainActivity.this::captureNextBracketImage, 500);
                        }
                    },
                    backgroundHandler);

        } catch (Exception e) {
            e.printStackTrace();
            setStatus("Capture failed: " + e.getClass().getSimpleName());
        }
    }

    private void setupImageReader() {
        if (imageReader != null) imageReader.close();

        imageReader = ImageReader.newInstance(1280, 720,
                android.graphics.ImageFormat.JPEG, 3);

        imageReader.setOnImageAvailableListener(reader -> {
            Image image = null;
            try {
                image = reader.acquireNextImage();
                if (image == null) return;

                ByteBuffer buffer = image.getPlanes()[0].getBuffer();
                byte[] bytes = new byte[buffer.remaining()];
                buffer.get(bytes);
                bracketedJpegs.add(bytes);

                saveToDisk(bytes, currentCapturePrefix + "_" + currentBracketIndex + ".jpg");

            } catch (Exception e) {
                e.printStackTrace();
                setStatus("Image read error: " + e.getClass().getSimpleName());
            } finally {
                if (image != null) image.close();
            }
        }, backgroundHandler);
    }

    /** Save a Bitmap to Pictures/FinalProjectCaptures: best-effort, non-fatal */
    private void saveBitmapToDisk(Bitmap bmp, String filename) {
        try {
            File dir = new File(
                    Environment.getExternalStoragePublicDirectory(
                            Environment.DIRECTORY_PICTURES),
                    "FinalProjectCaptures");
            if (!dir.exists()) dir.mkdirs();
            File file = new File(dir, filename);
            try (FileOutputStream fos = new FileOutputStream(file)) {
                bmp.compress(Bitmap.CompressFormat.JPEG, 95, fos);
            }
            Log.d(TAG, "Saved processed: " + file.getAbsolutePath());
        } catch (IOException e) {
            Log.w(TAG, "Could not save processed image: " + e.getMessage());
        }
    }

    /** Save raw JPEG bytes to Pictures/FinalProjectCaptures: best-effort, non-fatal */
    private void saveToDisk(byte[] bytes, String filename) {
        try {
            File dir = new File(
                    Environment.getExternalStoragePublicDirectory(
                            Environment.DIRECTORY_PICTURES),
                    "FinalProjectCaptures");
            if (!dir.exists()) dir.mkdirs();
            File file = new File(dir, filename);
            try (FileOutputStream fos = new FileOutputStream(file)) {
                fos.write(bytes);
            }
            Log.d(TAG, "Saved: " + file.getAbsolutePath());
        } catch (IOException e) {
            Log.w(TAG, "Could not save to disk: " + e.getMessage());
        }
    }

    private void openCamera() {
        try {
            cameraId = chooseBackCamera();
            if (cameraId == null) {
                setStatus("No back camera found");
                return;
            }

            CameraCharacteristics characteristics =
                    cameraManager.getCameraCharacteristics(cameraId);
            setupBracketSteps(characteristics);
            setupImageReader();

            if (ActivityCompat.checkSelfPermission(this, Manifest.permission.CAMERA)
                    != PackageManager.PERMISSION_GRANTED) {
                setStatus("Camera permission missing");
                return;
            }

            setStatus("Opening camera…");
            cameraManager.openCamera(cameraId, stateCallback, backgroundHandler);

        } catch (CameraAccessException e) {
            e.printStackTrace();
            setStatus("Failed to open camera: " + e.getMessage());
        }
    }

    private String chooseBackCamera() throws CameraAccessException {
        for (String id : cameraManager.getCameraIdList()) {
            CameraCharacteristics c = cameraManager.getCameraCharacteristics(id);
            Integer facing = c.get(CameraCharacteristics.LENS_FACING);
            if (facing != null && facing == CameraCharacteristics.LENS_FACING_BACK) return id;
        }
        return null;
    }

    private void setupBracketSteps(CameraCharacteristics characteristics) {
        Range<Integer> range = characteristics.get(
                CameraCharacteristics.CONTROL_AE_COMPENSATION_RANGE);
        Rational step = characteristics.get(
                CameraCharacteristics.CONTROL_AE_COMPENSATION_STEP);

        if (range == null || step == null) {
            bracketSteps = new int[]{0};
            setStatus("AE compensation unsupported; single capture mode");
            return;
        }

        float stepSize = step.floatValue();
        int minus2 = clamp(Math.round(-2.0f / stepSize), range.getLower(), range.getUpper());
        int plus2  = clamp(Math.round( 2.0f / stepSize), range.getLower(), range.getUpper());
        bracketSteps = new int[]{minus2, 0, plus2};
        Log.d(TAG, "Bracket steps: " + minus2 + ", 0, " + plus2);
    }

    private final CameraDevice.StateCallback stateCallback = new CameraDevice.StateCallback() {
        @Override
        public void onOpened(@NonNull CameraDevice camera) {
            cameraDevice = camera;
            setStatus("Camera opened — tap Capture");
            createCaptureSession();
        }

        @Override
        public void onDisconnected(@NonNull CameraDevice camera) {
            camera.close();
            cameraDevice = null;
            setStatus("Camera disconnected");
        }

        @Override
        public void onError(@NonNull CameraDevice camera, int error) {
            camera.close();
            cameraDevice = null;
            setStatus("Camera error: " + error);
        }
    };

    private void createCaptureSession() {
        try {
            SurfaceTexture surfaceTexture = textureView.getSurfaceTexture();
            if (surfaceTexture == null) {
                setStatus("TextureView not ready");
                return;
            }

            surfaceTexture.setDefaultBufferSize(1280, 720);
            previewSurface = new Surface(surfaceTexture);

            cameraDevice.createCaptureSession(
                    Arrays.asList(previewSurface, imageReader.getSurface()),
                    new CameraCaptureSession.StateCallback() {
                        @Override
                        public void onConfigured(@NonNull CameraCaptureSession session) {
                            captureSession = session;
                            try {
                                CaptureRequest.Builder previewBuilder =
                                        cameraDevice.createCaptureRequest(
                                                CameraDevice.TEMPLATE_PREVIEW);
                                previewBuilder.addTarget(previewSurface);
                                previewBuilder.set(CaptureRequest.CONTROL_AE_MODE,
                                        CaptureRequest.CONTROL_AE_MODE_ON);
                                captureSession.setRepeatingRequest(
                                        previewBuilder.build(), null, backgroundHandler);
                                setStatus("Preview running — tap Capture");
                            } catch (Exception e) {
                                e.printStackTrace();
                                setStatus("Preview failed: " + e.getClass().getSimpleName());
                            }
                        }

                        @Override
                        public void onConfigureFailed(@NonNull CameraCaptureSession session) {
                            setStatus("Session config failed");
                        }
                    },
                    backgroundHandler
            );
        } catch (Exception e) {
            e.printStackTrace();
            setStatus("Session exception: " + e.getClass().getSimpleName());
        }
    }

    private void closeCamera() {
        if (captureSession != null) { captureSession.close(); captureSession = null; }
        if (cameraDevice   != null) { cameraDevice.close();   cameraDevice   = null; }
        if (imageReader    != null) { imageReader.close();     imageReader    = null; }
    }

    private boolean hasCameraPermission() {
        return ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA)
                == PackageManager.PERMISSION_GRANTED;
    }

    private void requestCameraPermission() {
        ActivityCompat.requestPermissions(this,
                new String[]{Manifest.permission.CAMERA}, CAMERA_PERMISSION_REQUEST);
    }

    @Override
    public void onRequestPermissionsResult(int requestCode,
                                           @NonNull String[] permissions,
                                           @NonNull int[] grantResults) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults);
        if (requestCode == CAMERA_PERMISSION_REQUEST
                && grantResults.length > 0
                && grantResults[0] == PackageManager.PERMISSION_GRANTED) {
            openCamera();
        } else {
            setStatus("Camera permission denied");
        }
    }

    private void startBackgroundThread() {
        backgroundThread = new HandlerThread("CameraBackground");
        backgroundThread.start();
        backgroundHandler = new Handler(backgroundThread.getLooper());
    }

    private void stopBackgroundThread() {
        if (backgroundThread != null) {
            backgroundThread.quitSafely();
            try { backgroundThread.join(); } catch (InterruptedException ignored) {}
            backgroundThread = null;
            backgroundHandler = null;
        }
    }

    private void setStatus(String msg) {
        runOnUiThread(() -> statusText.setText(msg));
        Log.d(TAG, msg);
    }

    private int clamp(int val, int min, int max) {
        return Math.max(min, Math.min(max, val));
    }
}