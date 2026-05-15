package com.ece420.finalproject;

import android.graphics.Bitmap;

// acc unnused; pipeline logic moved into MainActivity.runPipeline()
public class ImagePipeline {

    private static final float GAMMA_DARK   = 1.8f;   // darkens image
    private static final float GAMMA_BRIGHT = 0.6f;   // brightens image
    private static final int   FUSION_LEVELS       = 5;
    private static final float CLAHE_BLEND_SCALE   = 0.8f;
    private static final int   CLAHE_INDEX         = 3;   // index in images[] array

    private static final int   DENOISE_PATCH_SIZE    = 4;
    private static final int   DENOISE_SEARCH_WINDOW = 11;
    private static final float DENOISE_SIGMA         = 10f;
    private static final float DENOISE_H             = 7f;

    public static Bitmap process(Bitmap original) {

        Bitmap clahe = applyClaheOpenCV(original);

        float[][][] imgF    = ExposureFusion.bitmapToFloat(original);
        float[][][] claheF  = ExposureFusion.bitmapToFloat(clahe);

        float[][][] darkF   = ExposureFusion.adjustGamma(imgF, GAMMA_DARK);
        float[][][] midF    = imgF;                                     // gamma=1
        float[][][] brightF = ExposureFusion.adjustGamma(imgF, GAMMA_BRIGHT);

        float[][][][] images = { darkF, midF, brightF, claheF };

        float[][][] fused = ExposureFusion.fuse(
                images,
                CLAHE_INDEX,
                CLAHE_BLEND_SCALE,
                FUSION_LEVELS
        );

        float[][][] fused255 = scaleToRange255(fused); // NLM expects [0,255]
        float[][][] denoised = NLMDenoiser.denoise(
                fused255,
                DENOISE_PATCH_SIZE,
                DENOISE_SEARCH_WINDOW,
                DENOISE_SIGMA,
                DENOISE_H
        );

        return NLMDenoiser.floatToBitmap255(denoised);
    }

    private static Bitmap applyClaheOpenCV(Bitmap bmp) {
        org.opencv.core.Mat src = new org.opencv.core.Mat();
        org.opencv.android.Utils.bitmapToMat(bmp, src);

        org.opencv.core.Mat ycrcb = new org.opencv.core.Mat();
        org.opencv.imgproc.Imgproc.cvtColor(src, ycrcb,
                org.opencv.imgproc.Imgproc.COLOR_BGR2YCrCb);

        java.util.List<org.opencv.core.Mat> channels = new java.util.ArrayList<>();
        org.opencv.core.Core.split(ycrcb, channels);

        org.opencv.imgproc.CLAHE clahe = org.opencv.imgproc.Imgproc.createCLAHE(
                3.0,
                new org.opencv.core.Size(8, 8)
        );
        clahe.apply(channels.get(0), channels.get(0));

        org.opencv.core.Core.merge(channels, ycrcb);
        org.opencv.imgproc.Imgproc.cvtColor(ycrcb, src,
                org.opencv.imgproc.Imgproc.COLOR_YCrCb2BGR);

        Bitmap result = Bitmap.createBitmap(bmp.getWidth(), bmp.getHeight(),
                Bitmap.Config.ARGB_8888);
        org.opencv.android.Utils.matToBitmap(src, result);
        return result;
    }

    private static float[][][] scaleToRange255(float[][][] img) {
        int H = img.length, W = img[0].length;
        float[][][] out = new float[H][W][3];
        for (int y = 0; y < H; y++) {
            for (int x = 0; x < W; x++) {
                out[y][x][0] = img[y][x][0] * 255f;
                out[y][x][1] = img[y][x][1] * 255f;
                out[y][x][2] = img[y][x][2] * 255f;
            }
        }
        return out;
    }
}
