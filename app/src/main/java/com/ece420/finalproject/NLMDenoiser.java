package com.ece420.finalproject;

import java.util.Arrays;

// From-scratch NLM denoiser. Uses integral images so patch SSD is O(1) per candidate.
// Processes each color channel independently in parallel threads.
public class NLMDenoiser {

    // Precomputed exp(-x) curve replaces nested loop calls of Math.exp()
    // calls at window=35. Built once at class load
    private static final int   EXP_TABLE_SIZE = 4096;
    private static final float[] EXP_TABLE    = new float[EXP_TABLE_SIZE];
    static {
        for (int i = 0; i < EXP_TABLE_SIZE; i++) {
            EXP_TABLE[i] = (float) Math.exp(-10.0 * i / EXP_TABLE_SIZE);
        }
    }

    public static float[][][] denoise(
            float[][][] img,
            int patchSize,
            int searchWindow,
            float sigma,
            float h
    ) {
        final int C = img[0][0].length;
        final int H = img.length, W = img[0].length;
        final float[][][] out = new float[H][W][C];

        // R, G, B are independent — run all 3 at once
        Thread[] threads = new Thread[C];
        for (int c = 0; c < C; c++) {
            final int ch = c;
            threads[ch] = new Thread(() -> {
                float[][] channel = extractChannel(img, ch);
                float[][] denoised = denoiseChannel(channel, patchSize, searchWindow, sigma, h);
                insertChannel(out, denoised, ch);
            });
            threads[ch].start();
        }
        for (Thread t : threads) {
            try { t.join(); } catch (InterruptedException e) { Thread.currentThread().interrupt(); }
        }
        return out;
    }

    // Single-channel NLM. For each search offset (dy, dx), builds an integral image
    // of squared differences and uses it to compute patch SSD in O(1) per pixel.
    private static float[][] denoiseChannel(
            float[][] img,
            int patchSize,
            int searchWindow,
            float sigma,
            float h
    ) {
        int H = img.length, W = img[0].length;

        int padP = patchSize / 2;
        int padS = searchWindow / 2;
        int pad = padP + padS;

        float[][] imgPad = reflectPad(img, pad);
        float[][] ref = subArray(imgPad, pad, pad, H, W);

        float[][] weightedSum = new float[H][W];
        float[][] weightTotal = new float[H][W];

        float patchArea = patchSize * patchSize;
        float noiseFloor = 2.0f * patchArea * sigma * sigma;
        float hNorm = h * h * patchArea;

        // pre-allocate buffers outside the loop to avoid extra unneeded allocations per iteration
        float[][] nbr    = new float[H][W];
        float[][] sd     = new float[H][W];
        int spH = H + 2 * padP, spW = W + 2 * padP;
        float[][] sdPad  = new float[spH][spW];
        double[][] integ = new double[spH + 1][spW + 1];

        // Iterate over all search offsets
        for (int dy = -padS; dy <= padS; dy++) {
            for (int dx = -padS; dx <= padS; dx++) {

                fillSubArray(imgPad, pad + dy, pad + dx, nbr, H, W);

                // squared difference map
                for (int y = 0; y < H; y++) {
                    float[] refRow = ref[y];
                    float[] nbrRow = nbr[y];
                    float[] sdRow  = sd[y];
                    for (int x = 0; x < W; x++) {
                        float diff = refRow[x] - nbrRow[x];
                        sdRow[x] = diff * diff;
                    }
                }

                fillZeroPad(sd, sdPad, padP, H, W);
                fillIntegralImage(sdPad, integ, spH, spW);

                int n = patchSize;
                double skipThreshold = 10.0 * hNorm; // weight below this is negligible
                double tableScale = EXP_TABLE_SIZE / (10.0 * hNorm);
                for (int y = 0; y < H; y++) {
                    double[] integYn  = integ[y + n];
                    double[] integY   = integ[y];
                    float[]  nbrRow   = nbr[y];
                    float[]  wsRow    = weightedSum[y];
                    float[]  wtRow    = weightTotal[y];
                    for (int x = 0; x < W; x++) {
                        double patchSSD = integYn[x + n] - integYn[x] - integY[x + n] + integY[x];
                        double dAdj = patchSSD > noiseFloor ? patchSSD - noiseFloor : 0.0;
                        if (dAdj >= skipThreshold) continue;
                        float w = EXP_TABLE[(int)(dAdj * tableScale)]; // lookup replaces Math.exp
                        wsRow[x] += w * nbrRow[x];
                        wtRow[x] += w;
                    }
                }
            }
        }

        // normalize
        float[][] result = new float[H][W];
        for (int y = 0; y < H; y++) {
            for (int x = 0; x < W; x++) {
                result[y][x] = clamp(weightedSum[y][x] / (weightTotal[y][x] + 1e-8f), 0f, 255f);
            }
        }
        return result;
    }

    // Fill dst from src starting at (rowStart, colStart)
    private static void fillSubArray(float[][] src, int rowStart, int colStart,
                                     float[][] dst, int H, int W) {
        for (int y = 0; y < H; y++) {
            System.arraycopy(src[y + rowStart], colStart, dst[y], 0, W);
        }
    }

    private static void fillZeroPad(float[][] src, float[][] dst, int pad, int H, int W) {
        int dstH = dst.length, dstW = dst[0].length;
        for (int y = 0; y < pad; y++)
            Arrays.fill(dst[y], 0f);
        for (int y = 0; y < H; y++) {
            Arrays.fill(dst[y + pad], 0, pad, 0f);
            System.arraycopy(src[y], 0, dst[y + pad], pad, W);
            Arrays.fill(dst[y + pad], pad + W, dstW, 0f);
        }
        for (int y = pad + H; y < dstH; y++)
            Arrays.fill(dst[y], 0f);
    }

    // Build 2D summed-area table into integ[H+1][W+1]
    private static void fillIntegralImage(float[][] src, double[][] integ, int H, int W) {
        Arrays.fill(integ[0], 0.0);
        for (int y = 1; y <= H; y++) {
            integ[y][0] = 0.0;
            float[]  srcRow  = src[y - 1];
            double[] prevRow = integ[y - 1];
            double[] curRow  = integ[y];
            for (int x = 1; x <= W; x++) {
                curRow[x] = srcRow[x - 1] + prevRow[x] + curRow[x - 1] - prevRow[x - 1];
            }
        }
    }

    // Build a 2D summed-area table. integ[i][j] = sum of all values in rows [0..i-1], cols [0..j-1]
    static double[][] buildIntegralImage(float[][] img) {
        int H = img.length, W = img[0].length;
        double[][] integ = new double[H + 1][W + 1];
        fillIntegralImage(img, integ, H, W);
        return integ;
    }

    // reflect pad: [d c b a | a b c d | d c b ...]
    static float[][] reflectPad(float[][] img, int pad) {
        int H = img.length, W = img[0].length;
        int newH = H + 2 * pad, newW = W + 2 * pad;
        float[][] out = new float[newH][newW];

        for (int y = 0; y < newH; y++) {
            for (int x = 0; x < newW; x++) {
                int sy = reflectIndex(y - pad, H);
                int sx = reflectIndex(x - pad, W);
                out[y][x] = img[sy][sx];
            }
        }
        return out;
    }

    private static float[][] zeroPad(float[][] img, int pad) {
        int H = img.length, W = img[0].length;
        float[][] out = new float[H + 2 * pad][W + 2 * pad];
        for (int y = 0; y < H; y++) {
            System.arraycopy(img[y], 0, out[y + pad], pad, W);
        }
        return out;
    }

    // Extract a sub-array of size [H][W] starting at (rowStart, colStart)
    private static float[][] subArray(float[][] arr, int rowStart, int colStart, int H, int W) {
        float[][] out = new float[H][W];
        for (int y = 0; y < H; y++) {
            System.arraycopy(arr[y + rowStart], colStart, out[y], 0, W);
        }
        return out;
    }

    private static float[][] extractChannel(float[][][] img, int c) {
        int H = img.length, W = img[0].length;
        float[][] ch = new float[H][W];
        for (int y = 0; y < H; y++) {
            for (int x = 0; x < W; x++) {
                ch[y][x] = img[y][x][c];
            }
        }
        return ch;
    }

    private static void insertChannel(float[][][] img, float[][] ch, int c) {
        int H = img.length, W = img[0].length;
        for (int y = 0; y < H; y++) {
            for (int x = 0; x < W; x++) {
                img[y][x][c] = ch[y][x];
            }
        }
    }

    private static int reflectIndex(int i, int size) {
        if (i < 0) return -i;
        if (i >= size) return 2 * size - 2 - i;
        return i;
    }

    private static float clamp(float v, float lo, float hi) {
        return Math.max(lo, Math.min(hi, v));
    }

    public static float[][][] bitmapToFloat255(android.graphics.Bitmap bmp) {
        int H = bmp.getHeight(), W = bmp.getWidth();
        int[] pixels = new int[H * W];
        bmp.getPixels(pixels, 0, W, 0, 0, W, H);
        float[][][] img = new float[H][W][3];
        for (int y = 0; y < H; y++) {
            for (int x = 0; x < W; x++) {
                int p = pixels[y * W + x];
                img[y][x][2] = (p >> 16) & 0xFF;  // R
                img[y][x][1] = (p >> 8) & 0xFF;   // G
                img[y][x][0] = p & 0xFF;           // B
            }
        }
        return img;
    }

    public static android.graphics.Bitmap floatToBitmap255(float[][][] img) {
        int H = img.length, W = img[0].length;
        int[] pixels = new int[H * W];
        for (int y = 0; y < H; y++) {
            for (int x = 0; x < W; x++) {
                int b = (int) clamp(img[y][x][0], 0f, 255f);
                int g = (int) clamp(img[y][x][1], 0f, 255f);
                int r = (int) clamp(img[y][x][2], 0f, 255f);
                pixels[y * W + x] = (0xFF << 24) | (r << 16) | (g << 8) | b;
            }
        }
        android.graphics.Bitmap out = android.graphics.Bitmap.createBitmap(W, H,
                android.graphics.Bitmap.Config.ARGB_8888);
        out.setPixels(pixels, 0, W, 0, 0, W, H);
        return out;
    }
}
