package com.ece420.finalproject;

// From-scratch multi-exposure fusion using Laplacian pyramid blending.
// Weight maps (contrast, saturation, well-exposedness, noise) determine how much
// each exposure contributes at each pixel. Input/output: float[H][W][3] BGR in [0,1].
public class ExposureFusion {

    public static float[][][] fuse(
            float[][][][] images,
            int claheIndex,
            float claheScale,
            int levels
    ) {
        int numImages = images.length;
        int H = images[0].length;
        int W = images[0][0].length;

        // weight maps: contrast, saturation, well-exposedness, noise
        float[][][] rawWeights = new float[numImages][H][W];
        for (int k = 0; k < numImages; k++) {
            float[][] wc = contrastWeight(images[k]);
            float[][] ws = saturationWeight(images[k]);
            float[][] we = wellExposednessWeight(images[k], 0.2f);
            float[][] wn = noiseWeight(images[k], 0.08f);

            for (int y = 0; y < H; y++) {
                for (int x = 0; x < W; x++) {
                    float w = wc[y][x] * ws[y][x] * we[y][x] * wn[y][x];
                    if (claheIndex >= 0 && k == claheIndex) {
                        w *= claheScale;
                    }
                    rawWeights[k][y][x] = w;
                }
            }
        }

        float[][][] weights = normalizeWeights(rawWeights, H, W);

        // Gaussian pyramids for weights, Laplacian pyramids for images
        float[][][][] weightPyrs = new float[numImages][][][];
        for (int k = 0; k < numImages; k++) {
            weightPyrs[k] = buildGaussianPyramid2D(weights[k], levels);
        }

        float[][][][][] imagePyrs = new float[numImages][][][][];
        for (int k = 0; k < numImages; k++) {
            imagePyrs[k] = buildLaplacianPyramid(images[k], levels);
        }

        // blend each pyramid level: fused[l] = sum_k( weight_k[l] * image_k[l] )
        float[][][][] fusedPyr = new float[levels + 1][][][];
        for (int l = 0; l <= levels; l++) {
            int lH = imagePyrs[0][l].length;
            int lW = imagePyrs[0][l][0].length;
            float[][][] fusedLevel = new float[lH][lW][3];

            for (int k = 0; k < numImages; k++) {
                for (int y = 0; y < lH; y++) {
                    for (int x = 0; x < lW; x++) {
                        float wk = weightPyrs[k][l][y][x];
                        fusedLevel[y][x][0] += imagePyrs[k][l][y][x][0] * wk;
                        fusedLevel[y][x][1] += imagePyrs[k][l][y][x][1] * wk;
                        fusedLevel[y][x][2] += imagePyrs[k][l][y][x][2] * wk;
                    }
                }
            }
            fusedPyr[l] = fusedLevel;
        }

        float[][][] fused = reconstructFromLaplacianPyramid(fusedPyr);

        // Clip to [0,1]
        for (int y = 0; y < H; y++) {
            for (int x = 0; x < W; x++) {
                fused[y][x][0] = clamp(fused[y][x][0], 0f, 1f);
                fused[y][x][1] = clamp(fused[y][x][1], 0f, 1f);
                fused[y][x][2] = clamp(fused[y][x][2], 0f, 1f);
            }
        }
        return fused;
    }

    // Contrast weight: Laplacian magnitude of luminance: edges/textures score higher
    private static float[][] contrastWeight(float[][][] img) {
        int H = img.length, W = img[0].length;
        float[][] gray = toGrayscale(img);
        float[][] lap = new float[H][W];

        for (int y = 1; y < H - 1; y++) {
            for (int x = 1; x < W - 1; x++) {
                float v = -4 * gray[y][x]
                        + gray[y - 1][x] + gray[y + 1][x]
                        + gray[y][x - 1] + gray[y][x + 1];
                lap[y][x] = Math.abs(v) + 1e-6f;
            }
        }
        // Border pixels get small epsilon
        for (int y = 0; y < H; y++) {
            lap[y][0] = 1e-6f;
            lap[y][W - 1] = 1e-6f;
        }
        for (int x = 0; x < W; x++) {
            lap[0][x] = 1e-6f;
            lap[H - 1][x] = 1e-6f;
        }
        return lap;
    }

    // Saturation weight: std dev across RGB: colorful pixels score higher
    private static float[][] saturationWeight(float[][][] img) {
        int H = img.length, W = img[0].length;
        float[][] sat = new float[H][W];
        for (int y = 0; y < H; y++) {
            for (int x = 0; x < W; x++) {
                float r = img[y][x][2]; // BGR: index 2 = R
                float g = img[y][x][1];
                float b = img[y][x][0];
                float mean = (r + g + b) / 3f;
                float variance = ((r - mean) * (r - mean)
                        + (g - mean) * (g - mean)
                        + (b - mean) * (b - mean)) / 3f;
                sat[y][x] = (float) Math.sqrt(variance) + 1e-6f;
            }
        }
        return sat;
    }

    // Well-exposedness weight: Gaussian centered at 0.5: pixels neither too dark nor too bright score highest
    private static float[][] wellExposednessWeight(float[][][] img, float sigma) {
        int H = img.length, W = img[0].length;
        float[][] we = new float[H][W];
        float twoSigSq = 2f * sigma * sigma;
        for (int y = 0; y < H; y++) {
            for (int x = 0; x < W; x++) {
                float wr = (float) Math.exp(-0.5 * Math.pow(img[y][x][2] - 0.5, 2) / (sigma * sigma));
                float wg = (float) Math.exp(-0.5 * Math.pow(img[y][x][1] - 0.5, 2) / (sigma * sigma));
                float wb = (float) Math.exp(-0.5 * Math.pow(img[y][x][0] - 0.5, 2) / (sigma * sigma));
                we[y][x] = wr * wg * wb + 1e-6f;
            }
        }
        return we;
    }

    // Noise weight: penalizes high-frequency residual (img - blurred). Smooth regions score higher.
    private static float[][] noiseWeight(float[][][] img, float sigmaNoise) {
        int H = img.length, W = img[0].length;
        float[][] gray = toGrayscale(img);

        // Gaussian blur with sigma=1.0 using a 5-tap kernel
        float[] kernel1d = gaussianKernel1D(5, 1.0f);
        float[][] smooth = separableConvolve2D(gray, kernel1d);

        float[][] wn = new float[H][W];
        for (int y = 0; y < H; y++) {
            for (int x = 0; x < W; x++) {
                float residual = Math.abs(gray[y][x] - smooth[y][x]);
                wn[y][x] = (float) Math.exp(-0.5 * Math.pow(residual / sigmaNoise, 2)) + 1e-6f;
            }
        }
        return wn;
    }

    // normalize so weights sum to 1 at each pixel
    private static float[][][] normalizeWeights(float[][][] raw, int H, int W) {
        int K = raw.length;
        float[][][] norm = new float[K][H][W];
        for (int y = 0; y < H; y++) {
            for (int x = 0; x < W; x++) {
                float sum = 1e-12f;
                for (int k = 0; k < K; k++) sum += raw[k][y][x];
                for (int k = 0; k < K; k++) norm[k][y][x] = raw[k][y][x] / sum;
            }
        }
        return norm;
    }

    // Gaussian pyramid: each level is blur + downsample by 2
    public static float[][][][] buildGaussianPyramid(float[][][] img, int levels) {
        float[][][][] pyr = new float[levels + 1][][][];
        pyr[0] = img;
        for (int l = 0; l < levels; l++) {
            pyr[l + 1] = pyrDown(pyr[l]);
        }
        return pyr;
    }

    private static float[][][] buildGaussianPyramid2D(float[][] map, int levels) {
        float[][][] pyr = new float[levels + 1][][];
        pyr[0] = map;
        for (int l = 0; l < levels; l++) {
            pyr[l + 1] = pyrDown2D(pyr[l]);
        }
        return pyr;
    }

    // Laplacian pyramid: lp[l] = gp[l] - pyrUp(gp[l+1]), captures detail at each scale
    public static float[][][][] buildLaplacianPyramid(float[][][] img, int levels) {
        float[][][][] gp = buildGaussianPyramid(img, levels);
        float[][][][] lp = new float[levels + 1][][][];

        for (int l = 0; l < levels; l++) {
            int H = gp[l].length;
            int W = gp[l][0].length;
            float[][][] upsampled = pyrUp(gp[l + 1], H, W);
            float[][][] lap = new float[H][W][3];
            for (int y = 0; y < H; y++) {
                for (int x = 0; x < W; x++) {
                    lap[y][x][0] = gp[l][y][x][0] - upsampled[y][x][0];
                    lap[y][x][1] = gp[l][y][x][1] - upsampled[y][x][1];
                    lap[y][x][2] = gp[l][y][x][2] - upsampled[y][x][2];
                }
            }
            lp[l] = lap;
        }
        lp[levels] = gp[levels]; // coarsest level
        return lp;
    }

    // reconstruct: start from coarsest level, pyrUp and add each finer level back

    public static float[][][] reconstructFromLaplacianPyramid(float[][][][] lp) {
        int levels = lp.length - 1;
        float[][][] current = lp[levels];

        for (int l = levels - 1; l >= 0; l--) {
            int H = lp[l].length;
            int W = lp[l][0].length;
            float[][][] up = pyrUp(current, H, W);
            current = new float[H][W][3];
            for (int y = 0; y < H; y++) {
                for (int x = 0; x < W; x++) {
                    current[y][x][0] = up[y][x][0] + lp[l][y][x][0];
                    current[y][x][1] = up[y][x][1] + lp[l][y][x][1];
                    current[y][x][2] = up[y][x][2] + lp[l][y][x][2];
                }
            }
        }
        return current;
    }

    // pyrDown: Gaussian blur with 5-tap binomial kernel [1,4,6,4,1]/16, then subsample by 2

    private static float[][][] pyrDown(float[][][] img) {
        float[] kernel = {1f / 16, 4f / 16, 6f / 16, 4f / 16, 1f / 16};
        float[][][] blurred = separableConvolve3D(img, kernel);

        int H = img.length, W = img[0].length;
        int newH = (H + 1) / 2, newW = (W + 1) / 2;
        float[][][] out = new float[newH][newW][3];
        for (int y = 0; y < newH; y++) {
            for (int x = 0; x < newW; x++) {
                out[y][x][0] = blurred[2 * y][2 * x][0];
                out[y][x][1] = blurred[2 * y][2 * x][1];
                out[y][x][2] = blurred[2 * y][2 * x][2];
            }
        }
        return out;
    }

    private static float[][] pyrDown2D(float[][] img) {
        float[] kernel = {1f / 16, 4f / 16, 6f / 16, 4f / 16, 1f / 16};
        float[][] blurred = separableConvolve2D(img, kernel);

        int H = img.length, W = img[0].length;
        int newH = (H + 1) / 2, newW = (W + 1) / 2;
        float[][] out = new float[newH][newW];
        for (int y = 0; y < newH; y++) {
            for (int x = 0; x < newW; x++) {
                out[y][x] = blurred[2 * y][2 * x];
            }
        }
        return out;
    }

    // pyrUp: insert zeros between pixels (upsample by 2), then blur

    private static float[][][] pyrUp(float[][][] img, int targetH, int targetW) {
        int H = img.length, W = img[0].length;
        // Insert zeros (upsample ×2)
        float[][][] upsampled = new float[targetH][targetW][3];
        for (int y = 0; y < H; y++) {
            for (int x = 0; x < W; x++) {
                if (2 * y < targetH && 2 * x < targetW) {
                    upsampled[2 * y][2 * x][0] = img[y][x][0] * 4f;
                    upsampled[2 * y][2 * x][1] = img[y][x][1] * 4f;
                    upsampled[2 * y][2 * x][2] = img[y][x][2] * 4f;
                }
            }
        }
        // Blur with same 5-tap kernel
        float[] kernel = {1f / 16, 4f / 16, 6f / 16, 4f / 16, 1f / 16};
        return separableConvolve3D(upsampled, kernel);
    }

    // Separable 2D convolution (horizontal pass then vertical pass, reflect padding)
    private static float[][][] separableConvolve3D(float[][][] img, float[] kernel) {
        int H = img.length, W = img[0].length;
        int r = kernel.length / 2;
        float[][][] tmp = new float[H][W][3];
        float[][][] out = new float[H][W][3];

        // Horizontal pass
        for (int y = 0; y < H; y++) {
            for (int x = 0; x < W; x++) {
                float sum0 = 0, sum1 = 0, sum2 = 0;
                for (int k = -r; k <= r; k++) {
                    int xi = reflectIndex(x + k, W);
                    sum0 += kernel[k + r] * img[y][xi][0];
                    sum1 += kernel[k + r] * img[y][xi][1];
                    sum2 += kernel[k + r] * img[y][xi][2];
                }
                tmp[y][x][0] = sum0;
                tmp[y][x][1] = sum1;
                tmp[y][x][2] = sum2;
            }
        }
        // Vertical pass
        for (int y = 0; y < H; y++) {
            for (int x = 0; x < W; x++) {
                float sum0 = 0, sum1 = 0, sum2 = 0;
                for (int k = -r; k <= r; k++) {
                    int yi = reflectIndex(y + k, H);
                    sum0 += kernel[k + r] * tmp[yi][x][0];
                    sum1 += kernel[k + r] * tmp[yi][x][1];
                    sum2 += kernel[k + r] * tmp[yi][x][2];
                }
                out[y][x][0] = sum0;
                out[y][x][1] = sum1;
                out[y][x][2] = sum2;
            }
        }
        return out;
    }

    static float[][] separableConvolve2D(float[][] img, float[] kernel) {
        int H = img.length, W = img[0].length;
        int r = kernel.length / 2;
        float[][] tmp = new float[H][W];
        float[][] out = new float[H][W];

        for (int y = 0; y < H; y++) {
            for (int x = 0; x < W; x++) {
                float sum = 0;
                for (int k = -r; k <= r; k++) {
                    sum += kernel[k + r] * img[y][reflectIndex(x + k, W)];
                }
                tmp[y][x] = sum;
            }
        }
        for (int y = 0; y < H; y++) {
            for (int x = 0; x < W; x++) {
                float sum = 0;
                for (int k = -r; k <= r; k++) {
                    sum += kernel[k + r] * tmp[reflectIndex(y + k, H)][x];
                }
                out[y][x] = sum;
            }
        }
        return out;
    }

    // gamma > 1 darkens, gamma < 1 brightens
    public static float[][][] adjustGamma(float[][][] img, float gamma) {
        int H = img.length, W = img[0].length;
        float[][][] out = new float[H][W][3];
        for (int y = 0; y < H; y++) {
            for (int x = 0; x < W; x++) {
                out[y][x][0] = clamp((float) Math.pow(img[y][x][0], gamma), 0f, 1f);
                out[y][x][1] = clamp((float) Math.pow(img[y][x][1], gamma), 0f, 1f);
                out[y][x][2] = clamp((float) Math.pow(img[y][x][2], gamma), 0f, 1f);
            }
        }
        return out;
    }

    /** BGR to grayscale using BT.601 luma weights */
    private static float[][] toGrayscale(float[][][] img) {
        int H = img.length, W = img[0].length;
        float[][] gray = new float[H][W];
        for (int y = 0; y < H; y++) {
            for (int x = 0; x < W; x++) {
                // BGR: [0]=B, [1]=G, [2]=R
                gray[y][x] = 0.114f * img[y][x][0]
                           + 0.587f * img[y][x][1]
                           + 0.299f * img[y][x][2];
            }
        }
        return gray;
    }

    static float[] gaussianKernel1D(int size, float sigma) {
        float[] kernel = new float[size];
        int r = size / 2;
        float sum = 0;
        for (int i = 0; i < size; i++) {
            int d = i - r;
            kernel[i] = (float) Math.exp(-(d * d) / (2f * sigma * sigma));
            sum += kernel[i];
        }
        for (int i = 0; i < size; i++) kernel[i] /= sum;
        return kernel;
    }

    private static int reflectIndex(int i, int size) {
        if (i < 0) return -i;
        if (i >= size) return 2 * size - 2 - i;
        return i;
    }

    private static float clamp(float v, float lo, float hi) {
        return Math.max(lo, Math.min(hi, v));
    }

    public static float[][][] bitmapToFloat(android.graphics.Bitmap bmp) {
        int H = bmp.getHeight(), W = bmp.getWidth();
        int[] pixels = new int[H * W];
        bmp.getPixels(pixels, 0, W, 0, 0, W, H);
        float[][][] img = new float[H][W][3];
        for (int y = 0; y < H; y++) {
            for (int x = 0; x < W; x++) {
                int p = pixels[y * W + x];
                img[y][x][2] = ((p >> 16) & 0xFF) / 255f; // R -> index 2
                img[y][x][1] = ((p >> 8) & 0xFF) / 255f;  // G -> index 1
                img[y][x][0] = (p & 0xFF) / 255f;         // B -> index 0
            }
        }
        return img;
    }

    public static android.graphics.Bitmap floatToBitmap(float[][][] img) {
        int H = img.length, W = img[0].length;
        int[] pixels = new int[H * W];
        for (int y = 0; y < H; y++) {
            for (int x = 0; x < W; x++) {
                int b = (int) (clamp(img[y][x][0], 0f, 1f) * 255f);
                int g = (int) (clamp(img[y][x][1], 0f, 1f) * 255f);
                int r = (int) (clamp(img[y][x][2], 0f, 1f) * 255f);
                pixels[y * W + x] = (0xFF << 24) | (r << 16) | (g << 8) | b;
            }
        }
        android.graphics.Bitmap out = android.graphics.Bitmap.createBitmap(W, H,
                android.graphics.Bitmap.Config.ARGB_8888);
        out.setPixels(pixels, 0, W, 0, 0, W, H);
        return out;
    }
}
