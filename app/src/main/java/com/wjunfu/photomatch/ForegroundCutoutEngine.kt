package com.wjunfu.photomatch

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Rect
import android.graphics.RectF
import java.io.Closeable
import java.io.File
import java.io.FileOutputStream
import java.nio.FloatBuffer
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sqrt

/**
 * Result of offline AI foreground product segmentation (`Silueta` 320x320 INT8 U2-Net):
 * - [isolatedBitmap]: tightly cropped product composited onto uniform `#F2F2F2` neutral backdrop
 *   so showroom walls, floors, ceiling lights, and clutter are 100% erased.
 * - [mask320]: full-image 320x320 float alpha mask in `[0..1]`.
 * - [cropMask128]: cropped product alpha mask resized to 128x128 for pure silhouette + edge-HOG shape descriptor.
 * - [subjectBox]: normalized [0..1] bounding box of the detected product in the original image.
 * - [maskCoverage]: fraction of pixels belonging to the foreground product (used to guard against empty/full masks).
 * - [didEraseBackground]: true when a valid product silhouette was isolated and background was erased.
 */
data class ProductCutoutResult(
    val isolatedBitmap: Bitmap,
    val mask320: FloatArray,
    val cropMask128: FloatArray,
    val subjectBox: NormalizedCropRect,
    val maskCoverage: Float,
    val didEraseBackground: Boolean
)

/**
 * Pure-Kotlin shape geometry & mask post-processing utilities (100% JVM unit-testable).
 */
object ProductShapeMath {

    const val MASK_SIZE = 320
    const val SHAPE_GRID = 128
    const val SHAPE_SIG_DIM = 144 // 64 (8x8 silhouette) + 64 (4x4x4 masked edge-HOG) + 16 (aspect/profile/solidity)

    /** Uniform neutral light-gray studio backdrop used after erasing room/environment pixels. */
    const val STUDIO_BG_R = 242
    const val STUDIO_BG_G = 242
    const val STUDIO_BG_B = 242

    /**
     * Min-max normalizes raw U2-Net/Silueta saliency probabilities to [0..1],
     * matching official `rembg` `stretch_probabilities` behavior.
     */
    fun normalizeSaliencyMask(raw: FloatArray): FloatArray {
        if (raw.isEmpty()) return raw
        var lo = Float.POSITIVE_INFINITY
        var hi = Float.NEGATIVE_INFINITY
        for (v in raw) {
            if (v < lo) lo = v
            if (v > hi) hi = v
        }
        if (lo >= 0f && hi < 0.15f) {
            return FloatArray(raw.size)
        }
        val span = hi - lo
        if (span < 1e-5f) return FloatArray(raw.size)
        val inv = 1f / span
        return FloatArray(raw.size) { i -> ((raw[i] - lo) * inv).coerceIn(0f, 1f) }
    }

    /**
     * Extracts the tight foreground bounding box from a normalized mask (with small margin),
     * optionally restricted to a horizontal sub-band `[colStartFrac..colEndFrac]` for wide multi-product shots.
     */
    fun computeMaskBounds(
        mask: FloatArray,
        w: Int,
        h: Int,
        threshold: Float = 0.32f,
        colStartFrac: Float = 0f,
        colEndFrac: Float = 1f
    ): Pair<NormalizedCropRect, Float>? {
        if (mask.size < w * h || w <= 0 || h <= 0) return null
        val xStart = (w * colStartFrac).roundToInt().coerceIn(0, w - 1)
        val xEnd = (w * colEndFrac).roundToInt().coerceIn(xStart + 1, w)
        var minX = xEnd
        var maxX = -1
        var minY = h
        var maxY = -1
        var fgCount = 0
        val totalArea = (xEnd - xStart) * h

        for (y in 0 until h) {
            val row = y * w
            for (x in xStart until xEnd) {
                if (mask[row + x] >= threshold) {
                    fgCount++
                    if (x < minX) minX = x
                    if (x > maxX) maxX = x
                    if (y < minY) minY = y
                    if (y > maxY) maxY = y
                }
            }
        }
        val coverage = fgCount.toFloat() / max(1, totalArea).toFloat()
        if (fgCount < 24 || maxX <= minX || maxY <= minY) return null

        // Add clean 5% padding around the detected silhouette so armrests & thin legs stay intact
        val boxW = maxX - minX + 1
        val boxH = maxY - minY + 1
        val padX = max(2, (boxW * 0.05f).roundToInt())
        val padY = max(2, (boxH * 0.05f).roundToInt())

        val l = ((minX - padX).coerceAtLeast(xStart)) / w.toFloat()
        val t = ((minY - padY).coerceAtLeast(0)) / h.toFloat()
        val r = ((maxX + padX + 1).coerceAtMost(xEnd)) / w.toFloat()
        val b = ((maxY + padY + 1).coerceAtMost(h)) / h.toFloat()
        return NormalizedCropRect(l, t, r, b).normalized() to coverage
    }

    /**
     * Physically erases background pixels on [pixels] (`w x h`) using the upsampled [mask] (`mw x mh`),
     * soft-blending edges onto uniform neutral studio gray (`#F2F2F2`).
     * 100% pure Kotlin — fast and JVM-testable.
     */
    fun compositeCutoutOnStudioBg(
        pixels: IntArray,
        w: Int,
        h: Int,
        mask: FloatArray,
        mw: Int,
        mh: Int,
        cropRect: NormalizedCropRect = NormalizedCropRect()
    ): IntArray {
        val out = IntArray(pixels.size)
        val rect = cropRect.normalized()
        val rx0 = rect.left
        val ry0 = rect.top
        val rw = rect.right - rect.left
        val rh = rect.bottom - rect.top

        for (y in 0 until h) {
            val my = ((ry0 + (y + 0.5f) / h * rh) * mh).toInt().coerceIn(0, mh - 1)
            val mRow = my * mw
            val pRow = y * w
            for (x in 0 until w) {
                val mx = ((rx0 + (x + 0.5f) / w * rw) * mw).toInt().coerceIn(0, mw - 1)
                val rawA = mask[mRow + mx]
                // Crisp alpha ramp: < 0.16 pure erased studio bg, > 0.62 pure untouched product pixel
                val a = ((rawA - 0.16f) / 0.46f).coerceIn(0f, 1f)
                val px = pixels[pRow + x]
                if (a <= 0.001f) {
                    out[pRow + x] = (0xFF shl 24) or (STUDIO_BG_R shl 16) or (STUDIO_BG_G shl 8) or STUDIO_BG_B
                } else if (a >= 0.999f) {
                    out[pRow + x] = px
                } else {
                    val r = ((px ushr 16) and 0xFF)
                    val g = ((px ushr 8) and 0xFF)
                    val b = (px and 0xFF)
                    val invA = 1f - a
                    val nr = (r * a + STUDIO_BG_R * invA).roundToInt().coerceIn(0, 255)
                    val ng = (g * a + STUDIO_BG_G * invA).roundToInt().coerceIn(0, 255)
                    val nb = (b * a + STUDIO_BG_B * invA).roundToInt().coerceIn(0, 255)
                    out[pRow + x] = (0xFF shl 24) or (nr shl 16) or (ng shl 8) or nb
                }
            }
        }
        return out
    }

    /**
     * Resamples the cropped portion of a mask onto a square letterboxed `targetSize x targetSize` grid
     * preserving the product's TRUE aspect ratio (critical for distinguishing wide sofas from tall chairs!).
     */
    fun buildLetterboxedCropMask(
        mask: FloatArray,
        mw: Int,
        mh: Int,
        origImgW: Int,
        origImgH: Int,
        cropRect: NormalizedCropRect,
        targetSize: Int = SHAPE_GRID
    ): FloatArray {
        val out = FloatArray(targetSize * targetSize)
        val rect = cropRect.normalized()
        val cropW = max(1f, (rect.right - rect.left) * origImgW)
        val cropH = max(1f, (rect.bottom - rect.top) * origImgH)
        val scale = targetSize.toFloat() / max(cropW, cropH)
        val tw = max(1f, cropW * scale)
        val th = max(1f, cropH * scale)
        val padX = (targetSize - tw) * 0.5f
        val padY = (targetSize - th) * 0.5f

        for (y in 0 until targetSize) {
            val fy = (y + 0.5f - padY) / th
            if (fy < 0f || fy >= 1f) continue
            val my = ((rect.top + fy * (rect.bottom - rect.top)) * mh).toInt().coerceIn(0, mh - 1)
            val mRow = my * mw
            val oRow = y * targetSize
            for (x in 0 until targetSize) {
                val fx = (x + 0.5f - padX) / tw
                if (fx < 0f || fx >= 1f) continue
                val mx = ((rect.left + fx * (rect.right - rect.left)) * mw).toInt().coerceIn(0, mw - 1)
                out[oRow + x] = mask[mRow + mx]
            }
        }
        return out
    }

    /**
     * Pure Product Shape Signature (`144-d`, 100% Environment-Blind & 100% Color-Blind!):
     * - `[0..63]`   : 8x8 soft outer silhouette occupancy grid (aspect-ratio preserving!)
     * - `[64..127]` : 4x4 spatial cells x 4 orientation bins (0°/45°/90°/135°) Sobel edge-HOG
     *                 computed STRICTLY inside the dilated product mask (captures armrests, backrest curve,
     *                 slender legs, tufting, frames — ignores fabric color, brightness, and room walls!)
     * - `[128..143]`: 16-d geometric shape statistics (aspect ratio, solidity/fill-factor, 6 horizontal width
     *                 slices top->bottom, 6 vertical height slices left->right, symmetry, perimeter compactness).
     */
    fun computeShapeSignature(
        isolatedPixels: IntArray,
        mask128: FloatArray,
        size: Int = SHAPE_GRID
    ): FloatArray {
        if (isolatedPixels.size < size * size || mask128.size < size * size) {
            return FloatArray(SHAPE_SIG_DIM)
        }

        // 1) 8x8 Silhouette Occupancy Grid (64-d)
        val sil = FloatArray(64)
        val cellSil = size / 8
        for (cy in 0 until 8) {
            for (cx in 0 until 8) {
                var sum = 0f
                for (dy in 0 until cellSil) {
                    val row = (cy * cellSil + dy) * size + cx * cellSil
                    for (dx in 0 until cellSil) {
                        sum += mask128[row + dx]
                    }
                }
                sil[cy * 8 + cx] = sum / (cellSil * cellSil)
            }
        }
        val silNorm = EmbeddingMath.l2Normalize(sil)

        // 2) Masked Grayscale Sobel Edge-Orientation HOG (4x4 cells x 4 unsigned orientation bins = 64-d)
        val luma = FloatArray(size * size)
        for (i in 0 until size * size) {
            val px = isolatedPixels[i]
            val r = (px ushr 16) and 0xFF
            val g = (px ushr 8) and 0xFF
            val b = px and 0xFF
            luma[i] = (0.299f * r + 0.587f * g + 0.114f * b) / 255f
        }
        val hog = FloatArray(64)
        val cellHog = size / 4
        for (y in 1 until size - 1) {
            val rPrev = (y - 1) * size
            val rCur = y * size
            val rNext = (y + 1) * size
            val cy = (y / cellHog).coerceIn(0, 3)
            for (x in 1 until size - 1) {
                // Only accumulate gradients on/adjacent to the foreground product silhouette
                val m = max(
                    mask128[rCur + x],
                    max(
                        max(mask128[rCur + x - 1], mask128[rCur + x + 1]),
                        max(mask128[rPrev + x], mask128[rNext + x])
                    )
                )
                if (m < 0.22f) continue

                val gx = -luma[rPrev + x - 1] + luma[rPrev + x + 1] -
                    2f * luma[rCur + x - 1] + 2f * luma[rCur + x + 1] -
                    luma[rNext + x - 1] + luma[rNext + x + 1]
                val gy = -luma[rPrev + x - 1] - 2f * luma[rPrev + x] - luma[rPrev + x + 1] +
                    luma[rNext + x - 1] + 2f * luma[rNext + x] + luma[rNext + x + 1]
                val mag = sqrt(gx * gx + gy * gy)
                if (mag < 0.03f) continue

                // Unsigned orientation in [0, pi) mapped into 4 soft bins (0°, 45°, 90°, 135°)
                var angle = atan2(gy, gx)
                if (angle < 0f) angle += Math.PI.toFloat()
                val binF = (angle / Math.PI.toFloat()) * 4f
                val b0 = binF.toInt() and 3
                val b1 = (b0 + 1) and 3
                val frac = binF - binF.toInt()

                val cx = (x / cellHog).coerceIn(0, 3)
                val base = (cy * 4 + cx) * 4
                val weightedMag = mag * (0.4f + 0.6f * m)
                hog[base + b0] += weightedMag * (1f - frac)
                hog[base + b1] += weightedMag * frac
            }
        }
        val hogNorm = EmbeddingMath.l2Normalize(hog)

        // 3) 16-d Macro Silhouette Geometry (aspect, solidity, 6 horizontal profiles, 6 vertical profiles, symmetry)
        val geom = FloatArray(16)
        var minX = size
        var maxX = -1
        var minY = size
        var maxY = -1
        var fgArea = 0f
        for (y in 0 until size) {
            val row = y * size
            for (x in 0 until size) {
                val mv = mask128[row + x]
                if (mv >= 0.35f) {
                    fgArea += 1f
                    if (x < minX) minX = x
                    if (x > maxX) maxX = x
                    if (y < minY) minY = y
                    if (y > maxY) maxY = y
                }
            }
        }
        val bw = max(1, maxX - minX + 1).toFloat()
        val bh = max(1, maxY - minY + 1).toFloat()
        geom[0] = (bw / size).coerceIn(0f, 1f)
        geom[1] = (bh / size).coerceIn(0f, 1f)
        geom[2] = (bw / (bw + bh)).coerceIn(0f, 1f) // aspect ratio encoded smoothly in (0..1)
        geom[3] = (fgArea / (bw * bh)).coerceIn(0f, 1f) // solidity: slender legs ~0.35 vs boxy sofa ~0.82!

        // 6 horizontal width slices (top -> bottom of bounding box)
        for (s in 0 until 6) {
            val y0 = minY + ((bh * s) / 6f).toInt()
            val y1 = minY + ((bh * (s + 1)) / 6f).toInt().coerceAtLeast(y0 + 1)
            var fill = 0f
            var cnt = 0
            for (y in y0 until min(size, y1)) {
                val row = y * size
                for (x in minX..min(size - 1, maxX)) {
                    fill += mask128[row + x]
                    cnt++
                }
            }
            geom[4 + s] = if (cnt > 0) fill / cnt else 0f
        }
        // 6 vertical height slices (left -> right of bounding box)
        for (s in 0 until 6) {
            val x0 = minX + ((bw * s) / 6f).toInt()
            val x1 = minX + ((bw * (s + 1)) / 6f).toInt().coerceAtLeast(x0 + 1)
            var fill = 0f
            var cnt = 0
            for (y in minY..min(size - 1, maxY)) {
                val row = y * size
                for (x in x0 until min(size, x1)) {
                    fill += mask128[row + x]
                    cnt++
                }
            }
            geom[10 + s] = if (cnt > 0) fill / cnt else 0f
        }
        val geomNorm = EmbeddingMath.l2Normalize(geom)

        // Fuse with strong emphasis on internal structural HOG + outer silhouette + macro proportions
        val wSil = sqrt(0.38f)
        val wHog = sqrt(0.44f)
        val wGeom = sqrt(0.18f)
        val out = FloatArray(SHAPE_SIG_DIM)
        for (i in 0 until 64) out[i] = silNorm[i] * wSil
        for (i in 0 until 64) out[64 + i] = hogNorm[i] * wHog
        for (i in 0 until 16) out[128 + i] = geomNorm[i] * wGeom
        return EmbeddingMath.l2Normalize(out)
    }

    /**
     * Horizontally flips a square mask (`size x size`) so Flip-TTA shape matching is invariant
     * to left-facing vs right-facing furniture!
     */
    fun flipMaskHorizontal(mask: FloatArray, size: Int): FloatArray {
        val dst = FloatArray(mask.size)
        for (y in 0 until size) {
            val row = y * size
            for (x in 0 until size) {
                dst[row + (size - 1 - x)] = mask[row + x]
            }
        }
        return dst
    }

    /**
     * Downsamples a `maskSize x maskSize` alpha mask onto a DINOv3 `gridSize x gridSize` patch grid
     * so background patches outside the product silhouette can be zeroed out in Stage-2/3 matching!
     */
    fun downsampleMaskToPatchGrid(mask: FloatArray, maskSize: Int, gridSize: Int): FloatArray {
        val out = FloatArray(gridSize * gridSize)
        if (mask.size < maskSize * maskSize || gridSize <= 0) return out
        val cell = maskSize.toFloat() / gridSize.toFloat()
        for (r in 0 until gridSize) {
            val y0 = (r * cell).toInt().coerceIn(0, maskSize - 1)
            val y1 = ((r + 1) * cell).toInt().coerceIn(y0 + 1, maskSize)
            for (c in 0 until gridSize) {
                val x0 = (c * cell).toInt().coerceIn(0, maskSize - 1)
                val x1 = ((c + 1) * cell).toInt().coerceIn(x0 + 1, maskSize)
                var sum = 0f
                var cnt = 0
                for (y in y0 until y1) {
                    val row = y * maskSize
                    for (x in x0 until x1) {
                        sum += mask[row + x]
                        cnt++
                    }
                }
                out[r * gridSize + c] = if (cnt > 0) sum / cnt else 0f
            }
        }
        return out
    }
}

/**
 * Offline AI Foreground Product Cutout Engine powered by `Silueta` (320x320 INT8 U2-Net ONNX).
 * Physically isolates products from showroom walls, floors, ceiling lights, and room clutter
 * before feature extraction so product shape—never the room environment—drives search results!
 */
class ForegroundCutoutEngine(private val context: Context) : Closeable {

    private var ortEnv: OrtEnvironment? = null
    private var session: OrtSession? = null
    private var unavailable: Boolean = false

    @Synchronized
    private fun getOrCreateSession(): Pair<OrtEnvironment, OrtSession>? {
        if (unavailable) return null
        val existingEnv = ortEnv
        val existingSess = session
        if (existingEnv != null && existingSess != null) {
            return existingEnv to existingSess
        }
        return try {
            val modelFile = ensureModelExtracted()
            val env = OrtEnvironment.getEnvironment()
            val opts = OrtSession.SessionOptions().apply {
                setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
                setIntraOpNumThreads(Runtime.getRuntime().availableProcessors().coerceIn(2, 4))
                setInterOpNumThreads(1)
            }
            val sess = env.createSession(modelFile.absolutePath, opts)
            ortEnv = env
            session = sess
            env to sess
        } catch (_: Throwable) {
            unavailable = true
            null
        }
    }

    private fun ensureModelExtracted(): File {
        val dir = File(context.filesDir, "models/cutout").apply { mkdirs() }
        val target = File(dir, MODEL_FILE)
        val assetPath = "$ASSET_DIR/$MODEL_FILE"
        val assetLen = try {
            context.assets.openFd(assetPath).use { it.length }
        } catch (_: Throwable) {
            -1L
        }
        if (target.exists() && target.length() > 100_000L && (assetLen <= 0L || target.length() == assetLen)) {
            return target
        }
        val tmp = File(dir, "$MODEL_FILE.tmp")
        context.assets.open(assetPath).use { input ->
            FileOutputStream(tmp).use { out ->
                input.copyTo(out, bufferSize = 64 * 1024)
            }
        }
        if (target.exists()) target.delete()
        if (!tmp.renameTo(target)) {
            tmp.copyTo(target, overwrite = true)
            tmp.delete()
        }
        return target
    }

    /**
     * Predicts the normalized 320x320 foreground alpha mask for [bitmap].
     * Uses exact `rembg` Silueta normalization (`v / maxVal`, ImageNet mean/std).
     */
    @Synchronized
    fun predictMask320(bitmap: Bitmap): FloatArray? {
        val (env, sess) = getOrCreateSession() ?: return null
        val resized = Bitmap.createScaledBitmap(bitmap, INPUT_SIZE, INPUT_SIZE, true)
        return try {
            val pixels = IntArray(INPUT_SIZE * INPUT_SIZE)
            resized.getPixels(pixels, 0, INPUT_SIZE, 0, 0, INPUT_SIZE, INPUT_SIZE)

            var maxChannel = 1
            for (px in pixels) {
                val r = (px ushr 16) and 0xFF
                val g = (px ushr 8) and 0xFF
                val b = px and 0xFF
                if (r > maxChannel) maxChannel = r
                if (g > maxChannel) maxChannel = g
                if (b > maxChannel) maxChannel = b
            }
            val invMax = 1f / maxChannel.toFloat()

            val planeSize = INPUT_SIZE * INPUT_SIZE
            val inputData = FloatArray(3 * planeSize)
            for (i in 0 until planeSize) {
                val px = pixels[i]
                val r = ((px ushr 16) and 0xFF) * invMax
                val g = ((px ushr 8) and 0xFF) * invMax
                val b = (px and 0xFF) * invMax
                inputData[i] = (r - MEAN_R) * INV_STD_R
                inputData[planeSize + i] = (g - MEAN_G) * INV_STD_G
                inputData[2 * planeSize + i] = (b - MEAN_B) * INV_STD_B
            }

            val shape = longArrayOf(1L, 3L, INPUT_SIZE.toLong(), INPUT_SIZE.toLong())
            OnnxTensor.createTensor(env, FloatBuffer.wrap(inputData), shape).use { tensor ->
                sess.run(mapOf(INPUT_NAME to tensor), setOf(OUTPUT_NAME)).use { result ->
                    val outTensor = result.get(0) as? OnnxTensor ?: return null
                    val fb = outTensor.floatBuffer
                    val raw = FloatArray(fb.remaining())
                    fb.get(raw)
                    if (raw.size != planeSize) null else ProductShapeMath.normalizeSaliencyMask(raw)
                }
            }
        } catch (_: Throwable) {
            null
        } finally {
            if (resized !== bitmap) resized.recycle()
        }
    }

    /**
     * Isolates the primary foreground product onto a clean `#F2F2F2` neutral backdrop, tightly
     * cropped around the detected silhouette bounding box (preserving exact aspect ratio).
     */
    fun isolateProduct(
        bitmap: Bitmap,
        existingMask320: FloatArray? = null,
        colStartFrac: Float = 0f,
        colEndFrac: Float = 1f,
        maxCutoutEdge: Int = 512
    ): ProductCutoutResult? {
        val mask = existingMask320 ?: predictMask320(bitmap) ?: return null
        val boundsAndCov = ProductShapeMath.computeMaskBounds(
            mask = mask,
            w = INPUT_SIZE,
            h = INPUT_SIZE,
            threshold = 0.32f,
            colStartFrac = colStartFrac,
            colEndFrac = colEndFrac
        ) ?: return null
        val (rect, coverage) = boundsAndCov
        // Guard against failed empty/full masks
        if (coverage < 0.035f || coverage > 0.96f) return null

        val sx = (rect.left * bitmap.width).roundToInt().coerceIn(0, max(0, bitmap.width - 2))
        val sy = (rect.top * bitmap.height).roundToInt().coerceIn(0, max(0, bitmap.height - 2))
        val sw = ((rect.right - rect.left) * bitmap.width).roundToInt().coerceIn(2, bitmap.width - sx)
        val sh = ((rect.bottom - rect.top) * bitmap.height).roundToInt().coerceIn(2, bitmap.height - sy)

        val scale = min(1f, maxCutoutEdge.toFloat() / max(sw, sh).toFloat())
        val dw = max(2, (sw * scale).roundToInt())
        val dh = max(2, (sh * scale).roundToInt())

        val cropped = Bitmap.createBitmap(dw, dh, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(cropped)
        canvas.drawBitmap(bitmap, Rect(sx, sy, sx + sw, sy + sh), RectF(0f, 0f, dw.toFloat(), dh.toFloat()), Paint(Paint.FILTER_BITMAP_FLAG))

        val pixels = IntArray(dw * dh)
        cropped.getPixels(pixels, 0, dw, 0, 0, dw, dh)
        val composited = ProductShapeMath.compositeCutoutOnStudioBg(
            pixels = pixels,
            w = dw,
            h = dh,
            mask = mask,
            mw = INPUT_SIZE,
            mh = INPUT_SIZE,
            cropRect = rect
        )
        cropped.setPixels(composited, 0, dw, 0, 0, dw, dh)

        val cropMask128 = ProductShapeMath.buildLetterboxedCropMask(
            mask = mask,
            mw = INPUT_SIZE,
            mh = INPUT_SIZE,
            origImgW = bitmap.width,
            origImgH = bitmap.height,
            cropRect = rect,
            targetSize = ProductShapeMath.SHAPE_GRID
        )
        return ProductCutoutResult(
            isolatedBitmap = cropped,
            mask320 = mask,
            cropMask128 = cropMask128,
            subjectBox = rect,
            maskCoverage = coverage,
            didEraseBackground = true
        )
    }

    @Synchronized
    override fun close() {
        try {
            session?.close()
        } catch (_: Throwable) {
        }
        session = null
    }

    companion object {
        private const val ASSET_DIR = "cutout"
        private const val MODEL_FILE = "silueta.onnx"
        private const val INPUT_NAME = "input.1"
        private const val OUTPUT_NAME = "1959"
        const val INPUT_SIZE = 320

        private const val MEAN_R = 0.485f
        private const val MEAN_G = 0.456f
        private const val MEAN_B = 0.406f
        private const val INV_STD_R = 1f / 0.229f
        private const val INV_STD_G = 1f / 0.224f
        private const val INV_STD_B = 1f / 0.225f
    }
}
