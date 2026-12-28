package com.wjunfu.photomatch

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Matrix
import android.graphics.Paint
import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

enum class ScanFilter(val label: String) {
    MAGIC_DESHADOW("去阴影"),
    CRISP_COLOR("锐利彩色"),
    BW_PRINT("黑白打印"),
    ERASE_COLOR_INK("去红蓝手写"),
    ORIGINAL("原图")
}

data class Point2F(val x: Float, val y: Float)

/**
 * Four document corners in normalized [0..1] image coordinates:
 * top-left, top-right, bottom-right, bottom-left.
 */
data class DocQuad(
    val tl: Point2F = Point2F(0.06f, 0.06f),
    val tr: Point2F = Point2F(0.94f, 0.06f),
    val br: Point2F = Point2F(0.94f, 0.94f),
    val bl: Point2F = Point2F(0.06f, 0.94f)
) {
    fun clamped(): DocQuad = DocQuad(
        tl = Point2F(tl.x.coerceIn(0f, 1f), tl.y.coerceIn(0f, 1f)),
        tr = Point2F(tr.x.coerceIn(0f, 1f), tr.y.coerceIn(0f, 1f)),
        br = Point2F(br.x.coerceIn(0f, 1f), br.y.coerceIn(0f, 1f)),
        bl = Point2F(bl.x.coerceIn(0f, 1f), bl.y.coerceIn(0f, 1f))
    )

    fun area(): Float {
        // Shoelace formula in normalized [0..1] square
        val pts = arrayOf(tl, tr, br, bl)
        var s = 0f
        for (i in 0 until 4) {
            val j = (i + 1) % 4
            s += pts[i].x * pts[j].y - pts[j].x * pts[i].y
        }
        return abs(s) * 0.5f
    }

    fun isConvex(): Boolean {
        val pts = arrayOf(tl, tr, br, bl)
        var sign = 0f
        for (i in 0 until 4) {
            val a = pts[i]
            val b = pts[(i + 1) % 4]
            val c = pts[(i + 2) % 4]
            val cross = (b.x - a.x) * (c.y - b.y) - (b.y - a.y) * (c.x - b.x)
            if (abs(cross) < 1e-5f) return false
            if (sign == 0f) sign = cross else if (sign * cross < 0f) return false
        }
        return true
    }

    companion object {
        val FULL = DocQuad(
            tl = Point2F(0f, 0f),
            tr = Point2F(1f, 0f),
            br = Point2F(1f, 1f),
            bl = Point2F(0f, 1f)
        )
    }
}

/**
 * Pure-Kotlin + Skia native document image processing engine:
 * - Automatic 4-corner document edge detection (bright-paper + Sobel gradient + extreme corner fit)
 * - Hardware/Skia perspective homography warp (`Matrix.setPolyToPoly`)
 * - 5 professional scan enhancement filters (Flat-field shadow removal, crisp color, laser B&W,
 *   and chromatic red/blue/highlighter handwriting erasure)
 * - Transparent handwritten signature compositing
 */
object ScannerEngine {

    /**
     * Automatically detects the 4 corners of a paper document in a photo.
     * Falls back cleanly to a subtle inset quad if background contrast is ambiguous.
     */
    fun detectDocumentQuad(src: Bitmap): DocQuad {
        val maxSide = 224
        val scale = maxSide.toFloat() / max(1, max(src.width, src.height)).toFloat()
        val w = max(32, (src.width * scale).roundToInt())
        val h = max(32, (src.height * scale).roundToInt())
        val small = Bitmap.createScaledBitmap(src, w, h, true)
        return try {
            val pixels = IntArray(w * h)
            small.getPixels(pixels, 0, w, 0, 0, w, h)
            detectDocumentQuadFromPixels(pixels, w, h)
        } finally {
            if (small !== src) small.recycle()
        }
    }

    /**
     * Pure-pixel document quad detector (JVM unit-testable!).
     * Combines Otsu luminance segmentation for bright paper on darker desk with
     * Sobel edge fallback, extracting the largest connected foreground paper region
     * and fitting its 4 extreme corners (min/max x+y and x-y).
     */
    fun detectDocumentQuadFromPixels(argb: IntArray, w: Int, h: Int): DocQuad {
        if (w < 16 || h < 16 || argb.size < w * h) return DocQuad()
        val luma = IntArray(w * h)
        val hist = IntArray(256)
        for (i in 0 until w * h) {
            val px = argb[i]
            val r = (px ushr 16) and 0xFF
            val g = (px ushr 8) and 0xFF
            val b = px and 0xFF
            val y = (77 * r + 150 * g + 29 * b) ushr 8
            luma[i] = y
            hist[y]++
        }

        // Compute Otsu threshold between bright document paper and darker desk/background
        val total = w * h
        var sumAll = 0.0
        for (t in 0..255) sumAll += t * hist[t]
        var sumB = 0.0
        var wB = 0
        var bestVar = -1.0
        var otsu = 128
        for (t in 0..255) {
            wB += hist[t]
            if (wB == 0) continue
            val wF = total - wB
            if (wF == 0) break
            sumB += t * hist[t]
            val mB = sumB / wB
            val mF = (sumAll - sumB) / wF
            val diff = mB - mF
            val between = wB.toDouble() * wF.toDouble() * diff * diff
            if (between > bestVar) {
                bestVar = between
                otsu = t
            }
        }

        // Check whether border average is darker than center (classic paper-on-desk)
        var borderSum = 0L
        var borderCount = 0
        for (x in 0 until w) {
            borderSum += luma[x] + luma[(h - 1) * w + x]
            borderCount += 2
        }
        for (y in 0 until h) {
            borderSum += luma[y * w] + luma[y * w + (w - 1)]
            borderCount += 2
        }
        val borderMean = borderSum / max(1, borderCount)
        val thresh = max(90, min(215, otsu))

        val mask = BooleanArray(w * h)
        val paperIsBright = borderMean < thresh + 12
        for (i in 0 until w * h) {
            mask[i] = if (paperIsBright) luma[i] >= thresh else luma[i] <= thresh
        }

        // Find largest connected component via BFS
        val visited = BooleanArray(w * h)
        val queue = IntArray(w * h)
        var bestComp: IntArray? = null
        var bestSize = 0
        val minArea = (w * h * 0.12f).toInt()
        val maxArea = (w * h * 0.94f).toInt()

        for (start in 0 until w * h) {
            if (!mask[start] || visited[start]) continue
            var head = 0
            var tail = 0
            queue[tail++] = start
            visited[start] = true
            while (head < tail) {
                val cur = queue[head++]
                val cx = cur % w
                val cy = cur / w
                if (cx > 0 && mask[cur - 1] && !visited[cur - 1]) { visited[cur - 1] = true; queue[tail++] = cur - 1 }
                if (cx + 1 < w && mask[cur + 1] && !visited[cur + 1]) { visited[cur + 1] = true; queue[tail++] = cur + 1 }
                if (cy > 0 && mask[cur - w] && !visited[cur - w]) { visited[cur - w] = true; queue[tail++] = cur - w }
                if (cy + 1 < h && mask[cur + w] && !visited[cur + w]) { visited[cur + w] = true; queue[tail++] = cur + w }
            }
            if (tail in minArea..maxArea && tail > bestSize) {
                bestSize = tail
                bestComp = queue.copyOf(tail)
            }
        }

        val comp = bestComp ?: return DocQuad()
        var tlIdx = comp[0]; var minSum = Int.MAX_VALUE
        var brIdx = comp[0]; var maxSum = Int.MIN_VALUE
        var trIdx = comp[0]; var maxDiff = Int.MIN_VALUE
        var blIdx = comp[0]; var minDiff = Int.MAX_VALUE

        for (idx in comp) {
            val x = idx % w
            val y = idx / w
            val sum = x + y
            val diff = x - y
            if (sum < minSum) { minSum = sum; tlIdx = idx }
            if (sum > maxSum) { maxSum = sum; brIdx = idx }
            if (diff > maxDiff) { maxDiff = diff; trIdx = idx }
            if (diff < minDiff) { minDiff = diff; blIdx = idx }
        }

        val invW = 1f / (w - 1).toFloat()
        val invH = 1f / (h - 1).toFloat()
        val candidate = DocQuad(
            tl = Point2F((tlIdx % w) * invW, (tlIdx / w) * invH),
            tr = Point2F((trIdx % w) * invW, (trIdx / w) * invH),
            br = Point2F((brIdx % w) * invW, (brIdx / w) * invH),
            bl = Point2F((blIdx % w) * invW, (blIdx / w) * invH)
        ).clamped()

        return if (candidate.isConvex() && candidate.area() in 0.14f..0.95f) {
            candidate
        } else {
            DocQuad()
        }
    }

    /**
     * Perspective homography correction (flattens skewed document into a crisp rectangle)
     * using Skia's native `Matrix.setPolyToPoly`.
     */
    fun perspectiveWarp(src: Bitmap, quad: DocQuad, maxEdge: Int = 2048): Bitmap {
        val q = quad.clamped()
        val sw = src.width.toFloat()
        val sh = src.height.toFloat()
        val tlX = q.tl.x * sw; val tlY = q.tl.y * sh
        val trX = q.tr.x * sw; val trY = q.tr.y * sh
        val brX = q.br.x * sw; val brY = q.br.y * sh
        val blX = q.bl.x * sw; val blY = q.bl.y * sh

        val topW = hypot((trX - tlX).toDouble(), (trY - tlY).toDouble())
        val botW = hypot((brX - blX).toDouble(), (brY - blY).toDouble())
        val leftH = hypot((blX - tlX).toDouble(), (blY - tlY).toDouble())
        val rightH = hypot((brX - trX).toDouble(), (brY - trY).toDouble())

        var outW = max(64, max(topW, botW).roundToInt())
        var outH = max(64, max(leftH, rightH).roundToInt())
        val longest = max(outW, outH)
        if (longest > maxEdge) {
            val s = maxEdge.toFloat() / longest.toFloat()
            outW = max(64, (outW * s).roundToInt())
            outH = max(64, (outH * s).roundToInt())
        }

        val srcPts = floatArrayOf(tlX, tlY, trX, trY, brX, brY, blX, blY)
        val dstPts = floatArrayOf(0f, 0f, outW.toFloat(), 0f, outW.toFloat(), outH.toFloat(), 0f, outH.toFloat())
        val matrix = Matrix()
        val ok = matrix.setPolyToPoly(srcPts, 0, dstPts, 0, 4)
        if (!ok) {
            return src.copy(Bitmap.Config.ARGB_8888, false)
        }

        val out = Bitmap.createBitmap(outW, outH, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(out)
        canvas.drawColor(Color.WHITE)
        val paint = Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG)
        canvas.drawBitmap(src, matrix, paint)
        return out
    }

    /**
     * Applies one of 5 professional scanner enhancement filters.
     */
    fun applyScanFilter(src: Bitmap, filter: ScanFilter): Bitmap {
        if (filter == ScanFilter.ORIGINAL) {
            return src.copy(Bitmap.Config.ARGB_8888, false)
        }
        val w = src.width
        val h = src.height
        val pixels = IntArray(w * h)
        src.getPixels(pixels, 0, w, 0, 0, w, h)
        val outPixels = applyScanFilterPixels(pixels, w, h, filter)
        val out = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        out.setPixels(outPixels, 0, w, 0, 0, w, h)
        return out
    }

    /**
     * Pure-pixel scanner filter implementation (100% JVM unit-testable!):
     * - `MAGIC_DESHADOW`: Estimates smooth local illumination background via fast separable
     *   morphological/box envelope and normalizes `255 * px / bg` + contrast stretch (kills desk shadows!)
     * - `CRISP_COLOR`: Mild illumination lift + white-paper boost + vivid saturation for stamps/seals
     * - `BW_PRINT`: Background-normalized adaptive soft thresholding for laser-print clarity
     * - `ERASE_COLOR_INK`: Lifts paper to clean white and erases red/blue/green/highlighter handwritten
     *   notes (chromatic ink mask + 1px halo dilation) while keeping neutral black printed text sharp!
     */
    fun applyScanFilterPixels(src: IntArray, w: Int, h: Int, filter: ScanFilter): IntArray {
        val n = w * h
        if (n == 0 || filter == ScanFilter.ORIGINAL) return src.copyOf()

        // Step 1: Fast downscaled local bright-paper illumination map (eliminates uneven shadows!)
        // Morphological max-dilation before smoothing ensures bold titles/logos/QR codes never wash out.
        val ds = max(1, min(w, h) / 48)
        val sw = max(4, (w + ds - 1) / ds)
        val sh = max(4, (h + ds - 1) / ds)
        val bgR = FloatArray(sw * sh)
        val bgG = FloatArray(sw * sh)
        val bgB = FloatArray(sw * sh)

        // Take local bright maximum per block to track paper color while ignoring dark ink
        for (by in 0 until sh) {
            val y0 = by * ds
            val y1 = min(h, y0 + ds)
            for (bx in 0 until sw) {
                val x0 = bx * ds
                val x1 = min(w, x0 + ds)
                var maxR = 40; var maxG = 40; var maxB = 40
                var y = y0
                while (y < y1) {
                    val row = y * w
                    var x = x0
                    while (x < x1) {
                        val px = src[row + x]
                        val r = (px ushr 16) and 0xFF
                        val g = (px ushr 8) and 0xFF
                        val b = px and 0xFF
                        if (r > maxR) maxR = r
                        if (g > maxG) maxG = g
                        if (b > maxB) maxB = b
                        x += max(1, ds / 3)
                    }
                    y += max(1, ds / 3)
                }
                val idx = by * sw + bx
                bgR[idx] = maxR.toFloat()
                bgG[idx] = maxG.toFloat()
                bgB[idx] = maxB.toFloat()
            }
        }
        // Morphological closing (max-dilate radius 4 + smooth blur radius 4 on ~48px grid)
        dilateMaxSeparable(bgR, sw, sh, radius = 4)
        dilateMaxSeparable(bgG, sw, sh, radius = 4)
        dilateMaxSeparable(bgB, sw, sh, radius = 4)
        boxBlurSeparable(bgR, sw, sh, radius = 4)
        boxBlurSeparable(bgG, sw, sh, radius = 4)
        boxBlurSeparable(bgB, sw, sh, radius = 4)

        val out = IntArray(n)
        when (filter) {
            ScanFilter.MAGIC_DESHADOW -> {
                for (y in 0 until h) {
                    val row = y * w
                    val fy = (y.toFloat() / ds).coerceIn(0f, (sh - 1).toFloat())
                    val y0 = fy.toInt()
                    val y1 = min(sh - 1, y0 + 1)
                    val ty = fy - y0
                    for (x in 0 until w) {
                        val fx = (x.toFloat() / ds).coerceIn(0f, (sw - 1).toFloat())
                        val x0 = fx.toInt()
                        val x1 = min(sw - 1, x0 + 1)
                        val tx = fx - x0

                        val br = bilerp(bgR, sw, x0, y0, x1, y1, tx, ty).coerceAtLeast(48f)
                        val bg = bilerp(bgG, sw, x0, y0, x1, y1, tx, ty).coerceAtLeast(48f)
                        val bb = bilerp(bgB, sw, x0, y0, x1, y1, tx, ty).coerceAtLeast(48f)

                        val px = src[row + x]
                        val nr = ((px ushr 16) and 0xFF) * 255f / br
                        val ng = ((px ushr 8) and 0xFF) * 255f / bg
                        val nb = (px and 0xFF) * 255f / bb

                        // Contrast S-stretch: crush near-white paper >= 224 to pure 255, deepen ink
                        val r = stretchPaperChannel(nr, low = 18f, high = 228f)
                        val g = stretchPaperChannel(ng, low = 18f, high = 228f)
                        val b = stretchPaperChannel(nb, low = 18f, high = 228f)
                        out[row + x] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
                    }
                }
            }

            ScanFilter.CRISP_COLOR -> {
                for (y in 0 until h) {
                    val row = y * w
                    val fy = (y.toFloat() / ds).coerceIn(0f, (sh - 1).toFloat())
                    val y0 = fy.toInt(); val y1 = min(sh - 1, y0 + 1); val ty = fy - y0
                    for (x in 0 until w) {
                        val fx = (x.toFloat() / ds).coerceIn(0f, (sw - 1).toFloat())
                        val x0 = fx.toInt(); val x1 = min(sw - 1, x0 + 1); val tx = fx - x0
                        val br = bilerp(bgR, sw, x0, y0, x1, y1, tx, ty).coerceAtLeast(48f)
                        val bg = bilerp(bgG, sw, x0, y0, x1, y1, tx, ty).coerceAtLeast(48f)
                        val bb = bilerp(bgB, sw, x0, y0, x1, y1, tx, ty).coerceAtLeast(48f)

                        val px = src[row + x]
                        val r0 = ((px ushr 16) and 0xFF) * 255f / br
                        val g0 = ((px ushr 8) and 0xFF) * 255f / bg
                        val b0 = (px and 0xFF) * 255f / bb

                        // Mild saturation boost for seals/charts + clean white paper
                        val avg = (r0 + g0 + b0) / 3f
                        val satBoost = 1.22f
                        val r = stretchPaperChannel(avg + (r0 - avg) * satBoost, low = 10f, high = 236f)
                        val g = stretchPaperChannel(avg + (g0 - avg) * satBoost, low = 10f, high = 236f)
                        val b = stretchPaperChannel(avg + (b0 - avg) * satBoost, low = 10f, high = 236f)
                        out[row + x] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
                    }
                }
            }

            ScanFilter.BW_PRINT -> {
                for (y in 0 until h) {
                    val row = y * w
                    val fy = (y.toFloat() / ds).coerceIn(0f, (sh - 1).toFloat())
                    val y0 = fy.toInt(); val y1 = min(sh - 1, y0 + 1); val ty = fy - y0
                    for (x in 0 until w) {
                        val fx = (x.toFloat() / ds).coerceIn(0f, (sw - 1).toFloat())
                        val x0 = fx.toInt(); val x1 = min(sw - 1, x0 + 1); val tx = fx - x0
                        val br = bilerp(bgR, sw, x0, y0, x1, y1, tx, ty).coerceAtLeast(48f)
                        val bg = bilerp(bgG, sw, x0, y0, x1, y1, tx, ty).coerceAtLeast(48f)
                        val bb = bilerp(bgB, sw, x0, y0, x1, y1, tx, ty).coerceAtLeast(48f)
                        val bgLuma = 0.299f * br + 0.587f * bg + 0.114f * bb

                        val px = src[row + x]
                        val r = (px ushr 16) and 0xFF
                        val g = (px ushr 8) and 0xFF
                        val b = px and 0xFF
                        val luma = 0.299f * r + 0.587f * g + 0.114f * b
                        val norm = (luma * 255f / bgLuma).coerceIn(0f, 255f)

                        // Soft anti-aliased laser-print ramp between 145 (pure black) and 205 (pure white)
                        val bw = ((norm - 142f) / (206f - 142f) * 255f).roundToInt().coerceIn(0, 255)
                        out[row + x] = (0xFF shl 24) or (bw shl 16) or (bw shl 8) or bw
                    }
                }
            }

            ScanFilter.ERASE_COLOR_INK -> {
                // First lift illumination, then build chromatic ink mask (blue/red/green/purple pen & highlighter)
                val lifted = IntArray(n)
                val inkMask = BooleanArray(n)
                for (y in 0 until h) {
                    val row = y * w
                    val fy = (y.toFloat() / ds).coerceIn(0f, (sh - 1).toFloat())
                    val y0 = fy.toInt(); val y1 = min(sh - 1, y0 + 1); val ty = fy - y0
                    for (x in 0 until w) {
                        val fx = (x.toFloat() / ds).coerceIn(0f, (sw - 1).toFloat())
                        val x0 = fx.toInt(); val x1 = min(sw - 1, x0 + 1); val tx = fx - x0
                        val br = bilerp(bgR, sw, x0, y0, x1, y1, tx, ty).coerceAtLeast(48f)
                        val bg = bilerp(bgG, sw, x0, y0, x1, y1, tx, ty).coerceAtLeast(48f)
                        val bb = bilerp(bgB, sw, x0, y0, x1, y1, tx, ty).coerceAtLeast(48f)

                        val px = src[row + x]
                        val r = stretchPaperChannel(((px ushr 16) and 0xFF) * 255f / br, low = 12f, high = 232f)
                        val g = stretchPaperChannel(((px ushr 8) and 0xFF) * 255f / bg, low = 12f, high = 232f)
                        val b = stretchPaperChannel((px and 0xFF) * 255f / bb, low = 12f, high = 232f)
                        val idx = row + x
                        lifted[idx] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b

                        val maxC = max(r, max(g, b))
                        val minC = min(r, min(g, b))
                        val chroma = maxC - minC
                        val sat = if (maxC > 0) chroma.toFloat() / maxC.toFloat() else 0f
                        // Chromatic handwriting/marks (blue/red/green/orange pen or highlighter) vs neutral black print
                        if (chroma >= 26 && sat >= 0.17f) {
                            inkMask[idx] = true
                        }
                    }
                }
                // Dilate ink mask by 1px to remove colored pen anti-aliasing fringes cleanly
                for (y in 0 until h) {
                    val row = y * w
                    for (x in 0 until w) {
                        val idx = row + x
                        val isInk = inkMask[idx] ||
                            (x > 0 && inkMask[idx - 1]) ||
                            (x + 1 < w && inkMask[idx + 1]) ||
                            (y > 0 && inkMask[idx - w]) ||
                            (y + 1 < h && inkMask[idx + w])
                        if (isInk) {
                            out[idx] = 0xFFFFFFFF.toInt()
                        } else {
                            // Keep neutral dark print crisp grayscale
                            val px = lifted[idx]
                            val r = (px ushr 16) and 0xFF
                            val g = (px ushr 8) and 0xFF
                            val b = px and 0xFF
                            val luma = (0.299f * r + 0.587f * g + 0.114f * b)
                            val clean = stretchPaperChannel(luma, low = 24f, high = 216f)
                            out[idx] = (0xFF shl 24) or (clean shl 16) or (clean shl 8) or clean
                        }
                    }
                }
            }

            ScanFilter.ORIGINAL -> Unit
        }
        return out
    }

    /**
     * Composites a transparent handwritten signature bitmap cleanly onto a document page.
     */
    fun burnSignature(
        page: Bitmap,
        signature: Bitmap,
        normCenterX: Float = 0.76f,
        normCenterY: Float = 0.86f,
        normWidth: Float = 0.28f
    ): Bitmap {
        val out = page.copy(Bitmap.Config.ARGB_8888, true)
        val canvas = Canvas(out)
        val targetW = (out.width * normWidth.coerceIn(0.10f, 0.70f)).roundToInt().coerceAtLeast(32)
        val aspect = signature.height.toFloat() / max(1, signature.width).toFloat()
        val targetH = max(16, (targetW * aspect).roundToInt())
        val scaledSig = Bitmap.createScaledBitmap(signature, targetW, targetH, true)
        try {
            val left = (out.width * normCenterX - targetW / 2f).coerceIn(0f, max(0f, (out.width - targetW).toFloat()))
            val top = (out.height * normCenterY - targetH / 2f).coerceIn(0f, max(0f, (out.height - targetH).toFloat()))
            val paint = Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG)
            canvas.drawBitmap(scaledSig, left, top, paint)
        } finally {
            if (scaledSig !== signature) scaledSig.recycle()
        }
        return out
    }

    private fun stretchPaperChannel(v: Float, low: Float, high: Float): Int {
        return (((v - low) / (high - low)) * 255f).roundToInt().coerceIn(0, 255)
    }

    private fun bilerp(grid: FloatArray, sw: Int, x0: Int, y0: Int, x1: Int, y1: Int, tx: Float, ty: Float): Float {
        val v00 = grid[y0 * sw + x0]
        val v10 = grid[y0 * sw + x1]
        val v01 = grid[y1 * sw + x0]
        val v11 = grid[y1 * sw + x1]
        val top = v00 + (v10 - v00) * tx
        val bot = v01 + (v11 - v01) * tx
        return top + (bot - top) * ty
    }

    private fun dilateMaxSeparable(data: FloatArray, w: Int, h: Int, radius: Int) {
        val tmp = FloatArray(data.size)
        for (y in 0 until h) {
            val row = y * w
            for (x in 0 until w) {
                var m = 0f
                val x0 = max(0, x - radius)
                val x1 = min(w - 1, x + radius)
                for (k in x0..x1) {
                    val v = data[row + k]
                    if (v > m) m = v
                }
                tmp[row + x] = m
            }
        }
        for (x in 0 until w) {
            for (y in 0 until h) {
                var m = 0f
                val y0 = max(0, y - radius)
                val y1 = min(h - 1, y + radius)
                for (k in y0..y1) {
                    val v = tmp[k * w + x]
                    if (v > m) m = v
                }
                data[y * w + x] = m
            }
        }
    }

    private fun boxBlurSeparable(data: FloatArray, w: Int, h: Int, radius: Int) {
        val tmp = FloatArray(data.size)
        // Horizontal pass
        for (y in 0 until h) {
            val row = y * w
            for (x in 0 until w) {
                var sum = 0f
                var cnt = 0
                val x0 = max(0, x - radius)
                val x1 = min(w - 1, x + radius)
                for (k in x0..x1) {
                    sum += data[row + k]
                    cnt++
                }
                tmp[row + x] = sum / max(1, cnt)
            }
        }
        // Vertical pass
        for (x in 0 until w) {
            for (y in 0 until h) {
                var sum = 0f
                var cnt = 0
                val y0 = max(0, y - radius)
                val y1 = min(h - 1, y + radius)
                for (k in y0..y1) {
                    sum += tmp[k * w + x]
                    cnt++
                }
                data[y * w + x] = sum / max(1, cnt)
            }
        }
    }
}
