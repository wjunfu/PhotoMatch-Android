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
import kotlin.math.pow
import kotlin.math.roundToInt

enum class ScanFilter(val label: String) {
    HD_CONTRACT("高清电子件"),
    BW_PRINT("黑白打印"),
    ERASE_COLOR_INK("去红章手写"),
    ORIGINAL("原图")
}

data class Point2F(val x: Float, val y: Float)

/**
 * Four document corners in normalized [0..1] image coordinates:
 * top-left, top-right, bottom-right, bottom-left.
 */
data class DocQuad(
    val tl: Point2F = Point2F(0.05f, 0.05f),
    val tr: Point2F = Point2F(0.95f, 0.05f),
    val br: Point2F = Point2F(0.95f, 0.95f),
    val bl: Point2F = Point2F(0.05f, 0.95f)
) {
    fun clamped(): DocQuad = DocQuad(
        tl = Point2F(tl.x.coerceIn(0f, 1f), tl.y.coerceIn(0f, 1f)),
        tr = Point2F(tr.x.coerceIn(0f, 1f), tr.y.coerceIn(0f, 1f)),
        br = Point2F(br.x.coerceIn(0f, 1f), br.y.coerceIn(0f, 1f)),
        bl = Point2F(bl.x.coerceIn(0f, 1f), bl.y.coerceIn(0f, 1f))
    )

    fun area(): Float {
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
 * - Automatic 4-corner document edge detection (Otsu bright-paper segmentation + tight inset trim)
 * - Hardware/Skia perspective homography warp (`Matrix.setPolyToPoly`)
 * - Scanner-grade `HD_CONTRACT` filter: local illumination removal + non-linear laser-black small-text
 *   darkening + vivid crimson red-seal preservation + natural embedded product-photo protection + USM sharpen
 * - `ERASE_COLOR_INK`: strips red seals and blue/red handwriting cleanly (also powers Pre-OCR de-sealing)
 * - Transparent handwritten signature compositing
 */
object ScannerEngine {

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
     * Pure-pixel document quad detector (100% JVM unit-testable).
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

        val visited = BooleanArray(w * h)
        val queue = IntArray(w * h)
        var bestComp: IntArray? = null
        var bestSize = 0
        val minArea = (w * h * 0.12f).toInt()
        val maxArea = (w * h * 0.95f).toInt()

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

        return if (candidate.isConvex() && candidate.area() in 0.14f..0.96f) {
            candidate
        } else {
            DocQuad()
        }
    }

    /**
     * Perspective homography correction (flattens skewed document into a crisp rectangle)
     * using Skia's native `Matrix.setPolyToPoly`.
     */
    fun perspectiveWarp(src: Bitmap, quad: DocQuad, maxEdge: Int = 2200): Bitmap {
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
     * Applies one of 4 practical document enhancement modes.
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
     * Prepares a hidden de-sealed high-contrast bitmap specifically for OCR so red company seals
     * stamped directly over contract parties/numbers never break text recognition.
     */
    fun prepareForOcr(src: Bitmap): Bitmap {
        return applyScanFilter(src, ScanFilter.ERASE_COLOR_INK)
    }

    /**
     * Pure-pixel document filter implementation (100% JVM unit-testable):
     * - `HD_CONTRACT`: Scanner-grade electronic contract enhancer!
     *   1) Morphological flat-field paper illumination removal (kills shadows & yellowing while preserving bold black headers)
     *   2) High white-point (242) + strong non-linear gamma (2.75) pulls faint 9pt printed text to crisp jet-black
     *      without erasing thin table borders
     *   3) Continuous hue-preserving blend keeps crimson red company seals vivid red & embedded product photos natural color
     *   4) 3x3 Unsharp Mask sharpens small Chinese stroke edges to flatbed-scanner clarity
     * - `BW_PRINT`: Adaptive laser-print B&W
     * - `ERASE_COLOR_INK`: Strips red company seals & blue/red handwriting cleanly while darkening black printed ink
     */
    fun applyScanFilterPixels(src: IntArray, w: Int, h: Int, filter: ScanFilter): IntArray {
        val n = w * h
        if (n == 0 || filter == ScanFilter.ORIGINAL) return src.copyOf()

        // Step 1: Fast downscaled local bright-paper illumination map with morphological closing
        val ds = max(1, min(w, h) / 48)
        val sw = max(4, (w + ds - 1) / ds)
        val sh = max(4, (h + ds - 1) / ds)
        val bgR = FloatArray(sw * sh)
        val bgG = FloatArray(sw * sh)
        val bgB = FloatArray(sw * sh)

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
        dilateMaxSeparable(bgR, sw, sh, radius = 4)
        dilateMaxSeparable(bgG, sw, sh, radius = 4)
        dilateMaxSeparable(bgB, sw, sh, radius = 4)
        boxBlurSeparable(bgR, sw, sh, radius = 4)
        boxBlurSeparable(bgG, sw, sh, radius = 4)
        boxBlurSeparable(bgB, sw, sh, radius = 4)

        val out = IntArray(n)
        when (filter) {
            ScanFilter.HD_CONTRACT -> {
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
                        val nr = (((px ushr 16) and 0xFF) * 255f / br).coerceIn(0f, 255f)
                        val ng = (((px ushr 8) and 0xFF) * 255f / bg).coerceIn(0f, 255f)
                        val nb = ((px and 0xFF) * 255f / bb).coerceIn(0f, 255f)

                        val maxC = max(nr, max(ng, nb))
                        val minC = min(nr, min(ng, nb))
                        val chroma = maxC - minC
                        val luma = 0.299f * nr + 0.587f * ng + 0.114f * nb

                        // Pure spotless paper white for low-chroma background >= 238
                        if (luma >= 238f && chroma < 14f) {
                            out[row + x] = 0xFFFFFFFF.toInt()
                            continue
                        }

                        // Non-linear laser-black ink darkening curve for small printed text & table lines
                        val t = ((luma - 34f) / (242f - 34f)).coerceIn(0f, 1f)
                        val darkLuma = t.toDouble().pow(2.75).toFloat() * 255f

                        // Smooth hue-preserving color weight (0 = pure neutral text, 1 = vivid seal or product photo)
                        val colorW = ((chroma - 14f) / 26f).coerceIn(0f, 1f)
                        if (colorW <= 0.01f) {
                            val v = darkLuma.roundToInt().coerceIn(0, 255)
                            out[row + x] = (0xFF shl 24) or (v shl 16) or (v shl 8) or v
                        } else {
                            // Detect true crimson/pink company seal (R >> G & R >> B, with G close to B — NOT warm brown wood!)
                            val isRedSeal = (nr - ng >= 12f) && (nr - nb >= 12f) && (abs(ng - nb) <= 22f)
                            val cr: Float
                            val cg: Float
                            val cb: Float
                            if (isRedSeal) {
                                val sealAmt = ((nr - min(ng, nb)) / 48f).coerceIn(0f, 1f)
                                cr = (nr * (1f - 0.10f * sealAmt)).coerceIn(0f, 255f)
                                cg = (ng * (1f - 0.62f * sealAmt)).coerceIn(0f, 255f)
                                cb = (nb * (1f - 0.62f * sealAmt)).coerceIn(0f, 255f)
                            } else {
                                // Embedded product photo / chart / blue signature: preserve natural color with clean contrast
                                val avg = (nr + ng + nb) / 3f
                                val sat = 1.18f
                                cr = ((avg + (nr - avg) * sat - 128f) * 1.12f + 125f).coerceIn(0f, 255f)
                                cg = ((avg + (ng - avg) * sat - 128f) * 1.12f + 125f).coerceIn(0f, 255f)
                                cb = ((avg + (nb - avg) * sat - 128f) * 1.12f + 125f).coerceIn(0f, 255f)
                            }
                            val fr = (darkLuma + (cr - darkLuma) * colorW).roundToInt().coerceIn(0, 255)
                            val fg = (darkLuma + (cg - darkLuma) * colorW).roundToInt().coerceIn(0, 255)
                            val fb = (darkLuma + (cb - darkLuma) * colorW).roundToInt().coerceIn(0, 255)
                            out[row + x] = (0xFF shl 24) or (fr shl 16) or (fg shl 8) or fb
                        }
                    }
                }
                // Subtle 3x3 Unsharp Mask so 9pt contract strokes look laser-printed crisp
                return applyUnsharpMask3x3(out, w, h, amount = 0.45f)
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

                        val bw = ((norm - 150f) / (215f - 150f) * 255f).roundToInt().coerceIn(0, 255)
                        out[row + x] = (0xFF shl 24) or (bw shl 16) or (bw shl 8) or bw
                    }
                }
            }

            ScanFilter.ERASE_COLOR_INK -> {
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
                        val r = stretchPaperChannel(((px ushr 16) and 0xFF) * 255f / br, low = 12f, high = 236f)
                        val g = stretchPaperChannel(((px ushr 8) and 0xFF) * 255f / bg, low = 12f, high = 236f)
                        val b = stretchPaperChannel((px and 0xFF) * 255f / bb, low = 12f, high = 236f)
                        val idx = row + x
                        lifted[idx] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b

                        val maxC = max(r, max(g, b))
                        val minC = min(r, min(g, b))
                        val chroma = maxC - minC
                        val sat = if (maxC > 0) chroma.toFloat() / maxC.toFloat() else 0f
                        // Erase chromatic red seals & colored pen handwriting while keeping dark neutral text
                        val luma = 0.299f * r + 0.587f * g + 0.114f * b
                        if (chroma >= 24 && sat >= 0.15f && luma > 68f) {
                            inkMask[idx] = true
                        }
                    }
                }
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
                            val px = lifted[idx]
                            val r = (px ushr 16) and 0xFF
                            val g = (px ushr 8) and 0xFF
                            val b = px and 0xFF
                            val luma = 0.299f * r + 0.587f * g + 0.114f * b
                            val t = ((luma - 28f) / (232f - 28f)).coerceIn(0f, 1f)
                            val clean = (t.toDouble().pow(2.4).toFloat() * 255f).roundToInt().coerceIn(0, 255)
                            out[idx] = (0xFF shl 24) or (clean shl 16) or (clean shl 8) or clean
                        }
                    }
                }
            }

            ScanFilter.ORIGINAL -> Unit
        }
        return out
    }

    private fun applyUnsharpMask3x3(src: IntArray, w: Int, h: Int, amount: Float): IntArray {
        val out = IntArray(src.size)
        for (y in 0 until h) {
            val ym = max(0, y - 1) * w
            val y0 = y * w
            val yp = min(h - 1, y + 1) * w
            for (x in 0 until w) {
                val xm = max(0, x - 1)
                val xp = min(w - 1, x + 1)
                val p00 = src[ym + xm]; val p01 = src[ym + x]; val p02 = src[ym + xp]
                val p10 = src[y0 + xm]; val c = src[y0 + x]; val p12 = src[y0 + xp]
                val p20 = src[yp + xm]; val p21 = src[yp + x]; val p22 = src[yp + xp]

                val cr = (c ushr 16) and 0xFF
                val cg = (c ushr 8) and 0xFF
                val cb = c and 0xFF

                val br = (((p00 ushr 16) and 0xFF) + ((p01 ushr 16) and 0xFF) + ((p02 ushr 16) and 0xFF) +
                    ((p10 ushr 16) and 0xFF) + cr + ((p12 ushr 16) and 0xFF) +
                    ((p20 ushr 16) and 0xFF) + ((p21 ushr 16) and 0xFF) + ((p22 ushr 16) and 0xFF)) / 9f
                val bg = (((p00 ushr 8) and 0xFF) + ((p01 ushr 8) and 0xFF) + ((p02 ushr 8) and 0xFF) +
                    ((p10 ushr 8) and 0xFF) + cg + ((p12 ushr 8) and 0xFF) +
                    ((p20 ushr 8) and 0xFF) + ((p21 ushr 8) and 0xFF) + ((p22 ushr 8) and 0xFF)) / 9f
                val bb = ((p00 and 0xFF) + (p01 and 0xFF) + (p02 and 0xFF) +
                    (p10 and 0xFF) + cb + (p12 and 0xFF) +
                    (p20 and 0xFF) + (p21 and 0xFF) + (p22 and 0xFF)) / 9f

                val nr = (cr + amount * (cr - br)).roundToInt().coerceIn(0, 255)
                val ng = (cg + amount * (cg - bg)).roundToInt().coerceIn(0, 255)
                val nb = (cb + amount * (cb - bb)).roundToInt().coerceIn(0, 255)
                out[y0 + x] = (0xFF shl 24) or (nr shl 16) or (ng shl 8) or nb
            }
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
