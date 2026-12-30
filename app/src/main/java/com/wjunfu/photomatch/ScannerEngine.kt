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
        val maxSide = 256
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
     * Robust multi-threshold pure-pixel document quad detector (100% JVM unit-testable):
     * 1) Neutral-paper whiteness score (`luma - 0.35 * chroma`) suppresses colored desks
     * 2) Tests multiple adaptive thresholds around Otsu so uneven desk lamp glare or corner shadows
     *    never fool single-threshold segmentation
     * 3) Morphological Opening (kills granite desk speckles) + Closing (fills dark ink/seals inside paper)
     * 4) Evaluates both extreme-corner quad and robust 4-edge line-intersection quad, scoring by
     *    `rectangularity^2 * (0.45 * avgSobelEdge + 0.55 * minSobelEdge)`
     * 5) Applies a subtle 0.6% clean inward inset so zero dark desk sliver leaks into flattened scans
     */
    fun detectDocumentQuadFromPixels(argb: IntArray, w: Int, h: Int): DocQuad {
        val total = w * h
        if (w < 16 || h < 16 || argb.size < total) return DocQuad()

        val score = IntArray(total)
        val hist = IntArray(256)
        for (i in 0 until total) {
            val px = argb[i]
            val r = (px ushr 16) and 0xFF
            val g = (px ushr 8) and 0xFF
            val b = px and 0xFF
            val y = (77 * r + 150 * g + 29 * b) ushr 8
            val chroma = max(r, max(g, b)) - min(r, min(g, b))
            val s = (y - (chroma * 0.35f).toInt()).coerceIn(0, 255)
            score[i] = s
            hist[s]++
        }

        // Sobel gradient magnitude for scoring how sharply each candidate quad aligns with real paper edges
        val grad = FloatArray(total)
        for (y in 1 until h - 1) {
            val ym = (y - 1) * w
            val y0 = y * w
            val yp = (y + 1) * w
            for (x in 1 until w - 1) {
                val gx = -score[ym + x - 1] + score[ym + x + 1] -
                    2 * score[y0 + x - 1] + 2 * score[y0 + x + 1] -
                    score[yp + x - 1] + score[yp + x + 1]
                val gy = -score[ym + x - 1] - 2 * score[ym + x] - score[ym + x + 1] +
                    score[yp + x - 1] + 2 * score[yp + x] + score[yp + x + 1]
                grad[y0 + x] = min(255f, (hypot(gx.toDouble(), gy.toDouble()) * 0.25).toFloat())
            }
        }

        // Otsu threshold on neutral-paper score (use plateau midpoint so gaps pick the true center!)
        var sumAll = 0.0
        for (t in 0..255) sumAll += t * hist[t]
        var sumB = 0.0
        var wB = 0
        var bestVar = -1.0
        var otsuStart = 128
        var otsuEnd = 128
        var p85 = 210
        var cum = 0
        val target85 = (total * 0.85).toInt()
        for (t in 0..255) {
            cum += hist[t]
            if (cum >= target85 && p85 == 210 && t > 60) p85 = t
            wB += hist[t]
            if (wB == 0) continue
            val wF = total - wB
            if (wF == 0) break
            sumB += t * hist[t]
            val mB = sumB / wB
            val mF = (sumAll - sumB) / wF
            val diff = mB - mF
            val between = wB.toDouble() * wF.toDouble() * diff * diff
            if (between > bestVar + 1e-6) {
                bestVar = between
                otsuStart = t
                otsuEnd = t
            } else if (bestVar > 0.0 && abs(between - bestVar) <= 1e-6) {
                otsuEnd = t
            }
        }
        val otsu = (otsuStart + otsuEnd) / 2

        var borderSum = 0L
        var borderCount = 0
        for (x in 0 until w) {
            borderSum += score[x] + score[(h - 1) * w + x]
            borderCount += 2
        }
        for (y in 0 until h) {
            borderSum += score[y * w] + score[y * w + (w - 1)]
            borderCount += 2
        }
        val borderMean = (borderSum / max(1, borderCount)).toInt()
        val paperIsBright = borderMean < otsu + 24

        val thresholds = linkedSetOf(
            (otsu - 10).coerceIn(80, 220),
            otsu.coerceIn(80, 220),
            (otsu + 16).coerceIn(80, 225),
            ((otsu + p85) / 2).coerceIn(90, 225),
            (p85 - 32).coerceIn(95, 225)
        )
        if (paperIsBright && borderMean < 150) {
            thresholds.add((borderMean + 40).coerceIn(85, 220))
        }

        val invW = 1f / (w - 1).toFloat()
        val invH = 1f / (h - 1).toFloat()
        val minAreaPx = (total * 0.06f).toInt()
        val maxAreaPx = (total * 0.97f).toInt()

        var bestQuad: DocQuad? = null
        var bestFinalScore = -1.0

        val visited = BooleanArray(total)
        val queue = IntArray(total)
        val compMask = BooleanArray(total)

        for (thresh in thresholds) {
            var mask = BooleanArray(total) { i ->
                if (paperIsBright) score[i] >= thresh else score[i] <= thresh
            }
            // Morphological Opening (kills bright granite speckles) + Closing (fills ink/photos inside paper)
            mask = morphDilate(morphErode(mask, w, h), w, h)
            mask = morphErode(morphDilate(mask, w, h), w, h)

            visited.fill(false)
            var bestComp: IntArray? = null
            var bestSize = 0
            for (start in 0 until total) {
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
                if (tail in minAreaPx..maxAreaPx && tail > bestSize) {
                    bestSize = tail
                    bestComp = queue.copyOf(tail)
                }
            }
            val comp = bestComp ?: continue

            compMask.fill(false)
            var tlIdx = comp[0]; var minSum = Int.MAX_VALUE
            var brIdx = comp[0]; var maxSum = Int.MIN_VALUE
            var trIdx = comp[0]; var maxDiff = Int.MIN_VALUE
            var blIdx = comp[0]; var minDiff = Int.MAX_VALUE
            var minX = w; var maxX = 0; var minY = h; var maxY = 0

            for (idx in comp) {
                compMask[idx] = true
                val x = idx % w
                val y = idx / w
                if (x < minX) minX = x; if (x > maxX) maxX = x
                if (y < minY) minY = y; if (y > maxY) maxY = y
                val s = x + y
                val d = x - y
                if (s < minSum) { minSum = s; tlIdx = idx }
                if (s > maxSum) { maxSum = s; brIdx = idx }
                if (d > maxDiff) { maxDiff = d; trIdx = idx }
                if (d < minDiff) { minDiff = d; blIdx = idx }
            }

            val candidates = ArrayList<Array<FloatArray>>(2)
            // Candidate A: Extreme 4 corners
            candidates.add(
                arrayOf(
                    floatArrayOf((tlIdx % w).toFloat(), (tlIdx / w).toFloat()),
                    floatArrayOf((trIdx % w).toFloat(), (trIdx / w).toFloat()),
                    floatArrayOf((brIdx % w).toFloat(), (brIdx / w).toFloat()),
                    floatArrayOf((blIdx % w).toFloat(), (blIdx / w).toFloat())
                )
            )

            // Candidate B: Robust 4-side trimmed line-intersection (immune to thumb smudges / corner nicks)
            val lineCand = fitQuadByEdgeLines(compMask, w, h, minX, maxX, minY, maxY)
            if (lineCand != null) candidates.add(lineCand)

            for (pts in candidates) {
                val inBounds = pts.all { p -> p[0] >= -3f && p[0] <= w + 3f && p[1] >= -3f && p[1] <= h + 3f }
                if (!inBounds) continue
                val normQuad = DocQuad(
                    tl = Point2F(pts[0][0] * invW, pts[0][1] * invH),
                    tr = Point2F(pts[1][0] * invW, pts[1][1] * invH),
                    br = Point2F(pts[2][0] * invW, pts[2][1] * invH),
                    bl = Point2F(pts[3][0] * invW, pts[3][1] * invH)
                ).clamped()
                if (!normQuad.isConvex()) continue
                val areaNorm = normQuad.area()
                if (areaNorm !in 0.06f..0.97f) continue

                val qaPx = areaNorm * total
                val rectScore = min(1.0, bestSize / qaPx.toDouble()) * min(1.0, qaPx.toDouble() / bestSize)
                if (rectScore < 0.72) continue

                val e0 = sampleEdgeGradient(grad, w, h, pts[0], pts[1])
                val e1 = sampleEdgeGradient(grad, w, h, pts[1], pts[2])
                val e2 = sampleEdgeGradient(grad, w, h, pts[2], pts[3])
                val e3 = sampleEdgeGradient(grad, w, h, pts[3], pts[0])
                val avgE = (e0 + e1 + e2 + e3) * 0.25
                val minE = min(min(e0, e1), min(e2, e3))
                val areaWeight = kotlin.math.sqrt(areaNorm.toDouble().coerceIn(0.06, 0.90))
                val finalScore = rectScore * rectScore * (6.0 + 0.45 * avgE + 0.55 * minE) * areaWeight
                if (finalScore > bestFinalScore) {
                    bestFinalScore = finalScore
                    bestQuad = normQuad
                }
            }
        }

        return bestQuad?.let { insetQuad(it, 0.006f) } ?: DocQuad()
    }

    private fun insetQuad(q: DocQuad, frac: Float): DocQuad {
        val cx = (q.tl.x + q.tr.x + q.br.x + q.bl.x) * 0.25f
        val cy = (q.tl.y + q.tr.y + q.br.y + q.bl.y) * 0.25f
        fun pull(p: Point2F) = Point2F(p.x + (cx - p.x) * frac, p.y + (cy - p.y) * frac)
        return DocQuad(pull(q.tl), pull(q.tr), pull(q.br), pull(q.bl)).clamped()
    }

    private fun morphErode(m: BooleanArray, w: Int, h: Int): BooleanArray {
        val o = BooleanArray(w * h)
        for (y in 1 until h - 1) {
            val r = y * w
            for (x in 1 until w - 1) {
                o[r + x] = m[r + x] && m[r + x - 1] && m[r + x + 1] && m[r - w + x] && m[r + w + x]
            }
        }
        return o
    }

    private fun morphDilate(m: BooleanArray, w: Int, h: Int): BooleanArray {
        val o = BooleanArray(w * h)
        for (y in 0 until h) {
            val r = y * w
            for (x in 0 until w) {
                var v = m[r + x]
                if (!v && x > 0) v = m[r + x - 1]
                if (!v && x + 1 < w) v = m[r + x + 1]
                if (!v && y > 0) v = m[r - w + x]
                if (!v && y + 1 < h) v = m[r + w + x]
                o[r + x] = v
            }
        }
        return o
    }

    private fun fitQuadByEdgeLines(
        compMask: BooleanArray,
        w: Int,
        h: Int,
        minX: Int,
        maxX: Int,
        minY: Int,
        maxY: Int
    ): Array<FloatArray>? {
        val bw = maxX - minX
        val bh = maxY - minY
        if (bw < 16 || bh < 16) return null
        val padX = max(3, (bw * 0.14f).roundToInt())
        val padY = max(3, (bh * 0.14f).roundToInt())

        val topX = DoubleArray(w); val topY = DoubleArray(w); var topN = 0
        val botX = DoubleArray(w); val botY = DoubleArray(w); var botN = 0
        for (x in (minX + padX)..(maxX - padX)) {
            var fy = -1; var ly = -1
            for (y in minY..maxY) {
                if (compMask[y * w + x]) {
                    if (fy < 0) fy = y
                    ly = y
                }
            }
            if (fy >= 0 && ly - fy > 10) {
                topX[topN] = x.toDouble(); topY[topN] = fy.toDouble(); topN++
                botX[botN] = x.toDouble(); botY[botN] = ly.toDouble(); botN++
            }
        }

        val leftY = DoubleArray(h); val leftX = DoubleArray(h); var leftN = 0
        val rightY = DoubleArray(h); val rightX = DoubleArray(h); var rightN = 0
        for (y in (minY + padY)..(maxY - padY)) {
            var fx = -1; var lx = -1
            for (x in minX..maxX) {
                if (compMask[y * w + x]) {
                    if (fx < 0) fx = x
                    lx = x
                }
            }
            if (fx >= 0 && lx - fx > 10) {
                leftY[leftN] = y.toDouble(); leftX[leftN] = fx.toDouble(); leftN++
                rightY[rightN] = y.toDouble(); rightX[rightN] = lx.toDouble(); rightN++
            }
        }
        if (topN < 6 || botN < 6 || leftN < 6 || rightN < 6) return null

        val topL = fitLineRobust(topX, topY, topN)
        val botL = fitLineRobust(botX, botY, botN)
        val leftL = fitLineRobust(leftY, leftX, leftN)
        val rightL = fitLineRobust(rightY, rightX, rightN)

        return arrayOf(
            intersectHV(topL, leftL),
            intersectHV(topL, rightL),
            intersectHV(botL, rightL),
            intersectHV(botL, leftL)
        )
    }

    private fun fitLineRobust(xs: DoubleArray, ys: DoubleArray, n: Int): DoubleArray {
        val active = BooleanArray(n) { true }
        var a = 0.0
        var b = 0.0
        for (iter in 0 until 3) {
            var sx = 0.0; var sy = 0.0; var sxx = 0.0; var sxy = 0.0; var cnt = 0
            for (i in 0 until n) {
                if (!active[i]) continue
                sx += xs[i]; sy += ys[i]; sxx += xs[i] * xs[i]; sxy += xs[i] * ys[i]; cnt++
            }
            if (cnt < 2) break
            val denom = cnt * sxx - sx * sx
            if (abs(denom) < 1e-6) {
                a = 0.0; b = sy / cnt
            } else {
                a = (cnt * sxy - sx * sy) / denom
                b = (sy - a * sx) / cnt
            }
            val errs = DoubleArray(n) { i -> abs(ys[i] - (a * xs[i] + b)) }
            val sorted = errs.sortedArray()
            val cut = max(1.8, sorted[(n * 0.65).toInt().coerceIn(0, n - 1)] * 1.4)
            var kept = 0
            for (i in 0 until n) {
                active[i] = errs[i] <= cut
                if (active[i]) kept++
            }
            if (kept < 2) break
        }
        return doubleArrayOf(a, b)
    }

    private fun intersectHV(hLine: DoubleArray, vLine: DoubleArray): FloatArray {
        val aH = hLine[0]; val bH = hLine[1]
        val aV = vLine[0]; val bV = vLine[1]
        val denom = 1.0 - aV * aH
        if (abs(denom) < 1e-6) return floatArrayOf(bV.toFloat(), bH.toFloat())
        val x = (aV * bH + bV) / denom
        val y = aH * x + bH
        return floatArrayOf(x.toFloat(), y.toFloat())
    }

    private fun sampleEdgeGradient(grad: FloatArray, w: Int, h: Int, p1: FloatArray, p2: FloatArray): Double {
        val steps = 26
        var sum = 0.0
        var cnt = 0
        for (k in 3..(steps - 3)) {
            val t = k.toFloat() / steps.toFloat()
            val x = (p1[0] + (p2[0] - p1[0]) * t).roundToInt()
            val y = (p1[1] + (p2[1] - p1[1]) * t).roundToInt()
            var best = 0f
            for (dy in -2..2) {
                val ny = (y + dy).coerceIn(0, h - 1)
                val row = ny * w
                for (dx in -2..2) {
                    val nx = (x + dx).coerceIn(0, w - 1)
                    val g = grad[row + nx]
                    if (g > best) best = g
                }
            }
            sum += best
            cnt++
        }
        return sum / max(1, cnt)
    }

    /**
     * Perspective homography correction (flattens skewed document into a crisp rectangle)
     * using Skia's native `Matrix.setPolyToPoly`, followed by residual dark-edge auto-trim.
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
        return trimResidualDarkBorder(out)
    }

    /**
     * Automatically trims up to 2.5% dark desk rim on any edge after perspective warp
     * so flattened contracts have spotless edge-to-edge white paper.
     */
    private fun trimResidualDarkBorder(bmp: Bitmap): Bitmap {
        val w = bmp.width
        val h = bmp.height
        if (w < 120 || h < 120) return bmp
        val maxTrimX = (w * 0.028f).roundToInt().coerceAtLeast(2)
        val maxTrimY = (h * 0.028f).roundToInt().coerceAtLeast(2)

        fun rowMeanLuma(y: Int): Int {
            var sum = 0L; var cnt = 0
            val step = max(1, w / 48)
            var x = maxTrimX
            while (x < w - maxTrimX) {
                val p = bmp.getPixel(x, y)
                sum += (77 * ((p ushr 16) and 0xFF) + 150 * ((p ushr 8) and 0xFF) + 29 * (p and 0xFF)) ushr 8
                cnt++
                x += step
            }
            return (sum / max(1, cnt)).toInt()
        }
        fun colMeanLuma(x: Int): Int {
            var sum = 0L; var cnt = 0
            val step = max(1, h / 48)
            var y = maxTrimY
            while (y < h - maxTrimY) {
                val p = bmp.getPixel(x, y)
                sum += (77 * ((p ushr 16) and 0xFF) + 150 * ((p ushr 8) and 0xFF) + 29 * (p and 0xFF)) ushr 8
                cnt++
                y += step
            }
            return (sum / max(1, cnt)).toInt()
        }

        val innerLuma = (rowMeanLuma(h / 4) + rowMeanLuma(h / 2) + rowMeanLuma(3 * h / 4)) / 3
        val darkCut = (innerLuma - 38).coerceIn(70, 155)

        var top = 0; while (top < maxTrimY && rowMeanLuma(top) < darkCut) top++
        var bot = 0; while (bot < maxTrimY && rowMeanLuma(h - 1 - bot) < darkCut) bot++
        var left = 0; while (left < maxTrimX && colMeanLuma(left) < darkCut) left++
        var right = 0; while (right < maxTrimX && colMeanLuma(w - 1 - right) < darkCut) right++

        if (top == 0 && bot == 0 && left == 0 && right == 0) return bmp
        val nw = (w - left - right).coerceAtLeast(64)
        val nh = (h - top - bot).coerceAtLeast(64)
        val cropped = Bitmap.createBitmap(bmp, left, top, nw, nh)
        bmp.recycle()
        return cropped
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

        // Step 1: Dual-scale neutral-paper illumination envelope (fine kills sharp phone/hand shadows;
        // broad kills uneven overhead lamp falloff; excludes chromatic product photos & red seals so
        // embedded furniture pictures never get washed out to white!)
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
                var foundNeutral = false
                var y = y0
                while (y < y1) {
                    val row = y * w
                    var x = x0
                    while (x < x1) {
                        val px = src[row + x]
                        val r = (px ushr 16) and 0xFF
                        val g = (px ushr 8) and 0xFF
                        val b = px and 0xFF
                        val mx = max(r, max(g, b))
                        val mn = min(r, min(g, b))
                        // Only sample neutral paper pixels (ignore colorful product photos / red seals)
                        if (mx > 0 && (mx - mn) * 100 <= mx * 20) {
                            foundNeutral = true
                            if (r > maxR) maxR = r
                            if (g > maxG) maxG = g
                            if (b > maxB) maxB = b
                        }
                        x += max(1, ds / 3)
                    }
                    y += max(1, ds / 3)
                }
                val idx = by * sw + bx
                if (foundNeutral) {
                    bgR[idx] = maxR.toFloat()
                    bgG[idx] = maxG.toFloat()
                    bgB[idx] = maxB.toFloat()
                } else {
                    // Chromatic block (embedded photo/seal): leave low so surrounding white paper dilates cleanly across it
                    bgR[idx] = 40f
                    bgG[idx] = 40f
                    bgB[idx] = 40f
                }
            }
        }
        val broadR = bgR.copyOf(); val broadG = bgG.copyOf(); val broadB = bgB.copyOf()
        // Fine local envelope (radius 2) catches steep phone shadow edges tightly
        dilateMaxSeparable(bgR, sw, sh, radius = 2)
        dilateMaxSeparable(bgG, sw, sh, radius = 2)
        dilateMaxSeparable(bgB, sw, sh, radius = 2)
        boxBlurSeparable(bgR, sw, sh, radius = 2)
        boxBlurSeparable(bgG, sw, sh, radius = 2)
        boxBlurSeparable(bgB, sw, sh, radius = 2)
        // Broad envelope (radius 8) bridges across large embedded photos & bold logos smoothly
        dilateMaxSeparable(broadR, sw, sh, radius = 8)
        dilateMaxSeparable(broadG, sw, sh, radius = 8)
        dilateMaxSeparable(broadB, sw, sh, radius = 8)
        boxBlurSeparable(broadR, sw, sh, radius = 6)
        boxBlurSeparable(broadG, sw, sh, radius = 6)
        boxBlurSeparable(broadB, sw, sh, radius = 6)
        for (i in bgR.indices) {
            if (bgR[i] < 60f && bgG[i] < 60f && bgB[i] < 60f) {
                bgR[i] = max(60f, broadR[i])
                bgG[i] = max(60f, broadG[i])
                bgB[i] = max(60f, broadB[i])
            } else {
                bgR[i] = max(bgR[i], broadR[i] * 0.86f) * 0.65f + broadR[i] * 0.35f
                bgG[i] = max(bgG[i], broadG[i] * 0.86f) * 0.65f + broadG[i] * 0.35f
                bgB[i] = max(bgB[i], broadB[i] * 0.86f) * 0.65f + broadB[i] * 0.35f
            }
        }

        val out = IntArray(n)
        when (filter) {
            ScanFilter.HD_CONTRACT -> {
                // Quick paper-white calibration so slightly dim/yellow normalized paper snaps cleanly to pure 255 white
                val lumaHist = IntArray(256)
                val sampleStep = max(1, min(w, h) / 64)
                var sy = 0
                while (sy < h) {
                    val row = sy * w
                    val fy = (sy.toFloat() / ds).coerceIn(0f, (sh - 1).toFloat())
                    val y0 = fy.toInt(); val y1 = min(sh - 1, y0 + 1); val ty = fy - y0
                    var sx = 0
                    while (sx < w) {
                        val fx = (sx.toFloat() / ds).coerceIn(0f, (sw - 1).toFloat())
                        val x0 = fx.toInt(); val x1 = min(sw - 1, x0 + 1); val tx = fx - x0
                        val br = bilerp(bgR, sw, x0, y0, x1, y1, tx, ty).coerceAtLeast(48f)
                        val bg = bilerp(bgG, sw, x0, y0, x1, y1, tx, ty).coerceAtLeast(48f)
                        val bb = bilerp(bgB, sw, x0, y0, x1, y1, tx, ty).coerceAtLeast(48f)
                        val px = src[row + sx]
                        val nr = (((px ushr 16) and 0xFF) * 255f / br).coerceIn(0f, 255f)
                        val ng = (((px ushr 8) and 0xFF) * 255f / bg).coerceIn(0f, 255f)
                        val nb = ((px and 0xFF) * 255f / bb).coerceIn(0f, 255f)
                        val lum = (0.299f * nr + 0.587f * ng + 0.114f * nb).toInt().coerceIn(0, 255)
                        lumaHist[lum]++
                        sx += sampleStep
                    }
                    sy += sampleStep
                }
                val totalSamp = lumaHist.sum().coerceAtLeast(1)
                var acc = 0
                var paperWhite = 244f
                val targetP85 = (totalSamp * 0.85f).toInt()
                for (v in 0..255) {
                    acc += lumaHist[v]
                    if (acc >= targetP85) {
                        paperWhite = v.toFloat().coerceIn(232f, 248f)
                        break
                    }
                }
                val pureWhiteCut = (paperWhite - 4f).coerceIn(232f, 244f)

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

                        // Spotless scanner-grade pure paper white for neutral background (preserves thin table lines!)
                        if (luma >= pureWhiteCut && chroma < 11f) {
                            out[row + x] = 0xFFFFFFFF.toInt()
                            continue
                        }

                        // Laser-black small-text darkening curve anchored at calibrated paperWhite
                        val t = ((luma - 32f) / max(120f, paperWhite - 32f)).coerceIn(0f, 1f)
                        val darkLuma = t.toDouble().pow(3.10).toFloat() * 255f

                        // True crimson/pink company seal ONLY: R >> G and G close to B (excludes warm brown/tan wood photos!)
                        val gbDiff = max(0f, ng - nb)
                        val isRedSeal = (nr - ng >= 10f) && (nr - nb >= 12f) &&
                            ((nr - ng) >= 1.85f * gbDiff) && (ng - nb <= 14f)

                        // Smooth hue-preserving color weight (lower threshold for faint red seals, stricter for neutral paper)
                        val colorW = if (isRedSeal) {
                            ((chroma - 9f) / 18f).coerceIn(0f, 1f)
                        } else {
                            ((chroma - 14f) / 24f).coerceIn(0f, 1f)
                        }
                        if (colorW <= 0.01f) {
                            val v = darkLuma.roundToInt().coerceIn(0, 255)
                            out[row + x] = (0xFF shl 24) or (v shl 16) or (v shl 8) or v
                        } else {
                            val cr: Float
                            val cg: Float
                            val cb: Float
                            if (isRedSeal) {
                                val sealAmt = ((nr - min(ng, nb)) / 38f).coerceIn(0f, 1f)
                                cr = (nr * (1f - 0.06f * sealAmt)).coerceIn(0f, 255f)
                                cg = (ng * (1f - 0.68f * sealAmt)).coerceIn(0f, 255f)
                                cb = (nb * (1f - 0.68f * sealAmt)).coerceIn(0f, 255f)
                            } else {
                                // Embedded wood/furniture product photo or blue ink signature: natural vivid color
                                val avg = (nr + ng + nb) / 3f
                                val sat = 1.16f
                                cr = ((avg + (nr - avg) * sat - 128f) * 1.10f + 126f).coerceIn(0f, 255f)
                                cg = ((avg + (ng - avg) * sat - 128f) * 1.10f + 126f).coerceIn(0f, 255f)
                                cb = ((avg + (nb - avg) * sat - 128f) * 1.10f + 126f).coerceIn(0f, 255f)
                            }
                            val fr = (darkLuma + (cr - darkLuma) * colorW).roundToInt().coerceIn(0, 255)
                            val fg = (darkLuma + (cg - darkLuma) * colorW).roundToInt().coerceIn(0, 255)
                            val fb = (darkLuma + (cb - darkLuma) * colorW).roundToInt().coerceIn(0, 255)
                            out[row + x] = (0xFF shl 24) or (fr shl 16) or (fg shl 8) or fb
                        }
                    }
                }
                // Crisp 3x3 Unsharp Mask so fine 9pt strokes read like a flatbed scanner
                return applyUnsharpMask3x3(out, w, h, amount = 0.55f)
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

                        val bw = ((norm - 146f) / (212f - 146f) * 255f).roundToInt().coerceIn(0, 255)
                        out[row + x] = (0xFF shl 24) or (bw shl 16) or (bw shl 8) or bw
                    }
                }
                return applyUnsharpMask3x3(out, w, h, amount = 0.40f)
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
