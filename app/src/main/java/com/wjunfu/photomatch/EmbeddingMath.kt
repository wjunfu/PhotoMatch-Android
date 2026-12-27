package com.wjunfu.photomatch

import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

enum class SearchMode(val label: String, val semanticWeight: Float, val colorWeight: Float) {
    BALANCED("智能综合", 0.78f, 0.22f),
    SHAPE("侧重款式", 0.92f, 0.08f),
    COLOR("侧重颜色", 0.55f, 0.45f)
}

data class NormalizedCropRect(
    val left: Float = 0f,
    val top: Float = 0f,
    val right: Float = 1f,
    val bottom: Float = 1f
) {
    fun isFullFrame(): Boolean =
        left <= 0.01f && top <= 0.01f && right >= 0.99f && bottom >= 0.99f

    fun normalized(): NormalizedCropRect {
        val l = left.coerceIn(0f, 0.95f)
        val t = top.coerceIn(0f, 0.95f)
        val r = right.coerceIn(l + 0.05f, 1f)
        val b = bottom.coerceIn(t + 0.05f, 1f)
        return NormalizedCropRect(l, t, r, b)
    }
}

data class PhotoFeatures(
    val semantic: FloatArray,
    val colorHist: FloatArray
)

data class IndexedPhoto(
    val mediaId: Long,
    val uri: String,
    val displayName: String,
    val bucketName: String,
    val relativePath: String,
    val dateModified: Long,
    val embedding: FloatArray,
    val colorHist: FloatArray = FloatArray(0)
)

data class SearchMatch(
    val photo: IndexedPhoto,
    val score: Float,
    val semanticScore: Float = score,
    val colorScore: Float = 0f
)

data class BucketSummary(
    val name: String,
    val count: Int
)

object EmbeddingMath {

    const val COLOR_HIST_SIZE = 48 // 24 hue + 12 saturation + 12 value

    fun l2Normalize(vec: FloatArray): FloatArray {
        var sumSq = 0.0
        for (v in vec) {
            sumSq += (v * v).toDouble()
        }
        val norm = sqrt(sumSq).toFloat()
        if (norm <= 1e-12f) return FloatArray(vec.size)
        return FloatArray(vec.size) { i -> vec[i] / norm }
    }

    fun blendNormalized(primary: FloatArray, secondary: FloatArray?, primaryWeight: Float = 0.65f): FloatArray {
        if (secondary == null || secondary.size != primary.size) {
            return l2Normalize(primary)
        }
        val p = l2Normalize(primary)
        val s = l2Normalize(secondary)
        val w1 = primaryWeight.coerceIn(0f, 1f)
        val w2 = 1f - w1
        val out = FloatArray(p.size) { i -> p[i] * w1 + s[i] * w2 }
        return l2Normalize(out)
    }

    fun cosineSimilarity(a: FloatArray, b: FloatArray): Float {
        if (a.isEmpty() || a.size != b.size) return 0f
        var dot = 0.0
        var normA = 0.0
        var normB = 0.0
        for (i in a.indices) {
            val av = a[i].toDouble()
            val bv = b[i].toDouble()
            dot += av * bv
            normA += av * av
            normB += bv * bv
        }
        val denom = sqrt(normA * normB)
        if (denom <= 1e-12) return 0f
        return (dot / denom).toFloat().coerceIn(-1f, 1f)
    }

    /**
     * Pure-Kotlin center-weighted 48-bin HSV histogram (24 Hue + 12 Sat + 12 Val)
     * from ARGB_8888 pixels. Center 60% of the frame gets 2.5x weight so background
     * walls/borders interfere less with product color matching.
     */
    fun computeHsvHistogram(argbPixels: IntArray, width: Int, height: Int): FloatArray {
        if (argbPixels.isEmpty() || width <= 0 || height <= 0) return FloatArray(COLOR_HIST_SIZE)
        val hist = FloatArray(COLOR_HIST_SIZE)
        val step = max(1, min(width, height) / 48)
        val xMin = (width * 0.2f).toInt()
        val xMax = (width * 0.8f).toInt()
        val yMin = (height * 0.2f).toInt()
        val yMax = (height * 0.8f).toInt()

        var y = 0
        while (y < height) {
            val rowOffset = y * width
            var x = 0
            while (x < width) {
                val idx = rowOffset + x
                if (idx >= argbPixels.size) break
                val px = argbPixels[idx]
                val r = ((px ushr 16) and 0xFF) / 255f
                val g = ((px ushr 8) and 0xFF) / 255f
                val b = (px and 0xFF) / 255f

                val maxC = max(r, max(g, b))
                val minC = min(r, min(g, b))
                val delta = maxC - minC

                val hue = when {
                    delta <= 1e-6f -> 0f
                    maxC == r -> 60f * (((g - b) / delta) % 6f)
                    maxC == g -> 60f * (((b - r) / delta) + 2f)
                    else -> 60f * (((r - g) / delta) + 4f)
                }.let { if (it < 0f) it + 360f else it }

                val sat = if (maxC <= 1e-6f) 0f else delta / maxC
                val v = maxC

                val weight = if (x in xMin..xMax && y in yMin..yMax) 2.5f else 1.0f
                // Circular linear interpolation across adjacent hue bins + strong hue weight for saturated pixels.
                val huePos = (hue / 360f) * 24f
                val h0 = huePos.toInt().coerceIn(0, 23)
                val h1 = (h0 + 1) % 24
                val frac = huePos - h0
                val hueWeight = weight * (2.2f * sat)
                hist[h0] += hueWeight * (1f - frac)
                hist[h1] += hueWeight * frac

                val sBin = (sat * 12f).toInt().coerceIn(0, 11)
                val vBin = (v * 12f).toInt().coerceIn(0, 11)
                hist[24 + sBin] += weight * 0.7f
                hist[36 + vBin] += weight * 0.7f

                x += step
            }
            y += step
        }
        return l2Normalize(hist)
    }

    fun toByteArray(vec: FloatArray): ByteArray {
        val buf = ByteBuffer.allocate(vec.size * 4).order(ByteOrder.LITTLE_ENDIAN)
        for (v in vec) {
            buf.putFloat(v)
        }
        return buf.array()
    }

    fun fromByteArray(bytes: ByteArray): FloatArray {
        if (bytes.size % 4 != 0) return FloatArray(0)
        val count = bytes.size / 4
        val buf = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
        return FloatArray(count) { buf.getFloat() }
    }

    fun rankTopK(
        query: FloatArray,
        candidates: List<IndexedPhoto>,
        topK: Int = 30,
        minScore: Float = 0.25f,
        queryColor: FloatArray = FloatArray(0),
        mode: SearchMode = SearchMode.BALANCED,
        excludeMediaId: Long? = null
    ): List<SearchMatch> {
        if (query.isEmpty() || candidates.isEmpty() || topK <= 0) return emptyList()
        val qNorm = l2Normalize(query)
        val qColorNorm = if (queryColor.isNotEmpty()) l2Normalize(queryColor) else FloatArray(0)
        val matches = ArrayList<SearchMatch>(candidates.size)

        for (item in candidates) {
            if (excludeMediaId != null && item.mediaId == excludeMediaId) continue
            if (item.embedding.size != qNorm.size) continue
            val sem = cosineSimilarity(qNorm, item.embedding)
            val hasColor = qColorNorm.isNotEmpty() && item.colorHist.size == qColorNorm.size
            val col = if (hasColor) cosineSimilarity(qColorNorm, item.colorHist) else 0f
            val finalScore = if (hasColor) {
                (sem * mode.semanticWeight + col * mode.colorWeight).coerceIn(0f, 1f)
            } else {
                sem.coerceIn(0f, 1f)
            }
            if (finalScore >= minScore) {
                matches.add(
                    SearchMatch(
                        photo = item,
                        score = finalScore,
                        semanticScore = sem,
                        colorScore = col
                    )
                )
            }
        }
        matches.sortByDescending { it.score }
        return if (matches.size > topK) matches.subList(0, topK) else matches
    }

    /**
     * Compares two semantic version strings (e.g. "v1.2.0" vs "1.1.0").
     * Returns > 0 if remote > current, 0 if equal, < 0 if remote < current.
     */
    fun compareSemVer(remote: String, current: String): Int {
        fun parse(s: String): List<Int> = s.trim()
            .removePrefix("v")
            .removePrefix("V")
            .substringBefore("-")
            .split(".")
            .map { it.toIntOrNull() ?: 0 }

        val r = parse(remote)
        val c = parse(current)
        val len = max(r.size, c.size)
        for (i in 0 until len) {
            val rv = r.getOrElse(i) { 0 }
            val cv = c.getOrElse(i) { 0 }
            if (rv != cv) return rv.compareTo(cv)
        }
        return 0
    }
}
