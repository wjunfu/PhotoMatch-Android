package com.wjunfu.photomatch

import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

enum class SearchMode(val label: String, val semanticWeight: Float, val colorWeight: Float) {
    BALANCED("智能综合", 0.86f, 0.14f),
    SHAPE("侧重款式", 0.94f, 0.06f),
    COLOR("侧重颜色", 0.58f, 0.42f)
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

/**
 * Spatial local descriptors extracted from DINOv2 patch tokens (8x8 = 64 regions)
 * with foreground salience weights for AMES/ELViS-style Stage-2 local re-ranking.
 */
data class PatchSet(
    val patches: Array<FloatArray>,
    val weights: FloatArray
)

data class PhotoFeatures(
    val semantic: FloatArray,
    val colorHist: FloatArray,
    val flippedSemantic: FloatArray? = null,
    val localPatches: PatchSet? = null,
    val flippedLocalPatches: PatchSet? = null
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
    val colorScore: Float = 0f,
    val localScore: Float = -1f,
    val isReranked: Boolean = false
)

data class BucketSummary(
    val name: String,
    val count: Int
)

object EmbeddingMath {

    const val COLOR_HIST_SIZE = 48 // 24 hue + 12 saturation + 12 value
    const val DINO_TOKENS = 257    // 1 CLS + 16x16 patches
    const val DINO_DIM = 384
    const val DINO_GLOBAL_DIM = DINO_DIM * 2 // 768 = [CLS || SalientPatchPool]

    // Precomputed gentle Gaussian center prior over 16x16 patch grid.
    private val CENTER_PRIOR_16X16 = FloatArray(256) { idx ->
        val r = (idx / 16 - 7.5f) / 7.5f
        val c = (idx % 16 - 7.5f) / 7.5f
        (0.55 + 0.45 * exp(-(r * r + c * c) * 1.35)).toFloat()
    }

    fun l2Normalize(vec: FloatArray): FloatArray {
        var sumSq = 0.0
        for (v in vec) {
            sumSq += (v * v).toDouble()
        }
        val norm = sqrt(sumSq).toFloat()
        if (norm <= 1e-12f) return FloatArray(vec.size)
        return FloatArray(vec.size) { i -> vec[i] / norm }
    }

    fun l2NormalizeSlice(buf: FloatArray, offset: Int, length: Int): FloatArray {
        var sumSq = 0.0
        for (i in 0 until length) {
            val v = buf[offset + i].toDouble()
            sumSq += v * v
        }
        val norm = sqrt(sumSq).toFloat()
        if (norm <= 1e-12f) return FloatArray(length)
        return FloatArray(length) { i -> buf[offset + i] / norm }
    }

    fun dotProduct(a: FloatArray, b: FloatArray): Float {
        val len = min(a.size, b.size)
        var dot = 0.0
        for (i in 0 until len) {
            dot += a[i].toDouble() * b[i].toDouble()
        }
        return dot.toFloat()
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
     * Extracts from DINOv2 `last_hidden_state` [257, 384]:
     * 1) 768-d fused global descriptor: `[sqrt(0.60)*L2(CLS) || sqrt(0.40)*L2(SalientPatchPool)]`
     *    where patch salience = `centerPrior * max(0.05, cos(patch, CLS))^2` so foreground
     *    products (furniture, clothing, objects) dominate over uniform walls/backgrounds.
     * 2) Optional 8x8 (64-region) spatial PatchSet for Stage-2 AMES/ELViS-style local re-ranking.
     */
    fun extractDinoFeatures(
        flatTokens: FloatArray,
        numTokens: Int = DINO_TOKENS,
        dim: Int = DINO_DIM,
        buildLocalPatches: Boolean = false
    ): Pair<FloatArray, PatchSet?> {
        require(flatTokens.size >= numTokens * dim && numTokens >= 2) {
            "Unexpected DINOv2 token tensor size: ${flatTokens.size}"
        }
        val cls = l2NormalizeSlice(flatTokens, 0, dim)
        val patchCount = numTokens - 1
        val patchPool = FloatArray(dim)
        val patchNorms = if (buildLocalPatches && patchCount == 256) Array(256) { FloatArray(0) } else null
        val patchWeights = if (buildLocalPatches && patchCount == 256) FloatArray(256) else null

        var weightSum = 0f
        for (p in 0 until patchCount) {
            val pVec = l2NormalizeSlice(flatTokens, (p + 1) * dim, dim)
            val clsAlign = max(0.05f, dotProduct(pVec, cls))
            val spatialPrior = if (patchCount == 256) CENTER_PRIOR_16X16[p] else 1.0f
            val w = spatialPrior * clsAlign * clsAlign
            weightSum += w
            for (d in 0 until dim) {
                patchPool[d] += pVec[d] * w
            }
            if (patchNorms != null && patchWeights != null) {
                patchNorms[p] = pVec
                patchWeights[p] = w
            }
        }
        val patchDesc = if (weightSum > 1e-9f) l2Normalize(patchPool) else cls

        // Concatenate weighted [CLS || SalientPatchPool] into 768-d unit vector so cosine
        // equals 0.60 * cos(CLS) + 0.40 * cos(SalientPatchPool).
        val clsScale = sqrt(0.60f)
        val patchScale = sqrt(0.40f)
        val global = FloatArray(dim * 2)
        for (d in 0 until dim) {
            global[d] = cls[d] * clsScale
            global[dim + d] = patchDesc[d] * patchScale
        }
        val globalNorm = l2Normalize(global)

        val localSet = if (patchNorms != null && patchWeights != null) {
            // Pool 16x16 -> 8x8 (64 robust local regions) weighted by child salience.
            val pooled = Array(64) { FloatArray(dim) }
            val pooledW = FloatArray(64)
            var totalW = 0f
            var idx = 0
            for (br in 0 until 8) {
                for (bc in 0 until 8) {
                    val acc = FloatArray(dim)
                    var bw = 0f
                    for (dr in 0..1) {
                        for (dc in 0..1) {
                            val pIdx = (br * 2 + dr) * 16 + (bc * 2 + dc)
                            val w = patchWeights[pIdx]
                            val vec = patchNorms[pIdx]
                            bw += w
                            for (d in 0 until dim) {
                                acc[d] += vec[d] * w
                            }
                        }
                    }
                    pooled[idx] = l2Normalize(acc)
                    pooledW[idx] = bw
                    totalW += bw
                    idx++
                }
            }
            if (totalW > 1e-9f) {
                for (i in 0 until 64) pooledW[i] /= totalW
            } else {
                for (i in 0 until 64) pooledW[i] = 1f / 64f
            }
            PatchSet(patches = pooled, weights = pooledW)
        } else {
            null
        }

        return globalNorm to localSet
    }

    /**
     * Salience-weighted Bidirectional MaxSim (Chamfer) similarity between two local PatchSets
     * (inspired by AMES / ELViS / ColBERT). Matches corresponding product parts (armrests,
     * stitching, textures, legs) regardless of viewpoint shift, crop, or background clutter.
     */
    fun computeLocalPatchSimilarity(
        query: PatchSet,
        candidate: PatchSet,
        asymmetricForCrop: Boolean = false
    ): Float {
        val qSize = query.patches.size
        val cSize = candidate.patches.size
        if (qSize == 0 || cSize == 0) return 0f

        val qMax = FloatArray(qSize)
        val cMax = FloatArray(cSize)
        for (i in 0 until qSize) {
            val qi = query.patches[i]
            var bestQ = 0f
            for (j in 0 until cSize) {
                val sim = dotProduct(qi, candidate.patches[j]).coerceIn(0f, 1f)
                if (sim > bestQ) bestQ = sim
                if (sim > cMax[j]) cMax[j] = sim
            }
            qMax[i] = bestQ
        }

        var fwd = 0f
        var fwdW = 0f
        for (i in 0 until qSize) {
            val w = query.weights.getOrElse(i) { 1f / qSize }
            fwd += qMax[i] * w
            fwdW += w
        }
        val fwdScore = if (fwdW > 1e-9f) fwd / fwdW else 0f

        var bwd = 0f
        var bwdW = 0f
        for (j in 0 until cSize) {
            val w = candidate.weights.getOrElse(j) { 1f / cSize }
            bwd += cMax[j] * w
            bwdW += w
        }
        val bwdScore = if (bwdW > 1e-9f) bwd / bwdW else 0f

        val fwdRatio = if (asymmetricForCrop) 0.82f else 0.58f
        return (fwdScore * fwdRatio + bwdScore * (1f - fwdRatio)).coerceIn(0f, 1f)
    }

    /**
     * Stage-2 score fusion combining DINOv2 global similarity, local Patch MaxSim similarity,
     * and center-weighted HSV color similarity.
     */
    fun fuseRerankedScore(
        semanticScore: Float,
        localPatchScore: Float,
        colorScore: Float,
        hasColor: Boolean,
        mode: SearchMode
    ): Float {
        if (!hasColor) {
            val wSem = if (mode == SearchMode.SHAPE) 0.46f else 0.52f
            return (semanticScore * wSem + localPatchScore * (1f - wSem)).coerceIn(0f, 1f)
        }
        return when (mode) {
            SearchMode.BALANCED -> (0.48f * semanticScore + 0.40f * localPatchScore + 0.12f * colorScore)
            SearchMode.SHAPE -> (0.44f * semanticScore + 0.51f * localPatchScore + 0.05f * colorScore)
            SearchMode.COLOR -> (0.34f * semanticScore + 0.28f * localPatchScore + 0.38f * colorScore)
        }.coerceIn(0f, 1f)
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
        topK: Int = 36,
        minScore: Float = 0.25f,
        queryColor: FloatArray = FloatArray(0),
        queryFlipped: FloatArray? = null,
        mode: SearchMode = SearchMode.BALANCED,
        excludeMediaId: Long? = null
    ): List<SearchMatch> {
        if (query.isEmpty() || candidates.isEmpty() || topK <= 0) return emptyList()
        val qNorm = l2Normalize(query)
        val qFlipNorm = if (queryFlipped != null && queryFlipped.size == qNorm.size) {
            l2Normalize(queryFlipped)
        } else {
            null
        }
        val qColorNorm = if (queryColor.isNotEmpty()) l2Normalize(queryColor) else FloatArray(0)
        val matches = ArrayList<SearchMatch>(candidates.size)

        for (item in candidates) {
            if (excludeMediaId != null && item.mediaId == excludeMediaId) continue
            if (item.embedding.size != qNorm.size) continue
            val semOrig = cosineSimilarity(qNorm, item.embedding)
            val semFlip = if (qFlipNorm != null) cosineSimilarity(qFlipNorm, item.embedding) else -1f
            val sem = max(semOrig, semFlip).coerceIn(0f, 1f)
            val hasColor = qColorNorm.isNotEmpty() && item.colorHist.size == qColorNorm.size
            val col = if (hasColor) cosineSimilarity(qColorNorm, item.colorHist).coerceIn(0f, 1f) else 0f
            val finalScore = if (hasColor) {
                (sem * mode.semanticWeight + col * mode.colorWeight).coerceIn(0f, 1f)
            } else {
                sem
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
     * Compares two semantic version strings (e.g. "v1.3.0" vs "1.2.0").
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
