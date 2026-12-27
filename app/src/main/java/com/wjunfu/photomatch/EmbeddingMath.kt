package com.wjunfu.photomatch

import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

enum class SearchMode(val label: String, val semanticWeight: Float, val colorWeight: Float) {
    SHAPE("外形优先", 0.95f, 0.05f),
    BALANCED("智能综合", 0.85f, 0.15f),
    COLOR("同色同款", 0.62f, 0.38f)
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
 * Full 16x16 (or gridSize x gridSize) DINOv2 spatial local descriptors with
 * border-contrast foreground salience weights for cluttered-scene object presence
 * detection and 2D spatial geometric coherence verification.
 */
data class PatchSet(
    val patches: Array<FloatArray>,
    val weights: FloatArray,
    val gridSize: Int = 16,
    val rows: IntArray = IntArray(patches.size) { it / gridSize },
    val cols: IntArray = IntArray(patches.size) { it % gridSize }
)

data class LocalMatchResult(
    val combinedScore: Float,
    val presenceScore: Float,
    val geometryScore: Float
)

data class PhotoFeatures(
    val semantic: FloatArray,
    val colorHist: FloatArray,
    val flippedSemantic: FloatArray? = null,
    val autoSubjectSemantic: FloatArray? = null,
    val autoSubjectFlippedSemantic: FloatArray? = null,
    val autoDetectedBox: NormalizedCropRect? = null,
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
    val geometryScore: Float = -1f,
    val isReranked: Boolean = false
)

data class BucketSummary(
    val name: String,
    val count: Int
)

object EmbeddingMath {

    const val COLOR_HIST_SIZE = 48 // 24 hue + 12 saturation + 12 value
    const val DINO_TOKENS = 257    // 1 CLS + 16x16 patches
    const val DINO_GRID = 16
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
     * 1) 768-d fused global descriptor `[sqrt(0.60)*L2(CLS) || sqrt(0.40)*L2(SalientPatchPool)]`
     *    (100% compatible with existing DB_VERSION=3 SQLite embeddings).
     * 2) Optional high-resolution 16x16 (256-patch) PatchSet with border-contrast foreground
     *    weights for cluttered-scene object presence & 2D geometric coherence verification.
     *    When `foregroundOnlyForQuery` is true, keeps only the top foreground product patches
     *    (dropping background walls/floors/chat borders) so Stage-2 searches strictly for the
     *    product's appearance inside cluttered real-world photos.
     */
    fun extractDinoFeatures(
        flatTokens: FloatArray,
        numTokens: Int = DINO_TOKENS,
        dim: Int = DINO_DIM,
        buildLocalPatches: Boolean = false,
        foregroundOnlyForQuery: Boolean = false,
        isManuallyCropped: Boolean = false
    ): Pair<FloatArray, PatchSet?> {
        require(flatTokens.size >= numTokens * dim && numTokens >= 2) {
            "Unexpected DINOv2 token tensor size: ${flatTokens.size}"
        }
        val cls = l2NormalizeSlice(flatTokens, 0, dim)
        val patchCount = numTokens - 1
        val patchPool = FloatArray(dim)
        val allPatchNorms = if (buildLocalPatches && patchCount == 256) Array(256) { FloatArray(0) } else null
        val clsAligns = if (buildLocalPatches && patchCount == 256) FloatArray(256) else null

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
            if (allPatchNorms != null && clsAligns != null) {
                allPatchNorms[p] = pVec
                clsAligns[p] = clsAlign
            }
        }
        val patchDesc = if (weightSum > 1e-9f) l2Normalize(patchPool) else cls

        // Concatenate weighted [CLS || SalientPatchPool] into 768-d unit vector
        val clsScale = sqrt(0.60f)
        val patchScale = sqrt(0.40f)
        val global = FloatArray(dim * 2)
        for (d in 0 until dim) {
            global[d] = cls[d] * clsScale
            global[dim + d] = patchDesc[d] * patchScale
        }
        val globalNorm = l2Normalize(global)

        val localSet = if (allPatchNorms != null && clsAligns != null) {
            val fgScores = computeForegroundScores16x16(
                patches = allPatchNorms,
                clsAligns = clsAligns,
                dim = dim,
                useBorderContrast = !isManuallyCropped
            )
            if (foregroundOnlyForQuery) {
                // Keep top salient foreground product patches (up to 72 sharpest patches)
                // so query background walls/floors never pollute product shape matching.
                val keepCount = if (isManuallyCropped) 96 else 72
                val rankedIdx = (0 until 256).sortedByDescending { fgScores[it] }
                val peak = max(1e-6f, fgScores[rankedIdx[0]])
                val selected = rankedIdx
                    .take(keepCount)
                    .filter { fgScores[it] >= peak * 0.28f }
                    .ifEmpty { rankedIdx.take(48) }

                val outPatches = Array(selected.size) { k -> allPatchNorms[selected[k]] }
                val outRows = IntArray(selected.size) { k -> selected[k] / DINO_GRID }
                val outCols = IntArray(selected.size) { k -> selected[k] % DINO_GRID }
                val outW = FloatArray(selected.size) { k -> fgScores[selected[k]] }
                val wSum = outW.sum()
                if (wSum > 1e-9f) {
                    for (i in outW.indices) outW[i] /= wSum
                } else {
                    for (i in outW.indices) outW[i] = 1f / outW.size
                }
                PatchSet(
                    patches = outPatches,
                    weights = outW,
                    gridSize = DINO_GRID,
                    rows = outRows,
                    cols = outCols
                )
            } else {
                // Candidate photo keeps ALL 256 (16x16) patches so even a small product tucked
                // in a corner of a cluttered showroom photo can be cleanly detected!
                val wSum = fgScores.sum()
                val normW = FloatArray(256) { i -> if (wSum > 1e-9f) fgScores[i] / wSum else 1f / 256f }
                PatchSet(
                    patches = allPatchNorms,
                    weights = normW,
                    gridSize = DINO_GRID
                )
            }
        } else {
            null
        }

        return globalNorm to localSet
    }

    /**
     * Border-Contrast Foreground Object Salience over DINOv2's 16x16 patch grid.
     * Computes top/bottom/left/right border prototypes representing walls, floors, ceilings,
     * and chat frames; patches visually distinct from border background AND aligned with CLS
     * receive highest foreground scores.
     */
    fun computeForegroundScores16x16(
        patches: Array<FloatArray>,
        clsAligns: FloatArray,
        dim: Int = DINO_DIM,
        useBorderContrast: Boolean = true
    ): FloatArray {
        val scores = FloatArray(256)
        if (!useBorderContrast) {
            for (i in 0 until 256) {
                scores[i] = max(0.05f, clsAligns[i]) * CENTER_PRIOR_16X16[i]
            }
            return scores
        }

        val topProto = FloatArray(dim)
        val botProto = FloatArray(dim)
        val leftProto = FloatArray(dim)
        val rightProto = FloatArray(dim)
        for (k in 0 until 16) {
            val t = patches[k]
            val b = patches[15 * 16 + k]
            val l = patches[k * 16]
            val r = patches[k * 16 + 15]
            for (d in 0 until dim) {
                topProto[d] += t[d]
                botProto[d] += b[d]
                leftProto[d] += l[d]
                rightProto[d] += r[d]
            }
        }
        val topN = l2Normalize(topProto)
        val botN = l2Normalize(botProto)
        val leftN = l2Normalize(leftProto)
        val rightN = l2Normalize(rightProto)

        for (i in 0 until 256) {
            val p = patches[i]
            val maxBgSim = max(
                max(dotProduct(p, topN), dotProduct(p, botN)),
                max(dotProduct(p, leftN), dotProduct(p, rightN))
            ).coerceIn(0f, 1f)
            val bgNovelty = (1f - maxBgSim).coerceIn(0.05f, 1f)
            val clsTerm = max(0.08f, clsAligns[i])
            scores[i] = clsTerm * (0.30f + 0.70f * bgNovelty) * CENTER_PRIOR_16X16[i]
        }
        return scores
    }

    /**
     * Automatically estimates a tight foreground product bounding box from DINOv2's 16x16
     * foreground salience map. Returns null if the object already fills the frame or contrast
     * is ambiguous, avoiding risky bad crops.
     */
    fun detectForegroundSubjectBox(flatTokens: FloatArray, dim: Int = DINO_DIM): NormalizedCropRect? {
        if (flatTokens.size < DINO_TOKENS * dim) return null
        val cls = l2NormalizeSlice(flatTokens, 0, dim)
        val patches = Array(256) { p -> l2NormalizeSlice(flatTokens, (p + 1) * dim, dim) }
        val clsAligns = FloatArray(256) { p -> max(0.05f, dotProduct(patches[p], cls)) }
        val fg = computeForegroundScores16x16(patches, clsAligns, dim, useBorderContrast = true)

        val sorted = fg.sortedArray()
        val median = sorted[128]
        val p90 = sorted[230]
        if (p90 - median < 0.09f) return null

        val threshold = median + (p90 - median) * 0.48f
        var minR = 16
        var maxR = -1
        var minC = 16
        var maxC = -1
        var count = 0
        for (i in 0 until 256) {
            if (fg[i] >= threshold) {
                val r = i / 16
                val c = i % 16
                if (r < minR) minR = r
                if (r > maxR) maxR = r
                if (c < minC) minC = c
                if (c > maxC) maxC = c
                count++
            }
        }
        if (count < 12 || maxR <= minR || maxC <= minC) return null

        // Add generous 1-cell margin so product edges (armrests/legs) are never clipped
        val left = ((minC - 1).coerceAtLeast(0)) / 16f
        val top = ((minR - 1).coerceAtLeast(0)) / 16f
        val right = ((maxC + 2).coerceAtMost(16)) / 16f
        val bottom = ((maxR + 2).coerceAtMost(16)) / 16f
        val area = (right - left) * (bottom - top)
        // Only auto-zoom if subject is meaningfully smaller than full frame (14%..76% area)
        if (area < 0.14f || area > 0.76f) return null
        return NormalizedCropRect(left, top, right, bottom).normalized()
    }

    /**
     * Cluttered-Scene Object Presence + 2D Spatial Geometric Coherence Verification.
     *
     * Answers the key question for messy phone showroom photos:
     * "Does this candidate image actually contain our target product's shape & parts?"
     *
     * 1) **Asymmetric Foreground Presence (Query Product -> Candidate)**:
     *    For each foreground product patch `i` in Query, finds its best matching patch `j*(i)`
     *    anywhere in Candidate's full 16x16 grid. Extra clutter in the candidate photo (walls,
     *    floor, other furniture) incurs ZERO penalty!
     * 2) **2D Spatial Geometry Verification**:
     *    For pairs of spatially adjacent query product patches `(i, i')`, verifies whether their
     *    matched locations `(j*(i), j*(i'))` in the candidate remain spatially adjacent/coherent
     *    (e.g., armrest next to seat cushion, backrest above cushion). Random coincidental texture
     *    matches scatter across the image and score low; a real matching product clusters cleanly!
     */
    fun computeObjectPresenceMatch(
        query: PatchSet,
        candidate: PatchSet
    ): LocalMatchResult {
        val qSize = query.patches.size
        val cSize = candidate.patches.size
        if (qSize == 0 || cSize == 0) return LocalMatchResult(0f, 0f, 0f)

        val qBestSim = FloatArray(qSize)
        val qBestCandIdx = IntArray(qSize)
        val cBestSim = FloatArray(cSize)

        for (i in 0 until qSize) {
            val qi = query.patches[i]
            var bestS = 0f
            var bestJ = 0
            for (j in 0 until cSize) {
                val sim = dotProduct(qi, candidate.patches[j]).coerceIn(0f, 1f)
                if (sim > bestS) {
                    bestS = sim
                    bestJ = j
                }
                if (sim > cBestSim[j]) cBestSim[j] = sim
            }
            qBestSim[i] = bestS
            qBestCandIdx[i] = bestJ
        }

        // 1) Asymmetric Foreground Presence Score:
        // Use top-75% strongest foreground matches (weighted) so partial occlusion or close-up
        // cropping of the same sofa does not heavily penalize strong visible parts.
        val order = (0 until qSize).sortedByDescending { qBestSim[it] }
        val topCount = max(1, (qSize * 0.78f).toInt())
        var fwdSum = 0f
        var fwdW = 0f
        for (k in 0 until topCount) {
            val i = order[k]
            val w = query.weights.getOrElse(i) { 1f / qSize }
            fwdSum += qBestSim[i] * w
            fwdW += w
        }
        val fwdPresence = if (fwdW > 1e-9f) fwdSum / fwdW else 0f

        // Gentle support from top candidate patches matched by the query (no clutter penalty)
        val topCandOrder = (0 until cSize).sortedByDescending { cBestSim[it] }
        val supportCount = min(cSize, max(8, qSize / 2))
        var supportSum = 0f
        for (k in 0 until supportCount) {
            supportSum += cBestSim[topCandOrder[k]]
        }
        val candSupport = supportSum / supportCount
        val presenceScore = (0.85f * fwdPresence + 0.15f * candSupport).coerceIn(0f, 1f)

        // 2) 2D Spatial Geometric Coherence Score:
        // Map query grid coordinates -> index for O(1) neighbor lookup.
        val g = query.gridSize
        val gridToQIdx = IntArray(g * g) { -1 }
        for (i in 0 until qSize) {
            val r = query.rows[i]
            val c = query.cols[i]
            if (r in 0 until g && c in 0 until g) {
                gridToQIdx[r * g + c] = i
            }
        }

        val scaleFactor = candidate.gridSize.toFloat() / max(1, g).toFloat()
        val maxCoherentDist = 3.2f * scaleFactor
        var pairQualitySum = 0f
        var pairWeightSum = 0f

        for (i in 0 until qSize) {
            val r = query.rows[i]
            val c = query.cols[i]
            val simI = qBestSim[i]
            val candI = qBestCandIdx[i]
            val crI = candidate.rows[candI]
            val ccI = candidate.cols[candI]

            // Check right (r, c+1), bottom (r+1, c), and diagonal (r+1, c+1) neighbors
            val neighbors = intArrayOf(
                if (c + 1 < g) gridToQIdx[r * g + (c + 1)] else -1,
                if (r + 1 < g) gridToQIdx[(r + 1) * g + c] else -1,
                if (r + 1 < g && c + 1 < g) gridToQIdx[(r + 1) * g + (c + 1)] else -1
            )
            for (nb in neighbors) {
                if (nb < 0) continue
                val simNb = qBestSim[nb]
                val pairBase = min(simI, simNb)
                val candNb = qBestCandIdx[nb]
                val dr = abs(crI - candidate.rows[candNb]).toFloat()
                val dc = abs(ccI - candidate.cols[candNb]).toFloat()
                val dist = sqrt(dr * dr + dc * dc)

                // Reward spatially consistent matches; decay sharply when patches scatter randomly
                val spatialConsistency = if (dist <= maxCoherentDist) {
                    1f - (dist / (maxCoherentDist * 1.45f))
                } else {
                    0.08f
                }
                val pw = query.weights[i] + query.weights[nb]
                pairQualitySum += pw * (pairBase * spatialConsistency)
                pairWeightSum += pw
            }
        }

        val geometryScore = if (pairWeightSum > 1e-9f) {
            (pairQualitySum / pairWeightSum * 1.22f).coerceIn(0f, 1f)
        } else {
            presenceScore
        }

        val combined = (0.68f * presenceScore + 0.32f * geometryScore).coerceIn(0f, 1f)
        return LocalMatchResult(
            combinedScore = combined,
            presenceScore = presenceScore,
            geometryScore = geometryScore
        )
    }

    /**
     * Backward-compatible convenience wrapper.
     */
    fun computeLocalPatchSimilarity(
        query: PatchSet,
        candidate: PatchSet,
        asymmetricForCrop: Boolean = false
    ): Float = computeObjectPresenceMatch(query, candidate).combinedScore

    /**
     * Stage-2 score fusion with Appearance/Shape as the #1 primary benchmark.
     * In SHAPE ("外形优先", default), 95% of the score is DINOv2 global + local object presence
     * + 2D geometric coherence, with local object presence leading at 59% so cluttered showroom
     * photos containing the target product rank ahead of wrong-shape studio photos.
     */
    fun fuseRerankedScore(
        semanticScore: Float,
        localPatchScore: Float,
        colorScore: Float,
        hasColor: Boolean,
        mode: SearchMode
    ): Float {
        if (!hasColor) {
            val wSem = if (mode == SearchMode.SHAPE) 0.38f else 0.46f
            return (semanticScore * wSem + localPatchScore * (1f - wSem)).coerceIn(0f, 1f)
        }
        return when (mode) {
            SearchMode.SHAPE -> (0.36f * semanticScore + 0.59f * localPatchScore + 0.05f * colorScore)
            SearchMode.BALANCED -> (0.38f * semanticScore + 0.47f * localPatchScore + 0.15f * colorScore)
            SearchMode.COLOR -> (0.28f * semanticScore + 0.34f * localPatchScore + 0.38f * colorScore)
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

    /**
     * Multi-view Stage-1 ranking supporting Flip-TTA and Auto-Subject-Zoom vectors.
     * Takes the max semantic match across all valid query views so products appearing
     * mirrored or zoomed in cluttered photos are cleanly recalled into Stage-2.
     */
    fun rankTopK(
        query: FloatArray,
        candidates: List<IndexedPhoto>,
        topK: Int = 40,
        minScore: Float = 0.25f,
        queryColor: FloatArray = FloatArray(0),
        queryFlipped: FloatArray? = null,
        extraQueryVectors: List<FloatArray> = emptyList(),
        mode: SearchMode = SearchMode.SHAPE,
        excludeMediaId: Long? = null
    ): List<SearchMatch> {
        if (query.isEmpty() || candidates.isEmpty() || topK <= 0) return emptyList()
        val queryViews = ArrayList<FloatArray>(2 + extraQueryVectors.size)
        queryViews.add(l2Normalize(query))
        if (queryFlipped != null && queryFlipped.size == query.size) {
            queryViews.add(l2Normalize(queryFlipped))
        }
        for (extra in extraQueryVectors) {
            if (extra.size == query.size) {
                queryViews.add(l2Normalize(extra))
            }
        }

        val qColorNorm = if (queryColor.isNotEmpty()) l2Normalize(queryColor) else FloatArray(0)
        val matches = ArrayList<SearchMatch>(candidates.size)

        for (item in candidates) {
            if (excludeMediaId != null && item.mediaId == excludeMediaId) continue
            if (item.embedding.size != query.size) continue
            var bestSem = 0f
            for (qv in queryViews) {
                val s = cosineSimilarity(qv, item.embedding)
                if (s > bestSem) bestSem = s
            }
            val sem = bestSem.coerceIn(0f, 1f)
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
     * Compares two semantic version strings (e.g. "v1.4.0" vs "1.3.0").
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
