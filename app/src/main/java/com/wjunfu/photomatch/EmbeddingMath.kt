package com.wjunfu.photomatch

import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.roundToInt
import kotlin.math.sqrt

enum class SearchMode(val label: String, val semanticWeight: Float, val colorWeight: Float) {
    SHAPE("外形优先", 1.00f, 0.00f),
    BALANCED("智能综合", 0.88f, 0.12f),
    COLOR("同色同款", 0.64f, 0.36f)
}

data class NormalizedCropRect(
    val left: Float = 0f,
    val top: Float = 0f,
    val right: Float = 1f,
    val bottom: Float = 1f
) {
    fun isFullFrame(): Boolean =
        left <= 0.01f && top <= 0.01f && right >= 0.99f && bottom >= 0.99f

    fun area(): Float = max(0f, right - left) * max(0f, bottom - top)

    fun normalized(): NormalizedCropRect {
        val l = left.coerceIn(0f, 0.95f)
        val t = top.coerceIn(0f, 0.95f)
        val r = right.coerceIn(l + 0.05f, 1f)
        val b = bottom.coerceIn(t + 0.05f, 1f)
        return NormalizedCropRect(l, t, r, b)
    }
}

/**
 * Spatial DINOv3 patch descriptors (14x14 at 224px or 16x16 at 256px)
 * with foreground salience weights for cluttered-scene object detection,
 * 2D geometric coherence verification, and Stage-3 bounding-box localization.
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
    val geometryScore: Float,
    val localizedCandidateBox: NormalizedCropRect? = null
)

data class DinoExtracted(
    val global768: FloatArray,
    val patchSummary384: FloatArray,
    val patchSubRegions384: List<FloatArray>,
    val localPatches: PatchSet?
)

/**
 * Compact multi-region descriptors stored per indexed gallery photo:
 * - `regions768`: 1..3 background-erased sub-object DINOv3 768-d embeddings (e.g. Left/Right
 *   masked halves for wide multi-furniture shots).
 * - `patchSubs384`: 6 Gram-anchored spatial sub-region 384-d embeddings extracted from the
 *   background-erased product cutout.
 */
data class PhotoRegions(
    val regions768: List<FloatArray> = emptyList(),
    val patchSubs384: List<FloatArray> = emptyList()
)

data class PhotoFeatures(
    val semantic: FloatArray,
    val colorHist: FloatArray,
    val patchSummary384: FloatArray = FloatArray(0),
    val extraPatchSummaries384: List<FloatArray> = emptyList(),
    val flippedSemantic: FloatArray? = null,
    val autoSubjectSemantic: FloatArray? = null,
    val autoSubjectFlippedSemantic: FloatArray? = null,
    val autoDetectedBox: NormalizedCropRect? = null,
    val localPatches: PatchSet? = null,
    val flippedLocalPatches: PatchSet? = null,
    val extraQueryVectors768: List<FloatArray> = emptyList(),
    val extraLocalPatchSets: List<PatchSet> = emptyList(),
    val regions: PhotoRegions = PhotoRegions(),
    val siglipVectors: List<FloatArray> = emptyList(),
    val shapeSignatures: List<FloatArray> = emptyList(),
    val didEraseBackground: Boolean = false
)

data class IndexedPhoto(
    val mediaId: Long,
    val uri: String,
    val displayName: String,
    val bucketName: String,
    val relativePath: String,
    val dateModified: Long,
    val embedding: FloatArray,
    val colorHist: FloatArray = FloatArray(0),
    val regions: PhotoRegions = PhotoRegions(),
    val siglipVectors: List<FloatArray> = emptyList(),
    val shapeSignatures: List<FloatArray> = emptyList()
)

data class SearchMatch(
    val photo: IndexedPhoto,
    val score: Float,
    val semanticScore: Float = score,
    val siglipScore: Float = -1f,
    val shapeScore: Float = -1f,
    val colorScore: Float = 0f,
    val localScore: Float = -1f,
    val geometryScore: Float = -1f,
    val zoomVerifyScore: Float = -1f,
    val localizedBox: NormalizedCropRect? = null,
    val isReranked: Boolean = false,
    val isZoomVerified: Boolean = false,
    val fromQueryExpansion: Boolean = false,
    val aiConfidence: Int = -1,
    val aiVerdict: String? = null,
    val aiReason: String? = null
)

data class BucketSummary(
    val name: String,
    val count: Int
)

object EmbeddingMath {

    const val COLOR_HIST_SIZE = 48    // 24 hue + 12 saturation + 12 value
    const val DINO_DIM = 384
    const val DINO_GLOBAL_DIM = DINO_DIM * 2 // 768 = [CLS || SalientPatchPool]
    const val SIGLIP_DIM = 768
    const val SHAPE_SIG_DIM = ProductShapeMath.SHAPE_SIG_DIM // 144 = 64 silhouette + 64 masked edge-HOG + 16 geometry
    const val DINO_REGISTER_TOKENS = 4
    const val DINO_PATCH_OFFSET = 1 + DINO_REGISTER_TOKENS // token 0 = CLS, 1..4 = registers, 5.. = spatial patches
    const val MEAN_CENTER_ALPHA = 0.85f

    private fun centerPrior(gridSize: Int, idx: Int): Float {
        val half = (gridSize - 1) / 2f
        val r = (idx / gridSize - half) / max(1f, half)
        val c = (idx % gridSize - half) / max(1f, half)
        return (0.55 + 0.45 * exp(-(r * r + c * c) * 1.35)).toFloat()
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
     * Computes the gallery domain mean vector `mu` for Gallery Mean Centering (removes
     * shared showroom/floor/indoor-lighting bias so cosine measures pure product differences).
     */
    fun computeGalleryMean(candidates: List<IndexedPhoto>, dim: Int = DINO_GLOBAL_DIM): FloatArray {
        if (candidates.size < 8) return FloatArray(0)
        val acc = DoubleArray(dim)
        var used = 0
        for (item in candidates) {
            if (item.embedding.size != dim) continue
            for (d in 0 until dim) acc[d] += item.embedding[d].toDouble()
            used++
        }
        if (used < 8) return FloatArray(0)
        val mean = FloatArray(dim) { d -> (acc[d] / used).toFloat() }
        return mean
    }

    /**
     * Soft mean centering: `L2(vec - alpha * galleryMean)`.
     * Preserves directional similarity while removing shared domain background bias.
     */
    fun applySoftMeanCentering(
        vec: FloatArray,
        galleryMean: FloatArray?,
        alpha: Float = MEAN_CENTER_ALPHA
    ): FloatArray {
        if (galleryMean == null || galleryMean.size != vec.size) return l2Normalize(vec)
        val centered = FloatArray(vec.size) { i -> vec[i] - alpha * galleryMean[i] }
        return l2Normalize(centered)
    }

    /**
     * Extracts from Meta DINOv3 `last_hidden_state` [1, 1 + 4 + G*G, 384]:
     * - Token 0: CLS
     * - Tokens 1..4: 4 Register tokens (skipped for spatial grid)
     * - Tokens 5..: G x G Gram-anchored RoPE spatial patch tokens (14x14 at 224px, 16x16 at 256px)
     *
     * Produces:
     * 1) 768-d global descriptor `[sqrt(0.60)*L2(CLS) || sqrt(0.40)*L2(SalientPatchPool)]`
     * 2) 4 free spatial sub-region descriptors (Left/Right/Top/Bottom halves, 384-d each)
     * 3) Optional high-res spatial PatchSet (foreground-filtered for queries; full GxG for candidates)
     */
    fun extractDinoV3Features(
        flatTokens: FloatArray,
        gridSize: Int,
        dim: Int = DINO_DIM,
        patchOffset: Int = DINO_PATCH_OFFSET,
        buildSubRegions: Boolean = false,
        buildLocalPatches: Boolean = false,
        foregroundOnlyForQuery: Boolean = false,
        isManuallyCropped: Boolean = false,
        foregroundMaskGrid: FloatArray? = null
    ): DinoExtracted {
        val patchCount = gridSize * gridSize
        val expectedTokens = patchOffset + patchCount
        require(flatTokens.size >= expectedTokens * dim && gridSize >= 4) {
            "Unexpected DINOv3 token tensor size: ${flatTokens.size}, expected >= ${expectedTokens * dim}"
        }
        val hasMask = foregroundMaskGrid != null && foregroundMaskGrid.size >= patchCount

        val cls = l2NormalizeSlice(flatTokens, 0, dim)
        val patchPool = FloatArray(dim)
        val needAllPatches = buildLocalPatches || buildSubRegions
        val allPatchNorms = if (needAllPatches) Array(patchCount) { FloatArray(0) } else null
        val clsAligns = if (needAllPatches) FloatArray(patchCount) else null

        var weightSum = 0f
        for (p in 0 until patchCount) {
            val pVec = l2NormalizeSlice(flatTokens, (patchOffset + p) * dim, dim)
            val clsAlign = max(0.05f, dotProduct(pVec, cls))
            val maskW = if (hasMask) {
                val m = foregroundMaskGrid!![p]
                if (m < 0.16f) 0f else m
            } else {
                1f
            }
            val spatialPrior = if (hasMask) 1f else centerPrior(gridSize, p)
            val w = maskW * spatialPrior * clsAlign * clsAlign
            if (w > 0f) {
                weightSum += w
                for (d in 0 until dim) {
                    patchPool[d] += pVec[d] * w
                }
            }
            if (allPatchNorms != null && clsAligns != null) {
                allPatchNorms[p] = pVec
                clsAligns[p] = clsAlign
            }
        }
        val patchSummary = if (weightSum > 1e-9f) l2Normalize(patchPool) else cls

        // When background was physically erased, weight masked foreground patches slightly higher than CLS
        val clsScale = sqrt(if (hasMask) 0.45f else 0.60f)
        val patchScale = sqrt(if (hasMask) 0.55f else 0.40f)
        val global = FloatArray(dim * 2)
        for (d in 0 until dim) {
            global[d] = cls[d] * clsScale
            global[dim + d] = patchSummary[d] * patchScale
        }
        val globalNorm = l2Normalize(global)

        // Extract 6 Gram-anchored spatial sub-regions (Left, Right, Top, Bottom 58% bands + Center 64% + Tight Center 46%)
        val subRegions = if (buildSubRegions && allPatchNorms != null && clsAligns != null) {
            val bandEnd = ((gridSize * 0.58f).roundToInt()).coerceIn(2, gridSize - 1)
            val bandStart = (gridSize - bandEnd).coerceIn(1, gridSize - 2)
            val c64Start = ((gridSize * 0.18f).roundToInt()).coerceIn(1, gridSize - 3)
            val c64End = (gridSize - c64Start).coerceIn(c64Start + 2, gridSize)
            val c46Start = ((gridSize * 0.27f).roundToInt()).coerceIn(1, gridSize - 3)
            val c46End = (gridSize - c46Start).coerceIn(c46Start + 2, gridSize)
            fun poolBox(r0: Int, r1: Int, c0: Int, c1: Int): FloatArray {
                val acc = FloatArray(dim)
                var boxW = 0f
                for (r in r0 until r1) {
                    for (c in c0 until c1) {
                        val idx = r * gridSize + c
                        val mw = if (hasMask) foregroundMaskGrid!![idx] else 1f
                        if (hasMask && mw < 0.16f) continue
                        val vec = allPatchNorms[idx]
                        val w = mw * max(0.1f, clsAligns[idx])
                        boxW += w
                        for (d in 0 until dim) acc[d] += vec[d] * w
                    }
                }
                return if (boxW > 1e-6f) l2Normalize(acc) else patchSummary
            }
            listOf(
                poolBox(0, gridSize, 0, bandEnd),            // Left half
                poolBox(0, gridSize, bandStart, gridSize),   // Right half
                poolBox(0, bandEnd, 0, gridSize),            // Top half
                poolBox(bandStart, gridSize, 0, gridSize),   // Bottom half
                poolBox(c64Start, c64End, c64Start, c64End), // Center 64% (fixes 4:3 centered furniture blind spot!)
                poolBox(c46Start, c46End, c46Start, c46End)  // Tight center 46% (small product in wide room)
            )
        } else {
            emptyList()
        }

        val localSet = if (buildLocalPatches && allPatchNorms != null && clsAligns != null) {
            val fgScores = if (hasMask) {
                FloatArray(patchCount) { p ->
                    val m = foregroundMaskGrid!![p]
                    if (m < 0.18f) 0f else m * max(0.15f, clsAligns[p])
                }
            } else {
                computeForegroundScoresGrid(
                    patches = allPatchNorms,
                    clsAligns = clsAligns,
                    gridSize = gridSize,
                    dim = dim,
                    useBorderContrast = !isManuallyCropped
                )
            }
            if (foregroundOnlyForQuery || hasMask) {
                val keepCount = when {
                    hasMask && !foregroundOnlyForQuery -> min(patchCount, 180)
                    isManuallyCropped || hasMask -> min(patchCount, 112)
                    else -> min(patchCount, 76)
                }
                val rankedIdx = (0 until patchCount).sortedByDescending { fgScores[it] }
                val peak = max(1e-6f, fgScores[rankedIdx[0]])
                val minRatio = if (hasMask) 0.18f else 0.26f
                val selected = rankedIdx
                    .take(keepCount)
                    .filter { fgScores[it] > 0f && fgScores[it] >= peak * minRatio }
                    .ifEmpty { rankedIdx.take(min(patchCount, 48)) }

                val outPatches = Array(selected.size) { k -> allPatchNorms[selected[k]] }
                val outRows = IntArray(selected.size) { k -> selected[k] / gridSize }
                val outCols = IntArray(selected.size) { k -> selected[k] % gridSize }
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
                    gridSize = gridSize,
                    rows = outRows,
                    cols = outCols
                )
            } else {
                val wSum = fgScores.sum()
                val normW = FloatArray(patchCount) { i -> if (wSum > 1e-9f) fgScores[i] / wSum else 1f / patchCount }
                PatchSet(
                    patches = allPatchNorms,
                    weights = normW,
                    gridSize = gridSize
                )
            }
        } else {
            null
        }

        return DinoExtracted(
            global768 = globalNorm,
            patchSummary384 = patchSummary,
            patchSubRegions384 = subRegions,
            localPatches = localSet
        )
    }

    /**
     * Border-Contrast Foreground Object Salience over any G x G DINOv3 patch grid.
     */
    fun computeForegroundScoresGrid(
        patches: Array<FloatArray>,
        clsAligns: FloatArray,
        gridSize: Int,
        dim: Int = DINO_DIM,
        useBorderContrast: Boolean = true
    ): FloatArray {
        val count = gridSize * gridSize
        val scores = FloatArray(count)
        if (!useBorderContrast) {
            for (i in 0 until count) {
                scores[i] = max(0.05f, clsAligns[i]) * centerPrior(gridSize, i)
            }
            return scores
        }

        val topProto = FloatArray(dim)
        val botProto = FloatArray(dim)
        val leftProto = FloatArray(dim)
        val rightProto = FloatArray(dim)
        val last = gridSize - 1
        for (k in 0 until gridSize) {
            val t = patches[k]
            val b = patches[last * gridSize + k]
            val l = patches[k * gridSize]
            val r = patches[k * gridSize + last]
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

        for (i in 0 until count) {
            val p = patches[i]
            val maxBgSim = max(
                max(dotProduct(p, topN), dotProduct(p, botN)),
                max(dotProduct(p, leftN), dotProduct(p, rightN))
            ).coerceIn(0f, 1f)
            val bgNovelty = (1f - maxBgSim).coerceIn(0.05f, 1f)
            val clsTerm = max(0.08f, clsAligns[i])
            scores[i] = clsTerm * (0.30f + 0.70f * bgNovelty) * centerPrior(gridSize, i)
        }
        return scores
    }

    /**
     * Automatically detects a tight foreground product bounding box from DINOv3's G x G
     * foreground salience map.
     */
    fun detectForegroundSubjectBox(
        flatTokens: FloatArray,
        gridSize: Int,
        dim: Int = DINO_DIM,
        patchOffset: Int = DINO_PATCH_OFFSET
    ): NormalizedCropRect? {
        val count = gridSize * gridSize
        if (flatTokens.size < (patchOffset + count) * dim) return null
        val cls = l2NormalizeSlice(flatTokens, 0, dim)
        val patches = Array(count) { p -> l2NormalizeSlice(flatTokens, (patchOffset + p) * dim, dim) }
        val clsAligns = FloatArray(count) { p -> max(0.05f, dotProduct(patches[p], cls)) }
        val fg = computeForegroundScoresGrid(patches, clsAligns, gridSize, dim, useBorderContrast = true)

        val sorted = fg.sortedArray()
        val median = sorted[count / 2]
        val p90 = sorted[(count * 9) / 10]
        if (p90 - median < 0.085f) return null

        val threshold = median + (p90 - median) * 0.46f
        var minR = gridSize
        var maxR = -1
        var minC = gridSize
        var maxC = -1
        var fgCount = 0
        for (i in 0 until count) {
            if (fg[i] >= threshold) {
                val r = i / gridSize
                val c = i % gridSize
                if (r < minR) minR = r
                if (r > maxR) maxR = r
                if (c < minC) minC = c
                if (c > maxC) maxC = c
                fgCount++
            }
        }
        if (fgCount < max(8, count / 22) || maxR <= minR || maxC <= minC) return null

        val left = ((minC - 1).coerceAtLeast(0)) / gridSize.toFloat()
        val top = ((minR - 1).coerceAtLeast(0)) / gridSize.toFloat()
        val right = ((maxC + 2).coerceAtMost(gridSize)) / gridSize.toFloat()
        val bottom = ((maxR + 2).coerceAtMost(gridSize)) / gridSize.toFloat()
        val area = (right - left) * (bottom - top)
        if (area < 0.14f || area > 0.76f) return null
        return NormalizedCropRect(left, top, right, bottom).normalized()
    }

    /**
     * Cluttered-Scene Sub-Object Presence + 2D Spatial Geometric Coherence Verification +
     * Candidate Product Bounding-Box Localization (for Stage-3 Locate-and-Zoom Verify).
     */
    fun computeObjectPresenceMatch(
        query: PatchSet,
        candidate: PatchSet
    ): LocalMatchResult {
        val qSize = query.patches.size
        val cSize = candidate.patches.size
        if (qSize == 0 || cSize == 0) return LocalMatchResult(0f, 0f, 0f, null)

        val qBestSim = FloatArray(qSize)
        val qBestCandIdx = IntArray(qSize)
        val cBestSim = FloatArray(cSize)
        val cBestQIdx = IntArray(cSize) { -1 }
        val cHitCount = IntArray(cSize)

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
                if (sim > cBestSim[j]) {
                    cBestSim[j] = sim
                    cBestQIdx[j] = i
                }
            }
            qBestSim[i] = bestS
            qBestCandIdx[i] = bestJ
            cHitCount[bestJ]++
        }

        // Anti-hubness & Mutual Nearest Neighbor (MNN) adjustment:
        // Showroom walls/floors often act as "hubs" matching many unrelated query patches;
        // down-weight heavily collided candidate patches and reward reciprocal MNN matches.
        val hubLimit = max(3, (qSize * 0.14f).roundToInt())
        val adjSim = FloatArray(qSize)
        var mnnHits = 0
        for (i in 0 until qSize) {
            val j = qBestCandIdx[i]
            val hits = cHitCount[j]
            val hubFactor = if (hits > hubLimit) {
                (hubLimit.toFloat() / hits.toFloat()).coerceIn(0.62f, 1f)
            } else {
                1f
            }
            val isMnn = cBestQIdx[j] == i
            if (isMnn) mnnHits++
            val mnnFactor = if (isMnn) 1.04f else 0.98f
            adjSim[i] = (qBestSim[i] * hubFactor * mnnFactor).coerceIn(0f, 1f)
        }

        // 1) Asymmetric Foreground Presence Score (no penalty for extra room clutter)
        val order = (0 until qSize).sortedByDescending { adjSim[it] }
        val topCount = max(1, (qSize * 0.78f).toInt())
        var fwdSum = 0f
        var fwdW = 0f
        for (k in 0 until topCount) {
            val i = order[k]
            val w = query.weights.getOrElse(i) { 1f / qSize }
            fwdSum += adjSim[i] * w
            fwdW += w
        }
        val fwdPresence = if (fwdW > 1e-9f) fwdSum / fwdW else 0f

        val topCandOrder = (0 until cSize).sortedByDescending { cBestSim[it] }
        val supportCount = min(cSize, max(8, qSize / 2))
        var supportSum = 0f
        for (k in 0 until supportCount) {
            supportSum += cBestSim[topCandOrder[k]]
        }
        val candSupport = supportSum / supportCount
        val mnnRatio = (mnnHits.toFloat() / max(1, qSize).toFloat()).coerceIn(0f, 1f)
        val presenceScore = (0.80f * fwdPresence + 0.14f * candSupport + 0.06f * mnnRatio).coerceIn(0f, 1f)

        // 2) 2D Spatial Geometric Coherence + Inlier Support Tracking for Box Localization
        val g = query.gridSize
        val gridToQIdx = IntArray(g * g) { -1 }
        for (i in 0 until qSize) {
            val r = query.rows[i]
            val c = query.cols[i]
            if (r in 0 until g && c in 0 until g) {
                gridToQIdx[r * g + c] = i
            }
        }

        val cg = candidate.gridSize
        val scaleFactor = cg.toFloat() / max(1, g).toFloat()
        val maxCoherentDist = 3.2f * scaleFactor
        var pairQualitySum = 0f
        var pairWeightSum = 0f
        val inlierVote = FloatArray(qSize)

        for (i in 0 until qSize) {
            val r = query.rows[i]
            val c = query.cols[i]
            val simI = qBestSim[i]
            val candI = qBestCandIdx[i]
            val crI = candidate.rows[candI]
            val ccI = candidate.cols[candI]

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

                val spatialConsistency = if (dist <= maxCoherentDist) {
                    val cScore = 1f - (dist / (maxCoherentDist * 1.45f))
                    inlierVote[i] += pairBase * cScore
                    inlierVote[nb] += pairBase * cScore
                    cScore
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

        // 3) Localize the matched product bounding box inside the candidate photo using
        //    weighted coherent inliers (so Stage-3 can zoom straight onto the product!).
        val localizedBox = estimateMatchedCandidateBox(
            qBestSim = qBestSim,
            qBestCandIdx = qBestCandIdx,
            inlierVote = inlierVote,
            candidate = candidate
        )

        val combined = (0.68f * presenceScore + 0.32f * geometryScore).coerceIn(0f, 1f)
        return LocalMatchResult(
            combinedScore = combined,
            presenceScore = presenceScore,
            geometryScore = geometryScore,
            localizedCandidateBox = localizedBox
        )
    }

    private fun estimateMatchedCandidateBox(
        qBestSim: FloatArray,
        qBestCandIdx: IntArray,
        inlierVote: FloatArray,
        candidate: PatchSet
    ): NormalizedCropRect? {
        val cg = candidate.gridSize
        if (cg < 4 || qBestSim.size < 4) return null

        val ranked = (qBestSim.indices)
            .map { i -> i to (qBestSim[i] * (0.4f + inlierVote[i])) }
            .sortedByDescending { it.second }
        val takeN = max(4, (qBestSim.size * 0.45f).toInt()).coerceAtMost(ranked.size)
        val top = ranked.take(takeN).filter { qBestSim[it.first] >= 0.35f }
        if (top.size < 4) return null

        // Weighted centroid + robust dispersion box (clips stray outlier corners)
        var wSum = 0f
        var meanR = 0f
        var meanC = 0f
        for ((i, score) in top) {
            val ci = qBestCandIdx[i]
            val w = max(0.05f, score)
            meanR += candidate.rows[ci] * w
            meanC += candidate.cols[ci] * w
            wSum += w
        }
        if (wSum <= 1e-6f) return null
        meanR /= wSum
        meanC /= wSum

        val dists = top.map { (i, _) ->
            val ci = qBestCandIdx[i]
            val dr = candidate.rows[ci] - meanR
            val dc = candidate.cols[ci] - meanC
            i to sqrt(dr * dr + dc * dc)
        }.sortedBy { it.second }
        val keepInliers = dists.take(max(4, (dists.size * 0.85f).toInt()))

        var minR = cg
        var maxR = -1
        var minC = cg
        var maxC = -1
        for ((i, _) in keepInliers) {
            val ci = qBestCandIdx[i]
            val r = candidate.rows[ci]
            val c = candidate.cols[ci]
            if (r < minR) minR = r
            if (r > maxR) maxR = r
            if (c < minC) minC = c
            if (c > maxC) maxC = c
        }
        if (maxR <= minR || maxC <= minC) return null

        // Add generous 1.5-cell padding around localized product so armrests/legs stay intact
        val left = ((minC - 1.5f).coerceAtLeast(0f)) / cg.toFloat()
        val topEdge = ((minR - 1.5f).coerceAtLeast(0f)) / cg.toFloat()
        val right = ((maxC + 2.5f).coerceAtMost(cg.toFloat())) / cg.toFloat()
        val bottom = ((maxR + 2.5f).coerceAtMost(cg.toFloat())) / cg.toFloat()
        val rect = NormalizedCropRect(left, topEdge, right, bottom).normalized()
        return if (rect.area() in 0.08f..0.76f) rect else null
    }

    /**
     * α-Query Expansion (α-QE): fuses the primary query vector with the top Stage-2 verified
     * matches weighted by `score^alpha` (alpha = 3.0) to bridge extreme viewpoint shifts
     * (e.g. front -> 45° -> 90° side angle) and pull missed photos into the candidate pool.
     */
    fun buildAlphaQueryExpansion(
        primaryQuery: FloatArray,
        verifiedMatches: List<SearchMatch>,
        maxNeighbors: Int = 3,
        minScore: Float = 0.62f,
        alpha: Double = 3.0
    ): FloatArray? {
        val good = verifiedMatches
            .filter { it.score >= minScore && it.photo.embedding.size == primaryQuery.size }
            .take(maxNeighbors)
        if (good.isEmpty()) return null

        val out = FloatArray(primaryQuery.size)
        val qNorm = l2Normalize(primaryQuery)
        for (d in out.indices) out[d] = qNorm[d] * 1.15f
        for (m in good) {
            val w = m.score.toDouble().coerceIn(0.0, 1.0).pow(alpha).toFloat()
            val v = l2Normalize(m.photo.embedding)
            for (d in out.indices) out[d] += v[d] * w
        }
        return l2Normalize(out)
    }

    /**
     * Stage-2 / Stage-3 score fusion with Pure Product Appearance & Silhouette as #1 benchmark.
     * In `SHAPE` mode, color weight is strictly 0% — 100% foreground cutout structure + silhouette!
     */
    fun fuseRerankedScore(
        semanticScore: Float,
        localPatchScore: Float,
        colorScore: Float,
        hasColor: Boolean,
        mode: SearchMode,
        shapeScore: Float = -1f
    ): Float {
        val hasShape = shapeScore >= 0f
        if (mode == SearchMode.SHAPE || !hasColor) {
            val base = if (hasShape) {
                0.28f * semanticScore + 0.52f * localPatchScore + 0.20f * shapeScore
            } else {
                0.34f * semanticScore + 0.66f * localPatchScore
            }
            return base.coerceIn(0f, 1f)
        }
        return when (mode) {
            SearchMode.SHAPE -> if (hasShape) {
                0.28f * semanticScore + 0.52f * localPatchScore + 0.20f * shapeScore
            } else {
                0.34f * semanticScore + 0.66f * localPatchScore
            }
            SearchMode.BALANCED -> if (hasShape) {
                0.30f * semanticScore + 0.44f * localPatchScore + 0.14f * shapeScore + 0.12f * colorScore
            } else {
                0.36f * semanticScore + 0.52f * localPatchScore + 0.12f * colorScore
            }
            SearchMode.COLOR -> if (hasShape) {
                0.24f * semanticScore + 0.30f * localPatchScore + 0.10f * shapeScore + 0.36f * colorScore
            } else {
                0.28f * semanticScore + 0.36f * localPatchScore + 0.36f * colorScore
            }
        }.coerceIn(0f, 1f)
    }

    /**
     * Pure-Kotlin 48-bin HSV histogram (24 Hue + 12 Sat + 12 Val).
     * When [foregroundMask] (`width * height`) is provided, strictly samples ONLY pixels inside
     * the product silhouette (`mask >= 0.35`) so room walls/floors never pollute product color!
     */
    fun computeHsvHistogram(
        argbPixels: IntArray,
        width: Int,
        height: Int,
        foregroundMask: FloatArray? = null
    ): FloatArray {
        if (argbPixels.isEmpty() || width <= 0 || height <= 0) return FloatArray(COLOR_HIST_SIZE)
        val hasMask = foregroundMask != null && foregroundMask.size >= width * height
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
                val maskVal = if (hasMask) foregroundMask!![idx] else 1f
                if (hasMask && maskVal < 0.35f) {
                    x += step
                    continue
                }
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
        for (v in vec) buf.putFloat(v)
        return buf.array()
    }

    fun fromByteArray(bytes: ByteArray): FloatArray {
        if (bytes.size % 4 != 0) return FloatArray(0)
        val count = bytes.size / 4
        val buf = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
        return FloatArray(count) { buf.getFloat() }
    }

    /**
     * Compact INT8 serialization for multi-region sub-image descriptors.
     * Format: [count768: byte, count384: byte, (scale: float, int8[768])..., (scale: float, int8[384])...]
     * Cuts SQLite & RAM footprint by 4x with < 0.001 cosine quantization error.
     */
    fun packRegions(regions: PhotoRegions): ByteArray {
        val r768 = regions.regions768.filter { it.size == DINO_GLOBAL_DIM }.take(4)
        val r384 = regions.patchSubs384.filter { it.size == DINO_DIM }.take(6)
        if (r768.isEmpty() && r384.isEmpty()) return ByteArray(0)
        val totalBytes = 2 + r768.size * (4 + DINO_GLOBAL_DIM) + r384.size * (4 + DINO_DIM)
        val buf = ByteBuffer.allocate(totalBytes).order(ByteOrder.LITTLE_ENDIAN)
        buf.put(r768.size.toByte())
        buf.put(r384.size.toByte())
        fun writeQuantized(vec: FloatArray) {
            var maxAbs = 0f
            for (v in vec) {
                val a = abs(v)
                if (a > maxAbs) maxAbs = a
            }
            val scale = if (maxAbs > 1e-8f) maxAbs / 127f else 1f
            buf.putFloat(scale)
            val inv = 1f / scale
            for (v in vec) {
                buf.put((v * inv).roundToInt().coerceIn(-127, 127).toByte())
            }
        }
        r768.forEach(::writeQuantized)
        r384.forEach(::writeQuantized)
        return buf.array()
    }

    fun unpackRegions(bytes: ByteArray?): PhotoRegions {
        if (bytes == null || bytes.size < 2) return PhotoRegions()
        val buf = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
        val n768 = buf.get().toInt() and 0xFF
        val n384 = buf.get().toInt() and 0xFF
        val expected = 2 + n768 * (4 + DINO_GLOBAL_DIM) + n384 * (4 + DINO_DIM)
        if (bytes.size < expected) return PhotoRegions()
        fun readQuantized(dim: Int): FloatArray {
            val scale = buf.float
            val out = FloatArray(dim)
            for (i in 0 until dim) out[i] = buf.get().toFloat() * scale
            return l2Normalize(out)
        }
        val list768 = List(n768) { readQuantized(DINO_GLOBAL_DIM) }
        val list384 = List(n384) { readQuantized(DINO_DIM) }
        return PhotoRegions(regions768 = list768, patchSubs384 = list384)
    }

    /**
     * Compact INT8 serialization for 1..4 fixed-dim L2-normalized vectors (e.g. SigLIP 2 768-d
     * full-frame + subject embeddings). Cuts DB & RAM size by 4x with < 0.001 cosine error.
     */
    fun packFloatListInt8(vectors: List<FloatArray>, expectedDim: Int = SIGLIP_DIM): ByteArray {
        val valid = vectors.filter { it.size == expectedDim }.take(4)
        if (valid.isEmpty()) return ByteArray(0)
        val totalBytes = 1 + valid.size * (4 + expectedDim)
        val buf = ByteBuffer.allocate(totalBytes).order(ByteOrder.LITTLE_ENDIAN)
        buf.put(valid.size.toByte())
        for (vec in valid) {
            var maxAbs = 0f
            for (v in vec) {
                val a = abs(v)
                if (a > maxAbs) maxAbs = a
            }
            val scale = if (maxAbs > 1e-8f) maxAbs / 127f else 1f
            buf.putFloat(scale)
            val inv = 1f / scale
            for (v in vec) {
                buf.put((v * inv).roundToInt().coerceIn(-127, 127).toByte())
            }
        }
        return buf.array()
    }

    fun unpackFloatListInt8(bytes: ByteArray?, expectedDim: Int = SIGLIP_DIM): List<FloatArray> {
        if (bytes == null || bytes.size < 2) return emptyList()
        val buf = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
        val count = buf.get().toInt() and 0xFF
        val expected = 1 + count * (4 + expectedDim)
        if (count == 0 || bytes.size < expected) return emptyList()
        return List(count) {
            val scale = buf.float
            val out = FloatArray(expectedDim)
            for (i in 0 until expectedDim) out[i] = buf.get().toFloat() * scale
            l2Normalize(out)
        }
    }

    /**
     * Gentle Photometric Normalization for real-world mobile phone photos:
     * 1) Clamped Gray-World white balance removes showroom warm-yellow (2700K-3200K) or cool tint
     * 2) Soft percentile (p2..p98) luma contrast stretch lifts dim/hazy warehouse shadows
     * 3) Blended 55% corrected + 45% original so clean white-bg studio shots stay completely natural.
     */
    fun normalizeRealPhotoLighting(argb: IntArray): IntArray {
        if (argb.isEmpty()) return argb
        val n = argb.size
        val step = max(1, n / 4096)
        var sumR = 0.0
        var sumG = 0.0
        var sumB = 0.0
        var sampleCount = 0
        val lumaHist = IntArray(256)

        var idx = 0
        while (idx < n) {
            val px = argb[idx]
            val r = (px ushr 16) and 0xFF
            val g = (px ushr 8) and 0xFF
            val b = px and 0xFF
            val lum = (77 * r + 150 * g + 29 * b) ushr 8
            lumaHist[lum]++
            // Exclude pure clipped white/black borders from white-balance estimate
            if (lum in 16..242) {
                sumR += r
                sumG += g
                sumB += b
                sampleCount++
            }
            idx += step
        }

        val totalSamples = lumaHist.sum().coerceAtLeast(1)
        var acc = 0
        var p2 = 0
        var p98 = 255
        val targetLo = (totalSamples * 0.02f).toInt()
        val targetHi = (totalSamples * 0.98f).toInt()
        for (v in 0..255) {
            acc += lumaHist[v]
            if (acc >= targetLo && p2 == 0) p2 = v
            if (acc >= targetHi) {
                p98 = v
                break
            }
        }

        val (gainR, gainG, gainB) = if (sampleCount >= 32) {
            val meanR = (sumR / sampleCount).toFloat().coerceAtLeast(12f)
            val meanG = (sumG / sampleCount).toFloat().coerceAtLeast(12f)
            val meanB = (sumB / sampleCount).toFloat().coerceAtLeast(12f)
            val avg = (meanR + meanG + meanB) / 3f
            Triple(
                (avg / meanR).coerceIn(0.72f, 1.38f),
                (avg / meanG).coerceIn(0.80f, 1.25f),
                (avg / meanB).coerceIn(0.72f, 1.42f)
            )
        } else {
            Triple(1f, 1f, 1f)
        }

        val span = (p98 - p2).coerceAtLeast(48).toFloat()
        val needStretch = (p2 > 14 || p98 < 236) && span < 225f
        val stretchScale = if (needStretch) (236f / span).coerceAtMost(1.65f) else 1f
        val stretchMid = (p2 + p98) * 0.5f

        val blend = 0.60f
        val invBlend = 1f - blend
        val out = IntArray(n)
        for (i in 0 until n) {
            val px = argb[i]
            val a = px and 0xFF000000.toInt()
            val r0 = ((px ushr 16) and 0xFF).toFloat()
            val g0 = ((px ushr 8) and 0xFF).toFloat()
            val b0 = (px and 0xFF).toFloat()

            var rc = r0 * gainR
            var gc = g0 * gainG
            var bc = b0 * gainB
            if (needStretch) {
                val lum = (0.299f * rc + 0.587f * gc + 0.114f * bc).coerceAtLeast(1f)
                val targetLum = (128f + (lum - stretchMid) * stretchScale).coerceIn(0f, 255f)
                val lumRatio = (targetLum / lum).coerceIn(0.65f, 1.55f)
                rc *= lumRatio
                gc *= lumRatio
                bc *= lumRatio
            }
            val rOut = (r0 * invBlend + rc.coerceIn(0f, 255f) * blend).roundToInt().coerceIn(0, 255)
            val gOut = (g0 * invBlend + gc.coerceIn(0f, 255f) * blend).roundToInt().coerceIn(0, 255)
            val bOut = (b0 * invBlend + bc.coerceIn(0f, 255f) * blend).roundToInt().coerceIn(0, 255)
            out[i] = a or (rOut shl 16) or (gOut shl 8) or bOut
        }
        return out
    }

    /**
     * Calibrates SigLIP 2 image-image cosine similarity (typically 0.35..0.96 across domain shifts)
     * onto an intuitive [0..1] scale harmonized with DINOv3 global similarity.
     */
    fun calibrateSiglipScore(rawCosine: Float): Float {
        if (rawCosine <= 0.20f) return 0f
        return ((rawCosine - 0.18f) / 0.78f).coerceIn(0f, 1f)
    }

    /**
     * Fuses DINOv3 cutout structural similarity with SigLIP 2 cutout cross-domain semantic similarity.
     * In `SHAPE` mode, prioritizes DINOv3's fine structural geometry (0.60 vs 0.34).
     */
    fun fuseDualBackboneScore(
        dinoSem: Float,
        siglipScore: Float,
        mode: SearchMode = SearchMode.SHAPE
    ): Float {
        if (siglipScore < 0f) return dinoSem.coerceIn(0f, 1f)
        val base = if (mode == SearchMode.SHAPE) {
            0.60f * dinoSem + 0.34f * siglipScore + 0.06f * min(dinoSem, siglipScore)
        } else {
            0.52f * dinoSem + 0.42f * siglipScore + 0.06f * min(dinoSem, siglipScore)
        }
        val strongRescue = max(dinoSem, siglipScore) * 0.90f
        return max(base, strongRescue).coerceIn(0f, 1f)
    }

    /**
     * Cutout-First, Pure-Shape-Priority Stage-1 ranking:
     * - Scores background-erased DINOv3 product cutouts + 6 masked spatial zones + SigLIP 2 cutouts;
     * - Explicitly fuses the 144-d Pure Silhouette + Masked Edge-HOG + Solidity Shape Signature
     *   (100% environment-blind and 100% color-blind!) with gentle damping when outer silhouettes
     *   strongly disagree (e.g., tall chair vs wide sofa).
     */
    fun rankTopK(
        query: FloatArray,
        candidates: List<IndexedPhoto>,
        topK: Int = 64,
        minScore: Float = 0.22f,
        queryColor: FloatArray = FloatArray(0),
        queryFlipped: FloatArray? = null,
        extraQueryVectors: List<FloatArray> = emptyList(),
        queryPatchSummary384: FloatArray = FloatArray(0),
        extraQueryPatchSummaries384: List<FloatArray> = emptyList(),
        querySiglipVectors: List<FloatArray> = emptyList(),
        queryShapeSignatures: List<FloatArray> = emptyList(),
        galleryMean: FloatArray? = null,
        mode: SearchMode = SearchMode.SHAPE,
        excludeMediaIds: Set<Long> = emptySet()
    ): List<SearchMatch> {
        if (query.isEmpty() || candidates.isEmpty() || topK <= 0) return emptyList()
        val useMean = galleryMean != null && galleryMean.size == query.size
        val meanUnit = if (useMean) l2Normalize(galleryMean!!) else FloatArray(0)

        val rawViews = ArrayList<FloatArray>(2 + extraQueryVectors.size)
        rawViews.add(l2Normalize(query))
        if (queryFlipped != null && queryFlipped.size == query.size) {
            rawViews.add(l2Normalize(queryFlipped))
        }
        for (extra in extraQueryVectors) {
            if (extra.size == query.size) rawViews.add(l2Normalize(extra))
        }
        val adaptiveAlphas = FloatArray(rawViews.size) { i ->
            if (!useMean) 0f else {
                val align = dotProduct(rawViews[i], meanUnit).coerceIn(0f, 1f)
                (0.28f + 0.52f * align).coerceIn(0.28f, 0.80f)
            }
        }
        val centeredViews = if (useMean) {
            rawViews.mapIndexed { i, v -> applySoftMeanCentering(v, galleryMean, alpha = adaptiveAlphas[i]) }
        } else {
            rawViews
        }
        val candCenterAlpha = if (adaptiveAlphas.isNotEmpty()) adaptiveAlphas.average().toFloat() else MEAN_CENTER_ALPHA

        val qPatchNorms = buildList {
            if (queryPatchSummary384.size == DINO_DIM) add(l2Normalize(queryPatchSummary384))
            for (ep in extraQueryPatchSummaries384) {
                if (ep.size == DINO_DIM) add(l2Normalize(ep))
            }
        }
        val qSiglipNorms = querySiglipVectors
            .filter { it.size == SIGLIP_DIM }
            .map { l2Normalize(it) }
        val qShapeNorms = queryShapeSignatures
            .filter { it.size == SHAPE_SIG_DIM }
            .map { l2Normalize(it) }
        val qColorNorm = if (queryColor.isNotEmpty()) l2Normalize(queryColor) else FloatArray(0)
        val matches = ArrayList<SearchMatch>(candidates.size)

        for (item in candidates) {
            if (item.mediaId in excludeMediaIds) continue
            if (item.embedding.size != query.size) continue

            // 1) Primary background-erased DINOv3 cutout match
            val candCentered = if (useMean) applySoftMeanCentering(item.embedding, galleryMean, alpha = candCenterAlpha) else item.embedding
            var bestGlobal = 0f
            for (i in rawViews.indices) {
                val rawSim = dotProduct(rawViews[i], item.embedding).coerceIn(0f, 1f)
                val cenSim = if (useMean) dotProduct(centeredViews[i], candCentered).coerceIn(0f, 1f) else rawSim
                val blended = if (useMean) max(rawSim * 0.96f, 0.50f * cenSim + 0.50f * rawSim) else rawSim
                if (blended > bestGlobal) bestGlobal = blended
            }

            // 2) Background-erased 768-d sub-object cutouts (Left/Right masked halves for wide rooms)
            var bestSub768 = 0f
            for (reg in item.regions.regions768) {
                if (reg.size != query.size) continue
                val regCentered = if (useMean) applySoftMeanCentering(reg, galleryMean, alpha = candCenterAlpha) else reg
                for (i in rawViews.indices) {
                    val rawSim = dotProduct(rawViews[i], reg).coerceIn(0f, 1f)
                    val cenSim = if (useMean) dotProduct(centeredViews[i], regCentered).coerceIn(0f, 1f) else rawSim
                    val blended = if (useMean) max(rawSim * 0.96f, 0.50f * cenSim + 0.50f * rawSim) else rawSim
                    if (blended > bestSub768) bestSub768 = blended
                }
            }

            // 3) Free 6-zone masked spatial patch sub-regions
            var bestPatchSub = 0f
            if (qPatchNorms.isNotEmpty()) {
                for (sub in item.regions.patchSubs384) {
                    if (sub.size != DINO_DIM) continue
                    for (qp in qPatchNorms) {
                        val s = dotProduct(qp, sub).coerceIn(0f, 1f)
                        if (s > bestPatchSub) bestPatchSub = s
                    }
                }
            }

            val dinoSem = max(max(bestGlobal, bestSub768), bestPatchSub * 0.95f).coerceIn(0f, 1f)

            // 4) Background-erased Google SigLIP 2 cross-domain score
            var siglipScore = -1f
            if (qSiglipNorms.isNotEmpty() && item.siglipVectors.isNotEmpty()) {
                var bestSigRaw = 0f
                for (cv in item.siglipVectors) {
                    if (cv.size != SIGLIP_DIM) continue
                    for (qv in qSiglipNorms) {
                        val s = dotProduct(qv, cv)
                        if (s > bestSigRaw) bestSigRaw = s
                    }
                }
                siglipScore = calibrateSiglipScore(bestSigRaw)
            }

            // 5) Pure 144-d Silhouette + Masked Edge-HOG + Solidity Shape Signature (0% environment, 0% color!)
            var shapeScore = -1f
            if (qShapeNorms.isNotEmpty() && item.shapeSignatures.isNotEmpty()) {
                var bestShape = 0f
                for (cs in item.shapeSignatures) {
                    if (cs.size != SHAPE_SIG_DIM) continue
                    for (qs in qShapeNorms) {
                        val s = dotProduct(qs, cs).coerceIn(0f, 1f)
                        if (s > bestShape) bestShape = s
                    }
                }
                shapeScore = bestShape
            }

            val visualSem = fuseDualBackboneScore(dinoSem, siglipScore, mode = mode)
            val sem = if (shapeScore >= 0f) {
                val shapeW = when (mode) {
                    SearchMode.SHAPE -> 0.26f
                    SearchMode.BALANCED -> 0.18f
                    SearchMode.COLOR -> 0.12f
                }
                var fused = ((1f - shapeW) * visualSem + shapeW * shapeScore).coerceIn(0f, 1f)
                // Gently damp severe silhouette mismatches (e.g. tall chair vs wide low sofa) in SHAPE mode
                if (mode == SearchMode.SHAPE && shapeScore < 0.45f) {
                    fused *= (0.78f + 0.22f * (shapeScore / 0.45f))
                }
                fused.coerceIn(0f, 1f)
            } else {
                visualSem
            }

            val hasColor = qColorNorm.isNotEmpty() && item.colorHist.size == qColorNorm.size
            val col = if (hasColor) cosineSimilarity(qColorNorm, item.colorHist).coerceIn(0f, 1f) else 0f
            val finalScore = if (hasColor && mode.colorWeight > 0f) {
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
                        siglipScore = siglipScore,
                        shapeScore = shapeScore,
                        colorScore = col
                    )
                )
            }
        }
        matches.sortByDescending { it.score }
        return if (matches.size > topK) matches.subList(0, topK) else matches
    }

    /**
     * Compares two semantic version strings (e.g. "v2.0.0" vs "1.4.0").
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
