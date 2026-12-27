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
 * - `regions768`: 1..2 real cropped DINOv3 768-d embeddings (e.g. auto-detected subject,
 *   or Left/Right 62% showroom halves for wide photos).
 * - `patchSubs384`: 4 Gram-anchored spatial sub-region 384-d embeddings (Left/Right/Top/Bottom)
 *   extracted for free from Pass 1's 14x14 DINOv3 spatial patch grid.
 */
data class PhotoRegions(
    val regions768: List<FloatArray> = emptyList(),
    val patchSubs384: List<FloatArray> = emptyList()
)

data class PhotoFeatures(
    val semantic: FloatArray,
    val colorHist: FloatArray,
    val patchSummary384: FloatArray = FloatArray(0),
    val flippedSemantic: FloatArray? = null,
    val autoSubjectSemantic: FloatArray? = null,
    val autoSubjectFlippedSemantic: FloatArray? = null,
    val autoDetectedBox: NormalizedCropRect? = null,
    val localPatches: PatchSet? = null,
    val flippedLocalPatches: PatchSet? = null,
    val extraQueryVectors768: List<FloatArray> = emptyList(),
    val extraLocalPatchSets: List<PatchSet> = emptyList(),
    val regions: PhotoRegions = PhotoRegions()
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
    val regions: PhotoRegions = PhotoRegions()
)

data class SearchMatch(
    val photo: IndexedPhoto,
    val score: Float,
    val semanticScore: Float = score,
    val colorScore: Float = 0f,
    val localScore: Float = -1f,
    val geometryScore: Float = -1f,
    val zoomVerifyScore: Float = -1f,
    val localizedBox: NormalizedCropRect? = null,
    val isReranked: Boolean = false,
    val isZoomVerified: Boolean = false,
    val fromQueryExpansion: Boolean = false
)

data class BucketSummary(
    val name: String,
    val count: Int
)

object EmbeddingMath {

    const val COLOR_HIST_SIZE = 48    // 24 hue + 12 saturation + 12 value
    const val DINO_DIM = 384
    const val DINO_GLOBAL_DIM = DINO_DIM * 2 // 768 = [CLS || SalientPatchPool]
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
        isManuallyCropped: Boolean = false
    ): DinoExtracted {
        val patchCount = gridSize * gridSize
        val expectedTokens = patchOffset + patchCount
        require(flatTokens.size >= expectedTokens * dim && gridSize >= 4) {
            "Unexpected DINOv3 token tensor size: ${flatTokens.size}, expected >= ${expectedTokens * dim}"
        }

        val cls = l2NormalizeSlice(flatTokens, 0, dim)
        val patchPool = FloatArray(dim)
        val needAllPatches = buildLocalPatches || buildSubRegions
        val allPatchNorms = if (needAllPatches) Array(patchCount) { FloatArray(0) } else null
        val clsAligns = if (needAllPatches) FloatArray(patchCount) else null

        var weightSum = 0f
        for (p in 0 until patchCount) {
            val pVec = l2NormalizeSlice(flatTokens, (patchOffset + p) * dim, dim)
            val clsAlign = max(0.05f, dotProduct(pVec, cls))
            val spatialPrior = centerPrior(gridSize, p)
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
        val patchSummary = if (weightSum > 1e-9f) l2Normalize(patchPool) else cls

        val clsScale = sqrt(0.60f)
        val patchScale = sqrt(0.40f)
        val global = FloatArray(dim * 2)
        for (d in 0 until dim) {
            global[d] = cls[d] * clsScale
            global[dim + d] = patchSummary[d] * patchScale
        }
        val globalNorm = l2Normalize(global)

        // Extract 4 Gram-anchored spatial sub-regions (Left, Right, Top, Bottom 58% bands)
        val subRegions = if (buildSubRegions && allPatchNorms != null && clsAligns != null) {
            val bandEnd = ((gridSize * 0.58f).roundToInt()).coerceIn(2, gridSize - 1)
            val bandStart = (gridSize - bandEnd).coerceIn(1, gridSize - 2)
            fun poolBox(r0: Int, r1: Int, c0: Int, c1: Int): FloatArray {
                val acc = FloatArray(dim)
                for (r in r0 until r1) {
                    for (c in c0 until c1) {
                        val idx = r * gridSize + c
                        val vec = allPatchNorms[idx]
                        val w = max(0.1f, clsAligns[idx])
                        for (d in 0 until dim) acc[d] += vec[d] * w
                    }
                }
                return l2Normalize(acc)
            }
            listOf(
                poolBox(0, gridSize, 0, bandEnd),            // Left half
                poolBox(0, gridSize, bandStart, gridSize),   // Right half
                poolBox(0, bandEnd, 0, gridSize),            // Top half
                poolBox(bandStart, gridSize, 0, gridSize)    // Bottom half
            )
        } else {
            emptyList()
        }

        val localSet = if (buildLocalPatches && allPatchNorms != null && clsAligns != null) {
            val fgScores = computeForegroundScoresGrid(
                patches = allPatchNorms,
                clsAligns = clsAligns,
                gridSize = gridSize,
                dim = dim,
                useBorderContrast = !isManuallyCropped
            )
            if (foregroundOnlyForQuery) {
                val keepCount = if (isManuallyCropped) min(patchCount, 96) else min(patchCount, 76)
                val rankedIdx = (0 until patchCount).sortedByDescending { fgScores[it] }
                val peak = max(1e-6f, fgScores[rankedIdx[0]])
                val selected = rankedIdx
                    .take(keepCount)
                    .filter { fgScores[it] >= peak * 0.26f }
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

        // 1) Asymmetric Foreground Presence Score (no penalty for extra room clutter)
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

        val topCandOrder = (0 until cSize).sortedByDescending { cBestSim[it] }
        val supportCount = min(cSize, max(8, qSize / 2))
        var supportSum = 0f
        for (k in 0 until supportCount) {
            supportSum += cBestSim[topCandOrder[k]]
        }
        val candSupport = supportSum / supportCount
        val presenceScore = (0.85f * fwdPresence + 0.15f * candSupport).coerceIn(0f, 1f)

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
     * Stage-2 / Stage-3 score fusion with Appearance/Shape as the #1 primary benchmark.
     */
    fun fuseRerankedScore(
        semanticScore: Float,
        localPatchScore: Float,
        colorScore: Float,
        hasColor: Boolean,
        mode: SearchMode
    ): Float {
        if (!hasColor) {
            val wSem = if (mode == SearchMode.SHAPE) 0.36f else 0.44f
            return (semanticScore * wSem + localPatchScore * (1f - wSem)).coerceIn(0f, 1f)
        }
        return when (mode) {
            SearchMode.SHAPE -> (0.34f * semanticScore + 0.61f * localPatchScore + 0.05f * colorScore)
            SearchMode.BALANCED -> (0.36f * semanticScore + 0.49f * localPatchScore + 0.15f * colorScore)
            SearchMode.COLOR -> (0.28f * semanticScore + 0.34f * localPatchScore + 0.38f * colorScore)
        }.coerceIn(0f, 1f)
    }

    /**
     * Pure-Kotlin center-weighted 48-bin HSV histogram (24 Hue + 12 Sat + 12 Val).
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
     * Multi-Region, Multi-View, Mean-Centered Stage-1 ranking:
     * - Applies soft Gallery Mean Centering (`mu`) to cancel shared indoor/showroom background bias;
     * - Scores all query views (original, horizontal flip, auto-subject zoom, multi-angle queries, α-QE)
     *   against each candidate's full-frame embedding, real cropped 768-d sub-regions, AND
     *   4 Gram-anchored 384-d spatial sub-regions so multi-furniture showroom photos never miss recall!
     */
    fun rankTopK(
        query: FloatArray,
        candidates: List<IndexedPhoto>,
        topK: Int = 48,
        minScore: Float = 0.22f,
        queryColor: FloatArray = FloatArray(0),
        queryFlipped: FloatArray? = null,
        extraQueryVectors: List<FloatArray> = emptyList(),
        queryPatchSummary384: FloatArray = FloatArray(0),
        galleryMean: FloatArray? = null,
        mode: SearchMode = SearchMode.SHAPE,
        excludeMediaIds: Set<Long> = emptySet()
    ): List<SearchMatch> {
        if (query.isEmpty() || candidates.isEmpty() || topK <= 0) return emptyList()
        val useMean = galleryMean != null && galleryMean.size == query.size

        val rawViews = ArrayList<FloatArray>(2 + extraQueryVectors.size)
        rawViews.add(l2Normalize(query))
        if (queryFlipped != null && queryFlipped.size == query.size) {
            rawViews.add(l2Normalize(queryFlipped))
        }
        for (extra in extraQueryVectors) {
            if (extra.size == query.size) rawViews.add(l2Normalize(extra))
        }
        val centeredViews = if (useMean) {
            rawViews.map { applySoftMeanCentering(it, galleryMean) }
        } else {
            rawViews
        }

        val qPatchNorm = if (queryPatchSummary384.size == DINO_DIM) l2Normalize(queryPatchSummary384) else FloatArray(0)
        val qColorNorm = if (queryColor.isNotEmpty()) l2Normalize(queryColor) else FloatArray(0)
        val matches = ArrayList<SearchMatch>(candidates.size)

        for (item in candidates) {
            if (item.mediaId in excludeMediaIds) continue
            if (item.embedding.size != query.size) continue

            // 1) Global full-frame match (raw + mean-centered hybrid for high discrimination + intuitive scores)
            val candCentered = if (useMean) applySoftMeanCentering(item.embedding, galleryMean) else item.embedding
            var bestGlobal = 0f
            for (i in rawViews.indices) {
                val rawSim = dotProduct(rawViews[i], item.embedding).coerceIn(0f, 1f)
                val cenSim = if (useMean) dotProduct(centeredViews[i], candCentered).coerceIn(0f, 1f) else rawSim
                val blended = if (useMean) 0.55f * cenSim + 0.45f * rawSim else rawSim
                if (blended > bestGlobal) bestGlobal = blended
            }

            // 2) Real cropped 768-d sub-regions (e.g. Left/Right showroom halves or auto-subject crop)
            var bestSub768 = 0f
            for (reg in item.regions.regions768) {
                if (reg.size != query.size) continue
                val regCentered = if (useMean) applySoftMeanCentering(reg, galleryMean) else reg
                for (i in rawViews.indices) {
                    val rawSim = dotProduct(rawViews[i], reg).coerceIn(0f, 1f)
                    val cenSim = if (useMean) dotProduct(centeredViews[i], regCentered).coerceIn(0f, 1f) else rawSim
                    val blended = if (useMean) 0.55f * cenSim + 0.45f * rawSim else rawSim
                    if (blended > bestSub768) bestSub768 = blended
                }
            }

            // 3) Free 4-band spatial patch sub-regions (384-d Left/Right/Top/Bottom)
            var bestPatchSub = 0f
            if (qPatchNorm.isNotEmpty()) {
                for (sub in item.regions.patchSubs384) {
                    if (sub.size != DINO_DIM) continue
                    val s = dotProduct(qPatchNorm, sub).coerceIn(0f, 1f)
                    if (s > bestPatchSub) bestPatchSub = s
                }
            }

            val sem = max(max(bestGlobal, bestSub768), bestPatchSub * 0.94f).coerceIn(0f, 1f)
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
