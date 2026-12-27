package com.wjunfu.photomatch

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.sqrt

class EmbeddingMathTest {

    @Test
    fun l2NormalizeProducesUnitVector() {
        val v = EmbeddingMath.l2Normalize(floatArrayOf(3f, 4f))
        assertEquals(0.6f, v[0], 1e-5f)
        assertEquals(0.8f, v[1], 1e-5f)
    }

    @Test
    fun blendNormalizedCombinesFullAndCenterVectors() {
        val full = floatArrayOf(1f, 0f)
        val center = floatArrayOf(0f, 1f)
        val blended = EmbeddingMath.blendNormalized(full, center, primaryWeight = 0.7f)
        assertTrue(blended[0] > blended[1])
        val norm = sqrt((blended[0] * blended[0] + blended[1] * blended[1]).toDouble())
        assertEquals(1.0, norm, 1e-5)
    }

    @Test
    fun byteArrayRoundTripPreservesFloats() {
        val orig = floatArrayOf(0.125f, -0.5f, 1.0f, 0.0f, 3.14159f)
        val decoded = EmbeddingMath.fromByteArray(EmbeddingMath.toByteArray(orig))
        assertEquals(orig.size, decoded.size)
        for (i in orig.indices) {
            assertEquals(orig[i], decoded[i], 1e-6f)
        }
    }

    @Test
    fun hsvHistogramDistinguishesRedFromBlue() {
        val w = 32
        val h = 32
        val redPixels = IntArray(w * h) { 0xFFFF2020.toInt() }
        val red2Pixels = IntArray(w * h) { 0xFFEE2828.toInt() }
        val bluePixels = IntArray(w * h) { 0xFF2040FF.toInt() }

        val hRed = EmbeddingMath.computeHsvHistogram(redPixels, w, h)
        val hRed2 = EmbeddingMath.computeHsvHistogram(red2Pixels, w, h)
        val hBlue = EmbeddingMath.computeHsvHistogram(bluePixels, w, h)

        assertEquals(EmbeddingMath.COLOR_HIST_SIZE, hRed.size)
        val sameColor = EmbeddingMath.cosineSimilarity(hRed, hRed2)
        val diffColor = EmbeddingMath.cosineSimilarity(hRed, hBlue)
        assertTrue("expected red-red ($sameColor) > red-blue ($diffColor)", sameColor > diffColor + 0.25f)
    }

    @Test
    fun extractDinoFeaturesBuildsFull256ForCandidateAndSalientForegroundForQuery() {
        val dim = EmbeddingMath.DINO_DIM
        val tokens = FloatArray(EmbeddingMath.DINO_TOKENS * dim)
        // CLS emphasizes dim 0 (the sofa)
        tokens[0] = 1f
        // Center 6x6 product block points to dim 0; surrounding room/walls point to dim 1
        for (p in 0 until 256) {
            val r = p / 16
            val c = p % 16
            val base = (p + 1) * dim
            if (r in 5..10 && c in 5..10) {
                tokens[base] = 1f
            } else {
                tokens[base + 1] = 1f
            }
        }

        val (globalVec, candPatches) = EmbeddingMath.extractDinoFeatures(
            tokens,
            buildLocalPatches = true,
            foregroundOnlyForQuery = false
        )
        assertEquals(EmbeddingMath.DINO_GLOBAL_DIM, globalVec.size)
        assertEquals(1.0, sqrt(globalVec.sumOf { (it * it).toDouble() }), 1e-4)
        assertNotNull(candPatches)
        assertEquals(256, candPatches!!.patches.size)

        val (_, queryPatches) = EmbeddingMath.extractDinoFeatures(
            tokens,
            buildLocalPatches = true,
            foregroundOnlyForQuery = true,
            isManuallyCropped = false
        )
        assertNotNull(queryPatches)
        assertTrue("query foreground patches should filter out background", queryPatches!!.patches.size <= 72)
        assertEquals(1.0f, queryPatches.weights.sum(), 1e-4f)

        // Auto foreground subject box should localize the centered 6x6 product tightly
        val box = EmbeddingMath.detectForegroundSubjectBox(tokens)
        assertNotNull("expected foreground subject bounding box", box)
        assertTrue(box!!.left > 0.15f && box.right < 0.85f)
        assertTrue(box.top > 0.15f && box.bottom < 0.85f)
    }

    @Test
    fun objectPresencePrefersCoherentProductInClutteredRoomOverScatteredParts() {
        val partTL = EmbeddingMath.l2Normalize(floatArrayOf(1f, 0f, 0f, 0f, 0f))
        val partTR = EmbeddingMath.l2Normalize(floatArrayOf(0f, 1f, 0f, 0f, 0f))
        val partBL = EmbeddingMath.l2Normalize(floatArrayOf(0f, 0f, 1f, 0f, 0f))
        val partBR = EmbeddingMath.l2Normalize(floatArrayOf(0f, 0f, 0f, 1f, 0f))
        val wallBg = EmbeddingMath.l2Normalize(floatArrayOf(0f, 0f, 0f, 0f, 1f))

        // Query product is a contiguous 2x2 structure at rows [4..5], cols [4..5] on a 16x16 grid
        val query = PatchSet(
            patches = arrayOf(partTL, partTR, partBL, partBR),
            weights = floatArrayOf(0.25f, 0.25f, 0.25f, 0.25f),
            gridSize = 16,
            rows = intArrayOf(4, 4, 5, 5),
            cols = intArrayOf(4, 5, 4, 5)
        )

        // Candidate A: Cluttered showroom (16x16 = mostly wallBg), with the EXACT same 2x2 product
        // tucked cleanly into the bottom-right corner at rows [10..11], cols [11..12]
        val coherentPatches = Array(256) { wallBg }
        coherentPatches[10 * 16 + 11] = partTL
        coherentPatches[10 * 16 + 12] = partTR
        coherentPatches[11 * 16 + 11] = partBL
        coherentPatches[11 * 16 + 12] = partBR
        val coherentRoom = PatchSet(coherentPatches, FloatArray(256) { 1f / 256f }, gridSize = 16)

        // Candidate B: False positive where the 4 textures appear SCATTERED in 4 opposite corners
        val scatteredPatches = Array(256) { wallBg }
        scatteredPatches[0 * 16 + 0] = partTL
        scatteredPatches[0 * 16 + 15] = partTR
        scatteredPatches[15 * 16 + 0] = partBL
        scatteredPatches[15 * 16 + 15] = partBR
        val scatteredRoom = PatchSet(scatteredPatches, FloatArray(256) { 1f / 256f }, gridSize = 16)

        val resCoherent = EmbeddingMath.computeObjectPresenceMatch(query, coherentRoom)
        val resScattered = EmbeddingMath.computeObjectPresenceMatch(query, scatteredRoom)

        assertTrue(
            "coherent geometry (${resCoherent.geometryScore}) should decisively beat scattered (${resScattered.geometryScore})",
            resCoherent.geometryScore > resScattered.geometryScore + 0.45f
        )
        assertTrue(
            "coherent cluttered showroom (${resCoherent.combinedScore}) must outrank scattered false match (${resScattered.combinedScore})",
            resCoherent.combinedScore > resScattered.combinedScore + 0.15f
        )
    }

    @Test
    fun rankTopKSupportsFlipTtaAutoSubjectViewsAndExcludesSelf() {
        val qOrig = EmbeddingMath.l2Normalize(floatArrayOf(1f, 0f, 0f))
        val qFlip = EmbeddingMath.l2Normalize(floatArrayOf(0f, 1f, 0f))
        val qAutoSub = EmbeddingMath.l2Normalize(floatArrayOf(0f, 0f, 1f))
        val qCol = EmbeddingMath.l2Normalize(floatArrayOf(1f, 0f, 0f, 0f))
        val items = listOf(
            IndexedPhoto(10, "u0", "self.jpg", "沙发", "", 1L, qOrig, qCol),
            // Matches auto-zoomed subject embedding!
            IndexedPhoto(3, "u3", "cluttered_same.jpg", "沙发", "", 4L, qAutoSub, qCol),
            // Matches horizontal flip view!
            IndexedPhoto(2, "u2", "mirrored_same.jpg", "沙发", "", 3L, qFlip, qCol)
        )
        val ranked = EmbeddingMath.rankTopK(
            query = qOrig,
            candidates = items,
            topK = 5,
            minScore = 0.25f,
            queryColor = qCol,
            queryFlipped = qFlip,
            extraQueryVectors = listOf(qAutoSub),
            mode = SearchMode.SHAPE,
            excludeMediaId = 10L
        )
        assertEquals(2, ranked.size)
        assertTrue(ranked.all { it.score >= 0.99f })
    }

    @Test
    fun fuseRerankedScorePrioritizesObjectShapeInShapeMode() {
        val highShape = EmbeddingMath.fuseRerankedScore(0.75f, 0.92f, 0.30f, hasColor = true, mode = SearchMode.SHAPE)
        val wrongShapeSameColor = EmbeddingMath.fuseRerankedScore(0.75f, 0.50f, 0.98f, hasColor = true, mode = SearchMode.SHAPE)
        assertTrue(
            "SHAPE mode must strongly prefer matching shape ($highShape) over color-only match ($wrongShapeSameColor)",
            highShape > wrongShapeSameColor + 0.18f
        )
    }

    @Test
    fun normalizedCropRectBoundsAndFullFrameCheck() {
        assertTrue(NormalizedCropRect().isFullFrame())
        assertFalse(NormalizedCropRect(0.2f, 0.2f, 0.8f, 0.8f).isFullFrame())
        val clamped = NormalizedCropRect(-0.5f, 0.99f, 0.1f, 1.5f).normalized()
        assertTrue(clamped.left >= 0f && clamped.right <= 1f && clamped.right > clamped.left)
        assertTrue(clamped.top >= 0f && clamped.bottom <= 1f && clamped.bottom > clamped.top)
    }

    @Test
    fun compareSemVerHandlesTagsAndPatchVersions() {
        assertTrue(EmbeddingMath.compareSemVer("v1.4.0", "1.3.0") > 0)
        assertTrue(EmbeddingMath.compareSemVer("v1.3.1", "1.3.0") > 0)
        assertEquals(0, EmbeddingMath.compareSemVer("v1.4.0", "1.4.0"))
        assertTrue(EmbeddingMath.compareSemVer("v1.2.9", "1.3.0") < 0)
    }
}
