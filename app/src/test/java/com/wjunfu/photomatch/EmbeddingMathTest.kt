package com.wjunfu.photomatch

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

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
        val norm = kotlin.math.sqrt((blended[0] * blended[0] + blended[1] * blended[1]).toDouble())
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
    fun rankTopKFusesColorAndExcludesSelf() {
        val qSem = EmbeddingMath.l2Normalize(floatArrayOf(1f, 0f, 0f))
        val qCol = EmbeddingMath.l2Normalize(floatArrayOf(1f, 0f, 0f, 0f))
        val items = listOf(
            // Self photo should be excluded when excludeMediaId = 10
            IndexedPhoto(10, "u0", "self.jpg", "新款", "", 1L, qSem, qCol),
            // Same shape, wrong color
            IndexedPhoto(1, "u1", "wrong_color.jpg", "新款", "", 2L,
                EmbeddingMath.l2Normalize(floatArrayOf(0.95f, 0.3f, 0f)),
                EmbeddingMath.l2Normalize(floatArrayOf(0f, 1f, 0f, 0f))),
            // Same shape + same color -> should rank #1 under BALANCED & COLOR
            IndexedPhoto(2, "u2", "same_color.jpg", "新款", "", 3L,
                EmbeddingMath.l2Normalize(floatArrayOf(0.92f, 0.35f, 0f)),
                qCol)
        )
        val ranked = EmbeddingMath.rankTopK(
            query = qSem,
            candidates = items,
            topK = 5,
            minScore = 0.25f,
            queryColor = qCol,
            mode = SearchMode.BALANCED,
            excludeMediaId = 10L
        )
        assertEquals(2, ranked.size)
        assertEquals(2L, ranked[0].photo.mediaId)
        assertEquals(1L, ranked[1].photo.mediaId)
        assertTrue(ranked[0].score > ranked[1].score)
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
        assertTrue(EmbeddingMath.compareSemVer("v1.2.0", "1.1.0") > 0)
        assertTrue(EmbeddingMath.compareSemVer("v1.1.1", "1.1.0") > 0)
        assertEquals(0, EmbeddingMath.compareSemVer("v1.1.0", "1.1.0"))
        assertTrue(EmbeddingMath.compareSemVer("v1.0.9", "1.1.0") < 0)
    }
}
