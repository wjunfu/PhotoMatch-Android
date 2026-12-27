package com.wjunfu.photomatch

import org.junit.Assert.assertEquals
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
    fun byteArrayRoundTripPreservesFloats() {
        val orig = floatArrayOf(0.125f, -0.5f, 1.0f, 0.0f, 3.14159f)
        val decoded = EmbeddingMath.fromByteArray(EmbeddingMath.toByteArray(orig))
        assertEquals(orig.size, decoded.size)
        for (i in orig.indices) {
            assertEquals(orig[i], decoded[i], 1e-6f)
        }
    }

    @Test
    fun rankTopKOrdersByCosineSimilarityAndFiltersBelowThreshold() {
        val q = floatArrayOf(1f, 0f, 0f)
        val items = listOf(
            IndexedPhoto(1, "u1", "far.jpg", "DCIM", "", 1L, EmbeddingMath.l2Normalize(floatArrayOf(0f, 1f, 0f))),
            IndexedPhoto(2, "u2", "best.jpg", "新款", "", 2L, EmbeddingMath.l2Normalize(floatArrayOf(0.99f, 0.1f, 0f))),
            IndexedPhoto(3, "u3", "mid.jpg", "新款", "", 3L, EmbeddingMath.l2Normalize(floatArrayOf(0.7f, 0.7f, 0f)))
        )
        val ranked = EmbeddingMath.rankTopK(q, items, topK = 2, minScore = 0.25f)
        assertEquals(2, ranked.size)
        assertEquals(2L, ranked[0].photo.mediaId)
        assertEquals(3L, ranked[1].photo.mediaId)
        assertTrue(ranked[0].score > ranked[1].score)
    }
}
