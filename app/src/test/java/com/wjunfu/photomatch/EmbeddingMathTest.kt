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
    fun extractDinoFeaturesBuilds768dGlobalAnd64LocalPatches() {
        val dim = EmbeddingMath.DINO_DIM
        val tokens = FloatArray(EmbeddingMath.DINO_TOKENS * dim)
        // CLS token emphasizes dim 0
        tokens[0] = 1f
        // Center patches align with CLS (dim 0), border patches point to dim 1
        for (p in 0 until 256) {
            val r = p / 16
            val c = p % 16
            val base = (p + 1) * dim
            if (r in 4..11 && c in 4..11) {
                tokens[base] = 1f
            } else {
                tokens[base + 1] = 1f
            }
        }
        val (globalVec, patchSet) = EmbeddingMath.extractDinoFeatures(tokens, buildLocalPatches = true)
        assertEquals(EmbeddingMath.DINO_GLOBAL_DIM, globalVec.size)
        val norm = sqrt(globalVec.sumOf { (it * it).toDouble() })
        assertEquals(1.0, norm, 1e-4)
        // Salient foreground patches (dim 0) should dominate the patch-pool half over background (dim 1)
        assertTrue(globalVec[dim] > globalVec[dim + 1])

        assertNotNull(patchSet)
        assertEquals(64, patchSet!!.patches.size)
        assertEquals(64, patchSet.weights.size)
        assertEquals(1.0f, patchSet.weights.sum(), 1e-4f)
    }

    @Test
    fun localPatchSimilarityHandlesShiftedPartsAndAsymmetricCrops() {
        val partA = EmbeddingMath.l2Normalize(floatArrayOf(1f, 0f, 0f, 0f))
        val partB = EmbeddingMath.l2Normalize(floatArrayOf(0f, 1f, 0f, 0f))
        val bg = EmbeddingMath.l2Normalize(floatArrayOf(0f, 0f, 1f, 0f))
        val other = EmbeddingMath.l2Normalize(floatArrayOf(0f, 0f, 0f, 1f))

        // Cropped query contains only product parts A & B
        val queryCrop = PatchSet(
            patches = arrayOf(partA, partB),
            weights = floatArrayOf(0.5f, 0.5f)
        )
        // Showroom photo has parts B & A in swapped positions plus lots of wall background
        val matchingRoom = PatchSet(
            patches = arrayOf(bg, bg, partB, partA, bg, bg),
            weights = floatArrayOf(0.15f, 0.15f, 0.2f, 0.2f, 0.15f, 0.15f)
        )
        val unrelatedRoom = PatchSet(
            patches = arrayOf(bg, other, other, bg),
            weights = floatArrayOf(0.25f, 0.25f, 0.25f, 0.25f)
        )

        val simMatch = EmbeddingMath.computeLocalPatchSimilarity(queryCrop, matchingRoom, asymmetricForCrop = true)
        val simOther = EmbeddingMath.computeLocalPatchSimilarity(queryCrop, unrelatedRoom, asymmetricForCrop = true)
        assertTrue("expected shifted crop match ($simMatch) >> unrelated ($simOther)", simMatch > 0.85f && simMatch > simOther + 0.6f)
    }

    @Test
    fun rankTopKSupportsFlipTtaAndExcludesSelf() {
        val qOrig = EmbeddingMath.l2Normalize(floatArrayOf(1f, 0f, 0f))
        val qFlip = EmbeddingMath.l2Normalize(floatArrayOf(0f, 1f, 0f))
        val qCol = EmbeddingMath.l2Normalize(floatArrayOf(1f, 0f, 0f, 0f))
        val items = listOf(
            // Self photo should be excluded when excludeMediaId = 10
            IndexedPhoto(10, "u0", "self.jpg", "沙发", "", 1L, qOrig, qCol),
            // Mirrored angle of the exact same sofa (matches qFlip!)
            IndexedPhoto(2, "u2", "mirrored_same.jpg", "沙发", "", 3L, qFlip, qCol),
            // Weak match
            IndexedPhoto(1, "u1", "other.jpg", "沙发", "", 2L,
                EmbeddingMath.l2Normalize(floatArrayOf(0.4f, 0.3f, 0.86f)),
                EmbeddingMath.l2Normalize(floatArrayOf(0f, 1f, 0f, 0f)))
        )
        val ranked = EmbeddingMath.rankTopK(
            query = qOrig,
            candidates = items,
            topK = 5,
            minScore = 0.25f,
            queryColor = qCol,
            queryFlipped = qFlip,
            mode = SearchMode.BALANCED,
            excludeMediaId = 10L
        )
        assertEquals(2, ranked.size)
        assertEquals(2L, ranked[0].photo.mediaId)
        assertEquals(1.0f, ranked[0].score, 1e-4f)
        assertTrue(ranked[0].score > ranked[1].score + 0.4f)
    }

    @Test
    fun fuseRerankedScorePrioritizesLocalDetailsInShapeMode() {
        val highLocal = EmbeddingMath.fuseRerankedScore(0.75f, 0.92f, 0.40f, hasColor = true, mode = SearchMode.SHAPE)
        val lowLocal = EmbeddingMath.fuseRerankedScore(0.75f, 0.50f, 0.95f, hasColor = true, mode = SearchMode.SHAPE)
        assertTrue("SHAPE mode should prefer local structural match ($highLocal) over color-only match ($lowLocal)", highLocal > lowLocal)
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
        assertTrue(EmbeddingMath.compareSemVer("v1.3.0", "1.2.0") > 0)
        assertTrue(EmbeddingMath.compareSemVer("v1.1.1", "1.1.0") > 0)
        assertEquals(0, EmbeddingMath.compareSemVer("v1.3.0", "1.3.0"))
        assertTrue(EmbeddingMath.compareSemVer("v1.0.9", "1.1.0") < 0)
    }
}
