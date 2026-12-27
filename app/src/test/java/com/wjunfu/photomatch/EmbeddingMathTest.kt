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
    fun byteArrayRoundTripPreservesFloats() {
        val orig = floatArrayOf(0.125f, -0.5f, 1.0f, 0.0f, 3.14159f)
        val decoded = EmbeddingMath.fromByteArray(EmbeddingMath.toByteArray(orig))
        assertEquals(orig.size, decoded.size)
        for (i in orig.indices) {
            assertEquals(orig[i], decoded[i], 1e-6f)
        }
    }

    @Test
    fun packAndUnpackRegionsInt8PreservesCosineFidelity() {
        val r1 = EmbeddingMath.l2Normalize(FloatArray(EmbeddingMath.DINO_GLOBAL_DIM) { i -> ((i % 17) - 8).toFloat() })
        val r2 = EmbeddingMath.l2Normalize(FloatArray(EmbeddingMath.DINO_GLOBAL_DIM) { i -> ((i % 11) - 5).toFloat() })
        val s1 = EmbeddingMath.l2Normalize(FloatArray(EmbeddingMath.DINO_DIM) { i -> ((i % 13) - 6).toFloat() })
        val orig = PhotoRegions(regions768 = listOf(r1, r2), patchSubs384 = listOf(s1))

        val packed = EmbeddingMath.packRegions(orig)
        val unpacked = EmbeddingMath.unpackRegions(packed)

        assertEquals(2, unpacked.regions768.size)
        assertEquals(1, unpacked.patchSubs384.size)
        assertTrue(EmbeddingMath.cosineSimilarity(r1, unpacked.regions768[0]) > 0.999f)
        assertTrue(EmbeddingMath.cosineSimilarity(r2, unpacked.regions768[1]) > 0.999f)
        assertTrue(EmbeddingMath.cosineSimilarity(s1, unpacked.patchSubs384[0]) > 0.999f)
    }

    @Test
    fun extractDinoV3FeaturesSkipsRegisterTokensFor14x14And16x16Grids() {
        val dim = EmbeddingMath.DINO_DIM
        for (grid in listOf(14, 16)) {
            val totalTokens = EmbeddingMath.DINO_PATCH_OFFSET + grid * grid
            val tokens = FloatArray(totalTokens * dim)
            // CLS = dim 0
            tokens[0] = 1f
            // Poison the 4 register tokens with huge noise on dim 99 — MUST be ignored!
            for (reg in 1..EmbeddingMath.DINO_REGISTER_TOKENS) {
                tokens[reg * dim + 99] = 100f
            }
            // Centered product block = dim 0; surrounding room = dim 1
            val lo = grid / 3
            val hi = grid - lo - 1
            for (p in 0 until grid * grid) {
                val r = p / grid
                val c = p % grid
                val base = (EmbeddingMath.DINO_PATCH_OFFSET + p) * dim
                if (r in lo..hi && c in lo..hi) {
                    tokens[base] = 1f
                } else {
                    tokens[base + 1] = 1f
                }
            }

            val ext = EmbeddingMath.extractDinoV3Features(
                flatTokens = tokens,
                gridSize = grid,
                buildSubRegions = true,
                buildLocalPatches = true,
                foregroundOnlyForQuery = false
            )
            assertEquals(EmbeddingMath.DINO_GLOBAL_DIM, ext.global768.size)
            assertEquals(0f, ext.global768[dim + 99], 1e-5f) // Register noise must NOT leak into patches
            assertEquals(4, ext.patchSubRegions384.size)
            assertNotNull(ext.localPatches)
            assertEquals(grid * grid, ext.localPatches!!.patches.size)

            val box = EmbeddingMath.detectForegroundSubjectBox(tokens, gridSize = grid)
            assertNotNull("expected foreground subject box for grid=$grid", box)
            assertTrue(box!!.area() in 0.14f..0.76f)
        }
    }

    @Test
    fun objectPresenceLocalizesSmallProductBoxAndRejectsScatteredClutter() {
        val partTL = EmbeddingMath.l2Normalize(floatArrayOf(1f, 0f, 0f, 0f, 0f))
        val partTR = EmbeddingMath.l2Normalize(floatArrayOf(0f, 1f, 0f, 0f, 0f))
        val partBL = EmbeddingMath.l2Normalize(floatArrayOf(0f, 0f, 1f, 0f, 0f))
        val partBR = EmbeddingMath.l2Normalize(floatArrayOf(0f, 0f, 0f, 1f, 0f))
        val wallBg = EmbeddingMath.l2Normalize(floatArrayOf(0f, 0f, 0f, 0f, 1f))

        val query = PatchSet(
            patches = arrayOf(partTL, partTR, partBL, partBR),
            weights = floatArrayOf(0.25f, 0.25f, 0.25f, 0.25f),
            gridSize = 16,
            rows = intArrayOf(4, 4, 5, 5),
            cols = intArrayOf(4, 5, 4, 5)
        )

        // Cluttered showroom with the exact product tucked in bottom-right [10..11, 11..12]
        val coherentPatches = Array(256) { wallBg }
        coherentPatches[10 * 16 + 11] = partTL
        coherentPatches[10 * 16 + 12] = partTR
        coherentPatches[11 * 16 + 11] = partBL
        coherentPatches[11 * 16 + 12] = partBR
        val coherentRoom = PatchSet(coherentPatches, FloatArray(256) { 1f / 256f }, gridSize = 16)

        val scatteredPatches = Array(256) { wallBg }
        scatteredPatches[0 * 16 + 0] = partTL
        scatteredPatches[0 * 16 + 15] = partTR
        scatteredPatches[15 * 16 + 0] = partBL
        scatteredPatches[15 * 16 + 15] = partBR
        val scatteredRoom = PatchSet(scatteredPatches, FloatArray(256) { 1f / 256f }, gridSize = 16)

        val resCoherent = EmbeddingMath.computeObjectPresenceMatch(query, coherentRoom)
        val resScattered = EmbeddingMath.computeObjectPresenceMatch(query, scatteredRoom)

        assertTrue(resCoherent.geometryScore > resScattered.geometryScore + 0.45f)
        assertTrue(resCoherent.combinedScore > resScattered.combinedScore + 0.15f)
        // Must accurately localize the bottom-right product box for Stage-3 Zoom Verify!
        assertNotNull(resCoherent.localizedCandidateBox)
        val box = resCoherent.localizedCandidateBox!!
        assertTrue("localized box should point to bottom-right: $box", box.left > 0.50f && box.top > 0.45f)
    }

    @Test
    fun galleryMeanCenteringCancelsSharedShowroomBias() {
        // Every photo shares a dominant indoor bias on dim 0; Sofa A has +dim1, Sofa B has +dim2
        val dim = 4
        val gallery = List(12) { idx ->
            val v = if (idx % 2 == 0) floatArrayOf(0.95f, 0.31f, 0f, 0f) else floatArrayOf(0.95f, 0f, 0.31f, 0f)
            IndexedPhoto(idx.toLong(), "u$idx", "p$idx.jpg", "展厅", "", idx.toLong(), EmbeddingMath.l2Normalize(v))
        }
        val mean = EmbeddingMath.computeGalleryMean(gallery, dim = dim)
        val sofaA = EmbeddingMath.l2Normalize(floatArrayOf(0.95f, 0.31f, 0f, 0f))
        val sofaB = EmbeddingMath.l2Normalize(floatArrayOf(0.95f, 0f, 0.31f, 0f))

        val rawGap = 1f - EmbeddingMath.cosineSimilarity(sofaA, sofaB)
        val cenA = EmbeddingMath.applySoftMeanCentering(sofaA, mean)
        val cenB = EmbeddingMath.applySoftMeanCentering(sofaB, mean)
        val cenGap = 1f - EmbeddingMath.cosineSimilarity(cenA, cenB)

        assertTrue("mean centering should strongly widen separation ($cenGap >> $rawGap)", cenGap > rawGap * 3f)
    }

    @Test
    fun rankTopKRecallsClutteredShowroomViaSubRegionVectorsAndAlphaQE() {
        val sofaA = EmbeddingMath.l2Normalize(FloatArray(EmbeddingMath.DINO_GLOBAL_DIM) { if (it == 0) 1f else 0f })
        val sofaB = EmbeddingMath.l2Normalize(FloatArray(EmbeddingMath.DINO_GLOBAL_DIM) { if (it == 1) 1f else 0f })
        val sofaASide = EmbeddingMath.l2Normalize(FloatArray(EmbeddingMath.DINO_GLOBAL_DIM) { if (it == 2) 1f else 0f })

        // Showroom photo whose full-frame global vector looks like Sofa B, but its RIGHT sub-region is Sofa A!
        val multiSofaShowroom = IndexedPhoto(
            mediaId = 42L,
            uri = "u42",
            displayName = "showroom_two_sofas.jpg",
            bucketName = "Camera",
            relativePath = "",
            dateModified = 10L,
            embedding = sofaB,
            regions = PhotoRegions(regions768 = listOf(sofaA))
        )
        val wrongPhoto = IndexedPhoto(
            mediaId = 99L,
            uri = "u99",
            displayName = "other.jpg",
            bucketName = "Camera",
            relativePath = "",
            dateModified = 11L,
            embedding = sofaB
        )

        val ranked = EmbeddingMath.rankTopK(
            query = sofaA,
            candidates = listOf(wrongPhoto, multiSofaShowroom),
            topK = 5,
            minScore = 0.25f,
            mode = SearchMode.SHAPE
        )
        assertEquals(1, ranked.size)
        assertEquals(42L, ranked[0].photo.mediaId)
        assertTrue(ranked[0].score > 0.98f)

        // Verify α-QE expands query toward verified neighbor angle
        val verified = listOf(SearchMatch(IndexedPhoto(5, "u5", "a.jpg", "c", "", 1L, sofaASide), score = 0.85f))
        val qe = EmbeddingMath.buildAlphaQueryExpansion(sofaA, verified)
        assertNotNull(qe)
        assertTrue(EmbeddingMath.cosineSimilarity(qe!!, sofaASide) > 0.40f)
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
    fun compareSemVerHandlesMajorBump() {
        assertTrue(EmbeddingMath.compareSemVer("v2.0.0", "1.4.0") > 0)
        assertEquals(0, EmbeddingMath.compareSemVer("v2.0.0", "2.0.0"))
        assertTrue(EmbeddingMath.compareSemVer("v1.4.0", "2.0.0") < 0)
    }
}
