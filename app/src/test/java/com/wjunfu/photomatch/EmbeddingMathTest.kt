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
            assertEquals(6, ext.patchSubRegions384.size)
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
    fun siglipInt8PackingAndDualBackboneRescueRealShotPhoto() {
        val sigQuery = EmbeddingMath.l2Normalize(FloatArray(EmbeddingMath.SIGLIP_DIM) { i -> if (i % 5 == 0) 1f else 0.1f })
        val sigOther = EmbeddingMath.l2Normalize(FloatArray(EmbeddingMath.SIGLIP_DIM) { i -> if (i % 5 == 2) 1f else 0.05f })
        val packed = EmbeddingMath.packFloatListInt8(listOf(sigQuery, sigOther))
        val unpacked = EmbeddingMath.unpackFloatListInt8(packed)
        assertEquals(2, unpacked.size)
        assertTrue(EmbeddingMath.cosineSimilarity(sigQuery, unpacked[0]) > 0.998f)

        // Simulate white-bg query vs warm-lit real-shot photo: DINOv3 is moderate (0.50), but SigLIP 2 locks strongly!
        val dinoQuery = EmbeddingMath.l2Normalize(FloatArray(EmbeddingMath.DINO_GLOBAL_DIM) { if (it == 0) 1f else 0f })
        val dinoMod = EmbeddingMath.l2Normalize(FloatArray(EmbeddingMath.DINO_GLOBAL_DIM) { if (it == 0) 0.50f else if (it == 1) 0.866f else 0f })
        val dinoDecoy = EmbeddingMath.l2Normalize(FloatArray(EmbeddingMath.DINO_GLOBAL_DIM) { if (it == 0) 0.62f else if (it == 2) 0.78f else 0f })

        val realShot = IndexedPhoto(1L, "u1", "real_showroom.jpg", "实拍", "", 1L, dinoMod, siglipVectors = listOf(sigQuery))
        val decoy = IndexedPhoto(2L, "u2", "wrong_studio.jpg", "网图", "", 2L, dinoDecoy, siglipVectors = listOf(sigOther))

        val ranked = EmbeddingMath.rankTopK(
            query = dinoQuery,
            candidates = listOf(decoy, realShot),
            topK = 5,
            minScore = 0.20f,
            querySiglipVectors = listOf(sigQuery),
            mode = SearchMode.SHAPE
        )
        assertEquals(2, ranked.size)
        assertEquals("SigLIP 2 should rescue the real-shot photo above the studio decoy", 1L, ranked[0].photo.mediaId)
        assertTrue(ranked[0].siglipScore > 0.90f)
    }

    @Test
    fun normalizeRealPhotoLightingNeutralizesWarmYellowCast() {
        // Simulated warm 2800K showroom image: strong R, medium G, weak B
        val warm = IntArray(64 * 64) { i ->
            val v = 90 + (i % 40)
            val r = (v * 1.35f).toInt().coerceAtMost(255)
            val g = (v * 1.05f).toInt().coerceAtMost(255)
            val b = (v * 0.68f).toInt().coerceAtMost(255)
            (0xFF shl 24) or (r shl 16) or (g shl 8) or b
        }
        val fixed = EmbeddingMath.normalizeRealPhotoLighting(warm)
        fun meanChannelDiff(pixels: IntArray): Double {
            var rSum = 0.0
            var bSum = 0.0
            for (px in pixels) {
                rSum += (px ushr 16) and 0xFF
                bSum += px and 0xFF
            }
            return (rSum - bSum) / pixels.size
        }
        val beforeGap = meanChannelDiff(warm)
        val afterGap = meanChannelDiff(fixed)
        assertTrue("Expected warm R-B color cast to drop significantly ($afterGap < $beforeGap)", afterGap < beforeGap * 0.75)
    }

    @Test
    fun visualAiRerankerParsesJsonWithThinkBlocksAndPromotesRealShotMatches() {
        val raw = """
            <think>Comparing #12 and #4 against query silhouette...</think>
            ```json
            {
              "matches": [
                {"id": "#12", "confidence": 95, "verdict": "同款实拍", "reason": "弧形扶手与胡桃木锥脚一致"},
                {"id": 2, "confidence": 82, "verdict": "同款异色", "reason": "靠背拉点造型一致"}
              ]
            }
            ```
        """.trimIndent()
        val verdicts = VisualAiReranker.parseVisualRerankJson(raw, maxCandidateNumber = 16)
        assertEquals(2, verdicts.size)
        assertEquals(12, verdicts[0].candidateNumber)
        assertEquals(95, verdicts[0].confidence)
        assertEquals("同款实拍", verdicts[0].verdict)

        val dummyVec = floatArrayOf(1f, 0f)
        val cands = (1..12).map { i ->
            SearchMatch(
                photo = IndexedPhoto(i.toLong(), "u$i", "p$i.jpg", "展厅", "", i.toLong(), dummyVec),
                score = 0.80f - i * 0.02f
            )
        }
        val promoted = VisualAiReranker.applyAiVisualRerank(cands, verdicts)
        assertEquals(12, promoted.size)
        assertEquals(12L, promoted[0].photo.mediaId)
        assertEquals("同款实拍", promoted[0].aiVerdict)
        assertEquals(2L, promoted[1].photo.mediaId)
        assertEquals(1L, promoted[2].photo.mediaId)
    }

    @Test
    fun visualAiSourcingKeywordsParserExtractsMultilingualLists() {
        val raw = """{"summary":"奶油风弧形羊羔绒三人沙发","cn":["奶油风弧形沙发 1688"],"en":["curved boucle sofa"],"ru":["диван букле изогнутый"]}"""
        val res = VisualAiReranker.parseSourcingKeywordsJson(raw)
        assertEquals("奶油风弧形羊羔绒三人沙发", res.summary)
        assertEquals(listOf("奶油风弧形沙发 1688"), res.cnKeywords)
        assertEquals(listOf("curved boucle sofa"), res.enKeywords)
        assertEquals(listOf("диван букле изогнутый"), res.ruKeywords)
    }

    @Test
    fun webSourcingScriptsRespectsGuardsAndBuildsValidPayloads() {
        assertTrue(WebSourcingScripts.shouldInjectAutoUpload(SourcingEngine.ALIBABA_1688, "https://www.1688.com/"))
        assertFalse(WebSourcingScripts.shouldInjectAutoUpload(SourcingEngine.ALIBABA_1688, "https://s.1688.com/youyuan/index.htm?tab=imageSearch"))
        assertFalse(WebSourcingScripts.shouldInjectAutoUpload(SourcingEngine.TAOBAO, "https://login.taobao.com/member/login.jhtml"))
        assertFalse(WebSourcingScripts.shouldInjectAutoUpload(SourcingEngine.GOOGLE_LENS, "https://www.google.com/sorry/index"))
        assertFalse(WebSourcingScripts.shouldInjectAutoUpload(SourcingEngine.YANDEX, "https://yandex.com/showcaptcha"))
        assertTrue(WebSourcingScripts.shouldInjectAutoUpload(SourcingEngine.YANDEX, "https://yandex.com/images/"))
        assertFalse(WebSourcingScripts.shouldInjectAutoUpload(SourcingEngine.YANDEX, "https://yandex.com/images/search?cbir_id=123"))

        for (eng in SourcingEngine.entries) {
            val js = WebSourcingScripts.buildAutoUploadScript(eng, "AAAA")
            assertTrue("Script for $eng should embed base64 payload", js.contains("AAAA"))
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
    fun cutoutCompositeErasesRoomBackgroundAndShapeSignatureIgnoresColorAndRoom() {
        val sz = ProductShapeMath.SHAPE_GRID
        // Build a synthetic wide low sofa silhouette (x in 16..111, y in 52..100) vs a tall narrow chair (x in 46..82, y in 16..112)
        val sofaMask = FloatArray(sz * sz)
        val chairMask = FloatArray(sz * sz)
        for (y in 0 until sz) {
            for (x in 0 until sz) {
                if (x in 16..111 && y in 52..100) sofaMask[y * sz + x] = 1f
                if (x in 46..82 && y in 16..112) chairMask[y * sz + x] = 1f
            }
        }
        // Photo A: Cream sofa inside DARK WARM showroom (dark brown floor/walls)
        val sofaWarmRoom = IntArray(sz * sz) { i ->
            if (sofaMask[i] > 0.5f) 0xFFE8DFD0.toInt() else 0xFF3A281A.toInt()
        }
        // Photo B: Exact same sofa in DARK BLUE fabric inside BRIGHT WHITE studio
        val sofaWhiteStudio = IntArray(sz * sz) { i ->
            if (sofaMask[i] > 0.5f) 0xFF28466E.toInt() else 0xFFFFFFFF.toInt()
        }
        // Photo C: Tall narrow chair inside the EXACT SAME DARK WARM showroom as Photo A!
        val chairSameWarmRoom = IntArray(sz * sz) { i ->
            if (chairMask[i] > 0.5f) 0xFFE8DFD0.toInt() else 0xFF3A281A.toInt()
        }

        val isoSofaA = ProductShapeMath.compositeCutoutOnStudioBg(sofaWarmRoom, sz, sz, sofaMask, sz, sz)
        val isoSofaB = ProductShapeMath.compositeCutoutOnStudioBg(sofaWhiteStudio, sz, sz, sofaMask, sz, sz)
        val isoChairC = ProductShapeMath.compositeCutoutOnStudioBg(chairSameWarmRoom, sz, sz, chairMask, sz, sz)

        // Verify background corner pixel is physically erased to uniform #F2F2F2 regardless of original room!
        val studioPx = (0xFF shl 24) or (ProductShapeMath.STUDIO_BG_R shl 16) or (ProductShapeMath.STUDIO_BG_G shl 8) or ProductShapeMath.STUDIO_BG_B
        assertEquals(studioPx, isoSofaA[0])
        assertEquals(studioPx, isoSofaB[0])
        assertEquals(studioPx, isoChairC[0])

        val sigA = ProductShapeMath.computeShapeSignature(isoSofaA, sofaMask, sz)
        val sigB = ProductShapeMath.computeShapeSignature(isoSofaB, sofaMask, sz)
        val sigChair = ProductShapeMath.computeShapeSignature(isoChairC, chairMask, sz)

        val sameShapeDiffColorAndRoom = EmbeddingMath.cosineSimilarity(sigA, sigB)
        val diffShapeSameRoomAndColor = EmbeddingMath.cosineSimilarity(sigA, sigChair)
        assertTrue(
            "Same sofa shape across different color & room ($sameShapeDiffColorAndRoom) must decisively beat different chair shape in same room ($diffShapeSameRoomAndColor)",
            sameShapeDiffColorAndRoom > diffShapeSameRoomAndColor + 0.25f
        )

        // Verify foreground-only HSV ignores the dark brown showroom background completely
        val fgHist = EmbeddingMath.computeHsvHistogram(sofaWarmRoom, sz, sz, foregroundMask = sofaMask)
        val fgStudioHist = EmbeddingMath.computeHsvHistogram(
            IntArray(sz * sz) { i -> if (sofaMask[i] > 0.5f) 0xFFE8DFD0.toInt() else 0xFF00FF00.toInt() },
            sz, sz, foregroundMask = sofaMask
        )
        assertTrue("Foreground HSV must ignore room background", EmbeddingMath.cosineSimilarity(fgHist, fgStudioHist) > 0.999f)
    }

    @Test
    fun extractDinoV3WithForegroundMaskEliminatesBackgroundPatchLeakage() {
        val grid = 14
        val dim = EmbeddingMath.DINO_DIM
        val totalTokens = EmbeddingMath.DINO_PATCH_OFFSET + grid * grid
        val tokens = FloatArray(totalTokens * dim)
        tokens[0] = 1f // CLS on dim 0

        val maskGrid = FloatArray(grid * grid)
        for (p in 0 until grid * grid) {
            val r = p / grid
            val c = p % grid
            val base = (EmbeddingMath.DINO_PATCH_OFFSET + p) * dim
            if (r in 4..9 && c in 4..9) {
                tokens[base] = 1f // product patch on dim 0
                maskGrid[p] = 1f
            } else {
                // Background patches poisoned on dim 50 (room wall)
                tokens[base + 50] = 1f
                maskGrid[p] = 0f
            }
        }
        val ext = EmbeddingMath.extractDinoV3Features(
            flatTokens = tokens,
            gridSize = grid,
            buildSubRegions = true,
            buildLocalPatches = true,
            foregroundOnlyForQuery = false,
            foregroundMaskGrid = maskGrid
        )
        // Room wall dimension 50 must have ZERO leakage into patchSummary and localPatches!
        assertEquals(0f, ext.patchSummary384[50], 1e-5f)
        assertNotNull(ext.localPatches)
        for (patch in ext.localPatches!!.patches) {
            assertEquals(0f, patch[50], 1e-5f)
        }
    }

    @Test
    fun shapeModeUsesZeroColorAndPrioritizesMatchingSilhouetteOverDecoy() {
        assertEquals(0f, SearchMode.SHAPE.colorWeight, 1e-6f)
        val vSame = EmbeddingMath.l2Normalize(FloatArray(EmbeddingMath.DINO_GLOBAL_DIM) { if (it == 0) 1f else 0f })
        val shapeQuery = EmbeddingMath.l2Normalize(FloatArray(EmbeddingMath.SHAPE_SIG_DIM) { if (it < 32) 1f else 0f })
        val shapeWrong = EmbeddingMath.l2Normalize(FloatArray(EmbeddingMath.SHAPE_SIG_DIM) { if (it >= 96) 1f else 0f })
        val redHist = EmbeddingMath.l2Normalize(FloatArray(EmbeddingMath.COLOR_HIST_SIZE) { if (it == 0) 1f else 0f })
        val blueHist = EmbeddingMath.l2Normalize(FloatArray(EmbeddingMath.COLOR_HIST_SIZE) { if (it == 12) 1f else 0f })

        val rightShapeDiffColor = IndexedPhoto(1L, "u1", "same_shape_blue.jpg", "实拍", "", 1L, vSame, colorHist = blueHist, shapeSignatures = listOf(shapeQuery))
        val wrongShapeSameColor = IndexedPhoto(2L, "u2", "wrong_shape_red.jpg", "展厅", "", 2L, vSame, colorHist = redHist, shapeSignatures = listOf(shapeWrong))

        val ranked = EmbeddingMath.rankTopK(
            query = vSame,
            candidates = listOf(wrongShapeSameColor, rightShapeDiffColor),
            topK = 5,
            minScore = 0.10f,
            queryColor = redHist,
            queryShapeSignatures = listOf(shapeQuery),
            mode = SearchMode.SHAPE
        )
        assertEquals(1L, ranked[0].photo.mediaId)
        assertTrue(ranked[0].score > ranked[1].score + 0.25f)
    }

    @Test
    fun compareSemVerHandlesMajorBump() {
        assertTrue(EmbeddingMath.compareSemVer("v3.1.0", "3.0.0") > 0)
        assertEquals(0, EmbeddingMath.compareSemVer("v3.1.0", "3.1.0"))
        assertTrue(EmbeddingMath.compareSemVer("v3.0.0", "3.1.0") < 0)
    }
}
