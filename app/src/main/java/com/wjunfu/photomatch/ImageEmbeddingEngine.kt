package com.wjunfu.photomatch

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Matrix
import android.net.Uri
import androidx.exifinterface.media.ExifInterface
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.Closeable
import java.io.File
import java.io.FileOutputStream
import java.nio.FloatBuffer
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * Offline Meta DINOv3-ViT-S/16 (LVD-1689M, 1.69B-image pretraining, INT8 ONNX) visual retrieval engine:
 * - Dynamic resolution: 224x224 (14x14 grid) for fast multi-region indexing,
 *   256x256 (16x16 grid) for high-precision queries, Stage-2 object detection, and Stage-3 Zoom Verify
 * - Smart multi-region indexing (full + 4 free spatial patch halves + real sub-crops for wide/cluttered rooms)
 * - Automatic foreground subject localization & zoom-in + Flip-TTA + multi-angle joint queries
 * - Stage-2 Top-28 16x16 sub-object presence + 2D geometric coherence + candidate box localization
 * - Stage-3 Top-8 Locate-and-Zoom close-up verification on cluttered/small candidate products
 */
class ImageEmbeddingEngine(private val context: Context) : Closeable {

    private var ortEnv: OrtEnvironment? = null
    private var session: OrtSession? = null
    private var siglipSession: OrtSession? = null
    private var siglipUnavailable: Boolean = false

    @Synchronized
    private fun getOrCreateSession(): Pair<OrtEnvironment, OrtSession> {
        val existingEnv = ortEnv
        val existingSess = session
        if (existingEnv != null && existingSess != null) {
            return existingEnv to existingSess
        }
        val modelFile = ensureModelExtracted()
        val env = OrtEnvironment.getEnvironment()
        val opts = OrtSession.SessionOptions().apply {
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            setIntraOpNumThreads(Runtime.getRuntime().availableProcessors().coerceIn(2, 4))
            setInterOpNumThreads(1)
        }
        val sess = env.createSession(modelFile.absolutePath, opts)
        ortEnv = env
        session = sess
        return env to sess
    }

    @Synchronized
    private fun getOrCreateSiglipSession(): Pair<OrtEnvironment, OrtSession>? {
        if (siglipUnavailable) return null
        val existingEnv = ortEnv
        val existingSess = siglipSession
        if (existingEnv != null && existingSess != null) {
            return existingEnv to existingSess
        }
        return try {
            val modelFile = ensureSiglipExtracted()
            val env = ortEnv ?: OrtEnvironment.getEnvironment().also { ortEnv = it }
            val opts = OrtSession.SessionOptions().apply {
                setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
                setIntraOpNumThreads(Runtime.getRuntime().availableProcessors().coerceIn(2, 4))
                setInterOpNumThreads(1)
            }
            val sess = env.createSession(modelFile.absolutePath, opts)
            siglipSession = sess
            env to sess
        } catch (_: Throwable) {
            siglipUnavailable = true
            null
        }
    }

    /**
     * Extracts both `model_quantized.onnx` and its external weights `model_quantized.onnx_data`
     * into the same private directory so ONNX Runtime memory-maps external weights cleanly.
     */
    private fun ensureModelExtracted(): File {
        val dir = File(context.filesDir, "models/dinov3").apply { mkdirs() }
        val onnxFile = extractAssetFile("$ASSET_DIR/$MODEL_FILE", File(dir, MODEL_FILE))
        extractAssetFile("$ASSET_DIR/$MODEL_DATA_FILE", File(dir, MODEL_DATA_FILE))
        return onnxFile
    }

    private fun ensureSiglipExtracted(): File {
        val dir = File(context.filesDir, "models/siglip2").apply { mkdirs() }
        return extractAssetFile("$SIGLIP_ASSET_DIR/$SIGLIP_MODEL_FILE", File(dir, SIGLIP_MODEL_FILE))
    }

    private fun extractAssetFile(assetPath: String, target: File): File {
        val assetLen = try {
            context.assets.openFd(assetPath).use { it.length }
        } catch (_: Throwable) {
            -1L
        }
        if (target.exists() && target.length() > 100_000L && (assetLen <= 0L || target.length() == assetLen)) {
            return target
        }
        val tmp = File(target.parentFile, "${target.name}.tmp")
        context.assets.open(assetPath).use { input ->
            FileOutputStream(tmp).use { out ->
                input.copyTo(out, bufferSize = 64 * 1024)
            }
        }
        if (target.exists()) target.delete()
        if (!tmp.renameTo(target)) {
            tmp.copyTo(target, overwrite = true)
            tmp.delete()
        }
        return target
    }

    fun decodePreparedBitmap(uri: Uri, maxEdge: Int = MAX_DECODE_EDGE): Bitmap? {
        val raw = decodeScaledBitmap(uri, maxEdge) ?: return null
        return applyExifOrientation(uri, raw)
    }

    /**
     * Saves a clean subject-cropped JPEG (<= 1280px) into `cacheDir/sourcing/` for Web Sourcing Hub
     * and AI Visual Judge, stripping cluttered showroom backgrounds automatically.
     */
    fun exportSourcingSubjectFile(
        uri: Uri,
        manualCrop: NormalizedCropRect = NormalizedCropRect(),
        autoDetectedBox: NormalizedCropRect? = null
    ): File? {
        val decoded = decodePreparedBitmap(uri, maxEdge = 1280) ?: return null
        val targetRect = when {
            !manualCrop.isFullFrame() -> manualCrop.normalized()
            autoDetectedBox != null -> autoDetectedBox.normalized()
            else -> null
        }
        val subjectBmp = if (targetRect != null) cropBitmap(decoded, targetRect) else decoded
        return try {
            val dir = File(context.cacheDir, "sourcing").apply { mkdirs() }
            val outFile = File(dir, "sourcing_subject_${System.currentTimeMillis()}.jpg")
            FileOutputStream(outFile).use { fos ->
                subjectBmp.compress(Bitmap.CompressFormat.JPEG, 92, fos)
            }
            outFile
        } catch (_: Throwable) {
            null
        } finally {
            if (subjectBmp !== decoded) subjectBmp.recycle()
            decoded.recycle()
        }
    }

    /**
     * Dual-Backbone Blind-Spot-Free Multi-Region Gallery Indexing:
     * 1) Photometric normalization (removes warm showroom yellow cast & dim shadows before vision encoders)
     * 2) Pass 1 DINOv3 (224x224): extracts 768-d global vector, 48-d true-color HSV histogram, AND
     *    6 free spatial sub-region 384-d descriptors (Left/Right/Top/Bottom/Center-64%/Center-46%).
     * 3) Real Sub-Crop Passes (fixes 4:3 centered furniture blind spot!):
     *    - Always runs foreground subject detection on EVERY photo (including 4:3 landscape!);
     *    - Wide landscape (w/h >= 1.25): ALSO indexes Left-62% and Right-62% halves;
     *    - Tall portrait (h/w >= 1.25) with no detected box: indexes center-lower 68% product zone.
     * 4) Dual-Backbone SigLIP 2 (224x224, 768-d): extracts full-frame + optional cropped-subject
     *    cross-domain embeddings to bridge studio white-bg renders <-> cluttered mobile phone photos!
     */
    fun extractIndexingFeatures(bitmap: Bitmap): PhotoFeatures? {
        val prepared = prepareDinoBitmap(bitmap, targetSize = INDEX_INPUT_SIZE, forceLetterbox = false)
        return try {
            val rawPixels = IntArray(INDEX_INPUT_SIZE * INDEX_INPUT_SIZE)
            prepared.getPixels(rawPixels, 0, INDEX_INPUT_SIZE, 0, 0, INDEX_INPUT_SIZE, INDEX_INPUT_SIZE)
            val colorHist = EmbeddingMath.computeHsvHistogram(rawPixels, INDEX_INPUT_SIZE, INDEX_INPUT_SIZE)
            val normPixels = EmbeddingMath.normalizeRealPhotoLighting(rawPixels)

            val rawTokens = runDinoInference(normPixels, INDEX_INPUT_SIZE) ?: return null
            val extracted = EmbeddingMath.extractDinoV3Features(
                flatTokens = rawTokens,
                gridSize = INDEX_GRID,
                buildSubRegions = true,
                buildLocalPatches = false
            )

            val regions768 = ArrayList<FloatArray>(3)
            val siglipVecs = ArrayList<FloatArray>(2)
            val w = max(1, bitmap.width).toFloat()
            val h = max(1, bitmap.height).toFloat()
            val ratio = w / h

            // Full-frame SigLIP 2 vector (letterboxed to preserve product proportions)
            extractSiglipFromBitmap(bitmap, rect = null)?.let { siglipVecs.add(it) }

            // Always detect foreground subject box first (even for 4:3 landscape photos!)
            val autoBox = EmbeddingMath.detectForegroundSubjectBox(rawTokens, gridSize = INDEX_GRID)
            if (autoBox != null) {
                extractSingleCrop768(bitmap, autoBox)?.let { regions768.add(it) }
                extractSiglipFromBitmap(bitmap, rect = autoBox)?.let { siglipVecs.add(it) }
            }

            if (ratio >= 1.25f) {
                // Wide showroom photo: ALSO index Left-62% and Right-62% independently
                extractSingleCrop768(bitmap, NormalizedCropRect(0f, 0.04f, 0.62f, 0.96f))?.let { regions768.add(it) }
                extractSingleCrop768(bitmap, NormalizedCropRect(0.38f, 0.04f, 1f, 0.96f))?.let { regions768.add(it) }
            } else if (autoBox == null && ratio <= 0.80f) {
                // Portrait phone photo without distinct auto-box: index center-lower 68% product zone
                val portraitRect = NormalizedCropRect(0.06f, 0.22f, 0.94f, 0.92f)
                extractSingleCrop768(bitmap, portraitRect)?.let { regions768.add(it) }
                extractSiglipFromBitmap(bitmap, rect = portraitRect)?.let { siglipVecs.add(it) }
            }

            PhotoFeatures(
                semantic = extracted.global768,
                colorHist = colorHist,
                patchSummary384 = extracted.patchSummary384,
                regions = PhotoRegions(
                    regions768 = regions768,
                    patchSubs384 = extracted.patchSubRegions384
                ),
                siglipVectors = siglipVecs
            )
        } catch (_: Throwable) {
            null
        } finally {
            if (prepared !== bitmap) prepared.recycle()
        }
    }

    private fun extractSingleCrop768(src: Bitmap, rect: NormalizedCropRect): FloatArray? {
        val cropped = cropBitmap(src, rect.normalized())
        val prepared = prepareDinoBitmap(cropped, targetSize = INDEX_INPUT_SIZE, forceLetterbox = true)
        return try {
            val pixels = IntArray(INDEX_INPUT_SIZE * INDEX_INPUT_SIZE)
            prepared.getPixels(pixels, 0, INDEX_INPUT_SIZE, 0, 0, INDEX_INPUT_SIZE, INDEX_INPUT_SIZE)
            val normPixels = EmbeddingMath.normalizeRealPhotoLighting(pixels)
            val rawTokens = runDinoInference(normPixels, INDEX_INPUT_SIZE) ?: return null
            EmbeddingMath.extractDinoV3Features(
                flatTokens = rawTokens,
                gridSize = INDEX_GRID,
                buildSubRegions = false,
                buildLocalPatches = false
            ).global768
        } catch (_: Throwable) {
            null
        } finally {
            if (prepared !== cropped) prepared.recycle()
            if (cropped !== src) cropped.recycle()
        }
    }

    private fun extractSiglipFromBitmap(
        src: Bitmap,
        rect: NormalizedCropRect? = null,
        flipHorizontal: Boolean = false
    ): FloatArray? {
        val cropped = if (rect != null) cropBitmap(src, rect.normalized()) else src
        val prepared = prepareDinoBitmap(cropped, targetSize = SIGLIP_INPUT_SIZE, forceLetterbox = true)
        return try {
            val pixels = IntArray(SIGLIP_INPUT_SIZE * SIGLIP_INPUT_SIZE)
            prepared.getPixels(pixels, 0, SIGLIP_INPUT_SIZE, 0, 0, SIGLIP_INPUT_SIZE, SIGLIP_INPUT_SIZE)
            val normPixels = EmbeddingMath.normalizeRealPhotoLighting(pixels)
            val finalPixels = if (flipHorizontal) {
                flipPixelsHorizontal(normPixels, SIGLIP_INPUT_SIZE, SIGLIP_INPUT_SIZE)
            } else {
                normPixels
            }
            runSiglipInference(finalPixels)
        } catch (_: Throwable) {
            null
        } finally {
            if (prepared !== cropped) prepared.recycle()
            if (cropped !== src) cropped.recycle()
        }
    }

    /**
     * High-Resolution Query Extraction (`256x256`, 16x16 grid) supporting:
     * - Single query (with manual crop OR automatic foreground subject zoom) + Flip-TTA
     * - Multi-angle joint search (up to 3 photos of the same product from different angles)
     */
    fun extractQueryFeatures(
        primaryUri: Uri,
        cropRect: NormalizedCropRect = NormalizedCropRect(),
        extraAngleUris: List<Uri> = emptyList()
    ): PhotoFeatures? {
        val base = extractSingleQueryUri(primaryUri, cropRect) ?: return null
        if (extraAngleUris.isEmpty()) return base

        val extraVecs = ArrayList<FloatArray>(base.extraQueryVectors768)
        val extraPatches = ArrayList<PatchSet>(base.extraLocalPatchSets)
        val extraPatchSums = ArrayList<FloatArray>(base.extraPatchSummaries384)
        val extraSigs = ArrayList<FloatArray>(base.siglipVectors)
        for (extraUri in extraAngleUris.take(2)) {
            val extra = extractSingleQueryUri(extraUri, NormalizedCropRect()) ?: continue
            extraVecs.add(extra.semantic)
            extra.flippedSemantic?.let { extraVecs.add(it) }
            extra.autoSubjectSemantic?.let { extraVecs.add(it) }
            extra.autoSubjectFlippedSemantic?.let { extraVecs.add(it) }
            extra.localPatches?.let { extraPatches.add(it) }
            extra.flippedLocalPatches?.let { extraPatches.add(it) }
            if (extra.patchSummary384.isNotEmpty()) extraPatchSums.add(extra.patchSummary384)
            extraPatchSums.addAll(extra.extraPatchSummaries384)
            extraSigs.addAll(extra.siglipVectors)
        }
        return base.copy(
            extraQueryVectors768 = extraVecs,
            extraLocalPatchSets = extraPatches,
            extraPatchSummaries384 = extraPatchSums,
            siglipVectors = extraSigs
        )
    }

    private fun extractSingleQueryUri(uri: Uri, cropRect: NormalizedCropRect): PhotoFeatures? {
        val isManuallyCropped = !cropRect.isFullFrame()
        val prepared = decodePreparedBitmap(uri, MAX_CROP_DECODE_EDGE) ?: return null
        return try {
            if (isManuallyCropped) {
                val cropped = cropBitmap(prepared, cropRect.normalized())
                try {
                    extractHighResQueryBitmap(cropped, forceLetterbox = true, isManuallyCropped = true)
                } finally {
                    if (cropped !== prepared) cropped.recycle()
                }
            } else {
                extractFullFrameQueryWithAutoSubject(prepared)
            }
        } finally {
            prepared.recycle()
        }
    }

    private fun extractFullFrameQueryWithAutoSubject(prepared: Bitmap): PhotoFeatures? {
        val inputBmp = prepareDinoBitmap(prepared, targetSize = RERANK_INPUT_SIZE, forceLetterbox = false)
        return try {
            val rawPixels = IntArray(RERANK_INPUT_SIZE * RERANK_INPUT_SIZE)
            inputBmp.getPixels(rawPixels, 0, RERANK_INPUT_SIZE, 0, 0, RERANK_INPUT_SIZE, RERANK_INPUT_SIZE)
            val fullColor = EmbeddingMath.computeHsvHistogram(rawPixels, RERANK_INPUT_SIZE, RERANK_INPUT_SIZE)
            val pixels = EmbeddingMath.normalizeRealPhotoLighting(rawPixels)

            val rawTokens = runDinoInference(pixels, RERANK_INPUT_SIZE) ?: return null
            val fullExt = EmbeddingMath.extractDinoV3Features(
                flatTokens = rawTokens,
                gridSize = RERANK_GRID,
                buildLocalPatches = true,
                foregroundOnlyForQuery = true,
                isManuallyCropped = false
            )

            val flippedPixels = flipPixelsHorizontal(pixels, RERANK_INPUT_SIZE, RERANK_INPUT_SIZE)
            val rawFlipTokens = runDinoInference(flippedPixels, RERANK_INPUT_SIZE)
            var fullFlippedGlobal: FloatArray? = null
            var fullFlippedPatches: PatchSet? = null
            var fullFlippedPatchSum: FloatArray? = null
            if (rawFlipTokens != null) {
                val flipExt = EmbeddingMath.extractDinoV3Features(
                    flatTokens = rawFlipTokens,
                    gridSize = RERANK_GRID,
                    buildLocalPatches = true,
                    foregroundOnlyForQuery = true,
                    isManuallyCropped = false
                )
                fullFlippedGlobal = flipExt.global768
                fullFlippedPatches = flipExt.localPatches
                fullFlippedPatchSum = flipExt.patchSummary384
            }

            // Dual-backbone SigLIP 2 views (full + horizontal flip)
            val siglipVecs = ArrayList<FloatArray>(4)
            extractSiglipFromBitmap(prepared, rect = null, flipHorizontal = false)?.let { siglipVecs.add(it) }
            extractSiglipFromBitmap(prepared, rect = null, flipHorizontal = true)?.let { siglipVecs.add(it) }

            // Auto-detect main foreground product box inside cluttered full-frame query
            val autoBox = EmbeddingMath.detectForegroundSubjectBox(rawTokens, gridSize = RERANK_GRID)
            var autoSubGlobal: FloatArray? = null
            var autoSubFlipGlobal: FloatArray? = null
            var bestLocalPatches = fullExt.localPatches
            var bestFlippedPatches = fullFlippedPatches
            val extraLocalPatches = ArrayList<PatchSet>(2)
            var bestPatchSummary = fullExt.patchSummary384
            val extraPatchSummaries = ArrayList<FloatArray>(3)
            fullFlippedPatchSum?.let { if (it.isNotEmpty()) extraPatchSummaries.add(it) }
            var bestColor = fullColor

            if (autoBox != null) {
                val subBmp = cropBitmap(prepared, autoBox)
                try {
                    val subFeatures = extractHighResQueryBitmap(subBmp, forceLetterbox = true, isManuallyCropped = true)
                    if (subFeatures != null) {
                        autoSubGlobal = subFeatures.semantic
                        autoSubFlipGlobal = subFeatures.flippedSemantic
                        if (subFeatures.localPatches != null) {
                            // Keep full-frame patches as fallback so auto-crop never loses context!
                            fullExt.localPatches?.let { extraLocalPatches.add(it) }
                            bestLocalPatches = subFeatures.localPatches
                            bestFlippedPatches = subFeatures.flippedLocalPatches
                        }
                        if (subFeatures.patchSummary384.isNotEmpty()) {
                            extraPatchSummaries.add(fullExt.patchSummary384)
                            bestPatchSummary = subFeatures.patchSummary384
                        }
                        if (subFeatures.colorHist.isNotEmpty()) {
                            bestColor = subFeatures.colorHist
                        }
                        siglipVecs.addAll(subFeatures.siglipVectors)
                    }
                } finally {
                    if (subBmp !== prepared) subBmp.recycle()
                }
            }

            PhotoFeatures(
                semantic = fullExt.global768,
                colorHist = bestColor,
                patchSummary384 = bestPatchSummary,
                extraPatchSummaries384 = extraPatchSummaries,
                flippedSemantic = fullFlippedGlobal,
                autoSubjectSemantic = autoSubGlobal,
                autoSubjectFlippedSemantic = autoSubFlipGlobal,
                autoDetectedBox = autoBox,
                localPatches = bestLocalPatches,
                flippedLocalPatches = bestFlippedPatches,
                extraLocalPatchSets = extraLocalPatches,
                siglipVectors = siglipVecs
            )
        } catch (_: Throwable) {
            null
        } finally {
            if (inputBmp !== prepared) inputBmp.recycle()
        }
    }

    private fun extractHighResQueryBitmap(
        bitmap: Bitmap,
        forceLetterbox: Boolean,
        isManuallyCropped: Boolean
    ): PhotoFeatures? {
        val prepared = prepareDinoBitmap(bitmap, targetSize = RERANK_INPUT_SIZE, forceLetterbox = forceLetterbox)
        return try {
            val rawPixels = IntArray(RERANK_INPUT_SIZE * RERANK_INPUT_SIZE)
            prepared.getPixels(rawPixels, 0, RERANK_INPUT_SIZE, 0, 0, RERANK_INPUT_SIZE, RERANK_INPUT_SIZE)
            val colorHist = EmbeddingMath.computeHsvHistogram(rawPixels, RERANK_INPUT_SIZE, RERANK_INPUT_SIZE)
            val pixels = EmbeddingMath.normalizeRealPhotoLighting(rawPixels)

            val rawTokens = runDinoInference(pixels, RERANK_INPUT_SIZE) ?: return null
            val ext = EmbeddingMath.extractDinoV3Features(
                flatTokens = rawTokens,
                gridSize = RERANK_GRID,
                buildLocalPatches = true,
                foregroundOnlyForQuery = true,
                isManuallyCropped = isManuallyCropped
            )

            val flippedPixels = flipPixelsHorizontal(pixels, RERANK_INPUT_SIZE, RERANK_INPUT_SIZE)
            val rawFlipTokens = runDinoInference(flippedPixels, RERANK_INPUT_SIZE)
            var flipGlobal: FloatArray? = null
            var flipPatches: PatchSet? = null
            val extraPatchSums = ArrayList<FloatArray>(1)
            if (rawFlipTokens != null) {
                val fExt = EmbeddingMath.extractDinoV3Features(
                    flatTokens = rawFlipTokens,
                    gridSize = RERANK_GRID,
                    buildLocalPatches = true,
                    foregroundOnlyForQuery = true,
                    isManuallyCropped = isManuallyCropped
                )
                flipGlobal = fExt.global768
                flipPatches = fExt.localPatches
                if (fExt.patchSummary384.isNotEmpty()) extraPatchSums.add(fExt.patchSummary384)
            }

            val siglipVecs = ArrayList<FloatArray>(2)
            extractSiglipFromBitmap(bitmap, rect = null, flipHorizontal = false)?.let { siglipVecs.add(it) }
            extractSiglipFromBitmap(bitmap, rect = null, flipHorizontal = true)?.let { siglipVecs.add(it) }

            PhotoFeatures(
                semantic = ext.global768,
                colorHist = colorHist,
                patchSummary384 = ext.patchSummary384,
                extraPatchSummaries384 = extraPatchSums,
                flippedSemantic = flipGlobal,
                localPatches = ext.localPatches,
                flippedLocalPatches = flipPatches,
                siglipVectors = siglipVecs
            )
        } catch (_: Throwable) {
            null
        } finally {
            if (prepared !== bitmap) prepared.recycle()
        }
    }

    /**
     * Stage-2 High-Res (`256x256`, 16x16) Cluttered-Scene Object Presence + 2D Geometric
     * Coherence Re-ranking + Candidate Product Box Localization.
     * Supports evaluating either an initial list (top `rerankLimit`) or a newly discovered
     * α-QE relay batch (`fromQueryExpansion = true`).
     */
    suspend fun rerankCandidates(
        queryFeatures: PhotoFeatures,
        candidates: List<SearchMatch>,
        mode: SearchMode,
        rerankLimit: Int = STAGE2_RERANK_LIMIT,
        markAsQueryExpansion: Boolean = false
    ): List<SearchMatch> = withContext(Dispatchers.IO) {
        val queryPatchSets = buildList {
            queryFeatures.localPatches?.let { add(it) }
            queryFeatures.flippedLocalPatches?.let { add(it) }
            addAll(queryFeatures.extraLocalPatchSets)
        }
        if (queryPatchSets.isEmpty() || candidates.isEmpty()) return@withContext candidates

        val headCount = min(rerankLimit, candidates.size)
        val head = candidates.subList(0, headCount)
        val tail = if (candidates.size > headCount) candidates.subList(headCount, candidates.size) else emptyList()

        val rerankedHead = ArrayList<SearchMatch>(headCount)
        coroutineScope {
            val work = Channel<SearchMatch>(capacity = headCount)
            val decoded = Channel<Pair<SearchMatch, Bitmap?>>(capacity = 8)

            launch {
                for (m in head) {
                    if (!isActive) break
                    work.send(m)
                }
                work.close()
            }

            val decoders = List(3) {
                launch(Dispatchers.IO) {
                    for (m in work) {
                        if (!isActive) break
                        val bmp = decodePreparedBitmap(Uri.parse(m.photo.uri), MAX_DECODE_EDGE)
                        decoded.send(m to bmp)
                    }
                }
            }
            launch {
                decoders.forEach { it.join() }
                decoded.close()
            }

            for ((match, bmp) in decoded) {
                if (bmp == null) {
                    rerankedHead.add(match)
                    continue
                }
                val imgW = bmp.width
                val imgH = bmp.height
                val candPatches = try {
                    extractFullCandidatePatches256(bmp)
                } finally {
                    bmp.recycle()
                }
                if (candPatches == null) {
                    rerankedHead.add(match)
                    continue
                }

                var bestLocal = LocalMatchResult(0f, 0f, 0f, null)
                for (qps in queryPatchSets) {
                    val res = EmbeddingMath.computeObjectPresenceMatch(query = qps, candidate = candPatches)
                    if (res.combinedScore > bestLocal.combinedScore) {
                        bestLocal = res
                    }
                }

                // Map localized box from 256x256 letterbox canvas back to original photo [0..1] coords
                val mappedBox = bestLocal.localizedCandidateBox?.let { unletterboxRect(it, imgW, imgH) }
                val hasColor = queryFeatures.colorHist.isNotEmpty() && match.photo.colorHist.isNotEmpty()
                val fused = EmbeddingMath.fuseRerankedScore(
                    semanticScore = match.semanticScore,
                    localPatchScore = bestLocal.combinedScore,
                    colorScore = match.colorScore,
                    hasColor = hasColor,
                    mode = mode
                )
                rerankedHead.add(
                    match.copy(
                        score = fused,
                        localScore = bestLocal.presenceScore,
                        geometryScore = bestLocal.geometryScore,
                        localizedBox = mappedBox,
                        isReranked = true,
                        fromQueryExpansion = markAsQueryExpansion || match.fromQueryExpansion
                    )
                )
            }
        }

        rerankedHead.sortByDescending { it.score }
        val combined = ArrayList<SearchMatch>(candidates.size)
        combined.addAll(rerankedHead)
        combined.addAll(tail)
        combined
    }

    /**
     * Stage-3 Locate-and-Zoom Close-Up Verification over the Top-8 candidates:
     * When Stage-2 localized the target product to a sub-region (< 74% area) of a cluttered
     * showroom photo, decodes the candidate at high resolution (768px), crops that EXACT
     * localized product box, zooms it to 256x256, and re-verifies fine details up close!
     */
    suspend fun zoomVerifyTopMatches(
        queryFeatures: PhotoFeatures,
        matches: List<SearchMatch>,
        mode: SearchMode,
        verifyLimit: Int = STAGE3_ZOOM_LIMIT
    ): List<SearchMatch> = withContext(Dispatchers.IO) {
        val queryPatchSets = buildList {
            queryFeatures.localPatches?.let { add(it) }
            queryFeatures.flippedLocalPatches?.let { add(it) }
            addAll(queryFeatures.extraLocalPatchSets)
        }
        val queryGlobalViews = buildList {
            add(queryFeatures.semantic)
            queryFeatures.flippedSemantic?.let { add(it) }
            queryFeatures.autoSubjectSemantic?.let { add(it) }
            queryFeatures.autoSubjectFlippedSemantic?.let { add(it) }
            addAll(queryFeatures.extraQueryVectors768)
        }
        if (queryPatchSets.isEmpty() || matches.size <= 1) return@withContext matches

        val headCount = min(verifyLimit, matches.size)
        val head = matches.subList(0, headCount)
        val tail = if (matches.size > headCount) matches.subList(headCount, matches.size) else emptyList()

        val verified = ArrayList<SearchMatch>(headCount)
        for (match in head) {
            val box = match.localizedBox
            if (box == null || box.area() >= 0.74f || box.area() < 0.08f) {
                verified.add(match)
                continue
            }
            val hiRes = decodePreparedBitmap(Uri.parse(match.photo.uri), MAX_CROP_DECODE_EDGE)
            if (hiRes == null) {
                verified.add(match)
                continue
            }
            val zoomedExt = try {
                val cropped = cropBitmap(hiRes, box)
                try {
                    val prepared = prepareDinoBitmap(cropped, targetSize = RERANK_INPUT_SIZE, forceLetterbox = true)
                    try {
                        val rawPixels = IntArray(RERANK_INPUT_SIZE * RERANK_INPUT_SIZE)
                        prepared.getPixels(rawPixels, 0, RERANK_INPUT_SIZE, 0, 0, RERANK_INPUT_SIZE, RERANK_INPUT_SIZE)
                        val pixels = EmbeddingMath.normalizeRealPhotoLighting(rawPixels)
                        val rawTokens = runDinoInference(pixels, RERANK_INPUT_SIZE)
                        rawTokens?.let {
                            EmbeddingMath.extractDinoV3Features(
                                flatTokens = it,
                                gridSize = RERANK_GRID,
                                buildLocalPatches = true,
                                foregroundOnlyForQuery = false,
                                isManuallyCropped = true
                            )
                        }
                    } finally {
                        if (prepared !== cropped) prepared.recycle()
                    }
                } finally {
                    if (cropped !== hiRes) cropped.recycle()
                }
            } catch (_: Throwable) {
                null
            } finally {
                hiRes.recycle()
            }

            if (zoomedExt == null || zoomedExt.localPatches == null) {
                verified.add(match)
                continue
            }

            var bestZoomGlobal = 0f
            for (qv in queryGlobalViews) {
                val s = EmbeddingMath.cosineSimilarity(qv, zoomedExt.global768).coerceIn(0f, 1f)
                if (s > bestZoomGlobal) bestZoomGlobal = s
            }
            var bestZoomLocal = LocalMatchResult(0f, 0f, 0f, null)
            for (qps in queryPatchSets) {
                val r = EmbeddingMath.computeObjectPresenceMatch(query = qps, candidate = zoomedExt.localPatches)
                if (r.combinedScore > bestZoomLocal.combinedScore) bestZoomLocal = r
            }

            val zoomComposite = (0.45f * bestZoomGlobal + 0.55f * bestZoomLocal.combinedScore).coerceIn(0f, 1f)
            val prevLocalCombined = if (match.localScore >= 0f && match.geometryScore >= 0f) {
                0.68f * match.localScore + 0.32f * match.geometryScore
            } else {
                match.semanticScore
            }
            // Close-up zoom verification refines both false-positive rejections and true small-object boosts
            val refinedLocal = (0.42f * prevLocalCombined + 0.58f * zoomComposite).coerceIn(0f, 1f)
            val refinedGlobal = max(match.semanticScore, 0.50f * match.semanticScore + 0.50f * bestZoomGlobal)
            val hasColor = queryFeatures.colorHist.isNotEmpty() && match.photo.colorHist.isNotEmpty()
            val finalScore = EmbeddingMath.fuseRerankedScore(
                semanticScore = refinedGlobal,
                localPatchScore = refinedLocal,
                colorScore = match.colorScore,
                hasColor = hasColor,
                mode = mode
            )
            verified.add(
                match.copy(
                    score = finalScore,
                    semanticScore = refinedGlobal,
                    localScore = max(match.localScore, bestZoomLocal.presenceScore),
                    geometryScore = max(match.geometryScore, bestZoomLocal.geometryScore),
                    zoomVerifyScore = zoomComposite,
                    isZoomVerified = true
                )
            )
        }

        verified.sortByDescending { it.score }
        val combined = ArrayList<SearchMatch>(matches.size)
        combined.addAll(verified)
        combined.addAll(tail)
        combined
    }

    private fun extractFullCandidatePatches256(bitmap: Bitmap): PatchSet? {
        val prepared = prepareDinoBitmap(bitmap, targetSize = RERANK_INPUT_SIZE, forceLetterbox = true)
        return try {
            val rawPixels = IntArray(RERANK_INPUT_SIZE * RERANK_INPUT_SIZE)
            prepared.getPixels(rawPixels, 0, RERANK_INPUT_SIZE, 0, 0, RERANK_INPUT_SIZE, RERANK_INPUT_SIZE)
            val pixels = EmbeddingMath.normalizeRealPhotoLighting(rawPixels)
            val rawTokens = runDinoInference(pixels, RERANK_INPUT_SIZE) ?: return null
            EmbeddingMath.extractDinoV3Features(
                flatTokens = rawTokens,
                gridSize = RERANK_GRID,
                buildLocalPatches = true,
                foregroundOnlyForQuery = false,
                isManuallyCropped = false
            ).localPatches
        } catch (_: Throwable) {
            null
        } finally {
            if (prepared !== bitmap) prepared.recycle()
        }
    }

    /**
     * Maps a normalized bounding box from a square letterboxed canvas back into the
     * original non-square image's [0..1] normalized coordinates.
     */
    private fun unletterboxRect(box: NormalizedCropRect, imgW: Int, imgH: Int): NormalizedCropRect? {
        val w = max(1, imgW).toFloat()
        val h = max(1, imgH).toFloat()
        val maxEdge = max(w, h)
        val normW = w / maxEdge
        val normH = h / maxEdge
        val padX = (1f - normW) / 2f
        val padY = (1f - normH) / 2f

        val l = ((box.left - padX) / normW).coerceIn(0f, 0.90f)
        val t = ((box.top - padY) / normH).coerceIn(0f, 0.90f)
        val r = ((box.right - padX) / normW).coerceIn(l + 0.10f, 1f)
        val b = ((box.bottom - padY) / normH).coerceIn(t + 0.10f, 1f)
        val mapped = NormalizedCropRect(l, t, r, b).normalized()
        return if (mapped.area() in 0.08f..0.76f) mapped else null
    }

    @Synchronized
    private fun runDinoInference(argb: IntArray, inputSize: Int): FloatArray? {
        return try {
            val (env, sess) = getOrCreateSession()
            val planeSize = inputSize * inputSize
            val inputData = FloatArray(3 * planeSize)
            for (i in 0 until planeSize) {
                val px = argb[i]
                val r = ((px ushr 16) and 0xFF) * INV_255
                val g = ((px ushr 8) and 0xFF) * INV_255
                val b = (px and 0xFF) * INV_255
                inputData[i] = (r - MEAN_R) * INV_STD_R
                inputData[planeSize + i] = (g - MEAN_G) * INV_STD_G
                inputData[2 * planeSize + i] = (b - MEAN_B) * INV_STD_B
            }
            val shape = longArrayOf(1L, 3L, inputSize.toLong(), inputSize.toLong())
            OnnxTensor.createTensor(env, FloatBuffer.wrap(inputData), shape).use { tensor ->
                sess.run(mapOf(INPUT_NAME to tensor)).use { result ->
                    val outTensor = result.get(0) as? OnnxTensor ?: return null
                    val fb = outTensor.floatBuffer
                    val out = FloatArray(fb.remaining())
                    fb.get(out)
                    out
                }
            }
        } catch (_: Throwable) {
            null
        }
    }

    /**
     * Runs Google SigLIP 2 Base-Patch16-224 (`vision_model_int8.onnx`, Opset 14):
     * - Normalization: mean = 0.5, std = 0.5  =>  x * (2/255) - 1
     * - Requests `pooler_output` [1, 768] and returns L2-normalized embedding.
     */
    @Synchronized
    private fun runSiglipInference(argb: IntArray): FloatArray? {
        return try {
            val (env, sess) = getOrCreateSiglipSession() ?: return null
            val planeSize = SIGLIP_INPUT_SIZE * SIGLIP_INPUT_SIZE
            val inputData = FloatArray(3 * planeSize)
            val scale = 2f * INV_255
            for (i in 0 until planeSize) {
                val px = argb[i]
                inputData[i] = ((px ushr 16) and 0xFF) * scale - 1f
                inputData[planeSize + i] = ((px ushr 8) and 0xFF) * scale - 1f
                inputData[2 * planeSize + i] = (px and 0xFF) * scale - 1f
            }
            val shape = longArrayOf(1L, 3L, SIGLIP_INPUT_SIZE.toLong(), SIGLIP_INPUT_SIZE.toLong())
            OnnxTensor.createTensor(env, FloatBuffer.wrap(inputData), shape).use { tensor ->
                sess.run(mapOf(INPUT_NAME to tensor), setOf(SIGLIP_OUTPUT_NAME)).use { result ->
                    val outTensor = result.get(0) as? OnnxTensor ?: return null
                    val fb = outTensor.floatBuffer
                    val out = FloatArray(fb.remaining())
                    fb.get(out)
                    if (out.size != EmbeddingMath.SIGLIP_DIM) null else EmbeddingMath.l2Normalize(out)
                }
            }
        } catch (_: Throwable) {
            null
        }
    }

    private fun prepareDinoBitmap(src: Bitmap, targetSize: Int, forceLetterbox: Boolean): Bitmap {
        val w = max(1, src.width)
        val h = max(1, src.height)
        val aspect = max(w, h).toFloat() / min(w, h).toFloat()

        return if (forceLetterbox || aspect > 1.50f) {
            val scale = targetSize.toFloat() / max(w, h).toFloat()
            val tw = max(1, (w * scale).roundToInt()).coerceAtMost(targetSize)
            val th = max(1, (h * scale).roundToInt()).coerceAtMost(targetSize)
            val scaled = Bitmap.createScaledBitmap(src, tw, th, true)
            val canvasBmp = Bitmap.createBitmap(targetSize, targetSize, Bitmap.Config.ARGB_8888)
            val canvas = Canvas(canvasBmp)
            canvas.drawColor(Color.rgb(124, 116, 104))
            val left = (targetSize - tw) / 2f
            val top = (targetSize - th) / 2f
            canvas.drawBitmap(scaled, left, top, null)
            if (scaled !== src) scaled.recycle()
            canvasBmp
        } else {
            val resizeShort = (targetSize * 1.12f).roundToInt()
            val scale = resizeShort.toFloat() / min(w, h).toFloat()
            val tw = max(targetSize, (w * scale).roundToInt())
            val th = max(targetSize, (h * scale).roundToInt())
            val scaled = Bitmap.createScaledBitmap(src, tw, th, true)
            val cx = ((tw - targetSize) / 2).coerceIn(0, tw - targetSize)
            val cy = ((th - targetSize) / 2).coerceIn(0, th - targetSize)
            val cropped = Bitmap.createBitmap(scaled, cx, cy, targetSize, targetSize)
            if (scaled !== src && scaled !== cropped) scaled.recycle()
            if (cropped.config == Bitmap.Config.ARGB_8888) {
                cropped
            } else {
                val argb = cropped.copy(Bitmap.Config.ARGB_8888, false)
                cropped.recycle()
                argb
            }
        }
    }

    private fun flipPixelsHorizontal(src: IntArray, w: Int, h: Int): IntArray {
        val dst = IntArray(src.size)
        for (y in 0 until h) {
            val row = y * w
            for (x in 0 until w) {
                dst[row + (w - 1 - x)] = src[row + x]
            }
        }
        return dst
    }

    private fun cropBitmap(src: Bitmap, rect: NormalizedCropRect): Bitmap {
        val x = (rect.left * src.width).roundToInt().coerceIn(0, max(0, src.width - 2))
        val y = (rect.top * src.height).roundToInt().coerceIn(0, max(0, src.height - 2))
        val w = ((rect.right - rect.left) * src.width).roundToInt().coerceIn(1, src.width - x)
        val h = ((rect.bottom - rect.top) * src.height).roundToInt().coerceIn(1, src.height - y)
        return Bitmap.createBitmap(src, x, y, w, h)
    }

    private fun decodeScaledBitmap(uri: Uri, maxEdge: Int): Bitmap? {
        val cr = context.contentResolver
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        try {
            cr.openInputStream(uri)?.use { stream ->
                BitmapFactory.decodeStream(stream, null, bounds)
            }
        } catch (_: Throwable) {
            return null
        }
        if (bounds.outWidth <= 0 || bounds.outHeight <= 0) return null

        var sampleSize = 1
        val longest = max(bounds.outWidth, bounds.outHeight)
        while (longest / (sampleSize * 2) >= maxEdge) {
            sampleSize *= 2
        }

        val decodeOpts = BitmapFactory.Options().apply {
            inSampleSize = sampleSize
            inPreferredConfig = Bitmap.Config.ARGB_8888
        }
        return try {
            cr.openInputStream(uri)?.use { stream ->
                BitmapFactory.decodeStream(stream, null, decodeOpts)
            }
        } catch (_: Throwable) {
            null
        }
    }

    private fun applyExifOrientation(uri: Uri, bitmap: Bitmap): Bitmap {
        val orientation = try {
            context.contentResolver.openInputStream(uri)?.use { stream ->
                ExifInterface(stream).getAttributeInt(
                    ExifInterface.TAG_ORIENTATION,
                    ExifInterface.ORIENTATION_NORMAL
                )
            } ?: ExifInterface.ORIENTATION_NORMAL
        } catch (_: Throwable) {
            ExifInterface.ORIENTATION_NORMAL
        }

        val matrix = Matrix()
        when (orientation) {
            ExifInterface.ORIENTATION_ROTATE_90 -> matrix.postRotate(90f)
            ExifInterface.ORIENTATION_ROTATE_180 -> matrix.postRotate(180f)
            ExifInterface.ORIENTATION_ROTATE_270 -> matrix.postRotate(270f)
            ExifInterface.ORIENTATION_FLIP_HORIZONTAL -> matrix.postScale(-1f, 1f)
            ExifInterface.ORIENTATION_FLIP_VERTICAL -> matrix.postScale(1f, -1f)
            else -> return bitmap
        }
        return try {
            val rotated = Bitmap.createBitmap(bitmap, 0, 0, bitmap.width, bitmap.height, matrix, true)
            if (rotated !== bitmap) {
                bitmap.recycle()
            }
            rotated
        } catch (_: Throwable) {
            bitmap
        }
    }

    @Synchronized
    override fun close() {
        try {
            session?.close()
        } catch (_: Throwable) {
        }
        try {
            siglipSession?.close()
        } catch (_: Throwable) {
        }
        session = null
        siglipSession = null
    }

    companion object {
        private const val ASSET_DIR = "dinov3"
        private const val MODEL_FILE = "model_quantized.onnx"
        private const val MODEL_DATA_FILE = "model_quantized.onnx_data"
        private const val SIGLIP_ASSET_DIR = "siglip2"
        private const val SIGLIP_MODEL_FILE = "vision_model_int8.onnx"
        private const val SIGLIP_OUTPUT_NAME = "pooler_output"
        private const val INPUT_NAME = "pixel_values"

        private const val INDEX_INPUT_SIZE = 224
        private const val INDEX_GRID = 14
        private const val SIGLIP_INPUT_SIZE = 224
        private const val RERANK_INPUT_SIZE = 256
        private const val RERANK_GRID = 16

        private const val MAX_DECODE_EDGE = 360
        private const val MAX_CROP_DECODE_EDGE = 768

        const val STAGE2_RERANK_LIMIT = 52
        const val STAGE2_QE_LIMIT = 16
        const val STAGE3_ZOOM_LIMIT = 12

        private const val INV_255 = 1f / 255f
        private const val MEAN_R = 0.485f
        private const val MEAN_G = 0.456f
        private const val MEAN_B = 0.406f
        private const val INV_STD_R = 1f / 0.229f
        private const val INV_STD_G = 1f / 0.224f
        private const val INV_STD_B = 1f / 0.225f
    }
}
