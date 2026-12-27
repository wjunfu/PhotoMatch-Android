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
 * Offline Meta DINOv2-Small (ViT-S/14, per-channel QInt8 ONNX) visual retrieval engine
 * with aspect-ratio-preserving preprocessing, horizontal Flip-TTA, and Stage-2
 * spatial local Patch MaxSim re-ranking.
 */
class ImageEmbeddingEngine(private val context: Context) : Closeable {

    private var ortEnv: OrtEnvironment? = null
    private var session: OrtSession? = null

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

    private fun ensureModelExtracted(): File {
        val dir = File(context.filesDir, "models").apply { mkdirs() }
        val target = File(dir, MODEL_ASSET)
        val assetLen = try {
            context.assets.openFd(MODEL_ASSET).use { it.length }
        } catch (_: Throwable) {
            -1L
        }
        if (target.exists() && target.length() > 1_000_000L && (assetLen <= 0L || target.length() == assetLen)) {
            return target
        }
        val tmp = File(dir, "$MODEL_ASSET.tmp")
        context.assets.open(MODEL_ASSET).use { input ->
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

    /**
     * Decodes a scaled, EXIF-rotated ARGB_8888 bitmap suitable for multi-threaded
     * producer-consumer gallery indexing and Stage-2 re-ranking.
     */
    fun decodePreparedBitmap(uri: Uri, maxEdge: Int = MAX_DECODE_EDGE): Bitmap? {
        val raw = decodeScaledBitmap(uri, maxEdge) ?: return null
        return applyExifOrientation(uri, raw)
    }

    /**
     * Extracts DINOv2 global + local patch + Flip-TTA + HSV color features for a query image.
     */
    fun extractFeaturesFromUri(
        uri: Uri,
        cropRect: NormalizedCropRect? = null,
        forQuery: Boolean = true
    ): PhotoFeatures? {
        val isCropped = cropRect != null && !cropRect.isFullFrame()
        val maxEdge = if (isCropped) MAX_CROP_DECODE_EDGE else MAX_DECODE_EDGE
        val prepared = decodePreparedBitmap(uri, maxEdge) ?: return null
        return try {
            if (isCropped) {
                val cropped = cropBitmap(prepared, cropRect!!.normalized())
                try {
                    extractFeaturesFromBitmap(
                        bitmap = cropped,
                        includeFlipTta = forQuery,
                        includeLocalPatches = forQuery,
                        forceLetterbox = true
                    )
                } finally {
                    if (cropped !== prepared) cropped.recycle()
                }
            } else {
                extractFeaturesFromBitmap(
                    bitmap = prepared,
                    includeFlipTta = forQuery,
                    includeLocalPatches = forQuery,
                    forceLetterbox = false
                )
            }
        } finally {
            prepared.recycle()
        }
    }

    /**
     * Extracts DINOv2 features from an already-decoded Bitmap.
     * - During gallery indexing (`includeFlipTta = false, includeLocalPatches = false`):
     *   runs a SINGLE fast ONNX pass producing 768-d [CLS || SalientPatchPool] + 48-d HSV.
     * - During query search (`includeFlipTta = true, includeLocalPatches = true`):
     *   also extracts the horizontally mirrored view (Flip-TTA) and 64-region PatchSets
     *   so mirrored product angles (e.g. left/right chaise sofas) and local detail re-ranking work seamlessly.
     */
    fun extractFeaturesFromBitmap(
        bitmap: Bitmap,
        includeFlipTta: Boolean = false,
        includeLocalPatches: Boolean = false,
        forceLetterbox: Boolean = false
    ): PhotoFeatures? {
        val prepared = prepareDinoBitmap(bitmap, forceLetterbox = forceLetterbox)
        return try {
            val pixels = IntArray(DINO_INPUT_SIZE * DINO_INPUT_SIZE)
            prepared.getPixels(pixels, 0, DINO_INPUT_SIZE, 0, 0, DINO_INPUT_SIZE, DINO_INPUT_SIZE)

            val rawTokens = runDinoInference(pixels) ?: return null
            val (globalVec, localPatches) = EmbeddingMath.extractDinoFeatures(
                flatTokens = rawTokens,
                buildLocalPatches = includeLocalPatches
            )
            val colorHist = EmbeddingMath.computeHsvHistogram(pixels, DINO_INPUT_SIZE, DINO_INPUT_SIZE)

            var flippedGlobal: FloatArray? = null
            var flippedPatches: PatchSet? = null
            if (includeFlipTta) {
                val flippedPixels = flipPixelsHorizontal(pixels, DINO_INPUT_SIZE, DINO_INPUT_SIZE)
                val rawFlipTokens = runDinoInference(flippedPixels)
                if (rawFlipTokens != null) {
                    val (fg, fp) = EmbeddingMath.extractDinoFeatures(
                        flatTokens = rawFlipTokens,
                        buildLocalPatches = includeLocalPatches
                    )
                    flippedGlobal = fg
                    flippedPatches = fp
                }
            }

            PhotoFeatures(
                semantic = globalVec,
                colorHist = colorHist,
                flippedSemantic = flippedGlobal,
                localPatches = localPatches,
                flippedLocalPatches = flippedPatches
            )
        } catch (_: Throwable) {
            null
        } finally {
            if (prepared !== bitmap) {
                prepared.recycle()
            }
        }
    }

    /**
     * Stage-2 AMES/ELViS-style Local Patch Re-ranking over the top Stage-1 candidates.
     * Uses parallel bitmap decoding + single-pass DINOv2 local 8x8 PatchSet extraction,
     * matching both original and horizontally flipped query patches against each candidate.
     */
    suspend fun rerankTopMatches(
        queryFeatures: PhotoFeatures,
        initialMatches: List<SearchMatch>,
        mode: SearchMode,
        isCroppedQuery: Boolean,
        rerankLimit: Int = STAGE2_RERANK_LIMIT
    ): List<SearchMatch> = withContext(Dispatchers.IO) {
        val qPatches = queryFeatures.localPatches ?: return@withContext initialMatches
        val qFlipPatches = queryFeatures.flippedLocalPatches
        if (initialMatches.size <= 1) return@withContext initialMatches

        val headCount = min(rerankLimit, initialMatches.size)
        val head = initialMatches.subList(0, headCount)
        val tail = if (initialMatches.size > headCount) {
            initialMatches.subList(headCount, initialMatches.size)
        } else {
            emptyList()
        }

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
                val candPatches = try {
                    extractLocalPatchesOnly(bmp)
                } finally {
                    bmp.recycle()
                }
                if (candPatches == null) {
                    rerankedHead.add(match)
                    continue
                }
                val simOrig = EmbeddingMath.computeLocalPatchSimilarity(
                    query = qPatches,
                    candidate = candPatches,
                    asymmetricForCrop = isCroppedQuery
                )
                val simFlip = if (qFlipPatches != null) {
                    EmbeddingMath.computeLocalPatchSimilarity(
                        query = qFlipPatches,
                        candidate = candPatches,
                        asymmetricForCrop = isCroppedQuery
                    )
                } else {
                    0f
                }
                val bestLocal = max(simOrig, simFlip)
                val hasColor = queryFeatures.colorHist.isNotEmpty() && match.photo.colorHist.isNotEmpty()
                val fused = EmbeddingMath.fuseRerankedScore(
                    semanticScore = match.semanticScore,
                    localPatchScore = bestLocal,
                    colorScore = match.colorScore,
                    hasColor = hasColor,
                    mode = mode
                )
                rerankedHead.add(
                    match.copy(
                        score = fused,
                        localScore = bestLocal,
                        isReranked = true
                    )
                )
            }
        }

        rerankedHead.sortByDescending { it.score }
        val combined = ArrayList<SearchMatch>(initialMatches.size)
        combined.addAll(rerankedHead)
        combined.addAll(tail)
        combined
    }

    private fun extractLocalPatchesOnly(bitmap: Bitmap): PatchSet? {
        val prepared = prepareDinoBitmap(bitmap, forceLetterbox = false)
        return try {
            val pixels = IntArray(DINO_INPUT_SIZE * DINO_INPUT_SIZE)
            prepared.getPixels(pixels, 0, DINO_INPUT_SIZE, 0, 0, DINO_INPUT_SIZE, DINO_INPUT_SIZE)
            val rawTokens = runDinoInference(pixels) ?: return null
            EmbeddingMath.extractDinoFeatures(
                flatTokens = rawTokens,
                buildLocalPatches = true
            ).second
        } catch (_: Throwable) {
            null
        } finally {
            if (prepared !== bitmap) prepared.recycle()
        }
    }

    @Synchronized
    private fun runDinoInference(argb224: IntArray): FloatArray? {
        return try {
            val (env, sess) = getOrCreateSession()
            val planeSize = DINO_INPUT_SIZE * DINO_INPUT_SIZE
            val inputData = FloatArray(3 * planeSize)
            for (i in 0 until planeSize) {
                val px = argb224[i]
                val r = ((px ushr 16) and 0xFF) * INV_255
                val g = ((px ushr 8) and 0xFF) * INV_255
                val b = (px and 0xFF) * INV_255
                inputData[i] = (r - MEAN_R) * INV_STD_R
                inputData[planeSize + i] = (g - MEAN_G) * INV_STD_G
                inputData[2 * planeSize + i] = (b - MEAN_B) * INV_STD_B
            }
            val shape = longArrayOf(1L, 3L, DINO_INPUT_SIZE.toLong(), DINO_INPUT_SIZE.toLong())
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
     * Aspect-ratio-preserving preprocessing to exact 224x224:
     * - For cropped subjects or wide/tall product photos (aspect ratio > 1.55), letterboxes
     *   onto neutral ImageNet-mean gray RGB(124, 116, 104) so products are NEVER squished.
     * - For standard camera aspect ratios (4:3, 3:2, 1:1), applies Meta's official DINOv2
     *   transform: Resize(shortest_edge = 256) -> CenterCrop(224x224).
     */
    private fun prepareDinoBitmap(src: Bitmap, forceLetterbox: Boolean): Bitmap {
        val w = max(1, src.width)
        val h = max(1, src.height)
        val aspect = max(w, h).toFloat() / min(w, h).toFloat()

        return if (forceLetterbox || aspect > 1.55f) {
            val scale = DINO_INPUT_SIZE.toFloat() / max(w, h).toFloat()
            val tw = max(1, (w * scale).roundToInt()).coerceAtMost(DINO_INPUT_SIZE)
            val th = max(1, (h * scale).roundToInt()).coerceAtMost(DINO_INPUT_SIZE)
            val scaled = Bitmap.createScaledBitmap(src, tw, th, true)
            val canvasBmp = Bitmap.createBitmap(DINO_INPUT_SIZE, DINO_INPUT_SIZE, Bitmap.Config.ARGB_8888)
            val canvas = Canvas(canvasBmp)
            // Neutral ImageNet RGB mean (0.485, 0.456, 0.406) -> normalizes to 0.0
            canvas.drawColor(Color.rgb(124, 116, 104))
            val left = (DINO_INPUT_SIZE - tw) / 2f
            val top = (DINO_INPUT_SIZE - th) / 2f
            canvas.drawBitmap(scaled, left, top, null)
            if (scaled !== src) scaled.recycle()
            canvasBmp
        } else {
            val scale = DINO_RESIZE_SHORTEST.toFloat() / min(w, h).toFloat()
            val tw = max(DINO_INPUT_SIZE, (w * scale).roundToInt())
            val th = max(DINO_INPUT_SIZE, (h * scale).roundToInt())
            val scaled = Bitmap.createScaledBitmap(src, tw, th, true)
            val cx = ((tw - DINO_INPUT_SIZE) / 2).coerceIn(0, tw - DINO_INPUT_SIZE)
            val cy = ((th - DINO_INPUT_SIZE) / 2).coerceIn(0, th - DINO_INPUT_SIZE)
            val cropped = Bitmap.createBitmap(scaled, cx, cy, DINO_INPUT_SIZE, DINO_INPUT_SIZE)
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
        session = null
    }

    companion object {
        const val MODEL_ASSET = "dinov2_small_int8.onnx"
        private const val INPUT_NAME = "pixel_values"
        private const val DINO_INPUT_SIZE = 224
        private const val DINO_RESIZE_SHORTEST = 256
        private const val MAX_DECODE_EDGE = 320
        private const val MAX_CROP_DECODE_EDGE = 768
        const val STAGE2_RERANK_LIMIT = 20

        private const val INV_255 = 1f / 255f
        private const val MEAN_R = 0.485f
        private const val MEAN_G = 0.456f
        private const val MEAN_B = 0.406f
        private const val INV_STD_R = 1f / 0.229f
        private const val INV_STD_G = 1f / 0.224f
        private const val INV_STD_B = 1f / 0.225f
    }
}
