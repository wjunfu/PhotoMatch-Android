package com.wjunfu.photomatch

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import android.net.Uri
import androidx.exifinterface.media.ExifInterface
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.core.Delegate
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.imageembedder.ImageEmbedder
import java.io.Closeable
import kotlin.math.max
import kotlin.math.roundToInt

class ImageEmbeddingEngine(private val context: Context) : Closeable {

    private var embedder: ImageEmbedder? = null

    @Volatile
    var usingGpu: Boolean = false
        private set

    @Synchronized
    private fun getOrCreateEmbedder(): ImageEmbedder {
        embedder?.let { return it }
        // Try GPU hardware acceleration first; transparently fall back to CPU if unsupported.
        val created = try {
            val gpuOpts = ImageEmbedder.ImageEmbedderOptions.builder()
                .setBaseOptions(
                    BaseOptions.builder()
                        .setModelAssetPath(MODEL_ASSET)
                        .setDelegate(Delegate.GPU)
                        .build()
                )
                .setRunningMode(RunningMode.IMAGE)
                .setL2Normalize(true)
                .setQuantize(false)
                .build()
            ImageEmbedder.createFromOptions(context, gpuOpts).also { usingGpu = true }
        } catch (_: Throwable) {
            val cpuOpts = ImageEmbedder.ImageEmbedderOptions.builder()
                .setBaseOptions(
                    BaseOptions.builder()
                        .setModelAssetPath(MODEL_ASSET)
                        .setDelegate(Delegate.CPU)
                        .build()
                )
                .setRunningMode(RunningMode.IMAGE)
                .setL2Normalize(true)
                .setQuantize(false)
                .build()
            usingGpu = false
            ImageEmbedder.createFromOptions(context, cpuOpts)
        }
        embedder = created
        return created
    }

    /**
     * Decodes a scaled, EXIF-rotated ARGB_8888 bitmap suitable for multi-threaded
     * producer-consumer gallery indexing.
     */
    fun decodePreparedBitmap(uri: Uri, maxEdge: Int = MAX_DECODE_EDGE): Bitmap? {
        val raw = decodeScaledBitmap(uri, maxEdge) ?: return null
        return applyExifOrientation(uri, raw)
    }

    /**
     * Extracts semantic + color features from a URI, optionally cropping to a
     * user-selected subject region (`cropRect`) before embedding.
     */
    fun extractFeaturesFromUri(uri: Uri, cropRect: NormalizedCropRect? = null): PhotoFeatures? {
        val maxEdge = if (cropRect != null && !cropRect.isFullFrame()) MAX_CROP_DECODE_EDGE else MAX_DECODE_EDGE
        val prepared = decodePreparedBitmap(uri, maxEdge) ?: return null
        return try {
            if (cropRect != null && !cropRect.isFullFrame()) {
                val cropped = cropBitmap(prepared, cropRect.normalized())
                try {
                    extractFeaturesFromBitmap(cropped, multiScaleCenter = false)
                } finally {
                    if (cropped !== prepared) cropped.recycle()
                }
            } else {
                extractFeaturesFromBitmap(prepared, multiScaleCenter = true)
            }
        } finally {
            prepared.recycle()
        }
    }

    /**
     * Extracts fused semantic + color features from an already-decoded Bitmap.
     * When `multiScaleCenter` is true, blends full-frame semantic embedding (68%)
     * with a center 72% crop embedding (32%) to reduce background clutter impact.
     */
    fun extractFeaturesFromBitmap(bitmap: Bitmap, multiScaleCenter: Boolean = true): PhotoFeatures? {
        val argb = if (bitmap.config == Bitmap.Config.ARGB_8888) {
            bitmap
        } else {
            bitmap.copy(Bitmap.Config.ARGB_8888, false)
        }
        return try {
            val fullVec = runSingleEmbed(argb) ?: return null
            val centerVec = if (multiScaleCenter && argb.width >= 96 && argb.height >= 96) {
                val center = cropBitmap(argb, NormalizedCropRect(0.14f, 0.14f, 0.86f, 0.86f))
                try {
                    runSingleEmbed(center)
                } finally {
                    if (center !== argb) center.recycle()
                }
            } else {
                null
            }
            val fusedSemantic = EmbeddingMath.blendNormalized(fullVec, centerVec, primaryWeight = 0.68f)
            val pixels = IntArray(argb.width * argb.height)
            argb.getPixels(pixels, 0, argb.width, 0, 0, argb.width, argb.height)
            val colorHist = EmbeddingMath.computeHsvHistogram(pixels, argb.width, argb.height)
            PhotoFeatures(semantic = fusedSemantic, colorHist = colorHist)
        } catch (_: Throwable) {
            null
        } finally {
            if (argb !== bitmap) {
                argb.recycle()
            }
        }
    }

    @Synchronized
    private fun runSingleEmbed(argb: Bitmap): FloatArray? {
        return try {
            val mpImage = BitmapImageBuilder(argb).build()
            val result = getOrCreateEmbedder().embed(mpImage)
            val floats = result.embeddingResult().embeddings().firstOrNull()?.floatEmbedding()
                ?: return null
            EmbeddingMath.l2Normalize(floats)
        } catch (_: Throwable) {
            null
        }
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
        embedder?.close()
        embedder = null
    }

    companion object {
        const val MODEL_ASSET = "mobilenet_v3_large.tflite"
        private const val MAX_DECODE_EDGE = 320
        private const val MAX_CROP_DECODE_EDGE = 768
    }
}
