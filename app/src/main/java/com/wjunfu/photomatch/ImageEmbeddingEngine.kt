package com.wjunfu.photomatch

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.net.Uri
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.imageembedder.ImageEmbedder
import java.io.Closeable
import kotlin.math.max

class ImageEmbeddingEngine(private val context: Context) : Closeable {

    private var embedder: ImageEmbedder? = null

    @Synchronized
    private fun getOrCreateEmbedder(): ImageEmbedder {
        embedder?.let { return it }
        val baseOptions = BaseOptions.builder()
            .setModelAssetPath(MODEL_ASSET)
            .build()
        val options = ImageEmbedder.ImageEmbedderOptions.builder()
            .setBaseOptions(baseOptions)
            .setRunningMode(RunningMode.IMAGE)
            .setL2Normalize(true)
            .setQuantize(false)
            .build()
        return ImageEmbedder.createFromOptions(context, options).also {
            embedder = it
        }
    }

    fun embedUri(uri: Uri): FloatArray? {
        val bitmap = decodeScaledBitmap(uri, MAX_DECODE_EDGE) ?: return null
        return try {
            embedBitmap(bitmap)
        } finally {
            bitmap.recycle()
        }
    }

    fun embedBitmap(bitmap: Bitmap): FloatArray? {
        val argb = if (bitmap.config == Bitmap.Config.ARGB_8888) {
            bitmap
        } else {
            bitmap.copy(Bitmap.Config.ARGB_8888, false)
        }
        return try {
            val mpImage = BitmapImageBuilder(argb).build()
            val result = getOrCreateEmbedder().embed(mpImage)
            val floats = result.embeddingResult().embeddings().firstOrNull()?.floatEmbedding()
                ?: return null
            EmbeddingMath.l2Normalize(floats)
        } catch (_: Throwable) {
            null
        } finally {
            if (argb !== bitmap) {
                argb.recycle()
            }
        }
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

    @Synchronized
    override fun close() {
        embedder?.close()
        embedder = null
    }

    companion object {
        const val MODEL_ASSET = "mobilenet_v3_large.tflite"
        private const val MAX_DECODE_EDGE = 384
    }
}
