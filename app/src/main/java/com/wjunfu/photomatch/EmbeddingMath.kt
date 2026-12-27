package com.wjunfu.photomatch

import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.sqrt

data class IndexedPhoto(
    val mediaId: Long,
    val uri: String,
    val displayName: String,
    val bucketName: String,
    val relativePath: String,
    val dateModified: Long,
    val embedding: FloatArray
)

data class SearchMatch(
    val photo: IndexedPhoto,
    val score: Float
)

data class BucketSummary(
    val name: String,
    val count: Int
)

object EmbeddingMath {

    fun l2Normalize(vec: FloatArray): FloatArray {
        var sumSq = 0.0
        for (v in vec) {
            sumSq += (v * v).toDouble()
        }
        val norm = sqrt(sumSq).toFloat()
        if (norm <= 1e-12f) return FloatArray(vec.size)
        return FloatArray(vec.size) { i -> vec[i] / norm }
    }

    fun cosineSimilarity(a: FloatArray, b: FloatArray): Float {
        if (a.isEmpty() || a.size != b.size) return 0f
        var dot = 0.0
        var normA = 0.0
        var normB = 0.0
        for (i in a.indices) {
            val av = a[i].toDouble()
            val bv = b[i].toDouble()
            dot += av * bv
            normA += av * av
            normB += bv * bv
        }
        val denom = sqrt(normA * normB)
        if (denom <= 1e-12) return 0f
        return (dot / denom).toFloat().coerceIn(-1f, 1f)
    }

    fun toByteArray(vec: FloatArray): ByteArray {
        val buf = ByteBuffer.allocate(vec.size * 4).order(ByteOrder.LITTLE_ENDIAN)
        for (v in vec) {
            buf.putFloat(v)
        }
        return buf.array()
    }

    fun fromByteArray(bytes: ByteArray): FloatArray {
        if (bytes.size % 4 != 0) return FloatArray(0)
        val count = bytes.size / 4
        val buf = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
        return FloatArray(count) { buf.getFloat() }
    }

    fun rankTopK(
        query: FloatArray,
        candidates: List<IndexedPhoto>,
        topK: Int = 30,
        minScore: Float = 0.25f
    ): List<SearchMatch> {
        if (query.isEmpty() || candidates.isEmpty() || topK <= 0) return emptyList()
        val qNorm = l2Normalize(query)
        val matches = ArrayList<SearchMatch>(candidates.size)
        for (item in candidates) {
            if (item.embedding.size != qNorm.size) continue
            val score = cosineSimilarity(qNorm, item.embedding)
            if (score >= minScore) {
                matches.add(SearchMatch(photo = item, score = score))
            }
        }
        matches.sortByDescending { it.score }
        return if (matches.size > topK) matches.subList(0, topK) else matches
    }
}
