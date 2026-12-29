package com.wjunfu.photomatch

import android.content.ContentUris
import android.content.Context
import android.graphics.Bitmap
import android.net.Uri
import android.os.Build
import android.provider.MediaStore
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

data class IndexProgress(
    val processed: Int,
    val total: Int,
    val newlyIndexed: Int,
    val totalIndexedInDb: Int
)

class GalleryIndexer(
    private val context: Context,
    private val db: PhotoIndexDb,
    private val engine: ImageEmbeddingEngine
) {
    private data class MediaEntry(
        val id: Long,
        val uri: String,
        val displayName: String,
        val bucketName: String,
        val relativePath: String,
        val dateModified: Long
    )

    private data class DecodedEntry(
        val entry: MediaEntry,
        val bitmap: Bitmap?
    )

    /** Fast metadata-only scan of all image folders on the device (<100ms). */
    suspend fun scanDeviceBuckets(): List<BucketSummary> = withContext(Dispatchers.IO) {
        val counts = HashMap<String, Int>()
        val projection = arrayOf(MediaStore.Images.Media.BUCKET_DISPLAY_NAME)
        context.contentResolver.query(
            MediaStore.Images.Media.EXTERNAL_CONTENT_URI,
            projection,
            null,
            null,
            null
        )?.use { c ->
            val col = c.getColumnIndexOrThrow(MediaStore.Images.Media.BUCKET_DISPLAY_NAME)
            while (c.moveToNext()) {
                val name = c.getString(col) ?: "其他相册"
                counts[name] = (counts[name] ?: 0) + 1
            }
        }
        counts.entries
            .map { BucketSummary(it.key, it.value) }
            .sortedByDescending { it.count }
    }

    /**
     * Incrementally indexes photos in `allowedBuckets` (empty = all folders) using a
     * multi-threaded decode pipeline feeding the embedding engine continuously.
     */
    suspend fun syncGallery(
        allowedBuckets: Set<String> = emptySet(),
        onProgress: (IndexProgress) -> Unit
    ): IndexProgress = withContext(Dispatchers.IO) {
        val allEntries = queryMediaStore()
        val entries = if (allowedBuckets.isEmpty()) {
            allEntries
        } else {
            allEntries.filter { it.bucketName in allowedBuckets }
        }

        val existing = db.getIndexedTimestamps()
        val seenIds = HashSet<Long>(entries.size)
        val toIndex = ArrayList<MediaEntry>()

        for (entry in entries) {
            seenIds.add(entry.id)
            val prevMod = existing[entry.id]
            if (prevMod == null || prevMod != entry.dateModified) {
                toIndex.add(entry)
            }
        }

        // Prune photos that were deleted or belong to unchecked folders.
        val staleIds = existing.keys.filter { it !in seenIds }
        if (staleIds.isNotEmpty()) {
            db.deleteIds(staleIds)
        }

        val total = toIndex.size
        var newlyIndexed = 0
        var processed = 0
        val batch = ArrayList<IndexedPhoto>(BATCH_SIZE)

        onProgress(IndexProgress(0, total, 0, db.count()))
        if (total == 0) {
            val done = IndexProgress(0, 0, 0, db.count())
            onProgress(done)
            return@withContext done
        }

        coroutineScope {
            val workQueue = Channel<MediaEntry>(capacity = 64)
            val decodedQueue = Channel<DecodedEntry>(capacity = 10)

            // Producer: enqueue entries to decode.
            launch {
                for (entry in toIndex) {
                    if (!isActive) break
                    workQueue.send(entry)
                }
                workQueue.close()
            }

            // 3 parallel IO decoders: bitmap decoding + EXIF rotation run concurrently.
            val decoderJobs = List(DECODER_WORKERS) {
                launch(Dispatchers.IO) {
                    for (entry in workQueue) {
                        if (!isActive) break
                        val bmp = engine.decodePreparedBitmap(Uri.parse(entry.uri))
                        decodedQueue.send(DecodedEntry(entry, bmp))
                    }
                }
            }
            launch {
                decoderJobs.forEach { it.join() }
                decodedQueue.close()
            }

            // Consumer: feed prepared bitmaps into DINOv3 multi-region extractor and batch-write to SQLite.
            for (item in decodedQueue) {
                val bmp = item.bitmap
                if (bmp != null) {
                    try {
                        val features = engine.extractIndexingFeatures(bmp)
                        if (features != null) {
                            batch.add(
                                IndexedPhoto(
                                    mediaId = item.entry.id,
                                    uri = item.entry.uri,
                                    displayName = item.entry.displayName,
                                    bucketName = item.entry.bucketName,
                                    relativePath = item.entry.relativePath,
                                    dateModified = item.entry.dateModified,
                                    embedding = features.semantic,
                                    colorHist = features.colorHist,
                                    regions = features.regions,
                                    siglipVectors = features.siglipVectors,
                                    shapeSignatures = features.shapeSignatures
                                )
                            )
                            newlyIndexed++
                        }
                    } finally {
                        bmp.recycle()
                    }
                }
                processed++
                if (batch.size >= BATCH_SIZE) {
                    db.upsertBatch(batch)
                    batch.clear()
                    onProgress(IndexProgress(processed, total, newlyIndexed, db.count()))
                } else if (processed % 4 == 0 || processed == total) {
                    onProgress(IndexProgress(processed, total, newlyIndexed, db.count() + batch.size))
                }
            }
        }

        if (batch.isNotEmpty()) {
            db.upsertBatch(batch)
            batch.clear()
        }

        // Pre-warm RAM cache right after syncing so first search is instant.
        db.loadAll()
        val finalProgress = IndexProgress(processed, total, newlyIndexed, db.count())
        onProgress(finalProgress)
        finalProgress
    }

    private fun queryMediaStore(): List<MediaEntry> {
        val result = ArrayList<MediaEntry>()
        val projection = buildList {
            add(MediaStore.Images.Media._ID)
            add(MediaStore.Images.Media.DISPLAY_NAME)
            add(MediaStore.Images.Media.BUCKET_DISPLAY_NAME)
            add(MediaStore.Images.Media.DATE_MODIFIED)
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                add(MediaStore.Images.Media.RELATIVE_PATH)
            }
        }.toTypedArray()

        val sortOrder = "${MediaStore.Images.Media.DATE_MODIFIED} DESC"
        context.contentResolver.query(
            MediaStore.Images.Media.EXTERNAL_CONTENT_URI,
            projection,
            null,
            null,
            sortOrder
        )?.use { cursor ->
            val idCol = cursor.getColumnIndexOrThrow(MediaStore.Images.Media._ID)
            val nameCol = cursor.getColumnIndexOrThrow(MediaStore.Images.Media.DISPLAY_NAME)
            val bucketCol = cursor.getColumnIndexOrThrow(MediaStore.Images.Media.BUCKET_DISPLAY_NAME)
            val modCol = cursor.getColumnIndexOrThrow(MediaStore.Images.Media.DATE_MODIFIED)
            val pathCol = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                cursor.getColumnIndex(MediaStore.Images.Media.RELATIVE_PATH)
            } else {
                -1
            }

            while (cursor.moveToNext()) {
                val id = cursor.getLong(idCol)
                val uri = ContentUris.withAppendedId(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, id).toString()
                val name = cursor.getString(nameCol) ?: "image_$id"
                val bucket = cursor.getString(bucketCol) ?: "其他相册"
                val mod = cursor.getLong(modCol)
                val relPath = if (pathCol >= 0) cursor.getString(pathCol) ?: "" else ""
                result.add(MediaEntry(id, uri, name, bucket, relPath, mod))
            }
        }
        return result
    }

    companion object {
        private const val BATCH_SIZE = 16
        private const val DECODER_WORKERS = 3
    }
}
