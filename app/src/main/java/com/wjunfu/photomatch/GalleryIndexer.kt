package com.wjunfu.photomatch

import android.content.ContentUris
import android.content.Context
import android.os.Build
import android.provider.MediaStore
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.isActive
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

    suspend fun syncGallery(
        onProgress: (IndexProgress) -> Unit
    ): IndexProgress = withContext(Dispatchers.IO) {
        val entries = queryMediaStore()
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

        // Remove photos deleted from the phone since last scan.
        val deletedIds = existing.keys.filter { it !in seenIds }
        if (deletedIds.isNotEmpty()) {
            db.deleteIds(deletedIds)
        }

        val total = toIndex.size
        var newlyIndexed = 0
        val batch = ArrayList<IndexedPhoto>(BATCH_SIZE)

        onProgress(IndexProgress(0, total, 0, db.count()))

        for ((idx, entry) in toIndex.withIndex()) {
            if (!isActive) break
            val vec = engine.embedUri(android.net.Uri.parse(entry.uri))
            if (vec != null) {
                batch.add(
                    IndexedPhoto(
                        mediaId = entry.id,
                        uri = entry.uri,
                        displayName = entry.displayName,
                        bucketName = entry.bucketName,
                        relativePath = entry.relativePath,
                        dateModified = entry.dateModified,
                        embedding = vec
                    )
                )
                newlyIndexed++
            }
            if (batch.size >= BATCH_SIZE) {
                db.upsertBatch(batch)
                batch.clear()
                onProgress(IndexProgress(idx + 1, total, newlyIndexed, db.count()))
            } else if ((idx + 1) % 10 == 0 || idx + 1 == total) {
                onProgress(IndexProgress(idx + 1, total, newlyIndexed, db.count() + batch.size))
            }
        }

        if (batch.isNotEmpty()) {
            db.upsertBatch(batch)
            batch.clear()
        }

        val finalProgress = IndexProgress(total, total, newlyIndexed, db.count())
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
        private const val BATCH_SIZE = 24
    }
}
