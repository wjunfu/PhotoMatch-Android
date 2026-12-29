package com.wjunfu.photomatch

import android.content.ContentValues
import android.content.Context
import android.database.sqlite.SQLiteDatabase
import android.database.sqlite.SQLiteOpenHelper

class FolderPreferences(context: Context) {
    private val prefs = context.getSharedPreferences("photomatch_prefs", Context.MODE_PRIVATE)

    /** Empty set means all device folders are included in indexing. */
    fun getIndexedBuckets(): Set<String> =
        prefs.getStringSet(KEY_INDEXED_BUCKETS, emptySet())?.toSet() ?: emptySet()

    fun setIndexedBuckets(buckets: Set<String>) {
        prefs.edit().putStringSet(KEY_INDEXED_BUCKETS, buckets.toSet()).apply()
    }

    fun hasConfiguredFolders(): Boolean =
        prefs.getBoolean(KEY_CONFIGURED, false)

    fun markConfigured() {
        prefs.edit().putBoolean(KEY_CONFIGURED, true).apply()
    }

    companion object {
        private const val KEY_INDEXED_BUCKETS = "indexed_buckets"
        private const val KEY_CONFIGURED = "folders_configured"
    }
}

class PhotoIndexDb(context: Context) : SQLiteOpenHelper(context, DB_NAME, null, DB_VERSION) {

    @Volatile
    private var memoryCache: List<IndexedPhoto>? = null

    @Volatile
    private var cachedGalleryMean: FloatArray? = null

    @Volatile
    var upgradedFromLegacyModel: Boolean = false
        private set

    override fun onCreate(db: SQLiteDatabase) {
        db.execSQL(
            """
            CREATE TABLE photos (
                media_id INTEGER PRIMARY KEY,
                uri TEXT NOT NULL,
                display_name TEXT NOT NULL,
                bucket_name TEXT NOT NULL,
                relative_path TEXT NOT NULL,
                date_modified INTEGER NOT NULL,
                embedding BLOB NOT NULL,
                color_hist BLOB NOT NULL,
                regions BLOB NOT NULL,
                siglip_embedding BLOB NOT NULL,
                shape_sig BLOB NOT NULL
            )
            """.trimIndent()
        )
        db.execSQL("CREATE INDEX idx_photos_bucket ON photos(bucket_name)")
    }

    override fun onUpgrade(db: SQLiteDatabase, oldVersion: Int, newVersion: Int) {
        if (oldVersion < DB_VERSION) {
            upgradedFromLegacyModel = true
        }
        db.execSQL("DROP TABLE IF EXISTS photos")
        onCreate(db)
        invalidateCache()
    }

    fun invalidateCache() {
        memoryCache = null
        cachedGalleryMean = null
    }

    fun getIndexedTimestamps(): Map<Long, Long> {
        val result = HashMap<Long, Long>()
        readableDatabase.rawQuery("SELECT media_id, date_modified FROM photos", null).use { c ->
            while (c.moveToNext()) {
                result[c.getLong(0)] = c.getLong(1)
            }
        }
        return result
    }

    fun upsertBatch(items: List<IndexedPhoto>) {
        if (items.isEmpty()) return
        val db = writableDatabase
        db.beginTransaction()
        try {
            for (item in items) {
                val cv = ContentValues().apply {
                    put("media_id", item.mediaId)
                    put("uri", item.uri)
                    put("display_name", item.displayName)
                    put("bucket_name", item.bucketName)
                    put("relative_path", item.relativePath)
                    put("date_modified", item.dateModified)
                    put("embedding", EmbeddingMath.toByteArray(item.embedding))
                    put("color_hist", EmbeddingMath.toByteArray(item.colorHist))
                    put("regions", EmbeddingMath.packRegions(item.regions))
                    put("siglip_embedding", EmbeddingMath.packFloatListInt8(item.siglipVectors))
                    put("shape_sig", EmbeddingMath.packFloatListInt8(item.shapeSignatures, EmbeddingMath.SHAPE_SIG_DIM))
                }
                db.insertWithOnConflict("photos", null, cv, SQLiteDatabase.CONFLICT_REPLACE)
            }
            db.setTransactionSuccessful()
        } finally {
            db.endTransaction()
            invalidateCache()
        }
    }

    fun deleteIds(ids: Collection<Long>) {
        if (ids.isEmpty()) return
        val db = writableDatabase
        db.beginTransaction()
        try {
            for (id in ids) {
                db.delete("photos", "media_id = ?", arrayOf(id.toString()))
            }
            db.setTransactionSuccessful()
        } finally {
            db.endTransaction()
            invalidateCache()
        }
    }

    /**
     * Loads all indexed photos using an in-memory cache so repeated searches run
     * in ~15-30ms without hitting SQLite or deserializing BLOBs every time.
     */
    fun loadAll(selectedBuckets: Set<String>? = null): List<IndexedPhoto> {
        val all = memoryCache ?: synchronized(this) {
            memoryCache ?: loadAllFromDisk().also { loaded ->
                memoryCache = loaded
                cachedGalleryMean = EmbeddingMath.computeGalleryMean(loaded)
            }
        }
        return if (selectedBuckets.isNullOrEmpty()) {
            all
        } else {
            all.filter { it.bucketName in selectedBuckets }
        }
    }

    /**
     * Returns the cached gallery domain mean vector `mu` for Gallery Mean Centering.
     */
    fun getGalleryMean(): FloatArray? {
        val existing = cachedGalleryMean
        if (existing != null) return if (existing.isEmpty()) null else existing
        val all = loadAll()
        val mean = EmbeddingMath.computeGalleryMean(all)
        cachedGalleryMean = mean
        return if (mean.isEmpty()) null else mean
    }

    private fun loadAllFromDisk(): List<IndexedPhoto> {
        val list = ArrayList<IndexedPhoto>()
        readableDatabase.rawQuery(
            "SELECT media_id, uri, display_name, bucket_name, relative_path, date_modified, embedding, color_hist, regions, siglip_embedding, shape_sig FROM photos",
            null
        ).use { c ->
            while (c.moveToNext()) {
                list.add(
                    IndexedPhoto(
                        mediaId = c.getLong(0),
                        uri = c.getString(1),
                        displayName = c.getString(2),
                        bucketName = c.getString(3),
                        relativePath = c.getString(4),
                        dateModified = c.getLong(5),
                        embedding = EmbeddingMath.fromByteArray(c.getBlob(6)),
                        colorHist = EmbeddingMath.fromByteArray(c.getBlob(7)),
                        regions = EmbeddingMath.unpackRegions(c.getBlob(8)),
                        siglipVectors = EmbeddingMath.unpackFloatListInt8(c.getBlob(9)),
                        shapeSignatures = EmbeddingMath.unpackFloatListInt8(c.getBlob(10), EmbeddingMath.SHAPE_SIG_DIM)
                    )
                )
            }
        }
        return list
    }

    fun listBuckets(): List<BucketSummary> {
        val cached = memoryCache
        if (cached != null) {
            return cached.groupingBy { it.bucketName }
                .eachCount()
                .entries
                .map { BucketSummary(it.key, it.value) }
                .sortedByDescending { it.count }
        }
        val list = ArrayList<BucketSummary>()
        readableDatabase.rawQuery(
            "SELECT bucket_name, COUNT(*) as cnt FROM photos GROUP BY bucket_name ORDER BY cnt DESC",
            null
        ).use { c ->
            while (c.moveToNext()) {
                list.add(BucketSummary(name = c.getString(0), count = c.getInt(1)))
            }
        }
        return list
    }

    fun loadRecent(limit: Int = 18): List<IndexedPhoto> {
        val cached = memoryCache
        if (cached != null) {
            return cached.sortedByDescending { it.dateModified }.take(limit)
        }
        val list = ArrayList<IndexedPhoto>(limit)
        readableDatabase.rawQuery(
            "SELECT media_id, uri, display_name, bucket_name, relative_path, date_modified, embedding, color_hist, regions, siglip_embedding, shape_sig FROM photos ORDER BY date_modified DESC LIMIT ?",
            arrayOf(limit.toString())
        ).use { c ->
            while (c.moveToNext()) {
                list.add(
                    IndexedPhoto(
                        mediaId = c.getLong(0),
                        uri = c.getString(1),
                        displayName = c.getString(2),
                        bucketName = c.getString(3),
                        relativePath = c.getString(4),
                        dateModified = c.getLong(5),
                        embedding = EmbeddingMath.fromByteArray(c.getBlob(6)),
                        colorHist = EmbeddingMath.fromByteArray(c.getBlob(7)),
                        regions = EmbeddingMath.unpackRegions(c.getBlob(8)),
                        siglipVectors = EmbeddingMath.unpackFloatListInt8(c.getBlob(9)),
                        shapeSignatures = EmbeddingMath.unpackFloatListInt8(c.getBlob(10), EmbeddingMath.SHAPE_SIG_DIM)
                    )
                )
            }
        }
        return list
    }

    fun count(): Int {
        memoryCache?.let { return it.size }
        readableDatabase.rawQuery("SELECT COUNT(*) FROM photos", null).use { c ->
            return if (c.moveToFirst()) c.getInt(0) else 0
        }
    }

    fun clearAll() {
        writableDatabase.delete("photos", null, null)
        invalidateCache()
    }

    companion object {
        private const val DB_NAME = "photomatch_index.db"
        private const val DB_VERSION = 6
    }
}
