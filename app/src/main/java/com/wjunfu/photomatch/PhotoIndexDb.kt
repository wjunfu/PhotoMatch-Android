package com.wjunfu.photomatch

import android.content.ContentValues
import android.content.Context
import android.database.sqlite.SQLiteDatabase
import android.database.sqlite.SQLiteOpenHelper

class PhotoIndexDb(context: Context) : SQLiteOpenHelper(context, DB_NAME, null, DB_VERSION) {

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
                embedding BLOB NOT NULL
            )
            """.trimIndent()
        )
        db.execSQL("CREATE INDEX idx_photos_bucket ON photos(bucket_name)")
    }

    override fun onUpgrade(db: SQLiteDatabase, oldVersion: Int, newVersion: Int) {
        db.execSQL("DROP TABLE IF EXISTS photos")
        onCreate(db)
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
                }
                db.insertWithOnConflict("photos", null, cv, SQLiteDatabase.CONFLICT_REPLACE)
            }
            db.setTransactionSuccessful()
        } finally {
            db.endTransaction()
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
        }
    }

    fun loadAll(selectedBuckets: Set<String>? = null): List<IndexedPhoto> {
        val list = ArrayList<IndexedPhoto>()
        val (sql, args) = if (selectedBuckets.isNullOrEmpty()) {
            "SELECT media_id, uri, display_name, bucket_name, relative_path, date_modified, embedding FROM photos" to null
        } else {
            val placeholders = selectedBuckets.joinToString(",") { "?" }
            "SELECT media_id, uri, display_name, bucket_name, relative_path, date_modified, embedding FROM photos WHERE bucket_name IN ($placeholders)" to selectedBuckets.toTypedArray()
        }
        readableDatabase.rawQuery(sql, args).use { c ->
            while (c.moveToNext()) {
                list.add(
                    IndexedPhoto(
                        mediaId = c.getLong(0),
                        uri = c.getString(1),
                        displayName = c.getString(2),
                        bucketName = c.getString(3),
                        relativePath = c.getString(4),
                        dateModified = c.getLong(5),
                        embedding = EmbeddingMath.fromByteArray(c.getBlob(6))
                    )
                )
            }
        }
        return list
    }

    fun listBuckets(): List<BucketSummary> {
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

    fun count(): Int {
        readableDatabase.rawQuery("SELECT COUNT(*) FROM photos", null).use { c ->
            return if (c.moveToFirst()) c.getInt(0) else 0
        }
    }

    fun clearAll() {
        writableDatabase.delete("photos", null, null)
    }

    companion object {
        private const val DB_NAME = "photomatch_index.db"
        private const val DB_VERSION = 1
    }
}
