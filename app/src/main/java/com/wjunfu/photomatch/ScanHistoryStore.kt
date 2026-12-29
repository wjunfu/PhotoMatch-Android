package com.wjunfu.photomatch

import android.content.Context
import org.json.JSONArray
import org.json.JSONObject
import java.io.File

data class SavedContractRecord(
    val id: Long,
    val title: String,
    val markdown: String,
    val engineLabel: String,
    val updatedAtMs: Long
)

/**
 * Lightweight local Electronic Contract history store (capped at 30 items in `filesDir/scan_history`)
 * + automatic stale temporary cache cleanup (`captures/`, `exports/`, `scans/` older than 24h)
 * so phone storage stays clean over long-term daily use.
 */
object ScanHistoryStore {

    private const val MAX_RECORDS = 30
    private const val HISTORY_FILE = "contracts_history.json"
    private const val STALE_AGE_MS = 24L * 60L * 60L * 1000L

    fun loadAll(context: Context): List<SavedContractRecord> {
        val file = File(File(context.filesDir, "scan_history"), HISTORY_FILE)
        if (!file.exists()) return emptyList()
        return try {
            val arr = JSONArray(file.readText(Charsets.UTF_8))
            val out = ArrayList<SavedContractRecord>(arr.length())
            for (i in 0 until arr.length()) {
                val o = arr.getJSONObject(i)
                out.add(
                    SavedContractRecord(
                        id = o.optLong("id", 0L),
                        title = o.optString("title", "电子合同"),
                        markdown = o.optString("markdown", ""),
                        engineLabel = o.optString("engineLabel", ""),
                        updatedAtMs = o.optLong("updatedAtMs", 0L)
                    )
                )
            }
            out.sortedByDescending { it.updatedAtMs }
        } catch (_: Throwable) {
            emptyList()
        }
    }

    fun saveRecord(
        context: Context,
        markdown: String,
        engineLabel: String,
        existingId: Long? = null
    ): SavedContractRecord {
        val cleaned = markdown.trim()
        val now = System.currentTimeMillis()
        val id = existingId ?: now
        val title = extractContractTitle(cleaned)
        val record = SavedContractRecord(
            id = id,
            title = title,
            markdown = cleaned,
            engineLabel = engineLabel,
            updatedAtMs = now
        )
        val current = loadAll(context).filterNot { it.id == id }
        val merged = (listOf(record) + current).take(MAX_RECORDS)
        persistList(context, merged)
        return record
    }

    fun deleteRecord(context: Context, id: Long): List<SavedContractRecord> {
        val next = loadAll(context).filterNot { it.id == id }
        persistList(context, next)
        return next
    }

    private fun persistList(context: Context, list: List<SavedContractRecord>) {
        val dir = File(context.filesDir, "scan_history").apply { mkdirs() }
        val file = File(dir, HISTORY_FILE)
        val tmp = File(dir, "$HISTORY_FILE.tmp")
        val arr = JSONArray()
        for (item in list) {
            arr.put(JSONObject().apply {
                put("id", item.id)
                put("title", item.title)
                put("markdown", item.markdown)
                put("engineLabel", item.engineLabel)
                put("updatedAtMs", item.updatedAtMs)
            })
        }
        tmp.writeText(arr.toString(), Charsets.UTF_8)
        if (file.exists()) file.delete()
        if (!tmp.renameTo(file)) {
            tmp.copyTo(file, overwrite = true)
            tmp.delete()
        }
    }

    /**
     * Extracts a clean human-readable document title from Markdown (100% JVM unit-testable).
     */
    fun extractContractTitle(markdown: String): String {
        val firstLine = markdown.replace("\r\n", "\n")
            .lineSequence()
            .map { it.trim() }
            .firstOrNull { it.isNotEmpty() && !it.startsWith("|") && it != "---" }
            ?: return "电子合同"
        return firstLine.trimStart('#', '*', ' ').replace("**", "").take(24).ifBlank { "电子合同" }
    }

    /**
     * Cleans stale temporary captures, exports, and scan cache files older than 24 hours.
     */
    fun cleanupStaleCache(context: Context, nowMs: Long = System.currentTimeMillis()): Int {
        var deleted = 0
        val dirs = listOf("captures", "exports", "scans", "updates", "sourcing")
        for (name in dirs) {
            val dir = File(context.cacheDir, name)
            if (!dir.exists() || !dir.isDirectory) continue
            dir.listFiles()?.forEach { f ->
                if (f.isFile && nowMs - f.lastModified() > STALE_AGE_MS) {
                    if (f.delete()) deleted++
                }
            }
        }
        return deleted
    }
}
