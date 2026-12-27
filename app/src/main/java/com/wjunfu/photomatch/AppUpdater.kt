package com.wjunfu.photomatch

import android.content.Context
import android.content.Intent
import android.net.Uri
import android.os.Build
import android.provider.Settings
import androidx.core.content.FileProvider
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import org.json.JSONObject
import java.io.File
import java.io.FileOutputStream
import java.net.HttpURLConnection
import java.net.URL

data class ReleaseUpdate(
    val versionTag: String,
    val title: String,
    val notes: String,
    val apkUrl: String,
    val apkSizeBytes: Long
)

object AppUpdater {

    private const val LATEST_RELEASE_API =
        "https://api.github.com/repos/wjunfu/PhotoMatch-Android/releases/latest"

    /**
     * Checks GitHub Releases for a newer version than `currentVersion`.
     * Returns null when already up to date or offline/unreachable.
     */
    suspend fun checkForUpdate(currentVersion: String): Result<ReleaseUpdate?> = withContext(Dispatchers.IO) {
        try {
            val conn = (URL(LATEST_RELEASE_API).openConnection() as HttpURLConnection).apply {
                connectTimeout = 8_000
                readTimeout = 8_000
                requestMethod = "GET"
                setRequestProperty("Accept", "application/vnd.github+json")
                setRequestProperty("User-Agent", "PhotoMatch-Android/$currentVersion")
            }
            val code = conn.responseCode
            if (code !in 200..299) {
                conn.disconnect()
                return@withContext Result.failure(IllegalStateException("检查更新失败 (HTTP $code)"))
            }
            val body = conn.inputStream.bufferedReader().use { it.readText() }
            conn.disconnect()

            val json = JSONObject(body)
            val tag = json.optString("tag_name", "").trim()
            if (tag.isEmpty() || EmbeddingMath.compareSemVer(tag, currentVersion) <= 0) {
                return@withContext Result.success(null)
            }
            val assets = json.optJSONArray("assets") ?: return@withContext Result.success(null)
            var apkUrl = ""
            var apkSize = 0L
            for (i in 0 until assets.length()) {
                val a = assets.optJSONObject(i) ?: continue
                val name = a.optString("name", "")
                if (name.endsWith(".apk", ignoreCase = true)) {
                    apkUrl = a.optString("browser_download_url", "")
                    apkSize = a.optLong("size", 0L)
                    break
                }
            }
            if (apkUrl.isEmpty()) {
                return@withContext Result.success(null)
            }
            Result.success(
                ReleaseUpdate(
                    versionTag = tag,
                    title = json.optString("name", tag),
                    notes = json.optString("body", ""),
                    apkUrl = apkUrl,
                    apkSizeBytes = apkSize
                )
            )
        } catch (t: Throwable) {
            Result.failure(t)
        }
    }

    /**
     * Downloads the release APK into app cache/updates with streaming progress (0f..1f).
     */
    suspend fun downloadApk(
        context: Context,
        update: ReleaseUpdate,
        onProgress: (Float) -> Unit
    ): Result<File> = withContext(Dispatchers.IO) {
        try {
            val dir = File(context.cacheDir, "updates").apply { mkdirs() }
            dir.listFiles()?.forEach { it.delete() }
            val dest = File(dir, "PhotoMatch-${update.versionTag}.apk")

            val conn = (URL(update.apkUrl).openConnection() as HttpURLConnection).apply {
                instanceFollowRedirects = true
                connectTimeout = 12_000
                readTimeout = 30_000
                setRequestProperty("User-Agent", "PhotoMatch-Android")
            }
            val code = conn.responseCode
            if (code !in 200..299) {
                conn.disconnect()
                return@withContext Result.failure(IllegalStateException("下载安装包失败 (HTTP $code)"))
            }
            val totalBytes = if (conn.contentLengthLong > 0) conn.contentLengthLong else update.apkSizeBytes
            conn.inputStream.use { input ->
                FileOutputStream(dest).use { output ->
                    val buf = ByteArray(16 * 1024)
                    var downloaded = 0L
                    var lastReport = 0L
                    while (true) {
                        val n = input.read(buf)
                        if (n <= 0) break
                        output.write(buf, 0, n)
                        downloaded += n
                        if (totalBytes > 0 && downloaded - lastReport >= 128 * 1024) {
                            lastReport = downloaded
                            onProgress((downloaded.toFloat() / totalBytes.toFloat()).coerceIn(0f, 1f))
                        }
                    }
                }
            }
            conn.disconnect()
            onProgress(1f)
            Result.success(dest)
        } catch (t: Throwable) {
            Result.failure(t)
        }
    }

    /**
     * Launches Android's system package installer for the downloaded APK.
     * Returns false if the user first needs to grant "Install unknown apps" permission.
     */
    fun installApk(context: Context, apkFile: File): Boolean {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O && !context.packageManager.canRequestPackageInstalls()) {
            val permIntent = Intent(
                Settings.ACTION_MANAGE_UNKNOWN_APP_SOURCES,
                Uri.parse("package:${context.packageName}")
            ).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
            context.startActivity(permIntent)
            return false
        }
        val uri = FileProvider.getUriForFile(context, "${context.packageName}.fileprovider", apkFile)
        val intent = Intent(Intent.ACTION_VIEW).apply {
            setDataAndType(uri, "application/vnd.android.package-archive")
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
            addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        }
        context.startActivity(intent)
        return true
    }
}
