package com.wjunfu.photomatch

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Rect
import android.graphics.RectF
import android.graphics.Typeface
import android.net.Uri
import android.util.Base64
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import org.json.JSONArray
import org.json.JSONObject
import java.io.ByteArrayOutputStream
import java.net.HttpURLConnection
import java.net.URL
import kotlin.math.ceil
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

data class AiVisualVerdict(
    val candidateNumber: Int, // 1-based (#1 .. #16)
    val confidence: Int,      // 0..100
    val verdict: String,      // e.g. "同款实拍" / "高度相似"
    val reason: String        // 1-line structural reason
)

data class AiVisualRerankResult(
    val reranked: List<SearchMatch>,
    val matchedCount: Int,
    val providerLabel: String,
    val elapsedMs: Long
)

data class SourcingKeywordsResult(
    val cnKeywords: List<String>,
    val enKeywords: List<String>,
    val ruKeywords: List<String>,
    val summary: String
)

/**
 * Independent Vision AI preference store for Photo Search Visual Judge (so configuring a free
 * Zhipu GLM-4V-Flash or Gemini 2.5 Flash key never overwrites the Scanner's AMD Token Factory config).
 * Automatically falls back to `CloudAiPrefs` if a vision-capable provider is already configured there.
 */
class VisionJudgePrefs(private val context: Context) {
    private val prefs = context.getSharedPreferences("photomatch_vision_judge", Context.MODE_PRIVATE)

    fun load(): CloudAiConfig {
        val savedKey = prefs.getString(KEY_API_KEY, "").orEmpty().trim()
        if (savedKey.isNotEmpty()) {
            val provName = prefs.getString(KEY_PROVIDER, CloudAiProvider.ZHIPU_FREE.name)
            val provider = CloudAiProvider.entries.firstOrNull { it.name == provName && it.supportsVision }
                ?: CloudAiProvider.ZHIPU_FREE
            val endpoint = prefs.getString(KEY_ENDPOINT, "").orEmpty().ifBlank { provider.defaultEndpoint }
            val model = prefs.getString(KEY_MODEL, "").orEmpty().ifBlank { provider.defaultModel }
            return CloudAiConfig(provider = provider, apiKey = savedKey, endpoint = endpoint, model = model)
        }
        // Fallback: reuse Scanner's CloudAiPrefs if it already has a vision-capable key configured
        val shared = CloudAiPrefs(context).load()
        if (shared.isConfigured && shared.provider.supportsVision) {
            return shared
        }
        return CloudAiConfig(
            provider = CloudAiProvider.ZHIPU_FREE,
            apiKey = "",
            endpoint = CloudAiProvider.ZHIPU_FREE.defaultEndpoint,
            model = CloudAiProvider.ZHIPU_FREE.defaultModel
        )
    }

    fun save(config: CloudAiConfig) {
        val normalizedEndpoint = CloudVisionAi.normalizeChatCompletionsEndpoint(
            rawUrl = config.endpoint.trim().ifBlank { config.provider.defaultEndpoint },
            isGeminiNative = config.provider.isGeminiNative
        )
        prefs.edit()
            .putString(KEY_PROVIDER, config.provider.name)
            .putString(KEY_API_KEY, config.apiKey.trim())
            .putString(KEY_ENDPOINT, normalizedEndpoint)
            .putString(KEY_MODEL, config.model.trim().ifBlank { config.provider.defaultModel })
            .apply()
    }

    companion object {
        private const val KEY_PROVIDER = "vj_provider"
        private const val KEY_API_KEY = "vj_api_key"
        private const val KEY_ENDPOINT = "vj_endpoint"
        private const val KEY_MODEL = "vj_model"
    }
}

object VisualAiReranker {

    const val MAX_CONTACT_SHEET_CANDIDATES = 16

    /**
     * One-shot Contact-Sheet Visual Judge:
     * Stitches the cropped query product + up to 16 numbered candidate thumbnails (#1..#16)
     * into a single sharp contact sheet and sends ONE Vision LLM request to identify true
     * real-world product matches regardless of warm showroom lighting, clutter, or angle shift.
     */
    suspend fun rerankWithVisionAi(
        engine: ImageEmbeddingEngine,
        queryUri: Uri,
        queryCrop: NormalizedCropRect,
        autoDetectedBox: NormalizedCropRect?,
        candidates: List<SearchMatch>,
        config: CloudAiConfig
    ): Result<AiVisualRerankResult> = withContext(Dispatchers.IO) {
        if (!config.isConfigured) {
            return@withContext Result.failure(IllegalStateException("请先填写免费视觉大模型 API Key"))
        }
        if (!config.provider.supportsVision) {
            return@withContext Result.failure(IllegalStateException("当前模型仅支持文本，请切换智谱 GLM-4V-Flash 或 Gemini 2.5 Flash"))
        }
        val pool = candidates.take(MAX_CONTACT_SHEET_CANDIDATES)
        if (pool.isEmpty()) {
            return@withContext Result.failure(IllegalStateException("当前没有可终审的候选照片"))
        }

        val t0 = System.currentTimeMillis()
        var queryBmp: Bitmap? = null
        val candBmps = ArrayList<Bitmap?>(pool.size)
        var sheetBmp: Bitmap? = null
        try {
            val rawQuery = engine.decodePreparedBitmap(queryUri, maxEdge = 640)
                ?: return@withContext Result.failure(IllegalStateException("无法读取目标查询图"))
            val rect = when {
                !queryCrop.isFullFrame() -> queryCrop.normalized()
                autoDetectedBox != null -> autoDetectedBox.normalized()
                else -> null
            }
            queryBmp = if (rect != null) {
                val x = (rect.left * rawQuery.width).roundToInt().coerceIn(0, max(0, rawQuery.width - 2))
                val y = (rect.top * rawQuery.height).roundToInt().coerceIn(0, max(0, rawQuery.height - 2))
                val w = ((rect.right - rect.left) * rawQuery.width).roundToInt().coerceIn(1, rawQuery.width - x)
                val h = ((rect.bottom - rect.top) * rawQuery.height).roundToInt().coerceIn(1, rawQuery.height - y)
                val cropped = Bitmap.createBitmap(rawQuery, x, y, w, h)
                if (cropped !== rawQuery) rawQuery.recycle()
                cropped
            } else {
                rawQuery
            }

            for (m in pool) {
                val bmp = engine.decodePreparedBitmap(Uri.parse(m.photo.uri), maxEdge = 420)
                candBmps.add(bmp)
            }

            sheetBmp = buildContactSheetBitmap(queryBmp, candBmps)
            val jpegB64 = bitmapToJpegBase64(sheetBmp, quality = 86)

            val prompt = buildVisualJudgePrompt(pool.size)
            val rawReply = callVisionApi(config, prompt, jpegB64)
            val verdicts = parseVisualRerankJson(rawReply, pool.size)
            val reordered = applyAiVisualRerank(candidates, verdicts)
            val elapsed = System.currentTimeMillis() - t0
            Result.success(
                AiVisualRerankResult(
                    reranked = reordered,
                    matchedCount = verdicts.size,
                    providerLabel = "${config.provider.displayName} · ${config.model}",
                    elapsedMs = elapsed
                )
            )
        } catch (t: Throwable) {
            Result.failure(t)
        } finally {
            try { sheetBmp?.recycle() } catch (_: Throwable) {}
            try { queryBmp?.recycle() } catch (_: Throwable) {}
            for (b in candBmps) {
                try { b?.recycle() } catch (_: Throwable) {}
            }
        }
    }

    /**
     * Generates copyable CN (1688/淘宝) / EN (Amazon/Wayfair) / RU (Ozon/Wildberries) sourcing
     * keywords for the cropped product photo using the configured Vision AI.
     */
    suspend fun generateSourcingKeywords(
        imageBitmap: Bitmap,
        config: CloudAiConfig
    ): Result<SourcingKeywordsResult> = withContext(Dispatchers.IO) {
        if (!config.isConfigured || !config.provider.supportsVision) {
            return@withContext Result.failure(IllegalStateException("请先在「AI 视觉设置」中配置免费视觉模型（如智谱 GLM-4V-Flash 或 Gemini）"))
        }
        try {
            val scaled = scaleBitmapMaxEdge(imageBitmap, 960)
            val b64 = try {
                bitmapToJpegBase64(scaled, quality = 85)
            } finally {
                if (scaled !== imageBitmap) scaled.recycle()
            }
            val prompt = """
你是资深家具与跨境电商选品专家。请观察图片中的核心商品，提炼可直接粘贴搜索同款/源头工厂的精准关键词。
严格只输出 JSON（不要解释、不要 Markdown 代码块）：
{
  "summary": "一句话概括商品品类、风格、材质与核心特征（25字以内）",
  "cn": ["1688/淘宝源头找款词1", "关键词2", "关键词3"],
  "en": ["Amazon/Wayfair/Google English keyword 1", "keyword 2", "keyword 3"],
  "ru": ["Ozon/Wildberries Russian keyword 1", "keyword 2", "keyword 3"]
}
            """.trimIndent()
            val raw = callVisionApi(config, prompt, b64)
            Result.success(parseSourcingKeywordsJson(raw))
        } catch (t: Throwable) {
            Result.failure(t)
        }
    }

    /**
     * Renders a dark-framed high-clarity numbered contact sheet:
     * Top banner = Target Query product; Below = 3xN or 4xN grid with bold `#1..#N` corner badges.
     */
    fun buildContactSheetBitmap(
        queryBitmap: Bitmap,
        candidateBitmaps: List<Bitmap?>
    ): Bitmap {
        val count = candidateBitmaps.size.coerceIn(1, MAX_CONTACT_SHEET_CANDIDATES)
        val cols = if (count <= 9) 3 else 4
        val rows = ceil(count / cols.toFloat()).toInt().coerceAtLeast(1)
        val cellSize = if (cols == 3) 420 else 360
        val gap = 14
        val headerHeight = 360
        val width = gap + cols * (cellSize + gap)
        val height = headerHeight + gap + rows * (cellSize + gap)

        val out = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(out)
        canvas.drawColor(Color.rgb(16, 16, 20))

        // Header: Target Query centered with bright ivory border & label
        val qBoxSize = 290
        val qLeft = (width - qBoxSize) / 2f
        val qTop = 50f
        val qRect = RectF(qLeft, qTop, qLeft + qBoxSize, qTop + qBoxSize)

        val titlePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.rgb(245, 245, 247)
            textSize = 30f
            typeface = Typeface.DEFAULT_BOLD
            textAlign = Paint.Align.CENTER
        }
        canvas.drawText("TARGET QUERY (目标原图) — 请从下方 #1~#$count 挑出同款产品（含实拍/不同角度/不同灯光）", width / 2f, 34f, titlePaint)

        drawFitInside(canvas, queryBitmap, qRect)
        val borderPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.rgb(250, 204, 21)
            style = Paint.Style.STROKE
            strokeWidth = 5f
        }
        canvas.drawRoundRect(qRect, 14f, 14f, borderPaint)

        // Candidate grid cells
        val badgeBgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.rgb(250, 204, 21)
            style = Paint.Style.FILL
        }
        val badgeTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.rgb(10, 10, 12)
            textSize = 34f
            typeface = Typeface.DEFAULT_BOLD
            textAlign = Paint.Align.CENTER
        }
        val cellBorderPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.rgb(63, 63, 70)
            style = Paint.Style.STROKE
            strokeWidth = 2f
        }

        for (i in 0 until count) {
            val r = i / cols
            val c = i % cols
            val left = (gap + c * (cellSize + gap)).toFloat()
            val top = (headerHeight + gap + r * (cellSize + gap)).toFloat()
            val cellRect = RectF(left, top, left + cellSize, top + cellSize)

            val bmp = candidateBitmaps[i]
            if (bmp != null) {
                drawCenterCrop(canvas, bmp, cellRect)
            } else {
                val ph = Paint().apply { color = Color.rgb(34, 34, 40) }
                canvas.drawRect(cellRect, ph)
            }
            canvas.drawRect(cellRect, cellBorderPaint)

            // High-contrast numbered badge `#1` .. `#16`
            val badgeW = if (i + 1 >= 10) 84f else 66f
            val badgeH = 48f
            val badgeRect = RectF(left + 8f, top + 8f, left + 8f + badgeW, top + 8f + badgeH)
            canvas.drawRoundRect(badgeRect, 10f, 10f, badgeBgPaint)
            val textY = badgeRect.centerY() - (badgeTextPaint.descent() + badgeTextPaint.ascent()) / 2f
            canvas.drawText("#${i + 1}", badgeRect.centerX(), textY, badgeTextPaint)
        }

        return out
    }

    private fun drawCenterCrop(canvas: Canvas, src: Bitmap, dst: RectF) {
        val sw = src.width.coerceAtLeast(1)
        val sh = src.height.coerceAtLeast(1)
        val srcRatio = sw.toFloat() / sh.toFloat()
        val dstRatio = dst.width() / dst.height()
        val srcRect = if (srcRatio > dstRatio) {
            val cropW = (sh * dstRatio).roundToInt().coerceIn(1, sw)
            val x0 = (sw - cropW) / 2
            Rect(x0, 0, x0 + cropW, sh)
        } else {
            val cropH = (sw / dstRatio).roundToInt().coerceIn(1, sh)
            val y0 = (sh - cropH) / 2
            Rect(0, y0, sw, y0 + cropH)
        }
        val paint = Paint(Paint.FILTER_BITMAP_FLAG)
        canvas.drawBitmap(src, srcRect, dst, paint)
    }

    private fun drawFitInside(canvas: Canvas, src: Bitmap, dst: RectF) {
        val bg = Paint().apply { color = Color.rgb(28, 28, 34) }
        canvas.drawRoundRect(dst, 14f, 14f, bg)
        val scale = min(dst.width() / src.width.coerceAtLeast(1), dst.height() / src.height.coerceAtLeast(1))
        val tw = src.width * scale
        val th = src.height * scale
        val l = dst.centerX() - tw / 2f
        val t = dst.centerY() - th / 2f
        val paint = Paint(Paint.FILTER_BITMAP_FLAG)
        canvas.drawBitmap(src, null, RectF(l, t, l + tw, t + th), paint)
    }

    private fun scaleBitmapMaxEdge(src: Bitmap, maxEdge: Int): Bitmap {
        val longest = max(src.width, src.height)
        if (longest <= maxEdge) return src
        val scale = maxEdge.toFloat() / longest.toFloat()
        val tw = max(1, (src.width * scale).roundToInt())
        val th = max(1, (src.height * scale).roundToInt())
        return Bitmap.createScaledBitmap(src, tw, th, true)
    }

    private fun bitmapToJpegBase64(bitmap: Bitmap, quality: Int): String {
        val baos = ByteArrayOutputStream()
        bitmap.compress(Bitmap.CompressFormat.JPEG, quality, baos)
        return Base64.encodeToString(baos.toByteArray(), Base64.NO_WRAP)
    }

    internal fun buildVisualJudgePrompt(candidateCount: Int): String = """
你是极其专业的家具与实体商品买手/质检专家。
图片顶部黄框是【目标商品原图 (TARGET QUERY)】，下方是本地相册初筛出的 #$candidateCount 张候选图（编号 #1 到 #$candidateCount，其中混杂了展厅手机实拍图、暖黄灯光图、45度侧拍图、杂乱背景图以及不同款的干扰图）。

请你像人眼验货一样，**完全忽略拍摄灯光偏黄、展厅杂乱背景、距离远近、拍摄角度（正面/侧面/俯拍）和轻微色差**，重点逐一比对商品的**核心外观结构**：
1. 整体轮廓比例、扶手/靠背/桌面/床头曲线造型；
2. 桌腿/沙发脚/底座结构与材质；
3. 缝线、拉点、折边、纹理、五金细节。

请挑出所有与目标商品属于【同一款产品（含不同颜色/不同角度实拍）】或【极高相似度同系列】的编号，按匹配度从高到低排序（最多返回前 8 个，完全不同款的不要放进来）。
严格只返回 JSON（不要 Markdown 代码块、不要多余说明）：
{
  "matches": [
    {"id": 12, "confidence": 96, "verdict": "同款实拍", "reason": "弧形扶手与胡桃木锥脚完全一致，仅展厅暖光偏黄"},
    {"id": 3, "confidence": 85, "verdict": "同款异色", "reason": "靠背拉点与底座造型一致，面料偏深灰"}
  ]
}
    """.trimIndent()

    private fun callVisionApi(config: CloudAiConfig, prompt: String, jpegBase64: String): String {
        val endpoint = CloudVisionAi.normalizeChatCompletionsEndpoint(
            rawUrl = config.endpoint.ifBlank { config.provider.defaultEndpoint },
            isGeminiNative = config.provider.isGeminiNative
        )
        return if (config.provider.isGeminiNative) {
            callGeminiVision(endpoint, config.model.ifBlank { config.provider.defaultModel }, config.apiKey, prompt, jpegBase64)
        } else {
            callOpenAiCompatibleVision(endpoint, config.model.ifBlank { config.provider.defaultModel }, config.apiKey, prompt, jpegBase64)
        }
    }

    private fun callGeminiVision(
        baseEndpoint: String,
        model: String,
        apiKey: String,
        prompt: String,
        jpegBase64: String
    ): String {
        val trimmedBase = baseEndpoint.trimEnd('/')
        val fullUrl = if (trimmedBase.contains(":generateContent")) {
            trimmedBase
        } else {
            "$trimmedBase/$model:generateContent"
        }
        val sep = if (fullUrl.contains("?")) "&" else "?"
        val conn = (URL("$fullUrl${sep}key=$apiKey").openConnection() as HttpURLConnection).apply {
            requestMethod = "POST"
            connectTimeout = 20_000
            readTimeout = 90_000
            doOutput = true
            setRequestProperty("Content-Type", "application/json; charset=UTF-8")
        }
        val body = JSONObject().apply {
            put("contents", JSONArray().apply {
                put(JSONObject().apply {
                    put("parts", JSONArray().apply {
                        put(JSONObject().put("text", prompt))
                        put(JSONObject().put("inline_data", JSONObject().apply {
                            put("mime_type", "image/jpeg")
                            put("data", jpegBase64)
                        }))
                    })
                })
            })
            put("generationConfig", JSONObject().apply {
                put("temperature", 0.1)
                put("maxOutputTokens", 1200)
            })
        }
        conn.outputStream.use { it.write(body.toString().toByteArray(Charsets.UTF_8)) }
        val code = conn.responseCode
        val resp = (if (code in 200..299) conn.inputStream else conn.errorStream)
            ?.bufferedReader(Charsets.UTF_8)?.use { it.readText() }.orEmpty()
        if (code !in 200..299) {
            throw IllegalStateException("视觉接口返回 HTTP $code: ${resp.take(180)}")
        }
        val root = JSONObject(resp)
        val parts = root.optJSONArray("candidates")
            ?.optJSONObject(0)
            ?.optJSONObject("content")
            ?.optJSONArray("parts")
            ?: throw IllegalStateException("Gemini 返回内容为空")
        val sb = StringBuilder()
        for (i in 0 until parts.length()) {
            val t = parts.optJSONObject(i)?.optString("text").orEmpty()
            if (t.isNotEmpty()) sb.append(t)
        }
        return sb.toString()
    }

    private fun callOpenAiCompatibleVision(
        endpoint: String,
        model: String,
        apiKey: String,
        prompt: String,
        jpegBase64: String
    ): String {
        val conn = (URL(endpoint).openConnection() as HttpURLConnection).apply {
            requestMethod = "POST"
            connectTimeout = 20_000
            readTimeout = 90_000
            doOutput = true
            setRequestProperty("Content-Type", "application/json; charset=UTF-8")
            setRequestProperty("Authorization", "Bearer $apiKey")
        }
        val contentArr = JSONArray().apply {
            put(JSONObject().put("type", "text").put("text", prompt))
            put(JSONObject().put("type", "image_url").put("image_url", JSONObject().apply {
                put("url", "data:image/jpeg;base64,$jpegBase64")
                put("detail", "high")
            }))
        }
        val body = JSONObject().apply {
            put("model", model)
            put("temperature", 0.1)
            put("max_tokens", 1200)
            put("messages", JSONArray().apply {
                put(JSONObject().apply {
                    put("role", "user")
                    put("content", contentArr)
                })
            })
        }
        conn.outputStream.use { it.write(body.toString().toByteArray(Charsets.UTF_8)) }
        val code = conn.responseCode
        val resp = (if (code in 200..299) conn.inputStream else conn.errorStream)
            ?.bufferedReader(Charsets.UTF_8)?.use { it.readText() }.orEmpty()
        if (code !in 200..299) {
            throw IllegalStateException("视觉接口返回 HTTP $code: ${resp.take(180)}")
        }
        val parsed = CloudVisionAi.parseOpenAiResponse(resp)
        return parsed.content.ifBlank { resp }
    }

    /**
     * Pure-Kotlin JSON parser for Vision LLM contact-sheet verdicts (robust against markdown fences
     * and `<think>` reasoning wrappers).
     */
    fun parseVisualRerankJson(rawText: String, maxCandidateNumber: Int): List<AiVisualVerdict> {
        val cleaned = extractJsonObjectText(rawText) ?: return emptyList()
        val obj = try {
            JSONObject(cleaned)
        } catch (_: Throwable) {
            return emptyList()
        }
        val arr = obj.optJSONArray("matches") ?: return emptyList()
        val seen = HashSet<Int>()
        val out = ArrayList<AiVisualVerdict>(arr.length())
        for (i in 0 until arr.length()) {
            val item = arr.optJSONObject(i) ?: continue
            val rawId = when {
                item.has("id") -> item.opt("id")
                item.has("index") -> item.opt("index")
                else -> null
            }
            val id = parseCandidateId(rawId)
            if (id !in 1..maxCandidateNumber || !seen.add(id)) continue
            val conf = item.optInt("confidence", 80).coerceIn(1, 100)
            val verdict = item.optString("verdict", "AI 确认").trim().ifBlank { "AI 确认" }.take(12)
            val reason = item.optString("reason", "").trim().take(48)
            out.add(AiVisualVerdict(candidateNumber = id, confidence = conf, verdict = verdict, reason = reason))
        }
        out.sortByDescending { it.confidence }
        return out
    }

    fun parseSourcingKeywordsJson(rawText: String): SourcingKeywordsResult {
        val cleaned = extractJsonObjectText(rawText)
            ?: return SourcingKeywordsResult(emptyList(), emptyList(), emptyList(), rawText.trim().take(60))
        return try {
            val obj = JSONObject(cleaned)
            fun readStrList(key: String): List<String> {
                val arr = obj.optJSONArray(key) ?: return emptyList()
                return buildList {
                    for (i in 0 until arr.length()) {
                        val s = arr.optString(i).trim()
                        if (s.isNotEmpty()) add(s)
                    }
                }.take(5)
            }
            SourcingKeywordsResult(
                cnKeywords = readStrList("cn"),
                enKeywords = readStrList("en"),
                ruKeywords = readStrList("ru"),
                summary = obj.optString("summary", "").trim()
            )
        } catch (_: Throwable) {
            SourcingKeywordsResult(emptyList(), emptyList(), emptyList(), rawText.trim().take(60))
        }
    }

    /**
     * Promotes AI-verified matches to the top of the result list in AI confidence order,
     * attaching `aiConfidence`, `aiVerdict`, and `aiReason`, while keeping unmentioned
     * offline-ranked photos cleanly underneath.
     */
    fun applyAiVisualRerank(
        candidates: List<SearchMatch>,
        verdicts: List<AiVisualVerdict>
    ): List<SearchMatch> {
        if (candidates.isEmpty() || verdicts.isEmpty()) return candidates
        val promoted = ArrayList<SearchMatch>(verdicts.size)
        val usedIndices = HashSet<Int>(verdicts.size)

        for (v in verdicts) {
            val idx = v.candidateNumber - 1
            if (idx !in candidates.indices || !usedIndices.add(idx)) continue
            val base = candidates[idx]
            val aiNorm = (v.confidence / 100f).coerceIn(0.40f, 0.99f)
            val blendedScore = max(aiNorm, 0.72f * aiNorm + 0.28f * base.score).coerceIn(0f, 1f)
            promoted.add(
                base.copy(
                    score = blendedScore,
                    aiConfidence = v.confidence,
                    aiVerdict = v.verdict,
                    aiReason = v.reason
                )
            )
        }
        val remaining = candidates.filterIndexed { idx, _ -> idx !in usedIndices }
        return promoted + remaining
    }

    private fun parseCandidateId(raw: Any?): Int = when (raw) {
        is Number -> raw.toInt()
        is String -> raw.trim().removePrefix("#").toIntOrNull() ?: -1
        else -> -1
    }

    private fun extractJsonObjectText(raw: String): String? {
        val stripped = raw
            .replace(Regex("(?s)<think>.*?</think>"), "")
            .replace(Regex("(?s)```(?:json)?\\s*"), "")
            .replace("```", "")
            .trim()
        val start = stripped.indexOf('{')
        val end = stripped.lastIndexOf('}')
        if (start < 0 || end <= start) return null
        return stripped.substring(start, end + 1)
    }
}
