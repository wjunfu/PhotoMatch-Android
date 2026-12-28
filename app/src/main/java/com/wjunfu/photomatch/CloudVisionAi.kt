package com.wjunfu.photomatch

import android.content.Context
import android.graphics.Bitmap
import android.util.Base64
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import org.json.JSONArray
import org.json.JSONObject
import java.io.ByteArrayOutputStream
import java.net.HttpURLConnection
import java.net.URL
import kotlin.math.max
import kotlin.math.roundToInt

enum class CloudAiProvider(
    val displayName: String,
    val badge: String,
    val defaultEndpoint: String,
    val defaultModel: String,
    val keyUrlHint: String,
    val isGeminiNative: Boolean = false
) {
    ZHIPU_FREE(
        displayName = "智谱 GLM-4V-Flash",
        badge = "国内直连 · 免费",
        defaultEndpoint = "https://open.bigmodel.cn/api/paas/v4/chat/completions",
        defaultModel = "glm-4v-flash",
        keyUrlHint = "open.bigmodel.cn（注册免绑卡免费领 Key）"
    ),
    GEMINI_FREE(
        displayName = "Google Gemini 2.5 Flash",
        badge = "免费额度 · 免绑卡",
        defaultEndpoint = "https://generativelanguage.googleapis.com/v1beta/models",
        defaultModel = "gemini-2.5-flash",
        keyUrlHint = "aistudio.google.com/apikey（Google账号免费领）",
        isGeminiNative = true
    ),
    QWEN_FREE(
        displayName = "通义千问 Qwen-VL-Max",
        badge = "国内直连 · 表格强",
        defaultEndpoint = "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions",
        defaultModel = "qwen-vl-max",
        keyUrlHint = "bailian.console.aliyun.com（新号送免费额度）"
    ),
    CUSTOM_OPENAI(
        displayName = "自定义 OpenAI 兼容接口",
        badge = "任意视觉模型",
        defaultEndpoint = "https://api.openai.com/v1/chat/completions",
        defaultModel = "gpt-4o-mini",
        keyUrlHint = "填写你的兼容接口 URL、模型名与 Key"
    )
}

data class CloudAiConfig(
    val provider: CloudAiProvider = CloudAiProvider.ZHIPU_FREE,
    val apiKey: String = "",
    val endpoint: String = CloudAiProvider.ZHIPU_FREE.defaultEndpoint,
    val model: String = CloudAiProvider.ZHIPU_FREE.defaultModel
) {
    val isConfigured: Boolean get() = apiKey.trim().isNotEmpty()
}

class CloudAiPrefs(context: Context) {
    private val prefs = context.getSharedPreferences("photomatch_cloud_ai", Context.MODE_PRIVATE)

    fun load(): CloudAiConfig {
        val provName = prefs.getString(KEY_PROVIDER, CloudAiProvider.ZHIPU_FREE.name)
        val provider = CloudAiProvider.entries.firstOrNull { it.name == provName } ?: CloudAiProvider.ZHIPU_FREE
        val key = prefs.getString(KEY_API_KEY, "").orEmpty()
        val endpoint = prefs.getString(KEY_ENDPOINT, "").orEmpty().ifBlank { provider.defaultEndpoint }
        val model = prefs.getString(KEY_MODEL, "").orEmpty().ifBlank { provider.defaultModel }
        return CloudAiConfig(provider = provider, apiKey = key, endpoint = endpoint, model = model)
    }

    fun save(config: CloudAiConfig) {
        prefs.edit()
            .putString(KEY_PROVIDER, config.provider.name)
            .putString(KEY_API_KEY, config.apiKey.trim())
            .putString(KEY_ENDPOINT, config.endpoint.trim().ifBlank { config.provider.defaultEndpoint })
            .putString(KEY_MODEL, config.model.trim().ifBlank { config.provider.defaultModel })
            .apply()
    }

    fun clearKey() {
        prefs.edit().remove(KEY_API_KEY).apply()
    }

    companion object {
        private const val KEY_PROVIDER = "provider"
        private const val KEY_API_KEY = "api_key"
        private const val KEY_ENDPOINT = "endpoint"
        private const val KEY_MODEL = "model"
    }
}

data class CloudContractResult(
    val markdown: String,
    val providerLabel: String,
    val elapsedMs: Long
)

/**
 * Zero-dependency Cloud Vision AI engine for ultra-accurate contract/table reconstruction
 * and key-term review using free-tier APIs (no credit card required).
 */
object CloudVisionAi {

    private const val CONTRACT_RECONSTRUCT_PROMPT = """你是一位顶级中文电子合同排版与文字识别专家。
请仔细阅读图片中的合同/报价单/文件，将其完整、精准地还原为可直接排版生成全新电子合同的规范 Markdown：

【严格要求】
1. 100% 忠实于原图中的每一个文字、公司名称、合同编号、日期、数量、单价、总金额与条款，绝不擅自修改或臆造任何数字。
2. 遇到红色公章遮挡或文字略淡的区域，结合上下文仔细辨认，确保准确还原被盖章压住的文字。
3. 文档主标题用一级标题 `# 标题`（例如 `# 供货合同`）；主要大章节用二级标题 `## 一、产品明细`。
4. 所有表格必须还原为规范 Markdown 表格（`| 列1 | 列2 | ... |` 加上 `| --- | --- | ... |` 分隔行），单元格内若有换行请用空格或分号连接，不要破坏表格列数。若表格中有产品图片列，在该格写 `[产品图]`。
5. 保留原有甲乙方信息、编号条款（如 2.1、2.2）与落款签章行。
6. 只输出干净的 Markdown 正文，不要输出 ```markdown 代码块包裹，不要添加任何解释性前后缀。"""

    private const val CONTRACT_REVIEW_PROMPT = """请根据下面这份合同/单据内容，用最简洁实用的中文列出核心关键信息（方便发微信核对）：
1. 合同名称与编号
2. 采购方（甲方）与 供货方（乙方）
3. 产品明细、数量与总金额（核对大小写金额与单价×数量是否一致）
4. 付款方式（定金、尾款比例/金额、工期）
5. 交货时间、运费承担与目的地
6. 关键注意事项 / 潜在风险提醒（最多 3 条，如未含税、不含运费、违约金条款等）"""

    /**
     * Reconstructs a photographed contract or document into clean structured Markdown
     * via the user's configured free Cloud Vision AI provider.
     */
    suspend fun reconstructContractMarkdown(
        bitmap: Bitmap,
        config: CloudAiConfig
    ): Result<CloudContractResult> = withContext(Dispatchers.IO) {
        if (!config.isConfigured) {
            return@withContext Result.failure(IllegalStateException("尚未配置云端 AI API Key"))
        }
        val t0 = System.currentTimeMillis()
        runCatching {
            val base64Jpeg = encodeBitmapJpegBase64(bitmap, maxEdge = 1800, quality = 88)
            val rawText = if (config.provider.isGeminiNative) {
                callGeminiVision(config, CONTRACT_RECONSTRUCT_PROMPT, base64Jpeg)
            } else {
                callOpenAiCompatibleVision(config, CONTRACT_RECONSTRUCT_PROMPT, base64Jpeg)
            }
            val cleaned = stripMarkdownCodeFences(rawText).trim()
            if (cleaned.isBlank()) error("云端 AI 返回内容为空，请重试")
            CloudContractResult(
                markdown = cleaned,
                providerLabel = config.provider.displayName,
                elapsedMs = System.currentTimeMillis() - t0
            )
        }
    }

    /**
     * Generates a concise business summary & risk audit for the recognized contract text.
     */
    suspend fun reviewContract(
        contractMarkdown: String,
        config: CloudAiConfig
    ): Result<String> = withContext(Dispatchers.IO) {
        if (!config.isConfigured) {
            return@withContext Result.failure(IllegalStateException("尚未配置云端 AI API Key"))
        }
        runCatching {
            val prompt = "$CONTRACT_REVIEW_PROMPT\n\n---\n$contractMarkdown"
            val raw = if (config.provider.isGeminiNative) {
                callGeminiText(config, prompt)
            } else {
                callOpenAiCompatibleText(config, prompt)
            }
            raw.trim().ifBlank { error("AI 未返回核对结果") }
        }
    }

    /**
     * Tests API connectivity with a minimal lightweight text ping.
     */
    suspend fun testConnection(config: CloudAiConfig): Result<String> = withContext(Dispatchers.IO) {
        if (!config.isConfigured) {
            return@withContext Result.failure(IllegalStateException("请先填写 API Key"))
        }
        runCatching {
            val reply = if (config.provider.isGeminiNative) {
                callGeminiText(config, "请只回复：连接正常")
            } else {
                callOpenAiCompatibleText(config, "请只回复：连接正常")
            }
            reply.trim().ifBlank { "连接正常" }
        }
    }

    private fun encodeBitmapJpegBase64(src: Bitmap, maxEdge: Int, quality: Int): String {
        val longest = max(src.width, src.height)
        val scaled = if (longest > maxEdge) {
            val s = maxEdge.toFloat() / longest.toFloat()
            Bitmap.createScaledBitmap(
                src,
                max(64, (src.width * s).roundToInt()),
                max(64, (src.height * s).roundToInt()),
                true
            )
        } else {
            src
        }
        return try {
            val baos = ByteArrayOutputStream()
            scaled.compress(Bitmap.CompressFormat.JPEG, quality, baos)
            Base64.encodeToString(baos.toByteArray(), Base64.NO_WRAP)
        } finally {
            if (scaled !== src) scaled.recycle()
        }
    }

    private fun callGeminiVision(config: CloudAiConfig, prompt: String, base64Jpeg: String): String {
        val base = config.endpoint.trimEnd('/')
        val model = config.model.trim().ifBlank { CloudAiProvider.GEMINI_FREE.defaultModel }
        val url = "$base/$model:generateContent?key=${config.apiKey.trim()}"
        val payload = JSONObject().apply {
            put("contents", JSONArray().put(JSONObject().apply {
                put("parts", JSONArray()
                    .put(JSONObject().put("text", prompt))
                    .put(JSONObject().put("inline_data", JSONObject()
                        .put("mime_type", "image/jpeg")
                        .put("data", base64Jpeg)
                    ))
                )
            }))
            put("generationConfig", JSONObject().put("temperature", 0.1))
        }
        val resp = postJson(url, payload.toString(), headers = emptyMap())
        return parseGeminiResponseText(resp)
    }

    private fun callGeminiText(config: CloudAiConfig, prompt: String): String {
        val base = config.endpoint.trimEnd('/')
        val model = config.model.trim().ifBlank { CloudAiProvider.GEMINI_FREE.defaultModel }
        val url = "$base/$model:generateContent?key=${config.apiKey.trim()}"
        val payload = JSONObject().apply {
            put("contents", JSONArray().put(JSONObject().apply {
                put("parts", JSONArray().put(JSONObject().put("text", prompt)))
            }))
            put("generationConfig", JSONObject().put("temperature", 0.1))
        }
        val resp = postJson(url, payload.toString(), headers = emptyMap())
        return parseGeminiResponseText(resp)
    }

    private fun callOpenAiCompatibleVision(config: CloudAiConfig, prompt: String, base64Jpeg: String): String {
        val url = config.endpoint.trim()
        val model = config.model.trim().ifBlank { config.provider.defaultModel }
        val contentArr = JSONArray()
            .put(JSONObject().put("type", "text").put("text", prompt))
            .put(JSONObject()
                .put("type", "image_url")
                .put("image_url", JSONObject().put("url", "data:image/jpeg;base64,$base64Jpeg"))
            )
        val payload = JSONObject().apply {
            put("model", model)
            put("temperature", 0.1)
            put("messages", JSONArray().put(JSONObject()
                .put("role", "user")
                .put("content", contentArr)
            ))
        }
        val resp = postJson(url, payload.toString(), headers = mapOf("Authorization" to "Bearer ${config.apiKey.trim()}"))
        return parseOpenAiResponseText(resp)
    }

    private fun callOpenAiCompatibleText(config: CloudAiConfig, prompt: String): String {
        val url = config.endpoint.trim()
        val model = config.model.trim().ifBlank { config.provider.defaultModel }
        val payload = JSONObject().apply {
            put("model", model)
            put("temperature", 0.1)
            put("messages", JSONArray().put(JSONObject()
                .put("role", "user")
                .put("content", prompt)
            ))
        }
        val resp = postJson(url, payload.toString(), headers = mapOf("Authorization" to "Bearer ${config.apiKey.trim()}"))
        return parseOpenAiResponseText(resp)
    }

    private fun postJson(urlStr: String, jsonBody: String, headers: Map<String, String>): String {
        val conn = (URL(urlStr).openConnection() as HttpURLConnection).apply {
            requestMethod = "POST"
            connectTimeout = 20_000
            readTimeout = 90_000
            doOutput = true
            setRequestProperty("Content-Type", "application/json; charset=utf-8")
            setRequestProperty("Accept", "application/json")
            headers.forEach { (k, v) -> setRequestProperty(k, v) }
        }
        return try {
            conn.outputStream.use { it.write(jsonBody.toByteArray(Charsets.UTF_8)) }
            val code = conn.responseCode
            val stream = if (code in 200..299) conn.inputStream else conn.errorStream
            val body = stream?.bufferedReader(Charsets.UTF_8)?.use { it.readText() }.orEmpty()
            if (code !in 200..299) {
                val hint = body.take(220).replace("\n", " ")
                error("云端接口错误 (HTTP $code): $hint")
            }
            body
        } finally {
            conn.disconnect()
        }
    }

    /**
     * Parses Gemini `generateContent` JSON text (100% JVM unit-testable).
     */
    fun parseGeminiResponseText(jsonStr: String): String {
        val root = JSONObject(jsonStr)
        val candidates = root.optJSONArray("candidates") ?: return ""
        if (candidates.length() == 0) return ""
        val parts = candidates.getJSONObject(0)
            .optJSONObject("content")
            ?.optJSONArray("parts") ?: return ""
        val sb = StringBuilder()
        for (i in 0 until parts.length()) {
            val t = parts.getJSONObject(i).optString("text", "")
            if (t.isNotEmpty()) sb.append(t)
        }
        return sb.toString()
    }

    /**
     * Parses OpenAI-compatible `chat/completions` JSON text (100% JVM unit-testable).
     */
    fun parseOpenAiResponseText(jsonStr: String): String {
        val root = JSONObject(jsonStr)
        val choices = root.optJSONArray("choices") ?: return ""
        if (choices.length() == 0) return ""
        val msg = choices.getJSONObject(0).optJSONObject("message") ?: return ""
        return msg.optString("content", "")
    }

    /**
     * Removes leading/trailing ```markdown ... ``` fences if returned by an LLM (100% JVM unit-testable).
     */
    fun stripMarkdownCodeFences(raw: String): String {
        var s = raw.trim()
        if (s.startsWith("```")) {
            val firstNl = s.indexOf('\n')
            if (firstNl > 0) s = s.substring(firstNl + 1)
        }
        if (s.endsWith("```")) {
            s = s.substring(0, s.length - 3)
        }
        return s.trim()
    }
}
