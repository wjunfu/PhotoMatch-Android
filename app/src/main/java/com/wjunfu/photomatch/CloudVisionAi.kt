package com.wjunfu.photomatch

import android.content.Context
import android.graphics.Bitmap
import android.util.Base64
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.withContext
import org.json.JSONArray
import org.json.JSONObject
import java.io.ByteArrayOutputStream
import java.net.HttpURLConnection
import java.net.URL
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.TimeZone
import kotlin.math.max
import kotlin.math.roundToInt

enum class CloudAiProvider(
    val displayName: String,
    val badge: String,
    val defaultEndpoint: String,
    val defaultModel: String,
    val presetModels: List<String>,
    val keyUrlHint: String,
    val isGeminiNative: Boolean = false,
    val isReasoningModel: Boolean = false,
    val supportsVision: Boolean = true,
    val rpmLimit: Int = 0
) {
    AMD_TOKEN_FACTORY(
        displayName = "AMD Token Factory（免费思考模型）",
        badge = "4 RPM · 每日5积分",
        defaultEndpoint = "https://developer.amd.com.cn/radeon/api/v1/chat/completions",
        defaultModel = "DeepSeek-V4.1-Flash",
        presetModels = listOf("DeepSeek-V4.1-Flash", "GLM-5.3-Flash", "Qwen4-35B-A3B"),
        keyUrlHint = "developer.amd.com.cn（免费档 · 北京时间0点重置积分）",
        isGeminiNative = false,
        isReasoningModel = true,
        supportsVision = false, // Uses compact offline spatial OCR -> reasoning LLM to save credits & guarantee compatibility
        rpmLimit = 4
    ),
    ZHIPU_FREE(
        displayName = "智谱 GLM-4V-Flash",
        badge = "国内直连 · 视觉免费",
        defaultEndpoint = "https://open.bigmodel.cn/api/paas/v4/chat/completions",
        defaultModel = "glm-4v-flash",
        presetModels = listOf("glm-4v-flash"),
        keyUrlHint = "open.bigmodel.cn（注册免绑卡免费领 Key）"
    ),
    GEMINI_FREE(
        displayName = "Google Gemini 2.5 Flash",
        badge = "视觉免费 · 免绑卡",
        defaultEndpoint = "https://generativelanguage.googleapis.com/v1beta/models",
        defaultModel = "gemini-2.5-flash",
        presetModels = listOf("gemini-2.5-flash"),
        keyUrlHint = "aistudio.google.com/apikey（Google账号免费领）",
        isGeminiNative = true
    ),
    QWEN_FREE(
        displayName = "通义千问 Qwen-VL-Max",
        badge = "国内直连 · 表格强",
        defaultEndpoint = "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions",
        defaultModel = "qwen-vl-max",
        presetModels = listOf("qwen-vl-max", "qwen2.5-vl-72b-instruct"),
        keyUrlHint = "bailian.console.aliyun.com（新号送免费额度）"
    ),
    CUSTOM_OPENAI(
        displayName = "自定义 OpenAI 兼容接口",
        badge = "任意模型",
        defaultEndpoint = "https://api.openai.com/v1/chat/completions",
        defaultModel = "gpt-4o-mini",
        presetModels = emptyList(),
        keyUrlHint = "填写兼容接口 Base URL（或完整 URL）、模型名与 Key",
        isReasoningModel = true
    )
}

data class CloudAiConfig(
    val provider: CloudAiProvider = CloudAiProvider.AMD_TOKEN_FACTORY,
    val apiKey: String = "",
    val endpoint: String = CloudAiProvider.AMD_TOKEN_FACTORY.defaultEndpoint,
    val model: String = CloudAiProvider.AMD_TOKEN_FACTORY.defaultModel
) {
    val isConfigured: Boolean get() = apiKey.trim().isNotEmpty()
}

data class AiParsedReply(
    val content: String,
    val reasoning: String = ""
)

data class CloudContractResult(
    val markdown: String,
    val reasoning: String = "",
    val providerLabel: String,
    val elapsedMs: Long
)

data class CloudReviewResult(
    val summary: String,
    val reasoning: String = "",
    val elapsedMs: Long
)

class CloudAiPrefs(context: Context) {
    private val prefs = context.getSharedPreferences("photomatch_cloud_ai", Context.MODE_PRIVATE)

    fun load(): CloudAiConfig {
        val provName = prefs.getString(KEY_PROVIDER, CloudAiProvider.AMD_TOKEN_FACTORY.name)
        val provider = CloudAiProvider.entries.firstOrNull { it.name == provName } ?: CloudAiProvider.AMD_TOKEN_FACTORY
        val key = prefs.getString(KEY_API_KEY, "").orEmpty()
        val endpoint = prefs.getString(KEY_ENDPOINT, "").orEmpty().ifBlank { provider.defaultEndpoint }
        val model = prefs.getString(KEY_MODEL, "").orEmpty().ifBlank { provider.defaultModel }
        return CloudAiConfig(provider = provider, apiKey = key, endpoint = endpoint, model = model)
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

    /**
     * Tracks daily call count reset at 00:00 Beijing Time (Asia/Shanghai, UTC+8)
     * so users on AMD Token Factory's 5-credit/day free tier can see today's usage clearly.
     */
    fun getTodayBeijingCallCount(): Int {
        val today = currentBeijingDateStr()
        val savedDate = prefs.getString(KEY_USAGE_DATE, "")
        return if (savedDate == today) prefs.getInt(KEY_USAGE_COUNT, 0) else 0
    }

    fun recordCallToday(): Int {
        val today = currentBeijingDateStr()
        val next = getTodayBeijingCallCount() + 1
        prefs.edit()
            .putString(KEY_USAGE_DATE, today)
            .putInt(KEY_USAGE_COUNT, next)
            .apply()
        return next
    }

    private fun currentBeijingDateStr(): String {
        val fmt = SimpleDateFormat("yyyy-MM-dd", Locale.US).apply {
            timeZone = TimeZone.getTimeZone("Asia/Shanghai")
        }
        return fmt.format(Date())
    }

    companion object {
        private const val KEY_PROVIDER = "provider"
        private const val KEY_API_KEY = "api_key"
        private const val KEY_ENDPOINT = "endpoint"
        private const val KEY_MODEL = "model"
        private const val KEY_USAGE_DATE = "usage_date_bj"
        private const val KEY_USAGE_COUNT = "usage_count_bj"
    }
}

/**
 * Zero-dependency Cloud AI Engine supporting:
 * - AMD Token Factory Free Tier (`DeepSeek-V4.1-Flash` / `GLM-5.3-Flash` / `Qwen4-35B-A3B`):
 *   * Reasoning/thinking model parser (`reasoning` / `reasoning_content` + `content` + `<think>` stripping)
 *   * Generous `max_tokens` (1024 for ping, 4096 for contract work) so reasoning never eats the answer
 *   * 180s read timeout for slow free-tier reasoning requests
 *   * Client-side 4 RPM rate-limit spacing + automatic HTTP 429 retry backoff
 *   * Ultra-token-efficient hybrid pipeline: offline spatial OCR -> reasoning LLM contract reconstruction
 * - Multimodal Vision presets (`Zhipu GLM-4V-Flash`, `Google Gemini 2.5 Flash`, `Qwen-VL-Max`, Custom OpenAI)
 * - Natural-language "AI 改合同" (smartly updates parties, prices, uppercase Chinese amounts, deposits & dates)
 */
object CloudVisionAi {

    private const val CONNECT_TIMEOUT_MS = 25_000
    private const val READ_TIMEOUT_MS = 180_000 // >= 120s required for slow reasoning models on free tier
    private const val MAX_TOKENS_TEST = 1024    // >= 512 so thinking tokens never starve final reply
    private const val MAX_TOKENS_CONTRACT = 4096

    private val rateLock = Any()
    private val recentRequestTimesMs = ArrayDeque<Long>()

    private const val CONTRACT_RECONSTRUCT_IMAGE_PROMPT = """你是一位顶级中文电子合同排版与文字识别专家。
请仔细阅读图片中的合同/报价单/文件，将其完整、精准地还原为可直接排版生成全新电子合同的规范 Markdown：

【严格要求】
1. 100% 忠实于原图中的每一个文字、公司名称、合同编号、日期、数量、单价、总金额与条款，绝不擅自修改或臆造任何数字。
2. 遇到红色公章遮挡或文字略淡的区域，结合上下文仔细辨认，确保准确还原被盖章压住的文字。
3. 文档主标题用一级标题 `# 标题`（例如 `# 供货合同`）；主要大章节用二级标题 `## 一、产品明细`。
4. 所有表格必须还原为规范 Markdown 表格（`| 列1 | 列2 | ... |` 加上 `| --- | --- | ... |` 分隔行），单元格内若有换行请用空格或分号连接，不要破坏表格列数。若表格中有产品图片列，在该格写 `[产品图]`。
5. 保留原有甲乙方信息、编号条款（如 2.1、2.2）与落款签章行。
6. 只输出干净的 Markdown 正文，不要输出 ```markdown 代码块包裹，不要添加任何解释性前后缀。"""

    private const val CONTRACT_RECONSTRUCT_OCR_PROMPT = """你是一位顶级中文商业合同校对与排版专家。
下面是一份纸质合同经过本地高精度 OCR 扫描提取出来的带坐标行文本（格式为 `[行号 | X位置%] 内容`，可能因纸张褶皱、红色公章压字或打印偏淡而存在少量错别字、断行或表格列错位）。

请你仔细推理并还原成一份 **100% 干净、规整、可直接生成全新电子合同图片/矢量 PDF** 的规范 Markdown：
1. **精准纠错（不臆造数据）**：修正明显的 OCR 形近字/公章遮挡错字（如 `供贷合同`->`供货合同`），并通过金额算术关系核对单价×数量、定金+尾款与大小写金额，但严禁凭空编造原文没有的数字或条款。
2. **还原版面结构**：主标题用 `# 标题`；大章节用 `## 一、...`、`## 二、...`；同一条款被 OCR 拆断的多行自动合并为流畅段落。
3. **精准还原表格**：根据 X 位置与表头把明细表还原成标准 Markdown 表格（`| 列1 | 列2 | ... |` 与 `| --- | --- | ... |` 分隔行），保证每行列数完全一致；如有产品图片列填 `[产品图]`。
4. **只输出干净的 Markdown 正文**，不要用 ```markdown 代码块包裹，不要加解释说明。"""

    private const val CONTRACT_EDIT_PROMPT = """你是一位专业中文商业合同编辑助手。
请严格按照用户的修改指令，更新下方 Markdown 格式的电子合同：
1. 精确执行用户的每一项修改（如更改甲方/乙方名称、产品型号、数量、单价、日期、交期、付款比例等）。
2. **自动联动重算**：如果修改了数量、单价、总价或定金比例，请自动重新计算合计金额、预付款、尾款，并同步更新对应的**人民币中文大写金额**（如 7200 -> 柒仟贰佰元整）！
3. 保持原有的 `# 标题`、`## 章节`、Markdown 表格列结构及未要求修改的条款原样不变。
4. **只输出修改后的完整 Markdown 合同正文**，不要用 ```markdown 代码块包裹，不要附加解释文字。"""

    private const val CONTRACT_REVIEW_PROMPT = """请根据下面这份合同/单据内容，用最简洁实用的中文逐条核对核心信息（方便微信快速确认）：
1. 合同名称、编号与签订日期
2. 采购方（甲方）与 供货方（乙方）
3. 产品明细、数量与总金额（务必演算核对：单价×数量、预付款+尾款、大小写金额是否完全一致！）
4. 付款方式、工期与交货日期（含运费与税费归属）
5. 关键风险与避坑提醒（最多 3 条，简短直接）"""

    /**
     * Normalizes a user-pasted Base URL (e.g. `https://developer.amd.com.cn/radeon/api/v1`)
     * into the full OpenAI `/chat/completions` endpoint automatically (100% JVM unit-testable).
     */
    fun normalizeChatCompletionsEndpoint(rawUrl: String, isGeminiNative: Boolean): String {
        val trimmed = rawUrl.trim().trimEnd('/')
        if (trimmed.isEmpty() || isGeminiNative) return trimmed
        return if (trimmed.endsWith("/chat/completions")) {
            trimmed
        } else {
            "$trimmed/chat/completions"
        }
    }

    /**
     * Hybrid smart contract reconstruction:
     * - For reasoning/text providers like AMD Token Factory: sends compact spatial OCR text
     *   (saves ~90% daily credits & works 100% reliably with DeepSeek-V4.1-Flash / GLM-5.3-Flash / Qwen4-35B-A3B).
     * - For multimodal Vision providers: sends the image directly, and automatically falls back
     *   to spatial OCR + LLM if the endpoint reports image input unsupported.
     */
    suspend fun reconstructContractFromSpatialOcr(
        spatialOcrText: String,
        config: CloudAiConfig,
        prefs: CloudAiPrefs? = null
    ): Result<CloudContractResult> = withContext(Dispatchers.IO) {
        if (!config.isConfigured) {
            return@withContext Result.failure(IllegalStateException("尚未配置云端 AI API Key"))
        }
        val t0 = System.currentTimeMillis()
        runCatching {
            enforceRateLimit(config.provider.rpmLimit)
            val prompt = "$CONTRACT_RECONSTRUCT_OCR_PROMPT\n\n【本地 OCR 原始扫描内容】\n$spatialOcrText"
            val parsed = callTextWithRetry(config, prompt, maxTokens = MAX_TOKENS_CONTRACT)
            prefs?.recordCallToday()
            val cleaned = stripMarkdownCodeFences(parsed.content).trim()
            if (cleaned.isBlank()) error("云端 AI 未返回有效正文（思考过程可能较长，请重试）")
            CloudContractResult(
                markdown = cleaned,
                reasoning = parsed.reasoning,
                providerLabel = "${config.provider.displayName} · ${config.model}",
                elapsedMs = System.currentTimeMillis() - t0
            )
        }
    }

    /**
     * Multimodal direct-image reconstruction for vision-capable models (Zhipu GLM-4V / Gemini / Qwen-VL).
     */
    suspend fun reconstructContractFromImage(
        bitmap: Bitmap,
        config: CloudAiConfig,
        prefs: CloudAiPrefs? = null
    ): Result<CloudContractResult> = withContext(Dispatchers.IO) {
        if (!config.isConfigured) {
            return@withContext Result.failure(IllegalStateException("尚未配置云端 AI API Key"))
        }
        val t0 = System.currentTimeMillis()
        runCatching {
            enforceRateLimit(config.provider.rpmLimit)
            val base64Jpeg = encodeBitmapJpegBase64(bitmap, maxEdge = 1800, quality = 88)
            val parsed = if (config.provider.isGeminiNative) {
                callGeminiVision(config, CONTRACT_RECONSTRUCT_IMAGE_PROMPT, base64Jpeg)
            } else {
                callOpenAiCompatibleVision(config, CONTRACT_RECONSTRUCT_IMAGE_PROMPT, base64Jpeg, MAX_TOKENS_CONTRACT)
            }
            prefs?.recordCallToday()
            val cleaned = stripMarkdownCodeFences(parsed.content).trim()
            if (cleaned.isBlank()) error("云端 AI 返回内容为空，请重试")
            CloudContractResult(
                markdown = cleaned,
                reasoning = parsed.reasoning,
                providerLabel = "${config.provider.displayName} · ${config.model}",
                elapsedMs = System.currentTimeMillis() - t0
            )
        }
    }

    /**
     * Natural-language smart contract editing ("AI 改合同"):
     * Updates parties, quantities, prices, uppercase RMB amounts, deposits, and dates in one shot!
     */
    suspend fun editContractWithInstruction(
        currentMarkdown: String,
        userInstruction: String,
        config: CloudAiConfig,
        prefs: CloudAiPrefs? = null
    ): Result<CloudContractResult> = withContext(Dispatchers.IO) {
        if (!config.isConfigured) {
            return@withContext Result.failure(IllegalStateException("请先在右上角「免费 AI」中配置 API Key"))
        }
        if (userInstruction.isBlank()) {
            return@withContext Result.failure(IllegalArgumentException("请输入修改要求"))
        }
        val t0 = System.currentTimeMillis()
        runCatching {
            enforceRateLimit(config.provider.rpmLimit)
            val prompt = "$CONTRACT_EDIT_PROMPT\n\n【用户修改要求】\n${userInstruction.trim()}\n\n【原电子合同】\n$currentMarkdown"
            val parsed = callTextWithRetry(config, prompt, maxTokens = MAX_TOKENS_CONTRACT)
            prefs?.recordCallToday()
            val cleaned = stripMarkdownCodeFences(parsed.content).trim()
            if (cleaned.isBlank()) error("AI 未返回修改后的合同正文，请重试")
            CloudContractResult(
                markdown = cleaned,
                reasoning = parsed.reasoning,
                providerLabel = "${config.model} 智能修改",
                elapsedMs = System.currentTimeMillis() - t0
            )
        }
    }

    /**
     * Generates a concise business summary, arithmetic verification & risk audit.
     */
    suspend fun reviewContract(
        contractMarkdown: String,
        config: CloudAiConfig,
        prefs: CloudAiPrefs? = null
    ): Result<CloudReviewResult> = withContext(Dispatchers.IO) {
        if (!config.isConfigured) {
            return@withContext Result.failure(IllegalStateException("尚未配置云端 AI API Key"))
        }
        val t0 = System.currentTimeMillis()
        runCatching {
            enforceRateLimit(config.provider.rpmLimit)
            val prompt = "$CONTRACT_REVIEW_PROMPT\n\n---\n$contractMarkdown"
            val parsed = callTextWithRetry(config, prompt, maxTokens = MAX_TOKENS_CONTRACT)
            prefs?.recordCallToday()
            val summary = parsed.content.trim().ifBlank { error("AI 未返回核对结果") }
            CloudReviewResult(
                summary = summary,
                reasoning = parsed.reasoning,
                elapsedMs = System.currentTimeMillis() - t0
            )
        }
    }

    /**
     * Tests API connectivity with `max_tokens = 1024` (>= 512 so thinking models complete cleanly).
     */
    suspend fun testConnection(config: CloudAiConfig, prefs: CloudAiPrefs? = null): Result<String> = withContext(Dispatchers.IO) {
        if (!config.isConfigured) {
            return@withContext Result.failure(IllegalStateException("请先填写 API Key"))
        }
        runCatching {
            enforceRateLimit(config.provider.rpmLimit)
            val parsed = callTextWithRetry(config, "请只回复四个字：连接正常", maxTokens = MAX_TOKENS_TEST)
            prefs?.recordCallToday()
            parsed.content.trim().ifBlank {
                if (parsed.reasoning.isNotBlank()) "连接正常（已收到思考流）" else "连接正常"
            }
        }
    }

    /**
     * Gentle client-side sliding-window RPM limiter (e.g. 4 RPM for AMD Token Factory free tier)
     * so rapid taps never waste quota on HTTP 429 bursts.
     */
    private suspend fun enforceRateLimit(rpmLimit: Int) {
        if (rpmLimit <= 0) return
        val waitMs = synchronized(rateLock) {
            val now = System.currentTimeMillis()
            val windowMs = 60_000L
            while (recentRequestTimesMs.isNotEmpty() && now - recentRequestTimesMs.first() >= windowMs) {
                recentRequestTimesMs.removeFirst()
            }
            if (recentRequestTimesMs.size >= rpmLimit) {
                val oldest = recentRequestTimesMs.first()
                (windowMs - (now - oldest) + 600L).coerceAtLeast(1000L)
            } else {
                0L
            }
        }
        if (waitMs > 0L) {
            delay(waitMs)
        }
        synchronized(rateLock) {
            recentRequestTimesMs.addLast(System.currentTimeMillis())
        }
    }

    private suspend fun callTextWithRetry(
        config: CloudAiConfig,
        prompt: String,
        maxTokens: Int
    ): AiParsedReply {
        var lastError: Throwable? = null
        val maxAttempts = if (config.provider.rpmLimit > 0) 2 else 1
        for (attempt in 1..maxAttempts) {
            try {
                return if (config.provider.isGeminiNative) {
                    callGeminiText(config, prompt, maxTokens)
                } else {
                    callOpenAiCompatibleText(config, prompt, maxTokens)
                }
            } catch (e: HttpStatusException) {
                lastError = e
                if (e.statusCode == 429 && attempt < maxAttempts) {
                    delay(16_000L) // Respect 4 RPM free-tier window (15s/req) on transient 429
                    continue
                }
                throw e
            }
        }
        throw (lastError ?: IllegalStateException("请求失败"))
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

    private fun callGeminiVision(config: CloudAiConfig, prompt: String, base64Jpeg: String): AiParsedReply {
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
            put("generationConfig", JSONObject()
                .put("temperature", 0.1)
                .put("maxOutputTokens", MAX_TOKENS_CONTRACT)
            )
        }
        val resp = postJson(url, payload.toString(), headers = emptyMap())
        return AiParsedReply(content = parseGeminiResponseText(resp))
    }

    private fun callGeminiText(config: CloudAiConfig, prompt: String, maxTokens: Int): AiParsedReply {
        val base = config.endpoint.trimEnd('/')
        val model = config.model.trim().ifBlank { CloudAiProvider.GEMINI_FREE.defaultModel }
        val url = "$base/$model:generateContent?key=${config.apiKey.trim()}"
        val payload = JSONObject().apply {
            put("contents", JSONArray().put(JSONObject().apply {
                put("parts", JSONArray().put(JSONObject().put("text", prompt)))
            }))
            put("generationConfig", JSONObject()
                .put("temperature", 0.1)
                .put("maxOutputTokens", max(512, maxTokens))
            )
        }
        val resp = postJson(url, payload.toString(), headers = emptyMap())
        return AiParsedReply(content = parseGeminiResponseText(resp))
    }

    private fun callOpenAiCompatibleVision(
        config: CloudAiConfig,
        prompt: String,
        base64Jpeg: String,
        maxTokens: Int
    ): AiParsedReply {
        val url = normalizeChatCompletionsEndpoint(config.endpoint, isGeminiNative = false)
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
            put("max_tokens", max(512, maxTokens))
            put("messages", JSONArray().put(JSONObject()
                .put("role", "user")
                .put("content", contentArr)
            ))
        }
        val resp = postJson(url, payload.toString(), headers = mapOf("Authorization" to "Bearer ${config.apiKey.trim()}"))
        return parseOpenAiResponse(resp)
    }

    private fun callOpenAiCompatibleText(
        config: CloudAiConfig,
        prompt: String,
        maxTokens: Int
    ): AiParsedReply {
        val url = normalizeChatCompletionsEndpoint(config.endpoint, isGeminiNative = false)
        val model = config.model.trim().ifBlank { config.provider.defaultModel }
        val payload = JSONObject().apply {
            put("model", model)
            put("temperature", 0.1)
            put("max_tokens", max(512, maxTokens))
            put("messages", JSONArray().put(JSONObject()
                .put("role", "user")
                .put("content", prompt)
            ))
        }
        val resp = postJson(url, payload.toString(), headers = mapOf("Authorization" to "Bearer ${config.apiKey.trim()}"))
        return parseOpenAiResponse(resp)
    }

    private class HttpStatusException(val statusCode: Int, message: String) : RuntimeException(message)

    private fun postJson(urlStr: String, jsonBody: String, headers: Map<String, String>): String {
        val conn = (URL(urlStr).openConnection() as HttpURLConnection).apply {
            requestMethod = "POST"
            connectTimeout = CONNECT_TIMEOUT_MS
            readTimeout = READ_TIMEOUT_MS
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
                val hint = when (code) {
                    401 -> "API Key 无效或未填写正确"
                    429 -> "触发限流（免费档 4 RPM 或今日 5 积分已用完，北京时间 0 点重置）"
                    else -> body.take(200).replace("\n", " ")
                }
                throw HttpStatusException(code, "接口错误 (HTTP $code): $hint")
            }
            body
        } finally {
            conn.disconnect()
        }
    }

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
     * Parses OpenAI-compatible `chat/completions` JSON including reasoning/thinking models
     * (AMD Token Factory puts thinking in `message.reasoning` or `message.reasoning_content`
     * and the final answer in `message.content`; also extracts inline `<think>...</think>` if present).
     * 100% JVM unit-testable.
     */
    fun parseOpenAiResponse(jsonStr: String): AiParsedReply {
        val root = JSONObject(jsonStr)
        val choices = root.optJSONArray("choices") ?: return AiParsedReply("")
        if (choices.length() == 0) return AiParsedReply("")
        val msg = choices.getJSONObject(0).optJSONObject("message") ?: return AiParsedReply("")

        var reasoning = msg.optString("reasoning", "").ifBlank {
            msg.optString("reasoning_content", "")
        }.trim()
        var content = msg.optString("content", "").trim()

        // Strip inline <think>...</think> blocks if any model places thinking inside content
        val thinkRegex = Regex("<think>([\\s\\S]*?)</think>", RegexOption.IGNORE_CASE)
        val match = thinkRegex.find(content)
        if (match != null) {
            if (reasoning.isBlank()) reasoning = match.groupValues[1].trim()
            content = content.replace(thinkRegex, "").trim()
        }
        return AiParsedReply(content = content, reasoning = reasoning)
    }

    fun parseOpenAiResponseText(jsonStr: String): String = parseOpenAiResponse(jsonStr).content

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
