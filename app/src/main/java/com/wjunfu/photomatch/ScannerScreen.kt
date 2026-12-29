package com.wjunfu.photomatch

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.net.Uri
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.itemsIndexed
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Add
import androidx.compose.material.icons.filled.AutoAwesome
import androidx.compose.material.icons.filled.Badge
import androidx.compose.material.icons.filled.CameraAlt
import androidx.compose.material.icons.filled.Close
import androidx.compose.material.icons.filled.Crop
import androidx.compose.material.icons.filled.Description
import androidx.compose.material.icons.filled.Draw
import androidx.compose.material.icons.filled.History
import androidx.compose.material.icons.filled.PhotoLibrary
import androidx.compose.material.icons.filled.PictureAsPdf
import androidx.compose.material.icons.filled.SaveAlt
import androidx.compose.material.icons.filled.VerifiedUser
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.core.content.ContextCompat
import androidx.core.content.FileProvider
import coil.compose.AsyncImage
import coil.request.ImageRequest
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.io.FileOutputStream
import kotlin.math.max
import kotlin.math.min

private data class ScannedPage(
    val id: Long,
    val sourceUri: Uri,
    val quad: DocQuad,
    val filter: ScanFilter,
    val watermark: String = "",
    val signaturePath: String? = null,
    val renderedPath: String,
    val renderVersion: Int = 1
)

private data class ElectronicContractDraft(
    val markdown: String,
    val engineLabel: String,
    val elapsedMs: Long,
    val historyId: Long? = null
)

/**
 * Contract-focused Document Scanner & Electronic Contract Studio ("扫描王")
 * matching the app's Obsidian x Ivory minimalist design language:
 * - Pro HD_CONTRACT electronic reproduction (pure white paper, laser-black 9pt text, vivid red seal, color photos)
 * - 1-tap "转电子合同": Supports AMD Token Factory Free Reasoning AI (DeepSeek-V4.1-Flash / GLM-5.3-Flash / Qwen4-35B-A3B)
 *   via compact offline spatial OCR -> reasoning LLM pipeline, Vision AI presets, multi-page contracts, AI contract edit,
 *   Excel CSV table export, and local contract history.
 */
@Composable
fun ScannerTabContent(
    engine: ImageEmbeddingEngine,
    ocrEngine: OfflineOcrEngine,
    onToast: (String) -> Unit
) {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    val aiPrefs = remember { CloudAiPrefs(context) }

    var aiConfig by remember { mutableStateOf(aiPrefs.load()) }
    var historyRecords by remember { mutableStateOf(ScanHistoryStore.loadAll(context)) }
    val pages = remember { mutableStateListOf<ScannedPage>() }
    var activeIndex by remember { mutableIntStateOf(0) }
    var isProcessing by remember { mutableStateOf(false) }
    var processingLabel by remember { mutableStateOf("") }

    var pendingCameraUri by remember { mutableStateOf<Uri?>(null) }
    var nextActionMode by remember { mutableStateOf("SCAN") } // SCAN | CONTRACT_CONVERT

    // Dialog states
    var showQuadDialog by remember { mutableStateOf(false) }
    var showSignatureDialog by remember { mutableStateOf(false) }
    var showWatermarkDialog by remember { mutableStateOf(false) }
    var showIdCardDialog by remember { mutableStateOf(false) }
    var showPdfToolboxDialog by remember { mutableStateOf(false) }
    var showAiConfigDialog by remember { mutableStateOf(false) }
    var showHistoryDialog by remember { mutableStateOf(false) }
    var electronicDraft by remember { mutableStateOf<ElectronicContractDraft?>(null) }

    fun renderBitmapToDisk(
        raw: Bitmap,
        quad: DocQuad,
        filter: ScanFilter,
        watermark: String,
        signaturePath: String?,
        outFile: File
    ): Boolean {
        var warped: Bitmap? = null
        var filtered: Bitmap? = null
        var signed: Bitmap? = null
        var finalBmp: Bitmap? = null
        return try {
            warped = ScannerEngine.perspectiveWarp(raw, quad, maxEdge = 2200)
            filtered = ScannerEngine.applyScanFilter(warped, filter)
            var current = filtered
            if (!signaturePath.isNullOrBlank() && File(signaturePath).exists()) {
                val sigBmp = BitmapFactory.decodeFile(signaturePath)
                if (sigBmp != null) {
                    signed = ScannerEngine.burnSignature(current, sigBmp)
                    sigBmp.recycle()
                    current = signed
                }
            }
            if (watermark.isNotBlank()) {
                finalBmp = PdfToolbox.stampWatermark(current, watermark)
                current = finalBmp
            }
            outFile.parentFile?.mkdirs()
            FileOutputStream(outFile).use { fos ->
                current.compress(Bitmap.CompressFormat.JPEG, 94, fos)
            }
            true
        } catch (_: Throwable) {
            false
        } finally {
            warped?.recycle()
            filtered?.recycle()
            signed?.recycle()
            finalBmp?.recycle()
        }
    }

    fun renderPageToDisk(
        sourceUri: Uri,
        quad: DocQuad,
        filter: ScanFilter,
        watermark: String,
        signaturePath: String?,
        outFile: File
    ): Boolean {
        val raw = engine.decodePreparedBitmap(sourceUri, maxEdge = 2200) ?: return false
        return try {
            renderBitmapToDisk(raw, quad, filter, watermark, signaturePath, outFile)
        } finally {
            raw.recycle()
        }
    }

    fun convertActivePageToElectronicContract(preferCloudAi: Boolean = true) {
        if (pages.isEmpty() || isProcessing) return
        val snapshot = pages.toList()
        isProcessing = true
        val useCloud = preferCloudAi && aiConfig.isConfigured
        val singlePageVision = useCloud && snapshot.size == 1 && aiConfig.provider.supportsVision

        processingLabel = when {
            singlePageVision -> "${aiConfig.model} 正在识别合同与表格…"
            useCloud -> "第 1 步：离线去红章提取 ${snapshot.size} 页坐标文本…"
            else -> "去红章 + 高清分块识别 ${snapshot.size} 页合同…"
        }

        scope.launch {
            val tStart = System.currentTimeMillis()
            try {
                // Fast path for single-page Multimodal Vision APIs (Zhipu / Gemini / Qwen-VL)
                if (singlePageVision) {
                    val bmp = withContext(Dispatchers.IO) { BitmapFactory.decodeFile(snapshot.first().renderedPath) }
                    if (bmp != null) {
                        val cloudRes = try {
                            CloudVisionAi.reconstructContractFromImage(bmp, aiConfig, aiPrefs)
                        } finally {
                            bmp.recycle()
                        }
                        if (cloudRes.isSuccess) {
                            val r = cloudRes.getOrThrow()
                            val saved = withContext(Dispatchers.IO) {
                                ScanHistoryStore.saveRecord(context, r.markdown, r.providerLabel)
                            }
                            historyRecords = withContext(Dispatchers.IO) { ScanHistoryStore.loadAll(context) }
                            electronicDraft = ElectronicContractDraft(
                                markdown = r.markdown,
                                engineLabel = r.providerLabel,
                                elapsedMs = r.elapsedMs,
                                historyId = saved.id
                            )
                            return@launch
                        } else {
                            // Gracefully fall back to Offline Spatial OCR -> Reasoning LLM!
                            processingLabel = "视觉接口暂未就绪，自动改用离线坐标 + AI 精排…"
                        }
                    }
                }

                // Multi-page or AMD Token Factory Hybrid Pipeline:
                // Step 1: Run red-seal-free 2-tile HD offline OCR on all pages (0 tokens spent!)
                val spatialBuilder = StringBuilder()
                val offlineMdBuilder = StringBuilder()
                snapshot.forEachIndexed { idx, p ->
                    processingLabel = "正在提取第 ${idx + 1} / ${snapshot.size} 页文字与坐标…"
                    val bmp = withContext(Dispatchers.IO) { BitmapFactory.decodeFile(p.renderedPath) }
                    if (bmp != null) {
                        val res = try {
                            ocrEngine.recognize(bmp)
                        } finally {
                            bmp.recycle()
                        }
                        if (res.spatialText.isNotBlank()) {
                            if (snapshot.size > 1) spatialBuilder.append("--- 第 ${idx + 1} 页 ---\n")
                            spatialBuilder.append(res.spatialText).append("\n\n")
                        }
                        if (res.markdown.isNotBlank()) {
                            if (offlineMdBuilder.isNotEmpty()) offlineMdBuilder.append("\n\n---\n\n")
                            offlineMdBuilder.append(res.markdown)
                        }
                    }
                }

                val combinedSpatial = spatialBuilder.toString().trim()
                val combinedOfflineMd = offlineMdBuilder.toString().trim()
                if (combinedSpatial.isBlank() && combinedOfflineMd.isBlank()) {
                    onToast("未识别到文字，建议正对合同重拍后再试")
                    return@launch
                }

                // Step 2: Send ultra-compact spatial OCR draft to AMD Token Factory / Reasoning LLM!
                if (useCloud) {
                    processingLabel = "${aiConfig.model} 正在深度思考精排表格与核对金额（免费档可能需 15~60s）…"
                    val aiRes = CloudVisionAi.reconstructContractFromSpatialOcr(combinedSpatial, aiConfig, aiPrefs)
                    if (aiRes.isSuccess) {
                        val r = aiRes.getOrThrow()
                        val saved = withContext(Dispatchers.IO) {
                            ScanHistoryStore.saveRecord(context, r.markdown, r.providerLabel)
                        }
                        historyRecords = withContext(Dispatchers.IO) { ScanHistoryStore.loadAll(context) }
                        electronicDraft = ElectronicContractDraft(
                            markdown = r.markdown,
                            engineLabel = r.providerLabel,
                            elapsedMs = System.currentTimeMillis() - tStart,
                            historyId = saved.id
                        )
                        return@launch
                    } else {
                        onToast("云端 AI 暂不可用，已保底输出本地识别稿：${aiRes.exceptionOrNull()?.message.orEmpty().take(42)}")
                    }
                }

                val label = if (snapshot.size > 1) "离线增强 · ${snapshot.size}页合并" else "离线增强 · 去红章高清分块"
                val saved = withContext(Dispatchers.IO) {
                    ScanHistoryStore.saveRecord(context, combinedOfflineMd, label)
                }
                historyRecords = withContext(Dispatchers.IO) { ScanHistoryStore.loadAll(context) }
                electronicDraft = ElectronicContractDraft(
                    markdown = combinedOfflineMd,
                    engineLabel = label,
                    elapsedMs = System.currentTimeMillis() - tStart,
                    historyId = saved.id
                )
            } catch (e: Throwable) {
                onToast("识别失败：${e.message ?: "请重试"}")
            } finally {
                isProcessing = false
            }
        }
    }

    fun ingestDocumentUris(uris: List<Uri>, autoConvertContract: Boolean = false) {
        if (uris.isEmpty() || isProcessing) return
        isProcessing = true
        processingLabel = if (uris.size == 1) "自动识别四角并透视拉平…" else "批量自动拉平 ${uris.size} 页高清电子件…"
        scope.launch {
            var addedCount = 0
            try {
                val scanDir = File(context.cacheDir, "scans").apply { mkdirs() }
                for (uri in uris) {
                    val pageId = System.currentTimeMillis() + addedCount
                    val outFile = File(scanDir, "page_$pageId.jpg")
                    // Single unified high-res decode: auto-detect corners + warp + trim + HD_CONTRACT in one shot!
                    val detectedQuad: DocQuad? = withContext(Dispatchers.IO) {
                        val raw = engine.decodePreparedBitmap(uri, maxEdge = 2200) ?: return@withContext null
                        try {
                            val q = ScannerEngine.detectDocumentQuad(raw)
                            val ok = renderBitmapToDisk(raw, q, ScanFilter.HD_CONTRACT, "", null, outFile)
                            if (ok) q else null
                        } finally {
                            raw.recycle()
                        }
                    }
                    if (detectedQuad != null) {
                        pages.add(
                            ScannedPage(
                                id = pageId,
                                sourceUri = uri,
                                quad = detectedQuad,
                                filter = ScanFilter.HD_CONTRACT,
                                renderedPath = outFile.absolutePath
                            )
                        )
                        addedCount++
                    }
                }
                if (addedCount > 0) {
                    activeIndex = pages.lastIndex
                    if (!autoConvertContract) {
                        onToast("已自动切边拉平 · 高清电子件")
                    }
                } else {
                    onToast("无法读取图片，请重试")
                }
            } finally {
                isProcessing = false
            }
            if (addedCount > 0 && autoConvertContract) {
                convertActivePageToElectronicContract(preferCloudAi = true)
            }
        }
    }

    fun updateActivePage(transform: (ScannedPage) -> ScannedPage, label: String) {
        val idx = activeIndex
        val page = pages.getOrNull(idx) ?: return
        if (isProcessing) return
        val updated = transform(page)
        isProcessing = true
        processingLabel = label
        scope.launch {
            try {
                val outFile = File(updated.renderedPath)
                val ok = withContext(Dispatchers.IO) {
                    renderPageToDisk(
                        sourceUri = updated.sourceUri,
                        quad = updated.quad,
                        filter = updated.filter,
                        watermark = updated.watermark,
                        signaturePath = updated.signaturePath,
                        outFile = outFile
                    )
                }
                if (ok && idx < pages.size) {
                    pages[idx] = updated.copy(renderVersion = updated.renderVersion + 1)
                } else {
                    onToast("渲染失败，请重试")
                }
            } finally {
                isProcessing = false
            }
        }
    }

    val takeDocPhotoLauncher = rememberLauncherForActivityResult(
        ActivityResultContracts.TakePicture()
    ) { ok ->
        val uri = pendingCameraUri
        if (ok && uri != null) {
            ingestDocumentUris(listOf(uri), autoConvertContract = (nextActionMode == "CONTRACT_CONVERT"))
        }
        nextActionMode = "SCAN"
    }

    val pickDocImagesLauncher = rememberLauncherForActivityResult(
        ActivityResultContracts.PickMultipleVisualMedia(12)
    ) { uris ->
        if (uris.isNotEmpty()) {
            ingestDocumentUris(uris, autoConvertContract = (nextActionMode == "CONTRACT_CONVERT"))
        }
        nextActionMode = "SCAN"
    }

    fun launchDocCamera(mode: String = "SCAN") {
        nextActionMode = mode
        val dir = File(context.cacheDir, "captures").apply { mkdirs() }
        val file = File(dir, "doc_${System.currentTimeMillis()}.jpg")
        val uri = FileProvider.getUriForFile(context, "${context.packageName}.fileprovider", file)
        pendingCameraUri = uri
        takeDocPhotoLauncher.launch(uri)
    }

    val cameraPermLauncher = rememberLauncherForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { granted ->
        if (granted) launchDocCamera(nextActionMode) else onToast("需要相机权限才能拍合同")
    }

    fun requestCamera(mode: String = "SCAN") {
        nextActionMode = mode
        if (ContextCompat.checkSelfPermission(context, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
            launchDocCamera(mode)
        } else {
            cameraPermLauncher.launch(Manifest.permission.CAMERA)
        }
    }

    Column(modifier = Modifier.fillMaxSize()) {
        // Minimalist Header with Free Cloud AI status pill
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .padding(top = 14.dp, bottom = 12.dp),
            verticalAlignment = Alignment.CenterVertically
        ) {
            Column(modifier = Modifier.weight(1f)) {
                Text(
                    text = "合同扫描王",
                    color = MinimalPalette.Ivory,
                    fontSize = 22.sp,
                    fontWeight = FontWeight.SemiBold,
                    letterSpacing = (-0.4).sp,
                    maxLines = 1
                )
                Spacer(Modifier.height(3.dp))
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Box(
                        modifier = Modifier
                            .size(6.dp)
                            .clip(CircleShape)
                            .background(if (isProcessing) MinimalPalette.UpdateDot else MinimalPalette.ReadyDot)
                    )
                    Spacer(Modifier.width(6.dp))
                    Text(
                        text = if (aiConfig.isConfigured) {
                            "纯白保红章 · ${aiConfig.model}"
                        } else {
                            "纯白黑字保红章 · 内容转电子图/PDF"
                        },
                        color = MinimalPalette.Muted,
                        fontSize = 11.5.sp,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis
                    )
                }
            }

            // History Pill
            Surface(
                modifier = Modifier
                    .clip(RoundedCornerShape(10.dp))
                    .clickable {
                        historyRecords = ScanHistoryStore.loadAll(context)
                        showHistoryDialog = true
                    },
                shape = RoundedCornerShape(10.dp),
                color = MinimalPalette.Surface,
                border = BorderStroke(0.8.dp, MinimalPalette.Hairline)
            ) {
                Row(
                    modifier = Modifier.padding(horizontal = 8.dp, vertical = 7.dp),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Icon(
                        imageVector = Icons.Default.History,
                        contentDescription = null,
                        tint = MinimalPalette.Platinum,
                        modifier = Modifier.size(13.dp)
                    )
                    Spacer(Modifier.width(3.dp))
                    Text(
                        text = if (historyRecords.isEmpty()) "历史" else "历史 ${historyRecords.size}",
                        color = MinimalPalette.Ivory,
                        fontSize = 11.5.sp,
                        maxLines = 1,
                        softWrap = false
                    )
                }
            }

            Spacer(Modifier.width(6.dp))

            // Free Cloud AI Config Pill
            Surface(
                modifier = Modifier
                    .clip(RoundedCornerShape(10.dp))
                    .clickable { showAiConfigDialog = true },
                shape = RoundedCornerShape(10.dp),
                color = MinimalPalette.Surface,
                border = BorderStroke(
                    0.8.dp,
                    if (aiConfig.isConfigured) Color(0x6634D399) else MinimalPalette.Hairline
                )
            ) {
                Row(
                    modifier = Modifier.padding(horizontal = 9.dp, vertical = 7.dp),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Icon(
                        imageVector = Icons.Default.AutoAwesome,
                        contentDescription = null,
                        tint = if (aiConfig.isConfigured) MinimalPalette.ReadyDot else MinimalPalette.Platinum,
                        modifier = Modifier.size(13.dp)
                    )
                    Spacer(Modifier.width(4.dp))
                    Text(
                        text = if (aiConfig.isConfigured) "AI 已连" else "免费 AI",
                        color = MinimalPalette.Ivory,
                        fontSize = 11.5.sp,
                        fontWeight = FontWeight.Medium,
                        maxLines = 1,
                        softWrap = false
                    )
                }
            }

            if (pages.isNotEmpty()) {
                Spacer(Modifier.width(6.dp))
                Surface(
                    modifier = Modifier
                        .clip(RoundedCornerShape(10.dp))
                        .clickable {
                            pages.clear()
                            activeIndex = 0
                        },
                    shape = RoundedCornerShape(10.dp),
                    color = MinimalPalette.Surface,
                    border = BorderStroke(0.8.dp, MinimalPalette.Hairline)
                ) {
                    Text(
                        text = "清空",
                        color = MinimalPalette.Muted,
                        fontSize = 11.5.sp,
                        maxLines = 1,
                        softWrap = false,
                        modifier = Modifier.padding(horizontal = 10.dp, vertical = 7.dp)
                    )
                }
            }
        }

        if (pages.isEmpty()) {
            // === SCANNER HOME VIEW ===
            Column(
                modifier = Modifier
                    .weight(1f)
                    .verticalScroll(rememberScrollState())
                    .padding(bottom = 86.dp)
            ) {
                Box(
                    modifier = Modifier
                        .fillMaxWidth()
                        .clip(RoundedCornerShape(26.dp))
                        .background(
                            Brush.verticalGradient(
                                colors = listOf(Color(0xFF17171C), Color(0xFF101013))
                            )
                        )
                        .border(0.8.dp, MinimalPalette.Hairline, RoundedCornerShape(26.dp))
                        .padding(horizontal = 20.dp, vertical = 24.dp)
                ) {
                    Column(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalAlignment = Alignment.CenterHorizontally
                    ) {
                        ScannerMark(modifier = Modifier.size(56.dp))
                        Spacer(Modifier.height(14.dp))
                        Text(
                            text = "拍合同 · 秒出高清电子件",
                            color = MinimalPalette.Ivory,
                            fontSize = 19.sp,
                            fontWeight = FontWeight.SemiBold,
                            letterSpacing = (-0.2).sp,
                            maxLines = 1
                        )
                        Spacer(Modifier.height(5.dp))
                        Text(
                            text = "纯白黑字保红章 · 一键识别内容重排全新图/PDF",
                            color = MinimalPalette.Muted,
                            fontSize = 12.sp,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis
                        )
                        Spacer(Modifier.height(20.dp))
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.spacedBy(10.dp)
                        ) {
                            Button(
                                modifier = Modifier.weight(1f).height(50.dp),
                                shape = RoundedCornerShape(14.dp),
                                contentPadding = PaddingValues(horizontal = 10.dp, vertical = 0.dp),
                                colors = ButtonDefaults.buttonColors(
                                    containerColor = MinimalPalette.Ivory,
                                    contentColor = MinimalPalette.Ink
                                ),
                                onClick = { requestCamera("SCAN") }
                            ) {
                                Icon(Icons.Default.CameraAlt, contentDescription = null, modifier = Modifier.size(17.dp))
                                Spacer(Modifier.width(6.dp))
                                Text("拍合同/文件", fontSize = 14.sp, fontWeight = FontWeight.SemiBold, maxLines = 1, softWrap = false)
                            }
                            OutlinedButton(
                                modifier = Modifier.weight(1f).height(50.dp),
                                shape = RoundedCornerShape(14.dp),
                                contentPadding = PaddingValues(horizontal = 10.dp, vertical = 0.dp),
                                border = BorderStroke(0.8.dp, MinimalPalette.Hairline),
                                colors = ButtonDefaults.outlinedButtonColors(
                                    containerColor = MinimalPalette.SurfaceAlt,
                                    contentColor = MinimalPalette.Ivory
                                ),
                                onClick = {
                                    nextActionMode = "SCAN"
                                    pickDocImagesLauncher.launch(
                                        PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly)
                                    )
                                }
                            ) {
                                Icon(Icons.Default.PhotoLibrary, contentDescription = null, modifier = Modifier.size(17.dp))
                                Spacer(Modifier.width(6.dp))
                                Text("相册导入", fontSize = 14.sp, fontWeight = FontWeight.Medium, maxLines = 1, softWrap = false)
                            }
                        }
                    }
                }

                Spacer(Modifier.height(14.dp))

                // 2x2 Practical Daily Tools Grid
                Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                    ScannerToolTile(
                        modifier = Modifier.weight(1f),
                        icon = Icons.Default.Description,
                        title = "内容转电子合同",
                        subtitle = "识别改字 → 图/PDF",
                        onClick = {
                            nextActionMode = "CONTRACT_CONVERT"
                            pickDocImagesLauncher.launch(
                                PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly)
                            )
                        }
                    )
                    ScannerToolTile(
                        modifier = Modifier.weight(1f),
                        icon = Icons.Default.Badge,
                        title = "证件 1:1 拼图",
                        subtitle = "A4 防盗水印",
                        onClick = { showIdCardDialog = true }
                    )
                }
                Spacer(Modifier.height(10.dp))
                Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                    ScannerToolTile(
                        modifier = Modifier.weight(1f),
                        icon = Icons.Default.PictureAsPdf,
                        title = "PDF 工具箱",
                        subtitle = "转图 · 合并 · 拆分",
                        onClick = { showPdfToolboxDialog = true }
                    )
                    ScannerToolTile(
                        modifier = Modifier.weight(1f),
                        icon = Icons.Default.AutoAwesome,
                        title = if (aiConfig.isConfigured) "云端 AI 已启用" else "AMD 免费思考模型",
                        subtitle = if (aiConfig.isConfigured) aiConfig.model else "DeepSeek-V4.1 · GLM-5.3",
                        onClick = { showAiConfigDialog = true }
                    )
                }
            }
        } else {
            // === ACTIVE CONTRACT / DOCUMENT STUDIO VIEW ===
            val activePage = pages.getOrNull(activeIndex) ?: pages.first()

            // Main scanned contract preview canvas
            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .weight(1f)
                    .clip(RoundedCornerShape(20.dp))
                    .background(Color(0xFF121216))
                    .border(0.8.dp, MinimalPalette.Hairline, RoundedCornerShape(20.dp)),
                contentAlignment = Alignment.Center
            ) {
                AsyncImage(
                    model = ImageRequest.Builder(context)
                        .data(File(activePage.renderedPath))
                        .memoryCacheKey("${activePage.id}_${activePage.renderVersion}")
                        .diskCacheKey("${activePage.id}_${activePage.renderVersion}")
                        .crossfade(false)
                        .build(),
                    contentDescription = "高清电子件预览",
                    contentScale = ContentScale.Fit,
                    modifier = Modifier
                        .fillMaxSize()
                        .padding(8.dp)
                )

                // Page badge top-left
                Surface(
                    modifier = Modifier
                        .align(Alignment.TopStart)
                        .padding(10.dp),
                    shape = RoundedCornerShape(100.dp),
                    color = Color(0xCC09090B)
                ) {
                    Text(
                        text = "第 ${activeIndex + 1} / ${pages.size} 页 · ${activePage.filter.label}",
                        color = MinimalPalette.Ivory,
                        fontSize = 11.5.sp,
                        fontWeight = FontWeight.Medium,
                        modifier = Modifier.padding(horizontal = 10.dp, vertical = 4.dp)
                    )
                }

                // Delete current page button top-right
                Surface(
                    modifier = Modifier
                        .align(Alignment.TopEnd)
                        .padding(10.dp)
                        .clip(CircleShape)
                        .clickable {
                            if (activeIndex < pages.size) {
                                pages.removeAt(activeIndex)
                                activeIndex = max(0, min(activeIndex, pages.lastIndex))
                            }
                        },
                    shape = CircleShape,
                    color = Color(0xCC09090B)
                ) {
                    Icon(
                        imageVector = Icons.Default.Close,
                        contentDescription = "删除此页",
                        tint = MinimalPalette.Platinum,
                        modifier = Modifier.padding(6.dp).size(16.dp)
                    )
                }

                // Processing overlay
                if (isProcessing) {
                    Box(
                        modifier = Modifier
                            .fillMaxSize()
                            .background(Color(0xAA09090B)),
                        contentAlignment = Alignment.Center
                    ) {
                        Column(horizontalAlignment = Alignment.CenterHorizontally) {
                            CircularProgressIndicator(color = MinimalPalette.Ivory, strokeWidth = 2.dp)
                            Spacer(Modifier.height(10.dp))
                            Text(processingLabel, color = MinimalPalette.Ivory, fontSize = 13.sp)
                        }
                    }
                }
            }

            Spacer(Modifier.height(10.dp))

            // Primary Contract Conversion CTA + Secondary Quick Actions
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(7.dp),
                verticalAlignment = Alignment.CenterVertically
            ) {
                // Highlighted Primary CTA: Recognize Content -> Re-typeset Brand-New Electronic Image / Vector PDF / Word
                Surface(
                    modifier = Modifier
                        .weight(1.45f)
                        .clip(RoundedCornerShape(12.dp))
                        .clickable(enabled = !isProcessing) {
                            convertActivePageToElectronicContract(preferCloudAi = true)
                        },
                    shape = RoundedCornerShape(12.dp),
                    color = MinimalPalette.Ivory
                ) {
                    Row(
                        modifier = Modifier.padding(horizontal = 10.dp, vertical = 10.dp),
                        horizontalArrangement = Arrangement.Center,
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Icon(Icons.Default.AutoAwesome, contentDescription = null, tint = MinimalPalette.Ink, modifier = Modifier.size(15.dp))
                        Spacer(Modifier.width(5.dp))
                        Text(
                            text = if (aiConfig.isConfigured) "AI 转电子合同" else "识别转电子合同",
                            color = MinimalPalette.Ink,
                            fontSize = 12.5.sp,
                            fontWeight = FontWeight.SemiBold,
                            maxLines = 1,
                            softWrap = false
                        )
                    }
                }

                ScannerMiniAction(
                    modifier = Modifier.weight(0.75f),
                    icon = Icons.Default.Crop,
                    label = "切边",
                    onClick = { showQuadDialog = true }
                )
                ScannerMiniAction(
                    modifier = Modifier.weight(0.75f),
                    icon = Icons.Default.Draw,
                    label = "签名",
                    onClick = { showSignatureDialog = true }
                )
                ScannerMiniAction(
                    modifier = Modifier.weight(0.75f),
                    icon = Icons.Default.VerifiedUser,
                    label = "水印",
                    onClick = { showWatermarkDialog = true }
                )
            }

            Spacer(Modifier.height(8.dp))

            // Clean 4-mode document enhancement bar (default: 高清电子件)
            LazyRow(
                horizontalArrangement = Arrangement.spacedBy(7.dp),
                modifier = Modifier.fillMaxWidth()
            ) {
                itemsIndexed(ScanFilter.entries) { _, filter ->
                    val selected = activePage.filter == filter
                    Surface(
                        modifier = Modifier
                            .clip(RoundedCornerShape(100.dp))
                            .clickable(enabled = !isProcessing) {
                                if (!selected) {
                                    updateActivePage(
                                        transform = { it.copy(filter = filter) },
                                        label = "正在应用「${filter.label}」…"
                                    )
                                }
                            },
                        shape = RoundedCornerShape(100.dp),
                        color = if (selected) MinimalPalette.SurfaceAlt else MinimalPalette.Bg,
                        border = BorderStroke(
                            if (selected) 1.dp else 0.7.dp,
                            if (selected) MinimalPalette.Ivory else MinimalPalette.Hairline
                        )
                    ) {
                        Text(
                            text = filter.label,
                            color = if (selected) MinimalPalette.Ivory else MinimalPalette.Muted,
                            fontSize = 12.sp,
                            fontWeight = if (selected) FontWeight.SemiBold else FontWeight.Normal,
                            maxLines = 1,
                            softWrap = false,
                            modifier = Modifier.padding(horizontal = 12.dp, vertical = 6.dp)
                        )
                    }
                }
            }

            Spacer(Modifier.height(8.dp))

            // Multi-page thumbnail filmstrip + Continue Shooting / Import More
            LazyRow(
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                verticalAlignment = Alignment.CenterVertically,
                modifier = Modifier.fillMaxWidth()
            ) {
                itemsIndexed(pages, key = { _, p -> p.id }) { idx, p ->
                    val isCur = idx == activeIndex
                    Box(
                        modifier = Modifier
                            .width(46.dp)
                            .height(60.dp)
                            .clip(RoundedCornerShape(9.dp))
                            .border(
                                width = if (isCur) 1.6.dp else 0.6.dp,
                                color = if (isCur) MinimalPalette.Ivory else MinimalPalette.Hairline,
                                shape = RoundedCornerShape(9.dp)
                            )
                            .clickable { activeIndex = idx }
                    ) {
                        AsyncImage(
                            model = ImageRequest.Builder(context)
                                .data(File(p.renderedPath))
                                .memoryCacheKey("thumb_${p.id}_${p.renderVersion}")
                                .build(),
                            contentDescription = "第${idx + 1}页",
                            contentScale = ContentScale.Crop,
                            modifier = Modifier.fillMaxSize()
                        )
                    }
                }
                item {
                    Surface(
                        modifier = Modifier
                            .width(50.dp)
                            .height(60.dp)
                            .clip(RoundedCornerShape(9.dp))
                            .clickable(enabled = !isProcessing) { requestCamera("SCAN") },
                        shape = RoundedCornerShape(9.dp),
                        color = MinimalPalette.SurfaceAlt,
                        border = BorderStroke(0.8.dp, MinimalPalette.Hairline)
                    ) {
                        Column(
                            modifier = Modifier.fillMaxSize(),
                            verticalArrangement = Arrangement.Center,
                            horizontalAlignment = Alignment.CenterHorizontally
                        ) {
                            Icon(Icons.Default.CameraAlt, contentDescription = null, tint = MinimalPalette.Ivory, modifier = Modifier.size(16.dp))
                            Spacer(Modifier.height(2.dp))
                            Text("续拍", color = MinimalPalette.Muted, fontSize = 10.sp, maxLines = 1)
                        }
                    }
                }
                item {
                    Surface(
                        modifier = Modifier
                            .width(50.dp)
                            .height(60.dp)
                            .clip(RoundedCornerShape(9.dp))
                            .clickable(enabled = !isProcessing) {
                                nextActionMode = "SCAN"
                                pickDocImagesLauncher.launch(
                                    PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly)
                                )
                            },
                        shape = RoundedCornerShape(9.dp),
                        color = MinimalPalette.SurfaceAlt,
                        border = BorderStroke(0.8.dp, MinimalPalette.Hairline)
                    ) {
                        Column(
                            modifier = Modifier.fillMaxSize(),
                            verticalArrangement = Arrangement.Center,
                            horizontalAlignment = Alignment.CenterHorizontally
                        ) {
                            Icon(Icons.Default.Add, contentDescription = null, tint = MinimalPalette.Ivory, modifier = Modifier.size(16.dp))
                            Spacer(Modifier.height(2.dp))
                            Text("加图", color = MinimalPalette.Muted, fontSize = 10.sp, maxLines = 1)
                        }
                    }
                }
            }

            Spacer(Modifier.height(10.dp))

            // Primary Export Bar for Original HD Electronic Scan (leaves 76dp clearance for bottom tab dock)
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(bottom = 78.dp),
                horizontalArrangement = Arrangement.spacedBy(10.dp)
            ) {
                OutlinedButton(
                    modifier = Modifier.weight(1f).height(48.dp),
                    enabled = !isProcessing,
                    shape = RoundedCornerShape(13.dp),
                    contentPadding = PaddingValues(horizontal = 8.dp, vertical = 0.dp),
                    border = BorderStroke(0.8.dp, MinimalPalette.Hairline),
                    colors = ButtonDefaults.outlinedButtonColors(
                        containerColor = MinimalPalette.SurfaceAlt,
                        contentColor = MinimalPalette.Ivory
                    ),
                    onClick = {
                        isProcessing = true
                        processingLabel = "正在保存原版高清图…"
                        scope.launch {
                            val saved = withContext(Dispatchers.IO) {
                                var cnt = 0
                                val ts = System.currentTimeMillis()
                                pages.forEachIndexed { idx, p ->
                                    val bmp = BitmapFactory.decodeFile(p.renderedPath)
                                    if (bmp != null) {
                                        try {
                                            if (PdfToolbox.saveBitmapToGallery(context, bmp, "HDContract_${ts}_p${idx + 1}") != null) {
                                                cnt++
                                            }
                                        } finally {
                                            bmp.recycle()
                                        }
                                    }
                                }
                                cnt
                            }
                            isProcessing = false
                            onToast("已保存 $saved 页原版高清电子件到相册")
                        }
                    }
                ) {
                    Icon(Icons.Default.SaveAlt, contentDescription = null, modifier = Modifier.size(16.dp))
                    Spacer(Modifier.width(5.dp))
                    Text("存高清图", fontSize = 13.5.sp, fontWeight = FontWeight.Medium, maxLines = 1, softWrap = false)
                }

                Button(
                    modifier = Modifier.weight(1.35f).height(48.dp),
                    enabled = !isProcessing,
                    shape = RoundedCornerShape(13.dp),
                    contentPadding = PaddingValues(horizontal = 10.dp, vertical = 0.dp),
                    colors = ButtonDefaults.buttonColors(
                        containerColor = MinimalPalette.Ivory,
                        contentColor = MinimalPalette.Ink
                    ),
                    onClick = {
                        isProcessing = true
                        processingLabel = "正在生成高清电子 PDF…"
                        scope.launch {
                            val pdfFile = withContext(Dispatchers.IO) {
                                val bmps = pages.mapNotNull { BitmapFactory.decodeFile(it.renderedPath) }
                                try {
                                    if (bmps.isEmpty()) return@withContext null
                                    val dir = File(context.cacheDir, "exports").apply { mkdirs() }
                                    val out = File(dir, "HDContract_${System.currentTimeMillis()}.pdf")
                                    PdfToolbox.imagesToPdf(bmps, out)
                                } finally {
                                    bmps.forEach { it.recycle() }
                                }
                            }
                            isProcessing = false
                            if (pdfFile != null) {
                                PdfToolbox.shareFile(context, pdfFile, "application/pdf", "导出高清 PDF 发微信")
                            } else {
                                onToast("PDF 生成失败")
                            }
                        }
                    }
                ) {
                    Icon(Icons.Default.PictureAsPdf, contentDescription = null, modifier = Modifier.size(16.dp))
                    Spacer(Modifier.width(5.dp))
                    Text("原版 PDF 发微信", fontSize = 13.5.sp, fontWeight = FontWeight.SemiBold, maxLines = 1, softWrap = false)
                }
            }
        }
    }

    // === DIALOGS ===
    if (showQuadDialog && pages.isNotEmpty()) {
        val cur = pages.getOrNull(activeIndex)
        if (cur != null) {
            QuadAdjustDialog(
                sourceUri = cur.sourceUri,
                initialQuad = cur.quad,
                engine = engine,
                onDismiss = { showQuadDialog = false },
                onConfirm = { newQuad ->
                    showQuadDialog = false
                    updateActivePage(
                        transform = { it.copy(quad = newQuad) },
                        label = "正在重新透视拉平…"
                    )
                }
            )
        }
    }

    electronicDraft?.let { draft ->
        ElectronicContractDialog(
            initialMarkdown = draft.markdown,
            sourceEngineLabel = draft.engineLabel,
            elapsedMs = draft.elapsedMs,
            aiConfig = aiConfig,
            aiPrefs = aiPrefs,
            onSaveToHistory = { updatedMd ->
                scope.launch {
                    withContext(Dispatchers.IO) {
                        ScanHistoryStore.saveRecord(context, updatedMd, draft.engineLabel, existingId = draft.historyId)
                    }
                    historyRecords = withContext(Dispatchers.IO) { ScanHistoryStore.loadAll(context) }
                }
            },
            onRequestCloudAiReparse = if (pages.isNotEmpty()) {
                {
                    electronicDraft = null
                    convertActivePageToElectronicContract(preferCloudAi = true)
                }
            } else {
                null
            },
            onOpenAiSettings = { showAiConfigDialog = true },
            onDismiss = { electronicDraft = null },
            onToast = onToast
        )
    }

    if (showAiConfigDialog) {
        CloudAiConfigDialog(
            initialConfig = aiConfig,
            aiPrefs = aiPrefs,
            onDismiss = { showAiConfigDialog = false },
            onSave = { cfg ->
                aiPrefs.save(cfg)
                aiConfig = aiPrefs.load()
                showAiConfigDialog = false
                onToast(if (cfg.isConfigured) "已启用云端 AI：${cfg.model}" else "已切换为本地离线模式")
            },
            onToast = onToast
        )
    }

    if (showHistoryDialog) {
        ContractHistoryDialog(
            records = historyRecords,
            onOpenRecord = { rec ->
                showHistoryDialog = false
                electronicDraft = ElectronicContractDraft(
                    markdown = rec.markdown,
                    engineLabel = rec.engineLabel,
                    elapsedMs = 0L,
                    historyId = rec.id
                )
            },
            onDeleteRecord = { id ->
                scope.launch {
                    historyRecords = withContext(Dispatchers.IO) { ScanHistoryStore.deleteRecord(context, id) }
                    onToast("已删除该条历史记录")
                }
            },
            onDismiss = { showHistoryDialog = false }
        )
    }

    if (showSignatureDialog && pages.isNotEmpty()) {
        SignaturePadDialog(
            onDismiss = { showSignatureDialog = false },
            onConfirmSignature = { sigBmp ->
                showSignatureDialog = false
                scope.launch {
                    val sigPath = withContext(Dispatchers.IO) {
                        val dir = File(context.cacheDir, "scans").apply { mkdirs() }
                        val file = File(dir, "sig_${System.currentTimeMillis()}.png")
                        FileOutputStream(file).use { fos ->
                            sigBmp.compress(Bitmap.CompressFormat.PNG, 100, fos)
                        }
                        sigBmp.recycle()
                        file.absolutePath
                    }
                    updateActivePage(
                        transform = { it.copy(signaturePath = sigPath) },
                        label = "正在落款盖章…"
                    )
                }
            }
        )
    }

    if (showWatermarkDialog && pages.isNotEmpty()) {
        val cur = pages.getOrNull(activeIndex)
        WatermarkInputDialog(
            initialText = cur?.watermark.orEmpty(),
            onDismiss = { showWatermarkDialog = false },
            onConfirm = { wm ->
                showWatermarkDialog = false
                updateActivePage(
                    transform = { it.copy(watermark = wm) },
                    label = if (wm.isBlank()) "正在移除水印…" else "正在生成防盗水印…"
                )
            }
        )
    }

    if (showIdCardDialog) {
        IdCardComposerDialog(
            engine = engine,
            onDismiss = { showIdCardDialog = false },
            onToast = onToast
        )
    }

    if (showPdfToolboxDialog) {
        PdfToolboxDialog(
            onDismiss = { showPdfToolboxDialog = false },
            onToast = onToast
        )
    }
}

@Composable
private fun ScannerToolTile(
    modifier: Modifier = Modifier,
    icon: ImageVector,
    title: String,
    subtitle: String,
    onClick: () -> Unit
) {
    Surface(
        modifier = modifier
            .clip(RoundedCornerShape(18.dp))
            .clickable(onClick = onClick),
        shape = RoundedCornerShape(18.dp),
        color = MinimalPalette.Surface,
        border = BorderStroke(0.8.dp, MinimalPalette.Hairline)
    ) {
        Column(modifier = Modifier.padding(14.dp)) {
            Surface(
                shape = RoundedCornerShape(11.dp),
                color = MinimalPalette.SurfaceAlt,
                border = BorderStroke(0.6.dp, MinimalPalette.Hairline)
            ) {
                Icon(
                    imageVector = icon,
                    contentDescription = null,
                    tint = MinimalPalette.Ivory,
                    modifier = Modifier.padding(8.dp).size(18.dp)
                )
            }
            Spacer(Modifier.height(10.dp))
            Text(
                text = title,
                color = MinimalPalette.Ivory,
                fontSize = 14.sp,
                fontWeight = FontWeight.SemiBold,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis
            )
            Spacer(Modifier.height(2.dp))
            Text(
                text = subtitle,
                color = MinimalPalette.Muted,
                fontSize = 11.5.sp,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis
            )
        }
    }
}

@Composable
private fun ScannerMiniAction(
    modifier: Modifier = Modifier,
    icon: ImageVector,
    label: String,
    onClick: () -> Unit
) {
    Surface(
        modifier = modifier
            .clip(RoundedCornerShape(12.dp))
            .clickable(onClick = onClick),
        shape = RoundedCornerShape(12.dp),
        color = MinimalPalette.Surface,
        border = BorderStroke(0.7.dp, MinimalPalette.Hairline)
    ) {
        Row(
            modifier = Modifier.padding(horizontal = 6.dp, vertical = 10.dp),
            horizontalArrangement = Arrangement.Center,
            verticalAlignment = Alignment.CenterVertically
        ) {
            Icon(icon, contentDescription = null, tint = MinimalPalette.Ivory, modifier = Modifier.size(14.dp))
            Spacer(Modifier.width(3.dp))
            Text(
                text = label,
                color = MinimalPalette.Platinum,
                fontSize = 11.5.sp,
                fontWeight = FontWeight.Medium,
                maxLines = 1,
                softWrap = false
            )
        }
    }
}

/**
 * Minimalist geometric document scan mark echoing the app's precision viewfinder aesthetic.
 */
@Composable
private fun ScannerMark(modifier: Modifier = Modifier) {
    Canvas(modifier = modifier) {
        val w = size.width
        val h = size.height
        val pad = w * 0.14f
        val stroke = w * 0.048f
        val ivory = Color(0xFFF4F4F5)
        val subtle = Color(0x66F4F4F5)

        drawRoundRect(
            color = subtle,
            topLeft = Offset(pad, pad * 0.85f),
            size = Size(w - pad * 2, h - pad * 1.7f),
            cornerRadius = CornerRadius(w * 0.12f, w * 0.12f),
            style = Stroke(width = stroke * 0.8f)
        )
        drawLine(
            color = ivory,
            start = Offset(pad * 0.55f, h * 0.52f),
            end = Offset(w - pad * 0.55f, h * 0.52f),
            strokeWidth = stroke,
            cap = StrokeCap.Round
        )
        drawLine(
            color = subtle,
            start = Offset(w * 0.30f, h * 0.33f),
            end = Offset(w * 0.70f, h * 0.33f),
            strokeWidth = stroke * 0.75f,
            cap = StrokeCap.Round
        )
        drawLine(
            color = subtle,
            start = Offset(w * 0.30f, h * 0.70f),
            end = Offset(w * 0.58f, h * 0.70f),
            strokeWidth = stroke * 0.75f,
            cap = StrokeCap.Round
        )
    }
}
