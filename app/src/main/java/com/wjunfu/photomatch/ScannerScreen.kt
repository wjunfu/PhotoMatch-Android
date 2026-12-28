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
import androidx.compose.material.icons.filled.AutoFixHigh
import androidx.compose.material.icons.filled.Badge
import androidx.compose.material.icons.filled.CameraAlt
import androidx.compose.material.icons.filled.Close
import androidx.compose.material.icons.filled.Crop
import androidx.compose.material.icons.filled.Draw
import androidx.compose.material.icons.filled.PhotoLibrary
import androidx.compose.material.icons.filled.PictureAsPdf
import androidx.compose.material.icons.filled.SaveAlt
import androidx.compose.material.icons.filled.TextFields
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

/**
 * Full offline Document Scanner & OCR tab ("扫描王") matching the app's
 * Obsidian x Ivory minimalist design language.
 */
@Composable
fun ScannerTabContent(
    engine: ImageEmbeddingEngine,
    ocrEngine: OfflineOcrEngine,
    onToast: (String) -> Unit
) {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()

    val pages = remember { mutableStateListOf<ScannedPage>() }
    var activeIndex by remember { mutableIntStateOf(0) }
    var isProcessing by remember { mutableStateOf(false) }
    var processingLabel by remember { mutableStateOf("") }

    var pendingCameraUri by remember { mutableStateOf<Uri?>(null) }
    var nextActionMode by remember { mutableStateOf("SCAN") } // SCAN | OCR | ERASE_INK

    var showQuadDialog by remember { mutableStateOf(false) }
    var showSignatureDialog by remember { mutableStateOf(false) }
    var showWatermarkDialog by remember { mutableStateOf(false) }
    var showIdCardDialog by remember { mutableStateOf(false) }
    var showPdfToolboxDialog by remember { mutableStateOf(false) }

    var ocrDialogResult by remember { mutableStateOf<OcrResult?>(null) }

    suspend fun renderPageToCache(
        pageId: Long,
        sourceUri: Uri,
        quad: DocQuad,
        filter: ScanFilter,
        watermark: String,
        signaturePath: String?
    ): String? = withContext(Dispatchers.IO) {
        val raw = engine.decodePreparedBitmap(sourceUri, maxEdge = 2048) ?: return@withContext null
        try {
            val warped = ScannerEngine.perspectiveWarp(raw, quad, maxEdge = 2000)
            try {
                var processed = ScannerEngine.applyScanFilter(warped, filter)
                if (watermark.isNotBlank()) {
                    val wm = PdfToolbox.stampWatermark(processed, watermark)
                    processed.recycle()
                    processed = wm
                }
                if (signaturePath != null && File(signaturePath).exists()) {
                    val sig = BitmapFactory.decodeFile(signaturePath)
                    if (sig != null) {
                        val signed = ScannerEngine.burnSignature(processed, sig)
                        sig.recycle()
                        processed.recycle()
                        processed = signed
                    }
                }
                val dir = File(context.cacheDir, "scans").apply { mkdirs() }
                val outFile = File(dir, "page_${pageId}_${System.currentTimeMillis()}.jpg")
                FileOutputStream(outFile).use { fos ->
                    processed.compress(Bitmap.CompressFormat.JPEG, 92, fos)
                }
                processed.recycle()
                outFile.absolutePath
            } finally {
                warped.recycle()
            }
        } catch (_: Throwable) {
            null
        } finally {
            raw.recycle()
        }
    }

    fun runOcrOnBitmapFile(path: String) {
        isProcessing = true
        processingLabel = "PP-OCRv5 离线识别文字中…"
        scope.launch {
            try {
                val res = withContext(Dispatchers.IO) {
                    val bmp = BitmapFactory.decodeFile(path) ?: return@withContext null
                    try {
                        ocrEngine.recognize(bmp)
                    } finally {
                        bmp.recycle()
                    }
                }
                if (res != null) {
                    ocrDialogResult = res
                } else {
                    onToast("无法读取图片")
                }
            } catch (e: Throwable) {
                onToast("识别出错：${e.message ?: "请重试"}")
            } finally {
                isProcessing = false
                processingLabel = ""
            }
        }
    }

    fun ingestImage(uri: Uri, mode: String) {
        isProcessing = true
        processingLabel = when (mode) {
            "OCR" -> "正在拉平并离线提取文字…"
            "ERASE_INK" -> "正在拉平并擦除红蓝手写…"
            else -> "正在自动切边与透视矫正…"
        }
        scope.launch {
            try {
                val filter = if (mode == "ERASE_INK") ScanFilter.ERASE_COLOR_INK else ScanFilter.MAGIC_DESHADOW
                val quad = withContext(Dispatchers.IO) {
                    val bmp = engine.decodePreparedBitmap(uri, maxEdge = 1080)
                    if (bmp != null) {
                        try {
                            ScannerEngine.detectDocumentQuad(bmp)
                        } finally {
                            bmp.recycle()
                        }
                    } else {
                        DocQuad()
                    }
                }
                val id = System.currentTimeMillis()
                val rendered = renderPageToCache(id, uri, quad, filter, "", null)
                if (rendered != null) {
                    val page = ScannedPage(
                        id = id,
                        sourceUri = uri,
                        quad = quad,
                        filter = filter,
                        renderedPath = rendered
                    )
                    pages.add(page)
                    activeIndex = pages.lastIndex
                    if (mode == "OCR") {
                        runOcrOnBitmapFile(rendered)
                        return@launch
                    }
                } else {
                    onToast("无法读取该图片")
                }
            } finally {
                if (mode != "OCR") {
                    isProcessing = false
                    processingLabel = ""
                }
            }
        }
    }

    fun updateActivePage(
        newQuad: DocQuad? = null,
        newFilter: ScanFilter? = null,
        newWatermark: String? = null,
        newSignaturePath: String? = null
    ) {
        val idx = activeIndex.coerceIn(0, pages.lastIndex)
        val cur = pages.getOrNull(idx) ?: return
        val q = newQuad ?: cur.quad
        val f = newFilter ?: cur.filter
        val wm = newWatermark ?: cur.watermark
        val sig = newSignaturePath ?: cur.signaturePath

        isProcessing = true
        processingLabel = "正在重新渲染高清扫描件…"
        scope.launch {
            val rendered = renderPageToCache(cur.id, cur.sourceUri, q, f, wm, sig)
            if (rendered != null) {
                File(cur.renderedPath).delete()
                pages[idx] = cur.copy(
                    quad = q,
                    filter = f,
                    watermark = wm,
                    signaturePath = sig,
                    renderedPath = rendered,
                    renderVersion = cur.renderVersion + 1
                )
            }
            isProcessing = false
            processingLabel = ""
        }
    }

    val pickImageLauncher = rememberLauncherForActivityResult(
        ActivityResultContracts.PickVisualMedia()
    ) { uri ->
        if (uri != null) ingestImage(uri, nextActionMode)
    }

    val takeDocPictureLauncher = rememberLauncherForActivityResult(
        ActivityResultContracts.TakePicture()
    ) { ok ->
        val uri = pendingCameraUri
        if (ok && uri != null) ingestImage(uri, nextActionMode)
    }

    fun launchDocCamera(mode: String) {
        nextActionMode = mode
        val dir = File(context.cacheDir, "captures").apply { mkdirs() }
        val file = File(dir, "doc_${System.currentTimeMillis()}.jpg")
        val uri = FileProvider.getUriForFile(context, "${context.packageName}.fileprovider", file)
        pendingCameraUri = uri
        takeDocPictureLauncher.launch(uri)
    }

    val cameraPermLauncher = rememberLauncherForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { granted ->
        if (granted) launchDocCamera(nextActionMode) else onToast("需要相机权限才能拍文档")
    }

    fun startCameraWithPerm(mode: String) {
        nextActionMode = mode
        if (ContextCompat.checkSelfPermission(context, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
            launchDocCamera(mode)
        } else {
            cameraPermLauncher.launch(Manifest.permission.CAMERA)
        }
    }

    Column(modifier = Modifier.fillMaxSize()) {
        // Minimalist Editorial Header
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .padding(top = 14.dp, bottom = 14.dp),
            verticalAlignment = Alignment.CenterVertically
        ) {
            Column(modifier = Modifier.weight(1f)) {
                Text(
                    text = "全能扫描王",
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
                            .background(MinimalPalette.ReadyDot)
                    )
                    Spacer(Modifier.width(6.dp))
                    Text(
                        text = "离线 OCR · PDF 工具箱 · 无广告水印",
                        color = MinimalPalette.Muted,
                        fontSize = 12.sp,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis
                    )
                }
            }
            if (pages.isNotEmpty()) {
                Surface(
                    modifier = Modifier
                        .clip(RoundedCornerShape(10.dp))
                        .clickable {
                            pages.forEach { File(it.renderedPath).delete() }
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
                        fontSize = 12.sp,
                        maxLines = 1,
                        softWrap = false,
                        modifier = Modifier.padding(horizontal = 12.dp, vertical = 7.dp)
                    )
                }
            }
        }

        if (isProcessing) {
            Surface(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(bottom = 10.dp),
                shape = RoundedCornerShape(14.dp),
                color = MinimalPalette.Surface,
                border = BorderStroke(0.8.dp, MinimalPalette.Hairline)
            ) {
                Row(
                    modifier = Modifier.padding(horizontal = 14.dp, vertical = 11.dp),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    CircularProgressIndicator(modifier = Modifier.size(16.dp), strokeWidth = 2.dp, color = MinimalPalette.Ivory)
                    Spacer(Modifier.width(10.dp))
                    Text(processingLabel, color = MinimalPalette.Platinum, fontSize = 12.sp, maxLines = 1, overflow = TextOverflow.Ellipsis)
                }
            }
        }

        if (pages.isEmpty()) {
            // === SCANNER HOME: Editorial Hero Card + 2x2 Quark-Style Offline Toolbox ===
            Column(
                modifier = Modifier
                    .fillMaxSize()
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
                        DocumentScanMark(modifier = Modifier.size(58.dp))
                        Spacer(Modifier.height(14.dp))
                        Text(
                            text = "高清扫描 · 一键拉平",
                            color = MinimalPalette.Ivory,
                            fontSize = 19.sp,
                            fontWeight = FontWeight.SemiBold,
                            letterSpacing = (-0.2).sp,
                            maxLines = 1
                        )
                        Spacer(Modifier.height(6.dp))
                        Text(
                            text = "自动切边去阴影 · 多页连拍生成高清 PDF",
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
                                onClick = { startCameraWithPerm("SCAN") }
                            ) {
                                Icon(Icons.Default.CameraAlt, contentDescription = null, modifier = Modifier.size(17.dp))
                                Spacer(Modifier.width(6.dp))
                                Text("拍文档", fontSize = 14.sp, fontWeight = FontWeight.SemiBold, maxLines = 1, softWrap = false)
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
                                    pickImageLauncher.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly))
                                }
                            ) {
                                Icon(Icons.Default.PhotoLibrary, contentDescription = null, modifier = Modifier.size(17.dp))
                                Spacer(Modifier.width(6.dp))
                                Text("导入图片", fontSize = 14.sp, fontWeight = FontWeight.Medium, maxLines = 1, softWrap = false)
                            }
                        }
                    }
                }

                Spacer(Modifier.height(16.dp))
                Text(
                    text = "全能工具",
                    color = MinimalPalette.Platinum,
                    fontSize = 14.sp,
                    fontWeight = FontWeight.Medium,
                    modifier = Modifier.padding(bottom = 10.dp)
                )

                Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                    ScannerToolTile(
                        modifier = Modifier.weight(1f),
                        icon = Icons.Default.TextFields,
                        title = "提取文字 OCR",
                        subtitle = "离线中文 · 转 Word",
                        onClick = {
                            nextActionMode = "OCR"
                            pickImageLauncher.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly))
                        }
                    )
                    ScannerToolTile(
                        modifier = Modifier.weight(1f),
                        icon = Icons.Default.Badge,
                        title = "证件 1:1 拼图",
                        subtitle = "正反 A4 · 防盗水印",
                        onClick = { showIdCardDialog = true }
                    )
                }
                Spacer(Modifier.height(10.dp))
                Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                    ScannerToolTile(
                        modifier = Modifier.weight(1f),
                        icon = Icons.Default.AutoFixHigh,
                        title = "去红蓝手写",
                        subtitle = "试卷/笔记还原空白",
                        onClick = {
                            nextActionMode = "ERASE_INK"
                            pickImageLauncher.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly))
                        }
                    )
                    ScannerToolTile(
                        modifier = Modifier.weight(1f),
                        icon = Icons.Default.PictureAsPdf,
                        title = "PDF 工具箱",
                        subtitle = "转图 · 合并 · 拆分",
                        onClick = { showPdfToolboxDialog = true }
                    )
                }
            }
        } else {
            // === ACTIVE MULTI-PAGE DOCUMENT WORKSPACE ===
            val safeIdx = activeIndex.coerceIn(0, pages.lastIndex)
            val currentPage = pages[safeIdx]

            Column(
                modifier = Modifier
                    .fillMaxSize()
                    .padding(bottom = 82.dp)
            ) {
                // Main scanned page preview
                Box(
                    modifier = Modifier
                        .fillMaxWidth()
                        .weight(1f)
                        .clip(RoundedCornerShape(20.dp))
                        .background(Color(0xFF0E0E11))
                        .border(0.8.dp, MinimalPalette.Hairline, RoundedCornerShape(20.dp)),
                    contentAlignment = Alignment.Center
                ) {
                    AsyncImage(
                        model = ImageRequest.Builder(context)
                            .data(File(currentPage.renderedPath))
                            .memoryCacheKey("${currentPage.id}_${currentPage.renderVersion}")
                            .build(),
                        contentDescription = "扫描页预览",
                        contentScale = ContentScale.Fit,
                        modifier = Modifier.fillMaxSize().padding(8.dp)
                    )
                    // Subtle page badge at top-left
                    Surface(
                        color = Color(0xCC09090B),
                        shape = RoundedCornerShape(100.dp),
                        border = BorderStroke(0.6.dp, MinimalPalette.Hairline),
                        modifier = Modifier.align(Alignment.TopStart).padding(10.dp)
                    ) {
                        Text(
                            text = "第 ${safeIdx + 1} / ${pages.size} 页",
                            color = MinimalPalette.Ivory,
                            fontSize = 11.sp,
                            modifier = Modifier.padding(horizontal = 10.dp, vertical = 4.dp)
                        )
                    }
                    // Delete page icon at top-right
                    IconButton(
                        onClick = {
                            File(currentPage.renderedPath).delete()
                            pages.removeAt(safeIdx)
                            activeIndex = max(0, min(safeIdx, pages.lastIndex))
                        },
                        modifier = Modifier
                            .align(Alignment.TopEnd)
                            .padding(6.dp)
                            .size(30.dp)
                            .clip(CircleShape)
                            .background(Color(0xBB09090B))
                    ) {
                        Icon(Icons.Default.Close, contentDescription = "删除此页", tint = MinimalPalette.Ivory, modifier = Modifier.size(16.dp))
                    }
                }

                Spacer(Modifier.height(10.dp))

                // 5 Pro Filter Chips
                LazyRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    itemsIndexed(ScanFilter.entries) { _, filter ->
                        MinimalChipPill(
                            label = filter.label,
                            selected = currentPage.filter == filter,
                            onClick = {
                                if (!isProcessing && currentPage.filter != filter) {
                                    updateActivePage(newFilter = filter)
                                }
                            }
                        )
                    }
                }

                Spacer(Modifier.height(10.dp))

                // Compact Edit Action Row: Quad / OCR / Signature / Watermark
                Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    SmallToolPill(Modifier.weight(1f), Icons.Default.Crop, "调四角") { showQuadDialog = true }
                    SmallToolPill(Modifier.weight(1f), Icons.Default.TextFields, "提文字") { runOcrOnBitmapFile(currentPage.renderedPath) }
                    SmallToolPill(Modifier.weight(1f), Icons.Default.Draw, "签名") { showSignatureDialog = true }
                    SmallToolPill(Modifier.weight(1f), Icons.Default.VerifiedUser, "水印") { showWatermarkDialog = true }
                }

                Spacer(Modifier.height(10.dp))

                // Multi-page thumbnail strip + Add Page buttons
                LazyRow(
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    itemsIndexed(pages, key = { _, p -> p.id }) { idx, page ->
                        val isSel = idx == safeIdx
                        Box(
                            modifier = Modifier
                                .size(width = 48.dp, height = 62.dp)
                                .clip(RoundedCornerShape(10.dp))
                                .border(
                                    width = if (isSel) 1.8.dp else 0.6.dp,
                                    color = if (isSel) MinimalPalette.Ivory else MinimalPalette.Hairline,
                                    shape = RoundedCornerShape(10.dp)
                                )
                                .clickable { activeIndex = idx }
                        ) {
                            AsyncImage(
                                model = File(page.renderedPath),
                                contentDescription = "第${idx + 1}页",
                                contentScale = ContentScale.Crop,
                                modifier = Modifier.fillMaxSize()
                            )
                        }
                    }
                    item {
                        Box(
                            modifier = Modifier
                                .size(width = 48.dp, height = 62.dp)
                                .clip(RoundedCornerShape(10.dp))
                                .background(MinimalPalette.SurfaceAlt)
                                .border(0.8.dp, MinimalPalette.Hairline, RoundedCornerShape(10.dp))
                                .clickable { startCameraWithPerm("SCAN") },
                            contentAlignment = Alignment.Center
                        ) {
                            Column(horizontalAlignment = Alignment.CenterHorizontally) {
                                Icon(Icons.Default.CameraAlt, contentDescription = "续拍", tint = MinimalPalette.Ivory, modifier = Modifier.size(16.dp))
                                Text("续拍", color = MinimalPalette.Muted, fontSize = 10.sp)
                            }
                        }
                    }
                    item {
                        Box(
                            modifier = Modifier
                                .size(width = 48.dp, height = 62.dp)
                                .clip(RoundedCornerShape(10.dp))
                                .background(MinimalPalette.SurfaceAlt)
                                .border(0.8.dp, MinimalPalette.Hairline, RoundedCornerShape(10.dp))
                                .clickable {
                                    nextActionMode = "SCAN"
                                    pickImageLauncher.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly))
                                },
                            contentAlignment = Alignment.Center
                        ) {
                            Column(horizontalAlignment = Alignment.CenterHorizontally) {
                                Icon(Icons.Default.Add, contentDescription = "加图", tint = MinimalPalette.Ivory, modifier = Modifier.size(16.dp))
                                Text("加图", color = MinimalPalette.Muted, fontSize = 10.sp)
                            }
                        }
                    }
                }

                Spacer(Modifier.height(10.dp))

                // Export Bar: Save Gallery | Export Multi-Page PDF
                Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                    OutlinedButton(
                        modifier = Modifier.weight(1f).height(48.dp),
                        shape = RoundedCornerShape(14.dp),
                        contentPadding = PaddingValues(horizontal = 10.dp, vertical = 0.dp),
                        enabled = !isProcessing,
                        border = BorderStroke(0.8.dp, MinimalPalette.Hairline),
                        colors = ButtonDefaults.outlinedButtonColors(contentColor = MinimalPalette.Ivory),
                        onClick = {
                            scope.launch {
                                val savedCount = withContext(Dispatchers.IO) {
                                    var c = 0
                                    val ts = System.currentTimeMillis()
                                    pages.forEachIndexed { i, p ->
                                        val bmp = BitmapFactory.decodeFile(p.renderedPath) ?: return@forEachIndexed
                                        try {
                                            if (PdfToolbox.saveBitmapToGallery(context, bmp, "Scan_${ts}_${i + 1}") != null) c++
                                        } finally {
                                            bmp.recycle()
                                        }
                                    }
                                    c
                                }
                                onToast(if (savedCount > 0) "已保存 $savedCount 页高清图到相册" else "保存失败")
                            }
                        }
                    ) {
                        Icon(Icons.Default.SaveAlt, contentDescription = null, modifier = Modifier.size(16.dp))
                        Spacer(Modifier.width(5.dp))
                        Text("存相册", fontSize = 14.sp, maxLines = 1, softWrap = false)
                    }
                    Button(
                        modifier = Modifier.weight(1.4f).height(48.dp),
                        shape = RoundedCornerShape(14.dp),
                        contentPadding = PaddingValues(horizontal = 10.dp, vertical = 0.dp),
                        enabled = !isProcessing,
                        colors = ButtonDefaults.buttonColors(containerColor = MinimalPalette.Ivory, contentColor = MinimalPalette.Ink),
                        onClick = {
                            isProcessing = true
                            processingLabel = "正在生成 ${pages.size} 页高清 PDF…"
                            scope.launch {
                                val pdf = withContext(Dispatchers.IO) {
                                    val bmps = pages.mapNotNull { BitmapFactory.decodeFile(it.renderedPath) }
                                    try {
                                        val out = File(File(context.cacheDir, "exports"), "Scan_${System.currentTimeMillis()}.pdf")
                                        PdfToolbox.imagesToPdf(bmps, out)
                                    } finally {
                                        bmps.forEach { it.recycle() }
                                    }
                                }
                                isProcessing = false
                                processingLabel = ""
                                PdfToolbox.shareFile(context, pdf, "application/pdf", "分享高清扫描 PDF")
                            }
                        }
                    ) {
                        Icon(Icons.Default.PictureAsPdf, contentDescription = null, modifier = Modifier.size(16.dp))
                        Spacer(Modifier.width(5.dp))
                        Text("导出 PDF 发微信", fontSize = 14.sp, fontWeight = FontWeight.SemiBold, maxLines = 1, softWrap = false)
                    }
                }
            }
        }
    }

    // === MODALS ===
    val activePage = pages.getOrNull(activeIndex.coerceIn(0, max(0, pages.lastIndex)))
    if (showQuadDialog && activePage != null) {
        QuadAdjustDialog(
            sourceUri = activePage.sourceUri,
            initialQuad = activePage.quad,
            engine = engine,
            onDismiss = { showQuadDialog = false },
            onConfirm = { newQuad ->
                showQuadDialog = false
                updateActivePage(newQuad = newQuad)
            }
        )
    }

    if (showSignatureDialog && activePage != null) {
        SignaturePadDialog(
            onDismiss = { showSignatureDialog = false },
            onConfirmSignature = { sigBmp ->
                showSignatureDialog = false
                scope.launch {
                    val sigPath = withContext(Dispatchers.IO) {
                        val dir = File(context.cacheDir, "scans").apply { mkdirs() }
                        val f = File(dir, "sig_${System.currentTimeMillis()}.png")
                        FileOutputStream(f).use { sigBmp.compress(Bitmap.CompressFormat.PNG, 100, it) }
                        sigBmp.recycle()
                        f.absolutePath
                    }
                    updateActivePage(newSignaturePath = sigPath)
                }
            }
        )
    }

    if (showWatermarkDialog && activePage != null) {
        WatermarkInputDialog(
            initialText = activePage.watermark,
            onDismiss = { showWatermarkDialog = false },
            onConfirm = { wm ->
                showWatermarkDialog = false
                updateActivePage(newWatermark = wm)
            }
        )
    }

    ocrDialogResult?.let { res ->
        OcrResultDialog(
            initialText = res.fullText,
            lineCount = res.lines.size,
            elapsedMs = res.elapsedMs,
            onDismiss = { ocrDialogResult = null },
            onToast = onToast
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
    modifier: Modifier,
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
            Box(
                modifier = Modifier
                    .size(36.dp)
                    .clip(RoundedCornerShape(10.dp))
                    .background(MinimalPalette.SurfaceAlt)
                    .border(0.6.dp, MinimalPalette.Hairline, RoundedCornerShape(10.dp)),
                contentAlignment = Alignment.Center
            ) {
                Icon(icon, contentDescription = null, tint = MinimalPalette.Ivory, modifier = Modifier.size(18.dp))
            }
            Spacer(Modifier.height(12.dp))
            Text(title, color = MinimalPalette.Ivory, fontSize = 14.sp, fontWeight = FontWeight.SemiBold, maxLines = 1, overflow = TextOverflow.Ellipsis)
            Spacer(Modifier.height(3.dp))
            Text(subtitle, color = MinimalPalette.Muted, fontSize = 11.5.sp, maxLines = 1, overflow = TextOverflow.Ellipsis)
        }
    }
}

@Composable
private fun SmallToolPill(
    modifier: Modifier,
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
        border = BorderStroke(0.8.dp, MinimalPalette.Hairline)
    ) {
        Row(
            modifier = Modifier.padding(horizontal = 6.dp, vertical = 9.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.Center
        ) {
            Icon(icon, contentDescription = null, tint = MinimalPalette.Platinum, modifier = Modifier.size(14.dp))
            Spacer(Modifier.width(4.dp))
            Text(label, color = MinimalPalette.Ivory, fontSize = 12.sp, maxLines = 1, softWrap = false, overflow = TextOverflow.Ellipsis)
        }
    }
}

@Composable
private fun DocumentScanMark(modifier: Modifier = Modifier) {
    Canvas(modifier = modifier) {
        val w = size.width
        val h = size.height
        val sw = w * 0.042f
        val silver = Color(0xFFE4E4E7)
        // Minimalist document sheet outline + laser scan line
        drawRoundRect(
            color = silver,
            topLeft = Offset(w * 0.22f, h * 0.14f),
            size = Size(w * 0.56f, h * 0.72f),
            cornerRadius = CornerRadius(w * 0.08f, w * 0.08f),
            style = Stroke(width = sw)
        )
        drawLine(Color(0x66FFFFFF), Offset(w * 0.34f, h * 0.34f), Offset(w * 0.66f, h * 0.34f), sw * 0.85f, StrokeCap.Round)
        drawLine(Color(0x66FFFFFF), Offset(w * 0.34f, h * 0.48f), Offset(w * 0.58f, h * 0.48f), sw * 0.85f, StrokeCap.Round)
        // Crisp luminous scan laser bar
        drawLine(MinimalPalette.Ivory, Offset(w * 0.12f, h * 0.64f), Offset(w * 0.88f, h * 0.64f), sw * 1.15f, StrokeCap.Round)
    }
}
