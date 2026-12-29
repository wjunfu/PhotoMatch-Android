package com.wjunfu.photomatch

import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.content.Intent
import android.graphics.Bitmap
import android.net.Uri
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.detectDragGestures
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.AutoAwesome
import androidx.compose.material.icons.filled.Close
import androidx.compose.material.icons.filled.ContentCopy
import androidx.compose.material.icons.filled.Delete
import androidx.compose.material.icons.filled.Description
import androidx.compose.material.icons.filled.Image
import androidx.compose.material.icons.filled.PictureAsPdf
import androidx.compose.material.icons.filled.SaveAlt
import androidx.compose.material.icons.filled.Share
import androidx.compose.material.icons.filled.TableChart
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.OutlinedTextFieldDefaults
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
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
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.StrokeJoin
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.layout.onSizeChanged
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.window.Dialog
import androidx.compose.ui.window.DialogProperties
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.io.FileOutputStream
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min

/**
 * Interactive 4-corner perspective adjustment dialog for skewed documents.
 */
@Composable
fun QuadAdjustDialog(
    sourceUri: Uri,
    initialQuad: DocQuad,
    engine: ImageEmbeddingEngine,
    onDismiss: () -> Unit,
    onConfirm: (DocQuad) -> Unit
) {
    var bitmap by remember(sourceUri) { mutableStateOf<Bitmap?>(null) }
    var tl by remember(sourceUri) { mutableStateOf(initialQuad.tl) }
    var tr by remember(sourceUri) { mutableStateOf(initialQuad.tr) }
    var br by remember(sourceUri) { mutableStateOf(initialQuad.br) }
    var bl by remember(sourceUri) { mutableStateOf(initialQuad.bl) }
    var canvasSize by remember { mutableStateOf(IntSize.Zero) }
    var activeCorner by remember { mutableIntStateOf(-1) }

    LaunchedEffect(sourceUri) {
        bitmap = withContext(Dispatchers.IO) { engine.decodePreparedBitmap(sourceUri, maxEdge = 1080) }
    }
    DisposableEffect(sourceUri) {
        onDispose {
            bitmap?.recycle()
            bitmap = null
        }
    }

    Dialog(
        onDismissRequest = onDismiss,
        properties = DialogProperties(usePlatformDefaultWidth = false)
    ) {
        Surface(
            modifier = Modifier
                .fillMaxWidth(0.94f)
                .clip(RoundedCornerShape(24.dp))
                .border(0.8.dp, MinimalPalette.Hairline, RoundedCornerShape(24.dp)),
            color = MinimalPalette.Surface
        ) {
            Column(modifier = Modifier.padding(18.dp)) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Column(modifier = Modifier.weight(1f)) {
                        Text("调整文档四角", color = MinimalPalette.Ivory, fontSize = 17.sp, fontWeight = FontWeight.SemiBold)
                        Spacer(Modifier.height(2.dp))
                        Text("拖动四个顶点贴合纸张边缘，自动透视拉平", color = MinimalPalette.Muted, fontSize = 12.sp)
                    }
                    IconButton(onClick = onDismiss) {
                        Icon(Icons.Default.Close, contentDescription = "关闭", tint = MinimalPalette.Muted)
                    }
                }

                Spacer(Modifier.height(14.dp))
                Box(
                    modifier = Modifier
                        .fillMaxWidth()
                        .heightIn(min = 240.dp, max = 420.dp)
                        .clip(RoundedCornerShape(16.dp))
                        .background(Color.Black),
                    contentAlignment = Alignment.Center
                ) {
                    val bmp = bitmap
                    if (bmp == null) {
                        CircularProgressIndicator(color = MinimalPalette.Ivory, strokeWidth = 2.dp)
                    } else {
                        val ratio = bmp.width.toFloat() / max(1, bmp.height).toFloat()
                        Box(
                            modifier = Modifier
                                .fillMaxWidth()
                                .aspectRatio(ratio)
                                .onSizeChanged { canvasSize = it }
                                .pointerInput(Unit) {
                                    detectDragGestures(
                                        onDragStart = { offset ->
                                            val w = max(1, canvasSize.width).toFloat()
                                            val h = max(1, canvasSize.height).toFloat()
                                            val nx = offset.x / w
                                            val ny = offset.y / h
                                            val pts = arrayOf(tl, tr, br, bl)
                                            var bestIdx = -1
                                            var bestDist = 0.16f
                                            pts.forEachIndexed { idx, p ->
                                                val d = hypot((nx - p.x).toDouble(), (ny - p.y).toDouble()).toFloat()
                                                if (d < bestDist) {
                                                    bestDist = d
                                                    bestIdx = idx
                                                }
                                            }
                                            activeCorner = bestIdx
                                        },
                                        onDragEnd = { activeCorner = -1 },
                                        onDragCancel = { activeCorner = -1 }
                                    ) { change, drag ->
                                        change.consume()
                                        val w = max(1, canvasSize.width).toFloat()
                                        val h = max(1, canvasSize.height).toFloat()
                                        val dx = drag.x / w
                                        val dy = drag.y / h
                                        when (activeCorner) {
                                            0 -> tl = Point2F((tl.x + dx).coerceIn(0f, 0.95f), (tl.y + dy).coerceIn(0f, 0.95f))
                                            1 -> tr = Point2F((tr.x + dx).coerceIn(0.05f, 1f), (tr.y + dy).coerceIn(0f, 0.95f))
                                            2 -> br = Point2F((br.x + dx).coerceIn(0.05f, 1f), (br.y + dy).coerceIn(0.05f, 1f))
                                            3 -> bl = Point2F((bl.x + dx).coerceIn(0f, 0.95f), (bl.y + dy).coerceIn(0.05f, 1f))
                                        }
                                    }
                                }
                        ) {
                            Image(
                                bitmap = bmp.asImageBitmap(),
                                contentDescription = "四角调节",
                                contentScale = ContentScale.FillBounds,
                                modifier = Modifier.fillMaxSize()
                            )
                            Canvas(modifier = Modifier.fillMaxSize()) {
                                val p0 = Offset(tl.x * size.width, tl.y * size.height)
                                val p1 = Offset(tr.x * size.width, tr.y * size.height)
                                val p2 = Offset(br.x * size.width, br.y * size.height)
                                val p3 = Offset(bl.x * size.width, bl.y * size.height)

                                val path = Path().apply {
                                    moveTo(p0.x, p0.y)
                                    lineTo(p1.x, p1.y)
                                    lineTo(p2.x, p2.y)
                                    lineTo(p3.x, p3.y)
                                    close()
                                }
                                drawPath(path, color = Color(0x22FFFFFF))
                                drawPath(path, color = MinimalPalette.Ivory, style = Stroke(width = 2.dp.toPx()))

                                listOf(p0, p1, p2, p3).forEachIndexed { idx, pt ->
                                    val r = if (activeCorner == idx) 13.dp.toPx() else 10.dp.toPx()
                                    drawCircle(color = Color(0xCC09090B), radius = r + 2.dp.toPx(), center = pt)
                                    drawCircle(color = MinimalPalette.Ivory, radius = r, center = pt, style = Stroke(width = 2.5.dp.toPx()))
                                    drawCircle(color = MinimalPalette.Ivory, radius = 3.5.dp.toPx(), center = pt)
                                }
                            }
                        }
                    }
                }

                Spacer(Modifier.height(14.dp))
                Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                    OutlinedButton(
                        modifier = Modifier.weight(1f).height(44.dp),
                        shape = RoundedCornerShape(12.dp),
                        contentPadding = PaddingValues(horizontal = 10.dp, vertical = 0.dp),
                        border = BorderStroke(0.8.dp, MinimalPalette.Hairline),
                        colors = ButtonDefaults.outlinedButtonColors(contentColor = MinimalPalette.Platinum),
                        onClick = {
                            tl = DocQuad.FULL.tl; tr = DocQuad.FULL.tr; br = DocQuad.FULL.br; bl = DocQuad.FULL.bl
                        }
                    ) {
                        Text("全图", fontSize = 13.sp, maxLines = 1, softWrap = false)
                    }
                    OutlinedButton(
                        modifier = Modifier.weight(1f).height(44.dp),
                        shape = RoundedCornerShape(12.dp),
                        contentPadding = PaddingValues(horizontal = 10.dp, vertical = 0.dp),
                        border = BorderStroke(0.8.dp, MinimalPalette.Hairline),
                        colors = ButtonDefaults.outlinedButtonColors(contentColor = MinimalPalette.Platinum),
                        onClick = {
                            bitmap?.let { b ->
                                val q = ScannerEngine.detectDocumentQuad(b)
                                tl = q.tl; tr = q.tr; br = q.br; bl = q.bl
                            }
                        }
                    ) {
                        Text("自动识别", fontSize = 13.sp, maxLines = 1, softWrap = false)
                    }
                }
                Spacer(Modifier.height(10.dp))
                Button(
                    modifier = Modifier.fillMaxWidth().height(50.dp),
                    shape = RoundedCornerShape(14.dp),
                    contentPadding = PaddingValues(horizontal = 12.dp, vertical = 0.dp),
                    colors = ButtonDefaults.buttonColors(containerColor = MinimalPalette.Ivory, contentColor = MinimalPalette.Ink),
                    onClick = { onConfirm(DocQuad(tl, tr, br, bl).clamped()) }
                ) {
                    Text("确认透视拉平", fontSize = 15.sp, fontWeight = FontWeight.SemiBold, maxLines = 1, softWrap = false)
                }
            }
        }
    }
}

/**
 * Full Electronic Contract Studio Dialog (v2.3.0):
 * - Tab 0 ("电子版预览"): Live computer-typeset A4 electronic contract preview (multi-page capable!)
 * - Tab 1 ("编辑内容"): Direct edit + "AI 改合同" natural-language edit (auto recalculates prices & Chinese uppercase RMB) + Excel CSV table export
 * - Tab 2 ("AI 核对"): One-tap contract key-facts & arithmetic risk audit with collapsible reasoning view for thinking models
 * - 1-tap export bar: Save HD A4 Images / Share Image to WeChat / Vector PDF / Word (.docx)
 */
@Composable
fun ElectronicContractDialog(
    initialMarkdown: String,
    sourceEngineLabel: String,
    elapsedMs: Long,
    aiConfig: CloudAiConfig,
    aiPrefs: CloudAiPrefs,
    onSaveToHistory: (String) -> Unit,
    onRequestCloudAiReparse: (() -> Unit)? = null,
    onOpenAiSettings: () -> Unit,
    onDismiss: () -> Unit,
    onToast: (String) -> Unit
) {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    var markdown by remember(initialMarkdown) { mutableStateOf(initialMarkdown) }
    var activeTab by remember { mutableIntStateOf(0) } // 0 = 电子版预览, 1 = 编辑内容, 2 = AI 核对
    var previewPages by remember { mutableStateOf<List<Bitmap>>(emptyList()) }
    var previewIndex by remember { mutableIntStateOf(0) }
    var isRendering by remember { mutableStateOf(false) }
    var isExporting by remember { mutableStateOf(false) }

    // AI natural-language contract editor state
    var aiEditPrompt by remember { mutableStateOf("") }
    var isAiEditing by remember { mutableStateOf(false) }

    // AI review + reasoning trace state
    var aiReviewResult by remember { mutableStateOf<CloudReviewResult?>(null) }
    var isReviewing by remember { mutableStateOf(false) }
    var showReasoning by remember { mutableStateOf(false) }

    val hasTables = remember(markdown) {
        ContractRenderer.parseContractBlocks(markdown).any { it is ContractBlock.Table }
    }

    LaunchedEffect(markdown, activeTab) {
        if (activeTab == 0) {
            isRendering = true
            val rendered = ContractRenderer.renderToA4Bitmaps(markdown)
            val old = previewPages
            previewPages = rendered
            previewIndex = previewIndex.coerceIn(0, max(0, rendered.size - 1))
            old.forEach { it.recycle() }
            isRendering = false
        }
    }

    DisposableEffect(Unit) {
        onDispose {
            previewPages.forEach { it.recycle() }
            previewPages = emptyList()
        }
    }

    Dialog(
        onDismissRequest = {
            if (markdown.isNotBlank()) onSaveToHistory(markdown)
            onDismiss()
        },
        properties = DialogProperties(usePlatformDefaultWidth = false)
    ) {
        Surface(
            modifier = Modifier
                .fillMaxWidth(0.95f)
                .clip(RoundedCornerShape(24.dp))
                .border(0.8.dp, MinimalPalette.Hairline, RoundedCornerShape(24.dp)),
            color = MinimalPalette.Surface
        ) {
            Column(modifier = Modifier.padding(16.dp)) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Column(modifier = Modifier.weight(1f)) {
                        Text(
                            text = "电子合同工作台",
                            color = MinimalPalette.Ivory,
                            fontSize = 17.sp,
                            fontWeight = FontWeight.SemiBold,
                            maxLines = 1
                        )
                        Spacer(Modifier.height(2.dp))
                        Text(
                            text = "$sourceEngineLabel · ${elapsedMs}ms · 自动存历史",
                            color = MinimalPalette.Muted,
                            fontSize = 11.5.sp,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis
                        )
                    }
                    IconButton(onClick = {
                        if (markdown.isNotBlank()) onSaveToHistory(markdown)
                        onDismiss()
                    }) {
                        Icon(Icons.Default.Close, contentDescription = "关闭", tint = MinimalPalette.Muted)
                    }
                }

                Spacer(Modifier.height(10.dp))

                // Segmented tabs: 电子版预览 | 编辑 / AI改 | AI 核对
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .clip(RoundedCornerShape(12.dp))
                        .background(MinimalPalette.Bg)
                        .border(0.6.dp, MinimalPalette.Hairline, RoundedCornerShape(12.dp))
                        .padding(3.dp),
                    horizontalArrangement = Arrangement.spacedBy(3.dp)
                ) {
                    val tabTitles = listOf("电子版预览", "编辑/AI改", "AI 核对")
                    tabTitles.forEachIndexed { idx, label ->
                        val sel = activeTab == idx
                        Box(
                            modifier = Modifier
                                .weight(1f)
                                .clip(RoundedCornerShape(9.dp))
                                .background(if (sel) MinimalPalette.Ivory else Color.Transparent)
                                .clickable {
                                    activeTab = idx
                                    if (idx == 2 && aiReviewResult == null && !isReviewing && aiConfig.isConfigured && markdown.isNotBlank()) {
                                        isReviewing = true
                                        scope.launch {
                                            val res = CloudVisionAi.reviewContract(markdown, aiConfig, aiPrefs)
                                            res.onSuccess { aiReviewResult = it }
                                                .onFailure { onToast("AI 核对失败：${it.message ?: "请检查网络"}") }
                                            isReviewing = false
                                        }
                                    }
                                }
                                .padding(vertical = 7.dp),
                            contentAlignment = Alignment.Center
                        ) {
                            Text(
                                text = label,
                                color = if (sel) MinimalPalette.Ink else MinimalPalette.Muted,
                                fontSize = 12.5.sp,
                                fontWeight = if (sel) FontWeight.SemiBold else FontWeight.Medium,
                                maxLines = 1,
                                softWrap = false
                            )
                        }
                    }
                }

                Spacer(Modifier.height(10.dp))

                when (activeTab) {
                    0 -> {
                        Box(
                            modifier = Modifier
                                .fillMaxWidth()
                                .height(360.dp)
                                .clip(RoundedCornerShape(14.dp))
                                .background(Color(0xFF141418))
                                .border(0.6.dp, MinimalPalette.Hairline, RoundedCornerShape(14.dp)),
                            contentAlignment = Alignment.Center
                        ) {
                            val bmp = previewPages.getOrNull(previewIndex)
                            if (bmp != null) {
                                Image(
                                    bitmap = bmp.asImageBitmap(),
                                    contentDescription = "电子合同预览",
                                    contentScale = ContentScale.Fit,
                                    modifier = Modifier
                                        .fillMaxSize()
                                        .padding(6.dp)
                                )
                            } else if (isRendering) {
                                CircularProgressIndicator(color = MinimalPalette.Ivory, strokeWidth = 2.dp)
                            } else {
                                Text("暂无内容，请切到「编辑/AI改」录入或核对", color = MinimalPalette.Muted, fontSize = 12.sp)
                            }

                            if (previewPages.size > 1) {
                                Surface(
                                    modifier = Modifier
                                        .align(Alignment.BottomCenter)
                                        .padding(bottom = 8.dp),
                                    shape = RoundedCornerShape(100.dp),
                                    color = Color(0xD909090B)
                                ) {
                                    Row(
                                        modifier = Modifier.padding(horizontal = 10.dp, vertical = 4.dp),
                                        verticalAlignment = Alignment.CenterVertically,
                                        horizontalArrangement = Arrangement.spacedBy(10.dp)
                                    ) {
                                        Text(
                                            text = "上一页",
                                            color = if (previewIndex > 0) MinimalPalette.Ivory else MinimalPalette.Subtle,
                                            fontSize = 11.5.sp,
                                            modifier = Modifier.clickable(enabled = previewIndex > 0) { previewIndex-- }
                                        )
                                        Text(
                                            text = "${previewIndex + 1} / ${previewPages.size}",
                                            color = MinimalPalette.Platinum,
                                            fontSize = 11.5.sp,
                                            fontWeight = FontWeight.Medium
                                        )
                                        Text(
                                            text = "下一页",
                                            color = if (previewIndex + 1 < previewPages.size) MinimalPalette.Ivory else MinimalPalette.Subtle,
                                            fontSize = 11.5.sp,
                                            modifier = Modifier.clickable(enabled = previewIndex + 1 < previewPages.size) { previewIndex++ }
                                        )
                                    }
                                }
                            }
                        }
                    }

                    1 -> {
                        Column(modifier = Modifier.fillMaxWidth()) {
                            // AI Natural-Language Quick Contract Edit Bar
                            Row(
                                modifier = Modifier.fillMaxWidth(),
                                verticalAlignment = Alignment.CenterVertically,
                                horizontalArrangement = Arrangement.spacedBy(6.dp)
                            ) {
                                OutlinedTextField(
                                    value = aiEditPrompt,
                                    onValueChange = { aiEditPrompt = it },
                                    placeholder = {
                                        Text("AI改合同：如“甲方改为XX公司，单价改7200重算定金”", color = MinimalPalette.Subtle, fontSize = 11.5.sp, maxLines = 1, overflow = TextOverflow.Ellipsis)
                                    },
                                    singleLine = true,
                                    colors = OutlinedTextFieldDefaults.colors(
                                        focusedTextColor = MinimalPalette.Ivory,
                                        unfocusedTextColor = MinimalPalette.Ivory,
                                        focusedBorderColor = MinimalPalette.Platinum,
                                        unfocusedBorderColor = MinimalPalette.Hairline,
                                        focusedContainerColor = MinimalPalette.Bg,
                                        unfocusedContainerColor = MinimalPalette.Bg
                                    ),
                                    shape = RoundedCornerShape(11.dp),
                                    modifier = Modifier.weight(1f)
                                )
                                Button(
                                    modifier = Modifier.height(50.dp),
                                    enabled = !isAiEditing && aiEditPrompt.isNotBlank(),
                                    shape = RoundedCornerShape(11.dp),
                                    contentPadding = PaddingValues(horizontal = 10.dp, vertical = 0.dp),
                                    colors = ButtonDefaults.buttonColors(containerColor = MinimalPalette.Ivory, contentColor = MinimalPalette.Ink),
                                    onClick = {
                                        if (!aiConfig.isConfigured) {
                                            onOpenAiSettings()
                                            return@Button
                                        }
                                        isAiEditing = true
                                        scope.launch {
                                            val res = CloudVisionAi.editContractWithInstruction(
                                                currentMarkdown = markdown,
                                                userInstruction = aiEditPrompt,
                                                config = aiConfig,
                                                prefs = aiPrefs
                                            )
                                            isAiEditing = false
                                            res.onSuccess { updated ->
                                                markdown = updated.markdown
                                                aiEditPrompt = ""
                                                aiReviewResult = null
                                                onSaveToHistory(updated.markdown)
                                                activeTab = 0
                                                onToast("AI 已完成改合同并重算金额（${updated.elapsedMs / 1000}s）")
                                            }.onFailure {
                                                onToast("AI 修改失败：${it.message ?: "请重试"}")
                                            }
                                        }
                                    }
                                ) {
                                    Text(
                                        text = if (isAiEditing) "思考中…" else "AI改",
                                        fontSize = 12.5.sp,
                                        fontWeight = FontWeight.SemiBold,
                                        maxLines = 1,
                                        softWrap = false
                                    )
                                }
                            }

                            Spacer(Modifier.height(8.dp))

                            OutlinedTextField(
                                value = markdown,
                                onValueChange = { markdown = it },
                                placeholder = {
                                    Text("支持 # 居中标题、## 章节、| 表格列1 | 列2 |", color = MinimalPalette.Subtle, fontSize = 12.sp)
                                },
                                colors = OutlinedTextFieldDefaults.colors(
                                    focusedTextColor = MinimalPalette.Ivory,
                                    unfocusedTextColor = MinimalPalette.Ivory,
                                    focusedBorderColor = MinimalPalette.Platinum,
                                    unfocusedBorderColor = MinimalPalette.Hairline,
                                    focusedContainerColor = MinimalPalette.Bg,
                                    unfocusedContainerColor = MinimalPalette.Bg
                                ),
                                shape = RoundedCornerShape(14.dp),
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .height(248.dp)
                            )

                            Spacer(Modifier.height(8.dp))

                            Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                                OutlinedButton(
                                    modifier = Modifier.weight(0.9f).height(38.dp),
                                    shape = RoundedCornerShape(10.dp),
                                    contentPadding = PaddingValues(horizontal = 6.dp, vertical = 0.dp),
                                    border = BorderStroke(0.8.dp, MinimalPalette.Hairline),
                                    colors = ButtonDefaults.outlinedButtonColors(contentColor = MinimalPalette.Ivory),
                                    onClick = {
                                        val cm = context.getSystemService(Context.CLIPBOARD_SERVICE) as ClipboardManager
                                        cm.setPrimaryClip(ClipData.newPlainText("Contract", markdown))
                                        onToast("已复制全文")
                                    }
                                ) {
                                    Icon(Icons.Default.ContentCopy, contentDescription = null, modifier = Modifier.size(13.dp))
                                    Spacer(Modifier.width(3.dp))
                                    Text("复制", fontSize = 11.5.sp, maxLines = 1, softWrap = false)
                                }

                                if (hasTables) {
                                    OutlinedButton(
                                        modifier = Modifier.weight(1.1f).height(38.dp),
                                        enabled = !isExporting,
                                        shape = RoundedCornerShape(10.dp),
                                        contentPadding = PaddingValues(horizontal = 6.dp, vertical = 0.dp),
                                        border = BorderStroke(0.8.dp, MinimalPalette.Hairline),
                                        colors = ButtonDefaults.outlinedButtonColors(contentColor = MinimalPalette.Ivory),
                                        onClick = {
                                            isExporting = true
                                            scope.launch {
                                                val pair = withContext(Dispatchers.IO) {
                                                    val dir = File(context.cacheDir, "exports").apply { mkdirs() }
                                                    val out = File(dir, "ContractTable_${System.currentTimeMillis()}.csv")
                                                    val rows = DocxExporter.exportTablesToCsv(markdown, out)
                                                    out to rows
                                                }
                                                isExporting = false
                                                if (pair.second > 0) {
                                                    PdfToolbox.shareFile(context, pair.first, "text/csv", "导出表格 Excel (CSV)")
                                                } else {
                                                    onToast("当前内容未检测到表格")
                                                }
                                            }
                                        }
                                    ) {
                                        Icon(Icons.Default.TableChart, contentDescription = null, modifier = Modifier.size(13.dp))
                                        Spacer(Modifier.width(3.dp))
                                        Text("导出表格", fontSize = 11.5.sp, maxLines = 1, softWrap = false)
                                    }
                                }

                                if (onRequestCloudAiReparse != null) {
                                    OutlinedButton(
                                        modifier = Modifier.weight(1.25f).height(38.dp),
                                        shape = RoundedCornerShape(10.dp),
                                        contentPadding = PaddingValues(horizontal = 6.dp, vertical = 0.dp),
                                        border = BorderStroke(0.8.dp, MinimalPalette.Hairline),
                                        colors = ButtonDefaults.outlinedButtonColors(
                                            containerColor = MinimalPalette.SurfaceAlt,
                                            contentColor = MinimalPalette.Ivory
                                        ),
                                        onClick = {
                                            if (aiConfig.isConfigured) {
                                                onRequestCloudAiReparse()
                                            } else {
                                                onOpenAiSettings()
                                            }
                                        }
                                    ) {
                                        Icon(Icons.Default.AutoAwesome, contentDescription = null, modifier = Modifier.size(13.dp))
                                        Spacer(Modifier.width(3.dp))
                                        Text(
                                            text = if (aiConfig.isConfigured) "AI 深度精排" else "配置免费 AI",
                                            fontSize = 11.5.sp,
                                            maxLines = 1,
                                            softWrap = false
                                        )
                                    }
                                }
                            }
                        }
                    }

                    else -> {
                        Box(
                            modifier = Modifier
                                .fillMaxWidth()
                                .height(360.dp)
                                .clip(RoundedCornerShape(14.dp))
                                .background(MinimalPalette.Bg)
                                .border(0.6.dp, MinimalPalette.Hairline, RoundedCornerShape(14.dp))
                                .padding(14.dp)
                        ) {
                            when {
                                !aiConfig.isConfigured -> {
                                    Column(
                                        modifier = Modifier.fillMaxSize(),
                                        verticalArrangement = Arrangement.Center,
                                        horizontalAlignment = Alignment.CenterHorizontally
                                    ) {
                                        Icon(Icons.Default.AutoAwesome, contentDescription = null, tint = MinimalPalette.Platinum, modifier = Modifier.size(28.dp))
                                        Spacer(Modifier.height(10.dp))
                                        Text("接入 AMD 免费思考模型解锁合同核对", color = MinimalPalette.Ivory, fontSize = 14.sp, fontWeight = FontWeight.Medium)
                                        Spacer(Modifier.height(4.dp))
                                        Text(
                                            "支持 DeepSeek-V4.1-Flash / GLM-5.3-Flash / Qwen4-35B-A3B，自动演算核对总价、定金尾款、大写金额与违约风险",
                                            color = MinimalPalette.Muted,
                                            fontSize = 12.sp
                                        )
                                        Spacer(Modifier.height(14.dp))
                                        Button(
                                            shape = RoundedCornerShape(12.dp),
                                            colors = ButtonDefaults.buttonColors(containerColor = MinimalPalette.Ivory, contentColor = MinimalPalette.Ink),
                                            onClick = onOpenAiSettings
                                        ) {
                                            Text("立即填入 Key", fontSize = 13.sp, fontWeight = FontWeight.SemiBold)
                                        }
                                    }
                                }
                                isReviewing -> {
                                    Column(
                                        modifier = Modifier.fillMaxSize(),
                                        verticalArrangement = Arrangement.Center,
                                        horizontalAlignment = Alignment.CenterHorizontally
                                    ) {
                                        CircularProgressIndicator(color = MinimalPalette.Ivory, strokeWidth = 2.dp)
                                        Spacer(Modifier.height(10.dp))
                                        Text("${aiConfig.model} 正在深度思考并核对金额与条款…", color = MinimalPalette.Muted, fontSize = 12.5.sp)
                                        Spacer(Modifier.height(4.dp))
                                        Text("思考型免费模型可能需 15~60 秒，请稍候", color = MinimalPalette.Subtle, fontSize = 11.sp)
                                    }
                                }
                                else -> {
                                    val rev = aiReviewResult
                                    Column(modifier = Modifier.fillMaxSize().verticalScroll(rememberScrollState())) {
                                        if (rev != null && rev.reasoning.isNotBlank()) {
                                            Surface(
                                                modifier = Modifier
                                                    .fillMaxWidth()
                                                    .padding(bottom = 10.dp)
                                                    .clip(RoundedCornerShape(10.dp))
                                                    .clickable { showReasoning = !showReasoning },
                                                shape = RoundedCornerShape(10.dp),
                                                color = MinimalPalette.SurfaceAlt,
                                                border = BorderStroke(0.6.dp, MinimalPalette.Hairline)
                                            ) {
                                                Column(modifier = Modifier.padding(10.dp)) {
                                                    Text(
                                                        text = if (showReasoning) "▼ 收起思考过程（${rev.reasoning.length}字）" else "▶ 查看模型思考与验算过程（${rev.reasoning.length}字）",
                                                        color = MinimalPalette.Platinum,
                                                        fontSize = 11.5.sp,
                                                        fontWeight = FontWeight.Medium
                                                    )
                                                    if (showReasoning) {
                                                        Spacer(Modifier.height(6.dp))
                                                        Text(
                                                            text = rev.reasoning,
                                                            color = MinimalPalette.Muted,
                                                            fontSize = 11.5.sp,
                                                            lineHeight = 17.sp
                                                        )
                                                    }
                                                }
                                            }
                                        }
                                        Text(
                                            text = rev?.summary ?: "点击上方标签开始 AI 核对",
                                            color = MinimalPalette.Ivory,
                                            fontSize = 13.sp,
                                            lineHeight = 20.sp
                                        )
                                    }
                                }
                            }
                        }
                    }
                }

                Spacer(Modifier.height(12.dp))

                // 1-tap Export Bar: Save HD Image | Share Image | Vector PDF | Word
                Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                    OutlinedButton(
                        modifier = Modifier.weight(1f).height(44.dp),
                        enabled = !isExporting && markdown.isNotBlank(),
                        shape = RoundedCornerShape(11.dp),
                        contentPadding = PaddingValues(horizontal = 4.dp, vertical = 0.dp),
                        border = BorderStroke(0.8.dp, MinimalPalette.Hairline),
                        colors = ButtonDefaults.outlinedButtonColors(contentColor = MinimalPalette.Ivory),
                        onClick = {
                            onSaveToHistory(markdown)
                            isExporting = true
                            scope.launch {
                                val saved = withContext(Dispatchers.IO) {
                                    val bmps = ContractRenderer.renderToA4Bitmaps(markdown)
                                    var cnt = 0
                                    val ts = System.currentTimeMillis()
                                    bmps.forEachIndexed { idx, bmp ->
                                        try {
                                            if (PdfToolbox.saveBitmapToGallery(context, bmp, "Contract_${ts}_p${idx + 1}") != null) {
                                                cnt++
                                            }
                                        } finally {
                                            bmp.recycle()
                                        }
                                    }
                                    cnt
                                }
                                isExporting = false
                                onToast("已存 $saved 张全新高清电子合同图到相册")
                            }
                        }
                    ) {
                        Icon(Icons.Default.SaveAlt, contentDescription = null, modifier = Modifier.size(14.dp))
                        Spacer(Modifier.width(3.dp))
                        Text("存电子图", fontSize = 11.5.sp, maxLines = 1, softWrap = false)
                    }

                    OutlinedButton(
                        modifier = Modifier.weight(1f).height(44.dp),
                        enabled = !isExporting && markdown.isNotBlank(),
                        shape = RoundedCornerShape(11.dp),
                        contentPadding = PaddingValues(horizontal = 4.dp, vertical = 0.dp),
                        border = BorderStroke(0.8.dp, MinimalPalette.Hairline),
                        colors = ButtonDefaults.outlinedButtonColors(contentColor = MinimalPalette.Ivory),
                        onClick = {
                            onSaveToHistory(markdown)
                            isExporting = true
                            scope.launch {
                                val file = withContext(Dispatchers.IO) {
                                    val bmps = ContractRenderer.renderToA4Bitmaps(markdown)
                                    val dir = File(context.cacheDir, "exports").apply { mkdirs() }
                                    val out = File(dir, "ElectronicContract_${System.currentTimeMillis()}.jpg")
                                    bmps.firstOrNull()?.let { first ->
                                        FileOutputStream(out).use { fos ->
                                            first.compress(Bitmap.CompressFormat.JPEG, 95, fos)
                                        }
                                    }
                                    bmps.forEach { it.recycle() }
                                    out
                                }
                                isExporting = false
                                if (file.exists() && file.length() > 0) {
                                    PdfToolbox.shareFile(context, file, "image/jpeg", "发送电子合同图片")
                                }
                            }
                        }
                    ) {
                        Icon(Icons.Default.Image, contentDescription = null, modifier = Modifier.size(14.dp))
                        Spacer(Modifier.width(3.dp))
                        Text("发微信图", fontSize = 11.5.sp, maxLines = 1, softWrap = false)
                    }

                    Button(
                        modifier = Modifier.weight(1.1f).height(44.dp),
                        enabled = !isExporting && markdown.isNotBlank(),
                        shape = RoundedCornerShape(11.dp),
                        contentPadding = PaddingValues(horizontal = 4.dp, vertical = 0.dp),
                        colors = ButtonDefaults.buttonColors(containerColor = MinimalPalette.Ivory, contentColor = MinimalPalette.Ink),
                        onClick = {
                            onSaveToHistory(markdown)
                            isExporting = true
                            scope.launch {
                                val file = withContext(Dispatchers.IO) {
                                    val dir = File(context.cacheDir, "exports").apply { mkdirs() }
                                    val out = File(dir, "ElectronicContract_${System.currentTimeMillis()}.pdf")
                                    ContractRenderer.renderToVectorPdf(markdown, out)
                                }
                                isExporting = false
                                PdfToolbox.shareFile(context, file, "application/pdf", "发送矢量电子 PDF")
                            }
                        }
                    ) {
                        Icon(Icons.Default.PictureAsPdf, contentDescription = null, modifier = Modifier.size(14.dp))
                        Spacer(Modifier.width(3.dp))
                        Text("矢量PDF", fontSize = 11.5.sp, fontWeight = FontWeight.SemiBold, maxLines = 1, softWrap = false)
                    }

                    OutlinedButton(
                        modifier = Modifier.weight(0.85f).height(44.dp),
                        enabled = !isExporting && markdown.isNotBlank(),
                        shape = RoundedCornerShape(11.dp),
                        contentPadding = PaddingValues(horizontal = 4.dp, vertical = 0.dp),
                        border = BorderStroke(0.8.dp, MinimalPalette.Hairline),
                        colors = ButtonDefaults.outlinedButtonColors(contentColor = MinimalPalette.Ivory),
                        onClick = {
                            onSaveToHistory(markdown)
                            isExporting = true
                            scope.launch {
                                val file = withContext(Dispatchers.IO) {
                                    val dir = File(context.cacheDir, "exports").apply { mkdirs() }
                                    val out = File(dir, "ElectronicContract_${System.currentTimeMillis()}.docx")
                                    DocxExporter.exportMarkdownToDocx(markdown, out)
                                }
                                isExporting = false
                                PdfToolbox.shareFile(
                                    context,
                                    file,
                                    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                                    "发送 Word 文档"
                                )
                            }
                        }
                    ) {
                        Icon(Icons.Default.Description, contentDescription = null, modifier = Modifier.size(14.dp))
                        Spacer(Modifier.width(2.dp))
                        Text("Word", fontSize = 11.5.sp, maxLines = 1, softWrap = false)
                    }
                }
            }
        }
    }
}

/**
 * Smooth handwritten e-signature drawing pad that renders a transparent PNG stamp.
 */
@Composable
fun SignaturePadDialog(
    onDismiss: () -> Unit,
    onConfirmSignature: (Bitmap) -> Unit
) {
    val strokes = remember { mutableStateListOf<List<Offset>>() }
    var currentStroke by remember { mutableStateOf<List<Offset>>(emptyList()) }
    var padSize by remember { mutableStateOf(IntSize.Zero) }
    var useBlueInk by remember { mutableStateOf(false) }

    Dialog(
        onDismissRequest = onDismiss,
        properties = DialogProperties(usePlatformDefaultWidth = false)
    ) {
        Surface(
            modifier = Modifier
                .fillMaxWidth(0.94f)
                .clip(RoundedCornerShape(24.dp))
                .border(0.8.dp, MinimalPalette.Hairline, RoundedCornerShape(24.dp)),
            color = MinimalPalette.Surface
        ) {
            Column(modifier = Modifier.padding(18.dp)) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Column(modifier = Modifier.weight(1f)) {
                        Text("手写电子签名", color = MinimalPalette.Ivory, fontSize = 17.sp, fontWeight = FontWeight.SemiBold)
                        Spacer(Modifier.height(2.dp))
                        Text("在下方白色区域手写签名，将自动透明盖章至文档右下角", color = MinimalPalette.Muted, fontSize = 12.sp)
                    }
                    IconButton(onClick = onDismiss) {
                        Icon(Icons.Default.Close, contentDescription = "关闭", tint = MinimalPalette.Muted)
                    }
                }

                Spacer(Modifier.height(12.dp))
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    MinimalChipPill(label = "纯黑签字笔", selected = !useBlueInk, onClick = { useBlueInk = false })
                    MinimalChipPill(label = "深蓝签字笔", selected = useBlueInk, onClick = { useBlueInk = true })
                }

                Spacer(Modifier.height(12.dp))
                Box(
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(210.dp)
                        .clip(RoundedCornerShape(16.dp))
                        .background(Color(0xFFFAFAFA))
                        .onSizeChanged { padSize = it }
                        .pointerInput(Unit) {
                            detectDragGestures(
                                onDragStart = { pt -> currentStroke = listOf(pt) },
                                onDragEnd = {
                                    if (currentStroke.isNotEmpty()) strokes.add(currentStroke)
                                    currentStroke = emptyList()
                                },
                                onDragCancel = { currentStroke = emptyList() }
                            ) { change, _ ->
                                change.consume()
                                currentStroke = currentStroke + change.position
                            }
                        }
                ) {
                    val inkColor = if (useBlueInk) Color(0xFF102A7A) else Color(0xFF111111)
                    Canvas(modifier = Modifier.fillMaxSize()) {
                        val all = strokes.toList() + listOf(currentStroke)
                        for (pts in all) {
                            if (pts.size < 2) continue
                            val path = Path().apply {
                                moveTo(pts[0].x, pts[0].y)
                                for (i in 1 until pts.size) lineTo(pts[i].x, pts[i].y)
                            }
                            drawPath(
                                path = path,
                                color = inkColor,
                                style = Stroke(width = 4.dp.toPx(), cap = StrokeCap.Round, join = StrokeJoin.Round)
                            )
                        }
                    }
                }

                Spacer(Modifier.height(14.dp))
                Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                    OutlinedButton(
                        modifier = Modifier.weight(1f).height(48.dp),
                        shape = RoundedCornerShape(14.dp),
                        contentPadding = PaddingValues(horizontal = 10.dp, vertical = 0.dp),
                        border = BorderStroke(0.8.dp, MinimalPalette.Hairline),
                        colors = ButtonDefaults.outlinedButtonColors(contentColor = MinimalPalette.Platinum),
                        onClick = { strokes.clear(); currentStroke = emptyList() }
                    ) {
                        Text("重写", fontSize = 14.sp, maxLines = 1, softWrap = false)
                    }
                    Button(
                        modifier = Modifier.weight(1.4f).height(48.dp),
                        shape = RoundedCornerShape(14.dp),
                        contentPadding = PaddingValues(horizontal = 10.dp, vertical = 0.dp),
                        enabled = strokes.isNotEmpty(),
                        colors = ButtonDefaults.buttonColors(containerColor = MinimalPalette.Ivory, contentColor = MinimalPalette.Ink),
                        onClick = {
                            val w = max(320, padSize.width)
                            val h = max(180, padSize.height)
                            val bmp = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
                            val canvas = android.graphics.Canvas(bmp)
                            val paint = android.graphics.Paint(android.graphics.Paint.ANTI_ALIAS_FLAG).apply {
                                color = if (useBlueInk) android.graphics.Color.rgb(16, 42, 122) else android.graphics.Color.rgb(17, 17, 17)
                                style = android.graphics.Paint.Style.STROKE
                                strokeWidth = max(6f, w * 0.012f)
                                strokeCap = android.graphics.Paint.Cap.ROUND
                                strokeJoin = android.graphics.Paint.Join.ROUND
                            }
                            var minX = w.toFloat(); var minY = h.toFloat()
                            var maxX = 0f; var maxY = 0f
                            for (pts in strokes) {
                                if (pts.size < 2) continue
                                val p = android.graphics.Path()
                                p.moveTo(pts[0].x, pts[0].y)
                                for (pt in pts) {
                                    minX = min(minX, pt.x); minY = min(minY, pt.y)
                                    maxX = max(maxX, pt.x); maxY = max(maxY, pt.y)
                                    p.lineTo(pt.x, pt.y)
                                }
                                canvas.drawPath(p, paint)
                            }
                            // Tightly crop transparent margins around signature
                            val pad = 16
                            val cl = (minX - pad).toInt().coerceIn(0, w - 2)
                            val ct = (minY - pad).toInt().coerceIn(0, h - 2)
                            val cw = ((maxX + pad).toInt() - cl).coerceIn(2, w - cl)
                            val ch = ((maxY + pad).toInt() - ct).coerceIn(2, h - ct)
                            val cropped = Bitmap.createBitmap(bmp, cl, ct, cw, ch)
                            if (cropped !== bmp) bmp.recycle()
                            onConfirmSignature(cropped)
                        }
                    ) {
                        Text("盖章到文档", fontSize = 14.sp, fontWeight = FontWeight.SemiBold, maxLines = 1, softWrap = false)
                    }
                }
            }
        }
    }
}

/**
 * Custom anti-theft diagonal watermark input modal.
 */
@Composable
fun WatermarkInputDialog(
    initialText: String,
    onDismiss: () -> Unit,
    onConfirm: (String) -> Unit
) {
    var text by remember(initialText) { mutableStateOf(initialText.ifBlank { "仅供办理业务使用 · 复印无效" }) }

    Dialog(onDismissRequest = onDismiss) {
        Surface(
            modifier = Modifier
                .fillMaxWidth()
                .clip(RoundedCornerShape(24.dp))
                .border(0.8.dp, MinimalPalette.Hairline, RoundedCornerShape(24.dp)),
            color = MinimalPalette.Surface
        ) {
            Column(modifier = Modifier.padding(20.dp)) {
                Text("防盗水印", color = MinimalPalette.Ivory, fontSize = 17.sp, fontWeight = FontWeight.SemiBold)
                Spacer(Modifier.height(4.dp))
                Text("将自动平铺斜向水印，留空则移除水印", color = MinimalPalette.Muted, fontSize = 12.sp)
                Spacer(Modifier.height(12.dp))
                OutlinedTextField(
                    value = text,
                    onValueChange = { text = it },
                    singleLine = true,
                    colors = OutlinedTextFieldDefaults.colors(
                        focusedTextColor = MinimalPalette.Ivory,
                        unfocusedTextColor = MinimalPalette.Ivory,
                        focusedBorderColor = MinimalPalette.Platinum,
                        unfocusedBorderColor = MinimalPalette.Hairline
                    ),
                    shape = RoundedCornerShape(12.dp),
                    modifier = Modifier.fillMaxWidth()
                )
                Spacer(Modifier.height(16.dp))
                Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                    OutlinedButton(
                        modifier = Modifier.weight(1f).height(44.dp),
                        shape = RoundedCornerShape(12.dp),
                        contentPadding = PaddingValues(horizontal = 10.dp, vertical = 0.dp),
                        border = BorderStroke(0.8.dp, MinimalPalette.Hairline),
                        colors = ButtonDefaults.outlinedButtonColors(contentColor = MinimalPalette.Muted),
                        onClick = { onConfirm("") }
                    ) {
                        Text("清除水印", fontSize = 13.sp, maxLines = 1, softWrap = false)
                    }
                    Button(
                        modifier = Modifier.weight(1.2f).height(44.dp),
                        shape = RoundedCornerShape(12.dp),
                        contentPadding = PaddingValues(horizontal = 10.dp, vertical = 0.dp),
                        colors = ButtonDefaults.buttonColors(containerColor = MinimalPalette.Ivory, contentColor = MinimalPalette.Ink),
                        onClick = { onConfirm(text.trim()) }
                    ) {
                        Text("应用水印", fontSize = 13.sp, fontWeight = FontWeight.SemiBold, maxLines = 1, softWrap = false)
                    }
                }
            }
        }
    }
}

/**
 * ID Card / Business License 1:1 A4 Composer Dialog with diagonal anti-theft watermark.
 */
@Composable
fun IdCardComposerDialog(
    engine: ImageEmbeddingEngine,
    onDismiss: () -> Unit,
    onToast: (String) -> Unit
) {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    var frontUri by remember { mutableStateOf<Uri?>(null) }
    var backUri by remember { mutableStateOf<Uri?>(null) }
    var watermark by remember { mutableStateOf("仅供办理业务使用 · 复印无效") }
    var previewBmp by remember { mutableStateOf<Bitmap?>(null) }
    var isRendering by remember { mutableStateOf(false) }

    val pickFront = rememberLauncherForActivityResult(ActivityResultContracts.PickVisualMedia()) { uri ->
        if (uri != null) frontUri = uri
    }
    val pickBack = rememberLauncherForActivityResult(ActivityResultContracts.PickVisualMedia()) { uri ->
        if (uri != null) backUri = uri
    }

    LaunchedEffect(frontUri, backUri, watermark) {
        if (frontUri == null && backUri == null) {
            previewBmp?.recycle()
            previewBmp = null
            return@LaunchedEffect
        }
        isRendering = true
        val composed = withContext(Dispatchers.IO) {
            val fBmp = frontUri?.let { u ->
                engine.decodePreparedBitmap(u, maxEdge = 1280)?.let { raw ->
                    val q = ScannerEngine.detectDocumentQuad(raw)
                    val warped = ScannerEngine.perspectiveWarp(raw, q, maxEdge = 1200)
                    raw.recycle()
                    val clean = ScannerEngine.applyScanFilter(warped, ScanFilter.HD_CONTRACT)
                    warped.recycle()
                    clean
                }
            }
            val bBmp = backUri?.let { u ->
                engine.decodePreparedBitmap(u, maxEdge = 1280)?.let { raw ->
                    val q = ScannerEngine.detectDocumentQuad(raw)
                    val warped = ScannerEngine.perspectiveWarp(raw, q, maxEdge = 1200)
                    raw.recycle()
                    val clean = ScannerEngine.applyScanFilter(warped, ScanFilter.HD_CONTRACT)
                    warped.recycle()
                    clean
                }
            }
            val a4 = PdfToolbox.composeIdCardA4(fBmp, bBmp, watermark)
            fBmp?.recycle()
            bBmp?.recycle()
            a4
        }
        previewBmp?.recycle()
        previewBmp = composed
        isRendering = false
    }

    DisposableEffect(Unit) {
        onDispose {
            previewBmp?.recycle()
            previewBmp = null
        }
    }

    Dialog(
        onDismissRequest = onDismiss,
        properties = DialogProperties(usePlatformDefaultWidth = false)
    ) {
        Surface(
            modifier = Modifier
                .fillMaxWidth(0.94f)
                .clip(RoundedCornerShape(24.dp))
                .border(0.8.dp, MinimalPalette.Hairline, RoundedCornerShape(24.dp)),
            color = MinimalPalette.Surface
        ) {
            Column(
                modifier = Modifier
                    .padding(18.dp)
                    .verticalScroll(rememberScrollState())
            ) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Column(modifier = Modifier.weight(1f)) {
                        Text("证件 1:1 A4 排版", color = MinimalPalette.Ivory, fontSize = 17.sp, fontWeight = FontWeight.SemiBold)
                        Spacer(Modifier.height(2.dp))
                        Text("身份证/证照正反面自动拉平，按 1:1 打印比例排版", color = MinimalPalette.Muted, fontSize = 12.sp)
                    }
                    IconButton(onClick = onDismiss) {
                        Icon(Icons.Default.Close, contentDescription = "关闭", tint = MinimalPalette.Muted)
                    }
                }

                Spacer(Modifier.height(12.dp))
                Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                    OutlinedButton(
                        modifier = Modifier.weight(1f).height(46.dp),
                        shape = RoundedCornerShape(12.dp),
                        contentPadding = PaddingValues(horizontal = 8.dp, vertical = 0.dp),
                        border = BorderStroke(0.8.dp, if (frontUri != null) MinimalPalette.Ivory else MinimalPalette.Hairline),
                        colors = ButtonDefaults.outlinedButtonColors(contentColor = MinimalPalette.Ivory),
                        onClick = { pickFront.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly)) }
                    ) {
                        Text(if (frontUri != null) "正面已选" else "选正面照", fontSize = 13.sp, maxLines = 1, softWrap = false)
                    }
                    OutlinedButton(
                        modifier = Modifier.weight(1f).height(46.dp),
                        shape = RoundedCornerShape(12.dp),
                        contentPadding = PaddingValues(horizontal = 8.dp, vertical = 0.dp),
                        border = BorderStroke(0.8.dp, if (backUri != null) MinimalPalette.Ivory else MinimalPalette.Hairline),
                        colors = ButtonDefaults.outlinedButtonColors(contentColor = MinimalPalette.Ivory),
                        onClick = { pickBack.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly)) }
                    ) {
                        Text(if (backUri != null) "反面已选" else "选反面照", fontSize = 13.sp, maxLines = 1, softWrap = false)
                    }
                }

                Spacer(Modifier.height(10.dp))
                OutlinedTextField(
                    value = watermark,
                    onValueChange = { watermark = it },
                    label = { Text("防盗水印（留空无水印）", color = MinimalPalette.Muted, fontSize = 12.sp) },
                    singleLine = true,
                    colors = OutlinedTextFieldDefaults.colors(
                        focusedTextColor = MinimalPalette.Ivory,
                        unfocusedTextColor = MinimalPalette.Ivory,
                        focusedBorderColor = MinimalPalette.Platinum,
                        unfocusedBorderColor = MinimalPalette.Hairline
                    ),
                    shape = RoundedCornerShape(12.dp),
                    modifier = Modifier.fillMaxWidth()
                )

                Spacer(Modifier.height(12.dp))
                Box(
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(270.dp)
                        .clip(RoundedCornerShape(14.dp))
                        .background(Color(0xFF0E0E11))
                        .border(0.6.dp, MinimalPalette.Hairline, RoundedCornerShape(14.dp)),
                    contentAlignment = Alignment.Center
                ) {
                    val bmp = previewBmp
                    when {
                        isRendering -> CircularProgressIndicator(color = MinimalPalette.Ivory, strokeWidth = 2.dp)
                        bmp != null -> Image(
                            bitmap = bmp.asImageBitmap(),
                            contentDescription = "A4 预览",
                            contentScale = ContentScale.Fit,
                            modifier = Modifier.fillMaxSize().padding(8.dp)
                        )
                        else -> Text("请选择证件正面和反面照片", color = MinimalPalette.Muted, fontSize = 13.sp)
                    }
                }

                Spacer(Modifier.height(14.dp))
                Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                    OutlinedButton(
                        modifier = Modifier.weight(1f).height(48.dp),
                        shape = RoundedCornerShape(14.dp),
                        contentPadding = PaddingValues(horizontal = 10.dp, vertical = 0.dp),
                        enabled = previewBmp != null && !isRendering,
                        border = BorderStroke(0.8.dp, MinimalPalette.Hairline),
                        colors = ButtonDefaults.outlinedButtonColors(contentColor = MinimalPalette.Ivory),
                        onClick = {
                            val bmp = previewBmp ?: return@OutlinedButton
                            scope.launch {
                                val saved = withContext(Dispatchers.IO) {
                                    PdfToolbox.saveBitmapToGallery(context, bmp, "IDCard_A4_${System.currentTimeMillis()}")
                                }
                                onToast(if (saved != null) "已保存高清 A4 图片到相册" else "保存失败")
                            }
                        }
                    ) {
                        Text("存相册", fontSize = 14.sp, maxLines = 1, softWrap = false)
                    }
                    Button(
                        modifier = Modifier.weight(1.3f).height(48.dp),
                        shape = RoundedCornerShape(14.dp),
                        contentPadding = PaddingValues(horizontal = 10.dp, vertical = 0.dp),
                        enabled = previewBmp != null && !isRendering,
                        colors = ButtonDefaults.buttonColors(containerColor = MinimalPalette.Ivory, contentColor = MinimalPalette.Ink),
                        onClick = {
                            val bmp = previewBmp ?: return@Button
                            scope.launch {
                                val pdf = File(File(context.cacheDir, "exports"), "IDCard_A4_${System.currentTimeMillis()}.pdf")
                                PdfToolbox.imagesToPdf(listOf(bmp), pdf)
                                PdfToolbox.shareFile(context, pdf, "application/pdf", "分享证件 A4 PDF")
                            }
                        }
                    ) {
                        Text("导出 PDF 发微信", fontSize = 14.sp, fontWeight = FontWeight.SemiBold, maxLines = 1, softWrap = false)
                    }
                }
            }
        }
    }
}

/**
 * Full Local PDF Toolbox Dialog: PDF -> Images, Merge PDFs, Split PDF, Watermark PDF.
 */
@Composable
fun PdfToolboxDialog(
    onDismiss: () -> Unit,
    onToast: (String) -> Unit
) {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    var isWorking by remember { mutableStateOf(false) }
    var statusText by remember { mutableStateOf("") }
    var splitRange by remember { mutableStateOf("1-2") }
    var watermarkText by remember { mutableStateOf("仅供内部查阅 · 请勿外传") }

    val pdfToImgLauncher = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        if (uri != null) {
            isWorking = true
            statusText = "正在导出 PDF 逐页高清图…"
            scope.launch {
                val count = PdfToolbox.pdfToGalleryImages(context, uri)
                isWorking = false
                statusText = ""
                onToast(if (count > 0) "已将 $count 页高清图片保存到相册" else "未能解析该 PDF")
            }
        }
    }

    val mergePdfLauncher = rememberLauncherForActivityResult(ActivityResultContracts.OpenMultipleDocuments()) { uris ->
        if (uris.size >= 2) {
            isWorking = true
            statusText = "正在合并 ${uris.size} 份 PDF…"
            scope.launch {
                val out = File(File(context.cacheDir, "exports"), "Merged_${System.currentTimeMillis()}.pdf")
                val total = PdfToolbox.mergePdfs(context, uris, out)
                isWorking = false
                statusText = ""
                if (total > 0) {
                    onToast("合并完成（共 $total 页）")
                    PdfToolbox.shareFile(context, out, "application/pdf", "分享合并后的 PDF")
                } else {
                    onToast("合并失败，请检查所选 PDF")
                }
            }
        } else if (uris.isNotEmpty()) {
            onToast("请至少选择 2 份 PDF 进行合并")
        }
    }

    val splitPdfLauncher = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        if (uri != null) {
            isWorking = true
            statusText = "正在拆分提取页码 ($splitRange)…"
            scope.launch {
                val out = File(File(context.cacheDir, "exports"), "Split_${System.currentTimeMillis()}.pdf")
                val written = PdfToolbox.splitPdf(context, uri, splitRange, out)
                isWorking = false
                statusText = ""
                if (written > 0) {
                    onToast("已提取 $written 页")
                    PdfToolbox.shareFile(context, out, "application/pdf", "分享拆分后的 PDF")
                } else {
                    onToast("页码超出范围或无法读取该 PDF")
                }
            }
        }
    }

    val watermarkPdfLauncher = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        if (uri != null) {
            isWorking = true
            statusText = "正在为 PDF 添加防盗水印…"
            scope.launch {
                val out = File(File(context.cacheDir, "exports"), "Watermarked_${System.currentTimeMillis()}.pdf")
                val written = PdfToolbox.watermarkPdf(context, uri, watermarkText, out)
                isWorking = false
                statusText = ""
                if (written > 0) {
                    onToast("已为 $written 页添加水印")
                    PdfToolbox.shareFile(context, out, "application/pdf", "分享带水印 PDF")
                } else {
                    onToast("加水印失败，请重试")
                }
            }
        }
    }

    Dialog(
        onDismissRequest = { if (!isWorking) onDismiss() },
        properties = DialogProperties(usePlatformDefaultWidth = false)
    ) {
        Surface(
            modifier = Modifier
                .fillMaxWidth(0.94f)
                .clip(RoundedCornerShape(24.dp))
                .border(0.8.dp, MinimalPalette.Hairline, RoundedCornerShape(24.dp)),
            color = MinimalPalette.Surface
        ) {
            Column(
                modifier = Modifier
                    .padding(18.dp)
                    .verticalScroll(rememberScrollState())
            ) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Column(modifier = Modifier.weight(1f)) {
                        Text("本地 PDF 工具箱", color = MinimalPalette.Ivory, fontSize = 17.sp, fontWeight = FontWeight.SemiBold)
                        Spacer(Modifier.height(2.dp))
                        Text("全程本地离线处理，绝不上传任何文档", color = MinimalPalette.Muted, fontSize = 12.sp)
                    }
                    IconButton(enabled = !isWorking, onClick = onDismiss) {
                        Icon(Icons.Default.Close, contentDescription = "关闭", tint = MinimalPalette.Muted)
                    }
                }

                if (isWorking) {
                    Spacer(Modifier.height(14.dp))
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        CircularProgressIndicator(modifier = Modifier.size(18.dp), strokeWidth = 2.dp, color = MinimalPalette.Ivory)
                        Spacer(Modifier.width(10.dp))
                        Text(statusText, color = MinimalPalette.Ivory, fontSize = 13.sp)
                    }
                }

                Spacer(Modifier.height(14.dp))
                PdfToolActionRow(
                    title = "PDF 转高清图片",
                    subtitle = "逐页渲染保存至手机相册，方便发微信",
                    enabled = !isWorking,
                    onClick = { pdfToImgLauncher.launch(arrayOf("application/pdf")) }
                )
                Spacer(Modifier.height(10.dp))
                PdfToolActionRow(
                    title = "多份 PDF 合并",
                    subtitle = "一次多选 2 份以上 PDF，顺序合成一份",
                    enabled = !isWorking,
                    onClick = { mergePdfLauncher.launch(arrayOf("application/pdf")) }
                )

                Spacer(Modifier.height(12.dp))
                OutlinedTextField(
                    value = splitRange,
                    onValueChange = { splitRange = it },
                    label = { Text("拆分提取页码（如 1-3, 5）", color = MinimalPalette.Muted, fontSize = 12.sp) },
                    singleLine = true,
                    colors = OutlinedTextFieldDefaults.colors(
                        focusedTextColor = MinimalPalette.Ivory,
                        unfocusedTextColor = MinimalPalette.Ivory,
                        focusedBorderColor = MinimalPalette.Platinum,
                        unfocusedBorderColor = MinimalPalette.Hairline
                    ),
                    shape = RoundedCornerShape(12.dp),
                    modifier = Modifier.fillMaxWidth()
                )
                Spacer(Modifier.height(8.dp))
                PdfToolActionRow(
                    title = "选择 PDF 并拆分提取",
                    subtitle = "仅保留上方填写的页码并导出新 PDF",
                    enabled = !isWorking,
                    onClick = { splitPdfLauncher.launch(arrayOf("application/pdf")) }
                )

                Spacer(Modifier.height(12.dp))
                OutlinedTextField(
                    value = watermarkText,
                    onValueChange = { watermarkText = it },
                    label = { Text("PDF 水印文字", color = MinimalPalette.Muted, fontSize = 12.sp) },
                    singleLine = true,
                    colors = OutlinedTextFieldDefaults.colors(
                        focusedTextColor = MinimalPalette.Ivory,
                        unfocusedTextColor = MinimalPalette.Ivory,
                        focusedBorderColor = MinimalPalette.Platinum,
                        unfocusedBorderColor = MinimalPalette.Hairline
                    ),
                    shape = RoundedCornerShape(12.dp),
                    modifier = Modifier.fillMaxWidth()
                )
                Spacer(Modifier.height(8.dp))
                PdfToolActionRow(
                    title = "选择 PDF 并加防盗水印",
                    subtitle = "为每页斜向平铺上方水印文字并分享",
                    enabled = !isWorking,
                    onClick = { watermarkPdfLauncher.launch(arrayOf("application/pdf")) }
                )
            }
        }
    }
}

@Composable
private fun PdfToolActionRow(
    title: String,
    subtitle: String,
    enabled: Boolean,
    onClick: () -> Unit
) {
    Surface(
        modifier = Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(14.dp))
            .clickable(enabled = enabled, onClick = onClick),
        shape = RoundedCornerShape(14.dp),
        color = MinimalPalette.SurfaceAlt,
        border = BorderStroke(0.8.dp, MinimalPalette.Hairline)
    ) {
        Column(modifier = Modifier.padding(horizontal = 14.dp, vertical = 12.dp)) {
            Text(title, color = MinimalPalette.Ivory, fontSize = 14.sp, fontWeight = FontWeight.Medium, maxLines = 1, overflow = TextOverflow.Ellipsis)
            Spacer(Modifier.height(2.dp))
            Text(subtitle, color = MinimalPalette.Muted, fontSize = 12.sp, maxLines = 1, overflow = TextOverflow.Ellipsis)
        }
    }
}

/**
 * Free Cloud AI configuration dialog featuring AMD Token Factory Free Tier
 * (DeepSeek-V4.1-Flash / GLM-5.3-Flash / Qwen4-35B-A3B) + Zhipu / Gemini / Qwen / Custom presets.
 */
@Composable
fun CloudAiConfigDialog(
    initialConfig: CloudAiConfig,
    aiPrefs: CloudAiPrefs,
    onDismiss: () -> Unit,
    onSave: (CloudAiConfig) -> Unit,
    onToast: (String) -> Unit
) {
    val scope = rememberCoroutineScope()
    var provider by remember(initialConfig) { mutableStateOf(initialConfig.provider) }
    var apiKey by remember(initialConfig) { mutableStateOf(initialConfig.apiKey) }
    var endpoint by remember(initialConfig) { mutableStateOf(initialConfig.endpoint) }
    var model by remember(initialConfig) { mutableStateOf(initialConfig.model) }
    var isTesting by remember { mutableStateOf(false) }
    val todayCalls = remember { aiPrefs.getTodayBeijingCallCount() }

    Dialog(
        onDismissRequest = onDismiss,
        properties = DialogProperties(usePlatformDefaultWidth = false)
    ) {
        Surface(
            modifier = Modifier
                .fillMaxWidth(0.94f)
                .clip(RoundedCornerShape(24.dp))
                .border(0.8.dp, MinimalPalette.Hairline, RoundedCornerShape(24.dp)),
            color = MinimalPalette.Surface
        ) {
            Column(
                modifier = Modifier
                    .padding(18.dp)
                    .verticalScroll(rememberScrollState())
            ) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Column(modifier = Modifier.weight(1f)) {
                        Text("免费云端 AI 引擎", color = MinimalPalette.Ivory, fontSize = 17.sp, fontWeight = FontWeight.SemiBold, maxLines = 1)
                        Spacer(Modifier.height(2.dp))
                        Text("已适配 AMD Token Factory 思考模型 · 180s 超时 · 4 RPM 保护", color = MinimalPalette.Muted, fontSize = 11.5.sp)
                    }
                    IconButton(onClick = onDismiss) {
                        Icon(Icons.Default.Close, contentDescription = "关闭", tint = MinimalPalette.Muted)
                    }
                }

                Spacer(Modifier.height(10.dp))

                // Provider preset cards
                Column(verticalArrangement = Arrangement.spacedBy(7.dp)) {
                    CloudAiProvider.entries.forEach { item ->
                        val selected = provider == item
                        Surface(
                            modifier = Modifier
                                .fillMaxWidth()
                                .clip(RoundedCornerShape(14.dp))
                                .clickable {
                                    provider = item
                                    endpoint = item.defaultEndpoint
                                    model = item.defaultModel
                                },
                            shape = RoundedCornerShape(14.dp),
                            color = if (selected) MinimalPalette.SurfaceAlt else MinimalPalette.Bg,
                            border = BorderStroke(if (selected) 1.2.dp else 0.7.dp, if (selected) MinimalPalette.Ivory else MinimalPalette.Hairline)
                        ) {
                            Row(
                                modifier = Modifier.padding(horizontal = 12.dp, vertical = 9.dp),
                                verticalAlignment = Alignment.CenterVertically
                            ) {
                                Column(modifier = Modifier.weight(1f)) {
                                    Text(item.displayName, color = MinimalPalette.Ivory, fontSize = 13.sp, fontWeight = FontWeight.SemiBold, maxLines = 1, overflow = TextOverflow.Ellipsis)
                                    Spacer(Modifier.height(2.dp))
                                    Text(item.keyUrlHint, color = MinimalPalette.Muted, fontSize = 10.5.sp, maxLines = 1, overflow = TextOverflow.Ellipsis)
                                }
                                Spacer(Modifier.width(6.dp))
                                Surface(
                                    shape = RoundedCornerShape(100.dp),
                                    color = if (selected) MinimalPalette.Ivory else MinimalPalette.Surface
                                ) {
                                    Text(
                                        text = item.badge,
                                        color = if (selected) MinimalPalette.Ink else MinimalPalette.Muted,
                                        fontSize = 10.sp,
                                        fontWeight = FontWeight.Medium,
                                        maxLines = 1,
                                        modifier = Modifier.padding(horizontal = 7.dp, vertical = 3.dp)
                                    )
                                }
                            }
                        }
                    }
                }

                // Model selector chips when provider has multiple models (e.g. AMD Token Factory)
                if (provider.presetModels.size > 1) {
                    Spacer(Modifier.height(10.dp))
                    Text("选择模型", color = MinimalPalette.Platinum, fontSize = 12.sp, fontWeight = FontWeight.Medium)
                    Spacer(Modifier.height(6.dp))
                    LazyRow(horizontalArrangement = Arrangement.spacedBy(7.dp)) {
                        items(provider.presetModels) { m ->
                            val active = model == m
                            Surface(
                                modifier = Modifier
                                    .clip(RoundedCornerShape(100.dp))
                                    .clickable { model = m },
                                shape = RoundedCornerShape(100.dp),
                                color = if (active) MinimalPalette.Ivory else MinimalPalette.Bg,
                                border = BorderStroke(0.8.dp, if (active) MinimalPalette.Ivory else MinimalPalette.Hairline)
                            ) {
                                Text(
                                    text = m,
                                    color = if (active) MinimalPalette.Ink else MinimalPalette.Platinum,
                                    fontSize = 11.5.sp,
                                    fontWeight = if (active) FontWeight.SemiBold else FontWeight.Normal,
                                    maxLines = 1,
                                    softWrap = false,
                                    modifier = Modifier.padding(horizontal = 11.dp, vertical = 6.dp)
                                )
                            }
                        }
                    }
                }

                if (provider == CloudAiProvider.AMD_TOKEN_FACTORY) {
                    Spacer(Modifier.height(8.dp))
                    Surface(
                        shape = RoundedCornerShape(10.dp),
                        color = MinimalPalette.Bg,
                        border = BorderStroke(0.6.dp, MinimalPalette.Hairline),
                        modifier = Modifier.fillMaxWidth()
                    ) {
                        Text(
                            text = "已自动配置：离线 OCR 提坐标 → 思考模型精排（极省每日 5 积分）· 分离 reasoning/content · 今日已调用 $todayCalls 次（北京时间 0 点重置）",
                            color = MinimalPalette.Muted,
                            fontSize = 11.sp,
                            lineHeight = 16.sp,
                            modifier = Modifier.padding(horizontal = 10.dp, vertical = 8.dp)
                        )
                    }
                }

                Spacer(Modifier.height(10.dp))

                OutlinedTextField(
                    value = apiKey,
                    onValueChange = { apiKey = it },
                    label = { Text("API Key（仅存本机，不上传不写代码）", color = MinimalPalette.Muted, fontSize = 12.sp) },
                    placeholder = { Text("粘贴你的 Bearer API Key，留空则纯离线", color = MinimalPalette.Subtle, fontSize = 12.sp) },
                    singleLine = true,
                    colors = OutlinedTextFieldDefaults.colors(
                        focusedTextColor = MinimalPalette.Ivory,
                        unfocusedTextColor = MinimalPalette.Ivory,
                        focusedBorderColor = MinimalPalette.Platinum,
                        unfocusedBorderColor = MinimalPalette.Hairline
                    ),
                    shape = RoundedCornerShape(12.dp),
                    modifier = Modifier.fillMaxWidth()
                )

                if (provider == CloudAiProvider.CUSTOM_OPENAI) {
                    Spacer(Modifier.height(8.dp))
                    OutlinedTextField(
                        value = endpoint,
                        onValueChange = { endpoint = it },
                        label = { Text("Base URL 或 /chat/completions 地址", color = MinimalPalette.Muted, fontSize = 12.sp) },
                        singleLine = true,
                        colors = OutlinedTextFieldDefaults.colors(
                            focusedTextColor = MinimalPalette.Ivory,
                            unfocusedTextColor = MinimalPalette.Ivory,
                            focusedBorderColor = MinimalPalette.Platinum,
                            unfocusedBorderColor = MinimalPalette.Hairline
                        ),
                        shape = RoundedCornerShape(12.dp),
                        modifier = Modifier.fillMaxWidth()
                    )
                    Spacer(Modifier.height(8.dp))
                    OutlinedTextField(
                        value = model,
                        onValueChange = { model = it },
                        label = { Text("模型名", color = MinimalPalette.Muted, fontSize = 12.sp) },
                        singleLine = true,
                        colors = OutlinedTextFieldDefaults.colors(
                            focusedTextColor = MinimalPalette.Ivory,
                            unfocusedTextColor = MinimalPalette.Ivory,
                            focusedBorderColor = MinimalPalette.Platinum,
                            unfocusedBorderColor = MinimalPalette.Hairline
                        ),
                        shape = RoundedCornerShape(12.dp),
                        modifier = Modifier.fillMaxWidth()
                    )
                }

                Spacer(Modifier.height(14.dp))

                Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    OutlinedButton(
                        modifier = Modifier.weight(1f).height(46.dp),
                        enabled = !isTesting && apiKey.isNotBlank(),
                        shape = RoundedCornerShape(12.dp),
                        contentPadding = PaddingValues(horizontal = 8.dp, vertical = 0.dp),
                        border = BorderStroke(0.8.dp, MinimalPalette.Hairline),
                        colors = ButtonDefaults.outlinedButtonColors(contentColor = MinimalPalette.Ivory),
                        onClick = {
                            isTesting = true
                            val cfg = CloudAiConfig(
                                provider = provider,
                                apiKey = apiKey.trim(),
                                endpoint = endpoint.trim().ifBlank { provider.defaultEndpoint },
                                model = model.trim().ifBlank { provider.defaultModel }
                            )
                            scope.launch {
                                val res = CloudVisionAi.testConnection(cfg, aiPrefs)
                                isTesting = false
                                res.onSuccess { reply -> onToast("连接成功（${cfg.model}）：$reply") }
                                    .onFailure { onToast("连接失败：${it.message ?: "请核对 Key"}") }
                            }
                        }
                    ) {
                        Text(if (isTesting) "测试中…" else "测试连接", fontSize = 13.sp, maxLines = 1, softWrap = false)
                    }
                    Button(
                        modifier = Modifier.weight(1.3f).height(46.dp),
                        shape = RoundedCornerShape(12.dp),
                        contentPadding = PaddingValues(horizontal = 8.dp, vertical = 0.dp),
                        colors = ButtonDefaults.buttonColors(containerColor = MinimalPalette.Ivory, contentColor = MinimalPalette.Ink),
                        onClick = {
                            val cfg = CloudAiConfig(
                                provider = provider,
                                apiKey = apiKey.trim(),
                                endpoint = endpoint.trim().ifBlank { provider.defaultEndpoint },
                                model = model.trim().ifBlank { provider.defaultModel }
                            )
                            onSave(cfg)
                        }
                    ) {
                        Text(
                            text = if (apiKey.isBlank()) "仅用离线引擎" else "保存并启用",
                            fontSize = 13.5.sp,
                            fontWeight = FontWeight.SemiBold,
                            maxLines = 1,
                            softWrap = false
                        )
                    }
                }
            }
        }
    }
}

/**
 * Saved Electronic Contract History dialog: reopen any past contract in 1 tap to view,
 * edit with AI for a new customer, or export Image / Vector PDF / Word / Excel.
 */
@Composable
fun ContractHistoryDialog(
    records: List<SavedContractRecord>,
    onOpenRecord: (SavedContractRecord) -> Unit,
    onDeleteRecord: (Long) -> Unit,
    onDismiss: () -> Unit
) {
    val fmt = remember { java.text.SimpleDateFormat("MM-dd HH:mm", java.util.Locale.CHINA) }

    Dialog(
        onDismissRequest = onDismiss,
        properties = DialogProperties(usePlatformDefaultWidth = false)
    ) {
        Surface(
            modifier = Modifier
                .fillMaxWidth(0.94f)
                .clip(RoundedCornerShape(24.dp))
                .border(0.8.dp, MinimalPalette.Hairline, RoundedCornerShape(24.dp)),
            color = MinimalPalette.Surface
        ) {
            Column(modifier = Modifier.padding(18.dp)) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Column(modifier = Modifier.weight(1f)) {
                        Text("历史电子合同", color = MinimalPalette.Ivory, fontSize = 17.sp, fontWeight = FontWeight.SemiBold)
                        Spacer(Modifier.height(2.dp))
                        Text("点任意记录直接打开复改或导图/PDF（自动留存最近30份）", color = MinimalPalette.Muted, fontSize = 11.5.sp)
                    }
                    IconButton(onClick = onDismiss) {
                        Icon(Icons.Default.Close, contentDescription = "关闭", tint = MinimalPalette.Muted)
                    }
                }

                Spacer(Modifier.height(12.dp))

                if (records.isEmpty()) {
                    Box(
                        modifier = Modifier
                            .fillMaxWidth()
                            .height(140.dp),
                        contentAlignment = Alignment.Center
                    ) {
                        Text("暂无历史电子合同，拍一张合同并点「识别转电子合同」后会自动保存", color = MinimalPalette.Muted, fontSize = 12.5.sp)
                    }
                } else {
                    Column(
                        modifier = Modifier
                            .fillMaxWidth()
                            .heightIn(max = 380.dp)
                            .verticalScroll(rememberScrollState()),
                        verticalArrangement = Arrangement.spacedBy(8.dp)
                    ) {
                        records.forEach { rec ->
                            Surface(
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .clip(RoundedCornerShape(14.dp))
                                    .clickable { onOpenRecord(rec) },
                                shape = RoundedCornerShape(14.dp),
                                color = MinimalPalette.SurfaceAlt,
                                border = BorderStroke(0.7.dp, MinimalPalette.Hairline)
                            ) {
                                Row(
                                    modifier = Modifier.padding(horizontal = 13.dp, vertical = 11.dp),
                                    verticalAlignment = Alignment.CenterVertically
                                ) {
                                    Column(modifier = Modifier.weight(1f)) {
                                        Text(
                                            text = rec.title,
                                            color = MinimalPalette.Ivory,
                                            fontSize = 14.sp,
                                            fontWeight = FontWeight.SemiBold,
                                            maxLines = 1,
                                            overflow = TextOverflow.Ellipsis
                                        )
                                        Spacer(Modifier.height(3.dp))
                                        Text(
                                            text = "${fmt.format(java.util.Date(rec.updatedAtMs))} · ${rec.engineLabel}",
                                            color = MinimalPalette.Muted,
                                            fontSize = 11.sp,
                                            maxLines = 1,
                                            overflow = TextOverflow.Ellipsis
                                        )
                                    }
                                    IconButton(
                                        modifier = Modifier.size(32.dp),
                                        onClick = { onDeleteRecord(rec.id) }
                                    ) {
                                        Icon(Icons.Default.Delete, contentDescription = "删除", tint = MinimalPalette.Subtle, modifier = Modifier.size(16.dp))
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}
