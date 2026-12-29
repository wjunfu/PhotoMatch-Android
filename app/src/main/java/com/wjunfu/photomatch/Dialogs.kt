package com.wjunfu.photomatch

import android.content.Context
import android.graphics.Bitmap
import android.net.Uri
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
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.AutoAwesome
import androidx.compose.material.icons.filled.Check
import androidx.compose.material.icons.filled.Close
import androidx.compose.material.icons.filled.Public
import androidx.compose.material.icons.filled.Search
import androidx.compose.material.icons.filled.Share
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.OutlinedTextFieldDefaults
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.layout.onSizeChanged
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.PasswordVisualTransformation
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.window.Dialog
import androidx.compose.ui.window.DialogProperties
import coil.compose.AsyncImage
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.roundToInt

object MinimalPalette {
    val Bg = Color(0xFF09090B)
    val Surface = Color(0xFF131316)
    val SurfaceAlt = Color(0xFF1B1B20)
    val Hairline = Color(0xFF27272E)
    val Ivory = Color(0xFFF4F4F5)
    val Ink = Color(0xFF09090B)
    val Muted = Color(0xFF8E8E98)
    val Subtle = Color(0xFF5A5A64)
    val Platinum = Color(0xFFD4D4DC)
    val ReadyDot = Color(0xFF34D399)
    val UpdateDot = Color(0xFFF59E0B)
}

private enum class DragHandle { NONE, TOP_LEFT, TOP_RIGHT, BOTTOM_LEFT, BOTTOM_RIGHT, MOVE }

@Composable
fun SubjectCropDialog(
    uri: Uri,
    initialCrop: NormalizedCropRect,
    engine: ImageEmbeddingEngine,
    onDismiss: () -> Unit,
    onConfirm: (NormalizedCropRect) -> Unit
) {
    var bitmap by remember(uri) { mutableStateOf<Bitmap?>(null) }
    var left by remember(uri) { mutableFloatStateOf(initialCrop.left) }
    var top by remember(uri) { mutableFloatStateOf(initialCrop.top) }
    var right by remember(uri) { mutableFloatStateOf(initialCrop.right) }
    var bottom by remember(uri) { mutableFloatStateOf(initialCrop.bottom) }
    var canvasSize by remember { mutableStateOf(IntSize.Zero) }
    var activeHandle by remember { mutableStateOf(DragHandle.NONE) }

    LaunchedEffect(uri) {
        bitmap = withContext(Dispatchers.IO) {
            engine.decodePreparedBitmap(uri, maxEdge = 960)
        }
    }

    DisposableEffect(uri) {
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
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Column(modifier = Modifier.weight(1f)) {
                        Text("框选目标主体", color = MinimalPalette.Ivory, fontSize = 17.sp, fontWeight = FontWeight.SemiBold)
                        Spacer(Modifier.height(2.dp))
                        Text("拖动四角微调，排除杂乱背景", color = MinimalPalette.Muted, fontSize = 12.sp)
                    }
                    IconButton(onClick = onDismiss) {
                        Icon(Icons.Default.Close, contentDescription = "关闭", tint = MinimalPalette.Muted)
                    }
                }

                Spacer(Modifier.height(14.dp))

                Box(
                    modifier = Modifier
                        .fillMaxWidth()
                        .heightIn(min = 220.dp, max = 420.dp)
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
                                            val tol = 0.11f
                                            activeHandle = when {
                                                abs(nx - left) < tol && abs(ny - top) < tol -> DragHandle.TOP_LEFT
                                                abs(nx - right) < tol && abs(ny - top) < tol -> DragHandle.TOP_RIGHT
                                                abs(nx - left) < tol && abs(ny - bottom) < tol -> DragHandle.BOTTOM_LEFT
                                                abs(nx - right) < tol && abs(ny - bottom) < tol -> DragHandle.BOTTOM_RIGHT
                                                nx in left..right && ny in top..bottom -> DragHandle.MOVE
                                                else -> DragHandle.NONE
                                            }
                                        },
                                        onDragEnd = { activeHandle = DragHandle.NONE },
                                        onDragCancel = { activeHandle = DragHandle.NONE }
                                    ) { change, dragAmount ->
                                        change.consume()
                                        val w = max(1, canvasSize.width).toFloat()
                                        val h = max(1, canvasSize.height).toFloat()
                                        val dx = dragAmount.x / w
                                        val dy = dragAmount.y / h
                                        val minBox = 0.12f
                                        when (activeHandle) {
                                            DragHandle.TOP_LEFT -> {
                                                left = (left + dx).coerceIn(0f, right - minBox)
                                                top = (top + dy).coerceIn(0f, bottom - minBox)
                                            }
                                            DragHandle.TOP_RIGHT -> {
                                                right = (right + dx).coerceIn(left + minBox, 1f)
                                                top = (top + dy).coerceIn(0f, bottom - minBox)
                                            }
                                            DragHandle.BOTTOM_LEFT -> {
                                                left = (left + dx).coerceIn(0f, right - minBox)
                                                bottom = (bottom + dy).coerceIn(top + minBox, 1f)
                                            }
                                            DragHandle.BOTTOM_RIGHT -> {
                                                right = (right + dx).coerceIn(left + minBox, 1f)
                                                bottom = (bottom + dy).coerceIn(top + minBox, 1f)
                                            }
                                            DragHandle.MOVE -> {
                                                val bw = right - left
                                                val bh = bottom - top
                                                val nl = (left + dx).coerceIn(0f, 1f - bw)
                                                val nt = (top + dy).coerceIn(0f, 1f - bh)
                                                left = nl; top = nt; right = nl + bw; bottom = nt + bh
                                            }
                                            DragHandle.NONE -> Unit
                                        }
                                    }
                                }
                        ) {
                            Image(
                                bitmap = bmp.asImageBitmap(),
                                contentDescription = "裁剪预览",
                                contentScale = ContentScale.FillBounds,
                                modifier = Modifier.fillMaxSize()
                            )
                            Canvas(modifier = Modifier.fillMaxSize()) {
                                val l = left * size.width
                                val t = top * size.height
                                val r = right * size.width
                                val b = bottom * size.height
                                val dim = Color(0xAA000000)

                                drawRect(dim, Offset(0f, 0f), Size(size.width, t))
                                drawRect(dim, Offset(0f, b), Size(size.width, size.height - b))
                                drawRect(dim, Offset(0f, t), Size(l, b - t))
                                drawRect(dim, Offset(r, t), Size(size.width - r, b - t))

                                // Ultra-clean white hairline box + Leica-style L corner brackets
                                drawRect(
                                    color = Color(0x88FFFFFF),
                                    topLeft = Offset(l, t),
                                    size = Size(r - l, b - t),
                                    style = Stroke(width = 1.dp.toPx())
                                )
                                val cornerLen = 18.dp.toPx().coerceAtMost((r - l) * 0.35f).coerceAtMost((b - t) * 0.35f)
                                val sw = 3.dp.toPx()
                                val white = MinimalPalette.Ivory
                                // Top-Left
                                drawLine(white, Offset(l, t), Offset(l + cornerLen, t), sw, StrokeCap.Round)
                                drawLine(white, Offset(l, t), Offset(l, t + cornerLen), sw, StrokeCap.Round)
                                // Top-Right
                                drawLine(white, Offset(r, t), Offset(r - cornerLen, t), sw, StrokeCap.Round)
                                drawLine(white, Offset(r, t), Offset(r, t + cornerLen), sw, StrokeCap.Round)
                                // Bottom-Left
                                drawLine(white, Offset(l, b), Offset(l + cornerLen, b), sw, StrokeCap.Round)
                                drawLine(white, Offset(l, b), Offset(l, b - cornerLen), sw, StrokeCap.Round)
                                // Bottom-Right
                                drawLine(white, Offset(r, b), Offset(r - cornerLen, b), sw, StrokeCap.Round)
                                drawLine(white, Offset(r, b), Offset(r, b - cornerLen), sw, StrokeCap.Round)
                            }
                        }
                    }
                }

                Spacer(Modifier.height(14.dp))
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(10.dp)
                ) {
                    OutlinedButton(
                        modifier = Modifier.weight(1f).height(44.dp),
                        shape = RoundedCornerShape(12.dp),
                        contentPadding = PaddingValues(horizontal = 10.dp, vertical = 0.dp),
                        border = BorderStroke(0.8.dp, MinimalPalette.Hairline),
                        colors = ButtonDefaults.outlinedButtonColors(contentColor = MinimalPalette.Platinum),
                        onClick = { left = 0f; top = 0f; right = 1f; bottom = 1f }
                    ) {
                        Text("全图", fontSize = 13.sp, maxLines = 1, softWrap = false, overflow = TextOverflow.Ellipsis)
                    }
                    OutlinedButton(
                        modifier = Modifier.weight(1f).height(44.dp),
                        shape = RoundedCornerShape(12.dp),
                        contentPadding = PaddingValues(horizontal = 10.dp, vertical = 0.dp),
                        border = BorderStroke(0.8.dp, MinimalPalette.Hairline),
                        colors = ButtonDefaults.outlinedButtonColors(contentColor = MinimalPalette.Platinum),
                        onClick = { left = 0.15f; top = 0.15f; right = 0.85f; bottom = 0.85f }
                    ) {
                        Text("居中 70%", fontSize = 13.sp, maxLines = 1, softWrap = false, overflow = TextOverflow.Ellipsis)
                    }
                }
                Spacer(Modifier.height(10.dp))
                Button(
                    modifier = Modifier.fillMaxWidth().height(50.dp),
                    shape = RoundedCornerShape(14.dp),
                    contentPadding = PaddingValues(horizontal = 12.dp, vertical = 0.dp),
                    colors = ButtonDefaults.buttonColors(
                        containerColor = MinimalPalette.Ivory,
                        contentColor = MinimalPalette.Ink
                    ),
                    onClick = { onConfirm(NormalizedCropRect(left, top, right, bottom).normalized()) }
                ) {
                    Text("确认框选并搜图", fontSize = 15.sp, fontWeight = FontWeight.SemiBold, maxLines = 1, softWrap = false, overflow = TextOverflow.Ellipsis)
                }
            }
        }
    }
}

@Composable
fun FolderSelectionDialog(
    deviceBuckets: List<BucketSummary>,
    currentSelection: Set<String>,
    onDismiss: () -> Unit,
    onSaveAndSync: (Set<String>) -> Unit
) {
    var chosen by remember(currentSelection, deviceBuckets) {
        mutableStateOf(currentSelection)
    }
    val totalPhotos = deviceBuckets.sumOf { it.count }
    val selectedPhotos = if (chosen.isEmpty()) {
        totalPhotos
    } else {
        deviceBuckets.filter { it.name in chosen }.sumOf { it.count }
    }

    Dialog(
        onDismissRequest = onDismiss,
        properties = DialogProperties(usePlatformDefaultWidth = false)
    ) {
        Surface(
            modifier = Modifier
                .fillMaxWidth(0.92f)
                .clip(RoundedCornerShape(24.dp))
                .border(0.8.dp, MinimalPalette.Hairline, RoundedCornerShape(24.dp)),
            color = MinimalPalette.Surface
        ) {
            Column(modifier = Modifier.padding(18.dp)) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Column(modifier = Modifier.weight(1f)) {
                        Text("索引范围", color = MinimalPalette.Ivory, fontSize = 17.sp, fontWeight = FontWeight.SemiBold)
                        Spacer(Modifier.height(2.dp))
                        Text("仅勾选常用产品目录，索引更快更精准", color = MinimalPalette.Muted, fontSize = 12.sp)
                    }
                    IconButton(onClick = onDismiss) {
                        Icon(Icons.Default.Close, contentDescription = "关闭", tint = MinimalPalette.Muted)
                    }
                }

                Spacer(Modifier.height(12.dp))

                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    MinimalChipPill(
                        label = "全部相册 · $totalPhotos",
                        selected = chosen.isEmpty(),
                        onClick = { chosen = emptySet() }
                    )
                    MinimalChipPill(
                        label = "排除截屏",
                        selected = false,
                        onClick = {
                            chosen = deviceBuckets
                                .filterNot { it.name.contains("screenshot", ignoreCase = true) || it.name.contains("截屏") }
                                .map { it.name }
                                .toSet()
                        }
                    )
                }

                Spacer(Modifier.height(12.dp))
                HorizontalDivider(color = MinimalPalette.Hairline, thickness = 0.6.dp)

                LazyColumn(
                    modifier = Modifier
                        .fillMaxWidth()
                        .heightIn(max = 310.dp)
                ) {
                    items(deviceBuckets, key = { it.name }) { bucket ->
                        val checked = bucket.name in chosen
                        Row(
                            modifier = Modifier
                                .fillMaxWidth()
                                .clickable {
                                    chosen = if (checked) chosen - bucket.name else chosen + bucket.name
                                }
                                .padding(vertical = 12.dp),
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Box(
                                modifier = Modifier
                                    .size(20.dp)
                                    .clip(CircleShape)
                                    .background(if (checked) MinimalPalette.Ivory else Color.Transparent)
                                    .border(
                                        width = 1.2.dp,
                                        color = if (checked) MinimalPalette.Ivory else MinimalPalette.Subtle,
                                        shape = CircleShape
                                    ),
                                contentAlignment = Alignment.Center
                            ) {
                                if (checked) {
                                    Icon(
                                        Icons.Default.Check,
                                        contentDescription = null,
                                        tint = MinimalPalette.Ink,
                                        modifier = Modifier.size(13.dp)
                                    )
                                }
                            }
                            Spacer(Modifier.width(12.dp))
                            Text(
                                text = bucket.name,
                                color = if (checked || chosen.isEmpty()) MinimalPalette.Ivory else MinimalPalette.Muted,
                                fontSize = 14.sp,
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis,
                                modifier = Modifier.weight(1f)
                            )
                            Text(
                                text = "${bucket.count}",
                                color = MinimalPalette.Muted,
                                fontSize = 13.sp
                            )
                        }
                        HorizontalDivider(color = Color(0xFF1D1D22), thickness = 0.5.dp)
                    }
                }

                Spacer(Modifier.height(14.dp))
                Button(
                    modifier = Modifier.fillMaxWidth().height(50.dp),
                    shape = RoundedCornerShape(14.dp),
                    contentPadding = PaddingValues(horizontal = 12.dp, vertical = 0.dp),
                    colors = ButtonDefaults.buttonColors(
                        containerColor = MinimalPalette.Ivory,
                        contentColor = MinimalPalette.Ink
                    ),
                    onClick = { onSaveAndSync(chosen) }
                ) {
                    val scopeText = if (chosen.isEmpty()) "全部 $totalPhotos 张" else "${chosen.size} 个目录 · $selectedPhotos 张"
                    Text("确认并更新 · $scopeText", fontSize = 14.sp, fontWeight = FontWeight.SemiBold, maxLines = 1, softWrap = false, overflow = TextOverflow.Ellipsis)
                }
            }
        }
    }
}

@Composable
fun MinimalChipPill(
    label: String,
    selected: Boolean,
    onClick: () -> Unit
) {
    Surface(
        modifier = Modifier
            .clip(RoundedCornerShape(100.dp))
            .clickable(onClick = onClick),
        shape = RoundedCornerShape(100.dp),
        color = if (selected) MinimalPalette.Ivory else MinimalPalette.SurfaceAlt,
        border = if (selected) null else BorderStroke(0.8.dp, MinimalPalette.Hairline)
    ) {
        Text(
            text = label,
            color = if (selected) MinimalPalette.Ink else MinimalPalette.Platinum,
            fontSize = 12.sp,
            fontWeight = if (selected) FontWeight.SemiBold else FontWeight.Normal,
            maxLines = 1,
            softWrap = false,
            modifier = Modifier.padding(horizontal = 14.dp, vertical = 7.dp)
        )
    }
}

@Composable
fun UpdateDialog(
    update: ReleaseUpdate,
    isDownloading: Boolean,
    downloadProgress: Float,
    errorText: String?,
    onDismiss: () -> Unit,
    onStartUpdate: () -> Unit
) {
    Dialog(onDismissRequest = { if (!isDownloading) onDismiss() }) {
        Surface(
            modifier = Modifier
                .fillMaxWidth()
                .clip(RoundedCornerShape(24.dp))
                .border(0.8.dp, MinimalPalette.Hairline, RoundedCornerShape(24.dp)),
            color = MinimalPalette.Surface
        ) {
            Column(modifier = Modifier.padding(20.dp)) {
                Text("发现新版本 ${update.versionTag}", color = MinimalPalette.Ivory, fontSize = 18.sp, fontWeight = FontWeight.SemiBold)
                Spacer(Modifier.height(6.dp))
                val sizeMb = if (update.apkSizeBytes > 0) {
                    String.format(" · %.1f MB", update.apkSizeBytes / (1024f * 1024f))
                } else ""
                Text(
                    text = "v${BuildConfig.VERSION_NAME} → ${update.versionTag}$sizeMb · 应用内直接下载安装",
                    color = MinimalPalette.Muted,
                    fontSize = 12.sp
                )
                if (update.notes.isNotBlank()) {
                    Spacer(Modifier.height(12.dp))
                    Text(
                        text = update.notes.take(420),
                        color = MinimalPalette.Platinum,
                        fontSize = 13.sp,
                        lineHeight = 19.sp
                    )
                }
                if (isDownloading) {
                    Spacer(Modifier.height(16.dp))
                    Text(
                        text = "正在后台下载  ${(downloadProgress * 100).roundToInt()}%",
                        color = MinimalPalette.Ivory,
                        fontSize = 12.sp
                    )
                    Spacer(Modifier.height(8.dp))
                    LinearProgressIndicator(
                        progress = { downloadProgress },
                        color = MinimalPalette.Ivory,
                        trackColor = MinimalPalette.SurfaceAlt,
                        modifier = Modifier.fillMaxWidth().height(4.dp).clip(RoundedCornerShape(4.dp))
                    )
                }
                errorText?.let {
                    Spacer(Modifier.height(10.dp))
                    Text(it, color = Color(0xFFFCA5A5), fontSize = 12.sp)
                }
                Spacer(Modifier.height(18.dp))
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.End
                ) {
                    if (!isDownloading) {
                        TextButton(onClick = onDismiss) {
                            Text("稍后", color = MinimalPalette.Muted)
                        }
                        Spacer(Modifier.width(8.dp))
                        Button(
                            shape = RoundedCornerShape(12.dp),
                            colors = ButtonDefaults.buttonColors(
                                containerColor = MinimalPalette.Ivory,
                                contentColor = MinimalPalette.Ink
                            ),
                            onClick = onStartUpdate
                        ) {
                            Text("立即更新", fontWeight = FontWeight.SemiBold)
                        }
                    }
                }
            }
        }
    }
}

@Composable
fun MatchPreviewDialog(
    match: SearchMatch,
    onDismiss: () -> Unit,
    onSearchWithThis: () -> Unit,
    onWebSource: (() -> Unit)? = null,
    onShare: () -> Unit
) {
    val pct = (match.score * 100f).roundToInt().coerceIn(0, 100)
    val semPct = (match.semanticScore * 100f).roundToInt().coerceIn(0, 100)
    val sigPct = if (match.siglipScore >= 0f) (match.siglipScore * 100f).roundToInt().coerceIn(0, 100) else -1
    val shapePct = if (match.shapeScore >= 0f) (match.shapeScore * 100f).roundToInt().coerceIn(0, 100) else -1
    val colPct = (match.colorScore * 100f).roundToInt().coerceIn(0, 100)
    val locPct = if (match.localScore >= 0f) (match.localScore * 100f).roundToInt().coerceIn(0, 100) else -1
    val geoPct = if (match.geometryScore >= 0f) (match.geometryScore * 100f).roundToInt().coerceIn(0, 100) else -1
    val zoomPct = if (match.zoomVerifyScore >= 0f) (match.zoomVerifyScore * 100f).roundToInt().coerceIn(0, 100) else -1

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
            Column(modifier = Modifier.padding(16.dp)) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Column(modifier = Modifier.weight(1f)) {
                        Text(
                            text = "匹配度 $pct%  ·  ${match.photo.bucketName}",
                            color = MinimalPalette.Ivory,
                            fontSize = 16.sp,
                            fontWeight = FontWeight.SemiBold,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis
                        )
                        Spacer(Modifier.height(2.dp))
                        val shapeSuffix = if (shapePct >= 0) " · 轮廓 $shapePct%" else ""
                        val sigSuffix = if (sigPct >= 0) " · 跨画风 $sigPct%" else ""
                        val detailLine = when {
                            zoomPct >= 0 && locPct >= 0 -> "外形 $locPct%$shapeSuffix · 贴脸 $zoomPct%"
                            locPct >= 0 && geoPct >= 0 -> "外形 $locPct%$shapeSuffix · 结构 $geoPct%"
                            locPct >= 0 -> "外形 $locPct%$shapeSuffix$sigSuffix"
                            else -> "外形 $semPct%$shapeSuffix$sigSuffix"
                        }
                        Text(
                            text = detailLine,
                            color = MinimalPalette.Muted,
                            fontSize = 12.sp,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis
                        )
                    }
                    IconButton(onClick = onDismiss) {
                        Icon(Icons.Default.Close, contentDescription = "关闭", tint = MinimalPalette.Muted)
                    }
                }

                if (match.aiVerdict != null) {
                    Spacer(Modifier.height(8.dp))
                    Surface(
                        modifier = Modifier.fillMaxWidth(),
                        shape = RoundedCornerShape(12.dp),
                        color = Color(0xFF1F1C14),
                        border = BorderStroke(0.7.dp, Color(0x66F59E0B))
                    ) {
                        Row(
                            modifier = Modifier.padding(horizontal = 10.dp, vertical = 7.dp),
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Icon(Icons.Default.AutoAwesome, contentDescription = null, tint = Color(0xFFFBBF24), modifier = Modifier.size(14.dp))
                            Spacer(Modifier.width(6.dp))
                            val aiText = buildString {
                                append("AI 终审「${match.aiVerdict}」")
                                if (match.aiConfidence > 0) append(" ${match.aiConfidence}%")
                                if (!match.aiReason.isNullOrBlank()) append(" · ${match.aiReason}")
                            }
                            Text(aiText, color = Color(0xFFFEF3C7), fontSize = 11.5.sp, maxLines = 2, overflow = TextOverflow.Ellipsis)
                        }
                    }
                }

                Spacer(Modifier.height(10.dp))
                AsyncImage(
                    model = Uri.parse(match.photo.uri),
                    contentDescription = match.photo.displayName,
                    contentScale = ContentScale.Fit,
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(340.dp)
                        .clip(RoundedCornerShape(16.dp))
                        .background(Color.Black)
                )

                Spacer(Modifier.height(12.dp))
                Text(match.photo.displayName, color = MinimalPalette.Platinum, fontSize = 13.sp, maxLines = 1, overflow = TextOverflow.Ellipsis)
                if (match.photo.relativePath.isNotBlank()) {
                    Spacer(Modifier.height(2.dp))
                    Text(match.photo.relativePath, color = MinimalPalette.Muted, fontSize = 11.sp, maxLines = 1, overflow = TextOverflow.Ellipsis)
                }

                Spacer(Modifier.height(14.dp))
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    OutlinedButton(
                        onClick = onSearchWithThis,
                        modifier = Modifier.weight(1f).height(46.dp),
                        shape = RoundedCornerShape(13.dp),
                        contentPadding = PaddingValues(horizontal = 8.dp, vertical = 0.dp),
                        border = BorderStroke(0.8.dp, MinimalPalette.Hairline),
                        colors = ButtonDefaults.outlinedButtonColors(contentColor = MinimalPalette.Ivory)
                    ) {
                        Icon(Icons.Default.Search, contentDescription = null, modifier = Modifier.size(15.dp))
                        Spacer(Modifier.width(4.dp))
                        Text("搜本地", fontSize = 13.sp, maxLines = 1, softWrap = false, overflow = TextOverflow.Ellipsis)
                    }
                    if (onWebSource != null) {
                        OutlinedButton(
                            onClick = onWebSource,
                            modifier = Modifier.weight(1f).height(46.dp),
                            shape = RoundedCornerShape(13.dp),
                            contentPadding = PaddingValues(horizontal = 8.dp, vertical = 0.dp),
                            border = BorderStroke(0.8.dp, MinimalPalette.Hairline),
                            colors = ButtonDefaults.outlinedButtonColors(contentColor = MinimalPalette.Ivory)
                        ) {
                            Icon(Icons.Default.Public, contentDescription = null, modifier = Modifier.size(15.dp))
                            Spacer(Modifier.width(4.dp))
                            Text("全网找款", fontSize = 13.sp, maxLines = 1, softWrap = false, overflow = TextOverflow.Ellipsis)
                        }
                    }
                    Button(
                        onClick = onShare,
                        modifier = Modifier.weight(1f).height(46.dp),
                        shape = RoundedCornerShape(13.dp),
                        contentPadding = PaddingValues(horizontal = 8.dp, vertical = 0.dp),
                        colors = ButtonDefaults.buttonColors(
                            containerColor = MinimalPalette.Ivory,
                            contentColor = MinimalPalette.Ink
                        )
                    ) {
                        Icon(Icons.Default.Share, contentDescription = null, modifier = Modifier.size(15.dp))
                        Spacer(Modifier.width(4.dp))
                        Text("发微信", fontSize = 13.sp, fontWeight = FontWeight.SemiBold, maxLines = 1, softWrap = false, overflow = TextOverflow.Ellipsis)
                    }
                }
            }
        }
    }
}

/**
 * Independent free Vision AI configuration dialog for Photo Search「AI 十六宫格视觉终审」
 * and「AI 找款词」so it never disturbs the Scanner's AMD Token Factory configuration.
 */
@Composable
fun VisionJudgeSettingsDialog(
    context: Context,
    onDismiss: () -> Unit,
    onSavedAndRun: () -> Unit,
    onToast: (String) -> Unit
) {
    val prefs = remember { VisionJudgePrefs(context) }
    val initial = remember { prefs.load() }
    val visionProviders = remember { CloudAiProvider.entries.filter { it.supportsVision } }

    var provider by remember { mutableStateOf(initial.provider.takeIf { it.supportsVision } ?: CloudAiProvider.ZHIPU_FREE) }
    var apiKey by remember { mutableStateOf(initial.apiKey) }
    var endpoint by remember { mutableStateOf(initial.endpoint.ifBlank { provider.defaultEndpoint }) }
    var model by remember { mutableStateOf(initial.model.ifBlank { provider.defaultModel }) }

    Dialog(
        onDismissRequest = onDismiss,
        properties = DialogProperties(usePlatformDefaultWidth = false)
    ) {
        Surface(
            modifier = Modifier
                .fillMaxWidth(0.93f)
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
                        Text("AI 视觉终审引擎", color = MinimalPalette.Ivory, fontSize = 17.sp, fontWeight = FontWeight.SemiBold)
                        Spacer(Modifier.height(2.dp))
                        Text("1 次拼图看 16 张候选，专拎暗光/侧拍/杂乱实拍同款", color = MinimalPalette.Muted, fontSize = 11.5.sp)
                    }
                    IconButton(onClick = onDismiss) {
                        Icon(Icons.Default.Close, contentDescription = "关闭", tint = MinimalPalette.Muted)
                    }
                }

                Spacer(Modifier.height(12.dp))
                visionProviders.forEach { p ->
                    val active = provider == p
                    Surface(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(bottom = 7.dp)
                            .clip(RoundedCornerShape(12.dp))
                            .clickable {
                                provider = p
                                endpoint = p.defaultEndpoint
                                model = p.defaultModel
                            },
                        shape = RoundedCornerShape(12.dp),
                        color = if (active) MinimalPalette.SurfaceAlt else MinimalPalette.Bg,
                        border = BorderStroke(if (active) 1.1.dp else 0.6.dp, if (active) MinimalPalette.Ivory else MinimalPalette.Hairline)
                    ) {
                        Row(
                            modifier = Modifier.padding(horizontal = 12.dp, vertical = 10.dp),
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Column(modifier = Modifier.weight(1f)) {
                                Text(p.displayName, color = MinimalPalette.Ivory, fontSize = 13.sp, fontWeight = FontWeight.Medium)
                                Text("${p.badge} · ${p.keyUrlHint}", color = MinimalPalette.Muted, fontSize = 11.sp, maxLines = 1, overflow = TextOverflow.Ellipsis)
                            }
                            if (active) {
                                Icon(Icons.Default.Check, contentDescription = null, tint = MinimalPalette.Ivory, modifier = Modifier.size(16.dp))
                            }
                        }
                    }
                }

                Spacer(Modifier.height(8.dp))
                OutlinedTextField(
                    value = apiKey,
                    onValueChange = { apiKey = it },
                    label = { Text("免费视觉模型 API Key（仅存本机）", fontSize = 12.sp) },
                    singleLine = true,
                    visualTransformation = PasswordVisualTransformation(),
                    colors = OutlinedTextFieldDefaults.colors(
                        focusedBorderColor = MinimalPalette.Ivory,
                        unfocusedBorderColor = MinimalPalette.Hairline,
                        focusedTextColor = MinimalPalette.Ivory,
                        unfocusedTextColor = MinimalPalette.Ivory,
                        focusedLabelColor = MinimalPalette.Platinum,
                        unfocusedLabelColor = MinimalPalette.Muted
                    ),
                    modifier = Modifier.fillMaxWidth()
                )

                if (provider == CloudAiProvider.CUSTOM_OPENAI) {
                    Spacer(Modifier.height(8.dp))
                    OutlinedTextField(
                        value = endpoint,
                        onValueChange = { endpoint = it },
                        label = { Text("Base URL / Endpoint", fontSize = 12.sp) },
                        singleLine = true,
                        colors = OutlinedTextFieldDefaults.colors(
                            focusedBorderColor = MinimalPalette.Ivory,
                            unfocusedBorderColor = MinimalPalette.Hairline,
                            focusedTextColor = MinimalPalette.Ivory,
                            unfocusedTextColor = MinimalPalette.Ivory
                        ),
                        modifier = Modifier.fillMaxWidth()
                    )
                    Spacer(Modifier.height(8.dp))
                    OutlinedTextField(
                        value = model,
                        onValueChange = { model = it },
                        label = { Text("视觉模型名称", fontSize = 12.sp) },
                        singleLine = true,
                        colors = OutlinedTextFieldDefaults.colors(
                            focusedBorderColor = MinimalPalette.Ivory,
                            unfocusedBorderColor = MinimalPalette.Hairline,
                            focusedTextColor = MinimalPalette.Ivory,
                            unfocusedTextColor = MinimalPalette.Ivory
                        ),
                        modifier = Modifier.fillMaxWidth()
                    )
                }

                Spacer(Modifier.height(14.dp))
                Text(
                    text = "注：独立保存，不会影响扫描王里已配置好的 AMD 免费思考模型。",
                    color = MinimalPalette.Subtle,
                    fontSize = 11.sp
                )

                Spacer(Modifier.height(14.dp))
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(10.dp)
                ) {
                    OutlinedButton(
                        onClick = onDismiss,
                        modifier = Modifier.weight(0.75f).height(46.dp),
                        shape = RoundedCornerShape(13.dp),
                        border = BorderStroke(0.8.dp, MinimalPalette.Hairline),
                        colors = ButtonDefaults.outlinedButtonColors(contentColor = MinimalPalette.Platinum)
                    ) {
                        Text("取消", fontSize = 13.sp)
                    }
                    Button(
                        onClick = {
                            if (apiKey.trim().isEmpty()) {
                                onToast("请先粘贴 API Key")
                                return@Button
                            }
                            prefs.save(
                                CloudAiConfig(
                                    provider = provider,
                                    apiKey = apiKey.trim(),
                                    endpoint = endpoint.trim().ifBlank { provider.defaultEndpoint },
                                    model = model.trim().ifBlank { provider.defaultModel }
                                )
                            )
                            onToast("已保存视觉终审引擎")
                            onSavedAndRun()
                        },
                        modifier = Modifier.weight(1.25f).height(46.dp),
                        shape = RoundedCornerShape(13.dp),
                        colors = ButtonDefaults.buttonColors(
                            containerColor = MinimalPalette.Ivory,
                            contentColor = MinimalPalette.Ink
                        )
                    ) {
                        Text("保存并开始终审", fontSize = 13.5.sp, fontWeight = FontWeight.SemiBold, maxLines = 1, softWrap = false)
                    }
                }
            }
        }
    }
}
