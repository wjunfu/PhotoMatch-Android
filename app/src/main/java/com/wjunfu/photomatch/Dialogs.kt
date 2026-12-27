package com.wjunfu.photomatch

import android.graphics.Bitmap
import android.net.Uri
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.detectDragGestures
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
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
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Close
import androidx.compose.material.icons.filled.Crop
import androidx.compose.material.icons.filled.FolderOpen
import androidx.compose.material.icons.filled.Search
import androidx.compose.material.icons.filled.Share
import androidx.compose.material.icons.filled.SystemUpdate
import androidx.compose.material3.Button
import androidx.compose.material3.Checkbox
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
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
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.layout.onSizeChanged
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.dp
import androidx.compose.ui.window.Dialog
import androidx.compose.ui.window.DialogProperties
import coil.compose.AsyncImage
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.roundToInt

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
                .fillMaxWidth(0.95f)
                .clip(RoundedCornerShape(16.dp)),
            color = MaterialTheme.colorScheme.surface
        ) {
            Column(modifier = Modifier.padding(14.dp)) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Icon(Icons.Default.Crop, contentDescription = null, tint = MaterialTheme.colorScheme.primary)
                    Spacer(Modifier.width(8.dp))
                    Text(
                        text = "框选目标商品（排除背景干扰）",
                        fontWeight = FontWeight.Bold,
                        modifier = Modifier.weight(1f)
                    )
                    IconButton(onClick = onDismiss) {
                        Icon(Icons.Default.Close, contentDescription = "关闭")
                    }
                }

                Text(
                    text = "拖动四个蓝点调整选框，或按住框内拖动位置",
                    style = MaterialTheme.typography.bodySmall,
                    color = Color(0xFF94A3B8)
                )
                Spacer(Modifier.height(10.dp))

                Box(
                    modifier = Modifier
                        .fillMaxWidth()
                        .heightIn(min = 220.dp, max = 420.dp)
                        .clip(RoundedCornerShape(12.dp))
                        .background(Color.Black),
                    contentAlignment = Alignment.Center
                ) {
                    val bmp = bitmap
                    if (bmp == null) {
                        CircularProgressIndicator()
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
                                            val tol = 0.10f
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
                                                left = nl
                                                top = nt
                                                right = nl + bw
                                                bottom = nt + bh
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
                                val dim = Color(0x99000000)

                                // Dimmed regions outside the crop box
                                drawRect(dim, Offset(0f, 0f), Size(size.width, t))
                                drawRect(dim, Offset(0f, b), Size(size.width, size.height - b))
                                drawRect(dim, Offset(0f, t), Size(l, b - t))
                                drawRect(dim, Offset(r, t), Size(size.width - r, b - t))

                                // Bright border + 4 corner handles
                                val accent = Color(0xFF38BDF8)
                                drawRect(
                                    color = accent,
                                    topLeft = Offset(l, t),
                                    size = Size(r - l, b - t),
                                    style = Stroke(width = 3.dp.toPx())
                                )
                                val radius = 9.dp.toPx()
                                listOf(Offset(l, t), Offset(r, t), Offset(l, b), Offset(r, b)).forEach { pt ->
                                    drawCircle(color = accent, radius = radius, center = pt)
                                    drawCircle(color = Color.White, radius = radius * 0.45f, center = pt)
                                }
                            }
                        }
                    }
                }

                Spacer(Modifier.height(10.dp))
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    OutlinedButton(
                        modifier = Modifier.weight(1f),
                        onClick = {
                            left = 0f; top = 0f; right = 1f; bottom = 1f
                        }
                    ) {
                        Text("全图")
                    }
                    OutlinedButton(
                        modifier = Modifier.weight(1f),
                        onClick = {
                            left = 0.15f; top = 0.15f; right = 0.85f; bottom = 0.85f
                        }
                    ) {
                        Text("居中 70%")
                    }
                }
                Spacer(Modifier.height(8.dp))
                Button(
                    modifier = Modifier.fillMaxWidth(),
                    onClick = { onConfirm(NormalizedCropRect(left, top, right, bottom).normalized()) }
                ) {
                    Icon(Icons.Default.Search, contentDescription = null, modifier = Modifier.size(18.dp))
                    Spacer(Modifier.width(6.dp))
                    Text("确认框选并精准搜图")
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
                .fillMaxWidth(0.94f)
                .clip(RoundedCornerShape(16.dp)),
            color = MaterialTheme.colorScheme.surface
        ) {
            Column(modifier = Modifier.padding(16.dp)) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Icon(Icons.Default.FolderOpen, contentDescription = null, tint = MaterialTheme.colorScheme.primary)
                    Spacer(Modifier.width(8.dp))
                    Text("选择要索引的相册文件夹", fontWeight = FontWeight.Bold, modifier = Modifier.weight(1f))
                    IconButton(onClick = onDismiss) {
                        Icon(Icons.Default.Close, contentDescription = "关闭")
                    }
                }
                Text(
                    text = "只勾选产品图/常用文件夹可提速 5 倍，避开几千张无关聊天截图。不勾选任何项 = 索引全部相册。",
                    style = MaterialTheme.typography.bodySmall,
                    color = Color(0xFF94A3B8)
                )
                Spacer(Modifier.height(10.dp))

                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    TextButton(onClick = { chosen = emptySet() }) {
                        Text("全部相册 ($totalPhotos)")
                    }
                    TextButton(onClick = {
                        // Quick preset: pick top 3 folders except Screenshots if present
                        val smart = deviceBuckets
                            .filterNot { it.name.contains("screenshot", ignoreCase = true) || it.name.contains("截屏") }
                            .take(3)
                            .map { it.name }
                            .toSet()
                        chosen = smart
                    }) {
                        Text("智能选常用目录")
                    }
                }

                LazyColumn(
                    modifier = Modifier
                        .fillMaxWidth()
                        .heightIn(max = 320.dp)
                ) {
                    items(deviceBuckets, key = { it.name }) { bucket ->
                        val checked = bucket.name in chosen
                        Row(
                            modifier = Modifier
                                .fillMaxWidth()
                                .clickable {
                                    chosen = if (checked) chosen - bucket.name else chosen + bucket.name
                                }
                                .padding(vertical = 6.dp),
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Checkbox(
                                checked = checked,
                                onCheckedChange = { isChecked ->
                                    chosen = if (isChecked) chosen + bucket.name else chosen - bucket.name
                                }
                            )
                            Spacer(Modifier.width(6.dp))
                            Text(bucket.name, modifier = Modifier.weight(1f))
                            Text(
                                text = "${bucket.count} 张",
                                style = MaterialTheme.typography.labelMedium,
                                color = MaterialTheme.colorScheme.primary
                            )
                        }
                    }
                }

                Spacer(Modifier.height(12.dp))
                Button(
                    modifier = Modifier.fillMaxWidth(),
                    onClick = { onSaveAndSync(chosen) }
                ) {
                    val scopeText = if (chosen.isEmpty()) "全部 $totalPhotos 张" else "已选 ${chosen.size} 个目录 ($selectedPhotos 张)"
                    Text("保存并开始索引 · $scopeText")
                }
            }
        }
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
                .clip(RoundedCornerShape(16.dp)),
            color = MaterialTheme.colorScheme.surface
        ) {
            Column(modifier = Modifier.padding(18.dp)) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Icon(Icons.Default.SystemUpdate, contentDescription = null, tint = MaterialTheme.colorScheme.primary)
                    Spacer(Modifier.width(8.dp))
                    Text("发现新版本 ${update.versionTag}", fontWeight = FontWeight.Bold)
                }
                Spacer(Modifier.height(8.dp))
                val sizeMb = if (update.apkSizeBytes > 0) {
                    String.format("%.1f MB", update.apkSizeBytes / (1024f * 1024f))
                } else {
                    ""
                }
                Text(
                    text = "当前版本 v${BuildConfig.VERSION_NAME} → 最新 ${update.versionTag} $sizeMb\n原地升级保留所有本地照片索引，无需手动去浏览器下载。",
                    style = MaterialTheme.typography.bodySmall,
                    color = Color(0xFF94A3B8)
                )
                if (update.notes.isNotBlank()) {
                    Spacer(Modifier.height(8.dp))
                    Text(
                        text = update.notes.take(400),
                        style = MaterialTheme.typography.bodySmall
                    )
                }
                if (isDownloading) {
                    Spacer(Modifier.height(12.dp))
                    Text("正在后台下载更新：${(downloadProgress * 100).roundToInt()}%", style = MaterialTheme.typography.labelMedium)
                    Spacer(Modifier.height(6.dp))
                    LinearProgressIndicator(
                        progress = { downloadProgress },
                        modifier = Modifier.fillMaxWidth()
                    )
                }
                errorText?.let {
                    Spacer(Modifier.height(8.dp))
                    Text(it, color = MaterialTheme.colorScheme.error, style = MaterialTheme.typography.bodySmall)
                }
                Spacer(Modifier.height(14.dp))
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.End
                ) {
                    if (!isDownloading) {
                        TextButton(onClick = onDismiss) { Text("稍后") }
                        Spacer(Modifier.width(8.dp))
                        Button(onClick = onStartUpdate) { Text("一键下载安装") }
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
    onShare: () -> Unit
) {
    val pct = (match.score * 100f).roundToInt().coerceIn(0, 100)
    val semPct = (match.semanticScore * 100f).roundToInt().coerceIn(0, 100)
    val colPct = (match.colorScore * 100f).roundToInt().coerceIn(0, 100)

    Dialog(
        onDismissRequest = onDismiss,
        properties = DialogProperties(usePlatformDefaultWidth = false)
    ) {
        Surface(
            modifier = Modifier
                .fillMaxWidth(0.94f)
                .clip(RoundedCornerShape(16.dp)),
            color = MaterialTheme.colorScheme.surface
        ) {
            Column(modifier = Modifier.padding(14.dp)) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Text(
                        text = "综合 $pct% · ${match.photo.bucketName}",
                        fontWeight = FontWeight.Bold,
                        modifier = Modifier.weight(1f)
                    )
                    IconButton(onClick = onDismiss) {
                        Icon(Icons.Default.Close, contentDescription = "关闭")
                    }
                }
                Text(
                    text = "款式语义 $semPct%  ·  颜色接近度 $colPct%",
                    style = MaterialTheme.typography.labelSmall,
                    color = MaterialTheme.colorScheme.primary
                )
                Spacer(Modifier.height(8.dp))
                AsyncImage(
                    model = Uri.parse(match.photo.uri),
                    contentDescription = match.photo.displayName,
                    contentScale = ContentScale.Fit,
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(350.dp)
                        .clip(RoundedCornerShape(12.dp))
                        .background(Color.Black)
                )
                Spacer(Modifier.height(10.dp))
                Text(
                    text = "文件名：${match.photo.displayName}",
                    style = MaterialTheme.typography.bodySmall
                )
                if (match.photo.relativePath.isNotBlank()) {
                    Text(
                        text = "路径：${match.photo.relativePath}",
                        style = MaterialTheme.typography.bodySmall,
                        color = Color(0xFF94A3B8)
                    )
                }
                Spacer(Modifier.height(12.dp))
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(10.dp)
                ) {
                    FilledTonalButton(
                        onClick = onSearchWithThis,
                        modifier = Modifier.weight(1f)
                    ) {
                        Icon(Icons.Default.Search, contentDescription = null, modifier = Modifier.size(18.dp))
                        Spacer(Modifier.width(6.dp))
                        Text("以这张继续搜")
                    }
                    Button(
                        onClick = onShare,
                        modifier = Modifier.weight(1f)
                    ) {
                        Icon(Icons.Default.Share, contentDescription = null, modifier = Modifier.size(18.dp))
                        Spacer(Modifier.width(6.dp))
                        Text("分享发回微信")
                    }
                }
            }
        }
    }
}
