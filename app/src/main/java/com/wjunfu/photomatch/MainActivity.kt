package com.wjunfu.photomatch

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.net.Uri
import android.os.Build
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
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
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.grid.GridCells
import androidx.compose.foundation.lazy.grid.LazyVerticalGrid
import androidx.compose.foundation.lazy.grid.items
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.CameraAlt
import androidx.compose.material.icons.filled.Close
import androidx.compose.material.icons.filled.PhotoLibrary
import androidx.compose.material.icons.filled.Refresh
import androidx.compose.material.icons.filled.Share
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.FilterChip
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TopAppBar
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableLongStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.window.Dialog
import androidx.compose.ui.window.DialogProperties
import androidx.core.content.ContextCompat
import androidx.core.content.FileProvider
import coil.compose.AsyncImage
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import kotlin.math.roundToInt

class MainActivity : ComponentActivity() {

    private lateinit var db: PhotoIndexDb
    private lateinit var engine: ImageEmbeddingEngine
    private lateinit var indexer: GalleryIndexer
    private val sharedQueryUri = mutableStateOf<Uri?>(null)

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        db = PhotoIndexDb(applicationContext)
        engine = ImageEmbeddingEngine(applicationContext)
        indexer = GalleryIndexer(applicationContext, db, engine)
        handleIncomingIntent(intent)

        setContent {
            val colors = darkColorScheme(
                primary = Color(0xFF38BDF8),
                secondary = Color(0xFFF59E0B),
                background = Color(0xFF0B1120),
                surface = Color(0xFF111827),
                surfaceVariant = Color(0xFF1E293B),
                onBackground = Color(0xFFF8FAFC),
                onSurface = Color(0xFFF8FAFC)
            )
            MaterialTheme(colorScheme = colors) {
                PhotoMatchScreen(
                    db = db,
                    engine = engine,
                    indexer = indexer,
                    incomingSharedUri = sharedQueryUri.value,
                    onConsumeSharedUri = { sharedQueryUri.value = null }
                )
            }
        }
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        handleIncomingIntent(intent)
    }

    private fun handleIncomingIntent(intent: Intent?) {
        if (intent?.action == Intent.ACTION_SEND && intent.type?.startsWith("image/") == true) {
            val uri = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                intent.getParcelableExtra(Intent.EXTRA_STREAM, Uri::class.java)
            } else {
                @Suppress("DEPRECATION")
                intent.getParcelableExtra(Intent.EXTRA_STREAM)
            }
            if (uri != null) {
                sharedQueryUri.value = uri
            }
        }
    }

    override fun onDestroy() {
        engine.close()
        db.close()
        super.onDestroy()
    }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
private fun PhotoMatchScreen(
    db: PhotoIndexDb,
    engine: ImageEmbeddingEngine,
    indexer: GalleryIndexer,
    incomingSharedUri: Uri?,
    onConsumeSharedUri: () -> Unit
) {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()

    val galleryPermission = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
        Manifest.permission.READ_MEDIA_IMAGES
    } else {
        Manifest.permission.READ_EXTERNAL_STORAGE
    }

    var hasGalleryPerm by remember {
        mutableStateOf(
            ContextCompat.checkSelfPermission(context, galleryPermission) == PackageManager.PERMISSION_GRANTED
        )
    }
    var indexedCount by remember { mutableStateOf(0) }
    var buckets by remember { mutableStateOf<List<BucketSummary>>(emptyList()) }
    var selectedBuckets by remember { mutableStateOf<Set<String>>(emptySet()) }

    var isIndexing by remember { mutableStateOf(false) }
    var indexProgress by remember { mutableStateOf<IndexProgress?>(null) }

    var queryUri by remember { mutableStateOf<Uri?>(null) }
    var isSearching by remember { mutableStateOf(false) }
    var searchMs by remember { mutableLongStateOf(0L) }
    var results by remember { mutableStateOf<List<SearchMatch>>(emptyList()) }
    var statusMessage by remember { mutableStateOf<String?>(null) }
    var previewMatch by remember { mutableStateOf<SearchMatch?>(null) }
    var pendingCameraUri by remember { mutableStateOf<Uri?>(null) }

    fun refreshStats() {
        scope.launch {
            val (cnt, bkts) = withContext(Dispatchers.IO) {
                db.count() to db.listBuckets()
            }
            indexedCount = cnt
            buckets = bkts
        }
    }

    fun runSearch(uri: Uri, bucketFilter: Set<String> = selectedBuckets) {
        queryUri = uri
        isSearching = true
        statusMessage = null
        scope.launch {
            val t0 = System.currentTimeMillis()
            val (matches, err) = withContext(Dispatchers.IO) {
                val qVec = engine.embedUri(uri)
                if (qVec == null) {
                    emptyList<SearchMatch>() to "无法解析该图片，请换一张重试。"
                } else {
                    val candidates = db.loadAll(bucketFilter.ifEmpty { null })
                    if (candidates.isEmpty()) {
                        emptyList<SearchMatch>() to "当前范围内还没有已索引的照片，请先点右上角“更新索引”。"
                    } else {
                        EmbeddingMath.rankTopK(qVec, candidates, topK = 30, minScore = 0.20f) to null
                    }
                }
            }
            searchMs = System.currentTimeMillis() - t0
            results = matches
            statusMessage = err ?: if (matches.isEmpty()) "未找到相似度较高的本地照片。" else null
            isSearching = false
        }
    }

    fun startSync() {
        if (!hasGalleryPerm || isIndexing) return
        isIndexing = true
        statusMessage = null
        scope.launch {
            try {
                val finalProg = indexer.syncGallery { prog ->
                    indexProgress = prog
                    indexedCount = prog.totalIndexedInDb
                }
                buckets = withContext(Dispatchers.IO) { db.listBuckets() }
                indexedCount = finalProg.totalIndexedInDb
                statusMessage = if (finalProg.newlyIndexed > 0) {
                    "索引更新完成：新增 ${finalProg.newlyIndexed} 张，共 ${finalProg.totalIndexedInDb} 张。"
                } else {
                    "相册已是最新（共 ${finalProg.totalIndexedInDb} 张已索引）。"
                }
                queryUri?.let { runSearch(it) }
            } catch (e: Throwable) {
                statusMessage = "扫描出错：${e.message ?: "未知错误"}"
            } finally {
                isIndexing = false
            }
        }
    }

    val galleryPermLauncher = rememberLauncherForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { granted ->
        hasGalleryPerm = granted
        if (granted) {
            startSync()
        }
    }

    val pickPhotoLauncher = rememberLauncherForActivityResult(
        ActivityResultContracts.PickVisualMedia()
    ) { uri ->
        if (uri != null) {
            runSearch(uri)
        }
    }

    val takePictureLauncher = rememberLauncherForActivityResult(
        ActivityResultContracts.TakePicture()
    ) { ok ->
        val uri = pendingCameraUri
        if (ok && uri != null) {
            runSearch(uri)
        }
    }

    fun launchCamera() {
        val dir = File(context.cacheDir, "captures").apply { mkdirs() }
        val file = File(dir, "query_${System.currentTimeMillis()}.jpg")
        val uri = FileProvider.getUriForFile(context, "${context.packageName}.fileprovider", file)
        pendingCameraUri = uri
        takePictureLauncher.launch(uri)
    }

    val cameraPermLauncher = rememberLauncherForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { granted ->
        if (granted) {
            launchCamera()
        } else {
            statusMessage = "需要相机权限才能拍照搜图。"
        }
    }

    LaunchedEffect(hasGalleryPerm) {
        if (hasGalleryPerm) {
            refreshStats()
            if (withContext(Dispatchers.IO) { db.count() } == 0) {
                startSync()
            }
        }
    }

    LaunchedEffect(incomingSharedUri, hasGalleryPerm) {
        if (incomingSharedUri != null) {
            if (hasGalleryPerm) {
                runSearch(incomingSharedUri)
                onConsumeSharedUri()
            } else {
                galleryPermLauncher.launch(galleryPermission)
            }
        }
    }

    Scaffold(
        topBar = {
            TopAppBar(
                title = {
                    Column {
                        Text("以图找图 · 离线版", fontWeight = FontWeight.Bold)
                        Text(
                            text = "本机已索引 $indexedCount 张 · 零上传",
                            style = MaterialTheme.typography.labelSmall,
                            color = MaterialTheme.colorScheme.primary
                        )
                    }
                },
                actions = {
                    IconButton(
                        onClick = {
                            if (hasGalleryPerm) startSync() else galleryPermLauncher.launch(galleryPermission)
                        },
                        enabled = !isIndexing
                    ) {
                        Icon(Icons.Default.Refresh, contentDescription = "更新索引")
                    }
                }
            )
        }
    ) { innerPadding ->
        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(innerPadding)
                .padding(horizontal = 14.dp)
        ) {
            if (!hasGalleryPerm) {
                Card(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(vertical = 12.dp),
                    colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surfaceVariant)
                ) {
                    Column(modifier = Modifier.padding(16.dp)) {
                        Text("请授予相册读取权限", fontWeight = FontWeight.Bold)
                        Spacer(Modifier.height(6.dp))
                        Text(
                            "所有图片特征计算与搜索 100% 在你手机本地完成，绝不上传任何照片。",
                            style = MaterialTheme.typography.bodySmall
                        )
                        Spacer(Modifier.height(12.dp))
                        Button(onClick = { galleryPermLauncher.launch(galleryPermission) }) {
                            Text("授权并扫描相册")
                        }
                    }
                }
            }

            if (isIndexing) {
                val prog = indexProgress
                Card(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(vertical = 6.dp),
                    colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surfaceVariant)
                ) {
                    Column(modifier = Modifier.padding(12.dp)) {
                        val label = if (prog != null && prog.total > 0) {
                            "正在离线提取视觉特征：${prog.processed} / ${prog.total} 张"
                        } else {
                            "正在扫描相册变化…"
                        }
                        Text(label, style = MaterialTheme.typography.bodySmall)
                        Spacer(Modifier.height(8.dp))
                        if (prog != null && prog.total > 0) {
                            LinearProgressIndicator(
                                progress = { prog.processed.toFloat() / prog.total.toFloat() },
                                modifier = Modifier.fillMaxWidth()
                            )
                        } else {
                            LinearProgressIndicator(modifier = Modifier.fillMaxWidth())
                        }
                    }
                }
            }

            // Primary action bar
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(vertical = 8.dp),
                horizontalArrangement = Arrangement.spacedBy(10.dp)
            ) {
                Button(
                    modifier = Modifier.weight(1f),
                    onClick = {
                        pickPhotoLauncher.launch(
                            PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly)
                        )
                    }
                ) {
                    Icon(Icons.Default.PhotoLibrary, contentDescription = null, modifier = Modifier.size(18.dp))
                    Spacer(Modifier.width(6.dp))
                    Text("相册选图搜")
                }
                FilledTonalButton(
                    modifier = Modifier.weight(1f),
                    onClick = {
                        if (ContextCompat.checkSelfPermission(context, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
                            launchCamera()
                        } else {
                            cameraPermLauncher.launch(Manifest.permission.CAMERA)
                        }
                    }
                ) {
                    Icon(Icons.Default.CameraAlt, contentDescription = null, modifier = Modifier.size(18.dp))
                    Spacer(Modifier.width(6.dp))
                    Text("拍照搜同款")
                }
            }

            // Folder filter chips
            if (buckets.isNotEmpty()) {
                LazyRow(
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                    modifier = Modifier.padding(bottom = 8.dp)
                ) {
                    item {
                        FilterChip(
                            selected = selectedBuckets.isEmpty(),
                            onClick = {
                                selectedBuckets = emptySet()
                                queryUri?.let { runSearch(it, emptySet()) }
                            },
                            label = { Text("全部相册 ($indexedCount)") }
                        )
                    }
                    items(buckets, key = { it.name }) { bucket ->
                        val isSel = bucket.name in selectedBuckets
                        FilterChip(
                            selected = isSel,
                            onClick = {
                                val next = if (isSel) selectedBuckets - bucket.name else selectedBuckets + bucket.name
                                selectedBuckets = next
                                queryUri?.let { runSearch(it, next) }
                            },
                            label = { Text("${bucket.name} (${bucket.count})") }
                        )
                    }
                }
            }

            // Query preview card
            if (queryUri != null) {
                Card(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(bottom = 8.dp),
                    colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surfaceVariant)
                ) {
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(10.dp),
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        AsyncImage(
                            model = queryUri,
                            contentDescription = "待搜图片",
                            contentScale = ContentScale.Crop,
                            modifier = Modifier
                                .size(64.dp)
                                .clip(RoundedCornerShape(10.dp))
                        )
                        Spacer(Modifier.width(12.dp))
                        Column(modifier = Modifier.weight(1f)) {
                            Text("目标搜索图", fontWeight = FontWeight.SemiBold)
                            if (isSearching) {
                                Text("正在匹配本机相似图片…", style = MaterialTheme.typography.bodySmall)
                            } else {
                                Text(
                                    "找到 ${results.size} 张相似图 · 耗时 ${searchMs}ms",
                                    style = MaterialTheme.typography.bodySmall,
                                    color = MaterialTheme.colorScheme.primary
                                )
                            }
                        }
                        if (isSearching) {
                            CircularProgressIndicator(modifier = Modifier.size(22.dp), strokeWidth = 2.dp)
                        } else {
                            IconButton(onClick = {
                                queryUri = null
                                results = emptyList()
                                statusMessage = null
                            }) {
                                Icon(Icons.Default.Close, contentDescription = "清除")
                            }
                        }
                    }
                }
            }

            statusMessage?.let { msg ->
                Text(
                    text = msg,
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.secondary,
                    modifier = Modifier.padding(bottom = 8.dp)
                )
            }

            if (results.isEmpty() && queryUri == null && hasGalleryPerm) {
                Box(
                    modifier = Modifier
                        .fillMaxSize()
                        .padding(24.dp),
                    contentAlignment = Alignment.Center
                ) {
                    Text(
                        text = "提示：点击上方「相册选图搜」或「拍照搜同款」，\n也可以在微信里长按图片 → 分享到「以图找图」直接搜！",
                        style = MaterialTheme.typography.bodyMedium,
                        color = Color(0xFF94A3B8)
                    )
                }
            } else {
                LazyVerticalGrid(
                    columns = GridCells.Fixed(2),
                    contentPadding = PaddingValues(bottom = 20.dp),
                    horizontalArrangement = Arrangement.spacedBy(10.dp),
                    verticalArrangement = Arrangement.spacedBy(10.dp),
                    modifier = Modifier.fillMaxSize()
                ) {
                    items(results, key = { it.photo.mediaId }) { match ->
                        MatchCard(match = match, onClick = { previewMatch = match })
                    }
                }
            }
        }
    }

    previewMatch?.let { match ->
        MatchPreviewDialog(
            match = match,
            onDismiss = { previewMatch = null },
            onShare = {
                val shareIntent = Intent(Intent.ACTION_SEND).apply {
                    type = "image/*"
                    putExtra(Intent.EXTRA_STREAM, Uri.parse(match.photo.uri))
                    addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
                }
                context.startActivity(Intent.createChooser(shareIntent, "分享相似图片"))
            }
        )
    }
}

@Composable
private fun MatchCard(match: SearchMatch, onClick: () -> Unit) {
    val pct = (match.score * 100f).roundToInt().coerceIn(0, 100)
    Card(
        modifier = Modifier
            .fillMaxWidth()
            .clickable(onClick = onClick),
        colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface)
    ) {
        Column {
            Box {
                AsyncImage(
                    model = Uri.parse(match.photo.uri),
                    contentDescription = match.photo.displayName,
                    contentScale = ContentScale.Crop,
                    modifier = Modifier
                        .fillMaxWidth()
                        .aspectRatio(1f)
                )
                Surface(
                    color = Color(0xCC0F172A),
                    shape = RoundedCornerShape(bottomEnd = 10.dp),
                    modifier = Modifier.align(Alignment.TopStart)
                ) {
                    Text(
                        text = "相似度 $pct%",
                        color = if (pct >= 80) Color(0xFF38BDF8) else Color(0xFFF59E0B),
                        style = MaterialTheme.typography.labelSmall,
                        fontWeight = FontWeight.Bold,
                        modifier = Modifier.padding(horizontal = 8.dp, vertical = 4.dp)
                    )
                }
            }
            Column(modifier = Modifier.padding(8.dp)) {
                Text(
                    text = match.photo.displayName,
                    style = MaterialTheme.typography.labelMedium,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis
                )
                Text(
                    text = match.photo.bucketName,
                    style = MaterialTheme.typography.labelSmall,
                    color = Color(0xFF94A3B8),
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis
                )
            }
        }
    }
}

@Composable
private fun MatchPreviewDialog(
    match: SearchMatch,
    onDismiss: () -> Unit,
    onShare: () -> Unit
) {
    val pct = (match.score * 100f).roundToInt().coerceIn(0, 100)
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
                        text = "相似度 $pct% · ${match.photo.bucketName}",
                        fontWeight = FontWeight.Bold,
                        modifier = Modifier.weight(1f)
                    )
                    IconButton(onClick = onDismiss) {
                        Icon(Icons.Default.Close, contentDescription = "关闭")
                    }
                }
                AsyncImage(
                    model = Uri.parse(match.photo.uri),
                    contentDescription = match.photo.displayName,
                    contentScale = ContentScale.Fit,
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(360.dp)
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
                Button(
                    onClick = onShare,
                    modifier = Modifier.fillMaxWidth()
                ) {
                    Icon(Icons.Default.Share, contentDescription = null, modifier = Modifier.size(18.dp))
                    Spacer(Modifier.width(6.dp))
                    Text("一键分享 / 发回微信")
                }
            }
        }
    }
}
