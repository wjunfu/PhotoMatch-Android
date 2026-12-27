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
import androidx.compose.foundation.ExperimentalFoundationApi
import androidx.compose.foundation.border
import androidx.compose.foundation.combinedClickable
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
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.CameraAlt
import androidx.compose.material.icons.filled.CheckCircle
import androidx.compose.material.icons.filled.Close
import androidx.compose.material.icons.filled.Crop
import androidx.compose.material.icons.filled.FolderOpen
import androidx.compose.material.icons.filled.PhotoLibrary
import androidx.compose.material.icons.filled.Refresh
import androidx.compose.material.icons.filled.Share
import androidx.compose.material.icons.filled.SystemUpdate
import androidx.compose.material3.Badge
import androidx.compose.material3.BadgedBox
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
import androidx.compose.material3.Slider
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TopAppBar
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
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
    private lateinit var folderPrefs: FolderPreferences
    private lateinit var engine: ImageEmbeddingEngine
    private lateinit var indexer: GalleryIndexer
    private val sharedQueryUri = mutableStateOf<Uri?>(null)

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        db = PhotoIndexDb(applicationContext)
        folderPrefs = FolderPreferences(applicationContext)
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
                    folderPrefs = folderPrefs,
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

@OptIn(ExperimentalMaterial3Api::class, ExperimentalFoundationApi::class)
@Composable
private fun PhotoMatchScreen(
    db: PhotoIndexDb,
    folderPrefs: FolderPreferences,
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
    var deviceBuckets by remember { mutableStateOf<List<BucketSummary>>(emptyList()) }
    var indexedBucketScope by remember { mutableStateOf(folderPrefs.getIndexedBuckets()) }
    var selectedFilterBuckets by remember { mutableStateOf<Set<String>>(emptySet()) }
    var showFolderDialog by remember { mutableStateOf(false) }

    var isIndexing by remember { mutableStateOf(false) }
    var indexProgress by remember { mutableStateOf<IndexProgress?>(null) }

    var queryUri by remember { mutableStateOf<Uri?>(null) }
    var queryCrop by remember { mutableStateOf(NormalizedCropRect()) }
    var queryFeatures by remember { mutableStateOf<PhotoFeatures?>(null) }
    var queryExcludeId by remember { mutableStateOf<Long?>(null) }
    var showCropDialog by remember { mutableStateOf(false) }

    var searchMode by remember { mutableStateOf(SearchMode.BALANCED) }
    var minScoreThreshold by remember { mutableFloatStateOf(0.28f) }
    var isSearching by remember { mutableStateOf(false) }
    var searchMs by remember { mutableLongStateOf(0L) }
    var results by remember { mutableStateOf<List<SearchMatch>>(emptyList()) }
    var statusMessage by remember { mutableStateOf<String?>(null) }

    var previewMatch by remember { mutableStateOf<SearchMatch?>(null) }
    var multiSelectedIds by remember { mutableStateOf<Set<Long>>(emptySet()) }
    var pendingCameraUri by remember { mutableStateOf<Uri?>(null) }

    // OTA Auto-Updater state
    var availableUpdate by remember { mutableStateOf<ReleaseUpdate?>(null) }
    var showUpdateDialog by remember { mutableStateOf(false) }
    var isDownloadingUpdate by remember { mutableStateOf(false) }
    var updateProgress by remember { mutableFloatStateOf(0f) }
    var updateError by remember { mutableStateOf<String?>(null) }

    fun refreshStats() {
        scope.launch {
            val (cnt, bkts) = withContext(Dispatchers.IO) {
                db.count() to db.listBuckets()
            }
            indexedCount = cnt
            buckets = bkts
        }
    }

    fun rerankCachedFeatures(
        features: PhotoFeatures,
        filterBuckets: Set<String> = selectedFilterBuckets,
        mode: SearchMode = searchMode,
        minScore: Float = minScoreThreshold,
        excludeId: Long? = queryExcludeId
    ) {
        scope.launch {
            val t0 = System.currentTimeMillis()
            val (matches, err) = withContext(Dispatchers.IO) {
                val candidates = db.loadAll(filterBuckets.ifEmpty { null })
                if (candidates.isEmpty()) {
                    emptyList<SearchMatch>() to "当前范围内还没有已索引的照片，请先点右上角文件夹或刷新建索引。"
                } else {
                    EmbeddingMath.rankTopK(
                        query = features.semantic,
                        candidates = candidates,
                        topK = 36,
                        minScore = minScore,
                        queryColor = features.colorHist,
                        mode = mode,
                        excludeMediaId = excludeId
                    ) to null
                }
            }
            searchMs = System.currentTimeMillis() - t0
            results = matches
            multiSelectedIds = emptySet()
            statusMessage = err ?: if (matches.isEmpty()) "当前阈值下未找到匹配照片，可调低相似度滑块试试。" else null
        }
    }

    fun runSearch(
        uri: Uri,
        crop: NormalizedCropRect = NormalizedCropRect(),
        excludeId: Long? = null
    ) {
        queryUri = uri
        queryCrop = crop
        queryExcludeId = excludeId
        isSearching = true
        statusMessage = null
        multiSelectedIds = emptySet()
        scope.launch {
            val t0 = System.currentTimeMillis()
            val (feats, matches, err) = withContext(Dispatchers.IO) {
                val extracted = engine.extractFeaturesFromUri(uri, crop)
                if (extracted == null) {
                    Triple(null, emptyList<SearchMatch>(), "无法解析该图片，请换一张重试。")
                } else {
                    val candidates = db.loadAll(selectedFilterBuckets.ifEmpty { null })
                    if (candidates.isEmpty()) {
                        Triple(extracted, emptyList<SearchMatch>(), "当前范围内还没有已索引的照片，请先点右上角选择文件夹并扫描。")
                    } else {
                        val ranked = EmbeddingMath.rankTopK(
                            query = extracted.semantic,
                            candidates = candidates,
                            topK = 36,
                            minScore = minScoreThreshold,
                            queryColor = extracted.colorHist,
                            mode = searchMode,
                            excludeMediaId = excludeId
                        )
                        Triple(extracted, ranked, null)
                    }
                }
            }
            searchMs = System.currentTimeMillis() - t0
            queryFeatures = feats
            results = matches
            statusMessage = err ?: if (matches.isEmpty()) "未找到相似度较高的本地照片，可尝试「框选主体」或调低阈值。" else null
            isSearching = false
        }
    }

    fun startSync(scopeBuckets: Set<String> = indexedBucketScope) {
        if (!hasGalleryPerm || isIndexing) return
        isIndexing = true
        statusMessage = null
        scope.launch {
            try {
                val finalProg = indexer.syncGallery(allowedBuckets = scopeBuckets) { prog ->
                    indexProgress = prog
                    indexedCount = prog.totalIndexedInDb
                }
                buckets = withContext(Dispatchers.IO) { db.listBuckets() }
                indexedCount = finalProg.totalIndexedInDb
                val accel = if (engine.usingGpu) "GPU 加速" else "多核并行"
                statusMessage = if (finalProg.newlyIndexed > 0) {
                    "索引完成（$accel）：新增 ${finalProg.newlyIndexed} 张，共 ${finalProg.totalIndexedInDb} 张。"
                } else {
                    "相册已是最新（共 ${finalProg.totalIndexedInDb} 张已索引）。"
                }
                queryFeatures?.let { rerankCachedFeatures(it) }
            } catch (e: Throwable) {
                statusMessage = "扫描出错：${e.message ?: "未知错误"}"
            } finally {
                isIndexing = false
            }
        }
    }

    fun openFolderPicker() {
        scope.launch {
            deviceBuckets = indexer.scanDeviceBuckets()
            showFolderDialog = true
        }
    }

    fun checkUpdates(manual: Boolean) {
        scope.launch {
            if (manual) statusMessage = "正在检查新版本…"
            val res = AppUpdater.checkForUpdate(BuildConfig.VERSION_NAME)
            res.onSuccess { upd ->
                if (upd != null) {
                    availableUpdate = upd
                    if (manual) showUpdateDialog = true
                } else if (manual) {
                    statusMessage = "当前已是最新版本 (v${BuildConfig.VERSION_NAME})。"
                }
            }.onFailure { err ->
                if (manual) statusMessage = "检查更新失败：${err.message ?: "请检查网络"}"
            }
        }
    }

    val galleryPermLauncher = rememberLauncherForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { granted ->
        hasGalleryPerm = granted
        if (granted) {
            if (!folderPrefs.hasConfiguredFolders()) {
                openFolderPicker()
            } else {
                startSync()
            }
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
        if (granted) launchCamera() else statusMessage = "需要相机权限才能拍照搜图。"
    }

    // Silent background update check once on startup
    LaunchedEffect(Unit) {
        checkUpdates(manual = false)
    }

    LaunchedEffect(hasGalleryPerm) {
        if (hasGalleryPerm) {
            refreshStats()
            val cnt = withContext(Dispatchers.IO) { db.count() }
            if (cnt == 0) {
                if (!folderPrefs.hasConfiguredFolders()) {
                    openFolderPicker()
                } else {
                    startSync()
                }
            } else {
                // Pre-warm RAM cache in background for instant search
                withContext(Dispatchers.IO) { db.loadAll() }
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
                        Text("以图找图 v${BuildConfig.VERSION_NAME}", fontWeight = FontWeight.Bold)
                        val scopeHint = if (indexedBucketScope.isEmpty()) "全相册" else "${indexedBucketScope.size}个指定目录"
                        Text(
                            text = "已索引 $indexedCount 张 ($scopeHint) · 照片零上传",
                            style = MaterialTheme.typography.labelSmall,
                            color = MaterialTheme.colorScheme.primary
                        )
                    }
                },
                actions = {
                    IconButton(
                        onClick = {
                            if (hasGalleryPerm) openFolderPicker() else galleryPermLauncher.launch(galleryPermission)
                        },
                        enabled = !isIndexing
                    ) {
                        Icon(Icons.Default.FolderOpen, contentDescription = "选择索引文件夹")
                    }
                    IconButton(
                        onClick = {
                            if (availableUpdate != null) showUpdateDialog = true else checkUpdates(manual = true)
                        }
                    ) {
                        BadgedBox(
                            badge = {
                                if (availableUpdate != null) {
                                    Badge(containerColor = MaterialTheme.colorScheme.secondary)
                                }
                            }
                        ) {
                            Icon(Icons.Default.SystemUpdate, contentDescription = "检查更新")
                        }
                    }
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
            // Non-intrusive OTA update banner when a newer release is available
            availableUpdate?.let { upd ->
                Card(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(bottom = 8.dp)
                        .combinedClickable(onClick = { showUpdateDialog = true }),
                    colors = CardDefaults.cardColors(containerColor = Color(0xFF1E3A5F))
                ) {
                    Row(
                        modifier = Modifier.padding(horizontal = 12.dp, vertical = 10.dp),
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Icon(Icons.Default.SystemUpdate, contentDescription = null, tint = MaterialTheme.colorScheme.secondary)
                        Spacer(Modifier.width(8.dp))
                        Text(
                            text = "发现新版本 ${upd.versionTag}，点击直接应用内一键升级",
                            style = MaterialTheme.typography.bodySmall,
                            modifier = Modifier.weight(1f)
                        )
                    }
                }
            }

            if (!hasGalleryPerm) {
                Card(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(vertical = 8.dp),
                    colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surfaceVariant)
                ) {
                    Column(modifier = Modifier.padding(16.dp)) {
                        Text("请授予相册读取权限", fontWeight = FontWeight.Bold)
                        Spacer(Modifier.height(6.dp))
                        Text(
                            "所有照片特征计算与搜索 100% 在手机本地完成，绝不上传任何照片；联网权限仅用于应用内一键检查新版本。",
                            style = MaterialTheme.typography.bodySmall
                        )
                        Spacer(Modifier.height(12.dp))
                        Button(onClick = { galleryPermLauncher.launch(galleryPermission) }) {
                            Text("授权并选择要索引的文件夹")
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
                            "高速多线程离线提取特征：${prog.processed} / ${prog.total} 张"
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
                    .padding(vertical = 6.dp),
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
                    modifier = Modifier.padding(bottom = 6.dp)
                ) {
                    item {
                        FilterChip(
                            selected = selectedFilterBuckets.isEmpty(),
                            onClick = {
                                selectedFilterBuckets = emptySet()
                                queryFeatures?.let { rerankCachedFeatures(it, filterBuckets = emptySet()) }
                            },
                            label = { Text("全部已索引 ($indexedCount)") }
                        )
                    }
                    items(buckets, key = { it.name }) { bucket ->
                        val isSel = bucket.name in selectedFilterBuckets
                        FilterChip(
                            selected = isSel,
                            onClick = {
                                val next = if (isSel) selectedFilterBuckets - bucket.name else selectedFilterBuckets + bucket.name
                                selectedFilterBuckets = next
                                queryFeatures?.let { rerankCachedFeatures(it, filterBuckets = next) }
                            },
                            label = { Text("${bucket.name} (${bucket.count})") }
                        )
                    }
                }
            }

            // Query preview card + Subject Crop + Mode/Threshold controls
            if (queryUri != null) {
                Card(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(bottom = 8.dp),
                    colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surfaceVariant)
                ) {
                    Column(modifier = Modifier.padding(10.dp)) {
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            AsyncImage(
                                model = queryUri,
                                contentDescription = "待搜图片",
                                contentScale = ContentScale.Crop,
                                modifier = Modifier
                                    .size(58.dp)
                                    .clip(RoundedCornerShape(10.dp))
                            )
                            Spacer(Modifier.width(10.dp))
                            Column(modifier = Modifier.weight(1f)) {
                                val cropLabel = if (queryCrop.isFullFrame()) "全图匹配" else "已框选主体"
                                Text("目标图 · $cropLabel", fontWeight = FontWeight.SemiBold, style = MaterialTheme.typography.bodyMedium)
                                if (isSearching) {
                                    Text("正在提取特征并匹配…", style = MaterialTheme.typography.bodySmall)
                                } else {
                                    Text(
                                        "命中 ${results.size} 张 · 内存瞬搜 ${searchMs}ms",
                                        style = MaterialTheme.typography.bodySmall,
                                        color = MaterialTheme.colorScheme.primary
                                    )
                                }
                            }
                            if (isSearching) {
                                CircularProgressIndicator(modifier = Modifier.size(20.dp), strokeWidth = 2.dp)
                            } else {
                                FilledTonalButton(
                                    onClick = { showCropDialog = true },
                                    contentPadding = PaddingValues(horizontal = 10.dp, vertical = 4.dp)
                                ) {
                                    Icon(Icons.Default.Crop, contentDescription = null, modifier = Modifier.size(16.dp))
                                    Spacer(Modifier.width(4.dp))
                                    Text("框选主体", style = MaterialTheme.typography.labelMedium)
                                }
                                IconButton(onClick = {
                                    queryUri = null
                                    queryFeatures = null
                                    queryCrop = NormalizedCropRect()
                                    results = emptyList()
                                    multiSelectedIds = emptySet()
                                    statusMessage = null
                                }) {
                                    Icon(Icons.Default.Close, contentDescription = "清除")
                                }
                            }
                        }

                        // Mode chips + threshold slider
                        Spacer(Modifier.height(6.dp))
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.spacedBy(6.dp),
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            SearchMode.entries.forEach { mode ->
                                FilterChip(
                                    selected = searchMode == mode,
                                    onClick = {
                                        searchMode = mode
                                        queryFeatures?.let { rerankCachedFeatures(it, mode = mode) }
                                    },
                                    label = { Text(mode.label, style = MaterialTheme.typography.labelSmall) }
                                )
                            }
                        }
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Text(
                                text = "最低相似度 ${(minScoreThreshold * 100).roundToInt()}%",
                                style = MaterialTheme.typography.labelSmall,
                                color = Color(0xFF94A3B8)
                            )
                            Spacer(Modifier.width(8.dp))
                            Slider(
                                value = minScoreThreshold,
                                onValueChange = { minScoreThreshold = it },
                                onValueChangeFinished = {
                                    queryFeatures?.let { rerankCachedFeatures(it, minScore = minScoreThreshold) }
                                },
                                valueRange = 0.20f..0.85f,
                                modifier = Modifier.weight(1f)
                            )
                        }
                    }
                }
            }

            // Multi-select batch share bar
            if (multiSelectedIds.isNotEmpty()) {
                Card(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(bottom = 8.dp),
                    colors = CardDefaults.cardColors(containerColor = Color(0xFF0F3D5E))
                ) {
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(horizontal = 12.dp, vertical = 8.dp),
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Text(
                            text = "已多选 ${multiSelectedIds.size} 张同款",
                            fontWeight = FontWeight.Bold,
                            modifier = Modifier.weight(1f)
                        )
                        FilledTonalButton(onClick = { multiSelectedIds = emptySet() }) {
                            Text("取消")
                        }
                        Spacer(Modifier.width(8.dp))
                        Button(onClick = {
                            val uris = ArrayList(
                                results.filter { it.photo.mediaId in multiSelectedIds }
                                    .map { Uri.parse(it.photo.uri) }
                            )
                            if (uris.isNotEmpty()) {
                                val intent = Intent(Intent.ACTION_SEND_MULTIPLE).apply {
                                    type = "image/*"
                                    putParcelableArrayListExtra(Intent.EXTRA_STREAM, uris)
                                    addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
                                }
                                context.startActivity(Intent.createChooser(intent, "打包发给微信"))
                            }
                        }) {
                            Icon(Icons.Default.Share, contentDescription = null, modifier = Modifier.size(16.dp))
                            Spacer(Modifier.width(4.dp))
                            Text("打包发微信")
                        }
                    }
                }
            }

            statusMessage?.let { msg ->
                Text(
                    text = msg,
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.secondary,
                    modifier = Modifier.padding(bottom = 6.dp)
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
                        text = "提示：\n1. 点右上角「文件夹图标」可只索引产品图目录，速度更快\n2. 选图后可点「框选主体」排除背景干扰\n3. 微信长按图片 → 分享到「以图找图」直接搜\n4. 长按搜索结果可多选打包发回微信",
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
                        val isMultiSelected = match.photo.mediaId in multiSelectedIds
                        MatchCard(
                            match = match,
                            selected = isMultiSelected,
                            onClick = {
                                if (multiSelectedIds.isNotEmpty()) {
                                    multiSelectedIds = if (isMultiSelected) {
                                        multiSelectedIds - match.photo.mediaId
                                    } else {
                                        multiSelectedIds + match.photo.mediaId
                                    }
                                } else {
                                    previewMatch = match
                                }
                            },
                            onLongClick = {
                                multiSelectedIds = if (isMultiSelected) {
                                    multiSelectedIds - match.photo.mediaId
                                } else {
                                    multiSelectedIds + match.photo.mediaId
                                }
                            }
                        )
                    }
                }
            }
        }
    }

    if (showCropDialog && queryUri != null) {
        SubjectCropDialog(
            uri = queryUri!!,
            initialCrop = queryCrop,
            engine = engine,
            onDismiss = { showCropDialog = false },
            onConfirm = { newCrop ->
                showCropDialog = false
                runSearch(queryUri!!, crop = newCrop, excludeId = queryExcludeId)
            }
        )
    }

    if (showFolderDialog) {
        FolderSelectionDialog(
            deviceBuckets = deviceBuckets,
            currentSelection = indexedBucketScope,
            onDismiss = { showFolderDialog = false },
            onSaveAndSync = { chosen ->
                showFolderDialog = false
                indexedBucketScope = chosen
                selectedFilterBuckets = emptySet()
                folderPrefs.setIndexedBuckets(chosen)
                folderPrefs.markConfigured()
                startSync(scopeBuckets = chosen)
            }
        )
    }

    if (showUpdateDialog && availableUpdate != null) {
        val upd = availableUpdate!!
        UpdateDialog(
            update = upd,
            isDownloading = isDownloadingUpdate,
            downloadProgress = updateProgress,
            errorText = updateError,
            onDismiss = { showUpdateDialog = false },
            onStartUpdate = {
                isDownloadingUpdate = true
                updateError = null
                updateProgress = 0f
                scope.launch {
                    val res = AppUpdater.downloadApk(context, upd) { p ->
                        updateProgress = p
                    }
                    isDownloadingUpdate = false
                    res.onSuccess { apkFile ->
                        val launched = AppUpdater.installApk(context, apkFile)
                        if (!launched) {
                            updateError = "请先在刚才打开的系统设置中允许「安装未知应用」，然后返回再点一次一键安装。"
                        } else {
                            showUpdateDialog = false
                        }
                    }.onFailure { err ->
                        updateError = "下载失败：${err.message ?: "请检查网络后重试"}"
                    }
                }
            }
        )
    }

    previewMatch?.let { match ->
        MatchPreviewDialog(
            match = match,
            onDismiss = { previewMatch = null },
            onSearchWithThis = {
                previewMatch = null
                runSearch(
                    uri = Uri.parse(match.photo.uri),
                    crop = NormalizedCropRect(),
                    excludeId = match.photo.mediaId
                )
            },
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

@OptIn(ExperimentalFoundationApi::class)
@Composable
private fun MatchCard(
    match: SearchMatch,
    selected: Boolean,
    onClick: () -> Unit,
    onLongClick: () -> Unit
) {
    val pct = (match.score * 100f).roundToInt().coerceIn(0, 100)
    Card(
        modifier = Modifier
            .fillMaxWidth()
            .then(
                if (selected) Modifier.border(2.dp, Color(0xFF38BDF8), RoundedCornerShape(12.dp))
                else Modifier
            )
            .combinedClickable(onClick = onClick, onLongClick = onLongClick),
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
                        text = "匹配 $pct%",
                        color = if (pct >= 80) Color(0xFF38BDF8) else Color(0xFFF59E0B),
                        style = MaterialTheme.typography.labelSmall,
                        fontWeight = FontWeight.Bold,
                        modifier = Modifier.padding(horizontal = 8.dp, vertical = 4.dp)
                    )
                }
                if (selected) {
                    Surface(
                        color = Color(0xCC0F172A),
                        shape = CircleShape,
                        modifier = Modifier
                            .align(Alignment.TopEnd)
                            .padding(6.dp)
                    ) {
                        Icon(
                            Icons.Default.CheckCircle,
                            contentDescription = "已选",
                            tint = Color(0xFF38BDF8),
                            modifier = Modifier.size(22.dp)
                        )
                    }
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
