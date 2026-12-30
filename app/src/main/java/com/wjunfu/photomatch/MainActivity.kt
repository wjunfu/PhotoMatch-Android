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
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.ExperimentalFoundationApi
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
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
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.grid.GridCells
import androidx.compose.foundation.lazy.grid.LazyVerticalGrid
import androidx.compose.foundation.lazy.grid.items
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.AutoAwesome
import androidx.compose.material.icons.filled.CameraAlt
import androidx.compose.material.icons.filled.Check
import androidx.compose.material.icons.filled.Close
import androidx.compose.material.icons.filled.Crop
import androidx.compose.material.icons.filled.FolderOpen
import androidx.compose.material.icons.filled.PhotoLibrary
import androidx.compose.material.icons.filled.Public
import androidx.compose.material.icons.filled.Refresh
import androidx.compose.material.icons.filled.Share
import androidx.compose.material.icons.filled.SystemUpdate
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Slider
import androidx.compose.material3.SliderDefaults
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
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
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.core.content.ContextCompat
import androidx.core.content.FileProvider
import coil.compose.AsyncImage
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.text.NumberFormat
import java.util.Locale
import kotlin.math.roundToInt

class MainActivity : ComponentActivity() {

    private lateinit var db: PhotoIndexDb
    private lateinit var folderPrefs: FolderPreferences
    private lateinit var engine: ImageEmbeddingEngine
    private lateinit var ocrEngine: OfflineOcrEngine
    private lateinit var indexer: GalleryIndexer
    private val sharedQueryUri = mutableStateOf<Uri?>(null)

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        db = PhotoIndexDb(applicationContext)
        folderPrefs = FolderPreferences(applicationContext)
        engine = ImageEmbeddingEngine(applicationContext)
        ocrEngine = OfflineOcrEngine(applicationContext)
        indexer = GalleryIndexer(applicationContext, db, engine)
        handleIncomingIntent(intent)

        setContent {
            val colors = darkColorScheme(
                primary = MinimalPalette.Ivory,
                onPrimary = MinimalPalette.Ink,
                secondary = MinimalPalette.Platinum,
                background = MinimalPalette.Bg,
                surface = MinimalPalette.Surface,
                surfaceVariant = MinimalPalette.SurfaceAlt,
                onBackground = MinimalPalette.Ivory,
                onSurface = MinimalPalette.Ivory
            )
            MaterialTheme(colorScheme = colors) {
                PhotoMatchScreen(
                    db = db,
                    folderPrefs = folderPrefs,
                    engine = engine,
                    ocrEngine = ocrEngine,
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
        ocrEngine.close()
        engine.close()
        db.close()
        super.onDestroy()
    }
}

@OptIn(ExperimentalFoundationApi::class)
@Composable
private fun PhotoMatchScreen(
    db: PhotoIndexDb,
    folderPrefs: FolderPreferences,
    engine: ImageEmbeddingEngine,
    ocrEngine: OfflineOcrEngine,
    indexer: GalleryIndexer,
    incomingSharedUri: Uri?,
    onConsumeSharedUri: () -> Unit
) {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    var activeTab by remember { mutableStateOf(0) } // 0 = 以图找图, 1 = 扫描王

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
    var recentPhotos by remember { mutableStateOf<List<IndexedPhoto>>(emptyList()) }
    var deviceBuckets by remember { mutableStateOf<List<BucketSummary>>(emptyList()) }
    var indexedBucketScope by remember { mutableStateOf(folderPrefs.getIndexedBuckets()) }
    var selectedFilterBuckets by remember { mutableStateOf<Set<String>>(emptySet()) }
    var showFolderDialog by remember { mutableStateOf(false) }

    var isIndexing by remember { mutableStateOf(false) }
    var indexProgress by remember { mutableStateOf<IndexProgress?>(null) }

    var queryUri by remember { mutableStateOf<Uri?>(null) }
    var extraAngleUris by remember { mutableStateOf<List<Uri>>(emptyList()) }
    var queryCrop by remember { mutableStateOf(NormalizedCropRect()) }
    var queryFeatures by remember { mutableStateOf<PhotoFeatures?>(null) }
    var queryExcludeId by remember { mutableStateOf<Long?>(null) }
    var showCropDialog by remember { mutableStateOf(false) }

    var searchMode by remember { mutableStateOf(SearchMode.SHAPE) }
    var minScoreThreshold by remember { mutableFloatStateOf(0.24f) }
    var isSearching by remember { mutableStateOf(false) }
    var isReranking by remember { mutableStateOf(false) }
    var searchStageLabel by remember { mutableStateOf("") }
    var searchMs by remember { mutableLongStateOf(0L) }
    var results by remember { mutableStateOf<List<SearchMatch>>(emptyList()) }
    var activeSearchJob by remember { mutableStateOf<kotlinx.coroutines.Job?>(null) }

    // Auto-dismissing minimalist toast message
    var toastMessage by remember { mutableStateOf<String?>(null) }
    var toastSeq by remember { mutableLongStateOf(0L) }

    var previewMatch by remember { mutableStateOf<SearchMatch?>(null) }
    var multiSelectedIds by remember { mutableStateOf<Set<Long>>(emptySet()) }
    var pendingCameraUri by remember { mutableStateOf<Uri?>(null) }

    // AI 16-Grid Visual Judge & Multi-Platform Web Sourcing Hub state
    var isAiVisualJudging by remember { mutableStateOf(false) }
    var showVisionJudgeConfig by remember { mutableStateOf(false) }
    var sourcingSubjectFile by remember { mutableStateOf<File?>(null) }

    // OTA Auto-Updater state
    var availableUpdate by remember { mutableStateOf<ReleaseUpdate?>(null) }
    var showUpdateDialog by remember { mutableStateOf(false) }
    var isDownloadingUpdate by remember { mutableStateOf(false) }
    var updateProgress by remember { mutableFloatStateOf(0f) }
    var updateError by remember { mutableStateOf<String?>(null) }

    fun showToast(msg: String) {
        toastMessage = msg
        toastSeq++
    }

    fun openWebSourcingForUri(
        uri: Uri,
        manualCrop: NormalizedCropRect = NormalizedCropRect(),
        autoBox: NormalizedCropRect? = null
    ) {
        scope.launch {
            showToast("正在锁单品主体并打开全网找款…")
            val exported = withContext(Dispatchers.IO) {
                engine.exportSourcingSubjectFile(uri, manualCrop = manualCrop, autoDetectedBox = autoBox)
            }
            if (exported != null) {
                sourcingSubjectFile = exported
            } else {
                showToast("无法读取该图片")
            }
        }
    }

    fun runAiVisualJudge() {
        val qUri = queryUri ?: return
        if (results.isEmpty() || isAiVisualJudging) return
        val cfg = VisionJudgePrefs(context).load()
        if (!cfg.isConfigured || !cfg.provider.supportsVision) {
            showVisionJudgeConfig = true
            return
        }
        isAiVisualJudging = true
        scope.launch {
            val res = VisualAiReranker.rerankWithVisionAi(
                engine = engine,
                queryUri = qUri,
                queryCrop = queryCrop,
                autoDetectedBox = queryFeatures?.autoDetectedBox,
                candidates = results,
                config = cfg
            )
            isAiVisualJudging = false
            res.onSuccess { r ->
                results = r.reranked
                val sec = String.format(Locale.US, "%.1f", r.elapsedMs / 1000f)
                showToast(
                    if (r.matchedCount > 0) "AI 终审完成（${sec}s）· 已将 ${r.matchedCount} 张同款拎至最前"
                    else "AI 终审完成（${sec}s）· 前 16 张未发现更优同款"
                )
            }.onFailure { err ->
                showToast("AI 终审失败：${err.message?.take(60) ?: "请检查网络与 Key"}")
            }
        }
    }

    LaunchedEffect(toastSeq) {
        if (toastMessage != null) {
            delay(2600)
            toastMessage = null
        }
    }

    fun refreshStats() {
        scope.launch {
            val (cnt, bkts, recent) = withContext(Dispatchers.IO) {
                Triple(db.count(), db.listBuckets(), db.loadRecent(18))
            }
            indexedCount = cnt
            buckets = bkts
            recentPhotos = recent
        }
    }

    suspend fun runProgressiveRefinement(
        features: PhotoFeatures,
        stage1Matches: List<SearchMatch>,
        allCandidates: List<IndexedPhoto>,
        galleryMean: FloatArray?,
        mode: SearchMode,
        minScore: Float,
        excludeIds: Set<Long>,
        t0: Long
    ) {
        if (features.localPatches == null || stage1Matches.size <= 1) return

        // Stage 2: High-res 256x256 (16x16) MNN Sub-Object Presence + 2D Geometry Verification
        isReranking = true
        searchStageLabel = "局部外形精细比对中…"
        val stage2 = engine.rerankCandidates(
            queryFeatures = features,
            candidates = stage1Matches,
            mode = mode,
            rerankLimit = ImageEmbeddingEngine.STAGE2_RERANK_LIMIT
        )
        results = stage2
        searchMs = System.currentTimeMillis() - t0

        // Stage 2.5: α-QE Multi-Angle Relay Recall (bridges extreme angles & missed showroom shots)
        var merged = stage2
        val primaryVec = features.autoSubjectSemantic ?: features.semantic
        val qeVec = EmbeddingMath.buildAlphaQueryExpansion(primaryVec, stage2)
        if (qeVec != null && allCandidates.size > ImageEmbeddingEngine.STAGE2_RERANK_LIMIT) {
            searchStageLabel = "多角度接力补召回…"
            val alreadyEvaluated = stage2.take(ImageEmbeddingEngine.STAGE2_RERANK_LIMIT)
                .map { it.photo.mediaId }
                .toSet()
            val qeNew = withContext(Dispatchers.IO) {
                EmbeddingMath.rankTopK(
                    query = qeVec,
                    candidates = allCandidates,
                    topK = ImageEmbeddingEngine.STAGE2_QE_LIMIT,
                    minScore = minScore,
                    queryColor = features.colorHist,
                    galleryMean = galleryMean,
                    mode = mode,
                    excludeMediaIds = excludeIds + alreadyEvaluated
                )
            }
            if (qeNew.isNotEmpty()) {
                val qeVerified = engine.rerankCandidates(
                    queryFeatures = features,
                    candidates = qeNew,
                    mode = mode,
                    rerankLimit = qeNew.size,
                    markAsQueryExpansion = true
                )
                val byId = LinkedHashMap<Long, SearchMatch>()
                for (m in stage2) byId[m.photo.mediaId] = m
                for (m in qeVerified) {
                    val prev = byId[m.photo.mediaId]
                    if (prev == null || m.score > prev.score) {
                        byId[m.photo.mediaId] = m
                    }
                }
                merged = byId.values.sortedByDescending { it.score }.take(64)
                results = merged
                searchMs = System.currentTimeMillis() - t0
            }
        }

        // Stage 3: Locate-and-Zoom Close-Up Verification on Top-10 small/cluttered candidate products
        searchStageLabel = "放大局部贴脸终审…"
        val stage3 = engine.zoomVerifyTopMatches(
            queryFeatures = features,
            matches = merged,
            mode = mode,
            verifyLimit = ImageEmbeddingEngine.STAGE3_ZOOM_LIMIT
        )
        results = stage3
        searchMs = System.currentTimeMillis() - t0
        searchStageLabel = ""
        isReranking = false
    }

    fun rerankCachedFeatures(
        features: PhotoFeatures,
        filterBuckets: Set<String> = selectedFilterBuckets,
        mode: SearchMode = searchMode,
        minScore: Float = minScoreThreshold,
        excludeId: Long? = queryExcludeId
    ) {
        activeSearchJob?.cancel()
        activeSearchJob = scope.launch {
            isReranking = false
            searchStageLabel = ""
            val t0 = System.currentTimeMillis()
            val excludeIds = if (excludeId != null) setOf(excludeId) else emptySet()
            val extraViews = buildList {
                features.autoSubjectSemantic?.let { add(it) }
                features.autoSubjectFlippedSemantic?.let { add(it) }
                addAll(features.extraQueryVectors768)
            }
            val (candidates, galleryMean, matches, err) = withContext(Dispatchers.IO) {
                val cands = db.loadAll(filterBuckets.ifEmpty { null })
                val mean = db.getGalleryMean()
                if (cands.isEmpty()) {
                    Quad(cands, mean, emptyList<SearchMatch>(), "当前范围尚无照片索引")
                } else {
                    val ranked = EmbeddingMath.rankTopK(
                        query = features.semantic,
                        candidates = cands,
                        topK = 64,
                        minScore = minScore,
                        queryColor = features.colorHist,
                        queryFlipped = features.flippedSemantic,
                        extraQueryVectors = extraViews,
                        queryPatchSummary384 = features.patchSummary384,
                        extraQueryPatchSummaries384 = features.extraPatchSummaries384,
                        galleryMean = mean,
                        mode = mode,
                        excludeMediaIds = excludeIds
                    )
                    Quad(cands, mean, ranked, null)
                }
            }
            searchMs = System.currentTimeMillis() - t0
            results = matches
            multiSelectedIds = emptySet()
            err?.let { showToast(it) }

            runProgressiveRefinement(
                features = features,
                stage1Matches = matches,
                allCandidates = candidates,
                galleryMean = galleryMean,
                mode = mode,
                minScore = minScore,
                excludeIds = excludeIds,
                t0 = t0
            )
        }
    }

    fun runSearch(
        uri: Uri,
        crop: NormalizedCropRect = NormalizedCropRect(),
        excludeId: Long? = null,
        extraAngles: List<Uri> = emptyList()
    ) {
        activeSearchJob?.cancel()
        queryUri = uri
        extraAngleUris = extraAngles
        queryCrop = crop
        queryExcludeId = excludeId
        isSearching = true
        isReranking = false
        searchStageLabel = ""
        multiSelectedIds = emptySet()
        activeSearchJob = scope.launch {
            val t0 = System.currentTimeMillis()
            val excludeIds = if (excludeId != null) setOf(excludeId) else emptySet()
            val (feats, candidates, galleryMean, matches, err) = withContext(Dispatchers.IO) {
                val extracted = engine.extractQueryFeatures(uri, crop, extraAngleUris = extraAngles)
                val cands = db.loadAll(selectedFilterBuckets.ifEmpty { null })
                val mean = db.getGalleryMean()
                if (extracted == null) {
                    Quintuple(null, cands, mean, emptyList<SearchMatch>(), "无法解析该图片")
                } else if (cands.isEmpty()) {
                    Quintuple(extracted, cands, mean, emptyList<SearchMatch>(), "请先建立相册索引")
                } else {
                    val extraViews = buildList {
                        extracted.autoSubjectSemantic?.let { add(it) }
                        extracted.autoSubjectFlippedSemantic?.let { add(it) }
                        addAll(extracted.extraQueryVectors768)
                    }
                    val ranked = EmbeddingMath.rankTopK(
                        query = extracted.semantic,
                        candidates = cands,
                        topK = 64,
                        minScore = minScoreThreshold,
                        queryColor = extracted.colorHist,
                        queryFlipped = extracted.flippedSemantic,
                        extraQueryVectors = extraViews,
                        queryPatchSummary384 = extracted.patchSummary384,
                        extraQueryPatchSummaries384 = extracted.extraPatchSummaries384,
                        galleryMean = mean,
                        mode = searchMode,
                        excludeMediaIds = excludeIds
                    )
                    Quintuple(extracted, cands, mean, ranked, null)
                }
            }
            searchMs = System.currentTimeMillis() - t0
            queryFeatures = feats
            results = matches
            isSearching = false
            err?.let { showToast(it) }

            if (feats != null) {
                runProgressiveRefinement(
                    features = feats,
                    stage1Matches = matches,
                    allCandidates = candidates,
                    galleryMean = galleryMean,
                    mode = searchMode,
                    minScore = minScoreThreshold,
                    excludeIds = excludeIds,
                    t0 = t0
                )
            }
        }
    }

    fun startSync(scopeBuckets: Set<String> = indexedBucketScope) {
        if (!hasGalleryPerm || isIndexing) return
        isIndexing = true
        scope.launch {
            try {
                val finalProg = indexer.syncGallery(allowedBuckets = scopeBuckets) { prog ->
                    indexProgress = prog
                    indexedCount = prog.totalIndexedInDb
                }
                val (bkts, recent) = withContext(Dispatchers.IO) {
                    db.listBuckets() to db.loadRecent(18)
                }
                buckets = bkts
                recentPhotos = recent
                indexedCount = finalProg.totalIndexedInDb
                showToast(
                    if (finalProg.newlyIndexed > 0) "已新增 ${finalProg.newlyIndexed} 张多区域索引"
                    else "相册索引已是最新"
                )
                queryFeatures?.let { rerankCachedFeatures(it) }
            } catch (e: Throwable) {
                showToast("扫描出错：${e.message ?: "请重试"}")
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
            if (manual) showToast("正在检查更新…")
            val res = AppUpdater.checkForUpdate(BuildConfig.VERSION_NAME)
            res.onSuccess { upd ->
                if (upd != null) {
                    availableUpdate = upd
                    if (manual) showUpdateDialog = true
                } else if (manual) {
                    showToast("已是最新版本 · v${BuildConfig.VERSION_NAME}")
                }
            }.onFailure {
                if (manual) showToast("暂无法连接更新服务")
            }
        }
    }

    val galleryPermLauncher = rememberLauncherForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { granted ->
        hasGalleryPerm = granted
        if (granted) {
            if (!folderPrefs.hasConfiguredFolders()) openFolderPicker() else startSync()
        }
    }

    val pickPhotoLauncher = rememberLauncherForActivityResult(
        ActivityResultContracts.PickVisualMedia()
    ) { uri -> if (uri != null) runSearch(uri) }

    val pickForWebSourcingLauncher = rememberLauncherForActivityResult(
        ActivityResultContracts.PickVisualMedia()
    ) { uri -> if (uri != null) openWebSourcingForUri(uri) }

    val addAnglePhotoLauncher = rememberLauncherForActivityResult(
        ActivityResultContracts.PickVisualMedia()
    ) { uri ->
        val primary = queryUri
        if (uri != null && primary != null) {
            val nextAngles = (extraAngleUris + uri).distinct().take(2)
            runSearch(primary, crop = queryCrop, excludeId = queryExcludeId, extraAngles = nextAngles)
        }
    }

    val takePictureLauncher = rememberLauncherForActivityResult(
        ActivityResultContracts.TakePicture()
    ) { ok ->
        val uri = pendingCameraUri
        if (ok && uri != null) runSearch(uri)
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
        if (granted) launchCamera() else showToast("需要相机权限才能拍照")
    }

    LaunchedEffect(Unit) {
        withContext(Dispatchers.IO) { ScanHistoryStore.cleanupStaleCache(context) }
        checkUpdates(manual = false)
    }

    LaunchedEffect(hasGalleryPerm) {
        if (hasGalleryPerm) {
            refreshStats()
            val cnt = withContext(Dispatchers.IO) { db.count() }
            if (cnt == 0) {
                if (db.upgradedFromLegacyModel) {
                    showToast("已升级「AI 抠图去背景 · 纯外形引擎」，请选择目录重建纯外形索引")
                    openFolderPicker()
                } else if (!folderPrefs.hasConfiguredFolders()) {
                    openFolderPicker()
                } else {
                    startSync()
                }
            } else {
                withContext(Dispatchers.IO) { db.loadAll() }
            }
        }
    }

    LaunchedEffect(incomingSharedUri, hasGalleryPerm) {
        if (incomingSharedUri != null) {
            activeTab = 0
            if (hasGalleryPerm) {
                runSearch(incomingSharedUri)
                onConsumeSharedUri()
            } else {
                galleryPermLauncher.launch(galleryPermission)
            }
        }
    }

    val formattedCount = remember(indexedCount) {
        NumberFormat.getNumberInstance(Locale.US).format(indexedCount)
    }

    Box(
        modifier = Modifier
            .fillMaxSize()
            .background(MinimalPalette.Bg)
            .statusBarsPadding()
            .navigationBarsPadding()
    ) {
        if (activeTab == 1) {
            Box(
                modifier = Modifier
                    .fillMaxSize()
                    .padding(horizontal = 18.dp)
            ) {
                ScannerTabContent(
                    engine = engine,
                    ocrEngine = ocrEngine,
                    onToast = ::showToast
                )
            }
        } else {
        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(horizontal = 18.dp)
        ) {
            // Minimalist Editorial Header — single line, zero wrap/truncation
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(top = 14.dp, bottom = 14.dp),
                verticalAlignment = Alignment.CenterVertically
            ) {
                Column(modifier = Modifier.weight(1f)) {
                    Text(
                        text = "以图找图",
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
                                .background(if (isIndexing) MinimalPalette.UpdateDot else MinimalPalette.ReadyDot)
                        )
                        Spacer(Modifier.width(6.dp))
                        val scopeText = if (indexedBucketScope.isEmpty()) "全相册" else "${indexedBucketScope.size}目录"
                        Text(
                            text = "$formattedCount 张 · $scopeText · 离线",
                            color = MinimalPalette.Muted,
                            fontSize = 12.sp,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis
                        )
                    }
                }

                Spacer(Modifier.width(8.dp))
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    MinimalIconButton(
                        icon = Icons.Default.FolderOpen,
                        contentDescription = "索引目录",
                        enabled = !isIndexing,
                        onClick = { if (hasGalleryPerm) openFolderPicker() else galleryPermLauncher.launch(galleryPermission) }
                    )
                    MinimalIconButton(
                        icon = Icons.Default.SystemUpdate,
                        contentDescription = "检查更新",
                        showDot = availableUpdate != null,
                        onClick = { if (availableUpdate != null) showUpdateDialog = true else checkUpdates(manual = true) }
                    )
                    MinimalIconButton(
                        icon = Icons.Default.Refresh,
                        contentDescription = "同步索引",
                        enabled = !isIndexing,
                        onClick = { if (hasGalleryPerm) startSync() else galleryPermLauncher.launch(galleryPermission) }
                    )
                }
            }

            // Subtle OTA update pill (only when a newer release exists)
            availableUpdate?.let { upd ->
                Surface(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(bottom = 12.dp)
                        .clip(RoundedCornerShape(14.dp))
                        .clickable { showUpdateDialog = true },
                    shape = RoundedCornerShape(14.dp),
                    color = MinimalPalette.SurfaceAlt,
                    border = BorderStroke(0.8.dp, Color(0x55F59E0B))
                ) {
                    Row(
                        modifier = Modifier.padding(horizontal = 14.dp, vertical = 10.dp),
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Box(
                            modifier = Modifier
                                .size(7.dp)
                                .clip(CircleShape)
                                .background(MinimalPalette.UpdateDot)
                        )
                        Spacer(Modifier.width(10.dp))
                        Text(
                            text = "新版本 ${upd.versionTag} 已就绪，点击应用内直接升级",
                            color = MinimalPalette.Ivory,
                            fontSize = 12.sp,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis,
                            modifier = Modifier.weight(1f)
                        )
                    }
                }
            }

            // Indexing progress strip
            if (isIndexing) {
                val prog = indexProgress
                Surface(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(bottom = 12.dp),
                    shape = RoundedCornerShape(14.dp),
                    color = MinimalPalette.Surface,
                    border = BorderStroke(0.8.dp, MinimalPalette.Hairline)
                ) {
                    Column(modifier = Modifier.padding(14.dp)) {
                        val txt = if (prog != null && prog.total > 0) {
                            "AI 抠图去背景 · 提取纯外形特征  ${prog.processed} / ${prog.total}"
                        } else {
                            "正在扫描新增照片…"
                        }
                        Text(txt, color = MinimalPalette.Platinum, fontSize = 12.sp, maxLines = 1, overflow = TextOverflow.Ellipsis)
                        Spacer(Modifier.height(8.dp))
                        if (prog != null && prog.total > 0) {
                            LinearProgressIndicator(
                                progress = { prog.processed.toFloat() / prog.total.toFloat() },
                                color = MinimalPalette.Ivory,
                                trackColor = MinimalPalette.SurfaceAlt,
                                modifier = Modifier.fillMaxWidth().height(3.dp).clip(RoundedCornerShape(4.dp))
                            )
                        } else {
                            LinearProgressIndicator(
                                color = MinimalPalette.Ivory,
                                trackColor = MinimalPalette.SurfaceAlt,
                                modifier = Modifier.fillMaxWidth().height(3.dp).clip(RoundedCornerShape(4.dp))
                            )
                        }
                    }
                }
            }

            if (!hasGalleryPerm) {
                // Minimalist permission onboarding card
                Surface(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(top = 18.dp),
                    shape = RoundedCornerShape(24.dp),
                    color = MinimalPalette.Surface,
                    border = BorderStroke(0.8.dp, MinimalPalette.Hairline)
                ) {
                    Column(
                        modifier = Modifier.padding(24.dp),
                        horizontalAlignment = Alignment.CenterHorizontally
                    ) {
                        ViewfinderMark(modifier = Modifier.size(54.dp))
                        Spacer(Modifier.height(16.dp))
                        Text("授权本地相册", color = MinimalPalette.Ivory, fontSize = 18.sp, fontWeight = FontWeight.SemiBold)
                        Spacer(Modifier.height(6.dp))
                        Text(
                            text = "特征提取与检索全程在手机离线完成，绝不上传任何照片",
                            color = MinimalPalette.Muted,
                            fontSize = 13.sp,
                            textAlign = TextAlign.Center
                        )
                        Spacer(Modifier.height(20.dp))
                        Button(
                            modifier = Modifier.fillMaxWidth().height(50.dp),
                            shape = RoundedCornerShape(14.dp),
                            contentPadding = PaddingValues(horizontal = 12.dp, vertical = 0.dp),
                            colors = ButtonDefaults.buttonColors(
                                containerColor = MinimalPalette.Ivory,
                                contentColor = MinimalPalette.Ink
                            ),
                            onClick = { galleryPermLauncher.launch(galleryPermission) }
                        ) {
                            Text("允许访问并选择目录", fontSize = 15.sp, fontWeight = FontWeight.SemiBold, maxLines = 1, softWrap = false)
                        }
                    }
                }
            } else if (queryUri == null) {
                // === HOME VIEW: Editorial Hero Search Card + Quick Recent Filmstrip ===
                Column(
                    modifier = Modifier
                        .weight(1f)
                        .fillMaxWidth()
                        .verticalScroll(rememberScrollState())
                        .padding(bottom = 86.dp)
                ) {
                if (buckets.isNotEmpty()) {
                    LazyRow(
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                        modifier = Modifier.padding(bottom = 16.dp)
                    ) {
                        item {
                            MinimalChipPill(
                                label = "全部 $formattedCount",
                                selected = selectedFilterBuckets.isEmpty(),
                                onClick = { selectedFilterBuckets = emptySet() }
                            )
                        }
                        items(buckets, key = { it.name }) { bucket ->
                            val isSel = bucket.name in selectedFilterBuckets
                            MinimalChipPill(
                                label = "${bucket.name} · ${bucket.count}",
                                selected = isSel,
                                onClick = {
                                    selectedFilterBuckets = if (isSel) selectedFilterBuckets - bucket.name else selectedFilterBuckets + bucket.name
                                }
                            )
                        }
                    }
                }

                // Hero Search Focus Card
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
                        .padding(horizontal = 20.dp, vertical = 26.dp)
                ) {
                    Column(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalAlignment = Alignment.CenterHorizontally
                    ) {
                        ViewfinderMark(modifier = Modifier.size(60.dp))
                        Spacer(Modifier.height(16.dp))
                        Text(
                            text = "以图搜图 · 毫秒锁定",
                            color = MinimalPalette.Ivory,
                            fontSize = 19.sp,
                            fontWeight = FontWeight.SemiBold,
                            letterSpacing = (-0.2).sp,
                            maxLines = 1
                        )
                        Spacer(Modifier.height(6.dp))
                        Text(
                            text = "AI 离线抠图去背景 · 纯产品外形精准搜",
                            color = MinimalPalette.Muted,
                            fontSize = 12.sp,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis
                        )
                        Spacer(Modifier.height(22.dp))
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
                                onClick = {
                                    pickPhotoLauncher.launch(
                                        PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly)
                                    )
                                }
                            ) {
                                Icon(Icons.Default.PhotoLibrary, contentDescription = null, modifier = Modifier.size(17.dp))
                                Spacer(Modifier.width(6.dp))
                                Text(
                                    text = "相册选图",
                                    fontSize = 14.sp,
                                    fontWeight = FontWeight.SemiBold,
                                    maxLines = 1,
                                    softWrap = false,
                                    overflow = TextOverflow.Ellipsis
                                )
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
                                    if (ContextCompat.checkSelfPermission(context, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
                                        launchCamera()
                                    } else {
                                        cameraPermLauncher.launch(Manifest.permission.CAMERA)
                                    }
                                }
                            ) {
                                Icon(Icons.Default.CameraAlt, contentDescription = null, modifier = Modifier.size(17.dp))
                                Spacer(Modifier.width(6.dp))
                                Text(
                                    text = "拍照搜图",
                                    fontSize = 14.sp,
                                    fontWeight = FontWeight.Medium,
                                    maxLines = 1,
                                    softWrap = false,
                                    overflow = TextOverflow.Ellipsis
                                )
                            }
                        }
                        Spacer(Modifier.height(10.dp))
                        OutlinedButton(
                            modifier = Modifier.fillMaxWidth().height(44.dp),
                            shape = RoundedCornerShape(13.dp),
                            contentPadding = PaddingValues(horizontal = 12.dp, vertical = 0.dp),
                            border = BorderStroke(0.7.dp, MinimalPalette.Hairline),
                            colors = ButtonDefaults.outlinedButtonColors(
                                containerColor = MinimalPalette.Bg,
                                contentColor = MinimalPalette.Platinum
                            ),
                            onClick = {
                                pickForWebSourcingLauncher.launch(
                                    PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly)
                                )
                            }
                        ) {
                            Icon(Icons.Default.Public, contentDescription = null, modifier = Modifier.size(16.dp))
                            Spacer(Modifier.width(6.dp))
                            Text(
                                text = "全网找款 · 1688 / 淘宝 / 拼多多 / Lens / Yandex",
                                fontSize = 12.5.sp,
                                fontWeight = FontWeight.Medium,
                                maxLines = 1,
                                softWrap = false,
                                overflow = TextOverflow.Ellipsis
                            )
                        }
                    }
                }

                Spacer(Modifier.height(12.dp))

                // Subtle strictly-single-line WeChat share pill
                Surface(
                    modifier = Modifier.fillMaxWidth(),
                    shape = RoundedCornerShape(100.dp),
                    color = MinimalPalette.Surface,
                    border = BorderStroke(0.6.dp, Color(0xFF1F1F25))
                ) {
                    Text(
                        text = "微信长按图片 → 分享到「以图找图」直接搜",
                        color = MinimalPalette.Muted,
                        fontSize = 11.5.sp,
                        maxLines = 1,
                        softWrap = false,
                        overflow = TextOverflow.Ellipsis,
                        textAlign = TextAlign.Center,
                        modifier = Modifier.padding(horizontal = 14.dp, vertical = 10.dp)
                    )
                }

                // Editorial recent gallery strip (tap any photo to find similar)
                if (recentPhotos.isNotEmpty()) {
                    Spacer(Modifier.height(20.dp))
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Text(
                            text = "最近照片",
                            color = MinimalPalette.Platinum,
                            fontSize = 14.sp,
                            fontWeight = FontWeight.Medium,
                            modifier = Modifier.weight(1f)
                        )
                        Text(
                            text = "轻点直接找相似",
                            color = MinimalPalette.Subtle,
                            fontSize = 12.sp
                        )
                    }
                    Spacer(Modifier.height(10.dp))
                    LazyRow(
                        horizontalArrangement = Arrangement.spacedBy(10.dp),
                        contentPadding = PaddingValues(bottom = 16.dp)
                    ) {
                        items(recentPhotos, key = { it.mediaId }) { photo ->
                            AsyncImage(
                                model = Uri.parse(photo.uri),
                                contentDescription = photo.displayName,
                                contentScale = ContentScale.Crop,
                                modifier = Modifier
                                    .width(96.dp)
                                    .height(122.dp)
                                    .clip(RoundedCornerShape(14.dp))
                                    .border(0.6.dp, MinimalPalette.Hairline, RoundedCornerShape(14.dp))
                                    .clickable {
                                        runSearch(Uri.parse(photo.uri), excludeId = photo.mediaId)
                                    }
                            )
                        }
                    }
                }
                }
            } else {
                // === ACTIVE SEARCH RESULTS VIEW ===
                if (buckets.isNotEmpty()) {
                    LazyRow(
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                        modifier = Modifier.padding(bottom = 10.dp)
                    ) {
                        item {
                            MinimalChipPill(
                                label = "全部",
                                selected = selectedFilterBuckets.isEmpty(),
                                onClick = {
                                    selectedFilterBuckets = emptySet()
                                    queryFeatures?.let { rerankCachedFeatures(it, filterBuckets = emptySet()) }
                                }
                            )
                        }
                        items(buckets, key = { it.name }) { bucket ->
                            val isSel = bucket.name in selectedFilterBuckets
                            MinimalChipPill(
                                label = "${bucket.name} · ${bucket.count}",
                                selected = isSel,
                                onClick = {
                                    val next = if (isSel) selectedFilterBuckets - bucket.name else selectedFilterBuckets + bucket.name
                                    selectedFilterBuckets = next
                                    queryFeatures?.let { rerankCachedFeatures(it, filterBuckets = next) }
                                }
                            )
                        }
                    }
                }

                // Compact Glass Query Control Card
                Surface(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(bottom = 10.dp),
                    shape = RoundedCornerShape(20.dp),
                    color = MinimalPalette.Surface,
                    border = BorderStroke(0.8.dp, MinimalPalette.Hairline)
                ) {
                    Column(modifier = Modifier.padding(12.dp)) {
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            AsyncImage(
                                model = queryUri,
                                contentDescription = "目标图（点此框选商品）",
                                contentScale = ContentScale.Crop,
                                modifier = Modifier
                                    .size(54.dp)
                                    .clip(RoundedCornerShape(12.dp))
                                    .border(0.8.dp, MinimalPalette.Hairline, RoundedCornerShape(12.dp))
                                    .clickable { showCropDialog = true }
                            )
                            Spacer(Modifier.width(12.dp))
                            Column(modifier = Modifier.weight(1f)) {
                                val angleSuffix = if (extraAngleUris.isNotEmpty()) " · ${1 + extraAngleUris.size}图联合" else ""
                                val cropTag = when {
                                    !queryCrop.isFullFrame() -> "已框选商品主体$angleSuffix"
                                    queryFeatures?.autoDetectedBox != null -> "已自动锁定主体$angleSuffix"
                                    else -> "智能局部外形$angleSuffix"
                                }
                                Text(
                                    text = cropTag,
                                    color = MinimalPalette.Ivory,
                                    fontSize = 14.sp,
                                    fontWeight = FontWeight.SemiBold,
                                    maxLines = 1,
                                    overflow = TextOverflow.Ellipsis
                                )
                                Spacer(Modifier.height(2.dp))
                                val hasZoomVerified = results.any { it.isZoomVerified }
                                val hasReranked = results.any { it.isReranked }
                                val sub = when {
                                    isSearching -> "DINOv3 提取商品外形特征…"
                                    isReranking -> "找到 ${results.size} 张 · ${searchStageLabel.ifBlank { "局部外形精排中…" }}"
                                    hasZoomVerified -> "找到 ${results.size} 张 · 贴脸外形复核完成"
                                    hasReranked -> "找到 ${results.size} 张 · 局部外形比对完成"
                                    else -> "找到 ${results.size} 张 · ${searchMs}ms"
                                }
                                Text(sub, color = MinimalPalette.Muted, fontSize = 12.sp, maxLines = 1, overflow = TextOverflow.Ellipsis)
                            }
                            if (isSearching || isReranking) {
                                CircularProgressIndicator(
                                    modifier = Modifier.size(18.dp),
                                    strokeWidth = 2.dp,
                                    color = MinimalPalette.Ivory
                                )
                            } else {
                                if (extraAngleUris.size < 2) {
                                    Surface(
                                        modifier = Modifier
                                            .clip(RoundedCornerShape(10.dp))
                                            .clickable {
                                                addAnglePhotoLauncher.launch(
                                                    PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly)
                                                )
                                            },
                                        shape = RoundedCornerShape(10.dp),
                                        color = MinimalPalette.SurfaceAlt,
                                        border = BorderStroke(0.8.dp, MinimalPalette.Hairline)
                                    ) {
                                        Text(
                                            text = "+加图",
                                            color = MinimalPalette.Platinum,
                                            fontSize = 12.sp,
                                            fontWeight = FontWeight.Medium,
                                            maxLines = 1,
                                            softWrap = false,
                                            modifier = Modifier.padding(horizontal = 9.dp, vertical = 7.dp)
                                        )
                                    }
                                    Spacer(Modifier.width(5.dp))
                                }
                                Surface(
                                    modifier = Modifier
                                        .clip(RoundedCornerShape(10.dp))
                                        .clickable { showCropDialog = true },
                                    shape = RoundedCornerShape(10.dp),
                                    color = if (queryCrop.isFullFrame()) MinimalPalette.Ivory else MinimalPalette.SurfaceAlt,
                                    border = BorderStroke(0.8.dp, if (queryCrop.isFullFrame()) MinimalPalette.Ivory else MinimalPalette.Hairline)
                                ) {
                                    Row(
                                        modifier = Modifier.padding(horizontal = 9.dp, vertical = 7.dp),
                                        verticalAlignment = Alignment.CenterVertically
                                    ) {
                                        Icon(
                                            Icons.Default.Crop,
                                            contentDescription = null,
                                            tint = if (queryCrop.isFullFrame()) MinimalPalette.Ink else MinimalPalette.Ivory,
                                            modifier = Modifier.size(14.dp)
                                        )
                                        Spacer(Modifier.width(3.dp))
                                        Text(
                                            text = "框选商品",
                                            color = if (queryCrop.isFullFrame()) MinimalPalette.Ink else MinimalPalette.Ivory,
                                            fontSize = 12.sp,
                                            fontWeight = FontWeight.SemiBold,
                                            maxLines = 1,
                                            softWrap = false
                                        )
                                    }
                                }
                                Spacer(Modifier.width(2.dp))
                                IconButton(
                                    modifier = Modifier.size(32.dp),
                                    onClick = {
                                        activeSearchJob?.cancel()
                                        isSearching = false
                                        isReranking = false
                                        searchStageLabel = ""
                                        queryUri = null
                                        extraAngleUris = emptyList()
                                        queryFeatures = null
                                        queryCrop = NormalizedCropRect()
                                        results = emptyList()
                                        multiSelectedIds = emptySet()
                                    }
                                ) {
                                    Icon(Icons.Default.Close, contentDescription = "返回", tint = MinimalPalette.Muted, modifier = Modifier.size(18.dp))
                                }
                            }
                        }

                        Spacer(Modifier.height(10.dp))

                        // Segmented Control for SearchMode
                        Row(
                            modifier = Modifier
                                .fillMaxWidth()
                                .clip(RoundedCornerShape(11.dp))
                                .background(MinimalPalette.Bg)
                                .border(0.6.dp, MinimalPalette.Hairline, RoundedCornerShape(11.dp))
                                .padding(3.dp),
                            horizontalArrangement = Arrangement.spacedBy(3.dp)
                        ) {
                            SearchMode.entries.forEach { mode ->
                                val active = searchMode == mode
                                Box(
                                    modifier = Modifier
                                        .weight(1f)
                                        .clip(RoundedCornerShape(8.dp))
                                        .background(if (active) MinimalPalette.Ivory else Color.Transparent)
                                        .clickable {
                                            searchMode = mode
                                            queryFeatures?.let { rerankCachedFeatures(it, mode = mode) }
                                        }
                                        .padding(vertical = 6.dp),
                                    contentAlignment = Alignment.Center
                                ) {
                                    Text(
                                        text = mode.label,
                                        color = if (active) MinimalPalette.Ink else MinimalPalette.Muted,
                                        fontSize = 12.sp,
                                        fontWeight = if (active) FontWeight.SemiBold else FontWeight.Normal
                                    )
                                }
                            }
                        }

                        Spacer(Modifier.height(8.dp))

                        // Compact action row: AI 16-Grid Visual Judge (long-press to switch Vision AI key) + Web Sourcing Hub
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.spacedBy(8.dp),
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Surface(
                                modifier = Modifier
                                    .weight(1f)
                                    .clip(RoundedCornerShape(10.dp))
                                    .combinedClickable(
                                        enabled = !isSearching && !isAiVisualJudging && results.isNotEmpty(),
                                        onClick = { runAiVisualJudge() },
                                        onLongClick = { showVisionJudgeConfig = true }
                                    ),
                                shape = RoundedCornerShape(10.dp),
                                color = Color(0xFF1E1B14),
                                border = BorderStroke(0.7.dp, Color(0x55F59E0B))
                            ) {
                                Row(
                                    modifier = Modifier.padding(horizontal = 10.dp, vertical = 7.dp),
                                    horizontalArrangement = Arrangement.Center,
                                    verticalAlignment = Alignment.CenterVertically
                                ) {
                                    if (isAiVisualJudging) {
                                        CircularProgressIndicator(
                                            modifier = Modifier.size(13.dp),
                                            strokeWidth = 1.8.dp,
                                            color = Color(0xFFFBBF24)
                                        )
                                    } else {
                                        Icon(
                                            Icons.Default.AutoAwesome,
                                            contentDescription = null,
                                            tint = Color(0xFFFBBF24),
                                            modifier = Modifier.size(14.dp)
                                        )
                                    }
                                    Spacer(Modifier.width(5.dp))
                                    Text(
                                        text = if (isAiVisualJudging) "AI 看图终审中…" else "AI 十六宫格终审",
                                        color = Color(0xFFFEF3C7),
                                        fontSize = 12.sp,
                                        fontWeight = FontWeight.Medium,
                                        maxLines = 1,
                                        softWrap = false,
                                        overflow = TextOverflow.Ellipsis
                                    )
                                }
                            }
                            Surface(
                                modifier = Modifier
                                    .weight(1f)
                                    .clip(RoundedCornerShape(10.dp))
                                    .clickable(enabled = queryUri != null) {
                                        queryUri?.let { u ->
                                            openWebSourcingForUri(
                                                uri = u,
                                                manualCrop = queryCrop,
                                                autoBox = queryFeatures?.autoDetectedBox
                                            )
                                        }
                                    },
                                shape = RoundedCornerShape(10.dp),
                                color = MinimalPalette.SurfaceAlt,
                                border = BorderStroke(0.7.dp, MinimalPalette.Hairline)
                            ) {
                                Row(
                                    modifier = Modifier.padding(horizontal = 10.dp, vertical = 7.dp),
                                    horizontalArrangement = Arrangement.Center,
                                    verticalAlignment = Alignment.CenterVertically
                                ) {
                                    Icon(
                                        Icons.Default.Public,
                                        contentDescription = null,
                                        tint = MinimalPalette.Ivory,
                                        modifier = Modifier.size(14.dp)
                                    )
                                    Spacer(Modifier.width(5.dp))
                                    Text(
                                        text = "全网找同款",
                                        color = MinimalPalette.Ivory,
                                        fontSize = 12.sp,
                                        fontWeight = FontWeight.Medium,
                                        maxLines = 1,
                                        softWrap = false,
                                        overflow = TextOverflow.Ellipsis
                                    )
                                }
                            }
                        }

                        // Compact threshold slider
                        Row(
                            modifier = Modifier
                                .fillMaxWidth()
                                .padding(top = 4.dp),
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Text(
                                text = "阈值 ${(minScoreThreshold * 100).roundToInt()}%",
                                color = MinimalPalette.Muted,
                                fontSize = 11.sp
                            )
                            Spacer(Modifier.width(8.dp))
                            Slider(
                                value = minScoreThreshold,
                                onValueChange = { minScoreThreshold = it },
                                onValueChangeFinished = {
                                    queryFeatures?.let { rerankCachedFeatures(it, minScore = minScoreThreshold) }
                                },
                                valueRange = 0.20f..0.85f,
                                colors = SliderDefaults.colors(
                                    thumbColor = MinimalPalette.Ivory,
                                    activeTrackColor = MinimalPalette.Ivory,
                                    inactiveTrackColor = MinimalPalette.SurfaceAlt
                                ),
                                modifier = Modifier.weight(1f).height(28.dp)
                            )
                        }
                    }
                }

                // Multi-select batch share bar
                if (multiSelectedIds.isNotEmpty()) {
                    Surface(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(bottom = 10.dp),
                        shape = RoundedCornerShape(14.dp),
                        color = MinimalPalette.Ivory
                    ) {
                        Row(
                            modifier = Modifier
                                .fillMaxWidth()
                                .padding(horizontal = 14.dp, vertical = 9.dp),
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Text(
                                text = "已选 ${multiSelectedIds.size} 张",
                                color = MinimalPalette.Ink,
                                fontSize = 14.sp,
                                fontWeight = FontWeight.SemiBold,
                                modifier = Modifier.weight(1f)
                            )
                            Text(
                                text = "取消",
                                color = MinimalPalette.Subtle,
                                fontSize = 13.sp,
                                modifier = Modifier
                                    .clickable { multiSelectedIds = emptySet() }
                                    .padding(horizontal = 10.dp, vertical = 4.dp)
                            )
                            Spacer(Modifier.width(6.dp))
                            Surface(
                                modifier = Modifier
                                    .clip(RoundedCornerShape(10.dp))
                                    .clickable {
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
                                    },
                                shape = RoundedCornerShape(10.dp),
                                color = MinimalPalette.Ink
                            ) {
                                Row(
                                    modifier = Modifier.padding(horizontal = 12.dp, vertical = 6.dp),
                                    verticalAlignment = Alignment.CenterVertically
                                ) {
                                    Icon(Icons.Default.Share, contentDescription = null, tint = MinimalPalette.Ivory, modifier = Modifier.size(14.dp))
                                    Spacer(Modifier.width(5.dp))
                                    Text("发微信", color = MinimalPalette.Ivory, fontSize = 13.sp, fontWeight = FontWeight.Medium)
                                }
                            }
                        }
                    }
                }

                if (results.isEmpty() && !isSearching) {
                    Box(
                        modifier = Modifier.fillMaxSize(),
                        contentAlignment = Alignment.Center
                    ) {
                        Text(
                            text = "当前条件下未命中相似图片\n可尝试点「框选」或调低阈值",
                            color = MinimalPalette.Muted,
                            fontSize = 13.sp,
                            textAlign = TextAlign.Center
                        )
                    }
                } else {
                    LazyVerticalGrid(
                        columns = GridCells.Fixed(2),
                        contentPadding = PaddingValues(bottom = 86.dp),
                        horizontalArrangement = Arrangement.spacedBy(10.dp),
                        verticalArrangement = Arrangement.spacedBy(12.dp),
                        modifier = Modifier.fillMaxSize()
                    ) {
                        items(results, key = { it.photo.mediaId }) { match ->
                            val isSel = match.photo.mediaId in multiSelectedIds
                            MinimalMatchCard(
                                match = match,
                                selected = isSel,
                                onClick = {
                                    if (multiSelectedIds.isNotEmpty()) {
                                        multiSelectedIds = if (isSel) multiSelectedIds - match.photo.mediaId else multiSelectedIds + match.photo.mediaId
                                    } else {
                                        previewMatch = match
                                    }
                                },
                                onLongClick = {
                                    multiSelectedIds = if (isSel) multiSelectedIds - match.photo.mediaId else multiSelectedIds + match.photo.mediaId
                                }
                            )
                        }
                    }
                }
            }
        }
        }

        // Floating Minimalist Bottom Tab Pill: 以图找图 | 扫描王
        Surface(
            modifier = Modifier
                .align(Alignment.BottomCenter)
                .padding(bottom = 14.dp),
            shape = RoundedCornerShape(100.dp),
            color = Color(0xF0151519),
            border = BorderStroke(0.8.dp, MinimalPalette.Hairline),
            shadowElevation = 8.dp
        ) {
            Row(
                modifier = Modifier.padding(4.dp),
                horizontalArrangement = Arrangement.spacedBy(4.dp),
                verticalAlignment = Alignment.CenterVertically
            ) {
                val tabs = listOf("以图找图", "扫描王")
                tabs.forEachIndexed { idx, label ->
                    val selected = activeTab == idx
                    Box(
                        modifier = Modifier
                            .clip(RoundedCornerShape(100.dp))
                            .background(if (selected) MinimalPalette.Ivory else Color.Transparent)
                            .clickable { activeTab = idx }
                            .padding(horizontal = 22.dp, vertical = 9.dp),
                        contentAlignment = Alignment.Center
                    ) {
                        Text(
                            text = label,
                            color = if (selected) MinimalPalette.Ink else MinimalPalette.Muted,
                            fontSize = 13.sp,
                            fontWeight = if (selected) FontWeight.SemiBold else FontWeight.Medium,
                            maxLines = 1,
                            softWrap = false
                        )
                    }
                }
            }
        }

        // Transient bottom floating toast capsule (lifted cleanly above bottom tab dock)
        AnimatedVisibility(
            visible = toastMessage != null,
            enter = fadeIn(),
            exit = fadeOut(),
            modifier = Modifier
                .align(Alignment.BottomCenter)
                .padding(bottom = 76.dp, start = 24.dp, end = 24.dp)
        ) {
            toastMessage?.let { msg ->
                Surface(
                    shape = RoundedCornerShape(100.dp),
                    color = Color(0xEE1C1C21),
                    border = BorderStroke(0.8.dp, MinimalPalette.Hairline)
                ) {
                    Text(
                        text = msg,
                        color = MinimalPalette.Ivory,
                        fontSize = 12.sp,
                        modifier = Modifier.padding(horizontal = 16.dp, vertical = 9.dp)
                    )
                }
            }
        }
    }

    if (showCropDialog && queryUri != null) {
        val suggestedCrop = if (!queryCrop.isFullFrame()) {
            queryCrop
        } else {
            queryFeatures?.autoDetectedBox ?: NormalizedCropRect(0.10f, 0.10f, 0.90f, 0.90f)
        }
        SubjectCropDialog(
            uri = queryUri!!,
            initialCrop = suggestedCrop,
            engine = engine,
            onDismiss = { showCropDialog = false },
            onConfirm = { newCrop ->
                showCropDialog = false
                runSearch(queryUri!!, crop = newCrop, excludeId = queryExcludeId, extraAngles = extraAngleUris)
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
                    val res = AppUpdater.downloadApk(context, upd) { p -> updateProgress = p }
                    isDownloadingUpdate = false
                    res.onSuccess { apkFile ->
                        val launched = AppUpdater.installApk(context, apkFile)
                        if (!launched) {
                            updateError = "请先在系统设置中允许「安装未知应用」，返回后再点立即更新。"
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
                runSearch(Uri.parse(match.photo.uri), crop = NormalizedCropRect(), excludeId = match.photo.mediaId)
            },
            onWebSource = {
                previewMatch = null
                openWebSourcingForUri(Uri.parse(match.photo.uri))
            },
            onShare = {
                val shareIntent = Intent(Intent.ACTION_SEND).apply {
                    type = "image/*"
                    putExtra(Intent.EXTRA_STREAM, Uri.parse(match.photo.uri))
                    addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
                }
                context.startActivity(Intent.createChooser(shareIntent, "发送给微信"))
            }
        )
    }

    sourcingSubjectFile?.let { subjectFile ->
        WebSourcingHubDialog(
            subjectFile = subjectFile,
            onDismiss = { sourcingSubjectFile = null },
            onToast = ::showToast
        )
    }

    if (showVisionJudgeConfig) {
        VisionJudgeSettingsDialog(
            context = context,
            onDismiss = { showVisionJudgeConfig = false },
            onSavedAndRun = {
                showVisionJudgeConfig = false
                runAiVisualJudge()
            },
            onToast = ::showToast
        )
    }
}

@Composable
private fun MinimalIconButton(
    icon: ImageVector,
    contentDescription: String,
    enabled: Boolean = true,
    showDot: Boolean = false,
    onClick: () -> Unit
) {
    Box(
        modifier = Modifier
            .size(36.dp)
            .clip(RoundedCornerShape(11.dp))
            .background(MinimalPalette.Surface)
            .border(0.8.dp, MinimalPalette.Hairline, RoundedCornerShape(11.dp))
            .clickable(enabled = enabled, onClick = onClick),
        contentAlignment = Alignment.Center
    ) {
        Icon(
            imageVector = icon,
            contentDescription = contentDescription,
            tint = if (enabled) MinimalPalette.Platinum else MinimalPalette.Subtle,
            modifier = Modifier.size(18.dp)
        )
        if (showDot) {
            Box(
                modifier = Modifier
                    .align(Alignment.TopEnd)
                    .padding(6.dp)
                    .size(6.dp)
                    .clip(CircleShape)
                    .background(MinimalPalette.UpdateDot)
            )
        }
    }
}

@Composable
private fun ViewfinderMark(modifier: Modifier = Modifier) {
    Canvas(modifier = modifier) {
        val w = size.width
        val h = size.height
        val pad = w * 0.12f
        val len = w * 0.22f
        val stroke = w * 0.042f
        val silver = Color(0xFFE4E4E7)

        // Four refined rounded corner brackets
        drawLine(silver, Offset(pad, pad), Offset(pad + len, pad), stroke, StrokeCap.Round)
        drawLine(silver, Offset(pad, pad), Offset(pad, pad + len), stroke, StrokeCap.Round)

        drawLine(silver, Offset(w - pad, pad), Offset(w - pad - len, pad), stroke, StrokeCap.Round)
        drawLine(silver, Offset(w - pad, pad), Offset(w - pad, pad + len), stroke, StrokeCap.Round)

        drawLine(silver, Offset(pad, h - pad), Offset(pad + len, h - pad), stroke, StrokeCap.Round)
        drawLine(silver, Offset(pad, h - pad), Offset(pad, h - pad - len), stroke, StrokeCap.Round)

        drawLine(silver, Offset(w - pad, h - pad), Offset(w - pad - len, h - pad), stroke, StrokeCap.Round)
        drawLine(silver, Offset(w - pad, h - pad), Offset(w - pad, h - pad - len), stroke, StrokeCap.Round)

        // Frosted inner lens ring + focus dot
        drawCircle(
            color = Color(0x66FFFFFF),
            radius = w * 0.22f,
            center = center,
            style = Stroke(width = w * 0.045f)
        )
        drawCircle(
            color = MinimalPalette.Ivory,
            radius = w * 0.045f,
            center = center
        )
    }
}

@OptIn(ExperimentalFoundationApi::class)
@Composable
private fun MinimalMatchCard(
    match: SearchMatch,
    selected: Boolean,
    onClick: () -> Unit,
    onLongClick: () -> Unit
) {
    val pct = (match.score * 100f).roundToInt().coerceIn(0, 100)
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .combinedClickable(onClick = onClick, onLongClick = onLongClick)
    ) {
        Box(
            modifier = Modifier
                .fillMaxWidth()
                .aspectRatio(0.95f)
                .clip(RoundedCornerShape(16.dp))
                .border(
                    width = if (selected) 2.dp else if (match.aiVerdict != null) 1.2.dp else 0.6.dp,
                    color = when {
                        selected -> MinimalPalette.Ivory
                        match.aiVerdict != null -> Color(0x99F59E0B)
                        else -> MinimalPalette.Hairline
                    },
                    shape = RoundedCornerShape(16.dp)
                )
        ) {
            AsyncImage(
                model = Uri.parse(match.photo.uri),
                contentDescription = match.photo.displayName,
                contentScale = ContentScale.Crop,
                modifier = Modifier.fillMaxSize()
            )
            // Subtle warm-amber AI Visual Judge pill at top-left when confirmed by Vision AI
            if (match.aiVerdict != null) {
                Surface(
                    color = Color(0xDD1F1A10),
                    shape = RoundedCornerShape(100.dp),
                    border = BorderStroke(0.6.dp, Color(0x99F59E0B)),
                    modifier = Modifier
                        .align(Alignment.TopStart)
                        .padding(8.dp)
                ) {
                    Text(
                        text = "AI · ${match.aiVerdict}",
                        color = Color(0xFFFDE68A),
                        fontSize = 10.sp,
                        fontWeight = FontWeight.SemiBold,
                        maxLines = 1,
                        softWrap = false,
                        modifier = Modifier.padding(horizontal = 7.dp, vertical = 2.5.dp)
                    )
                }
            }
            // Subtle frosted similarity pill at bottom-left
            Surface(
                color = Color(0xBB09090B),
                shape = RoundedCornerShape(100.dp),
                border = BorderStroke(0.5.dp, Color(0x33FFFFFF)),
                modifier = Modifier
                    .align(Alignment.BottomStart)
                    .padding(8.dp)
            ) {
                Text(
                    text = "$pct%",
                    color = MinimalPalette.Ivory,
                    fontSize = 11.sp,
                    fontWeight = FontWeight.SemiBold,
                    modifier = Modifier.padding(horizontal = 8.dp, vertical = 3.dp)
                )
            }
            if (selected) {
                Box(
                    modifier = Modifier
                        .align(Alignment.TopEnd)
                        .padding(8.dp)
                        .size(22.dp)
                        .clip(CircleShape)
                        .background(MinimalPalette.Ivory),
                    contentAlignment = Alignment.Center
                ) {
                    Icon(
                        Icons.Default.Check,
                        contentDescription = "已选",
                        tint = MinimalPalette.Ink,
                        modifier = Modifier.size(14.dp)
                    )
                }
            }
        }
        Spacer(Modifier.height(6.dp))
        Text(
            text = match.photo.displayName,
            color = MinimalPalette.Platinum,
            fontSize = 12.sp,
            maxLines = 1,
            overflow = TextOverflow.Ellipsis,
            modifier = Modifier.padding(horizontal = 2.dp)
        )
        Text(
            text = if (!match.aiReason.isNullOrBlank()) match.aiReason else match.photo.bucketName,
            color = if (!match.aiReason.isNullOrBlank()) Color(0xFFFDE68A) else MinimalPalette.Subtle,
            fontSize = 11.sp,
            maxLines = 1,
            overflow = TextOverflow.Ellipsis,
            modifier = Modifier.padding(horizontal = 2.dp)
        )
    }
}

private data class Quad<A, B, C, D>(
    val first: A,
    val second: B,
    val third: C,
    val fourth: D
)

private data class Quintuple<A, B, C, D, E>(
    val first: A,
    val second: B,
    val third: C,
    val fourth: D,
    val fifth: E
)
