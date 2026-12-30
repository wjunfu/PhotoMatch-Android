package com.wjunfu.photomatch

import android.annotation.SuppressLint
import android.content.ClipData
import android.content.ClipboardManager
import android.content.ContentValues
import android.content.Context
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.net.Uri
import android.os.Build
import android.os.Environment
import android.provider.MediaStore
import android.util.Base64
import android.view.ViewGroup
import android.webkit.CookieManager
import android.webkit.ValueCallback
import android.webkit.WebChromeClient
import android.webkit.WebResourceRequest
import android.webkit.WebSettings
import android.webkit.WebView
import android.webkit.WebViewClient
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.AutoAwesome
import androidx.compose.material.icons.filled.Close
import androidx.compose.material.icons.filled.ContentCopy
import androidx.compose.material.icons.filled.OpenInBrowser
import androidx.compose.material.icons.filled.Refresh
import androidx.compose.material.icons.filled.SaveAlt
import androidx.compose.material.icons.filled.Share
import androidx.compose.material.icons.filled.Upload
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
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
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.compose.ui.window.Dialog
import androidx.compose.ui.window.DialogProperties
import androidx.core.content.FileProvider
import coil.compose.AsyncImage
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.ByteArrayOutputStream
import java.io.File
import kotlin.math.max
import kotlin.math.roundToInt

/**
 * Native Android App handoff targets for mobile-first visual sourcing (no cramped PC desktop webpages!).
 */
enum class NativeSourcingApp(
    val label: String,
    val subtitle: String,
    val packageNames: List<String>,
    val deepLinks: List<String> = emptyList(),
    val supportsDirectImageShare: Boolean = false
) {
    GOOGLE_LENS(
        label = "Google Lens",
        subtitle = "直传原图秒识海外",
        packageNames = listOf("com.google.ar.lens", "com.google.android.googlequicksearchbox"),
        supportsDirectImageShare = true
    ),
    ALIBABA_1688(
        label = "1688 App",
        subtitle = "存首张直唤源头工厂",
        packageNames = listOf("com.alibaba.wireless"),
        deepLinks = listOf("wireless1688://", "alipays://")
    ),
    TAOBAO(
        label = "淘宝拍立淘",
        subtitle = "存首张直唤拍立淘",
        packageNames = listOf("com.taobao.taobao"),
        deepLinks = listOf("taobao://s.taobao.com/search?q=", "taobao://")
    ),
    PINDUODUO(
        label = "拼多多",
        subtitle = "存首张直唤比价",
        packageNames = listOf("com.xunmeng.pinduoduo"),
        deepLinks = listOf("pinduoduo://")
    )
}

/**
 * Mobile-portrait-friendly built-in WebView fallback engines (strictly Mobile Chrome UA, zero PC desktop sites!).
 */
enum class SourcingEngine(
    val label: String,
    val regionTag: String,
    val entryUrl: String,
    val useDesktopUa: Boolean = false
) {
    BING("Bing 手机视觉", "国内外直连竖屏", "https://www.bing.com/images", false),
    YANDEX("Yandex 手机识图", "海外/俄区原图", "https://yandex.com/images/", false),
    AIPRICE("AiPrice 聚合", "1688/淘宝/拼多多", "https://www.aiprice.com/en/img/search", false)
}

/**
 * Pure-Kotlin generator for mobile-portrait WebView `DataTransfer` & form upload scripts.
 * Runs safely inside the visible WebView with strict Mobile UA; never bypasses logins or CAPTCHAs.
 */
object WebSourcingScripts {

    const val MOBILE_CHROME_UA =
        "Mozilla/5.0 (Linux; Android 14; Pixel 8) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/136.0.0.0 Mobile Safari/537.36"

    fun shouldInjectAutoUpload(engine: SourcingEngine, currentUrl: String?): Boolean {
        if (currentUrl.isNullOrBlank()) return false
        val lower = currentUrl.lowercase()
        if (lower.contains("login.") || lower.contains("/sorry") || lower.contains("/showcaptcha") ||
            lower.contains("passport.") || lower.contains("verify")
        ) {
            return false
        }
        return when (engine) {
            SourcingEngine.BING -> lower.contains("bing.com/images") && !lower.contains("iss=sbiupload")
            SourcingEngine.YANDEX -> (lower.contains("yandex.com/images") || lower.contains("yandex.ru/images") || lower.contains("ya.ru/images")) &&
                !lower.contains("cbir_id=")
            SourcingEngine.AIPRICE -> lower.contains("aiprice.com") && lower.contains("img/search")
        }
    }

    fun buildAutoUploadScript(engine: SourcingEngine, base64Jpeg: String, forceRun: Boolean = false): String {
        val safeB64 = base64Jpeg.replace("\n", "").replace("\r", "").replace("'", "")
        val guard = if (forceRun) "window.__pmRunId = (window.__pmRunId||0)+1;" else """
            if (window.__pmUploadedUrl === location.href) return;
            window.__pmUploadedUrl = location.href;
        """.trimIndent()

        val helpers = """
            function b64ToFile(b64, name) {
              var bin = atob(b64);
              var len = bin.length;
              var bytes = new Uint8Array(len);
              for (var i = 0; i < len; i++) bytes[i] = bin.charCodeAt(i);
              var blob = new Blob([bytes], {type: 'image/jpeg'});
              return { blob: blob, file: new File([blob], name, {type: 'image/jpeg'}) };
            }
            function setInputFile(input, file) {
              var dt = new DataTransfer();
              dt.items.add(file);
              input.files = dt.files;
              input.dispatchEvent(new Event('input', {bubbles: true}));
              input.dispatchEvent(new Event('change', {bubbles: true}));
            }
            function waitNode(selector, timeoutMs) {
              return new Promise(function(resolve) {
                var found = document.querySelector(selector);
                if (found) return resolve(found);
                var obs = new MutationObserver(function() {
                  var el = document.querySelector(selector);
                  if (el) { obs.disconnect(); resolve(el); }
                });
                obs.observe(document.documentElement, {childList: true, subtree: true});
                setTimeout(function() { obs.disconnect(); resolve(document.querySelector(selector)); }, timeoutMs || 6500);
              });
            }
        """.trimIndent()

        val engineLogic = when (engine) {
            SourcingEngine.BING -> """
                var cam = await waitNode('#sb_sbi, #sb_sbip, .camera.icon, button[aria-label*="image"], button[aria-label*="图像"]', 5000);
                if (cam) cam.click();
                var inp = await waitNode('input#sb_fileinput, input[type="file"]', 5500);
                if (inp) {
                  setInputFile(inp, pack.file);
                  return 'bing:uploaded';
                }
                return 'bing:waiting_camera_tap';
            """.trimIndent()

            SourcingEngine.YANDEX -> """
                var cam = await waitNode('button[aria-label*="image"], button[aria-label*="картинк"], .cbir-icon, .input__cbir-button', 4500);
                if (cam) cam.click();
                var inp = await waitNode('input[type="file"][name="upfile"], input[type="file"]', 5500);
                if (inp) {
                  setInputFile(inp, pack.file);
                  return 'yandex:uploaded';
                }
                return 'yandex:waiting_camera_tap';
            """.trimIndent()

            SourcingEngine.AIPRICE -> """
                var inp = await waitNode('input[type="file"]', 6500);
                if (inp) {
                  setInputFile(inp, pack.file);
                  return 'aiprice:uploaded';
                }
                return 'aiprice:waiting_input';
            """.trimIndent()
        }

        return """
            (async function() {
              try {
                $guard
                $helpers
                var pack = b64ToFile('$safeB64', 'product_query.jpg');
                $engineLogic
              } catch (e) {
                return 'err:' + (e && e.message ? e.message : String(e));
              }
            })();
        """.trimIndent()
    }
}

@SuppressLint("SetJavaScriptEnabled")
@Composable
fun WebSourcingHubDialog(
    subjectFile: File,
    onDismiss: () -> Unit,
    onToast: (String) -> Unit
) {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()

    // Mobile-first: start on Native App Launcher Hub; open portrait mobile WebView only when tapped!
    var activeWebEngine by remember { mutableStateOf<SourcingEngine?>(null) }
    var webViewRef by remember { mutableStateOf<WebView?>(null) }
    var pageProgress by remember { mutableIntStateOf(0) }
    var isInjecting by remember { mutableStateOf(false) }

    // Optional AI sourcing keywords
    var showKeywordsSheet by remember { mutableStateOf(false) }
    var isLoadingKeywords by remember { mutableStateOf(false) }
    var keywordsResult by remember { mutableStateOf<SourcingKeywordsResult?>(null) }
    var keywordsError by remember { mutableStateOf<String?>(null) }
    var showVisionConfigDialog by remember { mutableStateOf(false) }

    val subjectUri = remember(subjectFile) {
        FileProvider.getUriForFile(context, "${context.packageName}.fileprovider", subjectFile)
    }

    var base64Payload by remember { mutableStateOf<String?>(null) }
    LaunchedEffect(subjectFile) {
        base64Payload = withContext(Dispatchers.IO) {
            encodeFileToCompactBase64(subjectFile, maxEdge = 780, quality = 84)
        }
    }

    fun triggerInjection(wv: WebView, engine: SourcingEngine, force: Boolean) {
        val b64 = base64Payload ?: return
        if (!force && !WebSourcingScripts.shouldInjectAutoUpload(engine, wv.url)) return
        isInjecting = true
        val js = WebSourcingScripts.buildAutoUploadScript(engine, b64, forceRun = force)
        wv.evaluateJavascript(js) { isInjecting = false }
    }

    fun openMobileWeb(engine: SourcingEngine) {
        activeWebEngine = engine
        val wv = webViewRef ?: return
        wv.settings.userAgentString = WebSourcingScripts.MOBILE_CHROME_UA
        wv.loadUrl(engine.entryUrl)
    }

    fun launchNativeSourcingApp(app: NativeSourcingApp) {
        scope.launch {
            if (app.supportsDirectImageShare) {
                // Direct ACTION_SEND image straight into Google Lens / Google App!
                val pm = context.packageManager
                var launched = false
                for (pkg in app.packageNames) {
                    val shareIntent = Intent(Intent.ACTION_SEND).apply {
                        type = "image/jpeg"
                        putExtra(Intent.EXTRA_STREAM, subjectUri)
                        addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
                        setPackage(pkg)
                    }
                    if (shareIntent.resolveActivity(pm) != null) {
                        try {
                            context.startActivity(shareIntent)
                            launched = true
                            break
                        } catch (_: Throwable) {
                        }
                    }
                }
                if (launched) {
                    onToast("已将商品图直传 ${app.label}")
                } else {
                    val chooser = Intent(Intent.ACTION_SEND).apply {
                        type = "image/jpeg"
                        putExtra(Intent.EXTRA_STREAM, subjectUri)
                        addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
                    }
                    context.startActivity(Intent.createChooser(chooser, "选择本机识图 App"))
                    onToast("未检测到 ${app.label}，已打开系统识图分享")
                }
                return@launch
            }

            // Domestic e-commerce apps (1688 / Taobao / PDD): save clean subject as newest gallery photo #1 + launch native app!
            val savedUri = withContext(Dispatchers.IO) { saveSubjectToGallery(context, subjectFile) }
            val pm = context.packageManager
            var launched = false
            for (pkg in app.packageNames) {
                val launchIntent = pm.getLaunchIntentForPackage(pkg)
                if (launchIntent != null) {
                    try {
                        launchIntent.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
                        context.startActivity(launchIntent)
                        launched = true
                        break
                    } catch (_: Throwable) {
                    }
                }
            }
            if (!launched) {
                for (scheme in app.deepLinks) {
                    try {
                        val i = Intent(Intent.ACTION_VIEW, Uri.parse(scheme)).apply {
                            addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
                        }
                        context.startActivity(i)
                        launched = true
                        break
                    } catch (_: Throwable) {
                    }
                }
            }
            if (launched) {
                onToast(
                    if (savedUri != null) "商品图已存相册第 1 张，在 ${app.label} 点相机即可秒搜"
                    else "已打开 ${app.label}，点相机识图即可"
                )
            } else {
                onToast(
                    if (savedUri != null) "未安装 ${app.label}，商品图已存入相册首位；也可点下方手机网页直搜"
                    else "未安装 ${app.label}，可点下方手机网页直搜"
                )
            }
        }
    }

    fun launchSystemImageShare() {
        val share = Intent(Intent.ACTION_SEND).apply {
            type = "image/jpeg"
            putExtra(Intent.EXTRA_STREAM, subjectUri)
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        }
        context.startActivity(Intent.createChooser(share, "发送到识图 App / 微信 / 小红书"))
    }

    fun runAiKeywords() {
        val cfg = VisionJudgePrefs(context).load()
        if (!cfg.isConfigured || !cfg.provider.supportsVision) {
            showVisionConfigDialog = true
            return
        }
        showKeywordsSheet = true
        isLoadingKeywords = true
        keywordsError = null
        scope.launch {
            val bmp = withContext(Dispatchers.IO) { BitmapFactory.decodeFile(subjectFile.absolutePath) }
            if (bmp == null) {
                isLoadingKeywords = false
                keywordsError = "无法读取商品图"
                return@launch
            }
            val res = try {
                VisualAiReranker.generateSourcingKeywords(bmp, cfg)
            } finally {
                bmp.recycle()
            }
            isLoadingKeywords = false
            res.onSuccess { keywordsResult = it }
                .onFailure { keywordsError = it.message ?: "AI 生成失败" }
        }
    }

    DisposableEffect(Unit) {
        onDispose {
            try {
                webViewRef?.stopLoading()
                webViewRef?.destroy()
            } catch (_: Throwable) {
            }
            webViewRef = null
        }
    }

    Dialog(
        onDismissRequest = onDismiss,
        properties = DialogProperties(usePlatformDefaultWidth = false, dismissOnClickOutside = false)
    ) {
        Column(
            modifier = Modifier
                .fillMaxSize()
                .background(MinimalPalette.Bg)
        ) {
            // Top bar
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .background(MinimalPalette.Surface)
                    .padding(horizontal = 14.dp, vertical = 10.dp),
                verticalAlignment = Alignment.CenterVertically
            ) {
                AsyncImage(
                    model = subjectUri,
                    contentDescription = "待搜商品",
                    contentScale = ContentScale.Crop,
                    modifier = Modifier
                        .size(36.dp)
                        .clip(RoundedCornerShape(9.dp))
                        .border(0.8.dp, MinimalPalette.Hairline, RoundedCornerShape(9.dp))
                )
                Spacer(Modifier.width(10.dp))
                Column(modifier = Modifier.weight(1f)) {
                    Text(
                        text = if (activeWebEngine == null) "手机全网找款" else activeWebEngine!!.label,
                        color = MinimalPalette.Ivory,
                        fontSize = 15.5.sp,
                        fontWeight = FontWeight.SemiBold,
                        maxLines = 1
                    )
                    Text(
                        text = if (activeWebEngine == null) "原生 App 一键直达 · 手机竖屏网页兜底" else "${activeWebEngine!!.regionTag} · 手机竖屏适配",
                        color = MinimalPalette.Muted,
                        fontSize = 11.5.sp,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis
                    )
                }
                if (activeWebEngine != null) {
                    Surface(
                        modifier = Modifier
                            .clip(RoundedCornerShape(8.dp))
                            .clickable { activeWebEngine = null },
                        shape = RoundedCornerShape(8.dp),
                        color = MinimalPalette.SurfaceAlt,
                        border = BorderStroke(0.7.dp, MinimalPalette.Hairline)
                    ) {
                        Text(
                            text = "切回 App",
                            color = MinimalPalette.Ivory,
                            fontSize = 11.5.sp,
                            modifier = Modifier.padding(horizontal = 9.dp, vertical = 5.dp)
                        )
                    }
                    Spacer(Modifier.width(4.dp))
                    IconButton(modifier = Modifier.size(34.dp), onClick = { webViewRef?.reload() }) {
                        Icon(Icons.Default.Refresh, contentDescription = "刷新", tint = MinimalPalette.Platinum, modifier = Modifier.size(18.dp))
                    }
                }
                IconButton(modifier = Modifier.size(34.dp), onClick = onDismiss) {
                    Icon(Icons.Default.Close, contentDescription = "关闭", tint = MinimalPalette.Ivory, modifier = Modifier.size(20.dp))
                }
            }

            if (activeWebEngine == null) {
                // === MOBILE-FIRST NATIVE APP LAUNCHER HUB ===
                Column(
                    modifier = Modifier
                        .weight(1f)
                        .verticalScroll(rememberScrollState())
                        .padding(horizontal = 16.dp, vertical = 14.dp),
                    verticalArrangement = Arrangement.spacedBy(14.dp)
                ) {
                    // Product preview banner
                    Surface(
                        modifier = Modifier.fillMaxWidth(),
                        shape = RoundedCornerShape(18.dp),
                        color = MinimalPalette.Surface,
                        border = BorderStroke(0.8.dp, MinimalPalette.Hairline)
                    ) {
                        Row(
                            modifier = Modifier.padding(12.dp),
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            AsyncImage(
                                model = subjectUri,
                                contentDescription = "裁剪主体",
                                contentScale = ContentScale.Crop,
                                modifier = Modifier
                                    .size(72.dp)
                                    .clip(RoundedCornerShape(12.dp))
                                    .border(0.8.dp, MinimalPalette.Hairline, RoundedCornerShape(12.dp))
                            )
                            Spacer(Modifier.width(12.dp))
                            Column(modifier = Modifier.weight(1f)) {
                                Text(
                                    text = "已准备好商品主体图",
                                    color = MinimalPalette.Ivory,
                                    fontSize = 14.5.sp,
                                    fontWeight = FontWeight.SemiBold
                                )
                                Spacer(Modifier.height(4.dp))
                                Text(
                                    text = "优先直唤手机已装 App（原生竖屏、免验证码），未装 App 时可用下方手机版网页。",
                                    color = MinimalPalette.Muted,
                                    fontSize = 12.sp,
                                    lineHeight = 17.sp
                                )
                            }
                        }
                    }

                    // Section 1: Native Mobile Apps (2x2 Grid)
                    Text(
                        text = "原生 App 一键搜（最流畅）",
                        color = MinimalPalette.Platinum,
                        fontSize = 12.5.sp,
                        fontWeight = FontWeight.SemiBold
                    )

                    val apps = NativeSourcingApp.entries
                    Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
                        for (rowIdx in apps.indices step 2) {
                            Row(
                                modifier = Modifier.fillMaxWidth(),
                                horizontalArrangement = Arrangement.spacedBy(10.dp)
                            ) {
                                NativeAppCard(
                                    app = apps[rowIdx],
                                    modifier = Modifier.weight(1f),
                                    onClick = { launchNativeSourcingApp(apps[rowIdx]) }
                                )
                                if (rowIdx + 1 < apps.size) {
                                    NativeAppCard(
                                        app = apps[rowIdx + 1],
                                        modifier = Modifier.weight(1f),
                                        onClick = { launchNativeSourcingApp(apps[rowIdx + 1]) }
                                    )
                                } else {
                                    Spacer(Modifier.weight(1f))
                                }
                            }
                        }
                    }

                    // Quick universal actions: System Share + Save to Gallery #1
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.spacedBy(10.dp)
                    ) {
                        Surface(
                            modifier = Modifier
                                .weight(1f)
                                .clip(RoundedCornerShape(14.dp))
                                .clickable { launchSystemImageShare() },
                            shape = RoundedCornerShape(14.dp),
                            color = MinimalPalette.Ivory
                        ) {
                            Row(
                                modifier = Modifier.padding(horizontal = 12.dp, vertical = 12.dp),
                                horizontalArrangement = Arrangement.Center,
                                verticalAlignment = Alignment.CenterVertically
                            ) {
                                Icon(Icons.Default.Share, contentDescription = null, tint = MinimalPalette.Ink, modifier = Modifier.size(16.dp))
                                Spacer(Modifier.width(6.dp))
                                Text("系统分享识图", color = MinimalPalette.Ink, fontSize = 13.sp, fontWeight = FontWeight.SemiBold, maxLines = 1)
                            }
                        }
                        Surface(
                            modifier = Modifier
                                .weight(1f)
                                .clip(RoundedCornerShape(14.dp))
                                .clickable {
                                    scope.launch {
                                        val saved = withContext(Dispatchers.IO) { saveSubjectToGallery(context, subjectFile) }
                                        onToast(if (saved != null) "已存相册第 1 张" else "保存失败")
                                    }
                                },
                            shape = RoundedCornerShape(14.dp),
                            color = MinimalPalette.SurfaceAlt,
                            border = BorderStroke(0.8.dp, MinimalPalette.Hairline)
                        ) {
                            Row(
                                modifier = Modifier.padding(horizontal = 12.dp, vertical = 12.dp),
                                horizontalArrangement = Arrangement.Center,
                                verticalAlignment = Alignment.CenterVertically
                            ) {
                                Icon(Icons.Default.SaveAlt, contentDescription = null, tint = MinimalPalette.Ivory, modifier = Modifier.size(16.dp))
                                Spacer(Modifier.width(6.dp))
                                Text("存相册首位", color = MinimalPalette.Ivory, fontSize = 13.sp, fontWeight = FontWeight.Medium, maxLines = 1)
                            }
                        }
                    }

                    // Section 2: Mobile Portrait WebView Fallback (strictly Mobile UA)
                    Text(
                        text = "手机竖屏网页直搜（无需装 App）",
                        color = MinimalPalette.Platinum,
                        fontSize = 12.5.sp,
                        fontWeight = FontWeight.SemiBold
                    )

                    Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                        SourcingEngine.entries.forEach { engine ->
                            Surface(
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .clip(RoundedCornerShape(14.dp))
                                    .clickable { openMobileWeb(engine) },
                                shape = RoundedCornerShape(14.dp),
                                color = MinimalPalette.Surface,
                                border = BorderStroke(0.8.dp, MinimalPalette.Hairline)
                            ) {
                                Row(
                                    modifier = Modifier.padding(horizontal = 14.dp, vertical = 12.dp),
                                    verticalAlignment = Alignment.CenterVertically
                                ) {
                                    Icon(Icons.Default.OpenInBrowser, contentDescription = null, tint = MinimalPalette.Ivory, modifier = Modifier.size(18.dp))
                                    Spacer(Modifier.width(10.dp))
                                    Column(modifier = Modifier.weight(1f)) {
                                        Text(engine.label, color = MinimalPalette.Ivory, fontSize = 14.sp, fontWeight = FontWeight.Medium)
                                        Text(engine.regionTag, color = MinimalPalette.Muted, fontSize = 11.5.sp)
                                    }
                                    Text("打开", color = MinimalPalette.Platinum, fontSize = 12.sp, fontWeight = FontWeight.Medium)
                                }
                            }
                        }
                    }

                    // Section 3: Compact AI Keywords Action
                    Surface(
                        modifier = Modifier
                            .fillMaxWidth()
                            .clip(RoundedCornerShape(14.dp))
                            .clickable { runAiKeywords() },
                        shape = RoundedCornerShape(14.dp),
                        color = Color(0xFF1A1812),
                        border = BorderStroke(0.8.dp, Color(0x55F59E0B))
                    ) {
                        Row(
                            modifier = Modifier.padding(horizontal = 14.dp, vertical = 12.dp),
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Icon(Icons.Default.AutoAwesome, contentDescription = null, tint = Color(0xFFFBBF24), modifier = Modifier.size(18.dp))
                            Spacer(Modifier.width(10.dp))
                            Column(modifier = Modifier.weight(1f)) {
                                Text("AI 生成中/英/俄搜款词", color = Color(0xFFFEF3C7), fontSize = 13.5.sp, fontWeight = FontWeight.Medium)
                                Text("适合复制去 1688 / Amazon / Ozon 辅助文字找款", color = MinimalPalette.Muted, fontSize = 11.5.sp)
                            }
                            Text("生成", color = Color(0xFFFBBF24), fontSize = 12.sp, fontWeight = FontWeight.SemiBold)
                        }
                    }
                }
            } else {
                // === MOBILE-PORTRAIT WEBVIEW MODE (STRICTLY MOBILE UA) ===
                val engine = activeWebEngine!!

                LazyRow(
                    modifier = Modifier
                        .fillMaxWidth()
                        .background(MinimalPalette.Surface)
                        .padding(horizontal = 10.dp, vertical = 6.dp),
                    horizontalArrangement = Arrangement.spacedBy(7.dp)
                ) {
                    items(SourcingEngine.entries) { item ->
                        val active = item == engine
                        Surface(
                            modifier = Modifier
                                .clip(RoundedCornerShape(100.dp))
                                .clickable { openMobileWeb(item) },
                            shape = RoundedCornerShape(100.dp),
                            color = if (active) MinimalPalette.Ivory else MinimalPalette.SurfaceAlt,
                            border = BorderStroke(0.7.dp, if (active) MinimalPalette.Ivory else MinimalPalette.Hairline)
                        ) {
                            Text(
                                text = item.label,
                                color = if (active) MinimalPalette.Ink else MinimalPalette.Platinum,
                                fontSize = 12.sp,
                                fontWeight = if (active) FontWeight.SemiBold else FontWeight.Normal,
                                maxLines = 1,
                                softWrap = false,
                                modifier = Modifier.padding(horizontal = 12.dp, vertical = 6.dp)
                            )
                        }
                    }
                }

                if (pageProgress in 1..99 || isInjecting) {
                    LinearProgressIndicator(
                        progress = { if (pageProgress in 1..99) pageProgress / 100f else 0.9f },
                        color = MinimalPalette.Ivory,
                        trackColor = MinimalPalette.SurfaceAlt,
                        modifier = Modifier.fillMaxWidth().height(2.dp)
                    )
                }

                Box(modifier = Modifier.weight(1f).fillMaxWidth()) {
                    AndroidView(
                        modifier = Modifier.fillMaxSize(),
                        factory = { ctx ->
                            WebView(ctx).apply {
                                layoutParams = ViewGroup.LayoutParams(
                                    ViewGroup.LayoutParams.MATCH_PARENT,
                                    ViewGroup.LayoutParams.MATCH_PARENT
                                )
                                val cm = CookieManager.getInstance()
                                cm.setAcceptCookie(true)
                                cm.setAcceptThirdPartyCookies(this, true)

                                settings.apply {
                                    javaScriptEnabled = true
                                    domStorageEnabled = true
                                    databaseEnabled = true
                                    loadWithOverviewMode = true
                                    useWideViewPort = true
                                    builtInZoomControls = true
                                    displayZoomControls = false
                                    mixedContentMode = WebSettings.MIXED_CONTENT_COMPATIBILITY_MODE
                                    javaScriptCanOpenWindowsAutomatically = false
                                    userAgentString = WebSourcingScripts.MOBILE_CHROME_UA
                                }

                                webChromeClient = object : WebChromeClient() {
                                    override fun onProgressChanged(view: WebView?, newProgress: Int) {
                                        pageProgress = newProgress
                                    }

                                    override fun onShowFileChooser(
                                        webView: WebView?,
                                        filePathCallback: ValueCallback<Array<Uri>>?,
                                        fileChooserParams: FileChooserParams?
                                    ): Boolean {
                                        filePathCallback?.onReceiveValue(arrayOf(subjectUri))
                                        onToast("已自动填入商品图")
                                        return true
                                    }
                                }

                                webViewClient = object : WebViewClient() {
                                    override fun shouldOverrideUrlLoading(view: WebView?, request: WebResourceRequest?): Boolean {
                                        val url = request?.url?.toString() ?: return false
                                        return !(url.startsWith("http://") || url.startsWith("https://"))
                                    }

                                    override fun onPageFinished(view: WebView?, url: String?) {
                                        super.onPageFinished(view, url)
                                        val cur = activeWebEngine ?: return
                                        if (view != null && WebSourcingScripts.shouldInjectAutoUpload(cur, url)) {
                                            view.postDelayed({ triggerInjection(view, cur, force = false) }, 650L)
                                        }
                                    }
                                }

                                webViewRef = this
                                loadUrl(engine.entryUrl)
                            }
                        }
                    )
                }

                // Bottom action strip for Mobile WebView
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .background(MinimalPalette.Surface)
                        .border(0.6.dp, MinimalPalette.Hairline)
                        .padding(horizontal = 10.dp, vertical = 8.dp),
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    HubActionChip(
                        modifier = Modifier.weight(1f),
                        icon = Icons.Default.Upload,
                        label = "重新传图",
                        highlighted = true,
                        onClick = {
                            val wv = webViewRef
                            if (wv != null) {
                                triggerInjection(wv, engine, force = true)
                                onToast("正在自动上传商品图…")
                            }
                        }
                    )
                    HubActionChip(
                        modifier = Modifier.weight(1f),
                        icon = Icons.Default.Share,
                        label = "系统分享",
                        highlighted = false,
                        onClick = { launchSystemImageShare() }
                    )
                }
            }
        }
    }

    if (showKeywordsSheet) {
        Dialog(onDismissRequest = { showKeywordsSheet = false }) {
            Surface(
                modifier = Modifier
                    .fillMaxWidth()
                    .clip(RoundedCornerShape(22.dp))
                    .border(0.8.dp, MinimalPalette.Hairline, RoundedCornerShape(22.dp)),
                color = MinimalPalette.Surface
            ) {
                Column(
                    modifier = Modifier
                        .padding(18.dp)
                        .verticalScroll(rememberScrollState())
                ) {
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        Icon(Icons.Default.AutoAwesome, contentDescription = null, tint = Color(0xFFFBBF24), modifier = Modifier.size(18.dp))
                        Spacer(Modifier.width(7.dp))
                        Text("AI 全球搜款词", color = MinimalPalette.Ivory, fontSize = 16.sp, fontWeight = FontWeight.SemiBold, modifier = Modifier.weight(1f))
                        IconButton(modifier = Modifier.size(30.dp), onClick = { showKeywordsSheet = false }) {
                            Icon(Icons.Default.Close, contentDescription = "关闭", tint = MinimalPalette.Muted, modifier = Modifier.size(18.dp))
                        }
                    }
                    Spacer(Modifier.height(10.dp))
                    when {
                        isLoadingKeywords -> {
                            Row(
                                modifier = Modifier.fillMaxWidth().padding(vertical = 22.dp),
                                horizontalArrangement = Arrangement.Center,
                                verticalAlignment = Alignment.CenterVertically
                            ) {
                                CircularProgressIndicator(modifier = Modifier.size(18.dp), strokeWidth = 2.dp, color = MinimalPalette.Ivory)
                                Spacer(Modifier.width(10.dp))
                                Text("AI 正在分析单品材质与卖点…", color = MinimalPalette.Muted, fontSize = 13.sp)
                            }
                        }
                        keywordsError != null -> {
                            Text(keywordsError!!, color = Color(0xFFF87171), fontSize = 13.sp)
                        }
                        keywordsResult != null -> {
                            val res = keywordsResult!!
                            if (res.summary.isNotBlank()) {
                                Text(res.summary, color = MinimalPalette.Platinum, fontSize = 13.sp)
                                Spacer(Modifier.height(12.dp))
                            }
                            KeywordGroup("中文搜款（1688 / 淘宝 / 拼多多）", res.cnKeywords, context, onToast)
                            KeywordGroup("英文搜款（Amazon / Google / Wayfair）", res.enKeywords, context, onToast)
                            KeywordGroup("俄文搜款（Ozon / Wildberries / Yandex）", res.ruKeywords, context, onToast)
                        }
                    }
                }
            }
        }
    }

    if (showVisionConfigDialog) {
        VisionJudgeSettingsDialog(
            context = context,
            onDismiss = { showVisionConfigDialog = false },
            onSavedAndRun = {
                showVisionConfigDialog = false
                runAiKeywords()
            },
            onToast = onToast
        )
    }
}

@Composable
private fun NativeAppCard(
    app: NativeSourcingApp,
    modifier: Modifier = Modifier,
    onClick: () -> Unit
) {
    Surface(
        modifier = modifier
            .clip(RoundedCornerShape(16.dp))
            .clickable(onClick = onClick),
        shape = RoundedCornerShape(16.dp),
        color = MinimalPalette.Surface,
        border = BorderStroke(0.8.dp, MinimalPalette.Hairline)
    ) {
        Column(modifier = Modifier.padding(horizontal = 14.dp, vertical = 14.dp)) {
            Text(
                text = app.label,
                color = MinimalPalette.Ivory,
                fontSize = 15.sp,
                fontWeight = FontWeight.SemiBold,
                maxLines = 1
            )
            Spacer(Modifier.height(4.dp))
            Text(
                text = app.subtitle,
                color = MinimalPalette.Muted,
                fontSize = 11.5.sp,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis
            )
        }
    }
}

@Composable
private fun HubActionChip(
    modifier: Modifier = Modifier,
    icon: androidx.compose.ui.graphics.vector.ImageVector,
    label: String,
    highlighted: Boolean,
    onClick: () -> Unit
) {
    Surface(
        modifier = modifier
            .clip(RoundedCornerShape(10.dp))
            .clickable(onClick = onClick),
        shape = RoundedCornerShape(10.dp),
        color = if (highlighted) MinimalPalette.Ivory else MinimalPalette.SurfaceAlt,
        border = BorderStroke(0.7.dp, if (highlighted) MinimalPalette.Ivory else MinimalPalette.Hairline)
    ) {
        Row(
            modifier = Modifier.padding(horizontal = 8.dp, vertical = 8.dp),
            horizontalArrangement = Arrangement.Center,
            verticalAlignment = Alignment.CenterVertically
        ) {
            Icon(icon, contentDescription = null, tint = if (highlighted) MinimalPalette.Ink else MinimalPalette.Ivory, modifier = Modifier.size(14.dp))
            Spacer(Modifier.width(4.dp))
            Text(
                text = label,
                color = if (highlighted) MinimalPalette.Ink else MinimalPalette.Ivory,
                fontSize = 11.5.sp,
                fontWeight = FontWeight.Medium,
                maxLines = 1,
                softWrap = false,
                overflow = TextOverflow.Ellipsis
            )
        }
    }
}

@Composable
private fun KeywordGroup(
    title: String,
    keywords: List<String>,
    context: Context,
    onToast: (String) -> Unit
) {
    if (keywords.isEmpty()) return
    Text(title, color = MinimalPalette.Muted, fontSize = 11.5.sp, fontWeight = FontWeight.Medium)
    Spacer(Modifier.height(6.dp))
    Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
        keywords.forEach { kw ->
            Surface(
                modifier = Modifier
                    .fillMaxWidth()
                    .clip(RoundedCornerShape(10.dp))
                    .clickable {
                        val cm = context.getSystemService(Context.CLIPBOARD_SERVICE) as ClipboardManager
                        cm.setPrimaryClip(ClipData.newPlainText("搜款词", kw))
                        onToast("已复制：$kw")
                    },
                shape = RoundedCornerShape(10.dp),
                color = MinimalPalette.SurfaceAlt,
                border = BorderStroke(0.6.dp, MinimalPalette.Hairline)
            ) {
                Row(
                    modifier = Modifier.padding(horizontal = 11.dp, vertical = 8.dp),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Text(kw, color = MinimalPalette.Ivory, fontSize = 12.5.sp, modifier = Modifier.weight(1f))
                    Spacer(Modifier.width(6.dp))
                    Icon(Icons.Default.ContentCopy, contentDescription = "复制", tint = MinimalPalette.Muted, modifier = Modifier.size(14.dp))
                }
            }
        }
    }
    Spacer(Modifier.height(10.dp))
}

private fun encodeFileToCompactBase64(file: File, maxEdge: Int, quality: Int): String? {
    val raw = BitmapFactory.decodeFile(file.absolutePath) ?: return null
    val scale = minOf(1f, maxEdge.toFloat() / max(1, max(raw.width, raw.height)).toFloat())
    val scaled = if (scale < 0.99f) {
        Bitmap.createScaledBitmap(raw, max(1, (raw.width * scale).roundToInt()), max(1, (raw.height * scale).roundToInt()), true)
    } else {
        raw
    }
    return try {
        val baos = ByteArrayOutputStream()
        scaled.compress(Bitmap.CompressFormat.JPEG, quality, baos)
        Base64.encodeToString(baos.toByteArray(), Base64.NO_WRAP)
    } finally {
        if (scaled !== raw) scaled.recycle()
        raw.recycle()
    }
}

private fun saveSubjectToGallery(context: Context, subjectFile: File): Uri? {
    val name = "PhotoMatch_Search_${System.currentTimeMillis()}.jpg"
    val values = ContentValues().apply {
        put(MediaStore.Images.Media.DISPLAY_NAME, name)
        put(MediaStore.Images.Media.MIME_TYPE, "image/jpeg")
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            put(MediaStore.Images.Media.RELATIVE_PATH, "${Environment.DIRECTORY_PICTURES}/PhotoMatch")
        }
    }
    val uri = context.contentResolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values) ?: return null
    return try {
        context.contentResolver.openOutputStream(uri)?.use { out ->
            subjectFile.inputStream().use { it.copyTo(out) }
        }
        uri
    } catch (_: Throwable) {
        null
    }
}
