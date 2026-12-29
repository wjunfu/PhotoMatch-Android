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
 * Open-source Chrome-extension-ported visual sourcing engines (zero paid APIs, zero third-party
 * image hosts; ported cleanly from `dessant/search-by-image` v8.5.4 + `AiPrice`).
 */
enum class SourcingEngine(
    val label: String,
    val regionTag: String,
    val entryUrl: String,
    val useDesktopUa: Boolean
) {
    ALIBABA_1688("1688", "国内源头工厂", "https://www.1688.com/", true),
    TAOBAO("淘宝", "国内拍立淘", "https://www.taobao.com/", true),
    AIPRICE("拼多多/聚合", "1688/淘宝/拼多多/国际站", "https://www.aiprice.com/en/img/search", true),
    GOOGLE_LENS("Google Lens", "海外全网/Amazon", "https://www.google.com/webhp", true),
    YANDEX("Yandex", "俄区 Ozon/欧洲原图", "https://yandex.com/images/", false),
    BING("Bing 视觉", "国内外直连", "https://www.bing.com/images", false),
    WILDBERRIES("Wildberries", "俄区电商", "https://www.wildberries.ru/", true)
}

/**
 * Pure-Kotlin generator for Chrome-extension-style `DataTransfer` & native form upload scripts.
 * Runs safely inside the visible WebView; never attempts to bypass CAPTCHAs or logins.
 */
object WebSourcingScripts {

    const val DESKTOP_CHROME_UA =
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/136.0.0.0 Safari/537.36"
    const val MOBILE_CHROME_UA =
        "Mozilla/5.0 (Linux; Android 14; Pixel 8) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/136.0.0.0 Mobile Safari/537.36"

    /**
     * Checks whether the current WebView URL is already on a search result or interactive gate page
     * so auto-injection runs only on the entry page and never loops.
     */
    fun shouldInjectAutoUpload(engine: SourcingEngine, currentUrl: String?): Boolean {
        if (currentUrl.isNullOrBlank()) return false
        val lower = currentUrl.lowercase()
        // Never auto-inject on login, CAPTCHA, or error pages — let the user interact naturally
        if (lower.contains("login.") || lower.contains("/sorry") || lower.contains("/showcaptcha") ||
            lower.contains("passport.") || lower.contains("verify")
        ) {
            return false
        }
        return when (engine) {
            SourcingEngine.ALIBABA_1688 -> lower.contains("1688.com") && !lower.contains("tab=imagesearch")
            SourcingEngine.TAOBAO -> lower.contains("taobao.com") && !lower.contains("imgsearchorigin=") && !lower.contains("s.taobao.com/search")
            SourcingEngine.AIPRICE -> lower.contains("aiprice.com") && lower.contains("img/search")
            SourcingEngine.GOOGLE_LENS -> lower.contains("google.com") && !lower.contains("lens.google.com/search") && !lower.contains("tbm=isch")
            SourcingEngine.YANDEX -> (lower.contains("yandex.com/images") || lower.contains("yandex.ru/images") || lower.contains("ya.ru/images")) &&
                !lower.contains("cbir_id=")
            SourcingEngine.BING -> lower.contains("bing.com/images") && !lower.contains("iss=sbiupload")
            SourcingEngine.WILDBERRIES -> lower.contains("wildberries.ru") && !lower.contains("photo-search")
        }
    }

    /**
     * Builds the JavaScript auto-upload snippet for the given [engine] using the locally cropped
     * product image's Base64 JPEG payload (zero third-party image host).
     */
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
                obs.observe(document.documentElement || document.body, {childList: true, subtree: true, attributes: true});
                setTimeout(function() { obs.disconnect(); resolve(document.querySelector(selector)); }, timeoutMs || 12000);
              });
            }
        """.trimIndent()

        val body = when (engine) {
            SourcingEngine.ALIBABA_1688 -> """
                var origOpen = window.open;
                window.open = function(u) {
                  if (u && String(u).indexOf('imageSearch') >= 0) { location.replace(u); return null; }
                  return origOpen ? origOpen.apply(this, arguments) : null;
                };
                var input = await waitNode('input.image-file-reader-wrapper, input[type="file"][accept*="image"], input[type="file"]', 12000);
                if (!input) return;
                var data = b64ToFile('$safeB64', 'product.jpg');
                setInputFile(input, data.file);
            """.trimIndent()

            SourcingEngine.TAOBAO -> """
                var origOpen = window.open;
                window.open = function(u) {
                  if (u && String(u).indexOf('imgSearch') >= 0) { location.replace(u); return null; }
                  return origOpen ? origOpen.apply(this, arguments) : null;
                };
                var icon = await waitNode('div.image-search-icon-wrapper, .image-search-icon-wrapper, [class*="image-search-icon"]', 10000);
                if (icon && !document.querySelector('input[type="file"]')) icon.click();
                var input = await waitNode('input[type="file"]', 10000);
                if (!input) return;
                var data = b64ToFile('$safeB64', 'product.jpg');
                setInputFile(input, data.file);
                var btn = await waitNode('div#image-search-upload-button.upload-button-active, #image-search-upload-button', 8000);
                if (btn) btn.click();
            """.trimIndent()

            SourcingEngine.AIPRICE -> """
                var input = await waitNode('input[type="file"]', 12000);
                if (!input) return;
                var data = b64ToFile('$safeB64', 'product.jpg');
                setInputFile(input, data.file);
            """.trimIndent()

            SourcingEngine.GOOGLE_LENS -> """
                var inputSel = 'input[type="file"][name="encoded_image"]';
                if (!document.querySelector(inputSel)) {
                  var btn = await waitNode('div[data-base-lens-url], div[data-is-images-mode]', 10000);
                  if (btn) btn.click();
                }
                var input = await waitNode(inputSel + ', input[type="file"]', 10000);
                if (!input) return;
                var data = b64ToFile('$safeB64', 'product.jpg');
                setInputFile(input, data.file);
            """.trimIndent()

            SourcingEngine.YANDEX -> """
                var h1 = document.querySelector('h1');
                if (h1 && h1.textContent && h1.textContent.toLowerCase().indexOf('under construction') >= 0 && location.host === 'yandex.com') {
                  location.replace('https://yandex.ru/images/');
                  return;
                }
                var data = b64ToFile('$safeB64', 'product.jpg');
                var fd = new FormData();
                fd.append('upfile', data.blob, 'product.jpg');
                var uploadUrl = 'https://' + location.host + '/images/touch/search?rpt=imageview&format=json&request=' +
                  encodeURIComponent(JSON.stringify({blocks: [{block: 'cbir-uploader__get-cbir-id'}]}));
                var resp = await fetch(uploadUrl, {
                  method: 'POST',
                  body: fd,
                  headers: {'X-Requested-With': 'XMLHttpRequest', 'Accept': 'application/json, */*'},
                  credentials: 'include'
                });
                if (resp.ok) {
                  var json = await resp.json();
                  var p = json && json.blocks && json.blocks[0] && json.blocks[0].params;
                  if (p && p.cbirId) {
                    location.replace('https://' + location.host + '/images/search?cbir_id=' + encodeURIComponent(p.cbirId) +
                      '&rpt=imageview&tabInt=1&url=' + encodeURIComponent(p.originalImageUrl || ''));
                  }
                }
            """.trimIndent()

            SourcingEngine.BING -> """
                var form = document.createElement('form');
                form.method = 'POST';
                form.enctype = 'multipart/form-data';
                form.action = 'https://www.bing.com/images/search?view=detailv2&iss=sbiupload&FORM=SBIHMP&sbifnm=product.jpg';
                var inp = document.createElement('input');
                inp.type = 'hidden';
                inp.name = 'imageBin';
                inp.value = '$safeB64';
                form.appendChild(inp);
                document.body.appendChild(form);
                form.submit();
            """.trimIndent()

            SourcingEngine.WILDBERRIES -> """
                var btn = await waitNode('div#searchByImageFormAbNew', 10000);
                if (btn && !btn.classList.contains('hide')) btn.click();
                var input = await waitNode('input#popUpFileInput, input.j-photo-search__label, input[type="file"]', 10000);
                if (!input) return;
                var data = b64ToFile('$safeB64', 'product.jpg');
                setInputFile(input, data.file);
                var go = await waitNode('button#searchGoodsButton', 8000);
                if (go) go.click();
            """.trimIndent()
        }

        return "(async function(){ try { $guard $helpers $body } catch(e) { console.log('PMUploadErr', e); } })();"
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
    var selectedEngine by remember { mutableStateOf(SourcingEngine.ALIBABA_1688) }
    var webViewRef by remember { mutableStateOf<WebView?>(null) }
    var currentUrl by remember { mutableStateOf(SourcingEngine.ALIBABA_1688.entryUrl) }
    var pageProgress by remember { mutableIntStateOf(0) }
    var isInjecting by remember { mutableStateOf(false) }

    // AI sourcing keywords state
    var showKeywordsSheet by remember { mutableStateOf(false) }
    var isLoadingKeywords by remember { mutableStateOf(false) }
    var keywordsResult by remember { mutableStateOf<SourcingKeywordsResult?>(null) }
    var keywordsError by remember { mutableStateOf<String?>(null) }
    var showVisionConfigDialog by remember { mutableStateOf(false) }

    val subjectUri = remember(subjectFile) {
        FileProvider.getUriForFile(context, "${context.packageName}.fileprovider", subjectFile)
    }

    // Prepare compact <= 780px Base64 JPEG once off the main thread for instant multi-tab injection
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
        wv.evaluateJavascript(js) {
            isInjecting = false
        }
    }

    fun loadEngine(engine: SourcingEngine) {
        selectedEngine = engine
        val wv = webViewRef ?: return
        wv.settings.userAgentString = if (engine.useDesktopUa) {
            WebSourcingScripts.DESKTOP_CHROME_UA
        } else {
            WebSourcingScripts.MOBILE_CHROME_UA
        }
        currentUrl = engine.entryUrl
        wv.loadUrl(engine.entryUrl)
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
                keywordsError = "无法读取单品裁剪图"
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
            // Compact top bar with cropped subject thumbnail + title + close
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .background(MinimalPalette.Surface)
                    .padding(horizontal = 12.dp, vertical = 8.dp),
                verticalAlignment = Alignment.CenterVertically
            ) {
                AsyncImage(
                    model = subjectUri,
                    contentDescription = "已锁主体",
                    contentScale = ContentScale.Crop,
                    modifier = Modifier
                        .size(34.dp)
                        .clip(RoundedCornerShape(8.dp))
                        .border(0.8.dp, MinimalPalette.Hairline, RoundedCornerShape(8.dp))
                )
                Spacer(Modifier.width(10.dp))
                Column(modifier = Modifier.weight(1f)) {
                    Text(
                        text = "全网找款聚合台",
                        color = MinimalPalette.Ivory,
                        fontSize = 15.sp,
                        fontWeight = FontWeight.SemiBold,
                        maxLines = 1
                    )
                    Text(
                        text = "${selectedEngine.label} · ${selectedEngine.regionTag}",
                        color = MinimalPalette.Muted,
                        fontSize = 11.sp,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis
                    )
                }
                IconButton(
                    modifier = Modifier.size(34.dp),
                    onClick = { webViewRef?.reload() }
                ) {
                    Icon(Icons.Default.Refresh, contentDescription = "刷新", tint = MinimalPalette.Platinum, modifier = Modifier.size(18.dp))
                }
                IconButton(
                    modifier = Modifier.size(34.dp),
                    onClick = onDismiss
                ) {
                    Icon(Icons.Default.Close, contentDescription = "关闭", tint = MinimalPalette.Ivory, modifier = Modifier.size(20.dp))
                }
            }

            // Platform switcher strip
            LazyRow(
                modifier = Modifier
                    .fillMaxWidth()
                    .background(MinimalPalette.Surface)
                    .padding(horizontal = 10.dp, vertical = 6.dp),
                horizontalArrangement = Arrangement.spacedBy(7.dp)
            ) {
                items(SourcingEngine.entries) { engine ->
                    val active = engine == selectedEngine
                    Surface(
                        modifier = Modifier
                            .clip(RoundedCornerShape(100.dp))
                            .clickable { loadEngine(engine) },
                        shape = RoundedCornerShape(100.dp),
                        color = if (active) MinimalPalette.Ivory else MinimalPalette.SurfaceAlt,
                        border = BorderStroke(0.7.dp, if (active) MinimalPalette.Ivory else MinimalPalette.Hairline)
                    ) {
                        Text(
                            text = engine.label,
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

            // Persistent-cookie interactive WebView with silent file-chooser auto-feed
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
                                userAgentString = if (selectedEngine.useDesktopUa) {
                                    WebSourcingScripts.DESKTOP_CHROME_UA
                                } else {
                                    WebSourcingScripts.MOBILE_CHROME_UA
                                }
                            }

                            webChromeClient = object : WebChromeClient() {
                                override fun onProgressChanged(view: WebView?, newProgress: Int) {
                                    pageProgress = newProgress
                                }

                                /**
                                 * Silent Chrome-extension-grade fallback: whenever the user taps
                                 * ANY camera/upload button on ANY e-commerce page, automatically
                                 * supply our cropped product JPEG without opening the gallery!
                                 */
                                override fun onShowFileChooser(
                                    webView: WebView?,
                                    filePathCallback: ValueCallback<Array<Uri>>?,
                                    fileChooserParams: FileChooserParams?
                                ): Boolean {
                                    filePathCallback?.onReceiveValue(arrayOf(subjectUri))
                                    return true
                                }
                            }

                            webViewClient = object : WebViewClient() {
                                override fun shouldOverrideUrlLoading(
                                    view: WebView?,
                                    request: WebResourceRequest?
                                ): Boolean {
                                    val url = request?.url?.toString().orEmpty()
                                    if (url.startsWith("http://") || url.startsWith("https://")) {
                                        currentUrl = url
                                        return false
                                    }
                                    // Block unwanted app-scheme hijacking popups inside webview
                                    return true
                                }

                                override fun onPageFinished(view: WebView?, url: String?) {
                                    super.onPageFinished(view, url)
                                    if (!url.isNullOrBlank()) currentUrl = url
                                    if (view != null) {
                                        view.postDelayed({
                                            triggerInjection(view, selectedEngine, force = false)
                                        }, 550L)
                                    }
                                }
                            }

                            webViewRef = this
                            loadUrl(selectedEngine.entryUrl)
                        }
                    }
                )
            }

            // Bottom quick action bar
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .background(MinimalPalette.Surface)
                    .padding(horizontal = 10.dp, vertical = 8.dp),
                horizontalArrangement = Arrangement.spacedBy(6.dp),
                verticalAlignment = Alignment.CenterVertically
            ) {
                HubActionChip(
                    icon = Icons.Default.Upload,
                    label = "重传本图",
                    modifier = Modifier.weight(1f),
                    onClick = {
                        webViewRef?.let { wv ->
                            triggerInjection(wv, selectedEngine, force = true)
                            onToast("已重新自动传图到 ${selectedEngine.label}")
                        }
                    }
                )
                HubActionChip(
                    icon = Icons.Default.AutoAwesome,
                    label = "AI 找款词",
                    modifier = Modifier.weight(1f),
                    onClick = { runAiKeywords() }
                )
                HubActionChip(
                    icon = Icons.Default.Share,
                    label = "转本机App",
                    modifier = Modifier.weight(1f),
                    onClick = {
                        scope.launch {
                            val saved = withContext(Dispatchers.IO) { saveSubjectToGallery(context, subjectFile) }
                            if (saved != null) {
                                onToast("已存相册第 1 张，可直接发给 1688/淘宝/拼多多")
                            }
                            val shareIntent = Intent(Intent.ACTION_SEND).apply {
                                type = "image/jpeg"
                                putExtra(Intent.EXTRA_STREAM, subjectUri)
                                addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
                            }
                            context.startActivity(Intent.createChooser(shareIntent, "发送单品图到 1688 / 淘宝 / 拼多多"))
                        }
                    }
                )
                HubActionChip(
                    icon = Icons.Default.OpenInBrowser,
                    label = "浏览器",
                    modifier = Modifier.weight(0.85f),
                    onClick = {
                        try {
                            context.startActivity(Intent(Intent.ACTION_VIEW, Uri.parse(currentUrl)))
                        } catch (_: Throwable) {
                            onToast("无法打开外部浏览器")
                        }
                    }
                )
            }
        }
    }

    if (showKeywordsSheet) {
        Dialog(onDismissRequest = { showKeywordsSheet = false }) {
            Surface(
                shape = RoundedCornerShape(22.dp),
                color = MinimalPalette.Surface,
                border = BorderStroke(0.8.dp, MinimalPalette.Hairline)
            ) {
                Column(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(18.dp)
                        .verticalScroll(rememberScrollState())
                ) {
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        Text("AI 跨境找款关键词", color = MinimalPalette.Ivory, fontSize = 16.sp, fontWeight = FontWeight.SemiBold, modifier = Modifier.weight(1f))
                        IconButton(modifier = Modifier.size(30.dp), onClick = { showKeywordsSheet = false }) {
                            Icon(Icons.Default.Close, contentDescription = "关闭", tint = MinimalPalette.Muted, modifier = Modifier.size(18.dp))
                        }
                    }
                    Spacer(Modifier.height(10.dp))
                    when {
                        isLoadingKeywords -> {
                            Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.padding(vertical = 18.dp)) {
                                CircularProgressIndicator(modifier = Modifier.size(18.dp), strokeWidth = 2.dp, color = MinimalPalette.Ivory)
                                Spacer(Modifier.width(10.dp))
                                Text("AI 正在提炼中 / 英 / 俄（Ozon）找款词…", color = MinimalPalette.Platinum, fontSize = 13.sp)
                            }
                        }
                        keywordsError != null -> {
                            Text(keywordsError!!, color = Color(0xFFFCA5A5), fontSize = 12.5.sp)
                        }
                        keywordsResult != null -> {
                            val r = keywordsResult!!
                            if (r.summary.isNotEmpty()) {
                                Text(r.summary, color = MinimalPalette.Platinum, fontSize = 12.5.sp)
                                Spacer(Modifier.height(10.dp))
                            }
                            KeywordGroup("国内 1688 / 淘宝", r.cnKeywords, context, onToast)
                            KeywordGroup("英文 Amazon / Wayfair", r.enKeywords, context, onToast)
                            KeywordGroup("俄语 Ozon / Wildberries", r.ruKeywords, context, onToast)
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
private fun HubActionChip(
    icon: androidx.compose.ui.graphics.vector.ImageVector,
    label: String,
    modifier: Modifier = Modifier,
    onClick: () -> Unit
) {
    Surface(
        modifier = modifier
            .clip(RoundedCornerShape(10.dp))
            .clickable(onClick = onClick),
        shape = RoundedCornerShape(10.dp),
        color = MinimalPalette.SurfaceAlt,
        border = BorderStroke(0.7.dp, MinimalPalette.Hairline)
    ) {
        Row(
            modifier = Modifier.padding(horizontal = 6.dp, vertical = 8.dp),
            horizontalArrangement = Arrangement.Center,
            verticalAlignment = Alignment.CenterVertically
        ) {
            Icon(icon, contentDescription = null, tint = MinimalPalette.Ivory, modifier = Modifier.size(14.dp))
            Spacer(Modifier.width(4.dp))
            Text(
                text = label,
                color = MinimalPalette.Ivory,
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
    items: List<String>,
    context: Context,
    onToast: (String) -> Unit
) {
    if (items.isEmpty()) return
    Text(title, color = MinimalPalette.Muted, fontSize = 11.5.sp, fontWeight = FontWeight.Medium)
    Spacer(Modifier.height(6.dp))
    items.forEach { kw ->
        Surface(
            modifier = Modifier
                .fillMaxWidth()
                .padding(bottom = 6.dp)
                .clip(RoundedCornerShape(10.dp))
                .clickable {
                    val cm = context.getSystemService(Context.CLIPBOARD_SERVICE) as ClipboardManager
                    cm.setPrimaryClip(ClipData.newPlainText("keyword", kw))
                    onToast("已复制：$kw")
                },
            shape = RoundedCornerShape(10.dp),
            color = MinimalPalette.SurfaceAlt,
            border = BorderStroke(0.6.dp, MinimalPalette.Hairline)
        ) {
            Row(
                modifier = Modifier.padding(horizontal = 12.dp, vertical = 9.dp),
                verticalAlignment = Alignment.CenterVertically
            ) {
                Text(kw, color = MinimalPalette.Ivory, fontSize = 12.5.sp, modifier = Modifier.weight(1f))
                Icon(Icons.Default.ContentCopy, contentDescription = "复制", tint = MinimalPalette.Muted, modifier = Modifier.size(14.dp))
            }
        }
    }
    Spacer(Modifier.height(6.dp))
}

private fun encodeFileToCompactBase64(file: File, maxEdge: Int, quality: Int): String? {
    val bmp = BitmapFactory.decodeFile(file.absolutePath) ?: return null
    val longest = max(bmp.width, bmp.height)
    val scaled = if (longest > maxEdge) {
        val s = maxEdge.toFloat() / longest.toFloat()
        Bitmap.createScaledBitmap(bmp, max(1, (bmp.width * s).roundToInt()), max(1, (bmp.height * s).roundToInt()), true)
    } else {
        bmp
    }
    return try {
        val baos = ByteArrayOutputStream()
        scaled.compress(Bitmap.CompressFormat.JPEG, quality, baos)
        Base64.encodeToString(baos.toByteArray(), Base64.NO_WRAP)
    } finally {
        if (scaled !== bmp) scaled.recycle()
        bmp.recycle()
    }
}

private fun saveSubjectToGallery(context: Context, subjectFile: File): Uri? {
    return try {
        val cv = ContentValues().apply {
            put(MediaStore.Images.Media.DISPLAY_NAME, "PhotoMatch_Find_${System.currentTimeMillis()}.jpg")
            put(MediaStore.Images.Media.MIME_TYPE, "image/jpeg")
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                put(MediaStore.Images.Media.RELATIVE_PATH, "${Environment.DIRECTORY_PICTURES}/PhotoMatch")
            }
        }
        val uri = context.contentResolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, cv) ?: return null
        context.contentResolver.openOutputStream(uri)?.use { out ->
            subjectFile.inputStream().use { it.copyTo(out) }
        }
        uri
    } catch (_: Throwable) {
        null
    }
}
