package com.wjunfu.photomatch

import android.content.ContentValues
import android.content.Context
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Rect
import android.graphics.RectF
import android.graphics.pdf.PdfDocument
import android.graphics.pdf.PdfRenderer
import android.net.Uri
import android.os.Build
import android.os.Environment
import android.provider.MediaStore
import androidx.core.content.FileProvider
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.File
import java.io.FileOutputStream
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * 100% Native Android PDF & ID-Card Toolbox (zero heavy third-party PDF SDK bloat):
 * - ID Card / Business License 1:1 A4 layout with custom diagonal anti-theft watermark
 * - Multi-page scanned images -> HD A4 PDF
 * - PDF -> Gallery HD images
 * - Merge multiple PDFs
 * - Split / Extract PDF pages by range expression (e.g. "1-3, 5")
 * - Stamp anti-theft watermark across all pages of an existing PDF
 */
object PdfToolbox {

    // A4 @ 200 DPI (210mm x 297mm)
    private const val A4_WIDTH_PX = 1654
    private const val A4_HEIGHT_PX = 2339

    // Standard A4 PDF points (72 DPI) scaled x2 (144 DPI crisp vector/bitmap canvas)
    private const val PDF_PAGE_W = 1190
    private const val PDF_PAGE_H = 1684

    /**
     * Composes Front & Back ID card photos in exact ISO ID-1 (85.6mm x 54mm) 1:1 print scale
     * centered on an A4 white page, with optional tiled diagonal anti-theft watermark.
     */
    fun composeIdCardA4(
        front: Bitmap?,
        back: Bitmap?,
        watermarkText: String = ""
    ): Bitmap {
        val page = Bitmap.createBitmap(A4_WIDTH_PX, A4_HEIGHT_PX, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(page)
        canvas.drawColor(Color.WHITE)

        // Exact 1:1 scale on A4 (85.6mm / 210mm * 1654 = 674px, 54mm / 297mm * 2339 = 425px)
        val cardW = 674f
        val cardH = 425f
        val left = (A4_WIDTH_PX - cardW) / 2f
        val top1 = 440f
        val top2 = top1 + cardH + 220f

        val borderPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.argb(45, 0, 0, 0)
            style = Paint.Style.STROKE
            strokeWidth = 2f
        }
        val bmpPaint = Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG)

        front?.let { bmp ->
            val dst = RectF(left, top1, left + cardW, top1 + cardH)
            drawFitCropCard(canvas, bmp, dst, bmpPaint)
            canvas.drawRoundRect(dst, 14f, 14f, borderPaint)
        }
        back?.let { bmp ->
            val dst = RectF(left, top2, left + cardW, top2 + cardH)
            drawFitCropCard(canvas, bmp, dst, bmpPaint)
            canvas.drawRoundRect(dst, 14f, 14f, borderPaint)
        }

        if (watermarkText.isNotBlank()) {
            drawDiagonalWatermark(canvas, A4_WIDTH_PX, A4_HEIGHT_PX, watermarkText.trim())
        }
        return page
    }

    private fun drawFitCropCard(canvas: Canvas, src: Bitmap, dst: RectF, paint: Paint) {
        val srcRatio = src.width.toFloat() / max(1, src.height).toFloat()
        val dstRatio = dst.width() / dst.height()
        val srcRect = if (srcRatio > dstRatio) {
            val nw = (src.height * dstRatio).roundToInt().coerceIn(1, src.width)
            val dx = (src.width - nw) / 2
            Rect(dx, 0, dx + nw, src.height)
        } else {
            val nh = (src.width / dstRatio).roundToInt().coerceIn(1, src.height)
            val dy = (src.height - nh) / 2
            Rect(0, dy, src.width, dy + nh)
        }
        canvas.drawBitmap(src, srcRect, dst, paint)
    }

    /**
     * Stamps a clean semi-transparent diagonal anti-theft watermark across any Bitmap.
     */
    fun stampWatermark(src: Bitmap, text: String): Bitmap {
        val out = src.copy(Bitmap.Config.ARGB_8888, true)
        if (text.isNotBlank()) {
            drawDiagonalWatermark(Canvas(out), out.width, out.height, text.trim())
        }
        return out
    }

    fun drawDiagonalWatermark(canvas: Canvas, w: Int, h: Int, text: String) {
        val paint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.argb(54, 90, 95, 110)
            textSize = max(22f, min(w, h) * 0.026f)
            textAlign = Paint.Align.CENTER
        }
        val stepX = max(260f, paint.measureText(text) + 120f)
        val stepY = max(200f, min(w, h) * 0.16f)
        canvas.save()
        canvas.rotate(-30f, w / 2f, h / 2f)
        var y = -h * 0.4f
        var rowIdx = 0
        while (y < h * 1.45f) {
            var x = -w * 0.4f + (if (rowIdx % 2 == 0) 0f else stepX * 0.5f)
            while (x < w * 1.45f) {
                canvas.drawText(text, x, y, paint)
                x += stepX
            }
            y += stepY
            rowIdx++
        }
        canvas.restore()
    }

    /**
     * Exports a list of scanned bitmaps into a crisp multi-page A4 PDF file.
     */
    suspend fun imagesToPdf(pages: List<Bitmap>, outFile: File): File = withContext(Dispatchers.IO) {
        outFile.parentFile?.mkdirs()
        val doc = PdfDocument()
        val paint = Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG)
        try {
            pages.forEachIndexed { idx, bmp ->
                val isLandscape = bmp.width > bmp.height * 1.15f
                val pw = if (isLandscape) PDF_PAGE_H else PDF_PAGE_W
                val ph = if (isLandscape) PDF_PAGE_W else PDF_PAGE_H
                val pageInfo = PdfDocument.PageInfo.Builder(pw, ph, idx + 1).create()
                val page = doc.startPage(pageInfo)
                val canvas = page.canvas
                canvas.drawColor(Color.WHITE)

                val margin = 24f
                val availW = pw - margin * 2
                val availH = ph - margin * 2
                val scale = min(availW / max(1, bmp.width), availH / max(1, bmp.height))
                val dw = bmp.width * scale
                val dh = bmp.height * scale
                val left = (pw - dw) / 2f
                val top = (ph - dh) / 2f
                canvas.drawBitmap(bmp, null, RectF(left, top, left + dw, top + dh), paint)
                doc.finishPage(page)
            }
            FileOutputStream(outFile).use { fos ->
                doc.writeTo(fos)
            }
        } finally {
            doc.close()
        }
        outFile
    }

    /**
     * Renders every page of a PDF to HD JPEG images and saves them directly to Gallery.
     * Returns the number of exported pages.
     */
    suspend fun pdfToGalleryImages(
        context: Context,
        pdfUri: Uri,
        maxPages: Int = 40
    ): Int = withContext(Dispatchers.IO) {
        var exported = 0
        val pfd = context.contentResolver.openFileDescriptor(pdfUri, "r") ?: return@withContext 0
        pfd.use { fd ->
            PdfRenderer(fd).use { renderer ->
                val count = min(renderer.pageCount, maxPages)
                val ts = System.currentTimeMillis()
                for (i in 0 until count) {
                    val bmp = renderPdfPage(renderer, i, targetLongEdge = 1800)
                    try {
                        if (saveBitmapToGallery(context, bmp, "PDF_${ts}_p${i + 1}") != null) {
                            exported++
                        }
                    } finally {
                        bmp.recycle()
                    }
                }
            }
        }
        exported
    }

    /**
     * Merges multiple PDF URIs into one combined PDF file. Returns total merged pages.
     */
    suspend fun mergePdfs(
        context: Context,
        pdfUris: List<Uri>,
        outFile: File
    ): Int = withContext(Dispatchers.IO) {
        outFile.parentFile?.mkdirs()
        val doc = PdfDocument()
        val paint = Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG)
        var pageNum = 0
        try {
            for (uri in pdfUris) {
                val pfd = context.contentResolver.openFileDescriptor(uri, "r") ?: continue
                pfd.use { fd ->
                    PdfRenderer(fd).use { renderer ->
                        for (i in 0 until renderer.pageCount) {
                            val bmp = renderPdfPage(renderer, i, targetLongEdge = 1684)
                            try {
                                pageNum++
                                val info = PdfDocument.PageInfo.Builder(bmp.width, bmp.height, pageNum).create()
                                val page = doc.startPage(info)
                                page.canvas.drawBitmap(bmp, 0f, 0f, paint)
                                doc.finishPage(page)
                            } finally {
                                bmp.recycle()
                            }
                        }
                    }
                }
            }
            if (pageNum > 0) {
                FileOutputStream(outFile).use { doc.writeTo(it) }
            }
        } finally {
            doc.close()
        }
        pageNum
    }

    /**
     * Extracts selected pages (e.g. "1-3, 5") from a PDF into a new PDF file.
     */
    suspend fun splitPdf(
        context: Context,
        pdfUri: Uri,
        rangeExpr: String,
        outFile: File
    ): Int = withContext(Dispatchers.IO) {
        outFile.parentFile?.mkdirs()
        val pfd = context.contentResolver.openFileDescriptor(pdfUri, "r") ?: return@withContext 0
        var written = 0
        val doc = PdfDocument()
        val paint = Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG)
        try {
            pfd.use { fd ->
                PdfRenderer(fd).use { renderer ->
                    val indices = parsePageRanges(rangeExpr, renderer.pageCount)
                    for (idx in indices) {
                        val bmp = renderPdfPage(renderer, idx, targetLongEdge = 1684)
                        try {
                            written++
                            val info = PdfDocument.PageInfo.Builder(bmp.width, bmp.height, written).create()
                            val page = doc.startPage(info)
                            page.canvas.drawBitmap(bmp, 0f, 0f, paint)
                            doc.finishPage(page)
                        } finally {
                            bmp.recycle()
                        }
                    }
                }
            }
            if (written > 0) {
                FileOutputStream(outFile).use { doc.writeTo(it) }
            }
        } finally {
            doc.close()
        }
        written
    }

    /**
     * Stamps a diagonal anti-theft watermark onto every page of an existing PDF.
     */
    suspend fun watermarkPdf(
        context: Context,
        pdfUri: Uri,
        watermarkText: String,
        outFile: File
    ): Int = withContext(Dispatchers.IO) {
        outFile.parentFile?.mkdirs()
        val pfd = context.contentResolver.openFileDescriptor(pdfUri, "r") ?: return@withContext 0
        var written = 0
        val doc = PdfDocument()
        val paint = Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG)
        try {
            pfd.use { fd ->
                PdfRenderer(fd).use { renderer ->
                    for (i in 0 until renderer.pageCount) {
                        val bmp = renderPdfPage(renderer, i, targetLongEdge = 1684)
                        try {
                            if (watermarkText.isNotBlank()) {
                                drawDiagonalWatermark(Canvas(bmp), bmp.width, bmp.height, watermarkText.trim())
                            }
                            written++
                            val info = PdfDocument.PageInfo.Builder(bmp.width, bmp.height, written).create()
                            val page = doc.startPage(info)
                            page.canvas.drawBitmap(bmp, 0f, 0f, paint)
                            doc.finishPage(page)
                        } finally {
                            bmp.recycle()
                        }
                    }
                }
            }
            if (written > 0) {
                FileOutputStream(outFile).use { doc.writeTo(it) }
            }
        } finally {
            doc.close()
        }
        written
    }

    fun getPdfPageCount(context: Context, pdfUri: Uri): Int {
        return try {
            context.contentResolver.openFileDescriptor(pdfUri, "r")?.use { fd ->
                PdfRenderer(fd).use { it.pageCount }
            } ?: 0
        } catch (_: Throwable) {
            0
        }
    }

    private fun renderPdfPage(renderer: PdfRenderer, pageIndex: Int, targetLongEdge: Int): Bitmap {
        return renderer.openPage(pageIndex).use { page ->
            val scale = targetLongEdge.toFloat() / max(1, max(page.width, page.height)).toFloat()
            val w = max(64, (page.width * scale).roundToInt())
            val h = max(64, (page.height * scale).roundToInt())
            val bmp = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
            Canvas(bmp).drawColor(Color.WHITE)
            page.render(bmp, null, null, PdfRenderer.Page.RENDER_MODE_FOR_PRINT)
            bmp
        }
    }

    /**
     * Parses a human-friendly 1-based page range string such as `"1-3, 5, 7-8"`
     * into 0-based page indices bounded by `totalPages` (100% JVM unit-testable).
     */
    fun parsePageRanges(expr: String, totalPages: Int): List<Int> {
        if (totalPages <= 0) return emptyList()
        val trimmed = expr.trim()
        if (trimmed.isEmpty()) return (0 until totalPages).toList()

        val result = LinkedHashSet<Int>()
        val parts = trimmed.split(",", "，", " ", ";")
        for (raw in parts) {
            val token = raw.trim()
            if (token.isEmpty()) continue
            if ("-" in token) {
                val bounds = token.split("-")
                if (bounds.size == 2) {
                    val a = bounds[0].trim().toIntOrNull()
                    val b = bounds[1].trim().toIntOrNull()
                    if (a != null && b != null) {
                        val lo = min(a, b).coerceIn(1, totalPages)
                        val hi = max(a, b).coerceIn(1, totalPages)
                        for (p in lo..hi) result.add(p - 1)
                    }
                }
            } else {
                val p = token.toIntOrNull()
                if (p != null && p in 1..totalPages) {
                    result.add(p - 1)
                }
            }
        }
        return result.toList()
    }

    /**
     * Saves a Bitmap to the phone's Pictures/PhotoMatchScan gallery album.
     */
    fun saveBitmapToGallery(context: Context, bitmap: Bitmap, baseName: String): Uri? {
        val values = ContentValues().apply {
            put(MediaStore.Images.Media.DISPLAY_NAME, "$baseName.jpg")
            put(MediaStore.Images.Media.MIME_TYPE, "image/jpeg")
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                put(MediaStore.Images.Media.RELATIVE_PATH, "${Environment.DIRECTORY_PICTURES}/PhotoMatchScan")
                put(MediaStore.Images.Media.IS_PENDING, 1)
            }
        }
        val cr = context.contentResolver
        val uri = cr.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values) ?: return null
        return try {
            cr.openOutputStream(uri)?.use { out ->
                bitmap.compress(Bitmap.CompressFormat.JPEG, 94, out)
            }
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                val done = ContentValues().apply { put(MediaStore.Images.Media.IS_PENDING, 0) }
                cr.update(uri, done, null, null)
            }
            uri
        } catch (_: Throwable) {
            cr.delete(uri, null, null)
            null
        }
    }

    /**
     * Shares any locally exported PDF / DOCX / JPG file via Android FileProvider.
     */
    fun shareFile(context: Context, file: File, mimeType: String, chooserTitle: String) {
        val uri = FileProvider.getUriForFile(context, "${context.packageName}.fileprovider", file)
        val intent = Intent(Intent.ACTION_SEND).apply {
            type = mimeType
            putExtra(Intent.EXTRA_STREAM, uri)
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        }
        context.startActivity(Intent.createChooser(intent, chooserTitle))
    }
}
