package com.wjunfu.photomatch

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Typeface
import android.graphics.pdf.PdfDocument
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.File
import java.io.FileOutputStream
import kotlin.math.max
import kotlin.math.min

sealed class ContractBlock {
    data class Title(val text: String) : ContractBlock()
    data class Heading(val text: String) : ContractBlock()
    data class Paragraph(val text: String) : ContractBlock()
    data class Table(val headers: List<String>, val rows: List<List<String>>) : ContractBlock()
    data object Divider : ContractBlock()
}

/**
 * Native A4 Electronic Contract Typesetting Renderer:
 * Turns recognized & edited contract Markdown into:
 * 1) Spotless computer-typeset A4 HD Images (1654x2339 @ 200 DPI, zero photo traces!)
 * 2) Native Vector Electronic PDF (`PdfDocument` drawing vector text & crisp table borders)
 */
object ContractRenderer {

    // A4 @ 200 DPI for crisp WeChat image sharing & gallery saving
    private const val IMG_W = 1654
    private const val IMG_H = 2339

    // Standard ISO A4 PDF in 2x points (1190x1684) for razor-sharp vector text
    private const val PDF_W = 1190
    private const val PDF_H = 1684

    /**
     * Pure-Kotlin Markdown contract parser supporting `# Title`, `## Heading`,
     * Markdown tables `| col | col |`, horizontal dividers `---`, and body paragraphs.
     * 100% JVM unit-testable.
     */
    fun parseContractBlocks(markdown: String): List<ContractBlock> {
        val lines = markdown.replace("\r\n", "\n").split("\n")
        val blocks = ArrayList<ContractBlock>()
        var i = 0
        while (i < lines.size) {
            val raw = lines[i].trim()
            if (raw.isEmpty()) {
                i++
                continue
            }
            if (raw == "---" || raw == "***" || raw == "___") {
                blocks.add(ContractBlock.Divider)
                i++
                continue
            }
            if (raw.startsWith("# ")) {
                blocks.add(ContractBlock.Title(cleanInlineMarkdown(raw.removePrefix("# ").trim())))
                i++
                continue
            }
            if (raw.startsWith("## ") || raw.startsWith("### ")) {
                val headingText = raw.trimStart('#').trim()
                blocks.add(ContractBlock.Heading(cleanInlineMarkdown(headingText)))
                i++
                continue
            }
            // Markdown table block
            if (isTableRowLine(raw)) {
                val tableLines = ArrayList<String>()
                while (i < lines.size && isTableRowLine(lines[i].trim())) {
                    tableLines.add(lines[i].trim())
                    i++
                }
                val parsed = parseMarkdownTable(tableLines)
                if (parsed != null) {
                    blocks.add(parsed)
                }
                continue
            }

            blocks.add(ContractBlock.Paragraph(cleanInlineMarkdown(raw)))
            i++
        }
        return blocks
    }

    private fun isTableRowLine(line: String): Boolean {
        return line.startsWith("|") && line.endsWith("|") && line.count { it == '|' } >= 2
    }

    private fun isSeparatorRow(cells: List<String>): Boolean {
        return cells.isNotEmpty() && cells.all { cell ->
            val t = cell.trim()
            t.isNotEmpty() && t.all { it == '-' || it == ':' || it == ' ' }
        }
    }

    private fun splitTableCells(line: String): List<String> {
        val trimmed = line.trim().removePrefix("|").removeSuffix("|")
        return trimmed.split("|").map { cleanInlineMarkdown(it.trim()) }
    }

    private fun parseMarkdownTable(tableLines: List<String>): ContractBlock.Table? {
        if (tableLines.isEmpty()) return null
        val rawRows = tableLines.map { splitTableCells(it) }
        val nonSep = rawRows.filterNot { isSeparatorRow(it) }
        if (nonSep.isEmpty()) return null
        val colCount = nonSep.maxOf { it.size }.coerceAtLeast(1)
        val norm = nonSep.map { row ->
            if (row.size < colCount) row + List(colCount - row.size) { "" } else row.take(colCount)
        }
        val headers = norm.first()
        val body = if (norm.size > 1) norm.drop(1) else emptyList()
        return ContractBlock.Table(headers = headers, rows = body)
    }

    fun cleanInlineMarkdown(raw: String): String {
        return raw
            .replace("**", "")
            .replace("__", "")
            .replace("`", "")
            .trim()
    }

    /**
     * Renders the structured contract into one or more crisp A4 HD Bitmaps (1654x2339).
     */
    suspend fun renderToA4Bitmaps(markdown: String): List<Bitmap> = withContext(Dispatchers.IO) {
        val blocks = parseContractBlocks(markdown)
        val pages = ArrayList<Bitmap>()
        renderPages(
            blocks = blocks,
            pageW = IMG_W,
            pageH = IMG_H,
            scale = 1.0f,
            onNewPage = {
                val bmp = Bitmap.createBitmap(IMG_W, IMG_H, Bitmap.Config.ARGB_8888)
                val canvas = Canvas(bmp)
                canvas.drawColor(Color.WHITE)
                pages.add(bmp)
                canvas
            },
            onFinishPage = { _, _ -> }
        )
        // Stamp subtle page footers when multi-page
        if (pages.size > 1) {
            val footerPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                color = Color.rgb(120, 124, 132)
                textSize = 22f
                textAlign = Paint.Align.CENTER
            }
            pages.forEachIndexed { idx, bmp ->
                Canvas(bmp).drawText(
                    "— 第 ${idx + 1} / ${pages.size} 页 —",
                    IMG_W / 2f,
                    IMG_H - 64f,
                    footerPaint
                )
            }
        }
        pages
    }

    /**
     * Renders the structured contract directly into a true native Vector A4 PDF file
     * (razor-sharp scalable text & vector table borders).
     */
    suspend fun renderToVectorPdf(markdown: String, outFile: File): File = withContext(Dispatchers.IO) {
        outFile.parentFile?.mkdirs()
        val blocks = parseContractBlocks(markdown)
        val doc = PdfDocument()
        var currentPage: PdfDocument.Page? = null
        var pageNum = 0
        try {
            val scale = PDF_W.toFloat() / IMG_W.toFloat()
            renderPages(
                blocks = blocks,
                pageW = PDF_W,
                pageH = PDF_H,
                scale = scale,
                onNewPage = {
                    currentPage?.let { doc.finishPage(it) }
                    pageNum++
                    val info = PdfDocument.PageInfo.Builder(PDF_W, PDF_H, pageNum).create()
                    val page = doc.startPage(info)
                    currentPage = page
                    page.canvas.drawColor(Color.WHITE)
                    page.canvas
                },
                onFinishPage = { canvas, pIdx ->
                    val footerPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                        color = Color.rgb(120, 124, 132)
                        textSize = 22f * scale
                        textAlign = Paint.Align.CENTER
                    }
                    canvas.drawText("第 $pIdx 页", PDF_W / 2f, PDF_H - 54f * scale, footerPaint)
                }
            )
            currentPage?.let { doc.finishPage(it) }
            FileOutputStream(outFile).use { fos -> doc.writeTo(fos) }
        } finally {
            doc.close()
        }
        outFile
    }

    private fun renderPages(
        blocks: List<ContractBlock>,
        pageW: Int,
        pageH: Int,
        scale: Float,
        onNewPage: () -> Canvas,
        onFinishPage: (Canvas, Int) -> Unit
    ) {
        val marginX = 128f * scale
        val marginTop = 136f * scale
        val marginBottom = 132f * scale
        val contentW = pageW - marginX * 2f
        val maxY = pageH - marginBottom

        val titlePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.rgb(15, 16, 20)
            textSize = 54f * scale
            typeface = Typeface.create(Typeface.SERIF, Typeface.BOLD)
            textAlign = Paint.Align.CENTER
        }
        val headingPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.rgb(18, 20, 24)
            textSize = 33f * scale
            typeface = Typeface.create(Typeface.SANS_SERIF, Typeface.BOLD)
        }
        val bodyPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.rgb(28, 30, 35)
            textSize = 27f * scale
            typeface = Typeface.create(Typeface.SANS_SERIF, Typeface.NORMAL)
        }
        val tableHeaderPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.rgb(20, 22, 26)
            textSize = 23f * scale
            typeface = Typeface.create(Typeface.SANS_SERIF, Typeface.BOLD)
        }
        val tableCellPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.rgb(34, 36, 42)
            textSize = 22f * scale
            typeface = Typeface.create(Typeface.SANS_SERIF, Typeface.NORMAL)
        }
        val headerBgPaint = Paint().apply {
            color = Color.rgb(242, 244, 248)
            style = Paint.Style.FILL
        }
        val borderPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.rgb(176, 182, 192)
            style = Paint.Style.STROKE
            strokeWidth = max(1f, 1.5f * scale)
        }
        val dividerPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.rgb(212, 216, 224)
            strokeWidth = max(1f, 1.5f * scale)
        }

        var pageIdx = 1
        var canvas = onNewPage()
        var cursorY = marginTop

        fun ensureSpace(neededHeight: Float) {
            if (cursorY + neededHeight > maxY && cursorY > marginTop + 10f) {
                onFinishPage(canvas, pageIdx)
                pageIdx++
                canvas = onNewPage()
                cursorY = marginTop
            }
        }

        if (blocks.isEmpty()) {
            canvas.drawText("（暂无内容）", pageW / 2f, marginTop + 60f * scale, titlePaint)
            onFinishPage(canvas, pageIdx)
            return
        }

        for (block in blocks) {
            when (block) {
                is ContractBlock.Title -> {
                    val wrapped = wrapTextLines(block.text, titlePaint, contentW)
                    val lineH = titlePaint.textSize * 1.42f
                    ensureSpace(wrapped.size * lineH + 28f * scale)
                    for (ln in wrapped) {
                        cursorY += titlePaint.textSize
                        canvas.drawText(ln, pageW / 2f, cursorY, titlePaint)
                        cursorY += titlePaint.textSize * 0.42f
                    }
                    cursorY += 22f * scale
                }

                is ContractBlock.Heading -> {
                    val wrapped = wrapTextLines(block.text, headingPaint, contentW)
                    val lineH = headingPaint.textSize * 1.48f
                    ensureSpace(wrapped.size * lineH + 26f * scale)
                    cursorY += 16f * scale
                    for (ln in wrapped) {
                        cursorY += headingPaint.textSize
                        canvas.drawText(ln, marginX, cursorY, headingPaint)
                        cursorY += headingPaint.textSize * 0.48f
                    }
                    cursorY += 8f * scale
                }

                is ContractBlock.Divider -> {
                    ensureSpace(24f * scale)
                    cursorY += 12f * scale
                    canvas.drawLine(marginX, cursorY, marginX + contentW, cursorY, dividerPaint)
                    cursorY += 14f * scale
                }

                is ContractBlock.Paragraph -> {
                    val wrapped = wrapTextLines(block.text, bodyPaint, contentW)
                    val lineH = bodyPaint.textSize * 1.55f
                    for (ln in wrapped) {
                        ensureSpace(lineH)
                        cursorY += bodyPaint.textSize
                        canvas.drawText(ln, marginX, cursorY, bodyPaint)
                        cursorY += bodyPaint.textSize * 0.55f
                    }
                    cursorY += 8f * scale
                }

                is ContractBlock.Table -> {
                    val cols = block.headers.size.coerceAtLeast(1)
                    val colWidths = computeColumnWidths(block, contentW)
                    val cellPadX = 11f * scale
                    val cellPadY = 10f * scale

                    val allRows = listOf(block.headers) + block.rows
                    allRows.forEachIndexed { rIdx, rowCells ->
                        val isHeader = rIdx == 0
                        val paint = if (isHeader) tableHeaderPaint else tableCellPaint
                        val lineH = paint.textSize * 1.38f

                        val wrappedCols = List(cols) { c ->
                            val txt = rowCells.getOrNull(c).orEmpty()
                            val avail = (colWidths[c] - cellPadX * 2f).coerceAtLeast(24f * scale)
                            wrapTextLines(txt, paint, avail).ifEmpty { listOf("") }
                        }
                        val maxLines = wrappedCols.maxOf { it.size }.coerceAtLeast(1)
                        val rowH = maxLines * lineH + cellPadY * 2f
                        ensureSpace(rowH)

                        val top = cursorY
                        val bot = cursorY + rowH
                        if (isHeader) {
                            canvas.drawRect(marginX, top, marginX + contentW, bot, headerBgPaint)
                        }
                        var x = marginX
                        for (c in 0 until cols) {
                            val cw = colWidths[c]
                            canvas.drawRect(x, top, x + cw, bot, borderPaint)
                            var ty = top + cellPadY + paint.textSize
                            for (ln in wrappedCols[c]) {
                                canvas.drawText(ln, x + cellPadX, ty, paint)
                                ty += lineH
                            }
                            x += cw
                        }
                        cursorY = bot
                    }
                    cursorY += 18f * scale
                }
            }
        }
        onFinishPage(canvas, pageIdx)
    }

    private fun computeColumnWidths(table: ContractBlock.Table, totalW: Float): FloatArray {
        val cols = table.headers.size.coerceAtLeast(1)
        val weights = FloatArray(cols) { 1f }
        for (c in 0 until cols) {
            var maxLen = table.headers.getOrNull(c)?.length ?: 2
            for (r in table.rows) {
                val len = r.getOrNull(c)?.length ?: 0
                if (len > maxLen) maxLen = len
            }
            // Weighted gently so long description columns get wider space while numeric columns stay compact
            weights[c] = min(28f, max(3.5f, maxLen.toFloat()))
        }
        val sum = weights.sum().coerceAtLeast(1f)
        val minW = totalW / (cols * 1.85f)
        val widths = FloatArray(cols) { c -> max(minW, totalW * (weights[c] / sum)) }
        val wSum = widths.sum().coerceAtLeast(1f)
        for (c in 0 until cols) widths[c] = widths[c] * (totalW / wSum)
        return widths
    }

    private fun wrapTextLines(text: String, paint: Paint, maxWidth: Float): List<String> {
        if (text.isEmpty()) return emptyList()
        val lines = ArrayList<String>()
        var start = 0
        while (start < text.length) {
            val count = paint.breakText(text, start, text.length, true, maxWidth, null)
            val take = max(1, count)
            lines.add(text.substring(start, start + take))
            start += take
        }
        return lines
    }
}
