package com.wjunfu.photomatch

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import java.util.zip.ZipFile

class ScannerToolsTest {

    private fun rgb(r: Int, g: Int, b: Int): Int =
        (0xFF shl 24) or ((r and 0xFF) shl 16) or ((g and 0xFF) shl 8) or (b and 0xFF)

    @Test
    fun detectDocumentQuad_findsBrightPaperOnDarkDesk() {
        val w = 120
        val h = 160
        val pixels = IntArray(w * h) { rgb(28, 30, 35) }
        // Place bright white paper inside x in [18..101], y in [24..135]
        for (y in 24..135) {
            for (x in 18..101) {
                pixels[y * w + x] = rgb(242, 240, 236)
            }
        }

        val quad = ScannerEngine.detectDocumentQuadFromPixels(pixels, w, h)
        assertTrue("Quad should be convex", quad.isConvex())
        assertEquals(18f / (w - 1), quad.tl.x, 0.04f)
        assertEquals(24f / (h - 1), quad.tl.y, 0.04f)
        assertEquals(101f / (w - 1), quad.br.x, 0.04f)
        assertEquals(135f / (h - 1), quad.br.y, 0.04f)
    }

    @Test
    fun magicDeshadow_liftsShadowedPaperWhileKeepingInkDark() {
        val w = 96
        val h = 96
        val pixels = IntArray(w * h)
        // Left half bright lit paper (230), right half shadowed paper (125)
        for (y in 0 until h) {
            for (x in 0 until w) {
                val bg = if (x < w / 2) 230 else 125
                pixels[y * w + x] = rgb(bg, bg, bg)
            }
        }
        // Dark black printed stroke in shadowed region
        for (y in 44..48) {
            for (x in 60..76) {
                pixels[y * w + x] = rgb(18, 18, 18)
            }
        }

        val out = ScannerEngine.applyScanFilterPixels(pixels, w, h, ScanFilter.MAGIC_DESHADOW)
        val shadowPaper = (out[20 * w + 70] ushr 16) and 0xFF
        val inkPx = (out[46 * w + 68] ushr 16) and 0xFF
        assertTrue("Shadowed paper should lift to bright white (got $shadowPaper)", shadowPaper >= 235)
        assertTrue("Printed black ink should stay dark (got $inkPx)", inkPx <= 50)
    }

    @Test
    fun eraseColorInk_removesBlueAndRedHandwritingKeepsBlackPrint() {
        val w = 96
        val h = 96
        val pixels = IntArray(w * h) { rgb(235, 235, 232) }
        // Black printed block at (16..26, 20..30)
        for (y in 20..30) {
            for (x in 16..26) {
                pixels[y * w + x] = rgb(24, 24, 24)
            }
        }
        // Blue pen handwriting at (50..60, 20..30)
        for (y in 20..30) {
            for (x in 50..60) {
                pixels[y * w + x] = rgb(25, 75, 210)
            }
        }
        // Red pen grading mark at (50..60, 56..66)
        for (y in 56..66) {
            for (x in 50..60) {
                pixels[y * w + x] = rgb(215, 35, 35)
            }
        }

        val out = ScannerEngine.applyScanFilterPixels(pixels, w, h, ScanFilter.ERASE_COLOR_INK)
        val blackCenter = (out[25 * w + 21] ushr 16) and 0xFF
        val blueCenter = (out[25 * w + 55] ushr 16) and 0xFF
        val redCenter = (out[61 * w + 55] ushr 16) and 0xFF

        assertTrue("Black printed text must remain dark (got $blackCenter)", blackCenter < 45)
        assertEquals("Blue handwriting must be erased to pure white", 255, blueCenter)
        assertEquals("Red handwriting must be erased to pure white", 255, redCenter)
    }

    @Test
    fun ocrProbMap_extractsBoxesInReadingOrder() {
        val mapW = 120
        val mapH = 120
        val prob = FloatArray(mapW * mapH)
        // Row 1 right box: x 65..100, y 15..25
        for (y in 15..25) for (x in 65..100) prob[y * mapW + x] = 0.88f
        // Row 1 left box: x 10..45, y 16..26
        for (y in 16..26) for (x in 10..45) prob[y * mapW + x] = 0.91f
        // Row 2 box: x 15..80, y 70..82
        for (y in 70..82) for (x in 15..80) prob[y * mapW + x] = 0.85f

        val boxes = OfflineOcrEngine.extractTextBoxesFromProbMap(
            probMap = prob,
            mapW = mapW,
            mapH = mapH,
            origW = 1200,
            origH = 1200
        )
        assertEquals(3, boxes.size)
        assertTrue("First box should be top-left", boxes[0].left < boxes[1].left)
        assertTrue("Third box should be below first row", boxes[2].top > boxes[0].bottom)
    }

    @Test
    fun ctcGreedyDecode_collapsesRepeatsAndBlanks() {
        val vocab = listOf("", "合", "同", "编", "号", " ")
        val numClasses = vocab.size
        // Sequence: blank(0), 合(1), 合(1), blank(0), 同(2), 编(3), 编(3), 号(4)
        val indices = intArrayOf(0, 1, 1, 0, 2, 3, 3, 4)
        val probs = FloatArray(indices.size * numClasses)
        indices.forEachIndexed { t, cls ->
            probs[t * numClasses + cls] = 0.95f
        }
        val (text, conf) = OfflineOcrEngine.ctcGreedyDecode(probs, indices.size, numClasses, vocab)
        assertEquals("合同编号", text)
        assertEquals(0.95f, conf, 0.01f)
    }

    @Test
    fun formatLinesToParagraphs_joinsSameRowAndBreaksNewLines() {
        val lines = listOf(
            OcrLineResult("甲方：", 0.95f, OcrBox(10, 10, 100, 40)),
            OcrLineResult("深圳科技有限公司", 0.96f, OcrBox(120, 12, 420, 42)),
            OcrLineResult("日期：2026-12-27", 0.94f, OcrBox(10, 90, 300, 120))
        )
        val formatted = OfflineOcrEngine.formatLinesToParagraphs(lines)
        assertEquals("甲方：  深圳科技有限公司\n日期：2026-12-27", formatted)
    }

    @Test
    fun docxExporter_createsValidOpenXmlArchiveWithEscapedContent() {
        val tmp = File.createTempFile("photomatch_ocr_test_", ".docx")
        try {
            DocxExporter.exportTextToDocx(
                title = "报价单 <A&B>",
                bodyText = "第一行：价格 100 & 税率 < 13%\n第二行：确认签字",
                outFile = tmp
            )
            assertTrue("DOCX file should be non-empty", tmp.length() > 200L)
            ZipFile(tmp).use { zip ->
                assertTrue(zip.getEntry("[Content_Types].xml") != null)
                assertTrue(zip.getEntry("_rels/.rels") != null)
                val docEntry = zip.getEntry("word/document.xml")
                assertTrue(docEntry != null)
                val xml = zip.getInputStream(docEntry).bufferedReader(Charsets.UTF_8).readText()
                assertTrue(xml.contains("报价单 &lt;A&amp;B&gt;"))
                assertTrue(xml.contains("第一行：价格 100 &amp; 税率 &lt; 13%"))
                assertTrue(xml.contains("第二行：确认签字"))
            }
        } finally {
            tmp.delete()
        }
    }

    @Test
    fun parsePageRanges_parsesRangesAndClampsOutOfBounds() {
        assertEquals(listOf(0, 1, 2, 4), PdfToolbox.parsePageRanges("1-3, 5", 10))
        assertEquals(listOf(0, 1, 2), PdfToolbox.parsePageRanges("1-99", 3))
        assertEquals(listOf(0, 1, 2, 3), PdfToolbox.parsePageRanges("", 4))
        assertEquals(listOf(2, 1, 0).sorted(), PdfToolbox.parsePageRanges("3-1， 2", 5))
    }
}
