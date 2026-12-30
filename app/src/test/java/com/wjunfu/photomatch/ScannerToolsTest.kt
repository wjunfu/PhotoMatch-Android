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
    fun detectDocumentQuad_ignoresDeskLampGlareAndSpeckles() {
        val w = 120
        val h = 160
        // Dark granite desk with bright left-side lamp glare (luma ~145) + bright speckles
        val pixels = IntArray(w * h) { idx ->
            val x = idx % w
            val y = idx / w
            val glare = if (x < 22 && y > 95) 144 else 58
            val speckle = if ((x * 37 + y * 17) % 41 == 0) 210 else glare
            rgb(speckle, speckle, speckle)
        }
        // Bright white paper in [26..98, 22..136]
        for (y in 22..136) {
            for (x in 26..98) {
                pixels[y * w + x] = rgb(225, 225, 222)
            }
        }

        val quad = ScannerEngine.detectDocumentQuadFromPixels(pixels, w, h)
        assertTrue("Quad should be convex", quad.isConvex())
        assertEquals(26f / (w - 1), quad.tl.x, 0.05f)
        assertEquals(22f / (h - 1), quad.tl.y, 0.05f)
        assertEquals(98f / (w - 1), quad.br.x, 0.05f)
        assertEquals(136f / (h - 1), quad.br.y, 0.05f)
    }

    @Test
    fun hdContract_liftsShadowsDarkensFaintTextAndPreservesRedSeal() {
        val w = 96
        val h = 96
        val pixels = IntArray(w * h)
        // Left half lit paper (230), right half shadowed paper (130)
        for (y in 0 until h) {
            for (x in 0 until w) {
                val bg = if (x < w / 2) 230 else 130
                pixels[y * w + x] = rgb(bg, bg, bg)
            }
        }
        // Faint gray printed text in shadowed right half (raw 82 vs local 130 -> ~160 normalized)
        for (y in 44..48) {
            for (x in 62..76) {
                pixels[y * w + x] = rgb(82, 82, 82)
            }
        }
        // Red company seal patch on lit left half
        for (y in 20..28) {
            for (x in 18..26) {
                pixels[y * w + x] = rgb(215, 130, 130)
            }
        }

        val out = ScannerEngine.applyScanFilterPixels(pixels, w, h, ScanFilter.HD_CONTRACT)
        val shadowPaper = (out[18 * w + 72] ushr 16) and 0xFF
        val faintInkR = (out[46 * w + 68] ushr 16) and 0xFF
        val sealPx = out[24 * w + 22]
        val sealR = (sealPx ushr 16) and 0xFF
        val sealG = (sealPx ushr 8) and 0xFF

        assertTrue("Shadowed paper should lift to pure white (got $shadowPaper)", shadowPaper >= 245)
        assertTrue("Faint 9pt gray ink should darken sharply (got $faintInkR)", faintInkR <= 105)
        assertTrue("Red company seal must stay vividly red (R=$sealR, G=$sealG)", sealR > sealG + 60)
    }

    @Test
    fun hdContract_preservesNaturalWarmWoodPhotoWithoutFalseRedTint() {
        val w = 96
        val h = 96
        val pixels = IntArray(w * h) { rgb(240, 240, 238) }
        // Warm tan wood table photo embedded inside a contract (R=206, G=170, B=130)
        for (y in 30..50) {
            for (x in 30..50) {
                pixels[y * w + x] = rgb(206, 170, 130)
            }
        }
        val out = ScannerEngine.applyScanFilterPixels(pixels, w, h, ScanFilter.HD_CONTRACT)
        val woodPx = out[40 * w + 40]
        val r = (woodPx ushr 16) and 0xFF
        val g = (woodPx ushr 8) and 0xFF
        val b = woodPx and 0xFF
        assertTrue("Embedded warm wood photo must keep G noticeably above B (not turn crimson red: R=$r G=$g B=$b)", g > b + 20)
        assertTrue("Embedded warm wood photo must keep natural brightness (G=$g)", g > 130)
    }

    @Test
    fun eraseColorInk_removesBlueAndRedHandwritingKeepsBlackPrint() {
        val w = 96
        val h = 96
        val pixels = IntArray(w * h) { rgb(235, 235, 232) }
        for (y in 20..30) {
            for (x in 16..26) {
                pixels[y * w + x] = rgb(24, 24, 24)
            }
        }
        for (y in 20..30) {
            for (x in 50..60) {
                pixels[y * w + x] = rgb(25, 75, 210)
            }
        }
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
    fun ocrProbMap_extractsBoxesAndDeduplicatesTiles() {
        val mapW = 120
        val mapH = 120
        val prob = FloatArray(mapW * mapH)
        for (y in 15..25) for (x in 65..100) prob[y * mapW + x] = 0.88f
        for (y in 16..26) for (x in 10..45) prob[y * mapW + x] = 0.91f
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

        // Duplicate box in overlapping tile band should merge cleanly
        val merged = OfflineOcrEngine.mergeTileBoxes(boxes + boxes[2].copy(detScore = 0.72f))
        assertEquals(3, merged.size)
    }

    @Test
    fun ctcGreedyDecode_collapsesRepeatsAndBlanks() {
        val vocab = listOf("", "合", "同", "编", "号", " ")
        val numClasses = vocab.size
        val indices = intArrayOf(0, 1, 1, 0, 2, 3, 3, 4)
        val probs = FloatArray(indices.size * numClasses)
        indices.forEachIndexed { t, cls -> probs[t * numClasses + cls] = 0.95f }
        val (text, conf) = OfflineOcrEngine.ctcGreedyDecode(probs, indices.size, numClasses, vocab)
        assertEquals("合同编号", text)
        assertEquals(0.95f, conf, 0.01f)
    }

    @Test
    fun formatLinesToContractMarkdown_buildsTitleHeadingAndTable() {
        val lines = listOf(
            OcrLineResult("供货合同", 0.98f, OcrBox(420, 40, 580, 90)),
            OcrLineResult("一、产品明细", 0.96f, OcrBox(60, 140, 260, 175)),
            OcrLineResult("产品名称", 0.95f, OcrBox(60, 200, 180, 230)),
            OcrLineResult("数量", 0.95f, OcrBox(320, 202, 390, 232)),
            OcrLineResult("单价(元)", 0.95f, OcrBox(520, 200, 640, 230)),
            OcrLineResult("桌子", 0.94f, OcrBox(60, 260, 140, 290)),
            OcrLineResult("1", 0.97f, OcrBox(330, 262, 360, 290)),
            OcrLineResult("6800", 0.97f, OcrBox(530, 260, 610, 290))
        )
        val md = OfflineOcrEngine.formatLinesToContractMarkdown(lines, pageWidth = 1000)
        assertTrue(md.contains("# 供货合同"))
        assertTrue(md.contains("## 一、产品明细"))
        assertTrue(md.contains("| 产品名称 | 数量 | 单价(元) |"))
        assertTrue(md.contains("| 桌子 | 1 | 6800 |"))
    }

    @Test
    fun contractRenderer_parsesStructuredBlocksCleanly() {
        val md = """
            # 供货合同
            采购方：河北商迅进出口有限公司

            ## 一、产品明细
            | 产品名称 | 数量 | 单价(元) |
            | --- | --- | --- |
            | 桌子 | 1 | 6800 |
            ---
            2.1 预付款 3400 元
        """.trimIndent()

        val blocks = ContractRenderer.parseContractBlocks(md)
        assertEquals(6, blocks.size)
        assertEquals(ContractBlock.Title("供货合同"), blocks[0])
        assertEquals(ContractBlock.Paragraph("采购方：河北商迅进出口有限公司"), blocks[1])
        assertEquals(ContractBlock.Heading("一、产品明细"), blocks[2])
        val tbl = blocks[3] as ContractBlock.Table
        assertEquals(listOf("产品名称", "数量", "单价(元)"), tbl.headers)
        assertEquals(listOf(listOf("桌子", "1", "6800")), tbl.rows)
        assertEquals(ContractBlock.Divider, blocks[4])
        assertEquals(ContractBlock.Paragraph("2.1 预付款 3400 元"), blocks[5])
    }

    @Test
    fun cloudVisionAi_stripsMarkdownFencesCleanly() {
        val fenced = "```markdown\n# 供货合同\n| 名称 | 价格 |\n| --- | --- |\n| 桌子 | 6800 |\n```"
        val cleaned = CloudVisionAi.stripMarkdownCodeFences(fenced)
        assertTrue(cleaned.startsWith("# 供货合同"))
        assertTrue(!cleaned.contains("```"))
    }

    @Test
    fun docxExporter_createsValidOpenXmlArchiveWithRealTableAndEscaping() {
        val tmp = File.createTempFile("photomatch_contract_test_", ".docx")
        try {
            val md = """
                # 供货合同 <A&B>
                ## 一、产品明细
                | 产品名称 | 价格 |
                | --- | --- |
                | 实木桌 | 6800 & 税率 < 13% |
            """.trimIndent()
            DocxExporter.exportMarkdownToDocx(md, tmp)
            assertTrue("DOCX file should be non-empty", tmp.length() > 250L)
            ZipFile(tmp).use { zip ->
                assertTrue(zip.getEntry("[Content_Types].xml") != null)
                assertTrue(zip.getEntry("_rels/.rels") != null)
                val docEntry = zip.getEntry("word/document.xml")
                assertTrue(docEntry != null)
                val xml = zip.getInputStream(docEntry).bufferedReader(Charsets.UTF_8).readText()
                assertTrue(xml.contains("供货合同 &lt;A&amp;B&gt;"))
                assertTrue(xml.contains("<w:tbl>"))
                assertTrue(xml.contains("6800 &amp; 税率 &lt; 13%"))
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
        assertEquals(listOf(0, 1, 2), PdfToolbox.parsePageRanges("3-1， 2", 5))
    }

    @Test
    fun amdTokenFactory_normalizesEndpointAndParsesReasoningFields() {
        assertEquals(
            "https://developer.amd.com.cn/radeon/api/v1/chat/completions",
            CloudVisionAi.normalizeChatCompletionsEndpoint("https://developer.amd.com.cn/radeon/api/v1", false)
        )
        assertEquals(
            "https://developer.amd.com.cn/radeon/api/v1/chat/completions",
            CloudVisionAi.normalizeChatCompletionsEndpoint("https://developer.amd.com.cn/radeon/api/v1/chat/completions/", false)
        )

        val reasoningJson = """
            {
              "choices": [{
                "message": {
                  "reasoning": "核对 3400 + 3400 = 6800，大写陆仟捌佰元整正确",
                  "content": "# 供货合同\n合计：6800元"
                }
              }]
            }
        """.trimIndent()
        val parsed = CloudVisionAi.parseOpenAiResponse(reasoningJson)
        assertTrue(parsed.reasoning.contains("3400 + 3400 = 6800"))
        assertEquals("# 供货合同\n合计：6800元", parsed.content)

        val inlineThinkJson = """
            {
              "choices": [{
                "message": {
                  "content": "<think>正在验算单价</think># 报价单"
                }
              }]
            }
        """.trimIndent()
        val parsed2 = CloudVisionAi.parseOpenAiResponse(inlineThinkJson)
        assertEquals("正在验算单价", parsed2.reasoning)
        assertEquals("# 报价单", parsed2.content)
    }

    @Test
    fun spatialOcrAndExcelCsvAndHistoryTitle_workCleanly() {
        val lines = listOf(
            OcrLineResult("供货合同", 0.98f, OcrBox(420, 40, 580, 90)),
            OcrLineResult("桌子", 0.95f, OcrBox(60, 200, 140, 230)),
            OcrLineResult("6800", 0.97f, OcrBox(520, 202, 600, 232))
        )
        val spatial = OfflineOcrEngine.formatLinesWithSpatialCoords(lines, pageWidth = 1000)
        assertTrue(spatial.contains("[L1] [X=42%] 供货合同"))
        assertTrue(spatial.contains("[X=6%] 桌子  |  [X=52%] 6800"))

        val md = """
            # 供货合同
            | 产品名称 | 备注 | 单价 |
            | --- | --- | --- |
            | 实木桌 | 含木架, 不含税 | 6800 |
        """.trimIndent()
        assertEquals("供货合同", ScanHistoryStore.extractContractTitle(md))

        val tmpCsv = File.createTempFile("photomatch_table_", ".csv")
        try {
            val rows = DocxExporter.exportTablesToCsv(md, tmpCsv)
            assertEquals(2, rows)
            val bytes = tmpCsv.readBytes()
            assertEquals(0xEF.toByte(), bytes[0])
            assertEquals(0xBB.toByte(), bytes[1])
            assertEquals(0xBF.toByte(), bytes[2])
            val text = String(bytes, 3, bytes.size - 3, Charsets.UTF_8)
            assertTrue(text.contains("\"含木架, 不含税\""))
        } finally {
            tmpCsv.delete()
        }
    }
}
