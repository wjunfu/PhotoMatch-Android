package com.wjunfu.photomatch

import java.io.File
import java.io.FileOutputStream
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream

/**
 * Zero-dependency OpenXML Word (.docx) generator.
 * Produces a valid .docx archive with centered titles, bold section headings,
 * and bordered OpenXML `<w:tbl>` tables readable natively by Microsoft Word,
 * WPS Office, WeChat, and DingTalk without bundling a 25MB Apache POI library.
 */
object DocxExporter {

    fun exportTextToDocx(title: String, bodyText: String, outFile: File): File {
        val md = if (title.isNotBlank()) "# $title\n\n$bodyText" else bodyText
        return exportMarkdownToDocx(md, outFile)
    }

    fun exportMarkdownToDocx(markdown: String, outFile: File): File {
        outFile.parentFile?.mkdirs()
        ZipOutputStream(FileOutputStream(outFile)).use { zip ->
            writeEntry(zip, "[Content_Types].xml", CONTENT_TYPES_XML)
            writeEntry(zip, "_rels/.rels", ROOT_RELS_XML)
            writeEntry(zip, "word/document.xml", buildMarkdownDocumentXml(markdown))
        }
        return outFile
    }

    fun buildDocumentXml(title: String, bodyText: String): String {
        val md = if (title.isNotBlank()) "# $title\n\n$bodyText" else bodyText
        return buildMarkdownDocumentXml(md)
    }

    fun buildMarkdownDocumentXml(markdown: String): String {
        val blocks = ContractRenderer.parseContractBlocks(markdown)
        val sb = StringBuilder()
        sb.append("""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>""")
        sb.append("""<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>""")

        for (block in blocks) {
            when (block) {
                is ContractBlock.Title -> {
                    sb.append("""<w:p><w:pPr><w:jc w:val="center"/><w:spacing w:after="240"/></w:pPr>""")
                    sb.append("""<w:r><w:rPr><w:b/><w:sz w:val="36"/></w:rPr><w:t xml:space="preserve">""")
                    sb.append(escapeXml(block.text))
                    sb.append("""</w:t></w:r></w:p>""")
                }

                is ContractBlock.Heading -> {
                    sb.append("""<w:p><w:pPr><w:spacing w:before="200" w:after="100"/></w:pPr>""")
                    sb.append("""<w:r><w:rPr><w:b/><w:sz w:val="26"/></w:rPr><w:t xml:space="preserve">""")
                    sb.append(escapeXml(block.text))
                    sb.append("""</w:t></w:r></w:p>""")
                }

                is ContractBlock.Divider -> {
                    sb.append("""<w:p><w:pPr><w:pBdr><w:bottom w:val="single" w:sz="6" w:space="1" w:color="CCCCCC"/></w:pBdr></w:pPr></w:p>""")
                }

                is ContractBlock.Paragraph -> {
                    sb.append("""<w:p><w:pPr><w:spacing w:after="100" w:line="320" w:lineRule="auto"/></w:pPr>""")
                    sb.append("""<w:r><w:rPr><w:sz w:val="22"/></w:rPr><w:t xml:space="preserve">""")
                    sb.append(escapeXml(block.text))
                    sb.append("""</w:t></w:r></w:p>""")
                }

                is ContractBlock.Table -> {
                    sb.append("""<w:tbl><w:tblPr><w:tblW w:w="9000" w:type="dxa"/>""")
                    sb.append("""<w:tblBorders>""")
                    sb.append("""<w:top w:val="single" w:sz="4" w:space="0" w:color="999999"/>""")
                    sb.append("""<w:left w:val="single" w:sz="4" w:space="0" w:color="999999"/>""")
                    sb.append("""<w:bottom w:val="single" w:sz="4" w:space="0" w:color="999999"/>""")
                    sb.append("""<w:right w:val="single" w:sz="4" w:space="0" w:color="999999"/>""")
                    sb.append("""<w:insideH w:val="single" w:sz="4" w:space="0" w:color="BBBBBB"/>""")
                    sb.append("""<w:insideV w:val="single" w:sz="4" w:space="0" w:color="BBBBBB"/>""")
                    sb.append("""</w:tblBorders></w:tblPr>""")
                    val allRows = listOf(block.headers) + block.rows
                    allRows.forEachIndexed { rIdx, row ->
                        sb.append("<w:tr>")
                        val isHeader = rIdx == 0
                        for (cell in row) {
                            sb.append("<w:tc>")
                            if (isHeader) {
                                sb.append("""<w:tcPr><w:shd w:val="clear" w:color="auto" w:fill="F2F4F8"/></w:tcPr>""")
                            }
                            sb.append("<w:p><w:r><w:rPr>")
                            if (isHeader) sb.append("<w:b/>")
                            sb.append("""<w:sz w:val="20"/></w:rPr><w:t xml:space="preserve">""")
                            sb.append(escapeXml(cell))
                            sb.append("</w:t></w:r></w:p></w:tc>")
                        }
                        sb.append("</w:tr>")
                    }
                    sb.append("</w:tbl><w:p/>")
                }
            }
        }

        sb.append("""<w:sectPr><w:pgSz w:w="11906" w:h="16838"/><w:pgMar w:top="1440" w:right="1440" w:bottom="1440" w:left="1440"/></w:sectPr>""")
        sb.append("""</w:body></w:document>""")
        return sb.toString()
    }

    fun escapeXml(raw: String): String {
        val out = StringBuilder(raw.length)
        for (ch in raw) {
            when (ch) {
                '&' -> out.append("&amp;")
                '<' -> out.append("&lt;")
                '>' -> out.append("&gt;")
                '"' -> out.append("&quot;")
                '\'' -> out.append("&apos;")
                else -> if (ch.code >= 0x20 || ch == '\t') out.append(ch)
            }
        }
        return out.toString()
    }

    /**
     * Extracts all Markdown tables from a contract/quotation into a UTF-8 BOM `.csv` file
     * that opens cleanly in Microsoft Excel, WPS Office, and WeChat with zero Chinese mojibake.
     * Returns total exported rows (0 if no tables found).
     */
    fun exportTablesToCsv(markdown: String, outFile: File): Int {
        val (csv, rows) = buildCsvFromMarkdown(markdown)
        if (rows <= 0) return 0
        outFile.parentFile?.mkdirs()
        FileOutputStream(outFile).use { fos ->
            // UTF-8 BOM so Excel detects Chinese UTF-8 automatically
            fos.write(byteArrayOf(0xEF.toByte(), 0xBB.toByte(), 0xBF.toByte()))
            fos.write(csv.toByteArray(Charsets.UTF_8))
        }
        return rows
    }

    fun buildCsvFromMarkdown(markdown: String): Pair<String, Int> {
        val tables = ContractRenderer.parseContractBlocks(markdown)
            .filterIsInstance<ContractBlock.Table>()
        if (tables.isEmpty()) return "" to 0
        val sb = StringBuilder()
        var rowCount = 0
        tables.forEachIndexed { tIdx, tbl ->
            if (tIdx > 0) sb.append("\n")
            val allRows = listOf(tbl.headers) + tbl.rows
            for (row in allRows) {
                sb.append(row.joinToString(",") { escapeCsvCell(it) }).append("\r\n")
                rowCount++
            }
        }
        return sb.toString() to rowCount
    }

    private fun escapeCsvCell(cell: String): String {
        val clean = cell.replace("\r\n", " ").replace("\n", " ")
        return if (clean.contains(',') || clean.contains('"')) {
            "\"${clean.replace("\"", "\"\"")}\""
        } else {
            clean
        }
    }

    private fun writeEntry(zip: ZipOutputStream, name: String, content: String) {
        zip.putNextEntry(ZipEntry(name))
        zip.write(content.toByteArray(Charsets.UTF_8))
        zip.closeEntry()
    }

    private const val CONTENT_TYPES_XML =
        """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>""" +
            """<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">""" +
            """<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>""" +
            """<Default Extension="xml" ContentType="application/xml"/>""" +
            """<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>""" +
            """</Types>"""

    private const val ROOT_RELS_XML =
        """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>""" +
            """<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">""" +
            """<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>""" +
            """</Relationships>"""
}
