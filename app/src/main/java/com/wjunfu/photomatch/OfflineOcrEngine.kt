package com.wjunfu.photomatch

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.Closeable
import java.io.File
import java.io.FileOutputStream
import java.nio.FloatBuffer
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

data class OcrBox(
    val left: Int,
    val top: Int,
    val right: Int,
    val bottom: Int,
    val detScore: Float = 1f
) {
    val width: Int get() = max(1, right - left)
    val height: Int get() = max(1, bottom - top)
    val centerY: Float get() = (top + bottom) * 0.5f
}

data class OcrLineResult(
    val text: String,
    val confidence: Float,
    val box: OcrBox
)

data class OcrResult(
    val fullText: String,
    val lines: List<OcrLineResult>,
    val elapsedMs: Long
)

/**
 * 100% Offline Chinese + English + Digits OCR engine powered by PaddleOCR PP-OCRv5 Mobile
 * running on the app's existing ONNX Runtime Android 1.22.0:
 * - Lazy model extraction & loading (zero startup overhead until OCR is invoked)
 * - Pure-Kotlin DBNet connected-component box extraction + reading-order line grouping
 * - SVTR-LCNet CTC greedy decoding with the official 18,383-character Chinese/English dictionary
 */
class OfflineOcrEngine(private val context: Context) : Closeable {

    private var detSession: OrtSession? = null
    private var recSession: OrtSession? = null
    private var vocab: List<String>? = null

    @Synchronized
    private fun ensureLoaded(): Triple<OrtSession, OrtSession, List<String>> {
        val d = detSession
        val r = recSession
        val v = vocab
        if (d != null && r != null && v != null) return Triple(d, r, v)

        val dir = File(context.filesDir, "models/ocr").apply { mkdirs() }
        val detFile = extractAsset("$ASSET_DIR/$DET_FILE", File(dir, DET_FILE))
        val recFile = extractAsset("$ASSET_DIR/$REC_FILE", File(dir, REC_FILE))
        val dictFile = extractAsset("$ASSET_DIR/$DICT_FILE", File(dir, DICT_FILE))

        val env = OrtEnvironment.getEnvironment()
        val opts = OrtSession.SessionOptions().apply {
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            setIntraOpNumThreads(Runtime.getRuntime().availableProcessors().coerceIn(2, 4))
            setInterOpNumThreads(1)
        }
        val det = env.createSession(detFile.absolutePath, opts)
        val rec = env.createSession(recFile.absolutePath, opts)
        val dictLines = dictFile.readLines(Charsets.UTF_8)
        val fullVocab = ArrayList<String>(dictLines.size + 2).apply {
            add("") // index 0 = CTC blank
            addAll(dictLines)
            add(" ") // trailing space token
        }

        detSession = det
        recSession = rec
        vocab = fullVocab
        return Triple(det, rec, fullVocab)
    }

    private fun extractAsset(assetPath: String, target: File): File {
        val assetLen = try {
            context.assets.openFd(assetPath).use { it.length }
        } catch (_: Throwable) {
            -1L
        }
        if (target.exists() && target.length() > 10_000L && (assetLen <= 0L || target.length() == assetLen)) {
            return target
        }
        val tmp = File(target.parentFile, "${target.name}.tmp")
        context.assets.open(assetPath).use { input ->
            FileOutputStream(tmp).use { out ->
                input.copyTo(out, bufferSize = 64 * 1024)
            }
        }
        if (target.exists()) target.delete()
        if (!tmp.renameTo(target)) {
            tmp.copyTo(target, overwrite = true)
            tmp.delete()
        }
        return target
    }

    /**
     * Recognizes all Chinese/English/Numeric text from a scanned or raw photo offline.
     */
    suspend fun recognize(bitmap: Bitmap): OcrResult = withContext(Dispatchers.IO) {
        val t0 = System.currentTimeMillis()
        val (det, rec, dict) = ensureLoaded()
        val boxes = detectTextBoxes(det, bitmap)
        if (boxes.isEmpty()) {
            return@withContext OcrResult("", emptyList(), System.currentTimeMillis() - t0)
        }

        val lines = ArrayList<OcrLineResult>(boxes.size)
        for (box in boxes) {
            val crop = safeCrop(bitmap, box) ?: continue
            val (text, conf) = try {
                recognizeLine(rec, dict, crop)
            } finally {
                if (crop !== bitmap) crop.recycle()
            }
            val cleaned = text.trim()
            if (cleaned.isNotEmpty() && conf >= MIN_REC_CONFIDENCE) {
                lines.add(OcrLineResult(cleaned, conf, box))
            }
        }

        val fullText = formatLinesToParagraphs(lines)
        OcrResult(
            fullText = fullText,
            lines = lines,
            elapsedMs = System.currentTimeMillis() - t0
        )
    }

    private fun detectTextBoxes(det: OrtSession, src: Bitmap): List<OcrBox> {
        val longest = max(src.width, src.height)
        val scale = if (longest > DET_MAX_SIDE) DET_MAX_SIDE.toFloat() / longest.toFloat() else 1f
        val rw = max(32, ((src.width * scale) / 32f).roundToInt() * 32)
        val rh = max(32, ((src.height * scale) / 32f).roundToInt() * 32)
        val resized = Bitmap.createScaledBitmap(src, rw, rh, true)

        val probMap = try {
            val pixels = IntArray(rw * rh)
            resized.getPixels(pixels, 0, rw, 0, 0, rw, rh)
            val plane = rw * rh
            val input = FloatArray(3 * plane)
            for (i in 0 until plane) {
                val px = pixels[i]
                val r = ((px ushr 16) and 0xFF) * INV_255
                val g = ((px ushr 8) and 0xFF) * INV_255
                val b = (px and 0xFF) * INV_255
                // PaddleOCR BGR input normalized with ImageNet mean/std
                input[i] = (b - 0.485f) / 0.229f
                input[plane + i] = (g - 0.456f) / 0.224f
                input[2 * plane + i] = (r - 0.406f) / 0.225f
            }
            val env = OrtEnvironment.getEnvironment()
            val shape = longArrayOf(1L, 3L, rh.toLong(), rw.toLong())
            OnnxTensor.createTensor(env, FloatBuffer.wrap(input), shape).use { tensor ->
                det.run(mapOf(INPUT_NAME to tensor)).use { result ->
                    val outTensor = result.get(0) as? OnnxTensor ?: return emptyList()
                    val fb = outTensor.floatBuffer
                    val arr = FloatArray(fb.remaining())
                    fb.get(arr)
                    arr
                }
            }
        } finally {
            if (resized !== src) resized.recycle()
        }

        return extractTextBoxesFromProbMap(
            probMap = probMap,
            mapW = rw,
            mapH = rh,
            origW = src.width,
            origH = src.height
        )
    }

    private fun recognizeLine(rec: OrtSession, dict: List<String>, lineBmp: Bitmap): Pair<String, Float> {
        val ratio = lineBmp.width.toFloat() / max(1, lineBmp.height).toFloat()
        val rawW = max(REC_HEIGHT, (REC_HEIGHT * ratio).roundToInt()).coerceAtMost(REC_MAX_WIDTH)
        val padRight = 12
        val targetW = rawW + padRight
        val scaled = Bitmap.createScaledBitmap(lineBmp, rawW, REC_HEIGHT, true)
        val padded = Bitmap.createBitmap(targetW, REC_HEIGHT, Bitmap.Config.ARGB_8888)
        return try {
            val canvas = Canvas(padded)
            canvas.drawColor(Color.WHITE)
            canvas.drawBitmap(scaled, 0f, 0f, Paint(Paint.FILTER_BITMAP_FLAG))

            val pixels = IntArray(targetW * REC_HEIGHT)
            padded.getPixels(pixels, 0, targetW, 0, 0, targetW, REC_HEIGHT)
            val plane = targetW * REC_HEIGHT
            val input = FloatArray(3 * plane)
            for (i in 0 until plane) {
                val px = pixels[i]
                val r = ((px ushr 16) and 0xFF) * INV_255
                val g = ((px ushr 8) and 0xFF) * INV_255
                val b = (px and 0xFF) * INV_255
                // PP-OCRv5 rec: BGR normalized to [-1, 1]
                input[i] = (b - 0.5f) * 2f
                input[plane + i] = (g - 0.5f) * 2f
                input[2 * plane + i] = (r - 0.5f) * 2f
            }

            val env = OrtEnvironment.getEnvironment()
            val shape = longArrayOf(1L, 3L, REC_HEIGHT.toLong(), targetW.toLong())
            OnnxTensor.createTensor(env, FloatBuffer.wrap(input), shape).use { tensor ->
                rec.run(mapOf(INPUT_NAME to tensor)).use { result ->
                    val outTensor = result.get(0) as? OnnxTensor ?: return "" to 0f
                    val outShape = outTensor.info.shape
                    if (outShape.size != 3) return "" to 0f
                    val steps = outShape[1].toInt()
                    val numClasses = outShape[2].toInt()
                    val fb = outTensor.floatBuffer
                    val logits = FloatArray(fb.remaining())
                    fb.get(logits)
                    ctcGreedyDecode(logits, steps, numClasses, dict)
                }
            }
        } catch (_: Throwable) {
            "" to 0f
        } finally {
            if (scaled !== lineBmp) scaled.recycle()
            padded.recycle()
        }
    }

    private fun safeCrop(src: Bitmap, box: OcrBox): Bitmap? {
        val x = box.left.coerceIn(0, max(0, src.width - 2))
        val y = box.top.coerceIn(0, max(0, src.height - 2))
        val w = (box.right - x).coerceIn(2, src.width - x)
        val h = (box.bottom - y).coerceIn(2, src.height - y)
        return try {
            Bitmap.createBitmap(src, x, y, w, h)
        } catch (_: Throwable) {
            null
        }
    }

    @Synchronized
    override fun close() {
        try { detSession?.close() } catch (_: Throwable) {}
        try { recSession?.close() } catch (_: Throwable) {}
        detSession = null
        recSession = null
    }

    companion object {
        private const val ASSET_DIR = "ocr"
        private const val DET_FILE = "ppocrv5_det.onnx"
        private const val REC_FILE = "ppocrv5_rec.onnx"
        private const val DICT_FILE = "ppocrv5_dict.txt"
        private const val INPUT_NAME = "x"

        private const val DET_MAX_SIDE = 960
        private const val DET_THRESH = 0.30f
        private const val DET_BOX_SCORE_THRESH = 0.48f
        private const val REC_HEIGHT = 48
        private const val REC_MAX_WIDTH = 1280
        private const val MIN_REC_CONFIDENCE = 0.42f
        private const val INV_255 = 1f / 255f

        /**
         * Pure-Kotlin DBNet connected-component bounding-box extractor + unclip expansion
         * + top-to-bottom, left-to-right reading order sorter (100% JVM unit-testable).
         */
        fun extractTextBoxesFromProbMap(
            probMap: FloatArray,
            mapW: Int,
            mapH: Int,
            origW: Int,
            origH: Int,
            thresh: Float = DET_THRESH
        ): List<OcrBox> {
            val n = mapW * mapH
            if (n <= 0 || probMap.size < n) return emptyList()

            val visited = BooleanArray(n)
            val queue = IntArray(n)
            val rawBoxes = ArrayList<OcrBox>()
            val scaleX = origW.toFloat() / mapW.toFloat()
            val scaleY = origH.toFloat() / mapH.toFloat()

            for (start in 0 until n) {
                if (visited[start] || probMap[start] < thresh) continue
                var head = 0
                var tail = 0
                queue[tail++] = start
                visited[start] = true

                var minX = mapW; var maxX = 0
                var minY = mapH; var maxY = 0
                var scoreSum = 0f

                while (head < tail) {
                    val cur = queue[head++]
                    val cx = cur % mapW
                    val cy = cur / mapW
                    scoreSum += probMap[cur]
                    if (cx < minX) minX = cx
                    if (cx > maxX) maxX = cx
                    if (cy < minY) minY = cy
                    if (cy > maxY) maxY = cy

                    if (cx > 0 && !visited[cur - 1] && probMap[cur - 1] >= thresh) {
                        visited[cur - 1] = true; queue[tail++] = cur - 1
                    }
                    if (cx + 1 < mapW && !visited[cur + 1] && probMap[cur + 1] >= thresh) {
                        visited[cur + 1] = true; queue[tail++] = cur + 1
                    }
                    if (cy > 0 && !visited[cur - mapW] && probMap[cur - mapW] >= thresh) {
                        visited[cur - mapW] = true; queue[tail++] = cur - mapW
                    }
                    if (cy + 1 < mapH && !visited[cur + mapW] && probMap[cur + mapW] >= thresh) {
                        visited[cur + mapW] = true; queue[tail++] = cur + mapW
                    }
                }

                if (tail < 10) continue
                val meanScore = scoreSum / tail
                if (meanScore < DET_BOX_SCORE_THRESH) continue

                val bw = maxX - minX + 1
                val bh = maxY - minY + 1
                if (bw < 3 || bh < 3) continue

                // DBNet shrunk-box unclip expansion (generous horizontal/vertical margin so strokes never clip)
                val expandY = max(3f, bh * 0.42f)
                val expandX = max(6f, bh * 0.55f)

                val l = ((minX - expandX) * scaleX).roundToInt().coerceIn(0, origW - 2)
                val t = ((minY - expandY) * scaleY).roundToInt().coerceIn(0, origH - 2)
                val r = ((maxX + 1 + expandX) * scaleX).roundToInt().coerceIn(l + 2, origW)
                val b = ((maxY + 1 + expandY) * scaleY).roundToInt().coerceIn(t + 2, origH)
                rawBoxes.add(OcrBox(l, t, r, b, meanScore))
            }

            if (rawBoxes.isEmpty()) return emptyList()
            // Sort into natural reading order: top-to-bottom rows, left-to-right within the same row
            val sorted = rawBoxes.sortedWith(Comparator { a, b ->
                val lineTol = min(a.height, b.height) * 0.55f
                if (abs(a.centerY - b.centerY) <= lineTol) {
                    a.left.compareTo(b.left)
                } else {
                    a.top.compareTo(b.top)
                }
            })
            return sorted
        }

        /**
         * Pure-Kotlin CTC greedy decoder matching PP-OCRv5's `[1, T, 18385]` output.
         */
        fun ctcGreedyDecode(
            probs: FloatArray,
            steps: Int,
            numClasses: Int,
            vocab: List<String>
        ): Pair<String, Float> {
            val sb = StringBuilder()
            var prev = 0
            var confSum = 0f
            var charCount = 0
            for (t in 0 until steps) {
                val base = t * numClasses
                var bestIdx = 0
                var bestVal = probs[base]
                for (c in 1 until numClasses) {
                    val v = probs[base + c]
                    if (v > bestVal) {
                        bestVal = v
                        bestIdx = c
                    }
                }
                if (bestIdx != 0 && bestIdx != prev && bestIdx < vocab.size) {
                    sb.append(vocab[bestIdx])
                    confSum += bestVal.coerceIn(0f, 1f)
                    charCount++
                }
                prev = bestIdx
            }
            val avgConf = if (charCount > 0) confSum / charCount else 0f
            return sb.toString() to avgConf
        }

        /**
         * Groups OCR line boxes into clean readable text preserving same-row spacing & newlines.
         */
        fun formatLinesToParagraphs(lines: List<OcrLineResult>): String {
            if (lines.isEmpty()) return ""
            val sb = StringBuilder()
            var prev: OcrLineResult? = null
            for (line in lines) {
                val p = prev
                if (p != null) {
                    val sameRow = abs(line.box.centerY - p.box.centerY) <= min(line.box.height, p.box.height) * 0.55f
                    if (sameRow) {
                        sb.append("  ")
                    } else {
                        sb.append("\n")
                    }
                }
                sb.append(line.text)
                prev = line
            }
            return sb.toString()
        }
    }
}
