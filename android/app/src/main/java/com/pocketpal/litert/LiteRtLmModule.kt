package com.pocketpal.litert

import com.facebook.react.bridge.Arguments
import com.facebook.react.bridge.Promise
import com.facebook.react.bridge.ReactApplicationContext
import com.facebook.react.bridge.ReactContextBaseJavaModule
import com.facebook.react.bridge.ReactMethod
import com.facebook.react.bridge.ReadableArray
import com.facebook.react.bridge.ReadableMap
import com.facebook.react.bridge.WritableMap
import com.facebook.react.modules.core.DeviceEventManagerModule
import com.google.ai.edge.litertlm.Backend
import com.google.ai.edge.litertlm.Content
import com.google.ai.edge.litertlm.Contents
import com.google.ai.edge.litertlm.Conversation
import com.google.ai.edge.litertlm.ConversationConfig
import com.google.ai.edge.litertlm.Engine
import com.google.ai.edge.litertlm.EngineConfig
import com.google.ai.edge.litertlm.Message
import com.google.ai.edge.litertlm.Role
import com.google.ai.edge.litertlm.SamplerConfig
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.launch
import java.io.File

/**
 * LiteRT-LM bridge.
 *
 * The important design point: PocketPal is stateless — it hands the whole
 * message array to the engine on every turn, and the user is free to edit,
 * delete or regenerate anything. LiteRT's Conversation is stateful, so the two
 * are kept in sync instead of pretending one of them is the other:
 *
 *  - if the incoming history matches what the live conversation already saw,
 *    only the new user turn is sent (cheap, keeps the KV cache);
 *  - otherwise the conversation is thrown away and rebuilt with the full
 *    history injected as `initialMessages` (correct, costs one prefill).
 */
class LiteRtLmModule(private val reactContext: ReactApplicationContext) :
    ReactContextBaseJavaModule(reactContext) {

    private var engine: Engine? = null
    private var conversation: Conversation? = null
    private var job: Job? = null
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)

    private var backendName: String = "none"
    private var visionBackendName: String = "none"
    private var maxNumTokens: Int = 4096

    /** What the live conversation has already been fed, in order. */
    private val seenTurns = mutableListOf<String>()
    private var seenSystem: String = ""

    override fun getName() = "LiteRtLm"

    // ---------------------------------------------------------------- lifecycle

    @ReactMethod
    fun load(path: String, options: ReadableMap?, promise: Promise) {
        scope.launch {
            releaseInternal()

            val nativeDir = reactContext.applicationInfo.nativeLibraryDir
            val cacheDir = reactContext.cacheDir.absolutePath

            maxNumTokens = if (options != null && options.hasKey("maxNumTokens")) {
                options.getInt("maxNumTokens")
            } else {
                4096
            }
            val wantVision = options != null && options.hasKey("vision") && options.getBoolean("vision")

            // NPU first, then GPU, then CPU. Vision always rides on the GPU
            // runtime, so it can be paired with an NPU main backend.
            val candidates = mutableListOf<Triple<String, Backend, Backend?>>()
            if (wantVision) {
                candidates.add(Triple("npu", Backend.NPU(nativeDir), Backend.GPU()))
            }
            candidates.add(Triple("npu", Backend.NPU(nativeDir), null))
            candidates.add(Triple("gpu", Backend.GPU(), null))
            candidates.add(Triple("cpu", Backend.CPU(), null))

            val errors = mutableListOf<String>()
            for (candidate in candidates) {
                var attempt: Engine? = null
                try {
                    val config = EngineConfig(
                        path,
                        candidate.second,
                        candidate.third,
                        null,
                        maxNumTokens,
                        if (candidate.third != null) 2 else null,
                        cacheDir,
                    )
                    attempt = Engine(config)
                    attempt.initialize()
                    engine = attempt
                    backendName = candidate.first
                    visionBackendName = if (candidate.third != null) "gpu" else "none"
                    promise.resolve(describe())
                    return@launch
                } catch (t: Throwable) {
                    errors.add(
                        candidate.first + (if (candidate.third != null) "+vision" else "") + ": " + t.message,
                    )
                    runCatching { attempt?.close() }
                    engine = null
                }
            }
            promise.reject("LITERT_LOAD_FAILED", errors.joinToString(" | "))
        }
    }

    private fun describe(): WritableMap = Arguments.createMap().apply {
        putString("backend", backendName)
        putString("visionBackend", visionBackendName)
        putInt("maxNumTokens", maxNumTokens)
        putBoolean("vision", visionBackendName != "none")
    }

    @ReactMethod
    fun unload(promise: Promise) {
        scope.launch {
            releaseInternal()
            promise.resolve(true)
        }
    }

    // ------------------------------------------------------------------ generate

    @ReactMethod
    fun generate(request: ReadableMap, promise: Promise) {
        val eng = engine
        if (eng == null) {
            promise.reject("LITERT_NO_ENGINE", "model is not loaded")
            return
        }

        val messages = parseMessages(request)
        if (messages.isEmpty()) {
            promise.reject("LITERT_BAD_REQUEST", "empty message list")
            return
        }

        val systemText = if (request.hasKey("system")) request.getString("system") ?: "" else ""
        val samplerMap = if (request.hasKey("sampler")) request.getMap("sampler") else null
        val sampler = SamplerConfig(
            if (samplerMap != null && samplerMap.hasKey("topK")) samplerMap.getInt("topK") else 40,
            if (samplerMap != null && samplerMap.hasKey("topP")) samplerMap.getDouble("topP") else 0.95,
            if (samplerMap != null && samplerMap.hasKey("temperature")) {
                samplerMap.getDouble("temperature")
            } else {
                0.8
            },
            if (samplerMap != null && samplerMap.hasKey("seed")) samplerMap.getInt("seed") else 0,
        )
        val maxOutput = if (request.hasKey("maxTokens")) request.getInt("maxTokens") else -1

        job?.cancel()
        job = scope.launch {
            var active: Conversation? = null
            var reusing = false
            val reply = StringBuilder()
            val startNs = System.nanoTime()
            var createMs = 0L
            var firstTokenMs = 0L
            try {
                val expected = messages.map { signature(it) }
                val prefix = expected.dropLast(1)
                val reusable = conversation != null &&
                    seenSystem == systemText &&
                    seenTurns == prefix

                val conv: Conversation
                if (reusable) {
                    conv = conversation!!
                    active = conv
                    reusing = true
                } else {
                    runCatching { conversation?.close() }
                    conversation = null
                    seenTurns.clear()

                    val history = messages.dropLast(1).map { toMessage(it) }
                    val config = ConversationConfig(
                        if (systemText.isNotBlank()) Contents.of(systemText) else null,
                        history,
                        emptyList(),
                        sampler,
                        false,
                        emptyList(),
                        emptyMap(),
                        null,
                        true,
                        if (maxOutput > 0) maxOutput else null,
                    )
                    val createStart = System.nanoTime()
                    conv = eng.createConversation(config)
                    createMs = (System.nanoTime() - createStart) / 1_000_000
                    active = conv
                }

                val lastUser = messages.last()
                val flow = conv.sendMessageAsync(contentsOf(lastUser, allowImages = true))

                flow.collect { message ->
                    val piece = message.contents.contents
                        .filterIsInstance<Content.Text>()
                        .joinToString("") { it.text }
                    if (piece.isNotEmpty()) {
                        if (reply.isEmpty()) {
                            firstTokenMs = (System.nanoTime() - startNs) / 1_000_000
                        }
                        reply.append(piece)
                        emitToken(piece)
                    }
                }

                // Success: the live conversation now knows the whole exchange,
                // so mirror exactly what it holds (history + the new reply).
                seenTurns.clear()
                seenTurns.addAll(expected)
                seenTurns.add("assistant\u0000" + reply.toString() + "\u0000")
                seenSystem = systemText
                conversation = conv
                emitTiming(
                    createMs,
                    firstTokenMs,
                    (System.nanoTime() - startNs) / 1_000_000,
                    reply.length,
                    reusing,
                )
                emitDone(reply.toString())
            } catch (c: CancellationException) {
                // The user pressed stop, or a newer turn superseded this one.
                runCatching { active?.cancelProcess() }
                dropConversation(active)
                emitDone(reply.toString())
            } catch (t: Throwable) {
                dropConversation(active)
                emitError(t.message ?: t.javaClass.simpleName)
                // A failed run leaves the native state unknown — force a rebuild.
                conversation = null
                seenTurns.clear()
            }
        }
        promise.resolve(true)
    }

    @ReactMethod
    fun stop(promise: Promise) {
        val current = job
        val active = conversation
        job = null
        scope.launch {
            runCatching { active?.cancelProcess() }
            runCatching { current?.cancelAndJoin() }
            promise.resolve(true)
        }
    }

    /** Drops conversation state so the next turn replays history from scratch. */
    @ReactMethod
    fun reset(promise: Promise) {
        scope.launch {
            dropConversation(conversation)
            conversation = null
            seenTurns.clear()
            seenSystem = ""
            promise.resolve(true)
        }
    }

    // ------------------------------------------------------------------ helpers

    private data class Turn(val role: String, val text: String, val images: List<String>)

    private fun signature(turn: Turn): String =
        turn.role + "\u0000" + turn.text + "\u0000" + turn.images.joinToString(",")

    private fun parseMessages(request: ReadableMap): List<Turn> {
        if (!request.hasKey("messages")) return emptyList()
        val array: ReadableArray = request.getArray("messages") ?: return emptyList()
        val out = mutableListOf<Turn>()
        for (i in 0 until array.size()) {
            val item = array.getMap(i) ?: continue
            val role = if (item.hasKey("role")) item.getString("role") ?: "user" else "user"
            val text = if (item.hasKey("text")) item.getString("text") ?: "" else ""
            val images = mutableListOf<String>()
            if (item.hasKey("images")) {
                val imgs = item.getArray("images")
                if (imgs != null) {
                    for (j in 0 until imgs.size()) {
                        imgs.getString(j)?.let { images.add(it) }
                    }
                }
            }
            if (text.isBlank() && images.isEmpty()) continue
            out.add(Turn(role, text, images))
        }
        return out
    }

    private fun contentsOf(turn: Turn, allowImages: Boolean): Contents {
        val parts = mutableListOf<Content>()
        if (turn.text.isNotBlank()) parts.add(Content.Text(turn.text))
        if (allowImages) {
            turn.images.forEach { path ->
                if (File(path).exists()) parts.add(Content.ImageFile(path))
            }
        }
        if (parts.isEmpty()) return Contents.of("")
        return Contents.of(parts)
    }

    private fun toMessage(turn: Turn): Message {
        val contents = contentsOf(turn, allowImages = true)
        return when (turn.role) {
            "assistant", "model" -> Message.model(contents, emptyList(), emptyMap())
            "system" -> Message.system(contents)
            "tool" -> Message.tool(contents)
            else -> Message.user(contents)
        }
    }

    private fun dropConversation(target: Conversation?) {
        if (target == null) return
        runCatching { target.cancelProcess() }
        runCatching { target.close() }
        if (target === conversation) {
            conversation = null
        }
    }

    private fun releaseInternal() {
        runCatching { job?.cancel() }
        job = null
        runCatching { conversation?.close() }
        conversation = null
        seenTurns.clear()
        seenSystem = ""
        runCatching { engine?.close() }
        engine = null
    }

    private fun emitToken(token: String) {
        emit("LiteRtToken", Arguments.createMap().apply { putString("payload", token) })
    }

    private fun emitDone(text: String) {
        emit("LiteRtDone", Arguments.createMap().apply { putString("payload", text) })
    }

    private fun emitTiming(
        createMs: Long,
        firstTokenMs: Long,
        totalMs: Long,
        chars: Int,
        reused: Boolean,
    ) {
        emit(
            "LiteRtTiming",
            Arguments.createMap().apply {
                putDouble("createMs", createMs.toDouble())
                putDouble("firstTokenMs", firstTokenMs.toDouble())
                putDouble("totalMs", totalMs.toDouble())
                putInt("chars", chars)
                putBoolean("reused", reused)
            },
        )
    }

    private fun emitError(message: String) {
        emit("LiteRtError", Arguments.createMap().apply { putString("payload", message) })
    }

    private fun emit(event: String, payload: WritableMap) {
        reactContext
            .getJSModule(DeviceEventManagerModule.RCTDeviceEventEmitter::class.java)
            .emit(event, payload)
    }

    // Required by NativeEventEmitter on the JS side.
    @ReactMethod
    fun addListener(eventName: String) = Unit

    @ReactMethod
    fun removeListeners(count: Int) = Unit
}