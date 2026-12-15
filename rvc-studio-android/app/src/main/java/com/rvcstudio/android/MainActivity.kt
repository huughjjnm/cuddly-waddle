package com.rvcstudio.android

import android.content.Context
import android.net.Uri
import android.os.Bundle
import android.provider.OpenableColumns
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.*
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.unit.dp
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.delay
import kotlinx.coroutines.withContext
import org.json.JSONObject
import java.io.File
import java.net.HttpURLConnection
import java.net.URL

private enum class Page(val label: String, val icon: ImageVector) {
    HOME("首页", Icons.Default.Home), COVER("AI 翻唱", Icons.Default.Mic),
    MODELS("声音模型库", Icons.Default.Folder), SEPARATE("音频分离", Icons.Default.GraphicEq),
    TRAIN("模型训练", Icons.Default.Memory), BATCH("批量转换", Icons.Default.QueueMusic),
    TOOLS("音频工具", Icons.Default.Tune), LIBRARY("作品库", Icons.Default.LibraryMusic),
    DOWNLOADS("下载中心", Icons.Default.CloudDownload), ENGINE("后台引擎", Icons.Default.SettingsInputComponent),
    DIAGNOSTICS("日志与诊断", Icons.Default.MonitorHeart), SETTINGS("设置", Icons.Default.Settings)
}

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContent { RvcStudioApp(this) }
    }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
private fun RvcStudioApp(context: Context) {
    val scope = rememberCoroutineScope()
    var page by remember { mutableStateOf(Page.HOME) }
    var drawer by remember { mutableStateOf(false) }
    var engineUrl by remember { mutableStateOf("http://127.0.0.1:7860") }
    var engineStatus by remember { mutableStateOf("尚未连接") }
    var engineDetails by remember { mutableStateOf("请先启动本地 RVC 服务") }
    var songName by remember { mutableStateOf("尚未选择歌曲") }
    var songPath by remember { mutableStateOf("") }
    var modelFiles by remember { mutableStateOf(listOf<File>()) }
    var outputFiles by remember { mutableStateOf(listOf<File>()) }
    var selectedModel by remember { mutableStateOf("") }
    var pitch by remember { mutableFloatStateOf(0f) }
    var message by remember { mutableStateOf("就绪") }
    var busy by remember { mutableStateOf(false) }
    var queue by remember { mutableStateOf(listOf<String>()) }
    var trainingDatasetName by remember { mutableStateOf("voice_dataset") }
    var trainingModelName by remember { mutableStateOf("my_voice") }
    var trainingFiles by remember { mutableIntStateOf(0) }
    var trainingEpochs by remember { mutableIntStateOf(20) }
    var audioFormat by remember { mutableStateOf("wav") }
    var remoteOutputs by remember { mutableStateOf(listOf<Pair<String, String>>()) }
    var f0Method by remember { mutableStateOf("rmvpe") }
    var indexRate by remember { mutableFloatStateOf(0.75f) }
    var resampleRate by remember { mutableStateOf("0") }
    var rmsMix by remember { mutableFloatStateOf(1f) }
    var protect by remember { mutableFloatStateOf(0.33f) }
    var separateModel by remember { mutableStateOf("htdemucs") }
    var audioStart by remember { mutableStateOf("0") }
    var audioDuration by remember { mutableStateOf("") }
    var audioGain by remember { mutableStateOf("0") }
    var catalogQuery by remember { mutableStateOf("RVC") }
    var catalogResults by remember { mutableStateOf(listOf<Triple<String, Long, Long>>()) }
    var catalogQuery by remember { mutableStateOf("RVC") }
    var catalogResults by remember { mutableStateOf(listOf<Triple<String, Long, Long>>()) }
    var modelRepo by remember { mutableStateOf("") }
    var modelWeightFilename by remember { mutableStateOf("model.pth") }
    var modelIndexFilename by remember { mutableStateOf("") } }

    fun refreshFiles() {
        modelFiles = File(context.filesDir, "models").apply { mkdirs() }
            .walkTopDown().filter { it.isFile && (it.extension == "pth" || it.extension == "index") }.toList()
        outputFiles = File(context.filesDir, "outputs").apply { mkdirs() }
            .listFiles()?.filter { it.isFile }?.toList() ?: emptyList()
        if (selectedModel.isBlank()) selectedModel = modelFiles.firstOrNull { it.extension == "pth" }?.name ?: ""
    }
    suspend fun pingEngine() {
        engineStatus = "正在检测…"
        try {
            val result = withContext(Dispatchers.IO) {
                val conn = URL(engineUrl.trimEnd('/') + "/health").openConnection() as HttpURLConnection
                conn.connectTimeout = 2500; conn.readTimeout = 2500
                try { conn.inputStream.bufferedReader().use { it.readText() } } finally { conn.disconnect() }
            }
            val health = JSONObject(result)
            engineStatus = if (health.optString("engine") == "configured") "后台已连接 · 推理引擎已配置" else "后台已连接 · 推理引擎未配置"
            engineDetails = result.take(300)
        } catch (e: Exception) { engineStatus = "未连接"; engineDetails = e.message ?: "无法连接到本地服务" }
    }
    fun copyPicked(uri: Uri, folder: String): File? = try {
        val name = context.contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)
            ?.use { c -> if (c.moveToFirst()) c.getString(0) else null } ?: "audio_${System.currentTimeMillis()}"
        val dir = File(context.filesDir, folder).apply { mkdirs() }
        val safe = name.substringAfterLast('/').replace(Regex("[^A-Za-z0-9._-]"), "_")
        val out = File(dir, safe)
        context.contentResolver.openInputStream(uri)?.use { input -> out.outputStream().use { input.copyTo(it) } }
        out
    } catch (_: Exception) { null }

    val songPicker = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        if (uri != null) {
            val f = copyPicked(uri, "input")
            if (f != null) {
                songName = f.name; songPath = f.absolutePath; message = "已导入 ${f.name}，正在同步到后台…"
                scope.launch {
                    try { uploadFile(engineUrl, "input", f); message = "歌曲已同步到本地后台：${f.name}" }
                    catch (e: Exception) { message = "APK 已保存歌曲，但后台同步失败：${e.message}" }
                }
            } else message = "导入失败"
        }
    }
    val modelPicker = rememberLauncherForActivityResult(ActivityResultContracts.OpenMultipleDocuments()) { uris ->
        var pthCount = 0
        var indexCount = 0
        val imported = mutableListOf<File>()
        uris.forEach { uri ->
            val pickedName = context.contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)
                ?.use { c -> if (c.moveToFirst()) c.getString(0) else null } ?: ""
            val ext = pickedName.substringAfterLast('.', "").lowercase()
            if (ext == "pth" || ext == "index") {
                val copied = copyPicked(uri, "models")
                if (copied != null) {
                    imported.add(copied)
                    if (ext == "pth") pthCount++ else indexCount++
                }
            }
        }
        refreshFiles()
        message = "已导入 ${pthCount} 个权重文件、${indexCount} 个索引文件；正在同步到后台…"
        scope.launch {
            try {
                imported.forEach { uploadFile(engineUrl, "models", it) }
                message = "模型文件已同步：${pthCount} 个权重、${indexCount} 个索引；同名文件作为一个音色模型"
            } catch (e: Exception) { message = "本地导入完成，但后台同步失败：${e.message}" }
        }
    }
    val audioMultiPicker = rememberLauncherForActivityResult(ActivityResultContracts.OpenMultipleDocuments()) { uris ->
        val imported = uris.mapNotNull { copyPicked(it, "input") }
        queue = queue + imported.map { it.absolutePath }
        message = "已加入 ${imported.size} 个文件，正在同步后台…"
        scope.launch {
            try { imported.forEach { uploadFile(engineUrl, "input", it) }; message = "批量输入文件已同步到后台" }
            catch (e: Exception) { message = "文件已保存在 APK，但后台同步失败：${e.message}" }
        }
    }
    val trainingPicker = rememberLauncherForActivityResult(ActivityResultContracts.OpenMultipleDocuments()) { uris ->
        val imported = uris.mapNotNull { copyPicked(it, "datasets") }
        trainingFiles += imported.size
        scope.launch {
            try {
                imported.forEach { uploadDatasetFile(engineUrl, trainingDatasetName, it) }
                message = "已上传 ${imported.size} 个训练音频到数据集 ${trainingDatasetName}"
            } catch (e: Exception) { message = "训练音频已在本地导入，但后台同步失败：${e.message}" }
        }
    }

    LaunchedEffect(Unit) { refreshFiles(); pingEngine() }
    val drawerState = rememberDrawerState(DrawerValue.Closed)
    LaunchedEffect(drawer) { if (drawer) drawerState.open() else drawerState.close() }

    MaterialTheme(colorScheme = darkColorScheme(
        primary = androidx.compose.ui.graphics.Color(0xFF9AB7FF),
        secondary = androidx.compose.ui.graphics.Color(0xFF80CBC4),
        background = androidx.compose.ui.graphics.Color(0xFF10131A),
        surface = androidx.compose.ui.graphics.Color(0xFF191F2A)
    )) {
        ModalNavigationDrawer(
            drawerState = drawerState,
            drawerContent = {
                ModalDrawerSheet {
                    Text("RVC STUDIO", style = MaterialTheme.typography.headlineSmall, modifier = Modifier.padding(20.dp))
                    Page.entries.forEach { p ->
                        NavigationDrawerItem(
                            label = { Text(p.label) }, selected = page == p,
                            icon = { Icon(p.icon, null) },
                            onClick = { page = p; drawer = false },
                            modifier = Modifier.padding(horizontal = 10.dp)
                        )
                    }
                }
            }
        ) {
            Scaffold(topBar = {
                CenterAlignedTopAppBar(
                    title = { Text(page.label) },
                    navigationIcon = { IconButton(onClick = { drawer = true }) { Icon(Icons.Default.Menu, "菜单") } },
                    actions = { IconButton(onClick = { scope.launch { pingEngine() } }) { Icon(Icons.Default.Refresh, "检测引擎") } }
                )
            }) { padding ->
                Column(Modifier.fillMaxSize().padding(padding).padding(horizontal = 16.dp).verticalScroll(rememberScrollState())) {
                    when (page) {
                        Page.HOME -> {
                            Text("本地 AI 歌声转换工作台", style = MaterialTheme.typography.titleLarge)
                            Spacer(Modifier.height(12.dp))
                            Row(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                                StatCard("模型文件", modelFiles.size.toString(), Modifier.weight(1f))
                                StatCard("作品", outputFiles.size.toString(), Modifier.weight(1f))
                                StatCard("引擎", engineStatus, Modifier.weight(1f))
                            }
                            Spacer(Modifier.height(14.dp))
                            InfoCard("后台引擎", engineStatus, engineDetails)
                            InfoCard("最近状态", message, "通过左上角菜单进入全部功能页面。")
                            Button(onClick = { page = Page.COVER }, modifier = Modifier.fillMaxWidth()) { Icon(Icons.Default.Mic, null); Text(" 开始 AI 翻唱") }
                            Button(onClick = { page = Page.MODELS }, modifier = Modifier.fillMaxWidth()) { Icon(Icons.Default.Folder, null); Text(" 管理声音模型") }
                        }
                        Page.COVER -> {
                            SectionTitle("歌曲输入")
                            InfoCard("当前歌曲", songName, if (songPath.isBlank()) "支持 MP3、WAV 等音频文件" else songPath)
                            Button(onClick = { songPicker.launch(arrayOf("audio/*")) }, modifier = Modifier.fillMaxWidth()) { Icon(Icons.Default.AudioFile, null); Text(" 选择歌曲文件") }
                            SectionTitle("声音模型")
                            var expanded by remember { mutableStateOf(false) }
                            OutlinedButton(onClick = { expanded = true }, modifier = Modifier.fillMaxWidth()) {
                                Text(if (selectedModel.isBlank()) "选择 .pth 模型" else selectedModel)
                                DropdownMenu(expanded, { expanded = false }) {
                                    modelFiles.filter { it.extension == "pth" }.forEach { f ->
                                        DropdownMenuItem(text = { Text(f.name) }, onClick = { selectedModel = f.name; expanded = false })
                                    }
                                }
                            }
                            SectionTitle("音调调整：${pitch.toInt()} 半音")
                            Slider(value = pitch, onValueChange = { pitch = it }, valueRange = -12f..12f)
                            SectionTitle("F0 音高提取")
                            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                                FilterChip(selected = f0Method == "rmvpe", onClick = { f0Method = "rmvpe" }, label = { Text("RMVPE") })
                                FilterChip(selected = f0Method == "pm", onClick = { f0Method = "pm" }, label = { Text("PM") })
                            }
                            SectionTitle("索引混合")
                            Slider(value = indexRate, onValueChange = { indexRate = it }, valueRange = 0f..1f)
                            SectionTitle("音量包络混合")
                            Slider(value = rmsMix, onValueChange = { rmsMix = it }, valueRange = 0f..1f)
                            SectionTitle("辅音保护")
                            Slider(value = protect, onValueChange = { protect = it }, valueRange = 0f..0.5f)
                            OutlinedTextField(value = resampleRate, onValueChange = { resampleRate = it.filter(Char::isDigit).take(5) }, label = { Text("重采样率 Hz（0 = 模型默认）") }, modifier = Modifier.fillMaxWidth())
                            InfoCard("转换说明", "RVC 离线推理", "支持音调、F0、索引混合、音量包络、辅音保护和输出采样率。")
                            Button(onClick = {
                                scope.launch {
                                    if (songPath.isBlank() || selectedModel.isBlank()) { message = "请先选择歌曲和 .pth 模型"; return@launch }
                                    busy = true; message = "正在请求 RVC 后台…"
                                    try {
                                        val body = JSONObject().put("input", songName).put("model", selectedModel).put("pitch", pitch.toInt())
                                            .put("f0_method", f0Method).put("index_rate", indexRate.toDouble())
                                            .put("resample_sr", resampleRate.toIntOrNull() ?: 0)
                                            .put("rms_mix_rate", rmsMix.toDouble()).put("protect", protect.toDouble())
                                        message = submitTask(engineUrl, "/convert", body.toString())
                                    } catch (e: Exception) { message = "转换未启动：${e.message}" }
                                    busy = false
                                }
                            }, enabled = !busy, modifier = Modifier.fillMaxWidth()) {
                                if (busy) CircularProgressIndicator(Modifier.size(18.dp)) else Icon(Icons.Default.PlayArrow, null)
                                Text(" 开始转换")
                            }
                            Text(message, color = MaterialTheme.colorScheme.secondary, modifier = Modifier.padding(8.dp))
                        }
                        Page.MODELS -> {
                            SectionTitle("本地模型库")
                            Text(".pth 权重与同名 .index 索引会自动配对，作为一个音色模型显示；.index 是可选文件。", color = MaterialTheme.colorScheme.onSurfaceVariant)
                            Button(onClick = { modelPicker.launch(arrayOf("*/*")) }, modifier = Modifier.fillMaxWidth()) { Icon(Icons.Default.Add, null); Text(" 一次选择模型文件（.pth + .index）") }
                            val groupedModels = modelFiles.filter { it.extension.equals("pth", true) }
                                .map { weight ->
                                    val stem = weight.nameWithoutExtension
                                    val index = modelFiles.firstOrNull {
                                        it.extension.equals("index", true) &&
                                        it.nameWithoutExtension.equals(stem, true)
                                    }
                                    Triple(weight, index, stem)
                                }
                            if (groupedModels.isEmpty()) {
                                Text("尚无音色模型。请同时选择同一模型的 .pth 和 .index 文件；没有索引文件的模型也可以导入。")
                            }
                            groupedModels.forEach { (weight, index, stem) ->
                                val detail = "权重 ${weight.length() / 1024} KB · " +
                                    (if (index != null) "索引已关联 · ${index.length() / 1024} KB" else "未提供索引（可选）")
                                ListRow(stem, detail) {
                                    scope.launch {
                                        try {
                                            deleteRemoteModel(engineUrl, stem)
                                            weight.delete()
                                            index?.delete()
                                            refreshFiles()
                                            if (selectedModel == weight.name) selectedModel = ""
                                            message = "已从 APK 和 Termux 后台删除音色模型：${stem}"
                                        } catch (e: Exception) {
                                            message = "后台删除失败，本地模型未删除：${e.message}"
                                        }
                                    }
                                }
                            }
                            val orphanIndexes = modelFiles.filter { it.extension.equals("index", true) &&
                                modelFiles.none { f -> f.extension.equals("pth", true) && f.nameWithoutExtension.equals(it.nameWithoutExtension, true) } }
                            orphanIndexes.forEach { f ->
                                ListRow("未匹配索引：${f.name}", "请导入对应的 .pth 权重文件") {
                                    f.delete(); refreshFiles(); message = "已删除未匹配索引"
                                }
                            }
                        }
                        Page.SEPARATE -> {
                            SectionTitle("人声 / 伴奏分离")
                            InfoCard("输入文件", songName, "先在 AI 翻唱页导入歌曲，或重新选择文件。")
                            OutlinedTextField(value = separateModel, onValueChange = { separateModel = it }, label = { Text("Demucs 模型名称") }, modifier = Modifier.fillMaxWidth())
                            Button(onClick = { songPicker.launch(arrayOf("audio/*")) }, modifier = Modifier.fillMaxWidth()) { Text("选择音频") }
                            Button(onClick = {
                                scope.launch {
                                    if (songPath.isBlank()) { message = "请先选择音频"; return@launch }
                                    try { message = submitTask(engineUrl, "/separate", JSONObject().put("input", songName).put("model", separateModel).toString()) }
                                    catch (e: Exception) { message = "分离服务不可用：${e.message}" }
                                }
                            }, modifier = Modifier.fillMaxWidth()) { Text("开始分离") }
                            InfoCard("分离输出", "人声 + 伴奏", "Demucs two-stems 模式会输出 vocals 与 no_vocals 两条音轨。")
                            Text(message, color = MaterialTheme.colorScheme.secondary)
                        }
                        Page.TRAIN -> {
                            SectionTitle("训练自己的声音模型")
                            OutlinedTextField(value = trainingDatasetName, onValueChange = { trainingDatasetName = it }, label = { Text("数据集名称") }, modifier = Modifier.fillMaxWidth())
                            OutlinedTextField(value = trainingModelName, onValueChange = { trainingModelName = it }, label = { Text("输出模型名称") }, modifier = Modifier.fillMaxWidth())
                            InfoCard("训练数据", "${trainingFiles} 个音频文件", "音频将上传到 Termux 的 RVCStudio/datasets/${trainingDatasetName}。")
                            Button(onClick = { trainingPicker.launch(arrayOf("audio/*")) }, modifier = Modifier.fillMaxWidth()) { Text("导入训练音频") }
                            SectionTitle("训练轮数：${trainingEpochs}")
                            Slider(value = trainingEpochs.toFloat(), onValueChange = { trainingEpochs = it.toInt() }, valueRange = 10f..200f, steps = 18)
                            Text("默认 20 轮；设备使用 CPU 训练时耗时可能较长。", color = MaterialTheme.colorScheme.onSurfaceVariant)
                            Button(onClick = {
                                scope.launch {
                                    if (trainingFiles == 0) { message = "请先导入训练音频"; return@launch }
                                    try {
                                        val body = JSONObject().put("dataset", trainingDatasetName).put("name", trainingModelName).put("epochs", trainingEpochs)
                                        message = submitTask(engineUrl, "/train", body.toString())
                                        val trained = downloadModelFile(engineUrl, trainingModelName + ".pth", context)
                                        try { downloadModelFile(engineUrl, trainingModelName + ".index", context) } catch (_: Exception) { }
                                        refreshFiles()
                                        selectedModel = trained.name
                                        message = "训练完成，模型已导入本机模型库：${trained.name}"
                                    } catch (e: Exception) { message = "训练任务未完成：${e.message}" }
                                }
                            }, modifier = Modifier.fillMaxWidth()) { Text("提交 RVC 训练任务") }
                            Text(message, color = MaterialTheme.colorScheme.secondary)
                        }
                        Page.BATCH -> {
                            SectionTitle("批量转换队列")
                            Button(onClick = { audioMultiPicker.launch(arrayOf("audio/*")) }, modifier = Modifier.fillMaxWidth()) { Text("添加多首歌曲") }
                            Text("队列：${queue.size} 个文件")
                            queue.forEachIndexed { i, item -> ListRow("${i + 1}. ${File(item).name}", item) { queue = queue.filterIndexed { ix, _ -> ix != i } } }
                            Button(onClick = {
                                scope.launch {
                                    if (queue.isEmpty() || selectedModel.isBlank()) { message = "请先添加歌曲并选择声音模型"; return@launch }
                                    try {
                                        val items = org.json.JSONArray()
                                        queue.forEach { items.put(JSONObject().put("input", File(it).name)) }
                                        val body = JSONObject().put("model", selectedModel).put("pitch", pitch.toInt()).put("items", items)
                                        val accepted = JSONObject(postJson(engineUrl.trimEnd('/') + "/batch", body.toString()))
                                        val taskArray = accepted.optJSONArray("tasks") ?: org.json.JSONArray()
                                        var done = 0
                                        for (i in 0 until taskArray.length()) {
                                            val id = taskArray.getJSONObject(i).optString("id")
                                            if (id.isNotBlank()) { awaitTask(engineUrl, id); done++ }
                                            message = "批量进度：${done}/${taskArray.length()}"
                                        }
                                        message = "批量转换完成：${done} 个任务"
                                        queue = emptyList(); refreshFiles()
                                    } catch (e: Exception) { message = "批量任务失败：${e.message}" }
                                }
                            }, modifier = Modifier.fillMaxWidth()) { Text("提交批量转换") }
                            Text(message, color = MaterialTheme.colorScheme.secondary)
                        }
                        Page.TOOLS -> {
                            SectionTitle("音频工具")
                            InfoCard("当前输入", songName, "先在 AI 翻唱页选择并同步一首歌曲。")
                            OutlinedTextField(value = audioFormat, onValueChange = { audioFormat = it.lowercase().take(5) }, label = { Text("输出格式：wav / mp3 / flac / ogg / m4a") }, modifier = Modifier.fillMaxWidth())
                            OutlinedTextField(value = audioStart, onValueChange = { audioStart = it }, label = { Text("裁剪起点（秒）") }, modifier = Modifier.fillMaxWidth())
                            OutlinedTextField(value = audioDuration, onValueChange = { audioDuration = it }, label = { Text("时长（秒，留空为完整音频）") }, modifier = Modifier.fillMaxWidth())
                            OutlinedTextField(value = audioGain, onValueChange = { audioGain = it }, label = { Text("音量增益（dB）") }, modifier = Modifier.fillMaxWidth())
                            Button(onClick = {
                                scope.launch {
                                    if (songName.isBlank()) { message = "请先选择歌曲"; return@launch }
                                    try {
                                        val body = JSONObject().put("input", songName).put("format", audioFormat.ifBlank { "wav" })
                                        audioStart.toDoubleOrNull()?.let { body.put("start", it) }
                                        audioDuration.toDoubleOrNull()?.let { body.put("duration", it) }
                                        audioGain.toDoubleOrNull()?.let { body.put("gain", it) }
                                        message = submitTask(engineUrl, "/tools", body.toString())
                                    } catch (e: Exception) { message = "音频处理失败：${e.message}" }
                                }
                            }, modifier = Modifier.fillMaxWidth()) { Text("转换音频格式") }
                            Text(message, color = MaterialTheme.colorScheme.secondary)
                        }
                        Page.LIBRARY -> {
                            SectionTitle("本地作品")
                            Button(onClick = {
                                scope.launch {
                                    try {
                                        val array = JSONObject(getJson(engineUrl.trimEnd('/') + "/outputs")).optJSONArray("outputs") ?: org.json.JSONArray()
                                        remoteOutputs = (0 until array.length()).map { i ->
                                            val item = array.getJSONObject(i)
                                            item.optString("name") to item.optString("path")
                                        }
                                        message = "已刷新后台作品：${remoteOutputs.size} 个"
                                    } catch (e: Exception) { message = "读取后台作品失败：${e.message}" }
                                }
                            }, modifier = Modifier.fillMaxWidth()) { Text("刷新后台作品列表") }
                            if (remoteOutputs.isEmpty() && outputFiles.isEmpty()) Text("暂无作品。完成转换后可在此下载结果。")
                            remoteOutputs.forEach { (name, relative) ->
                                ListRow(name, "后台作品 · 点击下载到本机") {
                                    scope.launch {
                                        try {
                                            val file = downloadOutput(engineUrl, relative, context)
                                            message = "已下载：${file.absolutePath}"
                                            refreshFiles()
                                        } catch (e: Exception) { message = "下载失败：${e.message}" }
                                    }
                                }
                            }
                            outputFiles.forEach { f -> ListRow(f.name, "${f.length() / 1024} KB · APK 本地副本") { message = f.absolutePath } }
                            Text(message, color = MaterialTheme.colorScheme.secondary)
                        }
                        Page.DOWNLOADS -> {
                            SectionTitle("Hugging Face 模型下载")
                            OutlinedTextField(value = catalogQuery, onValueChange = { catalogQuery = it }, label = { Text("搜索模型") }, modifier = Modifier.fillMaxWidth())
                            Button(onClick = {
                                scope.launch {
                                    try {
                                        val encoded = java.net.URLEncoder.encode(catalogQuery, "UTF-8").replace("+", "%20")
                                        val array = JSONObject(getJson(engineUrl.trimEnd('/') + "/catalog?q=" + encoded)).optJSONArray("models") ?: org.json.JSONArray()
                                        catalogResults = (0 until array.length()).map { i ->
                                            val item = array.getJSONObject(i)
                                            Triple(item.optString("id"), item.optLong("downloads"), item.optLong("likes"))
                                        }
                                        message = "找到 " + catalogResults.size + " 个模型仓库"
                                    } catch (e: Exception) { message = "模型搜索失败：" + e.message }
                                }
                            }, modifier = Modifier.fillMaxWidth()) { Text("搜索模型仓库") }
                            catalogResults.forEach { (id, downloads, likes) ->
                                ListRow(id, "下载 " + downloads + " · 喜欢 " + likes, Icons.Default.Download) { modelRepo = id }
                            }
                            OutlinedTextField(value = modelRepo, onValueChange = { modelRepo = it }, label = { Text("仓库 ID（作者/仓库）") }, modifier = Modifier.fillMaxWidth())
                            OutlinedTextField(value = modelWeightFilename, onValueChange = { modelWeightFilename = it }, label = { Text(".pth 文件名") }, modifier = Modifier.fillMaxWidth())
                            OutlinedTextField(value = modelIndexFilename, onValueChange = { modelIndexFilename = it }, label = { Text(".index 文件名（可选）") }, modifier = Modifier.fillMaxWidth())
                            Button(onClick = {
                                scope.launch {
                                    try {
                                        val files = org.json.JSONArray().put(modelWeightFilename.trim())
                                        if (modelIndexFilename.isNotBlank()) files.put(modelIndexFilename.trim())
                                        val body = JSONObject().put("repo_id", modelRepo.trim()).put("files", files)
                                        postJson(engineUrl.trimEnd('/') + "/download-model", body.toString())
                                        downloadModelFile(engineUrl, modelWeightFilename.trim(), context)
                                        if (modelIndexFilename.isNotBlank()) downloadModelFile(engineUrl, modelIndexFilename.trim(), context)
                                        refreshFiles()
                                        selectedModel = modelWeightFilename.trim()
                                        message = "模型下载并导入完成"
                                    } catch (e: Exception) { message = "模型下载失败：" + e.message }
                                }
                            }, modifier = Modifier.fillMaxWidth()) { Text("下载并导入模型") }
                            Text("请确认模型许可及音色本人授权。", color = MaterialTheme.colorScheme.onSurfaceVariant)
                            Text(message, color = MaterialTheme.colorScheme.secondary)
                        }
                        Page.ENGINE -> {
                            SectionTitle("本地后台服务")
                            OutlinedTextField(value = engineUrl, onValueChange = { engineUrl = it }, label = { Text("服务地址") }, modifier = Modifier.fillMaxWidth())
                            InfoCard("连接状态", engineStatus, engineDetails)
                            Button(onClick = { scope.launch { pingEngine() } }, modifier = Modifier.fillMaxWidth()) { Icon(Icons.Default.Refresh, null); Text(" 检测连接") }
                            InfoCard("默认地址", "http://127.0.0.1:7860", "后台需提供 /health、/models、/convert、/separate 等接口。")
                        }
                        Page.DIAGNOSTICS -> {
                            SectionTitle("运行诊断")
                            InfoCard("设备", android.os.Build.MODEL, "Android ${android.os.Build.VERSION.RELEASE} · ${android.os.Build.SUPPORTED_ABIS.joinToString()}")
                            InfoCard("引擎", engineStatus, engineDetails)
                            InfoCard("存储", "${context.filesDir.usableSpace / (1024 * 1024)} MB 可用", context.filesDir.absolutePath)
                            InfoCard("当前状态", message, "可提供后台日志和错误信息进行诊断。")
                        }
                        Page.SETTINGS -> {
                            SectionTitle("应用设置")
                            InfoCard("运行方式", "APK 前台 + 本地后台服务", "Termux 只负责后台运行，不作为日常操作界面。")
                            InfoCard("离线模式", "模型下载后可离线使用", "首次下载模型及后台依赖仍需要网络。")
                            InfoCard("隐私", "文件默认保存在应用私有目录", context.filesDir.absolutePath)
                            Button(onClick = { refreshFiles(); message = "本地文件索引已刷新" }, modifier = Modifier.fillMaxWidth()) { Text("刷新本地数据") }
                        }
                    }
                    Spacer(Modifier.height(24.dp))
                }
            }
        }
    }
}

@Composable private fun SectionTitle(text: String) {
    Text(text, style = MaterialTheme.typography.titleMedium, modifier = Modifier.padding(top = 14.dp, bottom = 8.dp))
}
@Composable private fun StatCard(title: String, value: String, modifier: Modifier = Modifier) {
    Card(modifier) { Column(Modifier.padding(12.dp)) { Text(title, style = MaterialTheme.typography.labelMedium); Text(value, style = MaterialTheme.typography.titleMedium) } }
}
@Composable private fun InfoCard(title: String, value: String, detail: String) {
    Card(Modifier.fillMaxWidth().padding(vertical = 5.dp)) {
        Column(Modifier.padding(14.dp)) {
            Text(title, style = MaterialTheme.typography.labelLarge, color = MaterialTheme.colorScheme.secondary)
            Text(value, style = MaterialTheme.typography.titleMedium)
            if (detail.isNotBlank()) Text(detail, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
        }
    }
}
@Composable private fun ListRow(title: String, detail: String, actionIcon: ImageVector = Icons.Default.Delete, onDelete: () -> Unit) {
    Row(Modifier.fillMaxWidth().padding(vertical = 6.dp), verticalAlignment = Alignment.CenterVertically) {
        Column(Modifier.weight(1f)) { Text(title); Text(detail, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant) }
        IconButton(onClick = onDelete) { Icon(actionIcon, "操作") }
    }
    HorizontalDivider()
}
private suspend fun uploadFile(address: String, kind: String, file: File) = withContext(Dispatchers.IO) {
    val encoded = java.net.URLEncoder.encode(file.name, "UTF-8").replace("+", "%20")
    val conn = URL(address.trimEnd('/') + "/files/" + kind + "/" + encoded).openConnection() as HttpURLConnection
    conn.requestMethod = "PUT"; conn.connectTimeout = 15000; conn.readTimeout = 120000
    conn.doOutput = true; conn.setRequestProperty("Content-Type", "application/octet-stream")
    conn.setFixedLengthStreamingMode(file.length())
    try {
        file.inputStream().use { input -> conn.outputStream.use { output -> input.copyTo(output) } }
        val code = conn.responseCode
        val stream = if (code in 200..299) conn.inputStream else conn.errorStream
        val response = stream?.bufferedReader()?.use { it.readText() } ?: ""
        if (code !in 200..299) throw IllegalStateException("上传失败 HTTP $code：$response")
    } finally { conn.disconnect() }
}
private suspend fun downloadModelFile(address: String, filename: String, context: Context): File = withContext(Dispatchers.IO) {
    val encoded = java.net.URLEncoder.encode(filename, "UTF-8").replace("+", "%20")
    val conn = URL(address.trimEnd('/') + "/model-files/" + encoded).openConnection() as HttpURLConnection
    conn.connectTimeout = 10000; conn.readTimeout = 120000
    try {
        val code = conn.responseCode
        if (code !in 200..299) throw IllegalStateException("模型下载失败 HTTP $code")
        val dir = File(context.filesDir, "models").apply { mkdirs() }
        val target = File(dir, filename)
        conn.inputStream.use { input -> target.outputStream().use { output -> input.copyTo(output) } }
        target
    } finally { conn.disconnect() }
}
private suspend fun deleteRemoteModel(address: String, stem: String) = withContext(Dispatchers.IO) {
    val encoded = java.net.URLEncoder.encode(stem, "UTF-8").replace("+", "%20")
    val conn = URL(address.trimEnd('/') + "/models/" + encoded).openConnection() as HttpURLConnection
    conn.requestMethod = "DELETE"; conn.connectTimeout = 5000; conn.readTimeout = 10000
    try {
        val code = conn.responseCode
        val stream = if (code in 200..299) conn.inputStream else conn.errorStream
        val response = stream?.bufferedReader()?.use { it.readText() } ?: ""
        if (code !in 200..299) throw IllegalStateException("删除失败 HTTP $code：$response")
    } finally { conn.disconnect() }
}
private suspend fun downloadOutput(address: String, relative: String, context: Context): File = withContext(Dispatchers.IO) {
    val encoded = relative.split("/").joinToString("/") { java.net.URLEncoder.encode(it, "UTF-8").replace("+", "%20") }
    val conn = URL(address.trimEnd('/') + "/download/" + encoded).openConnection() as HttpURLConnection
    conn.connectTimeout = 10000; conn.readTimeout = 120000
    try {
        val code = conn.responseCode
        if (code !in 200..299) throw IllegalStateException("HTTP $code")
        val dir = File(context.filesDir, "outputs").apply { mkdirs() }
        val target = File(dir, File(relative).name)
        conn.inputStream.use { input -> target.outputStream().use { output -> input.copyTo(output) } }
        target
    } finally { conn.disconnect() }
}
private suspend fun uploadDatasetFile(address: String, dataset: String, file: File) = withContext(Dispatchers.IO) {
    val safeDataset = java.net.URLEncoder.encode(dataset, "UTF-8").replace("+", "%20")
    val safeName = java.net.URLEncoder.encode(file.name, "UTF-8").replace("+", "%20")
    val conn = URL(address.trimEnd('/') + "/files/datasets/" + safeDataset + "/" + safeName).openConnection() as HttpURLConnection
    conn.requestMethod = "PUT"; conn.connectTimeout = 15000; conn.readTimeout = 120000
    conn.doOutput = true; conn.setRequestProperty("Content-Type", "application/octet-stream")
    conn.setFixedLengthStreamingMode(file.length())
    try {
        file.inputStream().use { input -> conn.outputStream.use { output -> input.copyTo(output) } }
        val code = conn.responseCode
        val stream = if (code in 200..299) conn.inputStream else conn.errorStream
        val response = stream?.bufferedReader()?.use { it.readText() } ?: ""
        if (code !in 200..299) throw IllegalStateException("训练文件上传失败 HTTP $code：$response")
    } finally { conn.disconnect() }
}
private suspend fun getJson(address: String): String = withContext(Dispatchers.IO) {
    val conn = URL(address).openConnection() as HttpURLConnection
    conn.connectTimeout = 5000; conn.readTimeout = 10000
    try {
        val code = conn.responseCode
        val stream = if (code in 200..299) conn.inputStream else conn.errorStream
        val text = stream?.bufferedReader()?.use { it.readText() } ?: ""
        if (code !in 200..299) throw IllegalStateException("HTTP $code：$text")
        text
    } finally { conn.disconnect() }
}
private suspend fun awaitTask(address: String, id: String): JSONObject {
    repeat(7200) {
        val state = JSONObject(getJson(address.trimEnd('/') + "/tasks/" + id))
        when (state.optString("status")) {
            "completed" -> return state
            "failed" -> throw IllegalStateException(state.optString("error", "任务失败"))
            "cancelled" -> throw IllegalStateException("任务已取消")
        }
        delay(1000)
    }
    throw IllegalStateException("任务等待超时；任务编号：$id")
}
private suspend fun submitTask(address: String, endpoint: String, body: String): String {
    val accepted = JSONObject(postJson(address.trimEnd('/') + endpoint, body))
    val id = accepted.optString("id")
    if (id.isBlank()) throw IllegalStateException(accepted.optString("error", "后台没有返回任务编号"))
    val state = awaitTask(address, id)
    return state.optJSONObject("result")?.toString() ?: "任务完成"
}
private suspend fun postJson(address: String, body: String): String = withContext(Dispatchers.IO) {
    val conn = URL(address).openConnection() as HttpURLConnection
    conn.requestMethod = "POST"; conn.connectTimeout = 5000; conn.readTimeout = 30000; conn.doOutput = true
    conn.setRequestProperty("Content-Type", "application/json; charset=utf-8")
    try {
        conn.outputStream.use { it.write(body.toByteArray()) }
        val stream = if (conn.responseCode in 200..299) conn.inputStream else conn.errorStream
        stream.bufferedReader().use { it.readText() }
    } finally { conn.disconnect() }
}
