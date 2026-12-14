# PocketPal + LiteRT（天玑 NPU 个人版）

让 PocketPal 能加载 `.litertlm` 模型，并在天玑芯片上优先跑 NPU。
目标是单机自用，不追求可合并进上游。

## 改动清单

| 文件 | 改动 |
| --- | --- |
| `android/app/build.gradle` | 加 `litertlm-android` + `litert-npu-runtime-mediatek`；加 `-Xskip-metadata-version-check` |
| `android/app/google-services.json` | 新增占位文件（上游 CI 同款，否则 Gradle 直接报缺失） |
| `android/app/src/main/AndroidManifest.xml` | `android:extractNativeLibs="true"` |
| `.../litert/LiteRtLmModule.kt` | 新增：LiteRT 原生桥 |
| `.../litert/LiteRtLmPackage.kt` | 新增：ReactPackage |
| `.../pocketpalai/MainApplication.kt` | 注册 Package |
| `src/api/liteRtContext.ts` | 新增：LlamaContext 适配层 |
| `src/api/liteRtStreamSplitter.ts` | 新增：思考通道拆分 |
| `src/api/__tests__/liteRtStreamSplitter.test.ts` | 新增：4 个单测 |
| `src/store/ModelStore.ts` | 按扩展名分流；LiteRT 多模态标志同步 |

界面零改动：没有新页面、新按钮、新设置项。

## 核心设计：状态对齐

PocketPal 是无状态的 —— 每轮把完整 `messages` 交给后端，用户可以随手编辑、删除、重新生成。
LiteRT 的 `Conversation` 却是有状态的。所以两边不复用同一个「假设」，而是显式对齐：

- 收到的历史如果是当前会话已知内容的**延伸** → 只发新的用户那一轮，KV cache 保住了；
- 否则（编辑、删除、重新生成、换系统提示）→ 丢掉旧 Conversation，用 `initialMessages` 把完整历史注进去，重开一个。

代价是一次额外的 prefill，换来的是和 llama.cpp 路径一致的行为。

## 各项功能的状态

| 功能 | 状态 | 说明 |
| --- | --- | --- |
| 聊天 / 流式 | ✅ | token 逐个吐出，可停止 |
| 重新生成 | ✅ | 检测到历史回退，自动重建会话 |
| 编辑 / 删除历史消息 | ✅ | 同上 |
| 系统提示词、角色设定 | ✅ | 作为 `systemInstruction` 传入，每轮生效 |
| 采样参数（温度 / top_k / top_p / seed） | ✅ | 映射到 `SamplerConfig` |
| 停止词 | ✅ | 客户端截断 + 通知原生停止 |
| 上下文窗口 | ✅ | 超出预算时裁掉最旧轮次，标记 `truncated` |
| 思考过程 | ✅ | `<|channel>thought` / `<channel|>` 拆成 `reasoning_content`，不进气泡 |
| 图片输入 | ⚠️ 尽力 | Gemma 4 等自带视觉权重的模型，NPU 出文本 + GPU 跑视觉 |
| 基准测试页 | ⚠️ 近似 | 走真实推理，prefill 用首 token 延迟近似 |
| 本地 API Server | ✅ | 和聊天共用同一个 engine |
| 工具调用 / Talents | ❌ | LiteRT 的工具协议需要 Java 侧 `ToolProvider` 回调，没做 |

只有 `.litertlm` 走这条路径，`.gguf` 仍然走原来的 llama.cpp（CPU），互不影响。

## 使用

1. 导入一个 `.litertlm` 模型。
2. 点开、等加载、正常聊天。
3. 后端顺序 `NPU → GPU → CPU`，实际用了哪档看日志：

```
adb logcat -s ReactNativeJS:* | grep LiteRt
```

看到 `backend=npu` 就是真的在跑 APU，`cpu` 说明降级了。

## 已知限制

- 工具调用不可用，依赖 tools 的 Pal 在 LiteRT 模型上会退化成纯聊天。
- 图片仅在模型自带视觉权重时有效，且走 GPU，速度和功耗不能按 NPU 估算。
- 基准测试的 `speedPp` 是首 token 延迟折算，不是 llama.cpp 那种纯 prefill 计时，只能横向比 LiteRT 模型。
- 每轮重建会话时会有一次全量 prefill，长对话首字延迟会比 gguf 路径高。

## 构建

GitHub Actions：`Actions → build-litert-apk → Run workflow`，约 40–90 分钟。

本地：`cd android && ./gradlew :app:assembleDebug -PreactNativeArchitectures=arm64-v8a`
需要 Android SDK 37、NDK 27.3.13750724、JDK 17、Node 22。

## 本地已做的验证

- `npx tsc --noEmit` 全量通过。
- Kotlin 两个文件用真实 AAR 编过（kotlinc 2.2 + `-Xskip-metadata-version-check`），0 error。
- 思考拆分器 4 个单测全过，含逐字符喂入的边界用例。
- 完整 APK 未编（构建机 2 核 3GB，缺 SDK 37 / NDK，会 OOM）。