# Voice Translate - 系统音频实时翻译

捕获电脑扬声器输出，将英语翻译为中文显示。

## 功能特点

- **系统音频捕获**: 直接捕获电脑扬声器输出（无需麦克风）
- **语音识别**: OpenAI Whisper 离线识别
- **本地翻译**: Ollama 本地 LLM 翻译（支持任何 Ollama 模型）
- **图形界面**: PyQt5 界面

## 前置要求

### 1. 安装 Ollama

下载并安装 Ollama: https://ollama.com

拉取翻译模型（推荐）：
```bash
ollama pull llama3.2
```

其他可用模型：
```bash
ollama pull qwen2.5
ollama pull mistral
ollama pull deepseek-r1
```

### 2. 安装 Python 依赖

```bash
pip install -r requirements.txt
```

## 运行

```bash
python main.py
```

或使用 conda：
```bash
d:/app/anaconda3/python.exe main.py
```

## 使用说明

1. **启动 Ollama 服务**（如果未运行）：
   ```bash
   ollama serve
   ```

2. **运行程序**：`python main.py`

3. **配置模型**：在界面中输入 Ollama 模型名称，点击"检查连接"验证

4. **开始捕获**：点击"开始捕获"按钮

5. **播放音频**：在电脑上播放英语视频/音频，程序会自动识别并翻译

6. **查看结果**：翻译结果实时显示在界面上

## 技术架构

- **音频捕获**: Soundcard WASAPI 环回模式
- **语音识别**: OpenAI Whisper（离线）
- **翻译**: Ollama 本地 LLM API
- **界面**: PyQt5

## 注意事项

- 首次运行会自动下载 Whisper 模型
- 需要 Ollama 服务运行在 localhost:11434
- 确保音频输出设备正常

## Windows 音频捕获原理

使用 Soundcard 的 WASAPI 环回(Loopback)功能捕获系统音频输出，无需额外的虚拟音频线缆。
