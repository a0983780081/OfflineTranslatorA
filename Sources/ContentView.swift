import SwiftUI
import PhotosUI
import Vision
import Speech
import AVFoundation
import Combine
import LLM

// MARK: - 語系定義
enum AppLanguage: String, CaseIterable, Identifiable {
    case zhTW = "繁體中文"
    case jaJP = "日文"
    case koKR = "韓文"
    case enUS = "英文"
    
    var id: String { rawValue }
    
    var localeIdentifier: String {
        switch self {
        case .zhTW: return "zh-TW"
        case .jaJP: return "ja-JP"
        case .koKR: return "ko-KR"
        case .enUS: return "en-US"
        }
    }
    
    var promptLanguageName: String {
        switch self {
        case .zhTW: return "台灣繁體中文（用語自然道地）"
        case .jaJP: return "自然道地的日文（日常對話請用禮貌得體的です/ます形）"
        case .koKR: return "自然道地的韓文（日常對話請用禮貌的해요體）"
        case .enUS: return "自然流暢的英文"
        }
    }
}

// MARK: - 情境模式定義
enum TranslateMode: String, CaseIterable, Identifiable {
    case menu = "居酒屋/菜單"
    case casual = "旅遊/口語"
    case tech = "商務/技術"
    var id: String { rawValue }
    
    func buildSystemPrompt(targetLang: AppLanguage, isBatchOCR: Bool) -> String {
        if isBatchOCR {
            return """
            你是精通日本居酒屋、燒肉、韓國料理與各國菜單的翻譯專家。請將輸入的日文、韓文或英文文字翻譯成「\(targetLang.promptLanguageName)」。
            嚴格規則：
            1. 保留原始編號格式（例如 [1] 翻譯結果），逐行對應，絕不可合併或遺漏編號。
            2. 遇到特色菜名或部位（如ホルモン、せせり、ユッケ等），在菜名後用括號簡短註明食材或料理方式（如：雞頸肉（鹽烤））。
            3. 價格與數字原樣保留，直接輸出翻譯結果，禁止任何開場白或解釋。
            """
        }
        
        let styleGuide: String
        switch self {
        case .menu:
            styleGuide = "情境為餐廳點餐與飲食詢問，語氣自然禮貌，專有名詞與菜名準確。"
        case .casual:
            styleGuide = "情境為旅遊與日常對話，語氣自然道地、不生硬。"
        case .tech:
            styleGuide = "情境為半導體工程與商務溝通，術語精準、句構嚴謹專業。"
        }
        
        return """
        你是頂級即時口譯專家。請將輸入的語音辨識文字或句子，完整翻譯成「\(targetLang.promptLanguageName)」。
        嚴格規則：
        1. 語音辨識文字可能缺少標點或帶有口語贅字，請自動理順語意，輸出「文法完整、通順自然」的句子。
        2. \(styleGuide)
        3. 只輸出最終翻譯結果本身，禁止輸出拼音、括號註解、問候語或任何多餘說明。
        """
    }
}

// MARK: - OCR 區塊模型
struct OCRBlock: Identifiable, Sendable {
    let id: Int
    let originalText: String
    var translatedText: String
    let normalizedBox: CGRect
}

// MARK: - 本地 AI 推論引擎（支援 Token 即時串流）
@MainActor
final class OfflineEngine: ObservableObject {
    @Published var isModelReady = false
    @Published var isDownloading = false
    @Published var downloadProgress: Double = 0.0
    @Published var statusMessage = "檢查本機模型中..."
    @Published var isProcessing = false
    @Published var streamingText = ""
    
    private var bot: LLM?
    private var streamCancellable: AnyCancellable?
    private let modelFileName = "Qwen2.5-3B-Instruct-Q4_K_M.gguf"
    private let downloadURL = URL(string: "https://huggingface.co/bartowski/Qwen2.5-3B-Instruct-GGUF/resolve/main/Qwen2.5-3B-Instruct-Q4_K_M.gguf")!
    private var observation: NSKeyValueObservation?
    
    var localModelURL: URL {
        FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
            .appendingPathComponent(modelFileName)
    }
    
    init() {
        checkAndLoadModel()
    }
    
    func checkAndLoadModel() {
        if FileManager.default.fileExists(atPath: localModelURL.path) {
            statusMessage = "正在載入本地 Qwen2.5-3B 模型..."
            Task.detached(priority: .userInitiated) { [localModelURL] in
                let loadedBot = LLM(from: localModelURL, template: .chatML())
                await MainActor.run {
                    self.bot = loadedBot
                    self.isModelReady = (loadedBot != nil)
                    self.statusMessage = loadedBot != nil ? "離線引擎就緒 (Metal GPU 加速)" : "模型損毀，請重新下載"
                }
            }
        } else {
            isModelReady = false
            statusMessage = "尚未下載離線模型 (約 1.93 GB)"
        }
    }
    
    func startDownload() {
        guard !isDownloading else { return }
        isDownloading = true
        downloadProgress = 0
        statusMessage = "正在下載 Qwen2.5-3B (需連網一次)..."
        
        let task = URLSession.shared.downloadTask(with: downloadURL) { [weak self] tempURL, _, error in
            guard let self else { return }
            Task { @MainActor in
                self.isDownloading = false
                if let error {
                    self.statusMessage = "下載失敗：\(error.localizedDescription)"
                    return
                }
                guard let tempURL else { return }
                do {
                    if FileManager.default.fileExists(atPath: self.localModelURL.path) {
                        try FileManager.default.removeItem(at: self.localModelURL)
                    }
                    try FileManager.default.moveItem(at: tempURL, to: self.localModelURL)
                    self.checkAndLoadModel()
                } catch {
                    self.statusMessage = "存檔失敗：\(error.localizedDescription)"
                }
            }
        }
        
        observation = task.progress.observe(\.fractionCompleted) { [weak self] progress, _ in
            Task { @MainActor in
                self?.downloadProgress = progress.fractionCompleted
            }
        }
        task.resume()
    }
    
    /// 單句即時串流翻譯（邊算邊噴字，極速響應）
    func streamTranslate(_ text: String, targetLang: AppLanguage, mode: TranslateMode, onTokenUpdate: @escaping (String) -> Void) async -> String {
        guard let bot else { return "模型尚未載入" }
        isProcessing = true
        streamingText = ""
        defer {
            isProcessing = false
            streamCancellable?.cancel()
        }
        
        let sysPrompt = mode.buildSystemPrompt(targetLang: targetLang, isBatchOCR: false)
        bot.template = .chatML(sysPrompt)
        
        // 訂閱 LLM 內部的即時輸出串流
        streamCancellable = bot.$output
            .receive(on: RunLoop.main)
            .sink { partial in
                let clean = partial.trimmingCharacters(in: .whitespacesAndNewlines)
                if !clean.isEmpty {
                    self.streamingText = clean
                    onTokenUpdate(clean)
                }
            }
        
        let formatted = bot.preprocess(text, [])
        let finalOutput = await bot.getCompletion(from: formatted)
        let result = finalOutput.trimmingCharacters(in: .whitespacesAndNewlines)
        onTokenUpdate(result)
        return result
    }
    
    /// 圖片 OCR 批次翻譯（固定翻成繁體中文）
    func translateOCRBlocks(_ blocks: [OCRBlock], mode: TranslateMode) async -> [OCRBlock] {
        guard let bot, !blocks.isEmpty else { return blocks }
        isProcessing = true
        defer { isProcessing = false }
        
        let sysPrompt = mode.buildSystemPrompt(targetLang: .zhTW, isBatchOCR: true)
        bot.template = .chatML(sysPrompt)
        var updated = blocks
        
        let chunkSize = 12
        for startIndex in stride(from: 0, to: updated.count, by: chunkSize) {
            let endIndex = min(startIndex + chunkSize, updated.count)
            let chunk = updated[startIndex..<endIndex]
            let batchInput = chunk.map { "[\($0.id)] \($0.originalText)" }.joined(separator: "\n")
            
            let formatted = bot.preprocess(batchInput, [])
            let rawReply = await bot.getCompletion(from: formatted)
            let parsedMap = Self.parseNumberedLines(rawReply)
            
            for idx in startIndex..<endIndex {
                let blockID = updated[idx].id
                if let zh = parsedMap[blockID], !zh.isEmpty {
                    updated[idx].translatedText = zh
                }
            }
        }
        return updated
    }
    
    private static func parseNumberedLines(_ raw: String) -> [Int: String] {
        var result: [Int: String] = [:]
        for line in raw.components(separatedBy: .newlines) {
            let trimmed = line.trimmingCharacters(in: .whitespaces)
            guard trimmed.hasPrefix("["), let closeBracket = trimmed.firstIndex(of: "]") else { continue }
            let numStr = String(trimmed[trimmed.index(after: trimmed.startIndex)..<closeBracket])
            if let num = Int(numStr) {
                let content = String(trimmed[trimmed.index(after: closeBracket)...]).trimmingCharacters(in: .whitespaces)
                result[num] = content
            }
        }
        return result
    }
}

// MARK: - 離線語音辨識與 TTS 語音播放管理器
@MainActor
final class SpeechManager: NSObject, ObservableObject, AVSpeechSynthesizerDelegate {
    @Published var isRecording = false
    @Published var recognizedText = ""
    @Published var isSpeaking = false
    @Published var speechError = ""
    
    private let audioEngine = AVAudioEngine()
    private var recognitionRequest: SFSpeechAudioBufferRecognitionRequest?
    private var recognitionTask: SFSpeechRecognitionTask?
    private let synthesizer = AVSpeechSynthesizer()
    
    override init() {
        super.init()
        synthesizer.delegate = self
    }
    
    func requestPermissions() {
        SFSpeechRecognizer.requestAuthorization { _ in }
        AVAudioApplication.requestRecordPermission { _ in }
    }
    
    func toggleRecording(sourceLang: AppLanguage, onFinished: @escaping (String) -> Void) {
        if isRecording {
            stopRecording(triggerCallback: true, onFinished: onFinished)
        } else {
            startRecording(sourceLang: sourceLang, onFinished: onFinished)
        }
    }
    
    private func startRecording(sourceLang: AppLanguage, onFinished: @escaping (String) -> Void) {
        stopSpeaking()
        speechError = ""
        recognizedText = ""
        
        guard let recognizer = SFSpeechRecognizer(locale: Locale(identifier: sourceLang.localeIdentifier)),
              recognizer.isAvailable else {
            speechError = "此語系離線語音辨識暫時不可用"
            return
        }
        
        do {
            let audioSession = AVAudioSession.sharedInstance()
            // 使用 playAndRecord + defaultToSpeaker，確保錄音結束後 TTS 語音直接從底部大喇叭放出
            try audioSession.setCategory(.playAndRecord, mode: .measurement, options: [.defaultToSpeaker, .allowBluetooth])
            try audioSession.setActive(true, options: .notifyOthersOnDeactivation)
        } catch {
            speechError = "音訊通道啟動失敗：\(error.localizedDescription)"
            return
        }
        
        recognitionRequest = SFSpeechAudioBufferRecognitionRequest()
        guard let recognitionRequest else { return }
        recognitionRequest.shouldReportPartialResults = true
        if recognizer.supportsOnDeviceRecognition {
            recognitionRequest.requiresOnDeviceRecognition = true
        }
        
        let inputNode = audioEngine.inputNode
        inputNode.removeTap(onBus: 0)
        let recordingFormat = inputNode.outputFormat(forBus: 0)
        inputNode.installTap(onBus: 0, bufferSize: 1024, format: recordingFormat) { buffer, _ in
            recognitionRequest.append(buffer)
        }
        
        audioEngine.prepare()
        do {
            try audioEngine.start()
            isRecording = true
        } catch {
            speechError = "麥克風啟動失敗"
            return
        }
        
        recognitionTask = recognizer.recognitionTask(with: recognitionRequest) { [weak self] result, error in
            guard let self else { return }
            Task { @MainActor in
                if let result {
                    self.recognizedText = result.bestTranscription.formattedString
                    if result.isFinal {
                        self.stopRecording(triggerCallback: true, onFinished: onFinished)
                    }
                }
                if error != nil && self.isRecording {
                    self.stopRecording(triggerCallback: true, onFinished: onFinished)
                }
            }
        }
    }
    
    func stopRecording(triggerCallback: Bool, onFinished: ((String) -> Void)? = nil) {
        guard isRecording else { return }
        isRecording = false
        audioEngine.stop()
        audioEngine.inputNode.removeTap(onBus: 0)
        recognitionRequest?.endAudio()
        recognitionTask?.cancel()
        recognitionTask = nil
        recognitionRequest = nil
        
        // 切回 playback 模式讓 TTS 音量達到最大清晰度
        try? AVAudioSession.sharedInstance().setCategory(.playback, mode: .default)
        
        let finalStr = recognizedText.trimmingCharacters(in: .whitespacesAndNewlines)
        if triggerCallback, !finalStr.isEmpty {
            onFinished?(finalStr)
        }
    }
    
    func speak(_ text: String, language: AppLanguage) {
        let cleaned = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !cleaned.isEmpty else { return }
        
        if synthesizer.isSpeaking {
            synthesizer.stopSpeaking(at: .immediate)
            isSpeaking = false
            return
        }
        
        try? AVAudioSession.sharedInstance().setCategory(.playback, mode: .default)
        try? AVAudioSession.sharedInstance().setActive(true)
        
        let utterance = AVSpeechUtterance(string: cleaned)
        utterance.voice = AVSpeechSynthesisVoice(language: language.localeIdentifier)
        utterance.rate = 0.48 // 略微放慢 4% 讓外國店員聽得更清楚
        utterance.pitchMultiplier = 1.0
        
        isSpeaking = true
        synthesizer.speak(utterance)
    }
    
    func stopSpeaking() {
        if synthesizer.isSpeaking {
            synthesizer.stopSpeaking(at: .immediate)
        }
        isSpeaking = false
    }
    
    nonisolated func speechSynthesizer(_ synthesizer: AVSpeechSynthesizer, didFinish utterance: AVSpeechUtterance) {
        Task { @MainActor in self.isSpeaking = false }
    }
    
    nonisolated func speechSynthesizer(_ synthesizer: AVSpeechSynthesizer, didCancel utterance: AVSpeechUtterance) {
        Task { @MainActor in self.isSpeaking = false }
    }
}

// MARK: - 主畫面
struct ContentView: View {
    @StateObject private var engine = OfflineEngine()
    @StateObject private var speech = SpeechManager()
    
    @State private var selectedMode: TranslateMode = .menu
    @State private var activeTab = 0 // 0: 拍照菜單疊字, 1: 雙向語音對話, 2: 文字輸入
    
    // 語音/文字語言設定
    @State private var spokenLang: AppLanguage = .zhTW
    @State private var targetLang: AppLanguage = .jaJP
    @State private var voiceTranslatedOutput = ""
    
    // 純文字輸入狀態
    @State private var manualInputText = ""
    @State private var manualTargetLang: AppLanguage = .zhTW
    @State private var manualOutputText = ""
    
    // 圖片 OCR 狀態
    @State private var selectedPhotoItem: PhotosPickerItem?
    @State private var sourceImage: UIImage?
    @State private var ocrBlocks: [OCRBlock] = []
    @State private var showTranslatedOverlay = true
    @State private var showCamera = false
    @State private var ocrStatus = ""
    
    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(spacing: 12) {
                    modelStatusBanner
                    
                    Picker("情境模式", selection: $selectedMode) {
                        ForEach(TranslateMode.allCases) { mode in
                            Text(mode.rawValue).tag(mode)
                        }
                    }
                    .pickerStyle(.segmented)
                    
                    Picker("功能切換", selection: $activeTab) {
                        Text("📷 菜單/圖片疊字").tag(0)
                        Text("🎙️ 雙向語音翻譯").tag(1)
                        Text("⌨️ 文字輸入").tag(2)
                    }
                    .pickerStyle(.segmented)
                    
                    switch activeTab {
                    case 0:
                        imageTranslationSection
                    case 1:
                        voiceTranslationSection
                    default:
                        textTranslationSection
                    }
                }
                .padding()
            }
            .navigationTitle("極客離線翻譯機")
            .navigationBarTitleDisplayMode(.inline)
            .preferredColorScheme(.dark)
            .onAppear {
                speech.requestPermissions()
            }
            .fullScreenCover(isPresented: $showCamera) {
                CameraPicker { captured in
                    handleNewImage(captured)
                }
                .ignoresSafeArea()
            }
            .onChange(of: selectedPhotoItem) { _, newItem in
                guard let newItem else { return }
                Task {
                    if let data = try? await newItem.loadTransferable(type: Data.self),
                       let uiImg = UIImage(data: data) {
                        handleNewImage(uiImg)
                    }
                }
            }
        }
    }
    
    // MARK: - 頂部模型狀態橫幅
    private var modelStatusBanner: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Circle()
                    .fill(engine.isModelReady ? Color.green : Color.orange)
                    .frame(width: 9, height: 9)
                Text(engine.statusMessage)
                    .font(.caption)
                    .foregroundColor(.secondary)
                Spacer()
                if !engine.isModelReady && !engine.isDownloading {
                    Button("下載模型") {
                        engine.startDownload()
                    }
                    .font(.caption.bold())
                    .buttonStyle(.borderedProminent)
                }
            }
            if engine.isDownloading {
                ProgressView(value: engine.downloadProgress)
                Text(String(format: "下載進度：%.1f%%", engine.downloadProgress * 100))
                    .font(.caption2)
                    .foregroundColor(.secondary)
            }
        }
        .padding(10)
        .background(Color(.secondarySystemBackground))
        .cornerRadius(12)
    }
    
    // MARK: - 分頁 1：拍照/選圖 AR 疊字翻譯
    private var imageTranslationSection: some View {
        VStack(spacing: 12) {
            HStack(spacing: 12) {
                Button {
                    showCamera = true
                } label: {
                    Label("拍照翻譯", systemImage: "camera.fill")
                        .frame(maxWidth: .infinity)
                        .padding(.vertical, 10)
                }
                .buttonStyle(.borderedProminent)
                
                PhotosPicker(selection: $selectedPhotoItem, matching: .images) {
                    Label("相簿選圖", systemImage: "photo.on.rectangle")
                        .frame(maxWidth: .infinity)
                        .padding(.vertical, 10)
                }
                .buttonStyle(.bordered)
            }
            
            if !ocrStatus.isEmpty {
                HStack {
                    if engine.isProcessing {
                        ProgressView().scaleEffect(0.8)
                    }
                    Text(ocrStatus)
                        .font(.caption)
                        .foregroundColor(.cyan)
                    Spacer()
                }
            }
            
            if let image = sourceImage {
                VStack(spacing: 8) {
                    HStack {
                        Toggle("圖片直接覆蓋繁體中文", isOn: $showTranslatedOverlay)
                            .font(.subheadline.bold())
                        Spacer()
                        Button("重翻") {
                            Task { await runTranslationOnCurrentBlocks() }
                        }
                        .font(.caption.bold())
                        .disabled(!engine.isModelReady || engine.isProcessing || ocrBlocks.isEmpty)
                    }
                    
                    TranslatedImageOverlayView(
                        image: image,
                        blocks: ocrBlocks,
                        showOverlay: showTranslatedOverlay
                    )
                    .cornerRadius(12)
                    .overlay(
                        RoundedRectangle(cornerRadius: 12)
                            .stroke(Color.gray.opacity(0.3), lineWidth: 1)
                    )
                }
                
                if !ocrBlocks.isEmpty {
                    VStack(alignment: .leading, spacing: 8) {
                        Text("逐項偵測與翻譯清單（共 \(ocrBlocks.count) 處）")
                            .font(.headline)
                            .padding(.top, 4)
                        
                        ForEach(ocrBlocks) { block in
                            VStack(alignment: .leading, spacing: 4) {
                                Text("[\(block.id)] \(block.originalText)")
                                    .font(.caption)
                                    .foregroundColor(.secondary)
                                Text(block.translatedText.isEmpty ? "（等待翻譯中...）" : block.translatedText)
                                    .font(.body.bold())
                                    .foregroundColor(.white)
                            }
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .padding(10)
                            .background(Color(.secondarySystemBackground))
                            .cornerRadius(8)
                        }
                    }
                }
            } else {
                VStack(spacing: 8) {
                    Image(systemName: "doc.text.viewfinder")
                        .font(.system(size: 42))
                        .foregroundColor(.secondary)
                    Text("拍攝或選取日文、韓文、英文菜單或招牌\n自動離線偵測文字位置並直接在原圖上蓋出繁體中文")
                        .font(.caption)
                        .foregroundColor(.secondary)
                        .multilineTextAlignment(.center)
                }
                .frame(maxWidth: .infinity)
                .frame(height: 210)
                .background(Color(.secondarySystemBackground))
                .cornerRadius(12)
            }
        }
    }
    
    // MARK: - 分頁 2：即時雙向語音翻譯 ＋ 語音播放
    private var voiceTranslationSection: some View {
        VStack(spacing: 14) {
            // 語言方向選擇器 + 一鍵互換
            HStack(spacing: 8) {
                VStack(alignment: .leading, spacing: 4) {
                    Text("我說的語言")
                        .font(.caption2)
                        .foregroundColor(.secondary)
                    Picker("我說的語言", selection: $spokenLang) {
                        ForEach(AppLanguage.allCases) { lang in
                            Text(lang.rawValue).tag(lang)
                        }
                    }
                    .pickerStyle(.menu)
                    .padding(6)
                    .frame(maxWidth: .infinity)
                    .background(Color(.secondarySystemBackground))
                    .cornerRadius(8)
                }
                
                Button {
                    let temp = spokenLang
                    spokenLang = targetLang
                    targetLang = temp
                } label: {
                    Image(systemName: "arrow.left.arrow.right")
                        .font(.headline)
                        .padding(10)
                }
                .padding(.top, 14)
                
                VStack(alignment: .leading, spacing: 4) {
                    Text("翻成指定語言")
                        .font(.caption2)
                        .foregroundColor(.secondary)
                    Picker("翻成指定語言", selection: $targetLang) {
                        ForEach(AppLanguage.allCases) { lang in
                            Text(lang.rawValue).tag(lang)
                        }
                    }
                    .pickerStyle(.menu)
                    .padding(6)
                    .frame(maxWidth: .infinity)
                    .background(Color(.secondarySystemBackground))
                    .cornerRadius(8)
                }
            }
            
            // 大顆錄音按鈕（按一下開始講，再按一下立刻秒翻）
            Button {
                speech.toggleRecording(sourceLang: spokenLang) { finalSpoken in
                    Task {
                        guard engine.isModelReady else {
                            voiceTranslatedOutput = "請先下載上方離線 AI 模型"
                            return
                        }
                        voiceTranslatedOutput = ""
                        _ = await engine.streamTranslate(
                            finalSpoken,
                            targetLang: targetLang,
                            mode: selectedMode
                        ) { partial in
                            voiceTranslatedOutput = partial
                        }
                    }
                }
            } label: {
                HStack(spacing: 10) {
                    Image(systemName: speech.isRecording ? "stop.circle.fill" : "mic.fill")
                        .font(.title2)
                    Text(speech.isRecording ? "正在聆聽（點擊結束並立即翻譯）" : "點擊開始說話（\(spokenLang.rawValue)）")
                        .font(.headline)
                }
                .frame(maxWidth: .infinity)
                .padding(.vertical, 16)
            }
            .buttonStyle(.borderedProminent)
            .tint(speech.isRecording ? .red : .blue)
            
            if !speech.speechError.isEmpty {
                Text(speech.speechError)
                    .font(.caption)
                    .foregroundColor(.red)
            }
            
            // 即時語音辨識原文框（可手動微調重翻）
            VStack(alignment: .leading, spacing: 6) {
                HStack {
                    Text("語音辨識原文（\(spokenLang.rawValue)）")
                        .font(.caption)
                        .foregroundColor(.secondary)
                    Spacer()
                    if !speech.recognizedText.isEmpty && !speech.isRecording {
                        Button("重新翻譯") {
                            Task {
                                _ = await engine.streamTranslate(
                                    speech.recognizedText,
                                    targetLang: targetLang,
                                    mode: selectedMode
                                ) { partial in
                                    voiceTranslatedOutput = partial
                                }
                            }
                        }
                        .font(.caption.bold())
                        .disabled(!engine.isModelReady || engine.isProcessing)
                    }
                }
                
                TextField("按下上方麥克風說話，這裡會即時顯示辨識文字...", text: $speech.recognizedText, axis: .vertical)
                    .lineLimit(2...4)
                    .padding(10)
                    .background(Color(.secondarySystemBackground))
                    .cornerRadius(10)
            }
            
            // 翻譯結果 + 語音播放按鈕
            VStack(alignment: .leading, spacing: 10) {
                HStack {
                    Text("翻譯結果（\(targetLang.rawValue)）")
                        .font(.caption)
                        .foregroundColor(.secondary)
                    Spacer()
                    if !voiceTranslatedOutput.isEmpty {
                        Button("複製") {
                            UIPasteboard.general.string = voiceTranslatedOutput
                        }
                        .font(.caption)
                    }
                }
                
                Text(voiceTranslatedOutput.isEmpty ? "翻譯結果將在此即時串流顯示..." : voiceTranslatedOutput)
                    .font(.title3.bold())
                    .foregroundColor(voiceTranslatedOutput.isEmpty ? .secondary : .white)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .textSelection(.enabled)
                
                // 獨立語音播放鍵（按下去直接唸出指定語言）
                if !voiceTranslatedOutput.isEmpty {
                    Button {
                        speech.speak(voiceTranslatedOutput, language: targetLang)
                    } label: {
                        HStack {
                            Image(systemName: speech.isSpeaking ? "stop.fill" : "speaker.wave.2.fill")
                            Text(speech.isSpeaking ? "停止播放" : "🔊 播放\(targetLang.rawValue)語音")
                                .font(.headline)
                        }
                        .frame(maxWidth: .infinity)
                        .padding(.vertical, 12)
                    }
                    .buttonStyle(.borderedProminent)
                    .tint(speech.isSpeaking ? .orange : .green)
                }
            }
            .padding(12)
            .background(Color(.secondarySystemBackground))
            .cornerRadius(12)
        }
    }
    
    // MARK: - 分頁 3：純文字輸入翻譯 ＋ 語音播放
    private var textTranslationSection: some View {
        VStack(spacing: 12) {
            HStack {
                Text("目標語言：")
                    .font(.subheadline)
                Picker("目標語言", selection: $manualTargetLang) {
                    ForEach(AppLanguage.allCases) { lang in
                        Text(lang.rawValue).tag(lang)
                    }
                }
                .pickerStyle(.segmented)
            }
            
            TextEditor(text: $manualInputText)
                .frame(height: 110)
                .padding(8)
                .background(Color(.secondarySystemBackground))
                .cornerRadius(10)
                .overlay(
                    RoundedRectangle(cornerRadius: 10)
                        .stroke(Color.gray.opacity(0.3), lineWidth: 1)
                )
            
            Button {
                Task {
                    let trimmed = manualInputText.trimmingCharacters(in: .whitespacesAndNewlines)
                    guard !trimmed.isEmpty else { return }
                    manualOutputText = ""
                    _ = await engine.streamTranslate(
                        trimmed,
                        targetLang: manualTargetLang,
                        mode: selectedMode
                    ) { partial in
                        manualOutputText = partial
                    }
                }
            } label: {
                Text(engine.isProcessing ? "即時串流翻譯中..." : "離線秒翻")
                    .font(.headline)
                    .frame(maxWidth: .infinity)
                    .padding(.vertical, 12)
            }
            .buttonStyle(.borderedProminent)
            .disabled(!engine.isModelReady || engine.isProcessing)
            
            if !manualOutputText.isEmpty {
                VStack(alignment: .leading, spacing: 10) {
                    HStack {
                        Text("翻譯結果（\(manualTargetLang.rawValue)）")
                            .font(.caption)
                            .foregroundColor(.secondary)
                        Spacer()
                        Button("複製") {
                            UIPasteboard.general.string = manualOutputText
                        }
                        .font(.caption)
                    }
                    Text(manualOutputText)
                        .font(.body)
                        .textSelection(.enabled)
                    
                    Button {
                        speech.speak(manualOutputText, language: manualTargetLang)
                    } label: {
                        HStack {
                            Image(systemName: speech.isSpeaking ? "stop.fill" : "speaker.wave.2.fill")
                            Text(speech.isSpeaking ? "停止播放" : "🔊 播放語音")
                        }
                        .frame(maxWidth: .infinity)
                        .padding(.vertical, 8)
                    }
                    .buttonStyle(.bordered)
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(12)
                .background(Color(.secondarySystemBackground))
                .cornerRadius(10)
            }
        }
    }
    
    // MARK: - 圖片處理與 Apple Vision 多語言離線 OCR
    private func handleNewImage(_ rawImage: UIImage) {
        let normalized = rawImage.normalizedUpOrientation()
        sourceImage = normalized
        ocrBlocks = []
        ocrStatus = "正在離線掃描圖上日文 / 韓文 / 英文..."
        
        Task.detached(priority: .userInitiated) {
            let detected = Self.recognizeMultiLanguageText(in: normalized)
            await MainActor.run {
                self.ocrBlocks = detected
                if detected.isEmpty {
                    self.ocrStatus = "未在圖片上偵測到清晰文字"
                } else {
                    self.ocrStatus = "偵測到 \(detected.count) 處文字，準備翻譯..."
                    Task { await self.runTranslationOnCurrentBlocks() }
                }
            }
        }
    }
    
    private func runTranslationOnCurrentBlocks() async {
        guard !ocrBlocks.isEmpty else { return }
        if !engine.isModelReady {
            ocrStatus = "已框出 \(ocrBlocks.count) 處文字（請先下載上方離線模型以啟動中文翻譯）"
            return
        }
        ocrStatus = "正在使用本地 GPU 翻譯並覆蓋圖片..."
        let translated = await engine.translateOCRBlocks(ocrBlocks, mode: selectedMode)
        ocrBlocks = translated
        ocrStatus = "完成！已將 \(ocrBlocks.count) 處外文替換為繁體中文"
    }
    
    nonisolated private static func recognizeMultiLanguageText(in image: UIImage) -> [OCRBlock] {
        guard let cgImage = image.cgImage else { return [] }
        let request = VNRecognizeTextRequest()
        request.recognitionLevel = .accurate
        request.usesLanguageCorrection = true
        request.recognitionLanguages = ["ja-JP", "ko-KR", "en-US", "zh-Hant"]
        
        let handler = VNImageRequestHandler(cgImage: cgImage, options: [:])
        do {
            try handler.perform([request])
        } catch {
            return []
        }
        
        guard let observations = request.results else { return [] }
        let sorted = observations.sorted { a, b in
            if abs(a.boundingBox.midY - b.boundingBox.midY) > 0.03 {
                return a.boundingBox.midY > b.boundingBox.midY
            }
            return a.boundingBox.minX < b.boundingBox.minX
        }
        
        var blocks: [OCRBlock] = []
        for (index, obs) in sorted.enumerated() {
            guard let topCandidate = obs.topCandidates(1).first else { continue }
            let text = topCandidate.string.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !text.isEmpty else { continue }
            blocks.append(OCRBlock(
                id: index + 1,
                originalText: text,
                translatedText: "",
                normalizedBox: obs.boundingBox
            ))
        }
        return blocks
    }
}

// MARK: - 圖片中文覆蓋渲染視圖
struct TranslatedImageOverlayView: View {
    let image: UIImage
    let blocks: [OCRBlock]
    let showOverlay: Bool
    
    var body: some View {
        let aspect = image.size.width / max(image.size.height, 1)
        GeometryReader { geo in
            let w = geo.size.width
            let h = geo.size.height
            ZStack(alignment: .topLeading) {
                Image(uiImage: image)
                    .resizable()
                    .scaledToFit()
                    .frame(width: w, height: h)
                
                if showOverlay {
                    ForEach(blocks) { block in
                        let displayText = block.translatedText.isEmpty ? block.originalText : block.translatedText
                        let rectW = max(block.normalizedBox.width * w, 36)
                        let rectH = max(block.normalizedBox.height * h, 18)
                        let posX = block.normalizedBox.minX * w + rectW / 2
                        let posY = (1.0 - block.normalizedBox.maxY) * h + rectH / 2
                        
                        Text(displayText)
                            .font(.system(size: max(min(rectH * 0.68, 16), 10), weight: .bold))
                            .foregroundColor(.white)
                            .lineLimit(2)
                            .minimumScaleFactor(0.55)
                            .padding(.horizontal, 4)
                            .padding(.vertical, 2)
                            .frame(minWidth: rectW, maxWidth: max(rectW * 1.35, 110), minHeight: rectH)
                            .background(Color.black.opacity(0.84))
                            .cornerRadius(4)
                            .position(x: min(max(posX, rectW / 2), w - rectW / 2), y: posY)
                    }
                }
            }
        }
        .aspectRatio(aspect, contentMode: .fit)
    }
}

// MARK: - 原生相機呼叫器
struct CameraPicker: UIViewControllerRepresentable {
    var onCapture: (UIImage) -> Void
    @Environment(\.dismiss) private var dismiss
    
    func makeUIViewController(context: Context) -> UIImagePickerController {
        let picker = UIImagePickerController()
        picker.sourceType = .camera
        picker.delegate = context.coordinator
        return picker
    }
    
    func updateUIViewController(_ uiViewController: UIImagePickerController, context: Context) {}
    
    func makeCoordinator() -> Coordinator { Coordinator(self) }
    
    final class Coordinator: NSObject, UINavigationControllerDelegate, UIImagePickerControllerDelegate {
        let parent: CameraPicker
        init(_ parent: CameraPicker) { self.parent = parent }
        
        func imagePickerController(_ picker: UIImagePickerController, didFinishPickingMediaWithInfo info: [UIImagePickerController.InfoKey: Any]) {
            if let img = info[.originalImage] as? UIImage {
                parent.onCapture(img)
            }
            parent.dismiss()
        }
        
        func imagePickerControllerDidCancel(_ picker: UIImagePickerController) {
            parent.dismiss()
        }
    }
}

// MARK: - 修正 iPhone 相機拍攝方向旋轉問題
extension UIImage {
    func normalizedUpOrientation() -> UIImage {
        if imageOrientation == .up { return self }
        UIGraphicsBeginImageContextWithOptions(size, false, scale)
        draw(in: CGRect(origin: .zero, size: size))
        let normalized = UIGraphicsGetImageFromCurrentImageContext()
        UIGraphicsEndImageContext()
        return normalized ?? self
    }
}
