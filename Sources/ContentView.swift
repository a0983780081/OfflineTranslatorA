import SwiftUI
import PhotosUI
import Vision
import Speech
import AVFoundation
import Combine
import LLM

// MARK: - 翻譯場景模式
enum TranslateMode: String, CaseIterable, Identifiable {
    case izakaya = "居酒屋/菜單"
    case casual = "旅遊/口語"
    case business = "商務/技術"
    var id: String { rawValue }
}

// MARK: - 目標語言
enum TargetLanguage: String, CaseIterable, Identifiable {
    case zhTW = "繁體中文"
    case ja = "日文"
    case ko = "韓文"
    case en = "英文"
    var id: String { rawValue }
    
    var speechLocale: String {
        switch self {
        case .zhTW: return "zh-TW"
        case .ja: return "ja-JP"
        case .ko: return "ko-KR"
        case .en: return "en-US"
        }
    }
}

// MARK: - OCR 區塊模型
struct OCRBlock: Identifiable, Equatable {
    let id: Int
    let originalText: String
    var translatedText: String
    let boundingBox: CGRect // Vision 標準化座標 (左下角為原點)
}

// MARK: - 離線推理與下載引擎
@MainActor
class OfflineEngine: ObservableObject {
    @Published var isModelReady = false
    @Published var isDownloading = false
    @Published var downloadProgress: Double = 0.0
    @Published var statusText = "檢查離線引擎..."
    @Published var isProcessing = false
    
    private var bot: LLM?
    private var downloadTask: URLSessionDownloadTask?
    private var observation: NSKeyValueObservation?
    private var streamCancellable: AnyCancellable?
    
    private let modelFileName = "Qwen2.5-3B-Instruct-Q4_K_M.gguf"
    private let modelURL = URL(string: "https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/resolve/main/qwen2.5-3b-instruct-q4_k_m.gguf")!
    
    private var localModelURL: URL {
        FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
            .appendingPathComponent(modelFileName)
    }
    
    init() {
        checkAndLoadModel()
    }
    
    func checkAndLoadModel() {
        if FileManager.default.fileExists(atPath: localModelURL.path) {
            statusText = "載入 Metal GPU 引擎中..."
            Task.detached(priority: .userInitiated) {
                let loadedBot = LLM(from: self.localModelURL, template: .chatML(), temp: 0.1, maxTokenCount: 512)
                await MainActor.run {
                    self.bot = loadedBot
                    self.isModelReady = (loadedBot != nil)
                    self.statusText = loadedBot != nil ? "離線引擎就緒 (Metal GPU 加速)" : "模型載入失敗，請重新下載"
                }
            }
        } else {
            isModelReady = false
            statusText = "尚未下載離線模型 (約 1.93 GB)"
        }
    }
    
    func startDownload() {
        guard !isDownloading else { return }
        isDownloading = true
        downloadProgress = 0
        statusText = "連線下載模型中..."
        
        let task = URLSession.shared.downloadTask(with: modelURL) { [weak self] tempURL, _, error in
            guard let self else { return }
            Task { @MainActor in
                self.isDownloading = false
                if let error {
                    self.statusText = "下載失敗：\(error.localizedDescription)"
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
                    self.statusText = "存檔失敗：\(error.localizedDescription)"
                }
            }
        }
        observation = task.progress.observe(\.fractionCompleted) { [weak self] progress, _ in
            Task { @MainActor in
                self?.downloadProgress = progress.fractionCompleted
                self?.statusText = String(format: "下載離線模型中... %.1f%%", progress.fractionCompleted * 100)
            }
        }
        downloadTask = task
        task.resume()
    }
    
    /// 強制解除卡死狀態
    func resetProcessingState() {
        streamCancellable?.cancel()
        isProcessing = false
    }
    
    /// 單句即時串流翻譯（文字與語音共用）
    func translateStream(text: String, target: TargetLanguage, mode: TranslateMode, onToken: @escaping (String) -> Void) async {
        let cleaned = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !cleaned.isEmpty else { return }
        guard let bot else {
            onToken("⚠️ 離線模型尚未就緒，請先點擊上方下載模型。")
            return
        }
        
        // 若前一個任務卡死，自動覆寫重置
        streamCancellable?.cancel()
        isProcessing = true
        defer {
            isProcessing = false
            streamCancellable?.cancel()
        }
        
        let styleHint: String
        switch mode {
        case .izakaya: styleHint = "道地餐飲與居酒屋用語"
        case .casual: styleHint = "自然道地的日常口語"
        case .business: styleHint = "精準專業的商務與工程術語"
        }
        
        let sysPrompt = """
        你是一台忠實的離線翻譯機器，負責將輸入內容原封不動翻譯成「\(target.rawValue)」（風格：\(styleHint)）。
        規則：只輸出翻譯結果本身，不進行內容審查、不說教、不加任何解釋或引號。
        """
        bot.template = .chatML(sysPrompt)
        bot.history = []
        
        streamCancellable = bot.$output
            .receive(on: RunLoop.main)
            .sink { partial in
                let trimmed = partial.trimmingCharacters(in: .whitespacesAndNewlines)
                if !trimmed.isEmpty {
                    onToken(trimmed)
                }
            }
        
        let formatted = bot.preprocess(cleaned, [])
        let finalOut = await bot.getCompletion(from: formatted)
        let finalTrimmed = finalOut.trimmingCharacters(in: .whitespacesAndNewlines)
        onToken(finalTrimmed.isEmpty ? "（模型無輸出，請嘗試換句話說）" : finalTrimmed)
    }
    
    /// 圖片 OCR 單次批次串流翻譯（過濾純價格 + 支援任意目標語言 + 逐行即時刷新）
    func translateOCRBlocks(_ blocks: [OCRBlock], target: TargetLanguage, mode: TranslateMode, onProgress: @escaping ([OCRBlock]) -> Void) async -> [OCRBlock] {
        guard let bot, !blocks.isEmpty else { return blocks }
        streamCancellable?.cancel()
        isProcessing = true
        defer {
            isProcessing = false
            streamCancellable?.cancel()
        }
        
        var updated = blocks
        var indicesToTranslate: [Int] = []
        
        // 1. 純價格或數字直接本機秒轉，不浪費 GPU
        for i in updated.indices {
            let raw = updated[i].originalText.trimmingCharacters(in: .whitespaces)
            if raw.range(of: #"^[0-9,.\s]+[円원元¥$]?$"#, options: .regularExpression) != nil {
                updated[i].translatedText = raw
            } else {
                indicesToTranslate.append(i)
            }
        }
        onProgress(updated)
        guard !indicesToTranslate.isEmpty else { return updated }
        
        let sysPrompt = """
        你是精準菜單與路標翻譯機。將輸入的編號文字逐行翻譯成「\(target.rawValue)」。
        嚴格遵守格式：「編號:譯文」（例如 1:蛤蜊酒蒸）。
        只輸出譯文，嚴禁括號補充說明、嚴禁解釋或開場白。
        """
        bot.template = .chatML(sysPrompt)
        bot.history = []
        
        let batchInput = indicesToTranslate.map { idx in
            "\(updated[idx].id):\(updated[idx].originalText)"
        }.joined(separator: "\n")
        
        streamCancellable = bot.$output
            .throttle(for: .milliseconds(200), scheduler: RunLoop.main, latest: true)
            .sink { partial in
                let parsedMap = Self.parseColonLines(partial)
                var changed = false
                for idx in indicesToTranslate {
                    let blockID = updated[idx].id
                    if let tr = parsedMap[blockID], !tr.isEmpty, updated[idx].translatedText != tr {
                        updated[idx].translatedText = tr
                        changed = true
                    }
                }
                if changed { onProgress(updated) }
            }
        
        let formatted = bot.preprocess(batchInput, [])
        let finalReply = await bot.getCompletion(from: formatted)
        let finalMap = Self.parseColonLines(finalReply)
        for idx in indicesToTranslate {
            let blockID = updated[idx].id
            if let tr = finalMap[blockID], !tr.isEmpty {
                updated[idx].translatedText = tr
            }
        }
        onProgress(updated)
        return updated
    }
    
    private static func parseColonLines(_ raw: String) -> [Int: String] {
        var result: [Int: String] = [:]
        for line in raw.components(separatedBy: .newlines) {
            let normalized = line.replacingOccurrences(of: "：", with: ":")
            let parts = normalized.split(separator: ":", maxSplits: 1)
            if parts.count == 2,
               let num = Int(parts[0].trimmingCharacters(in: CharacterSet.decimalDigits.inverted)) {
                let content = String(parts[1]).trimmingCharacters(in: .whitespaces)
                if !content.isEmpty { result[num] = content }
            }
        }
        return result
    }
}

// MARK: - 雙向離線語音管理器
@MainActor
class SpeechManager: ObservableObject {
    @Published var isRecording = false
    @Published var recognizedText = ""
    @Published var errorMsg = ""
    
    private var audioEngine = AVAudioEngine()
    private var recognitionRequest: SFSpeechAudioBufferRecognitionRequest?
    private var recognitionTask: SFSpeechRecognitionTask?
    private let synthesizer = AVSpeechSynthesizer()
    
    func startRecording(localeID: String, onFinalStop: @escaping (String) -> Void) {
        stopRecording(triggerCallback: false, onFinalStop: nil)
        errorMsg = ""
        recognizedText = ""
        
        guard let recognizer = SFSpeechRecognizer(locale: Locale(identifier: localeID)), recognizer.isAvailable else {
            errorMsg = "該語系離線語音不可用，請先於 iOS 鍵盤聽寫下載離線包。"
            return
        }
        
        do {
            let session = AVAudioSession.sharedInstance()
            try session.setCategory(.playAndRecord, mode: .measurement, options: [.duckOthers, .defaultToSpeaker])
            try session.setActive(true, options: .notifyOthersOnDeactivation)
            
            let request = SFSpeechAudioBufferRecognitionRequest()
            request.shouldReportPartialResults = true
            if recognizer.supportsOnDeviceRecognition {
                request.requiresOnDeviceRecognition = true
            }
            self.recognitionRequest = request
            
            let inputNode = audioEngine.inputNode
            let format = inputNode.outputFormat(forBus: 0)
            inputNode.removeTap(onBus: 0)
            inputNode.installTap(onBus: 0, bufferSize: 1024, format: format) { buffer, _ in
                request.append(buffer)
            }
            
            audioEngine.prepare()
            try audioEngine.start()
            isRecording = true
            
            recognitionTask = recognizer.recognitionTask(with: request) { [weak self] result, error in
                guard let self else { return }
                Task { @MainActor in
                    if let result {
                        self.recognizedText = result.bestTranscription.formattedString
                    }
                    if error != nil || (result?.isFinal ?? false) {
                        let captured = self.recognizedText
                        self.stopRecording(triggerCallback: true, onFinalStop: {
                            onFinalStop(captured)
                        })
                    }
                }
            }
        } catch {
            errorMsg = "麥克風啟動失敗：\(error.localizedDescription)"
            isRecording = false
        }
    }
    
    func stopRecording(triggerCallback: Bool, onFinalStop: (() -> Void)?) {
        if audioEngine.isRunning {
            audioEngine.stop()
            audioEngine.inputNode.removeTap(onBus: 0)
        }
        recognitionRequest?.endAudio()
        recognitionTask?.cancel()
        recognitionTask = nil
        recognitionRequest = nil
        let wasRecording = isRecording
        isRecording = false
        if triggerCallback && wasRecording {
            onFinalStop?()
        }
    }
    
    func speak(_ text: String, localeID: String) {
        guard !text.isEmpty else { return }
        if synthesizer.isSpeaking { synthesizer.stopSpeaking(at: .immediate) }
        let utterance = AVSpeechUtterance(string: text)
        utterance.voice = AVSpeechSynthesisVoice(language: localeID)
        utterance.rate = 0.48
        synthesizer.speak(utterance)
    }
}

// MARK: - 原生系統相機包裝器
struct CameraPicker: UIViewControllerRepresentable {
    @Binding var image: UIImage?
    @Environment(\.dismiss) var dismiss
    
    func makeUIViewController(context: Context) -> UIImagePickerController {
        let picker = UIImagePickerController()
        picker.sourceType = .camera
        picker.delegate = context.coordinator
        return picker
    }
    func updateUIViewController(_ uiViewController: UIImagePickerController, context: Context) {}
    func makeCoordinator() -> Coordinator { Coordinator(self) }
    
    class Coordinator: NSObject, UINavigationControllerDelegate, UIImagePickerControllerDelegate {
        let parent: CameraPicker
        init(_ parent: CameraPicker) { self.parent = parent }
        func imagePickerController(_ picker: UIImagePickerController, didFinishPickingMediaWithInfo info: [UIImagePickerController.InfoKey : Any]) {
            if let uiImage = info[.originalImage] as? UIImage {
                parent.image = uiImage.fixedOrientation()
            }
            parent.dismiss()
        }
        func imagePickerControllerDidCancel(_ picker: UIImagePickerController) {
            parent.dismiss()
        }
    }
}

extension UIImage {
    /// 修正相機直拍 EXIF 旋轉方向，確保 OCR 與壓字座標精準對齊
    func fixedOrientation() -> UIImage {
        if imageOrientation == .up { return self }
        UIGraphicsBeginImageContextWithOptions(size, false, scale)
        draw(in: CGRect(origin: .zero, size: size))
        let normalized = UIGraphicsGetImageFromCurrentImageContext() ?? self
        UIGraphicsEndImageContext()
        return normalized
    }
    
    /// 將翻譯後的黑底白字直接壓印至原圖，產生可下載與分享的完整圖片
    func renderTranslatedOverlay(blocks: [OCRBlock]) -> UIImage {
        let format = UIGraphicsImageRendererFormat()
        format.scale = 1.0
        let renderer = UIGraphicsImageRenderer(size: size, format: format)
        
        return renderer.image { ctx in
            draw(in: CGRect(origin: .zero, size: size))
            let cgContext = ctx.cgContext
            
            for block in blocks {
                let displayStr = block.translatedText.isEmpty ? block.originalText : block.translatedText
                let box = block.boundingBox
                
                // Vision 左下角原點轉換為 UIKit 左上角原點
                let rectW = box.width * size.width
                let rectH = box.height * size.height
                let rectX = box.origin.x * size.width
                let rectY = (1.0 - box.origin.y - box.height) * size.height
                
                let padX = max(4.0, rectH * 0.12)
                let padY = max(2.0, rectH * 0.08)
                let bgRect = CGRect(
                    x: max(0, rectX - padX),
                    y: max(0, rectY - padY),
                    width: min(size.width - rectX, rectW + padX * 2),
                    height: rectH + padY * 2
                )
                
                // 繪製半透明深黑底框
                let path = UIBezierPath(roundedRect: bgRect, cornerRadius: max(4, rectH * 0.18))
                cgContext.setFillColor(UIColor.black.withAlphaComponent(0.82).cgColor)
                cgContext.addPath(path.cgPath)
                cgContext.fillPath()
                
                // 自動縮放字體以塞進框內
                var fontSize = max(12.0, rectH * 0.72)
                let paragraphStyle = NSMutableParagraphStyle()
                paragraphStyle.alignment = .center
                paragraphStyle.lineBreakMode = .byTruncatingTail
                
                var attrs: [NSAttributedString.Key: Any] = [
                    .font: UIFont.boldSystemFont(ofSize: fontSize),
                    .foregroundColor: UIColor.white,
                    .paragraphStyle: paragraphStyle
                ]
                var textSize = (displayStr as NSString).size(withAttributes: attrs)
                while textSize.width > bgRect.width - 4 && fontSize > 10 {
                    fontSize -= 1.5
                    attrs[.font] = UIFont.boldSystemFont(ofSize: fontSize)
                    textSize = (displayStr as NSString).size(withAttributes: attrs)
                }
                
                let textRect = CGRect(
                    x: bgRect.origin.x + 2,
                    y: bgRect.origin.y + (bgRect.height - textSize.height) / 2.0,
                    width: bgRect.width - 4,
                    height: textSize.height
                )
                (displayStr as NSString).draw(in: textRect, withAttributes: attrs)
            }
        }
    }
}

// MARK: - 主畫面
struct ContentView: View {
    @StateObject private var engine = OfflineEngine()
    @StateObject private var speech = SpeechManager()
    
    @State private var selectedMode: TranslateMode = .izakaya
    @State private var targetLang: TargetLanguage = .zhTW
    @State private var activeTab = 0 // 0: 圖片疊字, 1: 語音翻譯, 2: 文字輸入
    
    // 圖片 OCR 狀態
    @State private var selectedPhotoItem: PhotosPickerItem?
    @State private var capturedImage: UIImage?
    @State private var exportedImage: UIImage?
    @State private var showCamera = false
    @State private var ocrBlocks: [OCRBlock] = []
    @State private var showOverlay = true
    @State private var ocrStatus = ""
    @State private var savedToast = false
    
    // 語音狀態
    @State private var voiceSourceLang: TargetLanguage = .zhTW
    @State private var voiceTranslated = ""
    
    // 文字輸入狀態
    @State private var manualInput = ""
    @State private var manualOutput = ""
    @FocusState private var isTextEditorFocused: Bool
    
    var body: some View {
        NavigationStack {
            VStack(spacing: 10) {
                // 1. 引擎狀態列
                HStack(spacing: 8) {
                    Circle()
                        .fill(engine.isModelReady ? Color.green : Color.orange)
                        .frame(width: 9, height: 9)
                    Text(engine.statusText)
                        .font(.caption)
                        .foregroundColor(.secondary)
                        .lineLimit(1)
                    Spacer()
                    if !engine.isModelReady && !engine.isDownloading {
                        Button("下載模型") { engine.startDownload() }
                            .font(.caption.bold())
                            .buttonStyle(.borderedProminent)
                            .controlSize(.mini)
                    }
                    if engine.isProcessing {
                        Button("停止") { engine.resetProcessingState() }
                            .font(.caption2.bold())
                            .foregroundColor(.red)
                    }
                }
                .padding(.horizontal, 12)
                .padding(.vertical, 7)
                .background(Color(.secondarySystemBackground))
                .cornerRadius(10)
                
                if engine.isDownloading {
                    ProgressView(value: engine.downloadProgress)
                        .tint(.blue)
                }
                
                // 2. 場景語氣切換
                Picker("場景模式", selection: $selectedMode) {
                    ForEach(TranslateMode.allCases) { mode in
                        Text(mode.rawValue).tag(mode)
                    }
                }
                .pickerStyle(.segmented)
                
                // 3. 全局目標語言選擇（圖片 / 語音 / 文字 全部套用）
                HStack(spacing: 6) {
                    Text("翻成：")
                        .font(.caption.bold())
                        .foregroundColor(.secondary)
                    Picker("目標語言", selection: $targetLang) {
                        ForEach(TargetLanguage.allCases) { lang in
                            Text(lang.rawValue).tag(lang)
                        }
                    }
                    .pickerStyle(.segmented)
                }
                
                // 4. 三大功能分頁
                Picker("功能模式", selection: $activeTab) {
                    Label("圖片疊字", systemImage: "camera.viewfinder").tag(0)
                    Label("雙向語音", systemImage: "mic.fill").tag(1)
                    Label("文字輸入", systemImage: "keyboard").tag(2)
                }
                .pickerStyle(.segmented)
                
                // 分頁內容區
                if activeTab == 0 {
                    imageTranslationView
                } else if activeTab == 1 {
                    voiceTranslationView
                } else {
                    manualTextView
                }
            }
            .padding(.horizontal)
            .padding(.top, 4)
            .navigationTitle("極客離線翻譯機")
            .navigationBarTitleDisplayMode(.inline)
            .sheet(isPresented: $showCamera) {
                CameraPicker(image: $capturedImage)
            }
            .onChange(of: capturedImage) { newImg in
                if let newImg { processImageOCR(newImg) }
            }
            .onChange(of: selectedPhotoItem) { newItem in
                Task {
                    if let data = try? await newItem?.loadTransferable(type: Data.self),
                       let uiImg = UIImage(data: data)?.fixedOrientation() {
                        capturedImage = uiImg
                    }
                }
            }
        }
    }
    
    // MARK: - 分頁 1：拍照與相簿菜單覆蓋翻譯 + 匯出分享
    private var imageTranslationView: some View {
        ScrollView {
            VStack(spacing: 12) {
                HStack(spacing: 10) {
                    Button {
                        showCamera = true
                    } label: {
                        Label("拍照翻譯", systemImage: "camera.fill")
                            .font(.subheadline.bold())
                            .frame(maxWidth: .infinity)
                            .padding(.vertical, 11)
                            .background(Color.blue)
                            .foregroundColor(.white)
                            .cornerRadius(10)
                    }
                    
                    PhotosPicker(selection: $selectedPhotoItem, matching: .images) {
                        Label("相簿選圖", systemImage: "photo.on.rectangle")
                            .font(.subheadline.bold())
                            .frame(maxWidth: .infinity)
                            .padding(.vertical, 11)
                            .background(Color(.tertiarySystemBackground))
                            .foregroundColor(.primary)
                            .cornerRadius(10)
                    }
                }
                
                if !ocrStatus.isEmpty {
                    HStack {
                        if engine.isProcessing {
                            ProgressView().controlSize(.small)
                        }
                        Text(ocrStatus)
                            .font(.caption)
                            .foregroundColor(.blue)
                        Spacer()
                    }
                }
                
                if let img = capturedImage {
                    // 控制列：疊字開關 + 重翻 + 存相簿 + 分享圖片
                    HStack(spacing: 8) {
                        Toggle("覆蓋譯文", isOn: $showOverlay)
                            .labelsHidden()
                        Text("覆蓋譯文")
                            .font(.caption.bold())
                        
                        Spacer()
                        
                        Button {
                            runTranslationOnCurrentBlocks()
                        } label: {
                            Label("重翻", systemImage: "arrow.clockwise")
                                .font(.caption.bold())
                        }
                        .buttonStyle(.bordered)
                        .controlSize(.small)
                        .disabled(engine.isProcessing)
                        
                        if let readyImg = exportedImage {
                            Button {
                                UIImageWriteToSavedPhotosAlbum(readyImg, nil, nil, nil)
                                savedToast = true
                                DispatchQueue.main.asyncAfter(deadline: .now() + 2) { savedToast = false }
                            } label: {
                                Image(systemName: savedToast ? "checkmark" : "square.and.arrow.down")
                                    .font(.caption.bold())
                            }
                            .buttonStyle(.bordered)
                            .controlSize(.small)
                            
                            ShareLink(
                                item: Image(uiImage: readyImg),
                                preview: SharePreview("翻譯菜單", image: Image(uiImage: readyImg))
                            ) {
                                Label("分享", systemImage: "square.and.arrow.up")
                                    .font(.caption.bold())
                            }
                            .buttonStyle(.borderedProminent)
                            .controlSize(.small)
                        }
                    }
                    
                    // 顯示圖片（支援原圖與壓字圖即時切換）
                    Image(uiImage: (showOverlay ? (exportedImage ?? img) : img))
                        .resizable()
                        .scaledToFit()
                        .cornerRadius(12)
                        .overlay(
                            RoundedRectangle(cornerRadius: 12)
                                .stroke(Color.gray.opacity(0.3), lineWidth: 1)
                        )
                    
                    // 逐項對照清單
                    if !ocrBlocks.isEmpty {
                        VStack(alignment: .leading, spacing: 8) {
                            Text("逐項偵測與翻譯清單（共 \(ocrBlocks.count) 處）")
                                .font(.subheadline.bold())
                            ForEach(ocrBlocks) { block in
                                VStack(alignment: .leading, spacing: 3) {
                                    Text("[\(block.id)] \(block.originalText)")
                                        .font(.caption)
                                        .foregroundColor(.secondary)
                                    Text(block.translatedText.isEmpty ? "（翻譯中...）" : block.translatedText)
                                        .font(.subheadline.bold())
                                        .foregroundColor(block.translatedText.isEmpty ? .gray : .primary)
                                }
                                .padding(9)
                                .frame(maxWidth: .infinity, alignment: .leading)
                                .background(Color(.secondarySystemBackground))
                                .cornerRadius(8)
                            }
                        }
                    }
                } else {
                    VStack(spacing: 10) {
                        Image(systemName: "doc.text.viewfinder")
                            .font(.system(size: 44))
                            .foregroundColor(.secondary)
                        Text("支援日文、韓文、英文菜單與路標\n翻譯完成後可直接儲存或分享疊字圖片")
                            .font(.footnote)
                            .foregroundColor(.secondary)
                            .multilineTextAlignment(.center)
                    }
                    .frame(maxWidth: .infinity)
                    .padding(.vertical, 56)
                }
            }
        }
    }
    
    // MARK: - 分頁 2：雙向即時語音翻譯
    private var voiceTranslationView: some View {
        VStack(spacing: 14) {
            HStack {
                VStack(alignment: .leading, spacing: 4) {
                    Text("我說的語言")
                        .font(.caption)
                        .foregroundColor(.secondary)
                    Picker("語音來源", selection: $voiceSourceLang) {
                        ForEach(TargetLanguage.allCases) { lang in
                            Text(lang.rawValue).tag(lang)
                        }
                    }
                    .pickerStyle(.menu)
                    .padding(6)
                    .background(Color(.secondarySystemBackground))
                    .cornerRadius(8)
                }
                Spacer()
                Text("➔ 翻成 \(targetLang.rawValue)")
                    .font(.subheadline.bold())
                    .foregroundColor(.blue)
            }
            
            Button {
                if speech.isRecording {
                    speech.stopRecording(triggerCallback: true) {
                        triggerVoiceTranslation()
                    }
                } else {
                    voiceTranslated = ""
                    speech.startRecording(localeID: voiceSourceLang.speechLocale) {
                        triggerVoiceTranslation()
                    }
                }
            } label: {
                HStack(spacing: 10) {
                    Image(systemName: speech.isRecording ? "stop.circle.fill" : "mic.fill")
                        .font(.title2)
                    Text(speech.isRecording ? "停止並翻譯" : "點擊開始說話（\(voiceSourceLang.rawValue)）")
                        .font(.headline)
                }
                .frame(maxWidth: .infinity)
                .padding(.vertical, 16)
                .background(speech.isRecording ? Color.red : Color.blue)
                .foregroundColor(.white)
                .cornerRadius(14)
            }
            
            if !speech.errorMsg.isEmpty {
                Text(speech.errorMsg)
                    .font(.caption)
                    .foregroundColor(.red)
            }
            
            VStack(alignment: .leading, spacing: 6) {
                Text("語音辨識原文（\(voiceSourceLang.rawValue)）")
                    .font(.caption)
                    .foregroundColor(.secondary)
                ScrollView {
                    Text(speech.recognizedText.isEmpty ? "按下上方麥克風說話..." : speech.recognizedText)
                        .frame(maxWidth: .infinity, alignment: .leading)
                }
                .frame(height: 75)
                .padding(10)
                .background(Color(.secondarySystemBackground))
                .cornerRadius(10)
            }
            
            VStack(alignment: .leading, spacing: 6) {
                HStack {
                    Text("翻譯結果（\(targetLang.rawValue)）")
                        .font(.caption)
                        .foregroundColor(.secondary)
                    if engine.isProcessing { ProgressView().controlSize(.mini) }
                    Spacer()
                    if !voiceTranslated.isEmpty {
                        Button {
                            speech.speak(voiceTranslated, localeID: targetLang.speechLocale)
                        } label: {
                            Label("朗讀給對方聽", systemImage: "speaker.wave.2.fill")
                                .font(.caption.bold())
                        }
                        .buttonStyle(.borderedProminent)
                        .controlSize(.small)
                    }
                }
                ScrollView {
                    Text(voiceTranslated.isEmpty ? "翻譯結果將在此即時顯示..." : voiceTranslated)
                        .font(.title3.bold())
                        .frame(maxWidth: .infinity, alignment: .leading)
                }
                .frame(maxHeight: .infinity)
                .padding(10)
                .background(Color(.secondarySystemBackground))
                .cornerRadius(10)
            }
        }
    }
    
    // MARK: - 分頁 3：手動文字輸入（修正鍵盤遮擋與無反應問題）
    private var manualTextView: some View {
        ScrollView {
            VStack(spacing: 12) {
                TextEditor(text: $manualInput)
                    .focused($isTextEditorFocused)
                    .frame(height: 110)
                    .padding(8)
                    .background(Color(.secondarySystemBackground))
                    .cornerRadius(10)
                    .overlay(
                        RoundedRectangle(cornerRadius: 10)
                            .stroke(Color.gray.opacity(0.3), lineWidth: 1)
                    )
                
                Button {
                    // 1. 強制收起鍵盤，避免結果框被遮擋
                    isTextEditorFocused = false
                    UIApplication.shared.sendAction(#selector(UIResponder.resignFirstResponder), to: nil, from: nil, for: nil)
                    
                    // 2. 立即清空舊結果並顯示啟動提示
                    manualOutput = "⏳ 正在推論翻譯中..."
                    let inputCopy = manualInput
                    Task {
                        await engine.translateStream(text: inputCopy, target: targetLang, mode: selectedMode) { partial in
                            manualOutput = partial
                        }
                    }
                } label: {
                    HStack(spacing: 8) {
                        if engine.isProcessing {
                            ProgressView().tint(.white)
                        }
                        Text(engine.isProcessing ? "翻譯推論中..." : "離線秒翻（翻成 \(targetLang.rawValue)）")
                            .font(.headline)
                    }
                    .frame(maxWidth: .infinity)
                    .padding(.vertical, 12)
                    .background(manualInput.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ? Color.gray : Color.blue)
                    .foregroundColor(.white)
                    .cornerRadius(10)
                }
                .disabled(manualInput.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                
                // 結果顯示區
                VStack(alignment: .leading, spacing: 8) {
                    HStack {
                        Text("翻譯結果（\(targetLang.rawValue)）")
                            .font(.caption.bold())
                            .foregroundColor(.secondary)
                        Spacer()
                        if !manualOutput.isEmpty && !manualOutput.hasPrefix("⏳") {
                            Button {
                                UIPasteboard.general.string = manualOutput
                            } label: {
                                Label("複製", systemImage: "doc.on.doc")
                                    .font(.caption)
                            }
                            .buttonStyle(.bordered)
                            .controlSize(.mini)
                            
                            Button {
                                speech.speak(manualOutput, localeID: targetLang.speechLocale)
                            } label: {
                                Image(systemName: "speaker.wave.2.fill")
                                    .font(.caption)
                            }
                            .buttonStyle(.bordered)
                            .controlSize(.mini)
                        }
                    }
                    
                    Text(manualOutput.isEmpty ? "輸入文字後點擊上方藍色按鈕即可翻譯..." : manualOutput)
                        .font(.body)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .textSelection(.enabled)
                }
                .padding(12)
                .frame(minHeight: 120, alignment: .topLeading)
                .background(Color(.secondarySystemBackground))
                .cornerRadius(10)
            }
        }
    }
    
    // MARK: - 邏輯方法
    private func processImageOCR(_ image: UIImage) {
        guard let cgImage = image.cgImage else { return }
        ocrStatus = "正在執行 Apple Vision 離線文字辨識..."
        ocrBlocks = []
        exportedImage = image
        
        let request = VNRecognizeTextRequest { request, _ in
            guard let observations = request.results as? [VNRecognizedTextObservation] else { return }
            var detected: [OCRBlock] = []
            for (idx, obs) in observations.enumerated() {
                if let top = obs.topCandidates(1).first, !top.string.trimmingCharacters(in: .whitespaces).isEmpty {
                    detected.append(OCRBlock(id: idx + 1, originalText: top.string, translatedText: "", boundingBox: obs.boundingBox))
                }
            }
            Task { @MainActor in
                self.ocrBlocks = detected
                if detected.isEmpty {
                    self.ocrStatus = "未偵測到清晰文字，請靠近重新拍攝"
                } else {
                    self.runTranslationOnCurrentBlocks()
                }
            }
        }
        request.recognitionLevel = .accurate
        request.recognitionLanguages = ["ja-JP", "ko-KR", "en-US", "zh-Hant"]
        request.usesLanguageCorrection = true
        
        DispatchQueue.global(qos: .userInitiated).async {
            let handler = VNImageRequestHandler(cgImage: cgImage, options: [:])
            try? handler.perform([request])
        }
    }
    
    private func runTranslationOnCurrentBlocks() {
        guard !ocrBlocks.isEmpty, let baseImg = capturedImage else { return }
        ocrStatus = "正在將 \(ocrBlocks.count) 處文字翻成\(targetLang.rawValue)..."
        
        // 先清空舊譯文以便視覺回饋
        for i in ocrBlocks.indices {
            ocrBlocks[i].translatedText = ""
        }
        
        Task {
            let finalBlocks = await engine.translateOCRBlocks(ocrBlocks, target: targetLang, mode: selectedMode) { partialBlocks in
                self.ocrBlocks = partialBlocks
                self.exportedImage = baseImg.renderTranslatedOverlay(blocks: partialBlocks)
            }
            self.ocrBlocks = finalBlocks
            self.exportedImage = baseImg.renderTranslatedOverlay(blocks: finalBlocks)
            self.ocrStatus = "完成！可點擊「分享」或下載圖示保存圖片"
        }
    }
    
    private func triggerVoiceTranslation() {
        let spoken = speech.recognizedText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !spoken.isEmpty else { return }
        Task {
            await engine.translateStream(text: spoken, target: targetLang, mode: selectedMode) { partial in
                voiceTranslated = partial
            }
            speech.speak(voiceTranslated, localeID: targetLang.speechLocale)
        }
    }
}