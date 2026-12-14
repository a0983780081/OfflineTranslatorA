import SwiftUI
import UIKit
import PhotosUI
import Vision
import Speech
import AVFoundation
import NaturalLanguage
import Combine
import Translation
import LLM

// MARK: - 支援語言定義
enum AppLanguage: String, CaseIterable, Identifiable {
    case zhTW = "繁體中文"
    case ja = "日文"
    case ko = "韓文"
    case en = "英文"
    var id: String { rawValue }
    
    var localeLanguage: Locale.Language {
        switch self {
        case .zhTW: return Locale.Language(identifier: "zh-Hant")
        case .ja: return Locale.Language(identifier: "ja")
        case .ko: return Locale.Language(identifier: "ko")
        case .en: return Locale.Language(identifier: "en")
        }
    }
    
    var speechLocaleID: String {
        switch self {
        case .zhTW: return "zh-TW"
        case .ja: return "ja-JP"
        case .ko: return "ko-KR"
        case .en: return "en-US"
        }
    }
}

// MARK: - ANE 任務類型
enum ActiveANETask {
    case none
    case ocrBatch
    case voiceSingle
    case manualSingle
}

// MARK: - OCR 文字區塊
struct OCRBlock: Identifiable, Equatable {
    let id: Int
    let originalText: String
    var translatedText: String
    let boundingBox: CGRect
}

// MARK: - 第一層優化：居酒屋與餐飲機翻黑話修正器
struct CulinaryPostProcessor {
    static func polish(_ text: String, original: String, target: AppLanguage) -> String {
        guard target == .zhTW else { return text }
        var result = text
        
        let replacements: [(String, String)] = [
            ("生西克瓦薩酸", "鮮榨沖繩香檬沙瓦"),
            ("西克瓦薩酸", "沖繩香檬沙瓦"),
            ("西克瓦薩", "沖繩香檬"),
            ("生葡萄水果酸", "鮮榨葡萄柚沙瓦"),
            ("葡萄水果酸", "葡萄柚沙瓦"),
            ("葡萄柚酸", "葡萄柚沙瓦"),
            ("檸檬酸", "檸檬沙瓦"),
            ("親雞的三章魚", "山椒烤老母雞"),
            ("三章魚", "山椒"),
            ("親雞", "老母雞(有嚼勁)"),
            ("奶油可樂", "奶油可樂餅"),
            ("格林科洛克", "奶油可樂餅"),
            ("科洛克", "可樂餅"),
            ("蛤蜊的酒熱", "清酒蒸蛤蜊"),
            ("酒熱", "清酒蒸"),
            ("明大芝士", "明太子起司"),
            ("芝士", "起司"),
            ("相♥生", "契合度"),
            ("相生", "契合度"),
            ("軟骨唐揚", "炸雞軟骨"),
            ("若雞唐揚", "日式炸嫩雞"),
            ("唐揚", "日式炸雞"),
            ("刺身盛合", "綜合生魚片"),
            ("お通し", "餐前小菜(座位費)"),
            ("毛空的眼睛", "貓空之眼")
        ]
        
        for (bad, good) in replacements {
            result = result.replacingOccurrences(of: bad, with: good)
        }
        
        if original.contains("サワー") && result.hasSuffix("酸") {
            result = String(result.dropLast()) + "沙瓦"
        }
        return result
    }
}

// MARK: - 第二層引擎：離線 Qwen2.5-3B 極速單點解說與在地語氣潤飾
@MainActor
class OfflineLLMEngine: ObservableObject {
    @Published var isModelReady = false
    @Published var isDownloading = false
    @Published var downloadProgress: Double = 0.0
    @Published var statusText = "檢查 Qwen 3B 深度模型..."
    @Published var isGenerating = false
    
    private var bot: LLM?
    private var downloadTask: URLSessionDownloadTask?
    private var observation: NSKeyValueObservation?
    private var streamCancellable: AnyCancellable?
    private var currentGenID = UUID()
    
    private let modelFileName = "Qwen2.5-3B-Instruct-Q4_K_M.gguf"
    
    private var localModelURL: URL {
        FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
            .appendingPathComponent(modelFileName)
    }
    
    init() {
        checkAndLoadModel()
    }
    
    func checkAndLoadModel() {
        let pathURL = localModelURL
        if FileManager.default.fileExists(atPath: pathURL.path) {
            statusText = "載入 Qwen 3B 急速引擎中..."
            Task.detached(priority: .userInitiated) {
                let loadedBot = LLM(from: pathURL, template: .chatML(), temp: 0.1, maxTokenCount: 512)
                await MainActor.run {
                    self.bot = loadedBot
                    self.isModelReady = (loadedBot != nil)
                    self.statusText = loadedBot != nil ? "ANE + Qwen 3B 雙引擎就緒" : "Qwen 模型載入失敗，請重載"
                }
            }
        } else {
            isModelReady = false
            statusText = "ANE 秒翻就緒（可選載 Qwen 3B 單點解說）"
        }
    }
    
    func startDownload() {
        guard !isDownloading else { return }
        isDownloading = true
        downloadProgress = 0
        statusText = "下載 Qwen 3B 模型中 (1.93 GB)..."
        
        let url = URL(string: "https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/resolve/main/qwen2.5-3b-instruct-q4_k_m.gguf")!
        let task = URLSession.shared.downloadTask(with: url) { [weak self] tempURL, _, error in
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
                self?.statusText = String(format: "下載 Qwen 3B 中... %.1f%%", progress.fractionCompleted * 100)
            }
        }
        downloadTask = task
        task.resume()
    }
    
    func stopGeneration() {
        currentGenID = UUID()
        streamCancellable?.cancel()
        bot?.stop()
        isGenerating = false
    }
    
    func explainSingleBlock(_ block: OCRBlock, targetLang: AppLanguage, onStream: @escaping (String) -> Void) async {
        guard let bot else {
            onStream("⚠️ 尚未下載 Qwen 3B 模型，請點右上角按鈕在 Wi-Fi 下載。")
            return
        }
        
        let genID = UUID()
        currentGenID = genID
        streamCancellable?.cancel()
        if isGenerating {
            bot.stop()
            try? await Task.sleep(nanoseconds: 150_000_000)
        }
        guard currentGenID == genID else { return }
        
        isGenerating = true
        defer {
            if currentGenID == genID {
                isGenerating = false
                streamCancellable?.cancel()
            }
        }
        
        let sysPrompt = "用\(targetLang.rawValue)在60字內白話解釋此菜名/酒款(Proof除2為%)/告示段落，直接講重點無開場白。"
        bot.template = .chatML(sysPrompt)
        bot.history = []
        
        streamCancellable = bot.$output
            .receive(on: RunLoop.main)
            .sink { [weak self] partial in
                guard self?.currentGenID == genID else { return }
                let trimmed = partial.trimmingCharacters(in: .whitespacesAndNewlines)
                if !trimmed.isEmpty { onStream(trimmed) }
            }
        
        let query = "\(block.originalText) (\(block.translatedText))"
        var finalReply = await bot.getCompletion(from: bot.preprocess(query, []))
        var finalTrimmed = finalReply.trimmingCharacters(in: .whitespacesAndNewlines)
        
        if finalTrimmed.isEmpty && currentGenID == genID {
            try? await Task.sleep(nanoseconds: 150_000_000)
            guard currentGenID == genID else { return }
            finalReply = await bot.getCompletion(from: bot.preprocess(query, []))
            finalTrimmed = finalReply.trimmingCharacters(in: .whitespacesAndNewlines)
        }
        
        guard currentGenID == genID else { return }
        onStream(finalTrimmed.isEmpty ? "⚠️ 引擎忙碌中，請再點一次右側 AI 按鈕。" : finalTrimmed)
    }
    
    func translateNativeTone(text: String, targetLang: AppLanguage, onStream: @escaping (String) -> Void) async -> String {
        guard let bot else { return "" }
        let cleaned = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !cleaned.isEmpty else { return "" }
        
        let genID = UUID()
        currentGenID = genID
        streamCancellable?.cancel()
        if isGenerating {
            bot.stop()
            try? await Task.sleep(nanoseconds: 150_000_000)
        }
        guard currentGenID == genID else { return "" }
        
        isGenerating = true
        defer {
            if currentGenID == genID {
                isGenerating = false
                streamCancellable?.cancel()
            }
        }
        
        let sysPrompt = "去除口語贅字，直接翻成自然道地的\(targetLang.rawValue)口語，只輸出譯文，嚴禁解釋或引號。"
        bot.template = .chatML(sysPrompt)
        bot.history = []
        
        streamCancellable = bot.$output
            .receive(on: RunLoop.main)
            .sink { [weak self] partial in
                guard self?.currentGenID == genID else { return }
                let trimmed = partial.trimmingCharacters(in: .whitespacesAndNewlines)
                if !trimmed.isEmpty { onStream(trimmed) }
            }
        
        let finalReply = await bot.getCompletion(from: bot.preprocess(cleaned, []))
        let finalTrimmed = finalReply.trimmingCharacters(in: .whitespacesAndNewlines)
        if currentGenID == genID && !finalTrimmed.isEmpty {
            onStream(finalTrimmed)
        }
        return finalTrimmed
    }
}

// MARK: - 離線語音辨識與朗讀管理器
@MainActor
class SpeechManager: ObservableObject {
    @Published var isRecording = false
    @Published var recognizedText = ""
    @Published var errorMsg = ""
    @Published var activeSpeakingText = ""
    
    private var audioEngine = AVAudioEngine()
    private var recognitionRequest: SFSpeechAudioBufferRecognitionRequest?
    private var recognitionTask: SFSpeechRecognitionTask?
    private let synthesizer = AVSpeechSynthesizer()
    
    func startRecording(localeID: String, onFinalStop: @escaping (String) -> Void) {
        stopRecording(triggerCallback: false, onFinalStop: nil)
        if synthesizer.isSpeaking { synthesizer.stopSpeaking(at: .immediate) }
        errorMsg = ""
        recognizedText = ""
        
        guard let recognizer = SFSpeechRecognizer(locale: Locale(identifier: localeID)), recognizer.isAvailable else {
            errorMsg = "該語系離線語音不可用，請先於 iOS 設定的「鍵盤聽寫」下載語音包。"
            return
        }
        
        do {
            let session = AVAudioSession.sharedInstance()
            try session.setCategory(.playAndRecord, mode: .default, options: [.duckOthers, .defaultToSpeaker])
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
                        self.stopRecording(triggerCallback: true) {
                            onFinalStop(captured)
                        }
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
        
        try? AVAudioSession.sharedInstance().setCategory(.playback, mode: .default, options: [.duckOthers])
        try? AVAudioSession.sharedInstance().setActive(true)
        
        if triggerCallback && wasRecording {
            onFinalStop?()
        }
    }
    
    func speakAutoDetect(_ text: String) {
        let localeID = detectSpeechLocale(for: text)
        speak(text, localeID: localeID)
    }
    
    func detectSpeechLocale(for text: String) -> String {
        if text.range(of: #"\p{Hangul}"#, options: .regularExpression) != nil {
            return "ko-KR"
        }
        if text.range(of: #"[\p{Hiragana}\p{Katakana}]"#, options: .regularExpression) != nil {
            return "ja-JP"
        }
        if let lang = NLLanguageRecognizer.dominantLanguage(for: text) {
            switch lang {
            case .japanese: return "ja-JP"
            case .korean: return "ko-KR"
            case .english: return "en-US"
            case .traditionalChinese, .simplifiedChinese: return "zh-TW"
            default: break
            }
        }
        return "en-US"
    }
    
    func speak(_ text: String, localeID: String) {
        let cleaned = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !cleaned.isEmpty else { return }
        
        if isRecording {
            stopRecording(triggerCallback: false, onFinalStop: nil)
        }
        
        do {
            let session = AVAudioSession.sharedInstance()
            try session.setCategory(.playback, mode: .default, options: [.duckOthers])
            try session.setActive(true)
        } catch {
            errorMsg = "音訊輸出啟動失敗：\(error.localizedDescription)"
        }
        
        if synthesizer.isSpeaking {
            synthesizer.stopSpeaking(at: .immediate)
        }
        
        activeSpeakingText = cleaned
        let utterance = AVSpeechUtterance(string: cleaned)
        let langPrefix = String(localeID.prefix(2))
        utterance.voice = AVSpeechSynthesisVoice(language: localeID) ?? AVSpeechSynthesisVoice(language: langPrefix)
        utterance.rate = 0.46
        utterance.volume = 1.0
        synthesizer.speak(utterance)
    }
}

// MARK: - 原生相機包裝器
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
    func fixedOrientation() -> UIImage {
        if imageOrientation == .up { return self }
        UIGraphicsBeginImageContextWithOptions(size, false, scale)
        draw(in: CGRect(origin: .zero, size: size))
        let normalized = UIGraphicsGetImageFromCurrentImageContext() ?? self
        UIGraphicsEndImageContext()
        return normalized
    }
    
    func rotated(degrees: CGFloat) -> UIImage {
        let radians = degrees * .pi / 180.0
        var newSize = CGRect(origin: .zero, size: size)
            .applying(CGAffineTransform(rotationAngle: radians))
            .integral.size
        newSize.width = max(1, newSize.width)
        newSize.height = max(1, newSize.height)
        
        let format = UIGraphicsImageRendererFormat()
        format.scale = 1.0
        let renderer = UIGraphicsImageRenderer(size: newSize, format: format)
        return renderer.image { ctx in
            ctx.cgContext.translateBy(x: newSize.width / 2.0, y: newSize.height / 2.0)
            ctx.cgContext.rotate(by: radians)
            draw(in: CGRect(
                x: -size.width / 2.0,
                y: -size.height / 2.0,
                width: size.width,
                height: size.height
            ))
        }
    }
    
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
                
                let rectW = box.width * size.width
                let rectH = box.height * size.height
                let rectX = box.origin.x * size.width
                let rectY = (1.0 - box.origin.y - box.height) * size.height
                
                let padX = max(2.0, min(6.0, rectW * 0.025))
                let bgRect = CGRect(
                    x: max(0, rectX - padX),
                    y: max(0, rectY),
                    width: min(size.width - max(0, rectX - padX), rectW + padX * 2),
                    height: rectH
                )
                
                let path = UIBezierPath(roundedRect: bgRect, cornerRadius: max(2.0, min(8.0, min(rectW, rectH) * 0.12)))
                cgContext.setFillColor(UIColor.black.withAlphaComponent(0.88).cgColor)
                cgContext.addPath(path.cgPath)
                cgContext.fillPath()
                
                let innerW = max(10.0, bgRect.width - 6.0)
                let innerH = max(10.0, bgRect.height - 2.0)
                let isMultiLineBox = (rectH > size.height * 0.022 && displayStr.count > 12)
                
                let paragraphStyle = NSMutableParagraphStyle()
                paragraphStyle.alignment = isMultiLineBox ? .left : .center
                paragraphStyle.lineBreakMode = .byWordWrapping
                paragraphStyle.lineSpacing = isMultiLineBox ? max(2.0, size.height * 0.002) : 0.0
                
                let charCount = CGFloat(max(1, displayStr.count))
                let maxAllowedFont = max(48.0, size.height * 0.045)
                var fontSize: CGFloat
                if isMultiLineBox {
                    let areaEstimated = sqrt((innerW * innerH) / charCount) * 0.90
                    fontSize = min(max(13.0, areaEstimated), maxAllowedFont)
                } else {
                    fontSize = max(11.0, min(rectH * 0.78, maxAllowedFont))
                }
                
                var attrs: [NSAttributedString.Key: Any] = [
                    .font: UIFont.boldSystemFont(ofSize: fontSize),
                    .foregroundColor: UIColor.white,
                    .paragraphStyle: paragraphStyle
                ]
                
                let nsStr = displayStr as NSString
                var bounding = nsStr.boundingRect(
                    with: CGSize(width: innerW, height: .greatestFiniteMagnitude),
                    options: [.usesLineFragmentOrigin, .usesFontLeading],
                    attributes: attrs,
                    context: nil
                )
                
                while (bounding.height > innerH || (!isMultiLineBox && bounding.width > innerW)) && fontSize > 9.5 {
                    fontSize -= max(1.0, fontSize * 0.06)
                    attrs[.font] = UIFont.boldSystemFont(ofSize: fontSize)
                    bounding = nsStr.boundingRect(
                        with: CGSize(width: innerW, height: .greatestFiniteMagnitude),
                        options: [.usesLineFragmentOrigin, .usesFontLeading],
                        attributes: attrs,
                        context: nil
                    )
                }
                
                let drawHeight = min(innerH, ceil(bounding.height))
                let textRect = CGRect(
                    x: bgRect.origin.x + 3.0,
                    y: bgRect.origin.y + max(1.0, (bgRect.height - drawHeight) / 2.0),
                    width: innerW,
                    height: drawHeight
                )
                nsStr.draw(with: textRect, options: [.usesLineFragmentOrigin, .usesFontLeading], attributes: attrs, context: nil)
            }
        }
    }
}

// MARK: - 主畫面
struct ContentView: View {
    @StateObject private var llmEngine = OfflineLLMEngine()
    @StateObject private var speech = SpeechManager()
    
    @State private var targetLang: AppLanguage = .zhTW
    @State private var activeTab = 0
    @State private var isANETranslating = false
    @State private var enableNativeTonePolish = true
    
    // Apple ANE 設定
    @State private var translationConfig: TranslationSession.Configuration?
    @State private var pendingANETask: ActiveANETask = .none
    
    // 圖片 OCR 與單點即問狀態
    @State private var selectedPhotoItem: PhotosPickerItem?
    @State private var capturedImage: UIImage?
    @State private var exportedImage: UIImage?
    @State private var showCamera = false
    @State private var ocrBlocks: [OCRBlock] = []
    @State private var showOverlay = true
    @State private var ocrStatus = ""
    @State private var savedToast = false
    @State private var copiedAllToast = false
    @State private var copiedBlockID: Int?
    @State private var skipNextImageChange = false
    @State private var selectedBlockID: Int?
    @State private var blockExplanations: [Int: String] = [:]
    
    // 語音狀態
    @State private var voiceSourceLang: AppLanguage = .zhTW
    @State private var voiceTranslated = ""
    
    // 文字輸入狀態
    @State private var manualInput = ""
    @State private var manualOutput = ""
    @FocusState private var isTextEditorFocused: Bool
    
    var body: some View {
        NavigationStack {
            VStack(spacing: 10) {
                // 1. 雙引擎狀態列
                HStack(spacing: 8) {
                    Circle()
                        .fill(llmEngine.isModelReady ? Color.green : Color.blue)
                        .frame(width: 9, height: 9)
                    Text(llmEngine.statusText)
                        .font(.caption.bold())
                        .foregroundColor(.secondary)
                        .lineLimit(1)
                    Spacer()
                    if !llmEngine.isModelReady && !llmEngine.isDownloading {
                        Button("下載深度模型") { llmEngine.startDownload() }
                            .font(.caption2.bold())
                            .buttonStyle(.borderedProminent)
                            .controlSize(.mini)
                    }
                    if llmEngine.isGenerating {
                        Button("停止") { llmEngine.stopGeneration() }
                            .font(.caption2.bold())
                            .foregroundColor(.red)
                    }
                }
                .padding(.horizontal, 12)
                .padding(.vertical, 7)
                .background(Color(.secondarySystemBackground))
                .cornerRadius(10)
                
                if llmEngine.isDownloading {
                    ProgressView(value: llmEngine.downloadProgress)
                        .tint(.blue)
                }
                
                // 2. 全局目標語言選擇
                HStack(spacing: 6) {
                    Text("翻成：")
                        .font(.caption.bold())
                        .foregroundColor(.secondary)
                    Picker("目標語言", selection: $targetLang) {
                        ForEach(AppLanguage.allCases) { lang in
                            Text(lang.rawValue).tag(lang)
                        }
                    }
                    .pickerStyle(.segmented)
                }
                
                // 3. 三大功能分頁
                Picker("功能模式", selection: $activeTab) {
                    Label("圖片菜單", systemImage: "camera.viewfinder").tag(0)
                    Label("雙向語音", systemImage: "mic.fill").tag(1)
                    Label("文字輸入", systemImage: "keyboard").tag(2)
                }
                .pickerStyle(.segmented)
                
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
            .onChange(of: capturedImage) { _, newImg in
                if skipNextImageChange {
                    skipNextImageChange = false
                    return
                }
                if let newImg { processImageOCR(newImg, allowRotateRetry: true) }
            }
            .onChange(of: selectedPhotoItem) { _, newItem in
                Task {
                    if let data = try? await newItem?.loadTransferable(type: Data.self),
                       let uiImg = UIImage(data: data)?.fixedOrientation() {
                        capturedImage = uiImg
                    }
                }
            }
            .translationTask(translationConfig) { session in
                await executeANETranslation(using: session)
            }
        }
    }
    
    // MARK: - 分頁 1：ANE 段落合併秒翻 + 原文複製 + 發音播放 + 單點即問 AI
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
                        if isANETranslating { ProgressView().controlSize(.small) }
                        Text(ocrStatus)
                            .font(.caption)
                            .foregroundColor(.blue)
                        Spacer()
                    }
                }
                
                if let img = capturedImage {
                    HStack(spacing: 8) {
                        Toggle("覆蓋譯文", isOn: $showOverlay)
                            .labelsHidden()
                        Text("疊字")
                            .font(.caption.bold())
                        
                        Spacer()
                        
                        Button {
                            let rotated = img.rotated(degrees: 90)
                            skipNextImageChange = true
                            capturedImage = rotated
                            processImageOCR(rotated, allowRotateRetry: false)
                        } label: {
                            Image(systemName: "rotate.right")
                                .font(.caption.bold())
                        }
                        .buttonStyle(.bordered)
                        .controlSize(.small)
                        
                        Button {
                            let flipped = img.rotated(degrees: 180)
                            skipNextImageChange = true
                            capturedImage = flipped
                            processImageOCR(flipped, allowRotateRetry: false)
                        } label: {
                            Image(systemName: "arrow.up.arrow.down")
                                .font(.caption.bold())
                        }
                        .buttonStyle(.bordered)
                        .controlSize(.small)
                        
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
                                preview: SharePreview("翻譯圖片", image: Image(uiImage: readyImg))
                            ) {
                                Image(systemName: "square.and.arrow.up")
                                    .font(.caption.bold())
                            }
                            .buttonStyle(.bordered)
                            .controlSize(.small)
                        }
                    }
                    
                    Image(uiImage: (showOverlay ? (exportedImage ?? img) : img))
                        .resizable()
                        .scaledToFit()
                        .cornerRadius(12)
                        .overlay(
                            RoundedRectangle(cornerRadius: 12)
                                .stroke(Color.gray.opacity(0.3), lineWidth: 1)
                        )
                    
                    if !ocrBlocks.isEmpty {
                        VStack(alignment: .leading, spacing: 8) {
                            HStack {
                                Text("段落合併清單（共 \(ocrBlocks.count) 段）")
                                    .font(.subheadline.bold())
                                Spacer()
                                Button {
                                    let allOriginal = ocrBlocks.map { $0.originalText }.joined(separator: "\n")
                                    UIPasteboard.general.string = allOriginal
                                    copiedAllToast = true
                                    DispatchQueue.main.asyncAfter(deadline: .now() + 2) { copiedAllToast = false }
                                } label: {
                                    Label(copiedAllToast ? "已複製全部" : "複製全部原文", systemImage: copiedAllToast ? "checkmark" : "doc.on.doc")
                                        .font(.caption2.bold())
                                }
                                .buttonStyle(.bordered)
                                .controlSize(.mini)
                            }
                            
                            ForEach(ocrBlocks) { block in
                                VStack(alignment: .leading, spacing: 6) {
                                    HStack(alignment: .top, spacing: 6) {
                                        VStack(alignment: .leading, spacing: 4) {
                                            Text("[\(block.id)] \(block.originalText)")
                                                .font(.caption)
                                                .foregroundColor(.secondary)
                                                .textSelection(.enabled)
                                            Text(block.translatedText.isEmpty ? "（翻譯中...）" : block.translatedText)
                                                .font(.subheadline.bold())
                                                .foregroundColor(block.translatedText.isEmpty ? .gray : .primary)
                                                .textSelection(.enabled)
                                        }
                                        .frame(maxWidth: .infinity, alignment: .leading)
                                        
                                        VStack(spacing: 6) {
                                            HStack(spacing: 4) {
                                                // 複製該段原文外文
                                                Button {
                                                    UIPasteboard.general.string = block.originalText
                                                    copiedBlockID = block.id
                                                    DispatchQueue.main.asyncAfter(deadline: .now() + 1.5) {
                                                        if copiedBlockID == block.id { copiedBlockID = nil }
                                                    }
                                                } label: {
                                                    Image(systemName: copiedBlockID == block.id ? "checkmark" : "doc.on.doc")
                                                        .font(.caption2.bold())
                                                }
                                                .buttonStyle(.bordered)
                                                .controlSize(.mini)
                                                
                                                // 播放該段原文發音
                                                Button {
                                                    speech.speakAutoDetect(block.originalText)
                                                } label: {
                                                    Image(systemName: "speaker.wave.2.fill")
                                                        .font(.caption2.bold())
                                                }
                                                .buttonStyle(.bordered)
                                                .tint(.blue)
                                                .controlSize(.mini)
                                            }
                                            
                                            // 單點即問 AI
                                            Button {
                                                askAIForBlock(block)
                                            } label: {
                                                HStack(spacing: 2) {
                                                    if selectedBlockID == block.id && llmEngine.isGenerating {
                                                        ProgressView().controlSize(.mini)
                                                    } else {
                                                        Image(systemName: "sparkles")
                                                    }
                                                    Text("AI 解說")
                                                }
                                                .font(.caption2.bold())
                                            }
                                            .buttonStyle(.bordered)
                                            .tint(.purple)
                                            .controlSize(.mini)
                                        }
                                    }
                                    
                                    if let explanation = blockExplanations[block.id] {
                                        Text(explanation)
                                            .font(.footnote)
                                            .lineSpacing(3)
                                            .padding(9)
                                            .frame(maxWidth: .infinity, alignment: .leading)
                                            .background(Color.purple.opacity(0.1))
                                            .cornerRadius(8)
                                            .textSelection(.enabled)
                                    }
                                }
                                .padding(10)
                                .frame(maxWidth: .infinity, alignment: .leading)
                                .background(Color(.secondarySystemBackground))
                                .cornerRadius(9)
                            }
                        }
                    }
                } else {
                    VStack(spacing: 10) {
                        Image(systemName: "doc.text.viewfinder")
                            .font(.system(size: 44))
                            .foregroundColor(.secondary)
                        Text("支援長段落自動合併整句翻譯・日文直排與低對比文字增強偵測\n每段皆可一鍵複製原文、聽發音或呼喚 AI 白話解說")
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
    
    private func askAIForBlock(_ block: OCRBlock) {
        selectedBlockID = block.id
        blockExplanations[block.id] = "🧠 正在解讀此段..."
        Task {
            await llmEngine.explainSingleBlock(block, targetLang: targetLang) { streamText in
                blockExplanations[block.id] = streamText
            }
        }
    }
    
    // MARK: - 分頁 2：雙向即時語音翻譯
    private var voiceTranslationView: some View {
        VStack(spacing: 12) {
            HStack {
                VStack(alignment: .leading, spacing: 4) {
                    Text("我說的語言")
                        .font(.caption)
                        .foregroundColor(.secondary)
                    Picker("語音來源", selection: $voiceSourceLang) {
                        ForEach(AppLanguage.allCases) { lang in
                            Text(lang.rawValue).tag(lang)
                        }
                    }
                    .pickerStyle(.menu)
                    .padding(6)
                    .background(Color(.secondarySystemBackground))
                    .cornerRadius(8)
                }
                Spacer()
                
                VStack(alignment: .trailing, spacing: 4) {
                    Toggle("在地自然語氣潤飾", isOn: $enableNativeTonePolish)
                        .font(.caption.bold())
                        .tint(.purple)
                    Text(llmEngine.isModelReady ? "自動去除結巴贅字・重組成母語文法" : "需載入 Qwen 模型以啟用潤飾")
                        .font(.caption2)
                        .foregroundColor(.secondary)
                }
            }
            
            Button {
                if speech.isRecording {
                    speech.stopRecording(triggerCallback: true) {
                        triggerANE(task: .voiceSingle)
                    }
                } else {
                    voiceTranslated = ""
                    speech.startRecording(localeID: voiceSourceLang.speechLocaleID) { _ in
                        triggerANE(task: .voiceSingle)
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
                .padding(.vertical, 15)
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
                .frame(height: 70)
                .padding(10)
                .background(Color(.secondarySystemBackground))
                .cornerRadius(10)
            }
            
            VStack(alignment: .leading, spacing: 6) {
                HStack {
                    Text("翻譯結果（\(targetLang.rawValue)）")
                        .font(.caption)
                        .foregroundColor(.secondary)
                    if isANETranslating || llmEngine.isGenerating {
                        ProgressView().controlSize(.mini)
                    }
                    Spacer()
                    if !voiceTranslated.isEmpty {
                        Button {
                            speech.speak(voiceTranslated, localeID: targetLang.speechLocaleID)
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
    
    // MARK: - 分頁 3：手動文字輸入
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
                
                HStack(spacing: 10) {
                    Button {
                        isTextEditorFocused = false
                        UIApplication.shared.sendAction(#selector(UIResponder.resignFirstResponder), to: nil, from: nil, for: nil)
                        triggerANE(task: .manualSingle)
                    } label: {
                        HStack(spacing: 6) {
                            if isANETranslating { ProgressView().tint(.white) }
                            Text("ANE 0.2秒直譯")
                                .font(.subheadline.bold())
                        }
                        .frame(maxWidth: .infinity)
                        .padding(.vertical, 12)
                        .background(manualInput.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ? Color.gray : Color.blue)
                        .foregroundColor(.white)
                        .cornerRadius(10)
                    }
                    .disabled(manualInput.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || isANETranslating)
                    
                    Button {
                        isTextEditorFocused = false
                        UIApplication.shared.sendAction(#selector(UIResponder.resignFirstResponder), to: nil, from: nil, for: nil)
                        manualOutput = "🧠 正在轉換為道地母語者語氣..."
                        let inputCopy = manualInput
                        Task {
                            _ = await llmEngine.translateNativeTone(text: inputCopy, targetLang: targetLang) { streamText in
                                manualOutput = streamText
                            }
                        }
                    } label: {
                        HStack(spacing: 6) {
                            Image(systemName: "sparkles")
                            Text("在地自然語氣翻譯")
                                .font(.subheadline.bold())
                        }
                        .frame(maxWidth: .infinity)
                        .padding(.vertical, 12)
                        .background(manualInput.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ? Color.gray : Color.purple)
                        .foregroundColor(.white)
                        .cornerRadius(10)
                    }
                    .disabled(manualInput.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || llmEngine.isGenerating)
                }
                
                VStack(alignment: .leading, spacing: 8) {
                    HStack {
                        Text("翻譯結果（\(targetLang.rawValue)）")
                            .font(.caption.bold())
                            .foregroundColor(.secondary)
                        Spacer()
                        if !manualOutput.isEmpty && !manualOutput.hasPrefix("🧠") {
                            Button {
                                UIPasteboard.general.string = manualOutput
                            } label: {
                                Label("複製", systemImage: "doc.on.doc")
                                    .font(.caption)
                            }
                            .buttonStyle(.bordered)
                            .controlSize(.mini)
                            
                            Button {
                                speech.speak(manualOutput, localeID: targetLang.speechLocaleID)
                            } label: {
                                Image(systemName: "speaker.wave.2.fill")
                                    .font(.caption)
                            }
                            .buttonStyle(.bordered)
                            .controlSize(.mini)
                        }
                    }
                    
                    Text(manualOutput.isEmpty ? "輸入文字後可選「ANE 直譯」或「在地自然語氣翻譯」..." : manualOutput)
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
    
    // MARK: - 觸發與執行 Apple ANE + 語氣潤飾管線
    private func triggerANE(task: ActiveANETask) {
        pendingANETask = task
        let target = targetLang.localeLanguage
        if translationConfig?.target == target {
            translationConfig?.invalidate()
        } else {
            translationConfig = TranslationSession.Configuration(source: nil, target: target)
        }
    }
    
    private func executeANETranslation(using session: TranslationSession) async {
        let taskToRun = pendingANETask
        guard taskToRun != .none else { return }
        pendingANETask = .none
        isANETranslating = true
        defer { isANETranslating = false }
        
        do {
            switch taskToRun {
            case .ocrBatch:
                guard !ocrBlocks.isEmpty, let baseImg = capturedImage else { return }
                let startTime = CFAbsoluteTimeGetCurrent()
                ocrStatus = "ANE 正在翻譯 \(ocrBlocks.count) 個完整段落..."
                
                var updated = ocrBlocks
                var requests: [TranslationSession.Request] = []
                
                for i in updated.indices {
                    let raw = updated[i].originalText.trimmingCharacters(in: .whitespaces)
                    if raw.range(of: #"^[0-9,.\s/]+[円원元¥$]?$"#, options: .regularExpression) != nil {
                        updated[i].translatedText = raw
                    } else {
                        requests.append(TranslationSession.Request(sourceText: raw, clientIdentifier: "\(updated[i].id)"))
                    }
                }
                
                if !requests.isEmpty {
                    let responses = try await session.translations(from: requests)
                    var map: [Int: String] = [:]
                    for res in responses {
                        if let idStr = res.clientIdentifier, let idNum = Int(idStr) {
                            map[idNum] = res.targetText
                        }
                    }
                    for i in updated.indices {
                        if let rawTr = map[updated[i].id] {
                            updated[i].translatedText = CulinaryPostProcessor.polish(
                                rawTr,
                                original: updated[i].originalText,
                                target: targetLang
                            )
                        }
                    }
                }
                
                ocrBlocks = updated
                exportedImage = baseImg.renderTranslatedOverlay(blocks: updated)
                let elapsed = CFAbsoluteTimeGetCurrent() - startTime
                ocrStatus = String(format: "完成（%.2f 秒）！已合併長段落，可複製原文或問 AI", elapsed)
                
            case .voiceSingle:
                let spoken = speech.recognizedText.trimmingCharacters(in: .whitespacesAndNewlines)
                guard !spoken.isEmpty else { return }
                
                let response = try await session.translate(spoken)
                let instantDraft = CulinaryPostProcessor.polish(response.targetText, original: spoken, target: targetLang)
                voiceTranslated = instantDraft
                
                if enableNativeTonePolish && llmEngine.isModelReady {
                    let nativePolished = await llmEngine.translateNativeTone(text: spoken, targetLang: targetLang) { partial in
                        voiceTranslated = partial
                    }
                    let finalSpeakText = nativePolished.isEmpty ? instantDraft : nativePolished
                    voiceTranslated = finalSpeakText
                    speech.speak(finalSpeakText, localeID: targetLang.speechLocaleID)
                } else {
                    speech.speak(instantDraft, localeID: targetLang.speechLocaleID)
                }
                
            case .manualSingle:
                let input = manualInput.trimmingCharacters(in: .whitespacesAndNewlines)
                guard !input.isEmpty else { return }
                let response = try await session.translate(input)
                manualOutput = CulinaryPostProcessor.polish(response.targetText, original: input, target: targetLang)
                
            case .none:
                break
            }
        } catch {
            let errMsg = "ANE 提示：\(error.localizedDescription)"
            if taskToRun == .ocrBatch { ocrStatus = errMsg }
            else if taskToRun == .voiceSingle { voiceTranslated = errMsg }
            else if taskToRun == .manualSingle { manualOutput = errMsg }
        }
    }
    
    // MARK: - Apple Vision OCR 辨識（智慧橫排段落合併 ＋ 日文直排與低對比小字強化）
    private func processImageOCR(_ image: UIImage, allowRotateRetry: Bool) {
        guard let rawCG = image.cgImage else { return }
        ocrStatus = allowRotateRetry ? "正在執行高精度段落與直排偵測..." : "已旋轉畫面，正在重新辨識..."
        ocrBlocks = []
        blockExplanations = [:]
        selectedBlockID = nil
        exportedImage = image
        
        let request = VNRecognizeTextRequest { request, _ in
            guard let observations = request.results as? [VNRecognizedTextObservation] else { return }
            
            var rawItems: [(text: String, box: CGRect, isVertical: Bool)] = []
            for obs in observations {
                // 放寬信心度至 0.22 搶救木匾與右側直排小字，並過濾純無意義標點碎片
                guard obs.confidence >= 0.22, let top = obs.topCandidates(1).first else { continue }
                let str = top.string.trimmingCharacters(in: .whitespacesAndNewlines)
                guard str.count >= 2 || str.range(of: #"[A-Za-z0-9\p{Han}\p{Hiragana}\p{Katakana}\p{Hangul}]"#, options: .regularExpression) != nil else { continue }
                
                let box = obs.boundingBox
                // 放寬直排判斷（高 > 寬 * 1.18 且 >= 2 字，涵蓋「営業中」等短直排看板）
                let isVert = box.height > box.width * 1.18 && str.count >= 2
                rawItems.append((str, box, isVert))
            }
            
            if rawItems.count < 2 && allowRotateRetry {
                Task { @MainActor in
                    let flipped = image.rotated(degrees: 180)
                    self.skipNextImageChange = true
                    self.capturedImage = flipped
                    self.processImageOCR(flipped, allowRotateRetry: false)
                }
                return
            }
            
            // 1. 直排文字由右至左、由上至下合併同一欄
            let verticalItems = rawItems.filter { $0.isVertical }.sorted {
                if abs($0.box.midX - $1.box.midX) > 0.03 {
                    return $0.box.maxX > $1.box.maxX
                }
                return $0.box.maxY > $1.box.maxY
            }
            
            var mergedVertical: [(text: String, box: CGRect)] = []
            for item in verticalItems {
                if let lastIdx = mergedVertical.indices.last {
                    let prev = mergedVertical[lastIdx]
                    let horizontalGap = prev.box.minX - item.box.maxX
                    let yOverlap = min(prev.box.maxY, item.box.maxY) - max(prev.box.minY, item.box.minY)
                    let minH = min(prev.box.height, item.box.height)
                    // 同一欄上下接續或緊鄰右至左換行（僅在兩者皆為長句時合併，避免把獨立菜單菜名黏成一坨）
                    if horizontalGap < 0.025 && horizontalGap > -0.015 && yOverlap > minH * 0.6 && prev.text.count >= 6 && item.text.count >= 6 {
                        mergedVertical[lastIdx] = (prev.text + item.text, prev.box.union(item.box))
                        continue
                    }
                }
                mergedVertical.append((item.text, item.box))
            }
            
            // 2. 橫排文字由上至下排序，並將同一欄內的連續多行自動合併成完整句子/段落
            let horizontalItems = rawItems.filter { !$0.isVertical }.sorted {
                if abs($0.box.midY - $1.box.midY) > 0.012 {
                    return $0.box.maxY > $1.box.maxY
                }
                return $0.box.minX < $1.box.minX
            }
            
            var mergedHorizontal: [(text: String, box: CGRect)] = []
            for item in horizontalItems {
                if let lastIdx = mergedHorizontal.indices.last {
                    let prev = mergedHorizontal[lastIdx]
                    // Vision 座標原點在左下角，prev 在上方故 prev.minY >= item.maxY
                    let verticalGap = prev.box.minY - item.box.maxY
                    let maxLineH = max(prev.box.height, item.box.height)
                    let leftAligned = abs(prev.box.minX - item.box.minX) < 0.045
                    let xOverlap = min(prev.box.maxX, item.box.maxX) - max(prev.box.minX, item.box.minX)
                    let sameColumn = leftAligned || (xOverlap > min(prev.box.width, item.box.width) * 0.55)
                    
                    // 判斷是否遇到新的條列項（例如 "1.", "2.", "10.", "•"）或獨立短標籤
                    let startsNewBullet = item.text.range(of: #"^([0-9]{1,2}[\.\)\、]|[•・\-])\s*"#, options: .regularExpression) != nil
                    let prevIsShortTitle = prev.text.count <= 14 && !prev.text.contains(" ")
                    
                    // 只要在同一欄、行距緊密（< 0.9 倍行高）、且不是新條列開頭，就合併為完整段落！
                    if sameColumn && verticalGap > -maxLineH * 0.35 && verticalGap < maxLineH * 0.90 && !startsNewBullet && !prevIsShortTitle {
                        let sep = Self.needsSpaceBetween(prev.text, item.text) ? " " : ""
                        mergedHorizontal[lastIdx] = (prev.text + sep + item.text, prev.box.union(item.box))
                        continue
                    }
                }
                mergedHorizontal.append((item.text, item.box))
            }
            
            var detected: [OCRBlock] = []
            var counter = 1
            for h in mergedHorizontal {
                detected.append(OCRBlock(id: counter, originalText: h.text, translatedText: "", boundingBox: h.box))
                counter += 1
            }
            for v in mergedVertical {
                detected.append(OCRBlock(id: counter, originalText: v.text, translatedText: "", boundingBox: v.box))
                counter += 1
            }
            
            Task { @MainActor in
                self.ocrBlocks = detected
                if detected.isEmpty {
                    self.ocrStatus = "未偵測到清晰文字，可點上方「↻」旋轉 90° 或「↕」翻轉 180°"
                } else {
                    self.triggerANE(task: .ocrBatch)
                }
            }
        }
        
        if #available(iOS 16.0, *) {
            request.revision = VNRecognizeTextRequestRevision3
            request.automaticallyDetectsLanguage = true
        }
        request.recognitionLevel = .accurate
        request.recognitionLanguages = ["ja-JP", "zh-Hant", "en-US", "ko-KR"]
        request.usesLanguageCorrection = true
        request.minimumTextHeight = 0.0025
        
        DispatchQueue.global(qos: .userInitiated).async {
            let handler = VNImageRequestHandler(cgImage: rawCG, options: [:])
            try? handler.perform([request])
        }
    }
    
    /// 英文/數字接續時補空格，中日韓文字接續時直接相連
    private static func needsSpaceBetween(_ a: String, _ b: String) -> Bool {
        guard let lastChar = a.last, let firstChar = b.first else { return false }
        return lastChar.isASCII && firstChar.isASCII
    }
}