import SwiftUI
import UIKit
import CoreImage
import PhotosUI
import Vision
import Speech
import AVFoundation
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
            ("お通し", "餐前小菜(座位費)")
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

// MARK: - 第二層引擎：離線 Qwen2.5-3B 菜單/酒單消化與在地語氣潤飾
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
        let pathURL = localModelURL
        if FileManager.default.fileExists(atPath: pathURL.path) {
            statusText = "載入 Qwen 3B 深度引擎中..."
            Task.detached(priority: .userInitiated) {
                let loadedBot = LLM(from: pathURL, template: .chatML(), temp: 0.25, maxTokenCount: 2048)
                await MainActor.run {
                    self.bot = loadedBot
                    self.isModelReady = (loadedBot != nil)
                    self.statusText = loadedBot != nil ? "ANE + Qwen 3B 雙引擎就緒" : "Qwen 模型載入失敗，請重載"
                }
            }
        } else {
            isModelReady = false
            statusText = "ANE 秒翻就緒（可選載 Qwen 3B 深度解讀）"
        }
    }
    
    func startDownload() {
        guard !isDownloading else { return }
        isDownloading = true
        downloadProgress = 0
        statusText = "下載 Qwen 3B 模型中 (1.93 GB)..."
        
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
                self?.statusText = String(format: "下載 Qwen 3B 中... %.1f%%", progress.fractionCompleted * 100)
            }
        }
        downloadTask = task
        task.resume()
    }
    
    func stopGeneration() {
        streamCancellable?.cancel()
        bot?.stop()
        isGenerating = false
    }
    
    /// 消化菜單、酒單或碑文 OCR 原文（自動過濾純價格碎片防止 Prefill 塞車）
    func digestMenu(blocks: [OCRBlock], targetLang: AppLanguage, onStream: @escaping (String) -> Void) async {
        guard let bot else {
            onStream("⚠️ 尚未下載 Qwen 3B 深度模型，請點擊上方「下載深度模型」按鈕。")
            return
        }
        
        // 過濾掉獨立的純數字、價格 ($18)、容量 (1oz / 1.5oz) 等噪音碎片，避免 70+ 行塞爆 3B 模型上下文
        let meaningfulLines = blocks
            .map { $0.originalText.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { line in
                guard line.count >= 2 else { return false }
                let isPurePriceOrVol = line.range(
                    of: #"^[\$¥€₩£]?\s*[0-9]+(\.[0-9]+)?\s*(oz|ml|cl|円|원|元|\*)?$"#,
                    options: [.regularExpression, .caseInsensitive]
                ) != nil
                return !isPurePriceOrVol
            }
        
        // 限制最多前 42 條核心項目，確保 Prefill 在 2 秒內完成並快速吐字
        let cappedLines = Array(meaningfulLines.prefix(42))
        let rawMenuLines = cappedLines.joined(separator: "\n")
        guard !rawMenuLines.isEmpty else {
            onStream("⚠️ 圖片中未擷取到足夠的文字描述供 AI 解讀。")
            return
        }
        
        streamCancellable?.cancel()
        isGenerating = true
        onStream("🧠 已精簡 \(cappedLines.count) 條重點，正在生成白話解讀...")
        
        defer {
            isGenerating = false
            streamCancellable?.cancel()
        }
        
        let sysPrompt = """
        你是精通各國料理、威士忌烈酒與在地文化的台灣嚮導。
        請閱讀這份 OCR 文字，用自然流暢的「\(targetLang.rawValue)」整理成台灣人一看就懂的重點指南。
        規則：
        1. 若是酒單（如威士忌 Single Barrel 單桶、Proof 酒精度請除以2換算%），條列「• 【酒款/分類】酒精度與風格特色白話說明」。
        2. 若是菜單，條列「• 【台灣道地菜名】食材、料理方式與口感說明」。
        3. 若是景點碑文或告示牌，整理為通順的繁體中文重點摘要。
        4. 直接輸出精簡條列結果，不要寫開場白或廢話。
        """
        bot.template = .chatML(sysPrompt)
        bot.history = []
        
        streamCancellable = bot.$output
            .receive(on: RunLoop.main)
            .sink { partial in
                let trimmed = partial.trimmingCharacters(in: .whitespacesAndNewlines)
                if !trimmed.isEmpty {
                    onStream(trimmed)
                }
            }
        
        let formatted = bot.preprocess(rawMenuLines, [])
        let finalReply = await bot.getCompletion(from: formatted)
        let finalTrimmed = finalReply.trimmingCharacters(in: .whitespacesAndNewlines)
        onStream(finalTrimmed.isEmpty ? "（模型未回傳內容，請點右上角「停止」後再試一次）" : finalTrimmed)
    }
    
    /// 將口語或文字重寫為「道地母語者實際會說的自然文法」，自動濾除結巴與口語贅字
    func translateNativeTone(text: String, targetLang: AppLanguage, onStream: @escaping (String) -> Void) async -> String {
        guard let bot else { return "" }
        let cleaned = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !cleaned.isEmpty else { return "" }
        
        streamCancellable?.cancel()
        isGenerating = true
        defer {
            isGenerating = false
            streamCancellable?.cancel()
        }
        
        let toneGuide: String
        switch targetLang {
        case .ja:
            toneGuide = "自然道地的日文口語/禮貌形（です・ます體），自動去除中文說話時的「誒、那個、就是」等結巴贅字，用日本人問路或點餐時真正會說的順暢文法表達。"
        case .ko:
            toneGuide = "自然道地的韓文日常禮貌語氣（해요體），自動去除結巴贅字，符合韓國當地人實際說話習慣。"
        case .en:
            toneGuide = "地道自然的日常美式英語口語，去除中文贅字與直譯腔。"
        case .zhTW:
            toneGuide = "自然流暢的台灣繁體中文口語，消除外語直譯的生硬感。"
        }
        
        let sysPrompt = """
        你是精通多國在地文化的口譯專家。請理解使用者這句話的真正意圖，自動過濾掉說話時的口頭禪與贅字（如「誒、那個、就是」），直接翻譯成「\(targetLang.rawValue)」。
        語氣要求：\(toneGuide)
        規則：只輸出最終那句道地的\(targetLang.rawValue)，嚴禁附加任何解釋、拼音、括號或引號。
        """
        bot.template = .chatML(sysPrompt)
        bot.history = []
        
        streamCancellable = bot.$output
            .receive(on: RunLoop.main)
            .sink { partial in
                let trimmed = partial.trimmingCharacters(in: .whitespacesAndNewlines)
                if !trimmed.isEmpty { onStream(trimmed) }
            }
        
        let formatted = bot.preprocess(cleaned, [])
        let finalReply = await bot.getCompletion(from: formatted)
        let finalTrimmed = finalReply.trimmingCharacters(in: .whitespacesAndNewlines)
        if !finalTrimmed.isEmpty {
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
    
    private var audioEngine = AVAudioEngine()
    private var recognitionRequest: SFSpeechAudioBufferRecognitionRequest?
    private var recognitionTask: SFSpeechRecognitionTask?
    private let synthesizer = AVSpeechSynthesizer()
    
    func startRecording(localeID: String, onFinalStop: @escaping (String) -> Void) {
        stopRecording(triggerCallback: false, onFinalStop: nil)
        errorMsg = ""
        recognizedText = ""
        
        guard let recognizer = SFSpeechRecognizer(locale: Locale(identifier: localeID)), recognizer.isAvailable else {
            errorMsg = "該語系離線語音不可用，請先於 iOS 設定的「鍵盤聽寫」下載語音包。"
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
    
    /// 專為夜間銅牌、石碑與遠拍小字設計的 OCR 前處理：拉高局部對比並銳利化字緣
    func enhancedForOCR() -> CGImage? {
        guard let cg = self.cgImage else { return nil }
        let ciImage = CIImage(cgImage: cg)
        let context = CIContext(options: [.useSoftwareRenderer: false])
        
        guard let colorFilter = CIFilter(name: "CIColorControls") else { return cg }
        colorFilter.setValue(ciImage, forKey: kCIInputImageKey)
        colorFilter.setValue(1.35, forKey: kCIInputContrastKey)
        colorFilter.setValue(0.05, forKey: kCIInputBrightnessKey)
        
        var output = colorFilter.outputImage ?? ciImage
        if let sharpen = CIFilter(name: "CIUnsharpMask") {
            sharpen.setValue(output, forKey: kCIInputImageKey)
            sharpen.setValue(1.5, forKey: kCIInputRadiusKey)
            sharpen.setValue(0.8, forKey: kCIInputIntensityKey)
            if let sharpOut = sharpen.outputImage {
                output = sharpOut
            }
        }
        return context.createCGImage(output, from: output.extent) ?? cg
    }
    
    /// 多行自適應疊字渲染（支援橫排段落與日文直排碑文）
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
                
                let padX = max(3.0, min(8.0, rectW * 0.05))
                let padY: CGFloat = 1.5
                let bgRect = CGRect(
                    x: max(0, rectX - padX),
                    y: max(0, rectY - padY),
                    width: min(size.width - max(0, rectX - padX), rectW + padX * 2),
                    height: rectH + padY * 2
                )
                
                let path = UIBezierPath(roundedRect: bgRect, cornerRadius: max(3.0, min(8.0, min(rectW, rectH) * 0.14)))
                cgContext.setFillColor(UIColor.black.withAlphaComponent(0.86).cgColor)
                cgContext.addPath(path.cgPath)
                cgContext.fillPath()
                
                let innerW = max(10.0, bgRect.width - 6.0)
                let innerH = max(10.0, bgRect.height - 4.0)
                let isMultiLineBox = (rectH > 38.0 && displayStr.count > 10)
                
                let paragraphStyle = NSMutableParagraphStyle()
                paragraphStyle.alignment = isMultiLineBox ? .left : .center
                paragraphStyle.lineBreakMode = .byWordWrapping
                paragraphStyle.lineSpacing = isMultiLineBox ? 2.0 : 0.0
                
                let charCount = CGFloat(max(1, displayStr.count))
                var fontSize: CGFloat
                if isMultiLineBox {
                    let areaEstimated = sqrt((innerW * innerH) / charCount) * 0.92
                    fontSize = min(max(10.5, areaEstimated), 30.0)
                } else {
                    fontSize = max(11.0, min(rectH * 0.72, 48.0))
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
                
                while (bounding.height > innerH || (!isMultiLineBox && bounding.width > innerW)) && fontSize > 8.0 {
                    fontSize -= 1.0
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
                    y: bgRect.origin.y + max(2.0, (bgRect.height - drawHeight) / 2.0),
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
    
    // 圖片 OCR 與 AI 菜單消化狀態
    @State private var selectedPhotoItem: PhotosPickerItem?
    @State private var capturedImage: UIImage?
    @State private var exportedImage: UIImage?
    @State private var showCamera = false
    @State private var ocrBlocks: [OCRBlock] = []
    @State private var showOverlay = true
    @State private var ocrStatus = ""
    @State private var savedToast = false
    @State private var aiMenuDigest = ""
    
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
                if let newImg { processImageOCR(newImg) }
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
    
    // MARK: - 分頁 1：ANE 秒翻疊字 + Qwen 菜單/酒單深度消化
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
                    HStack(spacing: 6) {
                        Toggle("覆蓋譯文", isOn: $showOverlay)
                            .labelsHidden()
                        Text("疊字")
                            .font(.caption.bold())
                        
                        Spacer()
                        
                        Button {
                            triggerANE(task: .ocrBatch)
                        } label: {
                            Image(systemName: "arrow.clockwise")
                                .font(.caption.bold())
                        }
                        .buttonStyle(.bordered)
                        .controlSize(.small)
                        .disabled(isANETranslating)
                        
                        Button {
                            aiMenuDigest = "🧠 正在過濾噪音並啟動 AI 解析..."
                            Task {
                                await llmEngine.digestMenu(blocks: ocrBlocks, targetLang: targetLang) { streamText in
                                    aiMenuDigest = streamText
                                }
                            }
                        } label: {
                            Label("AI 消化解讀", systemImage: "sparkles")
                                .font(.caption.bold())
                        }
                        .buttonStyle(.borderedProminent)
                        .tint(.purple)
                        .controlSize(.small)
                        .disabled(ocrBlocks.isEmpty || llmEngine.isGenerating)
                        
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
                    
                    if !aiMenuDigest.isEmpty {
                        VStack(alignment: .leading, spacing: 8) {
                            HStack {
                                Label("AI 嚮導白話解讀", systemImage: "sparkles")
                                    .font(.subheadline.bold())
                                    .foregroundColor(.purple)
                                if llmEngine.isGenerating {
                                    ProgressView().controlSize(.mini)
                                }
                                Spacer()
                                Button {
                                    UIPasteboard.general.string = aiMenuDigest
                                } label: {
                                    Label("複製", systemImage: "doc.on.doc")
                                        .font(.caption2)
                                }
                                .buttonStyle(.bordered)
                                .controlSize(.mini)
                            }
                            
                            Text(aiMenuDigest)
                                .font(.subheadline)
                                .lineSpacing(4)
                                .frame(maxWidth: .infinity, alignment: .leading)
                                .textSelection(.enabled)
                        }
                        .padding(12)
                        .background(Color.purple.opacity(0.08))
                        .overlay(
                            RoundedRectangle(cornerRadius: 12)
                                .stroke(Color.purple.opacity(0.3), lineWidth: 1)
                        )
                        .cornerRadius(12)
                    }
                    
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
                        Text("支援夜間銅牌增強辨識、日文直排碑文與菜單/酒單翻譯\n點擊「AI 消化解讀」可獲得通順台灣白話摘要")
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
    
    // MARK: - 分頁 2：雙向即時語音翻譯（含在地自然語氣潤飾）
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
                ocrStatus = "ANE 正在處理 \(ocrBlocks.count) 處文字..."
                
                var updated = ocrBlocks
                var requests: [TranslationSession.Request] = []
                
                for i in updated.indices {
                    let raw = updated[i].originalText.trimmingCharacters(in: .whitespaces)
                    if raw.range(of: #"^[0-9,.\s]+[円원元¥$]?$"#, options: .regularExpression) != nil {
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
                ocrStatus = String(format: "完成（%.2f 秒）！長段落請點「AI 消化解讀」看通順摘要", elapsed)
                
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
    
    // MARK: - Apple Vision OCR 辨識（針對遠拍小字、夜拍銅牌與直排日文優化）
    private func processImageOCR(_ image: UIImage) {
        guard let enhancedCG = image.enhancedForOCR() else { return }
        ocrStatus = "正在執行高精度與直排文字偵測..."
        ocrBlocks = []
        aiMenuDigest = ""
        exportedImage = image
        
        let request = VNRecognizeTextRequest { request, _ in
            guard let observations = request.results as? [VNRecognizedTextObservation] else { return }
            
            var rawItems: [(text: String, box: CGRect, isVertical: Bool)] = []
            for obs in observations {
                if let top = obs.topCandidates(1).first {
                    let str = top.string.trimmingCharacters(in: .whitespacesAndNewlines)
                    if !str.isEmpty {
                        let box = obs.boundingBox
                        let isVert = box.height > box.width * 1.35 && str.count >= 4
                        rawItems.append((str, box, isVert))
                    }
                }
            }
            
            let verticalItems = rawItems.filter { $0.isVertical }.sorted { $0.box.maxX > $1.box.maxX }
            let horizontalItems = rawItems.filter { !$0.isVertical }
            
            var mergedVertical: [(text: String, box: CGRect)] = []
            for item in verticalItems {
                if let lastIdx = mergedVertical.indices.last {
                    let prev = mergedVertical[lastIdx]
                    let horizontalGap = prev.box.minX - item.box.maxX
                    let yOverlap = min(prev.box.maxY, item.box.maxY) - max(prev.box.minY, item.box.minY)
                    let minH = min(prev.box.height, item.box.height)
                    if horizontalGap < 0.04 && horizontalGap > -0.02 && yOverlap > minH * 0.5 {
                        let unionBox = prev.box.union(item.box)
                        mergedVertical[lastIdx] = (prev.text + item.text, unionBox)
                        continue
                    }
                }
                mergedVertical.append((item.text, item.box))
            }
            
            var detected: [OCRBlock] = []
            var counter = 1
            for h in horizontalItems {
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
                    self.ocrStatus = "未偵測到清晰文字，建議拉近焦距拍攝"
                } else {
                    self.triggerANE(task: .ocrBatch)
                }
            }
        }
        
        if #available(iOS 16.0, *) {
            request.revision = VNRecognizeTextRequestRevision3
        }
        request.recognitionLevel = .accurate
        request.recognitionLanguages = ["ja-JP", "zh-Hant", "ko-KR", "en-US"]
        request.usesLanguageCorrection = true
        request.minimumTextHeight = 0.003
        
        DispatchQueue.global(qos: .userInitiated).async {
            let handler = VNImageRequestHandler(cgImage: enhancedCG, options: [:])
            try? handler.perform([request])
        }
    }
}