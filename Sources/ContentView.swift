import SwiftUI
import PhotosUI
import Vision
import Speech
import AVFoundation
import Translation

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

// MARK: - 翻譯任務類型
enum ActiveTranslationTask {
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
                
                let padX = max(4.0, rectH * 0.10)
                let padY = max(2.0, rectH * 0.05)
                let bgRect = CGRect(
                    x: max(0, rectX - padX),
                    y: max(0, rectY - padY),
                    width: min(size.width - rectX, rectW + padX * 2),
                    height: rectH + padY * 2
                )
                
                let path = UIBezierPath(roundedRect: bgRect, cornerRadius: max(4, rectH * 0.16))
                cgContext.setFillColor(UIColor.black.withAlphaComponent(0.84).cgColor)
                cgContext.addPath(path.cgPath)
                cgContext.fillPath()
                
                var fontSize = max(12.0, rectH * 0.70)
                let paragraphStyle = NSMutableParagraphStyle()
                paragraphStyle.alignment = .center
                paragraphStyle.lineBreakMode = .byTruncatingTail
                
                var attrs: [NSAttributedString.Key: Any] = [
                    .font: UIFont.boldSystemFont(ofSize: fontSize),
                    .foregroundColor: UIColor.white,
                    .paragraphStyle: paragraphStyle
                ]
                var textSize = (displayStr as NSString).size(withAttributes: attrs)
                while textSize.width > bgRect.width - 4 && fontSize > 9.5 {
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
    @StateObject private var speech = SpeechManager()
    
    @State private var targetLang: AppLanguage = .zhTW
    @State private var activeTab = 0
    @State private var isTranslating = false
    
    // Apple ANE TranslationSession 設定
    @State private var translationConfig: TranslationSession.Configuration?
    @State private var pendingTask: ActiveTranslationTask = .none
    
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
    @State private var voiceSourceLang: AppLanguage = .zhTW
    @State private var voiceTranslated = ""
    
    // 文字輸入狀態
    @State private var manualInput = ""
    @State private var manualOutput = ""
    @FocusState private var isTextEditorFocused: Bool
    
    var body: some View {
        NavigationStack {
            VStack(spacing: 10) {
                // 1. ANE 硬體引擎狀態列
                HStack(spacing: 8) {
                    Circle()
                        .fill(Color.green)
                        .frame(width: 9, height: 9)
                    Text("Apple ANE 神經網路引擎就緒 (極速離線)")
                        .font(.caption.bold())
                        .foregroundColor(.secondary)
                    Spacer()
                    if isTranslating {
                        ProgressView().controlSize(.mini)
                    }
                }
                .padding(.horizontal, 12)
                .padding(.vertical, 8)
                .background(Color(.secondarySystemBackground))
                .cornerRadius(10)
                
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
                    Label("圖片疊字", systemImage: "camera.viewfinder").tag(0)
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
            .navigationTitle("極客離線翻譯機 (ANE)")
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
            // 掛載 iOS 18 原生 ANE 翻譯工作區
            .translationTask(translationConfig) { session in
                await executeANETranslation(using: session)
            }
        }
    }
    
    // MARK: - 分頁 1：拍照與相簿菜單覆蓋翻譯 + 分享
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
                        if isTranslating { ProgressView().controlSize(.small) }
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
                        Text("覆蓋譯文")
                            .font(.caption.bold())
                        
                        Spacer()
                        
                        Button {
                            triggerANE(task: .ocrBatch)
                        } label: {
                            Label("重翻", systemImage: "arrow.clockwise")
                                .font(.caption.bold())
                        }
                        .buttonStyle(.bordered)
                        .controlSize(.small)
                        .disabled(isTranslating)
                        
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
                        Text("支援日文、韓文、英文菜單與路標\n由 A18 Pro ANE 進行 0.3 秒批次離線翻譯")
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
                Text("➔ 翻成 \(targetLang.rawValue)")
                    .font(.subheadline.bold())
                    .foregroundColor(.blue)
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
                    if isTranslating { ProgressView().controlSize(.mini) }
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
                
                Button {
                    isTextEditorFocused = false
                    UIApplication.shared.sendAction(#selector(UIResponder.resignFirstResponder), to: nil, from: nil, for: nil)
                    triggerANE(task: .manualSingle)
                } label: {
                    HStack(spacing: 8) {
                        if isTranslating { ProgressView().tint(.white) }
                        Text("ANE 離線秒翻（翻成 \(targetLang.rawValue)）")
                            .font(.headline)
                    }
                    .frame(maxWidth: .infinity)
                    .padding(.vertical, 12)
                    .background(manualInput.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ? Color.gray : Color.blue)
                    .foregroundColor(.white)
                    .cornerRadius(10)
                }
                .disabled(manualInput.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || isTranslating)
                
                VStack(alignment: .leading, spacing: 8) {
                    HStack {
                        Text("翻譯結果（\(targetLang.rawValue)）")
                            .font(.caption.bold())
                            .foregroundColor(.secondary)
                        Spacer()
                        if !manualOutput.isEmpty {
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
    
    // MARK: - 觸發與執行 Apple ANE 翻譯
    private func triggerANE(task: ActiveTranslationTask) {
        pendingTask = task
        let target = targetLang.localeLanguage
        if translationConfig?.target == target {
            translationConfig?.invalidate()
        } else {
            translationConfig = TranslationSession.Configuration(source: nil, target: target)
        }
    }
    
    private func executeANETranslation(using session: TranslationSession) async {
        let taskToRun = pendingTask
        guard taskToRun != .none else { return }
        pendingTask = .none
        isTranslating = true
        defer { isTranslating = false }
        
        do {
            switch taskToRun {
            case .ocrBatch:
                guard !ocrBlocks.isEmpty, let baseImg = capturedImage else { return }
                let startTime = CFAbsoluteTimeGetCurrent()
                ocrStatus = "ANE 正在批次翻譯 \(ocrBlocks.count) 處文字..."
                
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
                        if let tr = map[updated[i].id] {
                            updated[i].translatedText = tr
                        }
                    }
                }
                
                ocrBlocks = updated
                exportedImage = baseImg.renderTranslatedOverlay(blocks: updated)
                let elapsed = CFAbsoluteTimeGetCurrent() - startTime
                ocrStatus = String(format: "ANE 翻譯完成（耗時 %.2f 秒）！可下載或分享圖片", elapsed)
                
            case .voiceSingle:
                let spoken = speech.recognizedText.trimmingCharacters(in: .whitespacesAndNewlines)
                guard !spoken.isEmpty else { return }
                let response = try await session.translate(spoken)
                voiceTranslated = response.targetText
                speech.speak(response.targetText, localeID: targetLang.speechLocaleID)
                
            case .manualSingle:
                let input = manualInput.trimmingCharacters(in: .whitespacesAndNewlines)
                guard !input.isEmpty else { return }
                let response = try await session.translate(input)
                manualOutput = response.targetText
                
            case .none:
                break
            }
        } catch {
            let errMsg = "ANE 翻譯提示：\(error.localizedDescription)（首次使用該語言需連網下載系統離線語言包）"
            if taskToRun == .ocrBatch { ocrStatus = errMsg }
            else if taskToRun == .voiceSingle { voiceTranslated = errMsg }
            else if taskToRun == .manualSingle { manualOutput = errMsg }
        }
    }
    
    // MARK: - Apple Vision OCR 辨識
    private func processImageOCR(_ image: UIImage) {
        guard let cgImage = image.cgImage else { return }
        ocrStatus = "正在執行 Apple Vision 文字偵測..."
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
                    self.triggerANE(task: .ocrBatch)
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
}