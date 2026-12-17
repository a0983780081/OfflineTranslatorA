import SwiftUI
import UIKit
import CoreImage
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

// MARK: - OCR 排版模式（菜單逐行 vs 文章段落）
enum OCRLayoutMode: String, CaseIterable, Identifiable {
    case lineByLine = "菜單逐行"
    case paragraph = "文章段落"
    var id: String { rawValue }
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
    let sourceLang: AppLanguage
    let needsOverlay: Bool
}

// MARK: - OCR 原始幾何資料結構（供免重掃即時切換逐行/段落）
struct RawOCRItem {
    let text: String
    let box: CGRect
    let topLeft: CGPoint
    let topRight: CGPoint
    let bottomLeft: CGPoint
    let bottomRight: CGPoint
    let trueLineHeight: CGFloat
    let isVertical: Bool
    var sourceLang: AppLanguage
    let confidence: Float
    
    var quadCenterY: CGFloat {
        (topLeft.y + topRight.y + bottomLeft.y + bottomRight.y) / 4.0
    }
    var topMidY: CGFloat {
        (topLeft.y + topRight.y) / 2.0
    }
    var bottomMidY: CGFloat {
        (bottomLeft.y + bottomRight.y) / 2.0
    }
}

struct HorizontalCluster {
    var text: String
    var unionBox: CGRect
    var lastLineBox: CGRect
    var lastLineCenterY: CGFloat
    var lastBottomLeftY: CGFloat
    var lastBottomMidY: CGFloat
    var lastTrueLineH: CGFloat
    var leftX: CGFloat
    var rightX: CGFloat
    var lineCount: Int
    var sourceLang: AppLanguage
    var isMenuRow: Bool
}

// MARK: - 語系與價格特徵偵測
struct ScriptLanguageDetector {
    static func containsHangul(_ s: String) -> Bool {
        s.range(of: #"\p{Hangul}"#, options: .regularExpression) != nil
    }
    
    static func containsKana(_ s: String) -> Bool {
        s.range(of: #"[\p{Hiragana}\p{Katakana}]"#, options: .regularExpression) != nil
    }
    
    static func containsHan(_ s: String) -> Bool {
        s.range(of: #"\p{Han}"#, options: .regularExpression) != nil
    }
    
    /// 偵測 M.P. (Market Price / 時價)，避免被誤翻成「議員」
    static func isMarketPrice(_ s: String) -> Bool {
        let trimmed = s.trimmingCharacters(in: .whitespacesAndNewlines)
        return trimmed.range(of: #"^M\.?\s*P\.?$"#, options: [.regularExpression, .caseInsensitive]) != nil
    }
    
    /// 純數字與價錢（含 OCR 常把 $ 誤讀成 S 的 "S 35.95" 及 "(1) $17.95 (2) $29.95"）
    static func isPureNumberOrPrice(_ s: String) -> Bool {
        let trimmed = s.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return false }
        let pattern = #"^(\([0-9]+\)\s*|[0-9]+\)\s*)?([\$¥€₩£S]\s*)?[0-9,.\s/\-:+~%]+(円|원|元|g|kg|oz|ml|cl|abv|prf|\*)?(\s+(\([0-9]+\)\s*)?([\$¥€₩£S]\s*)?[0-9,.\s/\-:+~%]+(円|원|元|g|kg|oz|ml|cl)?)*$"#
        return trimmed.range(of: pattern, options: [.regularExpression, .caseInsensitive]) != nil
    }
    
    /// 菜單右側價格、含稅標記、克數或時價（作為菜單條列錨點）
    static func isMenuPriceOrWeight(_ s: String) -> Bool {
        let trimmed = s.trimmingCharacters(in: .whitespacesAndNewlines)
        if isPureNumberOrPrice(trimmed) || isMarketPrice(trimmed) { return true }
        return trimmed.range(
            of: #"^(各|約)?\s*[\$¥€₩£S]?\s*[0-9,.\s]+\s*(g|kg|ml|oz|円|원|元)?\s*(\(?\s*(税込|税別|税抜|含稅|未稅|円)\s*\)?)?$"#,
            options: [.regularExpression, .caseInsensitive]
        ) != nil
    }
    
    static func detect(text: String, imageHasKana: Bool, imageHasHangul: Bool) -> AppLanguage {
        if containsHangul(text) { return .ko }
        if containsKana(text) { return .ja }
        
        if containsHan(text) {
            if imageHasKana { return .ja }
            if let dom = NLLanguageRecognizer.dominantLanguage(for: text) {
                if dom == .japanese { return .ja }
                if dom == .korean { return .ko }
            }
            return .zhTW
        }
        
        if let dom = NLLanguageRecognizer.dominantLanguage(for: text) {
            switch dom {
            case .korean: return .ko
            case .japanese: return .ja
            case .traditionalChinese, .simplifiedChinese: return .zhTW
            case .english: return .en
            default: break
            }
        }
        return .en
    }
}

// MARK: - 第一層優化：居酒屋與牛排館機翻黑話修正器
struct CulinaryPostProcessor {
    static func polish(_ text: String, original: String, target: AppLanguage) -> String {
        guard target == .zhTW else { return text }
        var result = text
        
        if ScriptLanguageDetector.isMarketPrice(original) {
            return "時價"
        }
        if original.localizedCaseInsensitiveContains("Porterhouse") {
            result = result.replacingOccurrences(of: "搬運工", with: "紅屋丁骨牛排")
        }
        if original.localizedCaseInsensitiveContains("Bisque") {
            result = result.replacingOccurrences(of: "餅乾", with: "濃湯")
        }
        if original.localizedCaseInsensitiveContains("Short Rib") {
            result = result.replacingOccurrences(of: "午短排骨", with: "牛小排")
            result = result.replacingOccurrences(of: "甜菜短排骨", with: "牛小排")
        }
        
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
            ("毛空的眼睛", "貓空之眼"),
            ("螃蟹蛋糕", "蟹肉餅"),
            ("蟹蛋糕", "蟹肉餅"),
            ("羊肉架", "羊排"),
            ("綠沙夫塔", "綜合生菜沙拉")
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

// MARK: - 獨立幾何與雙語切分引擎（脫離 MainActor，確保安全多執行緒執行）
struct OCRLayoutEngine {
    static func runVisionOCR(
        on cgImage: CGImage,
        tileNormalizedRect: CGRect,
        minConfidence: Float,
        minTextHeight: Float
    ) -> [RawOCRItem] {
        var results: [RawOCRItem] = []
        let request = VNRecognizeTextRequest { req, _ in
            guard let observations = req.results as? [VNRecognizedTextObservation] else { return }
            for obs in observations {
                guard obs.confidence >= minConfidence, let top = obs.topCandidates(1).first else { continue }
                let str = top.string.trimmingCharacters(in: .whitespacesAndNewlines)
                guard !str.isEmpty else { continue }
                guard str.count >= 2 || str.range(of: #"[A-Za-z0-9\p{Han}\p{Hiragana}\p{Katakana}\p{Hangul}]"#, options: .regularExpression) != nil else { continue }
                
                func mapPt(_ p: CGPoint) -> CGPoint {
                    CGPoint(
                        x: tileNormalizedRect.origin.x + p.x * tileNormalizedRect.width,
                        y: tileNormalizedRect.origin.y + p.y * tileNormalizedRect.height
                    )
                }
                
                let tl = mapPt(obs.topLeft)
                let tr = mapPt(obs.topRight)
                let bl = mapPt(obs.bottomLeft)
                let br = mapPt(obs.bottomRight)
                let fullBox = CGRect(
                    x: tileNormalizedRect.origin.x + obs.boundingBox.origin.x * tileNormalizedRect.width,
                    y: tileNormalizedRect.origin.y + obs.boundingBox.origin.y * tileNormalizedRect.height,
                    width: obs.boundingBox.width * tileNormalizedRect.width,
                    height: obs.boundingBox.height * tileNormalizedRect.height
                )
                
                let leftH = hypot(tl.x - bl.x, tl.y - bl.y)
                let rightH = hypot(tr.x - br.x, tr.y - br.y)
                let trueH = max(0.003, (leftH + rightH) / 2.0)
                let isVert = fullBox.height > fullBox.width * 1.25 && str.count >= 2
                
                results.append(RawOCRItem(
                    text: str,
                    box: fullBox,
                    topLeft: tl,
                    topRight: tr,
                    bottomLeft: bl,
                    bottomRight: br,
                    trueLineHeight: trueH,
                    isVertical: isVert,
                    sourceLang: .en,
                    confidence: obs.confidence
                ))
            }
        }
        
        if #available(iOS 16.0, *) {
            request.revision = VNRecognizeTextRequestRevision3
            request.automaticallyDetectsLanguage = true
        }
        request.recognitionLevel = .accurate
        request.recognitionLanguages = ["ja-JP", "ko-KR", "zh-Hant", "en-US"]
        request.usesLanguageCorrection = true
        request.minimumTextHeight = minTextHeight
        
        let handler = VNImageRequestHandler(cgImage: cgImage, options: [:])
        try? handler.perform([request])
        return results
    }
    
    static func boxesSignificantlyOverlap(_ a: CGRect, _ b: CGRect) -> Bool {
        let inter = a.intersection(b)
        guard !inter.isNull, inter.width > 0, inter.height > 0 else { return false }
        let interArea = inter.width * inter.height
        let minArea = min(a.width * a.height, b.width * b.height)
        if minArea > 0 && (interArea / minArea) > 0.30 { return true }
        let centerB = CGPoint(x: b.midX, y: b.midY)
        return a.contains(centerB)
    }
    
    /// 拆分同行黏在一起的雙語菜名（支援「韓文+英文」與「英文+日文」），確保各自獨立翻譯與純正發音
    static func splitMixedBilingualLine(_ item: RawOCRItem) -> [RawOCRItem] {
        guard !item.isVertical else { return [item] }
        
        // 1. 韓文 + 英文（例如 "동대문운동장 유구Remains of Dongdaemun Stadium"）
        if ScriptLanguageDetector.containsHangul(item.text) {
            let koEnPattern = #"^(.+[\p{Hangul}])\s*([A-Za-z]{2,}(?:\s+[A-Za-z0-9'\-\.]+)+)$"#
            if let pair = splitByRegex(item, pattern: koEnPattern, leftLang: .ko, rightLang: .en, leftWeight: 1.55, rightWeight: 1.0) {
                return pair
            }
        }
        
        // 2. 英文 + 日文（例如 "Jumbo Shrimp Cocktail ジャンボシュリンプカクテル"）
        if ScriptLanguageDetector.containsKana(item.text) {
            let enJaPattern = #"^([A-Za-z][A-Za-z0-9'&\-\.,/\s]{2,}?)\s+([\p{Han}\p{Hiragana}\p{Katakana}].*[\p{Hiragana}\p{Katakana}].*)$"#
            if let pair = splitByRegex(item, pattern: enJaPattern, leftLang: .en, rightLang: .ja, leftWeight: 1.0, rightWeight: 1.55) {
                return pair
            }
        }
        
        return [item]
    }
    
    private static func splitByRegex(
        _ item: RawOCRItem,
        pattern: String,
        leftLang: AppLanguage,
        rightLang: AppLanguage,
        leftWeight: CGFloat,
        rightWeight: CGFloat
    ) -> [RawOCRItem]? {
        guard let regex = try? NSRegularExpression(pattern: pattern),
              let match = regex.firstMatch(in: item.text, range: NSRange(item.text.startIndex..., in: item.text)),
              let r1 = Range(match.range(at: 1), in: item.text),
              let r2 = Range(match.range(at: 2), in: item.text) else {
            return nil
        }
        
        let part1 = String(item.text[r1]).trimmingCharacters(in: .whitespaces)
        let part2 = String(item.text[r2]).trimmingCharacters(in: .whitespaces)
        guard !part1.isEmpty, !part2.isEmpty else { return nil }
        
        let w1 = CGFloat(part1.count) * leftWeight
        let w2 = CGFloat(part2.count) * rightWeight
        let ratio = max(0.15, min(0.85, w1 / max(1.0, w1 + w2)))
        let gap: CGFloat = min(0.004, item.box.width * 0.02)
        let splitX = item.box.origin.x + item.box.width * ratio
        
        let box1 = CGRect(
            x: item.box.origin.x,
            y: item.box.origin.y,
            width: max(0.01, item.box.width * ratio - gap),
            height: item.box.height
        )
        let box2 = CGRect(
            x: splitX + gap,
            y: item.box.origin.y,
            width: max(0.01, item.box.width * (1.0 - ratio) - gap),
            height: item.box.height
        )
        
        let item1 = RawOCRItem(
            text: part1, box: box1,
            topLeft: item.topLeft, topRight: CGPoint(x: box1.maxX, y: item.topMidY),
            bottomLeft: item.bottomLeft, bottomRight: CGPoint(x: box1.maxX, y: item.bottomMidY),
            trueLineHeight: item.trueLineHeight, isVertical: false, sourceLang: leftLang, confidence: item.confidence
        )
        let item2 = RawOCRItem(
            text: part2, box: box2,
            topLeft: CGPoint(x: box2.minX, y: item.topMidY), topRight: item.topRight,
            bottomLeft: CGPoint(x: box2.minX, y: item.bottomMidY), bottomRight: item.bottomRight,
            trueLineHeight: item.trueLineHeight, isVertical: false, sourceLang: rightLang, confidence: item.confidence
        )
        return [item1, item2]
    }
    
    /// 依模式建立最終區塊：菜單逐行完全獨立；文章段落嚴禁跨行跳過中間文字且保護含價菜單
    static func buildBlocks(from items: [RawOCRItem], targetLang: AppLanguage, mode: OCRLayoutMode) -> [OCRBlock] {
        let verticalItems = items.filter { $0.isVertical }.sorted {
            if abs($0.box.midX - $1.box.midX) > 0.03 {
                return $0.box.maxX > $1.box.maxX
            }
            return $0.box.maxY > $1.box.maxY
        }
        
        let horizontalItems = items.filter { !$0.isVertical }.sorted {
            if abs($0.quadCenterY - $1.quadCenterY) > 0.007 {
                return $0.quadCenterY > $1.quadCenterY
            }
            return $0.box.minX < $1.box.minX
        }
        
        func needsOverlayFor(text: String, sourceLang: AppLanguage) -> Bool {
            if ScriptLanguageDetector.isMarketPrice(text) {
                return targetLang == .zhTW
            }
            if ScriptLanguageDetector.isPureNumberOrPrice(text) {
                return false
            }
            return sourceLang != targetLang
        }
        
        // 模式 A：菜單逐行模式（每行、每道菜、每個語系完全獨立，絕不黏團，單點發音零干擾）
        if mode == .lineByLine {
            var blocks: [OCRBlock] = []
            var counter = 1
            for h in horizontalItems {
                let overlay = needsOverlayFor(text: h.text, sourceLang: h.sourceLang)
                blocks.append(OCRBlock(
                    id: counter,
                    originalText: h.text,
                    translatedText: overlay ? "" : h.text,
                    boundingBox: h.box,
                    sourceLang: h.sourceLang,
                    needsOverlay: overlay
                ))
                counter += 1
            }
            for v in verticalItems {
                let overlay = needsOverlayFor(text: v.text, sourceLang: v.sourceLang)
                blocks.append(OCRBlock(
                    id: counter,
                    originalText: v.text,
                    translatedText: overlay ? "" : v.text,
                    boundingBox: v.box,
                    sourceLang: v.sourceLang,
                    needsOverlay: overlay
                ))
                counter += 1
            }
            return blocks
        }
        
        // 模式 B：文章段落模式（完整合併連續文章，但嚴禁跨行跳過中間他語系行，且自動避開右側帶價菜單行）
        var mergedVertical: [(text: String, box: CGRect, lang: AppLanguage)] = []
        for item in verticalItems {
            if let lastIdx = mergedVertical.indices.last {
                let prev = mergedVertical[lastIdx]
                let horizontalGap = prev.box.minX - item.box.maxX
                let yOverlap = min(prev.box.maxY, item.box.maxY) - max(prev.box.minY, item.box.minY)
                let minH = min(prev.box.height, item.box.height)
                if prev.lang == item.sourceLang &&
                    horizontalGap < 0.03 && horizontalGap > -0.015 &&
                    yOverlap > minH * 0.60 &&
                    prev.text.count >= 5 && item.text.count >= 5 {
                    mergedVertical[lastIdx] = (prev.text + item.text, prev.box.union(item.box), prev.lang)
                    continue
                }
            }
            mergedVertical.append((item.text, item.box, item.sourceLang))
        }
        
        // 偵測同水平帶右側是否有價格/時價錨點（即使在段落模式，帶價菜單也不亂糊成一坨）
        let priceAnchors = horizontalItems.filter { ScriptLanguageDetector.isMenuPriceOrWeight($0.text) }
        var isMenuRowFlags = Array(repeating: false, count: horizontalItems.count)
        for (i, item) in horizontalItems.enumerated() {
            if ScriptLanguageDetector.isMenuPriceOrWeight(item.text) {
                isMenuRowFlags[i] = true
                continue
            }
            let hasRightPrice = priceAnchors.contains { anchor in
                anchor.box.minX > item.box.maxX - 0.01 &&
                abs(anchor.quadCenterY - item.quadCenterY) < max(item.trueLineHeight, anchor.trueLineHeight) * 1.15
            }
            if hasRightPrice { isMenuRowFlags[i] = true }
        }
        
        var clusters: [HorizontalCluster] = []
        
        for (itemIdx, item) in horizontalItems.enumerated() {
            let isMenuRow = isMenuRowFlags[itemIdx]
            let isExplicitBullet = item.text.range(
                of: #"^([0-9]{1,2}[\.\)\、]|[•・\-○●■□◆◇★☆①-⑳])\s*"#,
                options: .regularExpression
            ) != nil
            let isSpaceNumberBullet = item.text.range(
                of: #"^[0-9]{1,2}\s+[A-Za-z\p{Han}\p{Hangul}\p{Hiragana}\p{Katakana}]"#,
                options: .regularExpression
            ) != nil
            let isPriceOrNum = ScriptLanguageDetector.isMenuPriceOrWeight(item.text)
            
            var bestClusterIdx: Int?
            var bestScore = CGFloat.greatestFiniteMagnitude
            
            if !isMenuRow && !isExplicitBullet && !isPriceOrNum {
                for idx in clusters.indices {
                    let c = clusters[idx]
                    guard !c.isMenuRow else { continue }
                    guard c.sourceLang == item.sourceLang else { continue }
                    guard !ScriptLanguageDetector.isMenuPriceOrWeight(c.text) else { continue }
                    
                    let trimmedPrev = c.text.trimmingCharacters(in: .whitespaces)
                    let endsWithSentenceEnd = trimmedPrev.hasSuffix(".") ||
                        trimmedPrev.hasSuffix("。") ||
                        trimmedPrev.hasSuffix("!") ||
                        trimmedPrev.hasSuffix("?") ||
                        trimmedPrev.hasSuffix("！") ||
                        trimmedPrev.hasSuffix("？")
                    
                    if isSpaceNumberBullet && endsWithSentenceEnd { continue }
                    if c.lineCount == 1 && c.text.count <= 18 && item.trueLineHeight < c.lastTrueLineH * 0.72 {
                        continue
                    }
                    
                    let refH = max(c.lastTrueLineH, item.trueLineHeight)
                    let leftAligned = abs(c.leftX - item.box.minX) < max(0.045, refH * 2.4)
                    let overlapX = min(c.rightX, item.box.maxX) - max(c.leftX, item.box.minX)
                    let minW = min(c.rightX - c.leftX, item.box.width)
                    let strongOverlap = minW > 0 && (overlapX / minW) > 0.55
                    let notShiftedRightCol = item.box.minX < c.leftX + max(0.075, (c.rightX - c.leftX) * 0.35)
                    guard (leftAligned || strongOverlap) && notShiftedRightCol else { continue }
                    
                    let gap = leftAligned
                        ? (c.lastBottomLeftY - item.topLeft.y)
                        : (c.lastBottomMidY - item.topMidY)
                    
                    let maxAllowedGap = endsWithSentenceEnd ? (refH * 0.98) : (refH * 1.60)
                    guard gap > -refH * 0.65 && gap < maxAllowedGap else { continue }
                    
                    // 防跳行吞併檢查：若上下兩行之間在同欄位內夾著其他文字（例如日文副標），嚴禁跨越合併！
                    let colMinX = min(c.leftX, item.box.minX)
                    let colMaxX = max(c.rightX, item.box.maxX)
                    let hasInterveningLine = horizontalItems.contains { other in
                        let strictlyBetweenY = other.quadCenterY < c.lastLineCenterY - refH * 0.35 &&
                            other.quadCenterY > item.quadCenterY + refH * 0.35
                        guard strictlyBetweenY else { return false }
                        let xOv = min(colMaxX, other.box.maxX) - max(colMinX, other.box.minX)
                        return xOv > min(colMaxX - colMinX, other.box.width) * 0.25
                    }
                    if hasInterveningLine { continue }
                    
                    let score = abs(gap)
                    if score < bestScore {
                        bestScore = score
                        bestClusterIdx = idx
                    }
                }
            }
            
            if let idx = bestClusterIdx {
                let sep = needsSpaceBetween(clusters[idx].text, item.text, lang: item.sourceLang) ? " " : ""
                clusters[idx].text += sep + item.text
                clusters[idx].unionBox = clusters[idx].unionBox.union(item.box)
                clusters[idx].lastLineBox = item.box
                clusters[idx].lastLineCenterY = item.quadCenterY
                clusters[idx].lastBottomLeftY = item.bottomLeft.y
                clusters[idx].lastBottomMidY = item.bottomMidY
                clusters[idx].lastTrueLineH = item.trueLineHeight
                clusters[idx].leftX = min(clusters[idx].leftX, item.box.minX)
                clusters[idx].rightX = max(clusters[idx].rightX, item.box.maxX)
                clusters[idx].lineCount += 1
            } else {
                clusters.append(HorizontalCluster(
                    text: item.text,
                    unionBox: item.box,
                    lastLineBox: item.box,
                    lastLineCenterY: item.quadCenterY,
                    lastBottomLeftY: item.bottomLeft.y,
                    lastBottomMidY: item.bottomMidY,
                    lastTrueLineH: item.trueLineHeight,
                    leftX: item.box.minX,
                    rightX: item.box.maxX,
                    lineCount: 1,
                    sourceLang: item.sourceLang,
                    isMenuRow: isMenuRow
                ))
            }
        }
        
        var blocks: [OCRBlock] = []
        var counter = 1
        
        for c in clusters {
            let overlay = needsOverlayFor(text: c.text, sourceLang: c.sourceLang)
            blocks.append(OCRBlock(
                id: counter,
                originalText: c.text,
                translatedText: overlay ? "" : c.text,
                boundingBox: c.unionBox,
                sourceLang: c.sourceLang,
                needsOverlay: overlay
            ))
            counter += 1
        }
        
        for v in mergedVertical {
            let overlay = needsOverlayFor(text: v.text, sourceLang: v.lang)
            blocks.append(OCRBlock(
                id: counter,
                originalText: v.text,
                translatedText: overlay ? "" : v.text,
                boundingBox: v.box,
                sourceLang: v.lang,
                needsOverlay: overlay
            ))
            counter += 1
        }
        
        return blocks
    }
    
    private static func needsSpaceBetween(_ a: String, _ b: String, lang: AppLanguage) -> Bool {
        if lang == .ko || lang == .en { return true }
        guard let lastChar = a.last, let firstChar = b.first else { return false }
        return lastChar.isASCII && firstChar.isASCII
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
                    self.statusText = loadedBot != nil ? "ANE + Qwen 3B 就緒 (v2.6)" : "Qwen 模型載入失敗，請重載"
                }
            }
        } else {
            isModelReady = false
            statusText = "ANE 就緒 (v2.6・可選載 Qwen 3B)"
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
    
    func speakAutoDetect(_ text: String, hintLang: AppLanguage? = nil) {
        if let hintLang {
            speak(text, localeID: hintLang.speechLocaleID)
            return
        }
        let detected = ScriptLanguageDetector.detect(
            text: text,
            imageHasKana: ScriptLanguageDetector.containsKana(text),
            imageHasHangul: ScriptLanguageDetector.containsHangul(text)
        )
        speak(text, localeID: detected.speechLocaleID)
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
    
    /// 疊字渲染引擎（原地微調防重疊不飄移 ＋ 統一字級 ＋ 實心深黑底）
    func renderTranslatedOverlay(blocks: [OCRBlock]) -> UIImage {
        let format = UIGraphicsImageRendererFormat()
        format.scale = 1.0
        let renderer = UIGraphicsImageRenderer(size: size, format: format)
        
        var drawItems: [(block: OCRBlock, rect: CGRect)] = blocks
            .filter { $0.needsOverlay }
            .map { block in
                let box = block.boundingBox
                let rectW = max(16.0, box.width * size.width)
                let rectH = max(14.0, box.height * size.height)
                let rectX = box.origin.x * size.width
                let rectY = (1.0 - box.origin.y - box.height) * size.height
                let padX = max(2.0, min(6.0, rectW * 0.02))
                let bgRect = CGRect(
                    x: max(0, rectX - padX),
                    y: max(0, rectY),
                    width: min(size.width - max(0, rectX - padX), rectW + padX * 2),
                    height: min(size.height - max(0, rectY), rectH)
                )
                return (block, bgRect)
            }
            .sorted { $0.rect.minY < $1.rect.minY }
        
        // 1. 溫和原地防重疊（雙邊微縮切開共享邊界，確保每一道菜精準對齊右側價錢不飄移）
        let minGap = max(2.0, size.height * 0.0012)
        if drawItems.count > 1 {
            for i in 0..<(drawItems.count - 1) {
                for j in (i + 1)..<drawItems.count {
                    let rI = drawItems[i].rect
                    let rJ = drawItems[j].rect
                    let overlapX = min(rI.maxX, rJ.maxX) - max(rI.minX, rJ.minX)
                    let minW = min(rI.width, rJ.width)
                    guard minW > 0, overlapX > minW * 0.15 else { continue }
                    
                    if rJ.minY < rI.maxY + minGap {
                        let overlap = (rI.maxY + minGap) - rJ.minY
                        let trimI = min(overlap * 0.5, rI.height * 0.25)
                        drawItems[i].rect.size.height = max(12.0, rI.height - trimI)
                        
                        let newMinYJ = drawItems[i].rect.maxY + minGap
                        let remainingH = rJ.maxY - newMinYJ
                        drawItems[j].rect.origin.y = min(newMinYJ, max(0, size.height - 12.0))
                        drawItems[j].rect.size.height = max(12.0, remainingH)
                    }
                }
            }
        }
        
        // 2. 預先計算全局中位數字級上限，防止畫面忽大忽小
        func computeBestFontSize(for text: String, in bgRect: CGRect, cap: CGFloat) -> CGFloat {
            let padX = max(4.0, min(10.0, bgRect.width * 0.025))
            let padY = max(2.0, min(6.0, bgRect.height * 0.04))
            let innerW = max(10.0, bgRect.width - padX * 2)
            let innerH = max(10.0, bgRect.height - padY * 2)
            let isMultiLine = (bgRect.height > size.height * 0.022 && text.count > 8)
            
            let charCount = CGFloat(max(1, text.count))
            var fSize: CGFloat = isMultiLine
                ? min(max(11.0, sqrt((innerW * innerH) / (charCount * 1.25))), cap)
                : max(10.0, min(innerH * 0.74, cap))
            
            let nsStr = text as NSString
            while fSize > 8.5 {
                let pStyle = NSMutableParagraphStyle()
                pStyle.alignment = text.count > 5 ? .left : .center
                pStyle.lineBreakMode = .byWordWrapping
                pStyle.lineSpacing = isMultiLine ? max(1.2, fSize * 0.15) : 0.0
                let attrs: [NSAttributedString.Key: Any] = [
                    .font: UIFont.systemFont(ofSize: fSize, weight: .semibold),
                    .paragraphStyle: pStyle
                ]
                let bounding = nsStr.boundingRect(
                    with: CGSize(width: innerW, height: .greatestFiniteMagnitude),
                    options: [.usesLineFragmentOrigin, .usesFontLeading],
                    attributes: attrs,
                    context: nil
                )
                if bounding.height <= innerH && (isMultiLine || bounding.width <= innerW) {
                    break
                }
                fSize -= max(0.7, fSize * 0.06)
            }
            return fSize
        }
        
        let hardMaxCap = max(36.0, size.height * 0.030)
        let rawSizes: [CGFloat] = drawItems.map { item in
            let str = item.block.translatedText.isEmpty ? item.block.originalText : item.block.translatedText
            return computeBestFontSize(for: str, in: item.rect, cap: hardMaxCap)
        }
        let sortedSizes = rawSizes.sorted()
        let unifiedCap: CGFloat = sortedSizes.isEmpty
            ? hardMaxCap
            : min(hardMaxCap, sortedSizes[sortedSizes.count / 2] * 1.22)
        
        // 3. 繪製高遮蔽率深黑底與統一字級白字
        return renderer.image { ctx in
            draw(in: CGRect(origin: .zero, size: size))
            let cgContext = ctx.cgContext
            
            for (index, item) in drawItems.enumerated() {
                let block = item.block
                let bgRect = item.rect
                let displayStr = block.translatedText.isEmpty ? block.originalText : block.translatedText
                
                let corner = max(3.0, min(8.0, min(bgRect.width, bgRect.height) * 0.15))
                let path = UIBezierPath(roundedRect: bgRect, cornerRadius: corner)
                cgContext.setFillColor(UIColor(white: 0.07, alpha: 0.96).cgColor)
                cgContext.addPath(path.cgPath)
                cgContext.fillPath()
                
                let padX = max(4.0, min(10.0, bgRect.width * 0.025))
                let padY = max(2.0, min(6.0, bgRect.height * 0.04))
                let innerW = max(10.0, bgRect.width - padX * 2)
                let innerH = max(10.0, bgRect.height - padY * 2)
                let isMultiLine = (bgRect.height > size.height * 0.022 && displayStr.count > 8)
                
                let finalFontSize = min(rawSizes[index], unifiedCap)
                
                let pStyle = NSMutableParagraphStyle()
                pStyle.alignment = displayStr.count > 5 ? .left : .center
                pStyle.lineBreakMode = .byWordWrapping
                pStyle.lineSpacing = isMultiLine ? max(1.2, finalFontSize * 0.15) : 0.0
                
                let attrs: [NSAttributedString.Key: Any] = [
                    .font: UIFont.systemFont(ofSize: finalFontSize, weight: .semibold),
                    .foregroundColor: UIColor.white,
                    .paragraphStyle: pStyle
                ]
                
                let nsStr = displayStr as NSString
                let bounding = nsStr.boundingRect(
                    with: CGSize(width: innerW, height: .greatestFiniteMagnitude),
                    options: [.usesLineFragmentOrigin, .usesFontLeading],
                    attributes: attrs,
                    context: nil
                )
                
                let drawHeight = min(innerH, ceil(bounding.height))
                let textRect = CGRect(
                    x: bgRect.origin.x + padX,
                    y: bgRect.origin.y + max(padY, (bgRect.height - drawHeight) / 2.0),
                    width: innerW,
                    height: drawHeight
                )
                
                cgContext.saveGState()
                cgContext.clip(to: bgRect.insetBy(dx: 1.5, dy: 1.0))
                nsStr.draw(with: textRect, options: [.usesLineFragmentOrigin, .usesFontLeading], attributes: attrs, context: nil)
                cgContext.restoreGState()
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
    
    // Apple ANE 多語系分組佇列設定
    @State private var translationConfig: TranslationSession.Configuration?
    @State private var pendingANETask: ActiveANETask = .none
    @State private var pendingOCRGroups: [(source: AppLanguage, blockIDs: [Int])] = []
    @State private var currentOCRGroup: (source: AppLanguage, blockIDs: [Int])?
    @State private var ocrBatchStartTime: CFAbsoluteTime = 0
    
    // 圖片 OCR 與排版模式狀態（預設「菜單逐行」，確保點菜永遠不黏團）
    @State private var ocrLayoutMode: OCRLayoutMode = .lineByLine
    @State private var cachedRawOCRItems: [RawOCRItem] = []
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
            .onChange(of: ocrLayoutMode) { _, _ in
                if !cachedRawOCRItems.isEmpty {
                    rebuildBlocksFromCacheAndTranslate()
                }
            }
            .translationTask(translationConfig) { session in
                await executeANETranslation(using: session)
            }
        }
    }
    
    // MARK: - 分頁 1：圖片菜單翻譯
    private var imageTranslationView: some View {
        ScrollView {
            VStack(spacing: 10) {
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
                
                // 置頂顯眼模式切換列：菜單逐行（獨立單點發音）vs 文章段落（整句合併）
                Picker("排版模式", selection: $ocrLayoutMode) {
                    ForEach(OCRLayoutMode.allCases) { mode in
                        Text(mode.rawValue).tag(mode)
                    }
                }
                .pickerStyle(.segmented)
                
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
                                Text("\(ocrLayoutMode.rawValue)清單（共 \(ocrBlocks.count) 項）")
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
                                            Text("[\(block.id)｜\(block.sourceLang.rawValue)] \(block.originalText)")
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
                                                
                                                Button {
                                                    speech.speakAutoDetect(block.originalText, hintLang: block.sourceLang)
                                                } label: {
                                                    Image(systemName: "speaker.wave.2.fill")
                                                        .font(.caption2.bold())
                                                }
                                                .buttonStyle(.bordered)
                                                .tint(.blue)
                                                .controlSize(.mini)
                                            }
                                            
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
                        Text("預設「菜單逐行」自動拆分雙語菜名，每道菜獨立聽發音\n拍解說牌可一鍵切「文章段落」免重拍整句翻譯")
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
        blockExplanations[block.id] = "🧠 正在解讀此項..."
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
                        triggerSingleANE(task: .voiceSingle, explicitSource: voiceSourceLang == targetLang ? nil : voiceSourceLang)
                    }
                } else {
                    voiceTranslated = ""
                    speech.startRecording(localeID: voiceSourceLang.speechLocaleID) { _ in
                        triggerSingleANE(task: .voiceSingle, explicitSource: voiceSourceLang == targetLang ? nil : voiceSourceLang)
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
                        let detected = ScriptLanguageDetector.detect(
                            text: manualInput,
                            imageHasKana: ScriptLanguageDetector.containsKana(manualInput),
                            imageHasHangul: ScriptLanguageDetector.containsHangul(manualInput)
                        )
                        triggerSingleANE(task: .manualSingle, explicitSource: detected == targetLang ? nil : detected)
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
    
    // MARK: - 多語系分組 ANE 翻譯佇列
    private func rebuildBlocksFromCacheAndTranslate() {
        blockExplanations = [:]
        selectedBlockID = nil
        let rebuilt = OCRLayoutEngine.buildBlocks(from: cachedRawOCRItems, targetLang: targetLang, mode: ocrLayoutMode)
        ocrBlocks = rebuilt
        if rebuilt.isEmpty {
            ocrStatus = "未偵測到清晰文字，可點上方「↻」旋轉 90° 或「↕」翻轉 180°"
        } else {
            startOCRTranslationQueue()
        }
    }
    
    private func startOCRTranslationQueue() {
        ocrBatchStartTime = CFAbsoluteTimeGetCurrent()
        pendingOCRGroups = []
        currentOCRGroup = nil
        
        var updated = ocrBlocks
        var grouped: [AppLanguage: [Int]] = [:]
        
        for i in updated.indices {
            let raw = updated[i].originalText.trimmingCharacters(in: .whitespacesAndNewlines)
            if ScriptLanguageDetector.isMarketPrice(raw) {
                updated[i].translatedText = (targetLang == .zhTW) ? "時價" : raw
            } else if updated[i].sourceLang == targetLang || ScriptLanguageDetector.isPureNumberOrPrice(raw) {
                updated[i].translatedText = raw
            } else {
                grouped[updated[i].sourceLang, default: []].append(updated[i].id)
            }
        }
        ocrBlocks = updated
        
        pendingOCRGroups = grouped
            .map { (source: $0.key, blockIDs: $0.value) }
            .sorted { $0.blockIDs.count > $1.blockIDs.count }
        
        triggerNextOCRGroup()
    }
    
    private func triggerNextOCRGroup() {
        guard !pendingOCRGroups.isEmpty else {
            currentOCRGroup = nil
            pendingANETask = .none
            isANETranslating = false
            if let baseImg = capturedImage {
                exportedImage = baseImg.renderTranslatedOverlay(blocks: ocrBlocks)
            }
            let elapsed = CFAbsoluteTimeGetCurrent() - ocrBatchStartTime
            ocrStatus = String(format: "完成（%.2f 秒）！v2.6・%@", elapsed, ocrLayoutMode.rawValue)
            return
        }
        
        let nextGroup = pendingOCRGroups.removeFirst()
        currentOCRGroup = nextGroup
        pendingANETask = .ocrBatch
        isANETranslating = true
        ocrStatus = "ANE 正在翻譯 \(nextGroup.source.rawValue)（\(nextGroup.blockIDs.count) 項）..."
        
        let src = nextGroup.source.localeLanguage
        let tgt = targetLang.localeLanguage
        if translationConfig?.source == src && translationConfig?.target == tgt {
            translationConfig?.invalidate()
        } else {
            translationConfig = TranslationSession.Configuration(source: src, target: tgt)
        }
    }
    
    private func triggerSingleANE(task: ActiveANETask, explicitSource: AppLanguage?) {
        pendingOCRGroups = []
        currentOCRGroup = nil
        pendingANETask = task
        let src = explicitSource?.localeLanguage
        let tgt = targetLang.localeLanguage
        if translationConfig?.source == src && translationConfig?.target == tgt {
            translationConfig?.invalidate()
        } else {
            translationConfig = TranslationSession.Configuration(source: src, target: tgt)
        }
    }
    
    private func executeANETranslation(using session: TranslationSession) async {
        let taskToRun = pendingANETask
        guard taskToRun != .none else { return }
        pendingANETask = .none
        isANETranslating = true
        
        do {
            switch taskToRun {
            case .ocrBatch:
                guard let activeGroup = currentOCRGroup, let baseImg = capturedImage else {
                    isANETranslating = false
                    return
                }
                let targetIDSet = Set(activeGroup.blockIDs)
                var requests: [TranslationSession.Request] = []
                for block in ocrBlocks where targetIDSet.contains(block.id) {
                    requests.append(TranslationSession.Request(sourceText: block.originalText, clientIdentifier: "\(block.id)"))
                }
                
                if !requests.isEmpty {
                    let responses = try await session.translations(from: requests)
                    var map: [Int: String] = [:]
                    for res in responses {
                        if let idStr = res.clientIdentifier, let idNum = Int(idStr) {
                            map[idNum] = res.targetText
                        }
                    }
                    var updated = ocrBlocks
                    for i in updated.indices {
                        if let rawTr = map[updated[i].id] {
                            updated[i].translatedText = CulinaryPostProcessor.polish(
                                rawTr,
                                original: updated[i].originalText,
                                target: targetLang
                            )
                        }
                    }
                    ocrBlocks = updated
                    exportedImage = baseImg.renderTranslatedOverlay(blocks: updated)
                }
                
                DispatchQueue.main.async {
                    self.triggerNextOCRGroup()
                }
                
            case .voiceSingle:
                defer { isANETranslating = false }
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
                defer { isANETranslating = false }
                let input = manualInput.trimmingCharacters(in: .whitespacesAndNewlines)
                guard !input.isEmpty else { return }
                let response = try await session.translate(input)
                manualOutput = CulinaryPostProcessor.polish(response.targetText, original: input, target: targetLang)
                
            case .none:
                isANETranslating = false
            }
        } catch {
            let errMsg = "ANE 提示：\(error.localizedDescription)"
            if taskToRun == .ocrBatch {
                ocrStatus = errMsg
                DispatchQueue.main.async {
                    self.triggerNextOCRGroup()
                }
            } else {
                isANETranslating = false
                if taskToRun == .voiceSingle { voiceTranslated = errMsg }
                else if taskToRun == .manualSingle { manualOutput = errMsg }
            }
        }
    }
    
    // MARK: - 雙通道高解析 OCR（Pass 1 全圖 ＋ Pass 2 2×2 重疊原生畫質切塊補捉遠景看板）
    private func processImageOCR(_ image: UIImage, allowRotateRetry: Bool) {
        guard let rawCG = image.cgImage else { return }
        ocrStatus = allowRotateRetry ? "正在執行全圖＋2×2 高解析切塊掃描..." : "已旋轉畫面，正在重新掃描..."
        ocrBlocks = []
        cachedRawOCRItems = []
        blockExplanations = [:]
        selectedBlockID = nil
        pendingOCRGroups = []
        currentOCRGroup = nil
        exportedImage = image
        
        DispatchQueue.global(qos: .userInitiated).async {
            let pass1 = OCRLayoutEngine.runVisionOCR(
                on: rawCG,
                tileNormalizedRect: CGRect(x: 0, y: 0, width: 1, height: 1),
                minConfidence: 0.25,
                minTextHeight: 0.003
            )
            
            let tileDefs: [CGRect] = [
                CGRect(x: 0.00, y: 0.00, width: 0.56, height: 0.56),
                CGRect(x: 0.44, y: 0.00, width: 0.56, height: 0.56),
                CGRect(x: 0.00, y: 0.44, width: 0.56, height: 0.56),
                CGRect(x: 0.44, y: 0.44, width: 0.56, height: 0.56)
            ]
            
            let imgW = CGFloat(rawCG.width)
            let imgH = CGFloat(rawCG.height)
            let lock = NSLock()
            let group = DispatchGroup()
            var tileItems: [RawOCRItem] = []
            
            for tile in tileDefs {
                group.enter()
                DispatchQueue.global(qos: .userInitiated).async {
                    defer { group.leave() }
                    let px = floor(tile.origin.x * imgW)
                    let py = floor((1.0 - tile.origin.y - tile.height) * imgH)
                    let pw = floor(tile.width * imgW)
                    let ph = floor(tile.height * imgH)
                    let cropPixelRect = CGRect(x: px, y: py, width: pw, height: ph)
                    guard pw > 64, ph > 64, let croppedCG = rawCG.cropping(to: cropPixelRect) else { return }
                    
                    let actualNormRect = CGRect(
                        x: px / imgW,
                        y: 1.0 - (py + ph) / imgH,
                        width: pw / imgW,
                        height: ph / imgH
                    )
                    let found = OCRLayoutEngine.runVisionOCR(
                        on: croppedCG,
                        tileNormalizedRect: actualNormRect,
                        minConfidence: 0.30,
                        minTextHeight: 0.008
                    )
                    lock.lock()
                    tileItems.append(contentsOf: found)
                    lock.unlock()
                }
            }
            group.wait()
            
            var combined = pass1
            for candidate in tileItems {
                let isDuplicate = combined.contains { existing in
                    OCRLayoutEngine.boxesSignificantlyOverlap(existing.box, candidate.box)
                }
                if !isDuplicate {
                    combined.append(candidate)
                }
            }
            
            if combined.count < 2 && allowRotateRetry {
                Task { @MainActor in
                    let flipped = image.rotated(degrees: 180)
                    self.skipNextImageChange = true
                    self.capturedImage = flipped
                    self.processImageOCR(flipped, allowRotateRetry: false)
                }
                return
            }
            
            let splitItems = combined.flatMap { OCRLayoutEngine.splitMixedBilingualLine($0) }
            
            let hasKana = splitItems.contains { ScriptLanguageDetector.containsKana($0.text) }
            let hasHangul = splitItems.contains { ScriptLanguageDetector.containsHangul($0.text) }
            let taggedItems: [RawOCRItem] = splitItems.map { item in
                var copy = item
                copy.sourceLang = ScriptLanguageDetector.detect(
                    text: item.text,
                    imageHasKana: hasKana,
                    imageHasHangul: hasHangul
                )
                return copy
            }
            
            Task { @MainActor in
                self.cachedRawOCRItems = taggedItems
                self.rebuildBlocksFromCacheAndTranslate()
            }
        }
    }
}
