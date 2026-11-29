import SwiftUI

struct ContentView: View {
    @State private var inputText: String = ""
    @State private var translatedText: String = "等待輸入或載入本地端模型..."
    @State private var selectedMode: String = "居酒屋/菜單模式"
    
    let modes = ["居酒屋/菜單模式", "日常口語模式", "商務/技術模式"]
    
    var body: some View {
        NavigationView {
            VStack(spacing: 16) {
                Picker("翻譯語境", selection: $selectedMode) {
                    ForEach(modes, id: \.self) { mode in
                        Text(mode)
                    }
                }
                .pickerStyle(.segmented)
                .padding(.horizontal)
                
                VStack(alignment: .leading, spacing: 6) {
                    Text("原文輸入（日文 / 韓文 / 英文）")
                        .font(.caption)
                        .foregroundColor(.secondary)
                    
                    TextEditor(text: $inputText)
                        .frame(height: 140)
                        .padding(8)
                        .background(Color(.systemGray6))
                        .cornerRadius(12)
                }
                .padding(.horizontal)
                
                Button(action: {
                    if inputText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                        translatedText = "請先輸入要翻譯的文字 (；一_一)"
                    } else {
                        translatedText = "【\(selectedMode)測試成功】\n已收到原文：\(inputText)\n\n下一步將接入本地 4-bit 量化模型進行離線推論。"
                    }
                }) {
                    Text("離線秒翻")
                        .font(.headline)
                        .foregroundColor(.white)
                        .frame(maxWidth: .infinity)
                        .padding()
                        .background(Color.blue)
                        .cornerRadius(12)
                }
                .padding(.horizontal)
                
                VStack(alignment: .leading, spacing: 6) {
                    Text("翻譯結果（完全離線運行）")
                        .font(.caption)
                        .foregroundColor(.secondary)
                    
                    ScrollView {
                        Text(translatedText)
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .padding()
                    }
                    .frame(maxHeight: .infinity)
                    .background(Color(.systemGray6))
                    .cornerRadius(12)
                }
                .padding(.horizontal)
                .padding(.bottom)
            }
            .navigationTitle("極客離線翻譯機")
        }
    }
}
