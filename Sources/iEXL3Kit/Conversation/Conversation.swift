import Foundation

public struct Conversation: Identifiable, Codable, Equatable, Sendable {
    public let id: UUID
    public var updated: Date
    public var turns: [Turn]
    public private(set) var name: String?
    public private(set) var pinnedAt: Date?

    public var systemPrompt: String?
    private var definitions: [ToolDefinition]?
    public var tools: [ToolDefinition] {
        get { definitions ?? [] }
        set { definitions = newValue.isEmpty ? nil : newValue }
    }

    public init(turns: [Turn] = [], systemPrompt: String? = nil, tools: [ToolDefinition] = []) {
        id = UUID()
        updated = Date()
        self.turns = turns
        self.systemPrompt = systemPrompt
        self.tools = tools
    }

    public var title: String {
        if let name { return name }
        guard let first = turns.first else { return "New chat" }
        return Self.line(first.question)
    }

    private static func line(_ value: String) -> String {
        String(value.prefix(512).split(whereSeparator: \.isWhitespace).joined(separator: " ").prefix(90))
    }

    public mutating func rename(_ value: String) {
        let cleaned = Self.line(value)
        name = cleaned.isEmpty ? nil : cleaned
    }

    public mutating func togglePin() {
        pinnedAt = pinnedAt == nil ? Date() : nil
    }

    public func fork(before turn: Turn.ID) -> (chat: Self, question: String)? {
        guard let index = turns.firstIndex(where: { $0.id == turn }) else { return nil }
        return (Self(turns: Array(turns[..<index]), systemPrompt: systemPrompt, tools: tools), turns[index].question)
    }
}

public struct ChatHistory: Sendable {
    private struct Draft: Sendable {
        let chat: Conversation
        let text: String
        let file: TextAttachment?
    }
    private var saved = [Conversation]()
    private var pending = [Draft]()

    public init() {}

    public init(archive: Data) throws {
        saved = try JSONDecoder().decode([Conversation].self, from: archive)
        guard Set(saved.map(\.id)).count == saved.count else { throw IEXL3Failure("Duplicate chat identifiers.") }
    }

    public func archive() throws -> Data { try JSONEncoder().encode(saved) }
    public var hasDrafts: Bool { !pending.isEmpty }
    public var isEmpty: Bool { saved.isEmpty && pending.isEmpty }
    public func hasDraft(_ id: UUID) -> Bool { pending.contains { $0.chat.id == id } }
    public func isSaved(_ id: UUID) -> Bool { saved.contains { $0.id == id } }

    public mutating func suspend(_ chat: Conversation, text: String, file: TextAttachment?) {
        pending.removeAll { $0.chat.id == chat.id }
        if file != nil || !text.isEmpty { pending.insert(Draft(chat: chat, text: text, file: file), at: 0) }
    }

    public mutating func resume(_ id: UUID) -> (String, TextAttachment?) {
        guard let i = pending.firstIndex(where: { $0.chat.id == id }) else { return ("", nil) }
        let draft = pending.remove(at: i)
        return (draft.text, draft.file)
    }

    public mutating func save(_ item: Conversation) {
        guard !item.turns.isEmpty else { return }
        if let index = saved.firstIndex(where: { $0.id == item.id }) { saved[index] = item }
        else { saved.append(item) }
    }

    public mutating func delete(_ id: UUID) {
        pending.removeAll { $0.chat.id == id }
        saved.removeAll { $0.id == id }
    }

    public func matches(_ query: String) -> [Conversation] {
        let term = query.trimmingCharacters(in: .whitespacesAndNewlines)
        let savedIDs = Set(saved.map(\.id))
        let extra = pending.map(\.chat).filter { !savedIDs.contains($0.id) }
        return (extra + saved).filter { item in
            term.isEmpty || item.title.localizedCaseInsensitiveContains(term) ||
            item.turns.contains {
                $0.question.localizedCaseInsensitiveContains(term) || $0.answer.localizedCaseInsensitiveContains(term)
            } || pending.contains {
                $0.chat.id == item.id && ($0.text.localizedCaseInsensitiveContains(term) ||
                    $0.file?.name.localizedCaseInsensitiveContains(term) == true)
            }
        }.sorted { left, right in
            if left.pinnedAt != right.pinnedAt {
                return (left.pinnedAt ?? .distantPast) > (right.pinnedAt ?? .distantPast)
            }
            return left.updated > right.updated
        }
    }
}
