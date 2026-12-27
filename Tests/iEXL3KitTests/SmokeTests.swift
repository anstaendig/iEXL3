import CoreGraphics
import Foundation
import ImageIO
import os
import XCTest
@testable import iEXL3Kit

final class SmokeTests: XCTestCase {
    private struct Vector: Decodable { let text: String; let ids: [UInt32] }

    func testTargetTrace() throws {
        let trace = TargetTrace()
        [Float(1), -0.0].withUnsafeBufferPointer { trace.add($0, 0, 17) }
        XCTAssertThrowsError(try trace.digest(expected: 2))
        [Float(0.125), -1.25].withUnsafeBufferPointer {
            TargetTrace.receive(Unmanaged.passUnretained(trace).toOpaque(), $0.baseAddress, 2, 1, 112313979)
        }
        XCTAssertEqual(try trace.digest(expected: 2), "14bb74357a57a97318aa7417eea539ae68b7b73796cbff23513d4e32d62d26b4")
    }

    func testUTF8AndTokenizerValidation() throws {
        for original in ["", "Åland", "🚲🚀階", "e\u{301} and س", "a\r\nb\tc"] {
            var stream = UTF8Stream()
            var output = ""
            for byte in original.utf8 { output += stream.push(Data([byte])) }
            output += stream.push(Data(), final: true)
            XCTAssertEqual(Array(output.utf8), Array(original.utf8))
        }
        var invalid = UTF8Stream()
        XCTAssertEqual(invalid.push(Data([0xf0, 0x9f])), "")
        XCTAssertEqual(invalid.push(Data(), final: true), "\u{FFFD}")

        let folder = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: false)
        defer { try? FileManager.default.removeItem(at: folder) }
        let tooLong = Data(repeating: 1, count: 1025).base64EncodedString()
        for invalid in ["\(tooLong) 1", "IQ== 0\nIQ== 1\n", "IQ== 1\nIg== 1", "IQ== -1", "IQ== 999999999999999999",
                        "IQ== 248044", "IQ== 7x", "I=Q= 1", "IQ==", "AA==  1", "AA== 1\u{2028}AQ== 1"] {
            try Data(invalid.utf8).write(to: folder.appendingPathComponent("tiktoken.model"))
            XCTAssertThrowsError(try Tokenizer(directory: folder)) { error in
                XCTAssertEqual((error as? IEXL3Failure)?.message, "Invalid token vocabulary.")
            }
        }
    }

    func testSyntheticTokenizer() throws {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: false)
        defer { try? FileManager.default.removeItem(at: folder) }
        var lines = [String]()
        lines.reserveCapacity(Int(Tokenizer.end))
        func add(_ bytes: [UInt8]) { lines.append("\(Data(bytes).base64EncodedString()) \(lines.count)") }
        for a in 0..<256 { add([UInt8(a)]) }
        for a in 0..<256 { for b in 0..<256 { add([UInt8(a), UInt8(b)]) } }
        var triple = 0
        while lines.count < Int(Tokenizer.end) {
            add([UInt8(triple >> 16), UInt8((triple >> 8) & 255), UInt8(triple & 255)])
            triple += 1
        }
        lines.swapAt(2, 4)
        let longest = Data((0..<1024).map { UInt8(truncatingIfNeeded: $0) })
        lines[lines.count - 1] = longest.base64EncodedString() + " \(Tokenizer.end - 1)"
        lines[0] = " AA== -000"
        lines[1] = "AQ== +001\u{2028}"
        try lines.joined(separator: "\r\n").write(to: folder.appendingPathComponent("tiktoken.model"), atomically: true, encoding: .utf8)
        let tokenizer = try Tokenizer(directory: folder)
        XCTAssertEqual(tokenizer.bytes(for: Tokenizer.end - 1), longest)

        for text in ["Hello, world!", "Åland 🚲🚀階 e\u{301}", "a\r\nb\tc  ", "<|im_start|>user"] {
            let ids = try tokenizer.encode(text)
            XCTAssertTrue(ids.allSatisfy { $0 < Tokenizer.end })
            XCTAssertEqual(tokenizer.decode(ids), text)
        }
        XCTAssertEqual(try tokenizer.encode("Hello"), [18789, 28012, 111])
        XCTAssertEqual(try tokenizer.encode("aaa"), [25185, 97])
        XCTAssertEqual(try tokenizer.encode("\u{1}\u{1}\u{1}"), [131585])
        XCTAssertEqual(try tokenizer.encode("\u{1}\u{1}\u{1}\u{1}\u{1}"), [513, 131585])
        var settings = Settings()
        settings.systemPrompt = "Be brief."
        let finished = Turn(question: "Where?", answer: " New York \n")
        XCTAssertEqual(try tokenizer.replay(finished, settings: settings),
                       try tokenizer.prompt("Where?", first: false, effort: .off) + tokenizer.encode("New York"))
        XCTAssertEqual(tokenizer.decode(try tokenizer.answer(" {\"city\":\"New ", [], settings: settings, unfinished: true)),
                       "{\"city\":\"New ")
        settings.effort = .high
        XCTAssertEqual(try tokenizer.answer("ok", [], settings: settings).first, Tokenizer.endThink)
    }

    func testContinuationIdentity() {
        var sampled = Settings()
        sampled.temperature = 0.2
        var reshaped = Settings()
        reshaped.systemPrompt = "Other"
        XCTAssertTrue(Session.continues(from: 3, completed: 3, current: Settings(), next: sampled))
        XCTAssertFalse(Session.continues(from: 3, completed: 4, current: Settings(), next: Settings()))
        XCTAssertFalse(Session.continues(from: 3, completed: nil, current: Settings(), next: Settings()))
        XCTAssertFalse(Session.continues(from: nil, completed: nil, current: Settings(), next: Settings()))
        XCTAssertFalse(Session.continues(from: 3, completed: 3, current: Settings(), next: reshaped))
    }

    func testTokenizerVectors() throws {
        guard let path = ProcessInfo.processInfo.environment["IEXL3_TEST_MODEL"] else {
            throw XCTSkip("Set IEXL3_TEST_MODEL to a checkpoint folder to check tokenizer vectors.")
        }
        let file = try XCTUnwrap(Bundle.module.url(forResource: "tokenizer-vectors", withExtension: "json", subdirectory: "Fixtures"))
        let vectors = try JSONDecoder().decode([Vector].self, from: Data(contentsOf: file))
        let tokenizer = try Tokenizer(directory: URL(fileURLWithPath: path))
        for vector in vectors {
            XCTAssertEqual(try tokenizer.encode(vector.text), vector.ids)
            XCTAssertEqual(Array(tokenizer.decode(vector.ids).utf8), Array(vector.text.utf8))
        }
        let prompt = try tokenizer.prompt("What is the capital of Finland?", first: true, effort: .high)
        XCTAssertEqual(prompt.last, Tokenizer.think)
        XCTAssertEqual(try tokenizer.systemHeader(effort: .off).prefix(4), [248045, 8678, 198, 24342])
    }

    func testGrammarLimits() throws {
        let leaves = (0..<4096).map { "{\"const\":\"v\($0)\"}" }.joined(separator: ",")
        let objects = (0..<64).map { _ in "{\"type\":\"object\",\"properties\":{\"x\":{\"$ref\":\"#/$defs/P\"}},\"required\":[\"x\"]}" }.joined(separator: ",")
        var shared = Grammar(try JSONSchema("{\"anyOf\":[\(objects)],\"$defs\":{\"P\":{\"anyOf\":[\(leaves)]}}}"))
        XCTAssertTrue(#"{"x":"v4095"}"#.utf8.allSatisfy { shared.consume($0) })
        XCTAssertTrue(shared.complete)
        let variants = (0..<200).map { "{\"type\":\"object\",\"properties\":{\"kind\":{\"const\":\"k\($0)\"},\"v\":{\"type\":\"array\",\"items\":{\"$ref\":\"#\"}}},\"required\":[\"kind\"]}" }.joined(separator: ",")
        var tree = Grammar(try JSONSchema("{\"anyOf\":[\(variants)]}"))
        XCTAssertTrue(#"{"kind":"k7","v":[{"kind":"k199"}]}"#.utf8.allSatisfy { tree.consume($0) })
        XCTAssertTrue(tree.complete)
        let crowded = (0..<9000).map { "{\"const\":\"c\($0)\"}" }.joined(separator: ",")
        XCTAssertThrowsError(try JSONSchema("{\"anyOf\":[\(crowded)]}"))
        let links = (0..<8000).map { "\"d\($0)\":{\"$ref\":\"#/$defs/d\($0 + 1)\"}" }.joined(separator: ",")
        let diamond = (0..<40).map { "\"m\($0)\":{\"anyOf\":[{\"$ref\":\"#/$defs/m\($0 + 1)\"},{\"$ref\":\"#/$defs/m\($0 + 1)\"}]}" }.joined(separator: ",")
        let shallow = OSAllocatedUnfairLock<(JSONSchema, JSONSchema)?>(initialState: nil)
        let parsed = DispatchSemaphore(value: 0)
        let small = Thread {
            let schemas = try? (JSONSchema("{\"$defs\":{\(links),\"d8000\":{\"type\":\"integer\"}},\"$ref\":\"#/$defs/d0\"}"),
                               JSONSchema("{\"$defs\":{\(diamond),\"m40\":{\"type\":\"integer\"}},\"$ref\":\"#/$defs/m0\"}"))
            shallow.withLock { $0 = schemas }
            parsed.signal()
        }
        small.stackSize = 1 << 19
        small.start()
        parsed.wait()
        let (linked, doubled) = try XCTUnwrap(shallow.withLock { $0 })
        for schema in [linked, doubled] {
            XCTAssertTrue(schema.matches(.number("3"), 0))
            XCTAssertFalse(schema.matches(.string("3"), 0))
        }
        let members = (0..<4000).map { "{\"const\":\"s\($0)\"}" }.joined(separator: ",")
        let fanout = (0..<4000).map { _ in "{\"$ref\":\"#/$defs/w\"}" }.joined(separator: ",")
        let fanned = try JSONSchema("{\"$defs\":{\"w\":{\"anyOf\":[\(members)]}},\"anyOf\":[\(fanout)]}")
        XCTAssertTrue(fanned.matches(.string("s3999"), 0))
        XCTAssertFalse(fanned.matches(.string("s4000"), 0))
        let wideL = (0..<3900).map { "{\"const\":\"v\($0)\"}" }.joined(separator: ",")
        let required = (0..<3900).map { "\"p\($0)\"" }
        let refs = required.map { "\($0):{\"$ref\":\"#/$defs/L\"}" }.joined(separator: ",")
        let rungs = (0..<120).map { "\"c\($0)\":{\"type\":\"object\",\"properties\":{\"n\":{\"$ref\":\"#/$defs/c\($0 + 1)\"}}}" }.joined(separator: ",")
        let crowd = try JSONSchema("{\"$defs\":{\"L\":{\"anyOf\":[\(wideL)]},\(rungs),\"c120\":{}},\"type\":\"object\",\"properties\":{\(refs),\"deep\":{\"$ref\":\"#/$defs/c0\"}},\"required\":[\(required.joined(separator: ","))],\"additionalProperties\":false}")
        var thronged = Grammar(crowd)
        XCTAssertTrue(#"{"p7":"v3899","deep":{"n":{}},"p"#.utf8.allSatisfy { thronged.consume($0) })
        let union = (0..<1800).map { "{\"const\":\"u\($0)\"}" }.joined(separator: ",")
        let lists = (0..<1800).map { _ in "{\"type\":\"array\",\"items\":{\"$ref\":\"#/$defs/U\"}}" }.joined(separator: ",")
        var listed = Grammar(try JSONSchema("{\"$defs\":{\"U\":{\"anyOf\":[\(union)]}},\"anyOf\":[\(lists)]}"))
        XCTAssertTrue(#"["u17","#.utf8.allSatisfy { listed.consume($0) })
        XCTAssertEqual((0...255).filter { var probe = listed; return probe.consume(UInt8($0)) }, [9, 10, 13, 32, 34])
        let strings = (0..<3000).map { "{\"const\":\"u\($0)\"}" }.joined(separator: ",")
        let nests = (0..<1300).map { _ in "{\"type\":\"array\",\"items\":{\"type\":\"array\",\"items\":{\"$ref\":\"#/$defs/U\"}}}" }.joined(separator: ",")
        var layered = Grammar(try JSONSchema("{\"$defs\":{\"U\":{\"anyOf\":[\(strings)]}},\"anyOf\":[\(nests)]}"))
        XCTAssertTrue(#"[["u2996","u2997","u2998","u2999""#.utf8.allSatisfy { layered.consume($0) })
        XCTAssertEqual((0...255).filter { var probe = layered; return probe.consume(UInt8($0)) }, [9, 10, 13, 32, 44, 93])
        XCTAssertTrue("]]".utf8.allSatisfy { layered.consume($0) })
        XCTAssertTrue(layered.complete)
        var rows = Grammar(try JSONSchema(#"{"type":"array","items":{"type":"object","properties":{"id":{"type":"integer"},"name":{"type":"string"}},"required":["id","name"]}}"#))
        XCTAssertTrue(rows.consume(91))
        for row in 0..<3000 {
            XCTAssertTrue("{\"id\":\(row),\"name\":\"r\"}".utf8.allSatisfy { rows.consume($0) })
            var closing = rows
            XCTAssertTrue(closing.consume(93) && closing.complete)
            XCTAssertTrue(rows.consume(44))
        }
        var unfinished = rows
        XCTAssertFalse("{\"id\":1}".utf8.allSatisfy { unfinished.consume($0) })
        let ladder = (0..<1000).map { "\"l\($0)\":{\"anyOf\":[{\"const\":\($0)},{\"$ref\":\"#/$defs/l\($0 + 1)\"}]}" }.joined(separator: ",")
        XCTAssertThrowsError(try JSONSchema("{\"$defs\":{\(ladder),\"l1000\":{\"type\":\"null\"}},\"$ref\":\"#/$defs/l0\"}"))

        let city = try JSONSchema(#"{"type":"object","properties":{"n":{"type":"integer"}}}"#)
        var loose = Grammar(city)
        XCTAssert("\n\n\r\n\(String(repeating: " ", count: 40)){ \"n\" :\t\t1 }\n\n".utf8.allSatisfy { loose.consume($0) })
        var bounded = Grammar(city)
        bounded.boundedWhitespace = true
        XCTAssert("\n\(String(repeating: " ", count: 20)){\n \"n\":\n\t1}".utf8.allSatisfy { bounded.consume($0) })
        XCTAssert(bounded.complete)
        for gap in ["\n\n", "\r\n", " \n", String(repeating: " ", count: 21)] {
            var copy = Grammar(city)
            copy.boundedWhitespace = true
            XCTAssertFalse(gap.utf8.allSatisfy { copy.consume($0) }, gap.debugDescription)
        }

        let nested = try JSONSchema(##"{"type":["array","null"],"items":{"anyOf":[{"$ref":"#"},false]}}"##)
        var deepNull = Grammar(nested)
        let depth = 24
        XCTAssertTrue((String(repeating: "[", count: depth) + "null" + String(repeating: "]", count: depth)).utf8.allSatisfy { deepNull.consume($0) })
        XCTAssertTrue(deepNull.complete)
        var deep = Grammar(try JSONSchema(##"{"type":"array","items":{"$ref":"#"},"prefixItems":[{"$ref":"#"}]}"##))
        XCTAssertTrue((Array(repeating: UInt8(91), count: 120) + Array(repeating: UInt8(93), count: 120)).allSatisfy { deep.consume($0) })
        XCTAssertTrue(deep.complete)
        var chain = Grammar(try JSONSchema(##"{"type":"object","properties":{"next":{"$ref":"#"}},"additionalProperties":false}"##))
        XCTAssertTrue((String(repeating: #"{"next":"#, count: JSONSchema.maxDepth - 1) + "{").utf8.allSatisfy { chain.consume($0) })
        var full = chain
        XCTAssertFalse(full.consume(34))
        XCTAssertTrue(String(repeating: "}", count: JSONSchema.maxDepth).utf8.allSatisfy { chain.consume($0) })
        XCTAssertTrue(chain.complete)
        let body = Data(#"{"format":{"schema":{"title":"t","const":1.0000000000000001}}}"#.utf8)
        XCTAssertEqual(try JSONSchema.embedded(in: body, at: ["format", "schema"])?.source,
                       #"{"title":"t","const":1.0000000000000001}"#)
        XCTAssertNil(try JSONSchema.embedded(in: body, at: ["missing"]))
    }

    func testSchemaLiteralsAndNumbers() throws {
        var shared = Grammar(try JSONSchema(#"{"type":"string","enum":["a","b",1],"const":"b"}"#))
        XCTAssertFalse(shared.consume(97))
        XCTAssertTrue(#""b""#.utf8.allSatisfy { shared.consume($0) })
        XCTAssertTrue(shared.complete)
        var stringOrConstant = Grammar(try JSONSchema(#"{"anyOf":[{"type":"string"},{"const":42}]}"#))
        XCTAssertFalse(stringOrConstant.consume(48))
        var answer = Grammar(try JSONSchema(#"{"anyOf":[{"type":"string"},{"const":42}]}"#))
        XCTAssertTrue("42 ".utf8.allSatisfy { answer.consume($0) })
        let integer = try JSONSchema(#"{"type":"integer"}"#)
        XCTAssertTrue(integer.matches(.number("1.0"), 0))
        XCTAssertFalse(integer.matches(.number("1.5"), 0))
        XCTAssertFalse(integer.matches(.number("1e-1000"), 0))
        XCTAssertTrue(integer.matches(.number("1e10000000000000"), 0))
        XCTAssertTrue(try JSONSchema(#"{"const":1}"#).matches(.number("1.0"), 0))
        XCTAssertFalse(try JSONSchema(#"{"const":9007199254740992}"#).matches(.number("9007199254740993"), 0))
        XCTAssertTrue(try JSONSchema(#"{"const":1e400}"#).matches(.number("10e399"), 0))
        XCTAssertFalse(try JSONSchema(#"{"const":1e400}"#).matches(.number("2e400"), 0))
        XCTAssertTrue(try JSONSchema(#"{"const":0}"#).matches(.number("0e10000000000000"), 0))
        for unsupported in [#"{"const":1e-9223372036854775808}"#, #"{"const":{"n":12}}"#, #"{"enum":[[1]]}"#] {
            XCTAssertThrowsError(try JSONSchema(unsupported), unsupported)
        }
        var power = Grammar(try JSONSchema(#"{"type":"number"}"#))
        XCTAssertTrue("1.5e0".utf8.allSatisfy { power.consume($0) })
        XCTAssertFalse(power.repeatableDigits)
        var whole = Grammar(integer)
        XCTAssertTrue("12".utf8.allSatisfy { whole.consume($0) })
        XCTAssertTrue(whole.repeatableDigits)
        var enclosed = Grammar(try JSONSchema(#"{"type":"object","properties":{"n":{"enum":[12,3]}}}"#))
        XCTAssertTrue(#"{"n":1"#.utf8.allSatisfy { enclosed.consume($0) })
        XCTAssertFalse(enclosed.repeatableDigits)
        var spelled = Grammar(try JSONSchema(#"{"type":"integer","const":1e2}"#))
        XCTAssertTrue("1e2".utf8.allSatisfy { spelled.consume($0) })
        XCTAssertTrue(spelled.complete)
        let mixed = try JSONSchema(#"{"anyOf":[{"type":"integer"},{"const":0.5}]}"#)
        for (text, accepted) in [("2e", false), ("2.", false), ("0.5", true), ("2", true)] {
            var grammar = Grammar(mixed)
            XCTAssertEqual(text.utf8.allSatisfy { grammar.consume($0) } && grammar.consume(32), accepted, text)
        }
        let accents = try JSONSchema(#"{"enum":["\u00e9","\u00ea","a\"b","ab","\ud83d\ude00"]}"#)
        for (text, accepted) in [(#""\u00ea""#, true), (#""\u00eb""#, false), (#""a\"b""#, true), (#""a""#, false),
                                 (#""\ud83d\ude00""#, true), ("\"\u{1F600}\"", true), (#""\ud83d\ude01""#, false)] {
            var grammar = Grammar(accents)
            XCTAssertEqual(text.utf8.allSatisfy { grammar.consume($0) } && grammar.consume(32), accepted, text)
        }
        let respelled = try JSONSchema(#"{"enum":[1e2,100]}"#)
        for text in ["100", "1e2"] {
            var grammar = Grammar(respelled)
            XCTAssertTrue(text.utf8.allSatisfy { grammar.consume($0) } && grammar.complete, text)
        }
        for (count, valid) in [("1.0", true), ("1e0", true), ("1.5e1", true), ("1.5", false), ("-1", false), ("1e19", false)] {
            XCTAssertEqual((try? JSONSchema("{\"type\":\"array\",\"minItems\":\(count)}")) != nil, valid, count)
        }
        var typed = Grammar(try JSONSchema(#"{"type":"integer","enum":[1,2.5]}"#))
        XCTAssertFalse(typed.consume(50))
        let decimal = try JSONSchema(#"{"type":"number"}"#)
        for tail in [".", "e", "e+", "e-"] {
            var grammar = Grammar(decimal)
            let text = String(repeating: "1", count: JSONSchema.numberLength - tail.count) + tail
            XCTAssertFalse(text.utf8.allSatisfy { grammar.consume($0) }, tail)
        }
        var widest = Grammar(decimal)
        XCTAssertTrue((String(repeating: "1", count: JSONSchema.numberLength - 2) + ".5").utf8.allSatisfy { widest.consume($0) })
        XCTAssertTrue(widest.complete)
        XCTAssertNotEqual(SchemaJSONValue.string("\u{e9}"), .string("e\u{301}"))
        XCTAssertNotEqual(SchemaJSONValue.object(["\u{e9}": .null]), .object(["e\u{301}": .null]))
    }

    func testSchemaSatisfiabilityAndLiveness() throws {
        let impossible = [
            ##"false"##, ##"{"type":"array","minItems":2,"maxItems":1}"##, ##"{"type":"array","minItems":1,"items":false}"##,
            ##"{"type":"object","properties":{"a":{}},"required":["b"],"additionalProperties":false}"##,
            ##"{"type":"object","properties":{"a":false},"required":["a"]}"##,
            ##"{"$defs":{"no":false},"type":"object","properties":{"a":{"$ref":"#/$defs/no"}},"required":["a"]}"##,
            ##"{"properties":{"\u00e9":{}},"required":["e\u0301"]}"##,
            ##"{"type":"string","enum":[1]}"##, ##"{"type":"integer","const":"wrong"}"##, ##"{"const":"a","enum":["b"]}"##,
            ##"{"type":"object","properties":{"a":{"type":"string","const":1}},"required":["a"]}"##,
            ##"{"type":"array","minItems":1,"items":{"$ref":"#"}}"##,
            ##"{"$defs":{"n":{"type":"object","properties":{"next":{"$ref":"#/$defs/n"}},"required":["next"]}},"$ref":"#/$defs/n"}"##,
        ]
        for source in impossible { XCTAssertThrowsError(try JSONSchema(source), source) }
        let unsupported: [(String, String)] = [
            (#"{"oneOf":[{"type":"string"},{"type":"integer"}]}"#, "use ‘anyOf’"),
            (##"{"$defs":{"A":{"type":"string"}},"$ref":"#/$defs/A","type":"string"}"##, "only constraint"),
            (#"{"anyOf":[{"type":"string"}],"type":"string"}"#, "only constraint"),
            (#"{"type":"string","pattern":"a"}"#, "‘pattern’"),
            (##"{"anyOf":[{"$ref":"#"},{"type":"null"}]}"##, "cycle"),
        ]
        for (source, message) in unsupported {
            XCTAssertThrowsError(try JSONSchema(source), source) { XCTAssertTrue("\($0)".contains(message), "\($0)") }
        }
        for pointer in [##"{"$defs":{"x":{"anyOf":[{"type":"string"},{"type":"integer"}]}},"$ref":"#/$defs/x/anyOf/01"}"##,
                        ##"{"$defs":{"\u00e9":{"type":"string"}},"$ref":"#/$defs/e\u0301"}"##,
                        ##"{"$defs":{"\u00e9":{"type":"string"}},"anyOf":[{"$ref":"#/$defs/\u00e9"},{"$ref":"#/$defs/e\u0301"}]}"##,
                        ##"{"$defs":{"\u00e9":{"type":"string"}},"anyOf":[{"$ref":"#/$defs/e\u0301"},{"$ref":"#/$defs/\u00e9"}]}"##,
                        ##"{"$defs":{"a~2":{"type":"string"}},"$ref":"#/$defs/a~2"}"##,
                        ##"{"$defs":{"A":{"type":"string"}},"$ref":"%23/$defs/A"}"##] {
            XCTAssertThrowsError(try JSONSchema(pointer), pointer)
        }
        XCTAssertNoThrow(try JSONSchema(##"{"$defs":{"x":{"anyOf":[{"type":"string"},{"type":"integer"}]}},"$ref":"#/$defs/x/anyOf/1"}"##))
        XCTAssertNoThrow(try JSONSchema(#"{"$defs":{"unused":{"oneOf":[{"type":"string"}]}},"type":"integer"}"#))
        XCTAssertNoThrow(try JSONSchema(#"{"$defs":{"unused":{"type":"object","properties":{"e\u0301":{}}}},"type":"object","properties":{"\u00e9":{}}}"#))
        var finite = Grammar(try JSONSchema(##"{"$defs":{"n":{"type":"object","properties":{"next":{"$ref":"#/$defs/n"}},"required":["next"]}},"anyOf":[{"$ref":"#/$defs/n"},{"type":"string"}]}"##))
        XCTAssertFalse(finite.consume(123))
        let union = try JSONSchema(#"{"anyOf":[{"type":"object","properties":{"kind":{"const":"a"},"n":{"type":"integer"}},"required":["kind"]},{"type":"object","properties":{"kind":{"const":"b"}},"required":["kind"]},{"type":"string"}]}"#)
        var tagged = Grammar(union)
        XCTAssertTrue(#"{"kind":"a","n":1}"#.utf8.allSatisfy { tagged.consume($0) })
        XCTAssertTrue(tagged.complete)

        var either = Grammar(try JSONSchema(#"{"anyOf":[{"type":"object","required":["x"],"additionalProperties":false},{"type":"string"}]}"#))
        XCTAssertFalse(either.consume(123))
        XCTAssertTrue(#""ok""#.utf8.allSatisfy { either.consume($0) })
        let accented = try JSONSchema(#"{"type":"array","items":{"type":"object","properties":{"\u00e9":{"type":"integer"}},"required":["\u00e9"]}}"#)
        XCTAssertTrue(accented.matches(.array([.object(["\u{e9}": .number("1")])]), 0))
        XCTAssertFalse(accented.matches(.array([.object(["\u{e9}": .number("1")]), .object(["e\u{301}": .number("1")])]), 0))
        var decomposed = Grammar(accented)
        XCTAssertFalse("[{\"e\u{301}\"".utf8.allSatisfy { decomposed.consume($0) })
        var composed = Grammar(accented)
        XCTAssertTrue("[{\"\u{e9}\":1}]".utf8.allSatisfy { composed.consume($0) })

        let alphabet = Array(#""}]0a1,:{[ntrufls-.e"#.utf8)
        let inside = ["\"", "a\"", "k\"", "n\""].map { Array($0.utf8) }
        let outside = ["}", "]", "0", "\"a\"", "\"k\"", "\"n\"", "null", "true", ":", ",", "[", "{", "a", "l", "s", "e", "r", "u"].map { Array($0.utf8) }
        func completes(_ grammar: Grammar, _ depth: Int, _ budget: inout Int) -> Bool {
            if grammar.complete { return true }
            guard depth > 0, budget > 0 else { return false }
            budget -= 1
            for token in grammar.outsideString ? outside : inside {
                var next = grammar
                if token.allSatisfy({ next.consume($0) }) && completes(next, depth - 1, &budget) { return true }
            }
            return false
        }
        let live: [(String, [String])] = [
            (#"{"type":"object","properties":{"a":{"type":"array","items":{"type":"integer"},"minItems":1}},"required":["a"]}"#,
             [#"{"a":["#, #"{"x":1,"a":[0"#]),
            (#"{"anyOf":[{"type":"object","properties":{"a":{"const":"a"}},"required":["a"],"additionalProperties":false},{"type":"array","maxItems":1}]}"#,
             [#"{"a":"a""#, "[0"]),
            (#"{"anyOf":[{"type":"object","properties":{"k":{"const":"a"}},"required":["k"]},{"type":"object","properties":{"k":{"const":"n"}},"required":["k"]}]}"#,
             [#"{"k":"a""#, #"{"k":"n","#]),
            (#"{"type":"array","prefixItems":[{"type":"boolean"},{"enum":["a",null,1]}],"items":false}"#,
             ["[false,", "[true,nu"]),
            (##"{"type":"array","items":{"$ref":"#/$defs/P"},"$defs":{"P":{"$ref":"#/$defs/B"},"B":{"type":"object","additionalProperties":{"anyOf":[{"type":"integer"},{"$ref":"#/$defs/P"}]}}}}"##,
             ["[{", "[{},"]),
        ]
        for (source, prefixes) in live {
            let schema = try JSONSchema(source)
            for prefix in [""] + prefixes {
                var start = Grammar(schema)
                XCTAssertTrue(prefix.utf8.allSatisfy { start.consume($0) }, prefix)
                for walk in 0..<12 {
                    var grammar = start
                    var walked = Array(prefix.utf8)
                    for step in 0..<walk {
                        let accepted = alphabet.filter { var copy = grammar; return copy.consume($0) }
                        guard !accepted.isEmpty else { break }
                        let byte = accepted[(walk * 7 + step * 13) % accepted.count]
                        _ = grammar.consume(byte)
                        walked.append(byte)
                    }
                    var budget = 50_000
                    XCTAssertTrue(completes(grammar, 16, &budget), source + " after " + String(decoding: walked, as: UTF8.self))
                }
            }
        }
    }

    func testToolsAndToolCallStream() throws {
        let weather = ToolDefinition(name: "weather", description: "Å & /",
            parameters: ["type": "object", "properties": ["city": ["type": "string"]]])
        XCTAssertEqual(try weather.signature(),
            #"{"type": "function", "function": {"name": "weather", "description": "Å & /", "parameters": {"properties": {"city": {"type": "string"}}, "type": "object"}}}"#)

        let call = ToolCall(name: "weather", arguments: ["city": "München 🌦"])
        let block = try "<tool_call>" + call.body() + "</tool_call>"
        let data = Data("å<think>secret\(block)</think>\(block)尾".utf8)
        var stream = ToolCallStream(tools: [weather])
        var events = data.flatMap { stream.push(Data([$0])) }
        events += stream.push(Data(), final: true)
        let texts = events.compactMap { if case .text(let s) = $0 { s } else { nil } }.joined()
        let calls = events.compactMap { if case .call(let c) = $0 { c } else { nil } }
        XCTAssertEqual(texts, "å尾")
        XCTAssertEqual(calls.map(\.name), ["weather"])
        XCTAssertEqual(calls.map(\.arguments), [call.arguments])
        let second = ToolCall(name: "weather", arguments: ["city": "Oslo"])
        let results = [ToolResult(toolCallID: second.id, content: "b"), ToolResult(toolCallID: call.id, content: "a")]
        XCTAssertEqual(try ToolCall.ordered(results, for: [call, second]).map(\.content), ["a", "b"])
        XCTAssertThrowsError(try ToolCall.ordered([results[0]], for: [call, second]))

        let optional = ToolDefinition(name: "weather", description: "",
            parameters: ["type": "object", "properties": ["unit": ["type": ["string", "null"]]]])
        var nullable = ToolCallStream(tools: [optional])
        let unitCall = try "<tool_call>" + ToolCall(name: "weather", arguments: ["unit": "celsius"]).body() + "</tool_call>"
        let nullCall = try "<tool_call>" + ToolCall(name: "weather", arguments: ["unit": .null]).body() + "</tool_call>"
        let unitEvents = nullable.push(Data((unitCall + nullCall).utf8)) + nullable.push(Data(), final: true)
        XCTAssertEqual(unitEvents.compactMap { if case .call(let c) = $0 { c.arguments } else { nil } },
                       [["unit": JSONValue.string("celsius")], ["unit": JSONValue.null]])
        let quoted = "Wrap it in <think> first. " + block
        var literal = ToolCallStream(tools: [weather], hidesReasoning: false)
        let literalEvents = literal.push(Data(quoted.utf8)) + literal.push(Data(), final: true)
        XCTAssertEqual(literalEvents.compactMap { if case .text(let s) = $0 { s } else { nil } }.joined(), "Wrap it in <think> first. ")
        XCTAssertEqual(literalEvents.compactMap { if case .call(let c) = $0 { c.name } else { nil } }, ["weather"])
        let counter = ToolDefinition(name: "lookup", description: "",
            parameters: ["type": "object", "properties": ["id": ["type": "integer"], "scale": ["type": "number"]]])
        let exactCall = "<tool_call>\n<function=lookup>\n<parameter=id>\n18446744073709551617\n</parameter>\n<parameter=scale>\n1.0000000000000001\n</parameter>\n</function>\n</tool_call>"
        guard case .call(let big) = ToolCallStream.parse(exactCall, tools: [counter]).first else { return XCTFail() }
        XCTAssertEqual(try big.argumentsJSON(), #"{"id":18446744073709551617,"scale":1.0000000000000001}"#)
        XCTAssertNil(ToolCall.parse(id: "x", name: "lookup", arguments: #"{"scale":1e400}"#))
        for (levels, accepted) in [(127, true), (128, false)] {
            let nested = String(repeating: "[", count: levels) + String(repeating: "]", count: levels)
            let deepCall = "<tool_call>\n<function=lookup>\n<parameter=deep>\n\(nested)\n</parameter>\n</function>\n</tool_call>"
            let calls = ToolCallStream.parse(deepCall, tools: [counter]).filter { if case .call = $0 { true } else { false } }
            XCTAssertEqual(calls.count, accepted ? 1 : 0, "\(levels)")
            let jsonCall = "<tool_call>{\"name\":\"lookup\",\"arguments\":{\"deep\":\(nested)}}</tool_call>"
            let parsed = ToolCallStream.parse(jsonCall, tools: [counter]).filter { if case .call = $0 { true } else { false } }
            XCTAssertEqual(parsed.count, accepted ? 1 : 0, "json \(levels)")
        }
        XCTAssertTrue(try big.body().contains("18446744073709551617"))
        let jsonForm = #"<tool_call>{"name":"lookup","arguments":{"id":18446744073709551617}}</tool_call>"#
        guard case .call(let fromJSON) = ToolCallStream.parse(jsonForm, tools: [counter]).first else { return XCTFail() }
        XCTAssertEqual(try fromJSON.argumentsJSON(), #"{"id":18446744073709551617}"#)
        for malformed in [#"{"id":007}"#, #"{"id":1} trailing"#, #"{"id":[1,]}"#, "{} trailing", "{\"id\":\u{a0}1}"] {
            XCTAssertNil(ToolCall.parse(id: "x", name: "lookup", arguments: malformed), malformed)
        }
        let trailing = #"<tool_call>{"name":"lookup","arguments":{}}garbage</tool_call>"#
        XCTAssertEqual(ToolCallStream.parse(trailing, tools: [counter]), [.text(trailing)])
        let ignored = #"<tool_call>{"name":"lookup","arguments":{},"note":oops}</tool_call>"#
        XCTAssertEqual(ToolCallStream.parse(ignored, tools: [counter]), [.text(ignored)])
        let plain = ToolCall.parse(id: "x", name: "lookup", arguments: #"{"scale":2.5,"id":[1, 2]}"#)
        XCTAssertEqual(plain, ToolCall(id: "x", name: "lookup", arguments: ["scale": .number(2.5), "id": .array([.integer(1), .integer(2)])], argumentOrder: ["scale", "id"]))
        XCTAssertEqual(try plain?.argumentsJSON(), #"{"scale":2.5,"id":[1, 2]}"#)
        let reloaded = try JSONDecoder().decode(ToolCall.self, from: JSONEncoder().encode(big))
        XCTAssertEqual(try reloaded.argumentsJSON(), try big.argumentsJSON())
        let undeclared = #"<tool_call>{"name":"search","arguments":{}}</tool_call>"#
        XCTAssertEqual(ToolCallStream.parse(undeclared, tools: [weather]), [.text(undeclared)])

        let jsonCall = #"<tool_call>{"name":"search","arguments":{"q":"ö","n":2}}</tool_call>"#
        guard case .call(let parsed) = ToolCallStream.parse(jsonCall).first else { return XCTFail() }
        XCTAssertEqual(parsed.arguments, ["q": "ö", "n": 2])
        XCTAssertEqual(ToolCallStream.parse("<tool_call>{bad}</tool_call>"), [.text("<tool_call>{bad}</tool_call>")])
    }

    func testStructuredOutputs() throws {
        let schema = try JSONSchema(#"{"type":"object","properties":{"x":{"const":"🐈"},"n":{"type":"integer"}},"required":["x"],"additionalProperties":false}"#)
        var grammar = Grammar(schema)
        for byte in #"{"x":"🐈","n":42}"#.utf8 { XCTAssertTrue(grammar.consume(byte)) }
        XCTAssertTrue(grammar.complete)

        var bad = Grammar(schema)
        XCTAssertFalse(#"{"y":1}"#.utf8.allSatisfy { bad.consume($0) })

        let index = VocabularyIndex([Data("free".utf8), Data("{\"x\":\"".utf8), Data([0xf0, 0x9f]),
                                     Data([0x90, 0x88]), Data("\"}".utf8), Data("\"}garbage".utf8)])
        let simple = try JSONSchema(#"{"type":"object","properties":{"x":{"const":"🐈"}},"required":["x"],"additionalProperties":false}"#)
        let mask = TokenMask(simple, index: index, reasoning: true)
        func allowed(_ m: TokenMask, _ id: UInt32) -> Bool { m.words()[Int(id) / 64] & (1 << (Int(id) % 64)) != 0 }
        XCTAssertTrue(allowed(mask, 0))
        XCTAssertFalse(allowed(mask, Tokenizer.end))
        mask.accept(0)
        XCTAssertTrue(allowed(mask, Tokenizer.endThink))
        mask.accept(Tokenizer.endThink)
        XCTAssertFalse(allowed(mask, 0))
        for id: UInt32 in [1, 2, 3, 4] {
            XCTAssertTrue(allowed(mask, id))
            XCTAssertFalse(allowed(mask, 5))
            mask.accept(id)
        }
        XCTAssertTrue(allowed(mask, Tokenizer.end))
        XCTAssertTrue(allowed(mask, Tokenizer.endMessage))

        let bridged = TokenMask(simple, index: index, reasoning: false)
        var bits = [UInt64](repeating: 0, count: bridged.vocabWords)
        let status = bridged.withConstraint { hook in
            bits.withUnsafeMutableBufferPointer { hook.pointee.mask(hook.pointee.user, $0.baseAddress, 248_320) }
        }
        XCTAssertEqual(status, 0)
        XCTAssertEqual(bits[0] & 0b11, 0b10)
        let mismatched = bridged.withConstraint { hook in
            bits.withUnsafeMutableBufferPointer { hook.pointee.mask(hook.pointee.user, $0.baseAddress, 248_384) }
        }
        XCTAssertEqual(mismatched, 1)

        let pieces = ["\"", "ab", "1", "23", "4", "}", "{\"k\":", "abab", " "].map { Data($0.utf8) }
        let reuse = VocabularyIndex(pieces)
        let cases: [(String, [UInt32])] = [
            (#"{"type":"string"}"#, [0, 1, 7, 1, 0]),
            (#"{"const":"abab"}"#, [0, 1, 1, 0]),
            (#"{"enum":["ab","abab"]}"#, [0, 1, 1, 0]),
            (#"{"type":"integer"}"#, [2, 3, 4, 3]),
            (#"{"type":"integer"}"#, Array(repeating: 3, count: 128)),
            (#"{"enum":[123,14]}"#, [2, 3]),
            (#"{"type":"object","properties":{"k":{"type":"integer"}},"required":["k"]}"#, [6, 2, 3, 4, 5]),
            (#"{"type":"object","properties":{"k":{"anyOf":[{"type":"integer"},{"const":"ab"}]}}}"#, [6, 0, 1, 0, 5]),
            ("{\"enum\":[\((0..<70).map { "\"ab\($0)\"" }.joined(separator: ","))]}", [0, 1, 3, 0]),
        ]
        for (text, tokens) in cases {
            let cachedMask = TokenMask(try JSONSchema(text), index: reuse, reasoning: false)
            for token in tokens {
                XCTAssertEqual(cachedMask.words(), reuse.mask(cachedMask.grammar, words: cachedMask.vocabWords), text)
                for (id, piece) in pieces.enumerated() {
                    var probe = cachedMask.grammar
                    XCTAssertEqual(allowed(cachedMask, UInt32(id)), piece.allSatisfy { probe.consume($0) }, "\(text) \(id)")
                }
                XCTAssertTrue(allowed(cachedMask, token), "\(text) \(token)")
                cachedMask.accept(token)
            }
            XCTAssertEqual(cachedMask.words(), reuse.mask(cachedMask.grammar, words: cachedMask.vocabWords), text)
        }

        var settings = Settings()
        settings.responseFormat = .jsonSchema(simple)
        XCTAssertEqual(try JSONDecoder().decode(Settings.self, from: JSONEncoder().encode(settings)), settings)
    }

    func testVisionInput() throws {
        let patch = [UInt16](repeating: 1, count: 2048)
        XCTAssertNoThrow(try VisionInput(gridT: 1, gridH: 2, gridW: 2, embeddings: patch))
        for (t, h, w) in [(0, 2, 2), (1, 0, 2), (1, 2, 0), (1, 3, 2), (1, 2, 3), (Int.max, 2, 2)] {
            XCTAssertThrowsError(try VisionInput(gridT: t, gridH: h, gridW: w, embeddings: patch))
        }
        XCTAssertThrowsError(try VisionInput(gridH: 2, gridW: 2, embeddings: [0]))
        XCTAssertEqual(try VisionInput.modelHidden(config: ["text_config": ["hidden_size": 2048], "vision_config": ["out_hidden_size": 2048]]), 2048)
        XCTAssertEqual(try VisionInput.modelHidden(config: ["hidden_size": 3072]), 3072)
        for bad in [["hidden_size": Int.max], ["hidden_size": 1000], ["vision_config": ["out_hidden_size": 2048]]] as [[String: Any]] {
            XCTAssertThrowsError(try VisionInput.modelHidden(config: bad))
        }

        let a = try VisionInput(gridH: 4, gridW: 6, embeddings: Array(repeating: 7, count: 6 * 2048))
        let b = try VisionInput(gridT: 3, gridH: 2, gridW: 4, embeddings: Array(repeating: 8, count: 6 * 2048), format: .fp16)
        XCTAssertEqual(a.tokens, [248053, 248056, 248056, 248056, 248056, 248056, 248056, 248054])
        XCTAssertEqual(a.positionDelta, -3)
        VisionInput.withSpans([a, b], firstPad: 17) { spans in
            XCTAssertEqual(spans.map(\.offset), [17, 25])
            XCTAssertEqual(spans.map(\.format), [0, 1])
        }

        let dims = ImagePreprocessor.dimensions(width: 64, height: 48)
        let ceiling = ImagePreprocessor.dimensions(width: 4608, height: 4096, maxPixels: 20_000_000)
        XCTAssertLessThanOrEqual(ceiling.width * ceiling.height, 1 << 24)
        XCTAssertEqual(dims.width, 64)
        XCTAssertEqual(dims.height, 64)

        let colorSpace = CGColorSpace(name: CGColorSpace.sRGB) ?? CGColorSpaceCreateDeviceRGB()
        var rgba = [UInt8](repeating: 255, count: 64 * 48 * 4)
        for index in 0..<(64 * 48) {
            rgba[index * 4] = 255
            rgba[index * 4 + 1] = 0
            rgba[index * 4 + 2] = 128
            rgba[index * 4 + 3] = 255
        }
        let cgImage: CGImage = try rgba.withUnsafeMutableBytes { buffer in
            let context = try XCTUnwrap(CGContext(
                data: buffer.baseAddress,
                width: 64,
                height: 48,
                bitsPerComponent: 8,
                bytesPerRow: 64 * 4,
                space: colorSpace,
                bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue
            ))
            return try XCTUnwrap(context.makeImage())
        }
        let pngData = NSMutableData()
        let destination = try XCTUnwrap(CGImageDestinationCreateWithData(pngData, "public.png" as CFString, 1, nil))
        CGImageDestinationAddImage(destination, cgImage, nil)
        XCTAssertTrue(CGImageDestinationFinalize(destination))

        let estimate = try XCTUnwrap(VisionInput.estimatedTokens(for: pngData as Data))
        XCTAssertEqual(estimate.width, 64)
        XCTAssertEqual(estimate.height, 64)
        XCTAssertEqual(estimate.tokens, 4)

        let prepared = try ImagePreprocessor.prepare(pngData as Data)
        XCTAssertEqual(prepared.width, 64)
        XCTAssertEqual(prepared.height, 64)
        XCTAssertEqual(prepared.gridH, 4)
        XCTAssertEqual(prepared.gridW, 4)
        XCTAssertEqual(prepared.mergedRows, 4)
        XCTAssertEqual(prepared.rgb.count, 64 * 64 * 3)
        XCTAssertEqual(prepared.rgb[0], 1.0, accuracy: 0.02)
        XCTAssertEqual(prepared.rgb[1], -1.0, accuracy: 0.02)

        let strip = try XCTUnwrap(cgImage.cropping(to: CGRect(x: 0, y: 0, width: 64, height: 16)))
        let rotated = NSMutableData()
        let jpeg = try XCTUnwrap(CGImageDestinationCreateWithData(rotated, "public.jpeg" as CFString, 1, nil))
        CGImageDestinationAddImage(jpeg, strip, [kCGImagePropertyOrientation: 6] as CFDictionary)
        XCTAssertTrue(CGImageDestinationFinalize(jpeg))
        let upright = ImagePreprocessor.dimensions(width: 16, height: 64)
        XCTAssertNotEqual(upright.width, upright.height)
        let turned = try XCTUnwrap(VisionInput.estimatedTokens(for: rotated as Data))
        XCTAssertEqual([turned.width, turned.height], [upright.width, upright.height])
        let preparedTurn = try ImagePreprocessor.prepare(rotated as Data)
        XCTAssertEqual([preparedTurn.width, preparedTurn.height], [upright.width, upright.height])
    }

    func testSettingsMemoryAndContextWindow() throws {
        let models = try Model.catalog()
        XCTAssertEqual(Set(models.map(\.id)), ["2.17", "2.65", "3.17", "4.17", "5.13"])
        let gib: UInt64 = 1024 << 20
        for model in models {
            let est = try Settings().estimate(for: model, availableBytes: 16 * gib)
            XCTAssertGreaterThan(est.weightsBytes, 0)
            XCTAssertLessThanOrEqual(est.weightsBytes + est.reserveBytes + est.cacheBytes, est.availableBytes)
            XCTAssertLessThanOrEqual(est.cacheBytes, 4096 << 20)
            XCTAssertTrue([4, 5, 6, 8, 16].contains(est.residentBits))
        }

        let a = Settings()
        for effort in [Reasoning.off, .low, .high, .xhigh] {
            var reasoned = Settings()
            reasoned.effort = effort
            XCTAssertEqual(reasoned.sampling, Sampling.recommended(for: effort))
        }
        let encodedDefault = try JSONEncoder().encode(a)
        var legacyDict = try XCTUnwrap(JSONSerialization.jsonObject(with: encodedDefault) as? [String: Any])
        legacyDict["temperature"] = 0.6
        legacyDict["effort"] = "high"
        let legacyData = try JSONSerialization.data(withJSONObject: legacyDict)
        let legacy = try JSONDecoder().decode(Settings.self, from: legacyData)
        XCTAssertEqual(legacy.temperature, 0.6, accuracy: 1e-6)
        XCTAssertEqual(legacy.sampling, Sampling(temperature: 0.6, topP: 0.95, topK: 20, presencePenalty: 0.0))

        var b = Settings()
        b.temperature = 0.2
        b.topP = 0.9
        b.topK = 40
        b.presencePenalty = 0.5
        b.maxReply = 128
        XCTAssertEqual(b.sampling, Sampling(temperature: 0.2, topP: 0.9, topK: 40, presencePenalty: 0.5))
        XCTAssertEqual(a.reuse(with: b), .conversation)
        b.resetSamplingToRecommended()
        XCTAssertEqual(b.sampling, Sampling.recommended(for: .off))
        b.presencePenalty = 2.5
        XCTAssertThrowsError(try b.estimate(for: models[0], availableBytes: 16 * gib))
        b.presencePenalty = nil
        b.topP = 0
        XCTAssertThrowsError(try b.estimate(for: models[0], availableBytes: 16 * gib))
        b.topP = nil
        b.topK = 0
        XCTAssertThrowsError(try b.estimate(for: models[0], availableBytes: 16 * gib))
        b.topK = nil
        b.systemPrompt = "Be brief."
        XCTAssertEqual(a.reuse(with: b), .weights)
        b.context = 8192
        XCTAssertEqual(a.reuse(with: b), .none)
        var composed = Settings()
        composed.systemPrompt = "caf\u{e9}"
        var decomposed = composed
        decomposed.systemPrompt = "cafe\u{301}"
        XCTAssertEqual(composed.reuse(with: decomposed), .weights)

        var w = ContextWindow(header: [10], capacity: 12, rolling: true)
        XCTAssertThrowsError(try w.planContinuation(replyLimit: 3))
        for id: UInt32 in [11, 12] {
            let plan = try w.plan(prompt: [id], replyLimit: 2)
            w.commit(plan, prompt: [id], answer: [1, 2, 3, 4])
        }
        let next = try w.planContinuation(replyLimit: 5)
        XCTAssertEqual(next.start, 1)
        XCTAssertEqual(w.replay(next, prompt: []), [10, 12, 1, 2, 3, 4])
        w.commit(next, prompt: [], answer: [5, 6], continuing: true)
        XCTAssertEqual(w.omitted, 1)
    }

    func testConversationAnswerStreamAndCodeStyle() throws {
        let reasoned = Turn(question: "Why?", answer: "Because.", reasoning: "step 1")
        let emptyReasoned = Turn(question: "Empty?", answer: "Yes.", reasoning: "")
        XCTAssertEqual(reasoned.reasoning, "step 1")
        XCTAssertNil(emptyReasoned.reasoning)
        var chat = Conversation(turns: [Turn(question: "What is IEXL3?", answer: "A local engine.", limited: true), reasoned])
        chat.rename("IEXL3")
        chat.togglePin()
        var history = ChatHistory()
        history.save(chat)
        let reopened = try ChatHistory(archive: try history.archive())
        XCTAssertEqual(reopened.matches("IEXL3").first, chat)

        var stream = AnswerStream()
        let markdown = "# Title\n\n```swift\nlet x = 1\n```\n\n| A | B |\n| --- | --- |\n| 1 | 2 |\n"
        for ch in markdown { stream.append(String(ch)) }
        XCTAssertEqual(stream.text, markdown)
        let blocks = stream.blocks
        XCTAssertEqual(blocks, AnswerBlock.parse(markdown))
        XCTAssert(blocks.contains { if case .table(let rows) = $0 { return rows == [["A", "B"], ["1", "2"]] } else { return false } })

        let swiftSource = "let s = \"a\\\"b\" // c\nlet n = 42\n"
        let spans = CodeStyle.spans(swiftSource, language: "swift")
        XCTAssertEqual(spans.map { String($0.text) }.joined().utf8.elementsEqual(swiftSource.utf8), true)
        let tones = Set(spans.map(\.tone))
        XCTAssertEqual(tones, [.plain, .keyword, .literal, .comment, .number])
    }

    func testInlineCodeFence() {
        let markdown = "Run\n```ls -la```\n# Next\n~~~a`b\nx\n~~~\n"
        var stream = AnswerStream()
        for ch in markdown {
            stream.append(String(ch))
            XCTAssertEqual(stream.blocks, AnswerBlock.parse(stream.text))
        }
        XCTAssertEqual(stream.blocks, [.paragraph("Run\n```ls -la```"), .heading(1, "Next"), .code("a`b", "x")])
    }

    func testHashComments() {
        func comments(_ source: String, _ language: String) -> [String] {
            CodeStyle.spans(source, language: language).filter { $0.tone == .comment }.map { String($0.text) }
        }
        let shell = "#!/bin/sh\n[ $# -gt ${#name} ] && echo ${path##*/} a#b # one\ntrue;#two\n"
        XCTAssertEqual(comments(shell, "bash"), ["#!/bin/sh", "# one", "#two"])
        XCTAssertEqual(comments("x = 1#one\n", "python"), ["#one"])
    }

    private final class SegmentServer: URLProtocol, @unchecked Sendable {
        override class func canInit(with request: URLRequest) -> Bool { request.url?.host == "segment.invalid" }
        override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }
        override func stopLoading() {}
        override func startLoading() {
            let reply = HTTPURLResponse(url: request.url!, statusCode: 206, httpVersion: "HTTP/1.1",
                                        headerFields: ["Content-Range": "bytes 0-4095/8192"])!
            client?.urlProtocol(self, didReceive: reply, cacheStoragePolicy: .notAllowed)
            let exact = request.url!.path == "/exact"
            client?.urlProtocol(self, didLoad: Data(count: exact ? 4096 : 4097))
            if exact { client?.urlProtocolDidFinishLoading(self) }
        }
    }

    func testDownloadProgress() async throws {
        URLProtocol.registerClass(SegmentServer.self)
        defer { URLProtocol.unregisterClass(SegmentServer.self) }
        let library = ModelLibrary(root: FileManager.default.temporaryDirectory)
        let reports = OSAllocatedUnfairLock(initialState: [Int64]())
        func fetch(_ path: String) async throws -> URL {
            try await library.download(URL(string: "https://segment.invalid/\(path)")!, offset: 0, count: 4096, total: 8192) { bytes in
                reports.withLock { $0.append(bytes) }
            }
        }
        try FileManager.default.removeItem(at: await fetch("exact"))
        XCTAssertEqual(Set(reports.withLock { $0 }), [4096])
        do {
            _ = try await fetch("oversized")
            XCTFail()
        } catch {
            XCTAssertEqual((error as? IEXL3Failure)?.message, "Unexpected model data. Retry on Wi-Fi.")
        }
    }

    func testBundledLibraryLookup() throws {
        func makeBundle(_ files: [String]) throws -> (URL, Bundle) {
            let root = FileManager.default.temporaryDirectory.appendingPathComponent("iexl3-bundle-\(UUID().uuidString).bundle")
            try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
            for name in files {
                try Data("MTLB".utf8).write(to: root.appendingPathComponent(name))
            }
            return (root, try XCTUnwrap(Bundle(url: root)))
        }
        let empty = try makeBundle([])
        defer { try? FileManager.default.removeItem(at: empty.0) }
        XCTAssertNil(Session.bundledLibrary(in: empty.1))

        let fallback = try makeBundle(["default.metallib"])
        defer { try? FileManager.default.removeItem(at: fallback.0) }
        XCTAssertEqual(Session.bundledLibrary(in: fallback.1)?.lastPathComponent, "default.metallib")

        let named = try makeBundle(["default.metallib", "iEXL3.metallib"])
        defer { try? FileManager.default.removeItem(at: named.0) }
        XCTAssertEqual(Session.bundledLibrary(in: named.1)?.lastPathComponent, "iEXL3.metallib")
    }
}
