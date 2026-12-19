import AVFoundation
import Foundation
import FreefallCore
import Speech

/// "Hey Freefall": listens with Apple's speech recognizer, on this Mac only
/// (never Apple's servers), for the wake phrase, then hands over the words
/// said after it. Stopped, the microphone is closed and nothing listens.
/// Call it from the main thread; its callbacks arrive there too.
public final class WakeListener {
    /// The wake phrase was heard.
    public var onWake: (() -> Void)?
    /// The command after the wake phrase; "" when nothing followed it.
    public var onDone: ((String) -> Void)?
    /// Core Audio device to open; nil = the system default input.
    public var deviceID: UInt32?
    public private(set) var running = false

    /// Quiet after the command's last word that ends the command.
    public static let endPause: TimeInterval = 1.5
    /// How long a bare "Hey Freefall" waits for the command.
    public static let commandWait: TimeInterval = 8
    /// A fresh recognition this often while idle: a long transcript slows it down.
    static let restartEvery: TimeInterval = 50

    public enum StartError: Error { case notOnDevice }

    private let engine = AVAudioEngine()
    private var recognizer: SFSpeechRecognizer?
    private let lock = NSLock()  // the audio thread appends to `request`
    private var request: SFSpeechAudioBufferRecognitionRequest?
    private var task: SFSpeechRecognitionTask?
    private var endTimer: Timer?
    private var restartTimer: Timer?
    private var woke = false
    private var command = ""

    public init() {}

    public func start(locale: Locale) throws {
        guard !running else { return }
        guard let r = SFSpeechRecognizer(locale: locale), r.supportsOnDeviceRecognition else {
            throw StartError.notOnDevice
        }
        recognizer = r
        let input = engine.inputNode
        if var id = deviceID, let unit = input.audioUnit {
            _ = AudioUnitSetProperty(unit, kAudioOutputUnitProperty_CurrentDevice, kAudioUnitScope_Global, 0,
                                     &id, UInt32(MemoryLayout<UInt32>.size))
        }
        let fmt = MicStreamer.tapFormat(hardware: input.inputFormat(forBus: 0), node: input.outputFormat(forBus: 0))
        input.installTap(onBus: 0, bufferSize: 1024, format: fmt) { [weak self] buf, _ in
            guard let self else { return }
            self.lock.lock()
            self.request?.append(buf)
            self.lock.unlock()
        }
        do {
            try engine.start()
        } catch {
            input.removeTap(onBus: 0)  // a second tap on bus 0 would crash the next start
            throw error
        }
        running = true
        begin()
    }

    public func stop() {
        guard running else { return }
        running = false
        endTimer?.invalidate()
        restartTimer?.invalidate()
        task?.cancel()
        task = nil
        setRequest(nil)
        engine.inputNode.removeTap(onBus: 0)
        engine.stop()
    }

    /// A fresh recognition: nothing heard yet.
    private func begin() {
        endTimer?.invalidate()
        restartTimer?.invalidate()
        task?.cancel()
        woke = false
        command = ""
        guard running, let recognizer else { return }
        let req = SFSpeechAudioBufferRecognitionRequest()
        req.requiresOnDeviceRecognition = true
        req.shouldReportPartialResults = true
        setRequest(req)
        task = recognizer.recognitionTask(with: req) { [weak self] result, error in
            DispatchQueue.main.async {
                guard let self, self.running, self.isCurrent(req) else { return }
                if let result { self.heard(result.bestTranscription.formattedString) }
                if error != nil || result?.isFinal == true { self.ended() }
            }
        }
        restartTimer = Timer.scheduledTimer(withTimeInterval: Self.restartEvery, repeats: false) { [weak self] _ in
            guard let self, !self.woke else { return }
            self.begin()
        }
    }

    private func heard(_ transcript: String) {
        guard let c = WakePhrase.command(in: transcript) else { return }
        if !woke {
            woke = true
            onWake?()
        }
        command = c
        endTimer?.invalidate()
        endTimer = Timer.scheduledTimer(withTimeInterval: c.isEmpty ? Self.commandWait : Self.endPause,
                                        repeats: false) { [weak self] _ in self?.deliver() }
    }

    /// The recognizer ended this run (silence, an error, its own limit).
    private func ended() {
        if woke && !command.isEmpty { deliver(); return }
        let wasWoken = woke
        setRequest(nil)
        // A short pause first, so a recognizer that keeps failing does not spin.
        DispatchQueue.main.asyncAfter(deadline: .now() + 1) { [weak self] in
            guard let self, self.running, self.request == nil else { return }
            self.begin()
            if wasWoken { self.onDone?("") }
        }
    }

    private func deliver() {
        let c = command
        begin()
        onDone?(c)
    }

    private func setRequest(_ r: SFSpeechAudioBufferRecognitionRequest?) {
        lock.lock()
        request?.endAudio()
        request = r
        lock.unlock()
    }

    private func isCurrent(_ r: SFSpeechAudioBufferRecognitionRequest) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        return request === r
    }
}
