actor TinyASRLiveSession: LiveASRSession {
    let session: TinyASRDecoder.LiveSession
    init(_ session: TinyASRDecoder.LiveSession) { self.session = session }
    func push(_ samples: [Float]) throws -> LiveASRUpdate { .tinyEvents(try session.push(samples)) }
    func finish() throws -> LiveASRUpdate { .tinyEvents(try session.finish()) }
    func close() {}
}
