import Vapor
import NIOCore

/// LAN requests can require a bearer token. Loopback always bypasses authentication.
struct APIKeyAuthMiddleware: AsyncMiddleware {
    let isRequired: @Sendable () -> Bool
    let currentKey: @Sendable () -> String?

    func respond(to request: Request, chainingTo next: AsyncResponder) async throws -> Response {
        if Self.isLoopback(request.remoteAddress) {
            return try await next.respond(to: request)
        }

        guard isRequired() else {
            return try await next.respond(to: request)
        }

        // Reject obviously oversized tokens up front so an attacker cannot
        // push arbitrarily large `Authorization` headers through the full
        // constant-time compare and waste event-loop cycles.
        guard hasValidBearer(request) else {
            throw Abort(.unauthorized, reason: "Missing or invalid API key")
        }

        return try await next.respond(to: request)
    }

    private func hasValidBearer(_ request: Request) -> Bool {
        guard let bearer = request.headers.bearerAuthorization,
              bearer.token.utf8.count <= 128,
              let expected = currentKey() else { return false }
        return Self.constantTimeEqual(bearer.token, expected)
    }

    private static func isLoopback(_ address: SocketAddress?) -> Bool {
        guard let ip = address?.ipAddress else { return false }
        if ip == "127.0.0.1" || ip == "::1" || ip == "::ffff:127.0.0.1" { return true }
        return ip.hasPrefix("127.")
    }

    private static func constantTimeEqual(_ lhs: String, _ rhs: String) -> Bool {
        // Iterate the UTF-8 views directly — no `Array(...)` copy, so the NIO
        // event loop doesn't take an attacker-controlled heap allocation per
        // request. Fold the length difference into `diff` and walk both views
        // up to `max(count)` so unequal lengths don't short-circuit the compare.
        let lhsBytes = lhs.utf8
        let rhsBytes = rhs.utf8
        let maxCount = max(lhsBytes.count, rhsBytes.count)
        var diff = UInt(lhsBytes.count ^ rhsBytes.count)
        var lhsIter = lhsBytes.makeIterator()
        var rhsIter = rhsBytes.makeIterator()
        for _ in 0..<maxCount {
            let lhsByte = UInt(lhsIter.next() ?? 0)
            let rhsByte = UInt(rhsIter.next() ?? 0)
            diff |= lhsByte ^ rhsByte
        }
        return diff == 0
    }
}
