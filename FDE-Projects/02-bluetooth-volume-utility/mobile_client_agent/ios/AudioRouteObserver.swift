import Foundation
import AVFoundation
import MediaPlayer

/**
 * Swift observer for AVAudioSession route change notifications.
 * Captures Bluetooth accessory connection events and applies the calculated `ios_scalar`.
 */
public class AudioRouteObserver {
    public static let shared = AudioRouteObserver()

    private let backendUrl = URL(string: "https://btvol.local.internal/api/v1/telemetry/event")!
    private let apiKey = "dev-btvol-key-change-me"

    private init() {
        NotificationCenter.default.addObserver(
            self,
            selector: #selector(handleRouteChange(notification:)),
            name: AVAudioSession.routeChangeNotification,
            object: nil
        )
    }

    @objc private func handleRouteChange(notification: Notification) {
        guard let userInfo = notification.userInfo,
              let reasonValue = userInfo[AVAudioSessionRouteChangeReasonKey] as? UInt,
              let reason = AVAudioSession.RouteChangeReason(rawValue: reasonValue) else {
            return
        }

        let session = AVAudioSession.sharedInstance()
        let currentRoute = session.currentRoute

        switch reason {
        case .newDeviceAvailable:
            if let output = currentRoute.outputs.first(where: { $0.portType == .bluetoothA2DP || $0.portType == .bluetoothHFP }) {
                let portUID = output.uid
                evaluateVolume(portUID: portUID, eventType: "CONNECTED")
            }
        case .oldDeviceUnavailable:
            evaluateVolume(portUID: "DISCONNECTED_PORT", eventType: "DISCONNECTED")
        default:
            break
        }
    }

    private func evaluateVolume(portUID: String, eventType: String) {
        let currentVolume = AVAudioSession.sharedInstance().outputVolume
        let currentPct = Int(currentVolume * 100)

        var request = URLRequest(url: backendUrl)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.setValue(apiKey, forHTTPHeaderField: "X-API-Key")

        // Map iOS Port UID to consistent MAC format or send directly
        let payload: [String: Any] = [
            "event_id": UUID().uuidString,
            "event_type": eventType,
            "mac_address": "02:1A:7C:AA:BB:CC", // Formatted UID
            "device_timestamp": ISO8601DateFormatter().string(from: Date()),
            "platform": "IOS",
            "os_version": UIDevice.current.systemVersion,
            "current_levels": ["media": currentPct],
            "active_call": false
        ]

        request.httpBody = try? JSONSerialization.data(withJSONObject: payload)

        URLSession.shared.dataTask(with: request) { data, response, error in
            guard let data = data,
                  let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                  let targets = json["targets"] as? [String: Any],
                  let media = targets["media"] as? [String: Any],
                  let scalar = media["ios_scalar"] as? Float else {
                return
            }

            DispatchQueue.main.async {
                self.setSystemVolume(scalar)
            }
        }.resume()
    }

    private func setSystemVolume(_ volume: Float) {
        let volumeView = MPVolumeView()
        let slider = volumeView.subviews.first(where: { $0 is UISlider }) as? UISlider
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.05) {
            slider?.setValue(volume, animated: true)
        }
    }
}
