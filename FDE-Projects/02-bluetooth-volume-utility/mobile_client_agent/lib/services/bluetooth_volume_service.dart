import 'dart:async';
import 'dart:convert';
import 'package:http/http.dart' as http;
import 'package:web_socket_channel/web_socket_channel.dart';
import '../models/bluetooth_models.dart';

class BluetoothVolumeService {
  final String baseUrl;
  final String apiKey;
  final Map<String, EventResult> _offlineCache = {};

  WebSocketChannel? _wsChannel;
  StreamSubscription? _wsSubscription;

  BluetoothVolumeService({
    this.baseUrl = 'http://10.0.2.2:8000', // Default Android emulator host loopback
    this.apiKey = 'dev-btvol-key-change-me',
  });

  /// Sends a connection or link telemetry event via REST HTTP
  Future<EventResult> sendTelemetryEvent({
    required String macAddress,
    required String eventType, // CONNECTED, RECONNECTED, DISCONNECTED, AUDIO_ROUTE_CHANGED
    int mediaLevel = 50,
    int notificationLevel = 50,
    int voiceLevel = 50,
    int systemAlertLevel = 50,
    double? ambientNoiseDba,
    bool activeCall = false,
  }) async {
    final eventId = DateTime.now().microsecondsSinceEpoch.toString();
    final url = Uri.parse('$baseUrl/api/v1/telemetry/event');

    final payload = {
      'event_id': '00000000-0000-4000-8000-${eventId.padLeft(12, '0')}',
      'event_type': eventType,
      'mac_address': macAddress,
      'device_timestamp': DateTime.now().toUtc().toIso8601String(),
      'platform': 'ANDROID',
      'os_version': '15',
      'agent_version': '2.0.0',
      'current_levels': {
        'media': mediaLevel,
        'notification': notificationLevel,
        'in_call_voice': voiceLevel,
        'system_alert': systemAlertLevel,
      },
      'ambient_noise_dba': ambientNoiseDba,
      'active_call': activeCall,
    };

    try {
      final response = await http
          .post(
            url,
            headers: {
              'Content-Type': 'application/json',
              'X-API-Key': apiKey,
            },
            body: jsonEncode(payload),
          )
          .timeout(const Duration(seconds: 4));

      if (response.statusCode == 200) {
        final data = jsonDecode(response.body);
        final result = EventResult.fromJson(data);
        _offlineCache[macAddress] = result;
        return result;
      } else {
        throw Exception('Server returned ${response.statusCode}: ${response.body}');
      }
    } catch (e) {
      // Offline fallback: return cached result if available
      if (_offlineCache.containsKey(macAddress)) {
        return _offlineCache[macAddress]!;
      }
      rethrow;
    }
  }

  /// Connect to real-time WebSockets telemetry stream
  void startRealtimeStream({
    required String macAddress,
    required Function(Map<String, dynamic>) onAdjustmentReceived,
    required Function(String status) onStatusChanged,
  }) {
    stopRealtimeStream();

    final wsUrlString = baseUrl.replaceFirst('http://', 'ws://').replaceFirst('https://', 'wss://');
    final wsUri = Uri.parse('$wsUrlString/api/v1/telemetry/ws/$macAddress');

    try {
      _wsChannel = WebSocketChannel.connect(wsUri);
      onStatusChanged('CONNECTED');

      _wsSubscription = _wsChannel!.stream.listen(
        (data) {
          final decoded = jsonDecode(data as String) as Map<String, dynamic>;
          onAdjustmentReceived(decoded);
        },
        onError: (error) {
          onStatusChanged('ERROR: $error');
        },
        onDone: () {
          onStatusChanged('DISCONNECTED');
        },
      );
    } catch (e) {
      onStatusChanged('FAILED_TO_CONNECT: $e');
    }
  }

  /// Send continuous microphone ambient dBA sample to the server
  void sendAmbientSample(double ambientDba) {
    if (_wsChannel != null) {
      _wsChannel!.sink.add(jsonEncode({
        'type': 'AMBIENT_UPDATE',
        'ambient_noise_dba': ambientDba,
      }));
    }
  }

  /// Toggle active phone call state
  void sendCallState(bool activeCall) {
    if (_wsChannel != null) {
      _wsChannel!.sink.add(jsonEncode({
        'type': 'CALL_STATE',
        'active_call': activeCall,
      }));
    }
  }

  /// Close real-time stream
  void stopRealtimeStream() {
    _wsSubscription?.cancel();
    _wsSubscription = null;
    _wsChannel?.sink.close();
    _wsChannel = null;
  }
}
