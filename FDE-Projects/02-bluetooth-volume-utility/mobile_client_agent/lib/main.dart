import 'package:flutter/material.dart';
import 'models/bluetooth_models.dart';
import 'services/bluetooth_volume_service.dart';
import 'widgets/spl_gauge_widget.dart';

void main() {
  runApp(const BluetoothVolumeUtilityApp());
}

class BluetoothVolumeUtilityApp extends StatelessWidget {
  const BluetoothVolumeUtilityApp({Key? key}) : super(key: key);

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'Bluetooth Volume & Hearing Safety',
      debugShowCheckedModeBanner: false,
      theme: ThemeData.dark().copyWith(
        scaffoldBackgroundColor: const Color(0xFF10131A),
        colorScheme: const ColorScheme.dark(
          primary: Colors.tealAccent,
          secondary: Colors.amberAccent,
          surface: Color(0xFF191D26),
        ),
      ),
      home: const DashboardScreen(),
    );
  }
}

class DashboardScreen extends StatefulWidget {
  const DashboardScreen({Key? key}) : super(key: key);

  @override
  State<DashboardScreen> createState() => _DashboardScreenState();
}

class _DashboardScreenState extends State<DashboardScreen> {
  final BluetoothVolumeService _service = BluetoothVolumeService(
    baseUrl: 'http://127.0.0.1:8000',
  );

  String _selectedMac = '02:1A:7C:11:22:33';
  String _deviceName = 'Aurelion AirStride ANC';
  String _deviceClass = 'TRUE_WIRELESS_EARBUDS';
  bool _isConnected = true;
  bool _activeCall = false;
  double _ambientNoiseDba = 55.0;
  bool _realtimeStreamActive = false;
  String _streamStatus = 'OFFLINE';

  // Per-stream current percentage
  int _mediaPercent = 50;
  int _notificationPercent = 45;
  int _voicePercent = 65;
  int _alertPercent = 40;

  double _estimatedSpl = 82.5;
  double _weeklyDose = 42.0;
  String _riskLevel = 'LOW';
  List<String> _decisionLogs = [
    'System ready. Connected to Aurelion AirStride ANC.',
    'Loaded baseline acoustic model (max SPL 104 dBA).',
  ];

  @override
  void initState() {
    super.initState();
    _triggerConnectionEvent();
  }

  void _triggerConnectionEvent() async {
    try {
      final res = await _service.sendTelemetryEvent(
        macAddress: _selectedMac,
        eventType: _isConnected ? 'CONNECTED' : 'DISCONNECTED',
        mediaLevel: _mediaPercent,
        notificationLevel: _notificationPercent,
        voiceLevel: _voicePercent,
        systemAlertLevel: _alertPercent,
        ambientNoiseDba: _ambientNoiseDba,
        activeCall: _activeCall,
      );

      setState(() {
        if (res.targets.containsKey('media')) {
          _mediaPercent = res.targets['media']!.percent;
          _estimatedSpl = res.targets['media']!.estimatedSplDba ?? 80.0;
        }
        if (res.targets.containsKey('notification')) {
          _notificationPercent = res.targets['notification']!.percent;
        }
        if (res.targets.containsKey('in_call_voice')) {
          _voicePercent = res.targets['in_call_voice']!.percent;
        }
        if (res.targets.containsKey('system_alert')) {
          _alertPercent = res.targets['system_alert']!.percent;
        }
        _weeklyDose = res.exposure.weeklyDosePercent;
        _riskLevel = res.exposure.riskLevel;
        _decisionLogs = res.decisionTrace;
      });
    } catch (e) {
      setState(() {
        _decisionLogs.insert(0, 'Offline/Cached mode: $e');
      });
    }
  }

  void _toggleRealtimeWebsocket() {
    if (_realtimeStreamActive) {
      _service.stopRealtimeStream();
      setState(() {
        _realtimeStreamActive = false;
        _streamStatus = 'STOPPED';
      });
    } else {
      _service.startRealtimeStream(
        macAddress: _selectedMac,
        onAdjustmentReceived: (data) {
          if (data['type'] == 'VOLUME_ADJUSTMENT' && data['targets'] != null) {
            final targets = data['targets'] as Map<String, dynamic>;
            setState(() {
              if (targets['media'] != null) {
                _mediaPercent = targets['media']['percent'];
                _estimatedSpl = (targets['media']['estimated_spl_dba'] as num?)?.toDouble() ?? _estimatedSpl;
              }
              if (data['exposure'] != null) {
                _weeklyDose = (data['exposure']['weekly_dose_percent'] as num?)?.toDouble() ?? _weeklyDose;
                _riskLevel = data['exposure']['risk_level'] ?? _riskLevel;
              }
              if (data['trace'] != null) {
                _decisionLogs = List<String>.from(data['trace']);
              }
            });
          }
        },
        onStatusChanged: (status) {
          setState(() {
            _streamStatus = status;
          });
        },
      );
      setState(() {
        _realtimeStreamActive = true;
      });
    }
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        title: const Text('Bluetooth Volume Agent', style: TextStyle(fontWeight: FontWeight.bold)),
        backgroundColor: const Color(0xFF141822),
        elevation: 0,
        actions: [
          IconButton(
            icon: Icon(
              _realtimeStreamActive ? Icons.wifi_tethering : Icons.wifi_tethering_off,
              color: _realtimeStreamActive ? Colors.tealAccent : Colors.white30,
            ),
            tooltip: 'Toggle WebSocket Telemetry Stream',
            onPressed: _toggleRealtimeWebsocket,
          ),
          IconButton(
            icon: const Icon(Icons.refresh),
            onPressed: _triggerConnectionEvent,
          ),
        ],
      ),
      body: ListView(
        padding: const EdgeInsets.all(16.0),
        children: [
          // Device status card
          _buildDeviceCard(),
          const SizedBox(height: 16.0),

          // Acoustic SPL & Hearing Dose gauge
          SplGaugeWidget(
            splDba: _estimatedSpl,
            weeklyDosePercent: _weeklyDose,
            riskLevel: _riskLevel,
          ),
          const SizedBox(height: 16.0),

          // Ambient noise simulator card
          _buildAmbientNoiseCard(),
          const SizedBox(height: 16.0),

          // Per-Stream Sliders
          _buildStreamSlidersCard(),
          const SizedBox(height: 16.0),

          // Decision trace log
          _buildDecisionTraceCard(),
        ],
      ),
    );
  }

  Widget _buildDeviceCard() {
    return Container(
      padding: const EdgeInsets.all(16.0),
      decoration: BoxDecoration(
        color: const Color(0xFF191D26),
        borderRadius: BorderRadius.circular(16.0),
        border: Border.all(color: Colors.white12),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Row(
            children: [
              Container(
                padding: const EdgeInsets.all(10.0),
                decoration: BoxDecoration(
                  color: _isConnected ? Colors.tealAccent.withOpacity(0.15) : Colors.white10,
                  shape: BoxShape.circle,
                ),
                child: Icon(
                  Icons.bluetooth_audio,
                  color: _isConnected ? Colors.tealAccent : Colors.white38,
                  size: 28.0,
                ),
              ),
              const SizedBox(width: 12.0),
              Expanded(
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Text(
                      _deviceName,
                      style: const TextStyle(color: Colors.white, fontSize: 16.0, fontWeight: FontWeight.bold),
                    ),
                    Text(
                      'MAC: $_selectedMac • $_deviceClass',
                      style: const TextStyle(color: Colors.white38, fontSize: 11.0),
                    ),
                  ],
                ),
              ),
              Switch(
                value: _isConnected,
                activeColor: Colors.tealAccent,
                onChanged: (val) {
                  setState(() => _isConnected = val);
                  _triggerConnectionEvent();
                },
              ),
            ],
          ),
          const Divider(height: 24.0, color: Colors.white10),
          Row(
            mainAxisAlignment: MainAxisAlignment.spaceBetween,
            children: [
              Row(
                children: [
                  const Text('Active Phone Call', style: TextStyle(color: Colors.white70, fontSize: 13.0)),
                  const SizedBox(width: 8.0),
                  Checkbox(
                    value: _activeCall,
                    activeColor: Colors.amberAccent,
                    onChanged: (val) {
                      setState(() => _activeCall = val ?? false);
                      if (_realtimeStreamActive) {
                        _service.sendCallState(_activeCall);
                      } else {
                        _triggerConnectionEvent();
                      }
                    },
                  ),
                ],
              ),
              Text(
                'Stream: $_streamStatus',
                style: TextStyle(
                  color: _realtimeStreamActive ? Colors.tealAccent : Colors.white30,
                  fontSize: 11.0,
                  fontWeight: FontWeight.bold,
                ),
              ),
            ],
          ),
        ],
      ),
    );
  }

  Widget _buildAmbientNoiseCard() {
    return Container(
      padding: const EdgeInsets.all(16.0),
      decoration: BoxDecoration(
        color: const Color(0xFF191D26),
        borderRadius: BorderRadius.circular(16.0),
        border: Border.all(color: Colors.white12),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Row(
            mainAxisAlignment: MainAxisAlignment.spaceBetween,
            children: [
              const Text('Ambient Noise Microphone Sample', style: TextStyle(color: Colors.white70, fontSize: 14.0, fontWeight: FontWeight.bold)),
              Text('${_ambientNoiseDba.toStringAsFixed(0)} dBA', style: const TextStyle(color: Colors.amberAccent, fontSize: 14.0, fontWeight: FontWeight.bold)),
            ],
          ),
          const SizedBox(height: 4.0),
          const Text('Simulates real-time microphone RMS measuring cabin or city noise', style: TextStyle(color: Colors.white38, fontSize: 11.0)),
          Slider(
            value: _ambientNoiseDba,
            min: 35.0,
            max: 95.0,
            activeColor: Colors.amberAccent,
            inactiveColor: Colors.white12,
            onChanged: (val) {
              setState(() => _ambientNoiseDba = val);
              if (_realtimeStreamActive) {
                _service.sendAmbientSample(val);
              }
            },
            onChangeEnd: (val) {
              if (!_realtimeStreamActive) {
                _triggerConnectionEvent();
              }
            },
          ),
        ],
      ),
    );
  }

  Widget _buildStreamSlidersCard() {
    return Container(
      padding: const EdgeInsets.all(16.0),
      decoration: BoxDecoration(
        color: const Color(0xFF191D26),
        borderRadius: BorderRadius.circular(16.0),
        border: Border.all(color: Colors.white12),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          const Text('Platform Stream Gains', style: TextStyle(color: Colors.white, fontSize: 15.0, fontWeight: FontWeight.bold)),
          const SizedBox(height: 12.0),
          _streamRow('Media / Music', _mediaPercent, Colors.tealAccent, (v) => setState(() => _mediaPercent = v)),
          _streamRow('Ring & Notification', _notificationPercent, Colors.lightBlueAccent, (v) => setState(() => _notificationPercent = v)),
          _streamRow('In-Call Voice', _voicePercent, Colors.purpleAccent, (v) => setState(() => _voicePercent = v)),
          _streamRow('System & Nav Alert', _alertPercent, Colors.orangeAccent, (v) => setState(() => _alertPercent = v)),
        ],
      ),
    );
  }

  Widget _streamRow(String label, int val, Color accentColor, Function(int) onChanged) {
    return Padding(
      padding: const EdgeInsets.symmetric(vertical: 4.0),
      child: Row(
        children: [
          SizedBox(
            width: 120.0,
            child: Text(label, style: const TextStyle(color: Colors.white70, fontSize: 12.0)),
          ),
          Expanded(
            child: Slider(
              value: val.toDouble(),
              min: 0,
              max: 100,
              activeColor: accentColor,
              inactiveColor: Colors.white12,
              onChanged: (v) => onChanged(v.toInt()),
            ),
          ),
          SizedBox(
            width: 40.0,
            child: Text('$val%', style: const TextStyle(color: Colors.white, fontSize: 12.0, fontWeight: FontWeight.bold)),
          ),
        ],
      ),
    );
  }

  Widget _buildDecisionTraceCard() {
    return Container(
      padding: const EdgeInsets.all(16.0),
      decoration: BoxDecoration(
        color: const Color(0xFF191D26),
        borderRadius: BorderRadius.circular(16.0),
        border: Border.all(color: Colors.white12),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          const Text('Engine Decision Trace & Audit Log', style: TextStyle(color: Colors.white70, fontSize: 14.0, fontWeight: FontWeight.bold)),
          const SizedBox(height: 8.0),
          ..._decisionLogs.map((log) => Padding(
                padding: const EdgeInsets.symmetric(vertical: 2.0),
                child: Row(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    const Text('• ', style: TextStyle(color: Colors.tealAccent)),
                    Expanded(child: Text(log, style: const TextStyle(color: Colors.white60, fontSize: 11.0, fontFamily: 'monospace'))),
                  ],
                ),
              )),
        ],
      ),
    );
  }
}
