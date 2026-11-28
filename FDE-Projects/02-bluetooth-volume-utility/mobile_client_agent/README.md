# Bluetooth Volume Mobile Client & Phone Agent

Cross-platform mobile client application and native hardware agents for the **Bluetooth Device Volume Fatigue Utility** (Backend Question 02).

---

## Architecture Overview

```
+--------------------------------------------------------------+
|                    MOBILE DEVICE SENSORS                     |
|  - Android BroadcastReceiver (ACTION_ACL_CONNECTED)          |
|  - iOS AVAudioSession.routeChangeNotification                |
|  - Real-time Mic RMS ambient noise sampling (dBA)            |
+------------------------------+-------------------------------+
                               |
                   REST Event  |  WebSocket Stream
                (POST /event)  |  (WS /ws/{mac})
                               v
+--------------------------------------------------------------+
|                   FASTAPI DECISION ENGINE                    |
|  - Profile match & SQLite persistent store                   |
|  - 6-Stage attenuation pipeline in dB domain                 |
|  - WHO rolling 7-day safe listening ledger                   |
|  - Distributed State & Redis horizontal scaling              |
+------------------------------+-------------------------------+
                               |
               Returns targets & asymmetric ramp
                               v
+--------------------------------------------------------------+
|                  HARDWARE VOLUME ENFORCEMENT                 |
|  - Android AudioManager.setStreamVolume (Ramp 80ms / 30ms)   |
|  - iOS MPVolumeView ios_scalar adjustment                    |
|  - Bluetooth AVRCP Absolute Volume                           |
+--------------------------------------------------------------+
```

## Structure

* **`lib/`**: Flutter UI application featuring:
  * Live Bluetooth accessory status & connection toggle.
  * Real-time acoustic pressure & WHO hearing dose gauge.
  * Ambient noise mic simulator with dynamic WebSocket compensation.
  * Discrete per-stream volume sliders.
  * Engine decision trace and audit log.
* **`android/`**: Native Android Kotlin reference implementation:
  * `BluetoothVolumeReceiver.kt`: Intercepts `BluetoothA2dp.ACTION_CONNECTION_STATE_CHANGED`.
  * `VolumeRampController.kt`: Asymmetric volume ramping on `AudioManager`.
* **`ios/`**: Native iOS Swift reference implementation:
  * `AudioRouteObserver.swift`: Observes `AVAudioSession.routeChangeNotification` and maps `ios_scalar`.

## Quick Start (Flutter App)

```bash
cd mobile_client_agent
flutter pub get
flutter run
```
