# 📱 SmartCart AI — Flutter Mobile Starter App

A production-grade, native mobile starter project for Android and iOS that connects directly to the **Grocery Budget & Barcode Engine (FastAPI)**.

---

## ✨ Features
- **Real-Time Barcode & QR Camera Scanner**: Hardware-accelerated camera scanning powered by `mobile_scanner`.
- **Live Budget Utilization Meter**: Dynamic circular gauge that shifts from Emerald (safe) to Amber (warning) to Crimson (budget breached).
- **Sub-Cent Accurate Breakdown**: Displays Gross Total, Manufacturer/Store Coupon Deductions, Bottle Deposits (CRV), Bag Fees, and Local Sales Tax.
- **Dietary & Savings Swap Recommendations**: Recommends high-value store brand swaps if the budget is close to cap, and flags allergens/dietary mismatches.
- **Offline / Local Network Ready**: Pre-configured to target your local FastAPI development server at `http://10.0.2.2:8000`.

---

## 📂 Architecture Overview

```
mobile_flutter_app/
├── pubspec.yaml               # Dependencies (mobile_scanner, http, flutter_svg)
├── README.md                  # This guide
└── lib/
    ├── main.dart              # App bootstrap with Material 3 dark-mode theme
    ├── models/
    │   └── cart_models.dart   # Cart, ScannedLine, & BudgetGauge DTOs
    ├── services/
    │   └── grocery_api_service.dart # HTTP client interfacing FastAPI /cart/eval & /catalog
    ├── screens/
    │   ├── cart_screen.dart   # Main dashboard with budget meter, quick chips & cart lines
    │   └── barcode_scanner_screen.dart # Real camera barcode scanner screen
    └── widgets/
        └── budget_gauge.dart  # CustomPainter animated budget ring gauge
```

---

## 🚀 Quick Start Guide

### 1. Prerequisites
- [Flutter SDK](https://docs.flutter.dev/get-started/install) installed (v3.19.0 or higher).
- Android Studio or Xcode for device emulation / hardware debugging.
- The FastAPI engine running in your terminal:
  ```powershell
  cd "<repo>\FDE-Projects\01_grocery_budget_engine\01_grocery_budget_engine"
  uv run uvicorn app:app --host 0.0.0.0 --port 8000
  ```

### 2. Configure Backend Host (If IP changes)
Edit `lib/services/grocery_api_service.dart`:
```dart
static const String defaultBaseUrl = 'http://10.0.2.2:8000';
```
> **Tip for Android Emulator**: If running inside the Android Studio emulator, use `http://10.0.2.2:8000` to map to your machine's localhost.

### 3. Install Dependencies
```powershell
cd mobile_flutter_app
flutter pub get
```

### 4. Camera Permissions Setup

#### Android (`android/app/src/main/AndroidManifest.xml`)
Add this line inside the `<manifest>` tag:
```xml
<uses-permission android:name="android.permission.CAMERA" />
```

#### iOS (`ios/Runner/Info.plist`)
Add this key inside the `<dict>` tag:
```xml
<key>NSCameraUsageDescription</key>
<string>This app requires camera access to scan grocery item barcodes.</string>
```

### 5. Run on Device or Emulator
```powershell
# Run on connected phone or active emulator
flutter run

# Or build release APK for Android
flutter build apk --release
```

---

## 🧪 Testing Barcodes
You can scan these demo barcodes directly from your screen or package:
- `011110853401` — Honey Nut Cheerios ($4.99)
- `041220576918` — Whole Vitamin D Milk ($3.79, +$0.10 CRV)
- `021130070114` — Organic Hass Avocado ($1.99)
- `038000359218` — Pringles Sour Cream & Onion ($2.29)
