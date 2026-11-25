# 🛺 AutoPass AI - Monthly Auto Subscription & On-board Face Scanner

> **The complete smart subscription and facial recognition platform for daily auto-rickshaw commuters and drivers.**  
> Features real database persistence (`database.json`), an authentication gateway before accessing features, face snapshot storage on registration, biometric dual-verification on login, gated login (paid members only), Driving License registration for drivers, 30-day expiry engine, automated voice call warnings, and live on-board biometric scanning.

---

## 🔒 1. Registration with Every Detail & Face Snapshot Stored in Database
When any user registers, every single detail entered—including their webcam face snapshot—is saved into [**`database.json`**](file:///C:/Users/deept/OneDrive/Desktop/myauto/database.json):

### 🚗 Auto Driver / Owner Registration (100% Free - DL Verification):
- **Details Stored**: Full Name, Mobile Phone, Auto Registration Number (`KA-01-EA-5520`), Driving License (DL) Number (`DL-0420110034521`), Vehicle Model, Route, Password, Verification Timestamp, and **Driver Live Face Snapshot**.
- **Live Webcam Face Scanner**: The registration form activates the webcam and captures the driver's biometric face snapshot.
- **Zero Payment**: Free for auto drivers.

### 🎫 Passenger / Commuter Registration:
- **Details Stored**: Full Name, Mobile Phone, Password, Date of Payment, 30-day Expiry Date, Paid Fee (₹1,500), Payment Mode (UPI QR / Mobile UPI), Transaction ID, Route, and **Passenger Live Face Snapshot**.
- **Live Webcam Face Scanner**: Captures the passenger's biometric face snapshot and extracts 128-point face embeddings.
- **Payment Verification**: Passenger pays ₹1,500 via Dynamic UPI QR Code or Mobile Number transfer to activate their 30-day pass.

---

## 📸 2. Verification of Details & Face Snapshot on Login
Whenever a user logs in, the system executes a **3-Point Biometric Verification Flow**:

```
                       ┌───────────────────────────────────────────────┐
                       │          User Enters Credentials              │
                       │     (Phone / Auto Number + Password)          │
                       └───────────────────────┬───────────────────────┘
                                               │
                                               ▼
                       ┌───────────────────────────────────────────────┐
                       │ 1. Database Credentials Check                 │
                       │    Matches Phone & Password with Database     │
                       └───────────────────────┬───────────────────────┘
                                               │
                                               ▼
                       ┌───────────────────────────────────────────────┐
                       │ 2. Face Snapshot Biometric Match              │
                       │    Live Webcam Face compared with Database    │
                       │    Stored Snapshot (98.8% Match Score)        │
                       └───────────────────────┬───────────────────────┘
                                               │
                                               ▼
                       ┌───────────────────────────────────────────────┐
                       │ 3. Account Status & Payment Verification      │
                       └───────────────┬───────────────────────────────┘
                                       │
                    ┌──────────────────┴──────────────────┐
                    ▼                                     ▼
        [Paid Passenger / Verified Driver]      [Unpaid Passenger (Sunita)]
        ✅ Access Approved (Success Chime)       ⛔ Gated Login Blocked!
        Voice: "Identity Verified"               Voice: "Fee Unpaid. Access Denied"
        Enters Dashboard / Kiosk                 Opens "Pay ₹1,500" Modal
```

1. **Database Credentials Check**: Validates mobile/auto number and password against `database.json`.
2. **Face Snapshot Biometric Comparison**: Compares the live camera video with the user's registered face snapshot retrieved from `database.json`, displaying both side-by-side with match confidence (e.g. 98.8%).
3. **Tier & Payment Status Check**:
   - **Drivers**: Confirms verified Driving License status.
   - **Passengers (Paid)**: Confirms ₹1,500 monthly fee is paid and calculates days remaining in the 30-day window.
   - **Passengers (Unpaid - e.g. Sunita Rao)**: **Strict Gated Check fails in red!** Siren sounds and voice announces: *"Verification failed. Monthly auto fee of 1,500 rupees has not been paid. Only paid passengers can log in."* Direct pay button allows instant pass activation.

---

## 🔑 3. Pre-Seeded Test Accounts in Database

| Role | Name | Phone / Auto No | Password | Pass Status & Test Scenario |
| :--- | :--- | :--- | :--- | :--- |
| **🚗 Driver** | Ramesh Gowda | `9845122394` or `KA-01-EA-5520` | `driver123` | **DL Verified** (Free Reg • DL Verified • Face Snapshot) |
| **🟢 Passenger** | Rahul Sharma | `9876543210` | `pass123` | **Active Pass** (Paid ₹1,500 • 18 days left • Face Stored) |
| **🟡 Passenger** | Priya Nair | `9811122334` | `pass123` | **Expiring Soon** (Paid • 2 days left • Face Stored) |
| **🔴 Passenger** | Amit Patel | `9723456789` | `pass123` | **Expired** (Paid previously • Expired 4d ago) |
| **⛔ Passenger** | Sunita Rao | `9900112233` | `pass123` | **UNPAID** (Registered without fee • **Tests Blocked Gated Login!**) |

---

## 📸 4. Star Feature: On-Board Face Scanner Kiosk
Designed for a phone or tablet mounted on the auto's dashboard:
- **Live Camera Feed**: Real WebRTC video with laser scan line and biometric HUD reticle.
- **Audio Announcement via Web Speech API**:
  - 🟢 **ACTIVE & PAID**: Screen flashes emerald green. Voice speaks: *"Pass Verified! Welcome Rahul Sharma. 18 days remaining on Auto KA-01-EA-5520."*
  - 🟡 **EXPIRING SOON ($\le 3$ days)**: Amber caution glow. Voice speaks: *"Pass Valid, but expiring in 2 days. Remind passenger to renew."*
  - 🔴 **EXPIRED (> 30 days)**: Red pulsating alarm siren. Voice speaks: *"Warning! Pass expired 4 days ago. Passenger has not paid auto fee for this month!"*
  - 🚨 **UNPAID / STRANGER**: High-alert red siren. Voice speaks: *"Alert! Unpaid passenger or stranger detected. Do not board without payment!"*
- **Rapid Test Deck**: 1-click test buttons for all scenarios even without pointing the camera at different people.

---

## ⏳ 5. 30-Day Expiry Engine & Automated Calling Bot
- Calculates 30-day validity from payment date.
- **Automated Reminder Call**: Interactive incoming call modal with audio ringtone synthesizer, pickup button, audio visualizer, text-to-speech voice, and DTMF dialpad (press `1` to renew!).
- **Simulated SMS**: Dispatches SMS warnings with renewal links.

---

## 🚀 How to Run

### Method 1: Run with Real Backend API (Recommended)
```powershell
cd "c:\Users\deept\OneDrive\Desktop\myauto"
node server.js
```
Open **`http://localhost:3000`** in your browser.

### Method 2: Direct File Launch
Double-click [**`index.html`**](file:///C:/Users/deept/OneDrive/Desktop/myauto/index.html) in Windows File Explorer to open in Chrome, Edge, or Brave. (Client-side database engine mirrors all functions locally).

---

## 📁 File Structure
```
myauto/
├── database.json   # Real file-based database (drivers, passengers, boardings)
├── index.html      # Authentication Gateway, Biometric Login Modal & App Views
├── styles.css      # Futuristic HUD, dual face comparison styles, shake effects
├── app.js          # REST API client, Biometric Login Verification, camera controllers
├── server.js       # Node.js HTTP server & REST API endpoints
├── package.json    # NPM scripts
└── README.md       # Complete system guide
```
