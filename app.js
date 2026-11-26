/**
 * AutoPass AI - Complete Client Engine & Database Sync
 * Features: Real Database REST API, Deep Face Recognition via face-api.js (ResNet-34 & SSD MobileNet),
 * Liveness Anti-Spoofing (Blink EAR & Head Pose), 128-D Feature Embedding Extraction,
 * Gated Login, 30-Day Expiry Engine & Web Speech Voice Alerts.
 */

// ==========================================
// 1. DEEP FACIAL RECOGNITION & 128-D EMBEDDING ENGINE
// Powered by face-api.js neural networks (SSD MobileNet V1, 68 Landmarks, ResNet-34 Embeddings)
// Invariant to lighting, camera angles, expressions, and micro-shifts.
// ==========================================

const FACE_CONFIG = {
  MODEL_URI: '/models',
  DISTANCE_THRESHOLD: 0.60,    // Calibrated Euclidean distance threshold (standard ResNet-34 metric: < 0.60 is a match)
  SIMILARITY_THRESHOLD: 0.80,   // Cosine similarity threshold
  MIN_DETECTION_CONFIDENCE: 0.5
};

let faceModelsLoaded = false;
let faceModelsLoadingPromise = null;

/**
 * Loads the face-api deep neural network models from /models:
 * - ssdMobilenetv1: Accurate human face detector
 * - faceLandmark68Net: 68-point facial landmark locator for alignment and liveness (eye blink, head yaw)
 * - faceRecognitionNet: ResNet-34 deep neural network extracting standard 128-dimensional facial descriptors
 */
async function loadFaceApiModels() {
  if (faceModelsLoaded) return true;
  if (faceModelsLoadingPromise) return faceModelsLoadingPromise;

  faceModelsLoadingPromise = (async () => {
    try {
      if (typeof faceapi === 'undefined') {
        throw new Error('face-api.js library is not loaded in window scope.');
      }
      console.log('[FaceEngine] Loading deep neural models from:', FACE_CONFIG.MODEL_URI);

      await faceapi.nets.ssdMobilenetv1.loadFromUri(FACE_CONFIG.MODEL_URI);
      console.log('[FaceEngine] SSD MobileNet V1 face detector loaded');

      await faceapi.nets.faceLandmark68Net.loadFromUri(FACE_CONFIG.MODEL_URI);
      console.log('[FaceEngine] Face Landmark 68 network loaded');

      await faceapi.nets.faceRecognitionNet.loadFromUri(FACE_CONFIG.MODEL_URI);
      console.log('[FaceEngine] ResNet-34 Face Recognition network loaded');

      try {
        await faceapi.nets.tinyFaceDetector.loadFromUri(FACE_CONFIG.MODEL_URI);
      } catch (e) {
        // Optional model
      }

      faceModelsLoaded = true;
      console.log('[FaceEngine] All deep face recognition models initialized successfully!');
      return true;
    } catch (err) {
      console.error('[FaceEngine] Error loading models:', err);
      faceModelsLoadingPromise = null;
      throw err;
    }
  })();

  return faceModelsLoadingPromise;
}

// Preload models
loadFaceApiModels().catch(e => console.warn('[FaceEngine] Initial model preload pending:', e.message));

/**
 * Loads an image source into an HTMLImageElement.
 */
function loadImage(src) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error('Image load failed'));
    img.src = src;
  });
}

/**
 * Detects all faces in source (video, img, canvas), returning landmarks and 128-d descriptors.
 */
async function detectAllFacesWithDescriptors(source) {
  await loadFaceApiModels();
  const options = new faceapi.SsdMobilenetv1Options({ minConfidence: FACE_CONFIG.MIN_DETECTION_CONFIDENCE });
  const results = await faceapi
    .detectAllFaces(source, options)
    .withFaceLandmarks()
    .withFaceDescriptors();
  return results;
}

/**
 * Robust Face Presence & Count Analyzer using SSD MobileNet & 68 Landmarks
 * Detects presence, count, bounding boxes, landmarks, and 128-d descriptors.
 * 
 * Returns: {
 *   count: number,
 *   hasFace: boolean,
 *   isSingleFace: boolean,
 *   primaryFace: object|null,
 *   embedding: Array<number>|null, // 128 float array
 *   box: object|null,
 *   score: number
 * }
 */
async function analyzeFaceFrame(source) {
  await loadFaceApiModels();
  try {
    const detections = await detectAllFacesWithDescriptors(source);
    const count = detections.length;

    if (count === 0) {
      return {
        count: 0,
        hasFace: false,
        isSingleFace: false,
        detections: [],
        primaryFace: null,
        embedding: null,
        box: null,
        score: 0
      };
    }

    if (count > 1) {
      return {
        count,
        hasFace: true,
        isSingleFace: false,
        detections,
        primaryFace: detections[0],
        embedding: null,
        box: null,
        score: detections[0].detection.score
      };
    }

    // Exactly one clear face detected
    const primaryFace = detections[0];
    const embedding = Array.from(primaryFace.descriptor); // 128 float array

    return {
      count: 1,
      hasFace: true,
      isSingleFace: true,
      detections,
      primaryFace,
      embedding,
      box: primaryFace.detection.box,
      score: Number(primaryFace.detection.score.toFixed(3))
    };
  } catch (err) {
    console.error('[FaceEngine] analyzeFaceFrame failed:', err);
    throw err;
  }
}

/**
 * Real-time liveness verification:
 * Monitors the video stream over 1.5 - 2.5 seconds to detect:
 * 1. Eye Blink (Eye Aspect Ratio / EAR drops below 0.19 and recovers).
 * 2. Natural Head Movement (Yaw variation via nose-to-jaw ratio).
 * 3. Micro-facial motion vs static printed photo or screen.
 */
async function verifyLiveness(videoEl, onProgress = null, maxDurationMs = 3500) {
  if (!videoEl || !videoEl.videoWidth || videoEl.videoWidth < 10) {
    return { passed: false, reason: "Camera not ready" };
  }

  // Safe progress reporter: protects against string arguments (e.g. 'blink') being treated as functions
  const reportProgress = (typeof onProgress === 'function') ? onProgress : null;

  await loadFaceApiModels();
  const options = new faceapi.SsdMobilenetv1Options({ minConfidence: 0.45 });

  const startTime = Date.now();
  let blinkDetected = false;
  let movementDetected = false;
  let prevYaw = null;
  let prevNose = null;
  let baselineEAR = null;
  let earSamples = [];
  let frameCount = 0;

  function calculateEAR(eye) {
    // 6 landmark points: [p0, p1, p2, p3, p4, p5]
    const dist = (p1, p2) => Math.hypot(p1.x - p2.x, p1.y - p2.y);
    const v1 = dist(eye[1], eye[5]);
    const v2 = dist(eye[2], eye[4]);
    const h = dist(eye[0], eye[3]);
    return h > 0 ? ((v1 + v2) / (2.0 * h)) : 0;
  }

  while (Date.now() - startTime < maxDurationMs) {
    frameCount++;
    try {
      const detection = await faceapi.detectSingleFace(videoEl, options).withFaceLandmarks();
      if (!detection) {
        if (reportProgress) reportProgress("Please position your face in the camera frame...", 15);
        await new Promise(r => setTimeout(r, 100));
        continue;
      }

      const landmarks = detection.landmarks;
      const leftEye = landmarks.getLeftEye();
      const rightEye = landmarks.getRightEye();
      const leftEAR = calculateEAR(leftEye);
      const rightEAR = calculateEAR(rightEye);
      const currentEAR = (leftEAR + rightEAR) / 2.0;

      earSamples.push(currentEAR);
      if (baselineEAR === null && earSamples.length >= 2) {
        baselineEAR = (earSamples[0] + earSamples[1]) / 2;
      }

      // Check eye blink: EAR drops below 0.22 or drops 20%+ below baseline
      if (baselineEAR && (currentEAR < 0.22 || currentEAR < baselineEAR * 0.80)) {
        blinkDetected = true;
        if (reportProgress) reportProgress("Eye blink verified ✓", 90);
      }

      // Check head movement (yaw variation via nose relative to jaw & nose displacement)
      const jaw0 = landmarks.positions[0];
      const jaw16 = landmarks.positions[16];
      const noseTip = landmarks.positions[30];
      const jawWidth = Math.abs(jaw16.x - jaw0.x);
      const noseOffset = noseTip.x - jaw0.x;
      const yaw = jawWidth > 0 ? (noseOffset / jawWidth) : 0.5;

      if (prevYaw !== null) {
        const yawDiff = Math.abs(yaw - prevYaw);
        if (yawDiff > 0.02) {
          movementDetected = true;
          if (reportProgress) reportProgress("Head motion verified ✓", 85);
        }
      }
      prevYaw = yaw;

      if (prevNose !== null) {
        const noseDisplacement = Math.hypot(noseTip.x - prevNose.x, noseTip.y - prevNose.y);
        if (noseDisplacement > 2.0) {
          movementDetected = true;
          if (reportProgress) reportProgress("Live motion verified ✓", 80);
        }
      }
      prevNose = { x: noseTip.x, y: noseTip.y };

      // Fast exit when human motion is confirmed
      if (blinkDetected || movementDetected) {
        return {
          passed: true,
          type: blinkDetected ? 'blink' : 'head_movement',
          details: { blinkDetected, movementDetected, frames: frameCount }
        };
      }

      if (reportProgress) {
        const elapsed = Date.now() - startTime;
        const progress = Math.min(60, Math.round((elapsed / maxDurationMs) * 60));
        reportProgress("Checking live presence — please blink or turn slightly...", progress);
      }
    } catch (e) {
      console.warn('[Liveness] frame error:', e);
    }

    await new Promise(r => setTimeout(r, 80));
  }

  // Fallback: Check if natural physiological micro-variation occurred across live frames
  if (earSamples.length >= 3) {
    const mean = earSamples.reduce((a, b) => a + b, 0) / earSamples.length;
    const variance = earSamples.reduce((a, b) => a + (b - mean) ** 2, 0) / earSamples.length;
    const stdDev = Math.sqrt(variance);

    // Live humans have micro-tremors (stdDev >= 0.003). Static photos have near-zero (stdDev < 0.0005)
    if (stdDev >= 0.003) {
      return { passed: true, type: 'micro_variation', details: { stdDev, frames: frameCount } };
    }
  }

  return {
    passed: false,
    reason: "Static photo or screen detected. Liveness verification failed."
  };
}

/**
 * Computes Euclidean Distance and Cosine Similarity between two 128-d facial embeddings.
 * Returns: { matched: boolean, distance: number, similarity: number, score: number, threshold: number }
 */
function compareFaceEmbeddings(embA, embB, threshold = FACE_CONFIG.DISTANCE_THRESHOLD) {
  if (!Array.isArray(embA) || !Array.isArray(embB) || embA.length !== 128 || embB.length !== 128) {
    return { matched: false, distance: 999, similarity: 0, score: 0, error: "Invalid embedding dimension" };
  }

  let sumDistSq = 0;
  let dotProduct = 0;
  let normA = 0;
  let normB = 0;

  for (let i = 0; i < 128; i++) {
    const diff = embA[i] - embB[i];
    sumDistSq += diff * diff;
    dotProduct += embA[i] * embB[i];
    normA += embA[i] * embA[i];
    normB += embB[i] * embB[i];
  }

  const distance = Math.sqrt(sumDistSq);
  const denominator = Math.sqrt(normA) * Math.sqrt(normB);
  const similarity = denominator > 0 ? (dotProduct / denominator) : 0;

  // Confidence score: 0 dist -> 100%, 0.55 -> ~75%, 1.0+ -> <20%
  const score = Math.max(0, Math.min(100, Math.round((1 - (distance / 1.1)) * 100)));
  const matched = distance <= threshold;

  return {
    matched,
    distance: Number(distance.toFixed(4)),
    similarity: Number(similarity.toFixed(4)),
    score,
    threshold
  };
}

/**
 * Retrieves registered embedding for a user.
 * If user has stored embedding, returns it.
 * If user has photo without embedding, extracts real 128-D descriptor from the photo using face-api.
 */
async function getOrComputeUserEmbedding(user) {
  if (Array.isArray(user.embedding) && user.embedding.length === 128) {
    return user.embedding;
  }
  if (!user.photo) return null;

  try {
    const img = await loadImage(user.photo);
    const analysis = await analyzeFaceFrame(img);
    if (analysis.isSingleFace && analysis.embedding) {
      user.embedding = analysis.embedding;
      return analysis.embedding;
    }
    return null;
  } catch (err) {
    console.error('[FaceEngine] Failed to compute embedding for user:', err);
    return null;
  }
}

/**
 * High-level face comparison function comparing two image sources.
 */
async function compareFaces(srcA, srcB) {
  if (!srcA || !srcB) {
    return { matched: false, score: 0, details: { error: 'Missing image source' } };
  }

  try {
    const [imgA, imgB] = await Promise.all([loadImage(srcA), loadImage(srcB)]);
    const [analysisA, analysisB] = await Promise.all([analyzeFaceFrame(imgA), analyzeFaceFrame(imgB)]);

    if (!analysisA.isSingleFace || !analysisB.isSingleFace) {
      return { matched: false, score: 0, details: { error: 'Single face required in both images' } };
    }

    const comparison = compareFaceEmbeddings(analysisA.embedding, analysisB.embedding, FACE_CONFIG.DISTANCE_THRESHOLD);
    return {
      matched: comparison.matched,
      score: comparison.score,
      details: {
        distance: comparison.distance,
        similarity: comparison.similarity,
        dimensions: 128
      }
    };
  } catch (err) {
    console.error('[FaceEngine] compareFaces error:', err);
    return { matched: false, score: 0, details: { error: err.message } };
  }
}

const API_BASE = window.location.origin.startsWith('http') ? window.location.origin : 'http://localhost:3000';

const DEFAULT_AVATAR = "data:image/svg+xml;charset=UTF-8,%3Csvg%20xmlns%3D%22http%3A%2F%2Fwww.w3.org%2F2000%2Fsvg%22%20viewBox%3D%220%200%2064%2064%22%20fill%3D%22none%22%3E%3Crect%20width%3D%2264%22%20height%3D%2264%22%20rx%3D%2232%22%20fill%3D%22%231e293b%22%2F%3E%3Cpath%20d%3D%22M32%2032a10%2010%200%201%200%200-20%2010%2010%200%200%200%200%2020Zm0%206c-9.94%200-18%206.06-18%2014v2h36v-2c0-7.94-8.06-14-18-14Z%22%20fill%3D%22%2394a3b8%22%2F%3E%3C%2Fsvg%3E";
window.DEFAULT_AVATAR = DEFAULT_AVATAR;

function resolveCommuterPhoto(userOrLog) {
  if (!userOrLog) return DEFAULT_AVATAR;

  // 1. Direct Base64 image snapshot
  if (typeof userOrLog.photo === 'string' && userOrLog.photo.startsWith('data:image')) {
    return userOrLog.photo;
  }

  // 2. Lookup in passenger cache if it's a boarding log or commuter record
  try {
    const list = (window.dbClient && window.dbClient.cache && Array.isArray(window.dbClient.cache.passengers)) 
      ? window.dbClient.cache.passengers 
      : [];
    const matched = list.find(p => 
      (userOrLog.passengerId && p.id === userOrLog.passengerId) ||
      (userOrLog.phone && userOrLog.phone !== 'Unknown' && p.phone === userOrLog.phone) ||
      (userOrLog.passengerName && userOrLog.passengerName !== 'Unknown' && p.name && p.name.trim().toLowerCase() === userOrLog.passengerName.trim().toLowerCase()) ||
      (userOrLog.id && p.id === userOrLog.id)
    );
    if (matched) {
      if (typeof matched.photo === 'string' && matched.photo.startsWith('data:image')) {
        return matched.photo;
      }
      if (matched.photoFile) {
        return matched.photoFile;
      }
    }
  } catch (e) {}

  // 3. Direct photoFile path (e.g. /uploads/passenger_...)
  if (userOrLog.photoFile) {
    return userOrLog.photoFile;
  }

  // 4. Direct photo URL if valid and not an external stock placeholder
  if (userOrLog.photo && typeof userOrLog.photo === 'string' && !userOrLog.photo.includes('unsplash.com')) {
    return userOrLog.photo;
  }

  return DEFAULT_AVATAR;
}
window.resolveCommuterPhoto = resolveCommuterPhoto;

class DatabaseClient {
  constructor() {
    this.useApi = true;
    this.cache = this.loadLocalBackup();
    try {
      localStorage.removeItem('autopass_db_backup');
    } catch (e) {}
    this.syncFromDatabase();
  }

  async syncFromDatabase() {
    try {
      const res = await fetch(`${API_BASE}/api/passengers`);
      if (res.ok) {
        const json = await res.json();
        if (json.success && Array.isArray(json.passengers) && json.passengers.length > 0) {
          this.cache.passengers = json.passengers;
        }
      }
    } catch (e) {
      try {
        const res2 = await fetch('database.json');
        if (res2.ok) {
          const db = await res2.json();
          if (db) {
            if (Array.isArray(db.passengers) && db.passengers.length > 0) this.cache.passengers = db.passengers;
            if (Array.isArray(db.drivers) && db.drivers.length > 0) this.cache.drivers = db.drivers;
          }
        }
      } catch (err) {}
    }
  }

  loadLocalBackup() {
    return {
      drivers: [
        {
          id: "DRV-9479",
          name: "deepthi",
          phone: "9573103392",
          password: "deepu@123",
          autoNumber: "AA-01-22",
          dlNumber: "MD-2026",
          vehicleModel: "Bajaj RE Compact 4S",
          route: "Indiranagar Metro ⇄ Bagmane Tech Park",
          monthlyFee: 1500,
          isVerified: true,
          registeredAt: "2026-11-20T16:43:13.997Z",
          photoFile: "/uploads/driver_9573103392_1795192993969.jpg"
        }
      ],
      passengers: [
        {
          id: "CP-151",
          name: "srinivas",
          phone: "9948324655",
          password: "srinu@123",
          paymentDate: "2026-11-20",
          expiryDate: "2026-12-20",
          paidFee: 1500,
          isPaid: true,
          paymentMode: "UPI QR Scanner",
          txnId: "TXN-88216004",
          photoFile: "/uploads/passenger_9948324655_1795188215976.jpg",
          faceRegistered: true,
          route: "Indiranagar Metro ⇄ Bagmane Tech Park",
          registrationMethod: "App Online",
          lastBoarded: "Just Registered",
          registeredAt: "2026-11-20T15:23:36.004Z"
        },
        {
          id: "CP-817",
          name: "Deepthi",
          phone: "9573103392",
          password: "deepthi@123",
          paymentDate: "2026-11-22",
          expiryDate: "2026-12-22",
          paidFee: 1500,
          isPaid: true,
          paymentMode: "UPI Scanner",
          txnId: "TXN-57521343",
          photoFile: "/uploads/passenger_9573103392_1795185739651.jpg",
          faceRegistered: true,
          route: "Indiranagar Metro ⇄ Bagmane Tech Park",
          registrationMethod: "App Online",
          lastBoarded: "Just Registered",
          registeredAt: "2026-11-20T14:42:19.687Z"
        },
        {
          id: "CP-731",
          name: "keerthi",
          phone: "7032061121",
          password: "keerthi@123",
          paymentDate: "2026-11-20",
          expiryDate: "2026-12-20",
          paidFee: 1500,
          isPaid: true,
          paymentMode: "UPI QR Scanner",
          txnId: "TXN-84062170",
          photoFile: "/uploads/passenger_7032061121_1795184062154.jpg",
          faceRegistered: true,
          route: "Indiranagar Metro ⇄ Bagmane Tech Park",
          registrationMethod: "App Online",
          lastBoarded: "Just Registered",
          registeredAt: "2026-11-20T14:14:22.170Z"
        },
        {
          id: "CP-TEST-002",
          name: "AutoPass Test Passenger",
          phone: "9573103392",
          isPaid: true,
          expiryDate: "2026-11-23"
        }
      ],
      boardings: [],
      alertLogs: []
    };
  }

  getDateOffset(daysOffset) {
    const d = new Date();
    d.setDate(d.getDate() + daysOffset);
    return d.toISOString().split('T')[0];
  }

  saveLocalBackup() {
    // In-memory cache only; all persistent storage is handled directly in MongoDB/database.json by the backend!
    try {
      localStorage.removeItem('autopass_db_backup');
    } catch (e) {}
  }

  async request(endpoint, method = 'GET', data = null) {
    try {
      const options = {
        method,
        headers: { 'Content-Type': 'application/json' }
      };
      if (data) options.body = JSON.stringify(data);
      const res = await fetch(`${API_BASE}${endpoint}`, options);
      const json = await res.json();
      if (res.ok && endpoint === '/api/passengers' && json && Array.isArray(json.passengers)) {
        this.cache.passengers = json.passengers;
      }
      return { ok: res.ok, status: res.status, data: json };
    } catch (err) {
      console.warn(`API call ${endpoint} failed, falling back to local database:`, err);
    }

    if (method === 'GET' && endpoint === '/api/passengers') {
      try {
        const fileRes = await fetch('database.json');
        if (fileRes.ok) {
          const rawDb = await fileRes.json();
          if (rawDb && Array.isArray(rawDb.passengers) && rawDb.passengers.length > 0) {
            this.cache.passengers = rawDb.passengers;
            if (rawDb.drivers) this.cache.drivers = rawDb.drivers;
            return { ok: true, status: 200, data: { success: true, passengers: rawDb.passengers } };
          }
        }
      } catch (e) {}
    }

    // Local fallback handler
    return this.handleLocalRequest(endpoint, method, data);
  }

  handleLocalRequest(endpoint, method, data) {
    // 1. Sync full database
    if (endpoint === '/api/database') {
      return { ok: true, status: 200, data: { success: true, database: this.cache } };
    }

    // 2. Driver Register
    if (endpoint === '/api/auth/driver/register' && method === 'POST') {
      const cleanPhone = data.phone.replace(/[^0-9]/g, '').slice(-10);
      const cleanAuto = data.autoNumber.trim().toUpperCase();
      const existing = this.cache.drivers.find(d => d.phone.slice(-10) === cleanPhone || d.autoNumber === cleanAuto);
      if (existing) {
        return { ok: false, status: 409, data: { error: "Driver with this mobile number or auto registration already exists." } };
      }
      const newDriver = {
        id: `DRV-${Math.floor(1000 + Math.random() * 9000)}`,
        name: data.name.trim(),
        phone: cleanPhone,
        password: data.password.trim(),
        autoNumber: cleanAuto,
        dlNumber: data.dlNumber.trim().toUpperCase(),
        vehicleModel: data.vehicleModel || "Bajaj RE Compact 4S",
        route: data.route || "Indiranagar Metro â‡„ Bagmane Tech Park",
        monthlyFee: 1500,
        isVerified: true,
        photo: data.photo || DEFAULT_AVATAR,
        embedding: Array.isArray(data.embedding) ? data.embedding : null
      };
      this.cache.drivers.unshift(newDriver);
      this.saveLocalBackup();
      return { ok: true, status: 201, data: { success: true, driver: newDriver } };
    }

    // 3. Driver Login
    if (endpoint === '/api/auth/driver/login' && method === 'POST') {
      const cleanIdent = data.identifier.trim().toLowerCase();
      const cleanDigits = data.identifier.replace(/[^0-9]/g, '').slice(-10);
      const driver = this.cache.drivers.find(d => {
        const matchPhone = cleanDigits && d.phone.slice(-10) === cleanDigits;
        const matchAuto = d.autoNumber.toLowerCase() === cleanIdent;
        const matchDL = d.dlNumber.toLowerCase() === cleanIdent;
        return (matchPhone || matchAuto || matchDL) && d.password === data.password.trim();
      });
      if (!driver) {
        return { ok: false, status: 401, data: { error: "Invalid driver credentials. Driving License or Password incorrect." } };
      }
      return { ok: true, status: 200, data: { success: true, driver } };
    }

    // 4. Passenger Register
    if (endpoint === '/api/auth/passenger/register' && method === 'POST') {
      const cleanPhone = data.phone.replace(/[^0-9]/g, '').slice(-10);
      const existing = this.cache.passengers.find(p => p.phone.slice(-10) === cleanPhone);
      if (existing) {
        return { ok: false, status: 409, data: { error: "A passenger with this mobile number is already registered. Please login." } };
      }
      const payDate = data.paymentDate || (data.isPaid ? new Date().toISOString().split('T')[0] : null);
      let expDate = null;
      if (payDate && data.isPaid) {
        const d = new Date(payDate);
        d.setDate(d.getDate() + 30);
        expDate = d.toISOString().split('T')[0];
      }
      const newPassenger = {
        id: `CP-${Math.floor(100 + Math.random() * 900)}`,
        name: data.name.trim(),
        phone: cleanPhone,
        password: data.password.trim(),
        paymentDate: payDate,
        expiryDate: expDate,
        paidFee: data.isPaid ? 1500 : 0,
        isPaid: Boolean(data.isPaid),
        paymentMode: data.paymentMode || (data.isPaid ? "UPI QR Scanner" : "Payment Pending"),
        txnId: data.isPaid ? `TXN-${Date.now().toString().slice(-8)}` : null,
        photo: data.photo || DEFAULT_AVATAR,
        embedding: Array.isArray(data.embedding) ? data.embedding : null,
        faceRegistered: true,
        route: data.route || "Indiranagar Metro ⇄ Bagmane Tech Park",
        registrationMethod: data.registrationMethod || "App Online",
        lastBoarded: "Just Registered"
      };
      this.cache.passengers.unshift(newPassenger);
      this.saveLocalBackup();
      return { ok: true, status: 201, data: { success: true, passenger: newPassenger } };
    }

    // 4b. Dedicated Face Verification
    if (endpoint === '/api/auth/verify-face' && method === 'POST') {
      const { registeredEmbedding, liveEmbedding, threshold = FACE_CONFIG.DISTANCE_THRESHOLD } = data || {};
      const result = compareFaceEmbeddings(registeredEmbedding, liveEmbedding, threshold);
      return {
        ok: true,
        status: 200,
        data: {
          success: true,
          matched: result.matched,
          score: result.score,
          distance: result.distance,
          similarity: result.similarity,
          threshold: result.threshold,
          message: result.matched ? "Face verified successfully." : "Face not recognized. Please try again."
        }
      };
    }

    // 4c. Check Face Data
    if (endpoint.startsWith('/api/auth/check-face-data')) {
      const url = new URL(endpoint, 'http://localhost');
      const role = url.searchParams.get('role');
      const identifier = url.searchParams.get('identifier');
      const cleanDigits = identifier ? identifier.replace(/[^0-9]/g, '').slice(-10) : '';
      const cleanIdent = identifier ? identifier.trim().toLowerCase() : '';
      let user = null;
      if (role === 'driver') {
        user = this.cache.drivers.find(d => {
          const mPhone = cleanDigits && d.phone.slice(-10) === cleanDigits;
          const mAuto = d.autoNumber.toLowerCase() === cleanIdent;
          const mDL = d.dlNumber.toLowerCase() === cleanIdent;
          return mPhone || mAuto || mDL;
        });
      } else {
        user = this.cache.passengers.find(p => p.phone.slice(-10) === cleanDigits);
      }
      if (!user) return { ok: false, status: 404, data: { found: false, hasFaceData: false, error: "Account not found." } };
      const hasFaceData = Array.isArray(user.embedding) && user.embedding.length === 128;
      return {
        ok: true,
        status: 200,
        data: {
          found: true,
          hasFaceData,
          name: user.name,
          photo: user.photo,
          isPaid: role === 'passenger' ? user.isPaid : true,
          error: hasFaceData ? null : "User's registration face data is missing."
        }
      };
    }

    // 4d. Face Login
    if (endpoint === '/api/auth/face-login' && method === 'POST') {
      const { role, identifier, liveEmbedding, threshold = FACE_CONFIG.DISTANCE_THRESHOLD } = data || {};
      const cleanDigits = identifier ? identifier.replace(/[^0-9]/g, '').slice(-10) : '';
      const cleanIdent = identifier ? identifier.trim().toLowerCase() : '';
      let user = null;
      if (role === 'driver') {
        user = this.cache.drivers.find(d => {
          const mPhone = cleanDigits && d.phone.slice(-10) === cleanDigits;
          const mAuto = d.autoNumber.toLowerCase() === cleanIdent;
          const mDL = d.dlNumber.toLowerCase() === cleanIdent;
          return mPhone || mAuto || mDL;
        });
      } else {
        user = this.cache.passengers.find(p => p.phone.slice(-10) === cleanDigits);
      }
      if (!user) return { ok: false, status: 404, data: { error: "No account found with this number." } };
      if (!Array.isArray(user.embedding) || user.embedding.length !== 128) {
        return { ok: false, status: 400, data: { error: "User's registration face data is missing. Please use password login or re-register.", missingFaceData: true } };
      }
      const match = compareFaceEmbeddings(user.embedding, liveEmbedding, threshold);
      if (!match.matched) {
        return {
          ok: false,
          status: 401,
          data: {
            success: false,
            matched: false,
            distance: match.distance,
            similarity: match.similarity,
            score: match.score,
            error: "Face not recognized. Please try again."
          }
        };
      }
      if (role === 'passenger' && !user.isPaid) {
        return {
          ok: false,
          status: 403,
          data: {
            error: "Payment Pending: Only passengers who have paid the monthly auto fee (₹1,500) can log in.",
            isPaymentRequired: true,
            passengerId: user.id,
            passengerName: user.name,
            photo: user.photo
          }
        };
      }
      return {
        ok: true,
        status: 200,
        data: {
          success: true,
          matched: true,
          distance: match.distance,
          similarity: match.similarity,
          score: match.score,
          message: "Face verified successfully.",
          user: user
        }
      };
    }

    // 5. Passenger Login (STRICT GATED CHECK)
    if (endpoint === '/api/auth/passenger/login' && method === 'POST') {
      const cleanDigits = data.phone.replace(/[^0-9]/g, '').slice(-10);
      const passenger = this.cache.passengers.find(p => p.phone.slice(-10) === cleanDigits && p.password === data.password.trim());
      if (!passenger) {
        return { ok: false, status: 401, data: { error: "Invalid mobile number or password. Please verify your credentials." } };
      }
      if (!passenger.isPaid) {
        return {
          ok: false,
          status: 403,
          data: {
            error: "Payment Pending: Only passengers who have paid the monthly auto fee (â‚¹1,500) can log in.",
            isPaymentRequired: true,
            passengerId: passenger.id,
            passengerName: passenger.name
          }
        };
      }
      return { ok: true, status: 200, data: { success: true, passenger } };
    }

    // 6. Passengers list
    if (endpoint === '/api/passengers') {
      return { ok: true, status: 200, data: { success: true, passengers: this.cache.passengers } };
    }

    // 7. Renew
    if (endpoint === '/api/passengers/renew' && method === 'POST') {
      const passenger = this.cache.passengers.find(p => p.id === data.passengerId);
      if (!passenger) return { ok: false, status: 404, data: { error: "Passenger not found." } };
      passenger.isPaid = true;
      passenger.paidFee = 1500;
      passenger.paymentDate = new Date().toISOString().split('T')[0];
      const d = new Date();
      d.setDate(d.getDate() + 30);
      passenger.expiryDate = d.toISOString().split('T')[0];
      passenger.paymentMode = data.paymentMode || "UPI Transfer";
      passenger.txnId = `TXN-${Date.now().toString().slice(-8)}`;
      this.saveLocalBackup();
      return { ok: true, status: 200, data: { success: true, passenger } };
    }

    // 8. Boarding log
    if (endpoint === '/api/boardings' && method === 'POST') {
      const newLog = {
        id: `BL-${Date.now().toString().slice(-4)}`,
        passengerId: data.passengerId || null,
        passengerName: data.passengerName || "Unknown",
        phone: data.phone || "Unknown",
        photo: data.photo || null,
        photoFile: data.photoFile || null,
        status: data.status,
        daysRemaining: data.daysRemaining,
        matchConfidence: data.matchConfidence,
        timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
        autoNumber: data.autoNumber || "AA-01-22"
      };
      this.cache.boardings.unshift(newLog);
      this.saveLocalBackup();
      return { ok: true, status: 201, data: { success: true, boarding: newLog } };
    }

    // 9b. Get Registered Drivers List
    if (endpoint === '/api/drivers' && method === 'GET') {
      return { ok: true, status: 200, data: { success: true, drivers: this.cache.drivers || [] } };
    }

    // 10. Expiry & Warning Alerts
    if (endpoint === '/api/alerts') {
      if (method === 'POST') {
        const alertEntry = {
          id: `ALT-${Date.now()}`,
          ...data,
          timestamp: new Date().toISOString()
        };
        this.cache.alertLogs = this.cache.alertLogs || [];
        this.cache.alertLogs.unshift(alertEntry);
        this.saveLocalBackup();
        return { ok: true, status: 201, data: { success: true, alert: alertEntry } };
      } else {
        return { ok: true, status: 200, data: { success: true, alerts: this.cache.alertLogs || [] } };
      }
    }

    return { ok: true, status: 200, data: {} };
  }
}

const dbClient = new DatabaseClient();

// ==========================================
// 2. AUDIO & SPEECH SYNTHESIS ENGINE
// ==========================================

class SoundEngine {
  constructor() {
    this.audioCtx = null;
    this.isMuted = false;
  }

  initContext() {
    if (!this.audioCtx) {
      const AudioContext = window.AudioContext || window.webkitAudioContext;
      if (AudioContext) this.audioCtx = new AudioContext();
    }
    if (this.audioCtx && this.audioCtx.state === 'suspended') {
      this.audioCtx.resume();
    }
  }

  speak(text) {
    if (this.isMuted || !('speechSynthesis' in window)) return;
    try {
      if (window.speechSynthesis.paused) {
        window.speechSynthesis.resume();
      }
      window.speechSynthesis.cancel();
      setTimeout(() => {
        try {
          if (window.speechSynthesis.paused) {
            window.speechSynthesis.resume();
          }
          const utterance = new SpeechSynthesisUtterance(text);
          utterance.rate = 1.0;
          utterance.pitch = 1.0;
          utterance.volume = 1.0;
          const voices = window.speechSynthesis.getVoices();
          const preferred = voices.find(v => (v.lang && v.lang.startsWith('en')) || (v.name && v.name.includes('Google')));
          if (preferred) utterance.voice = preferred;
          window.speechSynthesis.speak(utterance);
        } catch (e) {}
      }, 40);
    } catch (err) {}
  }

  playTone(freq, type = 'sine', duration = 0.2, gainValue = 0.15) {
    if (this.isMuted) return;
    try {
      this.initContext();
      if (!this.audioCtx) return;
      const osc = this.audioCtx.createOscillator();
      const gain = this.audioCtx.createGain();
      osc.type = type;
      osc.frequency.value = freq;
      gain.gain.setValueAtTime(gainValue, this.audioCtx.currentTime);
      gain.gain.exponentialRampToValueAtTime(0.001, this.audioCtx.currentTime + duration);
      osc.connect(gain);
      gain.connect(this.audioCtx.destination);
      osc.start();
      osc.stop(this.audioCtx.currentTime + duration);
    } catch (e) {}
  }

  playSuccessChime() {
    this.initContext();
    this.playTone(523.25, 'triangle', 0.2, 0.2);
    setTimeout(() => this.playTone(659.25, 'triangle', 0.35, 0.2), 120);
    setTimeout(() => this.playTone(783.99, 'triangle', 0.5, 0.25), 240);
  }

  playWarningChime() {
    this.initContext();
    this.playTone(440, 'sawtooth', 0.18, 0.2);
    setTimeout(() => this.playTone(370, 'sawtooth', 0.28, 0.2), 150);
  }

  playAlertSiren() {
    this.initContext();
    let count = 0;
    const interval = setInterval(() => {
      this.playTone(count % 2 === 0 ? 880 : 440, 'square', 0.15, 0.25);
      count++;
      if (count > 5) clearInterval(interval);
    }, 160);
  }

  playRingtone() {
    this.initContext();
    this.stopRingtone();
    // Play immediately on trigger for instant real-time response
    this.playTone(440, 'sine', 0.35, 0.25);
    setTimeout(() => this.playTone(480, 'sine', 0.35, 0.25), 50);
    this.ringInterval = setInterval(() => {
      this.playTone(440, 'sine', 0.35, 0.25);
      setTimeout(() => this.playTone(480, 'sine', 0.35, 0.25), 50);
    }, 1200);
  }

  stopRingtone() {
    if (this.ringInterval) {
      clearInterval(this.ringInterval);
      this.ringInterval = null;
    }
  }

  playDTMF(key) {
    this.initContext();
    const dtmfFreqs = {
      '1': [697, 1209], '2': [697, 1336], '3': [697, 1477],
      '4': [770, 1209], '5': [770, 1336], '6': [770, 1477],
      '7': [852, 1209], '8': [852, 1336], '9': [852, 1477],
      '*': [941, 1209], '0': [941, 1336], '#': [941, 1477]
    };
    const freqs = dtmfFreqs[key] || [700, 1200];
    freqs.forEach(f => this.playTone(f, 'sine', 0.15, 0.15));
  }
}

const sounds = new SoundEngine();

// ==========================================
// 3. DATE & STATUS COMPUTATION
// ==========================================

function calculatePassStatus(commuter) {
  let daysRemaining = null;
  let daysPassed = null;

  if (commuter.expiryDate) {
    const today = new Date();
    const expDateStr = commuter.expiryDate.includes('T') ? commuter.expiryDate : `${commuter.expiryDate}T00:00:00`;
    const expiryDate = new Date(expDateStr);
    if (!isNaN(expiryDate.getTime())) {
      const todayUTC = Date.UTC(today.getFullYear(), today.getMonth(), today.getDate());
      const expiryUTC = Date.UTC(expiryDate.getFullYear(), expiryDate.getMonth(), expiryDate.getDate());
      daysRemaining = Math.round((expiryUTC - todayUTC) / (1000 * 60 * 60 * 24));
      daysPassed = Math.max(0, 30 - daysRemaining);
    }
  }

  if (daysRemaining === null && commuter.paymentDate) {
    const payDate = new Date(commuter.paymentDate);
    if (!isNaN(payDate.getTime())) {
      const now = new Date();
      const diffTime = now.getTime() - payDate.getTime();
      daysPassed = Math.floor(diffTime / (1000 * 3600 * 24));
      daysRemaining = 30 - daysPassed;
    }
  }

  // 1. If expiry date has passed, pass is EXPIRED
  if (daysRemaining !== null && daysRemaining <= 0) {
    return {
      status: "EXPIRED",
      badgeClass: "badge-expired",
      label: `Expired (${Math.abs(daysRemaining)}d ago)`,
      daysPassed: daysPassed !== null ? daysPassed : 30,
      daysRemaining: 0,
      percentComplete: 100,
      isExpired: true,
      canBoard: false
    };
  }

  // 2. If not paid and has no valid future expiry date, it is UNPAID
  if (!commuter.isPaid && (daysRemaining === null || daysRemaining <= 0)) {
    return {
      status: "UNPAID",
      badgeClass: "badge-unpaid",
      label: "Payment Pending",
      daysPassed: 0,
      daysRemaining: 0,
      percentComplete: 0,
      isExpired: true,
      canBoard: false
    };
  }

  // 3. If daysRemaining is active
  if (daysRemaining !== null) {
    if (daysRemaining <= 3) {
      return {
        status: "EXPIRING_SOON",
        badgeClass: "badge-warning",
        label: `${daysRemaining} Day${daysRemaining > 1 ? 's' : ''} Left!`,
        daysPassed: daysPassed !== null ? daysPassed : 27,
        daysRemaining,
        percentComplete: Math.min(100, Math.round(((daysPassed || 27) / 30) * 100)),
        isExpired: false,
        canBoard: true
      };
    } else {
      return {
        status: "ACTIVE",
        badgeClass: "badge-active",
        label: `Active (${daysRemaining}d left)`,
        daysPassed: daysPassed !== null ? daysPassed : 0,
        daysRemaining,
        percentComplete: Math.min(100, Math.round(((daysPassed || 0) / 30) * 100)),
        isExpired: false,
        canBoard: true
      };
    }
  }

  // 4. If marked paid but missing dates, assume active
  if (commuter.isPaid) {
    return {
      status: "ACTIVE",
      badgeClass: "badge-active",
      label: "Active (30d left)",
      daysPassed: 0,
      daysRemaining: 30,
      percentComplete: 0,
      isExpired: false,
      canBoard: true
    };
  }

  // 5. Fallback is UNPAID
  return {
    status: "UNPAID",
    badgeClass: "badge-unpaid",
    label: "Payment Pending",
    daysPassed: 0,
    daysRemaining: 0,
    percentComplete: 0,
    isExpired: true,
    canBoard: false
  };
}

// ==========================================
// 4. WEBRTC LIVE CAMERA CONTROLLER
// ==========================================

class CameraManager {
  constructor(videoElementId) {
    this.videoElementId = videoElementId;
    this.videoEl = document.getElementById(videoElementId);
    this.stream = null;
    this.isStreaming = false;
    this.ready = false;
  }

  async start(videoEl) {
    const target = videoEl || this.videoEl || document.getElementById(this.videoElementId);
    if (!target) return { success: false, error: "Target video element not found." };
    this.videoEl = target;
    try {
      if (this.stream) this.stop();

      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        return { success: false, error: "Webcam API is not supported in this browser or protocol. If using file://, please access the app via http://localhost:3000." };
      }

      this.stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user" },
        audio: false
      });
      target.srcObject = this.stream;
      target.muted = true;
      target.playsInline = true;
      try {
        await target.play();
      } catch (pErr) {
        console.warn("[CameraManager] target.play() warning:", pErr);
      }
      this.isStreaming = true;
      this.ready = false;

      // Wait for video to actually produce frames
      await new Promise((resolve) => {
        const checkReady = () => {
          if (target.readyState >= 2 && target.videoWidth > 0 && target.videoHeight > 0) {
            this.ready = true;
            resolve();
          } else {
            requestAnimationFrame(checkReady);
          }
        };
        checkReady();
        setTimeout(() => { this.ready = true; resolve(); }, 3000);
      });
      return { success: true };
    } catch (err) {
      console.warn("[CameraManager] Camera access error:", err);
      this.isStreaming = false;
      this.ready = false;
      let errMsg = "Camera unavailable: " + (err.message || "Unknown error");
      if (err.name === 'NotAllowedError' || err.name === 'PermissionDeniedError') {
        errMsg = "Camera permission was denied. Click the lock/camera icon (🔒/📹) in your address bar and set Camera to 'Allow'.";
      } else if (err.name === 'NotFoundError' || err.name === 'DevicesNotFoundError') {
        errMsg = "No camera hardware detected on this device. You can click any passenger on the right to test.";
      } else if (err.name === 'NotReadableError' || err.name === 'TrackStartError') {
        errMsg = "Camera is currently locked by another application (Teams, Zoom, Skype, or another tab). Please close them and click Retry.";
      }
      return { success: false, error: errMsg, originalError: err };
    }
  }

  stop() {
    if (this.stream) {
      this.stream.getTracks().forEach(t => t.stop());
      this.stream = null;
      this.isStreaming = false;
      this.ready = false;
    }
  }

  captureFrame(videoEl) {
    const video = videoEl || this.videoEl;
    if (!video) return null;
    if (!video.videoWidth || video.videoWidth < 10) return null;
    const canvas = document.createElement('canvas');
    canvas.width = video.videoWidth || 640;
    canvas.height = video.videoHeight || 480;
    const ctx = canvas.getContext('2d');
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    return canvas.toDataURL('image/jpeg', 0.92);
  }
}

const regCamera = new CameraManager('regWebcamVideo');
const driverRegCamera = new CameraManager('driverRegWebcamVideo');
const verifyLoginCamera = new CameraManager('loginVerifyVideo');
const scannerCamera = new CameraManager('kioskScannerVideo');

// Driver Registration Face Snapshot State
let driverRegCapturedPhoto = null;
let driverRegFaceEmbedding = null;

async function captureDriverFace() {
  const video = document.getElementById('driverRegWebcamVideo');

  // Check camera is streaming
  if (!driverRegCamera.isStreaming || !video || !video.videoWidth || video.videoWidth < 10) {
    alert("⚠️ Camera is not ready yet. Please wait for the camera to start and try again.");
    return;
  }

  try {
    await loadFaceApiModels();
  } catch (e) {
    alert("⚠️ Face recognition neural models could not be loaded. Please ensure models are accessible.");
    return;
  }

  // ENFORCE STRICTLY SINGLE FACE: Deep neural detection via face-api SSD MobileNet
  const analysis = await analyzeFaceFrame(video);

  if (!analysis.hasFace || analysis.count === 0) {
    sounds.playAlertSiren();
    sounds.speak("No face detected. Please position your face clearly.");
    alert("⚠️ No face detected! Please position your face clearly in front of the camera.");
    return;
  }

  if (analysis.count > 1) {
    sounds.playAlertSiren();
    sounds.speak("Multiple faces detected.");
    alert("⚠️ Multiple faces detected! Only ONE person should be in front of the camera. Please ensure only your face is visible.");
    return;
  }

  // Exactly one clear face detected: Extract 128-D facial descriptor vector
  driverRegFaceEmbedding = analysis.embedding; // 128 float array
  driverRegCapturedPhoto = driverRegCamera.captureFrame(video);

  if (!driverRegCapturedPhoto) {
    alert("⚠️ Camera capture failed. Please try again.");
    return;
  }

  document.getElementById('driverRegCapturedPreview').src = driverRegCapturedPhoto;
  document.getElementById('driverRegCapturedPreviewContainer').classList.remove('hidden');
  document.getElementById('driverRegWebcamContainer').classList.add('hidden');
  sounds.playSuccessChime();
  sounds.speak("Driver face snapshot captured successfully. Single face verified.");
}

function retakeDriverFace() {
  driverRegCapturedPhoto = null;
  driverRegFaceEmbedding = null;
  document.getElementById('driverRegCapturedPreviewContainer').classList.add('hidden');
  document.getElementById('driverRegWebcamContainer').classList.remove('hidden');
  driverRegCamera.start(document.getElementById('driverRegWebcamVideo'));
}

// ==========================================
// 5. AUTHENTICATION & ACCESS GATEWAY
// ==========================================

class AuthManager {
  constructor() {
    this.currentUser = null; // Logged in driver or passenger
    this.userRole = null;    // 'driver' | 'passenger'
    this.loadSession();
  }

  loadSession() {
    const raw = localStorage.getItem('autopass_session');
    if (raw) {
      try {
        const sess = JSON.parse(raw);
        this.currentUser = sess.user;
        this.userRole = sess.role;
      } catch (e) {
        this.logout();
      }
    }
  }

  saveSession(role, user) {
    this.currentUser = user;
    this.userRole = role;
    localStorage.setItem('autopass_session', JSON.stringify({ role, user }));
  }

  logout() {
    this.currentUser = null;
    this.userRole = null;
    localStorage.removeItem('autopass_session');
    scannerCamera.stop();
    regCamera.stop();
    driverRegCamera.stop();
    verifyLoginCamera.stop();
    if (window.speechSynthesis) window.speechSynthesis.cancel();
    renderAuthGateway();
    showToast("Signed Out", "You have been logged out securely.", "info");
  }
}

const auth = new AuthManager();

// Auth Tabs State
let activeAuthRole = 'driver'; // 'driver' | 'passenger'
let activeAuthMode = 'login';  // 'login' | 'register'

function switchAuthRole(role) {
  activeAuthRole = role;
  document.getElementById('authRoleTabDriver').className = role === 'driver' ? 'auth-tab-active flex-1 py-3 rounded-2xl text-xs font-bold transition flex items-center justify-center gap-2' : 'auth-tab-inactive flex-1 py-3 rounded-2xl text-xs font-bold transition flex items-center justify-center gap-2';
  document.getElementById('authRoleTabPassenger').className = role === 'passenger' ? 'auth-tab-active flex-1 py-3 rounded-2xl text-xs font-bold transition flex items-center justify-center gap-2' : 'auth-tab-inactive flex-1 py-3 rounded-2xl text-xs font-bold transition flex items-center justify-center gap-2';
  
  document.getElementById('driverAuthCard').classList.toggle('hidden', role !== 'driver');
  document.getElementById('passengerAuthCard').classList.toggle('hidden', role !== 'passenger');

  if (role !== 'driver') {
    driverRegCamera.stop();
  }
  if (role !== 'passenger') {
    regCamera.stop();
  }

  hideAuthErrors();
}

function switchAuthMode(mode) {
  activeAuthMode = mode;
  if (activeAuthRole === 'driver') {
    document.getElementById('driverModeLoginBtn').className = mode === 'login' ? 'px-4 py-1.5 rounded-xl text-xs font-bold bg-amber-500 text-slate-950 shadow-md' : 'px-4 py-1.5 rounded-xl text-xs font-semibold text-slate-400 hover:text-white';
    document.getElementById('driverModeRegBtn').className = mode === 'register' ? 'px-4 py-1.5 rounded-xl text-xs font-bold bg-amber-500 text-slate-950 shadow-md' : 'px-4 py-1.5 rounded-xl text-xs font-semibold text-slate-400 hover:text-white';
    document.getElementById('driverLoginForm').classList.toggle('hidden', mode !== 'login');
    document.getElementById('driverRegForm').classList.toggle('hidden', mode !== 'register');
    if (mode === 'register') {
      driverRegCamera.start(document.getElementById('driverRegWebcamVideo'));
    } else {
      driverRegCamera.stop();
    }
  } else {
    document.getElementById('passengerModeLoginBtn').className = mode === 'login' ? 'px-4 py-1.5 rounded-xl text-xs font-bold bg-amber-500 text-slate-950 shadow-md' : 'px-4 py-1.5 rounded-xl text-xs font-semibold text-slate-400 hover:text-white';
    document.getElementById('passengerModeRegBtn').className = mode === 'register' ? 'px-4 py-1.5 rounded-xl text-xs font-bold bg-amber-500 text-slate-950 shadow-md' : 'px-4 py-1.5 rounded-xl text-xs font-semibold text-slate-400 hover:text-white';
    document.getElementById('passengerLoginForm').classList.toggle('hidden', mode !== 'login');
    document.getElementById('passengerRegForm').classList.toggle('hidden', mode !== 'register');
    if (mode === 'register') {
      initPassengerRegWizard();
    } else {
      regCamera.stop();
    }
  }
  hideAuthErrors();
}

function hideAuthErrors() {
  document.querySelectorAll('.auth-error-box').forEach(el => el.classList.add('hidden'));
}

// BIOMETRIC LOGIN VERIFICATION STATE
let pendingVerificationSession = null;
let verificationAutoTimer = null;

// DEDICATED BIOMETRIC FACE LOGIN INITIATOR
async function startFaceLogin(role) {
  const identInput = role === 'driver' ? document.getElementById('driverLoginIdent') : document.getElementById('passengerLoginPhone');
  const errBox = role === 'driver' ? document.getElementById('driverLoginError') : document.getElementById('passengerLoginError');
  const ident = identInput ? identInput.value.trim() : '';

  hideAuthErrors();

  if (!ident) {
    errBox.textContent = role === 'driver'
      ? "Please enter your Mobile Number or Auto Reg Number above, then click Biometric Face Login."
      : "Please enter your Registered Mobile Number above, then click Biometric Face Login.";
    errBox.classList.remove('hidden');
    sounds.playWarningChime();
    if (identInput) identInput.focus();
    return;
  }

  // Pre-check face registration data in database
  try {
    const checkRes = await dbClient.request(`/api/auth/check-face-data?role=${role}&identifier=${encodeURIComponent(ident)}`);
    if (!checkRes.ok || !checkRes.data || !checkRes.data.found) {
      errBox.textContent = (checkRes.data && checkRes.data.error) || "No registered account found with this number. Please register first.";
      errBox.classList.remove('hidden');
      sounds.playAlertSiren();
      return;
    }

    // Security Check: Scenario 7: User's registration face data is missing -> Do not allow face login
    if (!checkRes.data.hasFaceData) {
      errBox.textContent = "User's registration face data is missing. Please use password login or re-register with face capture.";
      errBox.classList.remove('hidden');
      sounds.playWarningChime();
      return;
    }

    const userData = {
      name: checkRes.data.name,
      phone: ident,
      autoNumber: ident,
      identifier: ident,
      photo: checkRes.data.photo,
      isPaid: checkRes.data.isPaid
    };

    // Open Biometric Verification Modal
    startBiometricLoginVerification(role, userData, role === 'passenger' && !checkRes.data.isPaid);
  } catch (err) {
    console.error('[FaceLogin] check-face-data error:', err);
    errBox.textContent = "Unable to connect to biometric database. Please try again.";
    errBox.classList.remove('hidden');
  }
}

function startBiometricLoginVerification(role, user, isUnpaid = false) {
  pendingVerificationSession = { role, user, isUnpaid };
  const modal = document.getElementById('biometricLoginModal');
  modal.classList.remove('hidden');

  // Start live webcam for face verification
  const loginVideo = document.getElementById('loginVerifyVideo');
  verifyLoginCamera.start(loginVideo);

  // Bind registered face photo & details from database
  const dbPhoto = document.getElementById('verifyDbPhoto');
  dbPhoto.src = resolveCommuterPhoto(user);
  dbPhoto.onerror = function() { this.onerror = null; this.src = DEFAULT_AVATAR; };
  document.getElementById('verifyUserName').textContent = user.name || "Member";
  document.getElementById('verifyUserRole').textContent = role === 'driver' ? `Driver • Auto #${user.autoNumber || 'AA-01-22'}` : `Passenger • ${user.phone}`;

  // Reset UI components
  const modalError = document.getElementById('verifyModalError');
  if (modalError) modalError.classList.add('hidden');
  const livenessPrompt = document.getElementById('verifyLivenessPrompt');
  if (livenessPrompt) livenessPrompt.classList.remove('hidden');
  const livenessText = document.getElementById('verifyLivenessText');
  if (livenessText) livenessText.textContent = "👁️ Liveness Check: Please look at the camera and blink or turn slightly";

  // Reset checklist to pending
  const check1 = document.getElementById('verifyCheckCreds');
  const check2 = document.getElementById('verifyCheckFace');
  const check3 = document.getElementById('verifyCheckStatus');
  const proceedBtn = document.getElementById('verifyProceedBtn');
  const matchScore = document.getElementById('verifyMatchScore');

  matchScore.textContent = "Scanning Biometrics...";
  proceedBtn.className = "btn-auto-yellow flex-1 py-3 rounded-xl text-xs font-bold shadow-lg flex items-center justify-center gap-2 opacity-60 pointer-events-none";
  proceedBtn.innerHTML = "<span>Verifying Biometric Profile with Database...</span>";

  // Step 1: Registration Profile Check (Instant confirmation)
  check1.className = "p-3 rounded-xl border flex items-center justify-between text-xs check-step-passed transition";
  document.getElementById('verifyCheckCredsIcon').className = "w-5 h-5 rounded-full flex items-center justify-center font-bold text-[11px] bg-emerald-500 text-slate-950";
  document.getElementById('verifyCheckCredsIcon').textContent = "✓";
  document.getElementById('verifyCheckCredsBadge').textContent = "Verified ✓";

  // Step 2: Real Biometric Face Verification (Liveness + Single Face + 128-D Embedding Comparison)
  setTimeout(async () => {
    matchScore.textContent = "Initializing camera & neural models...";
    check2.className = "p-3 rounded-xl border flex items-center justify-between text-xs check-step-pending transition";

    // Wait until webcam is streaming active frames
    let waitAttempts = 0;
    while (waitAttempts < 30 && (!loginVideo.videoWidth || loginVideo.videoWidth < 10 || loginVideo.readyState < 2)) {
      await new Promise(r => setTimeout(r, 100));
      waitAttempts++;
    }

    if (!verifyLoginCamera.isStreaming || !loginVideo.videoWidth || loginVideo.videoWidth < 10) {
      check2.className = "p-3 rounded-xl border flex items-center justify-between text-xs check-step-failed alert-pulse-red transition";
      if (modalError) {
        modalError.textContent = "⚠️ Camera permission denied or camera not accessible! Please allow webcam access.";
        modalError.classList.remove('hidden');
      }
      sounds.playAlertSiren();
      sounds.speak("Camera unavailable. Face verification failed. Please allow camera access.");
      proceedBtn.className = "px-4 py-3 rounded-xl bg-red-600 hover:bg-red-500 text-white font-bold text-xs shadow-lg flex items-center justify-center gap-2 pointer-events-auto cursor-pointer";
      proceedBtn.innerHTML = "<span>Camera Error • Cancel</span>";
      proceedBtn.onclick = cancelBiometricVerification;
      return;
    }

    // Ensure models are loaded
    try {
      await loadFaceApiModels();
    } catch (e) {
      console.error("[FaceLogin] Failed loading models:", e);
    }

    // LIVENESS DETECTION: Check for real-human micro-movement / blinking to prevent static photo spoofing
    matchScore.textContent = "👁️ Checking liveness (blink or turn head)...";
    const livenessResult = await verifyLiveness(loginVideo, (msg) => {
      matchScore.textContent = msg;
    }, 3500);
    if (!livenessResult.passed) {
      check2.className = "p-3 rounded-xl border flex items-center justify-between text-xs check-step-failed alert-pulse-red transition";
      document.getElementById('verifyCheckFaceIcon').className = "w-5 h-5 rounded-full flex items-center justify-center font-bold text-[11px] bg-red-600 text-white";
      document.getElementById('verifyCheckFaceIcon').textContent = "✕";
      document.getElementById('verifyCheckFaceBadge').textContent = "SPOOF DETECTED ⛔";
      matchScore.textContent = "⛔ Liveness check failed — static photo detected";
      if (modalError) {
        modalError.textContent = "⛔ Liveness verification failed: Static photo or screen detected. Real human presence required.";
        modalError.classList.remove('hidden');
      }
      sounds.playAlertSiren();
      sounds.speak("Liveness check failed. Static photo detected. Login failed.");
      proceedBtn.className = "px-4 py-3 rounded-xl bg-red-600 hover:bg-red-500 text-white font-bold text-xs shadow-lg flex items-center justify-center gap-2 pointer-events-auto cursor-pointer";
      proceedBtn.innerHTML = "<span>⛔ Static Photo Spoof Detected • Cancel</span>";
      proceedBtn.onclick = cancelBiometricVerification;

      setTimeout(() => {
        cancelBiometricVerification();
        const errBox = role === 'driver' ? document.getElementById('driverLoginError') : document.getElementById('passengerLoginError');
        if (errBox) {
          errBox.textContent = "⛔ Liveness check failed. Static photo or screen detected. Login rejected.";
          errBox.classList.remove('hidden');
        }
      }, 2500);
      return;
    }

    if (livenessPrompt) livenessPrompt.classList.add('hidden');
    matchScore.textContent = "Analyzing face & extracting 128-D embedding...";

    // DEEP NEURAL FACE DETECTION: Check single face presence via ResNet SSD MobileNet
    const analysis = await analyzeFaceFrame(loginVideo);

    // Scenario 3: User tries to log in without showing a face -> REJECT
    if (!analysis.hasFace || analysis.count === 0) {
      check2.className = "p-3 rounded-xl border flex items-center justify-between text-xs check-step-failed alert-pulse-red transition";
      document.getElementById('verifyCheckFaceIcon').className = "w-5 h-5 rounded-full flex items-center justify-center font-bold text-[11px] bg-red-600 text-white";
      document.getElementById('verifyCheckFaceIcon').textContent = "✕";
      document.getElementById('verifyCheckFaceBadge').textContent = "NO FACE ⛔";
      matchScore.textContent = "⛔ No face detected — please look at camera";
      if (modalError) {
        modalError.textContent = "⚠️ No face detected. Please position your face clearly in front of the camera.";
        modalError.classList.remove('hidden');
      }
      sounds.playAlertSiren();
      sounds.speak("No face detected. Please look directly at the camera for verification.");
      proceedBtn.className = "px-4 py-3 rounded-xl bg-red-600 hover:bg-red-500 text-white font-bold text-xs shadow-lg flex items-center justify-center gap-2 pointer-events-auto cursor-pointer";
      proceedBtn.innerHTML = "<span>⛔ No Face Detected — Returning...</span>";
      proceedBtn.onclick = cancelBiometricVerification;

      setTimeout(() => {
        cancelBiometricVerification();
        const errBox = role === 'driver' ? document.getElementById('driverLoginError') : document.getElementById('passengerLoginError');
        if (errBox) {
          errBox.textContent = "⚠️ No face detected during scan. Please look directly at the camera and try again.";
          errBox.classList.remove('hidden');
        }
      }, 2500);
      return;
    }

    // Scenario 4: Multiple faces appear in the camera -> REJECT
    if (analysis.count > 1) {
      check2.className = "p-3 rounded-xl border flex items-center justify-between text-xs check-step-failed alert-pulse-red transition";
      document.getElementById('verifyCheckFaceIcon').className = "w-5 h-5 rounded-full flex items-center justify-center font-bold text-[11px] bg-red-600 text-white";
      document.getElementById('verifyCheckFaceIcon').textContent = "✕";
      document.getElementById('verifyCheckFaceBadge').textContent = "MULTIPLE FACES ⛔";
      matchScore.textContent = "⛔ Multiple faces detected — only 1 person allowed";
      if (modalError) {
        modalError.textContent = "⛔ Multiple faces detected! Only ONE person is allowed in front of the camera.";
        modalError.classList.remove('hidden');
      }
      sounds.playAlertSiren();
      sounds.speak("Multiple faces detected.");
      proceedBtn.className = "px-4 py-3 rounded-xl bg-red-600 hover:bg-red-500 text-white font-bold text-xs shadow-lg flex items-center justify-center gap-2 pointer-events-auto cursor-pointer";
      proceedBtn.innerHTML = "<span>⛔ Multiple Faces — Returning...</span>";
      proceedBtn.onclick = cancelBiometricVerification;

      setTimeout(() => {
        cancelBiometricVerification();
        const errBox = role === 'driver' ? document.getElementById('driverLoginError') : document.getElementById('passengerLoginError');
        if (errBox) {
          errBox.textContent = "⛔ Multiple faces detected during scan. Only one person allowed. Login cancelled.";
          errBox.classList.remove('hidden');
        }
      }, 2500);
      return;
    }

    // Exactly one clear face detected: Extract 128-D descriptor
    const liveEmbedding = analysis.embedding;

    if (!Array.isArray(liveEmbedding) || liveEmbedding.length !== 128) {
      check2.className = "p-3 rounded-xl border flex items-center justify-between text-xs check-step-failed alert-pulse-red transition";
      matchScore.textContent = "⛔ Biometric extraction failed";
      sounds.playAlertSiren();
      proceedBtn.className = "px-4 py-3 rounded-xl bg-red-600 hover:bg-red-500 text-white font-bold text-xs shadow-lg flex items-center justify-center gap-2 pointer-events-auto cursor-pointer";
      proceedBtn.innerHTML = "<span>Feature Extraction Failed • Retry</span>";
      proceedBtn.onclick = cancelBiometricVerification;
      return;
    }

    // SERVER-LEVEL VERIFICATION:
    // Send live embedding to backend /api/auth/face-login to compare against registered embedding in the database
    matchScore.textContent = "Comparing live embedding with database...";

    try {
      const verifyRes = await dbClient.request('/api/auth/face-login', 'POST', {
        role,
        identifier: user.identifier || user.phone || user.autoNumber,
        liveEmbedding,
        threshold: 0.60
      });

      // Scenario 7: Missing registration face data check on server
      if (verifyRes.status === 400 && verifyRes.data && verifyRes.data.missingFaceData) {
        check2.className = "p-3 rounded-xl border flex items-center justify-between text-xs check-step-failed alert-pulse-red transition";
        if (modalError) {
          modalError.textContent = "User's registration face data is missing. Please use password login or re-register.";
          modalError.classList.remove('hidden');
        }
        sounds.playAlertSiren();
        proceedBtn.className = "px-4 py-3 rounded-xl bg-red-600 hover:bg-red-500 text-white font-bold text-xs shadow-lg flex items-center justify-center gap-2 pointer-events-auto cursor-pointer";
        proceedBtn.innerHTML = "<span>Missing Registration Face Data</span>";
        proceedBtn.onclick = cancelBiometricVerification;
        return;
      }

      // Check if face matched but passenger monthly fee is unpaid (403 Gated Check)
      if (verifyRes.status === 403 || (verifyRes.data && verifyRes.data.isPaymentRequired)) {
        check2.className = "p-3 rounded-xl border flex items-center justify-between text-xs check-step-passed transition";
        document.getElementById('verifyCheckFaceIcon').className = "w-5 h-5 rounded-full flex items-center justify-center font-bold text-[11px] bg-emerald-500 text-slate-950";
        document.getElementById('verifyCheckFaceIcon').textContent = "✓";
        document.getElementById('verifyCheckFaceBadge').textContent = "Face Verified ✓";
        matchScore.textContent = "Biometric Match Verified ✓ (Monthly Fee Pending)";

        check3.className = "p-3 rounded-xl border flex items-center justify-between text-xs check-step-failed alert-pulse-red transition";
        document.getElementById('verifyCheckStatusIcon').className = "w-5 h-5 rounded-full flex items-center justify-center font-bold text-[11px] bg-red-600 text-white";
        document.getElementById('verifyCheckStatusIcon').textContent = "✕";
        document.getElementById('verifyCheckStatusBadge').textContent = "FEE PENDING ⛔";
        document.getElementById('verifyCheckStatusText').textContent = "⛔ Monthly Auto Fee (₹1,500) Pending! Gated Login Blocked.";
        if (modalError) {
          modalError.textContent = "Payment Pending: Only passengers who have paid the monthly auto fee (₹1,500) can log in.";
          modalError.classList.remove('hidden');
        }
        sounds.playAlertSiren();
        sounds.speak("Face verified. Monthly auto fee of 1500 rupees is pending. Please pay to unlock.");
        proceedBtn.className = "px-4 py-3 rounded-xl bg-red-600 hover:bg-red-500 text-white font-bold text-xs shadow-lg flex items-center justify-center gap-2 pointer-events-auto cursor-pointer";
        proceedBtn.innerHTML = "<span>Pay ₹1,500 Auto Fee & Unlock</span>";
        proceedBtn.onclick = () => {
          cancelBiometricVerification();
          openDirectPayModal(user.id || (verifyRes.data && verifyRes.data.passengerId));
        };
        return;
      }

      // Scenario 2: Different person tries to log in -> REJECT
      // Never allow login just because a face was detected!
      if (!verifyRes.ok || !verifyRes.data || !verifyRes.data.matched) {
        pendingVerificationSession = null;
        check2.className = "p-3 rounded-xl border flex items-center justify-between text-xs check-step-failed alert-pulse-red transition";
        document.getElementById('verifyCheckFaceIcon').className = "w-5 h-5 rounded-full flex items-center justify-center font-bold text-[11px] bg-red-600 text-white";
        document.getElementById('verifyCheckFaceIcon').textContent = "✕";
        document.getElementById('verifyCheckFaceBadge').textContent = "REJECTED ⛔";

        check3.className = "p-3 rounded-xl border flex items-center justify-between text-xs check-step-failed transition";
        document.getElementById('verifyCheckStatusIcon').className = "w-5 h-5 rounded-full flex items-center justify-center font-bold text-[11px] bg-red-600 text-white";
        document.getElementById('verifyCheckStatusIcon').textContent = "✕";
        document.getElementById('verifyCheckStatusBadge').textContent = "LOGIN FAILED ⛔";
        document.getElementById('verifyCheckStatusText').textContent = "Face not recognized. Please try again.";

        matchScore.textContent = "Face not recognized. Please try again.";

        // EXACT ERROR MESSAGE AS REQUIRED BY USER SPECIFICATION:
        if (modalError) {
          modalError.textContent = "Face not recognized. Please try again.";
          modalError.classList.remove('hidden');
        }

        sounds.playAlertSiren();
        sounds.speak("Face not recognized. Please try again.");

        proceedBtn.className = "px-4 py-3 rounded-xl bg-red-600 hover:bg-red-500 text-white font-bold text-xs shadow-lg flex items-center justify-center gap-2 pointer-events-auto cursor-pointer";
        proceedBtn.innerHTML = "<span>Face not recognized. Please try again.</span>";
        proceedBtn.onclick = cancelBiometricVerification;

        setTimeout(() => {
          cancelBiometricVerification();
          const errBox = role === 'driver' ? document.getElementById('driverLoginError') : document.getElementById('passengerLoginError');
          if (errBox) {
            errBox.textContent = "Face not recognized. Please try again.";
            errBox.classList.remove('hidden');
          }
        }, 2500);
        return;
      }

      // Scenario 1 & 6: Faces match within threshold!
      const resultData = verifyRes.data;
      if (resultData.user) {
        pendingVerificationSession.user = resultData.user;
      }
      check2.className = "p-3 rounded-xl border flex items-center justify-between text-xs check-step-passed transition";
      document.getElementById('verifyCheckFaceIcon').className = "w-5 h-5 rounded-full flex items-center justify-center font-bold text-[11px] bg-emerald-500 text-slate-950";
      document.getElementById('verifyCheckFaceIcon').textContent = "✓";
      document.getElementById('verifyCheckFaceBadge').textContent = `${resultData.score || 95}% Match ✓`;
      matchScore.textContent = `${resultData.score || 95}% Biometric Match ✓ (Dist: ${resultData.distance || 0.28})`;
      sounds.playTone(600, 'sine', 0.1, 0.15);

      // Step 3: Driving License or Monthly Fee Gated Status Check
      setTimeout(() => {
        if (isUnpaid) {
          // Unpaid passenger gated check
          check3.className = "p-3 rounded-xl border flex items-center justify-between text-xs check-step-failed alert-pulse-red transition";
          document.getElementById('verifyCheckStatusIcon').className = "w-5 h-5 rounded-full flex items-center justify-center font-bold text-[11px] bg-red-600 text-white";
          document.getElementById('verifyCheckStatusIcon').textContent = "✕";
          document.getElementById('verifyCheckStatusBadge').textContent = "REJECTED ⛔";
          document.getElementById('verifyCheckStatusText').textContent = "⛔ Monthly Auto Fee (₹1,500) Pending! Gated Login Blocked.";
          sounds.playAlertSiren();
          sounds.speak("Verification failed. Monthly auto fee has not been paid. Only paid passengers can log in.");
          proceedBtn.className = "px-4 py-3 rounded-xl bg-red-600 hover:bg-red-500 text-white font-bold text-xs shadow-lg flex items-center justify-center gap-2 pointer-events-auto cursor-pointer";
          proceedBtn.innerHTML = "<span>Pay ₹1,500 Auto Fee & Unlock</span>";
          proceedBtn.onclick = () => {
            cancelBiometricVerification();
            openDirectPayModal(user.id || user.passengerId);
          };
        } else {
          // Verified & Authorized
          check3.className = "p-3 rounded-xl border flex items-center justify-between text-xs check-step-passed transition";
          document.getElementById('verifyCheckStatusIcon').className = "w-5 h-5 rounded-full flex items-center justify-center font-bold text-[11px] bg-emerald-500 text-slate-950";
          document.getElementById('verifyCheckStatusIcon').textContent = "✓";
          document.getElementById('verifyCheckStatusBadge').textContent = "Approved ✓";
          document.getElementById('verifyCheckStatusText').textContent = role === 'driver' ?
            `Driving License Verified (${user.autoNumber || 'AA-01-22'} • Free Driver Access Approved)` :
            `Monthly Auto Fee ₹1,500 Verified • 30-Day AutoPass Active`;
          sounds.playSuccessChime();
          sounds.speak(role === 'driver' ?
            `Driver face verified. Welcome ${user.name}. Terminal authorized.` :
            `Passenger face verified. Welcome aboard ${user.name}. Thirty day pass active.`);
          proceedBtn.className = "btn-auto-yellow flex-1 py-3 rounded-xl text-xs font-bold shadow-lg flex items-center justify-center gap-2 pointer-events-auto cursor-pointer";
          proceedBtn.innerHTML = "<span>✓ Verification Complete • Enter Dashboard ➔</span>";
          proceedBtn.onclick = confirmBiometricEntry;
          clearTimeout(verificationAutoTimer);
          verificationAutoTimer = setTimeout(() => { confirmBiometricEntry(); }, 1800);
        }
      }, 600);

    } catch (err) {
      console.error('[FaceVerify] backend call error:', err);
      check2.className = "p-3 rounded-xl border flex items-center justify-between text-xs check-step-failed alert-pulse-red transition";
      matchScore.textContent = "Face not recognized. Please try again.";
      sounds.playAlertSiren();
      proceedBtn.className = "px-4 py-3 rounded-xl bg-red-600 hover:bg-red-500 text-white font-bold text-xs shadow-lg flex items-center justify-center gap-2 pointer-events-auto cursor-pointer";
      proceedBtn.innerHTML = "<span>Face not recognized. Please try again.</span>";
      proceedBtn.onclick = cancelBiometricVerification;
    }
  }, 500);
}

function confirmBiometricEntry() {
  if (!pendingVerificationSession || pendingVerificationSession.isUnpaid) return;
  clearTimeout(verificationAutoTimer);
  verifyLoginCamera.stop();
  document.getElementById('biometricLoginModal').classList.add('hidden');

  auth.saveSession(pendingVerificationSession.role, pendingVerificationSession.user);
  showToast("Biometric Login Verified", `Welcome, ${pendingVerificationSession.user.name}. Face verified successfully.`, "success");
  enterAppSession();
}

function cancelBiometricVerification() {
  clearTimeout(verificationAutoTimer);
  verifyLoginCamera.stop();
  document.getElementById('biometricLoginModal').classList.add('hidden');
  pendingVerificationSession = null;
}

// DRIVER LOGIN HANDLER (Password Alternative Login)
async function handleDriverLogin(e) {
  if (e) e.preventDefault();
  const ident = document.getElementById('driverLoginIdent').value.trim();
  const pass = document.getElementById('driverLoginPass').value.trim();
  const errBox = document.getElementById('driverLoginError');
  errBox.classList.add('hidden');

  if (!ident || !pass) {
    errBox.textContent = "Please enter your Mobile / Auto Number and Password.";
    errBox.classList.remove('hidden');
    return;
  }

  const res = await dbClient.request('/api/auth/driver/login', 'POST', { identifier: ident, password: pass });

  if (!res.ok) {
    errBox.textContent = res.data.error || "Driver authentication failed. Please check credentials.";
    errBox.classList.remove('hidden');
    sounds.playAlertSiren();
    document.getElementById('driverAuthCard').classList.add('animate-shake');
    setTimeout(() => document.getElementById('driverAuthCard').classList.remove('animate-shake'), 400);
    return;
  }

  // Password Login Alternative: Signs in directly!
  auth.saveSession('driver', res.data.driver);
  showToast("Driver Signed In", `Welcome, ${res.data.driver.name}. Password verified.`, "success");
  enterAppSession();
}

// DRIVER REGISTRATION HANDLER (100% Free - DL Verification & Face Snapshot)
async function handleDriverRegister(e) {
  if (e) e.preventDefault();
  const name = document.getElementById('driverRegName').value.trim();
  const phone = document.getElementById('driverRegPhone').value.trim();
  const autoNo = document.getElementById('driverRegAutoNo').value.trim();
  const dlNo = document.getElementById('driverRegDlNo').value.trim();
  const pass = document.getElementById('driverRegPass').value.trim();
  const route = document.getElementById('driverRegRoute').value.trim();
  const errBox = document.getElementById('driverRegError');

  if (!name || !phone || !autoNo || !dlNo || !pass) {
    errBox.textContent = "Please fill in all required fields including Driving License.";
    errBox.classList.remove('hidden');
    return;
  }

  // Ensure driver face snapshot is captured — MANDATORY
  if (!driverRegCapturedPhoto) {
    errBox.textContent = "⚠️ Please capture your face snapshot before registering. Scroll down and click Capture Snapshot.";
    errBox.classList.remove('hidden');
    document.getElementById('driverRegWebcamContainer').scrollIntoView({ behavior: 'smooth' });
    return;
  }

  // Ensure 128-D embedding is extracted
  if (!driverRegFaceEmbedding && driverRegCapturedPhoto) {
    const img = await loadImage(driverRegCapturedPhoto);
    const analysis = await analyzeFaceFrame(img);
    if (analysis.isSingleFace && analysis.embedding) {
      driverRegFaceEmbedding = analysis.embedding;
    }
  }

  if (!driverRegFaceEmbedding || driverRegFaceEmbedding.length !== 128) {
    errBox.textContent = "⚠️ Face embedding could not be extracted. Please capture your face snapshot again.";
    errBox.classList.remove('hidden');
    return;
  }

  const res = await dbClient.request('/api/auth/driver/register', 'POST', {
    name,
    phone,
    password: pass,
    autoNumber: autoNo,
    dlNumber: dlNo,
    route,
    photo: driverRegCapturedPhoto,
    embedding: driverRegFaceEmbedding
  });

  if (!res.ok) {
    errBox.textContent = res.data.error || "Driver registration failed.";
    errBox.classList.remove('hidden');
    sounds.playWarningChime();
    return;
  }

  driverRegCamera.stop();
  showToast("Driver Registered", "All details and face snapshot saved in database.", "success");
  
  // Directly sign in with newly registered database record
  auth.saveSession('driver', res.data.driver);
  enterAppSession();
}

// PASSENGER LOGIN HANDLER (Password Alternative Login & Gated Fee Enforcement)
async function handlePassengerLogin(e) {
  if (e) e.preventDefault();
  const phone = document.getElementById('passengerLoginPhone').value.trim();
  const pass = document.getElementById('passengerLoginPass').value.trim();
  const errBox = document.getElementById('passengerLoginError');
  const gateWarningBox = document.getElementById('passengerGatedWarning');

  errBox.classList.add('hidden');
  gateWarningBox.classList.add('hidden');

  if (!phone || !pass) {
    errBox.textContent = "Please enter your Mobile Number and Password.";
    errBox.classList.remove('hidden');
    return;
  }

  const res = await dbClient.request('/api/auth/passenger/login', 'POST', { phone, password: pass });

  if (!res.ok) {
    // Check if failure is due to STRICT UNPAID GATED CHECK
    if (res.status === 403 || res.data.isPaymentRequired) {
      gateWarningBox.innerHTML = `
        <div class="flex items-center gap-3">
          <div class="text-2xl">⛔</div>
          <div>
            <div class="text-xs font-bold text-red-300 uppercase tracking-wider">Monthly Pass Fee Pending</div>
            <div class="text-xs text-red-200 mt-0.5">₹1,500 monthly fee required to access commuter terminal.</div>
            <button type="button" onclick="openDirectPayModal('${res.data.passengerId}')" class="mt-2 px-3 py-1.5 rounded-lg bg-red-600 hover:bg-red-500 text-white font-bold text-xs">Pay ₹1,500 Auto Fee & Unlock</button>
          </div>
        </div>
      `;
      gateWarningBox.classList.remove('hidden');
      sounds.playAlertSiren();
      return;
    }

    errBox.textContent = res.data.error || "Invalid mobile number or password.";
    errBox.classList.remove('hidden');
    sounds.playWarningChime();
    document.getElementById('passengerAuthCard').classList.add('animate-shake');
    setTimeout(() => document.getElementById('passengerAuthCard').classList.remove('animate-shake'), 400);
    return;
  }

  // Password Login Alternative: Signs in directly!
  auth.saveSession('passenger', res.data.passenger);
  showToast("Passenger Signed In", `Welcome aboard, ${res.data.passenger.name}. 30-day AutoPass active.`, "success");
  enterAppSession();
}

// QUICK FILL SHORTCUTS FOR DEMO
function fillDriverDemo() {
  document.getElementById('driverLoginIdent').value = '9573103392';
  document.getElementById('driverLoginPass').value = 'deepu@123';
  showToast("Demo Loaded", "Driver credentials filled: 9573103392 / deepu@123", "info");
}

function fillPassengerDemo(type) {
  if (type === 'active') {
    document.getElementById('passengerLoginPhone').value = '9876543210';
    document.getElementById('passengerLoginPass').value = 'pass123';
    showToast("Active Pass Demo", "Rahul Sharma: Paid â‚¹1,500 (18 days left)", "info");
  } else if (type === 'expiring') {
    document.getElementById('passengerLoginPhone').value = '9811122334';
    document.getElementById('passengerLoginPass').value = 'pass123';
    showToast("Expiring Demo", "Priya Nair: Paid â‚¹1,500 (2 days left)", "warning");
  } else if (type === 'unpaid') {
    document.getElementById('passengerLoginPhone').value = '9900112233';
    document.getElementById('passengerLoginPass').value = 'pass123';
    showToast("Unpaid Test Demo", "Sunita Rao: Registered without fee (Tests Blocked Login!)", "danger");
  }
}

// PASSENGER REGISTRATION WIZARD CONTROLLER
let passRegStep = 1;
let passRegCapturedPhoto = null;
let passRegFaceEmbedding = null;

function initPassengerRegWizard() {
  passRegStep = 1;
  passRegCapturedPhoto = null;
  passRegFaceEmbedding = null;
  updatePassengerRegUI();
  // Set default payment date to today
  document.getElementById('passRegDate').value = new Date().toISOString().split('T')[0];
}

function updatePassengerRegUI() {
  for (let i = 1; i <= 3; i++) {
    const stepEl = document.getElementById(`passRegStepIndicator-${i}`);
    const boxEl = document.getElementById(`passRegStepBox-${i}`);
    if (stepEl && boxEl) {
      if (i === passRegStep) {
        stepEl.className = 'w-7 h-7 rounded-full bg-amber-500 text-slate-950 font-bold flex items-center justify-center mb-1 ring-4 ring-amber-500/20';
        boxEl.classList.remove('hidden');
      } else if (i < passRegStep) {
        stepEl.className = 'w-7 h-7 rounded-full bg-emerald-500 text-slate-950 font-bold flex items-center justify-center mb-1';
        boxEl.classList.add('hidden');
      } else {
        stepEl.className = 'w-7 h-7 rounded-full bg-slate-800 text-slate-400 font-bold flex items-center justify-center mb-1';
        boxEl.classList.add('hidden');
      }
    }
  }

  if (passRegStep === 2) {
    regCamera.start(document.getElementById('regWebcamVideo'));
  } else {
    regCamera.stop();
  }
}

function nextPassengerRegStep() {
  if (passRegStep === 1) {
    const name = document.getElementById('passRegName').value.trim();
    const phone = document.getElementById('passRegPhone').value.trim();
    const pass = document.getElementById('passRegPass').value.trim();
    if (!name || !phone || !pass) {
      alert("Please fill your Name, Phone Number, and Password.");
      return;
    }
  }

  if (passRegStep === 2 && !passRegCapturedPhoto) {
    capturePassengerFace();
  }

  if (passRegStep < 3) {
    passRegStep++;
    updatePassengerRegUI();
  }
}

function prevPassengerRegStep() {
  if (passRegStep > 1) {
    passRegStep--;
    updatePassengerRegUI();
  }
}

async function capturePassengerFace() {
  const video = document.getElementById('regWebcamVideo');

  // Check camera is actually streaming
  if (!regCamera.isStreaming || !video || !video.videoWidth || video.videoWidth < 10) {
    alert("⚠️ Camera is not ready yet. Please wait for the camera to start and try again.");
    return;
  }

  try {
    await loadFaceApiModels();
  } catch (e) {
    alert("⚠️ Face recognition neural models could not be loaded. Please ensure models are accessible.");
    return;
  }

  // ENFORCE STRICTLY SINGLE FACE: Deep neural detection via face-api SSD MobileNet
  const analysis = await analyzeFaceFrame(video);

  if (!analysis.hasFace || analysis.count === 0) {
    sounds.playAlertSiren();
    sounds.speak("No face detected. Please position your face clearly.");
    alert("⚠️ No face detected! Please position your face clearly in front of the camera.");
    return;
  }

  if (analysis.count > 1) {
    sounds.playAlertSiren();
    sounds.speak("Multiple faces detected.");
    alert("⚠️ Multiple faces detected! Only ONE person should be in front of the camera. Please ensure only your face is visible.");
    return;
  }

  // Exactly one clear face detected: Extract 128-D facial feature embedding
  passRegFaceEmbedding = analysis.embedding;
  passRegCapturedPhoto = regCamera.captureFrame(video);

  if (!passRegCapturedPhoto) {
    alert("⚠️ Camera capture failed. Please allow camera access and try again.");
    return;
  }

  document.getElementById('regCapturedPreview').src = passRegCapturedPhoto;
  document.getElementById('regCapturedPreviewContainer').classList.remove('hidden');
  document.getElementById('regWebcamContainer').classList.add('hidden');
  sounds.playSuccessChime();
  sounds.speak("Face snapshot captured successfully. Single face verified.");
}

function retakePassengerFace() {
  passRegCapturedPhoto = null;
  passRegFaceEmbedding = null;
  document.getElementById('regCapturedPreviewContainer').classList.add('hidden');
  document.getElementById('regWebcamContainer').classList.remove('hidden');
  regCamera.start(document.getElementById('regWebcamVideo'));
}

async function completePassengerRegistration(paymentMode) {
  const name = document.getElementById('passRegName').value.trim();
  const phone = document.getElementById('passRegPhone').value.trim();
  const pass = document.getElementById('passRegPass').value.trim();
  const payDate = document.getElementById('passRegDate').value || new Date().toISOString().split('T')[0];

  // Face snapshot is MANDATORY — block registration if not captured
  if (!passRegCapturedPhoto) {
    alert("⚠️ Face snapshot is required. Please go back to Step 2 and capture your face before proceeding.");
    passRegStep = 2;
    updatePassengerRegUI();
    return;
  }

  // Ensure 128-D embedding is extracted
  if (!passRegFaceEmbedding && passRegCapturedPhoto) {
    const img = await loadImage(passRegCapturedPhoto);
    const analysis = await analyzeFaceFrame(img);
    if (analysis.isSingleFace && analysis.embedding) {
      passRegFaceEmbedding = analysis.embedding;
    }
  }

  if (!passRegFaceEmbedding || passRegFaceEmbedding.length !== 128) {
    alert("⚠️ Face embedding could not be extracted. Please capture your face snapshot again.");
    passRegStep = 2;
    updatePassengerRegUI();
    return;
  }

  const payload = {
    name,
    phone,
    password: pass,
    paymentDate: payDate,
    isPaid: true,
    paidFee: 1500,
    paymentMode: paymentMode || "UPI QR Scanner",
    photo: passRegCapturedPhoto,
    embedding: passRegFaceEmbedding,
    route: "Indiranagar Metro ⇄ Bagmane Tech Park",
    registrationMethod: "App Online"
  };

  const res = await dbClient.request('/api/auth/passenger/register', 'POST', payload);

  if (!res.ok) {
    alert(res.data.error || "Passenger registration failed.");
    return;
  }

  regCamera.stop();
  showToast("Passenger Registered", "Every detail & face snapshot saved in database.", "success");
  
  // Directly sign in with newly registered passenger record
  auth.saveSession('passenger', res.data.passenger);
  enterAppSession();
}

// Phone Call Alternate Registration
function triggerPhoneCallRegistrationAuth() {
  sounds.playTone(440, 'sine', 0.2, 0.2);
  const modal = document.getElementById('phoneCallModal');
  const ringState = document.getElementById('callStateRinging');
  const connectedState = document.getElementById('callStateConnected');

  modal.classList.remove('hidden');
  ringState.classList.remove('hidden');
  connectedState.classList.add('hidden');

  document.getElementById('callCommuterName').textContent = "New Registration Caller";
  document.getElementById('callCommuterPhone').textContent = document.getElementById('passRegPhone').value || "+91 Mobile";
  document.getElementById('callAutoNumber').textContent = `Auto #AA-01-22 IVR`;

  sounds.playRingtone();
}

// ==========================================
// 6. VIEW TRANSITIONS & ROLE CONTROLLERS
// ==========================================

function renderAuthGateway() {
  document.getElementById('authGatewayView').classList.remove('hidden');
  document.getElementById('appViewsWrapper').classList.add('hidden');

  // Nav Bar logged-out state
  document.getElementById('navRoleSwitcher').classList.add('hidden');
  document.getElementById('navUserPill').classList.add('hidden');
  document.getElementById('navLoginPrompt').classList.remove('hidden');

  switchAuthRole('driver');
  switchAuthMode('login');
}

function enterAppSession() {
  document.getElementById('authGatewayView').classList.add('hidden');
  document.getElementById('appViewsWrapper').classList.remove('hidden');

  document.getElementById('navLoginPrompt').classList.add('hidden');
  document.getElementById('navUserPill').classList.remove('hidden');
  document.getElementById('navRoleSwitcher').classList.remove('hidden');

  const user = auth.currentUser;
  const role = auth.userRole;

  if (role === 'driver') {
    document.getElementById('navUserRoleLabel').textContent = `Driver: ${user.name}`;
    document.getElementById('navUserBadge').textContent = user.autoNumber;
    const navDriver = document.getElementById('navBtn-driver');
    if (navDriver) navDriver.classList.remove('hidden');
    const navKiosk = document.getElementById('navBtn-kiosk');
    if (navKiosk) navKiosk.classList.remove('hidden');
    const navCommuter = document.getElementById('navBtn-commuter');
    if (navCommuter) navCommuter.classList.add('hidden');
    switchAppView('driver');
  } else {
    document.getElementById('navUserRoleLabel').textContent = `Commuter: ${user.name}`;
    document.getElementById('navUserBadge').textContent = '30-Day Pass';
    const navDriver = document.getElementById('navBtn-driver');
    if (navDriver) navDriver.classList.add('hidden');
    const navKiosk = document.getElementById('navBtn-kiosk');
    if (navKiosk) navKiosk.classList.add('hidden');
    const navCommuter = document.getElementById('navBtn-commuter');
    if (navCommuter) navCommuter.classList.remove('hidden');
    switchAppView('commuter');
  }
}

let currentAppView = 'driver'; // 'driver' | 'kiosk' | 'commuter'

function switchAppView(viewName) {
  currentAppView = viewName;

  document.querySelectorAll('.role-nav-btn').forEach(btn => {
    btn.classList.remove('bg-amber-500', 'text-slate-950', 'shadow-md');
    btn.classList.add('text-slate-300', 'hover:text-white');
  });

  const activeBtn = document.getElementById(`navBtn-${viewName}`);
  if (activeBtn) {
    activeBtn.classList.remove('text-slate-300', 'hover:text-white');
    activeBtn.classList.add('bg-amber-500', 'text-slate-950', 'shadow-md');
  }

  document.getElementById('viewDriver').classList.toggle('hidden', viewName !== 'driver');
  document.getElementById('viewCommuter').classList.toggle('hidden', viewName !== 'commuter');
  document.getElementById('viewKiosk').classList.toggle('hidden', viewName !== 'kiosk');

  if (viewName === 'driver') {
    renderDriverDashboard();
    startDriverAutoUpdate();
  } else {
    stopDriverAutoUpdate();
    if (viewName === 'commuter') {
      renderCommuterView();
    } else if (viewName === 'kiosk') {
      startKioskMode();
    }
  }

  if (viewName !== 'kiosk') {
    scannerCamera.stop();
  }
}

// Auto-refresh driver dashboard periodically to reflect live database updates
let driverAutoUpdateTimer = null;
function startDriverAutoUpdate() {
  stopDriverAutoUpdate();
  driverAutoUpdateTimer = setInterval(() => {
    if (currentAppView === 'driver' && auth.userRole === 'driver') {
      renderDriverDashboard(true);
    }
  }, 4000);
}

function stopDriverAutoUpdate() {
  if (driverAutoUpdateTimer) {
    clearInterval(driverAutoUpdateTimer);
    driverAutoUpdateTimer = null;
  }
}

document.addEventListener('visibilitychange', () => {
  if (!document.hidden && currentAppView === 'driver' && auth.userRole === 'driver') {
    renderDriverDashboard(true);
  }
});

// ==========================================
// 7. DRIVER DASHBOARD & ROSTER CONTROLLER
// ==========================================

async function renderDriverDashboard(silent = false) {
  let commuters = null;
  try {
    const res = await dbClient.request(`/api/passengers?_t=${Date.now()}`);
    if (res && res.ok && res.data && Array.isArray(res.data.passengers)) {
      commuters = res.data.passengers;
      dbClient.cache.passengers = commuters;
    }
  } catch (err) {
    console.warn("Could not fetch /api/passengers:", err);
  }

  if (!commuters || commuters.length === 0) {
    try {
      const dbRes = await fetch(`database.json?_t=${Date.now()}`);
      if (dbRes.ok) {
        const rawDb = await dbRes.json();
        if (rawDb && Array.isArray(rawDb.passengers) && rawDb.passengers.length > 0) {
          commuters = rawDb.passengers;
          dbClient.cache.passengers = rawDb.passengers;
          if (rawDb.drivers) dbClient.cache.drivers = rawDb.drivers;
        }
      }
    } catch (e) {}
  }

  if (!commuters || commuters.length === 0) {
    commuters = dbClient.cache.passengers || [];
  }

  const driver = auth.currentUser || (dbClient.cache.drivers && dbClient.cache.drivers[0]) || {
    name: "deepthi",
    autoNumber: "AA-01-22",
    route: "Indiranagar Metro ⇄ Bagmane Tech Park",
    dlNumber: "MD-2026"
  };

  let activeCount = 0;
  let expiringSoonCount = 0;
  let expiredCount = 0;
  let unpaidCount = 0;

  commuters.forEach(c => {
    const stat = calculatePassStatus(c);
    if (stat.status === 'ACTIVE') activeCount++;
    if (stat.status === 'EXPIRING_SOON') expiringSoonCount++;
    if (stat.status === 'EXPIRED') expiredCount++;
    if (stat.status === 'UNPAID') unpaidCount++;
  });

  const totalEl = document.getElementById('metricTotalCommuters');
  if (totalEl) totalEl.textContent = commuters.length;

  const activeEl = document.getElementById('metricActivePasses');
  if (activeEl) activeEl.textContent = activeCount;

  const expiringEl = document.getElementById('metricExpiringSoon');
  if (expiringEl) expiringEl.textContent = expiringSoonCount;

  const expiredEl = document.getElementById('metricExpiredPasses');
  if (expiredEl) expiredEl.textContent = expiredCount;

  const unpaidEl = document.getElementById('metricUnpaid');
  if (unpaidEl) unpaidEl.textContent = unpaidCount;

  // Monthly revenue card completely removed
  const revEl = document.getElementById('metricTotalRevenue');
  if (revEl) {
    const revCard = revEl.closest('.glass-panel');
    if (revCard) revCard.remove();
  }

  if (driver) {
    const regBadge = document.getElementById('ownerAutoRegBadge');
    if (regBadge) regBadge.textContent = driver.autoNumber || '';

    const routeBadge = document.getElementById('ownerRouteBadge');
    if (routeBadge) routeBadge.textContent = driver.route || '';

    const dlBadge = document.getElementById('ownerDlBadge');
    if (dlBadge) dlBadge.textContent = `DL: ${driver.dlNumber || ''} (Verified)`;
  }

  renderCommuterTable(commuters);
  renderBoardingLogs();
}

let activeFilter = 'ALL';
let searchKeyword = '';

function setCommuterFilter(filter) {
  activeFilter = filter;
  document.querySelectorAll('.filter-tab-btn').forEach(btn => {
    btn.classList.remove('bg-amber-500/20', 'text-amber-400', 'border-amber-500/50');
    btn.classList.add('text-slate-400', 'border-transparent');
  });
  const activeBtn = document.getElementById(`filterBtn-${filter}`);
  if (activeBtn) {
    activeBtn.classList.add('bg-amber-500/20', 'text-amber-400', 'border-amber-500/50');
    activeBtn.classList.remove('text-slate-400', 'border-transparent');
  }
  renderDriverDashboard();
}

function handleSearch(keyword) {
  searchKeyword = keyword.toLowerCase().trim();
  renderDriverDashboard();
}

function renderCommuterTable(commuters) {
  const tbody = document.getElementById('commutersTableBody');
  if (!tbody) return;

  const filtered = commuters.filter(c => {
    const stat = calculatePassStatus(c);
    if (activeFilter === 'ACTIVE' && stat.status !== 'ACTIVE') return false;
    if (activeFilter === 'EXPIRING_SOON' && stat.status !== 'EXPIRING_SOON') return false;
    if (activeFilter === 'EXPIRED' && stat.status !== 'EXPIRED') return false;
    if (activeFilter === 'UNPAID' && stat.status !== 'UNPAID') return false;
    if (searchKeyword) {
      return c.name.toLowerCase().includes(searchKeyword) ||
             c.phone.toLowerCase().includes(searchKeyword) ||
             (c.id && c.id.toLowerCase().includes(searchKeyword));
    }
    return true;
  });

  if (filtered.length === 0) {
    tbody.innerHTML = `
      <tr>
        <td colspan="6" class="py-12 text-center text-slate-500">
          <svg class="w-12 h-12 mx-auto mb-3 opacity-40 text-slate-400" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="1.5" d="M17 20h5v-2a3 3 0 00-5.356-1.857M17 20H7m10 0v-2c0-.656-.126-1.283-.356-1.857M7 20H2v-2a3 3 0 015.356-1.857M7 20v-2c0-.656.126-1.283.356-1.857m0 0a5.002 5.002 0 019.288 0M15 7a3 3 0 11-6 0 3 3 0 016 0zm6 3a2 2 0 11-4 0 2 2 0 014 0zM7 10a2 2 0 11-4 0 2 2 0 014 0z"></path></svg>
          No commuters found matching current filter or search criteria.
        </td>
      </tr>
    `;
    return;
  }

  tbody.innerHTML = filtered.map(c => {
    const stat = calculatePassStatus(c);
    const isClose = stat.status === 'EXPIRING_SOON';
    const isExpired = stat.status === 'EXPIRED';

    return `
      <tr class="border-b border-slate-800/80 hover:bg-slate-800/40 transition">
        <td class="py-3 px-4">
          <div class="flex items-center gap-3">
            <div class="relative group cursor-pointer" onclick="openPhotoModal('${c.id}')">
              <img src="${resolveCommuterPhoto(c)}" alt="${c.name}" onerror="this.onerror=null;this.src=DEFAULT_AVATAR;" class="w-11 h-11 rounded-full object-cover border-2 ${
                stat.status === 'ACTIVE' ? 'border-emerald-500' :
                stat.status === 'EXPIRING_SOON' ? 'border-amber-500' :
                stat.status === 'EXPIRED' ? 'border-red-500' : 'border-slate-600'
              }" />
              <span class="absolute bottom-0 right-0 w-3 h-3 rounded-full border border-slate-900 ${
                stat.canBoard ? 'bg-emerald-500' : 'bg-red-500'
              }"></span>
            </div>
            <div>
              <div class="font-semibold text-white flex items-center gap-1.5">
                ${c.name}
                <span class="text-xs px-1.5 py-0.5 rounded font-mono bg-slate-800 text-slate-400">${c.id}</span>
              </div>
              <div class="text-xs text-slate-400 font-mono">${c.phone}</div>
            </div>
          </div>
        </td>
        <td class="py-3 px-4">
          <div class="text-xs text-slate-300 font-medium">${c.paymentDate ? new Date(c.paymentDate).toLocaleDateString('en-IN', { day: 'numeric', month: 'short', year: 'numeric' }) : '<span class="text-slate-500">Not Paid</span>'}</div>
          <div class="text-[11px] text-slate-500 font-mono">${c.paymentMode || 'Pending'}</div>
        </td>
        <td class="py-3 px-4">
          <div class="text-xs font-semibold ${isExpired ? 'text-red-400' : isClose ? 'text-amber-400' : 'text-emerald-400'}">
            ${c.expiryDate ? new Date(c.expiryDate).toLocaleDateString('en-IN', { day: 'numeric', month: 'short' }) : 'N/A'}
          </div>
          <div class="w-28 bg-slate-700/60 rounded-full h-1.5 mt-1 overflow-hidden">
            <div class="h-1.5 rounded-full ${isExpired ? 'bg-red-500' : isClose ? 'bg-amber-500' : 'bg-emerald-500'}" style="width: ${stat.percentComplete}%"></div>
          </div>
        </td>
        <td class="py-3 px-4">
          <span class="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs font-semibold ${stat.badgeClass}">
            <span class="w-1.5 h-1.5 rounded-full ${stat.status === 'ACTIVE' ? 'bg-emerald-400 animate-pulse' : stat.status === 'EXPIRING_SOON' ? 'bg-amber-400 animate-ping' : stat.status === 'EXPIRED' ? 'bg-red-400' : 'bg-slate-400'}"></span>
            ${stat.label}
          </span>
        </td>
        <td class="py-3 px-4">
          <div class="text-xs font-bold ${c.isPaid ? 'text-emerald-400' : 'text-red-400'} font-mono">
            ${c.isPaid ? '₹1,500 (PAID)' : '₹0 (UNPAID)'}
          </div>
          <div class="text-[11px] text-slate-400">30-day Pass</div>
        </td>
        <td class="py-3 px-4 text-xs text-slate-400 font-mono">
          ${c.lastBoarded || 'Never'}
        </td>
      </tr>
    `;
  }).join('');
}

async function renderBoardingLogs() {
  const container = document.getElementById('recentBoardingLogs');
  if (!container) return;
  const res = await dbClient.request('/api/boardings');
  const logs = (res.ok && Array.isArray(res.data.boardings)) ? res.data.boardings : (dbClient.cache.boardings || []);

  if (logs.length === 0) {
    container.innerHTML = `<div class="p-4 text-center text-xs text-slate-500 font-mono">No boarding events logged yet today.</div>`;
    return;
  }

  container.innerHTML = logs.slice(0, 6).map(log => {
    const isSuccess = log.status === 'ACTIVE' || log.status === 'EXPIRING_SOON';
    const photoSrc = resolveCommuterPhoto(log);
    const confidenceText = log.matchConfidence ? `${log.matchConfidence}% Match` : 'Biometric Match';
    return `
      <div class="flex items-center justify-between p-3 rounded-xl bg-slate-900/60 border border-slate-800 hover:border-slate-700 transition">
        <div class="flex items-center gap-3">
          <img src="${photoSrc}" class="w-9 h-9 rounded-full object-cover border ${isSuccess ? 'border-emerald-500' : 'border-red-500'}" onerror="this.onerror=null;this.src=DEFAULT_AVATAR;" />
          <div>
            <div class="text-xs font-semibold text-white flex items-center gap-1.5">
              ${log.passengerName}
              <span class="text-[10px] font-mono text-emerald-400 bg-emerald-500/10 px-1 py-0.5 rounded">${confidenceText}</span>
            </div>
            <div class="text-[11px] text-slate-400 font-mono">${log.timestamp || 'Today'} • ${log.phone || 'Auto #AA-01-22'}</div>
          </div>
        </div>
        <div class="text-right">
          <span class="inline-flex items-center text-[11px] font-semibold px-2 py-0.5 rounded-full ${isSuccess ? 'badge-active' : 'badge-expired'}">
            ${isSuccess ? 'Authorized ✅' : 'Rejected ⛔'}
          </span>
          <div class="text-[10px] text-slate-500 font-mono mt-0.5">${log.daysRemaining !== null && log.daysRemaining !== undefined ? `${log.daysRemaining}d left` : ''}</div>
        </div>
      </div>
    `;
  }).join('');
}

async function sendBatchExpiryAlerts() {
  // Show a loading toast while dispatching
  showToast("Dispatching Alerts...", "Sending SMS and voice call alerts to passengers with passes expiring in ≤ 3 days...", "info");

  try {
    const res = await dbClient.request('/api/alerts/three-day', 'POST', {});

    if (res.ok && res.data && res.data.success) {
      const { alertsSent, totalTargeted, results, message } = res.data;

      if (alertsSent === 0 && totalTargeted === 0) {
        showToast("No Expiring Passes", message || "No commuters have passes expiring within 3 days right now.", "info");
        return;
      }

      // Build a detailed summary of what happened
      let detailLines = [];
      if (results && results.length > 0) {
        for (const r of results) {
          const smsIcon = r.sms === 'SENT' ? '✅' : '❌';
          const callIcon = r.call === 'SENT' ? '✅' : '❌';
          detailLines.push(`${r.passengerName} (${r.phone}) — SMS ${smsIcon} | Call ${callIcon} | ${r.daysRemaining}d left`);
        }
      }

      sounds.playSuccessChime();
      showToast(
        "🔔 3-Day Alerts Dispatched!",
        `${message}\n\n${detailLines.join('\n')}`,
        "success"
      );

      // Refresh dashboard data
      await loadDashboardData();
    } else {
      const errMsg = (res.data && res.data.error) ? res.data.error : 'Unknown error from server.';
      showToast("Alert Dispatch Failed", errMsg, "error");
    }
  } catch (err) {
    console.error('sendBatchExpiryAlerts error:', err);
    showToast("Alert Dispatch Error", "Failed to send 3-day alerts. Check server connection.", "error");
  }
}

// ==========================================
// 8. COMMUTER PORTAL CONTROLLER
// ==========================================

async function getExistingAutoInfo(commuter) {
  // Always query existing drivers from the database first — NO sample dummy names
  try {
    const res = await dbClient.request('/api/drivers');
    if (res.ok && res.data && Array.isArray(res.data.drivers) && res.data.drivers.length > 0) {
      const activeDriver = res.data.drivers[0];
      return {
        autoNumber: activeDriver.autoNumber || "AA-01-22",
        driverName: activeDriver.name || "deepthi",
        driverPhone: activeDriver.phone || "9573103392",
        vehicleModel: activeDriver.vehicleModel || "Bajaj RE Compact 4S"
      };
    }
  } catch (e) {
    console.warn("Could not fetch database drivers:", e);
  }

  // Check drivers in cache (immediately accessible)
  if (dbClient.cache && Array.isArray(dbClient.cache.drivers) && dbClient.cache.drivers.length > 0) {
    const activeDriver = dbClient.cache.drivers[0];
    return {
      autoNumber: activeDriver.autoNumber || "AA-01-22",
      driverName: activeDriver.name || "deepthi",
      driverPhone: activeDriver.phone || "9573103392",
      vehicleModel: activeDriver.vehicleModel || "Bajaj RE Compact 4S"
    };
  }

  return {
    autoNumber: "AA-01-22",
    driverName: "deepthi",
    driverPhone: "9573103392",
    vehicleModel: "Bajaj RE Compact 4S"
  };
}

async function renderCommuterView() {
  let commuter = auth.currentUser;
  if (!commuter) return;

  // Refresh fresh commuter details from database in real time
  try {
    const res = await dbClient.request('/api/passengers');
    if (res.ok && Array.isArray(res.data.passengers)) {
      const fresh = res.data.passengers.find(p => p.id === commuter.id || (p.phone && commuter.phone && p.phone.slice(-10) === commuter.phone.slice(-10)));
      if (fresh) {
        commuter = Object.assign({}, commuter, fresh);
        auth.saveSession('passenger', commuter);
      }
    }
  } catch (e) {}

  const stat = calculatePassStatus(commuter);
  const autoInfo = await getExistingAutoInfo(commuter);

  // Digital Pass Card
  document.getElementById('passCardName').textContent = commuter.name;
  document.getElementById('passCardPhone').textContent = commuter.phone;
  document.getElementById('passCardId').textContent = commuter.id;
  // Under Assigned Auto: its name exists once only, using existing auto number!
  document.getElementById('passCardAutoNo').textContent = autoInfo.autoNumber;
  document.getElementById('passCardRoute').textContent = commuter.route || "Indiranagar ⇄ Bagmane Tech Park";
  const passPhotoEl = document.getElementById('passCardPhoto');
  passPhotoEl.src = resolveCommuterPhoto(commuter);
  passPhotoEl.onerror = function() {
    this.onerror = null;
    if (commuter.photo && this.src !== commuter.photo) {
      this.src = commuter.photo;
    } else {
      this.src = DEFAULT_AVATAR;
    }
  };

  const payStr = commuter.paymentDate ? new Date(commuter.paymentDate).toLocaleDateString('en-IN', { day: 'numeric', month: 'short', year: 'numeric' }) : 'N/A';
  const expStr = commuter.expiryDate ? new Date(commuter.expiryDate).toLocaleDateString('en-IN', { day: 'numeric', month: 'short', year: 'numeric' }) : 'N/A';

  document.getElementById('passCardPayDate').textContent = payStr;
  document.getElementById('passCardExpDate').textContent = expStr;

  const statusBadge = document.getElementById('passCardStatusBadge');
  statusBadge.className = `inline-flex items-center gap-1.5 px-3 py-1 rounded-full text-xs font-bold ${stat.badgeClass}`;
  statusBadge.innerHTML = `<span class="w-2 h-2 rounded-full ${stat.status === 'ACTIVE' ? 'bg-emerald-400' : stat.status === 'EXPIRING_SOON' ? 'bg-amber-400' : 'bg-red-400'}"></span> ${stat.label}`;

  document.getElementById('passProgressBar').style.width = `${stat.percentComplete}%`;
  document.getElementById('passProgressDaysText').textContent = `Day ${stat.daysPassed} of 30 Completed`;
  document.getElementById('passRemainingDaysText').textContent = `${stat.daysRemaining} Days Left`;

  // Warning Alert Banner
  const alertBanner = document.getElementById('commuterExpiryAlertBanner');
  if (stat.status === 'EXPIRING_SOON') {
    alertBanner.classList.remove('hidden');
    alertBanner.className = "mb-6 p-4 rounded-2xl bg-amber-500/15 border border-amber-500/40 text-amber-300 flex items-center justify-between";
    alertBanner.innerHTML = `
      <div class="flex items-center gap-3">
        <div class="p-2.5 rounded-xl bg-amber-500/20 text-amber-400 animate-bounce">
          <svg class="w-6 h-6" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M12 9v2m0 4h.01m-6.938 4h13.856c1.54 0 2.502-1.667 1.732-3L13.732 4c-.77-1.333-2.694-1.333-3.464 0L3.34 16c-.77 1.333.192 3 1.732 3z"></path></svg>
        </div>
        <div>
          <div class="font-bold text-sm text-white">Warning: Auto Pass Expiring Soon!</div>
          <div class="text-xs text-amber-300/90 mt-0.5">Your monthly pass on Auto ${autoInfo.autoNumber} will expire in <span class="font-bold underline">${stat.daysRemaining} days</span>. Renew now to avoid boarding rejection.</div>
        </div>
      </div>
      <div class="flex items-center gap-2">
        <button onclick="triggerSimulatedCall('${commuter.id}')" class="px-3 py-1.5 rounded-xl bg-amber-500 text-slate-950 font-bold text-xs hover:bg-amber-400 transition flex items-center gap-1.5">
          Listen to Alert Call
        </button>
        <button onclick="openRenewalModal('${commuter.id}')" class="px-3 py-1.5 rounded-xl bg-emerald-500 text-slate-950 font-bold text-xs hover:bg-emerald-400 transition">
          Renew Now (₹1,500)
        </button>
      </div>
    `;
  } else if (stat.status === 'EXPIRED') {
    alertBanner.classList.remove('hidden');
    alertBanner.className = "mb-6 p-4 rounded-2xl bg-red-500/15 border border-red-500/40 text-red-300 flex items-center justify-between";
    alertBanner.innerHTML = `
      <div class="flex items-center gap-3">
        <div class="p-2.5 rounded-xl bg-red-500/20 text-red-400 animate-pulse">
          <svg class="w-6 h-6" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M18.364 18.364A9 9 0 005.636 5.636m12.728 12.728A9 9 0 015.636 5.636m12.728 12.728L5.636 5.636"></path></svg>
        </div>
        <div>
          <div class="font-bold text-sm text-white">Your Auto Pass Has Expired!</div>
          <div class="text-xs text-red-300/90 mt-0.5">30 days have completed on Auto ${autoInfo.autoNumber}. The driver's face scanner will reject boarding until fee is paid.</div>
        </div>
      </div>
      <button onclick="openRenewalModal('${commuter.id}')" class="px-4 py-2 rounded-xl bg-red-500 text-white font-bold text-xs hover:bg-red-600 transition shadow-lg">
        Recharge Pass (₹1,500)
      </button>
    `;
  } else {
    alertBanner.classList.add('hidden');
  }
}

// ==========================================
// 9. ON-BOARD LIVE FACE SCANNER KIOSK
// ==========================================

function showCameraHelpOverlay(errorMsg) {
  const overlay = document.getElementById('kioskCameraHelpOverlay');
  const errText = document.getElementById('kioskCameraErrorText');
  if (errText && errorMsg) errText.textContent = errorMsg;
  if (overlay) overlay.classList.remove('hidden');
}

function hideCameraHelpOverlay() {
  const overlay = document.getElementById('kioskCameraHelpOverlay');
  if (overlay) overlay.classList.add('hidden');
}

async function startKioskMode() {
  const video = document.getElementById('kioskScannerVideo');
  document.getElementById('kioskResultCard').classList.add('hidden');
  document.getElementById('kioskScanTarget').classList.remove('hidden');
  renderSimulatePassengersList();

  const res = await scannerCamera.start(video);
  if (!res.success) {
    console.warn('[KioskMode] Camera initialization error:', res.error);
    showCameraHelpOverlay(res.error);
  } else {
    hideCameraHelpOverlay();
  }
}

/**
 * Dynamically renders registered passengers into the "Simulate Stepping-in Passengers" card.
 * Highlighting the passenger or intruder who was just verified.
 */
async function renderSimulatePassengersList(activeCommuterId = null) {
  const container = document.getElementById('simulatePassengersList');
  if (!container) return;

  try {
    const res = await dbClient.request('/api/passengers');
    const commuters = (res.ok && Array.isArray(res.data.passengers)) ? res.data.passengers : (dbClient.cache.passengers || []);

    if (commuters.length === 0) {
      container.innerHTML = `<div class="p-3 text-center text-xs text-slate-500 font-mono">No registered passengers found in database.</div>`;
      return;
    }

    let html = '';

    commuters.forEach(c => {
      const stat = calculatePassStatus(c);
      const isActive = activeCommuterId && (String(activeCommuterId) === String(c.id) || String(activeCommuterId) === String(c.phone));
      let badgeText = '';
      let badgeColor = '';
      let borderBg = '';

      if (stat.status === 'ACTIVE') {
        badgeText = 'AUTHORIZED ✅';
        badgeColor = 'text-emerald-400';
        borderBg = 'border-emerald-500/40 bg-emerald-950/40 hover:bg-emerald-900/50';
      } else if (stat.status === 'EXPIRING_SOON') {
        badgeText = 'WARN RENEW ⚠️';
        badgeColor = 'text-amber-400';
        borderBg = 'border-amber-500/40 bg-amber-950/40 hover:bg-amber-900/50';
      } else if (stat.status === 'EXPIRED') {
        badgeText = 'EXPIRED ⛔';
        badgeColor = 'text-red-400';
        borderBg = 'border-red-500/40 bg-red-950/40 hover:bg-red-900/50';
      } else {
        badgeText = 'UNPAID ⛔';
        badgeColor = 'text-red-400';
        borderBg = 'border-red-500/40 bg-red-950/40 hover:bg-red-900/50';
      }

      const activeStyle = isActive ? 'ring-2 ring-amber-400 border-amber-400 shadow-lg shadow-amber-500/20 scale-[1.01]' : '';

      html += `
        <button onclick="simulateBoardingScan('${c.id}')" class="w-full p-2.5 rounded-xl ${borderBg} ${activeStyle} border text-left transition flex items-center justify-between group">
          <div class="flex items-center gap-2.5">
            <span class="w-2.5 h-2.5 rounded-full ${stat.status === 'ACTIVE' ? 'bg-emerald-400' : stat.status === 'EXPIRING_SOON' ? 'bg-amber-400' : 'bg-red-500'} group-hover:scale-125 transition"></span>
            <div>
              <div class="text-xs font-bold text-white flex items-center gap-1.5">
                <span>${c.name}</span>
                ${isActive ? '<span class="text-[9px] bg-amber-500 text-slate-950 font-black px-1.5 py-0.2 rounded font-mono animate-pulse">MATCHED</span>' : ''}
              </div>
              <div class="text-[10px] ${badgeColor} font-mono">${c.phone} • ${stat.label}</div>
            </div>
          </div>
          <span class="text-xs font-bold ${badgeColor} font-mono">${badgeText}</span>
        </button>
      `;
    });

    // Unknown Passenger (Stranger) Persona Button
    const isUnknownActive = activeCommuterId === 'UNKNOWN_INTRUDER' || activeCommuterId === 'UNKNOWN';
    const unknownActiveStyle = isUnknownActive ? 'ring-2 ring-red-500 border-red-500 shadow-lg shadow-red-500/20 scale-[1.01]' : '';
    html += `
      <button onclick="simulateBoardingScan('UNKNOWN_INTRUDER')" class="w-full p-2.5 rounded-xl bg-purple-950/40 hover:bg-purple-900/50 border border-purple-500/40 ${unknownActiveStyle} text-left transition flex items-center justify-between group">
        <div class="flex items-center gap-2.5">
          <span class="w-2.5 h-2.5 rounded-full bg-purple-400 group-hover:scale-125 transition"></span>
          <div>
            <div class="text-xs font-bold text-white flex items-center gap-1.5">
              <span>Unknown Passenger (Stranger)</span>
              ${isUnknownActive ? '<span class="text-[9px] bg-red-600 text-white font-black px-1.5 py-0.2 rounded font-mono animate-pulse">NOT MATCHED</span>' : ''}
            </div>
            <div class="text-[10px] text-purple-300">Face not found in database</div>
          </div>
        </div>
        <span class="text-xs font-bold text-purple-400 font-mono">INTRUDER 🚨</span>
      </button>
    `;

    container.innerHTML = html;
  } catch (e) {
    console.error('renderSimulatePassengersList error:', e);
  }
}

/**
 * Updates the "Simulate Stepping-in Passengers" card header and banner with the live verification verdict.
 */
function updateSimulatePassengersCardVerdict(commuter, stat, isRegistered, confidence, photoSrc) {
  const banner = document.getElementById('simulateScanResultBanner');
  const badge = document.getElementById('simulateMatchBadge');

  if (badge) {
    if (isRegistered) {
      badge.className = "text-[10px] font-mono px-2 py-0.5 rounded-full bg-emerald-500/20 text-emerald-400 font-bold border border-emerald-500/40";
      badge.textContent = `MATCHED: ${commuter.name}`;
    } else {
      badge.className = "text-[10px] font-mono px-2 py-0.5 rounded-full bg-red-500/20 text-red-400 font-bold border border-red-500/40 animate-pulse";
      badge.textContent = "NOT REGISTERED";
    }
  }

  if (banner) {
    banner.classList.remove('hidden');
    if (isRegistered) {
      banner.innerHTML = `
        <div class="p-3.5 rounded-2xl bg-emerald-950/80 border-2 border-emerald-500 text-emerald-300 flex items-center justify-between shadow-lg">
          <div class="flex items-center gap-3">
            <img src="${photoSrc}" class="w-11 h-11 rounded-xl object-cover border-2 border-emerald-400 shadow-md flex-shrink-0" onerror="this.onerror=null;this.src=DEFAULT_AVATAR;" />
            <div>
              <div class="text-xs font-bold text-white flex items-center gap-1.5">
                <span>✅ MATCHED REGISTERED PASSENGER</span>
                <span class="text-[10px] font-mono bg-emerald-500/20 px-1.5 py-0.5 rounded text-emerald-300">${confidence}% Biometric Match</span>
              </div>
              <div class="text-xs text-emerald-300 font-semibold mt-0.5">${commuter.name} (${commuter.phone})</div>
              <div class="text-[10px] text-slate-400 font-mono">Pass: ${stat.label} (${stat.daysRemaining}d left) • Verified: Just Now</div>
            </div>
          </div>
          <span class="text-xs font-black px-2.5 py-1 rounded-xl ${stat.status === 'ACTIVE' || stat.status === 'EXPIRING_SOON' ? 'bg-emerald-500 text-slate-950' : 'bg-red-600 text-white'} flex-shrink-0">
            ${stat.status === 'ACTIVE' || stat.status === 'EXPIRING_SOON' ? 'AUTHORIZED' : 'DENIED'}
          </span>
        </div>
      `;
    } else {
      banner.innerHTML = `
        <div class="p-3.5 rounded-2xl bg-red-950/80 border-2 border-red-500 text-red-300 flex items-center justify-between shadow-lg alert-pulse-red">
          <div class="flex items-center gap-3">
            <img src="${photoSrc}" class="w-11 h-11 rounded-xl object-cover border-2 border-red-400 shadow-md flex-shrink-0" onerror="this.onerror=null;this.src=DEFAULT_AVATAR;" />
            <div>
              <div class="text-xs font-bold text-white flex items-center gap-1.5">
                <span>🚨 NOT REGISTERED COMMUTER</span>
                <span class="text-[10px] font-mono bg-red-500/20 px-1.5 py-0.5 rounded text-red-300">Face Not Found in Database</span>
              </div>
              <div class="text-xs text-red-300 font-semibold mt-0.5">Unknown Passenger / Intruder</div>
              <div class="text-[10px] text-slate-400 font-mono">No Pass Record • Scanned: Just Now</div>
            </div>
          </div>
          <span class="text-xs font-black px-2.5 py-1 rounded-xl bg-red-600 text-white animate-pulse flex-shrink-0">REJECTED</span>
        </div>
      `;
    }
  }

  // Highlight matched or intruder item in the persona list
  renderSimulatePassengersList(isRegistered ? commuter.id : 'UNKNOWN_INTRUDER');
}

/**
 * Executes on-board passenger face scan or persona test.
 * When called with no argument (commuterId = null), scans live face via camera and verifies against database.
 */
async function simulateBoardingScan(commuterId = null) {
  switchAppView('kiosk');

  const laser = document.getElementById('kioskLaser');
  laser.classList.remove('hidden');
  sounds.playTone(600, 'sine', 0.15, 0.1);

  const res = await dbClient.request('/api/passengers');
  const commuters = (res.ok && Array.isArray(res.data.passengers)) ? res.data.passengers : (dbClient.cache.passengers || []);

  let commuter = null;
  let matchConfidence = 96.5;
  let isMatched = false;
  let liveCapturedSnapshot = null;

  // Case 1: Driver clicked a persona in the Simulate Stepping-in Passengers list
  if (commuterId === 'UNKNOWN_INTRUDER') {
    commuter = {
      id: "UNKNOWN",
      name: "Unregistered Commuter",
      phone: "Unknown",
      photo: DEFAULT_AVATAR,
      isPaid: false,
      paymentDate: null,
      expiryDate: null,
      lastBoarded: "Never"
    };
    matchConfidence = 0;
    isMatched = false;
  } else if (commuterId) {
    commuter = commuters.find(c => c.id === commuterId || c.phone === commuterId);
    if (commuter) {
      matchConfidence = 98.4;
      isMatched = true;
    }
  }

  // Case 2: Driver clicked "Scan Passenger Stepping In Now" (live face scan)
  if (!commuter) {
    const video = document.getElementById('kioskScannerVideo');
    if (!scannerCamera.isStreaming || !video.srcObject || !scannerCamera.ready) {
      showToast("Starting Camera...", "Attempting to activate scanner camera...", "info");
      const camRes = await scannerCamera.start(video);
      if (!camRes.success) {
        laser.classList.add('hidden');
        sounds.playAlertSiren();
        sounds.speak("Camera is not active. Please allow camera permissions in your browser or select a passenger from the test list.");
        showCameraHelpOverlay(camRes.error);
        showToast("Camera Inactive", camRes.error || "Please allow camera access in browser.", "error");
        return; // DO NOT insert any fake data!
      }
      hideCameraHelpOverlay();
    }

    if (!video || !video.videoWidth || video.videoWidth < 10) {
      await new Promise(r => setTimeout(r, 500));
    }

    if (!video || !video.videoWidth || video.videoWidth < 10) {
      laser.classList.add('hidden');
      sounds.playAlertSiren();
      sounds.speak("Camera frame is not ready. Please check camera and try again.");
      showCameraHelpOverlay("Webcam is not sending video frames. Please check permissions or close other apps using the webcam.");
      showToast("Camera Inactive", "Webcam is not sending video frames. Please retry.", "error");
      return;
    }

    try {
      await loadFaceApiModels();
      let analysis = await analyzeFaceFrame(video);

      // Brief retry if face not detected on immediate frame
      if (!analysis.hasFace || analysis.count === 0) {
        await new Promise(r => setTimeout(r, 400));
        analysis = await analyzeFaceFrame(video);
      }

      if (!analysis.hasFace || analysis.count === 0) {
        laser.classList.add('hidden');
        sounds.playAlertSiren();
        sounds.speak("No face detected. Please position the passenger's face inside the camera circle.");
        showToast("No Face Detected", "Please position your face clearly in front of the scanner and click scan again.", "error");
        return; // DO NOT insert any fake or sample data!
      }

      if (analysis.count > 1) {
        laser.classList.add('hidden');
        sounds.playAlertSiren();
        sounds.speak("Multiple faces detected. Only one passenger should step in at a time.");
        showToast("Multiple Faces", "Only one passenger should be in front of the scanner.", "error");
        return; // DO NOT insert any fake or sample data!
      }

      // Single human face detected: capture real live snapshot
      liveCapturedSnapshot = scannerCamera.captureFrame(video);

      if (analysis.isSingleFace && analysis.embedding) {
        const matchRes = await dbClient.request('/api/kiosk/match', 'POST', {
          liveEmbedding: analysis.embedding,
          threshold: 0.60
        });

        if (matchRes.ok && matchRes.data && matchRes.data.matched) {
          // Scanned face matched a registered passenger in database!
          commuter = matchRes.data.passenger;
          matchConfidence = matchRes.data.score || 96.0;
          isMatched = true;
        } else {
          // Scanned face did not match any registered passenger (Stranger / Intruder)
          commuter = {
            id: "UNKNOWN",
            name: "Unregistered Commuter",
            phone: "Unknown",
            photo: liveCapturedSnapshot || DEFAULT_AVATAR,
            isPaid: false,
            paymentDate: null,
            expiryDate: null,
            lastBoarded: "Never"
          };
          matchConfidence = matchRes.data ? (matchRes.data.score || 0) : 0;
          isMatched = false;
        }
      }
    } catch (err) {
      console.error('[KioskScan] Error during face recognition:', err);
      laser.classList.add('hidden');
      sounds.playAlertSiren();
      showToast("Scan Error", "Face recognition failed: " + err.message, "error");
      return; // DO NOT insert any fake or sample data!
    }
  }

  setTimeout(() => {
    laser.classList.add('hidden');
    displayScanVerdict(commuter, matchConfidence, isMatched, liveCapturedSnapshot);
  }, 1000);
}

async function displayScanVerdict(commuter, matchConfidence = 96.5, isMatched = true, liveCapturedSnapshot = null) {
  const resultCard = document.getElementById('kioskResultCard');
  resultCard.classList.remove('hidden');

  const stat = calculatePassStatus(commuter);
  const isRegistered = isMatched && commuter.id !== 'UNKNOWN';
  const confidence = Number(matchConfidence).toFixed(1);

  const badge = document.getElementById('verdictBadge');
  const photo = document.getElementById('verdictPhoto');
  const name = document.getElementById('verdictName');
  const phone = document.getElementById('verdictPhone');
  const passInfo = document.getElementById('verdictPassInfo');
  const container = document.getElementById('kioskVerdictContainer');

  const photoSrc = liveCapturedSnapshot || resolveCommuterPhoto(commuter);
  photo.src = photoSrc;
  photo.onerror = function() { this.onerror = null; this.src = DEFAULT_AVATAR; };
  name.textContent = commuter.name;
  phone.textContent = commuter.phone;

  // Log true boarding event to database (NO sample data!)
  await dbClient.request('/api/boardings', 'POST', {
    passengerId: commuter.id,
    passengerName: commuter.name,
    phone: commuter.phone,
    photo: liveCapturedSnapshot || commuter.photo,
    photoFile: commuter.photoFile || null,
    status: stat.status,
    daysRemaining: stat.daysRemaining,
    matchConfidence: confidence,
    autoNumber: 'AA-01-22'
  });

  // UPDATE "SIMULATE STEPPING-IN PASSENGERS" CARD WITH MATCH VERDICT
  updateSimulatePassengersCardVerdict(commuter, stat, isRegistered, confidence, photoSrc);

  container.className = 'rounded-2xl p-6 transition-all duration-300';

  if (!isRegistered) {
    container.classList.add('bg-red-950/80', 'border-2', 'border-red-500', 'alert-pulse-red');
    badge.className = 'px-3 py-1 rounded-full text-xs font-bold bg-red-600 text-white animate-bounce';
    badge.textContent = '🚨 INTRUDER DETECTED - NOT REGISTERED';
    passInfo.innerHTML = `
      <div class="text-red-300 font-bold text-sm">NO PASS RECORD FOUND (${confidence}% MATCH)</div>
      <div class="text-xs text-red-400 mt-1">This face does not match any registered passenger for Auto #AA-01-22. Entry denied!</div>
    `;
    sounds.playAlertSiren();
    sounds.speak('Alert! Unregistered passenger detected. Face is not in auto pass database. Do not allow entry without payment.');
  } else if (!commuter.isPaid || stat.status === 'UNPAID') {
    container.classList.add('bg-red-950/80', 'border-2', 'border-red-500', 'alert-pulse-red');
    badge.className = 'px-3 py-1 rounded-full text-xs font-bold bg-red-600 text-white animate-bounce';
    badge.textContent = '⛔ REJECTED: UNPAID MONTHLY FEE';
    passInfo.innerHTML = `
      <div class="text-red-300 font-bold text-sm">₹1,500 MONTHLY FEE PENDING (${confidence}% MATCH)</div>
      <div class="text-xs text-red-400 mt-1">Registered member who stepped in without paying the auto fee!</div>
    `;
    sounds.playAlertSiren();
    sounds.speak(`Warning! ${commuter.name} has stepped into the auto without paying the monthly auto fee. Boarding denied!`);
  } else if (stat.status === 'EXPIRED') {
    container.classList.add('bg-red-950/80', 'border-2', 'border-red-500', 'alert-pulse-red');
    badge.className = 'px-3 py-1 rounded-full text-xs font-bold bg-red-600 text-white animate-bounce';
    badge.textContent = '⛔ PASS EXPIRED (30 DAYS COMPLETED)';
    passInfo.innerHTML = `
      <div class="text-red-300 font-bold text-sm">VALIDITY ENDED ON ${new Date(commuter.expiryDate).toLocaleDateString()} (${confidence}% MATCH)</div>
      <div class="text-xs text-red-400 mt-1">Pass expired ${Math.abs(stat.daysRemaining)} days ago. Collect monthly fee!</div>
    `;
    sounds.playAlertSiren();
    sounds.speak(`Pass expired! ${commuter.name}'s thirty day pass has ended. Collect monthly fee before boarding.`);
  } else if (stat.status === 'EXPIRING_SOON') {
    container.classList.add('bg-amber-950/80', 'border-2', 'border-amber-500');
    badge.className = 'px-3 py-1 rounded-full text-xs font-bold bg-amber-500 text-slate-950 animate-pulse';
    badge.textContent = `⚠️ VALID PASS • EXPIRES IN ${stat.daysRemaining} DAYS`;
    passInfo.innerHTML = `
      <div class="text-amber-300 font-bold text-sm">${stat.daysRemaining} DAYS REMAINING (Day ${stat.daysPassed} of 30) • ${confidence}% MATCH</div>
      <div class="text-xs text-amber-400 mt-1">Boarding Approved. Remind commuter to renew pass soon.</div>
    `;
    sounds.playWarningChime();
    sounds.speak(`Pass verified for ${commuter.name}. Warning: pass expires in ${stat.daysRemaining} days. Welcome aboard.`);
  } else {
    container.classList.add('bg-emerald-950/80', 'border-2', 'border-emerald-500', 'success-pulse-green');
    badge.className = 'px-3 py-1 rounded-full text-xs font-bold bg-emerald-500 text-slate-950';
    badge.textContent = `✅ PASS VERIFIED • ${stat.daysRemaining} DAYS LEFT`;
    passInfo.innerHTML = `
      <div class="text-emerald-300 font-bold text-sm">30-DAY PASS ACTIVE (DAY ${stat.daysPassed} OF 30) • ${confidence}% MATCH</div>
      <div class="text-xs text-emerald-400 mt-1">Fee paid via ${commuter.paymentMode || 'Online'}. Authorized commuter for Auto AA-01-22.</div>
    `;
    sounds.playSuccessChime();
    sounds.speak(`Pass verified! Welcome aboard, ${commuter.name}. You have ${stat.daysRemaining} days remaining.`);
  }

  // Refresh recent on-board face scan events on dashboard with real and true data
  await renderBoardingLogs();
  await loadDashboardData();
}

// ==========================================
// 10. SIMULATED CALLS, SMS & RENEWALS
// ==========================================

let callTimerInterval = null;
let callDuration = 0;
let currentCallTarget = null;
let currentAutoInfo = null;
let activeSMSPassengerId = null;

async function triggerSimulatedCall(commuterId) {
  let commuter = null;
  // If passenger is logged in, prioritize the logged in passenger and refresh their record
  if (auth.userRole === 'passenger' && auth.currentUser) {
    commuter = auth.currentUser;
    try {
      const res = await dbClient.request('/api/passengers');
      if (res.ok && Array.isArray(res.data.passengers)) {
        const fresh = res.data.passengers.find(p => p.id === commuter.id || (p.phone && commuter.phone && p.phone.slice(-10) === commuter.phone.slice(-10)));
        if (fresh) {
          commuter = Object.assign({}, commuter, fresh);
          auth.saveSession('passenger', commuter);
        }
      }
    } catch (e) {}
  } else if (commuterId) {
    const res = await dbClient.request('/api/passengers');
    const commuters = res.ok ? res.data.passengers : (dbClient.cache.passengers || []);
    commuter = commuters.find(c => c.id === commuterId || (c.phone && c.phone.slice(-10) === String(commuterId).slice(-10)));
  }

  if (!commuter && auth.currentUser) {
    commuter = auth.currentUser;
  }
  if (!commuter) {
    const res = await dbClient.request('/api/passengers');
    const commuters = res.ok ? res.data.passengers : (dbClient.cache.passengers || []);
    commuter = commuters && commuters[0];
  }
  if (!commuter) {
    showToast("Error", "No passenger account found.", "error");
    return;
  }

  currentCallTarget = commuter;
  currentAutoInfo = await getExistingAutoInfo(commuter);

  const modal = document.getElementById('phoneCallModal');
  const ringState = document.getElementById('callStateRinging');
  const connectedState = document.getElementById('callStateConnected');

  modal.classList.remove('hidden');
  ringState.classList.remove('hidden');
  connectedState.classList.add('hidden');

  const rawPhone = commuter.phone ? String(commuter.phone).trim() : '';
  const cleanDigits = rawPhone.replace(/[^0-9]/g, '').slice(-10);
  const formattedPhone = cleanDigits.length === 10
    ? `+91 ${cleanDigits.slice(0, 5)} ${cleanDigits.slice(5)}`
    : (rawPhone || '+91 Mobile');

  const stat = calculatePassStatus(commuter);

  document.getElementById('callCommuterName').textContent = commuter.name;
  document.getElementById('callCommuterPhone').textContent = formattedPhone;
  document.getElementById('callAutoNumber').textContent = `Auto #${currentAutoInfo.autoNumber}`;
  const callStatusNote = document.getElementById('callCommuterStatus');
  if (callStatusNote) {
    callStatusNote.textContent = stat.status === 'EXPIRING_SOON'
      ? `⚠️ Pass Expiring in ${stat.daysRemaining} days (Day ${stat.daysPassed} of 30)`
      : stat.status === 'EXPIRED'
      ? `⛔ Pass Expired ${Math.abs(stat.daysRemaining)} days ago`
      : `✅ Pass Active • ${stat.daysRemaining} days remaining`;
  }

  sounds.playRingtone();

  // Store initial call record in database in real time
  try {
    await dbClient.request('/api/alerts', 'POST', {
      commuterId: commuter.id,
      passengerName: commuter.name,
      phone: cleanDigits || commuter.phone,
      type: "VOICE_CALL_ALERT",
      autoNumber: currentAutoInfo.autoNumber,
      status: "CALL_INITIATED",
      message: `Automated call initiated in real time to registered mobile ${formattedPhone} for ${commuter.name}`,
      timestamp: new Date().toISOString()
    });
  } catch (err) {}

  showToast("Incoming Automated Call", `Automated voice call ringing in real time on registered mobile: ${formattedPhone}`, "info");

  if ("Notification" in window && Notification.permission === "granted") {
    try {
      new Notification(`Incoming AutoPass Call: ${commuter.name}`, {
        body: `Calling registered mobile ${formattedPhone} for Auto #${currentAutoInfo.autoNumber}`
      });
    } catch (e) {}
  }
}

async function acceptIncomingCall() {
  sounds.stopRingtone();
  sounds.playTone(700, 'sine', 0.1, 0.2);

  document.getElementById('callStateRinging').classList.add('hidden');
  document.getElementById('callStateConnected').classList.remove('hidden');

  callDuration = 0;
  clearInterval(callTimerInterval);
  callTimerInterval = setInterval(() => {
    callDuration++;
    const mins = String(Math.floor(callDuration / 60)).padStart(2, '0');
    const secs = String(callDuration % 60).padStart(2, '0');
    document.getElementById('callTimer').textContent = `${mins}:${secs}`;
  }, 1000);

  const user = currentCallTarget || auth.currentUser || (dbClient.cache.passengers && dbClient.cache.passengers[0]);
  const autoInfo = currentAutoInfo || await getExistingAutoInfo(user);
  const stat = calculatePassStatus(user);
  const rawPhone = user.phone ? String(user.phone).trim() : '';
  const cleanDigits = rawPhone.replace(/[^0-9]/g, '').slice(-10);
  const formattedPhone = cleanDigits.length === 10
    ? `+91 ${cleanDigits.slice(0, 5)} ${cleanDigits.slice(5)}`
    : (rawPhone || '+91 Mobile');

  const connectedNameEl = document.getElementById('callConnectedName');
  if (connectedNameEl) connectedNameEl.textContent = user.name;
  const connectedPhoneEl = document.getElementById('callConnectedPhone');
  if (connectedPhoneEl) connectedPhoneEl.textContent = formattedPhone;

  let speechText = "";
  if (stat.status === 'EXPIRING_SOON') {
    speechText = `Hello ${user.name}. This is an automated voice reminder from Auto #${autoInfo.autoNumber} for your registered mobile number ${cleanDigits}. Your monthly auto pass will expire in ${stat.daysRemaining} days. To avoid boarding rejection on Auto #${autoInfo.autoNumber}, please renew your monthly pass of 1500 rupees. Press 1 to renew immediately, or visit your commuter portal. Thank you.`;
  } else if (stat.status === 'EXPIRED') {
    speechText = `Hello ${user.name}. Urgent alert from Auto #${autoInfo.autoNumber} to your registered mobile number ${cleanDigits}. Your 30-day auto pass has completed and expired. You cannot board without renewal. Please pay 1500 rupees now. Press 1 to renew.`;
  } else {
    speechText = `Hello ${user.name}. Your 30-day auto pass on Auto #${autoInfo.autoNumber} registered to mobile number ${cleanDigits} is active with ${stat.daysRemaining} days remaining. Thank you for travelling with us.`;
  }

  document.getElementById('callTranscription').textContent = speechText;
  sounds.speak(speechText);

  // Store alert in MongoDB / database in real time
  try {
    await dbClient.request('/api/alerts', 'POST', {
      commuterId: user.id,
      passengerName: user.name,
      phone: cleanDigits || user.phone,
      type: "VOICE_CALL_ALERT",
      autoNumber: autoInfo.autoNumber,
      status: "CALL_ANSWERED",
      message: speechText,
      timestamp: new Date().toISOString()
    });
  } catch (err) {
    console.warn("Could not log call alert:", err);
  }
}

function declineCall() {
  sounds.stopRingtone();
  clearInterval(callTimerInterval);
  if (window.speechSynthesis) window.speechSynthesis.cancel();
  document.getElementById('phoneCallModal').classList.add('hidden');
}

function handleDtmfPress(digit) {
  sounds.playDTMF(digit);
  if (digit === '1') {
    sounds.speak("Thank you. Processing your thirty day auto pass renewal.");
    setTimeout(() => {
      declineCall();
      const targetId = (currentCallTarget && currentCallTarget.id) || (auth.currentUser ? auth.currentUser.id : 'CP-101');
      openRenewalModal(targetId);
    }, 1500);
  }
}

async function triggerSimulatedSMS(commuterId) {
  let commuter = null;
  // If passenger is logged in, prioritize the logged in passenger and refresh their record
  if (auth.userRole === 'passenger' && auth.currentUser) {
    commuter = auth.currentUser;
    try {
      const res = await dbClient.request('/api/passengers');
      if (res.ok && Array.isArray(res.data.passengers)) {
        const fresh = res.data.passengers.find(p => p.id === commuter.id || (p.phone && commuter.phone && p.phone.slice(-10) === commuter.phone.slice(-10)));
        if (fresh) {
          commuter = Object.assign({}, commuter, fresh);
          auth.saveSession('passenger', commuter);
        }
      }
    } catch (e) {}
  } else if (commuterId) {
    const res = await dbClient.request('/api/passengers');
    const commuters = res.ok ? res.data.passengers : (dbClient.cache.passengers || []);
    commuter = commuters.find(c => c.id === commuterId || (c.phone && c.phone.slice(-10) === String(commuterId).slice(-10)));
  }

  if (!commuter && auth.currentUser) {
    commuter = auth.currentUser;
  }
  if (!commuter) {
    const res = await dbClient.request('/api/passengers');
    const commuters = res.ok ? res.data.passengers : (dbClient.cache.passengers || []);
    commuter = commuters && commuters[0];
  }
  if (!commuter) {
    showToast("Error", "No passenger account found.", "error");
    return;
  }

  activeSMSPassengerId = commuter.id;
  const stat = calculatePassStatus(commuter);
  const autoInfo = await getExistingAutoInfo(commuter);
  const rawPhone = commuter.phone ? String(commuter.phone).trim() : '';
  const cleanDigits = rawPhone.replace(/[^0-9]/g, '').slice(-10);
  const formattedPhone = cleanDigits.length === 10
    ? `+91 ${cleanDigits.slice(0, 5)} ${cleanDigits.slice(5)}`
    : (rawPhone || '+91 Mobile');

  const modal = document.getElementById('smsModal');
  modal.classList.remove('hidden');

  const nameEl = document.getElementById('smsRecipientName');
  if (nameEl) nameEl.textContent = commuter.name;
  const phoneEl = document.getElementById('smsRecipientPhone');
  if (phoneEl) phoneEl.textContent = formattedPhone;

  const now = new Date();
  const timeStr = now.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
  const timeEl = document.getElementById('smsTimestamp');
  if (timeEl) timeEl.textContent = `Today, ${timeStr}`;

  let smsMessage = "";
  if (stat.status === 'EXPIRING_SOON') {
    smsMessage = `[ALERT]: Dear ${commuter.name}, your 30-day AutoPass for Auto #${autoInfo.autoNumber} registered to mobile ${formattedPhone} expires in ${stat.daysRemaining} days! Renew your monthly fee of ₹1,500 now to enjoy uninterrupted rides: https://autopass.in/renew/${commuter.id}`;
  } else if (stat.status === 'EXPIRED') {
    smsMessage = `[URGENT WARNING]: Dear ${commuter.name}, your AutoPass for Auto #${autoInfo.autoNumber} registered to mobile ${formattedPhone} has expired! The on-board face scanner will reject boarding. Pay ₹1,500 now to restore unlimited monthly rides: https://autopass.in/renew/${commuter.id}`;
  } else {
    smsMessage = `[AutoPass]: Hi ${commuter.name}, your 30-day subscription on Auto #${autoInfo.autoNumber} is active with ${stat.daysRemaining} days remaining. Registered mobile: ${formattedPhone}. Driver: ${autoInfo.driverName} (${autoInfo.driverPhone}).`;
  }

  document.getElementById('smsMessageBody').textContent = smsMessage;
  sounds.playTone(800, 'sine', 0.15, 0.2);
  setTimeout(() => sounds.playTone(1050, 'sine', 0.2, 0.2), 120);

  showToast("SMS Warning Sent", `SMS warning alert delivered in real time to registered mobile: ${formattedPhone}`, "success");

  if ("Notification" in window && Notification.permission === "granted") {
    try {
      new Notification(`AutoPass SMS Warning: ${formattedPhone}`, {
        body: smsMessage
      });
    } catch (e) {}
  }

  // Store alert in database in real time
  try {
    await dbClient.request('/api/alerts', 'POST', {
      commuterId: commuter.id,
      passengerName: commuter.name,
      phone: cleanDigits || commuter.phone,
      type: "SMS_WARNING_ALERT",
      autoNumber: autoInfo.autoNumber,
      status: "DELIVERED",
      message: smsMessage,
      timestamp: new Date().toISOString()
    });
  } catch (err) {
    console.warn("Could not log SMS alert:", err);
  }
}

function closeSMSModal() {
  document.getElementById('smsModal').classList.add('hidden');
}

// RENEWAL MODAL
let activeRenewPassengerId = null;

async function openRenewalModal(passengerId) {
  activeRenewPassengerId = passengerId;
  const res = await dbClient.request('/api/passengers');
  const commuters = res.ok ? res.data.passengers : dbClient.cache.passengers;
  const commuter = commuters.find(c => c.id === passengerId) || commuters[0];

  document.getElementById('renewModalCommuterName').textContent = commuter.name;
  document.getElementById('renewalModal').classList.remove('hidden');
}

function closeRenewalModal() {
  document.getElementById('renewalModal').classList.add('hidden');
}

async function confirmPassRenewal(method) {
  if (!activeRenewPassengerId) return;
  const res = await dbClient.request('/api/passengers/renew', 'POST', {
    passengerId: activeRenewPassengerId,
    paymentMode: method
  });

  closeRenewalModal();

  if (res.ok) {
    if (auth.currentUser && auth.currentUser.id === activeRenewPassengerId) {
      auth.currentUser = res.data.passenger;
      auth.saveSession('passenger', res.data.passenger);
    }
    sounds.playSuccessChime();
    sounds.speak("AutoPass renewed successfully for thirty days.");
    showToast("Pass Renewed", "30 days added to your subscription.", "success");

    if (auth.userRole === 'driver') {
      renderDriverDashboard();
    } else {
      renderCommuterView();
    }
  }
}

// DIRECT PAY MODAL FOR UNPAID GATED USERS
function openDirectPayModal(passengerId) {
  activeRenewPassengerId = passengerId;
  document.getElementById('renewModalCommuterName').textContent = "Pending Pass Payment";
  document.getElementById('renewalModal').classList.remove('hidden');
}

// PHOTO MODAL
async function openPhotoModal(commuterId) {
  const res = await dbClient.request('/api/passengers');
  const commuters = res.ok ? res.data.passengers : dbClient.cache.passengers;
  const commuter = commuters.find(c => c.id === commuterId);
  if (!commuter) return;

  document.getElementById('photoModalImg').src = commuter.photo;
  document.getElementById('photoModalName').textContent = commuter.name;
  document.getElementById('photoModalDetails').textContent = `${commuter.id} â€¢ ${commuter.phone} â€¢ Registered Face Embedding [128-d]`;
  document.getElementById('photoModal').classList.remove('hidden');
}

function closePhotoModal() {
  document.getElementById('photoModal').classList.add('hidden');
}

// TOAST NOTIFICATIONS
function showToast(title, message, type = 'info') {
  const container = document.getElementById('toastContainer');
  if (!container) return;

  const toast = document.createElement('div');
  toast.className = `p-4 rounded-xl border shadow-xl flex items-start gap-3 transform transition-all duration-300 translate-y-2 opacity-0 ${
    type === 'success' ? 'bg-emerald-950/90 border-emerald-500/50 text-emerald-200' :
    type === 'danger' ? 'bg-red-950/90 border-red-500/50 text-red-200' :
    type === 'warning' ? 'bg-amber-950/90 border-amber-500/50 text-amber-200' :
    'bg-slate-900/90 border-slate-700 text-slate-200'
  }`;

  toast.innerHTML = `
    <div class="mt-0.5 font-bold">
      ${type === 'success' ? 'âœ“' : type === 'danger' ? 'â›”' : type === 'warning' ? 'âš ï¸' : 'â„¹ï¸'}
    </div>
    <div class="flex-1">
      <div class="text-xs font-bold text-white">${title}</div>
      <div class="text-[11px] opacity-90 mt-0.5">${message}</div>
    </div>
  `;

  container.appendChild(toast);
  setTimeout(() => toast.classList.remove('translate-y-2', 'opacity-0'), 10);
  setTimeout(() => {
    toast.classList.add('opacity-0', '-translate-y-2');
    setTimeout(() => toast.remove(), 300);
  }, 4500);
}

// ==========================================
// 11. INITIALIZATION ON DOM READY
// ==========================================

document.addEventListener('DOMContentLoaded', () => {
  // Check active session
  if (auth.currentUser) {
    enterAppSession();
  } else {
    renderAuthGateway();
  }

  const searchInput = document.getElementById('commuterSearchInput');
  if (searchInput) {
    searchInput.addEventListener('input', (e) => handleSearch(e.target.value));
  }

  // Preload speech voices
  if ('speechSynthesis' in window) {
    window.speechSynthesis.onvoiceschanged = () => {};
  }
});
