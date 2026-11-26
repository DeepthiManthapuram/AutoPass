require('dotenv').config();
const Twilio = require('twilio');

// Twilio configuration
const TWILIO_ACCOUNT_SID = process.env.TWILIO_ACCOUNT_SID;
const TWILIO_AUTH_TOKEN = process.env.TWILIO_AUTH_TOKEN;
const TWILIO_SMS_FROM = process.env.TWILIO_SMS_FROM;
const TWILIO_CALL_FROM = process.env.TWILIO_CALL_FROM;
const PUBLIC_BASE_URL = process.env.PUBLIC_BASE_URL;
const DEFAULT_COUNTRY_CODE = process.env.DEFAULT_COUNTRY_CODE || '+91';

// Initialize Twilio REST client
const twilioClient = Twilio(TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN);


function normalizePhoneNumber(phone) {
  // Remove non-digit characters
  const digits = (phone || '').replace(/\D/g, '');
  // If exactly 10 digits, prefix the default country code
  if (digits.length === 10) {
    return `${DEFAULT_COUNTRY_CODE}${digits}`;
  }
  // If already has country code (starting with +), assume it's correct
  if (phone.startsWith('+') && digits.length >= 10) {
    return `+${digits}`;
  }
  throw new Error('Invalid passenger phone number format: ' + phone);
}


// Send an SMS to a passenger
async function sendPassengerSMS(passenger, message) {
  const to = normalizePhoneNumber(passenger.phone);
  const body = `Hello ${passenger.name}, ${message}`;
  console.log(`Sending SMS to ${to}: ${body}`);
  try {
    // Attempt with custom personalized message text
    const msg = await twilioClient.messages.create({
      from: TWILIO_SMS_FROM,
      to,
      body: body,
      // Optional: Uncomment and set a status callback URL to receive delivery reports
      // statusCallback: `${PUBLIC_BASE_URL}/twilio/sms-status`
    });
    console.log('Twilio SMS SID (custom text):', msg.sid);
    return msg;
  } catch (error) {
    // Handle Twilio Trial account constraint: Error 572006 (Trial accounts can only use predefined SMS templates)
    if (error.code === 572006 || (error.message && error.message.includes('predefined SMS templates'))) {
      console.warn(`[Twilio SMS] Trial account template restriction detected (572006). Falling back to approved template 'sms_account_alerts' for ${to}...`);
      try {
        const fallbackMsg = await twilioClient.messages.create({
          from: TWILIO_SMS_FROM,
          to,
          body: 'sms_account_alerts',
        });
        console.log('Twilio SMS SID (template fallback):', fallbackMsg.sid);
        return fallbackMsg;
      } catch (fallbackError) {
        console.error('Twilio SMS template fallback error:', fallbackError);
        throw fallbackError;
      }
    }
    console.error('Twilio SMS error:', error);
    throw error;
  }
}

// Place a voice call to a passenger


async function callPassenger(passenger, daysRemaining) {
  const to = normalizePhoneNumber(passenger.phone);

  if (!to) {
    console.error(`Invalid phone number for passenger ${passenger.id}`);
    return false;
  }

  try {
    console.log(`Placing Twilio voice call to ${to} for passenger ${passenger.id}`);

    // Build the TwiML webhook URL that will generate a personalized voice message
    const voiceWebhookUrl = PUBLIC_BASE_URL
      ? `${PUBLIC_BASE_URL}/twilio/voice?passengerId=${encodeURIComponent(passenger.id)}`
      : 'https://webhooks.twilio.com/v1/Voice/Template/voice_text_to_speech';

    const call = await twilioClient.calls.create({
      from: TWILIO_CALL_FROM,
      to: to,
      url: voiceWebhookUrl
    });

    console.log('Twilio voice call accepted.');
    console.log('Call SID:', call.sid);

    return true;

  } catch (error) {
    console.error('Twilio call failed:', error.message);
    return false;
  }
}





// Real Backend Server & MongoDB Database API for AutoPass AI
const http = require('http');
const fs = require('fs');
const path = require('path');
const { MongoClient } = require('mongodb');

const PORT = process.env.PORT || 3000;
const PUBLIC_DIR = __dirname;
const DB_FILE = path.join(__dirname, 'database.json');
const UPLOADS_DIR = path.join(__dirname, 'uploads');
const MODELS_DIR = path.join(__dirname, 'models');

const MONGO_URI = process.env.MONGODB_URI || 'mongodb://127.0.0.1:27017';
const MONGO_DB_NAME = process.env.MONGO_DB_NAME || 'autopass_db';

let mongoClient = null;
let mongoDb = null;

// Ensure uploads folder exists for safe snapshot storage
if (!fs.existsSync(UPLOADS_DIR)) {
  fs.mkdirSync(UPLOADS_DIR, { recursive: true });
}

// Helper to sanitize user object (never expose raw embedding or password publicly)
function sanitizeUser(user) {
  if (!user) return null;
  const safe = { ...user };
  delete safe.password;
  delete safe.embedding; // Protect stored facial embeddings!
  delete safe._id;       // Clean MongoDB _id
  safe.hasFaceRegistered = Array.isArray(user.embedding) && user.embedding.length === 128;
  return safe;
}

// Clean MongoDB internal fields
function cleanDoc(doc) {
  if (!doc) return null;
  const copy = { ...doc };
  delete copy._id;
  return copy;
}

// Helper to save base64 snapshots safely to disk
function saveSnapshotToDisk(photoData, role, identifier) {
  if (!photoData || typeof photoData !== 'string') return null;
  if (!photoData.startsWith('data:image/')) return null;

  try {
    const matches = photoData.match(/^data:image\/([A-Za-z0-9-+]+);base64,(.+)$/);
    if (!matches || matches.length < 3) return null;

    const ext = matches[1].includes('png') ? '.png' : '.jpg';
    const cleanId = String(identifier).replace(/[^a-zA-Z0-9_-]/g, '');
    const filename = `${role}_${cleanId}_${Date.now()}${ext}`;
    const filepath = path.join(UPLOADS_DIR, filename);

    fs.writeFileSync(filepath, Buffer.from(matches[2], 'base64'));
    console.log(`[Snapshot Storage] Successfully saved ${role} face snapshot to disk: ${filename}`);
    return `/uploads/${filename}`;
  } catch (err) {
    console.error(`[Snapshot Storage] Failed to write snapshot to disk:`, err);
    return null;
  }
}

// Initial seed accounts
function getInitialSeedDatabase() {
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
        photo: null,
        photoFile: "/uploads/driver_9573103392_1795192993969.jpg",
        embedding: null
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
        photo: null,
        photoFile: "/uploads/passenger_9948324655_1795188215976.jpg",
        faceRegistered: true,
        route: "Indiranagar Metro ⇄ Bagmane Tech Park",
        registrationMethod: "App Online",
        lastBoarded: "Just Registered",
        registeredAt: "2026-11-20T15:23:36.004Z",
        embedding: null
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
        photo: null,
        photoFile: "/uploads/passenger_9573103392_1795185739651.jpg",
        faceRegistered: true,
        route: "Indiranagar Metro ⇄ Bagmane Tech Park",
        registrationMethod: "App Online",
        lastBoarded: "Just Registered",
        registeredAt: "2026-11-20T14:42:19.687Z",
        embedding: null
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
        photo: null,
        photoFile: "/uploads/passenger_7032061121_1795184062154.jpg",
        faceRegistered: true,
        route: "Indiranagar Metro ⇄ Bagmane Tech Park",
        registrationMethod: "App Online",
        lastBoarded: "Just Registered",
        registeredAt: "2026-11-20T14:14:22.170Z",
        embedding: null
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

// Local JSON file atomic read / write (used as backup / fallback)
function readDatabase() {
  try {
    if (!fs.existsSync(DB_FILE)) {
      const initial = getInitialSeedDatabase();
      writeDatabase(initial);
      return initial;
    }
    const raw = fs.readFileSync(DB_FILE, 'utf-8');
    const data = JSON.parse(raw);
    if ((!data.drivers || data.drivers.length === 0) && (!data.passengers || data.passengers.length === 0)) {
      const initial = getInitialSeedDatabase();
      writeDatabase(initial);
      return initial;
    }
    return data;
  } catch (err) {
    console.error("Error reading database.json:", err);
    return getInitialSeedDatabase();
  }
}

function writeDatabase(data) {
  try {
    fs.writeFileSync(DB_FILE, JSON.stringify(data, null, 2), 'utf-8');
    return true;
  } catch (err) {
    console.error("Error writing database.json:", err);
    return false;
  }
}

// ==========================================
// MONGODB CONNECTION & DATA REPOSITORY
// ==========================================

async function initMongoDB() {
  try {
    mongoClient = new MongoClient(MONGO_URI, { serverSelectionTimeoutMS: 3000 });
    await mongoClient.connect();
    mongoDb = mongoClient.db(MONGO_DB_NAME);
    console.log(`[MongoDB] Connected successfully to database: ${MONGO_DB_NAME} at ${MONGO_URI}`);
    await seedMongoDatabase();
    await syncDatabaseJsonFromMongo();
    return true;
  } catch (err) {
    console.warn(`[MongoDB] Warning: Could not connect to MongoDB at ${MONGO_URI}. Falling back to file storage. (${err.message})`);
    mongoDb = null;
    return false;
  }
}

async function syncDatabaseJsonFromMongo() {
  if (!mongoDb) return;
  try {
    const drivers = (await mongoDb.collection('drivers').find({}).toArray()).map(cleanDoc);
    const passengers = (await mongoDb.collection('passengers').find({}).toArray()).map(cleanDoc);
    const boardings = (await mongoDb.collection('boardings').find({}).toArray()).map(cleanDoc);
    const alertLogs = (await mongoDb.collection('alertLogs').find({}).toArray()).map(cleanDoc);
    const current = { drivers, passengers, boardings, alertLogs };
    writeDatabase(current);
  } catch (e) {
    console.warn('[MongoDB] syncDatabaseJsonFromMongo error:', e);
  }
}

async function seedMongoDatabase() {
  if (!mongoDb) return;
  try {
    const driversCol = mongoDb.collection('drivers');
    const passengersCol = mongoDb.collection('passengers');
    const boardingsCol = mongoDb.collection('boardings');

    const driverCount = await driversCol.countDocuments();
    const passengerCount = await passengersCol.countDocuments();

    let existingDb = readDatabase();

    if (driverCount === 0) {
      const initialDrivers = (existingDb && Array.isArray(existingDb.drivers) && existingDb.drivers.length > 0)
        ? existingDb.drivers
        : getInitialSeedDatabase().drivers;
      const toInsert = initialDrivers.map(d => { const copy = { ...d }; delete copy._id; return copy; });
      if (toInsert.length > 0) {
        await driversCol.insertMany(toInsert);
        console.log(`[MongoDB] Seeded ${toInsert.length} drivers into MongoDB.`);
      }
    }

    if (passengerCount === 0) {
      const initialPassengers = (existingDb && Array.isArray(existingDb.passengers) && existingDb.passengers.length > 0)
        ? existingDb.passengers
        : getInitialSeedDatabase().passengers;
      const toInsert = initialPassengers.map(p => { const copy = { ...p }; delete copy._id; return copy; });
      if (toInsert.length > 0) {
        await passengersCol.insertMany(toInsert);
        console.log(`[MongoDB] Seeded ${toInsert.length} passengers into MongoDB.`);
      }
    }

    const boardingsCount = await boardingsCol.countDocuments();
    if (boardingsCount === 0 && existingDb && Array.isArray(existingDb.boardings) && existingDb.boardings.length > 0) {
      const toInsert = existingDb.boardings.map(b => { const copy = { ...b }; delete copy._id; return copy; });
      if (toInsert.length > 0) {
        await boardingsCol.insertMany(toInsert);
      }
    }

    const alertLogsCol = mongoDb.collection('alertLogs');
    const alertLogsCount = await alertLogsCol.countDocuments();
    if (alertLogsCount === 0) {
      await alertLogsCol.insertOne({
        id: "ALT-1001",
        type: "SYSTEM_INITIALIZATION",
        title: "AutoPass Safety Shield Active",
        message: "Automated passenger safety monitoring and IVR emergency system operational.",
        timestamp: new Date().toISOString(),
        status: "ACTIVE",
        level: "INFO"
      });
      console.log(`[MongoDB] Seeded initial alert record into 'alertLogs' collection.`);
    }
  } catch (err) {
    console.error('[MongoDB] Error during seeding:', err);
  }
}

// Database Read / Write Operations
async function getDbSnapshot() {
  if (mongoDb) {
    try {
      const [drivers, passengers, boardings, alertLogs] = await Promise.all([
        mongoDb.collection('drivers').find({}).toArray(),
        mongoDb.collection('passengers').find({}).toArray(),
        mongoDb.collection('boardings').find({}).sort({ timestamp: -1 }).toArray(),
        mongoDb.collection('alertLogs').find({}).sort({ timestamp: -1 }).toArray()
      ]);
      return {
        drivers: drivers.map(cleanDoc),
        passengers: passengers.map(cleanDoc),
        boardings: boardings.map(cleanDoc),
        alertLogs: alertLogs.map(cleanDoc)
      };
    } catch (e) {
      console.warn('[MongoDB] getDbSnapshot failed, using backup:', e);
    }
  }
  return readDatabase();
}

async function findDriver(identifier) {
  const cleanDigits = identifier ? identifier.replace(/[^0-9]/g, '').slice(-10) : '';
  const cleanIdent = identifier ? identifier.trim().toLowerCase() : '';

  if (mongoDb) {
    try {
      const drivers = await mongoDb.collection('drivers').find({}).toArray();
      const found = drivers.find(d => {
        const mPhone = cleanDigits && d.phone && d.phone.replace(/[^0-9]/g, '').slice(-10) === cleanDigits;
        const mAuto = d.autoNumber && d.autoNumber.toLowerCase() === cleanIdent;
        const mDL = d.dlNumber && d.dlNumber.toLowerCase() === cleanIdent;
        return mPhone || mAuto || mDL;
      });
      if (found) return cleanDoc(found);
    } catch (e) {
      console.warn('[MongoDB] findDriver error:', e);
    }
  }

  const db = readDatabase();
  return (db.drivers || []).find(d => {
    const mPhone = cleanDigits && d.phone && d.phone.replace(/[^0-9]/g, '').slice(-10) === cleanDigits;
    const mAuto = d.autoNumber && d.autoNumber.toLowerCase() === cleanIdent;
    const mDL = d.dlNumber && d.dlNumber.toLowerCase() === cleanIdent;
    return mPhone || mAuto || mDL;
  });
}

async function insertDriver(driver) {
  if (mongoDb) {
    try {
      const doc = { ...driver };
      delete doc._id;
      await mongoDb.collection('drivers').insertOne(doc);
      console.log(`[MongoDB] Stored driver in MongoDB: ${driver.name} (${driver.phone})`);
    } catch (e) {
      console.warn('[MongoDB] insertDriver error:', e);
    }
  }
  const db = readDatabase();
  db.drivers = db.drivers || [];
  db.drivers.unshift(driver);
  writeDatabase(db);
}

async function findPassenger(identifier) {
  const cleanDigits = identifier ? identifier.replace(/[^0-9]/g, '').slice(-10) : '';
  const cleanIdent = identifier ? identifier.trim().toLowerCase() : '';

  if (mongoDb) {
    try {
      const passengers = await mongoDb.collection('passengers').find({}).toArray();
      const found = passengers.find(p => {
        const mPhone = cleanDigits && p.phone && p.phone.replace(/[^0-9]/g, '').slice(-10) === cleanDigits;
        const mId = p.id && p.id.toLowerCase() === cleanIdent;
        return mPhone || mId;
      });
      if (found) return cleanDoc(found);
    } catch (e) {
      console.warn('[MongoDB] findPassenger error:', e);
    }
  }

  const db = readDatabase();
  return (db.passengers || []).find(p => {
    const mPhone = cleanDigits && p.phone && p.phone.replace(/[^0-9]/g, '').slice(-10) === cleanDigits;
    const mId = p.id && p.id.toLowerCase() === cleanIdent;
    return mPhone || mId;
  });
}

async function insertPassenger(passenger) {
  if (mongoDb) {
    try {
      const doc = { ...passenger };
      delete doc._id;
      await mongoDb.collection('passengers').insertOne(doc);
      console.log(`[MongoDB] Stored passenger in MongoDB: ${passenger.name} (${passenger.phone})`);
    } catch (e) {
      console.warn('[MongoDB] insertPassenger error:', e);
    }
  }
  const db = readDatabase();
  db.passengers = db.passengers || [];
  db.passengers.unshift(passenger);
  writeDatabase(db);
}

async function updatePassenger(passengerId, updates) {
  if (mongoDb) {
    try {
      await mongoDb.collection('passengers').updateOne(
        { id: passengerId },
        { $set: updates }
      );
      console.log(`[MongoDB] Updated passenger in MongoDB: ${passengerId}`);
    } catch (e) {
      console.warn('[MongoDB] updatePassenger error:', e);
    }
  }
  const db = readDatabase();
  const p = (db.passengers || []).find(item => item.id === passengerId);
  if (p) {
    Object.assign(p, updates);
    writeDatabase(db);
  }
}

async function getAllPassengers() {
  if (mongoDb) {
    try {
      const list = await mongoDb.collection('passengers').find({}).toArray();
      const docs = list.map(cleanDoc);
      try {
        const cur = readDatabase();
        cur.passengers = docs;
        writeDatabase(cur);
      } catch (err) {}
      return docs;
    } catch (e) {
      console.warn('[MongoDB] getAllPassengers error:', e);
    }
  }
  return (readDatabase().passengers || []).map(cleanDoc);
}

async function insertBoarding(boarding) {
  if (mongoDb) {
    try {
      const doc = { ...boarding };
      delete doc._id;
      await mongoDb.collection('boardings').insertOne(doc);
      console.log(`[MongoDB] Stored boarding log in MongoDB: ${boarding.id}`);
    } catch (e) {
      console.warn('[MongoDB] insertBoarding error:', e);
    }
  }
  const db = readDatabase();
  db.boardings = db.boardings || [];
  db.boardings.unshift(boarding);
  writeDatabase(db);
}

async function getAllBoardings() {
  if (mongoDb) {
    try {
      const list = await mongoDb.collection('boardings').find({}).sort({ timestamp: -1 }).toArray();
      return list.map(cleanDoc);
    } catch (e) {
      console.warn('[MongoDB] getAllBoardings error:', e);
    }
  }
  return readDatabase().boardings || [];
}

async function insertAlert(alert) {
  if (mongoDb) {
    try {
      const doc = { ...alert };
      delete doc._id;
      await mongoDb.collection('alertLogs').insertOne(doc);
      console.log(`[MongoDB] Stored alert in MongoDB: ${alert.id}`);
    } catch (e) {
      console.warn('[MongoDB] insertAlert error:', e);
    }
  }
  const db = readDatabase();
  db.alertLogs = db.alertLogs || [];
  db.alertLogs.unshift(alert);
  writeDatabase(db);
}

async function getAllAlerts() {
  if (mongoDb) {
    try {
      const list = await mongoDb.collection('alertLogs').find({}).sort({ timestamp: -1 }).toArray();
      return list.map(cleanDoc);
    } catch (e) {
      console.warn('[MongoDB] getAllAlerts error:', e);
    }
  }
  return readDatabase().alertLogs || [];
}

// Helper: calculate days until expiry
function getDaysUntilExpiry(passenger) {
  if (!passenger.expiryDate) return null;
  const today = new Date();
  const expiryDate = new Date(`${passenger.expiryDate}T00:00:00`);
  if (isNaN(expiryDate)) return null;
  // Clear time part by using UTC midday
  const todayUTC = Date.UTC(today.getFullYear(), today.getMonth(), today.getDate());
  const expiryUTC = Date.UTC(expiryDate.getFullYear(), expiryDate.getMonth(), expiryDate.getDate());
  return Math.round((expiryUTC - todayUTC) / (1000 * 60 * 60 * 24));
}

// Send SMS & call for a passenger if not already sent today
async function sendPassengerExpiryAlert(passenger, daysRemaining) {
  const nowDate = new Date().toISOString().slice(0,10);
  const type = daysRemaining === 0 ? 'EXPIRY_DAY' : 'THREE_DAY';

  // Unique key for this passenger/date/type
  const dedupeKey = `${passenger.id}_${passenger.expiryDate}_${type}`;

  // Check if we already sent an alert of this type
  const existing = await mongoDb.collection('alertLogs').findOne({ dedupeKey, status: 'SENT' });
  if (existing) {
    console.log(`Alert already sent (passenger ${passenger.id}, type ${type})`);
    return;
  }

  console.log(`Sending ${type} alert to passenger ${passenger.id} (${passenger.phone})`);
  const message = daysRemaining === 0
    ? 'Your AutoPass expires today. Please renew your pass to avoid service interruption.'
    : `Your AutoPass will expire in ${daysRemaining} days. Please renew it soon to avoid interruption.`;

  // Prepare log entry
  const logEntry = {
    id: `ALT-${Date.now()}-${passenger.id}`,
    dedupeKey: dedupeKey,
    passengerId: passenger.id,
    passengerName: passenger.name,
    phone: passenger.phone,
    expiryDate: passenger.expiryDate,
    daysRemaining: daysRemaining,
    type: type,
    channels: { sms: 'PENDING', call: 'PENDING' },
    status: 'PENDING',
    timestamp: new Date().toISOString()
  };

  // Attempt to send SMS
  try {
    await sendPassengerSMS(passenger, message);
    logEntry.channels.sms = 'SENT';
  } catch (smsError) {
    console.error('SMS sending failed for', passenger.id, smsError);
    logEntry.channels.sms = 'FAILED';
  }

  // Attempt to place voice call
  try {
    await callPassenger(passenger, daysRemaining);
    logEntry.channels.call = 'SENT';
  } catch (callError) {
    console.error('Call placing failed for', passenger.id, callError);
    logEntry.channels.call = 'FAILED';
  }

  // Determine overall status
  logEntry.status = (logEntry.channels.sms === 'SENT' && logEntry.channels.call === 'SENT') ? 'SENT' : 'FAILED';

  // Save log entry in MongoDB (avoiding duplicates with upsert)
  await mongoDb.collection('alertLogs').updateOne(
    { dedupeKey: dedupeKey },
    { $set: logEntry },
    { upsert: true }
  );

  console.log(`Alert log updated for passenger ${passenger.id}:`, logEntry.status);
}

// Main checker: find passengers and send alerts
async function checkPassengerExpiryAlerts() {
  if (!mongoDb) {
    console.error('MongoDB not connected. Cannot check expiry alerts.');
    return;
  }

  try {
    // Find passengers who have paid and have a phone number
    const passengers = await mongoDb.collection('passengers').find({
      isPaid: true,
      phone: { $exists: true, $ne: '' },
      expiryDate: { $exists: true, $ne: null }
    }).toArray();

    for (const p of passengers) {
      const daysRemaining = getDaysUntilExpiry(p);
      if (daysRemaining === 3 || daysRemaining === 0) {
        await sendPassengerExpiryAlert(p, daysRemaining);
      }
    }
  } catch (err) {
    console.error('Error during expiry check:', err);
  }
}


// MIME types for static assets
const MIME_TYPES = {
  '.html': 'text/html; charset=UTF-8',
  '.css': 'text/css; charset=UTF-8',
  '.js': 'application/javascript; charset=UTF-8',
  '.json': 'application/json; charset=UTF-8',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.svg': 'image/svg+xml',
  '.ico': 'image/x-icon',
  '.webp': 'image/webp'
};

// Helper to parse JSON body
function parseRequestBody(req) {
  return new Promise((resolve, reject) => {
    let body = '';
    req.on('data', chunk => {
      body += chunk;
      if (body.length > 15 * 1024 * 1024) { // 15MB limit for base64 face snapshots
        reject(new Error('Request entity too large'));
      }
    });
    req.on('end', () => {
      try {
        resolve(body ? JSON.parse(body) : {});
      } catch (e) {
        reject(e);
      }
    });
    req.on('error', reject);
  });
}

// Safely escape text before inserting it into TwiML XML
function escapeXml(value) {
  return String(value)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&apos;');
}

function sendJson(res, statusCode, data) {
  res.writeHead(statusCode, {
    'Content-Type': 'application/json',
    'Access-Control-Allow-Origin': '*',
    'Access-Control-Allow-Methods': 'GET, POST, OPTIONS',
    'Access-Control-Allow-Headers': 'Content-Type'
  });
  res.end(JSON.stringify(data));
}

// Biometric Euclidean & Cosine Comparison Helper
// Threshold 0.60 corresponds to the standard ResNet-34 face descriptor metric (< 0.6 is a match)
function computeBiometricMatch(embA, embB, threshold = 0.60) {
  if (!Array.isArray(embA) || !Array.isArray(embB) || embA.length !== 128 || embB.length !== 128) {
    return { valid: false, error: "Embeddings must be 128-dimensional float arrays." };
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
  const denom = Math.sqrt(normA) * Math.sqrt(normB);
  const similarity = denom > 0 ? (dotProduct / denom) : 0;
  
  // Standard ResNet-34 metric: distance < 0.60 is an identical face match
  const matched = distance <= threshold;
  // Score percentage: 0 distance -> 100%, 0.60 -> ~70%, 1.0+ -> <20%
  const score = Math.max(0, Math.min(100, Math.round((1 - (distance / 1.15)) * 100)));

  return {
    valid: true,
    matched,
    distance: Number(distance.toFixed(4)),
    similarity: Number(similarity.toFixed(4)),
    score,
    threshold
  };
}

const server = http.createServer(async (req, res) => {
  // CORS Headers
  res.setHeader('Access-Control-Allow-Origin', '*');
  res.setHeader('Access-Control-Allow-Methods', 'GET, POST, OPTIONS');
  res.setHeader('Access-Control-Allow-Headers', 'Content-Type');

  if (req.method === 'OPTIONS') {
    res.writeHead(204);
    res.end();
    return;
  }

  const parsedUrl = new URL(req.url, `http://${req.headers.host || 'localhost'}`);
  const pathname = parsedUrl.pathname;


// ==========================================
// TWILIO VOICE WEBHOOK
// ==========================================
if (
  pathname === '/twilio/voice' &&
  (req.method === 'GET' || req.method === 'POST')
) {
  try {
    const passengerId = parsedUrl.searchParams.get('passengerId');

    if (!mongoDb || !passengerId) {
      res.writeHead(503, { 'Content-Type': 'text/xml' });
      return res.end(
        '<Response><Say>Service unavailable. Please try again later.</Say></Response>'
      );
    }

    // Fetch the actual passenger from MongoDB
    const passenger = await mongoDb.collection('passengers')
      .findOne({ id: passengerId });

    if (!passenger) {
      res.writeHead(404, { 'Content-Type': 'text/xml' });
      return res.end(
        '<Response><Say>Passenger not found.</Say></Response>'
      );
    }

    if (!passenger.expiryDate) {
      res.writeHead(200, { 'Content-Type': 'text/xml' });
      return res.end(
        '<Response><Say>Your pass expiry date is unavailable. Please contact your driver.</Say></Response>'
      );
    }

    // Calculate remaining days using India local calendar dates
    const today = new Date().toLocaleDateString('en-CA', {
      timeZone: 'Asia/Kolkata'
    });

    const expiryDate = passenger.expiryDate;

    const todayParts = today.split('-').map(Number);
    const expiryParts = expiryDate.split('-').map(Number);

    const todayUTC = Date.UTC(todayParts[0], todayParts[1] - 1, todayParts[2]);
    const expiryUTC = Date.UTC(expiryParts[0], expiryParts[1] - 1, expiryParts[2]);

    const daysRemaining = Math.round(
      (expiryUTC - todayUTC) / 86400000
    );

    let daysText;

    if (daysRemaining < 0) {
      daysText = 'has already expired';
    } else if (daysRemaining === 0) {
      daysText = 'expires today';
    } else {
      daysText = `will expire in ${daysRemaining} days`;
    }

    const message =
      `Hello ${passenger.name}. This is an automated AutoPass reminder. ` +
      `Your monthly auto pass ${daysText}, on ${expiryDate}. ` +
      `Please renew it to continue riding. Thank you.`;

    const safeMessage = escapeXml(message);

    const twiml = `
      <Response>
        <Say language="en-IN">${safeMessage}</Say>
      </Response>
    `;

    res.writeHead(200, {
      'Content-Type': 'text/xml; charset=utf-8'
    });

    return res.end(twiml);

  } catch (error) {
    console.error('[Twilio Voice Webhook Error]', error);

    res.writeHead(500, {
      'Content-Type': 'text/xml'
    });

    return res.end(
      '<Response><Say>We are unable to process your reminder right now.</Say></Response>'
    );
  }
}


  // ==========================================
  // REST API ENDPOINTS (Stored in MongoDB)
  // ==========================================

  if (pathname.startsWith('/api/')) {
    try {
      // 1. Database Full Sync
      if (req.method === 'GET' && pathname === '/api/database') {
        const db = await getDbSnapshot();
        const safeDb = {
          drivers: db.drivers.map(sanitizeUser),
          passengers: db.passengers.map(sanitizeUser),
          boardings: db.boardings,
          alertLogs: db.alertLogs
        };
        return sendJson(res, 200, { success: true, database: safeDb });
      }

      // 2. Driver Registration (Free - DL Required + Face Snapshot + 128-D Embedding)
      if (req.method === 'POST' && pathname === '/api/auth/driver/register') {
        const payload = await parseRequestBody(req);
        const { name, phone, password, autoNumber, dlNumber, route, vehicleModel, photo, embedding } = payload;

        if (!name || !phone || !password || !autoNumber || !dlNumber) {
          return sendJson(res, 400, { error: "Please fill in all required fields including Driving License." });
        }

        if (!photo) {
          return sendJson(res, 400, { error: "Driver face snapshot is required. Please capture your face photo." });
        }

        if (!Array.isArray(embedding) || embedding.length !== 128) {
          return sendJson(res, 400, { error: "Valid 128-dimensional facial embedding is required." });
        }

        const cleanPhone = phone.replace(/[^0-9]/g, '').slice(-10);
        const cleanAuto = autoNumber.trim().toUpperCase();

        // Check if phone or auto number already registered
        const existing = await findDriver(cleanPhone) || await findDriver(cleanAuto);
        if (existing) {
          return sendJson(res, 409, { error: "Driver with this mobile number or auto registration already exists." });
        }

        // Save snapshot safely to disk in uploads/
        const savedDiskPath = saveSnapshotToDisk(photo, 'driver', cleanPhone);

        const newDriver = {
          id: `DRV-${Math.floor(1000 + Math.random() * 9000)}`,
          name: name.trim(),
          phone: cleanPhone,
          password: password.trim(),
          autoNumber: cleanAuto,
          dlNumber: dlNumber.trim().toUpperCase(),
          vehicleModel: vehicleModel || "Bajaj RE Compact 4S",
          route: route || "Indiranagar Metro ⇄ Bagmane Tech Park",
          monthlyFee: 1500,
          isVerified: true,
          registeredAt: new Date().toISOString(),
          photo: photo,
          photoFile: savedDiskPath,
          embedding: embedding
        };

        // Store directly in MongoDB!
        await insertDriver(newDriver);

        return sendJson(res, 201, {
          success: true,
          message: "Auto owner successfully registered in MongoDB. Face embedding and snapshot saved securely.",
          driver: sanitizeUser(newDriver)
        });
      }

      // 3. Driver Password Login
      if (req.method === 'POST' && pathname === '/api/auth/driver/login') {
        const payload = await parseRequestBody(req);
        const { identifier, password } = payload;

        if (!identifier || !password) {
          return sendJson(res, 400, { error: "Please provide mobile / auto registration number and password." });
        }

        const driver = await findDriver(identifier);

        if (!driver || driver.password !== password.trim()) {
          return sendJson(res, 401, { error: "Invalid driver credentials. Driving License or Password incorrect." });
        }

        return sendJson(res, 200, {
          success: true,
          message: "Driver authenticated successfully.",
          driver: sanitizeUser(driver)
        });
      }

      // 4. Passenger Registration
      if (req.method === 'POST' && pathname === '/api/auth/passenger/register') {
        const payload = await parseRequestBody(req);
        const { name, phone, password, paymentDate, isPaid, paymentMode, paidFee, photo, route, registrationMethod, embedding } = payload;

        if (!name || !phone || !password) {
          return sendJson(res, 400, { error: "Name, phone number, and password are required." });
        }

        if (!photo) {
          return sendJson(res, 400, { error: "Passenger face snapshot is required. Please capture your photo." });
        }

        if (!Array.isArray(embedding) || embedding.length !== 128) {
          return sendJson(res, 400, { error: "Valid 128-dimensional facial embedding is required." });
        }

        const cleanPhone = phone.replace(/[^0-9]/g, '').slice(-10);
        const existing = await findPassenger(cleanPhone);

        if (existing) {
          return sendJson(res, 409, { error: "A passenger with this mobile number is already registered. Please login." });
        }

        // Save snapshot safely to disk in uploads/
        const savedDiskPath = saveSnapshotToDisk(photo, 'passenger', cleanPhone);

        const payDate = paymentDate || (isPaid ? new Date().toISOString().split('T')[0] : null);
        let expDate = null;
        if (payDate && isPaid) {
          const d = new Date(payDate);
          d.setDate(d.getDate() + 30);
          expDate = d.toISOString().split('T')[0];
        }

        const newPassenger = {
          id: `CP-${Math.floor(100 + Math.random() * 900)}`,
          name: name.trim(),
          phone: cleanPhone,
          password: password.trim(),
          paymentDate: payDate,
          expiryDate: expDate,
          paidFee: isPaid ? (paidFee || 1500) : 0,
          isPaid: Boolean(isPaid),
          paymentMode: paymentMode || (isPaid ? "UPI QR Scanner" : "Payment Pending"),
          txnId: isPaid ? `TXN-${Date.now().toString().slice(-8)}` : null,
          photo: photo,
          photoFile: savedDiskPath,
          embedding: embedding,
          faceRegistered: true,
          route: route || "Indiranagar Metro ⇄ Bagmane Tech Park",
          registrationMethod: registrationMethod || "App Online",
          lastBoarded: "Just Registered",
          registeredAt: new Date().toISOString()
        };

        // Store directly in MongoDB!
        await insertPassenger(newPassenger);

        return sendJson(res, 201, {
          success: true,
          message: isPaid ? "Passenger registered in MongoDB and 30-day AutoPass activated!" : "Registration complete. Please pay fee to log in.",
          passenger: sanitizeUser(newPassenger)
        });
      }

      // 4b. Dedicated Face Verification API (Calculates Euclidean Distance & Cosine Similarity)
      if (req.method === 'POST' && pathname === '/api/auth/verify-face') {
        const payload = await parseRequestBody(req);
        const { registeredEmbedding, liveEmbedding, threshold = 0.60 } = payload;

        const match = computeBiometricMatch(registeredEmbedding, liveEmbedding, threshold);
        if (!match.valid) {
          return sendJson(res, 400, { error: match.error });
        }

        return sendJson(res, 200, {
          success: true,
          matched: match.matched,
          distance: match.distance,
          similarity: match.similarity,
          score: match.score,
          threshold: match.threshold,
          message: match.matched ? "Face verified successfully." : "Face not recognized. Please try again."
        });
      }

      // 4c. Check Face Registration Data Status
      if (req.method === 'GET' && pathname === '/api/auth/check-face-data') {
        const role = parsedUrl.searchParams.get('role');
        const identifier = parsedUrl.searchParams.get('identifier');

        if (!role || !identifier) {
          return sendJson(res, 400, { error: "Role and identifier are required." });
        }

        const user = role === 'driver' ? await findDriver(identifier) : await findPassenger(identifier);

        if (!user) {
          return sendJson(res, 404, { found: false, hasFaceData: false, error: "Account not found." });
        }

        const hasFaceData = Array.isArray(user.embedding) && user.embedding.length === 128;

        return sendJson(res, 200, {
          found: true,
          hasFaceData,
          name: user.name,
          photo: user.photo,
          isPaid: role === 'passenger' ? Boolean(user.isPaid) : true,
          error: hasFaceData ? null : "User's registration face data is missing."
        });
      }

      // 4d. Dedicated Secure Face Login API
      // Compares newly captured live face embedding against the user's original registration embedding in MongoDB.
      if (req.method === 'POST' && pathname === '/api/auth/face-login') {
        const payload = await parseRequestBody(req);
        const { role, identifier, liveEmbedding, threshold = 0.60 } = payload;

        if (!role || !identifier || !liveEmbedding) {
          return sendJson(res, 400, { error: "Role, identifier, and liveEmbedding are required." });
        }

        if (!Array.isArray(liveEmbedding) || liveEmbedding.length !== 128) {
          return sendJson(res, 400, { error: "Invalid live face embedding: must be 128 dimensions." });
        }

        const user = role === 'driver' ? await findDriver(identifier) : await findPassenger(identifier);

        if (!user) {
          return sendJson(res, 404, { error: "No account found with this mobile or registration number." });
        }

        // Check if user's registration face data exists
        if (!Array.isArray(user.embedding) || user.embedding.length !== 128) {
          return sendJson(res, 400, {
            error: "User's registration face data is missing. Please use password login or re-register with face capture.",
            missingFaceData: true
          });
        }

        // Compare live embedding against original stored registration embedding in MongoDB
        const match = computeBiometricMatch(user.embedding, liveEmbedding, threshold);

        if (!match.matched) {
          return sendJson(res, 401, {
            success: false,
            matched: false,
            distance: match.distance,
            similarity: match.similarity,
            score: match.score,
            error: "Face not recognized. Please try again."
          });
        }

        // Face recognized! Check passenger gated payment status
        if (role === 'passenger' && !user.isPaid) {
          return sendJson(res, 403, {
            error: "Payment Pending: Only passengers who have paid the monthly auto fee (₹1,500) can log in.",
            isPaymentRequired: true,
            passengerId: user.id,
            passengerName: user.name,
            photo: user.photo
          });
        }

        return sendJson(res, 200, {
          success: true,
          matched: true,
          distance: match.distance,
          similarity: match.similarity,
          score: match.score,
          message: "Face verified successfully.",
          user: sanitizeUser(user)
        });
      }

      // 5. Passenger Password Login (STRICT GATED CHECK)
      if (req.method === 'POST' && pathname === '/api/auth/passenger/login') {
        const payload = await parseRequestBody(req);
        const { phone, password } = payload;

        if (!phone || !password) {
          return sendJson(res, 400, { error: "Please enter phone number and password." });
        }

        const passenger = await findPassenger(phone);

        if (!passenger || passenger.password !== password.trim()) {
          return sendJson(res, 401, { error: "Invalid mobile number or password. Please verify your details." });
        }

        // GATED LOGIN ENFORCEMENT: Only the one who pays fee can able to login!
        if (!passenger.isPaid) {
          return sendJson(res, 403, {
            error: "Payment Pending: Only passengers who have paid the monthly auto fee (₹1,500) can log in.",
            isPaymentRequired: true,
            passengerId: passenger.id,
            passengerName: passenger.name,
            photo: passenger.photo
          });
        }

        return sendJson(res, 200, {
          success: true,
          message: "Login successful. 30-day AutoPass active.",
          passenger: sanitizeUser(passenger)
        });
      }

      // 6. Get Passengers List (For Driver Dashboard & Scanner) - Protect Biometrics
      if (req.method === 'GET' && pathname === '/api/passengers') {
        const passengers = await getAllPassengers();
        const safePassengers = passengers.map(sanitizeUser);
        return sendJson(res, 200, { success: true, passengers: safePassengers });
      }

      // 6b. Internal Kiosk Biometric Match API
      // Securely compares a live face scan on the auto kiosk against all registered passengers in MongoDB
      if (req.method === 'POST' && pathname === '/api/kiosk/match') {
        const payload = await parseRequestBody(req);
        const { liveEmbedding, threshold = 0.60 } = payload;

        if (!Array.isArray(liveEmbedding) || liveEmbedding.length !== 128) {
          return sendJson(res, 400, { error: "Invalid live embedding: must be 128 dimensions." });
        }

        const passengers = await getAllPassengers();
        let bestMatch = null;
        let lowestDistance = 999;

        for (const p of passengers) {
          if (Array.isArray(p.embedding) && p.embedding.length === 128) {
            const match = computeBiometricMatch(p.embedding, liveEmbedding, threshold);
            if (match.matched && match.distance < lowestDistance) {
              lowestDistance = match.distance;
              bestMatch = { passenger: sanitizeUser(p), match };
            }
          }
        }

        if (bestMatch) {
          return sendJson(res, 200, {
            success: true,
            matched: true,
            passenger: bestMatch.passenger,
            distance: bestMatch.match.distance,
            similarity: bestMatch.match.similarity,
            score: bestMatch.match.score
          });
        } else {
          return sendJson(res, 200, {
            success: true,
            matched: false,
            message: "No registered passenger matched."
          });
        }
      }

      // 7. Renew Passenger Pass
      if (req.method === 'POST' && pathname === '/api/passengers/renew') {
        const payload = await parseRequestBody(req);
        const { passengerId, paymentMode } = payload;

        const passenger = await findPassenger(passengerId);
        if (!passenger) {
          return sendJson(res, 404, { error: "Passenger not found." });
        }

        const today = new Date().toISOString().split('T')[0];
        const nextMonth = new Date();
        nextMonth.setDate(nextMonth.getDate() + 30);

        const updates = {
          isPaid: true,
          paidFee: 1500,
          paymentDate: today,
          expiryDate: nextMonth.toISOString().split('T')[0],
          paymentMode: paymentMode || "UPI Transfer",
          txnId: `TXN-${Date.now().toString().slice(-8)}`
        };

        await updatePassenger(passenger.id, updates);
        Object.assign(passenger, updates);

        return sendJson(res, 200, { success: true, passenger: sanitizeUser(passenger), message: "Pass renewed for 30 days in MongoDB!" });
      }

      // 8. Log On-board Face Scan Boarding
      if (req.method === 'POST' && pathname === '/api/boardings') {
        const payload = await parseRequestBody(req);

        let photoPath = payload.photoFile || null;
        if (!photoPath && payload.photo && typeof payload.photo === 'string' && payload.photo.startsWith('data:image/')) {
          photoPath = saveSnapshotToDisk(payload.photo, 'boarding', payload.passengerName || 'commuter');
        }
        if (!photoPath) {
          photoPath = payload.photo || null;
        }

        const newLog = {
          id: `BL-${Date.now().toString().slice(-4)}`,
          passengerId: payload.passengerId || null,
          passengerName: payload.passengerName || "Unknown",
          phone: payload.phone || "Unknown",
          photo: payload.photo || photoPath,
          photoFile: photoPath,
          status: payload.status,
          daysRemaining: payload.daysRemaining,
          matchConfidence: payload.matchConfidence,
          timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
          date: new Date().toISOString().slice(0, 10),
          autoNumber: payload.autoNumber || "AA-01-22"
        };

        await insertBoarding(newLog);

        // Update passenger's lastBoarded in database if registered passenger
        if (payload.passengerId && payload.passengerId !== 'UNKNOWN') {
          const nowFormatted = `Today ${newLog.timestamp}`;
          await updatePassenger(payload.passengerId, { lastBoarded: nowFormatted });
        }

        return sendJson(res, 201, { success: true, boarding: newLog });
      }

      // 9. Get Boarding History
      if (req.method === 'GET' && pathname === '/api/boardings') {
        const boardings = await getAllBoardings();
        return sendJson(res, 200, { success: true, boardings });
      }

      // 9b. Get Registered Drivers List
      if (req.method === 'GET' && pathname === '/api/drivers') {
        const db = await getDbSnapshot();
        const drivers = (db.drivers || []).map(sanitizeUser);
        return sendJson(res, 200, { success: true, drivers });
      }

      // 10. Driver-triggered 3-Day Expiry Alerts (SMS + Call via Twilio)
      if (req.method === 'POST' && pathname === '/api/alerts/three-day') {
        try {
          // Fetch all passengers with paid passes and valid phone/expiry data
          const allPassengers = await getAllPassengers();
          const targetPassengers = allPassengers.filter(p => {
            if (!p.phone || !p.expiryDate) return false;
            const days = getDaysUntilExpiry(p);
            return days !== null && days >= 0 && days <= 3;
          });

          if (targetPassengers.length === 0) {
            return sendJson(res, 200, {
              success: true,
              message: 'No passengers have passes expiring within 3 days right now.',
              alertsSent: 0,
              results: []
            });
          }

          const results = [];

          for (const p of targetPassengers) {
            const daysRemaining = getDaysUntilExpiry(p);
            const smsMessage = daysRemaining === 0
              ? 'Your AutoPass expires today! Please renew your pass immediately to avoid service interruption.'
              : `Your AutoPass will expire in ${daysRemaining} day${daysRemaining > 1 ? 's' : ''}. Please renew it soon to continue riding.`;

            const alertResult = {
              passengerId: p.id,
              passengerName: p.name,
              phone: p.phone,
              daysRemaining: daysRemaining,
              sms: 'PENDING',
              call: 'PENDING'
            };

            // Send SMS via Twilio
            try {
              await sendPassengerSMS(p, smsMessage);
              alertResult.sms = 'SENT';
            } catch (smsErr) {
              console.error(`SMS failed for ${p.id}:`, smsErr.message);
              alertResult.sms = 'FAILED';
              alertResult.smsError = smsErr.message;
            }

            // Place voice call via Twilio
            try {
              const callOk = await callPassenger(p, daysRemaining);
              alertResult.call = callOk ? 'SENT' : 'FAILED';
            } catch (callErr) {
              console.error(`Call failed for ${p.id}:`, callErr.message);
              alertResult.call = 'FAILED';
              alertResult.callError = callErr.message;
            }

            // Log the alert in the database
            const alertLog = {
              id: `ALT-3DAY-${Date.now()}-${p.id}`,
              passengerId: p.id,
              passengerName: p.name,
              phone: p.phone,
              expiryDate: p.expiryDate,
              daysRemaining: daysRemaining,
              type: 'THREE_DAY_DRIVER_TRIGGERED',
              channels: { sms: alertResult.sms, call: alertResult.call },
              status: (alertResult.sms === 'SENT' && alertResult.call === 'SENT') ? 'SENT' : ((alertResult.sms === 'SENT' || alertResult.call === 'SENT') ? 'PARTIAL' : 'FAILED'),
              triggeredBy: 'DRIVER_BUTTON',
              timestamp: new Date().toISOString()
            };
            await insertAlert(alertLog);

            results.push(alertResult);
          }

          const fullyDispatched = results.filter(r => r.sms === 'SENT' && r.call === 'SENT').length;
          const anyDispatched = results.filter(r => r.sms === 'SENT' || r.call === 'SENT').length;

          return sendJson(res, 200, {
            success: true,
            message: `Alerts dispatched: Call and SMS successfully processed for ${anyDispatched} passenger(s).`,
            alertsSent: anyDispatched,
            fullyDispatched: fullyDispatched,
            totalTargeted: results.length,
            results: results
          });

        } catch (alertErr) {
          console.error('3-Day Alert dispatch error:', alertErr);
          return sendJson(res, 500, {
            success: false,
            error: 'Failed to dispatch 3-day alerts.',
            details: alertErr.message
          });
        }
      }

      // 10b. Log Automated Expiry Alerts
      if (req.method === 'POST' && pathname === '/api/alerts') {
        const payload = await parseRequestBody(req);
        const alertEntry = {
          id: `ALT-${Date.now()}`,
          ...payload,
          timestamp: new Date().toISOString()
        };
        await insertAlert(alertEntry);
        return sendJson(res, 201, { success: true, alert: alertEntry });
      }

      // 11. Get Alerts History
      if (req.method === 'GET' && pathname === '/api/alerts') {
        const alerts = await getAllAlerts();
        return sendJson(res, 200, { success: true, alerts });
      }

      return sendJson(res, 404, { error: "API endpoint not found." });
    } catch (apiErr) {
      console.error("API error:", apiErr);
      return sendJson(res, 500, { error: "Internal Server Error", details: apiErr.message });
    }
  }

  // ==========================================
  // STATIC FILE SERVING (incl. /uploads/ and /models/)
  // ==========================================

  let reqPath = decodeURI(pathname);
  if (reqPath === '/' || reqPath === '') {
    reqPath = '/index.html';
  }

  let filePath;

  if (reqPath.startsWith('/uploads/')) {
    const uploadFileName = path.basename(reqPath);
    filePath = path.join(UPLOADS_DIR, uploadFileName);
  } else if (reqPath.startsWith('/models/')) {
    const modelFileName = reqPath.replace(/^\/models\//, '');
    filePath = path.resolve(MODELS_DIR, modelFileName);

    if (!filePath.startsWith(MODELS_DIR + path.sep)) {
      res.writeHead(403, { 'Content-Type': 'text/plain' });
      res.end('403 Forbidden');
      return;
    }
  } else {
    filePath = path.join(PUBLIC_DIR, reqPath);
  }

  if (!filePath.startsWith(PUBLIC_DIR) && !filePath.startsWith(UPLOADS_DIR) && !filePath.startsWith(MODELS_DIR)) {
    res.writeHead(403, { 'Content-Type': 'text/plain' });
    res.end('403 Forbidden');
    return;
  }

  fs.stat(filePath, (err, stats) => {
    if (err || !stats.isFile()) {
      res.writeHead(404, { 'Content-Type': 'text/plain' });
      res.end('404 Not Found');
      return;
    }

    const ext = path.extname(filePath).toLowerCase();
    const contentType = MIME_TYPES[ext] || 'application/octet-stream';

    res.setHeader('Access-Control-Allow-Origin', '*');
    res.writeHead(200, {
      'Content-Type': contentType,
      'Content-Length': stats.size,
      'Cache-Control': (ext === '.html' || ext === '.js' || ext === '.json') ? 'no-cache, no-store, must-revalidate' : 'public, max-age=86400'
    });
    fs.createReadStream(filePath).pipe(res);
  });
});



// Graceful port handling — auto-kill previous process on EADDRINUSE
server.on('error', (err) => {
  if (err.code === 'EADDRINUSE') {
    console.log(`⚠️  Port ${PORT} is already in use. Attempting to free it...`);
    const { execSync } = require('child_process');
    try {
      let result = '';
      try {
        result = execSync(`netstat -ano | findstr :${PORT}`, { encoding: 'utf8' });
      } catch (findErr) {
        result = '';
      }
      const lines = result.trim().split('\n');
      const pids = new Set();
      lines.forEach(line => {
        const parts = line.trim().split(/\s+/);
        const pid = parts[parts.length - 1];
        if (pid && pid !== '0' && pid !== String(process.pid)) {
          pids.add(pid);
        }
      });
      pids.forEach(pid => {
        try {
          execSync(`taskkill /F /PID ${pid}`, { encoding: 'utf8' });
          console.log(`   Killed old process PID ${pid}`);
        } catch (e) { /* ignore */ }
      });
      setTimeout(() => {
        server.listen(PORT, '0.0.0.0', () => {
          console.log(`\n======================================================`);
          console.log(`🚀 AutoPass AI Backend Server Running!`);
          console.log(`📍 Web URL: http://localhost:${PORT}`);
          console.log(`🍃 Database: MongoDB (${MONGO_DB_NAME} on ${MONGO_URI})`);
          console.log(`======================================================\n`);
        });
      }, 1500);
    } catch (e) {
      console.warn(`Could not kill processes on port ${PORT}:`, e.message);
      setTimeout(() => {
        try {
          server.listen(PORT, '0.0.0.0');
        } catch (retryErr) {
          console.error(`❌ Port ${PORT} still in use.`);
          process.exit(1);
        }
      }, 2000);
    }
  } else {
    console.error('Server error:', err);
    process.exit(1);
  }
});

// Initialize MongoDB connection on startup, then start HTTP server
// Initialize MongoDB connection on startup, then start HTTP server
initMongoDB().then(() => {

  // Start passenger expiry alert scheduler
  if (mongoDb) {
    checkPassengerExpiryAlerts();

    setInterval(() => {
      checkPassengerExpiryAlerts();
    }, 24 * 60 * 60 * 1000);

    console.log('Passenger expiry alert scheduler started.');
  } else {
    console.log('Expiry alert scheduler not started: MongoDB unavailable.');
  }

  server.listen(PORT, '0.0.0.0', () => {
    console.log(`\n======================================================`);
    console.log(`🚀 AutoPass AI Backend Server Running!`);
    console.log(`📍 Web URL: http://localhost:${PORT}`);
    console.log(`🍃 Database: MongoDB (${MONGO_DB_NAME} on ${MONGO_URI})`);
    console.log(`======================================================\n`);
  });
});
