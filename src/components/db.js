// Shared by the components: this browser's database. Nothing here is sent
// anywhere except to the running app. Stores:
//   log, reviews  saved ends and summaries, by id
//   photos        small straightened photo of each end, by the end's id
//   queue         photos chosen but not saved as an end yet
//   meta          draft, last backup, migration flag
const DB_NAME = "archery-next-end";
const DB_STORES = ["log", "reviews", "photos", "queue", "meta"];

function connect(version) {
  return new Promise((resolve, reject) => {
    const request = indexedDB.open(DB_NAME, version);
    request.onupgradeneeded = () => {
      const have = request.result.objectStoreNames;
      DB_STORES.filter((name) => !have.contains(name)).forEach((name) => request.result.createObjectStore(name));
    };
    request.onsuccess = () => {
      const db = request.result;
      db.onclose = db.onversionchange = () => { db.close(); globalThis.__nextEndDb = null; };
      resolve(db);
    };
    request.onerror = () => reject(request.error);
  });
}

function openDb() {
  globalThis.__nextEndDb ??= (async () => {
    const db = await connect();
    if (DB_STORES.every((name) => db.objectStoreNames.contains(name))) return db;
    const next = db.version + 1; // made by an older version, or incomplete
    db.close();
    return connect(next);
  })().catch((error) => { globalThis.__nextEndDb = null; throw error; });
  return globalThis.__nextEndDb;
}

// Runs `work(stores)` in one transaction, so a change is written whole or not
// at all. iOS drops idle connections; the second try opens a new one.
async function withDb(names, mode, work, retry = true) {
  try {
    const db = await openDb();
    return await new Promise((resolve, reject) => {
      const tx = db.transaction(names, mode);
      let value;
      tx.oncomplete = () => resolve(value);
      tx.onerror = tx.onabort = () => reject(tx.error);
      value = work(Object.fromEntries(names.map((name) => [name, tx.objectStore(name)])));
    });
  } catch (error) {
    globalThis.__nextEndDb = null;
    if (!retry || error?.name === "QuotaExceededError") throw error;
    return withDb(names, mode, work, false);
  }
}

const readAll = async (name) => (await withDb([name], "readonly", (s) => s[name].getAll())).result;
const readKeys = async (name) => (await withDb([name], "readonly", (s) => s[name].getAllKeys())).result;
const readOne = async (name, key) => (await withDb([name], "readonly", (s) => s[name].get(key))).result;

const toDataUrl = (blob) => new Promise((resolve, reject) => {
  const reader = new FileReader();
  reader.onload = () => resolve(reader.result);
  reader.onerror = () => reject(reader.error);
  reader.readAsDataURL(blob);
});

// JPEG no larger than `size`, upright, as raw bytes (older Safari versions
// lose Blobs kept in the database).
async function shrink(url, size, quality) {
  const image = new Image();
  image.src = url;
  await image.decode();
  const scale = Math.min(1, size / Math.max(image.naturalWidth, image.naturalHeight));
  const canvas = document.createElement("canvas");
  canvas.width = Math.max(1, Math.round(image.naturalWidth * scale));
  canvas.height = Math.max(1, Math.round(image.naturalHeight * scale));
  const context = canvas.getContext("2d");
  context.imageSmoothingQuality = "high";
  context.drawImage(image, 0, 0, canvas.width, canvas.height);
  const blob = await new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", quality));
  canvas.width = canvas.height = 0; // frees the memory at once on iOS
  if (!blob) throw new Error("no image");
  return blob.arrayBuffer();
}

const jpeg = (bytes) => new Blob([bytes], { type: "image/jpeg" });
