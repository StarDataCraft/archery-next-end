// Keeps settings, ends, summaries and the unfinished end in this browser, so
// that a refresh or a sleeping server does not lose them.
async function load(key) {
  let text = null;
  try { text = localStorage.getItem(key); } catch { /* blocked storage */ }
  try {
    const [log, reviews, draft, backup, migrated] = await Promise.all([
      readAll("log"), readAll("reviews"), readOne("meta", "draft"), readOne("meta", "backup"), readOne("meta", "migrated"),
    ]);
    tidy();
    return { ok: true, text, log, reviews, draft: draft ?? null, backup: backup ?? null, migrated: Boolean(migrated) };
  } catch {
    return { ok: false, text, log: [], reviews: [], draft: null, backup: null, migrated: false };
  }
}

// Photos of ends that were skipped or never saved.
async function tidy() {
  try {
    const keep = new Set([...(await readKeys("log")), ...(await readKeys("queue"))]);
    const lost = (await readKeys("photos")).filter((id) => !keep.has(id));
    if (lost.length) await withDb(["photos"], "readwrite", (s) => { lost.forEach((id) => s.photos.delete(id)); });
  } catch { /* only housekeeping */ }
}

// `data` describes the wanted state, so applying it twice changes nothing.
async function apply(data, done) {
  const fresh = (kind) => data[kind].filter((item) => done[kind].get(item.id) !== JSON.stringify(item));
  const log = fresh("log"), reviews = fresh("reviews");
  const gone = data.deleted.filter((id) => done.log.get(id) !== null);
  const goneReviews = data.deleted_reviews.filter((id) => done.reviews.get(id) !== null);
  const skipped = data.skipped.filter((token) => !done.skipped.has(token));
  const draft = JSON.stringify(data.draft);
  if (!log.length && !reviews.length && !gone.length && !goneReviews.length && !skipped.length && draft === done.draft) return;
  await withDb(DB_STORES, "readwrite", (s) => {
    log.forEach((item) => { s.log.put(item, item.id); s.queue.delete(item.id); });
    reviews.forEach((item) => s.reviews.put(item, item.id));
    gone.forEach((id) => { s.log.delete(id); s.photos.delete(id); });
    goneReviews.forEach((id) => s.reviews.delete(id));
    if (skipped.length) {
      s.queue.openCursor().onsuccess = (event) => {
        const cursor = event.target.result;
        if (!cursor) return;
        if (skipped.includes(cursor.value.token)) cursor.delete();
        cursor.continue();
      };
    }
    if (data.draft) s.meta.put(data.draft, "draft"); else s.meta.delete("draft");
    s.meta.put(true, "migrated");
  });
  log.forEach((item) => done.log.set(item.id, JSON.stringify(item)));
  reviews.forEach((item) => done.reviews.set(item.id, JSON.stringify(item)));
  gone.forEach((id) => done.log.set(id, null));
  goneReviews.forEach((id) => done.reviews.set(id, null));
  skipped.forEach((token) => done.skipped.add(token));
  done.draft = draft;
  if (log.length && !done.asked) {
    done.asked = true;
    navigator.storage?.persist?.().catch(() => {}); // ask the browser not to evict the history
  }
}

export default function ({ parentElement, data, setStateValue, setTriggerValue }) {
  const root = parentElement.querySelector("span");
  root.__done ??= { log: new Map(), reviews: new Map(), skipped: new Set(), draft: undefined };
  if (data.ask) {
    // A new session on the server knows nothing yet: send what is stored here.
    if (root.__asked !== data.ask) {
      root.__asked = data.ask;
      load(data.key).then((found) => setTriggerValue("loaded", { ...found, ask: data.ask }));
    }
    return;
  }
  const save = async () => {
    await apply(data, root.__done);
    // Only now may the old copy of the history in localStorage go.
    localStorage.setItem(data.key, data.settings);
    if (root.__failed) { root.__failed = false; setStateValue("failed", false); }
  };
  // One after the other; the photo picker waits for this too.
  globalThis.__nextEndSaving = (globalThis.__nextEndSaving ?? Promise.resolve()).then(save).catch(() => {
    if (!root.__failed) { root.__failed = true; setStateValue("failed", true); }
  });
}
