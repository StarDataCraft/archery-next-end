// Keeps settings, ends, summaries and the unfinished end in this browser, so
// that a refresh or a sleeping server does not lose them.
async function load(key) {
  let text = null, login = null;
  try { text = localStorage.getItem(key); login = localStorage.getItem(`${key}-login`); } catch { /* blocked storage */ }
  try {
    const [log, reviews, draft, backup, migrated, owner] = await Promise.all([
      readAll("log"), readAll("reviews"), readOne("meta", "draft"), readOne("meta", "backup"), readOne("meta", "migrated"),
      readOne("meta", "owner"),
    ]);
    tidy();
    return { ok: true, text, login, owner: owner ?? null, log, reviews, draft: draft ?? null, backup: backup ?? null, migrated: Boolean(migrated) };
  } catch {
    return { ok: false, text, login, owner: null, log: [], reviews: [], draft: null, backup: null, migrated: false };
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

// Signing out, or another archer signing in: nothing of the old history stays.
// The mark keeps a reload of the component from emptying it a second time.
async function wipe(mark, done) {
  if (!mark || done.wipe === mark) return;
  if ((await readOne("meta", "wiped")) !== mark) {
    await withDb(DB_STORES, "readwrite", (s) => {
      DB_STORES.forEach((name) => s[name].clear());
      s.meta.put(mark, "wiped");
      s.meta.put(true, "migrated");
    });
  }
  Object.assign(done, blank(), { wipe: mark });
}

const blank = () => ({ log: new Map(), reviews: new Map(), skipped: new Set(), draft: undefined, owner: undefined });

// `data` describes the wanted state, so applying it twice changes nothing.
async function apply(data, done) {
  await wipe(data.wipe, done);
  const fresh = (kind) => data[kind].filter((item) => done[kind].get(item.id) !== JSON.stringify(item));
  const log = fresh("log"), reviews = fresh("reviews");
  const gone = data.deleted.filter((id) => done.log.get(id) !== null);
  const goneReviews = data.deleted_reviews.filter((id) => done.reviews.get(id) !== null);
  const skipped = data.skipped.filter((token) => !done.skipped.has(token));
  const draft = JSON.stringify(data.draft);
  if (!log.length && !reviews.length && !gone.length && !goneReviews.length && !skipped.length && draft === done.draft && data.owner === done.owner) return;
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
    if (data.owner) s.meta.put(data.owner, "owner"); else s.meta.delete("owner");
  });
  done.owner = data.owner;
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
  root.__done ??= blank();
  if (data.ask) {
    // A new session on the server knows nothing yet: send what is stored here.
    if (root.__asked !== data.ask) {
      root.__asked = data.ask;
      load(data.key).then((found) => setTriggerValue("loaded", { ...found, ask: data.ask }));
    }
    return;
  }
  const save = async () => {
    if (data.login) localStorage.setItem(`${data.key}-login`, data.login); else localStorage.removeItem(`${data.key}-login`);
    await apply(data, root.__done);
    // Only now may the old copy of the history in localStorage go.
    localStorage.setItem(data.key, data.settings);
    if (root.__failed) { root.__failed = false; setStateValue("failed", false); }
  };
  // One after the other; the photo picker waits for this too.
  globalThis.__nextEndSaving = (globalThis.__nextEndSaving ?? Promise.resolve()).then(save).catch(() => {
    if (!root.__failed) { root.__failed = true; setStateValue("failed", true); }
  });
  // Photos that are not in the account yet, a few at a time.
  const wanted = data.send_photos.join();
  if (wanted && root.__sent !== wanted) {
    root.__sent = wanted;
    globalThis.__nextEndSaving.then(() => Promise.all(data.send_photos.map(async (id) => {
      const bytes = await readOne("photos", id).catch(() => null);
      return { id, data: bytes ? await toDataUrl(jpeg(bytes)) : null };
    }))).then((photos) => setTriggerValue("photos", photos));
  }
}
