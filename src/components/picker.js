// Chooses any number of photos, keeps them in this browser and hands them to
// the app one at a time. A refresh in the middle continues where it stopped.
const PHOTO_SIZE = 2400, PHOTO_QUALITY = 0.9; // what the arrow detector works with

async function photoId(bytes) {
  // The same file always gets the same id, so nothing is recorded twice.
  const hash = new Uint8Array(await crypto.subtle.digest("SHA-256", bytes));
  return [...hash.slice(0, 6)].map((b) => b.toString(16).padStart(2, "0")).join("");
}

// Date taken from the photo's EXIF block, as "2026-12-27T10:32:05" or null.
function dateTaken(buffer) {
  const bytes = new Uint8Array(buffer), view = new DataView(buffer);
  for (let at = 0; at + 20 < bytes.length; at++) {
    if (bytes[at] !== 0x45 || bytes[at + 1] !== 0x78 || bytes[at + 2] !== 0x69 || bytes[at + 3] !== 0x66 || bytes[at + 4] || bytes[at + 5]) continue;
    try {
      const start = at + 6, little = view.getUint16(start) === 0x4949;
      const u16 = (o) => view.getUint16(start + o, little), u32 = (o) => view.getUint32(start + o, little);
      if (u16(2) !== 42) continue;
      const find = (ifd, tag) => {
        for (let i = 0, n = u16(ifd); i < n; i++) if (u16(ifd + 2 + i * 12) === tag) return ifd + 2 + i * 12;
        return 0;
      };
      const text = (entry) => entry && String.fromCharCode(...bytes.subarray(start + u32(entry + 8), start + u32(entry + 8) + 19));
      const main = u32(4), exif = find(main, 0x8769);
      const found = (exif && text(find(u32(exif + 8), 0x9003))) || text(find(main, 0x0132)) || "";
      const match = /^((?:19|20)\d\d):(\d\d):(\d\d) (\d\d:\d\d:\d\d)$/.exec(found);
      if (match) return `${match[1]}-${match[2]}-${match[3]}T${match[4]}`;
    } catch { /* damaged block */ }
  }
  return null;
}

function localTime(ms) {
  const d = new Date(ms);
  return new Date(ms - d.getTimezoneOffset() * 60000).toISOString().slice(0, 19);
}

async function waiting(skipped) {
  await globalThis.__nextEndSaving; // the end saved a moment ago leaves the queue first
  const done = new Set(await readKeys("log"));
  return (await readAll("queue")).filter((item) => !skipped.includes(item.token) && !done.has(item.id))
    .sort((a, b) => (a.taken < b.taken ? -1 : a.taken > b.taken ? 1 : a.order - b.order));
}

function createPicker(root) {
  const status = root.querySelector(".status"), inputs = [...root.querySelectorAll("input")];
  const picker = { data: null, send: null, busy: false, turn: null, adding: false };
  const busy = (on) => { picker.busy = on; root.classList.toggle("busy", on); inputs.forEach((i) => { i.disabled = on; }); };
  const say = (text) => { status.textContent = text; };

  async function handNext(message = "") {
    const list = await waiting(picker.data.skipped);
    if (!list.length) {
      busy(false); say(message);
      if (picker.data.expecting) picker.send("photo", { none: true }); // the app must not wait for more
      return;
    }
    busy(true);
    say(picker.data.labels.analyzing);
    const [item] = list;
    picker.send("photo", {
      id: item.id, token: item.token, taken: item.taken, dated: item.dated !== false, left: list.length - 1,
      tokens: list.slice(1).map((other) => other.token), data: await toDataUrl(jpeg(item.bytes)), message, many: item.many === true,
    });
  }

  async function add(files) {
    if (!files.length || picker.busy) return;
    busy(true);
    picker.adding = true;
    const L = picker.data.labels, known = new Set(await readKeys("log").catch(() => []));
    let repeated = 0, unreadable = 0, full = false;
    for (const [index, file] of files.entries()) {
      say(L.preparing.replace("{n}", index + 1).replace("{total}", files.length));
      const url = URL.createObjectURL(file);
      try {
        const original = await file.arrayBuffer(), id = await photoId(original);
        if (known.has(id)) { repeated++; continue; }
        const taken = dateTaken(original);
        const item = {
          id, token: `${id}-${Date.now()}-${index}`, order: Date.now() + index,
          taken: taken ?? localTime(file.lastModified || Date.now()), dated: Boolean(taken),
          many: picker.data.several, // a whole session, also after a refresh
          bytes: await shrink(url, PHOTO_SIZE, PHOTO_QUALITY),
        };
        await withDb(["queue"], "readwrite", (s) => { s.queue.put(item, id); });
      } catch (error) {
        if (error?.name === "QuotaExceededError") { full = true; break; }
        unreadable++;
      } finally { URL.revokeObjectURL(url); }
    }
    const notes = [];
    if (repeated) notes.push(L.repeated.replace("{n}", repeated));
    if (unreadable) notes.push(L.unreadable.replace("{n}", unreadable));
    if (full) notes.push(L.full);
    picker.adding = false;
    await handNext(notes.join(" "));
  }

  inputs.forEach((input) => input.addEventListener("change", () => {
    const files = [...input.files];
    input.value = "";
    add(files).catch(() => { picker.adding = false; busy(false); say(picker.data.labels.failed); });
  }));

  picker.update = (data, send) => {
    picker.data = data;
    picker.send = send;
    root.querySelector(".help").textContent = data.labels.help;
    root.querySelectorAll(".buttons span").forEach((span, i) => { span.textContent = [data.labels.choose, data.labels.camera][i]; });
    inputs[0].multiple = data.several;
    inputs[1].parentElement.hidden = data.several;
    if (picker.turn !== data.turn) { // a new end: continue with the photos that wait
      picker.turn = data.turn;
      if (picker.adding) return; // half of the photos would look like all of them
      handNext().catch(() => { busy(false); if (data.expecting) send("photo", { none: true }); });
    }
  };
  return picker;
}

export default function ({ parentElement, data, setTriggerValue }) {
  const root = parentElement.querySelector(".picker");
  root.__picker ??= createPicker(root);
  root.__picker.update(data, setTriggerValue);
}
