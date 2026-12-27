// Backup and restore of everything, photos included. The file goes straight
// from this browser to the device; the server does not see the photos.
async function makeBackup(key) {
  const [log, reviews] = [await readAll("log"), await readAll("reviews")];
  const photos = {};
  for (const { id } of log) {
    const bytes = await readOne("photos", id);
    if (bytes) photos[id] = await toDataUrl(jpeg(bytes));
  }
  let settings = {};
  try { settings = JSON.parse(localStorage.getItem(key))?.settings ?? {}; } catch { /* defaults */ }
  const text = JSON.stringify({ app: "next-end", v: 3, settings, log, reviews, photos });
  const day = new Date(Date.now() - new Date().getTimezoneOffset() * 60000).toISOString().slice(0, 10);
  return { count: log.length, file: new File([text], `archery-backup-${day}.json`, { type: "application/json" }) };
}

async function handOver(file) {
  // An app opened from the home screen has no download list: use the share sheet.
  if (matchMedia("(display-mode: standalone)").matches && navigator.canShare?.({ files: [file] })) {
    try { await navigator.share({ files: [file] }); return true; } catch (error) { if (error?.name === "AbortError") return false; }
  }
  const link = document.createElement("a");
  link.href = URL.createObjectURL(file);
  link.download = file.name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 60000);
  return true;
}

async function restore(file) {
  const raw = JSON.parse(await file.text());
  const log = Array.isArray(raw) ? raw : raw.log;
  if (!Array.isArray(log)) throw new Error("no ends");
  const known = new Set(await readKeys("photos"));
  for (const [id, url] of Object.entries(raw.photos ?? {})) {
    if (known.has(id) || !/^[\w-]{1,40}$/.test(id) || !/^data:image\/jpeg;base64,/.test(url)) continue;
    const bytes = Uint8Array.from(atob(url.slice(url.indexOf(",") + 1)), (c) => c.charCodeAt(0)).buffer;
    await withDb(["photos"], "readwrite", (s) => { s.photos.put(bytes, id); });
  }
  if (!(await readKeys("log")).length) {
    await withDb(["meta"], "readwrite", (s) => { s.meta.put({ at: null, count: log.length }, "backup"); });
  }
  return { log, reviews: raw.reviews ?? [], settings: raw.settings ?? null };
}

export default function ({ parentElement, data, setTriggerValue }) {
  const root = parentElement.querySelector(".backup"), L = data.labels;
  const button = root.querySelector("button"), input = root.querySelector("input"), status = root.querySelector("p");
  button.textContent = L.backup;
  button.disabled = !data.count;
  button.hidden = data.only_restore;
  root.querySelector("span").textContent = L.restore;
  button.onclick = async () => {
    status.textContent = L.working;
    try {
      await globalThis.__nextEndSaving;
      const { count, file } = await makeBackup(data.key);
      if (!(await handOver(file))) { status.textContent = ""; return; }
      const mark = { at: new Date().toISOString(), count };
      await withDb(["meta"], "readwrite", (s) => { s.meta.put(mark, "backup"); });
      status.textContent = L.done.replace("{name}", file.name);
      setTriggerValue("saved", mark);
    } catch { status.textContent = L.failed; }
  };
  input.onchange = async () => {
    const [file] = input.files;
    input.value = "";
    if (!file) return;
    status.textContent = L.working;
    try {
      const found = await restore(file);
      status.textContent = "";
      setTriggerValue("restored", found);
    } catch { status.textContent = L.unreadable; }
  };
}
