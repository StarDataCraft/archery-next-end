// Keeps settings and the training log in this browser, so a refresh or a
// sleeping server does not lose them. Nothing is stored on the server.
export default function ({ parentElement, data, setStateValue }) {
  const root = parentElement.querySelector("span");
  if (!root.__read) {
    root.__read = true;
    let text = null, ok = true;
    try { text = localStorage.getItem(data.key); } catch { ok = false; }
    setStateValue("loaded", { text, ok });
  }
  if (typeof data.text === "string" && data.text !== root.__saved) {
    root.__saved = data.text;
    try { localStorage.setItem(data.key, data.text); } catch { setStateValue("failed", true); }
  }
}
