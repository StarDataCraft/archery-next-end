// The saved ends by session, each with its photo from this browser's database.
export default function ({ parentElement, data, setStateValue }) {
  const root = parentElement.querySelector(".ends");
  (root.__urls ?? []).forEach((url) => URL.revokeObjectURL(url));
  const urls = root.__urls = [];
  const el = (tag, className, text) => {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text; // never markup: names and notes are free text
    return node;
  };
  const parts = [];
  for (const day of data.days) {
    const head = el("button", "head"), about = el("div", "text");
    head.type = "button";
    about.append(el("div", "title", day.title), el("div", "line", day.summary));
    if (day.about) about.append(el("div", "line", day.about));
    head.append(about, el("span", "open", day.open));
    head.addEventListener("click", () => setStateValue("picked", { session: day.id, at: Date.now() }));
    parts.push(head);
    for (const row of day.ends) {
      const button = el("button"), text = el("div", "text"), thumb = el("img", "thumb");
      button.type = "button";
      thumb.alt = "";
      thumb.src = row.face;
      text.append(el("div", "scores", row.scores), el("div", "more", row.more));
      button.append(thumb, text, el("div", "sum", row.total));
      button.addEventListener("click", () => setStateValue("picked", { id: row.id, at: Date.now() }));
      parts.push(button);
      readOne("photos", row.id).then((bytes) => {
        if (!bytes || root.__urls !== urls) return;
        urls.push(thumb.src = URL.createObjectURL(jpeg(bytes)));
      }).catch(() => {});
    }
  }
  root.replaceChildren(...parts);
}
