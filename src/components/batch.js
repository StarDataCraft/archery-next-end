// All photos of one session side by side, with the marks drawn on them, so
// that a glance is enough to see whether they are right.
export default function ({ parentElement, data, setTriggerValue }) {
  const root = parentElement.querySelector(".batch");
  const kept = root.__kept ??= new Set();
  const el = (tag, className, text) => {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  };
  const parts = [];
  for (const group of data.groups) {
    if (group.title) parts.push(el("h4", "", group.title));
    const grid = el("div", "grid");
    for (const card of group.cards) {
      const button = el("button"), shot = el("div", "shot");
      button.type = "button";
      const [dx, dy, scale] = card.view;
      const number = (value) => Number(value) || 0;
      shot.innerHTML = `<svg viewBox="25 25 850 850" aria-hidden="true"><image width="900" height="900" preserveAspectRatio="none" transform="translate(${450 + number(dx)} ${450 + number(dy)}) scale(${number(scale) || 1}) translate(-450 -450)"/>`
        + card.points.map(([x, y], i) => `<circle cx="${number(x)}" cy="${number(y)}" r="19" fill="none" stroke="#fff" stroke-width="11"/><circle cx="${number(x)}" cy="${number(y)}" r="19" fill="none" stroke="${card.unsure.includes(i) ? "#F97316" : "#111827"}" stroke-width="${card.unsure.includes(i) ? 8 : 5}"/>`).join("") + "</svg>";
      shot.querySelector("image").setAttribute("href", card.photo);
      const line = el("div", "line");
      line.append(el("span", "scores", card.scores), el("span", "sum", card.total));
      if (card.label) shot.append(el("div", "label", card.label));
      button.append(shot, line);
      if (card.note) button.append(el("div", "note", card.note));
      button.addEventListener("click", () => setTriggerValue("picked", card.id));
      grid.append(button);
      if (!kept.has(card.id)) { // the small copy for the history; removed again if the end is not saved
        kept.add(card.id);
        fetch(card.photo).then((r) => r.arrayBuffer()).then((bytes) => withDb(["photos"], "readwrite", (s) => { s.photos.put(bytes, card.id); }))
          .catch(() => kept.delete(card.id));
      }
    }
    parts.push(grid);
  }
  root.replaceChildren(...parts);
}
